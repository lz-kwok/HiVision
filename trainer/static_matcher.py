import hashlib
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class MaskCandidate:
    box: Tuple[float, float, float, float]  # normalized [x1, y1, x2, y2]
    mask: np.ndarray  # (mh, mw) uint8 {0, 1} on coarse grid (e.g. 240x320)
    dino_patches: np.ndarray  # (P, 384) L2-normalized dense patch vectors inside mask
    dino_mean: np.ndarray  # (384,) L2-normalized mean patch vector
    hsv_hist: np.ndarray  # (128,) L2-normalized foreground HSV histogram
    area_ratio: float  # mask area / total image area
    source: str  # "sam2_peak" | "fastsam" | "exemplar"


class StaticVisualMatcher:
    """
    Segmentation-Driven One-Shot / Few-Shot Visual Detector & Counter (PerSAM / Matcher style).
    Pipeline:
      1. Extract full-image + 2x2 tiled dense DINOv2-small patch feature maps (natural context,
         zero cutout edge artifacts) and cache per image.
      2. Segment user's exemplar box(es) with SAM 2.1 Tiny (sam2.1_t.pt) to get exact foreground mask M_ref.
      3. Pool DINOv2 patch vectors + HSV histogram strictly inside M_ref, compute dense similarity heatmap.
      4. Batch-prompt SAM 2.1 Tiny at all heatmap peaks in a single forward pass to segment every instance,
         merged with high-res FastSAM masks.
      5. Score each segmented mask via bidirectional patch similarity + foreground HSV + area consistency,
         deduplicate with Mask-IoU NMS, and return normalized polygon contours for UI segmentation overlay.
    """

    MASK_H = 240
    MASK_W = 320

    def __init__(self, cache_root: str):
        self.cache_root = cache_root
        self._lock = threading.Lock()
        self._fastsam = None
        self._sam2 = None
        self._dino_proc = None
        self._dino_model = None
        self._sessions: Dict[str, dict] = {}
        self._max_sessions = 4

    def _ensure_models(self):
        if self._fastsam is None:
            from ultralytics import FastSAM

            self._fastsam = FastSAM(f"{self.cache_root}\\models_export\\FastSAM-s.pt")

        if self._sam2 is None:
            from ultralytics import SAM

            self._sam2 = SAM(f"{self.cache_root}\\models_export\\sam2.1_t.pt")

        if self._dino_model is None or self._dino_proc is None:
            from transformers import AutoImageProcessor, AutoModel

            self._dino_proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
            self._dino_model = AutoModel.from_pretrained("facebook/dinov2-small")
            self._dino_model.eval()

    @staticmethod
    def _compute_color_hist(img_bgr: np.ndarray, mask_u8: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Compute L2-normalized joint 3D CIE Lab histogram (6x6x6 = 216 bins).
        Joint (L, a, b) ensures black, gray background, and white objects fall into
        completely disjoint bins (zero false color overlap).
        """
        if img_bgr.size == 0:
            return np.zeros((216,), dtype=np.float32)
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        hist = cv2.calcHist([lab], [0, 1, 2], mask_u8, [6, 6, 6], [0, 256, 0, 256, 0, 256]).flatten()
        norm = np.linalg.norm(hist) + 1e-8
        return (hist / norm).astype(np.float32)

    @staticmethod
    def _mask_to_polygon(mask_u8: np.ndarray, max_points: int = 28) -> List[List[float]]:
        """Convert binary mask (mh, mw) to simplified normalized polygon [[x, y], ...]."""
        mh, mw = mask_u8.shape[:2]
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return []
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) < 4:
            return []
        peri = cv2.arcLength(largest, True)
        eps = 0.012 * peri
        approx = cv2.approxPolyDP(largest, eps, True)
        while len(approx) > max_points and eps < 0.08 * peri:
            eps *= 1.35
            approx = cv2.approxPolyDP(largest, eps, True)
        pts = approx.reshape(-1, 2)
        return [[round(float(x) / mw, 4), round(float(y) / mh, 4)] for x, y in pts]

    @staticmethod
    def _mask_to_box(mask_u8: np.ndarray) -> Optional[Tuple[float, float, float, float]]:
        mh, mw = mask_u8.shape[:2]
        ys, xs = np.where(mask_u8 > 0)
        if len(xs) < 4:
            return None
        return (
            float(xs.min()) / mw,
            float(ys.min()) / mh,
            float(xs.max() + 1) / mw,
            float(ys.max() + 1) / mh,
        )

    @staticmethod
    def _mask_iou(m1: np.ndarray, m2: np.ndarray) -> float:
        inter = int(np.count_nonzero(m1 & m2))
        if inter == 0:
            return 0.0
        union = int(np.count_nonzero(m1 | m2))
        return inter / max(1, union)

    def _extract_dense_feature_grid(self, img_rgb: np.ndarray, high_precision: bool) -> np.ndarray:
        """
        Build a unified high-resolution dense DINOv2 patch grid (Gh, Gw, 384)
        with natural image context (no crop edge artifacts).
        In high_precision mode, fuses 2x2 overlapping 518x518 tiles into a 64x64 grid.
        """
        h, w = img_rgb.shape[:2]
        if not high_precision or min(h, w) < 256:
            with torch.no_grad():
                inputs = self._dino_proc(
                    images=[img_rgb],
                    size={"height": 518, "width": 518},
                    do_center_crop=False,
                    return_tensors="pt",
                )
                outputs = self._dino_model(**inputs)
                patches = F.normalize(outputs.last_hidden_state[0, 1:, :], dim=-1)
                gs = int(round(patches.shape[0] ** 0.5))
                return patches.cpu().numpy().astype(np.float32).reshape(gs, gs, -1)

        # 2x2 overlapping tiles at 518x518 -> fused 64x64 global semantic grid
        tw = int(w * 0.56)
        th = int(h * 0.56)
        starts_x = [0, max(0, w - tw)]
        starts_y = [0, max(0, h - th)]
        tiles: List[np.ndarray] = []
        coords: List[Tuple[int, int]] = []
        for sy in starts_y:
            for sx in starts_x:
                tiles.append(img_rgb[sy : sy + th, sx : sx + tw])
                coords.append((sx, sy))

        with torch.no_grad():
            inputs = self._dino_proc(
                images=tiles,
                size={"height": 518, "width": 518},
                do_center_crop=False,
                return_tensors="pt",
            )
            outputs = self._dino_model(**inputs)
            tile_patches = F.normalize(outputs.last_hidden_state[:, 1:, :], dim=-1).cpu().numpy().astype(np.float32)

        gs = int(round(tile_patches.shape[1] ** 0.5))  # 37
        G = 64
        accum = np.zeros((G, G, tile_patches.shape[-1]), dtype=np.float32)
        counts = np.zeros((G, G, 1), dtype=np.float32)

        for idx, (sx, sy) in enumerate(coords):
            tp = tile_patches[idx].reshape(gs, gs, -1)  # (37, 37, 384)
            gx1 = int(round((sx / w) * G))
            gy1 = int(round((sy / h) * G))
            gx2 = min(G, int(round(((sx + tw) / w) * G)))
            gy2 = min(G, int(round(((sy + th) / h) * G)))
            gw = max(1, gx2 - gx1)
            gh = max(1, gy2 - gy1)
            tp_t = torch.from_numpy(tp).permute(2, 0, 1).unsqueeze(0)  # (1, 384, 37, 37)
            resized = (
                F.interpolate(tp_t, size=(gh, gw), mode="bilinear", align_corners=False)
                .squeeze(0)
                .permute(1, 2, 0)
                .numpy()
            )
            accum[gy1:gy2, gx1:gx2] += resized
            counts[gy1:gy2, gx1:gx2] += 1.0

        grid = accum / np.maximum(1.0, counts)
        norms = np.linalg.norm(grid, axis=-1, keepdims=True) + 1e-8
        return (grid / norms).astype(np.float32)

    def _pool_features_for_mask(
        self,
        mask_u8: np.ndarray,
        dense_grid: np.ndarray,
        img_bgr_small: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Pool DINOv2 patches strictly from the interior foreground core (using INTER_AREA
        coverage weighting to prevent boundary background bleed) and compute Lab signature.
        """
        gh, gw = dense_grid.shape[:2]
        # Use INTER_AREA to measure exact foreground fraction [0..1] inside each DINOv2 cell
        fg_float = (mask_u8 > 0).astype(np.float32)
        cov_grid = cv2.resize(fg_float, (gw, gh), interpolation=cv2.INTER_AREA)

        # Prefer pure interior cells (>= 55% foreground), relax to >= 20% for thin/small objects
        ys, xs = np.where(cov_grid >= 0.55)
        if len(xs) == 0:
            ys, xs = np.where(cov_grid >= 0.20)
        if len(xs) == 0:
            by, bx = np.where(mask_u8 > 0)
            if len(bx) > 0:
                cy = int(np.clip(np.mean(by) / mask_u8.shape[0] * gh, 0, gh - 1))
                cx = int(np.clip(np.mean(bx) / mask_u8.shape[1] * gw, 0, gw - 1))
            else:
                cy, cx = gh // 2, gw // 2
            patches = dense_grid[cy : cy + 1, cx : cx + 1].reshape(1, -1)
        else:
            patches = dense_grid[ys, xs]  # (P, 384)
            if len(patches) > 24:
                step = max(1, len(patches) // 24)
                patches = patches[::step][:24]

        mean_vec = patches.mean(axis=0)
        mean_vec = (mean_vec / (np.linalg.norm(mean_vec) + 1e-8)).astype(np.float32)
        color_vec = self._compute_color_hist(img_bgr_small, (mask_u8 > 0).astype(np.uint8) * 255)
        return patches.astype(np.float32), mean_vec, color_vec

    def _sam2_segment_boxes(
        self, img_bgr: np.ndarray, boxes_norm: List[Tuple[float, float, float, float]]
    ) -> List[np.ndarray]:
        """Run SAM 2.1 Tiny with box prompts to segment user exemplars."""
        h, w = img_bgr.shape[:2]
        pixel_boxes = [
            [max(0.0, b[0] * w), max(0.0, b[1] * h), min(float(w), b[2] * w), min(float(h), b[3] * h)]
            for b in boxes_norm
        ]
        out: List[np.ndarray] = []
        try:
            res = self._sam2(img_bgr, bboxes=pixel_boxes, verbose=False)
            if res and len(res) > 0 and res[0].masks is not None:
                mdata = res[0].masks.data.cpu().numpy()
                for i in range(len(boxes_norm)):
                    if i < len(mdata):
                        m = cv2.resize(
                            mdata[i].astype(np.float32),
                            (self.MASK_W, self.MASK_H),
                            interpolation=cv2.INTER_NEAREST,
                        )
                        out.append((m > 0.5).astype(np.uint8))
                        continue
                    out.append(self._rect_mask(boxes_norm[i]))
                return out
        except Exception:
            pass
        return [self._rect_mask(b) for b in boxes_norm]

    def _rect_mask(self, b: Tuple[float, float, float, float]) -> np.ndarray:
        m = np.zeros((self.MASK_H, self.MASK_W), dtype=np.uint8)
        x1 = max(0, int(b[0] * self.MASK_W))
        y1 = max(0, int(b[1] * self.MASK_H))
        x2 = min(self.MASK_W, max(x1 + 1, int(b[2] * self.MASK_W)))
        y2 = min(self.MASK_H, max(y1 + 1, int(b[3] * self.MASK_H)))
        m[y1:y2, x1:x2] = 1
        return m

    def _sam2_segment_points_batch(
        self, img_bgr: np.ndarray, points_norm: List[Tuple[float, float]]
    ) -> List[np.ndarray]:
        """Batch-segment candidate points with SAM 2.1 Tiny in a single forward call."""
        if not points_norm:
            return []
        h, w = img_bgr.shape[:2]
        pts = [[[float(px * w), float(py * h)]] for px, py in points_norm]
        lbls = [[1] for _ in points_norm]
        masks: List[np.ndarray] = []
        try:
            res = self._sam2(img_bgr, points=pts, labels=lbls, verbose=False)
            if res and len(res) > 0 and res[0].masks is not None:
                mdata = res[0].masks.data.cpu().numpy()
                for i in range(len(mdata)):
                    m = cv2.resize(
                        mdata[i].astype(np.float32),
                        (self.MASK_W, self.MASK_H),
                        interpolation=cv2.INTER_NEAREST,
                    )
                    fg = (m > 0.5).astype(np.uint8)
                    area_ratio = float(np.count_nonzero(fg)) / float(self.MASK_H * self.MASK_W)
                    if 0.0004 <= area_ratio <= 0.65:
                        masks.append(fg)
        except Exception:
            pass
        return masks

    def _extract_fastsam_masks(self, img_bgr: np.ndarray, high_precision: bool) -> List[np.ndarray]:
        """Extract base object masks from FastSAM-s (1024px)."""
        sz = 1024 if high_precision else 640
        res = self._fastsam(img_bgr, imgsz=sz, conf=0.14, iou=0.75, retina_masks=False, verbose=False)
        masks: List[np.ndarray] = []
        if res and len(res) > 0 and res[0].masks is not None:
            mdata = res[0].masks.data.cpu().numpy()
            for m in mdata:
                mr = cv2.resize(
                    m.astype(np.float32),
                    (self.MASK_W, self.MASK_H),
                    interpolation=cv2.INTER_NEAREST,
                )
                fg = (mr > 0.5).astype(np.uint8)
                area_ratio = float(np.count_nonzero(fg)) / float(self.MASK_H * self.MASK_W)
                if 0.0004 <= area_ratio <= 0.65:
                    masks.append(fg)
        return masks

    def _get_or_create_session(self, img_bgr: np.ndarray, high_precision: bool) -> Tuple[str, dict]:
        ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        img_bytes = buf.tobytes() if ok else img_bgr.tobytes()
        mode_tag = "seg_hp" if high_precision else "seg_fast"
        image_id = f"{hashlib.sha1(img_bytes).hexdigest()[:14]}_{mode_tag}"

        if image_id in self._sessions:
            return image_id, self._sessions[image_id]

        t0 = time.time()
        self._ensure_models()
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_bgr_small = cv2.resize(img_bgr, (self.MASK_W, self.MASK_H), interpolation=cv2.INTER_AREA)

        dense_grid = self._extract_dense_feature_grid(img_rgb, high_precision=high_precision)
        fastsam_masks = self._extract_fastsam_masks(img_bgr, high_precision=high_precision)

        if len(self._sessions) >= self._max_sessions:
            oldest_key = next(iter(self._sessions))
            self._sessions.pop(oldest_key, None)

        session = {
            "img_bgr": img_bgr,
            "img_bgr_small": img_bgr_small,
            "dense_grid": dense_grid,
            "fastsam_masks": fastsam_masks,
            "prepare_ms": round((time.time() - t0) * 1000, 1),
        }
        self._sessions[image_id] = session
        return image_id, session

    def _build_candidate(
        self,
        mask_u8: np.ndarray,
        dense_grid: np.ndarray,
        img_bgr_small: np.ndarray,
        source: str,
    ) -> Optional[MaskCandidate]:
        box = self._mask_to_box(mask_u8)
        if box is None:
            return None
        patches, mean_vec, hsv_vec = self._pool_features_for_mask(mask_u8, dense_grid, img_bgr_small)
        area_ratio = float(np.count_nonzero(mask_u8)) / float(self.MASK_H * self.MASK_W)
        return MaskCandidate(
            box=box,
            mask=mask_u8,
            dino_patches=patches,
            dino_mean=mean_vec,
            hsv_hist=hsv_vec,
            area_ratio=area_ratio,
            source=source,
        )

    def match(
        self,
        img_bgr: np.ndarray,
        positive_boxes: List[Tuple[float, float, float, float]],
        negative_boxes: Optional[List[Tuple[float, float, float, float]]] = None,
        min_score_floor: float = 0.35,
        high_precision: bool = True,
    ) -> dict:
        if not positive_boxes:
            return {"ok": False, "error": "至少需要 1 个正样本框"}

        with self._lock:
            t_start = time.time()
            image_id, session = self._get_or_create_session(img_bgr, high_precision=high_precision)
            img_bgr_cached = session["img_bgr"]
            img_bgr_small = session["img_bgr_small"]
            dense_grid = session["dense_grid"]
            fastsam_masks: List[np.ndarray] = session["fastsam_masks"]

            # 1. Segment user's positive & negative exemplar boxes via SAM 2.1
            pos_masks = self._sam2_segment_boxes(img_bgr_cached, positive_boxes)
            pos_cands: List[MaskCandidate] = []
            exemplar_polygons: List[List[List[float]]] = []
            for pm in pos_masks:
                exemplar_polygons.append(self._mask_to_polygon(pm))
                cand = self._build_candidate(pm, dense_grid, img_bgr_small, "exemplar")
                if cand is not None:
                    pos_cands.append(cand)

            neg_boxes = negative_boxes or []
            neg_cands: List[MaskCandidate] = []
            if neg_boxes:
                neg_masks = self._sam2_segment_boxes(img_bgr_cached, neg_boxes)
                for nm in neg_masks:
                    cand = self._build_candidate(nm, dense_grid, img_bgr_small, "negative")
                    if cand is not None:
                        neg_cands.append(cand)

            if not pos_cands:
                return {"ok": False, "error": "未能提取有效正样本分割掩码"}

            # 2. Compute dense similarity map over the natural-context DINOv2 grid
            # Max-similarity over all positive exemplar patches captures rotated/partial views
            all_pos_patches = np.concatenate([pc.dino_patches for pc in pos_cands], axis=0)  # (P_ref, 384)
            gh, gw, dim = dense_grid.shape
            flat_grid = dense_grid.reshape(-1, dim)  # (gh*gw, 384)
            sim_to_ref = flat_grid @ all_pos_patches.T  # (gh*gw, P_ref)
            # Top-3 patch average gives robustness against single noisy patch spikes
            top_k = min(3, sim_to_ref.shape[1])
            sim_map = np.sort(sim_to_ref, axis=1)[:, -top_k:].mean(axis=1).reshape(gh, gw)

            # Compute automatic background prototypes (DINOv2 + 3D Lab color)
            # from pixels outside all positive exemplar masks
            flat_sim_mean = sim_to_ref.mean(axis=1)
            bg_count = max(16, int(len(flat_sim_mean) * 0.35))
            bg_idx = np.argsort(flat_sim_mean)[:bg_count]
            bg_proto = flat_grid[bg_idx].mean(axis=0)
            bg_proto = (bg_proto / (np.linalg.norm(bg_proto) + 1e-8)).astype(np.float32)

            bg_pixel_mask = np.ones((self.MASK_H, self.MASK_W), dtype=np.uint8)
            for pc in pos_cands:
                bg_pixel_mask[pc.mask > 0] = 0
            bg_color_proto = self._compute_color_hist(img_bgr_small, bg_pixel_mask * 255)

            # Find 5x5 local maxima on sim_map
            pad_map = np.pad(sim_map, 2, mode="constant", constant_values=-1.0)
            is_peak = np.ones_like(sim_map, dtype=bool)
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    if dy == 0 and dx == 0:
                        continue
                    is_peak &= sim_map >= pad_map[2 + dy : 2 + dy + gh, 2 + dx : 2 + dx + gw]

            peak_coords = np.argwhere(is_peak & (sim_map > 0.40))
            peak_points = sorted(
                [(float(sim_map[py, px]), (px + 0.5) / gw, (py + 0.5) / gh) for py, px in peak_coords],
                reverse=True,
            )
            # Batch-prompt SAM 2.1 on up to 36 top similarity peaks
            batch_pts = [(cx, cy) for _, cx, cy in peak_points[:36]]
            sam2_masks = self._sam2_segment_points_batch(img_bgr_cached, batch_pts)

            # 3. Combine SAM 2.1 peak masks + FastSAM masks + user exemplars, deduplicate by Mask-IoU
            raw_mask_entries: List[Tuple[np.ndarray, str]] = (
                [(m, "sam2_peak") for m in sam2_masks]
                + [(m, "fastsam") for m in fastsam_masks]
                + [(pc.mask, "exemplar") for pc in pos_cands]
            )

            unique_cands: List[MaskCandidate] = []
            for m, src in raw_mask_entries:
                if any(self._mask_iou(m, uc.mask) >= 0.78 for uc in unique_cands):
                    continue
                cand = self._build_candidate(m, dense_grid, img_bgr_small, src)
                if cand is not None:
                    unique_cands.append(cand)

            min_pos_area = min(pc.area_ratio for pc in pos_cands)
            max_pos_area = max(pc.area_ratio for pc in pos_cands)
            pos_aspects = [
                min(pc.box[2] - pc.box[0], pc.box[3] - pc.box[1]) / max(1e-4, max(pc.box[2] - pc.box[0], pc.box[3] - pc.box[1]))
                for pc in pos_cands
            ]
            ref_aspect = float(np.mean(pos_aspects))

            # 4. Score each segmented mask candidate
            scored_items: List[dict] = []
            for idx, cand in enumerate(unique_cands):
                # Suppress if overlapping heavily with any negative box/mask
                if any(self._mask_iou(cand.mask, nc.mask) > 0.45 for nc in neg_cands):
                    continue

                # Bidirectional Top-60% Trimmed Patch Matching + Mean Prototype + Lab Color
                best_pos = 0.0
                for pc in pos_cands:
                    patch_sim_mat = cand.dino_patches @ pc.dino_patches.T
                    fwd_vec = np.sort(patch_sim_mat.max(axis=1))
                    bwd_vec = np.sort(patch_sim_mat.max(axis=0))
                    k_fwd = max(1, int(np.ceil(len(fwd_vec) * 0.6)))
                    k_bwd = max(1, int(np.ceil(len(bwd_vec) * 0.6)))
                    bidir = 0.5 * (float(fwd_vec[-k_fwd:].mean()) + float(bwd_vec[-k_bwd:].mean()))
                    mean_sim = float(cand.dino_mean @ pc.dino_mean)
                    color_sim = float(cand.hsv_hist @ pc.hsv_hist)
                    sim = 0.52 * bidir + 0.25 * mean_sim + 0.23 * color_sim
                    if sim > best_pos:
                        best_pos = sim

                best_neg = 0.0
                for nc in neg_cands:
                    patch_sim_mat = cand.dino_patches @ nc.dino_patches.T
                    bidir_n = 0.5 * (float(patch_sim_mat.max(axis=1).mean()) + float(patch_sim_mat.max(axis=0).mean()))
                    mean_n = float(cand.dino_mean @ nc.dino_mean)
                    color_n = float(cand.hsv_hist @ nc.hsv_hist)
                    sim_n = 0.52 * bidir_n + 0.25 * mean_n + 0.23 * color_n
                    if sim_n > best_neg:
                        best_neg = sim_n

                # Area consistency multiplier (allows 0.22x..4.2x scale difference)
                if cand.area_ratio < min_pos_area * 0.22:
                    area_mult = max(0.45, cand.area_ratio / (min_pos_area * 0.22))
                elif cand.area_ratio > max_pos_area * 4.2:
                    area_mult = max(0.45, (max_pos_area * 4.2) / cand.area_ratio)
                else:
                    area_mult = 1.0

                # Rotation-invariant aspect ratio consistency (soft filter against merged blobs/slivers)
                cw = max(1e-4, cand.box[2] - cand.box[0])
                ch = max(1e-4, cand.box[3] - cand.box[1])
                cand_aspect = min(cw, ch) / max(cw, ch)
                aspect_diff = abs(cand_aspect - ref_aspect)
                shape_mult = max(0.82, 1.0 - max(0.0, aspect_diff - 0.18) * 0.45)

                # Background-prototype contrastive suppression (DINOv2 + Lab color)
                bg_dino_sim = float(cand.dino_mean @ bg_proto)
                bg_color_sim = float(cand.hsv_hist @ bg_color_proto)
                bg_combined = 0.55 * bg_dino_sim + 0.45 * bg_color_sim
                bg_penalty = max(0.0, bg_combined - 0.38) * 0.65

                neg_penalty = max(0.0, best_neg - 0.52) * 0.72
                final_score = max(0.0, min(1.0, best_pos * area_mult * shape_mult - neg_penalty - bg_penalty))

                is_exemplar = any(self._mask_iou(cand.mask, pc.mask) > 0.65 for pc in pos_cands)
                if is_exemplar:
                    final_score = max(final_score, 0.98)

                if final_score >= min_score_floor:
                    x1, y1, x2, y2 = cand.box
                    scored_items.append(
                        {
                            "id": f"seg_{idx}",
                            "x1": round(x1, 5),
                            "y1": round(y1, 5),
                            "x2": round(x2, 5),
                            "y2": round(y2, 5),
                            "score": round(final_score, 4),
                            "source": cand.source,
                            "isExemplar": is_exemplar,
                            "polygon": self._mask_to_polygon(cand.mask),
                            "_mask": cand.mask,
                        }
                    )

            # 5. Dual Mask-IoU + Box-IoU NMS (separates touching objects while suppressing halo fragments)
            ordered = sorted(
                scored_items,
                key=lambda x: x["score"] + (0.03 if x["source"] == "sam2_peak" else 0.0),
                reverse=True,
            )
            kept: List[dict] = []
            for item in ordered:
                m_cur = item["_mask"]
                ix1, iy1, ix2, iy2 = item["x1"], item["y1"], item["x2"], item["y2"]
                icx, icy = 0.5 * (ix1 + ix2), 0.5 * (iy1 + iy2)
                suppress = False
                for k in kept:
                    if self._mask_iou(m_cur, k["_mask"]) >= 0.30:
                        suppress = True
                        break
                    kx1, ky1, kx2, ky2 = k["x1"], k["y1"], k["x2"], k["y2"]
                    b_ix1, b_iy1 = max(ix1, kx1), max(iy1, ky1)
                    b_ix2, b_iy2 = min(ix2, kx2), min(iy2, ky2)
                    b_inter = max(0.0, b_ix2 - b_ix1) * max(0.0, b_iy2 - b_iy1)
                    b_union = max(1e-8, (ix2 - ix1) * (iy2 - iy1) + (kx2 - kx1) * (ky2 - ky1) - b_inter)
                    if (b_inter / b_union) >= 0.38:
                        suppress = True
                        break
                    if (kx1 <= icx <= kx2) and (ky1 <= icy <= ky2):
                        suppress = True
                        break
                if not suppress:
                    kept.append(item)

            for item in kept:
                item.pop("_mask", None)

            return {
                "ok": True,
                "imageId": image_id,
                "candidates": kept,
                "exemplarPolygons": exemplar_polygons,
                "proposalCount": len(unique_cands),
                "prepareMs": session["prepare_ms"],
                "matchMs": round((time.time() - t_start) * 1000, 1),
            }
