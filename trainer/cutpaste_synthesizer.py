import random
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np


def _rasterize_polygon_mask(
    h: int, w: int, polygon: List[List[float]], box: Tuple[float, float, float, float]
) -> np.ndarray:
    """Rasterize normalized polygon [[x, y], ...] into a uint8 {0, 255} mask."""
    mask = np.zeros((h, w), dtype=np.uint8)
    if polygon and len(polygon) >= 3:
        pts = np.array([[int(round(px * w)), int(round(py * h))] for px, py in polygon], dtype=np.int32)
        cv2.fillPoly(mask, [pts], 255)
    else:
        x1 = max(0, int(box[0] * w))
        y1 = max(0, int(box[1] * h))
        x2 = min(w, max(x1 + 2, int(box[2] * w)))
        y2 = min(h, max(y1 + 2, int(box[3] * h)))
        mask[y1:y2, x1:x2] = 255
    return mask


def extract_cutouts_and_clean_bg(
    img_bgr: np.ndarray,
    boxes_with_poly: List[dict],
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """
    Extract feathered foreground cutouts (crop_bgr, alpha_f32) from matched boxes/polygons,
    and build a clean background canvas by inpainting out the foreground instances.
    """
    h, w = img_bgr.shape[:2]
    union_mask = np.zeros((h, w), dtype=np.uint8)
    cutouts: List[Tuple[np.ndarray, np.ndarray]] = []

    for item in boxes_with_poly:
        bx = float(item.get("x", 0))
        by = float(item.get("y", 0))
        bw = float(item.get("width", 0))
        bh = float(item.get("height", 0))
        poly = item.get("polygon") or []

        mask = _rasterize_polygon_mask(h, w, poly, (bx, by, bx + bw, by + bh))
        union_mask = cv2.bitwise_or(union_mask, mask)

        ys, xs = np.where(mask > 0)
        if len(xs) < 16:
            continue
        x1 = max(0, int(xs.min()) - 2)
        y1 = max(0, int(ys.min()) - 2)
        x2 = min(w, int(xs.max()) + 3)
        y2 = min(h, int(ys.max()) + 3)

        crop_bgr = img_bgr[y1:y2, x1:x2].copy()
        crop_mask = mask[y1:y2, x1:x2].astype(np.float32) / 255.0
        # Feather alpha edges gently (1.2px blur) for seamless blending
        alpha = cv2.GaussianBlur(crop_mask, (5, 5), 1.0)
        alpha = np.clip(alpha, 0.0, 1.0).astype(np.float32)
        cutouts.append((crop_bgr, alpha))

    # Dilate union mask slightly before Telea inpainting so object edges don't bleed into background
    dilated = cv2.dilate(union_mask, np.ones((7, 7), np.uint8), iterations=1)
    clean_bg = cv2.inpaint(img_bgr, dilated, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
    return cutouts, clean_bg


def _random_bg_canvas(
    clean_bg: np.ndarray,
    extra_bgs: List[np.ndarray],
    out_w: int = 640,
    out_h: int = 640,
) -> np.ndarray:
    """Create a diverse background canvas (inpainted crop, extra image bg, or procedural texture)."""
    r = random.random()
    if extra_bgs and r < 0.35:
        src = random.choice(extra_bgs)
    elif r < 0.78:
        src = clean_bg
    else:
        # Procedural lighting/gradient/noise background to prevent overfitting to one scene
        base_color = np.array([random.randint(40, 225) for _ in range(3)], dtype=np.float32)
        canvas = np.tile(base_color, (out_h, out_w, 1))
        grad_x = np.linspace(-25, 25, out_w, dtype=np.float32)[None, :, None]
        grad_y = np.linspace(-25, 25, out_h, dtype=np.float32)[:, None, None]
        noise = np.random.normal(0, 7.0, (out_h, out_w, 3)).astype(np.float32)
        canvas = np.clip(canvas + grad_x + grad_y + noise, 0, 255).astype(np.uint8)
        return canvas

    sh, sw = src.shape[:2]
    # Random crop (50%-100% of source) + resize + random flip + mild color/brightness jitter
    crop_scale = random.uniform(0.55, 1.0)
    cw = max(32, int(sw * crop_scale))
    ch = max(32, int(sh * crop_scale))
    ox = random.randint(0, max(0, sw - cw))
    oy = random.randint(0, max(0, sh - ch))
    patch = src[oy : oy + ch, ox : ox + cw]
    canvas = cv2.resize(patch, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    if random.random() < 0.5:
        canvas = cv2.flip(canvas, 1)
    if random.random() < 0.3:
        canvas = cv2.flip(canvas, 0)

    # Mild brightness/contrast jitter on background
    alpha_gain = random.uniform(0.82, 1.18)
    beta_bias = random.uniform(-18, 18)
    canvas = np.clip(canvas.astype(np.float32) * alpha_gain + beta_bias, 0, 255).astype(np.uint8)
    return canvas


def _transform_cutout(
    crop_bgr: np.ndarray, alpha: np.ndarray, max_dim: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply random rotation, scale, flip, and illumination jitter to a cutout."""
    ch, cw = crop_bgr.shape[:2]
    scale = random.uniform(0.65, 1.35)
    # Clamp cutout size so it fits comfortably inside target canvas
    cur_max = max(cw, ch) * scale
    if cur_max > max_dim:
        scale *= max_dim / cur_max
    elif cur_max < 24:
        scale *= 24.0 / max(1.0, cur_max)

    nw = max(8, int(round(cw * scale)))
    nh = max(8, int(round(ch * scale)))
    bgr_s = cv2.resize(crop_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    alp_s = cv2.resize(alpha, (nw, nh), interpolation=cv2.INTER_LINEAR)

    if random.random() < 0.5:
        bgr_s = cv2.flip(bgr_s, 1)
        alp_s = cv2.flip(alp_s, 1)

    angle = random.uniform(0.0, 360.0)
    center = (nw / 2.0, nh / 2.0)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos_a = abs(M[0, 0])
    sin_a = abs(M[0, 1])
    rw = max(8, int(np.ceil(nh * sin_a + nw * cos_a)))
    rh = max(8, int(np.ceil(nh * cos_a + nw * sin_a)))
    M[0, 2] += (rw / 2.0) - center[0]
    M[1, 2] += (rh / 2.0) - center[1]

    bgr_r = cv2.warpAffine(bgr_s, M, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    alp_r = cv2.warpAffine(alp_s, M, (rw, rh), flags=cv2.INTER_LINEAR, borderValue=0.0)

    # Illumination jitter on foreground object
    gain = random.uniform(0.82, 1.18)
    bias = random.uniform(-14, 14)
    bgr_r = np.clip(bgr_r.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)
    return bgr_r, np.clip(alp_r, 0.0, 1.0)


def _box_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    ua = max(1e-8, (a[2] - a[0]) * (a[3] - a[1]))
    ub = max(1e-8, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (ua + ub - inter)


def synthesize_cutpaste_dataset(
    img_bgr: np.ndarray,
    boxes_with_poly: List[dict],
    class_name: str,
    count: int = 40,
    extra_bgs: Optional[List[np.ndarray]] = None,
    out_size: int = 640,
) -> List[Tuple[np.ndarray, List[dict]]]:
    """
    Generate `count` diverse Cut-Paste synthetic training images (640x640) with
    exact tight bounding boxes derived from the transformed SAM 2.1 alpha masks.
    Returns list of (image_bgr, boxes[{className, x, y, width, height, isNegative}]).
    """
    cutouts, clean_bg = extract_cutouts_and_clean_bg(img_bgr, boxes_with_poly)
    if not cutouts:
        return []

    bgs = extra_bgs or []
    results: List[Tuple[np.ndarray, List[dict]]] = []

    for _ in range(count):
        canvas = _random_bg_canvas(clean_bg, bgs, out_w=out_size, out_h=out_size)
        placed_boxes_xyxy: List[Tuple[float, float, float, float]] = []
        placed_meta: List[dict] = []

        num_paste = random.randint(2, min(7, max(3, len(cutouts) + 2)))
        for _p in range(num_paste):
            crop_bgr, alpha = random.choice(cutouts)
            tbgr, talp = _transform_cutout(crop_bgr, alpha, max_dim=int(out_size * 0.36))
            th, tw = tbgr.shape[:2]
            if tw >= out_size - 4 or th >= out_size - 4:
                continue

            # Try up to 8 placements to avoid heavy overlap (>0.28 IoU)
            placed = False
            for _try in range(8):
                px = random.randint(2, out_size - tw - 2)
                py = random.randint(2, out_size - th - 2)
                ys, xs = np.where(talp > 0.35)
                if len(xs) < 12:
                    continue
                bx1 = (px + int(xs.min())) / out_size
                by1 = (py + int(ys.min())) / out_size
                bx2 = (px + int(xs.max()) + 1) / out_size
                by2 = (py + int(ys.max()) + 1) / out_size
                cand_box = (bx1, by1, bx2, by2)
                if all(_box_iou(cand_box, eb) < 0.28 for eb in placed_boxes_xyxy):
                    # Alpha-blend onto canvas
                    roi = canvas[py : py + th, px : px + tw].astype(np.float32)
                    a3 = talp[:, :, None]
                    blended = tbgr.astype(np.float32) * a3 + roi * (1.0 - a3)
                    canvas[py : py + th, px : px + tw] = np.clip(blended, 0, 255).astype(np.uint8)

                    placed_boxes_xyxy.append(cand_box)
                    placed_meta.append({
                        "className": class_name,
                        "x": round(bx1, 6),
                        "y": round(by1, 6),
                        "width": round(max(0.005, bx2 - bx1), 6),
                        "height": round(max(0.005, by2 - by1), 6),
                        "isNegative": False,
                    })
                    placed = True
                    break
            if not placed:
                continue

        if placed_meta:
            results.append((canvas, placed_meta))

    return results
