import base64
from collections import deque
import io
import json
import os
import random
import shutil
import threading
import time
import uuid
import xml.etree.ElementTree as ET
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from PIL import Image

# Force all caches & temp files to J:\Cache (strictly no C: drive pollution)
CACHE_ROOT = Path(os.environ.get("MEDIAPIPE_CACHE_ROOT", r"J:\Cache"))
os.environ.setdefault("YOLO_CONFIG_DIR", str(CACHE_ROOT / "ultralytics"))
os.environ.setdefault("TORCH_HOME", str(CACHE_ROOT / "torch"))
os.environ.setdefault("HF_HOME", str(CACHE_ROOT / "huggingface"))
os.environ.setdefault("TEMP", str(CACHE_ROOT / "tmp"))
os.environ.setdefault("TMP", str(CACHE_ROOT / "tmp"))

DATASET_DIR = CACHE_ROOT / "custom_dataset"
IMAGES_DIR = DATASET_DIR / "images" / "train"
LABELS_DIR = DATASET_DIR / "labels" / "train"
MERGED_DIR = DATASET_DIR / "_train_merged"
CLASSES_FILE = DATASET_DIR / "classes.json"
META_FILE = DATASET_DIR / "samples_meta.json"
MANIFEST_FILE = DATASET_DIR / "trained_manifest.json"
PSEUDO_CACHE_FILE = DATASET_DIR / "_pseudo_cache.json"
RUNS_DIR = CACHE_ROOT / "custom_runs"
CUSTOM_MODELS_DIR = CACHE_ROOT / "custom_models"
ASR_MODEL_DIR = CACHE_ROOT / "asr_models" / "faster-whisper-base"
BASE_MODEL_PT = CACHE_ROOT / "models_export" / "yolo26n.pt"
TEACHER_MODEL_PT = CACHE_ROOT / "models_export" / "yolo26s.pt"
PUBLIC_MODELS_DIR = Path(__file__).resolve().parent.parent / "public" / "models"

for d in [IMAGES_DIR, LABELS_DIR, RUNS_DIR, CUSTOM_MODELS_DIR, CACHE_ROOT / "tmp"]:
    d.mkdir(parents=True, exist_ok=True)

asr_lock = threading.Lock()
asr_model = None

tracker_lock = threading.Lock()
tracker_state = {
    "tracker": None,
    "name": "",
    "className": "",
    "scale": 1.0,
    "frameCount": 0,
    "useYoloSnap": True,
    "lastBox": None,
}
snap_yolo_lock = threading.Lock()
snap_yolo_model = None
snap_yolo_path = None

mot_lock = threading.Lock()
mot_model = None
mot_model_key = None
mot_active_tracker = "ocsort.yaml"

static_matcher_lock = threading.Lock()
static_matcher_instance = None


def get_static_matcher():
    global static_matcher_instance
    with static_matcher_lock:
        if static_matcher_instance is None:
            from static_matcher import StaticVisualMatcher

            static_matcher_instance = StaticVisualMatcher(str(CACHE_ROOT))
        return static_matcher_instance


def _get_mot_yolo_model(reset_predictor: bool = False):
    global mot_model, mot_model_key
    best_custom = RUNS_DIR / "yolo26n_custom" / "weights" / "best.pt"
    target_pt = best_custom if best_custom.exists() else BASE_MODEL_PT
    if not target_pt.exists():
        raise FileNotFoundError("未找到 YOLO26n 权重文件")
    mtime = target_pt.stat().st_mtime
    key = f"{target_pt}:{mtime}"
    if mot_model is None or mot_model_key != key:
        from ultralytics import YOLO

        mot_model = YOLO(str(target_pt))
        mot_model_key = key
        emit_log("INFO", "MOT", f"已加载 YOLO26 MOT 权重: {target_pt.name}")
    elif reset_predictor and hasattr(mot_model, "predictor"):
        mot_model.predictor = None
    return mot_model


def _decode_b64_bgr(img_b64: str):
    import cv2
    import numpy as np

    if "," in img_b64:
        img_b64 = img_b64.split(",", 1)[1]
    raw_bytes = base64.b64decode(img_b64)
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _decode_raw_bgr(raw_bytes: bytes):
    import cv2
    import numpy as np

    if not raw_bytes:
        return None
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


TRACK_FIXED_WIDTH = 320


def _resize_to_track_frame(frame):
    import cv2

    fh, fw = frame.shape[:2]
    if fw <= 0 or fh <= 0:
        return frame
    target_w = TRACK_FIXED_WIDTH
    target_h = max(1, int(round(fh * (target_w / fw))))
    if fw == target_w and fh == target_h:
        return frame
    return cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR)


def _subpixel_peak(score_map, max_loc) -> tuple[float, float]:
    """2D quadratic sub-pixel interpolation around integer peak for silky-smooth tracking."""
    mx, my = int(max_loc[0]), int(max_loc[1])
    h, w = score_map.shape[:2]
    dx = 0.0
    dy = 0.0
    if 0 < mx < w - 1:
        l_val = float(score_map[my, mx - 1])
        c_val = float(score_map[my, mx])
        r_val = float(score_map[my, mx + 1])
        denom = l_val - 2.0 * c_val + r_val
        if abs(denom) > 1e-6:
            dx = max(-0.5, min(0.5, 0.5 * (l_val - r_val) / denom))
    if 0 < my < h - 1:
        t_val = float(score_map[my - 1, mx])
        c_val = float(score_map[my, mx])
        b_val = float(score_map[my + 1, mx])
        denom = t_val - 2.0 * c_val + b_val
        if abs(denom) > 1e-6:
            dy = max(-0.5, min(0.5, 0.5 * (t_val - b_val) / denom))
    return float(mx) + dx, float(my) + dy


class FastHybridTracker:
    """
    Ultra-fast (<5ms/frame) Dual-Template (Seed + Sharp Adaptive) BGR + HSV Core Fusion tracker
    with 2D sub-pixel peak interpolation, 5-scale adaptation, and full-frame recovery.
    """

    def __init__(self):
        self.orig_core = None
        self.adapt_core = None
        self.hist = None
        self.init_w = 0.0
        self.init_h = 0.0
        self.box = None  # [x, y, w, h] in 320px-wide track frame
        self.vx = 0.0
        self.vy = 0.0
        self.lost_frames = 0

    def _extract_core_and_hist(self, frame, bx, by, bw, bh):
        import cv2
        import numpy as np

        fh, fw = frame.shape[:2]
        # Inner 74% core removes background margins at box edges
        mx = bw * 0.13
        my = bh * 0.13
        cx1 = max(0, min(fw - 6, int(round(bx + mx))))
        cy1 = max(0, min(fh - 6, int(round(by + my))))
        cw = max(6, min(fw - cx1, int(round(bw - 2 * mx))))
        ch = max(6, min(fh - cy1, int(round(bh - 2 * my))))
        patch = frame[cy1 : cy1 + ch, cx1 : cx1 + cw]
        core = patch.astype(np.float32)

        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array((0, 35, 35)), np.array((180, 255, 255)))
        hist = cv2.calcHist([hsv], [0, 1], mask, [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
        return core, hist

    def init(self, frame, rect):
        fh, fw = frame.shape[:2]
        x, y, w, h = [float(v) for v in rect]
        x = max(0.0, min(fw - 10.0, x))
        y = max(0.0, min(fh - 10.0, y))
        w = max(10.0, min(fw - x, w))
        h = max(10.0, min(fh - y, h))
        core, hist = self._extract_core_and_hist(frame, x, y, w, h)
        if core.size == 0:
            raise ValueError("种子框区域为空")
        self.orig_core = core.copy()
        self.adapt_core = core.copy()
        self.hist = hist
        self.init_w = w
        self.init_h = h
        self.box = [x, y, w, h]
        self.vx = 0.0
        self.vy = 0.0
        self.lost_frames = 0

    def reanchor(self, frame, rect):
        import cv2

        fh, fw = frame.shape[:2]
        x, y, w, h = [float(v) for v in rect]
        x = max(0.0, min(fw - 10.0, x))
        y = max(0.0, min(fh - 10.0, y))
        w = max(10.0, min(fw - x, w))
        h = max(10.0, min(fh - y, h))
        if self.box is not None:
            self.vx = (x - self.box[0]) * 0.45
            self.vy = (y - self.box[1]) * 0.45
        self.box = [x, y, w, h]
        core, hist = self._extract_core_and_hist(frame, x, y, w, h)
        if core.size > 0 and self.adapt_core is not None:
            th, tw = self.adapt_core.shape[:2]
            resized = cv2.resize(core, (tw, th))
            self.adapt_core = self.adapt_core * 0.65 + resized * 0.35
            if self.hist is not None:
                self.hist = self.hist * 0.8 + hist * 0.2

    def _search_roi(self, frame, rx1, ry1, rx2, ry2, bw, bh, scales):
        import cv2
        import numpy as np

        roi = frame[ry1:ry2, rx1:rx2]
        if roi.size == 0:
            return -1.0, None

        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        bp = cv2.calcBackProject([hsv_roi], [0, 1], self.hist, [0, 180, 0, 256], 1.0)
        bp = cv2.GaussianBlur(bp, (5, 5), 0)

        adapt_u8 = np.clip(self.adapt_core, 0, 255).astype(np.uint8)
        orig_u8 = np.clip(self.orig_core, 0, 255).astype(np.uint8) if self.orig_core is not None else None

        best_comb = -1.0
        best_ncc = -1.0
        best_box = None

        for sc in scales:
            cand_w = bw * sc
            cand_h = bh * sc
            tw = max(6, int(round(cand_w * 0.74)))
            th = max(6, int(round(cand_h * 0.74)))
            if tw >= roi.shape[1] - 1 or th >= roi.shape[0] - 1:
                continue

            cand_adapt = cv2.resize(adapt_u8, (tw, th))
            ncc_map = cv2.matchTemplate(roi, cand_adapt, cv2.TM_CCOEFF_NORMED)

            # On nominal scale, also check sharp seed anchor so long rotations never drift
            if sc == 1.0 and orig_u8 is not None:
                cand_orig = cv2.resize(orig_u8, (tw, th))
                ncc_orig = cv2.matchTemplate(roi, cand_orig, cv2.TM_CCOEFF_NORMED)
                ncc_map = np.maximum(ncc_map, ncc_orig * 0.96)

            bp_mean = cv2.boxFilter(bp, cv2.CV_32F, (tw, th), anchor=(0, 0), normalize=True)
            bp_crop = bp_mean[: ncc_map.shape[0], : ncc_map.shape[1]]

            comb = ncc_map * 0.84 + bp_crop * 0.16
            _, max_val, _, max_loc = cv2.minMaxLoc(comb)
            adj = float(max_val) - (0.012 if sc != 1.0 else 0.0)
            if adj > best_comb:
                best_comb = adj
                best_ncc = float(ncc_map[max_loc[1], max_loc[0]])
                sub_x, sub_y = _subpixel_peak(comb, max_loc)
                full_x = rx1 + sub_x - cand_w * 0.13
                full_y = ry1 + sub_y - cand_h * 0.13
                best_box = (full_x, full_y, cand_w, cand_h)

        return best_ncc, best_box

    def update(self, frame):
        import cv2

        if self.box is None or self.adapt_core is None:
            return False, (0, 0, 0, 0), 0.0

        fh, fw = frame.shape[:2]
        bx, by, bw, bh = self.box

        # Predict center using gently damped velocity (snappy without overshoot)
        pred_cx = bx + bw * 0.5 + self.vx * 0.45
        pred_cy = by + bh * 0.5 + self.vy * 0.45

        pad_x = max(56.0, bw * (1.35 if self.lost_frames == 0 else 2.6))
        pad_y = max(56.0, bh * (1.35 if self.lost_frames == 0 else 2.6))
        rx1 = max(0, int(pred_cx - bw * 0.5 - pad_x))
        ry1 = max(0, int(pred_cy - bh * 0.5 - pad_y))
        rx2 = min(fw, int(pred_cx + bw * 0.5 + pad_x))
        ry2 = min(fh, int(pred_cy + bh * 0.5 + pad_y))

        score, match_box = self._search_roi(
            frame, rx1, ry1, rx2, ry2, bw, bh, (0.95, 1.0, 1.05)
        )

        # Full-frame re-detection fallback if fast motion moved object outside local ROI
        if match_box is None or score < 0.42:
            g_score, g_box = self._search_roi(frame, 0, 0, fw, fh, bw, bh, (1.0,))
            if g_box is not None and g_score > score:
                score, match_box = g_score, g_box

        # Tolerate brief motion blur (score >= 0.24) and only declare lost after 3 consecutive misses
        if match_box is None or score < 0.24:
            self.lost_frames += 1
            if self.lost_frames < 3:
                return True, (int(round(bx)), int(round(by)), int(round(bw)), int(round(bh))), max(0.0, float(score))
            return False, (int(bx), int(by), int(bw), int(bh)), max(0.0, float(score))

        nx, ny, nw, nh = match_box
        nx = max(0.0, min(fw - nw, nx))
        ny = max(0.0, min(fh - nh, ny))

        self.vx = self.vx * 0.35 + (nx - bx) * 0.65
        self.vy = self.vy * 0.35 + (ny - by) * 0.65

        sm_x = bx * 0.12 + nx * 0.88
        sm_y = by * 0.12 + ny * 0.88
        # Conservative scale blend + clamp within [0.55x, 1.75x] of seed size so box never collapses/explodes
        sm_w = bw * 0.82 + nw * 0.18
        sm_h = bh * 0.82 + nh * 0.18
        if self.init_w > 0 and self.init_h > 0:
            sm_w = max(self.init_w * 0.55, min(self.init_w * 1.75, sm_w))
            sm_h = max(self.init_h * 0.55, min(self.init_h * 1.75, sm_h))
        self.box = [sm_x, sm_y, sm_w, sm_h]
        self.lost_frames = 0

        # Online adaptive update only when lock is strong (preserves crisp edges)
        if score >= 0.62:
            core, hist = self._extract_core_and_hist(frame, sm_x, sm_y, sm_w, sm_h)
            if core.size > 0:
                th0, tw0 = self.adapt_core.shape[:2]
                resized = cv2.resize(core, (tw0, th0))
                self.adapt_core = self.adapt_core * 0.82 + resized * 0.12 + self.orig_core * 0.06
                self.hist = self.hist * 0.90 + hist * 0.10

        return True, (int(round(sm_x)), int(round(sm_y)), int(round(sm_w)), int(round(sm_h))), float(score)


def _create_cv_tracker():
    return FastHybridTracker(), "BGR+HSV-SubPixel"


def _get_snap_yolo_model():
    global snap_yolo_model, snap_yolo_path
    best_custom = RUNS_DIR / "yolo26n_custom" / "weights" / "best.pt"
    target_pt = best_custom if best_custom.exists() else BASE_MODEL_PT
    if not target_pt.exists():
        return None
    with snap_yolo_lock:
        mtime = target_pt.stat().st_mtime
        key = f"{target_pt}:{mtime}"
        if snap_yolo_model is None or snap_yolo_path != key:
            from ultralytics import YOLO

            snap_yolo_model = YOLO(str(target_pt))
            snap_yolo_path = key
            emit_log("INFO", "SNAP", f"已加载 YOLO26 吸附纠偏权重: {target_pt.name}")
        return snap_yolo_model


def _box_iou_norm(a: dict, b: dict) -> float:
    ax1, ay1 = a["x"], a["y"]
    ax2, ay2 = ax1 + a["width"], ay1 + a["height"]
    bx1, by1 = b["x"], b["y"]
    bx2, by2 = bx1 + b["width"], by1 + b["height"]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    union = a["width"] * a["height"] + b["width"] * b["height"] - inter
    return inter / union if union > 0 else 0.0

SERVER_START_TIME = time.time()
log_lock = threading.Lock()
server_logs: deque = deque(maxlen=180)
log_seq = 0


def emit_log(level: str, tag: str, message: str) -> None:
    global log_seq
    now = time.time()
    ts = time.strftime("%H:%M:%S", time.localtime(now)) + f".{int((now % 1) * 1000):03d}"
    with log_lock:
        log_seq += 1
        entry = {
            "id": log_seq,
            "ts": ts,
            "level": level,
            "tag": tag,
            "message": message,
        }
        server_logs.append(entry)
    print(f"[{ts}] [{level}] [{tag}] {message}", flush=True)


def get_asr_model():
    global asr_model
    with asr_lock:
        if asr_model is None:
            from faster_whisper import WhisperModel
            model_src = str(ASR_MODEL_DIR) if (ASR_MODEL_DIR / "model.bin").exists() else "base"
            print(f"[Offline ASR] 正在加载本地离线语音模型: {model_src}")
            asr_model = WhisperModel(model_src, device="cpu", compute_type="int8", cpu_threads=4)
            print("[Offline ASR] 本地 faster-whisper-base 模型已就绪")
        return asr_model

state_lock = threading.Lock()
training_state = {
    "status": "idle",  # idle | training | exporting | done | error
    "epoch": 0,
    "totalEpochs": 0,
    "progress": 0,
    "message": "就绪，等待标注样本",
    "error": None,
    "modelVersion": 0,
    "classes": [],
    "pseudoBoxCount": 0,
    "startedAt": None,
    "finishedAt": None,
}


def load_classes() -> list[str]:
    if CLASSES_FILE.exists():
        try:
            data = json.loads(CLASSES_FILE.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return [str(x) for x in data]
        except Exception:
            pass
    return []


def save_classes(classes: list[str]) -> None:
    CLASSES_FILE.write_text(json.dumps(classes, ensure_ascii=False, indent=2), encoding="utf-8")


def load_meta() -> dict:
    if META_FILE.exists():
        try:
            return json.loads(META_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def save_meta(meta: dict) -> None:
    META_FILE.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def load_pseudo_cache() -> dict:
    if PSEUDO_CACHE_FILE.exists():
        try:
            data = json.loads(PSEUDO_CACHE_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {}


def save_pseudo_cache(cache: dict) -> None:
    PSEUDO_CACHE_FILE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")


def load_manifest() -> dict:
    if MANIFEST_FILE.exists():
        try:
            data = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    # Auto-seed manifest from best.pt mtime if user trained before manifest existed
    prev_best = RUNS_DIR / "yolo26n_custom" / "weights" / "best.pt"
    if prev_best.exists():
        cutoff = prev_best.stat().st_mtime
        seeded = [p.stem for p in IMAGES_DIR.glob("*.jpg") if p.stat().st_mtime <= cutoff]
        if seeded:
            save_manifest(seeded)
            return {"trainedSampleIds": seeded, "lastTrainedAt": int(cutoff * 1000)}
    return {"trainedSampleIds": [], "lastTrainedAt": None}


def save_manifest(trained_ids: list[str]) -> None:
    MANIFEST_FILE.write_text(
        json.dumps(
            {"trainedSampleIds": sorted(set(trained_ids)), "lastTrainedAt": int(time.time() * 1000)},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def get_incremental_split() -> tuple[list[Path], list[Path]]:
    all_imgs = sorted(IMAGES_DIR.glob("*.jpg"))
    trained_set = set(load_manifest().get("trainedSampleIds", []))
    new_imgs = [p for p in all_imgs if p.stem not in trained_set]
    old_imgs = [p for p in all_imgs if p.stem in trained_set]
    return new_imgs, old_imgs


def compute_iou_xywh(a: dict, b: dict) -> float:
    ax1, ay1 = a["x"], a["y"]
    ax2, ay2 = ax1 + a["width"], ay1 + a["height"]
    bx1, by1 = b["x"], b["y"]
    bx2, by2 = bx1 + b["width"], by1 + b["height"]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = a["width"] * a["height"] + b["width"] * b["height"] - inter
    return inter / union if union > 0 else 0.0


def list_samples() -> list[dict]:
    meta = load_meta()
    samples = []
    for img_path in sorted(IMAGES_DIR.glob("*.jpg"), key=lambda p: p.stat().st_mtime, reverse=True):
        sid = img_path.stem
        info = meta.get(sid, {})
        boxes = info.get("boxes", [])
        pos_count = sum(1 for b in boxes if not b.get("isNegative", False))
        neg_count = sum(1 for b in boxes if b.get("isNegative", False))
        is_neg_only = bool(info.get("isNegativeSample", pos_count == 0))
        samples.append({
            "id": sid,
            "imageUrl": f"http://127.0.0.1:8765/api/images/{img_path.name}",
            "boxes": boxes,
            "positiveCount": pos_count,
            "negativeCount": neg_count,
            "isNegativeSample": is_neg_only,
            "timestamp": info.get("timestamp", int(img_path.stat().st_mtime * 1000)),
        })
    return samples


def build_export_zip(fmt: str) -> bytes:
    """Package local dataset into standard YOLO, COCO JSON, or CVAT 1.1 XML ZIP archive."""
    classes = load_classes()
    meta = load_meta()
    img_paths = sorted(IMAGES_DIR.glob("*.jpg"))
    buf = io.BytesIO()

    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        if fmt == "yolo":
            names_yaml = "\n".join([f"  {idx}: {name}" for idx, name in enumerate(classes)])
            zf.writestr(
                "dataset.yaml",
                f"path: .\ntrain: images/train\nval: images/train\nnames:\n{names_yaml}\n",
            )
            zf.writestr("classes.txt", "\n".join(classes) + ("\n" if classes else ""))
            for img_p in img_paths:
                zf.write(img_p, f"images/train/{img_p.name}")
                lbl_p = LABELS_DIR / f"{img_p.stem}.txt"
                if lbl_p.exists():
                    zf.write(lbl_p, f"labels/train/{lbl_p.name}")
                else:
                    zf.writestr(f"labels/train/{img_p.stem}.txt", "")

        elif fmt == "coco":
            coco = {
                "info": {
                    "description": "MediaPipe Desktop Vision Custom Dataset",
                    "version": "1.0",
                    "year": time.localtime().tm_year,
                },
                "licenses": [],
                "categories": [
                    {"id": idx + 1, "name": cname, "supercategory": "object"}
                    for idx, cname in enumerate(classes)
                ],
                "images": [],
                "annotations": [],
            }
            ann_id = 1
            for img_idx, img_p in enumerate(img_paths, start=1):
                with Image.open(img_p) as im:
                    w, h = im.size
                zf.write(img_p, f"images/{img_p.name}")
                coco["images"].append({
                    "id": img_idx,
                    "file_name": img_p.name,
                    "width": w,
                    "height": h,
                })
                boxes = meta.get(img_p.stem, {}).get("boxes", [])
                for b in boxes:
                    if b.get("isNegative", False):
                        continue
                    cname = b.get("className", "")
                    if cname not in classes:
                        continue
                    cid = classes.index(cname) + 1
                    bx = round(float(b["x"]) * w, 2)
                    by = round(float(b["y"]) * h, 2)
                    bw = round(float(b["width"]) * w, 2)
                    bh = round(float(b["height"]) * h, 2)
                    coco["annotations"].append({
                        "id": ann_id,
                        "image_id": img_idx,
                        "category_id": cid,
                        "bbox": [bx, by, bw, bh],
                        "area": round(bw * bh, 2),
                        "iscrowd": 0,
                    })
                    ann_id += 1
            zf.writestr(
                "annotations/instances_default.json",
                json.dumps(coco, ensure_ascii=False, indent=2),
            )

        else:  # cvat (CVAT for Images 1.1 XML)
            root = ET.Element("annotations")
            ET.SubElement(root, "version").text = "1.1"
            meta_el = ET.SubElement(root, "meta")
            task_el = ET.SubElement(meta_el, "task")
            ET.SubElement(task_el, "name").text = "mediapipe_desktop_custom"
            ET.SubElement(task_el, "size").text = str(len(img_paths))
            ET.SubElement(task_el, "mode").text = "annotation"
            labels_el = ET.SubElement(task_el, "labels")
            for cname in classes:
                lbl_el = ET.SubElement(labels_el, "label")
                ET.SubElement(lbl_el, "name").text = cname

            for img_idx, img_p in enumerate(img_paths):
                with Image.open(img_p) as im:
                    w, h = im.size
                zf.write(img_p, f"images/{img_p.name}")
                img_el = ET.SubElement(
                    root,
                    "image",
                    {"id": str(img_idx), "name": img_p.name, "width": str(w), "height": str(h)},
                )
                boxes = meta.get(img_p.stem, {}).get("boxes", [])
                for b in boxes:
                    if b.get("isNegative", False):
                        continue
                    xtl = round(float(b["x"]) * w, 2)
                    ytl = round(float(b["y"]) * h, 2)
                    xbr = round((float(b["x"]) + float(b["width"])) * w, 2)
                    ybr = round((float(b["y"]) + float(b["height"])) * h, 2)
                    ET.SubElement(
                        img_el,
                        "box",
                        {
                            "label": str(b["className"]),
                            "occluded": "0",
                            "source": "manual",
                            "xtl": f"{xtl:.2f}",
                            "ytl": f"{ytl:.2f}",
                            "xbr": f"{xbr:.2f}",
                            "ybr": f"{ybr:.2f}",
                            "z_order": "0",
                        },
                    )
            ET.indent(root, space="  ")
            xml_bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True)
            zf.writestr("annotations.xml", xml_bytes)

    return buf.getvalue()


def prepare_training_dataset(
    user_classes: list[str],
    samples: list[Path],
    anti_forgetting: bool,
) -> tuple[Path, list[str], int]:
    """
    Build training dataset yaml.
    When anti_forgetting=True, run official teacher YOLO26s on user images to generate
    high-confidence pseudo-labels for existing COCO objects, filtering out any box overlapping
    user positive or hard-negative boxes (IoU > 0.35), so fine-tuning learns new classes
    WITHOUT catastrophically forgetting existing classes!
    """
    if not anti_forgetting:
        names_yaml = "\n".join([f"  {idx}: {name}" for idx, name in enumerate(user_classes)])
        yaml_path = DATASET_DIR / "dataset.yaml"
        yaml_path.write_text(
            f"path: {DATASET_DIR.as_posix()}\n"
            f"train: images/train\n"
            f"val: images/train\n"
            f"names:\n{names_yaml}\n",
            encoding="utf-8",
        )
        return yaml_path, list(user_classes), 0

    with state_lock:
        training_state.update({
            "progress": 6,
            "message": "正在启用防遗忘伪标签回放：用官方 YOLO26 教师模型标注背景先验物体...",
        })

    if MERGED_DIR.exists():
        shutil.rmtree(MERGED_DIR, ignore_errors=True)
    m_img_dir = MERGED_DIR / "images" / "train"
    m_lbl_dir = MERGED_DIR / "labels" / "train"
    m_img_dir.mkdir(parents=True, exist_ok=True)
    m_lbl_dir.mkdir(parents=True, exist_ok=True)

    meta = load_meta()
    pseudo_cache = load_pseudo_cache()
    cache_dirty = False
    merged_classes = list(user_classes)
    pseudo_box_count = 0

    # Lazy-load teacher ONLY if at least one selected sample is missing from pseudo_cache
    teacher = None
    teacher_names = {}

    for img_p in samples:
        shutil.copy2(img_p, m_img_dir / img_p.name)
        user_boxes = meta.get(img_p.stem, {}).get("boxes", [])
        pos_boxes = [b for b in user_boxes if not b.get("isNegative", False)]
        protected_boxes = user_boxes

        yolo_lines: list[str] = []
        for b in pos_boxes:
            cname = str(b["className"])
            if cname not in merged_classes:
                merged_classes.append(cname)
            cid = merged_classes.index(cname)
            cx = float(b["x"]) + float(b["width"]) / 2.0
            cy = float(b["y"]) + float(b["height"]) / 2.0
            yolo_lines.append(f"{cid} {cx:.6f} {cy:.6f} {float(b['width']):.6f} {float(b['height']):.6f}")

        # Lookup cached teacher pseudo-labels or run teacher once and cache
        cached_preds = pseudo_cache.get(img_p.stem)
        if cached_preds is None:
            cached_preds = []
            try:
                if teacher is None:
                    from ultralytics import YOLO
                    teacher_weights = (
                        str(TEACHER_MODEL_PT)
                        if TEACHER_MODEL_PT.exists()
                        else (str(BASE_MODEL_PT) if BASE_MODEL_PT.exists() else "yolo26n.pt")
                    )
                    teacher = YOLO(teacher_weights)
                    teacher_names = teacher.names
                preds = teacher.predict(str(img_p), conf=0.48, iou=0.5, verbose=False)
                if preds and len(preds) > 0 and preds[0].boxes is not None:
                    xywhn = preds[0].boxes.xywhn.cpu().numpy()
                    clss = preds[0].boxes.cls.cpu().numpy()
                    for box_n, cls_idx in zip(xywhn, clss):
                        cx, cy, bw, bh = [float(v) for v in box_n]
                        cname = str(teacher_names.get(int(cls_idx), f"class_{int(cls_idx)}"))
                        cached_preds.append({"cx": cx, "cy": cy, "w": bw, "h": bh, "className": cname})
            except Exception:
                pass
            pseudo_cache[img_p.stem] = cached_preds
            cache_dirty = True

        for item in cached_preds:
            cx, cy, bw, bh = item["cx"], item["cy"], item["w"], item["h"]
            cand_box = {"x": cx - bw / 2.0, "y": cy - bh / 2.0, "width": bw, "height": bh}
            cname = item["className"]
            if any(compute_iou_xywh(cand_box, ub) > 0.35 for ub in protected_boxes):
                continue
            if cname not in merged_classes:
                merged_classes.append(cname)
            cid = merged_classes.index(cname)
            yolo_lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            pseudo_box_count += 1

        (m_lbl_dir / f"{img_p.stem}.txt").write_text(
            ("\n".join(yolo_lines) + "\n") if yolo_lines else "",
            encoding="utf-8",
        )

    if cache_dirty:
        save_pseudo_cache(pseudo_cache)

    names_yaml = "\n".join([f"  {idx}: {name}" for idx, name in enumerate(merged_classes)])
    yaml_path = MERGED_DIR / "dataset.yaml"
    yaml_path.write_text(
        f"path: {MERGED_DIR.as_posix()}\n"
        f"train: images/train\n"
        f"val: images/train\n"
        f"names:\n{names_yaml}\n",
        encoding="utf-8",
    )
    return yaml_path, merged_classes, pseudo_box_count


def run_yolo26_training(
    epochs: int,
    freeze: int,
    imgsz: int,
    anti_forgetting: bool = True,
    train_mode: str = "incremental",
) -> None:
    global training_state
    try:
        user_classes = load_classes()
        all_samples = sorted(IMAGES_DIR.glob("*.jpg"))
        if len(all_samples) < 2:
            raise ValueError("样本数量不足，请至少采集并标注 2 张以上图片后再微调。")
        if len(user_classes) == 0:
            raise ValueError("尚未标注任何正样本类别框。")

        prev_best_pt = RUNS_DIR / "yolo26n_custom" / "weights" / "best.pt"
        new_samples, old_samples = get_incremental_split()
        use_incremental = train_mode == "incremental" and prev_best_pt.exists()

        if use_incremental:
            if len(new_samples) > 0:
                # 100% new samples + tiny capped replay buffer (max 8 old images) -> constant fast speed!
                replay_k = min(len(old_samples), max(4, min(8, len(new_samples))))
                replay_old = random.sample(old_samples, replay_k) if replay_k > 0 else []
                selected_samples = new_samples + replay_old
                mode_label = f"极速增量微调 (新增 {len(new_samples)} + 回放 {len(replay_old)} / 总 {len(all_samples)} 张)"
            else:
                # Never silently fall back to full 200+ sample training when incremental is requested!
                recent = sorted(all_samples, key=lambda p: p.stat().st_mtime, reverse=True)[:12]
                selected_samples = recent
                mode_label = f"极速增量微调 (最近 {len(recent)} 张 / 总 {len(all_samples)} 张)"
            base_weights = str(prev_best_pt)
            eff_lr0 = 0.0008
            train_imgsz = 416
        else:
            selected_samples = all_samples
            base_weights = str(BASE_MODEL_PT) if BASE_MODEL_PT.exists() else "yolo26n.pt"
            eff_lr0 = 0.002
            train_imgsz = imgsz
            mode_label = f"全量微调 ({len(all_samples)} 张)"

        with state_lock:
            training_state.update({
                "status": "training",
                "epoch": 0,
                "totalEpochs": epochs,
                "progress": 3,
                "message": f"正在准备数据集 · {mode_label}...",
                "error": None,
                "classes": user_classes,
                "pseudoBoxCount": 0,
                "startedAt": time.time(),
                "finishedAt": None,
            })

        yaml_path, final_classes, pseudo_count = prepare_training_dataset(
            user_classes, selected_samples, anti_forgetting
        )

        with state_lock:
            af_note = f" · 融合 {pseudo_count} 个伪标签" if anti_forgetting else ""
            training_state.update({
                "progress": 10,
                "classes": final_classes,
                "pseudoBoxCount": pseudo_count,
                "message": f"{mode_label} · {len(final_classes)} 类{af_note}...",
            })

        from ultralytics import YOLO

        model = YOLO(base_weights)

        def on_epoch_end(trainer):
            curr = int(getattr(trainer, "epoch", 0)) + 1
            pct = min(88, 10 + int((curr / max(1, epochs)) * 78))
            with state_lock:
                training_state.update({
                    "epoch": curr,
                    "progress": pct,
                    "message": f"{mode_label} · Epoch {curr}/{epochs}...",
                })
            emit_log("TRAIN", "EPOCH", f"{mode_label} Epoch {curr}/{epochs} ({pct}%)")

        model.add_callback("on_fit_epoch_end", on_epoch_end)

        model.train(
            data=str(yaml_path),
            epochs=epochs,
            imgsz=train_imgsz,
            batch=min(8 if use_incremental else 4, len(selected_samples)),
            freeze=freeze,
            lr0=eff_lr0,
            workers=0,
            device="cpu",
            project=str(RUNS_DIR),
            name="yolo26n_custom",
            exist_ok=True,
            plots=False,
            val=not use_incremental,
            cache="ram" if len(selected_samples) <= 40 else False,
            mosaic=0.0 if use_incremental else 0.5,
            save=True,
            verbose=False,
        )

        best_pt = RUNS_DIR / "yolo26n_custom" / "weights" / "best.pt"
        if not best_pt.exists():
            best_pt = RUNS_DIR / "yolo26n_custom" / "weights" / "last.pt"
        if not best_pt.exists():
            raise FileNotFoundError("微调完成但未找到权重文件 best.pt")

        with state_lock:
            training_state.update({
                "status": "exporting",
                "progress": 92,
                "message": "微调完成，正在导出并压缩 ONNX 模型...",
            })
        emit_log("INFO", "EXPORT", "训练结束，正在导出简化版 ONNX 推理权重...")

        best_model = YOLO(str(best_pt))
        exported = best_model.export(format="onnx", imgsz=imgsz, simplify=True)
        exported_path = Path(str(exported))

        custom_onnx = CUSTOM_MODELS_DIR / "yolo26n_custom.onnx"
        custom_classes_file = CUSTOM_MODELS_DIR / "classes.json"
        shutil.copy2(exported_path, custom_onnx)
        custom_classes_file.write_text(json.dumps(final_classes, ensure_ascii=False, indent=2), encoding="utf-8")

        if PUBLIC_MODELS_DIR.exists():
            shutil.copy2(exported_path, PUBLIC_MODELS_DIR / "yolo26n_custom.onnx")
            (PUBLIC_MODELS_DIR / "yolo26n_custom_classes.json").write_text(
                json.dumps(final_classes, ensure_ascii=False, indent=2), encoding="utf-8"
            )

        # Record all current samples as trained in manifest for future incremental runs
        save_manifest([p.stem for p in all_samples])

        with state_lock:
            af_msg = f"（含 {pseudo_count} 个防遗忘伪标签）" if anti_forgetting else ""
            training_state.update({
                "status": "done",
                "epoch": epochs,
                "progress": 100,
                "message": f"{mode_label}完成！共 {len(final_classes)} 类{af_msg}，已支持热更新。",
                "error": None,
                "modelVersion": training_state["modelVersion"] + 1,
                "classes": final_classes,
                "finishedAt": time.time(),
            })
        emit_log("OK", "EXPORT", f"{mode_label}完成！已导出 yolo26n_custom.onnx ({len(final_classes)} 类){af_msg}")
    except Exception as exc:
        emit_log("ERR", "YOLO26", f"微调失败: {exc}")
        with state_lock:
            training_state.update({
                "status": "error",
                "message": f"微调失败: {exc}",
                "error": str(exc),
                "finishedAt": time.time(),
            })


class TrainerHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _send_cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Cross-Origin-Resource-Policy", "cross-origin")

    def _send_json(self, payload: dict, status: int = 200):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._send_cors()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path, content_type: str):
        if not path.exists():
            self._send_json({"error": "File not found"}, 404)
            return
        data = path.read_bytes()
        self.send_response(200)
        self._send_cors()
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self):
        self.send_response(204)
        self._send_cors()
        self.end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/health":
            custom_onnx = CUSTOM_MODELS_DIR / "yolo26n_custom.onnx"
            custom_cls = []
            cls_file = CUSTOM_MODELS_DIR / "classes.json"
            if cls_file.exists():
                try:
                    custom_cls = json.loads(cls_file.read_text(encoding="utf-8"))
                except Exception:
                    pass
            new_imgs, old_imgs = get_incremental_split()
            prev_best_exists = (RUNS_DIR / "yolo26n_custom" / "weights" / "best.pt").exists()
            with state_lock:
                st = dict(training_state)
            self._send_json({
                "status": "ok",
                "classes": load_classes(),
                "customClasses": custom_cls,
                "sampleCount": len(new_imgs) + len(old_imgs),
                "newSampleCount": len(new_imgs),
                "trainedSampleCount": len(old_imgs),
                "canIncremental": prev_best_exists and len(new_imgs) > 0 and len(old_imgs) > 0,
                "hasCustomModel": custom_onnx.exists(),
                "training": st,
            })
            return

        if path == "/api/logs":
            with log_lock:
                logs_copy = list(server_logs)
            self._send_json({
                "logs": logs_copy,
                "uptimeSec": int(time.time() - SERVER_START_TIME),
            })
            return

        if path == "/api/dataset":
            self._send_json({
                "classes": load_classes(),
                "samples": list_samples(),
            })
            return

        if path == "/api/export":
            qs = parse_qs(parsed.query)
            fmt = (qs.get("format", ["yolo"])[0] or "yolo").lower()
            if fmt not in ("yolo", "coco", "cvat"):
                self._send_json({"error": f"不支持的导出格式: {fmt}"}, 400)
                return
            try:
                zip_bytes = build_export_zip(fmt)
                fname = f"mediapipe_dataset_{fmt}.zip"
                self.send_response(200)
                self._send_cors()
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
                self.send_header("Content-Length", str(len(zip_bytes)))
                self.end_headers()
                self.wfile.write(zip_bytes)
            except Exception as exc:
                self._send_json({"error": f"导出失败: {exc}"}, 500)
            return

        if path == "/api/train/status":
            with state_lock:
                st = dict(training_state)
            self._send_json(st)
            return

        if path == "/api/custom-model":
            self._send_file(CUSTOM_MODELS_DIR / "yolo26n_custom.onnx", "application/octet-stream")
            return

        if path == "/api/custom-classes":
            self._send_file(CUSTOM_MODELS_DIR / "classes.json", "application/json; charset=utf-8")
            return

        if path.startswith("/api/images/"):
            fname = os.path.basename(path[len("/api/images/"):])
            self._send_file(IMAGES_DIR / fname, "image/jpeg")
            return

        self._send_json({"error": "Not found"}, 404)

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length > 0 else b""

        # Binary WAV upload for 100% offline local Chinese/English speech recognition
        if path == "/api/asr":
            if not raw or len(raw) < 1000:
                self._send_json({"text": "", "latencyMs": 0})
                return
            try:
                t0 = time.time()
                model = get_asr_model()
                segments, _ = model.transcribe(
                    io.BytesIO(raw),
                    language="zh",
                    beam_size=1,
                    vad_filter=True,
                    initial_prompt="这是中性笔，这不是刀，记住这是耳机，手表，眼镜，水杯，手机，充电器，鼠标，键盘，钥匙，书本。",
                )
                text = "".join(seg.text for seg in segments).strip()
                # Filter common Whisper silence hallucinations
                hallucinations = {"谢谢观看", "感谢观看", "字幕由", "请不吝点赞", "谢谢大家", "Thank you."}
                if any(h in text for h in hallucinations) and len(text) <= 12:
                    text = ""
                dt_ms = int((time.time() - t0) * 1000)
                if text:
                    emit_log("ASR", "WHISPER", f"离线转写 ({dt_ms}ms): 「{text}」")
                self._send_json({"text": text, "latencyMs": dt_ms})
            except Exception as exc:
                emit_log("ERR", "WHISPER", f"离线语音识别失败: {exc}")
                self._send_json({"error": f"离线语音识别失败: {exc}", "text": ""}, 500)
            return

        # Fast binary JPEG (or JSON) upload for real-time SOT tracker update (bypasses JSON parser!)
        if path == "/api/tracker/update":
            content_type = (self.headers.get("Content-Type") or "").lower()
            is_binary_img = content_type.startswith("image/")
            t0 = time.time()
            try:
                if is_binary_img:
                    frame = _decode_raw_bgr(raw)
                else:
                    body_u = json.loads((raw if raw else b"{}").decode("utf-8"))
                    frame = _decode_b64_bgr(body_u.get("imageBase64", ""))
                if frame is None:
                    self._send_json({"ok": False, "lost": True})
                    return

                with tracker_lock:
                    trk = tracker_state["tracker"]
                    use_snap = tracker_state["useYoloSnap"]
                    cname = tracker_state["className"]
                    if trk is None:
                        self._send_json({"ok": False, "lost": True, "error": "跟踪器未初始化"}, 400)
                        return

                    small = _resize_to_track_frame(frame)
                    sh, sw = small.shape[:2]
                    ok, rect, match_score = trk.update(small)
                    if not ok:
                        self._send_json({"ok": True, "lost": True, "score": round(match_score, 2), "latencyMs": int((time.time() - t0) * 1000)})
                        return

                    rx, ry, rw, rh = rect
                    if rw < 6 or rh < 6:
                        self._send_json({"ok": True, "lost": True, "score": round(match_score, 2), "latencyMs": int((time.time() - t0) * 1000)})
                        return

                    nx = max(0.0, min(1.0 - 0.02, rx / sw))
                    ny = max(0.0, min(1.0 - 0.02, ry / sh))
                    nw = max(0.02, min(1.0 - nx, rw / sw))
                    nh = max(0.02, min(1.0 - ny, rh / sh))
                    cur_box = {"x": nx, "y": ny, "width": nw, "height": nh}
                    tracker_state["frameCount"] += 1
                    fcount = tracker_state["frameCount"]

                snapped = False
                if use_snap and fcount % 10 == 0 and match_score < 0.80:
                    try:
                        ymodel = _get_snap_yolo_model()
                        if ymodel is not None:
                            res = ymodel.predict(small, imgsz=320, conf=0.32, verbose=False)
                            best_det = None
                            best_iou = 0.0
                            cur_area = cur_box["width"] * cur_box["height"]
                            if res and res[0].boxes is not None and len(res[0].boxes) > 0:
                                xyxyn = res[0].boxes.xyxyn.cpu().numpy()
                                clss = res[0].boxes.cls.cpu().numpy()
                                names = res[0].names or {}
                                for idx_b, xy in enumerate(xyxyn):
                                    det_cls = str(names.get(int(clss[idx_b]), "")).lower()
                                    if det_cls == "person" and cname.lower() != "person":
                                        continue
                                    cand = {
                                        "x": float(xy[0]),
                                        "y": float(xy[1]),
                                        "width": max(0.01, float(xy[2] - xy[0])),
                                        "height": max(0.01, float(xy[3] - xy[1])),
                                    }
                                    cand_area = cand["width"] * cand["height"]
                                    if cur_area > 0 and (cand_area > cur_area * 2.0 or cand_area < cur_area * 0.45):
                                        continue
                                    iou = _box_iou_norm(cur_box, cand)
                                    if iou > best_iou:
                                        best_iou = iou
                                        best_det = cand
                            if best_det is not None and best_iou >= 0.52:
                                cur_box = {
                                    "x": cur_box["x"] * 0.45 + best_det["x"] * 0.55,
                                    "y": cur_box["y"] * 0.45 + best_det["y"] * 0.55,
                                    "width": cur_box["width"] * 0.45 + best_det["width"] * 0.55,
                                    "height": cur_box["height"] * 0.45 + best_det["height"] * 0.55,
                                }
                                snapped = True
                                sx = cur_box["x"] * sw
                                sy = cur_box["y"] * sh
                                sw_b = max(10.0, cur_box["width"] * sw)
                                sh_b = max(10.0, cur_box["height"] * sh)
                                with tracker_lock:
                                    if tracker_state["tracker"] is not None:
                                        tracker_state["tracker"].reanchor(small, (sx, sy, sw_b, sh_b))
                    except Exception:
                        pass

                with tracker_lock:
                    tracker_state["lastBox"] = cur_box

                self._send_json({
                    "ok": True,
                    "lost": False,
                    "box": cur_box,
                    "className": cname,
                    "score": round(match_score, 2),
                    "snappedByYolo": snapped,
                    "latencyMs": int((time.time() - t0) * 1000),
                })
            except Exception as exc:
                self._send_json({"ok": False, "lost": True, "error": str(exc)}, 500)
            return

        try:
            body = json.loads((raw if raw else b"{}").decode("utf-8"))
        except Exception as exc:
            self._send_json({"error": f"Invalid JSON: {exc}"}, 400)
            return

        if path == "/api/logs/clear":
            with log_lock:
                server_logs.clear()
            emit_log("INFO", "SYSTEM", "日志终端已手动清空")
            self._send_json({"ok": True})
            return

        if path == "/api/tracker/init":
            img_b64 = body.get("imageBase64", "")
            box = body.get("box") or {}
            cname = str(body.get("className", "object")).strip() or "object"
            use_snap = bool(body.get("useYoloSnap", True))
            if not img_b64 or not box:
                self._send_json({"error": "缺少画面或种子框参数"}, 400)
                return
            try:
                import cv2

                frame = _decode_b64_bgr(img_b64)
                if frame is None:
                    self._send_json({"error": "图像解码失败"}, 400)
                    return
                small = _resize_to_track_frame(frame)
                sh, sw = small.shape[:2]

                bx = max(0, min(sw - 6, int(float(box.get("x", 0)) * sw)))
                by = max(0, min(sh - 6, int(float(box.get("y", 0)) * sh)))
                bw = max(10, min(sw - bx, int(float(box.get("width", 0.2)) * sw)))
                bh = max(10, min(sh - by, int(float(box.get("height", 0.2)) * sh)))

                trk, trk_name = _create_cv_tracker()
                trk.init(small, (bx, by, bw, bh))
                norm_box = {
                    "x": bx / sw,
                    "y": by / sh,
                    "width": bw / sw,
                    "height": bh / sh,
                }
                with tracker_lock:
                    tracker_state.update({
                        "tracker": trk,
                        "name": trk_name,
                        "className": cname,
                        "scale": 1.0,
                        "frameCount": 0,
                        "useYoloSnap": use_snap,
                        "lastBox": norm_box,
                    })
                emit_log("OK", "TRACK", f"锁定目标 [{cname}] ({trk_name} + {'YOLO26吸附' if use_snap else '纯视觉'})")
                self._send_json({"ok": True, "tracker": trk_name, "box": norm_box})
            except Exception as exc:
                emit_log("ERR", "TRACK", f"初始化跟踪器失败: {exc}")
                self._send_json({"error": f"初始化跟踪器失败: {exc}"}, 500)
            return

        if path == "/api/tracker/stop":
            with tracker_lock:
                was_active = tracker_state["tracker"] is not None
                tracker_state["tracker"] = None
                tracker_state["lastBox"] = None
            if was_active:
                emit_log("INFO", "TRACK", "已停止自动跟踪标注会话")
            self._send_json({"ok": True})
            return

        if path == "/api/mot/track":
            img_b64 = body.get("imageBase64", "")
            req_tracker = str(body.get("tracker", "ocsort.yaml")).strip().lower()
            if req_tracker not in ("ocsort.yaml", "bytetrack.yaml", "tracktrack.yaml", "botsort.yaml"):
                req_tracker = "ocsort.yaml"
            reset_flag = bool(body.get("reset", False))
            conf_thr = max(0.10, min(0.85, float(body.get("conf", 0.22))))
            if not img_b64:
                self._send_json({"ok": False, "tracks": [], "error": "缺少画面"}, 400)
                return
            t0 = time.time()
            try:
                global mot_active_tracker
                frame = _decode_b64_bgr(img_b64)
                if frame is None:
                    self._send_json({"ok": False, "tracks": []}, 400)
                    return
                with mot_lock:
                    need_reset = reset_flag or (req_tracker != mot_active_tracker)
                    mot_active_tracker = req_tracker
                    model = _get_mot_yolo_model(reset_predictor=need_reset)
                    if need_reset:
                        emit_log("OK", "MOT", f"启用 Ultralytics YOLO26 + {req_tracker} 多目标锁ID跟踪")
                    res = model.track(
                        frame,
                        persist=True,
                        tracker=req_tracker,
                        imgsz=384,
                        conf=conf_thr,
                        verbose=False,
                    )
                    tracks = []
                    if res and res[0].boxes is not None and len(res[0].boxes) > 0:
                        boxes_obj = res[0].boxes
                        xyxyn = boxes_obj.xyxyn.cpu().numpy()
                        confs = boxes_obj.conf.cpu().numpy()
                        clss = boxes_obj.cls.cpu().numpy()
                        ids = boxes_obj.id.cpu().numpy() if boxes_obj.id is not None else None
                        names = res[0].names or {}
                        for i in range(len(xyxyn)):
                            tid = int(ids[i]) if ids is not None else (i + 1)
                            x1, y1, x2, y2 = [float(v) for v in xyxyn[i]]
                            tracks.append({
                                "trackId": tid,
                                "className": str(names.get(int(clss[i]), f"cls_{int(clss[i])}")),
                                "score": round(float(confs[i]), 3),
                                "x": max(0.0, min(1.0, x1)),
                                "y": max(0.0, min(1.0, y1)),
                                "width": max(0.01, min(1.0 - x1, x2 - x1)),
                                "height": max(0.01, min(1.0 - y1, y2 - y1)),
                            })
                self._send_json({
                    "ok": True,
                    "tracker": req_tracker,
                    "tracks": tracks,
                    "latencyMs": int((time.time() - t0) * 1000),
                })
            except Exception as exc:
                emit_log("ERR", "MOT", f"YOLO26 MOT 跟踪异常: {exc}")
                self._send_json({"ok": False, "tracks": [], "error": str(exc)}, 500)
            return

        if path == "/api/static/match":
            img_b64 = body.get("imageBase64", "")
            pos_raw = body.get("positiveBoxes") or []
            neg_raw = body.get("negativeBoxes") or []
            min_floor = float(body.get("minScoreFloor", 0.35))
            high_precision = bool(body.get("highPrecision", True))
            if not img_b64 or not pos_raw:
                self._send_json({"ok": False, "error": "缺少静态图或正样本框"}, 400)
                return
            try:
                frame = _decode_b64_bgr(img_b64)
                if frame is None:
                    self._send_json({"ok": False, "error": "图像解码失败"}, 400)
                    return

                def _to_xyxy(items):
                    out = []
                    for it in items:
                        x = max(0.0, min(1.0, float(it.get("x", 0))))
                        y = max(0.0, min(1.0, float(it.get("y", 0))))
                        w = max(0.005, min(1.0 - x, float(it.get("width", 0))))
                        h = max(0.005, min(1.0 - y, float(it.get("height", 0))))
                        out.append((x, y, x + w, y + h))
                    return out

                pos_xyxy = _to_xyxy(pos_raw)
                neg_xyxy = _to_xyxy(neg_raw)
                matcher = get_static_matcher()
                res = matcher.match(
                    frame,
                    pos_xyxy,
                    neg_xyxy,
                    min_score_floor=min_floor,
                    high_precision=high_precision,
                )
                if not res.get("ok"):
                    self._send_json(res, 400)
                    return

                # Convert x1,y1,x2,y2 back to EasyVision {x,y,width,height}
                formatted = []
                for c in res.get("candidates", []):
                    x1 = float(c["x1"])
                    y1 = float(c["y1"])
                    x2 = float(c["x2"])
                    y2 = float(c["y2"])
                    formatted.append({
                        "id": c["id"],
                        "x": x1,
                        "y": y1,
                        "width": max(0.005, x2 - x1),
                        "height": max(0.005, y2 - y1),
                        "score": c["score"],
                        "source": c.get("source", "sam2_peak"),
                        "isExemplar": bool(c.get("isExemplar", False)),
                        "polygon": c.get("polygon", []),
                    })

                emit_log(
                    "OK",
                    "STATIC",
                    f"静态图分割匹配完成: 掩码提案 {res.get('proposalCount', 0)} · 返回 {len(formatted)} (prepare {res.get('prepareMs')}ms, match {res.get('matchMs')}ms)",
                )
                self._send_json({
                    "ok": True,
                    "imageId": res.get("imageId"),
                    "candidates": formatted,
                    "exemplarPolygons": res.get("exemplarPolygons", []),
                    "proposalCount": res.get("proposalCount", 0),
                    "prepareMs": res.get("prepareMs", 0),
                    "matchMs": res.get("matchMs", 0),
                })
            except Exception as exc:
                emit_log("ERR", "STATIC", f"静态图视觉匹配失败: {exc}")
                self._send_json({"ok": False, "error": f"静态图视觉匹配失败: {exc}"}, 500)
            return

        if path == "/api/static/synthesize_distill":
            img_b64 = body.get("imageBase64", "")
            boxes_in = body.get("boxes") or []
            cname = str(body.get("className", "")).strip()
            synth_count = max(10, min(120, int(body.get("synthCount", 40))))
            auto_train = bool(body.get("autoTrain", True))
            epochs = max(5, min(60, int(body.get("epochs", 15))))
            if not img_b64 or not boxes_in or not cname:
                self._send_json({"ok": False, "error": "缺少图片、目标框或类别名称"}, 400)
                return

            try:
                import cv2
                from cutpaste_synthesizer import synthesize_cutpaste_dataset

                t0 = time.time()
                frame = _decode_b64_bgr(img_b64)
                if frame is None:
                    self._send_json({"ok": False, "error": "图像解码失败"}, 400)
                    return

                # Sample up to 6 negative/existing backgrounds from dataset for extra scene diversity
                extra_bgs = []
                meta = load_meta()
                neg_sids = [sid for sid, m in meta.items() if m.get("isNegativeSample")]
                random.shuffle(neg_sids)
                for nsid in neg_sids[:6]:
                    p = IMAGES_DIR / f"{nsid}.jpg"
                    if p.exists():
                        bg = cv2.imread(str(p))
                        if bg is not None:
                            extra_bgs.append(bg)

                synth_items = synthesize_cutpaste_dataset(
                    frame,
                    boxes_in,
                    class_name=cname,
                    count=synth_count,
                    extra_bgs=extra_bgs,
                    out_size=640,
                )
                if not synth_items:
                    self._send_json({"ok": False, "error": "未能从目标框提取有效掩码切片"}, 400)
                    return

                classes = load_classes()
                if cname not in classes:
                    classes.append(cname)
                save_classes(classes)
                cid = classes.index(cname)

                def _write_record(bgr_img, box_list):
                    ok_enc, buf = cv2.imencode(".jpg", bgr_img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                    if not ok_enc:
                        return None
                    sid = f"synth_{int(time.time())}_{uuid.uuid4().hex[:6]}"
                    (IMAGES_DIR / f"{sid}.jpg").write_bytes(buf.tobytes())
                    yl = []
                    cb = []
                    for b in box_list:
                        x = max(0.0, min(1.0, float(b["x"])))
                        y = max(0.0, min(1.0, float(b["y"])))
                        w = max(0.005, min(1.0 - x, float(b["width"])))
                        h = max(0.005, min(1.0 - y, float(b["height"])))
                        cb.append({"className": cname, "x": x, "y": y, "width": w, "height": h, "isNegative": False})
                        yl.append(f"{cid} {x + w / 2.0:.6f} {y + h / 2.0:.6f} {w:.6f} {h:.6f}")
                    (LABELS_DIR / f"{sid}.txt").write_text("\n".join(yl) + "\n", encoding="utf-8")
                    meta[sid] = {"boxes": cb, "isNegativeSample": False, "timestamp": int(time.time() * 1000)}
                    return sid

                saved_ids = []
                # 1. Save original static frame too
                orig_id = _write_record(frame, boxes_in)
                if orig_id:
                    saved_ids.append(orig_id)
                # 2. Save all Cut-Paste synthetic frames
                for s_bgr, s_boxes in synth_items:
                    sid = _write_record(s_bgr, s_boxes)
                    if sid:
                        saved_ids.append(sid)

                save_meta(meta)
                total_cnt = len(list(IMAGES_DIR.glob("*.jpg")))
                synth_ms = round((time.time() - t0) * 1000, 1)
                emit_log(
                    "OK",
                    "DISTILL",
                    f"SAM 掩码 Cut-Paste 裂变完成: [{cname}] 合成 {len(saved_ids)} 张 ({synth_ms}ms) · 样本库总计 {total_cnt}",
                )

                training_started = False
                if auto_train:
                    with state_lock:
                        busy = training_state["status"] in ("training", "exporting")
                    if not busy:
                        t = threading.Thread(
                            target=run_yolo26_training,
                            args=(epochs, 10, 640, True, "incremental"),
                            daemon=True,
                        )
                        t.start()
                        training_started = True
                        emit_log("TRAIN", "DISTILL", f"已自动触发 YOLO26n 端侧蒸馏微调 (epochs={epochs}, freeze=10)")

                self._send_json({
                    "ok": True,
                    "className": cname,
                    "synthesizedCount": len(saved_ids),
                    "sampleCount": total_cnt,
                    "synthMs": synth_ms,
                    "trainingStarted": training_started,
                })
            except Exception as exc:
                emit_log("ERR", "DISTILL", f"掩码裂变合成失败: {exc}")
                self._send_json({"ok": False, "error": f"掩码裂变合成失败: {exc}"}, 500)
            return

        if path == "/api/samples":
            img_b64 = body.get("imageBase64", "")
            boxes = body.get("boxes", [])
            is_negative_sample = bool(body.get("isNegativeSample", False))
            if not img_b64:
                self._send_json({"error": "缺少图片数据"}, 400)
                return
            if not is_negative_sample and not boxes:
                self._send_json({"error": "请至少标注 1 个框，或选择存为纯背景负样本"}, 400)
                return

            if "," in img_b64:
                img_b64 = img_b64.split(",", 1)[1]
            img_bytes = base64.b64decode(img_b64)

            classes = load_classes()
            yolo_lines = []
            cleaned_boxes = []

            for b in boxes:
                cname = str(b.get("className", "")).strip()
                if not cname:
                    continue
                is_neg_box = bool(b.get("isNegative", False))
                x = max(0.0, min(1.0, float(b.get("x", 0))))
                y = max(0.0, min(1.0, float(b.get("y", 0))))
                w = max(0.005, min(1.0 - x, float(b.get("width", 0))))
                h = max(0.005, min(1.0 - y, float(b.get("height", 0))))

                cleaned_boxes.append({
                    "className": cname,
                    "x": x,
                    "y": y,
                    "width": w,
                    "height": h,
                    "isNegative": is_neg_box,
                })

                if not is_neg_box:
                    if cname not in classes:
                        classes.append(cname)
                    cid = classes.index(cname)
                    cx = x + w / 2.0
                    cy = y + h / 2.0
                    yolo_lines.append(f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

            save_classes(classes)

            sid = f"sample_{int(time.time())}_{uuid.uuid4().hex[:6]}"
            (IMAGES_DIR / f"{sid}.jpg").write_bytes(img_bytes)
            label_text = ("\n".join(yolo_lines) + "\n") if yolo_lines else ""
            (LABELS_DIR / f"{sid}.txt").write_text(label_text, encoding="utf-8")

            meta = load_meta()
            meta[sid] = {
                "boxes": cleaned_boxes,
                "isNegativeSample": len(yolo_lines) == 0,
                "timestamp": int(time.time() * 1000),
            }
            save_meta(meta)

            total_cnt = len(list(IMAGES_DIR.glob("*.jpg")))
            box_summary = "纯背景负样本" if len(yolo_lines) == 0 else ", ".join(
                sorted({b["className"] for b in cleaned_boxes if not b.get("isNegative")})
            )
            emit_log("OK", "SAMPLE", f"入库 {sid} [{box_summary}] · 样本总数 {total_cnt}")
            self._send_json({
                "ok": True,
                "id": sid,
                "isNegativeSample": len(yolo_lines) == 0,
                "classes": classes,
                "sampleCount": total_cnt,
            })
            return

        if path == "/api/train":
            with state_lock:
                if training_state["status"] in ("training", "exporting"):
                    self._send_json({"error": "当前已有微调任务正在运行中"}, 409)
                    return
            epochs = max(5, min(100, int(body.get("epochs", 20))))
            freeze = max(0, min(20, int(body.get("freeze", 10))))
            imgsz = int(body.get("imgsz", 640))
            anti_forgetting = bool(body.get("antiForgetting", True))
            train_mode = str(body.get("trainMode", "incremental")).lower()

            t = threading.Thread(
                target=run_yolo26_training,
                args=(epochs, freeze, imgsz, anti_forgetting, train_mode),
                daemon=True,
            )
            t.start()
            emit_log(
                "TRAIN",
                "YOLO26",
                f"启动微调任务 mode={train_mode} epochs={epochs} freeze={freeze} antiForgetting={anti_forgetting}",
            )
            self._send_json({"ok": True, "message": "已启动后台 YOLO26n 微调任务"})
            return

        self._send_json({"error": "Not found"}, 404)

    def do_DELETE(self):
        parsed = urlparse(self.path)
        path = parsed.path
        if path.startswith("/api/classes/"):
            target_class = unquote(path[len("/api/classes/"):]).strip()
            if not target_class:
                self._send_json({"error": "缺少类别名称"}, 400)
                return

            classes = load_classes()
            new_classes = [c for c in classes if c != target_class]
            save_classes(new_classes)

            meta = load_meta()
            for sid, item in list(meta.items()):
                orig_boxes = item.get("boxes", [])
                kept_boxes = [b for b in orig_boxes if str(b.get("className", "")).strip() != target_class]
                yolo_lines = []
                for b in kept_boxes:
                    if b.get("isNegative"):
                        continue
                    cname = str(b.get("className", "")).strip()
                    if cname not in new_classes:
                        continue
                    cid = new_classes.index(cname)
                    x = max(0.0, min(1.0, float(b.get("x", 0))))
                    y = max(0.0, min(1.0, float(b.get("y", 0))))
                    w = max(0.005, min(1.0 - x, float(b.get("width", 0))))
                    h = max(0.005, min(1.0 - y, float(b.get("height", 0))))
                    cx = x + w / 2.0
                    cy = y + h / 2.0
                    yolo_lines.append(f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

                item["boxes"] = kept_boxes
                item["isNegativeSample"] = len(yolo_lines) == 0
                lbl_p = LABELS_DIR / f"{sid}.txt"
                if (IMAGES_DIR / f"{sid}.jpg").exists():
                    lbl_p.write_text(("\n".join(yolo_lines) + "\n") if yolo_lines else "", encoding="utf-8")

            save_meta(meta)
            emit_log("WARN", "CLASS", f"已删除类别「{target_class}」，剩余 {len(new_classes)} 类并重索引标签")
            self._send_json({
                "ok": True,
                "removedClass": target_class,
                "classes": new_classes,
                "sampleCount": len(list(IMAGES_DIR.glob("*.jpg"))),
            })
            return

        if path.startswith("/api/samples/"):
            sid = os.path.basename(path[len("/api/samples/"):])
            img_p = IMAGES_DIR / f"{sid}.jpg"
            lbl_p = LABELS_DIR / f"{sid}.txt"
            if img_p.exists():
                img_p.unlink()
            if lbl_p.exists():
                lbl_p.unlink()
            meta = load_meta()
            if sid in meta:
                del meta[sid]
                save_meta(meta)
            rem = len(list(IMAGES_DIR.glob("*.jpg")))
            emit_log("WARN", "SAMPLE", f"已删除样本 {sid} · 剩余 {rem} 张")
            self._send_json({"ok": True, "sampleCount": rem})
            return

        self._send_json({"error": "Not found"}, 404)


def main():
    port = int(os.environ.get("TRAINER_PORT", "8765"))
    server = ThreadingHTTPServer(("127.0.0.1", port), TrainerHandler)
    emit_log("INFO", "BOOT", f"YOLO26n 本地标注与微调微服务已启动: http://127.0.0.1:{port}")
    emit_log("INFO", "BOOT", f"样本库目录: {DATASET_DIR} · 当前 {len(list(IMAGES_DIR.glob('*.jpg')))} 张 / {len(load_classes())} 类")
    emit_log("OK", "BOOT", f"自定义模型目录: {CUSTOM_MODELS_DIR} · 离线 Whisper: {'就绪' if (ASR_MODEL_DIR / 'model.bin').exists() else '未下载'}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()
