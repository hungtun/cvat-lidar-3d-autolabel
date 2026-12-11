"""Turn nuImages 2D annotations into a YOLO detection or instance-segmentation dataset.

nuImages (https://www.nuscenes.org/nuimages, free for non-commercial use only) has ~93k annotated camera
keyframes. Supports two class presets:

- ``--classes 4`` (legacy default, backward-compatible):
  ``traffic_cone, barrier, construction_vehicle, trailer`` (replaces YOLO-World).
- ``--classes 10`` (unified detector replacing COCO seg + nuImages 4-cls + YOLO-World):
  ``car, truck, bus, trailer, construction_vehicle, pedestrian, motorcycle, bicycle, traffic_cone, barrier``
  (exact order of ``NUSC_DET_CLASSES`` in ``app/modules/lidar_3d/nuscenes_profile.py``).

Supports ``--mode det`` (normalized ``cls cx cy w h``) and ``--mode seg`` (normalized
``cls x1 y1 x2 y2 ...`` polygon decoded from COCO/nuImages RLE in ``object_ann.json``).

No leakage into nuScenes evaluation: ``--exclude-logs`` takes nuScenes ``log.json`` files (e.g.
``datasets/nuscenes/v1.0-mini/log.json``) and drops every nuImages image recorded in one of those drives.

Night oversampling: ``nuImages`` ``log.json`` has no ``description`` field (only ``token, logfile, vehicle,
date_captured, location``). Night images are detected from the local hour inside ``logfile``
(e.g. ``n015-2018-11-21-19-38-26+0800`` -> hour 19) and optionally image brightness (``--night-v-thresh``).
Oversampling repeats entries inside ``train.txt`` (never duplicating images or touching ``val``).

Expected layout (extract metadata and samples onto fast **local SSD** — e.g. ``/content/nuimages`` on Colab,
NOT Google Drive FUSE — sweeps are not needed)::

    <root>/samples/CAM_*/...jpg
    <root>/v1.0-train/{category,log,object_ann,sample,sample_data}.json
    <root>/v1.0-val/...

Usage (10-class segmentation with 2x night oversampling)::

    python scripts/nuimages_to_yolo.py --root /content/nuimages --out /content/nuimages_10cls_seg \
        --classes 10 --mode seg --night-oversample 2 --neg-frac 0.10 --debug-vis 16 \
        --exclude-logs datasets/nuscenes/v1.0-mini/log.json
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import random
import re
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

# Legacy 4-class preset (kept as module defaults for backward compatibility).
CLASSES: Tuple[str, ...] = ("traffic_cone", "barrier", "construction_vehicle", "trailer")
NUIMAGES_TO_CLASS: Dict[str, int] = {
    "movable_object.trafficcone": 0,
    "movable_object.barrier": 1,
    "vehicle.construction": 2,
    "vehicle.trailer": 3,
}

# Unified 10-class preset matching app.modules.lidar_3d.nuscenes_profile.NUSC_DET_CLASSES.
CLASSES_10: Tuple[str, ...] = (
    "car",
    "truck",
    "bus",
    "trailer",
    "construction_vehicle",
    "pedestrian",
    "motorcycle",
    "bicycle",
    "traffic_cone",
    "barrier",
)
NUIMAGES_TO_CLASS_10: Dict[str, int] = {
    "vehicle.car": 0,
    "vehicle.truck": 1,
    "vehicle.bus.bendy": 2,
    "vehicle.bus.rigid": 2,
    "vehicle.trailer": 3,
    "vehicle.construction": 4,
    "human.pedestrian.adult": 5,
    "human.pedestrian.child": 5,
    "human.pedestrian.construction_worker": 5,
    "human.pedestrian.police_officer": 5,
    "vehicle.motorcycle": 6,
    "vehicle.bicycle": 7,
    "movable_object.trafficcone": 8,
    "movable_object.barrier": 9,
}

MIN_BOX_PX = 2.0
_LOGFILE_TIME_RE = re.compile(r"\d{4}-\d{2}-\d{2}-(\d{2})-(\d{2})-(\d{2})")

try:
    from pycocotools import mask as _coco_mask_utils  # type: ignore[import-not-found]
except Exception:
    _coco_mask_utils = None


def class_preset(num_classes: int) -> Tuple[Tuple[str, ...], Dict[str, int]]:
    """Return ``(classes, category_name_to_id)`` for preset 4 or 10."""
    if num_classes == 4:
        return CLASSES, NUIMAGES_TO_CLASS
    if num_classes == 10:
        return CLASSES_10, NUIMAGES_TO_CLASS_10
    raise ValueError(f"Unsupported --classes={num_classes}; choose 4 or 10.")


def iter_json_array(path: Path, chunk_bytes: int = 1 << 22) -> Iterator[dict]:
    """Yield the objects of a top-level JSON array one by one, in O(N) time using a read cursor."""
    decoder = json.JSONDecoder()
    buf = ""
    pos = 0
    started = False
    ws = " \t\r\n,"
    with open(path, "r", encoding="utf-8") as fh:
        eof = False
        while True:
            if not eof and (len(buf) - pos) < chunk_bytes:
                if pos > 0:
                    buf = buf[pos:]
                    pos = 0
                more = fh.read(chunk_bytes)
                eof = more == ""
                buf += more
            n = len(buf)
            while pos < n and buf[pos] in ws:
                pos += 1
            if not started:
                if pos < n and buf[pos] == "[":
                    started = True
                    pos += 1
                    continue
                if eof:
                    raise ValueError(f"{path} is not a JSON array")
                buf = buf[pos:]
                pos = 0
                continue
            if pos < n and buf[pos] == "]":
                return
            if pos >= n:
                if eof:
                    return
                buf = ""
                pos = 0
                continue
            try:
                obj, pos = decoder.raw_decode(buf, pos)
            except json.JSONDecodeError:
                if eof:
                    raise
                if pos > 0:
                    buf = buf[pos:]
                    pos = 0
                more = fh.read(chunk_bytes)
                eof = more == ""
                buf += more
                continue
            yield obj


def parse_logfile_local_hour(logfile: str) -> Optional[int]:
    """Extract the local hour ``[0..23]`` from a nuScenes/nuImages ``logfile`` string."""
    m = _LOGFILE_TIME_RE.search(str(logfile))
    if not m:
        return None
    hour = int(m.group(1))
    return hour if 0 <= hour <= 23 else None


def is_night_logfile(logfile: str, start_hour: int = 18, end_hour: int = 6) -> bool:
    """Return True when the logfile's local hour falls in the night window."""
    h = parse_logfile_local_hour(logfile)
    if h is None:
        return False
    if start_hour > end_hour:
        return h >= start_hour or h < end_hour
    return start_hour <= h < end_hour


def image_mean_value(path: Path) -> Optional[float]:
    """Return mean HSV V channel ``[0..255]`` on a fast downsampled read, or None if unreadable."""
    img = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_4)
    if img is None or img.size == 0:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        return None
    # V channel in HSV equals max(B, G, R) per pixel — avoids full color conversion overhead.
    return float(img.max(axis=2).mean())


def _rle_fr_string_pure(raw: bytes) -> Optional[List[int]]:
    """Decode COCO compressed RLE bytes (``rleFrString`` from COCO ``maskApi.c``) in pure Python."""
    cnts: List[int] = []
    n = len(raw)
    p = 0
    while p < n:
        x = 0
        k = 0
        more = 1
        while more:
            if p >= n:
                return None
            c = raw[p] - 48
            if c < 0 or c > 63:
                return None
            x |= (c & 0x1F) << (5 * k)
            more = c & 0x20
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(cnts) > 2:
            x += cnts[-2]
        if x < 0:
            return None
        cnts.append(x)
    return cnts


def _counts_to_mask(cnts: Sequence[int], h: int, w: int) -> Optional[np.ndarray]:
    """Expand uncompressed Fortran-order COCO RLE counts into a ``(h, w)`` uint8 binary mask."""
    total = h * w
    arr = np.asarray(cnts, dtype=np.int64)
    if arr.size == 0 or int(arr.sum()) != total or bool(np.any(arr < 0)):
        return None
    vals = (np.arange(arr.size, dtype=np.uint8) & 1)
    flat = np.repeat(vals, arr)
    return np.ascontiguousarray(flat.reshape((h, w), order="F"))


def _decode_compressed_rle_bytes(raw: bytes, h: int, w: int) -> Optional[np.ndarray]:
    """Decode compressed COCO RLE bytes using ``pycocotools`` if available, else pure NumPy."""
    if _coco_mask_utils is not None and raw:
        try:
            arr = np.frombuffer(raw, dtype=np.uint8)
            if int(arr.min()) >= 48 and int(arr.max()) <= 111:
                m = _coco_mask_utils.decode({"size": [h, w], "counts": raw})
                if m is not None and m.shape == (h, w):
                    return m if m.dtype == np.uint8 else m.astype(np.uint8)
        except Exception:
            pass
    cnts = _rle_fr_string_pure(raw)
    if cnts is None:
        return None
    return _counts_to_mask(cnts, h, w)


def decode_nuimages_mask(mask: Optional[Dict[str, Any]]) -> Optional[np.ndarray]:
    """Decode a nuImages/COCO RLE dict into a contiguous ``(H, W)`` uint8 ``{0, 1}`` mask.

    Handles:
    - nuImages ``object_ann.json`` (base64-encoded compressed COCO RLE string, optional zlib)
    - raw COCO compressed RLE bytes or ASCII string
    - uncompressed COCO RLE list of ints
    """
    if not isinstance(mask, dict):
        return None
    size = mask.get("size")
    counts = mask.get("counts")
    if not size or len(size) != 2 or counts is None:
        return None
    h, w = int(size[0]), int(size[1])
    if h <= 0 or w <= 0:
        return None

    if isinstance(counts, list):
        return _counts_to_mask(counts, h, w)

    if isinstance(counts, bytes):
        candidates: List[bytes] = [counts]
        try:
            b64 = base64.b64decode(counts, validate=True)
            if b64:
                candidates.append(b64)
        except Exception:
            pass
    elif isinstance(counts, str):
        candidates = []
        # nuImages stores base64-encoded COCO RLE bytes in object_ann.json; try base64 first.
        try:
            b64 = base64.b64decode(counts.encode("ascii"), validate=True)
            if b64:
                if len(b64) >= 2 and b64[0] == 0x78 and b64[1] in (0x01, 0x5E, 0x9C, 0xDA):
                    try:
                        candidates.append(zlib.decompress(b64))
                    except Exception:
                        pass
                candidates.append(b64)
        except Exception:
            pass
        try:
            candidates.append(counts.encode("ascii"))
        except UnicodeEncodeError:
            pass
    else:
        return None

    for raw in candidates:
        if not raw:
            continue
        arr = np.frombuffer(raw, dtype=np.uint8)
        if int(arr.min()) < 48 or int(arr.max()) > 111:
            continue
        # Fast C path for real-sized masks when pycocotools is installed; short strings fall through
        # to exact run-sum validation to avoid base64-vs-raw ambiguity on tiny synthetic fixtures.
        if _coco_mask_utils is not None and (len(candidates) == 1 or len(raw) >= 16):
            dec = _decode_compressed_rle_bytes(raw, h, w)
            if dec is not None:
                return dec
        cnts = _rle_fr_string_pure(raw)
        if cnts is not None and sum(cnts) == h * w:
            if _coco_mask_utils is not None:
                dec = _decode_compressed_rle_bytes(raw, h, w)
                if dec is not None:
                    return dec
            return _counts_to_mask(cnts, h, w)
    return None


def _min_pair_indices(a: np.ndarray, b: np.ndarray) -> Tuple[int, int]:
    """Find vertex indices ``(ia, ib)`` minimizing squared Euclidean distance between two polygons."""
    diff = a[:, None, :] - b[None, :, :]
    d2 = (diff * diff).sum(axis=2)
    flat_idx = int(np.argmin(d2))
    return divmod(flat_idx, b.shape[0])


def _merge_contours(contours: List[np.ndarray]) -> np.ndarray:
    """Bridge disconnected contours into a single closed YOLO-Seg polygon (closest-vertex stitch)."""
    merged = contours[0].astype(np.float32)
    for seg in contours[1:]:
        s = seg.astype(np.float32)
        ia, ib = _min_pair_indices(merged, s)
        s_rot = np.roll(s, -ib, axis=0)
        # Walk merged up to ia, jump to s_rot[0], loop around s_rot back to s_rot[0], return to merged[ia:].
        merged = np.concatenate(
            [merged[: ia + 1], s_rot, s_rot[:1], merged[ia:]],
            axis=0,
        )
    return merged


def _simplify_contour(c: np.ndarray, eps_frac: float, max_points: int) -> np.ndarray:
    """Run ``cv2.approxPolyDP`` and gently tighten epsilon if vertex count exceeds ``max_points``."""
    perim = float(cv2.arcLength(c, True))
    if perim <= 0.0:
        return c.reshape(-1, 2)
    frac = max(0.0, float(eps_frac))
    pts = cv2.approxPolyDP(c, frac * perim, True).reshape(-1, 2) if frac > 0.0 else c.reshape(-1, 2)
    while max_points >= 8 and len(pts) > max_points and frac < 0.05:
        frac = max(frac * 1.4, 0.002)
        pts = cv2.approxPolyDP(c, frac * perim, True).reshape(-1, 2)
    return pts


def mask_to_polygon(
    mask: np.ndarray,
    *,
    bbox: Optional[Sequence[float]] = None,
    min_contour_area: float = 12.0,
    secondary_area_ratio: float = 0.15,
    merge_multi_contour: bool = True,
    eps_frac: float = 0.0025,
    max_points: int = 128,
) -> Optional[np.ndarray]:
    """Convert a binary ``(H, W)`` mask into a single ``(N, 2)`` float32 pixel polygon or None.

    When ``bbox=[x1, y1, x2, y2]`` is given, crops the mask to the padded bbox before calling
    ``cv2.findContours`` (typically 30-150x faster on 1600x900 images) and shifts coordinates back.
    """
    if mask is None or mask.ndim != 2 or mask.size == 0:
        return None
    h_img, w_img = mask.shape[:2]
    ox, oy = 0, 0
    roi = mask
    if bbox is not None and len(bbox) >= 4:
        x1 = max(0, int(bbox[0]) - 2)
        y1 = max(0, int(bbox[1]) - 2)
        x2 = min(w_img, int(bbox[2]) + 3)
        y2 = min(h_img, int(bbox[3]) + 3)
        if x2 > x1 and y2 > y1:
            sub = mask[y1:y2, x1:x2]
            if sub.any():
                roi = sub
                ox, oy = x1, y1
    u8 = np.ascontiguousarray(roi if roi.dtype == np.uint8 else (roi > 0).astype(np.uint8))
    contours, _hier = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    scored: List[Tuple[float, np.ndarray]] = []
    for c in contours:
        if len(c) < 3:
            continue
        area = float(cv2.contourArea(c))
        if area >= min_contour_area:
            scored.append((area, c))
    if not scored:
        return None
    scored.sort(key=lambda t: t[0], reverse=True)
    best_area = scored[0][0]

    kept_polys: List[np.ndarray] = []
    per_contour_cap = max_points if not merge_multi_contour else max(16, max_points // min(len(scored), 4))
    for idx, (area, c) in enumerate(scored):
        if idx > 0 and (not merge_multi_contour or area < secondary_area_ratio * best_area):
            continue
        simp = _simplify_contour(c, eps_frac=eps_frac, max_points=per_contour_cap)
        if len(simp) >= 3:
            kept_polys.append(simp)
        if len(kept_polys) >= 4:
            break
    if not kept_polys:
        return None
    poly = kept_polys[0].astype(np.float32) if len(kept_polys) == 1 else _merge_contours(kept_polys)
    if len(poly) < 3:
        return None
    if ox or oy:
        poly = poly.copy()
        poly[:, 0] += float(ox)
        poly[:, 1] += float(oy)
    return poly


def _process_seg_chunk(
    args: Tuple[
        List[Tuple[str, int, int, int, List[float], Optional[Dict[str, Any]]]],
        float,
        bool,
        float,
        int,
        bool,
    ]
) -> Tuple[List[Tuple[str, str]], int, int, int]:
    """Worker helper converting a chunk of seg annotations to YOLO polygon lines."""
    chunk, min_contour_area, merge_multi_contour, mask_eps_frac, mask_max_points, bbox_fallback = args
    out_pairs: List[Tuple[str, str]] = []
    n_dec = 0
    n_fb = 0
    n_drop = 0
    for sd_tok, cls_id, w, h, bbox, mask_dict in chunk:
        raw_mask = decode_nuimages_mask(mask_dict)
        poly = (
            mask_to_polygon(
                raw_mask,
                bbox=bbox,
                min_contour_area=min_contour_area,
                merge_multi_contour=merge_multi_contour,
                eps_frac=mask_eps_frac,
                max_points=mask_max_points,
            )
            if raw_mask is not None
            else None
        )
        if poly is not None:
            line = yolo_seg_line(cls_id, poly, w, h)
            if line:
                n_dec += 1
                out_pairs.append((sd_tok, line))
                continue
        if bbox_fallback:
            line = bbox_to_seg_line(cls_id, bbox, w, h)
            if line:
                n_fb += 1
                out_pairs.append((sd_tok, line))
                continue
        n_drop += 1
    return out_pairs, n_dec, n_fb, n_drop


def yolo_line(cls_id: int, bbox: List[float], width: int, height: int) -> str:
    """Format one YOLO detection label line ``cls cx cy w h`` (normalized)."""
    x1, y1, x2, y2 = (float(v) for v in bbox[:4])
    x1, x2 = max(0.0, min(x1, width)), max(0.0, min(x2, width))
    y1, y2 = max(0.0, min(y1, height)), max(0.0, min(y2, height))
    if x2 - x1 < MIN_BOX_PX or y2 - y1 < MIN_BOX_PX:
        return ""
    return (
        f"{cls_id} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
        f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}"
    )


def yolo_seg_line(cls_id: int, poly: np.ndarray, width: int, height: int) -> str:
    """Format one YOLO segmentation label line ``cls x1 y1 x2 y2 ...`` (normalized to ``[0, 1]``)."""
    if poly is None or len(poly) < 3 or width <= 0 or height <= 0:
        return ""
    pts = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
    xs = np.clip(pts[:, 0] / float(width), 0.0, 1.0)
    ys = np.clip(pts[:, 1] / float(height), 0.0, 1.0)
    if (xs.max() - xs.min()) * width < MIN_BOX_PX or (ys.max() - ys.min()) * height < MIN_BOX_PX:
        return ""
    coords = " ".join(f"{x:.6f} {y:.6f}" for x, y in zip(xs, ys))
    return f"{cls_id} {coords}"


def bbox_to_seg_line(cls_id: int, bbox: List[float], width: int, height: int) -> str:
    """Convert an ``[x1, y1, x2, y2]`` pixel box to a 4-corner YOLO-Seg polygon fallback line."""
    x1, y1, x2, y2 = (float(v) for v in bbox[:4])
    x1, x2 = max(0.0, min(x1, width)), max(0.0, min(x2, width))
    y1, y2 = max(0.0, min(y1, height)), max(0.0, min(y2, height))
    if x2 - x1 < MIN_BOX_PX or y2 - y1 < MIN_BOX_PX:
        return ""
    rect = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
    return yolo_seg_line(cls_id, rect, width, height)


def _render_debug_vis(img_path: Path, lines: List[str], classes: Sequence[str], mode: str, out_path: Path) -> bool:
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        return False
    h, w = img.shape[:2]
    palette = [
        (0, 200, 255), (0, 140, 255), (255, 180, 0), (200, 0, 255), (0, 255, 180),
        (80, 255, 80), (255, 80, 180), (255, 255, 60), (0, 90, 255), (60, 60, 255),
    ]
    overlay = img.copy()
    for ln in lines:
        parts = ln.split()
        if len(parts) < 5:
            continue
        cid = int(parts[0])
        color = palette[cid % len(palette)]
        label = classes[cid] if 0 <= cid < len(classes) else str(cid)
        if mode == "seg" and len(parts) >= 7:
            coords = np.asarray([float(v) for v in parts[1:]], dtype=np.float32).reshape(-1, 2)
            pts = np.stack([coords[:, 0] * w, coords[:, 1] * h], axis=1).round().astype(np.int32)
            cv2.fillPoly(overlay, [pts], color)
            cv2.polylines(img, [pts], True, color, 2)
            tx, ty = int(pts[:, 0].min()), max(14, int(pts[:, 1].min()) - 4)
        else:
            cx, cy, bw, bh = (float(v) for v in parts[1:5])
            x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
            x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            tx, ty = x1, max(14, y1 - 4)
        cv2.putText(img, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    blended = cv2.addWeighted(overlay, 0.25, img, 0.75, 0.0) if mode == "seg" else img
    out_path.parent.mkdir(parents=True, exist_ok=True)
    return bool(cv2.imwrite(str(out_path), blended))


def _merge_extra_barrier_dir(
    extra_dir: Path,
    img_dir: Path,
    lbl_dir: Path,
    barrier_cls_id: int,
    mode: str,
    train_rel_entries: List[str],
) -> int:
    """Append custom barrier-labeled images from a YOLO folder (``images/`` & ``labels/``) into train."""
    src_imgs = extra_dir / "images"
    src_lbls = extra_dir / "labels"
    if not src_imgs.is_dir() or not src_lbls.is_dir():
        raise FileNotFoundError(f"Expected images/ and labels/ inside --extra-barrier-dir={extra_dir}")
    added = 0
    for img_path in sorted(src_imgs.iterdir()):
        if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
            continue
        lbl_path = src_lbls / f"{img_path.stem}.txt"
        if not lbl_path.is_file():
            continue
        out_lines: List[str] = []
        for raw in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = raw.strip().split()
            if len(parts) < 5:
                continue
            if mode == "det":
                if len(parts) == 5:
                    out_lines.append(f"{barrier_cls_id} " + " ".join(parts[1:5]))
                else:
                    coords = np.asarray([float(v) for v in parts[1:]], dtype=np.float64).reshape(-1, 2)
                    x1, y1 = float(coords[:, 0].min()), float(coords[:, 1].min())
                    x2, y2 = float(coords[:, 0].max()), float(coords[:, 1].max())
                    out_lines.append(f"{barrier_cls_id} {(x1+x2)/2:.6f} {(y1+y2)/2:.6f} {x2-x1:.6f} {y2-y1:.6f}")
            else:
                if len(parts) >= 7:
                    out_lines.append(f"{barrier_cls_id} " + " ".join(parts[1:]))
                else:
                    cx, cy, bw, bh = (float(v) for v in parts[1:5])
                    x1, x2 = max(0.0, cx - bw / 2), min(1.0, cx + bw / 2)
                    y1, y2 = max(0.0, cy - bh / 2), min(1.0, cy + bh / 2)
                    out_lines.append(
                        f"{barrier_cls_id} {x1:.6f} {y1:.6f} {x2:.6f} {y1:.6f} "
                        f"{x2:.6f} {y2:.6f} {x1:.6f} {y2:.6f}"
                    )
        dst_name = f"extra_barrier_{img_path.name}"
        dst_img = img_dir / dst_name
        if not dst_img.exists():
            os.symlink(img_path.resolve(), dst_img)
        (lbl_dir / f"{Path(dst_name).stem}.txt").write_text(
            "\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8"
        )
        train_rel_entries.append(f"./images/train/{dst_name}")
        added += 1
    return added


def load_logfiles(paths: Iterable[Path]) -> Set[str]:
    """Log file names (one per recorded drive) of nuScenes / nuImages ``log.json`` tables."""
    names: Set[str] = set()
    for p in paths:
        names.update(str(r["logfile"]) for r in json.loads(Path(p).read_text(encoding="utf-8")))
    return names


def convert_split(
    root: Path,
    out: Path,
    split: str,
    neg_frac: float,
    rng: random.Random,
    exclude_logs: Set[str] = frozenset(),
    *,
    mode: str = "det",
    num_classes: int = 4,
    night_oversample: int = 1,
    night_start_hour: int = 18,
    night_end_hour: int = 6,
    night_v_thresh: float = 0.0,
    merge_multi_contour: bool = True,
    mask_eps_frac: float = 0.0025,
    mask_max_points: int = 128,
    min_contour_area: float = 12.0,
    bbox_fallback_in_seg: bool = True,
    debug_vis: int = 0,
    extra_barrier_dir: Optional[Path] = None,
    workers: int = 1,
) -> Dict[str, int]:
    """Convert one nuImages split (``train`` or ``val``) into YOLO ``images/`` & ``labels/``."""
    t_split = time.perf_counter()
    if mode not in ("det", "seg"):
        raise ValueError(f"Unsupported mode={mode!r}; choose 'det' or 'seg'.")
    classes, name_to_cls = class_preset(num_classes)
    tables = root / f"v1.0-{split}"
    cat_cls = {
        c["token"]: name_to_cls[c["name"]]
        for c in json.loads((tables / "category.json").read_text(encoding="utf-8"))
        if c["name"] in name_to_cls
    }

    log_rows = json.loads((tables / "log.json").read_text(encoding="utf-8"))
    log_by_token = {str(r["token"]): str(r["logfile"]) for r in log_rows}
    banned_logs = {tok for tok, lf in log_by_token.items() if lf in exclude_logs} if exclude_logs else set()
    night_logs = {tok for tok, lf in log_by_token.items() if is_night_logfile(lf, night_start_hour, night_end_hour)}

    banned_samples: Set[str] = set()
    night_samples: Set[str] = set()
    sample_path = tables / "sample.json"
    if sample_path.is_file():
        for r in iter_json_array(sample_path):
            lt = str(r.get("log_token", ""))
            st = str(r["token"])
            if lt in banned_logs:
                banned_samples.add(st)
            if lt in night_logs:
                night_samples.add(st)

    keyframes: Dict[str, Tuple[str, int, int, bool]] = {}
    excluded = 0
    for sd in iter_json_array(tables / "sample_data.json"):
        if sd.get("is_key_frame"):
            st = str(sd.get("sample_token", ""))
            if st in banned_samples:
                excluded += 1
                continue
            keyframes[sd["token"]] = (
                sd["filename"],
                int(sd["width"]),
                int(sd["height"]),
                st in night_samples,
            )

    lines: Dict[str, List[str]] = {}
    mask_decoded = 0
    mask_fallback_box = 0
    mask_dropped = 0
    n_workers = (min(12, os.cpu_count() or 1) if workers <= 0 else int(workers))

    if mode == "det":
        for ann in iter_json_array(tables / "object_ann.json"):
            cls_id = cat_cls.get(ann["category_token"])
            if cls_id is None or ann["sample_data_token"] not in keyframes:
                continue
            _fn, w, h, _is_night = keyframes[ann["sample_data_token"]]
            line = yolo_line(cls_id, ann["bbox"], w, h)
            if line:
                lines.setdefault(ann["sample_data_token"], []).append(line)
    else:
        seg_jobs: List[Tuple[str, int, int, int, List[float], Optional[Dict[str, Any]]]] = []
        for ann in iter_json_array(tables / "object_ann.json"):
            cls_id = cat_cls.get(ann["category_token"])
            if cls_id is None or ann["sample_data_token"] not in keyframes:
                continue
            _fn, w, h, _is_night = keyframes[ann["sample_data_token"]]
            seg_jobs.append((ann["sample_data_token"], cls_id, w, h, ann["bbox"], ann.get("mask")))
        if len(seg_jobs) >= 2000:
            print(
                f"[{split}] loaded {len(seg_jobs):,} seg annotations in {time.perf_counter() - t_split:.1f}s "
                f"(workers={n_workers})...",
                flush=True,
            )

        chunk_size = 2048
        chunks = [
            (
                seg_jobs[i : i + chunk_size],
                min_contour_area,
                merge_multi_contour,
                mask_eps_frac,
                mask_max_points,
                bbox_fallback_in_seg,
            )
            for i in range(0, len(seg_jobs), chunk_size)
        ]
        done_anns = 0
        next_log = 100_000
        if n_workers > 1 and len(chunks) >= 2:
            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                for out_pairs, n_dec, n_fb, n_drop in pool.map(_process_seg_chunk, chunks):
                    mask_decoded += n_dec
                    mask_fallback_box += n_fb
                    mask_dropped += n_drop
                    for sd_tok, ln in out_pairs:
                        lines.setdefault(sd_tok, []).append(ln)
                    done_anns += n_dec + n_fb + n_drop
                    if done_anns >= next_log:
                        print(
                            f"[{split}] masks converted: {done_anns:,}/{len(seg_jobs):,} "
                            f"({time.perf_counter() - t_split:.1f}s)",
                            flush=True,
                        )
                        next_log += 100_000
        else:
            for ch in chunks:
                out_pairs, n_dec, n_fb, n_drop = _process_seg_chunk(ch)
                mask_decoded += n_dec
                mask_fallback_box += n_fb
                mask_dropped += n_drop
                for sd_tok, ln in out_pairs:
                    lines.setdefault(sd_tok, []).append(ln)
                done_anns += n_dec + n_fb + n_drop
                if done_anns >= next_log:
                    print(
                        f"[{split}] masks converted: {done_anns:,}/{len(seg_jobs):,} "
                        f"({time.perf_counter() - t_split:.1f}s)",
                        flush=True,
                    )
                    next_log += 100_000

    img_dir, lbl_dir = out / "images" / split, out / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    stats: Dict[str, int] = {
        "images": 0,
        "with_objects": 0,
        "negatives": 0,
        "missing_files": 0,
        "excluded_by_log": excluded,
        "night_images": 0,
        "night_by_brightness": 0,
        "list_entries": 0,
        "mask_decoded": mask_decoded,
        "mask_fallback_box": mask_fallback_box,
        "mask_dropped": mask_dropped,
        "debug_vis_written": 0,
        "extra_barrier_images": 0,
    }
    stats.update({c: 0 for c in classes})

    effective_oversample = max(1, int(night_oversample)) if split == "train" else 1
    list_entries: List[str] = []
    vis_dir = out / "debug_vis" / split

    for token, (filename, _w, _h, is_night_log) in sorted(keyframes.items(), key=lambda kv: kv[1][0]):
        objs = lines.get(token, [])
        if not objs and rng.random() >= neg_frac:
            continue
        src = root / filename
        if not src.is_file():
            stats["missing_files"] += 1
            continue
        name = Path(filename).name
        dst = img_dir / name
        if not dst.exists():
            os.symlink(src.resolve(), dst)
        (lbl_dir / (Path(name).stem + ".txt")).write_text("\n".join(objs) + ("\n" if objs else ""), encoding="utf-8")

        is_night = is_night_log
        if not is_night and night_v_thresh > 0.0:
            mv = image_mean_value(src)
            if mv is not None and mv <= night_v_thresh:
                is_night = True
                stats["night_by_brightness"] += 1
        if is_night:
            stats["night_images"] += 1

        rel_entry = f"./images/{split}/{name}"
        reps = effective_oversample if is_night else 1
        list_entries.extend([rel_entry] * reps)

        if debug_vis > 0 and objs and stats["debug_vis_written"] < debug_vis:
            if _render_debug_vis(src, objs, classes, mode, vis_dir / name):
                stats["debug_vis_written"] += 1

        stats["images"] += 1
        stats["with_objects" if objs else "negatives"] += 1
        for ln in objs:
            stats[classes[int(ln.split()[0])]] += 1

    if extra_barrier_dir is not None and split == "train" and "barrier" in classes:
        stats["extra_barrier_images"] = _merge_extra_barrier_dir(
            extra_barrier_dir, img_dir, lbl_dir, classes.index("barrier"), mode, list_entries
        )

    stats["list_entries"] = len(list_entries)
    if effective_oversample > 1 or extra_barrier_dir is not None:
        (out / f"{split}.txt").write_text("\n".join(list_entries) + ("\n" if list_entries else ""), encoding="utf-8")
    return stats


def write_data_yaml(out: Path, classes: Sequence[str], *, use_train_list: bool = False) -> Path:
    """Write Ultralytics ``data.yaml`` referencing ``train.txt`` when oversampled else ``images/train``."""
    train_ref = "train.txt" if use_train_list and (out / "train.txt").is_file() else "images/train"
    yaml_path = out / "data.yaml"
    yaml_path.write_text(
        f"path: {out.resolve()}\ntrain: {train_ref}\nval: images/val\nnames:\n"
        + "".join(f"  {i}: {c}\n" for i, c in enumerate(classes)),
        encoding="utf-8",
    )
    return yaml_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", required=True, type=Path, help="nuImages folder (samples/, v1.0-*/)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--mode", choices=["det", "seg"], default="det", help="bbox detection or polygon segmentation")
    ap.add_argument("--classes", type=int, choices=[4, 10], default=4, help="4 (legacy) or 10 (full nuScenes)")
    ap.add_argument("--neg-frac", type=float, default=0.1, help="share of images without any class to keep")
    ap.add_argument("--exclude-logs", nargs="*", type=Path, default=[], help="nuScenes log.json files to keep out")
    ap.add_argument("--night-oversample", type=int, default=1, help="repeat factor for night images in train.txt")
    ap.add_argument("--night-start-hour", type=int, default=18, help="local hour where night starts (inclusive)")
    ap.add_argument("--night-end-hour", type=int, default=6, help="local hour where night ends (exclusive)")
    ap.add_argument(
        "--night-v-thresh",
        type=float,
        default=0.0,
        help="if > 0, also treat images with mean HSV V <= thresh as dark/night (reads downsampled JPG)",
    )
    ap.add_argument("--no-merge-contours", action="store_true", help="keep only largest contour per occluded mask")
    ap.add_argument("--mask-eps-frac", type=float, default=0.0025, help="approxPolyDP epsilon fraction of perimeter")
    ap.add_argument("--mask-max-points", type=int, default=128, help="soft cap on vertices per contour")
    ap.add_argument("--min-contour-area", type=float, default=12.0, help="drop mask contours below this pixel^2 area")
    ap.add_argument("--no-bbox-fallback", action="store_true", help="drop seg annotations missing a valid RLE mask")
    ap.add_argument("--debug-vis", type=int, default=0, help="save N overlay preview JPGs per split for QC")
    ap.add_argument("--extra-barrier-dir", type=Path, default=None, help="optional YOLO barrier folder merged to train")
    ap.add_argument("--workers", type=int, default=0, help="CPU workers for seg RLE->polygon (0 = auto, up to 12)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    classes, _ = class_preset(args.classes)
    exclude = load_logfiles(args.exclude_logs)
    print(f"preset={args.classes}cls mode={args.mode} excluding={len(exclude)} logs "
          f"pycocotools={_coco_mask_utils is not None}", flush=True)
    all_stats: Dict[str, Dict[str, int]] = {}
    for split in args.splits:
        st = convert_split(
            args.root,
            args.out,
            split,
            args.neg_frac,
            rng,
            exclude,
            mode=args.mode,
            num_classes=args.classes,
            night_oversample=args.night_oversample,
            night_start_hour=args.night_start_hour,
            night_end_hour=args.night_end_hour,
            night_v_thresh=args.night_v_thresh,
            merge_multi_contour=not args.no_merge_contours,
            mask_eps_frac=args.mask_eps_frac,
            mask_max_points=args.mask_max_points,
            min_contour_area=args.min_contour_area,
            bbox_fallback_in_seg=not args.no_bbox_fallback,
            debug_vis=args.debug_vis,
            extra_barrier_dir=args.extra_barrier_dir,
            workers=args.workers,
        )
        all_stats[split] = st
        print(split, st, flush=True)
    yaml_path = write_data_yaml(
        args.out, classes, use_train_list=(args.night_oversample > 1 or args.extra_barrier_dir is not None)
    )
    (args.out / "convert_stats.json").write_text(json.dumps(all_stats, indent=2), encoding="utf-8")
    print(f"wrote {yaml_path}", flush=True)


if __name__ == "__main__":
    main()
