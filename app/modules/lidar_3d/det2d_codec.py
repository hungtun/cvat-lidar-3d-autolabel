"""Version-safe JSON.gz wire codec for ``Det2D`` batches (no ``pickle`` across runtimes).

Avoids ``numpy._core`` vs ``numpy.core`` unpickling errors when transferring 2D detections between
Colab GPUs (e.g. Python 3.13 / NumPy 2.4), local macOS ``.venv`` (NumPy 2.5), Docker sidecars
(Python 3.11), and enterprise GPU microservices.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from app.modules.lidar_3d.nuscenes_detector2d import Det2D

WIRE_SCHEMA = "vf_det2d_v1"


def encode_det2d(det: Det2D, *, coord_decimals: int = 1, score_decimals: int = 4) -> Dict[str, Any]:
    """Serialize one ``Det2D`` into a compact JSON-safe dict."""
    x1, y1, x2, y2 = det.box2d
    row: Dict[str, Any] = {
        "c": str(det.cls_type),
        "b": [
            round(float(x1), coord_decimals),
            round(float(y1), coord_decimals),
            round(float(x2), coord_decimals),
            round(float(y2), coord_decimals),
        ],
        "s": round(float(det.confidence), score_decimals),
        "br": str(det.branch or "seg"),
    }
    if det.mask_poly is not None:
        pts = np.asarray(det.mask_poly, dtype=np.float32).reshape(-1, 2)
        if len(pts) >= 3:
            row["m"] = [round(float(v), coord_decimals) for v in pts.ravel().tolist()]
    if det.keypoints is not None:
        kp = np.asarray(det.keypoints, dtype=np.float32).reshape(-1, 3)
        if kp.shape == (17, 3):
            flat: List[float] = []
            for x, y, sc in kp.tolist():
                flat.append(round(float(x), coord_decimals))
                flat.append(round(float(y), coord_decimals))
                flat.append(round(float(sc), score_decimals))
            row["k"] = flat
    return row


def decode_det2d(row: Mapping[str, Any]) -> Det2D:
    """Deserialize one compact dict back into a ``Det2D`` instance."""
    b = row["b"]
    poly: Optional[np.ndarray] = None
    raw_m = row.get("m")
    if raw_m and len(raw_m) >= 6 and len(raw_m) % 2 == 0:
        poly = np.asarray(raw_m, dtype=np.float32).reshape(-1, 2)
    kpts: Optional[np.ndarray] = None
    raw_k = row.get("k")
    if raw_k and len(raw_k) == 51:
        kpts = np.asarray(raw_k, dtype=np.float32).reshape(17, 3)
    return Det2D(
        cls_type=str(row["c"]),
        box2d=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
        confidence=float(row["s"]),
        mask_poly=poly,
        keypoints=kpts,
        branch=str(row.get("br") or "seg"),
    )


def dumps_det2d_payload(
    items: Mapping[str, Sequence[Det2D]],
    *,
    version: str,
    meta: Optional[Mapping[str, Any]] = None,
    compresslevel: int = 5,
) -> bytes:
    """Encode ``{image_key: [Det2D, ...]}`` to gzip-compressed UTF-8 JSON bytes."""
    payload = {
        "schema": WIRE_SCHEMA,
        "version": str(version),
        "meta": dict(meta or {}),
        "items": {str(k): [encode_det2d(d) for d in dets] for k, dets in items.items()},
    }
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return gzip.compress(raw, compresslevel=compresslevel)


def loads_det2d_payload(blob: bytes) -> Tuple[str, Dict[str, List[Det2D]], Dict[str, Any]]:
    """Decode gzip JSON (or plain UTF-8 JSON) bytes into ``(version, items, meta)``."""
    raw = gzip.decompress(blob) if blob[:2] == b"\x1f\x8b" else blob
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict) or data.get("schema") != WIRE_SCHEMA:
        raise ValueError(f"Unexpected det2d wire schema: {data.get('schema') if isinstance(data, dict) else type(data)}")
    version = str(data.get("version") or "")
    meta = dict(data.get("meta") or {})
    raw_items = data.get("items") or {}
    items = {str(k): [decode_det2d(r) for r in rows] for k, rows in raw_items.items()}
    return version, items, meta


def read_det2d_json_gz(path: Path | str) -> Tuple[str, Dict[str, List[Det2D]], Dict[str, Any]]:
    """Read a ``.json.gz`` (or ``.json``) det2d payload from disk."""
    return loads_det2d_payload(Path(path).read_bytes())


def write_det2d_json_gz(
    path: Path | str,
    items: Mapping[str, Sequence[Det2D]],
    *,
    version: str,
    meta: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Write a ``.json.gz`` det2d payload atomically to disk."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    tmp.write_bytes(dumps_det2d_payload(items, version=version, meta=meta))
    tmp.replace(dst)
    return dst
