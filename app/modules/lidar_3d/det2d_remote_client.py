"""Backend-agnostic HTTP client for remote GPU 2D perception (``POST /infer/sequence``).

Works identically against:
- Demo stage: ``scripts/colab_gpu_bridge.py`` wrapping Google Colab CLI (no GPU on CVAT server)
- Enterprise stage: on-prem GPU microservice (``scripts/colab_gpu_bridge.py --mode local-gpu`` or
  any server implementing ``POST /infer/sequence`` returning ``vf_det2d_v1`` ``.json.gz``)
"""

from __future__ import annotations

import io
import logging
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import httpx
import numpy as np

from app.modules.lidar_3d.det2d_codec import loads_det2d_payload
from app.modules.lidar_3d.nuscenes_detector2d import Det2D

logger = logging.getLogger(__name__)


class RemoteDet2DError(RuntimeError):
    """Raised when the remote GPU 2D detector fails, times out, or returns an invalid payload."""


def pack_image_paths_tar(entries: Sequence[Tuple[str, Path]], out_tar: Path) -> int:
    """Pack ``[(canonical_key, image_path), ...]`` into an **uncompressed** ``.tar`` archive.

    Camera images are already JPEG-compressed, so uncompressed tar packs/unpacks in < 0.2 s
    without burning server CPU or buffering decoded BGR arrays in memory.
    """
    written = 0
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_tar, "w") as tf:
        for key, path in entries:
            p = Path(path)
            if not p.is_file():
                continue
            ext = p.suffix.lower() or ".jpg"
            clean_key = str(key).strip().lstrip("./")
            arcname = f"{clean_key}{ext}"
            tf.add(str(p), arcname=arcname, recursive=False)
            written += 1
    return written


def pack_bgr_images_tar(
    entries: Sequence[Tuple[str, np.ndarray]],
    out_tar: Path,
    *,
    jpeg_quality: int = 92,
) -> int:
    """Encode in-memory BGR arrays to JPEG bytes inside an uncompressed ``.tar`` archive."""
    written = 0
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
    with tarfile.open(out_tar, "w") as tf:
        for key, img in entries:
            if img is None or img.size == 0:
                continue
            ok, buf = cv2.imencode(".jpg", img, encode_params)
            if not ok:
                continue
            raw = buf.tobytes()
            clean_key = str(key).strip().lstrip("./")
            info = tarfile.TarInfo(name=f"{clean_key}.jpg")
            info.size = len(raw)
            tf.addfile(info, io.BytesIO(raw))
            written += 1
    return written


class RemoteDet2DClient:
    """HTTP client posting uncompressed image ``.tar`` batches to ``POST /infer/sequence``."""

    def __init__(
        self,
        base_url: str,
        *,
        token: Optional[str] = None,
        timeout_s: float = 600.0,
        imgsz: Optional[int] = None,
        conf: Optional[float] = None,
        max_det: Optional[int] = None,
        enable_pose: bool = True,
        target: Optional[str] = None,
    ) -> None:
        self.base_url = str(base_url).rstrip("/")
        if not self.base_url:
            raise ValueError("RemoteDet2DClient requires a non-empty base_url.")
        self.token = str(token).strip() if token else None
        self.timeout_s = float(timeout_s)
        self.imgsz = int(imgsz) if imgsz is not None else None
        self.conf = float(conf) if conf is not None else None
        self.max_det = int(max_det) if max_det is not None else None
        self.enable_pose = bool(enable_pose)
        # "local" (the GPU of the bridge's computer) or "colab"; None lets a single-target bridge use its own.
        self.target = str(target).strip().lower() if target else None

    def _headers(self) -> Dict[str, str]:
        hdrs: Dict[str, str] = {"Content-Type": "application/x-tar"}
        if self.token:
            hdrs["Authorization"] = f"Bearer {self.token}"
        return hdrs

    def _query_params(self) -> Dict[str, Any]:
        params: Dict[str, Any] = {"enable_pose": "1" if self.enable_pose else "0"}
        if self.imgsz is not None:
            params["imgsz"] = self.imgsz
        if self.conf is not None:
            params["conf"] = self.conf
        if self.max_det is not None:
            params["max_det"] = self.max_det
        if self.target:
            params["target"] = self.target
        return params

    def health(self, timeout_s: float = 5.0) -> Dict[str, Any]:
        """Query ``GET /health`` on the GPU bridge / microservice."""
        hdrs = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        try:
            resp = httpx.get(f"{self.base_url}/health", headers=hdrs, timeout=timeout_s)
            resp.raise_for_status()
            return dict(resp.json())
        except Exception as exc:
            raise RemoteDet2DError(f"Remote det2d health check failed ({self.base_url}): {exc}") from exc

    def warm(self, target: Optional[str] = None, timeout_s: float = 10.0) -> Dict[str, Any]:
        """``POST /warm``: the bridge starts getting its Colab GPU ready and answers at once."""
        hdrs = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        params = {"target": target} if target else {}
        try:
            resp = httpx.post(f"{self.base_url}/warm", headers=hdrs, params=params, timeout=timeout_s)
            resp.raise_for_status()
            return dict(resp.json())
        except Exception as exc:
            raise RemoteDet2DError(f"Remote det2d warm-up failed ({self.base_url}): {exc}") from exc

    def infer_tar(self, tar_path: Path) -> Tuple[str, Dict[str, List[Det2D]], Dict[str, Any]]:
        """Upload an existing ``.tar`` file and return ``(version, {key: [Det2D]}, meta)``."""
        t0 = time.perf_counter()
        url = f"{self.base_url}/infer/sequence"
        tar_size_mb = tar_path.stat().st_size / (1024.0 * 1024.0)
        try:
            with open(tar_path, "rb") as fh:
                with httpx.Client(timeout=httpx.Timeout(self.timeout_s, connect=15.0)) as client:
                    resp = client.post(
                        url,
                        content=fh,
                        headers=self._headers(),
                        params=self._query_params(),
                    )
        except httpx.HTTPError as exc:
            raise RemoteDet2DError(f"Remote det2d request error ({url}): {exc}") from exc

        if resp.status_code == 401 or resp.status_code == 403:
            raise RemoteDet2DError(
                f"Remote det2d authentication failed (HTTP {resp.status_code}) at {url}. "
                "Check AUTOLABEL_DET2D_REMOTE_TOKEN or bridge OAuth session."
            )
        if resp.status_code >= 400:
            detail = resp.text[:400].strip()
            raise RemoteDet2DError(f"Remote det2d HTTP {resp.status_code} from {url}: {detail}")

        try:
            version, items, meta = loads_det2d_payload(resp.content)
        except Exception as exc:
            raise RemoteDet2DError(f"Invalid det2d wire payload from {url}: {exc}") from exc

        elapsed = time.perf_counter() - t0
        meta = dict(meta)
        meta["client_roundtrip_s"] = round(elapsed, 3)
        meta["tar_mb"] = round(tar_size_mb, 2)
        meta["resp_mb"] = round(len(resp.content) / (1024.0 * 1024.0), 2)
        logger.info(
            "Remote det2d OK: %d images (%.1f MB up -> %.2f MB down) in %.1fs [worker=%.1fs, ver=%s]",
            len(items),
            meta["tar_mb"],
            meta["resp_mb"],
            elapsed,
            float(meta.get("elapsed_s", 0.0)),
            version,
        )
        return version, items, meta

    def infer_paths(
        self,
        entries: Sequence[Tuple[str, Path]],
    ) -> Tuple[str, Dict[str, List[Det2D]], Dict[str, Any]]:
        """Pack image file paths into a temp ``.tar`` and run remote batch inference."""
        if not entries:
            return "", {}, {"num_images": 0, "elapsed_s": 0.0}
        with tempfile.TemporaryDirectory(prefix="vf_det2d_req_") as tmp:
            tar_path = Path(tmp) / "task_imgs.tar"
            count = pack_image_paths_tar(entries, tar_path)
            if count == 0:
                return "", {}, {"num_images": 0, "elapsed_s": 0.0}
            return self.infer_tar(tar_path)

    def infer_sequence_paths(
        self,
        frames_by_idx: Mapping[int, Mapping[str, Path]],
    ) -> Tuple[str, Dict[int, Dict[str, List[Det2D]]], Dict[str, Any]]:
        """Run batch inference for ``{frame_idx: {cam_name: path}}`` with clean nested unpacking."""
        entries: List[Tuple[str, Path]] = []
        key_map: Dict[str, Tuple[int, str]] = {}
        for fidx in sorted(frames_by_idx.keys()):
            for cam_name, path in sorted(frames_by_idx[fidx].items()):
                key = f"f{int(fidx):06d}/{cam_name}"
                entries.append((key, Path(path)))
                key_map[key] = (int(fidx), str(cam_name))

        version, flat, meta = self.infer_paths(entries)
        nested: Dict[int, Dict[str, List[Det2D]]] = {int(f): {} for f in frames_by_idx}
        for key, (fidx, cam_name) in key_map.items():
            nested[fidx][cam_name] = flat.get(key, [])
        return version, nested, meta
