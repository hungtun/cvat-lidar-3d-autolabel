"""Point clouds of CVAT job frames, with their LiDAR -> global pose, kept in an LRU cache.

Every tool reads frames through this cache, so a track tool that touches 40 frames downloads each one
once. A frame must carry its pose (``# NUSCENES_POSE:`` in the PCD header): a tool that lacks it stops
with an error instead of guessing, like the auto label pipeline.
"""

from __future__ import annotations

import io
import logging
import threading
import zipfile
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Tuple

import numpy as np

from app.core.exceptions import AutoLabelError
from app.cvat.client import CVATClient
from app.modules.lidar_3d.nuscenes_profile import parse_nuscenes_pcd_header
from app.modules.lidar_3d.pose_frustum_runner import _parse_pcd_bytes

logger = logging.getLogger(__name__)

DEFAULT_MAX_FRAMES = 200
DEFAULT_WORKERS = 4
# This many missing frames or more: download whole data chunks (one zip of up to chunk_size frames) instead of
# one request per frame. CVAT answers a chunk about as fast as a single frame (job 61: 41 frames in 2 s against
# 0.6-1.5 s per frame).
CHUNK_MIN_FRAMES = 3


class _ChunkLayoutError(Exception):
    """The job's chunks are not laid out as expected: load frame by frame instead."""


def _job_frames(meta: Dict[str, Any]) -> List[int]:
    """Frame numbers of a job, in order, from ``/api/jobs/{id}/data/meta``."""
    if meta.get("included_frames"):
        raise _ChunkLayoutError("the job lists its frames one by one")
    step = 1
    for part in str(meta.get("frame_filter") or "").split(","):
        key, _, value = part.partition("=")
        if key.strip() == "step" and value.strip().isdigit():
            step = max(1, int(value))
    start, stop = int(meta["start_frame"]), int(meta["stop_frame"])
    return list(range(start, stop + 1, step))


def _chunk_members(raw: bytes) -> List[bytes]:
    """The PCD files of a chunk zip, in frame order."""
    try:
        with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
            names = sorted(n for n in zf.namelist() if n.lower().endswith(".pcd"))
            return [zf.read(n) for n in names]
    except zipfile.BadZipFile as exc:
        raise _ChunkLayoutError(f"the chunk is not a zip ({exc})") from exc


class FrameDataError(AutoLabelError):
    """A frame could not be used: not downloadable, not a point cloud, or without a pose."""


@dataclass(frozen=True)
class FrameCloud:
    job_id: int
    frame: int
    points: np.ndarray  # (N, 3) float32, LiDAR frame, finite values only
    pose: np.ndarray    # (4, 4) LiDAR -> global
    # Values tools derive from the frame (its road plane...), kept as long as the frame stays cached.
    memo: Dict[str, Any] = field(default_factory=dict, compare=False, repr=False)

    def to_global(self, xyz: np.ndarray) -> np.ndarray:
        pts = np.asarray(xyz, dtype=np.float64)[:, :3]
        return pts @ self.pose[:3, :3].T + self.pose[:3, 3]

    def to_lidar(self, xyz_global: np.ndarray) -> np.ndarray:
        pts = np.asarray(xyz_global, dtype=np.float64)[:, :3]
        return (pts - self.pose[:3, 3]) @ self.pose[:3, :3]


def _pcd_payload(raw: bytes) -> bytes:
    """The PCD bytes of a CVAT frame payload (a .pcd, or a zip holding one)."""
    if raw[:2] == b"PK":
        try:
            with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
                member = next((n for n in zf.namelist() if n.lower().endswith(".pcd")), None)
                if member is None:
                    raise FrameDataError("the frame archive holds no .pcd file")
                return zf.read(member)
        except zipfile.BadZipFile as exc:
            raise FrameDataError(f"the frame archive is damaged ({exc})") from exc
    return raw


def parse_frame(job_id: int, frame: int, raw: bytes) -> FrameCloud:
    """Points and pose of one downloaded frame. Raises ``FrameDataError`` when either is missing."""
    try:
        pcd = _pcd_payload(raw)
        if b"\nDATA " not in pcd[:262144]:
            raise FrameDataError("the frame is not a PCD point cloud")
        pts, _calib = _parse_pcd_bytes(pcd)
    except FrameDataError as exc:
        raise FrameDataError(f"Job {job_id}, frame {frame}: {exc}") from exc
    except ValueError as exc:
        raise FrameDataError(f"Job {job_id}, frame {frame}: {exc}") from exc
    calib = parse_nuscenes_pcd_header(pcd)
    if calib is None or calib.T_lidar_to_global is None:
        raise FrameDataError(
            f"Job {job_id}, frame {frame}: the PCD header has no NUSCENES_POSE line, so the frame cannot "
            "be placed in world coordinates. Re-create the task from nuScenes data prepared by this tool."
        )
    xyz = np.asarray(pts[:, :3], dtype=np.float32)
    xyz = xyz[np.all(np.isfinite(xyz), axis=1)]
    pose = np.asarray(calib.T_lidar_to_global, dtype=np.float64).reshape(4, 4)
    return FrameCloud(job_id=int(job_id), frame=int(frame), points=np.ascontiguousarray(xyz), pose=pose)


class PointCloudCache:
    """LRU of ``FrameCloud`` by ``(job_id, frame)``, safe to share between request threads."""

    def __init__(
        self,
        client_factory: Callable[[], CVATClient],
        max_frames: int = DEFAULT_MAX_FRAMES,
        workers: int = DEFAULT_WORKERS,
    ) -> None:
        self._client_factory = client_factory
        self._max_frames = max(1, int(max_frames))
        self._workers = max(1, int(workers))
        self._lock = threading.Lock()
        self._frames: "OrderedDict[Tuple[int, int], FrameCloud]" = OrderedDict()
        self._hits = 0
        self._misses = 0
        # Jobs whose chunk layout was checked against a single-frame download (True) or found wrong (False).
        self._chunks_ok: Dict[int, bool] = {}

    def _lookup(self, key: Tuple[int, int]) -> FrameCloud | None:
        with self._lock:
            cloud = self._frames.get(key)
            if cloud is not None:
                self._frames.move_to_end(key)
                self._hits += 1
            return cloud

    def _store(self, cloud: FrameCloud) -> None:
        with self._lock:
            self._frames[(cloud.job_id, cloud.frame)] = cloud
            self._frames.move_to_end((cloud.job_id, cloud.frame))
            self._misses += 1
            while len(self._frames) > self._max_frames:
                self._frames.popitem(last=False)

    def _download(self, client: CVATClient, job_id: int, frame: int) -> FrameCloud:
        try:
            raw = client.download_job_frame(job_id, frame)
        except AutoLabelError as exc:
            raise FrameDataError(f"Job {job_id}, frame {frame}: could not download the frame ({exc})") from exc
        return parse_frame(job_id, frame, raw)

    def get(self, job_id: int, frame: int) -> FrameCloud:
        return self.get_many(job_id, [frame])[int(frame)]

    def get_many(self, job_id: int, frames: Iterable[int]) -> Dict[int, FrameCloud]:
        """Clouds of ``frames``; missing ones are downloaded in parallel. Any failure stops the call."""
        wanted = list(dict.fromkeys(int(f) for f in frames))
        out: Dict[int, FrameCloud] = {}
        missing: List[int] = []
        for frame in wanted:
            cloud = self._lookup((int(job_id), frame))
            if cloud is None:
                missing.append(frame)
            else:
                out[frame] = cloud
        if not missing:
            return out

        if len(missing) >= CHUNK_MIN_FRAMES and self._chunks_ok.get(int(job_id), True):
            try:
                for cloud in self._load_chunks(int(job_id), missing):
                    self._store(cloud)
                    out[cloud.frame] = cloud
            except _ChunkLayoutError as exc:
                logger.info("Job %s: frame by frame instead of chunks (%s)", job_id, exc)
                self._chunks_ok[int(job_id)] = False
            except AutoLabelError as exc:
                logger.warning("Job %s: chunk download failed, frame by frame instead (%s)", job_id, exc)
            missing = [f for f in missing if f not in out]
            if not missing:
                return out

        # One CVAT client per worker thread: a requests session is not shared between threads.
        local = threading.local()
        clients: List[CVATClient] = []
        clients_lock = threading.Lock()

        def load(frame: int) -> FrameCloud:
            client = getattr(local, "client", None)
            if client is None:
                client = self._client_factory()
                local.client = client
                with clients_lock:
                    clients.append(client)
            return self._download(client, int(job_id), frame)

        try:
            with ThreadPoolExecutor(max_workers=min(self._workers, len(missing))) as pool:
                for cloud in pool.map(load, missing):
                    self._store(cloud)
                    out[cloud.frame] = cloud
        finally:
            for client in clients:
                client.close()
        return out

    def _load_chunks(self, job_id: int, missing: List[int]) -> List[FrameCloud]:
        """Clouds of ``missing`` from the job's data chunks. Raises ``_ChunkLayoutError`` when the chunks do not
        hold the frames where expected; frames that are not the job's are left to the frame-by-frame path."""
        client = self._client_factory()
        try:
            if not hasattr(client, "download_job_chunk") or not hasattr(client, "get_job_data_meta"):
                raise _ChunkLayoutError("the client cannot download chunks")
            meta = client.get_job_data_meta(job_id)
            frames = _job_frames(meta)
            size = int(meta.get("chunk_size") or 0)
            if size <= 0:
                raise _ChunkLayoutError("no chunk size")
            position = {f: i for i, f in enumerate(frames)}
            by_chunk: Dict[int, List[int]] = {}
            for f in missing:
                if f in position:
                    by_chunk.setdefault(position[f] // size, []).append(f)
            out: List[FrameCloud] = []
            for index in sorted(by_chunk):
                members = _chunk_members(client.download_job_chunk(job_id, index))
                expected = min(size, len(frames) - index * size)
                if len(members) != expected:
                    raise _ChunkLayoutError(f"chunk {index} holds {len(members)} frames, expected {expected}")
                for f in by_chunk[index]:
                    out.append(parse_frame(job_id, f, members[position[f] - index * size]))
                if job_id not in self._chunks_ok:
                    # Once per job: the member we placed at frame f must be frame f.
                    first = out[-len(by_chunk[index])]
                    single = self._download(client, job_id, first.frame)
                    if not np.allclose(single.pose, first.pose, atol=1e-6):
                        raise _ChunkLayoutError(f"chunk {index} does not start where expected")
                    self._chunks_ok[job_id] = True
            return out
        finally:
            client.close()

    def clear(self) -> None:
        with self._lock:
            self._frames.clear()
            self._chunks_ok.clear()

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {
                "frames": len(self._frames),
                "max_frames": self._max_frames,
                "hits": self._hits,
                "misses": self._misses,
            }
