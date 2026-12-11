"""Point clouds of CVAT job frames, with their LiDAR -> global pose, kept in an LRU cache.

Every tool reads frames through this cache, so a track tool that touches 40 frames downloads each one
once. Pose resolution supports both prepared tasks (``# NUSCENES_POSE:`` / ``# POSE:`` /
``# LIDAR_TO_WORLD:`` in the PCD header) and manual CVAT ZIP tasks whose ``.pcd`` headers carry no
pose: task-level calibration poses when available, ``I_4`` for single-frame tools, or cached LiDAR
ego-motion estimation (``ego_motion.estimate_sequence_poses``) for multi-frame tools.
"""

from __future__ import annotations

import io
import logging
import re
import threading
import zipfile
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np

from app.core.exceptions import AutoLabelError
from app.cvat.client import CVATClient
from app.modules.lidar_3d.ego_motion import bev_keypoints, estimate_sequence_poses
from app.modules.lidar_3d.nuscenes_profile import parse_nuscenes_pcd_header
from app.modules.lidar_3d.pose_frustum_runner import _parse_pcd_bytes

logger = logging.getLogger(__name__)

DEFAULT_MAX_FRAMES = 200
DEFAULT_WORKERS = 4
# This many missing frames or more: download whole data chunks (one zip of up to chunk_size frames) instead of
# one request per frame. CVAT answers a chunk about as fast as a single frame (job 61: 41 frames in 2 s against
# 0.6-1.5 s per frame).
CHUNK_MIN_FRAMES = 3
# Maximum contiguous frame span to pull automatically for whole-job ego-motion estimation.
MAX_AUTO_EGO_SPAN = 250

_GENERIC_POSE_RE = re.compile(r"^#\s*(?:NUSCENES_POSE|POSE|LIDAR_TO_WORLD)\s*:?\s*(.+)$", re.MULTILINE)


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
    """A frame could not be used: not downloadable, not a point cloud, or invalid."""


@dataclass(frozen=True)
class FrameCloud:
    job_id: int
    frame: int
    points: np.ndarray  # (N, 3) float32, LiDAR frame, finite values only
    pose: np.ndarray    # (4, 4) LiDAR -> global
    # Source of ``pose``: "pcd_header", "task_calib", "ego_motion_icp", "identity", or "missing".
    pose_source: str = "pcd_header"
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


def _parse_pcd_pose_header(pcd: bytes) -> Optional[np.ndarray]:
    """Read a 4x4 LiDAR -> world matrix from ``# NUSCENES_POSE:``, ``# POSE:``, or ``# LIDAR_TO_WORLD:``."""
    calib = parse_nuscenes_pcd_header(pcd)
    if calib is not None and calib.T_lidar_to_global is not None:
        return np.asarray(calib.T_lidar_to_global, dtype=np.float64).reshape(4, 4)
    data_idx = -1
    for marker in (b"DATA binary", b"DATA ascii"):
        pos = pcd.find(marker)
        if pos >= 0:
            data_idx = pos
            break
    header_bytes = pcd[:data_idx] if data_idx >= 0 else pcd[:16384]
    header_text = header_bytes.decode("utf-8", errors="ignore")
    match = _GENERIC_POSE_RE.search(header_text)
    if not match:
        return None
    try:
        vals = [float(x) for x in re.split(r"[\s,]+", match.group(1).strip()) if x]
    except ValueError:
        return None
    if len(vals) < 16 or not all(np.isfinite(v) for v in vals[:16]):
        return None
    return np.asarray(vals[:16], dtype=np.float64).reshape(4, 4)


def _same_cloud_payload(a: FrameCloud, b: FrameCloud) -> bool:
    """Check whether two parsed frames represent the same PCD (works with or without pose headers)."""
    if a.points.shape != b.points.shape:
        return False
    if a.pose_source == "pcd_header" and b.pose_source == "pcd_header":
        if not np.allclose(a.pose, b.pose, atol=1e-6):
            return False
    n = len(a.points)
    if n == 0:
        return True
    sample_idx = np.linspace(0, n - 1, min(16, n), dtype=int)
    return bool(np.allclose(a.points[sample_idx], b.points[sample_idx], atol=1e-4))


def parse_frame(job_id: int, frame: int, raw: bytes, *, require_pose: bool = False) -> FrameCloud:
    """Points and optional header pose of one downloaded frame.

    Raises ``FrameDataError`` when the payload is not a valid PCD point cloud (or when
    ``require_pose=True`` and the PCD header carries no pose line). When a plain PCD carries no
    pose header and ``require_pose=False``, returns ``pose=I_4`` with ``pose_source="missing"`` so
    ``PointCloudCache`` can supply task calibration or LiDAR ego-motion poses automatically.
    """
    try:
        pcd = _pcd_payload(raw)
        if b"\nDATA " not in pcd[:262144]:
            raise FrameDataError("the frame is not a PCD point cloud")
        pts, _calib = _parse_pcd_bytes(pcd)
    except FrameDataError as exc:
        raise FrameDataError(f"Job {job_id}, frame {frame}: {exc}") from exc
    except ValueError as exc:
        raise FrameDataError(f"Job {job_id}, frame {frame}: {exc}") from exc
    pose = _parse_pcd_pose_header(pcd)
    if pose is None:
        if require_pose:
            raise FrameDataError(
                f"Job {job_id}, frame {frame}: the PCD header has no NUSCENES_POSE line, so the frame cannot "
                "be placed in world coordinates. Re-create the task from nuScenes data prepared by this tool."
            )
        pose = np.eye(4, dtype=np.float64)
        pose_source = "missing"
    else:
        pose_source = "pcd_header"
    xyz = np.asarray(pts[:, :3], dtype=np.float32)
    xyz = xyz[np.all(np.isfinite(xyz), axis=1)]
    return FrameCloud(
        job_id=int(job_id),
        frame=int(frame),
        points=np.ascontiguousarray(xyz),
        pose=pose,
        pose_source=pose_source,
    )


# Optional callback: (job_id, frames) -> {frame: 4x4 T_lidar_to_global}
JobPoseProvider = Callable[[int, List[int]], Dict[int, np.ndarray]]


class PointCloudCache:
    """LRU of ``FrameCloud`` by ``(job_id, frame)``, safe to share between request threads."""

    def __init__(
        self,
        client_factory: Callable[[], CVATClient],
        max_frames: int = DEFAULT_MAX_FRAMES,
        workers: int = DEFAULT_WORKERS,
        pose_provider: Optional[JobPoseProvider] = None,
    ) -> None:
        self._client_factory = client_factory
        self._max_frames = max(1, int(max_frames))
        self._workers = max(1, int(workers))
        self._pose_provider = pose_provider
        self._lock = threading.Lock()
        self._frames: "OrderedDict[Tuple[int, int], FrameCloud]" = OrderedDict()
        self._hits = 0
        self._misses = 0
        # Jobs whose chunk layout was checked against a single-frame download (True) or found wrong (False).
        self._chunks_ok: Dict[int, bool] = {}
        # Cached task-level poses (from uploaded ZIP / calibration resolver) per job_id.
        self._task_poses: Dict[int, Dict[int, np.ndarray]] = {}
        # Cached LiDAR ego-motion poses per job_id (computed once on demand for plain-PCD jobs).
        self._estimated_poses: Dict[int, Dict[int, np.ndarray]] = {}

    def set_pose_provider(self, provider: Optional[JobPoseProvider]) -> None:
        with self._lock:
            self._pose_provider = provider
            self._task_poses.clear()

    def _lookup(self, key: Tuple[int, int]) -> FrameCloud | None:
        with self._lock:
            cloud = self._frames.get(key)
            if cloud is not None:
                self._frames.move_to_end(key)
                self._hits += 1
            return cloud

    def _store(self, cloud: FrameCloud, *, count_miss: bool = True) -> None:
        with self._lock:
            self._frames[(cloud.job_id, cloud.frame)] = cloud
            self._frames.move_to_end((cloud.job_id, cloud.frame))
            if count_miss:
                self._misses += 1
            while len(self._frames) > self._max_frames:
                self._frames.popitem(last=False)

    def _download(self, client: CVATClient, job_id: int, frame: int) -> FrameCloud:
        try:
            raw = client.download_job_frame(job_id, frame)
        except AutoLabelError as exc:
            raise FrameDataError(f"Job {job_id}, frame {frame}: could not download the frame ({exc})") from exc
        return parse_frame(job_id, frame, raw)

    def _load_raw_frames(self, job_id: int, frames: Iterable[int]) -> Dict[int, FrameCloud]:
        """Load requested frames from LRU / chunks / single-frame API without pose post-resolution."""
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

    def _job_frame_span(self, job_id: int, wanted: List[int]) -> List[int]:
        """Contiguous frame list for LiDAR ego-motion estimation of a plain-PCD job."""
        lo, hi = min(wanted), max(wanted)
        client = self._client_factory()
        try:
            if hasattr(client, "get_job_data_meta"):
                meta = client.get_job_data_meta(job_id)
                job_frames = _job_frames(meta)
                if job_frames and len(job_frames) <= MAX_AUTO_EGO_SPAN:
                    return job_frames
        except Exception:
            pass
        finally:
            client.close()
        if hi - lo + 1 <= MAX_AUTO_EGO_SPAN:
            return list(range(lo, hi + 1))
        return sorted(wanted)

    def _apply_pose(self, cloud: FrameCloud, pose: np.ndarray, source: str) -> FrameCloud:
        upgraded = FrameCloud(
            job_id=cloud.job_id,
            frame=cloud.frame,
            points=cloud.points,
            pose=np.asarray(pose, dtype=np.float64).reshape(4, 4),
            pose_source=source,
            memo=cloud.memo,
        )
        self._store(upgraded, count_miss=False)
        return upgraded

    def _resolve_task_poses(self, job_id: int, frames: List[int]) -> Dict[int, np.ndarray]:
        with self._lock:
            provider = self._pose_provider
            cached = self._task_poses.get(job_id)
        if provider is None:
            return {}
        if cached is not None and all(f in cached for f in frames):
            return cached
        try:
            fetched = provider(job_id, frames) or {}
        except Exception as exc:
            logger.warning("Job %s: task pose lookup failed (%s)", job_id, exc)
            return cached or {}
        with self._lock:
            merged = dict(self._task_poses.get(job_id) or {})
            for f, mat in fetched.items():
                merged[int(f)] = np.asarray(mat, dtype=np.float64).reshape(4, 4)
            self._task_poses[job_id] = merged
            return merged

    def _ensure_estimated_poses(self, job_id: int, wanted: List[int], loaded: Dict[int, FrameCloud]) -> Dict[int, np.ndarray]:
        with self._lock:
            est = self._estimated_poses.get(job_id)
            if est is not None and all(f in est for f in wanted):
                return est
        span = self._job_frame_span(job_id, wanted)
        # Ensure all frames in span are present for contiguous BEV-ICP chaining.
        span_clouds = dict(loaded)
        missing_span = [f for f in span if f not in span_clouds]
        if missing_span:
            span_clouds.update(self._load_raw_frames(job_id, missing_span))
        ordered_frames = [f for f in span if f in span_clouds]
        if not ordered_frames:
            return {}
        bevs = [bev_keypoints(span_clouds[f].points) for f in ordered_frames]
        poses, inliers = estimate_sequence_poses(bevs)
        pose_map = {f: p for f, p in zip(ordered_frames, poses)}

        # If any frame in the span already has a trusted header/task pose, anchor the ICP chain to it.
        anchor = next(
            (f for f in ordered_frames if span_clouds[f].pose_source in ("pcd_header", "task_calib")),
            None,
        )
        if anchor is not None and anchor in pose_map:
            t_align = span_clouds[anchor].pose @ np.linalg.inv(pose_map[anchor])
            pose_map = {f: t_align @ p for f, p in pose_map.items()}

        mean_inl = float(np.mean(inliers[1:])) if len(inliers) > 1 else 1.0
        logger.info(
            "Job %s: estimated LiDAR ego-motion across %d frame(s) (mean_inlier=%.3f)",
            job_id,
            len(ordered_frames),
            mean_inl,
        )
        with self._lock:
            merged = dict(self._estimated_poses.get(job_id) or {})
            merged.update(pose_map)
            self._estimated_poses[job_id] = merged
            return merged

    def get(self, job_id: int, frame: int) -> FrameCloud:
        return self.get_many(job_id, [frame])[int(frame)]

    def get_many(self, job_id: int, frames: Iterable[int]) -> Dict[int, FrameCloud]:
        """Clouds of ``frames``; missing ones are downloaded in parallel and poses resolved automatically."""
        jid = int(job_id)
        wanted = list(dict.fromkeys(int(f) for f in frames))
        if not wanted:
            return {}
        out = self._load_raw_frames(jid, wanted)

        # Frames with pcd_header or task_calib or ego_motion_icp already carry a valid pose.
        unresolved = [f for f in wanted if out[f].pose_source in ("missing", "identity")]
        if not unresolved:
            return out

        # Priority 2: task-level calibration pose (from uploaded CVAT ZIP or nuScenes metadata).
        task_poses = self._resolve_task_poses(jid, unresolved)
        still_unresolved: List[int] = []
        for f in unresolved:
            if f in task_poses:
                out[f] = self._apply_pose(out[f], task_poses[f], "task_calib")
            else:
                still_unresolved.append(f)
        if not still_unresolved:
            return out

        # Priority 3: single-frame tool (e.g. Fit ground 1f / Snap 1f) needs no ego-motion ICP.
        if len(wanted) == 1:
            f = still_unresolved[0]
            if out[f].pose_source == "missing":
                out[f] = self._apply_pose(out[f], np.eye(4, dtype=np.float64), "identity")
            return out

        # Priority 4: multi-frame tool on plain PCDs -> estimate LiDAR ego-motion once per job_id.
        est_poses = self._ensure_estimated_poses(jid, wanted, out)
        for f in still_unresolved:
            if f in est_poses:
                out[f] = self._apply_pose(out[f], est_poses[f], "ego_motion_icp")
            elif out[f].pose_source == "missing":
                out[f] = self._apply_pose(out[f], np.eye(4, dtype=np.float64), "identity")
        return out

    def job_pose_source(self, job_id: int, frames: Optional[Iterable[int]] = None) -> str:
        """Dominant pose source currently cached for ``job_id``."""
        jid = int(job_id)
        with self._lock:
            if frames is not None:
                sources = [self._frames[(jid, int(f))].pose_source for f in frames if (jid, int(f)) in self._frames]
            else:
                sources = [c.pose_source for (k_jid, _), c in self._frames.items() if k_jid == jid]
        for priority in ("pcd_header", "task_calib", "ego_motion_icp", "identity"):
            if priority in sources:
                return priority
        return "none"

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
                    if not _same_cloud_payload(single, first):
                        raise _ChunkLayoutError(f"chunk {index} does not start where expected")
                    self._chunks_ok[job_id] = True
            return out
        finally:
            client.close()

    def clear(self) -> None:
        with self._lock:
            self._frames.clear()
            self._chunks_ok.clear()
            self._task_poses.clear()
            self._estimated_poses.clear()

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {
                "frames": len(self._frames),
                "max_frames": self._max_frames,
                "hits": self._hits,
                "misses": self._misses,
            }
