"""CheckID: tracks that are probably one object cut in two (docs/BAO_CAO_HE_THONG.md, section 5.2).

A candidate pair is track A ending and track B starting at most ``max_gap_frames`` later, in the same class
family, never on the same frame. In global coordinates (the ego moves):

* **Δ**: A's last position carried forward at A's velocity to B's first frame, against B's first position,
  and B's first position carried back to A's last frame, against A's last position (their mean).
* **Hidden behind**: during the gap, a ray from the LiDAR to the predicted position that crosses another
  box: that object hid this one ("Hidden behind #id").
* **Score** in [0, 1]: a weighted geometric mean of how close Δ is (the allowance grows with the gap), how
  short the gap is, and how alike sizes, headings and velocities are at the cut.
* **Matching**: each track takes at most one successor and one predecessor, best score first; matched pairs
  joined end to end make chains A → B → C.

Decisions (merge, reject, dismiss) are kept per job in ``workspaces/check_id/{job_id}.json``, by CVAT
server ids, so a reviewed pair is not proposed again.
"""

from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from app.modules.lidar_3d.tools.base import ToolBox, by_object
from app.modules.lidar_3d.tools.common import global_xy, global_yaw, wrap
from app.modules.lidar_3d.tools.heading import motion_at
from app.modules.lidar_3d.tools.pointcloud_cache import FrameCloud
from app.modules.lidar_3d.tools.snap import NO_HEADING_CLASSES, family
from app.modules.lidar_3d.tools import limits


@dataclass
class CheckIdConfig:
    max_gap_frames: int = 20          # B starts at most this many frames after A ends (10 s at 2 Hz)
    # Allowed Δ by class family: (m with no gap, m more per second of gap). A person is smaller and slower
    # than a car, and people walk close to each other.
    allowance: Dict[str, Tuple[float, float]] = field(default_factory=lambda: {
        "vehicle": (1.5, 1.0), "two_wheeler": (1.0, 0.8), "pedestrian": (0.5, 0.5), "other": (0.5, 0.3)})
    discard_ratio: float = 3.0        # Δ above this many allowances: not a candidate
    gap_scale_s: float = 5.0          # gap score exp(-gap / scale)
    size_scale: float = 0.2           # relative size difference at which the size score is exp(-1/2)
    yaw_scale_deg: float = 30.0
    speed_scale: float = 2.0          # m/s, velocity difference
    end_frames: int = 3               # frames at each end used for size and heading
    motion_half_window: int = 2
    min_speed: float = 1.0            # slower: heading compared modulo 180°, velocity not judged
    min_score: float = 0.05           # weaker candidates are not listed
    weights: Dict[str, float] = field(default_factory=lambda: {
        "position": 0.4, "gap": 0.15, "size": 0.2, "heading": 0.15, "velocity": 0.1})


@dataclass
class TrackEnd:
    client_id: int
    server_id: Optional[int]
    label: str
    family: str
    frames: List[int]
    first_xy: np.ndarray
    last_xy: np.ndarray
    first_v: np.ndarray               # global velocity at the start (zero when unknown)
    last_v: np.ndarray
    first_yaw: float
    last_yaw: float
    first_size: np.ndarray
    last_size: np.ndarray
    no_heading: bool


@dataclass
class Candidate:
    a: TrackEnd
    b: TrackEnd
    gap_frames: int                   # frames with neither track between A's last and B's first
    delta_m: float
    allowance_m: float
    parts: Dict[str, float]
    score: float
    hidden_behind: Optional[int] = None   # client id of the occluding object
    hidden_frames: int = 0

    def key(self) -> Optional[str]:
        return pair_key(self.a.server_id, self.b.server_id)

    @property
    def id(self) -> str:
        return f"{self.a.client_id}->{self.b.client_id}"

    def to_dict(self) -> Dict[str, Any]:
        """One pair as the CheckID panel reads it (``check-id/types.ts``: ids are CVAT client ids)."""
        reason = f"Δ {self.delta_m:.1f} m after {self.gap_frames} frame(s)"
        if self.hidden_behind is not None:
            reason = f"Hidden behind #{self.hidden_behind} ({self.hidden_frames} frame(s)); " + reason
        return {
            "id": self.id,
            "from_id": self.a.client_id, "to_id": self.b.client_id,
            "from_server_id": self.a.server_id, "to_server_id": self.b.server_id,
            "label": self.a.label, "to_label": self.b.label,
            "from_frame": self.a.frames[-1], "to_frame": self.b.frames[0],
            "gap_frames": self.gap_frames,
            "delta_m": round(self.delta_m, 2),
            "score": round(self.score, 3),
            "parts": {k: round(v, 3) for k, v in self.parts.items()},
            "occluder_id": self.hidden_behind,
            "reason": reason,
        }


def pair_key(a_server: Optional[int], b_server: Optional[int]) -> Optional[str]:
    if a_server is None or b_server is None:
        return None
    return f"{int(a_server)}-{int(b_server)}"


def _size_median(boxes: Sequence[ToolBox]) -> np.ndarray:
    return np.median(np.array([b.box9[3:6] for b in boxes]), axis=0)


def track_end(
    items: Sequence[ToolBox], clouds: Dict[int, FrameCloud], dt: float, cfg: CheckIdConfig,
) -> TrackEnd:
    items = sorted(items, key=lambda b: b.frame)
    first, last = items[0], items[-1]
    w = cfg.motion_half_window
    pos = {b.frame: global_xy(clouds[b.frame], b.box9) for b in items
           if b.frame - first.frame <= w or last.frame - b.frame <= w}
    m0 = motion_at(first.frame, pos, dt, cfg.motion_half_window)
    m1 = motion_at(last.frame, pos, dt, cfg.motion_half_window)
    cls = limits.class_for_label(first.label)
    n = cfg.end_frames
    return TrackEnd(
        client_id=first.client_id, server_id=first.server_id, label=first.label, family=family(cls),
        frames=[b.frame for b in items],
        first_xy=pos[first.frame], last_xy=pos[last.frame],
        first_v=m0.velocity if m0 is not None else np.zeros(2),
        last_v=m1.velocity if m1 is not None else np.zeros(2),
        first_yaw=global_yaw(clouds[first.frame], float(first.box9[6])),
        last_yaw=global_yaw(clouds[last.frame], float(last.box9[6])),
        first_size=_size_median(items[:n]), last_size=_size_median(items[-n:]),
        no_heading=cls in NO_HEADING_CLASSES,
    )


def _score_parts(a: TrackEnd, b: TrackEnd, gap_s: float, delta: float, allowance: float,
                 cfg: CheckIdConfig) -> Dict[str, float]:
    rel = np.abs(a.last_size - b.first_size) / np.maximum(np.maximum(a.last_size, b.first_size), 1e-3)
    moving = min(np.linalg.norm(a.last_v), np.linalg.norm(b.first_v)) >= cfg.min_speed
    d_yaw = abs(wrap(a.last_yaw - b.first_yaw))
    if not moving:
        d_yaw = min(d_yaw, math.pi - d_yaw)   # a standing object's front is not known from motion
    parts = {
        "position": math.exp(-0.5 * (delta / allowance) ** 2),
        "gap": math.exp(-gap_s / cfg.gap_scale_s),
        "size": math.exp(-0.5 * (float(rel.max()) / cfg.size_scale) ** 2),
        "heading": 1.0 if a.no_heading else math.exp(-0.5 * (math.degrees(d_yaw) / cfg.yaw_scale_deg) ** 2),
        "velocity": math.exp(-0.5 * (float(np.linalg.norm(a.last_v - b.first_v)) / cfg.speed_scale) ** 2),
    }
    return parts


def _geometric(parts: Dict[str, float], weights: Dict[str, float]) -> float:
    total = sum(weights.values())
    return float(math.exp(sum(w * math.log(max(parts[k], 1e-9)) for k, w in weights.items()) / total))


def _segment_hits_box(p0: np.ndarray, p1: np.ndarray, box9: np.ndarray, shrink: float = 0.0) -> bool:
    """Bird's-eye: does the segment p0 → p1 cross the box's footprint?"""
    c, s = math.cos(box9[6]), math.sin(box9[6])
    R = np.array([[c, s], [-s, c]])
    a = R @ (p0 - box9[:2])
    b = R @ (p1 - box9[:2])
    hx, hy = box9[3] / 2 - shrink, box9[4] / 2 - shrink
    if hx <= 0 or hy <= 0:
        return False
    d = b - a
    t0, t1 = 0.0, 1.0
    for axis, half in ((0, hx), (1, hy)):
        if abs(d[axis]) < 1e-12:
            if abs(a[axis]) > half:
                return False
            continue
        ta = (-half - a[axis]) / d[axis]
        tb = (half - a[axis]) / d[axis]
        lo, hi = min(ta, tb), max(ta, tb)
        t0, t1 = max(t0, lo), min(t1, hi)
        if t0 > t1:
            return False
    return True


def find_occluder(
    a: TrackEnd, b: TrackEnd, clouds: Dict[int, FrameCloud], others: Dict[int, List[ToolBox]], dt: float,
) -> Tuple[Optional[int], int]:
    """The object most often between the LiDAR and the predicted position during the gap."""
    hits: Dict[int, int] = {}
    f0, f1 = a.frames[-1], b.frames[0]
    for f in range(f0 + 1, f1):
        cloud = clouds.get(f)
        if cloud is None:
            continue
        a_frac = (f - f0) / (f1 - f0)
        pred_g = (1 - a_frac) * (a.last_xy + a.last_v * (f - f0) * dt) + a_frac * (b.first_xy - b.first_v * (f1 - f) * dt)
        target = cloud.to_lidar(np.array([[pred_g[0], pred_g[1], 0.0]]))[0, :2]
        dist = float(np.linalg.norm(target))
        if dist < 1e-3:
            continue
        # Stop the ray a little before the target, so the object itself (if boxed) is not its own occluder.
        end = target * max(0.0, (dist - 1.0) / dist)
        best: Optional[Tuple[float, int]] = None
        for o in others.get(f, []):
            if o.client_id in (a.client_id, b.client_id):
                continue
            box = o.box9
            if _segment_hits_box(np.zeros(2), end, box):
                r = float(np.linalg.norm(box[:2]))
                if best is None or r < best[0]:
                    best = (r, o.client_id)
        if best is not None:
            hits[best[1]] = hits.get(best[1], 0) + 1
    if not hits:
        return None, 0
    cid = max(hits, key=lambda k: (hits[k], -k))
    return cid, hits[cid]


def find_candidates(
    tracks: Dict[int, List[ToolBox]],
    clouds: Dict[int, FrameCloud],
    *,
    others: Optional[Dict[int, List[ToolBox]]] = None,
    dt: float = 0.5,
    cfg: Optional[CheckIdConfig] = None,
) -> List[Candidate]:
    cfg = cfg or CheckIdConfig()
    ends = {cid: track_end(items, clouds, dt, cfg) for cid, items in tracks.items() if items}
    by_start = sorted(ends.values(), key=lambda e: e.frames[0])
    out: List[Candidate] = []
    for a in ends.values():
        a_last = a.frames[-1]
        for b in by_start:
            if b.client_id == a.client_id or b.family != a.family:
                continue
            first = b.frames[0]
            if first <= a_last:
                continue
            if first - a_last - 1 > cfg.max_gap_frames:
                break
            gap_s = (first - a_last) * dt
            fwd = float(np.linalg.norm(a.last_xy + a.last_v * gap_s - b.first_xy))
            bwd = float(np.linalg.norm(b.first_xy - b.first_v * gap_s - a.last_xy))
            delta = 0.5 * (fwd + bwd)
            base, per_s = cfg.allowance.get(a.family, cfg.allowance["other"])
            allowance = base + per_s * gap_s
            if delta > cfg.discard_ratio * allowance:
                continue
            parts = _score_parts(a, b, gap_s, delta, allowance, cfg)
            score = _geometric(parts, cfg.weights)
            if score < cfg.min_score:
                continue
            out.append(Candidate(a=a, b=b, gap_frames=first - a_last - 1, delta_m=delta, allowance_m=allowance,
                                 parts=parts, score=score))
    if others is not None:
        for c in out:
            if c.gap_frames > 0:
                c.hidden_behind, c.hidden_frames = find_occluder(c.a, c.b, clouds, others, dt)
    out.sort(key=lambda c: -c.score)
    return out


def match(candidates: Sequence[Candidate]) -> List[Candidate]:
    """One successor and one predecessor per track, best score first."""
    has_next, has_prev = set(), set()
    chosen = []
    for c in sorted(candidates, key=lambda c: -c.score):
        if c.a.client_id in has_next or c.b.client_id in has_prev:
            continue
        has_next.add(c.a.client_id)
        has_prev.add(c.b.client_id)
        chosen.append(c)
    return chosen


def chains(matched: Sequence[Candidate]) -> List[List[int]]:
    """Matched pairs joined end to end; only chains of three tracks or more."""
    nxt = {c.a.client_id: c.b.client_id for c in matched}
    prev = {c.b.client_id: c.a.client_id for c in matched}
    out = []
    for start in nxt:
        if start in prev:
            continue
        chain = [start]
        while chain[-1] in nxt and len(chain) < 1000:
            chain.append(nxt[chain[-1]])
        if len(chain) >= 3:
            out.append(chain)
    return out


# --- Reviewed pairs ------------------------------------------------------------------------------------

DECISIONS = ("merged", "rejected", "dismissed")
_LOCK = threading.Lock()


class CheckIdStore:
    """``{root}/check_id/{job_id}.json``: ``{"reviewed": {"<a>-<b>": {...}}}`` by CVAT server ids."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root) / "check_id"

    def _path(self, job_id: int) -> Path:
        return self.root / f"{int(job_id)}.json"

    def read(self, job_id: int) -> Dict[str, Dict[str, Any]]:
        path = self._path(job_id)
        if not path.is_file():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        reviewed = data.get("reviewed", {}) if isinstance(data, dict) else {}
        return reviewed if isinstance(reviewed, dict) else {}

    def record(self, job_id: int, a_server: int, b_server: int, decision: str,
               extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Store a decision; ``decision`` ``reopen`` forgets the pair."""
        key = pair_key(a_server, b_server)
        if key is None:
            raise ValueError("both tracks need a server id")
        if decision not in DECISIONS + ("reopen",):
            raise ValueError(f"decision must be one of {', '.join(DECISIONS + ('reopen',))}")
        with _LOCK:
            reviewed = self.read(job_id)
            if decision == "reopen":
                reviewed.pop(key, None)
                entry: Dict[str, Any] = {"a": int(a_server), "b": int(b_server), "decision": "reopen"}
            else:
                entry = {"a": int(a_server), "b": int(b_server), "decision": decision,
                         "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
                if extra:
                    entry.update({k: v for k, v in extra.items() if k not in entry})
                reviewed[key] = entry
            self.root.mkdir(parents=True, exist_ok=True)
            tmp = self._path(job_id).with_suffix(".tmp")
            tmp.write_text(json.dumps({"reviewed": reviewed}, ensure_ascii=False, indent=1), encoding="utf-8")
            tmp.replace(self._path(job_id))
        return entry


def check_id(
    tracks: Dict[int, List[ToolBox]],
    clouds: Dict[int, FrameCloud],
    *,
    others: Dict[int, List[ToolBox]],
    reviewed: Dict[str, Dict[str, Any]],
    dt: float = 0.5,
    cfg: Optional[CheckIdConfig] = None,
) -> Dict[str, Any]:
    """Everything the CheckID panel shows: pairs to review (matched, best first), chains, reviewed pairs."""
    candidates = find_candidates(tracks, clouds, others=others, dt=dt, cfg=cfg)
    open_ = [c for c in candidates if c.key() is None or c.key() not in reviewed]
    matched = match(open_)
    chain_list = chains(matched)
    labels = {cid: items[0].label for cid, items in tracks.items() if items}
    by_pair = {(c.a.client_id, c.b.client_id): c for c in matched}
    chain_dicts = []
    for ch in chain_list:
        links = [by_pair[(x, y)] for x, y in zip(ch, ch[1:])]
        chain_dicts.append({
            "id": "chain:" + "->".join(str(t) for t in ch),
            "track_ids": ch,
            "pair_ids": [c.id for c in links],
            "related_ids": sorted({c.hidden_behind for c in links if c.hidden_behind is not None}),
            "label": labels.get(ch[0], ""),
        })
    summary = (f"CheckID: {len(matched)} pair(s) to review among {len(tracks)} track(s)"
               + (f", {len(chain_list)} chain(s)" if chain_list else "")
               + (f", {len(reviewed)} reviewed" if reviewed else "") + ".")
    return {
        "pairs": [c.to_dict() for c in matched],
        "chains": chain_dicts,
        "reviewed": list(reviewed.values()),
        "summary": summary,
    }


def tracks_from_boxes(boxes: Iterable[ToolBox]) -> Dict[int, List[ToolBox]]:
    return by_object(boxes)
