"""Tune Auto QC thresholds with synthetic errors.

Take a set of cuboids treated as correct (a reviewed job, or GT), inject known errors of
each kind the rules target, run QC, and measure:

- recall per error kind: share of injected errors that QC reports with the right rule;
- new false alarms: boxes left untouched that get an issue they did not have before
  injection (issues on the clean set are reported separately: they are either real
  mistakes in the "correct" set or false alarms, and only a person can tell);
- a threshold sweep, so the team can pick thresholds from numbers instead of guesses.
"""

from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass, replace
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from app.modules.lidar_3d.qc_rules import QCConfig, QCCuboid, QCIssue, run_qc

ERROR_KINDS = ("size", "ground", "duplicate", "flip")
EXTRA_KINDS = ("small",)   # not part of the sweep: a whole box 25-40 % too small, judged on the points

Key = Tuple[int, Optional[int], Optional[int]]


def _key(b: QCCuboid) -> Key:
    return (b.frame, b.shape_id, b.track_id)


def _issue_keys(issues: Iterable[QCIssue]) -> Set[Key]:
    return {(i.frame, i.shape_id, i.track_id) for i in issues}


@dataclass
class InjectedError:
    kind: str
    key: Key                     # the box that carries the error (for duplicates: the copy)
    original_key: Optional[Key]  # the box it was copied from (duplicates only)
    detail: str


def inject_errors(
    boxes: Sequence[QCCuboid],
    rate: float = 0.08,
    seed: int = 0,
    kinds: Sequence[str] = ERROR_KINDS,
) -> Tuple[List[QCCuboid], List[InjectedError]]:
    """Copy ``boxes`` and inject about ``rate`` of each error kind (each box gets at most one)."""
    rng = random.Random(seed)
    out = list(boxes)
    free = list(range(len(out)))
    rng.shuffle(free)
    errors: List[InjectedError] = []
    n_each = max(1, int(round(rate * len(boxes))))
    next_id = -1
    track_len: Dict[int, int] = {}
    for b in boxes:
        if b.track_id is not None:
            track_len[b.track_id] = track_len.get(b.track_id, 0) + 1

    def take(pred: Callable[[QCCuboid], bool]) -> Optional[int]:
        for pos, idx in enumerate(free):
            if pred(out[idx]):
                free.pop(pos)
                return idx
        return None

    for kind in kinds:
        for _ in range(n_each):
            if kind == "size":
                idx = take(lambda b: True)
                if idx is None:
                    break
                b = out[idx]
                factor = rng.uniform(0.45, 0.65) if rng.random() < 0.5 else rng.uniform(1.6, 2.1)
                cx, cy, cz, l, w, h, yaw = b.box
                out[idx] = replace(b, box=(cx, cy, cz, l * factor, w, h, yaw))
                errors.append(InjectedError(kind, _key(b), None, f"length x{factor:.2f}"))
            elif kind == "ground":
                idx = take(lambda b: True)
                if idx is None:
                    break
                b = out[idx]
                shift = rng.uniform(0.45, 1.0) * (1 if rng.random() < 0.5 else -1)
                cx, cy, cz, l, w, h, yaw = b.box
                out[idx] = replace(b, box=(cx, cy, cz + shift, l, w, h, yaw))
                errors.append(InjectedError(kind, _key(b), None, f"z {shift:+.2f} m"))
            elif kind == "small":
                idx = take(lambda b: b.label.lower() != "barrier")
                if idx is None:
                    break
                b = out[idx]
                factor = rng.uniform(0.60, 0.75)
                cx, cy, cz, l, w, h, yaw = b.box
                out[idx] = replace(b, box=(cx, cy, cz, l * factor, w * factor, h, yaw))
                errors.append(InjectedError(kind, _key(b), None, f"length and width x{factor:.2f}"))
            elif kind == "duplicate":
                idx = take(lambda b: True)
                if idx is None:
                    break
                b = out[idx]
                ang = rng.uniform(0, 2 * math.pi)
                dist = rng.uniform(0.05, 0.35) * max(1.0, b.box[3] / 4.0)
                cx, cy, cz, l, w, h, yaw = b.box
                copy = QCCuboid(
                    frame=b.frame, label=b.label,
                    box=(cx + dist * math.cos(ang), cy + dist * math.sin(ang), cz,
                         l * rng.uniform(0.9, 1.1), w * rng.uniform(0.9, 1.1), h, yaw + rng.uniform(-0.15, 0.15)),
                    shape_id=next_id, track_id=None,
                )
                next_id -= 1
                out.append(copy)
                errors.append(InjectedError(kind, _key(copy), _key(b), f"copy {dist:.2f} m away"))
            elif kind == "flip":
                idx = take(lambda b: b.track_id is not None and track_len.get(b.track_id, 0) >= 2)
                if idx is None:
                    break
                b = out[idx]
                cx, cy, cz, l, w, h, yaw = b.box
                out[idx] = replace(b, box=(cx, cy, cz, l, w, h, yaw + math.pi))
                errors.append(InjectedError(kind, _key(b), None, "heading +180 deg"))
    return out, errors


# Rules that may legitimately report an injected error of each kind.
_RULES_FOR_KIND = {
    "size": ("size_abnormal", "track_size"),
    "ground": ("floating_or_sunk",),
    "duplicate": ("duplicate",),
    "flip": ("track_flip",),
    "small": ("points_outside",),
}


def _caught(err: InjectedError, issues: Sequence[QCIssue]) -> bool:
    rules = _RULES_FOR_KIND[err.kind]
    frame, shape_id, track_id = err.key
    for i in issues:
        if i.rule not in rules:
            continue
        if err.kind == "duplicate":
            ids = {i.shape_id, i.other_shape_id}
            orig_ids = {err.original_key[1], err.original_key[2]} if err.original_key else set()
            if i.frame == frame and (shape_id in ids or ids & (orig_ids - {None})):
                return True
        elif err.kind == "flip":
            # A one-frame flip shows as a jump into that frame and/or out of it.
            if i.track_id == track_id and i.frame in (frame, frame + 1):
                return True
        elif (i.frame, i.shape_id, i.track_id) == err.key:
            return True
    return False


@dataclass
class TuningResult:
    config: QCConfig
    recall: Dict[str, Optional[float]]
    injected: Dict[str, int]
    new_false_alarms: int
    untouched_boxes: int

    @property
    def false_alarm_rate(self) -> float:
        return self.new_false_alarms / self.untouched_boxes if self.untouched_boxes else 0.0

    def to_dict(self) -> Dict[str, object]:
        return {
            "config": {k: getattr(self.config, k) for k in (
                "float_gap_review_m", "float_gap_poor_m", "duplicate_iou_review",
                "duplicate_ios_review", "flip_threshold_deg")},
            "recall": self.recall,
            "injected": self.injected,
            "new_false_alarms": self.new_false_alarms,
            "untouched_boxes": self.untouched_boxes,
            "false_alarm_rate": round(self.false_alarm_rate, 4),
        }


def evaluate_config(
    clean: Sequence[QCCuboid],
    injected_boxes: Sequence[QCCuboid],
    errors: Sequence[InjectedError],
    cfg: QCConfig,
    points_for_frame: Optional[Callable[[int], Optional[np.ndarray]]] = None,
) -> TuningResult:
    baseline_keys = _issue_keys(run_qc(clean, points_for_frame, cfg).issues)
    issues = run_qc(injected_boxes, points_for_frame, cfg).issues

    recall: Dict[str, Optional[float]] = {}
    counts: Dict[str, int] = {}
    for kind in ERROR_KINDS:
        errs = [e for e in errors if e.kind == kind]
        counts[kind] = len(errs)
        recall[kind] = round(sum(_caught(e, issues) for e in errs) / len(errs), 4) if errs else None

    touched: Set[Key] = set()
    for e in errors:
        touched.add(e.key)
        if e.original_key:
            touched.add(e.original_key)
    untouched = [b for b in clean if _key(b) not in touched]
    untouched_keys = {_key(b) for b in untouched}
    new_alarms = {
        k for k in _issue_keys(issues) if k in untouched_keys and k not in baseline_keys
    }
    # A flip injected into a track also changes the jump seen by neighbouring frames.
    flip_tracks = {e.key[2] for e in errors if e.kind == "flip"}
    new_alarms = {k for k in new_alarms if k[2] not in flip_tracks}
    return TuningResult(cfg, recall, counts, len(new_alarms), len(untouched))


def sweep(
    clean: Sequence[QCCuboid],
    points_for_frame: Optional[Callable[[int], Optional[np.ndarray]]] = None,
    rate: float = 0.08,
    seeds: Sequence[int] = (0, 1, 2),
    float_gaps: Sequence[float] = (0.2, 0.3, 0.4, 0.5),
    dup_ious: Sequence[float] = (0.2, 0.3, 0.4),
) -> List[Dict[str, object]]:
    """Average recall and false alarms over seeds for each threshold combination."""
    injected_sets = [inject_errors(clean, rate=rate, seed=s) for s in seeds]
    rows: List[Dict[str, object]] = []
    for gap, iou in itertools.product(float_gaps, dup_ious):
        cfg = QCConfig(float_gap_review_m=gap, float_gap_poor_m=max(gap * 2, 0.6), duplicate_iou_review=iou)
        results = [evaluate_config(clean, boxes, errs, cfg, points_for_frame) for boxes, errs in injected_sets]
        recall: Dict[str, Optional[float]] = {}
        for kind in ERROR_KINDS:
            vals = [r.recall[kind] for r in results if r.recall[kind] is not None]
            recall[kind] = round(float(np.mean(vals)), 3) if vals else None
        rows.append({
            "float_gap_review_m": gap,
            "duplicate_iou_review": iou,
            "recall": recall,
            "false_alarm_rate": round(float(np.mean([r.false_alarm_rate for r in results])), 4),
            "new_false_alarms": round(float(np.mean([r.new_false_alarms for r in results])), 1),
        })
    return rows
