"""CVAT annotation validation, non-destructive merging, chunked PATCH, and surgical undo."""

from __future__ import annotations

import json
import logging
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Set, Tuple

import numpy as np
from cvat_sdk.masks import decode_mask, encode_mask

from app.core.enums import MergeMode, ShapeType
from app.core.exceptions import CVATCompatibilityError, ValidationError
from app.core.ir import (
    CanonicalShape,
    CanonicalTag,
    CanonicalTrack,
    IRRecord,
    UploadReceipt,
    ValidationIssue,
    ValidationReport,
)
from app.cvat.client import CVATClient
from app.cvat.task_service import CVATAttributeSpec, CVATLabelInfo, TaskMetadata
from app.cvat.track_interpolation import track_frame_shapes

logger = logging.getLogger(__name__)


def compute_bbox_from_shape(shape_type: str, points: Sequence[float]) -> Optional[Tuple[float, float, float, float]]:
    """Extract axis-aligned ``(x1, y1, x2, y2)`` bounding box for overlap checks."""
    if not points:
        return None
    if shape_type == ShapeType.RECTANGLE.value:
        if len(points) < 4:
            return None
        return float(points[0]), float(points[1]), float(points[2]), float(points[3])
    if shape_type == ShapeType.MASK.value:
        if len(points) < 5:
            return None
        return float(points[-4]), float(points[-3]), float(points[-2]), float(points[-1])
    if len(points) >= 2:
        xs = [float(points[i]) for i in range(0, len(points) - 1, 2)]
        ys = [float(points[i + 1]) for i in range(0, len(points) - 1, 2)]
        if xs and ys:
            return min(xs), min(ys), max(xs), max(ys)
    return None


def compute_iou(box_a: Tuple[float, float, float, float], box_b: Tuple[float, float, float, float]) -> float:
    """Compute IoU between two ``(x1, y1, x2, y2)`` bounding boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def _cuboid16_bev_iou(pts_a: Sequence[float], pts_b: Sequence[float]) -> float:
    """Compute oriented 3D BEV IoU between two 16-float CVAT cuboid point arrays."""
    if len(pts_a) < 9 or len(pts_b) < 9:
        return 0.0
    ax, ay, az = float(pts_a[0]), float(pts_a[1]), float(pts_a[2])
    bx, by, bz = float(pts_b[0]), float(pts_b[1]), float(pts_b[2])
    if abs(az - bz) > 2.0:
        return 0.0
    al, aw = float(pts_a[6]), float(pts_a[7])
    bl, bw = float(pts_b[6]), float(pts_b[7])
    if al <= 0.0 or aw <= 0.0 or bl <= 0.0 or bw <= 0.0:
        return 0.0
    if math.hypot(ax - bx, ay - by) > 0.5 * (math.hypot(al, aw) + math.hypot(bl, bw)) + 1e-4:
        return 0.0

    import cv2

    r1 = ((ax, ay), (al, aw), math.degrees(float(pts_a[5])))
    r2 = ((bx, by), (bl, bw), math.degrees(float(pts_b[5])))
    inter_area = 0.0
    try:
        res_type, inter_pts = cv2.rotatedRectangleIntersection(r1, r2)
        if res_type != cv2.INTERSECT_NONE and inter_pts is not None and len(inter_pts) >= 3:
            inter_area = float(cv2.contourArea(cv2.convexHull(inter_pts)))
    except Exception:
        inter_area = 0.0
    if inter_area <= 0.0:
        return 0.0
    a1 = max(1e-6, al * aw)
    a2 = max(1e-6, bl * bw)
    return float(inter_area / max(1e-6, a1 + a2 - inter_area))


def _last_frame_of_interest(
    shapes: Sequence[Dict[str, Any]],
    tracks: Sequence[Dict[str, Any]],
    tags: Sequence[Dict[str, Any]],
    processed_frames: Optional[Set[int]],
) -> int:
    """Last frame any merge decision looks at: no candidate or processed frame lies after it."""
    frames = [int(sh["frame"]) for sh in shapes]
    frames += [int(k["frame"]) for tr in tracks for k in tr.get("shapes") or []]
    frames += [int(tg["frame"]) for tg in tags]
    frames += list(processed_frames or ())
    return max(frames, default=-1)


def _frames_up_to_last_keyframe(track: Dict[str, Any]) -> Set[int]:
    """Frames a track shows from its first to its last keyframe, leaving out an open tail."""
    shapes = track.get("shapes") or []
    last_keyframe = max((int(s.get("frame", -1)) for s in shapes), default=-1)
    return {s.frame for s in track_frame_shapes(shapes, last_keyframe)}


def encode_mask_to_cvat_rle(binary_mask: np.ndarray) -> Tuple[List[float], Tuple[int, int, int, int]]:
    """Encode a 2D boolean mask into CVAT cropped row-major RLE points via ``cvat_sdk.masks.encode_mask``."""
    mask_bool = np.asarray(binary_mask, dtype=bool)
    if mask_bool.ndim != 2 or not np.any(mask_bool):
        raise ValueError("Cannot encode empty or non-2D mask.")
    encoded = [float(v) for v in encode_mask(mask_bool)]
    x1, y1, x2, y2 = int(encoded[-4]), int(encoded[-3]), int(encoded[-2]), int(encoded[-1])
    return encoded, (x1, y1, x2, y2)


def decode_cvat_rle_to_mask(points: Sequence[float], width: int, height: int) -> np.ndarray:
    """Decode CVAT mask points back into a 2D boolean numpy array."""
    return decode_mask([int(round(v)) for v in points], image_width=width, image_height=height)


def _clamp_point(x: float, y: float, width: int, height: int) -> tuple[float, float, bool]:
    overshoot = max(0.0 - x, x - width, 0.0 - y, y - height)
    clamped = overshoot > 0.0
    return min(max(x, 0.0), float(width)), min(max(y, 0.0), float(height)), clamped


def _resolve_label(
    raw_name: str,
    exact_map: Dict[str, CVATLabelInfo],
    lower_map: Dict[str, CVATLabelInfo],
) -> tuple[Optional[CVATLabelInfo], Optional[str]]:
    if raw_name in exact_map:
        return exact_map[raw_name], None
    key = raw_name.strip().lower()
    if key in lower_map:
        matched = lower_map[key]
        return matched, f"Matched label {raw_name!r} case-insensitively to CVAT label {matched.name!r}."
    return None, None


def _convert_attributes(
    raw_attrs: Dict[str, Any],
    specs: List[CVATAttributeSpec],
    warnings: List[ValidationIssue],
    frame: Optional[int],
    label_name: str,
) -> List[Dict[str, Any]]:
    if not raw_attrs:
        return []
    spec_by_name = {s.name: s for s in specs}
    spec_by_lower = {s.name.lower(): s for s in specs}
    out: List[Dict[str, Any]] = []
    for k, v in raw_attrs.items():
        spec = spec_by_name.get(str(k)) or spec_by_lower.get(str(k).lower())
        if spec is None:
            warnings.append(
                ValidationIssue(
                    severity="warning",
                    code="UNKNOWN_ATTRIBUTE",
                    message=f"Dropped unknown attribute {k!r} for label {label_name!r}.",
                    frame=frame,
                    label=label_name,
                )
            )
            continue
        if isinstance(v, bool):
            str_val = "true" if v else "false"
        else:
            str_val = str(v)
        if spec.input_type == "select" and spec.values and str_val not in spec.values:
            warnings.append(
                ValidationIssue(
                    severity="warning",
                    code="INVALID_ATTRIBUTE_VALUE",
                    message=f"Attribute {spec.name!r} value {str_val!r} not in {spec.values}; omitted.",
                    frame=frame,
                    label=label_name,
                )
            )
            continue
        out.append({"spec_id": spec.id, "value": str_val})
    return out


class AnnotationMerger:
    """Validates Canonical IR, applies non-destructive merge rules, uploads via PATCH, and handles Surgical Undo."""

    def __init__(self, chunk_size: int = 100) -> None:
        self.chunk_size = max(10, int(chunk_size))

    def validate_and_build_candidates(
        self,
        records: Iterable[IRRecord],
        task_meta: TaskMetadata,
        *,
        frame_sizes_override: Optional[Dict[int, Tuple[int, int]]] = None,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], ValidationReport]:
        """Convert Canonical IR into validated CVAT API dicts (still pre-merge-filter)."""
        exact_labels = {lbl.name: lbl for lbl in task_meta.labels}
        lower_labels = {lbl.name.lower(): lbl for lbl in task_meta.labels}
        active_set = set(task_meta.active_frames)
        deleted_set = set(task_meta.deleted_frames)
        frame_sizes = dict(task_meta.frame_sizes)
        if frame_sizes_override:
            frame_sizes.update(frame_sizes_override)

        errors: List[ValidationIssue] = []
        warnings: List[ValidationIssue] = []
        warn_seen: Set[Tuple[str, str]] = set()
        shapes_out: List[Dict[str, Any]] = []
        tracks_out: List[Dict[str, Any]] = []
        tags_out: List[Dict[str, Any]] = []
        label_counts: Dict[str, int] = {}
        dropped = 0
        total_input = 0

        def add_warning(code: str, msg: str, frame: Optional[int], label: Optional[str]) -> None:
            key = (code, f"{msg}:{label}")
            if key not in warn_seen:
                warn_seen.add(key)
                warnings.append(ValidationIssue(severity="warning", code=code, message=msg, frame=frame, label=label))

        def get_wh(frame: int) -> Tuple[int, int]:
            if frame in frame_sizes:
                return frame_sizes[frame]
            if frame_sizes:
                return next(iter(frame_sizes.values()))
            return 10000, 10000

        def validate_geometry(
            shape_type: ShapeType,
            pts: List[float],
            frame: int,
            label_name: str,
        ) -> Optional[List[float]]:
            if not all(isinstance(p, (int, float)) and math.isfinite(p) for p in pts):
                return None
            w, h = get_wh(frame)

            if shape_type == ShapeType.RECTANGLE:
                if len(pts) != 4:
                    return None
                x1, y1, x2, y2 = float(pts[0]), float(pts[1]), float(pts[2]), float(pts[3])
                if x2 < x1:
                    x1, x2 = x2, x1
                if y2 < y1:
                    y1, y2 = y2, y1
                cx1, cy1, c1 = _clamp_point(x1, y1, w, h)
                cx2, cy2, c2 = _clamp_point(x2, y2, w, h)
                if c1 or c2:
                    add_warning("CLAMPED_COORDS", f"Clamped rectangle coordinates to [0..{w}]x[0..{h}].", frame, label_name)
                if cx2 - cx1 < 1.0 or cy2 - cy1 < 1.0:
                    return None
                return [round(cx1, 2), round(cy1, 2), round(cx2, 2), round(cy2, 2)]

            if shape_type == ShapeType.POLYGON:
                if len(pts) < 6 or len(pts) % 2 != 0:
                    return None
                clamped_pts: List[float] = []
                any_clamped = False
                for i in range(0, len(pts), 2):
                    cx, cy, c = _clamp_point(float(pts[i]), float(pts[i + 1]), w, h)
                    any_clamped = any_clamped or c
                    clamped_pts.extend([round(cx, 2), round(cy, 2)])
                if any_clamped:
                    add_warning("CLAMPED_COORDS", "Clamped polygon coordinates to frame bounds.", frame, label_name)
                xs = clamped_pts[0::2]
                ys = clamped_pts[1::2]
                if max(xs) - min(xs) < 1.0 and max(ys) - min(ys) < 1.0:
                    return None
                return clamped_pts

            if shape_type == ShapeType.POLYLINE:
                if len(pts) < 4 or len(pts) % 2 != 0:
                    return None
                clamped_pts = []
                for i in range(0, len(pts), 2):
                    cx, cy, _ = _clamp_point(float(pts[i]), float(pts[i + 1]), w, h)
                    clamped_pts.extend([round(cx, 2), round(cy, 2)])
                return clamped_pts

            if shape_type == ShapeType.POINTS:
                if len(pts) < 2 or len(pts) % 2 != 0:
                    return None
                clamped_pts = []
                for i in range(0, len(pts), 2):
                    cx, cy, _ = _clamp_point(float(pts[i]), float(pts[i + 1]), w, h)
                    clamped_pts.extend([round(cx, 2), round(cy, 2)])
                return clamped_pts

            if shape_type == ShapeType.MASK:
                if len(pts) < 5:
                    return None
                rle = [int(round(v)) for v in pts[:-4]]
                x1, y1, x2, y2 = [int(round(v)) for v in pts[-4:]]
                if x2 < x1 or y2 < y1 or any(v < 0 for v in rle):
                    return None
                if x1 < 0 or y1 < 0 or x2 >= w or y2 >= h:
                    return None
                expected_area = (x2 - x1 + 1) * (y2 - y1 + 1)
                if sum(rle) != expected_area:
                    return None
                return [float(v) for v in (*rle, x1, y1, x2, y2)]

            if shape_type == ShapeType.CUBOID:
                if len(pts) != 16:
                    return None
                # CVAT 3D cuboid points: [x, y, z, rx, ry, rz, l, w, h, 0, 0, 0, 0, 0, 0, 0]
                if float(pts[6]) <= 0.0 or float(pts[7]) <= 0.0 or float(pts[8]) <= 0.0:
                    return None
                return [round(float(v), 4) for v in pts]

            return None

        for rec in records:
            total_input += 1
            label_info, case_warn = _resolve_label(rec.label, exact_labels, lower_labels)
            if label_info is None:
                dropped += 1
                add_warning(
                    "UNMAPPED_LABEL",
                    f"Prediction label {rec.label!r} does not exist on CVAT task #{task_meta.task_id}.",
                    getattr(rec, "frame", None),
                    rec.label,
                )
                continue
            if case_warn:
                add_warning("CASE_INSENSITIVE_LABEL", case_warn, getattr(rec, "frame", None), label_info.name)

            if isinstance(rec, CanonicalTag):
                if rec.frame in deleted_set or (active_set and rec.frame not in active_set):
                    dropped += 1
                    add_warning("INVALID_FRAME", f"Tag frame {rec.frame} is deleted or out of task bounds.", rec.frame, label_info.name)
                    continue
                tags_out.append(
                    {
                        "label_id": label_info.id,
                        "frame": int(rec.frame),
                        "group": 0,
                        "source": "auto",
                        "attributes": _convert_attributes(
                            rec.attributes, label_info.attributes, warnings, rec.frame, label_info.name
                        ),
                    }
                )
                label_counts[label_info.name] = label_counts.get(label_info.name, 0) + 1
                continue

            if isinstance(rec, CanonicalShape):
                if rec.frame in deleted_set or (active_set and rec.frame not in active_set):
                    dropped += 1
                    add_warning("INVALID_FRAME", f"Shape frame {rec.frame} is deleted or out of task bounds.", rec.frame, label_info.name)
                    continue

                if rec.shape_type == ShapeType.SKELETON:
                    sub_exact = {s.name: s for s in label_info.sublabels}
                    sub_lower = {s.name.lower(): s for s in label_info.sublabels}
                    if not sub_exact:
                        dropped += 1
                        errors.append(
                            ValidationIssue(
                                severity="error",
                                code="MISSING_SKELETON_SUBLABELS",
                                message=f"CVAT label {label_info.name!r} has no skeleton sublabels defined.",
                                frame=rec.frame,
                                label=label_info.name,
                            )
                        )
                        continue
                    elements_out: List[Dict[str, Any]] = []
                    for el in rec.elements:
                        sub = sub_exact.get(el.label) or sub_lower.get(el.label.lower())
                        if sub is None:
                            continue
                        valid_pts = validate_geometry(ShapeType.POINTS, el.points, rec.frame, sub.name)
                        if valid_pts is None:
                            continue
                        elements_out.append(
                            {
                                "type": "points",
                                "label_id": sub.id,
                                "frame": int(rec.frame),
                                "points": valid_pts,
                                "occluded": bool(el.occluded),
                                "outside": bool(el.outside),
                                "z_order": int(el.z_order),
                                "rotation": float(el.rotation),
                                "group": 0,
                                "source": "auto",
                                "attributes": _convert_attributes(
                                    el.attributes, sub.attributes, warnings, rec.frame, sub.name
                                ),
                            }
                        )
                    if not elements_out:
                        dropped += 1
                        continue
                    shapes_out.append(
                        {
                            "type": "skeleton",
                            "label_id": label_info.id,
                            "frame": int(rec.frame),
                            "points": [],
                            "occluded": bool(rec.occluded),
                            "outside": bool(rec.outside),
                            "z_order": int(rec.z_order),
                            "rotation": 0.0,
                            "group": int(rec.group),
                            "source": "auto",
                            "attributes": _convert_attributes(
                                rec.attributes, label_info.attributes, warnings, rec.frame, label_info.name
                            ),
                            "elements": elements_out,
                        }
                    )
                    label_counts[label_info.name] = label_counts.get(label_info.name, 0) + 1
                    continue

                valid_pts = validate_geometry(rec.shape_type, rec.points, rec.frame, label_info.name)
                if valid_pts is None:
                    dropped += 1
                    add_warning(
                        "DEGENERATE_GEOMETRY",
                        f"Dropped invalid {rec.shape_type.value} geometry on frame {rec.frame}.",
                        rec.frame,
                        label_info.name,
                    )
                    continue

                shapes_out.append(
                    {
                        "type": rec.shape_type.value,
                        "label_id": label_info.id,
                        "frame": int(rec.frame),
                        "points": valid_pts,
                        "occluded": bool(rec.occluded),
                        "outside": bool(rec.outside),
                        "z_order": int(rec.z_order),
                        "rotation": float(rec.rotation),
                        "group": int(rec.group),
                        "source": "auto",
                        "attributes": _convert_attributes(
                            rec.attributes, label_info.attributes, warnings, rec.frame, label_info.name
                        ),
                    }
                )
                label_counts[label_info.name] = label_counts.get(label_info.name, 0) + 1
                continue

            if isinstance(rec, CanonicalTrack):
                sorted_kfs = sorted(rec.keyframes, key=lambda k: k.frame)
                valid_kfs: List[Dict[str, Any]] = []
                for kf in sorted_kfs:
                    if kf.frame in deleted_set or (active_set and kf.frame not in active_set):
                        continue
                    valid_pts = validate_geometry(kf.shape_type, kf.points, kf.frame, label_info.name)
                    if valid_pts is None:
                        continue
                    valid_kfs.append(
                        {
                            "type": kf.shape_type.value,
                            "frame": int(kf.frame),
                            "points": valid_pts,
                            "occluded": bool(kf.occluded),
                            "outside": bool(kf.outside),
                            "z_order": int(kf.z_order),
                            "rotation": float(kf.rotation),
                            "attributes": _convert_attributes(
                                kf.attributes, label_info.attributes, warnings, kf.frame, label_info.name
                            ),
                        }
                    )
                if not valid_kfs:
                    dropped += 1
                    continue

                # Ensure CVAT interpolation track closes cleanly after the last active observation.
                last_kf = valid_kfs[-1]
                next_frame = last_kf["frame"] + 1
                if (
                    not last_kf["outside"]
                    and next_frame < task_meta.total_frames
                    and next_frame not in deleted_set
                    and (not active_set or next_frame in active_set)
                ):
                    closing = dict(last_kf)
                    closing["frame"] = next_frame
                    closing["outside"] = True
                    valid_kfs.append(closing)

                tracks_out.append(
                    {
                        "label_id": label_info.id,
                        "frame": valid_kfs[0]["frame"],
                        "group": int(rec.group),
                        "source": "auto",
                        "attributes": _convert_attributes(
                            rec.attributes, label_info.attributes, warnings, valid_kfs[0]["frame"], label_info.name
                        ),
                        "shapes": valid_kfs,
                    }
                )
                label_counts[label_info.name] = label_counts.get(label_info.name, 0) + 1

        if total_input > 0 and (len(shapes_out) + len(tracks_out) + len(tags_out)) == 0:
            errors.append(
                ValidationIssue(
                    severity="error",
                    code="ALL_PREDICTIONS_INVALID",
                    message="All generated predictions were invalid or unmapped to CVAT task labels.",
                )
            )

        report = ValidationReport(
            valid=len(errors) == 0,
            total_shapes=len(shapes_out),
            total_tracks=len(tracks_out),
            total_tags=len(tags_out),
            dropped_invalid=dropped,
            errors=errors,
            warnings=warnings,
            label_breakdown=label_counts,
        )
        return shapes_out, tracks_out, tags_out, report

    def apply_merge_strategy(
        self,
        shapes: List[Dict[str, Any]],
        tracks: List[Dict[str, Any]],
        tags: List[Dict[str, Any]],
        existing_annotations: Dict[str, Any],
        merge_mode: MergeMode,
        *,
        report: Optional[ValidationReport] = None,
        processed_frames: Optional[Set[int]] = None,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, List[int]], ValidationReport]:
        """Filter candidates against existing CVAT annotations without harming human work.

        A track counts on every frame CVAT shows it: its visible keyframes, the frames CVAT
        interpolates between them and, for a track left open, the frames after its last
        keyframe. Sparse keyframes, from this pipeline or drawn by a person, therefore get the
        same protection as a track with a keyframe on every frame. Only the scope of
        ``REPLACE_AUTO_ONLY``, which deletes, leaves the open tail out.
        """
        rep = report or ValidationReport(valid=True)
        horizon = _last_frame_of_interest(shapes, tracks, tags, processed_frames)

        existing_shapes = existing_annotations.get("shapes") or []
        existing_tracks = existing_annotations.get("tracks") or []
        existing_tags = existing_annotations.get("tags") or []

        to_delete: Dict[str, List[int]] = {"shapes": [], "tracks": [], "tags": []}
        remaining_shapes = list(existing_shapes)
        remaining_tracks = list(existing_tracks)
        remaining_tags = list(existing_tags)

        if merge_mode == MergeMode.REPLACE_AUTO_ONLY:
            kept_shapes: List[Dict[str, Any]] = []
            for sh in existing_shapes:
                sh_id = sh.get("id")
                is_auto = str(sh.get("source") or "").lower() == "auto"
                in_scope = processed_frames is None or int(sh.get("frame", -1)) in processed_frames
                if is_auto and in_scope and sh_id is not None:
                    to_delete["shapes"].append(int(sh_id))
                else:
                    kept_shapes.append(sh)
            remaining_shapes = kept_shapes

            kept_tracks: List[Dict[str, Any]] = []
            for tr in existing_tracks:
                tr_id = tr.get("id")
                is_auto = str(tr.get("source") or "").lower() == "auto"
                # Deleting is destructive, so the open tail of a track does not pull it into scope.
                in_scope = processed_frames is None or bool(_frames_up_to_last_keyframe(tr) & processed_frames)
                if is_auto and in_scope and tr_id is not None:
                    to_delete["tracks"].append(int(tr_id))
                else:
                    kept_tracks.append(tr)
            remaining_tracks = kept_tracks

            kept_tags: List[Dict[str, Any]] = []
            for tg in existing_tags:
                tg_id = tg.get("id")
                is_auto = str(tg.get("source") or "").lower() == "auto"
                in_scope = processed_frames is None or int(tg.get("frame", -1)) in processed_frames
                if is_auto and in_scope and tg_id is not None:
                    to_delete["tags"].append(int(tg_id))
                else:
                    kept_tags.append(tg)
            remaining_tags = kept_tags

        annotated_frames: Set[int] = set()
        # Index existing frame boxes/cuboids/tags for dedup and manual protection checks.
        existing_boxes_by_frame: Dict[int, List[Tuple[int, str, bool, Tuple[float, float, float, float]]]] = {}
        existing_cuboids_by_frame: Dict[int, List[Tuple[int, bool, List[float]]]] = {}
        existing_tags_set: Set[Tuple[int, int]] = set()

        for sh in remaining_shapes:
            fr = int(sh.get("frame", -1))
            if fr < 0:
                continue
            annotated_frames.add(fr)
            sh_type = str(sh.get("type") or "")
            sh_pts = sh.get("points") or []
            is_manual = str(sh.get("source") or "").lower() != "auto"
            if sh_type == "cuboid" and len(sh_pts) >= 9:
                existing_cuboids_by_frame.setdefault(fr, []).append(
                    (int(sh.get("label_id", -1)), is_manual, [float(v) for v in sh_pts[:9]])
                )
            box = compute_bbox_from_shape(sh_type, sh_pts)
            if box is not None:
                existing_boxes_by_frame.setdefault(fr, []).append(
                    (int(sh.get("label_id", -1)), sh_type, is_manual, box)
                )

        for tr in remaining_tracks:
            is_manual = str(tr.get("source") or "").lower() != "auto"
            lbl_id = int(tr.get("label_id", -1))
            for fr, ksh_type, ksh_pts, _keyframe in track_frame_shapes(tr.get("shapes") or [], horizon):
                annotated_frames.add(fr)
                if ksh_pts is None:
                    continue
                if ksh_type == "cuboid" and len(ksh_pts) >= 9:
                    existing_cuboids_by_frame.setdefault(fr, []).append((lbl_id, is_manual, ksh_pts[:9]))
                box = compute_bbox_from_shape(ksh_type, ksh_pts)
                if box is not None:
                    existing_boxes_by_frame.setdefault(fr, []).append(
                        (lbl_id, ksh_type, is_manual, box)
                    )

        for tg in remaining_tags:
            fr = int(tg.get("frame", -1))
            lbl_id = int(tg.get("label_id", -1))
            annotated_frames.add(fr)
            existing_tags_set.add((fr, lbl_id))

        final_shapes: List[Dict[str, Any]] = []
        final_tracks: List[Dict[str, Any]] = []
        final_tags: List[Dict[str, Any]] = []
        dup_skipped = 0
        manual_skipped = 0

        for sh in shapes:
            fr = int(sh["frame"])
            if merge_mode == MergeMode.SKIP_ANNOTATED_FRAMES and fr in annotated_frames:
                manual_skipped += 1
                continue

            skip = False
            if sh["type"] == "cuboid":
                cand_pts = sh.get("points") or []
                for ex_lbl, is_manual, ex_pts in existing_cuboids_by_frame.get(fr, []):
                    iou3d = _cuboid16_bev_iou(cand_pts, ex_pts)
                    if iou3d >= 0.50:  # two cuboids this close are one object, whatever their labels
                        dup_skipped += 1
                        skip = True
                        break
                    if is_manual and iou3d >= 0.85:
                        manual_skipped += 1
                        skip = True
                        break
            else:
                cand_box = compute_bbox_from_shape(sh["type"], sh.get("points") or [])
                if cand_box is not None:
                    for ex_lbl, ex_type, is_manual, ex_box in existing_boxes_by_frame.get(fr, []):
                        if ex_type == "cuboid":
                            continue
                        iou = compute_iou(cand_box, ex_box)
                        if ex_lbl == int(sh["label_id"]) and iou >= 0.65:
                            dup_skipped += 1
                            skip = True
                            break
                        if is_manual and iou >= 0.90:
                            manual_skipped += 1
                            skip = True
                            break
            if not skip:
                final_shapes.append(sh)

        for tr in tracks:
            shown = list(track_frame_shapes(tr.get("shapes") or [], horizon))
            if merge_mode == MergeMode.SKIP_ANNOTATED_FRAMES:
                if any(s.frame in annotated_frames for s in shown):
                    manual_skipped += 1
                    continue

            # Check overlap on the first frames the track shows against existing tracks/shapes
            matched_existing = False
            with_points = [(s.frame, s.kind, s.points) for s in shown if s.points is not None]
            for fr, k_type, k_pts in with_points[:5]:
                if k_type == "cuboid":
                    for ex_lbl, is_manual, ex_pts in existing_cuboids_by_frame.get(fr, []):
                        iou3d = _cuboid16_bev_iou(k_pts, ex_pts)
                        if iou3d >= 0.50:  # two cuboids this close are one object, whatever their labels
                            dup_skipped += 1
                            matched_existing = True
                            break
                        if is_manual and iou3d >= 0.85:
                            manual_skipped += 1
                            matched_existing = True
                            break
                    if matched_existing:
                        break
                    continue

                cand_box = compute_bbox_from_shape(k_type, k_pts)
                if cand_box is None:
                    continue
                for ex_lbl, ex_type, is_manual, ex_box in existing_boxes_by_frame.get(fr, []):
                    if ex_type == "cuboid":
                        continue
                    iou = compute_iou(cand_box, ex_box)
                    if ex_lbl == int(tr["label_id"]) and iou >= 0.65:
                        dup_skipped += 1
                        matched_existing = True
                        break
                    if is_manual and iou >= 0.90:
                        manual_skipped += 1
                        matched_existing = True
                        break
                if matched_existing:
                    break
            if not matched_existing:
                final_tracks.append(tr)

        for tg in tags:
            fr = int(tg["frame"])
            lbl = int(tg["label_id"])
            if merge_mode == MergeMode.SKIP_ANNOTATED_FRAMES and fr in annotated_frames:
                manual_skipped += 1
                continue
            if (fr, lbl) in existing_tags_set:
                dup_skipped += 1
                continue
            final_tags.append(tg)

        rep.total_shapes = len(final_shapes)
        rep.total_tracks = len(final_tracks)
        rep.total_tags = len(final_tags)
        rep.duplicate_skipped = dup_skipped
        rep.manual_protected_skipped = manual_skipped
        rep.auto_replaced_ids = to_delete
        return final_shapes, final_tracks, final_tags, to_delete, rep

    def upload_to_cvat(
        self,
        client: CVATClient,
        task_id: int,
        job_id: str,
        workspace_dir: Path,
        *,
        shapes: List[Dict[str, Any]],
        tracks: List[Dict[str, Any]],
        tags: List[Dict[str, Any]],
        to_delete: Dict[str, List[int]],
        merge_mode: MergeMode,
        existing_snapshot: Dict[str, Any],
        cvat_job_id: Optional[int] = None,
        use_job_endpoint: bool = False,
    ) -> UploadReceipt:
        """Create mandatory pre-upload backup, apply targeted deletes/creates in chunks, and persist receipt."""
        workspace_dir.mkdir(parents=True, exist_ok=True)
        now_iso = datetime.now(timezone.utc).isoformat()
        receipt = UploadReceipt(
            job_id=job_id,
            task_id=task_id,
            cvat_job_id=cvat_job_id,
            use_job_endpoint=use_job_endpoint,
            merge_mode=merge_mode.value,
            created_at=now_iso,
            backup_path="",
        )

        backup_file = workspace_dir / f"pre_upload_backup_{receipt.receipt_id}.json"
        with backup_file.open("w", encoding="utf-8") as fh:
            json.dump(existing_snapshot, fh, indent=2)
        if not backup_file.is_file() or backup_file.stat().st_size == 0:
            raise ValidationError("Pre-upload backup snapshot failed; upload aborted safely.")
        receipt.backup_path = str(backup_file)

        receipt_file = workspace_dir / f"upload_receipt_{receipt.receipt_id}.json"
        latest_receipt_file = workspace_dir / "latest_upload_receipt.json"

        def flush_receipt() -> None:
            text = receipt.model_dump_json(indent=2)
            receipt_file.write_text(text, encoding="utf-8")
            latest_receipt_file.write_text(text, encoding="utf-8")

        def build_chunks(kind: str, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            chunks: List[Dict[str, Any]] = []
            for i in range(0, len(items), self.chunk_size):
                chunks.append({kind: items[i : i + self.chunk_size]})
            return chunks

        snap_shapes = {
            int(item["id"]): item
            for item in (existing_snapshot.get("shapes") or [])
            if "id" in item
        }
        snap_tracks = {
            int(item["id"]): item
            for item in (existing_snapshot.get("tracks") or [])
            if "id" in item
        }
        snap_tags = {
            int(item["id"]): item
            for item in (existing_snapshot.get("tags") or [])
            if "id" in item
        }

        delete_chunks: List[Dict[str, Any]] = []
        del_shapes = to_delete.get("shapes") or []
        del_tracks = to_delete.get("tracks") or []
        del_tags = to_delete.get("tags") or []
        for idx in range(0, max(len(del_shapes), len(del_tracks), len(del_tags)), self.chunk_size):
            delete_chunks.append(
                {
                    "shapes": [snap_shapes.get(int(i), {"id": i}) for i in del_shapes[idx : idx + self.chunk_size]],
                    "tracks": [snap_tracks.get(int(i), {"id": i}) for i in del_tracks[idx : idx + self.chunk_size]],
                    "tags": [snap_tags.get(int(i), {"id": i}) for i in del_tags[idx : idx + self.chunk_size]],
                }
            )
        create_chunks = (
            build_chunks("shapes", shapes)
            + build_chunks("tracks", tracks)
            + build_chunks("tags", tags)
        )
        receipt.chunks_total = len(delete_chunks) + len(create_chunks)
        flush_receipt()

        def _patch(action: Literal["create", "delete", "update"], payload: Dict[str, Any]) -> Dict[str, Any]:
            if receipt.use_job_endpoint and cvat_job_id is not None:
                return client.patch_job_annotations(cvat_job_id, action, payload)
            try:
                return client.patch_task_annotations(task_id, action, payload)
            except PermissionError:
                if cvat_job_id is None:
                    raise
                receipt.use_job_endpoint = True
                return client.patch_job_annotations(cvat_job_id, action, payload)

        try:
            for dchunk in delete_chunks:
                resp = _patch("delete", dchunk)
                receipt.deleted_auto_shape_ids.extend(
                    int(item["id"]) for item in dchunk.get("shapes", []) if "id" in item
                )
                receipt.deleted_auto_track_ids.extend(
                    int(item["id"]) for item in dchunk.get("tracks", []) if "id" in item
                )
                receipt.deleted_auto_tag_ids.extend(
                    int(item["id"]) for item in dchunk.get("tags", []) if "id" in item
                )
                _ = resp
                receipt.chunks_completed += 1
                flush_receipt()

            for cchunk in create_chunks:
                resp = _patch("create", cchunk)
                receipt.created_shape_ids.extend(
                    int(item["id"]) for item in (resp.get("shapes") or []) if "id" in item
                )
                receipt.created_track_ids.extend(
                    int(item["id"]) for item in (resp.get("tracks") or []) if "id" in item
                )
                receipt.created_tag_ids.extend(
                    int(item["id"]) for item in (resp.get("tags") or []) if "id" in item
                )
                receipt.chunks_completed += 1
                flush_receipt()
        except Exception as exc:
            receipt.partial_failure = True
            receipt.error = str(exc)
            flush_receipt()
            raise

        return receipt

    def rollback_upload(
        self,
        client: CVATClient,
        receipt: UploadReceipt,
        workspace_dir: Path,
    ) -> UploadReceipt:
        """Surgical Undo: delete ONLY annotation IDs recorded in ``receipt``."""
        if receipt.rolled_back:
            return receipt

        s_ids = {int(i) for i in receipt.created_shape_ids}
        t_ids = {int(i) for i in receipt.created_track_ids}
        g_ids = {int(i) for i in receipt.created_tag_ids}

        # Real CVAT PATCH ?action=delete requires full serialized objects matching current server state.
        use_job = bool(receipt.use_job_endpoint and receipt.cvat_job_id is not None)
        if use_job:
            current = client.get_job_annotations(int(receipt.cvat_job_id))
        else:
            try:
                current = client.get_task_annotations(receipt.task_id)
            except PermissionError:
                if receipt.cvat_job_id is None:
                    raise
                use_job = True
                receipt.use_job_endpoint = True
                current = client.get_job_annotations(int(receipt.cvat_job_id))

        s_items = [sh for sh in (current.get("shapes") or []) if "id" in sh and int(sh["id"]) in s_ids]
        t_items = [tr for tr in (current.get("tracks") or []) if "id" in tr and int(tr["id"]) in t_ids]
        g_items = [tg for tg in (current.get("tags") or []) if "id" in tg and int(tg["id"]) in g_ids]

        max_len = max(len(s_items), len(t_items), len(g_items), 0)
        for idx in range(0, max_len, self.chunk_size):
            payload = {
                "shapes": s_items[idx : idx + self.chunk_size],
                "tracks": t_items[idx : idx + self.chunk_size],
                "tags": g_items[idx : idx + self.chunk_size],
            }
            if payload["shapes"] or payload["tracks"] or payload["tags"]:
                if use_job and receipt.cvat_job_id is not None:
                    client.patch_job_annotations(int(receipt.cvat_job_id), "delete", payload)
                else:
                    try:
                        client.patch_task_annotations(receipt.task_id, "delete", payload)
                    except PermissionError:
                        if receipt.cvat_job_id is None:
                            raise
                        use_job = True
                        receipt.use_job_endpoint = True
                        client.patch_job_annotations(int(receipt.cvat_job_id), "delete", payload)

        receipt.rolled_back = True
        receipt.rolled_back_at = datetime.now(timezone.utc).isoformat()
        text = receipt.model_dump_json(indent=2)
        (workspace_dir / f"upload_receipt_{receipt.receipt_id}.json").write_text(text, encoding="utf-8")
        latest = workspace_dir / "latest_upload_receipt.json"
        if latest.exists():
            latest.write_text(text, encoding="utf-8")
        return receipt
