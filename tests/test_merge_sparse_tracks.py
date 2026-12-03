"""Merge rules on sparse tracks: every frame a CVAT track shows counts, not only its keyframes."""

from __future__ import annotations

import unittest
from typing import Any, Dict, List, Optional, Set

from app.core.enums import MergeMode
from app.cvat.merger import AnnotationMerger


def _cuboid16(x: float, y: float = 0.0) -> List[float]:
    return [x, y, -0.9, 0.0, 0.0, 0.0, 4.5, 1.9, 1.6] + [0.0] * 7


def _kf(frame: int, x: float, *, y: float = 0.0, outside: bool = False) -> Dict[str, Any]:
    return {
        "type": "cuboid", "frame": frame, "points": _cuboid16(x, y), "outside": outside,
        "occluded": False, "z_order": 0, "rotation": 0.0, "attributes": [],
    }


def _track(*kfs: Dict[str, Any], source: str = "auto", track_id: Optional[int] = None) -> Dict[str, Any]:
    track = {
        "label_id": 1, "frame": kfs[0]["frame"], "group": 0, "source": source,
        "attributes": [], "shapes": list(kfs),
    }
    if track_id is not None:
        track["id"] = track_id
    return track


def _shape(frame: int, x: float, *, y: float = 0.0, source: str = "manual") -> Dict[str, Any]:
    return {
        "type": "cuboid", "frame": frame, "label_id": 1, "points": _cuboid16(x, y), "source": source,
        "occluded": False, "z_order": 0, "rotation": 0.0, "group": 0, "attributes": [],
    }


def _merge(shapes, tracks, existing, mode, processed: Optional[Set[int]] = None):
    snapshot = {"shapes": [], "tracks": [], "tags": [], **existing}
    return AnnotationMerger().apply_merge_strategy(
        shapes, tracks, [], snapshot, mode, processed_frames=processed,
    )


class SparseCandidateTrackTests(unittest.TestCase):
    def test_skip_annotated_frames_sees_frames_between_keyframes(self) -> None:
        candidate = _track(_kf(0, 0.0), _kf(10, 15.0), _kf(11, 15.0, outside=True))
        existing = {"shapes": [_shape(5, 0.0, y=30.0)]}
        _s, tracks, _g, _d, rep = _merge([], [candidate], existing, MergeMode.SKIP_ANNOTATED_FRAMES)
        self.assertEqual(tracks, [])
        self.assertEqual(rep.manual_protected_skipped, 1)

    def test_a_closing_outside_keyframe_does_not_touch_the_next_frame(self) -> None:
        candidate = _track(_kf(0, 0.0), _kf(4, 6.0), _kf(5, 6.0, outside=True))
        existing = {"shapes": [_shape(5, 0.0, y=30.0)]}
        _s, tracks, _g, _d, _rep = _merge([], [candidate], existing, MergeMode.SKIP_ANNOTATED_FRAMES)
        self.assertEqual(len(tracks), 1)

    def test_duplicate_check_reads_the_first_frames_not_the_first_keyframes(self) -> None:
        candidate = _track(_kf(0, 0.0), _kf(20, 30.0), _kf(21, 30.0, outside=True))
        existing = {"shapes": [_shape(2, 3.0)]}  # CVAT shows the candidate at x = 3 on frame 2
        _s, tracks, _g, _d, rep = _merge([], [candidate], existing, MergeMode.SAFE_APPEND)
        self.assertEqual(tracks, [])
        self.assertEqual(rep.duplicate_skipped, 1)

    def test_dense_track_away_from_annotated_frames_is_kept(self) -> None:
        candidate = _track(*[_kf(f, 1.5 * f) for f in range(5)], _kf(5, 7.5, outside=True))
        existing = {"shapes": [_shape(8, 0.0, y=30.0)]}
        _s, tracks, _g, _d, _rep = _merge([], [candidate], existing, MergeMode.SKIP_ANNOTATED_FRAMES)
        self.assertEqual(len(tracks), 1)


class SparseExistingTrackTests(unittest.TestCase):
    def test_frames_between_keyframes_of_an_existing_track_count_as_annotated(self) -> None:
        human = _track(_kf(0, 0.0, y=40.0), _kf(10, 10.0, y=40.0), _kf(11, 10.0, y=40.0, outside=True),
                       source="manual")
        shapes, _t, _g, _d, rep = _merge(
            [_shape(5, 0.0, source="auto")], [], {"tracks": [human]}, MergeMode.SKIP_ANNOTATED_FRAMES,
        )
        self.assertEqual(shapes, [])
        self.assertEqual(rep.manual_protected_skipped, 1)

    def test_existing_track_boxes_between_keyframes_block_duplicates(self) -> None:
        human = _track(_kf(0, 0.0), _kf(10, 10.0), _kf(11, 10.0, outside=True), source="manual")
        shapes, _t, _g, _d, rep = _merge(
            [_shape(5, 5.0, source="auto")], [], {"tracks": [human]}, MergeMode.SAFE_APPEND,
        )
        self.assertEqual(shapes, [])
        self.assertEqual(rep.duplicate_skipped, 1)

    def test_an_open_ended_track_stays_on_screen(self) -> None:
        human = _track(_kf(2, 4.0), source="manual")
        shapes, _t, _g, _d, rep = _merge(
            [_shape(8, 4.0, source="auto")], [], {"tracks": [human]}, MergeMode.SAFE_APPEND,
        )
        self.assertEqual(shapes, [])
        self.assertEqual(rep.duplicate_skipped, 1)

    def test_frames_between_keyframes_of_a_2d_track_count_as_annotated(self) -> None:
        rect = lambda frame, x, outside=False: {  # noqa: E731
            "type": "rectangle", "frame": frame, "points": [x, 0.0, x + 10.0, 10.0], "outside": outside}
        human = {"label_id": 1, "frame": 0, "group": 0, "source": "manual", "attributes": [],
                 "shapes": [rect(0, 0.0), rect(10, 50.0), rect(11, 50.0, outside=True)]}
        candidate = {**rect(5, 300.0), "label_id": 1, "source": "auto", "occluded": False, "z_order": 0,
                     "rotation": 0.0, "group": 0, "attributes": []}
        shapes, _t, _g, _d, rep = _merge([candidate], [], {"tracks": [human]}, MergeMode.SKIP_ANNOTATED_FRAMES)
        self.assertEqual(shapes, [])
        self.assertEqual(rep.manual_protected_skipped, 1)

    def test_nothing_is_shown_after_an_outside_keyframe(self) -> None:
        human = _track(_kf(0, 0.0), _kf(1, 0.0, outside=True), source="manual")
        shapes, _t, _g, _d, _rep = _merge(
            [_shape(5, 0.0, source="auto")], [], {"tracks": [human]}, MergeMode.SKIP_ANNOTATED_FRAMES,
        )
        self.assertEqual(len(shapes), 1)


class ReplaceAutoScopeTests(unittest.TestCase):
    def test_scope_uses_the_frames_a_track_covers(self) -> None:
        old_auto = _track(_kf(0, 0.0), _kf(20, 30.0), _kf(21, 30.0, outside=True), track_id=7)
        _s, _t, _g, to_delete, _rep = _merge(
            [], [], {"tracks": [old_auto]}, MergeMode.REPLACE_AUTO_ONLY, processed={8, 9, 10},
        )
        self.assertEqual(to_delete["tracks"], [7])

    def test_a_closing_marker_alone_is_out_of_scope(self) -> None:
        old_auto = _track(_kf(0, 0.0), _kf(4, 6.0), _kf(5, 6.0, outside=True), track_id=7)
        _s, _t, _g, to_delete, _rep = _merge(
            [], [], {"tracks": [old_auto]}, MergeMode.REPLACE_AUTO_ONLY, processed={5, 6, 7},
        )
        self.assertEqual(to_delete["tracks"], [])

    def test_an_open_tail_does_not_pull_an_auto_track_into_scope(self) -> None:
        old_auto = _track(_kf(0, 0.0), _kf(5, 7.5), track_id=7)   # left open: CVAT shows it to the end
        _s, _t, _g, to_delete, _rep = _merge(
            [], [], {"tracks": [old_auto]}, MergeMode.REPLACE_AUTO_ONLY, processed={8, 9},
        )
        self.assertEqual(to_delete["tracks"], [])

    def test_manual_tracks_are_never_replaced(self) -> None:
        human = _track(_kf(0, 0.0), _kf(20, 30.0), source="manual", track_id=8)
        _s, _t, _g, to_delete, _rep = _merge(
            [], [], {"tracks": [human]}, MergeMode.REPLACE_AUTO_ONLY, processed={8},
        )
        self.assertEqual(to_delete["tracks"], [])


if __name__ == "__main__":
    unittest.main()
