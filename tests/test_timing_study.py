"""Timing study: what the report reads from CVAT, and how it scores a clip."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import timing_study as ts  # noqa: E402


def kf(frame, x, yaw=0.0, outside=False, size=(4.5, 1.9, 1.6)):
    return {"type": "cuboid", "frame": frame, "outside": outside, "points": [x, 0.0, 0.0, 0.0, 0.0, yaw, *size] + [0.0] * 7}


class TestTimingStudy(unittest.TestCase):
    def test_every_way_and_clip_is_balanced(self) -> None:
        for step in range(3):
            self.assertEqual({o[step][0] for o in ts.ORDERS.values()}, set(ts.WAYS))
        pairs = [p for o in ts.ORDERS.values() for p in o]
        self.assertEqual(len(set(pairs)), 9)
        for order in ts.ORDERS.values():
            self.assertEqual(({w for w, _ in order}, {c for _, c in order}), (set(ts.WAYS), set(ts.CLIPS)))

    def test_interpolates_between_keyframes_the_short_way_round(self) -> None:
        ann = {"tracks": [{"label_id": 1, "shapes": [kf(0, 10.0, math.pi - 0.1), kf(2, 12.0, -math.pi + 0.1),
                                                      kf(4, 14.0, outside=True)]}]}
        out = ts.boxes_per_frame(ann, {1: "Car"}, 5)
        self.assertEqual([len(out[f]) for f in range(5)], [1, 1, 1, 1, 0])
        self.assertAlmostEqual(out[1][0]["box"][0], 11.0)
        self.assertAlmostEqual(abs(out[1][0]["box"][6]), math.pi)
        self.assertAlmostEqual(out[3][0]["box"][0], 12.0)      # stays put until it goes outside

    def test_prelabels_close_tracks_at_gaps_and_drop_far_boxes(self) -> None:
        def p(x, tid):
            return {"track_id": tid, "label": "Car", "occluded": False, "points": kf(0, x)["points"]}

        tracks = ts.clip_tracks({8: [p(10, 1), p(35, 2)], 9: [p(10, 1)], 11: [p(10, 1)], 12: [p(10, 1)]}, 8, 12)
        self.assertEqual(len(tracks), 1)
        self.assertEqual([(s["frame"], s["outside"]) for s in tracks[0]["shapes"]],
                         [(0, False), (1, False), (2, True), (3, False), (4, False)])

    def test_score_ignores_objects_at_the_cut(self) -> None:
        def g(x, tid):
            return {"label": "Car", "box": [x, 0.0, 0.0, 4.5, 1.9, 1.6, 0.0], "track_id": tid, "occluded": False}

        gt = {0: [g(10.0, 1), g(29.8, 2)]}
        drawn = {0: [{"track_id": 1, "label": "Car", "box": g(10.0, 1)["box"]}]}
        q = ts.score_clip(drawn, gt)
        self.assertEqual((q["gt_boxes"], q["recall"], q["precision"], q["boxes_iou_050"]), (1, 1.0, 1.0, 1))


if __name__ == "__main__":
    unittest.main()
