"""CheckID scoring (phase 7): candidate pairs, occluders, matching, chains, reviewed pairs."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List

import numpy as np

from app.modules.lidar_3d.tools.base import ToolBox, by_frame, by_object
from app.modules.lidar_3d.tools.check_id import (
    CheckIdStore,
    check_id,
    find_candidates,
    match,
    chains,
    _segment_hits_box,
)
from tests import tools_synth as synth

DT = 0.5
FLAT = (0.0, 0.0, -1.8)


def scene(frames: int, ego_v: float = 5.0) -> Dict[int, object]:
    """Poses only: the ego drives along +x. CheckID reads boxes and poses, not points."""
    return {f: synth.cloud(np.zeros((1, 3)), f, synth.pose(ego_v * DT * f, 0.0, 0.0)) for f in range(frames)}


def moving(cid: int, frames, x0: float, y: float, v: float, clouds, label: str = "car", server: int = None,
           lwh=(4.5, 1.9, 1.6)) -> List[ToolBox]:
    out = []
    for f in frames:
        ego_x = float(clouds[f].pose[0, 3])
        box = synth.car_on(FLAT, x0 + v * DT * f - ego_x, y, yaw=0.0 if v >= 0 else math.pi, lwh=lwh)
        out.append(ToolBox(cid, label, f, synth.box9_to_points(box), server_id=server))
    return out


class CandidateTests(unittest.TestCase):
    def test_cut_track_is_the_best_pair(self) -> None:
        clouds = scene(30)
        a = moving(1, range(0, 10), 10.0, 4.0, 8.0, clouds, server=101)
        b = moving(2, range(14, 30), 10.0, 4.0, 8.0, clouds, server=102)
        other = moving(3, range(12, 30), 60.0, -4.0, -6.0, clouds, server=103)   # oncoming, other lane
        person = moving(4, range(12, 20), 50.0, 4.0, 0.0, clouds, label="pedestrian", lwh=(0.6, 0.6, 1.7))
        tracks = by_object(a + b + other + person)
        found = find_candidates(tracks, clouds, dt=DT)
        best = found[0]
        self.assertEqual((best.a.client_id, best.b.client_id), (1, 2))
        self.assertEqual(best.gap_frames, 4)  # frames 10-13
        self.assertLess(best.delta_m, 0.05)
        self.assertGreater(best.score, 0.8)
        self.assertFalse(any(c.b.client_id == 4 for c in found))  # a person is not a car
        for c in found[1:]:
            self.assertLess(c.score, best.score)

    def test_wrong_speed_and_size_score_low(self) -> None:
        clouds = scene(20)
        a = moving(1, range(0, 8), 10.0, 4.0, 8.0, clouds)
        b = moving(2, range(10, 20), 50.0, 4.0, 0.0, clouds, lwh=(10.0, 2.6, 3.4))  # stands where A would be
        found = find_candidates(by_object(a + b), clouds, dt=DT)
        self.assertTrue(all(c.score < 0.3 for c in found))

    def test_occluder_on_the_ray(self) -> None:
        clouds = scene(20, ego_v=0.0)
        a = moving(1, range(0, 5), 15.0, 8.0, 4.0, clouds)
        b = moving(2, range(9, 20), 15.0, 8.0, 4.0, clouds)
        # A bus parked between the sensor and the car's path, on every frame.
        bus = [ToolBox(9, "bus", f, synth.box9_to_points(synth.car_on(FLAT, 25.0, 4.0, lwh=(12.0, 2.6, 3.2))))
               for f in range(20)]
        boxes = a + b + bus
        found = find_candidates(by_object(boxes), clouds, others=by_frame(boxes), dt=DT)
        pair = next(c for c in found if (c.a.client_id, c.b.client_id) == (1, 2))
        self.assertEqual(pair.hidden_behind, 9)
        self.assertGreaterEqual(pair.hidden_frames, 2)
        self.assertIn("Hidden behind #9", pair.to_dict()["reason"])
        self.assertEqual(pair.to_dict()["occluder_id"], 9)

    def test_segment_box_crossing(self) -> None:
        box = np.array([5.0, 0.0, 0.0, 2.0, 2.0, 1.0, 0.3, 0, 0])
        self.assertTrue(_segment_hits_box(np.zeros(2), np.array([10.0, 0.0]), box))
        self.assertFalse(_segment_hits_box(np.zeros(2), np.array([10.0, 5.0]), box))
        self.assertFalse(_segment_hits_box(np.zeros(2), np.array([3.0, 0.0]), box))

    def test_matching_and_chains(self) -> None:
        clouds = scene(40)
        a = moving(1, range(0, 8), 10.0, 4.0, 8.0, clouds)
        b = moving(2, range(10, 20), 10.0, 4.0, 8.0, clouds)
        b2 = moving(5, range(11, 20), 10.0, 4.6, 8.0, clouds)  # a worse successor of A, 60 cm aside
        c = moving(3, range(22, 40), 10.0, 4.0, 8.0, clouds)
        found = find_candidates(by_object(a + b + b2 + c), clouds, dt=DT)
        matched = match(found)
        nxt = {m.a.client_id: m.b.client_id for m in matched}
        self.assertEqual(nxt[1], 2)
        self.assertEqual(nxt[2], 3)
        self.assertIn([1, 2, 3], chains(matched))
        out = check_id(by_object(a + b + b2 + c), clouds, others=by_frame(a + b + b2 + c), reviewed={}, dt=DT)
        self.assertEqual(out["chains"][0]["track_ids"], [1, 2, 3])
        self.assertEqual(out["chains"][0]["pair_ids"], ["1->2", "2->3"])


class ReviewedTests(unittest.TestCase):
    def test_rejected_pairs_are_not_proposed_again(self) -> None:
        clouds = scene(20)
        a = moving(1, range(0, 8), 10.0, 4.0, 8.0, clouds, server=101)
        b = moving(2, range(10, 20), 10.0, 4.0, 8.0, clouds, server=102)
        tracks = by_object(a + b)
        with tempfile.TemporaryDirectory() as tmp:
            store = CheckIdStore(Path(tmp))
            first = check_id(tracks, clouds, others=by_frame(a + b), reviewed=store.read(7), dt=DT)
            self.assertEqual([(c["from_id"], c["to_id"]) for c in first["pairs"]], [(1, 2)])
            self.assertEqual(first["pairs"][0]["from_server_id"], 101)
            self.assertEqual(first["pairs"][0]["id"], "1->2")
            store.record(7, 101, 102, "rejected", {"note": "two cars"})
            again = check_id(tracks, clouds, others=by_frame(a + b), reviewed=store.read(7), dt=DT)
            self.assertEqual(again["pairs"], [])
            self.assertEqual(again["reviewed"][0]["decision"], "rejected")
            self.assertEqual(again["reviewed"][0]["note"], "two cars")
            self.assertIn("1 reviewed", again["summary"])
            store.record(7, 101, 102, "reopen")
            self.assertEqual(store.read(7), {})
            self.assertTrue((Path(tmp) / "check_id" / "7.json").is_file())
            with self.assertRaises(ValueError):
                store.record(7, 101, 102, "maybe")


if __name__ == "__main__":
    unittest.main()
