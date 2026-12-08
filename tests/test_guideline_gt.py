"""nuScenes ground truth rewritten to the annotation guideline, and the scoring against it."""

from __future__ import annotations

import unittest

import numpy as np

from app.modules.lidar_3d.guideline_eval import GuidelineScore
from app.modules.lidar_3d.guideline_gt import convert_scene
from app.modules.lidar_3d.pose_frustum_runner import CuboidPrediction3D, box7_to_cvat_cuboid16


def gt(cat, x, inst, pts=20, y=0.0, size=(4.5, 1.9, 1.6), vis="4", attrs=(), z=-1.0):
    return {"category": cat, "box": [x, y, z, *size, 0.0], "num_lidar_pts": pts, "instance_token": inst,
            "visibility_token": vis, "attributes": list(attrs)}


def by_inst(scene):
    out = {}
    for f, boxes in sorted(scene.frames.items()):
        for b in boxes:
            out.setdefault(b["instance_token"], []).append((f, b))
    return out


class TestConvert(unittest.TestCase):
    def test_classes_cones_and_range(self) -> None:
        scene = convert_scene([(0, [
            gt("car", 10, "a"), gt("motorcycle", 12, "m", size=(2.0, 0.8, 1.5)), gt("bicycle", 14, "b"),
            gt("traffic_cone", 5, "c"), gt("pedestrian", 41, "p"), gt("barrier", 31, "r"), gt("car", 49, "far"),
        ])])
        labels = {b["instance_token"]: b["label"] for b in scene.frames[0]}
        self.assertEqual(labels, {"a": "Car", "m": "Two_wheels", "b": "Two_wheels", "far": "Car"})
        self.assertEqual(scene.dropped["beyond_range"], 2)
        self.assertEqual(scene.dropped["not_a_guideline_class:traffic_cone"], 1)

    def test_rider_goes_into_the_two_wheelers_box(self) -> None:
        bike = gt("bicycle", 10, "bk", size=(1.8, 0.6, 1.1), z=-1.45, attrs=["cycle.with_rider"])
        rider = gt("pedestrian", 10.1, "rd", size=(0.7, 0.75, 1.75), z=-1.1)
        walker = gt("pedestrian", 14, "wk", size=(0.7, 0.7, 1.7), z=-1.15)
        scene = convert_scene([(0, [bike, rider, walker]), (1, [dict(bike), dict(rider), dict(walker)])])
        tracks = by_inst(scene)
        self.assertNotIn("rd", tracks)
        self.assertIn("wk", tracks)
        b = tracks["bk"][0][1]["box"]
        self.assertAlmostEqual(b[2] - b[5] / 2, -2.0, places=3)         # bottom stays on the road
        self.assertAlmostEqual(b[2] + b[5] / 2, -1.1 + 0.875, places=3)  # top at the rider's head
        self.assertAlmostEqual(b[4], 0.75, places=3)
        self.assertEqual(scene.dropped["rider_in_two_wheels_box"], 2)

    def test_rider_height_on_a_slope(self) -> None:
        # The road climbs 3 m between the two frames: the box must not stretch from the low bottom to the high top.
        frames = []
        for f, dz in enumerate((0.0, 3.0)):
            bike = gt("motorcycle", 10 + f, "mc", size=(2.0, 0.8, 1.2), z=-1.4 + dz, attrs=["cycle.with_rider"])
            rider = gt("pedestrian", 10.1 + f, "rd", size=(0.7, 0.7, 1.7), z=-1.0 + dz)
            frames.append((f, [bike, rider]))
        heights = [b["box"][5] for _f, b in by_inst(convert_scene(frames))["mc"]]
        self.assertAlmostEqual(heights[0], 1.85, places=3)   # rider's head 1.85 m above the bike's bottom
        self.assertAlmostEqual(heights[1], 1.85, places=3)

    def test_hidden_short_keeps_the_id_long_splits(self) -> None:
        frames = []
        pts = [20, 0, 0, 20, 0, 0, 0, 0, 0, 0, 0, 20, 0]   # hidden 2 frames, then 7, then trailing unseen
        for f, n in enumerate(pts):
            frames.append((f, [gt("car", 10 + f, "a", pts=n)]))
        scene = convert_scene(frames)
        rows = by_inst(scene)["a"]
        self.assertEqual([f for f, _b in rows], [0, 1, 2, 3, 11])
        self.assertEqual([b["occluded"] for _f, b in rows], [False, True, True, False, False])
        ids = [b["track_id"] for _f, b in rows]
        self.assertEqual(ids[:4], [ids[0]] * 4)
        self.assertNotEqual(ids[4], ids[0])

    def test_leaving_the_range_ends_the_track(self) -> None:
        xs = [38, 39, 41, 39]   # pedestrian: out of 40 m on frame 2
        scene = convert_scene([(f, [gt("pedestrian", x, "p", size=(0.7, 0.7, 1.7))]) for f, x in enumerate(xs)])
        ids = [b["track_id"] for _f, b in by_inst(scene)["p"]]
        self.assertEqual(len(ids), 3)
        self.assertEqual(ids[0], ids[1])
        self.assertNotEqual(ids[1], ids[2])

    def test_camera_occlusion_and_fences(self) -> None:
        scene = convert_scene([(0, [gt("car", 10, "a", vis="1"), gt("barrier", 8, "f", size=(0.6, 2.0, 1.0))])],
                              drop_instances={"f"})
        self.assertEqual([(b["instance_token"], b["occluded"]) for b in scene.frames[0]], [("a", True)])
        self.assertEqual(scene.dropped["fence_barrier"], 1)


def pred(x, tid, cls="car", conf=0.8, occluded=False, size=(4.5, 1.9, 1.6), yaw=0.0):
    return CuboidPrediction3D(cls_type=cls, cuboid_points=box7_to_cvat_cuboid16(np.array([x, 0.0, -1.0, *size, yaw])),
                              heading_points=None, confidence=conf, track_id=tid, occluded=occluded, attributes={})


class TestScore(unittest.TestCase):
    def test_perfect_output(self) -> None:
        gts = convert_scene([(f, [gt("car", 10 + f, "a")]) for f in range(4)])
        preds = {f: [pred(10 + f, 1)] for f in range(4)}
        s = GuidelineScore()
        s.add_scene("s", preds, gts.frames)
        rep = s.report()
        self.assertEqual(rep["Taxonomy & Completeness"]["recall"], 1.0)
        self.assertEqual(rep["Taxonomy & Completeness"]["per_class"]["Car"]["AP"], 1.0)
        self.assertEqual(rep["Cuboid Accuracy"]["size_within_tolerance"], 1.0)
        self.assertEqual(rep["Track ID & Interpolation"]["id_switches"], 0)
        self.assertEqual(rep["Heading & Yaw"]["flipped_share"], 0.0)

    def test_switches_flips_sizes_cones_and_gaps(self) -> None:
        gts = convert_scene([(f, [gt("car", 10 + f, "a")]) for f in range(5)])
        preds = {
            0: [pred(10, 1), pred(30, 9, cls="traffic_cone")],
            1: [pred(11, 1)],
            2: [pred(12, 2, yaw=np.pi)],          # another id, facing the wrong way
            3: [pred(13, 1, size=(5.2, 1.9, 1.6))],  # id 1 again after a gap, 15 % longer
            4: [],
        }
        s = GuidelineScore()
        s.add_scene("s", preds, gts.frames)
        rep = s.report()
        self.assertEqual(rep["Track ID & Interpolation"]["id_switches"], 2)
        self.assertEqual(rep["Track ID & Interpolation"]["pred_gaps_inside_tracks"], {"<=6": 1})
        self.assertEqual(rep["Taxonomy & Completeness"]["pred_not_a_guideline_class"], 1)
        self.assertAlmostEqual(rep["Heading & Yaw"]["flipped_share"], 0.25)
        self.assertAlmostEqual(rep["Cuboid Accuracy"]["size_within_tolerance"], 0.75)
        self.assertAlmostEqual(rep["Size Consistency"]["tracks_over_5pct"], 0.5)
        self.assertAlmostEqual(rep["Taxonomy & Completeness"]["recall"], 0.8)


if __name__ == "__main__":
    unittest.main()
