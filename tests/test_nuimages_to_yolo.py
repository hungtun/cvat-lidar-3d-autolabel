"""Unit tests for the nuImages -> YOLO converter."""

from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path

from scripts.nuimages_to_yolo import convert_split, iter_json_array, load_logfiles, yolo_line


class TestIterJsonArray(unittest.TestCase):
    def test_reads_records_across_chunk_boundaries(self) -> None:
        records = [{"token": f"t{i}", "mask": {"counts": "x" * (i * 7), "size": [900, 1600]}, "bbox": [i, 2, 3, 4]}
                   for i in range(50)]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "a.json"
            p.write_text(json.dumps(records, indent=2), encoding="utf-8")
            for chunk in (5, 17, 64, 1 << 20):
                self.assertEqual(list(iter_json_array(p, chunk_bytes=chunk)), records)
            (Path(tmp) / "e.json").write_text("[ ]", encoding="utf-8")
            self.assertEqual(list(iter_json_array(Path(tmp) / "e.json", chunk_bytes=2)), [])


class TestYoloLine(unittest.TestCase):
    def test_normalises_and_clips(self) -> None:
        self.assertEqual(yolo_line(1, [100, 50, 300, 150], 1600, 900), "1 0.125000 0.111111 0.125000 0.111111")
        self.assertEqual(yolo_line(0, [-10, 0, 10, 20], 1600, 900).split()[1], "0.003125")
        self.assertEqual(yolo_line(0, [5, 5, 6, 30], 1600, 900), "")


class TestConvertSplit(unittest.TestCase):
    def test_writes_labels_and_samples_negatives(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root, out = Path(tmp) / "nuimages", Path(tmp) / "yolo"
            tables = root / "v1.0-train"
            tables.mkdir(parents=True)
            (root / "samples" / "CAM_FRONT").mkdir(parents=True)
            cats = [{"token": "c_cone", "name": "movable_object.trafficcone"},
                    {"token": "c_bar", "name": "movable_object.barrier"},
                    {"token": "c_trl", "name": "vehicle.trailer"},
                    {"token": "c_car", "name": "vehicle.car"}]
            logs = [{"token": "L_ok", "logfile": "n013-2018-08-01-10-00-00+0800"},
                    {"token": "L_eval", "logfile": "n015-2018-07-24-11-22-45+0800"}]
            samples = [{"token": f"s{i}", "log_token": "L_eval" if i == 4 else "L_ok"} for i in range(5)]
            sds = []
            for i in range(5):
                fn = f"samples/CAM_FRONT/img{i}.jpg"
                (root / fn).write_bytes(b"jpg")
                sds.append({"token": f"sd{i}", "filename": fn, "width": 1600, "height": 900, "is_key_frame": True,
                            "sample_token": f"s{i}"})
            sds.append({"token": "sweep", "filename": "sweeps/CAM_FRONT/s.jpg", "width": 1600, "height": 900,
                        "is_key_frame": False})
            anns = [
                {"token": "a1", "sample_data_token": "sd0", "category_token": "c_cone", "bbox": [10, 10, 30, 50]},
                {"token": "a2", "sample_data_token": "sd0", "category_token": "c_bar", "bbox": [100, 100, 400, 200]},
                {"token": "a3", "sample_data_token": "sd1", "category_token": "c_car", "bbox": [0, 0, 100, 100]},
                {"token": "a4", "sample_data_token": "sweep", "category_token": "c_cone", "bbox": [0, 0, 10, 10]},
                {"token": "a5", "sample_data_token": "sd0", "category_token": "c_trl", "bbox": [500, 300, 900, 600]},
                {"token": "a6", "sample_data_token": "sd4", "category_token": "c_cone", "bbox": [10, 10, 30, 50]},
            ]
            for name, rows in (("category", cats), ("log", logs), ("sample", samples), ("sample_data", sds),
                               ("object_ann", anns)):
                (tables / f"{name}.json").write_text(json.dumps(rows), encoding="utf-8")
            eval_log = Path(tmp) / "log.json"
            eval_log.write_text(json.dumps([{"token": "x", "logfile": "n015-2018-07-24-11-22-45+0800"}]))
            exclude = load_logfiles([eval_log])
            stats = convert_split(root, out, "train", neg_frac=1.0, rng=random.Random(0), exclude_logs=exclude)
            self.assertEqual(stats["excluded_by_log"], 1)
            self.assertFalse((out / "labels" / "train" / "img4.txt").exists())
            self.assertEqual(stats["images"], 4)
            self.assertEqual((stats["with_objects"], stats["negatives"]), (1, 3))
            self.assertEqual((stats["traffic_cone"], stats["barrier"], stats["trailer"]), (1, 1, 1))
            lbl = (out / "labels" / "train" / "img0.txt").read_text().split("\n")
            self.assertEqual([ln.split()[0] for ln in lbl if ln], ["0", "1", "3"])
            self.assertEqual((out / "labels" / "train" / "img1.txt").read_text(), "")
            self.assertTrue((out / "images" / "train" / "img0.jpg").is_symlink())
            stats = convert_split(root, Path(tmp) / "yolo2", "train", neg_frac=0.0, rng=random.Random(0))
            self.assertEqual((stats["images"], stats["negatives"], stats["excluded_by_log"]), (2, 0, 0))


if __name__ == "__main__":
    unittest.main()
