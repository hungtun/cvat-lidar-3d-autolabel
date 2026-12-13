"""Unit tests for the nuImages -> YOLO converter (4-class det + 10-class seg)."""

from __future__ import annotations

import base64
import json
import random
import tempfile
import unittest
import zlib
from pathlib import Path
from typing import List

import cv2
import numpy as np

from app.modules.lidar_3d.nuscenes_profile import NUSC_CATEGORY_TO_DET, NUSC_DET_CLASSES
from scripts.nuimages_to_yolo import (
    CLASSES_10,
    NUIMAGES_TO_CLASS_10,
    convert_split,
    decode_nuimages_mask,
    is_night_logfile,
    iter_json_array,
    load_logfiles,
    mask_to_polygon,
    parse_logfile_local_hour,
    write_data_yaml,
    yolo_line,
    yolo_seg_line,
)


def _encode_coco_rle_counts(mask: np.ndarray) -> List[int]:
    """Encode binary ``(H, W)`` mask to uncompressed Fortran-order COCO RLE counts."""
    flat = (mask.reshape(-1, order="F") > 0).astype(np.uint8)
    counts: List[int] = []
    prev = 0
    run = 0
    for v in flat.tolist():
        if v == prev:
            run += 1
        else:
            counts.append(run)
            run = 1
            prev = v
    counts.append(run)
    return counts


def _rle_to_string_pure(cnts: List[int]) -> bytes:
    """Pure-Python equivalent of COCO ``rleToString`` (``maskApi.c``)."""
    out = bytearray()
    for i, val in enumerate(cnts):
        x = int(val)
        if i > 2:
            x -= int(cnts[i - 2])
        more = True
        while more:
            c = x & 0x1F
            x >>= 5
            more = (x != -1) if (c & 0x10) else (x != 0)
            if more:
                c |= 0x20
            out.append(c + 48)
    return bytes(out)


class TestIterJsonArray(unittest.TestCase):
    def test_reads_records_across_chunk_boundaries(self) -> None:
        records = [
            {"token": f"t{i}", "mask": {"counts": "x" * (i * 7), "size": [900, 1600]}, "bbox": [i, 2, 3, 4]}
            for i in range(50)
        ]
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


class TestPresetAndNightHelpers(unittest.TestCase):
    def test_10class_matches_nuscenes_profile_exactly(self) -> None:
        self.assertEqual(list(CLASSES_10), list(NUSC_DET_CLASSES))
        self.assertEqual(set(NUIMAGES_TO_CLASS_10.keys()), set(NUSC_CATEGORY_TO_DET.keys()))
        for cat, cid in NUIMAGES_TO_CLASS_10.items():
            self.assertEqual(CLASSES_10[cid], NUSC_CATEGORY_TO_DET[cat])

    def test_logfile_local_hour_and_night(self) -> None:
        self.assertEqual(parse_logfile_local_hour("n015-2018-11-21-19-38-26+0800"), 19)
        self.assertEqual(parse_logfile_local_hour("n008-2018-08-01-05-10-00-0400"), 5)
        self.assertIsNone(parse_logfile_local_hour("no-timestamp-here"))
        self.assertTrue(is_night_logfile("n015-2018-11-21-19-38-26+0800"))
        self.assertTrue(is_night_logfile("n008-2018-08-01-04-59-59-0400"))
        self.assertFalse(is_night_logfile("n015-2018-07-24-11-22-45+0800"))
        self.assertFalse(is_night_logfile("n008-2018-08-28-16-43-51-0400"))


class TestRleAndPolygon(unittest.TestCase):
    def test_decode_all_rle_variants(self) -> None:
        mask = np.zeros((40, 60), dtype=np.uint8)
        mask[8:26, 12:30] = 1
        mask[14:32, 40:54] = 1
        cnts = _encode_coco_rle_counts(mask)
        raw = _rle_to_string_pure(cnts)
        b64_str = base64.b64encode(raw).decode("ascii")
        b64_zlib_str = base64.b64encode(zlib.compress(raw)).decode("ascii")

        for variant in (
            {"size": [40, 60], "counts": cnts},
            {"size": [40, 60], "counts": raw},
            {"size": [40, 60], "counts": raw.decode("ascii")},
            {"size": [40, 60], "counts": b64_str},
            {"size": [40, 60], "counts": b64_zlib_str},
        ):
            decoded = decode_nuimages_mask(variant)
            self.assertIsNotNone(decoded)
            np.testing.assert_array_equal(decoded, mask)

        self.assertIsNone(decode_nuimages_mask(None))
        self.assertIsNone(decode_nuimages_mask({"size": [40, 60], "counts": "!!!invalid!!!"}))

    def test_merge_multi_contour_occluded_object(self) -> None:
        mask = np.zeros((100, 200), dtype=np.uint8)
        mask[20:70, 20:80] = 1     # left half of car (area ~3000)
        mask[20:70, 100:150] = 1   # right half behind pole (area ~2500)
        mask[5:7, 5:7] = 1         # tiny noise speck (area < 12)

        merged = mask_to_polygon(mask, merge_multi_contour=True)
        largest = mask_to_polygon(mask, merge_multi_contour=False)
        self.assertIsNotNone(merged)
        self.assertIsNotNone(largest)
        assert merged is not None and largest is not None
        # Merged polygon spans both halves; largest-only stays on the left half.
        self.assertGreater(float(merged[:, 0].max()), 140.0)
        self.assertLess(float(largest[:, 0].max()), 85.0)

        ln = yolo_seg_line(0, merged, 200, 100)
        parts = ln.split()
        self.assertEqual(parts[0], "0")
        self.assertEqual((len(parts) - 1) % 2, 0)
        vals = [float(v) for v in parts[1:]]
        self.assertTrue(all(0.0 <= v <= 1.0 for v in vals))


class TestConvertSplit(unittest.TestCase):
    def test_writes_labels_and_samples_negatives(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root, out = Path(tmp) / "nuimages", Path(tmp) / "yolo"
            tables = root / "v1.0-train"
            tables.mkdir(parents=True)
            (root / "samples" / "CAM_FRONT").mkdir(parents=True)
            cats = [
                {"token": "c_cone", "name": "movable_object.trafficcone"},
                {"token": "c_bar", "name": "movable_object.barrier"},
                {"token": "c_trl", "name": "vehicle.trailer"},
                {"token": "c_car", "name": "vehicle.car"},
            ]
            logs = [
                {"token": "L_ok", "logfile": "n013-2018-08-01-10-00-00+0800"},
                {"token": "L_eval", "logfile": "n015-2018-07-24-11-22-45+0800"},
            ]
            samples = [{"token": f"s{i}", "log_token": "L_eval" if i == 4 else "L_ok"} for i in range(5)]
            sds = []
            for i in range(5):
                fn = f"samples/CAM_FRONT/img{i}.jpg"
                (root / fn).write_bytes(b"jpg")
                sds.append(
                    {
                        "token": f"sd{i}",
                        "filename": fn,
                        "width": 1600,
                        "height": 900,
                        "is_key_frame": True,
                        "sample_token": f"s{i}",
                    }
                )
            sds.append(
                {"token": "sweep", "filename": "sweeps/CAM_FRONT/s.jpg", "width": 1600, "height": 900, "is_key_frame": False}
            )
            anns = [
                {"token": "a1", "sample_data_token": "sd0", "category_token": "c_cone", "bbox": [10, 10, 30, 50]},
                {"token": "a2", "sample_data_token": "sd0", "category_token": "c_bar", "bbox": [100, 100, 400, 200]},
                {"token": "a3", "sample_data_token": "sd1", "category_token": "c_car", "bbox": [0, 0, 100, 100]},
                {"token": "a4", "sample_data_token": "sweep", "category_token": "c_cone", "bbox": [0, 0, 10, 10]},
                {"token": "a5", "sample_data_token": "sd0", "category_token": "c_trl", "bbox": [500, 300, 900, 600]},
                {"token": "a6", "sample_data_token": "sd4", "category_token": "c_cone", "bbox": [10, 10, 30, 50]},
            ]
            for name, rows in (
                ("category", cats),
                ("log", logs),
                ("sample", samples),
                ("sample_data", sds),
                ("object_ann", anns),
            ):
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

    def test_10class_seg_night_oversample_extra_barrier_and_zero_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root, out = Path(tmp) / "nuimages", Path(tmp) / "yolo_seg"
            (root / "samples" / "CAM_FRONT").mkdir(parents=True)
            w, h = 160, 100
            m = np.zeros((h, w), dtype=np.uint8)
            m[20:60, 30:90] = 1
            rle_b64 = base64.b64encode(_rle_to_string_pure(_encode_coco_rle_counts(m))).decode("ascii")

            cats = [
                {"token": "c_car", "name": "vehicle.car"},
                {"token": "c_bus_b", "name": "vehicle.bus.bendy"},
                {"token": "c_ped_w", "name": "human.pedestrian.construction_worker"},
                {"token": "c_moto", "name": "vehicle.motorcycle"},
                {"token": "c_bike", "name": "vehicle.bicycle"},
                {"token": "c_cone", "name": "movable_object.trafficcone"},
                {"token": "c_bar", "name": "movable_object.barrier"},
            ]
            logs = [
                {"token": "L_day", "logfile": "n013-2018-08-01-10-00-00+0800"},
                {"token": "L_night", "logfile": "n015-2018-11-21-20-15-00+0800"},
                {"token": "L_leak", "logfile": "n015-2018-11-21-19-38-26+0800"},
            ]
            # Write real tiny JPGs: img_day bright (180), img_dark daytime-timestamp but dark (20), img_night (30).
            for name, val in (("day.jpg", 180), ("dark.jpg", 20), ("night.jpg", 30), ("leak.jpg", 120)):
                cv2.imwrite(str(root / "samples" / "CAM_FRONT" / name), np.full((h, w, 3), val, dtype=np.uint8))

            for split in ("train", "val"):
                tables = root / f"v1.0-{split}"
                tables.mkdir(parents=True)
                samples = [
                    {"token": "s_day", "log_token": "L_day"},
                    {"token": "s_dark", "log_token": "L_day"},
                    {"token": "s_night", "log_token": "L_night"},
                    {"token": "s_leak", "log_token": "L_leak"},
                ]
                sds = [
                    {"token": "sd_day", "filename": "samples/CAM_FRONT/day.jpg", "width": w, "height": h, "is_key_frame": True, "sample_token": "s_day"},
                    {"token": "sd_dark", "filename": "samples/CAM_FRONT/dark.jpg", "width": w, "height": h, "is_key_frame": True, "sample_token": "s_dark"},
                    {"token": "sd_night", "filename": "samples/CAM_FRONT/night.jpg", "width": w, "height": h, "is_key_frame": True, "sample_token": "s_night"},
                    {"token": "sd_leak", "filename": "samples/CAM_FRONT/leak.jpg", "width": w, "height": h, "is_key_frame": True, "sample_token": "s_leak"},
                ]
                anns = [
                    {"token": "a1", "sample_data_token": "sd_day", "category_token": "c_car", "bbox": [30, 20, 90, 60], "mask": {"size": [h, w], "counts": rle_b64}},
                    {"token": "a2", "sample_data_token": "sd_day", "category_token": "c_bus_b", "bbox": [10, 10, 50, 40], "mask": None},
                    {"token": "a3", "sample_data_token": "sd_dark", "category_token": "c_ped_w", "bbox": [40, 20, 60, 80], "mask": {"size": [h, w], "counts": rle_b64}},
                    {"token": "a4", "sample_data_token": "sd_night", "category_token": "c_moto", "bbox": [20, 20, 70, 70], "mask": {"size": [h, w], "counts": rle_b64}},
                    {"token": "a5", "sample_data_token": "sd_night", "category_token": "c_bike", "bbox": [80, 20, 120, 70], "mask": {"size": [h, w], "counts": rle_b64}},
                    {"token": "a6", "sample_data_token": "sd_night", "category_token": "c_cone", "bbox": [5, 50, 20, 90], "mask": {"size": [h, w], "counts": rle_b64}},
                    {"token": "a7", "sample_data_token": "sd_leak", "category_token": "c_bar", "bbox": [10, 10, 50, 50], "mask": {"size": [h, w], "counts": rle_b64}},
                ]
                for name, rows in (("category", cats), ("log", logs), ("sample", samples), ("sample_data", sds), ("object_ann", anns)):
                    (tables / f"{name}.json").write_text(json.dumps(rows), encoding="utf-8")

            # Extra custom barrier dataset (bbox format -> converted to 4-corner polygon in seg mode).
            extra = Path(tmp) / "extra_bar"
            (extra / "images").mkdir(parents=True)
            (extra / "labels").mkdir(parents=True)
            cv2.imwrite(str(extra / "images" / "b0.jpg"), np.full((h, w, 3), 100, dtype=np.uint8))
            (extra / "labels" / "b0.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

            # A nuScenes-style log.json (the real v1.0-mini table is not in git); the drive below is the one the
            # "sd_leak" image comes from, so it must be excluded.
            mini_log = Path(tmp) / "nuscenes_log.json"
            mini_log.write_text(json.dumps([{"token": "l0", "logfile": "n015-2018-11-21-19-38-26+0800"}]), encoding="utf-8")
            exclude = load_logfiles([mini_log])
            self.assertIn("n015-2018-11-21-19-38-26+0800", exclude)

            st_train = convert_split(
                root, out, "train", neg_frac=0.1, rng=random.Random(0), exclude_logs=exclude,
                mode="seg", num_classes=10, night_oversample=2, night_v_thresh=50.0,
                debug_vis=2, extra_barrier_dir=extra,
            )
            st_val = convert_split(
                root, out, "val", neg_frac=0.1, rng=random.Random(0), exclude_logs=exclude,
                mode="seg", num_classes=10, night_oversample=2, night_v_thresh=50.0,
            )

            self.assertEqual(st_train["excluded_by_log"], 1)
            self.assertFalse((out / "labels" / "train" / "leak.txt").exists())
            self.assertEqual(st_train["mask_decoded"], 5)
            self.assertEqual(st_train["mask_fallback_box"], 1)
            self.assertEqual(st_train["night_images"], 2)  # night.jpg (hour=20) + dark.jpg (V=20)
            self.assertEqual(st_train["night_by_brightness"], 1)
            self.assertEqual(st_train["debug_vis_written"], 2)
            self.assertEqual(st_train["extra_barrier_images"], 1)
            # day (1) + dark (2) + night (2) + extra_barrier (1) = 6 entries in train.txt
            train_list = (out / "train.txt").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(train_list), 6)
            self.assertEqual(train_list.count("./images/train/night.jpg"), 2)
            self.assertEqual(train_list.count("./images/train/dark.jpg"), 2)
            self.assertEqual(train_list.count("./images/train/day.jpg"), 1)
            # val split is NEVER oversampled
            self.assertFalse((out / "val.txt").exists())
            self.assertEqual(st_val["list_entries"], 3)

            # Extra barrier line remapped to class id 9 ("barrier") with 4-corner seg polygon (1 + 8 tokens).
            extra_ln = (out / "labels" / "train" / "extra_barrier_b0.txt").read_text(encoding="utf-8").strip().split()
            self.assertEqual(extra_ln[0], "9")
            self.assertEqual(len(extra_ln), 9)

            yaml_path = write_data_yaml(out, CLASSES_10, use_train_list=True)
            yaml_txt = yaml_path.read_text(encoding="utf-8")
            self.assertIn("train: train.txt", yaml_txt)
            self.assertIn("9: barrier", yaml_txt)


if __name__ == "__main__":
    unittest.main()
