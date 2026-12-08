"""Turn nuImages 2D boxes of the classes YOLO-World handles into a YOLO detection dataset.

nuImages (https://www.nuscenes.org/nuimages, free for non-commercial use only) has 93k annotated camera
images, with about 88k barrier and 88k traffic-cone boxes. The nuScenes pipeline finds both classes with a
zero-shot YOLO-World model that misses two barriers in three (docs/TRACKING.md, section 12); YOLO-World also
handles construction vehicles and trailers. This dataset trains one detector for the four classes
(scripts/train_nuimages_det.py).

Expected layout (unpack the metadata and samples archives into one folder; sweeps are not needed)::

    <root>/samples/CAM_*/...jpg
    <root>/v1.0-train/{category,object_ann,sample_data}.json
    <root>/v1.0-val/...

Output::

    <out>/images/{train,val}/<name>.jpg   symlinks to <root>/samples/...
    <out>/labels/{train,val}/<name>.txt   "<class> <cx> <cy> <w> <h>" normalised, class index in CLASSES
    <out>/data.yaml

Keyframe images with neither class are kept with probability ``--neg-frac`` (empty label file), so the
detector also sees street scenes where nothing should fire.

The table files are large (object_ann carries instance masks), so they are read one record at a time.

No leakage into the nuScenes evaluation: ``--exclude-logs`` takes nuScenes ``log.json`` files (e.g.
datasets/nuscenes/v1.0-mini/log.json) and drops every nuImages image recorded in one of those drives.

Usage::

    python scripts/nuimages_to_yolo.py --root /data/nuimages --out datasets/nuimages_det \
        --exclude-logs datasets/nuscenes/v1.0-mini/log.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Set, Tuple

CLASSES: Tuple[str, ...] = ("traffic_cone", "barrier", "construction_vehicle", "trailer")
NUIMAGES_TO_CLASS: Dict[str, int] = {
    "movable_object.trafficcone": 0,
    "movable_object.barrier": 1,
    "vehicle.construction": 2,
    "vehicle.trailer": 3,
}
MIN_BOX_PX = 2.0


def iter_json_array(path: Path, chunk_bytes: int = 1 << 22) -> Iterator[dict]:
    """Yield the objects of a top-level JSON array one by one, without loading the file."""
    decoder = json.JSONDecoder()
    buf = ""
    started = False
    with open(path, "r", encoding="utf-8") as fh:
        eof = False
        while True:
            if not eof and len(buf) < chunk_bytes:
                more = fh.read(chunk_bytes)
                eof = more == ""
                buf += more
            i = 0
            n = len(buf)
            while i < n and buf[i] in " \t\r\n,":
                i += 1
            if not started:
                if i < n and buf[i] == "[":
                    started = True
                    i += 1
                    buf = buf[i:]
                    continue
                if eof:
                    raise ValueError(f"{path} is not a JSON array")
                buf = buf[i:]
                continue
            if i < n and buf[i] == "]":
                return
            if i >= n:
                if eof:
                    return
                buf = ""
                continue
            try:
                obj, end = decoder.raw_decode(buf, i)
            except json.JSONDecodeError:
                if eof:
                    raise
                buf = buf[i:]
                more = fh.read(chunk_bytes)
                eof = more == ""
                buf += more
                continue
            yield obj
            buf = buf[end:]


def yolo_line(cls_id: int, bbox: List[float], width: int, height: int) -> str:
    x1, y1, x2, y2 = (float(v) for v in bbox[:4])
    x1, x2 = max(0.0, min(x1, width)), max(0.0, min(x2, width))
    y1, y2 = max(0.0, min(y1, height)), max(0.0, min(y2, height))
    if x2 - x1 < MIN_BOX_PX or y2 - y1 < MIN_BOX_PX:
        return ""
    return (
        f"{cls_id} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
        f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}"
    )


def load_logfiles(paths: Iterable[Path]) -> Set[str]:
    """Log file names (one per recorded drive) of nuScenes / nuImages ``log.json`` tables."""
    names: Set[str] = set()
    for p in paths:
        names.update(str(r["logfile"]) for r in json.loads(Path(p).read_text(encoding="utf-8")))
    return names


def convert_split(
    root: Path, out: Path, split: str, neg_frac: float, rng: random.Random, exclude_logs: Set[str] = frozenset()
) -> Dict[str, int]:
    tables = root / f"v1.0-{split}"
    cat_cls = {
        c["token"]: NUIMAGES_TO_CLASS[c["name"]]
        for c in json.loads((tables / "category.json").read_text(encoding="utf-8"))
        if c["name"] in NUIMAGES_TO_CLASS
    }
    banned_samples: Set[str] = set()
    if exclude_logs:
        banned_logs = {
            r["token"] for r in json.loads((tables / "log.json").read_text(encoding="utf-8")) if r["logfile"] in exclude_logs
        }
        banned_samples = {r["token"] for r in iter_json_array(tables / "sample.json") if r["log_token"] in banned_logs}
    keyframes: Dict[str, Tuple[str, int, int]] = {}
    excluded = 0
    for sd in iter_json_array(tables / "sample_data.json"):
        if sd.get("is_key_frame"):
            if sd.get("sample_token") in banned_samples:
                excluded += 1
                continue
            keyframes[sd["token"]] = (sd["filename"], int(sd["width"]), int(sd["height"]))
    lines: Dict[str, List[str]] = {}
    for ann in iter_json_array(tables / "object_ann.json"):
        cls_id = cat_cls.get(ann["category_token"])
        if cls_id is None or ann["sample_data_token"] not in keyframes:
            continue
        _fn, w, h = keyframes[ann["sample_data_token"]]
        line = yolo_line(cls_id, ann["bbox"], w, h)
        if line:
            lines.setdefault(ann["sample_data_token"], []).append(line)

    img_dir, lbl_dir = out / "images" / split, out / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    stats = {"images": 0, "with_objects": 0, "negatives": 0, "missing_files": 0, "excluded_by_log": excluded}
    stats.update({c: 0 for c in CLASSES})
    for token, (filename, _w, _h) in sorted(keyframes.items(), key=lambda kv: kv[1][0]):
        objs = lines.get(token, [])
        if not objs and rng.random() >= neg_frac:
            continue
        src = root / filename
        if not src.is_file():
            stats["missing_files"] += 1
            continue
        name = Path(filename).name
        dst = img_dir / name
        if not dst.exists():
            os.symlink(src.resolve(), dst)
        (lbl_dir / (Path(name).stem + ".txt")).write_text("\n".join(objs) + ("\n" if objs else ""), encoding="utf-8")
        stats["images"] += 1
        stats["with_objects" if objs else "negatives"] += 1
        for ln in objs:
            stats[CLASSES[int(ln.split()[0])]] += 1
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", required=True, type=Path, help="nuImages folder (samples/, v1.0-*/)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--neg-frac", type=float, default=0.1, help="share of images without any class to keep")
    ap.add_argument("--exclude-logs", nargs="*", type=Path, default=[], help="nuScenes log.json files to keep out")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    exclude = load_logfiles(args.exclude_logs)
    print("excluding", len(exclude), "logs", flush=True)
    for split in args.splits:
        print(split, convert_split(args.root, args.out, split, args.neg_frac, rng, exclude), flush=True)
    (args.out / "data.yaml").write_text(
        f"path: {args.out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n"
        + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
