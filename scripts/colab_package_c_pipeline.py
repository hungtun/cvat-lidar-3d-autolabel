#!/usr/bin/env python3
"""Clean Package C training on a Colab VM: stages to run one by one (docs/DEPLOYMENT.md, section 7.5).

    check     metadata only: the drives left out, and the nuImages drives that overlap the evaluation scenes
    extract   stream the ten trainval blobs, write the training data, keep the sensor files of the evaluation subset
    heading   train the image model (heading + size, with pedestrians)
    box       train the frustum box model

The evaluation scenes are the official nuScenes val scenes plus v1.0-mini; every scene that shares a drive with one of
them stays out of training and of early stopping. ``check`` and ``extract`` need no GPU.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

REPO = Path(__file__).resolve().parents[1]
BASE_URL = "https://d36yt3mvayqw5m.cloudfront.net/public/v1.0"
MINI = ["scene-0061", "scene-0103", "scene-0553", "scene-0655", "scene-0757",
        "scene-0796", "scene-0916", "scene-1077", "scene-1094", "scene-1100"]


def sh(cmd: str, check: bool = True) -> int:
    print(f"\n$ {cmd}", flush=True)
    rc = subprocess.run(cmd, shell=True, cwd=str(REPO)).returncode
    if check and rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {cmd}")
    return rc


def load(root: Path, version: str, table: str) -> List[Dict]:
    return json.loads((root / version / f"{table}.json").read_text(encoding="utf-8"))


def pick_eval_subset(val_scenes: List[str], n: int, seed: int = 0) -> List[str]:
    """A fixed random sample of the official val scenes, so the choice cannot follow the results."""
    names = sorted(set(val_scenes) - set(MINI))
    return sorted(random.Random(seed).sample(names, min(n, len(names))))


def eval_sensor_files(ds, scenes: List[str]) -> List[str]:
    """LiDAR and camera files of every sample. Read from the metadata: no blob is downloaded yet at this point, and
    ``ds.image_paths`` leaves out images that are not on disk."""
    from app.modules.lidar_3d.nuscenes_profile import NUSC_CAMERAS

    return [str(ds.sd_by_sample_chan[(tok, chan)]["filename"])
            for s in scenes for tok in ds.scene_sample_tokens(s) for chan in ("LIDAR_TOP", *NUSC_CAMERAS)]


def install_deps() -> None:
    """Packages a fresh Colab VM lacks: the app imports cvat_sdk, the ONNX export is checked with onnxruntime."""
    for module, package in (("cvat_sdk", "cvat-sdk==2.82.0"), ("onnx", "onnx"), ("onnxruntime", "onnxruntime"),
                            ("onnxscript", "onnxscript")):
        sh(f"{sys.executable} -c 'import {module}' 2>/dev/null || {sys.executable} -m pip install -q {package}")


def stage_check(a: argparse.Namespace) -> None:
    if not (a.nusc / "v1.0-trainval" / "scene.json").is_file():
        a.nusc.mkdir(parents=True, exist_ok=True)
        sh(f"curl -fsSL --retry 5 {BASE_URL}/v1.0-trainval_meta.tgz | tar -xz -C {a.nusc}")
    sh(f"{sys.executable} -c 'import nuscenes' 2>/dev/null || pip install -q --no-deps nuscenes-devkit")
    # Read the split file without importing the devkit's plotting dependencies.
    import importlib.util

    spec = importlib.util.find_spec("nuscenes")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("nuscenes-devkit not found")
    src = (Path(list(spec.submodule_search_locations)[0]) / "utils" / "splits.py").read_text(encoding="utf-8")
    ns: Dict[str, List[str]] = {}
    body = src[src.index("\nval = "):]
    exec(body[: body.index("]") + 1], ns)  # noqa: S102 - the list literal of the installed package
    val = ns["val"]
    if len(val) != 150:
        raise RuntimeError(f"Expected 150 official val scenes, got {len(val)}")
    a.data.mkdir(parents=True, exist_ok=True)
    (a.data / "holdout.txt").write_text("\n".join(sorted(set(val) | set(MINI))) + "\n", encoding="utf-8")
    subset = pick_eval_subset(val, a.eval_scenes)
    (a.data / "eval_subset.txt").write_text("\n".join(subset) + "\n", encoding="utf-8")

    logs = {r["token"]: r["logfile"] for r in load(a.nusc, "v1.0-trainval", "log")}
    log_of = {r["name"]: logs[r["log_token"]] for r in load(a.nusc, "v1.0-trainval", "scene")}
    sys.path[:0] = [str(REPO), str(REPO / "scripts")]
    from extract_nuscenes_frustum_dataset import split_scenes_by_drive

    train, inner_val, out = split_scenes_by_drive(log_of, sorted(set(val) | set(MINI)), a.val_ratio)
    print(f"train {len(train)} | early stopping {len(inner_val)} | held out {len(set(val) | set(MINI))} | "
          f"left out for sharing a drive {len(out) - len(set(val) | set(MINI))}")
    print(f"evaluation subset: {len(subset)} scenes of {len({log_of[s] for s in subset})} drives")
    nuim = a.nuimages / "v1.0-train" / "log.json"
    if nuim.is_file():
        nuim_logs = {r["logfile"] for r in json.loads(nuim.read_text(encoding="utf-8"))}
        hit = sorted(s for s in subset if log_of[s] in nuim_logs)
        print(f"evaluation scenes whose drive is in nuImages train (seen by the 2D detector): {len(hit)} {hit}")
    else:
        print("nuImages metadata not given (--nuimages): overlap with the 2D detector's training data NOT checked")


def stage_extract(a: argparse.Namespace) -> None:
    sys.path[:0] = [str(REPO)]
    holdout = a.data / "holdout.txt"
    if not holdout.is_file():
        raise SystemExit("Run --stage check first.")
    from app.modules.lidar_3d.nuscenes_dataset import NuScenesMini

    ds = NuScenesMini(a.nusc, "v1.0-trainval")
    keep = eval_sensor_files(ds, (a.data / "eval_subset.txt").read_text(encoding="utf-8").split())
    del ds
    done_file = a.data / "done_blobs.txt"
    done = set(done_file.read_text().split()) if done_file.is_file() else set()
    for b in range(1, a.blobs + 1):
        tag = f"{b:02d}"
        if tag in done:
            continue
        t0 = time.perf_counter()
        blob = a.nusc / "blob.tgz"
        url = f"{BASE_URL}/v1.0-trainval{tag}_blobs.tgz"
        if shutil.which("aria2c"):
            sh(f"aria2c -x 16 -s 16 -k 16M --file-allocation=none --max-tries=5 --console-log-level=warn "
               f"--summary-interval=60 -d {a.nusc} -o blob.tgz {url}")
        else:
            sh(f"curl -fSL --retry 5 {url} -o {blob}")
        sh(f"{'pigz -dc' if shutil.which('pigz') else 'gzip -dc'} {blob} | tar -xf - -C {a.nusc} samples/")
        blob.unlink()
        for rel in keep:
            src, dst = a.nusc / rel, a.data / "eval_sensors" / rel
            if src.is_file():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        procs = [subprocess.Popen([
            sys.executable, str(REPO / "scripts" / "extract_nuscenes_frustum_dataset.py"),
            "--dataroot", str(a.nusc), "--version", "v1.0-trainval", "--out-dir", str(a.data),
            "--holdout-scenes-file", str(holdout), "--val-ratio", str(a.val_ratio), "--jitter-copies", "2",
            "--shard-size", "16384", "--append", "--num-workers", str(a.workers), "--worker-id", str(w),
        ], cwd=str(REPO)) for w in range(a.workers)]
        rcs = [p.wait() for p in procs]
        if any(rcs):
            raise RuntimeError(f"Extraction failed on blob {tag}: {rcs}")
        shutil.rmtree(a.nusc / "samples", ignore_errors=True)
        with done_file.open("a") as fh:
            fh.write(tag + "\n")
        print(f"[blob {tag}/{a.blobs}] {time.perf_counter() - t0:.0f} s", flush=True)
    missing = sum(not (a.data / "eval_sensors" / rel).is_file() for rel in keep)
    print(f"evaluation subset: {len(keep) - missing}/{len(keep)} sensor files kept", flush=True)


def stage_heading(a: argparse.Namespace) -> None:
    sh(f"{sys.executable} scripts/colab_train_heading_2d.py --data-dir {a.data} --out-dir {a.runs}/heading_size "
       f"--backbone convnext_tiny --pretrained --with-size --epochs 18 --batch-size 256 --lr 2.5e-4 --workers {a.workers}")


def stage_box(a: argparse.Namespace) -> None:
    sh(f"{sys.executable} scripts/colab_train_frustum_pointnet.py --data-dir {a.data} --out-dir {a.runs}/frustum "
       f"--hidden-scale 1.5 --epochs 45 --batch-size 512 --lr 1.5e-3 --workers {a.workers} --iou-subsample 128")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", required=True, choices=["check", "extract", "heading", "box"])
    p.add_argument("--nusc", type=Path, default=Path("/content/nuscenes"))
    p.add_argument("--nuimages", type=Path, default=Path("/content/nuimages"))
    p.add_argument("--data", type=Path, default=Path("/content/pkgc_clean"))
    p.add_argument("--runs", type=Path, default=Path("/content/runs"))
    p.add_argument("--blobs", type=int, default=10)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--val-ratio", type=float, default=0.10)
    p.add_argument("--eval-scenes", type=int, default=50, help="Official val scenes whose sensor files are kept.")
    a = p.parse_args()
    install_deps()
    {"check": stage_check, "extract": stage_extract, "heading": stage_heading, "box": stage_box}[a.stage](a)
    print(f"=== STAGE_OK:{a.stage} ===", flush=True)


if __name__ == "__main__":
    main()
