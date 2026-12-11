#!/usr/bin/env python3
"""Orchestrate nuImages 10-class 2D fine-tuning on a Google Colab GPU via ``colab`` CLI.

Supports two dataset delivery modes:
1. **Direct URL mode (fastest, ~1–3 min, NO Google Drive / NO OAuth popup):**
   Pass ``--meta-url`` and ``--samples-url`` (or env ``NUIMAGES_META_URL`` / ``NUIMAGES_SAMPLES_URL``).
   The Colab VM downloads both ``.tgz`` archives directly over Google Cloud bandwidth via ``curl``
   into local SSD ``/content/nuimages``, runs training, and pulls ``best.pt``, ``last.pt``,
   ``results.csv``, ``convert_stats.json``, and ``debug_vis.tar.gz`` back to your Mac under
   ``runs/colab_2d/<run_name>/`` (plus ``weights/`` with ``--download-best``).
2. **Google Drive mode (persistent checkpoints across VM resets):**
   Pass ``--use-drive --drive-nuimages MyDrive/nuimages --drive-runs MyDrive/vf_autolabel_runs``.
   Archives stay on Drive and are extracted onto fast **local VM SSD** (``/content/nuimages``)
   before training, while checkpoints write straight to Drive.

Safeguards:
- Always passes ``--exclude-logs datasets/nuscenes/v1.0-mini/log.json`` (zero trip leakage).
- Redacts URL query strings in logs so signed download tokens are never printed.
- Always stops the Colab session on exit (unless ``--keep-session``) so compute units aren't leaked.

Examples::

    # 1) Direct URL mode — fast 5% / 3-epoch sanity check on A100 (keep VM alive for full run next!)
    python scripts/colab_train_2d.py --model yolo26x-seg --gpu A100 --sanity --keep-session \\
        --meta-url "https://.../nuimages-v1.0-all-metadata.tgz" \\
        --samples-url "https://.../nuimages-v1.0-all-samples.tgz"

    # 2) Full accuracy-first YOLO26x-seg reusing the same warm VM (no re-download!)
    python scripts/colab_train_2d.py --model yolo26x-seg --gpu A100 --reuse-session \\
        --epochs 40 --imgsz 1280 --batch 8 --night-oversample 2 --download-best --keep-session

    # 3) Head-to-head challenger: RT-DETR-x on the same warm VM
    python scripts/colab_train_2d.py --model rtdetr-x --gpu A100 --reuse-session \\
        --epochs 40 --imgsz 1280 --batch 4 --night-oversample 2 --download-best --keep-session

    # 4) High-accuracy CPU fallback: YOLO26m-seg + ONNX export (stops VM when finished)
    python scripts/colab_train_2d.py --model yolo26m-seg --gpu A100 --reuse-session \\
        --epochs 40 --imgsz 1280 --batch 16 --night-oversample 2 --export-onnx --download-best
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tarfile
import threading
from pathlib import Path
from typing import Dict, Optional, Tuple
from urllib.parse import urlsplit

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONVERTER_SCRIPT = PROJECT_ROOT / "scripts" / "nuimages_to_yolo.py"
MINI_LOG_JSON = PROJECT_ROOT / "datasets" / "nuscenes" / "v1.0-mini" / "log.json"
DEFAULT_COLAB_BIN = shutil.which("colab") or "/Library/Frameworks/Python.framework/Versions/3.13/bin/colab"

# Preset -> (default weights name, task mode, model_type, recommended A100-40GB batch at imgsz=1280)
MODEL_PRESETS: Dict[str, Tuple[str, str, str, int]] = {
    "yolo26x-seg": ("yolo26x-seg.pt", "seg", "yolo", 6),
    "yolo26l-seg": ("yolo26l-seg.pt", "seg", "yolo", 12),
    "yolo26m-seg": ("yolo26m-seg.pt", "seg", "yolo", 16),
    "yolo26s-seg": ("yolo26s-seg.pt", "seg", "yolo", 24),
    "yolo11x-seg": ("yolo11x-seg.pt", "seg", "yolo", 8),
    "yolo11l-seg": ("yolo11l-seg.pt", "seg", "yolo", 12),
    "yolo11m-seg": ("yolo11m-seg.pt", "seg", "yolo", 16),
    "rtdetr-x": ("rtdetr-x.pt", "det", "rtdetr", 4),
    "rtdetr-l": ("rtdetr-l.pt", "det", "rtdetr", 8),
}


def _drive_abs(rel_or_abs: str) -> str:
    s = str(rel_or_abs).strip()
    if s.startswith("/content/drive/"):
        return s
    return f"/content/drive/{s.lstrip('/')}"


def _redact_url(url: str) -> str:
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}{parts.path}" + ("?<redacted>" if parts.query else "")


def _run_stream(cmd: list[str], *, stdin_text: Optional[str] = None, check: bool = True) -> int:
    print(f"$ {' '.join(cmd)}", flush=True)
    if stdin_text is None:
        res = subprocess.run(cmd, check=False)
    else:
        res = subprocess.run(cmd, input=stdin_text, text=True, check=False)
    if check and res.returncode != 0:
        raise RuntimeError(f"Command failed (rc={res.returncode}): {' '.join(cmd)}")
    return res.returncode


def _download_quiet(colab: str, session: str, remote_path: str, local_path: Path) -> bool:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = local_path.with_suffix(local_path.suffix + ".tmp")
    res = subprocess.run(
        [colab, "download", "-s", session, remote_path, str(tmp)],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode == 0 and tmp.is_file() and tmp.stat().st_size > 0:
        tmp.replace(local_path)
        return True
    if tmp.exists():
        tmp.unlink(missing_ok=True)
    return False


def build_remote_prep_code(
    *,
    use_drive: bool,
    drive_nuimages: str,
    runs_root: str,
    run_name: str,
    mode: str,
    num_classes: int,
    neg_frac: float,
    night_oversample: int,
    night_v_thresh: float,
    debug_vis: int,
    extra_barrier_path: Optional[str],
    meta_tgz: str,
    samples_tgz: str,
    meta_url: Optional[str],
    samples_url: Optional[str],
    rm_tgz: bool,
    ultralytics_spec: str,
) -> str:
    """Return Python code executed on Colab VM to install deps, fetch/unpack nuImages to local SSD, and convert."""
    raw_dir = "/content/nuimages"
    yolo_dir = f"/content/nuimages_{num_classes}cls_{mode}"
    drive_extra_line = f"extra_dir = {extra_barrier_path!r}" if extra_barrier_path else "extra_dir = None"

    if use_drive:
        acquire_block = f"""
drive_nuim = Path({_drive_abs(drive_nuimages)!r})
if not (raw_dir / "v1.0-train" / "object_ann.json").is_file() or not (raw_dir / "samples").is_dir():
    raw_dir.mkdir(parents=True, exist_ok=True)
    for arc_name in ({meta_tgz!r}, {samples_tgz!r}):
        arc = drive_nuim / arc_name
        if not arc.is_file():
            avail = sorted(p.name for p in drive_nuim.iterdir()) if drive_nuim.is_dir() else []
            raise FileNotFoundError(f"Missing {{arc}}. Found in {{drive_nuim}}: {{avail}}")
        print(f"Extracting {{arc.name}} ({{arc.stat().st_size / 1e9:.2f}} GB) -> {{raw_dir}}...", flush=True)
        subprocess.check_call(["tar", "-xzf", str(arc), "-C", str(raw_dir)])
else:
    print(f"Already extracted at {{raw_dir}} — skipping tar.", flush=True)
""".strip()
    else:
        acquire_block = f"""
tgz_dir = Path("/content/nuimages_tgz")
tgz_dir.mkdir(parents=True, exist_ok=True)
if not (raw_dir / "v1.0-train" / "object_ann.json").is_file() or not (raw_dir / "samples").is_dir():
    raw_dir.mkdir(parents=True, exist_ok=True)
    downloads = [
        ({meta_tgz!r}, {meta_url!r}),
        ({samples_tgz!r}, {samples_url!r}),
    ]
    for arc_name, url in downloads:
        arc = tgz_dir / arc_name
        if not arc.is_file() or arc.stat().st_size < 1_000_000:
            if not url:
                raise ValueError(
                    f"Missing {{arc}} and no download URL supplied. Pass --meta-url and --samples-url "
                    "(or reuse a session where /content/nuimages is already unpacked)."
                )
            print(f"Downloading {{arc_name}} via curl on Colab cloud network...", flush=True)
            t_dl = time.time()
            subprocess.check_call([
                "curl", "-fL", "--retry", "4", "--retry-delay", "5", "-C", "-",
                "--progress-bar", "-o", str(arc), url,
            ])
            sz_gb = arc.stat().st_size / 1e9
            dt = max(0.1, time.time() - t_dl)
            print(f"Downloaded {{arc_name}}: {{sz_gb:.2f}} GB in {{dt:.1f}}s ({{sz_gb * 1000 / dt:.1f}} MB/s)", flush=True)
        print(f"Extracting {{arc_name}} -> {{raw_dir}}...", flush=True)
        t_ex = time.time()
        subprocess.check_call(["tar", "-xzf", str(arc), "-C", str(raw_dir)])
        print(f"Extracted {{arc_name}} in {{time.time() - t_ex:.1f}}s", flush=True)
        if {bool(rm_tgz)!r}:
            arc.unlink(missing_ok=True)
            print(f"Removed {{arc_name}} to save local SSD space.", flush=True)
else:
    print(f"Already extracted at {{raw_dir}} — skipping curl & tar.", flush=True)
""".strip()

    return f"""
import os, shutil, subprocess, sys, tarfile, time
from pathlib import Path

t0 = time.time()
print("=== 1) GPU & Packages ===", flush=True)
print(subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]).decode().strip(), flush=True)
try:
    import ultralytics
    print("ultralytics:", ultralytics.__version__, flush=True)
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", {ultralytics_spec!r}])
    import ultralytics
    print("installed ultralytics:", ultralytics.__version__, flush=True)

runs_root = Path({runs_root!r})
runs_root.mkdir(parents=True, exist_ok=True)
raw_dir = Path({raw_dir!r})
yolo_dir = Path({yolo_dir!r})

print("=== 2) Prepare nuImages on LOCAL SSD (/content) ===", flush=True)
{acquire_block}

print("=== 3) Convert nuImages -> YOLO ({num_classes}cls, mode={mode}) ===", flush=True)
if not (yolo_dir / "data.yaml").is_file():
    cmd = [
        sys.executable, "-u", "/content/vf_train/nuimages_to_yolo.py",
        "--root", str(raw_dir),
        "--out", str(yolo_dir),
        "--classes", str({num_classes!r}),
        "--mode", {mode!r},
        "--neg-frac", str({neg_frac!r}),
        "--night-oversample", str({night_oversample!r}),
        "--night-v-thresh", str({night_v_thresh!r}),
        "--debug-vis", str({debug_vis!r}),
        "--workers", "0",
        "--exclude-logs", "/content/vf_train/mini_log.json",
    ]
    {drive_extra_line}
    if extra_dir:
        cmd.extend(["--extra-barrier-dir", extra_dir])
    # Stream child stdout into the Jupyter kernel stdout so colab exec prints live progress!
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    for _ln in proc.stdout:
        print(_ln, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"nuimages_to_yolo.py exited with code {{rc}}")
else:
    print(f"Already converted at {{yolo_dir}} — skipping converter.", flush=True)

qc_dst = runs_root / {run_name!r} / "dataset_qc"
qc_dst.mkdir(parents=True, exist_ok=True)
if (yolo_dir / "convert_stats.json").is_file():
    shutil.copy2(yolo_dir / "convert_stats.json", qc_dst / "convert_stats.json")
if (yolo_dir / "debug_vis").is_dir():
    shutil.copytree(yolo_dir / "debug_vis", qc_dst / "debug_vis", dirs_exist_ok=True)
    with tarfile.open(qc_dst / "debug_vis.tar.gz", "w:gz") as tf:
        tf.add(yolo_dir / "debug_vis", arcname="debug_vis")

print(f"=== Prep finished in {{time.time() - t0:.1f}}s ===", flush=True)
""".strip()


def build_remote_train_code(
    *,
    weights_name: str,
    model_type: str,
    mode: str,
    num_classes: int,
    runs_root: str,
    run_name: str,
    epochs: int,
    imgsz: int,
    batch: int,
    workers: int,
    fraction: float,
    hsv_v: float,
    close_mosaic: int,
    optimizer: str,
    lr0: Optional[float],
    resume: bool,
    export_onnx: bool,
    export_weights_name: str,
    data_yaml_override: Optional[str] = None,
) -> str:
    """Return Python code executed on Colab VM to run Ultralytics training."""
    data_yaml = data_yaml_override or f"/content/nuimages_{num_classes}cls_{mode}/data.yaml"
    cls_name = "RTDETR" if model_type == "rtdetr" else "YOLO"
    lr_line = f"train_kwargs['lr0'] = {float(lr0)!r}" if lr0 is not None else "# keep Ultralytics default lr0"
    opt_line = f"train_kwargs['optimizer'] = {optimizer!r}" if optimizer and optimizer != "auto" else "# auto optimizer (MuSGD for YOLO26)"
    return f"""
import shutil
from pathlib import Path
from ultralytics import {cls_name}

project_dir = Path({runs_root!r})
run_dir = project_dir / {run_name!r}
last_pt = run_dir / "weights" / "last.pt"
resume_flag = {bool(resume)!r}

if resume_flag:
    if not last_pt.is_file():
        raise FileNotFoundError(f"--resume requested but {{last_pt}} does not exist.")
    print(f"Resuming training from {{last_pt}}...", flush=True)
    model = {cls_name}(str(last_pt))
    model.train(resume=True)
else:
    print(f"Starting fresh training: {cls_name}({weights_name!r}) -> {{run_dir}}", flush=True)
    model = {cls_name}({weights_name!r})
    train_kwargs = dict(
        data={data_yaml!r},
        epochs={int(epochs)!r},
        imgsz={int(imgsz)!r},
        batch={int(batch)!r},
        workers={int(workers)!r},
        fraction={float(fraction)!r},
        device=0,
        project=str(project_dir),
        name={run_name!r},
        exist_ok=True,
        cos_lr=True,
        amp=True,
        # Driving camera augmentation: never flip upside down; strengthen brightness jitter for night/rain.
        flipud=0.0,
        fliplr=0.5,
        hsv_v={float(hsv_v)!r},
        close_mosaic={int(close_mosaic)!r},
        patience=15,
        save=True,
        plots=True,
    )
    {opt_line}
    {lr_line}
    model.train(**train_kwargs)

best_pt = run_dir / "weights" / "best.pt"
if best_pt.is_file():
    dst_dir = project_dir / "exported"
    dst_dir.mkdir(parents=True, exist_ok=True)
    exported_pt = dst_dir / {export_weights_name!r}
    shutil.copy2(best_pt, exported_pt)
    print(f"Copied best.pt -> {{exported_pt}} ({{exported_pt.stat().st_size / 1e6:.1f}} MB)", flush=True)
    if {bool(export_onnx)!r}:
        print("Exporting ONNX (simplify=True) for CPU fallback...", flush=True)
        m_exp = {cls_name}(str(best_pt))
        onnx_out = m_exp.export(format="onnx", imgsz={int(imgsz)!r}, simplify=True, dynamic=False)
        print("Exported ONNX:", onnx_out, flush=True)
        if onnx_out and Path(str(onnx_out)).is_file():
            shutil.copy2(str(onnx_out), exported_pt.with_suffix(".onnx"))
else:
    print(f"WARNING: best.pt not found at {{best_pt}}", flush=True)
""".strip()


def _pull_run_artifacts(
    colab: str,
    session: str,
    runs_root: str,
    run_name: str,
    local_run_dir: Path,
    *,
    export_weights_name: str,
    download_best: bool,
    export_onnx: bool,
) -> None:
    """Download ``results.csv``, ``convert_stats.json``, ``debug_vis.tar.gz``, and checkpoints to Mac."""
    local_run_dir.mkdir(parents=True, exist_ok=True)
    remote_run = f"{runs_root}/{run_name}"
    pulls = [
        (f"{remote_run}/results.csv", local_run_dir / "results.csv"),
        (f"{remote_run}/dataset_qc/convert_stats.json", local_run_dir / "convert_stats.json"),
        (f"{remote_run}/dataset_qc/debug_vis.tar.gz", local_run_dir / "debug_vis.tar.gz"),
        (f"{remote_run}/weights/last.pt", local_run_dir / "weights" / "last.pt"),
        (f"{remote_run}/weights/best.pt", local_run_dir / "weights" / "best.pt"),
    ]
    for r_path, l_path in pulls:
        if _download_quiet(colab, session, r_path, l_path):
            print(f"[pull] {r_path} -> {l_path} ({l_path.stat().st_size / 1e6:.1f} MB)", flush=True)

    vis_arc = local_run_dir / "debug_vis.tar.gz"
    if vis_arc.is_file():
        try:
            with tarfile.open(vis_arc, "r:gz") as tf:
                tf.extractall(local_run_dir)
            print(f"[pull] Extracted mask QC overlays -> {local_run_dir / 'debug_vis'}", flush=True)
        except Exception as exc:
            print(f"[pull] Could not unpack {vis_arc}: {exc}", flush=True)

    if download_best:
        local_best = local_run_dir / "weights" / "best.pt"
        weights_dir = PROJECT_ROOT / "weights"
        weights_dir.mkdir(parents=True, exist_ok=True)
        dst_best = weights_dir / export_weights_name
        if local_best.is_file():
            shutil.copy2(local_best, dst_best)
            print(f"[ok] Saved weights -> {dst_best} ({dst_best.stat().st_size / 1e6:.1f} MB)", flush=True)
        else:
            r_exp = f"{runs_root}/exported/{export_weights_name}"
            if _download_quiet(colab, session, r_exp, dst_best):
                print(f"[ok] Downloaded {dst_best}", flush=True)
        if export_onnx:
            r_onnx = str(Path(f"{runs_root}/exported/{export_weights_name}").with_suffix(".onnx"))
            l_onnx = dst_best.with_suffix(".onnx")
            if _download_quiet(colab, session, r_onnx, l_onnx):
                print(f"[ok] Downloaded ONNX -> {l_onnx}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Fine-tune 10-class nuImages 2D detector on Colab GPU.")
    ap.add_argument("--model", required=True, choices=sorted(MODEL_PRESETS.keys()))
    ap.add_argument("--gpu", default="A100", choices=["T4", "L4", "G4", "A100", "H100"])
    ap.add_argument("--high-mem", action="store_true")
    ap.add_argument("--session", default="vf-train-2d")
    ap.add_argument("--reuse-session", action="store_true", help="reuse already running Colab session")
    ap.add_argument("--keep-session", action="store_true", help="do not stop Colab session on exit")
    ap.add_argument("--colab-bin", default=DEFAULT_COLAB_BIN)

    # Dataset source: direct URL (no Drive needed!) OR Google Drive
    ap.add_argument("--meta-url", default=os.environ.get("NUIMAGES_META_URL", "").strip() or None)
    ap.add_argument("--samples-url", default=os.environ.get("NUIMAGES_SAMPLES_URL", "").strip() or None)
    ap.add_argument("--rm-tgz", action="store_true", help="delete downloaded .tgz after extracting to save SSD")
    ap.add_argument("--use-drive", action="store_true", help="mount Google Drive for archives & checkpoints")
    ap.add_argument("--skip-drivemount", action="store_true", help="skip colab drivemount (already mounted)")
    ap.add_argument("--drive-nuimages", default="MyDrive/nuimages", help="Drive folder with the 2 .tgz files")
    ap.add_argument("--drive-runs", default="MyDrive/vf_autolabel_runs", help="Drive folder for checkpoints/logs")
    ap.add_argument("--meta-tgz", default="nuimages-v1.0-all-metadata.tgz")
    ap.add_argument("--samples-tgz", default="nuimages-v1.0-all-samples.tgz")
    ap.add_argument("--extra-barrier-drive", default=None, help="optional Drive YOLO barrier dir merged into train")
    ap.add_argument("--local-runs-dir", type=Path, default=PROJECT_ROOT / "runs" / "colab_2d")
    ap.add_argument(
        "--sync-interval-min",
        type=float,
        default=15.0,
        help="in no-Drive mode, pull last.pt/best.pt/results.csv to Mac every N min during training (0=off)",
    )
    ap.add_argument(
        "--upload-resume",
        type=Path,
        default=None,
        help="upload a local Mac last.pt into the VM before --resume (for resuming after a no-Drive VM reset)",
    )

    ap.add_argument("--classes", type=int, choices=[4, 10], default=10)
    ap.add_argument("--mode", choices=["auto", "seg", "det"], default="auto")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=0, help="0 = preset default for A100")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--neg-frac", type=float, default=0.10)
    ap.add_argument("--night-oversample", type=int, default=2)
    ap.add_argument("--night-v-thresh", type=float, default=0.0, help="optional brightness cutoff (e.g. 55.0)")
    ap.add_argument("--debug-vis", type=int, default=20)
    ap.add_argument("--hsv-v", type=float, default=0.55)
    ap.add_argument("--close-mosaic", type=int, default=10)
    ap.add_argument("--optimizer", default="auto", help="auto, MuSGD, AdamW, SGD")
    ap.add_argument("--lr0", type=float, default=None)
    ap.add_argument("--name", default=None, help="run name")
    ap.add_argument("--sanity", action="store_true", help="shortcut: --fraction 0.05 --epochs 3")
    ap.add_argument("--resume", action="store_true", help="resume from last.pt")
    ap.add_argument("--export-onnx", action="store_true")
    ap.add_argument("--download-best", action="store_true", help="copy best.pt into local weights/")
    ap.add_argument("--ultralytics-spec", default="ultralytics>=8.4.0")
    ap.add_argument("--data-yaml", default=None, help="optional remote data.yaml path override (e.g. data_fastval.yaml)")
    ap.add_argument("--dry-run", action="store_true", help="print generated Colab Python scripts and exit")
    args = ap.parse_args()

    # Auto-choose no-Drive mode when URLs are supplied (or when reusing an already-unpacked VM without --use-drive).
    has_urls = bool(args.meta_url or args.samples_url)
    use_drive = bool(args.use_drive) or (not has_urls and not args.reuse_session)
    runs_root = _drive_abs(args.drive_runs) if use_drive else "/content/vf_runs"

    weights_name, default_mode, model_type, default_batch = MODEL_PRESETS[args.model]
    mode = default_mode if args.mode == "auto" else args.mode
    batch = default_batch if args.batch <= 0 else int(args.batch)
    epochs = 3 if args.sanity else int(args.epochs)
    fraction = 0.05 if args.sanity else float(args.fraction)
    safe_tag = args.model.replace("-", "_")
    run_name = args.name or f"nuimages_{args.classes}cls_{safe_tag}_{args.imgsz}{'_sanity' if args.sanity else ''}"
    export_weights_name = f"nuimages_{args.classes}cls_{safe_tag}.pt"
    local_run_dir = args.local_runs_dir / run_name

    prep_code = build_remote_prep_code(
        use_drive=use_drive,
        drive_nuimages=args.drive_nuimages,
        runs_root=runs_root,
        run_name=run_name,
        mode=mode,
        num_classes=args.classes,
        neg_frac=args.neg_frac,
        night_oversample=args.night_oversample,
        night_v_thresh=args.night_v_thresh,
        debug_vis=args.debug_vis,
        extra_barrier_path=_drive_abs(args.extra_barrier_drive) if (use_drive and args.extra_barrier_drive) else None,
        meta_tgz=args.meta_tgz,
        samples_tgz=args.samples_tgz,
        meta_url=args.meta_url,
        samples_url=args.samples_url,
        rm_tgz=args.rm_tgz,
        ultralytics_spec=args.ultralytics_spec,
    )
    train_code = build_remote_train_code(
        weights_name=weights_name,
        model_type=model_type,
        mode=mode,
        num_classes=args.classes,
        runs_root=runs_root,
        run_name=run_name,
        epochs=epochs,
        imgsz=args.imgsz,
        batch=batch,
        workers=args.workers,
        fraction=fraction,
        hsv_v=args.hsv_v,
        close_mosaic=args.close_mosaic,
        optimizer=args.optimizer,
        lr0=args.lr0,
        resume=args.resume,
        export_onnx=args.export_onnx,
        export_weights_name=export_weights_name,
        data_yaml_override=args.data_yaml,
    )

    if args.dry_run:
        redacted_prep = prep_code
        for u in (args.meta_url, args.samples_url):
            if u:
                redacted_prep = redacted_prep.replace(u, _redact_url(u))
        print(
            f"# === RUN: {run_name} (use_drive={use_drive}, gpu={args.gpu}, mode={mode}, "
            f"batch={batch}, epochs={epochs}, frac={fraction}) ==="
        )
        print("\n# --- PREP CODE ---\n" + redacted_prep)
        print("\n# --- TRAIN CODE ---\n" + train_code)
        return 0

    if not MINI_LOG_JSON.is_file():
        raise FileNotFoundError(f"Missing nuScenes mini log.json for leakage exclusion: {MINI_LOG_JSON}")

    colab = args.colab_bin
    started_here = False
    stop_sync = threading.Event()
    sync_thread: Optional[threading.Thread] = None

    def _periodic_sync() -> None:
        interval_s = max(60.0, float(args.sync_interval_min) * 60.0)
        remote_run = f"{runs_root}/{run_name}"
        while not stop_sync.wait(interval_s):
            for fname in ("results.csv", "weights/last.pt", "weights/best.pt"):
                ok = _download_quiet(colab, args.session, f"{remote_run}/{fname}", local_run_dir / fname)
                if ok:
                    print(f"[sync] Backed up {fname} -> {local_run_dir / fname}", flush=True)

    try:
        if not args.reuse_session:
            new_cmd = [colab, "new", "-s", args.session, "--gpu", args.gpu]
            if args.high_mem:
                new_cmd.append("--high-mem")
            _run_stream(new_cmd)
            started_here = True

        if use_drive and not args.skip_drivemount:
            print("[info] Mounting Google Drive (approve the browser prompt if requested)...", flush=True)
            _run_stream([colab, "drivemount", "-s", args.session, "/content/drive"])

        _run_stream(
            [colab, "exec", "-s", args.session, "--timeout", "60"],
            stdin_text=f"import os; os.makedirs('/content/vf_train', exist_ok=True); os.makedirs('{runs_root}/{run_name}/weights', exist_ok=True)",
        )
        _run_stream([colab, "upload", "-s", args.session, str(CONVERTER_SCRIPT), "/content/vf_train/nuimages_to_yolo.py"])
        _run_stream([colab, "upload", "-s", args.session, str(MINI_LOG_JSON), "/content/vf_train/mini_log.json"])

        if args.upload_resume is not None:
            if not args.upload_resume.is_file():
                raise FileNotFoundError(f"--upload-resume not found: {args.upload_resume}")
            _run_stream([
                colab, "upload", "-s", args.session, str(args.upload_resume), f"{runs_root}/{run_name}/weights/last.pt",
            ])

        # timeout=0 disables idle timeout during curl download, tar extraction, RLE conversion, and multi-hour training.
        _run_stream([colab, "exec", "-s", args.session, "--timeout", "0"], stdin_text=prep_code)

        if not use_drive and args.sync_interval_min > 0.0 and not args.sanity:
            sync_thread = threading.Thread(target=_periodic_sync, name="colab-ckpt-sync", daemon=True)
            sync_thread.start()

        _run_stream([colab, "exec", "-s", args.session, "--timeout", "0"], stdin_text=train_code)
    finally:
        stop_sync.set()
        if sync_thread is not None:
            sync_thread.join(timeout=5.0)
        # Always pull results/checkpoints to Mac before optionally stopping the VM!
        try:
            _pull_run_artifacts(
                colab,
                args.session,
                runs_root,
                run_name,
                local_run_dir,
                export_weights_name=export_weights_name,
                download_best=bool(args.download_best or not use_drive),
                export_onnx=args.export_onnx,
            )
        except Exception as exc:
            print(f"[warn] Artifact pull failed: {exc}", flush=True)
        if not args.keep_session and (started_here or not args.reuse_session):
            print(f"[cleanup] Stopping Colab session {args.session!r} to protect compute units...", flush=True)
            _run_stream([colab, "stop", "-s", args.session], check=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
