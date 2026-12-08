"""Train the nuImages 2D detector (traffic_cone, barrier, construction_vehicle, trailer) on its YOLO dataset.

The backbone and neck start from the YOLOv8s-seg weights the pipeline already ships (weights/yolov8s-seg.pt),
so nothing is downloaded. The best checkpoint is copied to weights/nuimages_det_yolov8s.pt, where
NuScenesDetector2D picks it up and uses it instead of YOLO-World for these classes.

nuImages is free for non-commercial use only; so are weights trained on it.

Usage::

    python scripts/nuimages_to_yolo.py --root /data/nuimages --out datasets/nuimages_det \
        --exclude-logs datasets/nuscenes/v1.0-mini/log.json
    python scripts/train_nuimages_det.py --data datasets/nuimages_det/data.yaml --epochs 30
    # quick speed check first:
    python scripts/train_nuimages_det.py --data ... --epochs 1 --fraction 0.02
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_WEIGHTS = PROJECT_ROOT / "weights" / "nuimages_det_yolov8s.pt"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=1280, help="the pipeline runs detection at 1280")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default=None, help="mps, cuda:0, cpu (default: best available)")
    ap.add_argument("--fraction", type=float, default=1.0, help="share of the train images to use")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--project", type=Path, default=PROJECT_ROOT / "runs" / "nuimages_det")
    ap.add_argument("--name", default="yolov8s")
    ap.add_argument("--no-copy", action="store_true", help="do not copy best.pt into weights/")
    args = ap.parse_args()

    os.environ.setdefault("YOLO_OFFLINE", "True")
    import torch
    from ultralytics import YOLO

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    model = YOLO("yolov8s.yaml")
    init = PROJECT_ROOT / "weights" / "yolov8s-seg.pt"
    if init.is_file():
        model.load(str(init))  # backbone + neck; the detect head is new (4 classes)
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        fraction=args.fraction,
        workers=args.workers,
        project=str(args.project),
        name=args.name,
        exist_ok=True,
        # Driving images: no vertical flips; keep the default horizontal flip and mosaic.
        flipud=0.0,
        plots=False,
    )
    best = args.project / args.name / "weights" / "best.pt"
    if best.is_file() and not args.no_copy:
        OUT_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best, OUT_WEIGHTS)
        print(f"copied {best} -> {OUT_WEIGHTS}")


if __name__ == "__main__":
    main()
