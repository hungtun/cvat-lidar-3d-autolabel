#!/usr/bin/env python3
"""Train Package C Pillar 2: Letterbox 2D Heading Classifier (PyTorch -> CPU ONNX ~16 MB).

Drop-in replacement for Orient Anything targeting static 180-degree flips on parked cars and
motorcycles: trains on aspect-preserving 160x160 letterbox RGB crops extracted by
``scripts/extract_nuscenes_frustum_dataset.py``, using exact mirror symmetry
(horizontal flip <-> ``alloc -> -alloc``), night/rain photometric augs, class balancing,
and exports verified ``heading_2d_letterbox.onnx`` for Docker CPU ``onnxruntime``.

``--with-size`` also trains on pedestrians and adds a size output (log L/W/H against the class prior); it needs the
``lwh`` field that the extraction script writes since 2026-12-12.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.modules.lidar_3d.frustum_pointnet import DEFAULT_PRIOR_LWH
from app.modules.lidar_3d.heading_2d_model import (
    HEADING_2D_CLASSES,
    HEADING_SIZE_CLASSES,
    INPUT_SIZE,
    alloc_from_letterbox_outputs,
    build_heading_2d_torch,
    compute_heading_2d_loss,
    compute_size_res_loss,
    export_heading_2d_onnx,
    p_front_from_letterbox_probs,
    von_mises_soft_target,
)
from app.modules.lidar_3d.nuscenes_profile import NUSC_DET_CLASSES, wrap_angle

# Log prior L/W/H in the order of HEADING_SIZE_CLASSES (same priors as the frustum model).
LOG_PRIOR_LWH = np.log(
    np.stack([DEFAULT_PRIOR_LWH[NUSC_DET_CLASSES.index(c)] for c in HEADING_SIZE_CLASSES]).astype(np.float64)
)

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class HeadingCropDataset(Dataset):
    """Dataset of 160x160 letterbox RGB vehicle/two-wheeler crops + allocentric heading."""

    def __init__(self, data_dir: Path, manifest_paths: List[Path], *, train: bool = True, seed: int = 42, with_size: bool = False) -> None:
        self.data_dir = data_dir
        self.classes = HEADING_SIZE_CLASSES if with_size else HEADING_2D_CLASSES
        self.train = train
        self._rng = np.random.default_rng(seed)
        self.records: List[Dict[str, Any]] = []
        for mp in sorted(manifest_paths):
            with mp.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        self.records.append(json.loads(line))
        self.records = [rec for rec in self.records if rec["cls_type"] in self.classes]
        if with_size and any("lwh" not in rec for rec in self.records):
            raise ValueError("--with-size needs the 'lwh' field: extract the crops again.")
        if not self.records:
            raise FileNotFoundError(f"Empty heading manifests: {manifest_paths}")

    def __len__(self) -> int:
        return len(self.records)

    def class_sample_weights(self, power: float = 0.55) -> np.ndarray:
        cls_arr = np.array([int(r["cls_idx"]) for r in self.records], dtype=np.int64)
        counts = np.bincount(cls_arr, minlength=len(self.classes)).astype(np.float64)
        w_cls = np.where(counts > 0, (1.0 / np.maximum(counts, 1.0)) ** power, 0.0)
        return w_cls[cls_arr]

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, np.ndarray, np.float32, np.int64, np.ndarray]:
        rec = self.records[idx]
        img_bgr = cv2.imread(str(self.data_dir / rec["rel_path"]), cv2.IMREAD_COLOR)
        if img_bgr is None or img_bgr.size == 0:
            img_rgb = np.full((INPUT_SIZE, INPUT_SIZE, 3), 114, dtype=np.uint8)
        else:
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            if img_rgb.shape[0] != INPUT_SIZE or img_rgb.shape[1] != INPUT_SIZE:
                img_rgb = cv2.resize(img_rgb, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR)

        alloc = float(rec["alloc_rad"])
        cidx = int(rec["cls_idx"])

        if self.train:
            # 1) Exact mirror symmetry: horizontal image flip <=> alloc -> -alloc
            if self._rng.random() < 0.5:
                img_rgb = np.ascontiguousarray(img_rgb[:, ::-1, :])
                alloc = wrap_angle(-alloc)

            # 2) Night/rain brightness + contrast + mild blur augmentation
            if self._rng.random() < 0.7:
                alpha_c = float(self._rng.uniform(0.65, 1.35))
                beta_b = float(self._rng.uniform(-35.0, 25.0))
                img_rgb = np.clip(img_rgb.astype(np.float32) * alpha_c + beta_b, 0.0, 255.0).astype(np.uint8)
            if self._rng.random() < 0.25:
                img_rgb = cv2.GaussianBlur(img_rgb, (3, 3), 0)

            # 3) Tiny random translation/scale jitter + random erasing (partial occlusion robustness)
            if self._rng.random() < 0.4:
                tx = float(self._rng.uniform(-6.0, 6.0))
                ty = float(self._rng.uniform(-6.0, 6.0))
                M = np.array([[1.0, 0.0, tx], [0.0, 1.0, ty]], dtype=np.float32)
                img_rgb = cv2.warpAffine(img_rgb, M, (INPUT_SIZE, INPUT_SIZE), borderValue=(114, 114, 114))
            if self._rng.random() < 0.25:
                eh = int(self._rng.integers(14, 42))
                ew = int(self._rng.integers(14, 42))
                ey = int(self._rng.integers(0, max(1, INPUT_SIZE - eh)))
                ex = int(self._rng.integers(0, max(1, INPUT_SIZE - ew)))
                img_rgb[ey:ey + eh, ex:ex + ew] = 114

        px = ((img_rgb.astype(np.float32) / 255.0 - _MEAN) / _STD).transpose(2, 0, 1)
        soft = von_mises_soft_target(alloc, kappa=12.0)
        lwh = np.asarray(rec.get("lwh") or np.exp(LOG_PRIOR_LWH[cidx]), dtype=np.float64)
        size_res = np.clip(np.log(np.maximum(lwh, 0.05)) - LOG_PRIOR_LWH[cidx], -0.9, 0.9).astype(np.float32)
        return np.ascontiguousarray(px), soft, np.float32(alloc), np.int64(cidx), size_res


@torch.no_grad()
def evaluate(model, loader: DataLoader, device: torch.device) -> Dict[str, Any]:
    model.eval()
    loss_sum, n_b = 0.0, 0
    errs_deg, pfront_ok, cls_ids, size_errs = [], [], [], []
    for px, soft, alloc, cidx, size_gt in loader:
        px, soft, alloc, cidx = px.to(device), soft.to(device), alloc.to(device), cidx.to(device)
        bl, sc, aux, *size = model.forward_train(px)
        if size:
            own = size[0][torch.arange(len(cidx), device=device), cidx].float().cpu().numpy()
            size_errs.append(np.abs(np.exp(own - size_gt.numpy()) - 1.0))
        loss, _ = compute_heading_2d_loss(bl, sc, aux, soft_targets=soft, gt_alloc_rad=alloc, gt_cls_idx=cidx)
        loss_sum += float(loss.item())
        n_b += 1
        probs = torch.softmax(bl, dim=-1).cpu().numpy()
        sc_np = sc.cpu().numpy()
        alloc_np = alloc.cpu().numpy()
        pred_alloc = alloc_from_letterbox_outputs(probs, sc_np)
        for i in range(len(alloc_np)):
            err = abs(math.degrees(wrap_angle(float(pred_alloc[i]) - float(alloc_np[i]))))
            errs_deg.append(err)
            pf = p_front_from_letterbox_probs(probs[i], float(alloc_np[i]))
            pfront_ok.append(1.0 if pf > 0.5 else 0.0)
            cls_ids.append(int(cidx[i].item()))

    e_arr = np.array(errs_deg, dtype=np.float64)
    pf_arr = np.array(pfront_ok, dtype=np.float64)
    c_arr = np.array(cls_ids, dtype=np.int64)
    s_arr = np.concatenate(size_errs) if size_errs else None
    per_cls = {}
    for ci, cname in enumerate(HEADING_SIZE_CLASSES):
        m = c_arr == ci
        if np.any(m):
            per_cls[cname] = {
                "n": int(m.sum()),
                "flip_pct": round(float(100.0 * (e_arr[m] > 90.0).mean()), 1),
                "pfront_acc": round(float(100.0 * pf_arr[m].mean()), 1),
                "mae_deg": round(float(e_arr[m].mean()), 1),
            }
            if s_arr is not None:
                tol = 0.10 if cname in ("pedestrian", "motorcycle", "bicycle") else 0.05
                per_cls[cname]["size_err_median_lwh"] = [round(float(v), 3) for v in np.median(s_arr[m], axis=0)]
                per_cls[cname]["size_ok_pct"] = round(float(100.0 * (s_arr[m].max(axis=1) <= tol).mean()), 1)
    return {
        "val_loss": loss_sum / max(1, n_b),
        "val_mae_deg": float(e_arr.mean()) if len(e_arr) else 180.0,
        "val_flip_pct": float(100.0 * (e_arr > 90.0).mean()) if len(e_arr) else 100.0,
        "val_pfront_acc": float(100.0 * pf_arr.mean()) if len(pf_arr) else 0.0,
        "val_size_err": float(np.median(s_arr)) if s_arr is not None else None,
        "per_class": per_cls,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Train Letterbox 2D Heading model and export CPU ONNX.")
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--backbone", type=str, default="mobilenet_v3_large", choices=["mobilenet_v3_large", "resnet18", "resnet34", "convnext_tiny"])
    p.add_argument("--pretrained", action="store_true", default=False, help="Use ImageNet pretrained weights (enable on Colab with internet!).")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-class-balance", action="store_true")
    p.add_argument("--with-size", action="store_true", help="Add the size output and train on pedestrians too.")
    p.add_argument("--size-weight", type=float, default=2.0, help="Weight of the size loss (with --with-size).")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    data_dir = Path(args.data_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    tr_manifests = sorted(data_dir.glob("heading_train*.jsonl"))
    va_manifests = sorted(data_dir.glob("heading_val*.jsonl"))
    if not va_manifests:
        va_manifests = tr_manifests

    ds_train = HeadingCropDataset(data_dir, tr_manifests, train=True, seed=args.seed, with_size=args.with_size)
    ds_val = HeadingCropDataset(data_dir, va_manifests, train=False, seed=args.seed + 1, with_size=args.with_size)

    dl_kw = dict(num_workers=args.workers, pin_memory=(device.type == "cuda"), persistent_workers=(args.workers > 0))
    if not args.no_class_balance and len(ds_train) > 0:
        weights = ds_train.class_sample_weights(power=0.60)
        sampler = WeightedRandomSampler(torch.from_numpy(weights).double(), num_samples=len(ds_train), replacement=True)
        train_loader = DataLoader(ds_train, batch_size=args.batch_size, sampler=sampler, drop_last=(len(ds_train) >= args.batch_size), **dl_kw)
    else:
        train_loader = DataLoader(ds_train, batch_size=args.batch_size, shuffle=True, drop_last=(len(ds_train) >= args.batch_size), **dl_kw)
    val_loader = DataLoader(ds_val, batch_size=args.batch_size, shuffle=False, **dl_kw)

    net_kw = dict(num_aux_classes=len(ds_train.classes), with_size=args.with_size)
    model = build_heading_2d_torch(backbone=args.backbone, pretrained=args.pretrained, **net_kw).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"LetterboxHeading2DNet ({args.backbone}, pretrained={args.pretrained}) | params={n_params:,} | device={device} | train={len(ds_train):,} | val={len(ds_val):,}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.02)

    best_acc = -1.0
    history: List[Dict[str, Any]] = []
    best_pt = out_dir / "heading_2d_letterbox.pt"

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for ep in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        tr_loss, n_b = 0.0, 0
        for px, soft, alloc, cidx, size_gt in train_loader:
            px, soft = px.to(device, non_blocking=True), soft.to(device, non_blocking=True)
            alloc, cidx = alloc.to(device, non_blocking=True), cidx.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                bl, sc, aux, *size = model.forward_train(px)
            loss, _ = compute_heading_2d_loss(bl.float(), sc.float(), aux.float(), soft_targets=soft, gt_alloc_rad=alloc, gt_cls_idx=cidx)
            if size:
                loss = loss + args.size_weight * compute_size_res_loss(size[0].float(), size_gt.to(device), cidx)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            tr_loss += float(loss.item())
            n_b += 1

        scheduler.step()
        val_m = evaluate(model, val_loader, device)
        rec = {"epoch": ep, "train_loss": tr_loss / max(1, n_b), **val_m, "lr": float(scheduler.get_last_lr()[0])}
        history.append(rec)
        score = val_m["val_pfront_acc"] - 0.1 * val_m["val_mae_deg"]
        if val_m["val_size_err"] is not None:
            score -= 100.0 * val_m["val_size_err"]
        star = ""
        if score >= best_acc:
            best_acc = score
            star = " ★"
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "backbone": args.backbone,
                    "input_size": INPUT_SIZE,
                    "classes": list(ds_train.classes),
                    "with_size": args.with_size,
                    "log_prior_lwh": LOG_PRIOR_LWH[: len(ds_train.classes)].tolist(),
                    "epoch": ep,
                    "metrics": val_m,
                },
                best_pt,
            )
        moto = val_m["per_class"].get("motorcycle", {})
        car = val_m["per_class"].get("car", {})
        print(
            f"Ep {ep:02d}/{args.epochs} ({time.perf_counter()-t0:4.1f}s) | tr_loss={rec['train_loss']:.3f} | "
            f"pfront_acc={val_m['val_pfront_acc']:.1f}% | Flip={val_m['val_flip_pct']:.1f}% | MAE={val_m['val_mae_deg']:.1f}° | "
            f"car_flip={car.get('flip_pct', '-')}% moto_flip={moto.get('flip_pct', '-')}% "
            f"size_err={val_m['val_size_err']}{star}",
            flush=True,
        )

    ckpt = torch.load(str(best_pt), map_location="cpu", weights_only=True)
    model_cpu = build_heading_2d_torch(backbone=args.backbone, pretrained=False, **net_kw)
    model_cpu.load_state_dict(ckpt["model_state_dict"], strict=True)
    onnx_path = export_heading_2d_onnx(model_cpu, out_dir / "heading_2d_letterbox.onnx")

    # CPU latency benchmark (32 crops batch)
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    b_px = np.random.randn(32, 3, INPUT_SIZE, INPUT_SIZE).astype(np.float32)
    sess.run(None, {"px": b_px})
    t_b0 = time.perf_counter()
    for _ in range(10):
        sess.run(None, {"px": b_px})
    ms_per_crop = 1000.0 * (time.perf_counter() - t_b0) / (10.0 * 32.0)
    size_mb = onnx_path.stat().st_size / (1024 * 1024)
    print(f"ONNX ready: {onnx_path} ({size_mb:.2f} MB, CPU latency: {ms_per_crop:.2f} ms/crop)", flush=True)

    (out_dir / "train_history.json").write_text(
        json.dumps({"history": history, "onnx_size_mb": round(size_mb, 2), "cpu_ms_per_crop": round(ms_per_crop, 3)}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
