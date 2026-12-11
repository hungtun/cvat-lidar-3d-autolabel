#!/usr/bin/env python3
"""Train Package C Pillar 1: FrustumPointNetLite (PyTorch -> CPU ONNX ~4-5 MB).

Consumes sharded ``.npz`` frustums from ``scripts/extract_nuscenes_frustum_dataset.py``, trains
with physical frustum augmentations (left-right Y-mirror, point jitter, sparse point dropout,
mask-drop regularization, class-balanced sampling), evaluates exact 3D IoU & R@IoU0.50 every epoch,
and exports a verified ``frustum_pointnet_lite.onnx`` ready for Docker CPU ``onnxruntime``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.modules.lidar_3d.frustum_pointnet import (
    DEFAULT_PRIOR_LWH,
    NUM_CLASSES,
    build_frustum_pointnet_torch,
    compute_frustum_pointnet_loss,
    decode_heading_bin,
    encode_heading_bin,
    export_frustum_pointnet_onnx,
)
from app.modules.lidar_3d.nuscenes_eval import rotated_iou_3d
from app.modules.lidar_3d.nuscenes_profile import NUSC_DET_CLASSES, wrap_angle


class ShardedFrustumDataset(Dataset):
    """In-memory loader for sharded ``.npz`` frustum datasets with on-the-fly geometric augs."""

    def __init__(self, shard_paths: List[Path], *, train: bool = True, seed: int = 42) -> None:
        if not shard_paths:
            raise FileNotFoundError("No frustum .npz shards provided.")
        arrays: Dict[str, List[np.ndarray]] = {}
        for p in sorted(shard_paths):
            with np.load(p) as z:
                for k in z.files:
                    arrays.setdefault(k, []).append(z[k])
        self.pt_feats = np.concatenate(arrays["pt_feats"], axis=0).astype(np.float32)
        self.valid_mask = np.concatenate(arrays["valid_mask"], axis=0).astype(np.float32)
        self.global_feats = np.concatenate(arrays["global_feats"], axis=0).astype(np.float32)
        self.gt_seg = np.concatenate(arrays["gt_seg"], axis=0).astype(np.float32)
        self.gt_box_f = np.concatenate(arrays["gt_box_f"], axis=0).astype(np.float32)
        self.gt_head_bin = np.concatenate(arrays["gt_head_bin"], axis=0).astype(np.int64)
        self.gt_head_res = np.concatenate(arrays["gt_head_res"], axis=0).astype(np.float32)
        self.cls_idx = np.concatenate(arrays["cls_idx"], axis=0).astype(np.int64)
        self.train = train
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.cls_idx)

    def class_sample_weights(self, power: float = 0.5) -> np.ndarray:
        """Inverse-frequency^power sampling weights so rare classes (motorcycle/bicycle/bus) learn cleanly."""
        counts = np.bincount(self.cls_idx, minlength=NUM_CLASSES).astype(np.float64)
        w_cls = np.where(counts > 0, (1.0 / np.maximum(counts, 1.0)) ** power, 0.0)
        return w_cls[self.cls_idx]

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, ...]:
        pt = self.pt_feats[idx].copy()          # (8, N)
        vm = self.valid_mask[idx].copy()        # (1, N)
        gl = self.global_feats[idx].copy()      # (14,)
        seg = self.gt_seg[idx].copy()           # (N,)
        box = self.gt_box_f[idx].copy()         # (7,)
        hbin = int(self.gt_head_bin[idx])
        hres = float(self.gt_head_res[idx])
        cidx = int(self.cls_idx[idx])

        if self.train:
            valid_idx = np.flatnonzero(vm[0] > 0.5)
            # 1) Exact left-right frustum mirror across viewing ray (p=0.5)
            if self._rng.random() < 0.5:
                pt[1, :] = -pt[1, :]   # y_f -> -y_f
                pt[6, :] = -pt[6, :]   # rel_u -> -rel_u
                box[1] = -box[1]
                box[6] = wrap_angle(-float(box[6]))
                hbin, hres = encode_heading_bin(float(box[6]))

            # 2) Subtle Gaussian sensor noise on valid XYZ
            if len(valid_idx) > 0:
                pt[0:3, valid_idx] += self._rng.normal(0.0, 0.015, size=(3, len(valid_idx))).astype(np.float32)

            # 3) Random point dropout (0..35%, always keep >= 3 valid points)
            if len(valid_idx) > 6 and self._rng.random() < 0.5:
                drop_rate = float(self._rng.uniform(0.05, 0.35))
                n_drop = min(len(valid_idx) - 3, int(drop_rate * len(valid_idx)))
                if n_drop > 0:
                    drop_sel = self._rng.choice(valid_idx, size=n_drop, replace=False)
                    vm[0, drop_sel] = 0.0
                    pt[:, drop_sel] = 0.0
                    seg[drop_sel] = 0.0

            # 4) Random 2D mask-drop (p=0.25) + mask-edge noise (p=0.35) for YOLO26-seg sim-to-real transfer
            if self._rng.random() < 0.25:
                pt[4, :] = 0.0
            elif len(valid_idx) > 0 and self._rng.random() < 0.35:
                flip_n = max(1, int(0.15 * len(valid_idx)))
                f_sel = self._rng.choice(valid_idx, size=flip_n, replace=False)
                pt[4, f_sel] = 1.0 - pt[4, f_sel]

            # 5) Slight random scale/depth shift (simulates small ego/calibration variation)
            if self._rng.random() < 0.4:
                dz = float(self._rng.uniform(-0.08, 0.08))
                pt[2, valid_idx] += dz
                box[2] += dz

        return (
            pt,
            vm,
            gl,
            seg,
            box,
            np.int64(hbin),
            np.float32(hres),
            np.int64(cidx),
        )


def _compute_batch_iou_targets(
    c_final: torch.Tensor,
    delta_log_lwh: torch.Tensor,
    head_cls: torch.Tensor,
    head_res: torch.Tensor,
    gt_box_f: torch.Tensor,
    cls_idx: torch.Tensor,
    prior_np: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact 3D IoU, yaw error (deg), and 180-deg flip flags on detached batch predictions."""
    cf = c_final.detach().cpu().numpy()
    dl = delta_log_lwh.detach().cpu().numpy()
    hc = head_cls.detach().cpu().numpy()
    hr = head_res.detach().cpu().numpy()
    gt = gt_box_f.detach().cpu().numpy()
    ci = cls_idx.detach().cpu().numpy()
    yaws, _ = decode_heading_bin(hc, hr)
    B = len(ci)
    ious = np.zeros(B, dtype=np.float32)
    yaw_errs = np.zeros(B, dtype=np.float32)
    flips = np.zeros(B, dtype=np.float32)
    for i in range(B):
        lwh = prior_np[ci[i]] * np.exp(np.clip(dl[i], -0.75, 0.75))
        pb = [float(cf[i, 0]), float(cf[i, 1]), float(cf[i, 2]), float(lwh[0]), float(lwh[1]), float(lwh[2]), float(yaws[i])]
        gb = [float(v) for v in gt[i, :7]]
        ious[i] = float(rotated_iou_3d(pb, gb))
        dy = abs(math.degrees(wrap_angle(pb[6] - gb[6])))
        yaw_errs[i] = dy
        flips[i] = 1.0 if dy > 90.0 else 0.0
    return ious, yaw_errs, flips


@torch.no_grad()
def evaluate(model, loader: DataLoader, device: torch.device, prior_t: torch.Tensor) -> Dict[str, float]:
    model.eval()
    all_ious, all_yaws, all_flips, all_cls = [], [], [], []
    loss_sum, n_batches = 0.0, 0
    for pt, vm, gl, seg, box, hbin, hres, cidx in loader:
        pt, vm, gl = pt.to(device), vm.to(device), gl.to(device)
        seg, box = seg.to(device), box.to(device)
        hbin, hres, cidx = hbin.to(device), hres.to(device), cidx.to(device)
        outs = model(pt, vm, gl)
        ious_np, yaws_np, flips_np = _compute_batch_iou_targets(
            outs[2], outs[3], outs[4], outs[5], box, cidx, DEFAULT_PRIOR_LWH
        )
        iou_t = torch.from_numpy(ious_np).to(device)
        loss, _ = compute_frustum_pointnet_loss(
            outs,
            valid_mask=vm,
            gt_seg=seg,
            gt_box_f=box,
            gt_head_bin=hbin,
            gt_head_res=hres,
            cls_idx=cidx,
            prior_lwh_table=prior_t,
            gt_iou_target=iou_t,
        )
        loss_sum += float(loss.item())
        n_batches += 1
        all_ious.append(ious_np)
        all_yaws.append(yaws_np)
        all_flips.append(flips_np)
        all_cls.append(cidx.cpu().numpy())

    ious = np.concatenate(all_ious) if all_ious else np.zeros(1)
    yaws = np.concatenate(all_yaws) if all_yaws else np.zeros(1)
    flips = np.concatenate(all_flips) if all_flips else np.zeros(1)
    cls_arr = np.concatenate(all_cls) if all_cls else np.zeros(1, dtype=np.int64)
    per_cls = {}
    for ci, cname in enumerate(NUSC_DET_CLASSES):
        m = cls_arr == ci
        if np.any(m):
            per_cls[cname] = {
                "n": int(m.sum()),
                "iou": round(float(ious[m].mean()), 3),
                "r50": round(float((ious[m] >= 0.5).mean()), 3),
                "flip_pct": round(float(100.0 * flips[m].mean()), 1),
            }
    return {
        "val_loss": loss_sum / max(1, n_batches),
        "val_iou_mean": float(ious.mean()),
        "val_iou_median": float(np.median(ious)),
        "val_r50": float((ious >= 0.5).mean()),
        "val_r25": float((ious >= 0.25).mean()),
        "val_yaw_deg": float(yaws.mean()),
        "val_flip_pct": float(100.0 * flips.mean()),
        "per_class": per_cls,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Train FrustumPointNetLite and export CPU ONNX.")
    p.add_argument("--data-dir", type=str, required=True, help="Output dir of extract_nuscenes_frustum_dataset.py")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--hidden-scale", type=float, default=1.0)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--iou-subsample", type=int, default=128, help="Max boxes per train batch for exact 3D IoU head target (keeps A100 saturated).")
    p.add_argument("--no-class-balance", action="store_true")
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

    train_shards = sorted((data_dir / "frustum").glob("frustum_train*_shard_*.npz"))
    val_shards = sorted((data_dir / "frustum").glob("frustum_val*_shard_*.npz"))
    if not val_shards:
        val_shards = train_shards[:1]

    ds_train = ShardedFrustumDataset(train_shards, train=True, seed=args.seed)
    ds_val = ShardedFrustumDataset(val_shards, train=False, seed=args.seed + 1)

    dl_kw = dict(num_workers=args.workers, pin_memory=(device.type == "cuda"), persistent_workers=(args.workers > 0))
    if not args.no_class_balance and len(ds_train) > 0:
        weights = ds_train.class_sample_weights(power=0.5)
        sampler = WeightedRandomSampler(torch.from_numpy(weights).double(), num_samples=len(ds_train), replacement=True)
        train_loader = DataLoader(ds_train, batch_size=args.batch_size, sampler=sampler, drop_last=(len(ds_train) >= args.batch_size), **dl_kw)
    else:
        train_loader = DataLoader(ds_train, batch_size=args.batch_size, shuffle=True, drop_last=(len(ds_train) >= args.batch_size), **dl_kw)
    val_loader = DataLoader(ds_val, batch_size=args.batch_size, shuffle=False, **dl_kw)

    model = build_frustum_pointnet_torch(hidden_scale=args.hidden_scale).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"FrustumPointNetLite | params={n_params:,} | device={device} | train={len(ds_train):,} | val={len(ds_val):,}", flush=True)

    prior_t = torch.from_numpy(DEFAULT_PRIOR_LWH).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.02)

    best_score = -1.0
    history: List[Dict[str, float]] = []
    best_pt = out_dir / "frustum_pointnet_lite.pt"

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for ep in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        tr_loss, n_b = 0.0, 0
        for pt, vm, gl, seg, box, hbin, hres, cidx in train_loader:
            pt, vm, gl = pt.to(device, non_blocking=True), vm.to(device, non_blocking=True), gl.to(device, non_blocking=True)
            seg, box = seg.to(device, non_blocking=True), box.to(device, non_blocking=True)
            hbin, hres, cidx = hbin.to(device, non_blocking=True), hres.to(device, non_blocking=True), cidx.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                outs = model(pt, vm, gl)
            # Compute loss in fp32 for numerical stability; subsample exact CPU 3D IoU targets to keep A100 saturated
            outs_f32 = tuple(t.float() for t in outs)
            k_iou = min(len(cidx), max(16, int(args.iou_subsample)))
            ious_sub, _, _ = _compute_batch_iou_targets(
                outs_f32[2][:k_iou], outs_f32[3][:k_iou], outs_f32[4][:k_iou], outs_f32[5][:k_iou],
                box[:k_iou], cidx[:k_iou], DEFAULT_PRIOR_LWH,
            )
            iou_t = torch.from_numpy(ious_sub).to(device)
            # Compute main loss + subsampled IoU head loss
            loss, _parts = compute_frustum_pointnet_loss(
                outs_f32,
                valid_mask=vm,
                gt_seg=seg,
                gt_box_f=box,
                gt_head_bin=hbin,
                gt_head_res=hres,
                cls_idx=cidx,
                prior_lwh_table=prior_t,
                gt_iou_target=None,
            )
            loss = loss + 0.8 * torch.nn.functional.smooth_l1_loss(outs_f32[6][:k_iou].squeeze(-1), iou_t, beta=0.10)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            tr_loss += float(loss.item())
            n_b += 1

        scheduler.step()
        val_m = evaluate(model, val_loader, device, prior_t)
        rec = {"epoch": ep, "train_loss": tr_loss / max(1, n_b), **val_m, "lr": float(scheduler.get_last_lr()[0])}
        history.append(rec)
        score = 0.5 * val_m["val_iou_mean"] + 0.5 * val_m["val_r50"]
        star = ""
        if score >= best_score:
            best_score = score
            star = " ★"
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "hidden_scale": args.hidden_scale,
                    "epoch": ep,
                    "metrics": val_m,
                    "classes": list(NUSC_DET_CLASSES),
                },
                best_pt,
            )
        print(
            f"Ep {ep:02d}/{args.epochs} ({time.perf_counter()-t0:4.1f}s) | tr_loss={rec['train_loss']:.3f} | "
            f"val_loss={val_m['val_loss']:.3f} | IoU={val_m['val_iou_mean']:.3f}/{val_m['val_iou_median']:.3f} | "
            f"R@0.5={val_m['val_r50']:.3f} | Yaw={val_m['val_yaw_deg']:.1f}° | Flip={val_m['val_flip_pct']:.1f}%{star}",
            flush=True,
        )
        if star and val_m.get("per_class"):
            pc = val_m["per_class"]
            line = "  per_cls: " + " | ".join(f"{k[:4]}:{v['iou']:.2f}/R50={v['r50']:.2f}" for k, v in pc.items())
            print(line, flush=True)

    # Reload best checkpoint and export verified ONNX
    ckpt = torch.load(str(best_pt), map_location="cpu", weights_only=True)
    model_cpu = build_frustum_pointnet_torch(hidden_scale=args.hidden_scale)
    model_cpu.load_state_dict(ckpt["model_state_dict"], strict=True)
    onnx_path = export_frustum_pointnet_onnx(model_cpu, out_dir / "frustum_pointnet_lite.onnx")

    # Quick CPU latency benchmark (30 boxes = 1 typical nuScenes frame)
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    b_pt = np.random.randn(30, 8, 128).astype(np.float32)
    b_vm = np.ones((30, 1, 128), dtype=np.float32)
    b_gl = np.zeros((30, 14), dtype=np.float32)
    b_gl[:, 0] = 1.0
    sess.run(None, {"pt_feats": b_pt, "valid_mask": b_vm, "global_feats": b_gl})
    t_b0 = time.perf_counter()
    for _ in range(20):
        sess.run(None, {"pt_feats": b_pt, "valid_mask": b_vm, "global_feats": b_gl})
    ms_frame = 1000.0 * (time.perf_counter() - t_b0) / 20.0
    size_mb = onnx_path.stat().st_size / (1024 * 1024)
    print(f"ONNX ready: {onnx_path} ({size_mb:.2f} MB, CPU latency for 30 boxes/frame: {ms_frame:.1f} ms)", flush=True)

    (out_dir / "train_history.json").write_text(
        json.dumps({"history": history, "onnx_size_mb": round(size_mb, 2), "cpu_ms_per_30_boxes": round(ms_frame, 2)}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
