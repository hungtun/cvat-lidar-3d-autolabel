> **Lưu trữ (2026-12-10).** Bản bàn giao gốc, giữ nguyên để tham khảo. Số liệu đã được gom vào
> [EXPERIMENT_LOG.md](../EXPERIMENT_LOG.md), cách triển khai vào [DEPLOYMENT.md](../DEPLOYMENT.md). Đã đổi sau bản này:
> `weights/nuimages_10cls_rtdetr_x.pt` và các checkpoint trong `runs/` đã xoá; image Docker thực tế có
> `ultralytics 8.4.231` (không phải 8.4.225); frame tải về của mỗi run nay được xoá sau khi chạy xong.

# Handoff: Unified 10-Class 2D Upgrade (`YOLO26-seg`), Frustum 3D Tuning & N1-01B Evaluation

- **Date:** 2026-12-10
- **Repo / Branch / Base Commit:** `/Users/hung/hacker/VinUni/cvat-lidar-3d-autolabel` · `main` @ `a68966a` *(all work below is intentionally **uncommitted** in the working tree)*
- **Target Topic:** `N1-01B` — *Cuboid từ bbox 2D chiếu sang LiDAR (frustum)* (KPIs: `Thời gian/cuboid`, `IoU 3D`, `Sai số orientation (yaw)`, plus `mAP`/`NDS_proxy`).
- **Status:** Complete end-to-end (2D training → isolated caching → dual-table N1-01B benchmarking → 3D ablations & tuning → end-to-end auto-label push on all 10/10 local CVAT tasks `#70`–`#79` → Docker local CPU deployment + smoke test → all Colab sessions stopped at `0.00 CU/hr`).

---

## 1. Hard Boundaries & Safety Rules (MUST OBEY)

1. **NEVER `git commit` or `git push`** unless the user explicitly asks.
2. **NEVER modify, delete, or stage these untracked user files:**
   - `T019 – N1-01B Cuboid từ bbox 2D chiếu sang LiDAR (frustum).md`
   - `T019_huong_de_xuat.html`
   - `docs/~$ng_hop_tool_CVAT_VinFast.docx` (if present / Word lock file)
3. **NEVER touch remote server `labdev.me`** — operate strictly on local CVAT (`http://localhost:8080`).
4. **NEVER modify CVAT Project `#12` (`guideline GT`, Tasks `#80`–`#89`)** — strictly read-only ground truth reference.
5. **NEVER overwrite baseline 2D cache** `datasets/nuscenes_cvat/cache/det2d` (the legacy 3-model baseline cache). Always use dedicated isolated cache directories with `--cache-only`.
6. **Colab hygiene:** Always stop all Colab sessions immediately after any GPU task and verify `colab sessions` → `No active sessions` and `colab usage` → `Usage rate: 0.00/hr`. **Never use L4 for training** (user preference; T4/L4/A100 are fine for short inference caching/bridging).
7. **Evaluation transparency:** Always clearly label Table 2 as **"Mô phỏng Guideline trên dữ liệu `nuScenes` (không phải dữ liệu VinFast thật)"**.
8. **No `mini_val` overfitting:** Always screen ablations & tune hyperparameters strictly on `mini_train` (323f), and only validate final candidates on held-out `mini_val` (81f).

---

## 2. Executive Summary of What Was Done

1. **Upgraded 2D perception from a fragile 4-model ensemble to a single unified 10-class `YOLO26-seg` (+ pose) architecture:**
   - Trained **`YOLO26x-seg`** (16 epochs, `imgsz=1280`, full `nuImages` 60,991 train imgs with `2×` night oversampling & 544K real RLE masks, excluding `nuScenes-mini` logs) on Colab A100 → **`Box mAP50 = 0.7895` / `Mask mAP50 = 0.7613`** on all 14,953 `nuImages` val images.
   - Trained **`YOLO26m-seg`** (17/18 epochs converged, `imgsz=1280`) on a second A100 + exported simplified **ONNX** (`90 MB`) as a fast CPU fallback → **`Box mAP50 = 0.7657` / `Mask mAP50 = 0.7293`** on `val_fast`.
   - Built a backend-agnostic HTTP GPU Bridge (`scripts/colab_gpu_bridge.py` + `det2d_remote_worker.py` + `det2d_remote_client.py` + `det2d_codec.py`) so the CPU Docker backend (`cvat_autolabel`) can offload batched sequence 2D inference to Colab GPU (demo), Mac M2 MPS (`0 CU`), or an enterprise CUDA server later with zero code change, while keeping automatic fallback to local CPU.
2. **Implemented FGR (ICRA 2021) + SLF (ECCV 2024) training-free 3D frustum modules** (`app/modules/lidar_3d/frustum_geometry.py`) and integrated them into `nuscenes_pipeline.py` & `frustum_cluster.py`:
   - Adaptive frustum grow (`enable_adaptive_frustum_grow: true`)
   - Occlusion-aware Mask Dice + Front-ray visibility (`enable_occlusion_mask_dice: true`, `front_ray_weight: 0.35`)
   - FGR Stage II ray proposal (`enable_fgr_ray_proposal: false` — re-tested with fine-tuned `YOLO26x-seg` boxes and confirmed better kept `false`).
3. **Built an official dual-table N1-01B evaluator** (`scripts/eval_n1_01b_report.py`) computing exact Sutherland-Hodgman `rotated_iou_3d`, `Recall @ IoU 3D ≥ 0.25/0.50`, `Yaw err`, `mAP`, `NDS_proxy` across:
   - **Table 1:** Official `nuScenes` native (10 classes, `--nuscenes-native` disables the 4 VF-guideline-only rules).
   - **Table 2:** Simulated VF guideline on `nuScenes` (8 classes, occlusion ≤ 6f, CLIP fence drop, rider absorb, sloped ground fit).
4. **Ran controlled ablations & 3D tuning strictly on `mini_train` (323f) and confirmed on held-out `mini_val` (81f):**
   - Updated `app/modules/lidar_3d/nuscenes_tuned_config.json`:
     - Expanded `use_mask_classes` from 6 → **9 classes** (`+trailer`, `+construction_vehicle`, `+barrier`).
     - Added `"motorcycle"` & `"bicycle"` to `camera_heading_classes` (Orient Anything front/rear heading disambiguation for standing two-wheelers).
     - Recalibrated `conf_thresholds` for unified `YOLO26x-seg` probabilities.
   - Final Pilot (`YOLO26x-seg 1280` + tuned 3D config) beat Baseline C3 by **`+7.37%` mAP / `+3.85%` NDS** on `mini_val` Table 1, **`+8.01%` mAP** on `mini_val` Table 2, **`+9.82%` mAP / `+7.21%` NDS** on `mini_train` Table 1, and **`+9.27%` mAP** on `mini_train` Table 2.
5. **Pushed real end-to-end auto-label results to ALL 10/10 tasks (`#70`–`#79`) in local CVAT Project `#11`** through the production `cvat_autolabel` Docker API + `YOLO26x-seg 1280` Colab T4 bridge (**1,594 tracks / 11,645 cuboids** in 35m42s, `0.77 CU`).
6. **Configured & verified local Docker `cvat_autolabel` for smooth offline CPU use:**
   - Added `onnxruntime>=1.19.0` to `requirements.txt` and rebuilt `sual/cvat-lidar-3d-backend:latest` (`onnxruntime 1.32.0` verified inside container).
   - Set `.env` default to `AUTOLABEL_DET2D_BACKEND=local`, `AUTOLABEL_DET2D_UNIFIED_MODEL=weights/nuimages_10cls_yolo26m_seg.onnx`, `AUTOLABEL_DET2D_IMGSZ=1280`, with documented 1-line presets for faster CPU (`.pt 960`) and `remote_http` (`YOLO26x-seg 1280`).
   - Recreated container via `./cvat-ui-integration/build-and-deploy.sh --backend-only --dev`, verified `/autolabel/api/health` (`OK`), ran 1-frame live smoke test (`60.4s`, 22 cuboids on frame 0, no upload so Task `#70` kept its `YOLO26x-seg` tracks), verified all 314 unit tests pass.

---

## 3. Codebase Changes Inventory (Uncommitted on `main`)

### Modified Files (12)
| File | Summary of Changes |
| :--- | :--- |
| `app/modules/lidar_3d/nuscenes_detector2d.py` | Added `NuScenesDetector2D.from_env(...)`, `unified_model_path` (with explicit `task="segment"` guard for `.onnx` seg files), `pose_model_path`, `backend="local"\|"remote_http"`, `fallback_to_local`, and batched `detect_sequence_paths(...)`. Unified outputs always emit `branch="seg"`. |
| `app/modules/lidar_3d/adapter.py` | Wired `NuScenesDetector2D.from_env(...)`, exposed UI parameter `det2d_backend` (`auto`/`local`/`remote_http`), added one-shot batched `detect_sequence_paths(...)` call in `predict_sequence` when `det2d.prefers_batch` is True. |
| `app/modules/lidar_3d/nuscenes_pipeline.py` | Integrated FGR/SLF frustum geometry hooks (`enable_adaptive_frustum_grow`, `enable_fgr_ray_proposal`, `enable_occlusion_mask_dice`, `front_ray_weight`), config serialization for all fields. |
| `app/modules/lidar_3d/nuscenes_tuned_config.json` | Updated `use_mask_classes` (9 classes), `camera_heading_classes` (`+motorcycle`, `+bicycle`), and `conf_thresholds` tuned on `mini_train`. |
| `pose_frustum/pointcloud_proc/frustum_cluster.py` | Added adaptive frustum grow support for sparse/clipped clusters. |
| `app/modules/lidar_3d/nuscenes_eval.py` | Added exact Sutherland-Hodgman 2D polygon intersection & `rotated_iou_3d`, `iou_3d_mean/median`, `recall_iou3d_025/050`, `yaw_err_mean_deg`. |
| `app/modules/lidar_3d/guideline_eval.py` | Added `rotated_iou_3d`, `iou_3d_mean/median`, `recall_iou3d_025/050`, `yaw_err_mean_deg` to guideline evaluator. |
| `scripts/nuscenes_tune_eval.py` | Added `--nuscenes-native` (skips the 4 VF-guideline-only rules: `drop_fence_barriers`, `absorb_riders`, `occlusion_rule`, `fit_ground`), `--cache-only`, auto-reading `cache_manifest.json`, and `--config` override. |
| `scripts/guideline_gt_eval.py` | Added `--cache-dir`, `--cache-only`, `--config`, auto-reading `cache_manifest.json`. |
| `scripts/nuimages_to_yolo.py` | Upgraded to 10-class `NUSC_DET_CLASSES`, fast RLE mask decoding (`pycocotools` C + pure-NumPy fallback), multi-contour polygon merging, multiprocessing chunking, night detection (`logfile` hour + optional HSV `V`), `--night-oversample`, `--exclude-logs`, `--debug-vis`, `--extra-barrier-dir`. |
| `requirements.txt` | Added `onnxruntime>=1.19.0` for Docker CPU ONNX inference. |
| `tests/test_nuimages_to_yolo.py` | Expanded unit tests for 10-class RLE mask conversion, night oversampling, log exclusion, and multi-contour merging. |

### New Untracked Files
| File | Purpose |
| :--- | :--- |
| `app/modules/lidar_3d/det2d_codec.py` | Version-safe `.json.gz` wire codec (`vf_det2d_v1`); avoids cross-Python/NumPy `pickle`. |
| `app/modules/lidar_3d/det2d_remote_worker.py` | Standalone GPU worker (0 `app.*` imports). Runs unified YOLO-seg / RT-DETR + optional SAM 2.1 (`sam_override_masks=True`) + pose + 3× ROI pedestrian crop recovery. Safe tar path validation. |
| `app/modules/lidar_3d/det2d_remote_client.py` | HTTP client (`POST /infer/sequence`, packs uncompressed `.tar` from disk paths → decodes `.json.gz`). |
| `app/modules/lidar_3d/frustum_geometry.py` | Adaptive frustum grow, FGR ray-based 3D box proposal, occlusion-aware Mask Dice, front-ray visibility penalty. |
| `scripts/colab_train_2d.py` | Headless Colab trainer: direct CloudFront `curl` of `nuImages` (no Drive OAuth popup), converter, `val_fast.txt`, 15-min periodic checkpoint sync to Mac, `--upload-resume`, `--export-onnx`, `--download-best`. |
| `scripts/colab_cache_det2d.py` | Builds isolated offline `nuScenes-mini` 2D caches (`--via colab\|http\|local`), refuses to overwrite baseline `cache/det2d`, writes `cache_manifest.json`. (Fixed `ds.sample_meta(tok)["scene_name"]` dict access.) |
| `scripts/colab_gpu_bridge.py` | FastAPI GPU bridge serving `/health`, `/infer/sequence`, `/stop` in `--mode colab` (warm VRAM kernel, 1× retry, idle auto-stop) or `--mode local-gpu` (Mac MPS / enterprise CUDA). |
| `scripts/eval_n1_01b_report.py` | Single-pass dual-table N1-01B evaluator (`--split`, `--cache-dir`, `--cache-only`, `--config`, `--compare <baseline.json>`, `--out <prefix>`). |
| `tests/test_det2d_remote.py` | Unit tests for codec, safe tar extraction, remote client/fallback, and unified detector path. |
| `tests/test_frustum_geometry.py` | Unit tests for FGR/SLF frustum geometry modules. |
| `tests/test_iou3d_and_report.py` | Unit tests for exact `rotated_iou_3d`, `--nuscenes-native`, and N1-01B report rendering. |
| `docs/HANDOFF_2D_UPGRADE_N1_01B.md` | This handoff document. |

---

## 4. Weights, Caches & Training Artifacts

### Weights (`weights/`)
| File | Size | Status / Notes |
| :--- | :---: | :--- |
| `weights/nuimages_10cls_yolo26x_seg.pt` | `135 MB` | **PRIMARY (GPU/MPS).** Stripped FP16, 16 ep @ 1280. Full `nuImages` val (14,953 imgs / 133,463 inst): **Box mAP50 `0.7895` (`mAP50-95 0.5716`), Mask mAP50 `0.7613` (`mAP50-95 0.4784`)**. Per-class Box mAP50: `car 0.903`, `motorcycle 0.896`, `traffic_cone 0.882`, `pedestrian 0.844`, `barrier 0.836`, `bicycle 0.819`, `bus 0.790`, `truck 0.789`, `construction_vehicle 0.682`, `trailer 0.454`. Logs: `runs/colab_2d/nuimages_10cls_yolo26x_seg_1280/`. |
| `weights/nuimages_10cls_yolo26m_seg.pt` | `52 MB` | **CPU FALLBACK (flexible `imgsz`, fastest at `960`).** Stripped FP16, 17 ep converged (`best_fitness=0.99708`). `val_fast` (3,000 imgs): **Box mAP50 `0.7657` (`0.5466`), Mask mAP50 `0.7293` (`0.4504`)**. Logs: `runs/colab_2d/nuimages_10cls_yolo26m_seg_1280/`. |
| `weights/nuimages_10cls_yolo26m_seg.onnx` | `90 MB` | **DOCKER LOCAL CPU DEFAULT (`imgsz=1280` static).** Exported with `simplify=True`, `1.27×` faster than `.pt` at 1280 on Docker CPU via `onnxruntime 1.32.0`. |
| `weights/yolo26x-pose.pt` | `120 MB` | VRU 17-keypoint pose model paired with `YOLO26x-seg` on GPU/MPS. |
| `weights/nuimages_10cls_rtdetr_x.pt` | `386 MB` | **ABANDONED / DO NOT USE.** Dropped early because `optimizer=auto` pushed LR to ~0.029 (unstable Transformer mAP) and RT-DETR lacks native segmentation masks. |

### Isolated Offline 2D Caches (`datasets/nuscenes_cvat/cache/`)
| Cache Directory | Coverage | Version Tag (`cache_manifest.json`) | Notes |
| :--- | :---: | :--- | :--- |
| `cache/det2d` | 10 scenes (2424/2424) | Legacy 3-model + `nuimages_det_yolov8s` | **BASELINE — DO NOT OVERWRITE.** |
| `cache/det2d_yolo26x_seg_1280` | 10 scenes (2424/2424) | `nusc_det2d_yolo26x_seg_imgsz1280_pose26x` | **WINNER.** Built on Apple M2 MPS (`0 CU`). |
| `cache/det2d_yolo26x_seg_1600` | 10 scenes (2424/2424) | `nusc_det2d_yolo26x_seg_imgsz1600_pose26x` | Tested & rejected (`-4.0%` mAP vs 1280). |
| `cache/det2d_yolo26x_seg_sam2_1280` | `mini_val` 2 scenes (486/486) | `nusc_det2d_yolo26x_seg_sam2b_imgsz1280_pose26x` | Tested & rejected (~3× slower, worse NDS/Yaw/Two_wheels). |
| `cache/det2d_yolo26m_seg_1280` | 10 scenes (2424/2424) | `nusc_det2d_yolo26m_seg_imgsz1280_pose26x` | CPU fallback accuracy benchmark. |

---

## 5. Complete N1-01B Benchmark Results & Ablation Decisions

All reports are saved under `datasets/nuscenes_cvat/eval/`:
- Baseline: `n1_01b_baseline_mini_val.{json,md}`, `n1_01b_baseline_mini_train.{json,md}`
- Untuned 2D sweeps: `n1_01b_yolo26x_1280_mini_val.*`, `n1_01b_yolo26x_1600_mini_val.*`, `n1_01b_yolo26x_sam2_1280_mini_val.*`, `n1_01b_yolo26m_1280_mini_val.*`, `n1_01b_yolo26x_1280_mini_train.*`
- **Final Pilot (updated `nuscenes_tuned_config.json`):** `n1_01b_pilot_yolo26x_1280_mini_val.{json,md}`, `n1_01b_pilot_yolo26x_1280_mini_train.{json,md}`

### Held-out `mini_val` (81 frames: `scene-0103`, `scene-0916`)
| Configuration | T1 `nuScenes` mAP | T1 NDS | T1 R@2m / P@2m | T1 IoU 3D / R@0.5 | T1 Yaw / mAOE | T2 VF-sim mAP | T2 R / P / Flip% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline C3 (legacy 2D)** | `0.5469` | `0.5757` | `0.764 / 0.838` | `0.489 / 0.401` | `31.54° / 30.3°` | `0.6376` | `0.783 / 0.839 / 11.3%` |
| `YOLO26m-seg 1280` (default 3D) | `0.6010` | `0.5865` | `0.808 / 0.809` | `0.472 / 0.405` | `35.12° / 35.6°` | `0.6831` | `0.817 / 0.820 / 13.3%` |
| `YOLO26x-seg 1600` (default 3D) | `0.5878` | `0.5980` | `0.798 / 0.821` | `0.474 / 0.409` | `32.28° / 28.2°` | `0.6825` | `0.807 / 0.817 / 10.8%` |
| `YOLO26x-seg 1280 + SAM 2.1b` | `0.6279` | `0.6023` | `0.814 / 0.835` | `0.478 / 0.410` | `37.23° / 36.4°` | `0.7226` | `0.820 / 0.833 / 13.1%` |
| `YOLO26x-seg 1280` (default 3D) | `0.6282` | `0.6105` | `0.810 / 0.833` | `0.469 / 0.400` | `34.71° / 33.0°` | `0.7214` | `0.813 / 0.829 / 11.2%` |
| **Pilot (`YOLO26x-seg 1280` + Tuned 3D)** | **`0.6206`** | **`0.6142`** | **`0.807 / 0.842`** | **`0.472 / 0.406`** | **`33.22° / 29.3°`** | **`0.7177`** | **`0.815 / 0.836 / 10.1%`** |

### Full `mini_train` (323 frames: all 10 classes + 3 night/rain scenes)
| Configuration | T1 `nuScenes` mAP | T1 NDS | T1 R@2m / P@2m | T1 IoU 3D / R@0.5 | T1 Yaw | T2 VF-sim mAP | T2 R / P / Flip% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline C3 (legacy 2D)** | `0.3916` | `0.4423` | `0.646 / 0.708` | `0.468 / 0.317` | `22.18°` | `0.4143` | `0.645 / 0.719 / 7.3%` |
| `YOLO26x-seg 1280` (default 3D) | `0.4834` | `0.5063` | `0.736 / 0.677` | `0.464 / 0.360` | `21.06°` | `0.5023` | `0.737 / 0.700 / 6.6%` |
| **Pilot (`YOLO26x-seg 1280` + Tuned 3D)** | **`0.4898`** | **`0.5144`** | **`0.732 / 0.718`** | **`0.471 / 0.363`** | **`20.26°`** | **`0.5070`** | **`0.735 / 0.726 / 6.5%`** |

### Exact 3D Config Changes Applied to `app/modules/lidar_3d/nuscenes_tuned_config.json`
- **`use_mask_classes`:** added `"trailer"`, `"construction_vehicle"`, `"barrier"` (now 9/10 classes; `traffic_cone` kept bbox-based). Lifted `construction_vehicle` precision `0.806 → 0.966` and IoU `0.383 → 0.469`, `barrier` precision `0.460 → 0.558` and IoU `0.365 → 0.394`.
- **`camera_heading_classes`:** added `"motorcycle"`, `"bicycle"`. Cut `mini_val` motorcycle 180° flip rate `49.5% → 36.7%` and mAOE `33.0° → 29.3°`.
- **`enable_fgr_ray_proposal`:** kept `false` (FGR=true lost `-1.34%` mAP / `-1.47%` NDS across all 323 `mini_train` frames).
- **`conf_thresholds`** (tuned strictly on 323 `mini_train` frames maximizing `0.65 * NDS_proxy + 0.35 * F1@2m`):
  - `car: 0.45` (was `0.18`), `truck: 0.40` (was `0.30`), `bus: 0.22`, `trailer: 0.30`, `construction_vehicle: 0.15` (was `0.22`), `pedestrian: 0.12`, `motorcycle: 0.35` (was `0.14`), `bicycle: 0.22` (was `0.40`), `traffic_cone: 0.15` (was `0.08`), `barrier: 0.22` (was `0.06`).

---

## 6. Runtime Environment, Speed Benchmarks & Deployment Commands

### Measured 2D Inference Speed (`1600×900` nuScenes JPGs)
| Runtime | Model & `imgsz` | Speed | Est. 240 imgs (1 CVAT task) |
| :--- | :--- | :---: | :---: |
| Colab A100-40GB | `YOLO26x-seg .pt` (`1280`, FP16) | `~0.010 s/img` | ~2.5s GPU (~20s w/ tar+pose) |
| Apple M2 MPS (host `.venv`) | `YOLO26x-seg .pt` (`1280`, FP32) | `0.84 s/img` | ~3.4 min (`0 CU`) |
| Apple M2 CPU (host `.venv`) | `YOLO26m-seg .pt` (`960`) | `0.742 s/img` | ~3.0 min |
| Apple M2 CPU (host `.venv`) | `YOLO26m-seg .onnx` (`1280`) | `2.569 s/img` | ~10.3 min |
| Apple M2 CPU (host `.venv`) | `YOLO26m-seg .pt` (`1280`) | `3.185 s/img` | ~12.7 min |
| Apple M2 CPU (host `.venv`) | `YOLO26x-seg .pt` (`1280`) | `6.253 s/img` | ~25.0 min |
| **Docker `cvat_autolabel` (Linux arm64 CPU)** | **`YOLO26m-seg .onnx` (`1280`, ORT 1.32)** | **`3.718 s/img`** | **~14.9 min (current default)** |
| Docker `cvat_autolabel` (Linux arm64 CPU) | `YOLO26m-seg .pt` (`1280`) | `4.716 s/img` | ~18.9 min |
| Docker `cvat_autolabel` (Linux arm64 CPU) | `YOLO26m-seg .pt` (`960`) | `2.628 s/img` | ~10.5 min (fastest CPU preset) |

### Current Active `.env` & Docker State
- Container `cvat_autolabel` is `Up (healthy)` on Python `3.11.18`, `ultralytics 8.4.225`, `torch 2.15.0+cpu`, `onnxruntime 1.32.0`, mounting `app/` (ro), `pose_frustum/` (ro), `weights/` (rw), `workspaces/` (rw).
- Active `.env` settings:
  ```dotenv
  AUTOLABEL_DET2D_BACKEND=local
  AUTOLABEL_DET2D_UNIFIED_MODEL=weights/nuimages_10cls_yolo26m_seg.onnx
  AUTOLABEL_DET2D_IMGSZ=1280
  AUTOLABEL_DET2D_FALLBACK_LOCAL=1
  ```
- **IMPORTANT:** After editing `.env`, ALWAYS recreate the container with:
  ```bash
  ./cvat-ui-integration/build-and-deploy.sh --backend-only --dev
  ```
  (`docker restart cvat_autolabel` does **NOT** reload `.env`!)
- **To run `YOLO26x-seg 1280` via GPU bridge from Docker:**
  ```bash
  # Option A: Colab T4/L4/A100 GPU bridge (~0.08 CU/task on T4, auto-stops after 15m idle)
  .venv/bin/python scripts/colab_gpu_bridge.py --mode colab --gpu T4 --host 0.0.0.0 --port 8777 \
    --model weights/nuimages_10cls_yolo26x_seg.pt --pose-model yolo26x-pose.pt --imgsz 1280

  # Option B: Local Apple M2 MPS bridge (0 CU, offline)
  .venv/bin/python scripts/colab_gpu_bridge.py --mode local-gpu --device mps --host 0.0.0.0 --port 8777 \
    --model weights/nuimages_10cls_yolo26x_seg.pt --pose-model weights/yolo26x-pose.pt --imgsz 1280
  ```
  Then uncomment `AUTOLABEL_DET2D_BACKEND=remote_http` & `AUTOLABEL_DET2D_REMOTE_URL=http://host.docker.internal:8777` in `.env` and run `./cvat-ui-integration/build-and-deploy.sh --backend-only --dev`.

### Colab CLI & Local Environment Quirks
- Binary: `/Library/Frameworks/Python.framework/Versions/3.13/bin/colab` (`v0.8.0`).
- Current balance: **`494.04 CU`**, **`0.00 CU/hr`**, **0 active sessions**.
- `colab upload` base64-encodes the entire file into RAM in one JSON `PUT` — OK for `.pt` (~140 MB) & per-scene `.tar` (~35 MB), NEVER use for multi-GB datasets (use `curl` inside Colab VM).
- Always pass `--pose-model yolo26x-pose.pt` (NOT `--local-pose-model`) in Colab mode so Colab pulls it from GitHub in 2s instead of uploading 120 MB from Mac.
- `colab drivemount` triggers an interactive browser OAuth popup — avoid in headless scripts.
- Note on zsh: avoid unquoted `$VAR` word-splitting in `kill` commands; use `${=VAR}` or explicit arguments.

---

## 7. Live Local CVAT State (`http://localhost:8080`)

All 10 tasks in Project `#11` (`nuScenes-mini (10 scenes)`) were run end-to-end through `POST /autolabel/api/jobs` → `POST /autolabel/api/jobs/{id}/upload` (`merge_mode="replace_auto_only"`) with **`YOLO26x-seg 1280` + updated `nuscenes_tuned_config.json`** (total **1,594 tracks / 11,645 cuboids** in `2142.1s`):

| Project `#11` Task | Scene | Frames | Pred Tracks | Pred Cuboids | Wall Time | Untouched GT (Proj `#12`) |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `#70` | `[mini_val] scene-0103 (40f)` | 40 | 243 | 1,607 | 309.9s | `#80` (109 tracks) |
| `#71` | `[mini_val] scene-0916 (41f)` | 41 | 218 | 1,902 | 274.3s | `#81` (169 tracks) |
| `#72` | `[mini_train] scene-0061 (39f)` | 39 | 294 | 2,216 | 246.4s | `#82` (129 tracks) |
| `#73` | `[mini_train] scene-0553 (41f)` | 41 | 90 | 1,054 | 198.0s | `#83` (28 tracks) |
| `#74` | `[mini_train] scene-0655 (41f)` | 41 | 227 | 1,374 | 260.3s | `#84` (118 tracks) |
| `#75` | `[mini_train] scene-0757 (41f)` | 41 | 74 | 612 | 175.2s | `#85` (24 tracks) |
| `#76` | `[mini_train] scene-0796 (40f)` | 40 | 88 | 442 | 153.9s | `#86` (44 tracks) *(note: had 6 pre-existing `semi-auto` tracks preserved by `replace_auto_only`)* |
| `#77` | `[mini_train] scene-1077 (41f) - night` | 41 | 137 | 484 | 158.3s | `#87` (66 tracks) |
| `#78` | `[mini_train] scene-1094 (40f) - night rain` | 40 | 165 | 1,268 | 193.7s | `#88` (84 tracks) |
| `#79` | `[mini_train] scene-1100 (40f) - night` | 40 | 58 | 688 | 167.6s | `#89` (29 tracks) |

---

## 8. Candid Diagnosis & Prioritized Next Steps for Next Agent

**2D is no longer the bottleneck — do NOT spend more time/CU training 2D models.** All remaining accuracy and UX gaps are in **3D geometry, multi-frame accumulation, and tracking**:

1. **Priority 1 — Track Fragmentation & Over-Segmentation (`~2×` predicted tracks vs GT):**
   - Example: Task `#70` has `243` tracks vs `109` GT (`2.2×`); Task `#72` has `294` vs `129` GT (`2.3×`); ID switches are `154` on `mini_val` and `353` on `mini_train`.
   - **Action:** Inspect `app/modules/lidar_3d/sequence_postprocess.py` & `static_fill.py` & tracker association (`track_match_dist_m`, `max_track_age`, `single_frame_min_conf`, ego-motion world-frame static track merging, range/short-track pruning) to merge fragmented static/occluded tracks and prune low-value short tracks without losing recall.
2. **Priority 2 — 3D Box Tightness Ceiling (`IoU 3D ~0.47–0.51`, `Size within tol ~8%`):**
   - Single-sweep 32-beam LiDAR only exposes 1–2 faces of a vehicle (and only 3–15 points on motorcycles/pedestrians/cones), capping classical L-shape fitting.
   - **Action:** Accumulate LiDAR points across frames of the same track (multi-frame static/ego-compensated cloud fitting or `--sweeps` — see `docs/TRACKING.md` and `scripts/nuscenes_tune_eval.py --sweeps`) before fitting final track dimensions (`L/W/H`) and yaw.
3. **Priority 3 — Remaining 180° Orientation Flips (`motorcycle ~37%`, parked `car ~10%`, `construction_vehicle ~73%`):**
   - **Action:** Audit `app/modules/lidar_3d/heading_camera.py` (Orient Anything crop margins/padding for motorcycles & construction vehicles), multi-frame consensus voting across track views, and temporal anti-flip locks.
4. **Priority 4 — Close the #1 N1-01B Deliverable (`Thời gian / cuboid`):**
   - Have the user correct 1–2 live tasks (`#70` day val, `#78` night rain) in CVAT with the built-in Review Timing Log (`/autolabel/api/review-log/{job_id}/summary`), then pass `--time-baseline-sec` and `--time-pilot-sec` into `scripts/eval_n1_01b_report.py`.

---

## 9. Quick Verification Commands for Incoming Agent

```bash
# 1. Full unit test suite (last run: 314 tests OK in 38.7s)
.venv/bin/python -W ignore -m unittest discover -s tests -t .

# 2. Re-run N1-01B 2-table offline evaluation on cached YOLO26x-seg 1280 (0 CU)
.venv/bin/python scripts/eval_n1_01b_report.py \
  --split mini_val \
  --cache-dir datasets/nuscenes_cvat/cache/det2d_yolo26x_seg_1280 \
  --cache-only \
  --compare datasets/nuscenes_cvat/eval/n1_01b_baseline_mini_val.json

# 3. Verify Docker backend health, ONNX runtime & tuned config
curl -fsS http://localhost:8080/autolabel/api/health
docker exec cvat_autolabel python -c "import onnxruntime; from app.modules.lidar_3d import nuscenes_pipeline; c = nuscenes_pipeline.load_tuned_config(); print(onnxruntime.__version__, len(c.use_mask_classes), len(c.camera_heading_classes))"

# 4. Verify Colab is at 0.00 CU/hr
/Library/Frameworks/Python.framework/Versions/3.13/bin/colab sessions
/Library/Frameworks/Python.framework/Versions/3.13/bin/colab usage
```
