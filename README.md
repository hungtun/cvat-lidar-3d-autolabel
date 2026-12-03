# Mi - CVAT 3D LiDAR Auto-Labeling Platform

Focused, non-destructive 3D point cloud cuboid auto-labeling platform natively embedded into CVAT UI (`cvat_ui`) via a slide-over Drawer (`/autolabel/`) and backed by a self-contained Docker sidecar (`cvat_autolabel`, with vendored `pose_frustum/`).

> **Note:** Upstream CVAT (`v2.74.1`) source is **not** committed to this repository. Everything custom lives as lightweight UI overlays/patches (~260 KB) plus the backend sidecar (~1.9 MB).

## Quick Start (Build Locally on Team Machine / Server)

1. Clone this repository and configure local CVAT credentials in `.env` (gitignored, never commit `.env`):
   ```bash
   git clone https://github.com/hungtun/cvat-lidar-3d-autolabel.git
   cd cvat-lidar-3d-autolabel
   cp .env.example .env
   # Set CVAT_USERNAME / CVAT_PASSWORD (or valid CVAT_TOKEN)
   ```

2. Ensure local model weights are placed under `weights/` (gitignored):
   - `weights/yolov8s-worldv2.pt`
   - `weights/yolov8s-seg.pt`
   - `weights/yolov8s-pose.pt`
   - `weights/clip/ViT-B-32.pt`

3. Start core CVAT services if not already running (auto-clones upstream CVAT `v2.74.1` into `.cvat-upstream/` when `CVAT_DIR` is not set, or uses `../cvat` / `~/cvat-day2` if present):
   ```bash
   # On a fresh machine/server, start core CVAT stack first:
   # git clone --branch v2.74.1 --depth 1 https://github.com/cvat-ai/cvat.git .cvat-upstream
   # (cd .cvat-upstream && docker compose up -d)

   # Build & deploy cvat_ui + cvat_autolabel (CPU / Apple Silicon / Linux):
   ./cvat-ui-integration/build-and-deploy.sh

   # Linux server with NVIDIA GPU (CUDA):
   ./cvat-ui-integration/build-and-deploy.sh --gpu
   ```
   - Routes `http://<cvat-host>:8080/autolabel/` to `cvat_autolabel` via Traefik ([docker-compose.autolabel.yml](cvat-ui-integration/docker-compose.autolabel.yml)).
   - Open any CVAT 3D Task or Job at `http://localhost:8080` and click **Auto Label** in the top bar.

4. Optional host dev mode (`http://127.0.0.1:8766`):
   ```bash
   ./run.sh
   ```

## Fast Server Deploy with GHCR Pre-built Images

GitHub Actions ([build-and-push-images.yml](.github/workflows/build-and-push-images.yml)) automatically builds and pushes `ghcr.io/<owner>/cvat-ui:v2.74.1-autolabel` and `ghcr.io/<owner>/cvat-lidar-3d-backend:latest` on every push to `main` (and `:gpu` via manual `workflow_dispatch` with `build_gpu=true`).

1. On the deploy server (first-time setup):
   - Ensure core CVAT `v2.74.1` containers (`cvat_server`, `cvat_db`, `traefik`, ...) are running.
   - If the GHCR packages are private, authenticate once: `docker login ghcr.io`.

2. Pull & update `cvat_ui` + `cvat_autolabel` without building locally:
   ```bash
   git pull
   ./cvat-ui-integration/build-and-deploy.sh --pull

   # Or with NVIDIA GPU image (:gpu) & GPU passthrough:
   ./cvat-ui-integration/build-and-deploy.sh --pull --gpu
   ```

## Capabilities (`det_lidar_3d`)

- **Mi - CVAT Branding & Liquid Glass UI (`cvat-ui-integration/`):** Custom geometric `Mi - CVAT` SVG wordmark, translucent Liquid Glass workspace theme (light/dark modes, toggle via `?glass=off`), and polished sidebars/controls.
- **Pose-Frustum-3D Dual-Branch (`pose_frustum/`):** KITTI / calibrated point cloud + context image (`yolov8s-seg.pt` + `yolov8s-pose.pt` + L-Shape fitting + 3D MOT).
- **nuScenes 6-Camera LiDAR-First:** 360° 6-camera (`CAM_FRONT*` / `CAM_BACK*`) with `0.20m` BEV voxelized OBB fitting, pedestrian detachment, heavy-vehicle density-weighted track length locking, and open-vocab `yolov8s-worldv2.pt` + offline `clip/ViT-B-32.pt`.
- **360° LiDAR-Only Fallback:** Automatic calibration-free fallback for multi-camera / uncalibrated 1080p tasks with 2-stage front/rear heading disambiguation and configurable `min_vehicle_points` filtering.
- **Track Anchor-Frame Refinement & Ego-Motion:** Automatically selects each track's best-observed anchor frame (point density, completeness, range, and size consistency) and propagates consistent dimensions, class, and heading across the track while re-anchoring centers on the sensor-facing face.
- **Sparse track keyframes (`sparse_keyframes`, `keyframe_tolerance_m`):** Tracks are uploaded with only the keyframes CVAT cannot rebuild by its own cuboid interpolation within 0.20 m / 5° / 0.10 m (one knob scales all three), so a fix on one keyframe carries over to the frames around it. A box where a review flag changes (occluded, quality flag, clamped size, or low confidence) stays a keyframe, and so does each track's least confident box, so CVAT shows every flag on the same frames as before and QC points at the same box. On the saved nuScenes runs this keeps 80–90% of boxes as keyframes with unchanged accuracy; details and the world-frame option in [docs/TRACKING.md](docs/TRACKING.md).
- **3D Point Cloud Appearance Controls:** Native CVAT Appearance controls for LiDAR point brightness, point size, colormap mode (`Original`, `Distance`, `Height`, `Intensity`), distance range slider with `30m / 50m / 80m / All` presets, height range filter, 3D→2D camera cuboid projection (`Project selected cuboid only`), `Show distance to ego`, and customizable concentric `Show range rings`.
- **Non-Destructive CVAT Merger:** Chunked `PATCH ?action=create`, 3D BEV IoU deduplication, manual-work preservation, pre-upload snapshots, and one-click Surgical Receipt Undo. A track counts on every frame CVAT shows it (keyframes, interpolated frames, and the tail of a track left open), for deduplication and *skip annotated frames*; the scope of *replace auto only* stops at a track's last keyframe, so an open tail never pulls an old auto track into deletion.
- **`size_clamped` prelabel attribute:** `min` / `max` when a box's size sits on a class clamp bound (the prior decided the size, not the points), `none` otherwise. Add a `size_clamped` select attribute (`none`, `min`, `max`) to the task labels to receive it (`scripts/nuscenes_prepare_cvat_task.py` does).
- **Auto QC (`POST /api/qc/run`, dashboard section 5):** Read-only rules on the job's current annotations — abnormal size, box floating / sunk against the local ground (from the frame's point cloud), duplicate boxes, and 180° heading flips inside a track. Frames CVAT interpolates between track keyframes, and the tail of a track left open up to the job's last frame, are read too: the ground and duplicate rules run on every box, the other rules on keyframes (`track_size` still takes each track's median over every frame it shows). Each box gets OK / REVIEW / POOR; clicking an issue in the panel jumps CVAT to that frame and selects the box. Code: `app/modules/lidar_3d/qc_rules.py`.
- **Review tools (CVAT UI, `review-tools.patch`):** When a cuboid is selected, the camera panel that sees it best is highlighted as *best view*, and the first panel switches to that camera if none shows it. A review timing log records how long each cuboid stays selected and whether it was edited; `GET /api/review-log/{job_id}/summary` (dashboard section 6) reports seconds per cuboid and the share accepted without an edit, by source (`auto` / `manual`), label and user, with a CSV export.
- **180° flip rate in evaluation:** `evaluate_nuscenes` reports the share of true positives pointing backwards (> 150° heading error) per class, per range bin, for pedestrians + two-wheelers, and for static objects (GT velocity from the nuScenes annotations).
- **Auto QC extras:** `track_size` flags a box much bigger or smaller than the rest of its track; `prelabel_hint` lists untouched prelabels (CVAT source `auto`) with low pipeline confidence (bottom 15% of the job), a non-OK quality flag, or a clamped size, so they are reviewed first. `scripts/qc_tune.py --job-id N` injects synthetic errors into a job and reports QC recall per error kind and the false-alarm rate across thresholds.
- **Simplified VRU heading (`vru_heading_mode=simplified`):** Pose decides only the pedestrian / rider heading — shoulders and hips lifted to 3D when near (< 15 m), otherwise 2D shoulder order + nose side against the camera ray, snapped to 8 directions; no pose leaves the heading to tracking (`scripts/nuscenes_tune_eval.py --stage eval --vru-heading-mode simplified`). On nuScenes mini_val it does not beat the full fitter (180° flip rate 21.7% vs 17.3%), so `full` stays the default; numbers in `docs/DEMO.md`.

Tracking and cross-camera box merging are described in [docs/TRACKING.md](docs/TRACKING.md); the demo script and measurement protocol in [docs/DEMO.md](docs/DEMO.md).

## Testing

```bash
./.venv/bin/python -m unittest discover -s tests -v
```
