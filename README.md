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
   - optional, but auto label is clearly worse without them (`app/modules/lidar_3d/optional_weights.py`):
     - `weights/nuimages_det_yolov8s.pt`: barrier / construction vehicle detector trained on nuImages
       (`scripts/train_nuimages_det.py`, non-commercial licence, not published). Without it YOLO-World takes over:
       mini_train barrier AP 0.61 → 0.22.
     - `weights/orient_anything_small_crop.pt`: Orient Anything (CC-BY-4.0), heading of standing vehicles from the
       camera. It is the published checkpoint `cropsmallEx03/dino_weight.pt` of
       [Viglong/Orient-Anything](https://huggingface.co/Viglong/Orient-Anything), renamed. Without it heading comes
       from the LiDAR only: mini_val 180° flips 9.6 % → 13.7 %.
   - `GET /api/health` lists which optional weights are present, and the dashboard warns before a run when one is
     missing.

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

2. Weights: the images hold no weights; `weights/` on the server is mounted into `cvat_autolabel`. The Azure deploy
   job downloads the four required files and Orient Anything (checked against its SHA-256). For the nuImages
   detector, either copy it once (it stays across deploys):
   ```bash
   scp -i <key>.pem weights/nuimages_det_yolov8s.pt <user>@<host>:cvat-lidar-3d-autolabel/weights/
   ```
   or set the GitHub secret `NUIMAGES_DET_WEIGHTS_URL` to a private download link (signed URL, private Hugging Face
   file...) and the job fetches it when the file is missing. The job ends with a warning for every optional file
   still missing. A new auto label run picks up added weights without restarting `cvat_autolabel`.

3. Pull & update `cvat_ui` + `cvat_autolabel` without building locally:
   ```bash
   git pull
   ./cvat-ui-integration/build-and-deploy.sh --pull

   # Or with NVIDIA GPU image (:gpu) & GPU passthrough:
   ./cvat-ui-integration/build-and-deploy.sh --pull --gpu
   ```

## Capabilities (`det_lidar_3d`)

- **Mi - CVAT Branding & Liquid Glass UI (`cvat-ui-integration/`):** Custom geometric `Mi - CVAT` SVG wordmark, translucent Liquid Glass workspace theme (light/dark modes, toggle via `?glass=off`), and polished sidebars/controls.
- **nuScenes only (LIDAR_TOP + 6 cameras):** every frame needs its calibration and the six camera images; a frame missing either stops the run with an error (no KITTI profile, no LiDAR-only fallback). Geometry primitives come from `pose_frustum/` (RANSAC ground, frustum DBSCAN, L-Shape, pose-guided fitter, LQS).
- **2D detection:** YOLOv8-seg + open-vocabulary `yolov8s-worldv2.pt`; a YOLOv8s trained on nuImages (`weights/nuimages_det_yolov8s.pt`, non-commercial licence) takes over barrier and construction vehicle; CLIP (`clip/ViT-B-32.pt`) drops fences from barriers.
- **Tracking and sequence clean-up:** static-first tracking in world coordinates, anchor-frame size lock, weak-track filter, overlap clean-up, static fill of missed frames, rider absorption, barrier clean-up, and heading of standing vehicles from shape and from the camera (Orient Anything, `weights/orient_anything_small_crop.pt`, CC-BY-4.0). Details and measurements in [docs/TRACKING.md](docs/TRACKING.md).
- **Annotation guideline output (`app/modules/lidar_3d/guideline.py`):** the 8 classes of `3D_Cuboid_Annotation_Guideline_V1` (Car, Truck, Trailer, Bus, Construction_vehicle, Pedestrian, Two_wheels, Barrier; no traffic cones), the class ranges (vehicles 50 m, pedestrians and two-wheelers 40 m, barriers 30 m), and only CVAT's own `occluded` / `outside`. An object hidden for at most 6 frames keeps its track ID with interpolated, occluded boxes; a longer gap starts a new ID (`track_occlusion.py`).
- **Non-Destructive CVAT Merger:** Chunked `PATCH ?action=create`, 3D BEV IoU deduplication, manual-work preservation (`replace_auto_only` keeps manual and semi-auto tracks), pre-upload snapshots, and one-click Surgical Receipt Undo.
- **Auto QC (`POST /api/qc/run`, dashboard):** read-only rules on the job's current annotations, each issue tagged with the guideline's reviewer criterion (Taxonomy & Completeness, Cuboid Accuracy, Heading & Yaw, Size Consistency, Track ID & Interpolation) and, where it applies, its issue type (UNCERTAIN_CLASS, UNCERTAIN_SCOPE, ATTRIBUTE_CHECK, UNCERTAIN_TRACK, LOW_VISIBILITY). Rules: size against the guideline size table and the class bounds, track size lock (5 %; a pedestrian's length and width 10 % and at least 8 cm, since they change with the stride), floating / sunk (a box off its track's neighbouring frames, or a whole track off the road where the road is seen), duplicates, 180° flips inside a track, class names, range, hidden-then-same-ID gaps, tracks that never end (last keyframe not `outside`, so CVAT holds the box to the job's end), occluded flag against the LiDAR points. Tracks are read as CVAT shows them: the boxes it interpolates between keyframes are checked too, one issue per stretch. What auto label itself was unsure about is kept with the run (never uploaded) and listed as "Check first" on untouched prelabels. Issues are listed one line per object (a track off its size on six frames is one line, its frames shown as ranges, and an object's issues under several rules share that line), and "N to check" counts those objects. The **QC overview** card counts objects per criterion plus CheckID pairs. Code: `app/modules/lidar_3d/qc_rules.py`.
- **VinFast-style annotation tools (`cvat-ui-integration/src/vf-tools`, `app/modules/lidar_3d/tools/`):** Fit ground (with ground anchors), Snap / Snap + measure / Snap every box, Snap the sequence, Fix 180° flips, Align heading, Analyze track, Sync size, Multi-frame mode, Global map and CheckID. Plan and status in [docs/VINFAST_TOOLS_PLAN.md](docs/VINFAST_TOOLS_PLAN.md).
- **Review tools (CVAT UI, `review-tools.patch`):** the camera that sees the selected cuboid best is highlighted; a review timing log records how long each cuboid stays selected and whether it was edited (`GET /api/review-log/{job_id}/summary`, CSV export).
- **3D Point Cloud Appearance Controls:** brightness, point size, colormap (`Original`, `Distance`, `Height`, `Intensity`), distance and height range filters, camera cuboid projection, distance to ego and range rings.

## Documentation

| Document | Content |
| --- | --- |
| [docs/EVALUATION.md](docs/EVALUATION.md) | Current scores against the nuScenes GT rewritten to the guideline: auto label, tools, Auto QC |
| [docs/TRACKING.md](docs/TRACKING.md) | Pipeline after per-frame fitting, and every fix with its effect |
| [docs/DEMO.md](docs/DEMO.md) | Demo script and how to measure |
| [docs/VINFAST_TOOLS_PLAN.md](docs/VINFAST_TOOLS_PLAN.md) | Plan and status of the VinFast-style tools |
| [docs/UI_REBUILD_PLAN.md](docs/UI_REBUILD_PLAN.md), [docs/UI_REVIEW.md](docs/UI_REVIEW.md) | CVAT UI rebuild and its review |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Components and project layout |

## Testing

```bash
./.venv/bin/python -m unittest discover -s tests -t .
```
