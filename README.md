# Mi - CVAT 3D LiDAR Auto-Labeling Platform

Focused, non-destructive 3D point cloud cuboid auto-labeling platform natively embedded into CVAT UI (`cvat_ui`) via a slide-over Drawer (`/autolabel/`) and backed by a self-contained Docker sidecar (`cvat_autolabel`, with vendored `pose_frustum/`).

> **Note:** Upstream CVAT (`v2.85.0`) source is **not** committed to this repository. Everything custom lives as lightweight UI overlays/patches (~260 KB) plus the backend sidecar (~1.9 MB).

## Submission (AI20K build phase)

- **Landing page:** [https://mi-cvat-landing.vercel.app](https://mi-cvat-landing.vercel.app) (an interactive 3D
  visualisation of the features, not the running tool). The live CVAT server on the Azure VM is switched off.
- **Problem:** labelling 3D cuboids in LiDAR point clouds by hand is slow. Mi - CVAT drafts the cuboids of a whole
  sequence (2D detection on the cameras → 3D boxes in the LiDAR → tracking across frames) inside CVAT, flags suspect boxes
  for review, and gives the labeller tools to fix them quickly.

| Required item | Where |
| --- | --- |
| Source code | this repository, branch `main` |
| Architecture diagram | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (diagram at the top), [docs/BAO_CAO_HE_THONG.md, section 2](docs/BAO_CAO_HE_THONG.md) |
| Specification and design | [docs/BAO_CAO_HE_THONG.md](docs/BAO_CAO_HE_THONG.md): problem and scope (1), architecture (2), algorithm (3), models (4), tools (5); [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): components, data flow, configuration |
| Testing | [docs/TESTING.md](docs/TESTING.md): unit tests, quality scoring, labelling-time pilot, deployment checks |
| Thumbnail | [docs/assets/thumbnail.png](docs/assets/thumbnail.png) |
| Weekly logs | [docs/WEEKLY_LOG.md](docs/WEEKLY_LOG.md); every experiment: [docs/EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md) |

**Team T019**

| Member | Work |
| --- | --- |
| PHẠM HỮU HƯNG-2A202603087 | Lead, splits the work, main developer: solution, auto label, UI design |
| LÊ ĐỨC THANH-2A202603328 | Auto QC; hand labelling for the timing pilot |
| NGUYỄN THÀNH TÀI-2A202603038 | Tools that help the reviewer; deployment |
| NGUYỄN VIẾT MINH-2A202604043 | Directions to develop next, tried ideas with Hưng |
| PHẠM QUANG HUY-2A202604055 | Tried a VLM approach (did not work out); auto label then fix for the timing pilot |

## Quick Start (Build Locally on Team Machine / Server)

Deploying this version on a server: start with the hand-over checklist, section 0 of [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)
(weights to copy with checksums, `.env`, Colab sign-in, checks after deploy).

1. Clone this repository and configure local CVAT credentials in `.env` (gitignored, never commit `.env`):
   ```bash
   git clone https://github.com/hungtun/cvat-lidar-3d-autolabel.git
   cd cvat-lidar-3d-autolabel
   cp .env.example .env
   # Set CVAT_USERNAME / CVAT_PASSWORD (or valid CVAT_TOKEN)
   ```

2. Place the model weights under `weights/` (gitignored, full table in [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)):
   - 2D (nuImages 10-class, non-commercial licence, not published): `nuimages_10cls_yolo26m_seg.onnx` (Docker CPU
     default) and/or `nuimages_10cls_yolo26x_seg.pt` + `yolo26x-pose.pt` (GPU bridge / MPS / CUDA).
   - Always: `yolov8s-seg.pt`, `yolov8s-pose.pt` (Docker CPU pose), `clip/ViT-B-32.pt` (fence filter for barriers).
   - Legacy 2D path (used when `AUTOLABEL_DET2D_UNIFIED_MODEL` is not set, as on the Azure deploy):
     `yolov8s-worldv2.pt`, `nuimages_det_yolov8s.pt`.
   - Optional, but auto label is clearly worse without it (`app/modules/lidar_3d/optional_weights.py`):
     `clean_1212/frustum_pointnet_lite.onnx` (3D boxes) and `clean_1212/heading_2d_letterbox.onnx` (heading of standing
     objects from the camera), both trained by this project.
   - Only for `camera_heading_backend` = `auto` or `orient_anything`: `orient_anything_small_crop.pt`, Orient Anything
     (CC-BY-4.0). It is the published checkpoint `cropsmallEx03/dino_weight.pt` of
     [Viglong/Orient-Anything](https://huggingface.co/Viglong/Orient-Anything), renamed.
   - `GET /api/health` lists which optional weights are present, and the dashboard warns before a run when one is
     missing.
   - Choose the 2D preset in `.env` (CPU ONNX default, faster CPU, GPU bridge, CUDA): see `.env.example` and
     [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md). After editing `.env`, recreate the sidecar with
     `./cvat-ui-integration/build-and-deploy.sh --backend-only --dev` (`docker restart` does not reload `.env`).

3. Start core CVAT services if not already running (auto-clones upstream CVAT `v2.85.0` into `.cvat-upstream/` when `CVAT_DIR` is not set, or uses `../cvat` / `~/cvat-day2` if present):
   ```bash
   # On a fresh machine/server, start core CVAT stack first:
   # git clone --branch v2.85.0 --depth 1 https://github.com/cvat-ai/cvat.git .cvat-upstream
   # (cd .cvat-upstream && docker compose up -d)

   # Build & deploy cvat_ui + cvat_autolabel (CPU / Apple Silicon / Linux):
   ./cvat-ui-integration/build-and-deploy.sh

   # Linux server with NVIDIA GPU (CUDA):
   ./cvat-ui-integration/build-and-deploy.sh --gpu
   ```
   - Routes `http://<cvat-host>:8080/autolabel/` to `cvat_autolabel` via Traefik ([docker-compose.autolabel.yml](cvat-ui-integration/docker-compose.autolabel.yml)).
   - Also starts `cvat_det2d_bridge`, which runs the 2D detector on a Google Colab GPU when a labeller picks
     **Cloud GPU** (`--no-bridge` to leave it out). Sign in to Google once per machine:
     `docker exec -it cvat_det2d_bridge colab whoami`. Colab is used, and its compute units spent, only after someone
     presses **Find a T4**; the session stops after 15 idle minutes ([docs/DEPLOYMENT.md](docs/DEPLOYMENT.md), 4.0).
   - Open any CVAT 3D Task or Job at `http://localhost:8080` and click **Auto Label** in the top bar.

4. Optional host dev mode (`http://127.0.0.1:8766`):
   ```bash
   ./run.sh
   ```

## Fast Server Deploy with GHCR Pre-built Images

GitHub Actions ([build-and-push-images.yml](.github/workflows/build-and-push-images.yml)) automatically builds and pushes `ghcr.io/<owner>/cvat-ui:v2.85.0-autolabel`, `ghcr.io/<owner>/cvat-lidar-3d-backend:latest` and `ghcr.io/<owner>/cvat-det2d-bridge:latest` on every push to `main` (and `:gpu` via manual `workflow_dispatch` with `build_gpu=true`).

1. On the deploy server (first-time setup):
   - Ensure core CVAT `v2.85.0` containers (`cvat_server`, `cvat_db`, `traefik`, ...) are running.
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
- **2D detection:** one 10-class nuImages instance-segmentation model, YOLO26x-seg on GPU (box mAP50 0.79) or YOLO26m-seg ONNX on CPU (the Docker default), plus a pose model. A GPU bridge (`scripts/colab_gpu_bridge.py`: Colab, Mac MPS or a CUDA server) runs a whole task in one batch and falls back to local CPU. Without a unified model the legacy path runs (YOLOv8s-seg + YOLO-World + a nuImages YOLOv8s for barrier / construction vehicle). CLIP (`clip/ViT-B-32.pt`) drops fences from barriers.
- **3D per frame:** RANSAC ground, LiDAR-first vehicle clusters, mask-cut frustum clusters with SLF adaptive grow and occlusion-aware Mask Dice, L-shape / pose-guided fitting, LQS confidence. N1-01B Pilot vs the old 2D on mini_val: mAP 0.547 → 0.621, NDS 0.576 → 0.614 ([docs/EVALUATION.md](docs/EVALUATION.md)).
- **Tracking and sequence clean-up:** static-first tracking in world coordinates, anchor-frame size lock, weak-track filter, overlap clean-up, static fill of missed frames, rider absorption, barrier clean-up, and heading of standing vehicles from shape and from the camera (`weights/clean_1212/heading_2d_letterbox.onnx`). Details and measurements in [docs/TRACKING.md](docs/TRACKING.md).
- **Annotation guideline output (`app/modules/lidar_3d/guideline.py`):** the 8 classes of `3D_Cuboid_Annotation_Guideline_V1` (Car, Truck, Trailer, Bus, Construction_vehicle, Pedestrian, Two_wheels, Barrier; no traffic cones), the class ranges (vehicles 50 m, pedestrians and two-wheelers 40 m, barriers 30 m), and only CVAT's own `occluded` / `outside`. An object hidden for at most 6 frames keeps its track ID with interpolated, occluded boxes; a longer gap starts a new ID (`track_occlusion.py`).
- **Non-Destructive CVAT Merger:** Chunked `PATCH ?action=create`, 3D BEV IoU deduplication, manual-work preservation (`replace_auto_only` keeps manual and semi-auto tracks), pre-upload snapshots, and one-click Surgical Receipt Undo.
- **Auto QC (`POST /api/qc/run`, dashboard):** read-only rules on the job's current annotations, each issue tagged with the guideline's reviewer criterion (Taxonomy & Completeness, Cuboid Accuracy, Heading & Yaw, Size Consistency, Track ID & Interpolation) and, where it applies, its issue type (UNCERTAIN_CLASS, UNCERTAIN_SCOPE, ATTRIBUTE_CHECK, UNCERTAIN_TRACK, LOW_VISIBILITY). Rules: size against the guideline size table and the class bounds, track size lock (5 %), floating / sunk (a box off its track's neighbouring frames, or a whole track off the road where the road is seen), duplicates, 180° flips inside a track, class names, range, hidden-then-same-ID gaps, occluded flag against the LiDAR points. What auto label itself was unsure about is kept with the run (never uploaded) and listed as "Check first" on untouched prelabels. The **QC overview** card counts issues per criterion plus CheckID pairs. Code: `app/modules/lidar_3d/qc_rules.py`.
- **VinFast-style annotation tools (`cvat-ui-integration/src/vf-tools`, `app/modules/lidar_3d/tools/`):** Fit ground (with ground anchors), Snap / Snap + measure / Snap every box, Snap the sequence, Fix 180° flips, Align heading, Analyze track, Sync size, Multi-frame mode, Global map and CheckID. List and scores in [docs/BAO_CAO_HE_THONG.md, section 5.2](docs/BAO_CAO_HE_THONG.md).
- **Review tools (CVAT UI, `review-tools.patch`):** the camera that sees the selected cuboid best is highlighted; a review timing log records how long each cuboid stays selected and whether it was edited (`GET /api/review-log/{job_id}/summary`, CSV export).
- **3D Point Cloud Appearance Controls:** brightness, point size, colormap (`Original`, `Distance`, `Height`, `Intensity`), distance and height range filters, camera cuboid projection, distance to ego and range rings.

## Results (submitted version)

Numbers to quote come from **50 scenes of the official nuScenes val split** (2,014 frames, 40,162 GT boxes), scored once
and never used to tune anything. No scene or drive of this set was used to train the self-trained models or the 2D
detector. Full reports: [docs/results/](docs/results/); per-class tables and the whole system: [docs/BAO_CAO_HE_THONG.md](docs/BAO_CAO_HE_THONG.md); how they were made: [docs/EVALUATION.md](docs/EVALUATION.md).

| Table 1: nuScenes, 10 classes | Geometry only, no size priors | Algorithm only | **Submitted (algorithm + self-trained models)** |
| --- | ---: | ---: | ---: |
| mAP | 0.413 | 0.520 | **0.605** |
| NDS_proxy | 0.364 | 0.508 | **0.618** |
| Recall / precision @ 2 m | 0.684 / 0.585 | 0.760 / 0.678 | **0.822 / 0.694** |
| Mean 3D IoU | 0.222 | 0.513 | **0.565** |
| Mean yaw error / boxes flipped 180° | 34.6° / 7.3% | 21.2° / 6.8% | **12.1° / 2.0%** |

Table 2 (guideline classes and reviewer criteria, **simulated on nuScenes data, not real VinFast data**): mAP 0.321 →
0.451 → **0.527**. Objects found that a reviewer could accept as they are: **4.2%**; after a small fix: **24.2%**. The
labels are drafts for a person to review, not finished labels.

**Labelling time (pilot, one person per way):** on 10 frames of scene-0103, hand labelling took 95 min for 87 correct
boxes (3D IoU ≥ 0.5, recall 0.39); auto label then review took 29.3 min for 181 correct boxes (recall 0.73): 65.5 →
9.7 s per correct box, about 85% less. Limits and the full table: [docs/results/timing_scene-0103_f000-009.md](docs/results/timing_scene-0103_f000-009.md).

**Known limits:** on the 30-scene dev set, the 2D detector loses 16% of cars, 31% of pedestrians and 34% of bicycles
before 3D starts. Sizes within the guideline's ±5% stay low (15.7% of boxes on the 50 val scenes), mostly because the
32-beam LiDAR of nuScenes is sparse: 65% of the cars of the dev set have fewer than 20 points (median 9). There is no
labelled VinFast data to measure on yet.

## Documentation

Read first: the system report of the submitted version (Vietnamese). The rest is reference.

| Document | Content |
| --- | --- |
| [docs/BAO_CAO_HE_THONG.md](docs/BAO_CAO_HE_THONG.md) | **System report of the submitted version:** architecture, algorithm, models, tools, results per class, labelling time, limits, deployment |
| [docs/EVALUATION.md](docs/EVALUATION.md) | How everything is scored, current scores (two tables, tools, Auto QC), demo script and how to measure again |
| [docs/results/](docs/results/) | Reports of the submitted version: 50 val scenes (submitted, algorithm only, no size priors) and the labelling-time pilot |
| [docs/TESTING.md](docs/TESTING.md) | Testing: unit tests, quality scoring, labelling-time pilot, deployment checks |
| [docs/WEEKLY_LOG.md](docs/WEEKLY_LOG.md) | Weekly log of the build phase (26/11–13/12) |
| [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) | Weights, Docker, `.env` 2D presets, GPU bridge (Colab service), 2D caches, Azure, retraining the self-trained models |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Components, data flow, configuration switches, project layout |
| [docs/TRACKING.md](docs/TRACKING.md) | Pipeline after per-frame fitting, and every fix with its effect (sections are referenced from code) |
| [docs/MENTOR_REPORT_2026-12-12.md](docs/MENTOR_REPORT_2026-12-12.md) | Answers to the two mentor reviews (12–13/12), kept for history |
| [docs/EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md) | Every milestone from the first tune to the Pilot, 2D training, speed, rejected experiments |
| [docs/archive/](docs/archive/) | Finished plans kept for reference: CVAT UI rebuild and its review, dual guideline plan, 2D upgrade hand-off |

## Testing

```bash
python3.11 -m venv .venv
./.venv/bin/pip install -r requirements-dev.txt
./.venv/bin/python -m unittest discover -s tests -t .
```

The tests need no weights and no nuScenes data: tests that check model gating use 1-byte placeholder weights
(`tests/placeholder_weights.py`). The backend image pins its packages in `constraints-docker.txt`. What each test group
covers, and the other checks (scoring, labelling-time pilot, deployment): [docs/TESTING.md](docs/TESTING.md).
