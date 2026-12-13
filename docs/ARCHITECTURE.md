# CVAT 3D LiDAR Auto-Labeling — Architecture

**Platform:** CVAT v2.85.0 (upstream, not in this repo) + UI patches (`cvat-ui-integration/`) + Docker sidecar
`cvat_autolabel` (FastAPI, port 8766, behind Traefik at `/autolabel/`).
**Data:** nuScenes (LIDAR_TOP + surround cameras) or plain 3D `.pcd` point clouds. Calibration is resolved automatically
without modifying `.pcd` headers (`calibration_resolver.py` reads directly from CVAT's extracted ZIP directory via
read-only mount `cvat_data:/cvat_data:ro`, supporting CVAT/Supervisely `.jpg.json` sidecars, raw nuScenes JSON tables,
`calib/*.json`, `calib/*.txt`, legacy `# NUSCENES_*` headers, server nuScenes dataroot match, and opt-in nominal rigs).
Deployment, `.env` presets and the GPU bridge: [DEPLOYMENT.md](DEPLOYMENT.md). Scores: [EVALUATION.md](EVALUATION.md),
history: [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md), every 3D fix: [TRACKING.md](TRACKING.md).

```mermaid
flowchart TD
    subgraph Browser ["Browser: CVAT UI (:8080)"]
        CVAT["CVAT 3D canvas + patches<br/>Auto Label drawer, VF tools, review tools, global map"]
        UI["Dashboard iframe /autolabel/"]
        CVAT --> UI
    end

    subgraph Sidecar ["cvat_autolabel (Docker, CPU or CUDA)"]
        API["FastAPI: jobs, upload / undo, QC, tools, review log"]
        RUN["JobRunner + RunStore (workspaces/)"]
        D2["2D: NuScenesDetector2D<br/>YOLO26-seg 10 classes + pose"]
        F3["3D: NuScenesFrustumPipeline<br/>ground, frustum clusters (SLF), L-shape / pose fit"]
        TRK["NuScenesGlobalTracker + sequence post-process"]
        MRG["Merger: validate, BEV dedup, replace_auto_only, receipts"]
        API --> RUN --> D2 --> F3 --> TRK --> MRG
    end

    subgraph GPU ["GPU bridge (optional)"]
        BR["colab_gpu_bridge.py<br/>Colab T4/A100, Mac MPS, CUDA server"]
    end

    UI <-->|HTTP JSON| API
    D2 -.->|"remote_http: .tar of a task's JPGs -> vf_det2d_v1 .json.gz"| BR
    MRG -->|"chunked PATCH create / delete"| CVATServer["CVAT server"]
```

## 1. 2D perception (`nuscenes_detector2d.py`)

| Mode | Model | When |
| --- | --- | --- |
| Unified, local | `nuimages_10cls_yolo26m_seg.onnx` (CPU, default in Docker) or `.pt`; `nuimages_10cls_yolo26x_seg.pt` on CUDA | `AUTOLABEL_DET2D_UNIFIED_MODEL` set |
| Unified, remote | YOLO26x-seg 1280 + `yolo26x-pose` on the GPU bridge, one batch per task (`det2d_remote_client.py` → `det2d_remote_worker.py`, wire codec `det2d_codec.py`); falls back to local when `AUTOLABEL_DET2D_FALLBACK_LOCAL=1` | `AUTOLABEL_DET2D_BACKEND=remote_http` |
| Legacy (3 models) | YOLOv8s-seg (COCO classes) + YOLO-World v2 (cone, barrier, construction vehicle, trailer) + nuImages YOLOv8s 4-class (barrier, construction vehicle) | No unified model configured; what the Azure deploy still ships |

All modes output `Det2D` (class, box, confidence, mask polygon, keypoints). Pose (17 keypoints, plus a 3× ROI crop for
small pedestrians) feeds VRU heading and rider coupling. The remote worker can also run RT-DETR and SAM 2.1 mask
refinement; both were measured and not used (EXPERIMENT_LOG, part D).

## 2. 3D per frame (`nuscenes_pipeline.py`, `frustum_pointnet.py`, `frustum_geometry.py`, `pose_frustum/`)

1. Ground: RANSAC per cell (`ground_mode=ransac`).
2. **Package C Pillar 1 (`frustum_pointnet.py`, §28):** Batched `FrustumPointNetLite` (`weights/clean_1212/frustum_pointnet_lite.onnx`,
   5.2 MB CPU ONNX, ~25 ms/30 boxes) handles the 7 single-camera classes (`car`, `construction_vehicle`, `pedestrian`,
   `motorcycle`, `bicycle`, `traffic_cone`, `barrier`) in `replace` mode with per-class 2D-to-3D projection envelope
   expansion (`frustum_pointnet_box_expand`, `use_mask=false`) and learned 3D IoU confidence blending. If weights are
   absent or a frustum abstains (`iou_pred < 0.18` or `< 2` points), it falls back cleanly to the geometric fitter.
3. **360° LiDAR-first heavy vehicles (`truck`, `bus`, `trailer`):** Global 360° connected vehicle components clustered
   across camera seams (`enable_lidar_first_vehicles`, `enable_global_vehicle_components`) + articulated tractor/trailer
   splitting (`_split_articulated`), keeping long multi-camera vehicles intact where single-camera frustums clip.
4. Geometric fallback & VRU/SLF primitives: mask-cut frustum DBSCAN (`pose_frustum/pointcloud_proc/frustum_cluster.py`),
   SLF adaptive frustum grow, L-shape / PCA yaw (`l_shape_fitter.py`), 17-keypoint pose fitter (`pose_box_fitter.py`),
   occlusion-aware Mask Dice + front-ray visibility (SLF), sparse 1–6 pt LiDAR anchor (`nuscenes_native`), and monocular
   fallback. FGR stage II ray proposal exists but is off.
5. Confidence: 2D score fused with learned 3D IoU (FPN) and LQS score (`lqs_scorer.py`), followed by strict BEV NMS.

## 3. Sequence & Dual Guideline Profile (`adapter.py`, `nuscenes_tune_eval.postprocess_scene`)

Tracker (`nuscenes_tracker.py`, static-first in world frame, TRACKING §2) → anchor-frame refine → end-of-sequence
clean-up (§4) → static fill (§11) → clean barriers (§14) → heading of standing vehicles from shape and camera
(**Package C Pillar 2 `LetterboxHeading2DNet` ConvNeXt-Tiny** `weights/clean_1212/heading_2d_letterbox.onnx`, 160×160
aspect-preserving letterbox crops, standing pedestrians included, skipped when the file is missing, §16–17, §28) → joint analytical L-BFGS-B track
refiner (`joint_track_refiner.py`, §27, moving heavy flat-walled vehicles `truck`/`bus`/`trailer`, enabled for **both**
profiles) → size floor (`size_floor.py`, §25).

The user selects `guideline_profile` directly in the Auto Label dashboard (on the same CVAT task/dataset):

| Rule | `vf_guideline` (default — simulated VF) | `nuscenes_native` (standard nuScenes, via `nuscenes_native_overrides`) |
| --- | --- | --- |
| Output taxonomy | 8 VF classes (drops `traffic_cone`; maps `motorcycle`/`bicycle` to `Two_wheels` if task uses VF labels) | All 10 nuScenes classes (incl. `traffic_cone`, separate `motorcycle` & `bicycle`) |
| 2D→3D front-end | `use_mask_classes` (9 cls), `sparse_lidar_anchor` off, `lookahead` 1 frame | `use_mask_classes` (all 10 cls), `sparse_lidar_anchor` on (1–6 pt LiDAR anchor), `dense_large_length_classes` excludes `construction_vehicle`, 3-state `lookahead` 3 frames |
| `drop_fence_barriers` (CLIP, §19) | On | Off |
| `absorb_riders` (§18) | On (`margin_m=0.3`) | On (`margin_m=0.0`, strict footprint matching official nuScenes rider-in-cycle GT) |
| `resolve_overlaps` & track filter | Symmetric overlaps, default `track_min_mean_conf` | `asymmetric_overlap_resolution=True`, `track_min_mean_conf` `bicycle`/`bus` = `0.0` |
| `stitch_track_pieces` + `apply_occlusion_rule` (§20) | On (interpolates `≤ 6` occluded frames) | Off (no zero-point occluded boxes) |
| `fit_ground_sequence` | On with road slope (`tilt=True`) | On flat-only (`tilt=False`, strictly upright `pitch=0, roll=0`) |
| Post-ground refinement (§25–26, §28) | 3-class `size_floor_factors` | `barrier_radial_shift_m=0.0` (amodal FPN barriers), 9-class `size_floor_factors`, `calibrate_track_confidence` |

## 4. CVAT side

- **Calibration & Pose Resolution for Manual ZIPs** (`calibration_resolver.py`, `tools/pointcloud_cache.py`,
  `GET /api/tools/job-metadata/{job_id}`, `cvat-ui-integration/src/vf-tools/job-metadata.ts`):
  - `cvat_autolabel` mounts `cvat_data:/cvat_data:ro` to read calibration straight from CVAT's extracted ZIP folder
    (`/cvat_data/data/<data_id>/raw/`) — zero `.pcd` header edits and zero extra upload step.
  - Mi-CVAT Backend Tools (`Fit ground`, `Snap`, `Track`, `CheckID`, `Auto QC`) and Frontend Tools (`Global Map`,
    `Apply full 3D box`, `3D→2D Projection`, `Best-View Camera`) work on plain `.pcd` tasks using `task_calib` poses
    when available, `I_4` for single-frame tools, or cached LiDAR BEV-ICP ego-motion (`ego_motion.py`) for multi-frame tools.
- **Merger** (`app/cvat/merger.py`): validates against the task's labels, BEV IoU dedup, `replace_auto_only` keeps
  manual and semi-auto tracks, pre-upload backup + receipt per upload, one-click undo.
- **Auto QC** (`qc_rules.py`, `app/pipeline/qc_*`): read-only rules tagged with the guideline's reviewer criteria;
  run hints (`prelabel_hints.py`) are kept with the run and never uploaded.
- **VinFast-style tools** (`app/modules/lidar_3d/tools/`, UI in `cvat-ui-integration/src/vf-tools`): Fit ground,
  Snap, track tools, CheckID, global map. List and scores: [BAO_CAO_HE_THONG.md, section 5.2](BAO_CAO_HE_THONG.md#52-công-cụ-kiểu-vinfast-menu-auto-và-thanh-bên-của-canvas).
- **Review tools** (`review-tools.patch`, `app/pipeline/review_log.py`): best-view camera and review timing log
  (seconds per cuboid, N1-01B "Thời gian / cuboid").

## 5. Configuration

`app/modules/lidar_3d/nuscenes_tuned_config.json` overrides the defaults of `NuScenesPipelineConfig` for
`vf_guideline`, and its nested `nuscenes_native_overrides` block overlays the profile-specific upgrades when loaded
with `load_tuned_config(guideline_profile="nuscenes_native")` (TRACKING §26). Every field is used by the code
(audit 2026-12-10). Main switches and their state:

| Group | Fields (value) | Status |
| --- | --- | --- |
| 2D input | `conf_thresholds` (tuned for YOLO26x-seg), `use_mask_classes` (9 classes, cone by box) | on |
| Frustum / SLF | `enable_adaptive_frustum_grow`, `enable_occlusion_mask_dice`, `front_ray_weight` 0.35 | on |
| FGR | `enable_fgr_ray_proposal` | off (−1.34 % mAP) |
| Fitting | `enable_pose_branch`, `vru_heading_mode=full`, `enable_anti_flip`, `enable_monocular_fallback`, `enable_barrier_split`, `enable_rider_coupling`, `cross_heading_rule=face_sensor`, `lane_same_dir_margin_m` 4.0, `articulated_*`, `overhead_*`, `camera_size_classes` [bus] | on |
| Ground | `ground_mode=ransac` (default; `field` tried and not kept) | — |
| Tracking | `enable_temporal_tracking` (per-frame EMA) + `enable_sequence_tracking` (global tracker), `tracker_static_first`, `max_track_age` 3, `single_frame_min_conf` 0.34 | on; first target of the next 3D round |
| Post-process | `static_fill_classes` (10), `fit_ground`, `occlusion_rule` (≤ 6 frames), `barrier_size_mode=prior`, `barrier_fence_margin` 0.5, `rider_absorb_margin_m` 0.3, `shape_heading_classes` [car], `camera_heading_classes` (7) | on |
| Paper A / B / Hermite (§27) | `enable_joint_track_refiner=true` (`joint_refiner_classes=[truck,bus,trailer]`, `optimize_moving=true`, `optimize_static=false`, `optimize_size=false`, `use_free_space_verify=true`); `lshape_criterion=variance`, `free_space_ray_weight=0.0`, `enable_hermite_interp=false` (Auto-Label); `SnapConfig(yaw_criterion=min_occlusion, free_space_weight=0.35)` (single-frame Snap) & `SnapConfig(yaw_criterion=variance, free_space_weight=0.35)` (`snap_sequence`) | Paper A on for both profiles; B1+B2 on for Snap tools; B1/B2/Hermite off for Auto-Label |
| Package C (§28, [DEPLOYMENT.md](DEPLOYMENT.md) mục 7) | `enable_frustum_pointnet=true`, `frustum_pointnet_mode=replace`, 7 single-camera classes (`car`, `construction_vehicle`, `pedestrian`, `motorcycle`, `bicycle`, `traffic_cone`, `barrier`), `min_pts=2`, `min_iou=0.18`, `iou_blend=0.35`, `use_mask=false`, `ego_heading=[construction_vehicle]`, per-class `frustum_pointnet_box_expand` (`weights/clean_1212/frustum_pointnet_lite.onnx`); `camera_heading_backend=letterbox_2d` (`weights/clean_1212/heading_2d_letterbox.onnx` ConvNeXt-Tiny), `heading_standing_quantile=0.5` | **On for both profiles** (`truck`/`bus`/`trailer` stay on 360° LiDAR-first + Paper A) |
| Dormant | `sweep_min_key_pts` (only with merged sweeps, which CVAT PCDs cannot carry) | inactive |

Dashboard parameters of `det_lidar_3d`: `guideline_profile` (`vf_guideline` | `nuscenes_native`), `output_mode`,
`track_anchor_refine`, `static_fill`, `fit_ground`, `estimate_ego_motion`, `confidence`, `min_vehicle_points`,
`enable_pose_branch`, `vru_heading_mode`, `enable_anti_flip`, `run_on`, `calibration_mode`, `include_heading_pointer`.

## 6. Project layout

```text
cvat-lidar-3d-autolabel/
├── Dockerfile.backend, requirements.txt, run.sh (host mode), .env.example
├── app/
│   ├── main.py, server.py, tools_api.py      # FastAPI entry points
│   ├── backends/local_models.py              # weight catalog, device selection
│   ├── config/                               # settings, model_catalog.json
│   ├── core/                                 # enums, IR (CanonicalShape / Track), exceptions
│   ├── cvat/                                 # CVAT client, media download, merger
│   ├── pipeline/                             # job runner, run store, batch queue, QC, review log
│   ├── ui/                                   # dashboard (static)
│   └── modules/lidar_3d/                     # adapter, 2D, 3D, tracker, post-process, eval, tools/
├── pose_frustum/                             # vendored geometry: ground, frustum clusters, fitters, LQS
├── cvat-ui-integration/                      # build-and-deploy.sh, compose files, UI patches, src/
├── scripts/                                  # data prep, 2D training / caching, GPU bridge, eval, QC tuning
├── tests/                                    # unittest suite
├── docs/                                     # this folder; docs/archive/ holds hand-off notes
├── weights/                                  # gitignored (.pt, .onnx)
├── datasets/                                 # gitignored: nuScenes mini, CVAT task zips, 2D caches, eval reports
└── workspaces/                               # gitignored: one folder per auto label run
```
