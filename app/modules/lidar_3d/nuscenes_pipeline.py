"""nuScenes-native 360-degree 6-camera + LIDAR_TOP 3D cuboid pipeline.

Reuses core Pose-Frustum-3D primitives (RANSAC ground removal, Frustum DBSCAN
clustering, L-shape yaw estimation, PoseGuided3DBoxFitter, LQS scorer) without
KITTI-specific axis, right-hand-traffic, or 1242x375 projection assumptions.

Strictly inference-only: never imports or reads nuScenes Ground Truth.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from app.modules.lidar_3d.frustum_geometry import (
    DetMaskOcclusion,
    FrameRayIndex,
    adaptive_region_grow,
    build_camera_occlusion_maps,
    build_frame_ray_index,
    compute_occluded_mask_dice,
    free_space_ray_penalty,
    front_surface_ray_score,
    frustum_side_lines_bev,
    propose_fgr_frustum_box_rot,
    slice_wedge_rays,
)
from app.modules.lidar_3d.nuscenes_detector2d import Det2D, _bbox_iou_xyxy
from app.modules.lidar_3d.nuscenes_profile import (
    NUSC_DET_CLASSES,
    NuScenesCameraCalib,
    NuScenesFrameCalib,
    wrap_angle,
)
from app.modules.lidar_3d.vru_heading import simplified_vru_heading
from app.modules.lidar_3d.nuscenes_tracker import (
    FrameCandidate3D,
    NuScenesGlobalTracker,
    apply_strict_non_overlap_nms,
)
from app.modules.lidar_3d.pose_frustum_runner import (
    CuboidPrediction3D,
    box7_to_cvat_cuboid16,
    box7_to_heading_cuboid16,
    ensure_pose_frustum_on_path,
)

logger = logging.getLogger(__name__)

TUNED_CONFIG_PATH = Path(__file__).resolve().with_name("nuscenes_tuned_config.json")

VEHICLE_CLASSES = ("car", "truck", "bus", "trailer", "construction_vehicle")
TWO_WHEELER_CLASSES = ("bicycle", "motorcycle")
VRU_CLASSES = ("pedestrian", "bicycle", "motorcycle", "traffic_cone")
CLASS_MAX_RANGE_M: Dict[str, float] = {
    "car": 50.0,
    "truck": 50.0,
    "bus": 50.0,
    "trailer": 50.0,
    "construction_vehicle": 50.0,
    "pedestrian": 40.0,
    "motorcycle": 40.0,
    "bicycle": 40.0,
    "traffic_cone": 40.0,
    "barrier": 30.0,
}

DEFAULT_CLASS_PRIORS: Dict[str, List[float]] = {
    "car": [4.62, 1.98, 1.64],
    "truck": [6.42, 2.34, 2.56],
    "bus": [10.91, 2.91, 3.37],
    "trailer": [14.01, 2.33, 3.89],
    "construction_vehicle": [4.55, 2.52, 2.35],
    "pedestrian": [0.76, 0.68, 1.75],
    "motorcycle": [2.07, 0.71, 1.63],
    "bicycle": [1.81, 0.65, 1.22],
    "traffic_cone": [0.46, 0.47, 0.73],
    "barrier": [0.62, 2.07, 1.05],
}

DEFAULT_SIZE_BOUNDS: Dict[str, Tuple[float, float]] = {
    "car": (0.82, 1.18),
    "truck": (0.72, 1.55),
    "bus": (0.68, 1.32),
    "trailer": (0.50, 1.15),
    "construction_vehicle": (0.78, 1.65),
    "pedestrian": (0.72, 1.28),
    "motorcycle": (0.65, 1.20),
    "bicycle": (0.80, 1.25),
    "traffic_cone": (0.70, 1.40),
    "barrier": (0.60, 1.60),
}

DEFAULT_CONF_THRESHOLDS: Dict[str, float] = {
    "car": 0.25,
    "truck": 0.22,
    "bus": 0.22,
    "trailer": 0.22,
    "construction_vehicle": 0.22,
    "pedestrian": 0.26,
    "motorcycle": 0.22,
    "bicycle": 0.22,
    "traffic_cone": 0.16,
    "barrier": 0.16,
}


@dataclass
class NuScenesPipelineConfig:
    """Tunable parameters for ``NuScenesFrustumPipeline``."""

    class_priors: Dict[str, List[float]] = field(
        default_factory=lambda: {k: list(v) for k, v in DEFAULT_CLASS_PRIORS.items()}
    )
    size_bounds: Dict[str, Tuple[float, float]] = field(
        default_factory=lambda: {k: tuple(v) for k, v in DEFAULT_SIZE_BOUNDS.items()}
    )
    conf_thresholds: Dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_CONF_THRESHOLDS)
    )
    use_mask_classes: List[str] = field(
        default_factory=lambda: ["car", "truck", "bus", "pedestrian", "motorcycle", "bicycle"]
    )
    enable_pose_branch: bool = True
    enable_anti_flip: bool = True
    # "full": 17-joint pose box fitter; "simplified": pose decides only the heading
    # (lift shoulders/hips when near, 2D cues + camera ray when far), see vru_heading.py.
    vru_heading_mode: str = "full"
    enable_temporal_tracking: bool = True
    enable_monocular_fallback: bool = True
    enable_barrier_split: bool = True
    enable_rider_coupling: bool = True
    ego_exclusion_radius_m: float = 1.5
    ground_mode: str = "ransac"
    ground_field_cell_size_m: float = 1.0
    ground_cell_size_m: float = 4.0
    ground_dist_thresh_m: float = 0.18
    dbscan_eps_vehicle: float = 0.65
    dbscan_eps_vru: float = 0.45
    dbscan_eps_small: float = 0.35
    min_cluster_pts_large: int = 4
    min_cluster_pts_small: int = 2
    reproj_iou_gate_vehicle: float = 0.16
    reproj_iou_gate_other: float = 0.10
    reproj_refine_weight: float = 1.0
    inlier_refine_weight: float = 0.25
    monocular_min_conf: float = 0.48
    nms_bev_iou_same: float = 0.08
    nms_bev_ios_same: float = 0.22
    nms_bev_iou_cross: float = 0.08
    nms_bev_ios_cross: float = 0.25
    enable_sequence_tracking: bool = True
    # Vehicles and two-wheelers: match parked objects around a fixed world anchor first,
    # then moving ones with a constant-velocity fit (see NuScenesGlobalTracker).
    tracker_static_first: bool = True
    max_track_age: int = 3
    static_disp_thresh_m: float = 0.80
    static_speed_thresh_mps: float = 0.45
    gap_fill_max_frames: int = 2
    single_frame_min_conf: float = 0.34
    max_vehicle_yaw_rate_deg: float = 25.0
    # Walking pedestrians face where they walk: on a moving track, once the smoothed speed reaches this (m/s), the
    # heading is turned to within ped_velocity_yaw_max_dev_deg of the velocity. 0 leaves pedestrian headings alone.
    ped_velocity_yaw_min_speed: float = 0.0
    ped_velocity_yaw_max_dev_deg: float = 30.0
    # Lane rule for vehicles lying along the ego's axis: a car this far (m) or less to the oncoming side of the
    # LiDAR still counts as going our way (left of it in right-hand traffic, right of it in left-hand traffic).
    # None keeps the old split: 1.5 m in right-hand traffic, 0 m in left-hand traffic.
    lane_same_dir_margin_m: Optional[float] = None
    # Vehicles across the ego's axis: "bumper" turns the heading by the LiDAR span on each side of the centre;
    # "face_sensor" points the front at the LiDAR. On mini_train / mini_val the bumper rule left 43 % / 42 % of
    # these cars the right way round, facing the sensor 60 % / 71 % (parked cars mostly face the road).
    cross_heading_rule: str = "bumper"
    # Articulated trucks: a truck cluster this long (m) or longer that also matched a 2D trailer detection is a
    # tractor pulling a trailer, so it becomes a truck box (the truck prior's length, at the front) and a trailer box
    # hitched behind it (the trailer prior's length, its nose articulated_hitch_m over the tractor). 0 turns this off.
    articulated_min_len_m: float = 0.0
    articulated_hitch_m: float = 1.9
    # No split when LiDAR rays pass through where the trailer would be: count the scan points beyond the trailer box
    # whose ray crosses its part behind the cluster at body height (1 m above the bottom up to the cluster's top);
    # above this many, the space is seen empty and the cluster stays one truck. A tractor's trailer in scene-0553 lets
    # through at most 29; parked 10 m rigid trucks seen from the side let through 31-6581. 0 turns the check off.
    articulated_max_free_rays: int = 0
    # Trailer boxes fitted from fewer LiDAR points than this are dropped: a few points stretched to the 14 m prior.
    trailer_min_pts: int = 0
    # Walls are not vehicles: a camera-frustum vehicle box (not a LiDAR-first cluster) with at most
    # overhead_max_pts points is dropped when at least overhead_ratio of its cluster points (and at least 3) have a
    # point straight over them, overhead_gap_m or more above the box roof. A car seen in a shop window lands on the
    # facade behind the glass, which carries on upwards; a real car has sky, or at most a tree canopy, over it.
    # 0 turns this off.
    overhead_ratio: float = 0.0
    overhead_gap_m: float = 0.6
    overhead_max_pts: int = 30
    # Non-vehicle classes the same wall test applies to (camera-first boxes too): a "barrier" or "cone" with points
    # straight over it is the foot of a sign, a utility box or a wall. Empty: vehicles only.
    overhead_extra_classes: List[str] = field(default_factory=list)
    # Classes whose length the camera may shorten: when the LiDAR extent is shorter than the size-prior floor (90 % of
    # the prior), the fitter also tries the measured length (no shorter than the class's lower size bound) and keeps
    # it if the box then reprojects onto the untruncated 2D boxes at least camera_size_margin better. A 7.4 m shuttle
    # bus was drawn 9.8 m long (0.9 x the 10.9 m bus prior). The tracker then locks the track to the shortened length
    # when the camera shortened most of the frames it could check. Empty turns this off.
    camera_size_classes: List[str] = field(default_factory=list)
    camera_size_margin: float = 0.0
    track_match_dist_m: float = 3.0
    track_ema_alpha: float = 0.55
    barrier_split_len_m: float = 2.65
    barrier_seg_len_m: float = 1.55
    enable_global_vehicle_components: bool = True
    global_comp_eps_m: float = 0.55
    global_comp_min_pts: int = 15
    global_comp_max_len_m: float = 16.0
    global_comp_max_wid_m: float = 6.5
    trunc_border_px: float = 20.0
    include_heading_pointer: bool = False
    enable_lidar_first_vehicles: bool = True
    lidar_first_min_pts: int = 15
    lidar_first_voxel_res_m: float = 0.20
    lidar_first_dense_pts: int = 40
    min_vehicle_pts: int = 0
    # When the frame's points carry their age (a 5th column, seconds before the keyframe; see
    # NuScenesMini(n_sweeps=...)): a cluster needs this many points of the keyframe's own scan, its point count
    # (LQS, tracker) is that keyframe count, and pedestrians / two-wheelers / barriers use the keyframe scan only.
    # Merged sweeps then only add shape to objects the keyframe scan already sees, and the trail a moving object
    # leaves in the older sweeps cannot become a box.
    sweep_min_key_pts: int = 2
    # Classes whose standing tracks are copied into the frames that missed them, where the frame still has LiDAR
    # points in the box (static_fill.py; the adapter and the eval run it after postprocess_sequence). Empty turns
    # it off.
    static_fill_classes: List[str] = field(default_factory=list)
    # Last step of a sequence: every box's bottom on the road, the Fit ground on the track tool run over every
    # track (track_ground.py). On a sloped road the box takes the road's pitch and roll; yaw and size never change.
    fit_ground: bool = True
    # Guideline 4.2 on track ids (track_occlusion.py, run before the fit ground): join tracks that are one object
    # cut in two, fill a gap of at most max_occluded_frames inside a track with interpolated occluded boxes, and
    # end the track (new id after it) at a longer gap. Off leaves the tracker's tracks, gaps and all.
    occlusion_rule: bool = True
    max_occluded_frames: int = 6
    # Classes whose pieces the stitcher may also join when one piece had the wrong axis (OcclusionConfig.rescue_*).
    stitch_rescue_classes: List[str] = field(default_factory=list)
    # Barrier box size: "fit" (half measured, half prior thickness; length from the points, at least 70 % of the
    # prior), "prior" (prior thickness, length max(prior, measured)) or "prior_shift" (same, centre pushed away from
    # the sensor by the thickness the scan cannot see). The scan sees one face, so "fit" made barriers 0.35 m thick.
    barrier_size_mode: str = "fit"
    # clean_barrier_tracks (sequence_postprocess.py), run after the static fill: drop a barrier box within
    # barrier_dup_dist_m of a stronger one whose axis is more than barrier_dup_heading_deg off it (0 = off), and scale
    # the confidence of barriers of tracks shorter than barrier_full_conf_frames by sqrt(n / frames) (<= 1 = off).
    barrier_dup_dist_m: float = 1.5
    barrier_dup_heading_deg: float = 0.0
    barrier_full_conf_frames: int = 0
    # Classes whose standing tracks are turned so that the lower end (a car's hood) is the front, from the points of
    # all frames in the box (static_fill.orient_standing_tracks; run after the static fill). Empty turns it off.
    shape_heading_classes: List[str] = field(default_factory=list)
    shape_heading_min_diff_m: float = 0.05
    # Classes whose standing tracks take their front from the camera (heading_camera.py / heading_2d_model.py).
    camera_heading_classes: List[str] = field(default_factory=list)
    camera_heading_backend: str = "auto"  # "auto" | "letterbox_2d" | "orient_anything"
    camera_heading_weights: str = ""
    camera_heading_margin: float = 0.1
    # Weight each camera vote by its confidence (ShapeHeadingConfig.camera_weighted).
    camera_heading_weighted: bool = False
    # A track counts as standing for the heading vote when its world centres stay within this of their median
    # (the static fill keeps its own 0.3 m).
    heading_standing_spread_m: float = 0.3
    heading_standing_quantile: float = 1.0  # share of the boxes that must stay within the spread
    # size_floor.floor_box_sizes, last step of the sequence: per class (l, w, h) factors of the prior below which
    # a final box is grown (0 = leave that dimension). Empty turns it off.
    size_floor_factors: Dict[str, List[float]] = field(default_factory=dict)
    # Classes whose height grows about the centre when the bottoms were not fitted to the road.
    size_floor_centre_classes: List[str] = field(default_factory=list)
    # Classes whose final boxes take the prior size itself, in the same step (made to a standard size).
    prior_size_classes: List[str] = field(default_factory=list)
    # sequence_postprocess.absorb_riders, after the static fill: a pedestrian whose centre is in a bicycle /
    # motorcycle footprint grown by this margin is the rider and goes into the cycle's box (<= -1 = off).
    rider_absorb_margin_m: float = -1.0
    # barrier_kind.drop_fence_barriers, before the static fill: drop barrier tracks whose camera crops CLIP scores as
    # fence / railing more than this margin (mean logit) over "concrete / plastic block"; only blocks stay.
    # <= 0 = off. Needs the offline CLIP weights (weights/clip/ViT-B-32.pt).
    barrier_fence_margin: float = 0.0
    # Opt-in FGR (ICRA 2021) + SLF (ECCV 2024) training-free frustum geometry modules:
    enable_adaptive_frustum_grow: bool = False
    adaptive_grow_classes: List[str] = field(default_factory=lambda: list(NUSC_DET_CLASSES))
    enable_fgr_ray_proposal: bool = False
    enable_occlusion_mask_dice: bool = False
    occlusion_dice_classes: List[str] = field(default_factory=lambda: list(NUSC_DET_CLASSES))
    occlusion_mask_dice_blend: float = 0.5
    front_ray_weight: float = 0.0
    # Heavy vehicle classes allowed to override size_bounds up to 14.5 m when dense LiDAR points span further.
    # Excluding construction_vehicle prevents excavators adjacent to barrier rows from blowing up to 13+ m.
    dense_large_length_classes: List[str] = field(
        default_factory=lambda: ["truck", "bus", "trailer", "construction_vehicle"]
    )
    # Sparse 1-6 pt LiDAR-anchored prior recovery for high-confidence 2D detections below DBSCAN min_cluster_pts.
    enable_sparse_lidar_anchor: bool = False
    sparse_anchor_min_conf: float = 0.25
    sparse_anchor_max_pts: int = 6
    sparse_anchor_exclude_classes: List[str] = field(default_factory=lambda: ["trailer", "barrier"])
    sparse_anchor_veh_gate: float = 0.14
    sparse_anchor_small_gate: float = 0.08
    sparse_anchor_score_scale: float = 0.85
    # Multi-frame lookahead for confirming the first moving step in static-first association (1 = next frame only).
    tracker_move_lookahead_frames: int = 1
    # Sequence post-processing options (used cleanly by nuscenes_native_overrides without altering vf_guideline).
    asymmetric_overlap_resolution: bool = False
    track_min_mean_conf: Dict[str, float] = field(default_factory=dict)
    # Tracks scoring below this are not written to CVAT (sequence_postprocess.drop_low_score_tracks). mAP is computed
    # without it: the 2D thresholds above are tuned for mAP, this one for the annotator's work.
    label_min_track_score: Dict[str, float] = field(default_factory=dict)
    fit_ground_tilt: bool = True
    barrier_radial_shift_m: float = 0.0
    enable_track_conf_calibration: bool = False
    track_conf_mean_blend: float = 0.8
    track_conf_len_full: int = 6
    track_conf_len_power: float = 0.50
    track_conf_interp_scale: float = 0.80
    track_conf_zero_pts_scale: float = 0.70
    # Paper B1 (Ding et al., arXiv:2302.01034): "variance" (legacy) or "min_occlusion" (convex hull)
    lshape_criterion: str = "variance"
    # Paper B2 (WYSIWYG, CVPR 2020): 3D opaque-core free-space ray-casting penalty (0.0 = off)
    free_space_ray_weight: float = 0.0
    free_space_ray_classes: List[str] = field(
        default_factory=lambda: [
            "car",
            "truck",
            "bus",
            "trailer",
            "construction_vehicle",
            "motorcycle",
            "bicycle",
        ]
    )
    # Step 3: C1 cubic Hermite curved interpolation for moving tracks across gaps/occlusions.
    enable_hermite_interp: bool = False
    # Paper A (Li et al., arXiv:2609.34103): Joint analytical L-BFGS-B sequential track registration.
    enable_joint_track_refiner: bool = False
    joint_refiner_optimize_static: bool = False
    joint_refiner_optimize_moving: bool = True
    joint_refiner_optimize_size: bool = False
    joint_refiner_classes: List[str] = field(
        default_factory=lambda: ["truck", "bus", "trailer"]
    )
    joint_refiner_crop_margin_xy_m: float = 0.35
    joint_refiner_w_init_pos: float = 0.05
    joint_refiner_w_init_yaw: float = 0.10
    joint_refiner_max_center_shift_m: float = 0.55
    joint_refiner_min_pts_per_obs_frame: int = 6
    joint_refiner_min_total_pts: int = 20
    joint_refiner_use_free_space_verify: bool = True
    # Package C: Lightweight Frustum-PointNet 3D head (CPU ONNX / PyTorch, N1-01B 2D->frustum->3D).
    enable_frustum_pointnet: bool = False
    frustum_pointnet_weights: str = ""
    frustum_pointnet_mode: str = "replace"  # "replace" (fallback to geo when abstaining) | "hybrid"
    frustum_pointnet_classes: List[str] = field(default_factory=lambda: list(NUSC_DET_CLASSES))
    frustum_pointnet_min_pts: int = 3
    frustum_pointnet_min_iou: float = 0.20
    frustum_pointnet_iou_blend: float = 0.45
    # Optional per-class [fw, fh] expanding tight 2D pixel bboxes to expected 3D cuboid 2D envelopes.
    frustum_pointnet_box_expand: Dict[str, List[float]] = field(default_factory=dict)
    frustum_pointnet_use_mask: bool = False
    frustum_pointnet_ego_heading_classes: List[str] = field(default_factory=list)
    frustum_pointnet_max_pts: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        raw = asdict(self)
        raw["size_bounds"] = {k: [float(v[0]), float(v[1])] for k, v in self.size_bounds.items()}
        return raw

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "NuScenesPipelineConfig":
        cfg = cls()
        if isinstance(data.get("class_priors"), dict):
            for k, v in data["class_priors"].items():
                if k in NUSC_DET_CLASSES and isinstance(v, (list, tuple)) and len(v) >= 3:
                    cfg.class_priors[k] = [float(v[0]), float(v[1]), float(v[2])]
        if isinstance(data.get("size_bounds"), dict):
            for k, v in data["size_bounds"].items():
                if k in NUSC_DET_CLASSES and isinstance(v, (list, tuple)) and len(v) >= 2:
                    cfg.size_bounds[k] = (float(v[0]), float(v[1]))
        if isinstance(data.get("conf_thresholds"), dict):
            for k, v in data["conf_thresholds"].items():
                if k in NUSC_DET_CLASSES:
                    cfg.conf_thresholds[k] = float(v)
        if isinstance(data.get("use_mask_classes"), list):
            cfg.use_mask_classes = [str(c) for c in data["use_mask_classes"]]

        scalar_fields = (
            "enable_pose_branch",
            "enable_anti_flip",
            "enable_temporal_tracking",
            "enable_monocular_fallback",
            "enable_barrier_split",
            "enable_rider_coupling",
            "ego_exclusion_radius_m",
            "ground_field_cell_size_m",
            "ground_cell_size_m",
            "ground_dist_thresh_m",
            "dbscan_eps_vehicle",
            "dbscan_eps_vru",
            "dbscan_eps_small",
            "min_cluster_pts_large",
            "min_cluster_pts_small",
            "reproj_iou_gate_vehicle",
            "reproj_iou_gate_other",
            "reproj_refine_weight",
            "inlier_refine_weight",
            "monocular_min_conf",
            "nms_bev_iou_same",
            "nms_bev_ios_same",
            "nms_bev_iou_cross",
            "nms_bev_ios_cross",
            "enable_sequence_tracking",
            "tracker_static_first",
            "max_track_age",
            "static_disp_thresh_m",
            "static_speed_thresh_mps",
            "gap_fill_max_frames",
            "single_frame_min_conf",
            "max_vehicle_yaw_rate_deg",
            "ped_velocity_yaw_min_speed",
            "ped_velocity_yaw_max_dev_deg",
            "lane_same_dir_margin_m",
            "articulated_min_len_m",
            "articulated_hitch_m",
            "articulated_max_free_rays",
            "trailer_min_pts",
            "overhead_ratio",
            "overhead_gap_m",
            "overhead_max_pts",
            "camera_size_margin",
            "track_match_dist_m",
            "track_ema_alpha",
            "barrier_split_len_m",
            "barrier_seg_len_m",
            "enable_global_vehicle_components",
            "global_comp_eps_m",
            "global_comp_min_pts",
            "global_comp_max_len_m",
            "global_comp_max_wid_m",
            "trunc_border_px",
            "include_heading_pointer",
            "enable_lidar_first_vehicles",
            "lidar_first_min_pts",
            "lidar_first_voxel_res_m",
            "lidar_first_dense_pts",
            "min_vehicle_pts",
            "sweep_min_key_pts",
            "barrier_dup_dist_m",
            "barrier_dup_heading_deg",
            "barrier_full_conf_frames",
            "shape_heading_min_diff_m",
            "camera_heading_backend",
            "camera_heading_weights",
            "camera_heading_margin",
            "camera_heading_weighted",
            "heading_standing_spread_m",
            "heading_standing_quantile",
            "rider_absorb_margin_m",
            "barrier_fence_margin",
            "enable_adaptive_frustum_grow",
            "enable_fgr_ray_proposal",
            "enable_occlusion_mask_dice",
            "occlusion_mask_dice_blend",
            "front_ray_weight",
            "enable_sparse_lidar_anchor",
            "sparse_anchor_min_conf",
            "sparse_anchor_max_pts",
            "sparse_anchor_veh_gate",
            "sparse_anchor_small_gate",
            "sparse_anchor_score_scale",
            "tracker_move_lookahead_frames",
            "asymmetric_overlap_resolution",
            "fit_ground_tilt",
            "barrier_radial_shift_m",
            "enable_track_conf_calibration",
            "track_conf_mean_blend",
            "track_conf_len_full",
            "track_conf_len_power",
            "track_conf_interp_scale",
            "track_conf_zero_pts_scale",
            "lshape_criterion",
            "free_space_ray_weight",
            "enable_hermite_interp",
            "enable_joint_track_refiner",
            "joint_refiner_optimize_static",
            "joint_refiner_optimize_moving",
            "joint_refiner_optimize_size",
            "joint_refiner_crop_margin_xy_m",
            "joint_refiner_w_init_pos",
            "joint_refiner_w_init_yaw",
            "joint_refiner_max_center_shift_m",
            "joint_refiner_min_pts_per_obs_frame",
            "joint_refiner_min_total_pts",
            "joint_refiner_use_free_space_verify",
            "enable_frustum_pointnet",
            "frustum_pointnet_weights",
            "frustum_pointnet_mode",
            "frustum_pointnet_min_pts",
            "frustum_pointnet_min_iou",
            "frustum_pointnet_iou_blend",
            "frustum_pointnet_use_mask",
        )
        if isinstance(data.get("free_space_ray_classes"), list):
            cfg.free_space_ray_classes = [str(c) for c in data["free_space_ray_classes"]]
        if isinstance(data.get("joint_refiner_classes"), list):
            cfg.joint_refiner_classes = [str(c) for c in data["joint_refiner_classes"]]
        if isinstance(data.get("frustum_pointnet_classes"), list):
            cfg.frustum_pointnet_classes = [str(c) for c in data["frustum_pointnet_classes"]]
        if isinstance(data.get("frustum_pointnet_ego_heading_classes"), list):
            cfg.frustum_pointnet_ego_heading_classes = [str(c) for c in data["frustum_pointnet_ego_heading_classes"]]
        if isinstance(data.get("frustum_pointnet_box_expand"), dict):
            cfg.frustum_pointnet_box_expand = {
                str(k): [float(v[0]), float(v[1])]
                for k, v in data["frustum_pointnet_box_expand"].items()
                if isinstance(v, (list, tuple)) and len(v) >= 2
            }
        if isinstance(data.get("frustum_pointnet_max_pts"), dict):
            cfg.frustum_pointnet_max_pts = {str(k): int(v) for k, v in data["frustum_pointnet_max_pts"].items()}
        if isinstance(data.get("dense_large_length_classes"), list):
            cfg.dense_large_length_classes = [str(c) for c in data["dense_large_length_classes"]]
        if isinstance(data.get("sparse_anchor_exclude_classes"), list):
            cfg.sparse_anchor_exclude_classes = [str(c) for c in data["sparse_anchor_exclude_classes"]]
        if isinstance(data.get("track_min_mean_conf"), dict):
            cfg.track_min_mean_conf = {str(k): float(v) for k, v in data["track_min_mean_conf"].items()}
        if isinstance(data.get("label_min_track_score"), dict):
            cfg.label_min_track_score = {str(k): float(v) for k, v in data["label_min_track_score"].items()}
        if isinstance(data.get("camera_size_classes"), list):
            cfg.camera_size_classes = [str(c) for c in data["camera_size_classes"]]
        if isinstance(data.get("overhead_extra_classes"), list):
            cfg.overhead_extra_classes = [str(c) for c in data["overhead_extra_classes"]]
        if isinstance(data.get("fit_ground"), bool):
            cfg.fit_ground = data["fit_ground"]
        if isinstance(data.get("occlusion_rule"), bool):
            cfg.occlusion_rule = data["occlusion_rule"]
        if isinstance(data.get("stitch_rescue_classes"), list):
            cfg.stitch_rescue_classes = [str(c) for c in data["stitch_rescue_classes"]]
        if isinstance(data.get("max_occluded_frames"), int) and not isinstance(data["max_occluded_frames"], bool):
            cfg.max_occluded_frames = max(0, int(data["max_occluded_frames"]))
        if isinstance(data.get("static_fill_classes"), list):
            cfg.static_fill_classes = [str(c) for c in data["static_fill_classes"]]
        if isinstance(data.get("shape_heading_classes"), list):
            cfg.shape_heading_classes = [str(c) for c in data["shape_heading_classes"]]
        if isinstance(data.get("size_floor_factors"), dict):
            cfg.size_floor_factors = {
                str(k): [float(x) for x in v[:3]]
                for k, v in data["size_floor_factors"].items()
                if isinstance(v, (list, tuple)) and len(v) >= 3
            }
        if isinstance(data.get("size_floor_centre_classes"), list):
            cfg.size_floor_centre_classes = [str(c) for c in data["size_floor_centre_classes"]]
        if isinstance(data.get("prior_size_classes"), list):
            cfg.prior_size_classes = [str(c) for c in data["prior_size_classes"]]
        if isinstance(data.get("camera_heading_classes"), list):
            cfg.camera_heading_classes = [str(c) for c in data["camera_heading_classes"]]
        if isinstance(data.get("adaptive_grow_classes"), list):
            cfg.adaptive_grow_classes = [str(c) for c in data["adaptive_grow_classes"]]
        if isinstance(data.get("occlusion_dice_classes"), list):
            cfg.occlusion_dice_classes = [str(c) for c in data["occlusion_dice_classes"]]
        if data.get("cross_heading_rule") in ("bumper", "face_sensor"):
            cfg.cross_heading_rule = str(data["cross_heading_rule"])
        if data.get("ground_mode") in ("ransac", "field"):
            cfg.ground_mode = str(data["ground_mode"])
        if data.get("barrier_size_mode") in ("fit", "prior", "prior_shift"):
            cfg.barrier_size_mode = str(data["barrier_size_mode"])
        if data.get("vru_heading_mode") in ("full", "simplified"):
            cfg.vru_heading_mode = str(data["vru_heading_mode"])
        for fld in scalar_fields:
            if fld in data:
                cur = getattr(cfg, fld)
                if isinstance(cur, bool):
                    setattr(cfg, fld, bool(data[fld]))
                elif isinstance(cur, int):
                    setattr(cfg, fld, int(data[fld]))
                elif isinstance(cur, float) or (cur is None and isinstance(data[fld], (int, float))):
                    setattr(cfg, fld, float(data[fld]))
                elif isinstance(cur, str):
                    setattr(cfg, fld, str(data[fld]))
        return cfg


def load_tuned_config(
    path: Optional[Path] = None,
    *,
    guideline_profile: Optional[str] = None,
) -> NuScenesPipelineConfig:
    """Load tuned config from disk if present, otherwise return dataclass defaults.

    When ``guideline_profile == "nuscenes_native"`` and the JSON carries a
    ``nuscenes_native_overrides`` dict, those overrides are merged onto the base config
    (deep-merging dict fields such as ``conf_thresholds`` and ``track_min_mean_conf``,
    replacing ``size_floor_factors`` and list/scalar fields). ``vf_guideline`` and
    unspecified profiles receive the exact base config untouched.
    """
    cfg_path = path or TUNED_CONFIG_PATH
    if cfg_path.is_file():
        try:
            payload = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                merged = dict(payload)
                profile = (guideline_profile or "").strip().lower()
                overrides = payload.get("nuscenes_native_overrides")
                if profile == "nuscenes_native" and isinstance(overrides, dict):
                    for k, v in overrides.items():
                        if k in ("conf_thresholds", "class_priors", "size_bounds", "track_min_mean_conf", "label_min_track_score") and isinstance(v, dict) and isinstance(merged.get(k), dict):
                            sub = dict(merged[k])
                            sub.update(v)
                            merged[k] = sub
                        else:
                            merged[k] = v
                return NuScenesPipelineConfig.from_dict(merged)
        except Exception as exc:
            logger.warning("Failed reading tuned nuScenes config %s: %s", cfg_path, exc)
    return NuScenesPipelineConfig()


def _box_corners_3d(box7: Sequence[float]) -> np.ndarray:
    cx, cy, cz, l, w, h, yaw = [float(v) for v in box7[:7]]
    hl, hw, hh = 0.5 * l, 0.5 * w, 0.5 * h
    local = np.array(
        [
            [hl, hw, -hh],
            [hl, -hw, -hh],
            [-hl, -hw, -hh],
            [-hl, hw, -hh],
            [hl, hw, hh],
            [hl, -hw, hh],
            [-hl, -hw, hh],
            [-hl, hw, hh],
        ],
        dtype=np.float64,
    )
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return (local @ R.T) + np.array([cx, cy, cz], dtype=np.float64)


def project_lidar_points_to_cam(
    pts_xyz: np.ndarray,
    cam: NuScenesCameraCalib,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project `(N, 3)` LIDAR_TOP points to `(pts_2d (N,2), depth_z (N,), in_fov (N,))`."""
    n = len(pts_xyz)
    if n == 0:
        return np.empty((0, 2), dtype=np.float64), np.empty((0,), dtype=np.float64), np.zeros((0,), dtype=bool)
    homog = np.hstack([pts_xyz[:, :3].astype(np.float64), np.ones((n, 1), dtype=np.float64)])
    pts_cam = (cam.T_lidar_to_cam @ homog.T)[:3, :]
    z = pts_cam[2, :]
    pos = z > 0.25
    pts_2d = np.full((n, 2), -1e6, dtype=np.float64)
    if np.any(pos):
        uv_h = cam.K @ pts_cam[:, pos]
        u = uv_h[0, :] / z[pos]
        v = uv_h[1, :] / z[pos]
        pts_2d[pos, 0] = u
        pts_2d[pos, 1] = v
    in_fov = (
        pos
        & (pts_2d[:, 0] >= 0.0)
        & (pts_2d[:, 0] < float(cam.width))
        & (pts_2d[:, 1] >= 0.0)
        & (pts_2d[:, 1] < float(cam.height))
    )
    return pts_2d, z, in_fov


def compute_box_reprojection_iou(
    box7: Sequence[float],
    cam: NuScenesCameraCalib,
    box2d: Sequence[float],
) -> float:
    """Image-size-aware 2D reprojection IoU for a 3D box in LIDAR_TOP frame."""
    corners = _box_corners_3d(box7)
    homog = np.hstack([corners, np.ones((8, 1), dtype=np.float64)])
    pts_cam = (cam.T_lidar_to_cam @ homog.T)[:3, :]
    z = pts_cam[2, :]
    valid = z > 0.25
    if int(np.sum(valid)) < 3:
        return 0.0
    uv_h = cam.K @ pts_cam[:, valid]
    u = uv_h[0, :] / z[valid]
    v = uv_h[1, :] / z[valid]

    px1 = float(np.clip(np.min(u), 0.0, float(cam.width)))
    py1 = float(np.clip(np.min(v), 0.0, float(cam.height)))
    px2 = float(np.clip(np.max(u), 0.0, float(cam.width)))
    py2 = float(np.clip(np.max(v), 0.0, float(cam.height)))
    if px2 <= px1 or py2 <= py1:
        return 0.0

    gx1 = float(np.clip(box2d[0], 0.0, float(cam.width)))
    gy1 = float(np.clip(box2d[1], 0.0, float(cam.height)))
    gx2 = float(np.clip(box2d[2], 0.0, float(cam.width)))
    gy2 = float(np.clip(box2d[3], 0.0, float(cam.height)))
    return _bbox_iou_xyxy((px1, py1, px2, py2), (gx1, gy1, gx2, gy2))


def _bev_rotated_iou(b1: Sequence[float], b2: Sequence[float]) -> float:
    dx = float(b1[0]) - float(b2[0])
    dy = float(b1[1]) - float(b2[1])
    max_r = 0.5 * (math.hypot(float(b1[3]), float(b1[4])) + math.hypot(float(b2[3]), float(b2[4])))
    if math.hypot(dx, dy) > max_r + 1e-4:
        return 0.0
    r1 = ((float(b1[0]), float(b1[1])), (float(b1[3]), float(b1[4])), math.degrees(float(b1[6])))
    r2 = ((float(b2[0]), float(b2[1])), (float(b2[3]), float(b2[4])), math.degrees(float(b2[6])))
    inter_area = 0.0
    try:
        res_type, inter_pts = cv2.rotatedRectangleIntersection(r1, r2)
        if res_type != cv2.INTERSECT_NONE and inter_pts is not None and len(inter_pts) >= 3:
            inter_area = float(cv2.contourArea(cv2.convexHull(inter_pts)))
    except Exception:
        inter_area = 0.0
    if inter_area <= 0.0:
        return 0.0
    a1 = max(1e-6, float(b1[3]) * float(b1[4]))
    a2 = max(1e-6, float(b2[3]) * float(b2[4]))
    return float(inter_area / max(1e-6, a1 + a2 - inter_area))


def _voxelize_bev_xy(pts_xy: np.ndarray, res: float = 0.20) -> np.ndarray:
    """Grid-downsample 2D XY points into uniform spatial voxel centroids to remove 1/r^2 density bias."""
    if len(pts_xy) <= 25:
        return pts_xy.astype(np.float64)
    cell = max(0.05, float(res))
    xy = np.asarray(pts_xy, dtype=np.float64)
    keys = np.floor(xy / cell).astype(np.int32)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    sums = np.zeros((len(uniq), 2), dtype=np.float64)
    np.add.at(sums, inv, xy)
    counts = np.bincount(inv).astype(np.float64)[:, None]
    return sums / np.maximum(1.0, counts)


def _lshape_closeness_score(
    pts_rot: np.ndarray,
    cx_r: float,
    cy_r: float,
    cand_l: float,
    cand_w: float,
) -> float:
    """Measure how tightly rotated BEV points hug the 4 boundary walls of a candidate OBB."""
    if len(pts_rot) == 0:
        return 0.0
    hl = 0.5 * cand_l
    hw = 0.5 * cand_w
    dx_edge = np.minimum(np.abs(pts_rot[:, 0] - (cx_r - hl)), np.abs((cx_r + hl) - pts_rot[:, 0]))
    dy_edge = np.minimum(np.abs(pts_rot[:, 1] - (cy_r - hw)), np.abs((cy_r + hw) - pts_rot[:, 1]))
    d_min = np.minimum(dx_edge, dy_edge)
    return float(np.mean(np.exp(-d_min / 0.25)))


def split_elongated_barrier_cluster(
    pts_xyz: np.ndarray,
    *,
    split_len_m: float = 2.65,
    seg_len_m: float = 1.55,
    min_seg_pts: int = 2,
) -> List[np.ndarray]:
    """Split a long barrier point cluster along its principal XY axis into individual barriers."""
    if len(pts_xyz) < min_seg_pts * 2:
        return [pts_xyz]
    xy = pts_xyz[:, :2].astype(np.float64)
    center = np.mean(xy, axis=0)
    cov = np.cov(xy - center, rowvar=False)
    evals, evecs = np.linalg.eigh(cov)
    major = evecs[:, int(np.argmax(evals))]
    proj = (xy - center) @ major
    p_min, p_max = float(np.min(proj)), float(np.max(proj))
    span = p_max - p_min
    if span <= split_len_m:
        return [pts_xyz]

    n_segs = max(2, min(8, int(round(span / max(0.8, seg_len_m)))))
    edges = np.linspace(p_min - 1e-4, p_max + 1e-4, n_segs + 1)
    segments: List[np.ndarray] = []
    for i in range(n_segs):
        mask = (proj >= edges[i]) & (proj < edges[i + 1])
        if int(np.sum(mask)) >= min_seg_pts:
            segments.append(pts_xyz[mask])
    return segments if segments else [pts_xyz]


class _LocalGroundEstimator:
    """Global RANSAC plane + 4m x 4m local ground-height grid in LIDAR_TOP coordinates."""

    def __init__(
        self,
        plane_model: np.ndarray,
        ground_pts: np.ndarray,
        cell_size_m: float = 4.0,
    ) -> None:
        self.plane_model = np.asarray(plane_model, dtype=np.float64)
        self.cell_size_m = max(1.0, float(cell_size_m))
        self.grid: Dict[Tuple[int, int], float] = {}
        if len(ground_pts) > 0:
            ix = np.floor(ground_pts[:, 0] / self.cell_size_m).astype(int)
            iy = np.floor(ground_pts[:, 1] / self.cell_size_m).astype(int)
            buckets: Dict[Tuple[int, int], List[float]] = {}
            for cx, cy, z in zip(ix.tolist(), iy.tolist(), ground_pts[:, 2].tolist()):
                buckets.setdefault((cx, cy), []).append(float(z))
            for key, zs in buckets.items():
                if len(zs) >= 3:
                    self.grid[key] = float(np.median(zs))

    def plane_z(self, x: float, y: float) -> float:
        a, b, c, d = self.plane_model
        if abs(c) < 1e-3:
            return -1.84
        return float(-(a * x + b * y + d) / c)

    def ground_z(self, x: float, y: float) -> float:
        base_z = self.plane_z(x, y)
        if not self.grid:
            return base_z
        gx = int(math.floor(x / self.cell_size_m))
        gy = int(math.floor(y / self.cell_size_m))
        vals: List[float] = []
        weights: List[float] = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                z_val = self.grid.get((gx + dx, gy + dy))
                if z_val is None:
                    continue
                w = 2.0 if (dx == 0 and dy == 0) else 1.0
                vals.append(z_val)
                weights.append(w)
        if not vals:
            return base_z
        local_z = float(np.average(vals, weights=weights))
        return float(np.clip(local_z, base_z - 0.45, base_z + 0.45))

    def ground_z_batch(self, pts_xy: np.ndarray) -> np.ndarray:
        """Vectorized local ground Z for ``(N, 2)`` XY coordinates."""
        n = len(pts_xy)
        if n == 0:
            return np.empty((0,), dtype=np.float32)
        xy = np.asarray(pts_xy, dtype=np.float64)
        a, b, c, d = self.plane_model
        if abs(c) < 1e-3:
            base = np.full(n, -1.84, dtype=np.float64)
        else:
            base = -(a * xy[:, 0] + b * xy[:, 1] + d) / c
        if not self.grid:
            return base.astype(np.float32)
        gx = np.floor(xy[:, 0] / self.cell_size_m).astype(np.int32)
        gy = np.floor(xy[:, 1] / self.cell_size_m).astype(np.int32)
        out = base.copy()
        cell_keys = gx.astype(np.int64) * 1000003 + gy.astype(np.int64)
        uniq_keys, first_idx, inv = np.unique(cell_keys, return_index=True, return_inverse=True)
        local_vals = np.full(len(uniq_keys), np.nan, dtype=np.float64)
        for u_i, idx0 in enumerate(first_idx):
            cx, cy = int(gx[idx0]), int(gy[idx0])
            num, den = 0.0, 0.0
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    zv = self.grid.get((cx + dx, cy + dy))
                    if zv is not None:
                        w = 2.0 if (dx == 0 and dy == 0) else 1.0
                        num += w * zv
                        den += w
            if den > 0.0:
                local_vals[u_i] = num / den
        mapped = local_vals[inv]
        has_local = np.isfinite(mapped)
        out[has_local] = np.clip(mapped[has_local], base[has_local] - 0.45, base[has_local] + 0.45)
        return out.astype(np.float32)


def _wall_over_cluster(
    cluster_xyz: np.ndarray, pts_xyz: np.ndarray, roof_z: float, gap_m: float, radius_m: float = 0.3
) -> int:
    """How many of a cluster's points have another point straight over them (within ``radius_m`` across) from
    ``gap_m`` above the box roof up to 6 m above it: the cluster is the foot of a wall rather than a vehicle."""
    if len(cluster_xyz) == 0:
        return 0
    lo, hi = roof_z + gap_m, roof_z + 6.0
    high = pts_xyz[(pts_xyz[:, 2] >= lo) & (pts_xyz[:, 2] < hi), :2]
    if len(high) == 0:
        return 0
    c_xy = np.asarray(cluster_xyz[:, :2], dtype=np.float64)
    box_lo, box_hi = c_xy.min(axis=0) - radius_m, c_xy.max(axis=0) + radius_m
    high = high[np.all((high >= box_lo) & (high <= box_hi), axis=1)]
    if len(high) == 0:
        return 0
    d2 = ((c_xy[:, None, :] - high[None, :, :]) ** 2).sum(axis=2)
    return int(np.count_nonzero(d2.min(axis=1) <= radius_m * radius_m))


@dataclass
class _CandidateCluster:
    cls_type: str
    score2d: float
    point_indices: np.ndarray  # indices into non_ground_pts
    cam_obs: List[Tuple[str, Det2D]]
    primary_cam: str
    keypoints_2d: Optional[np.ndarray] = None
    rider_merged: bool = False
    comp_id: int = -1
    fov_partial: bool = False
    lidar_first: bool = False
    # Best confidence of a 2D trailer detection on this cluster (any branch); 0 when none.
    trailer_conf: float = 0.0


@dataclass
class _GlobalTrackState:
    track_id: int
    cls_type: str
    pos_global: np.ndarray  # (3,)
    heading_global: np.ndarray  # (2,) unit vector in global XY
    size_lwh: np.ndarray  # (3,)
    vel_global: np.ndarray  # (2,) m/s
    last_timestamp: int
    last_frame_idx: int
    age: int = 1


class NuScenesFrustumPipeline:
    """Multi-camera 3D detection pipeline tailored for nuScenes LIDAR_TOP + 6 cameras."""

    def __init__(
        self,
        project_root: Path | str,
        *,
        config: Optional[NuScenesPipelineConfig] = None,
    ) -> None:
        self.project_root = Path(project_root).expanduser().resolve()
        self.config = config or load_tuned_config()

        ensure_pose_frustum_on_path(self.project_root)
        from pose_frustum.box_fitting.l_shape_fitter import LShapeBoxFitter
        from pose_frustum.box_fitting.pose_box_fitter import PoseGuided3DBoxFitter
        from pose_frustum.pointcloud_proc.frustum_cluster import FrustumDBSCANClusterer
        from pose_frustum.pointcloud_proc.ground_removal import RANSACGroundRemover
        from pose_frustum.quality_control.lqs_scorer import LabelQualityScorer

        self._RANSACGroundRemover = RANSACGroundRemover
        self._lshape_fitter = LShapeBoxFitter(criterion=str(self.config.lshape_criterion or "variance"))
        self._pose_fitter = PoseGuided3DBoxFitter(
            priors={
                "Pedestrian": np.asarray(self.config.class_priors["pedestrian"], dtype=np.float64),
                "pedestrian": np.asarray(self.config.class_priors["pedestrian"], dtype=np.float64),
                "Cyclist": np.asarray(self.config.class_priors["bicycle"], dtype=np.float64),
                "cyclist": np.asarray(self.config.class_priors["bicycle"], dtype=np.float64),
            }
        )
        self._cluster_vehicle = FrustumDBSCANClusterer(
            eps=self.config.dbscan_eps_vehicle, min_samples=3, mask_erosion_pixels=2
        )
        self._cluster_vru = FrustumDBSCANClusterer(
            eps=self.config.dbscan_eps_vru, min_samples=2, mask_erosion_pixels=1
        )
        self._cluster_small = FrustumDBSCANClusterer(
            eps=self.config.dbscan_eps_small, min_samples=2, mask_erosion_pixels=0
        )
        self._lqs_scorer = LabelQualityScorer()

        self._tracks: Dict[int, _GlobalTrackState] = {}
        self._next_track_id: int = 1
        # World (x, y) of long truck clusters already seen to be one rigid truck (free space behind them); a later
        # frame does not split a truck standing there into a tractor and a trailer.
        self._rigid_trucks_world: List[np.ndarray] = []
        self._fpointnet_runner = None
        self._fpointnet_checked: bool = False

    def _get_fpointnet_runner(self):
        """Lazily load FrustumPointNetLite (ONNX/PyTorch) when enabled and weights exist."""
        if not self.config.enable_frustum_pointnet:
            return None
        if not self._fpointnet_checked:
            self._fpointnet_checked = True
            from app.modules.lidar_3d.frustum_pointnet import (
                FrustumPointNetRunner,
                resolve_frustum_pointnet_weights,
            )

            wpath = resolve_frustum_pointnet_weights(
                self.project_root,
                explicit=self.config.frustum_pointnet_weights or None,
            )
            if wpath is None:
                logger.warning(
                    "enable_frustum_pointnet=True but weights not found (%s); falling back to geometric fitter.",
                    self.config.frustum_pointnet_weights or "weights/frustum_pointnet_lite.{onnx,pt}",
                )
                return None
            self._fpointnet_runner = FrustumPointNetRunner(
                wpath, class_priors=self.config.class_priors
            )
        return self._fpointnet_runner

    def _run_frustum_pointnet_branch(
        self,
        pts_clean: np.ndarray,
        calib: NuScenesFrameCalib,
        ground_est: Any,
        dets_by_cam: Dict[str, List[Det2D]],
        global_confidence_floor: float,
    ) -> Tuple[List[Tuple[str, np.ndarray, float, str, float, int, int, str, bool, bool]], set[Tuple[str, int]]]:
        """Batched N1-01B Frustum-PointNet branch (1 ONNX forward pass per frame)."""
        runner = self._get_fpointnet_runner()
        if runner is None:
            return [], set()

        from app.modules.lidar_3d.frustum_pointnet import extract_frustum_sample

        enabled_cls = set(self.config.frustum_pointnet_classes)
        if not enabled_cls:
            return [], set()

        pts_xyz = pts_clean[:, :3]
        if hasattr(ground_est, "ground_z_batch"):
            z_ground_arr = ground_est.ground_z_batch(pts_xyz[:, :2])
        else:
            z_ground_arr = np.array(
                [ground_est.ground_z(float(p[0]), float(p[1])) for p in pts_xyz[:, :2]],
                dtype=np.float32,
            )

        samples = []
        meta: List[Tuple[str, Det2D, NuScenesCameraCalib, Tuple[float, float, float, float]]] = []
        full_proj_cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        min_pts = max(1, int(self.config.frustum_pointnet_min_pts))
        box_expand = self.config.frustum_pointnet_box_expand or {}
        use_fpn_mask = bool(self.config.frustum_pointnet_use_mask)
        max_pts_map = self.config.frustum_pointnet_max_pts or {}
        ego_heading_cls = set(self.config.frustum_pointnet_ego_heading_classes or ())

        for cam_name, dets in dets_by_cam.items():
            cam = calib.cameras.get(cam_name)
            if cam is None or not dets:
                continue
            if cam_name not in full_proj_cache:
                full_proj_cache[cam_name] = project_lidar_points_to_cam(pts_xyz, cam)
            pcam = full_proj_cache[cam_name]
            for det in dets:
                if det.cls_type not in enabled_cls:
                    continue
                thr = max(float(global_confidence_floor), float(self.config.conf_thresholds.get(det.cls_type, 0.15)))
                if float(det.confidence) < thr:
                    continue
                bx = tuple(float(v) for v in det.box2d[:4])
                exp = box_expand.get(det.cls_type)
                if exp is not None and len(exp) >= 2:
                    fw, fh = float(exp[0]), float(exp[1])
                    cx2 = 0.5 * (bx[0] + bx[2])
                    cy2 = 0.5 * (bx[1] + bx[3])
                    nw = (bx[2] - bx[0]) * fw
                    nh = (bx[3] - bx[1]) * fh
                    fpn_box = (
                        max(0.0, cx2 - 0.5 * nw),
                        max(0.0, cy2 - 0.5 * nh),
                        min(float(cam.width), cx2 + 0.5 * nw),
                        min(float(cam.height), cy2 + 0.5 * nh),
                    )
                else:
                    fpn_box = bx
                conf_in = float(np.clip(float(det.confidence), 0.45, 0.96))
                smp = extract_frustum_sample(
                    pts_xyz,
                    z_ground_arr,
                    cam,
                    fpn_box,
                    det.cls_type,
                    conf_in,
                    mask_poly=(det.mask_poly if use_fpn_mask else None),
                    proj_cache_cam=pcam,
                    min_pts=min_pts,
                )
                if smp is None:
                    continue
                cls_max = max_pts_map.get(det.cls_type)
                if cls_max is not None and cls_max > 0 and smp.n_raw_pts > int(cls_max):
                    continue
                samples.append(smp)
                meta.append((cam_name, det, cam, fpn_box))

        if not samples:
            return [], set()

        preds = runner.predict_batch(samples)
        out_items: List[Tuple[str, np.ndarray, float, str, float, int, int, str, bool, bool]] = []
        solved_det_ids: set[Tuple[str, int]] = set()
        min_iou = float(self.config.frustum_pointnet_min_iou)
        w_iou = float(np.clip(self.config.frustum_pointnet_iou_blend, 0.0, 1.0))

        for (cam_name, det, cam, fpn_box), pred in zip(meta, preds):
            box7 = pred.box7_lidar
            if not np.all(np.isfinite(box7)):
                continue
            if math.hypot(float(box7[0]), float(box7[1])) > CLASS_MAX_RANGE_M.get(det.cls_type, 50.0):
                continue
            if pred.iou_pred < min_iou:
                continue
            riou = compute_box_reprojection_iou(box7, cam, det.box2d)
            if fpn_box != tuple(float(v) for v in det.box2d[:4]):
                riou = max(riou, compute_box_reprojection_iou(box7, cam, fpn_box))
            gate = (
                self.config.reproj_iou_gate_vehicle
                if det.cls_type in VEHICLE_CLASSES
                else self.config.reproj_iou_gate_other
            )
            if riou < gate:
                continue
            if det.cls_type in ego_heading_cls:
                fg_pts = pts_xyz[pred.fg_raw_indices] if len(pred.fg_raw_indices) >= 2 else np.zeros((2, 3))
                box7 = box7.copy()
                box7[6] = self._disambiguate_heading_ego_frame(float(box7[6]), box7[:2], fg_pts, calib)
            # Blend 2D detector confidence with learned 3D IoU confidence
            blended_score = float(
                np.clip(
                    (max(float(det.confidence), 1e-4) ** (1.0 - w_iou))
                    * (max(float(pred.iou_pred), 1e-4) ** w_iou),
                    0.01,
                    0.99,
                )
            )
            n_pts = max(1, int(pred.n_fg_pts))
            if det.cls_type in VEHICLE_CLASSES and int(self.config.min_vehicle_pts) > 0 and n_pts < int(self.config.min_vehicle_pts):
                continue
            out_items.append(
                (
                    det.cls_type,
                    box7,
                    blended_score,
                    cam_name,
                    float(riou),
                    n_pts,
                    0,
                    "frustum_pointnet",
                    False,
                    True,
                )
            )
            solved_det_ids.add((cam_name, id(det)))
        return out_items, solved_det_ids

    def reset(self) -> None:
        """Reset cross-frame global tracker state between scenes/tasks."""
        self._tracks.clear()
        self._next_track_id = 1
        self._rigid_trucks_world = []

    def _fit_ground(
        self, points_xyz: np.ndarray, lidar_height: float
    ) -> Tuple[Any, np.ndarray]:
        """Step 2: Fit ground (global RANSAC + 4m grid, or Patchwork/GroundGrid field)."""
        xyz = points_xyz[:, :3].astype(np.float64)
        if self.config.ground_mode == "field":
            from app.modules.lidar_3d.ground_field import GroundFieldConfig, build_ground_field

            gf = build_ground_field(
                xyz,
                GroundFieldConfig(
                    sensor_height=lidar_height,
                    cell_size_m=self.config.ground_field_cell_size_m,
                ),
            )
            return gf, gf.ground_mask
        cand_mask = (
            (xyz[:, 2] >= -lidar_height - 0.85)
            & (xyz[:, 2] <= -lidar_height + 0.60)
            & (np.abs(xyz[:, 0]) <= 50.0)
            & (np.abs(xyz[:, 1]) <= 50.0)
        )
        candidates = xyz[cand_mask]
        remover = self._RANSACGroundRemover(
            distance_threshold=self.config.ground_dist_thresh_m,
            min_normal_z=0.85,
            sensor_height=lidar_height,
        )
        plane_model = remover._fit_plane_numpy_ransac(candidates)
        a, b, c, d = plane_model
        signed = xyz @ np.array([a, b, c], dtype=np.float64) + d
        ground_mask = np.abs(signed) <= self.config.ground_dist_thresh_m
        estimator = _LocalGroundEstimator(
            plane_model,
            xyz[ground_mask],
            cell_size_m=self.config.ground_cell_size_m,
        )
        return estimator, ground_mask

    @staticmethod
    def _rasterize_det_mask(det: Det2D, width: int, height: int) -> Optional[np.ndarray]:
        if det.mask_poly is None or len(det.mask_poly) < 3:
            return None
        mask = np.zeros((height, width), dtype=np.uint8)
        poly = np.round(det.mask_poly).astype(np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(mask, [poly], 1)
        return mask > 0

    def _clusterer_for_class(self, cls_type: str):
        if cls_type in VEHICLE_CLASSES:
            return self._cluster_vehicle
        if cls_type in ("traffic_cone", "barrier"):
            return self._cluster_small
        return self._cluster_vru

    def _min_pts_for_class(self, cls_type: str) -> int:
        if cls_type in ("car", "truck", "bus", "trailer", "construction_vehicle"):
            return self.config.min_cluster_pts_large
        return self.config.min_cluster_pts_small

    def _adaptive_grow_labels(
        self,
        cls_type: str,
        pts_xyz: np.ndarray,
        pts_2d: np.ndarray,
        box2d: Sequence[float],
    ) -> Optional[np.ndarray]:
        if not self.config.enable_adaptive_frustum_grow or cls_type not in self.config.adaptive_grow_classes:
            return None
        max_spans = {
            "car": 7.0,
            "construction_vehicle": 9.5,
            "truck": 13.0,
            "bus": 15.5,
            "trailer": 18.0,
            "motorcycle": 3.2,
            "bicycle": 3.2,
            "pedestrian": 1.8,
            "traffic_cone": 1.2,
            "barrier": 4.0,
        }
        if cls_type in VEHICLE_CLASSES:
            base_xy, slope_xy, max_xy = 0.38, 0.018, 1.35
            base_z, slope_z, max_z = 0.30, 0.028, 1.55
            min_pts = max(2, int(self.config.min_cluster_pts_large))
        elif cls_type == "traffic_cone":
            base_xy, slope_xy, max_xy = 0.24, 0.010, 0.70
            base_z, slope_z, max_z = 0.22, 0.018, 0.90
            min_pts = max(2, int(self.config.min_cluster_pts_small))
        else:
            base_xy, slope_xy, max_xy = 0.30, 0.014, 0.95
            base_z, slope_z, max_z = 0.26, 0.024, 1.25
            min_pts = max(2, int(self.config.min_cluster_pts_small))
        return adaptive_region_grow(
            pts_xyz,
            pts_2d,
            box2d,
            base_eps_xy=base_xy,
            slope_xy=slope_xy,
            max_eps_xy=max_xy,
            base_eps_z=base_z,
            slope_z=slope_z,
            max_eps_z=max_z,
            max_span_m=max_spans.get(cls_type),
            min_cluster_pts=min_pts,
        )

    def _build_frame_occlusion_maps(
        self,
        calib: NuScenesFrameCalib,
        vru_by_cam: Dict[str, List[Det2D]],
        veh_by_cam: Dict[str, List[Tuple[int, Det2D, bool]]],
        proj_cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]],
    ) -> Dict[Tuple[str, int], DetMaskOcclusion]:
        """Build SLF depth-sorted occlusion maps once per camera per frame."""
        occ_map: Dict[Tuple[str, int], DetMaskOcclusion] = {}
        use_masks = set(self.config.use_mask_classes)
        for cam_name, (pts_2d, depth_z, in_fov) in proj_cache.items():
            cam = calib.cameras.get(cam_name)
            if cam is None:
                continue
            cam_dets: List[Det2D] = list(vru_by_cam.get(cam_name, ())) + [
                d for _di, d, _low in veh_by_cam.get(cam_name, ())
            ]
            if not cam_dets:
                continue
            boxes_2d: List[Sequence[float]] = []
            full_masks: List[Optional[np.ndarray]] = []
            depths: List[float] = []
            for d in cam_dets:
                boxes_2d.append(d.box2d)
                seg_m = (
                    self._rasterize_det_mask(d, cam.width, cam.height)
                    if d.cls_type in use_masks
                    else None
                )
                full_masks.append(seg_m)
                x1, y1, x2, y2 = d.box2d
                in_b = (
                    in_fov
                    & (pts_2d[:, 0] >= x1)
                    & (pts_2d[:, 0] <= x2)
                    & (pts_2d[:, 1] >= y1)
                    & (pts_2d[:, 1] <= y2)
                )
                idx = np.flatnonzero(in_b)
                if len(idx) > 0 and seg_m is not None:
                    ui = np.clip(pts_2d[idx, 0].astype(np.int32), 0, cam.width - 1)
                    vi = np.clip(pts_2d[idx, 1].astype(np.int32), 0, cam.height - 1)
                    in_seg = seg_m[vi, ui] > 0
                    if int(np.count_nonzero(in_seg)) >= 2:
                        idx = idx[in_seg]
                depths.append(float(np.median(depth_z[idx])) if len(idx) > 0 else float("inf"))

            built = build_camera_occlusion_maps(
                boxes_2d, full_masks, depths, cam.width, cam.height, scale=0.25, depth_margin_m=0.8
            )
            for d, entry in zip(cam_dets, built):
                occ_map[(cam_name, id(d))] = entry
        return occ_map

    def _is_det_truncated(self, det: Det2D, cam: NuScenesCameraCalib) -> bool:
        thr = float(self.config.trunc_border_px)
        return (det.box2d[0] <= thr) or (det.box2d[2] >= float(cam.width) - thr)

    def _extract_global_vehicle_components(
        self,
        non_ground_pts: np.ndarray,
        ground_est: _LocalGroundEstimator,
    ) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
        """Cluster 360° above-ground LiDAR points into physical rigid-vehicle components."""
        n_ng = len(non_ground_pts)
        pt_to_comp = np.full(n_ng, -1, dtype=np.int32)
        comp_to_indices: Dict[int, np.ndarray] = {}
        if not self.config.enable_global_vehicle_components or n_ng < self.config.global_comp_min_pts:
            return pt_to_comp, comp_to_indices

        if self.config.ground_mode == "field" and hasattr(ground_est, "ground_z_batch"):
            gz = ground_est.ground_z_batch(non_ground_pts[:, :2])
        else:
            a, b, c, d = ground_est.plane_model
            denom = c if abs(c) >= 1e-3 else 1.0
            gz = -(a * non_ground_pts[:, 0] + b * non_ground_pts[:, 1] + d) / denom
        h_rel = non_ground_pts[:, 2] - gz
        vmask = (h_rel >= 0.15) & (h_rel <= 4.5)
        v_indices = np.where(vmask)[0]
        if len(v_indices) < self.config.global_comp_min_pts:
            return pt_to_comp, comp_to_indices

        from sklearn.cluster import DBSCAN

        xyz = non_ground_pts[v_indices, :3].astype(np.float64, copy=True)
        xyz[:, 2] *= 0.55
        labels = DBSCAN(eps=self.config.global_comp_eps_m, min_samples=4).fit_predict(xyz)

        valid_mask = labels >= 0
        if not np.any(valid_mask):
            return pt_to_comp, comp_to_indices

        v_valid = v_indices[valid_mask]
        l_valid = labels[valid_mask]
        order = np.argsort(l_valid)
        l_sorted = l_valid[order]
        v_sorted = v_valid[order]
        uniq_cids, start_idxs, counts = np.unique(l_sorted, return_index=True, return_counts=True)

        max_len = float(self.config.global_comp_max_len_m)
        max_wid = float(self.config.global_comp_max_wid_m)
        min_pts = int(self.config.global_comp_min_pts)

        for cid, st, cnt in zip(uniq_cids.tolist(), start_idxs.tolist(), counts.tolist()):
            if cnt < min_pts:
                continue
            comp_idx = np.sort(v_sorted[st : st + cnt])
            xy = non_ground_pts[comp_idx, :2].astype(np.float64)
            centered = xy - np.mean(xy, axis=0)
            cov = np.cov(centered, rowvar=False)
            _evals, evecs = np.linalg.eigh(cov)
            spans = np.ptp(centered @ evecs, axis=0)
            if float(np.max(spans)) <= max_len and float(np.min(spans)) <= max_wid:
                pt_to_comp[comp_idx] = int(cid)
                comp_to_indices[int(cid)] = comp_idx

        return pt_to_comp, comp_to_indices

    def _collect_valid_dets(
        self,
        dets_by_cam: Dict[str, List[Det2D]],
        global_conf_floor: float,
    ) -> Tuple[
        Dict[str, List[Det2D]],
        Dict[str, List[Tuple[int, Det2D, bool]]],
    ]:
        """Partition 2D detections per camera into VRU/barrier vs eligible rigid-vehicle detections."""
        vru_by_cam: Dict[str, List[Det2D]] = {}
        veh_by_cam: Dict[str, List[Tuple[int, Det2D, bool]]] = {}
        for cam_name, dets in dets_by_cam.items():
            if not dets:
                continue
            v_list: List[Det2D] = []
            c_list: List[Tuple[int, Det2D, bool]] = []
            for d_idx, d in enumerate(dets):
                cls_floor = max(
                    float(global_conf_floor),
                    float(self.config.conf_thresholds.get(d.cls_type, 0.20)),
                )
                if d.cls_type in VRU_CLASSES or d.cls_type == "barrier":
                    if d.confidence >= cls_floor:
                        v_list.append(d)
                elif d.cls_type in VEHICLE_CLASSES:
                    if d.confidence >= cls_floor:
                        c_list.append((d_idx, d, False))
                    elif (
                        d.branch == "seg"
                        and d.confidence >= max(float(global_conf_floor), 0.18)
                    ):
                        c_list.append((d_idx, d, True))
            if v_list:
                vru_by_cam[cam_name] = v_list
            if c_list:
                veh_by_cam[cam_name] = c_list
        return vru_by_cam, veh_by_cam

    def _extract_vru_and_barrier_clusters(
        self,
        non_ground_pts: np.ndarray,
        calib: NuScenesFrameCalib,
        vru_by_cam: Dict[str, List[Det2D]],
        proj_cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]],
    ) -> Tuple[
        List[_CandidateCluster],
        Dict[str, List[Tuple[Det2D, np.ndarray, float]]],
        np.ndarray,
    ]:
        """Branch B (Camera-First): Extract VRU & barrier clusters and track foreground VRU points."""
        clusters: List[_CandidateCluster] = []
        vru_claimed_by_cam: Dict[str, List[Tuple[Det2D, np.ndarray, float]]] = {}
        ped_claimed_mask = np.zeros(len(non_ground_pts), dtype=bool)
        use_masks = set(self.config.use_mask_classes)

        for cam_name, vru_dets in vru_by_cam.items():
            cam = calib.cameras.get(cam_name)
            if cam is None or not vru_dets or cam_name not in proj_cache:
                continue
            pts_2d, depth_z, in_fov = proj_cache[cam_name]
            vru_claimed: List[Tuple[Det2D, np.ndarray, float]] = []

            for det in vru_dets:
                cls_type = det.cls_type
                clusterer = self._clusterer_for_class(cls_type)
                seg_mask = (
                    self._rasterize_det_mask(det, cam.width, cam.height)
                    if cls_type in use_masks
                    else None
                )
                f_mask = clusterer.extract_frustum_mask(
                    pts_2d,
                    in_fov,
                    np.asarray(det.box2d, dtype=np.float64),
                    seg_mask_2d=seg_mask,
                    use_mask=(seg_mask is not None),
                )
                idx_all = np.where(f_mask)[0]
                if len(idx_all) == 0:
                    continue

                if cls_type == "barrier" and len(idx_all) >= 2:
                    from sklearn.cluster import DBSCAN

                    xyz_sub = non_ground_pts[idx_all, :3].copy()
                    xyz_sub[:, 2] *= 0.65
                    labels = DBSCAN(eps=self.config.dbscan_eps_small, min_samples=2).fit_predict(xyz_sub)
                    unique_lbls = [lbl for lbl in set(labels.tolist()) if lbl != -1]
                    if not unique_lbls:
                        sub_groups = [idx_all] if len(idx_all) >= self._min_pts_for_class(cls_type) else []
                    else:
                        sub_groups = [
                            idx_all[labels == lbl]
                            for lbl in unique_lbls
                            if int(np.sum(labels == lbl)) >= self._min_pts_for_class(cls_type)
                        ]

                    split_groups: List[np.ndarray] = []
                    for g_idx in sub_groups:
                        if self.config.enable_barrier_split:
                            g_pts = non_ground_pts[g_idx, :3]
                            segs = split_elongated_barrier_cluster(
                                g_pts,
                                split_len_m=self.config.barrier_split_len_m,
                                seg_len_m=self.config.barrier_seg_len_m,
                                min_seg_pts=self._min_pts_for_class(cls_type),
                            )
                            if len(segs) > 1:
                                g_xy = g_pts[:, :2]
                                major = np.linalg.eigh(np.cov((g_xy - np.mean(g_xy, axis=0)).T))[1][:, 1]
                                proj_m = (g_xy - np.mean(g_xy, axis=0)) @ major
                                p_min, p_max = float(np.min(proj_m)), float(np.max(proj_m))
                                edges = np.linspace(p_min - 1e-4, p_max + 1e-4, len(segs) + 1)
                                for s_i in range(len(segs)):
                                    smask = (proj_m >= edges[s_i]) & (proj_m < edges[s_i + 1])
                                    if int(np.sum(smask)) >= self._min_pts_for_class(cls_type):
                                        split_groups.append(g_idx[smask])
                            else:
                                split_groups.append(g_idx)
                        else:
                            split_groups.append(g_idx)

                    for s_idx in split_groups:
                        clusters.append(
                            _CandidateCluster(
                                cls_type=cls_type,
                                score2d=det.confidence,
                                point_indices=s_idx,
                                cam_obs=[(cam_name, det)],
                                primary_cam=cam_name,
                            )
                        )
                    continue

                if len(idx_all) >= self._min_pts_for_class(cls_type):
                    if len(idx_all) >= clusterer.min_samples or self.config.enable_adaptive_frustum_grow:
                        lbl_ov = self._adaptive_grow_labels(
                            cls_type, non_ground_pts[idx_all], pts_2d[idx_all], det.box2d
                        )
                        res = clusterer.cluster_and_select_foreground(
                            non_ground_pts[idx_all],
                            pts_2d[idx_all],
                            np.asarray(det.box2d, dtype=np.float64),
                            labels_override=lbl_ov,
                        )
                        if res.selected_cluster_id != -1 and len(res.cluster_labels) == len(idx_all):
                            chosen_idx = idx_all[res.cluster_labels == res.selected_cluster_id]
                        else:
                            chosen_idx = idx_all
                    else:
                        chosen_idx = idx_all

                    if len(chosen_idx) >= self._min_pts_for_class(cls_type):
                        clusters.append(
                            _CandidateCluster(
                                cls_type=cls_type,
                                score2d=det.confidence,
                                point_indices=chosen_idx,
                                cam_obs=[(cam_name, det)],
                                primary_cam=cam_name,
                                keypoints_2d=det.keypoints,
                            )
                        )
                        if cls_type in VRU_CLASSES:
                            vru_claimed.append((det, chosen_idx, float(np.median(depth_z[chosen_idx]))))
                        if cls_type == "pedestrian" and float(det.confidence) >= 0.28:
                            ped_claimed_mask[chosen_idx] = True

            if vru_claimed:
                vru_claimed_by_cam[cam_name] = vru_claimed

        return clusters, vru_claimed_by_cam, ped_claimed_mask

    def _extract_lidar_first_vehicles(
        self,
        non_ground_pts: np.ndarray,
        calib: NuScenesFrameCalib,
        ground_est: _LocalGroundEstimator,
        veh_by_cam: Dict[str, List[Tuple[int, Det2D, bool]]],
        proj_cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]],
        comp_to_indices: Dict[int, np.ndarray],
        ped_claimed_mask: np.ndarray,
    ) -> Tuple[List[_CandidateCluster], np.ndarray, set[Tuple[str, int]], set[int]]:
        """Branch A1 (LiDAR-First): Classify 360° 3D LiDAR components across all 6 cameras."""
        n_ng = len(non_ground_pts)
        claimed_lidar_mask = np.zeros(n_ng, dtype=bool)
        covered_det_ids: set[Tuple[str, int]] = set()
        claimed_comp_ids: set[int] = set()
        if not self.config.enable_lidar_first_vehicles or not comp_to_indices or not veh_by_cam:
            return [], claimed_lidar_mask, covered_det_ids, claimed_comp_ids

        use_masks = set(self.config.use_mask_classes)
        # Precompute per-2D-detection frustum masks & foreground depth
        det_stats: Dict[Tuple[str, int], Tuple[np.ndarray, int, float]] = {}
        for cam_name, cam_dets in veh_by_cam.items():
            cam = calib.cameras.get(cam_name)
            if cam is None or cam_name not in proj_cache:
                continue
            pts_2d, depth_z, in_fov = proj_cache[cam_name]
            for det_idx, det, _is_low in cam_dets:
                x1, y1, x2, y2 = [float(v) for v in det.box2d]
                in_box = (
                    in_fov
                    & (pts_2d[:, 0] >= x1)
                    & (pts_2d[:, 0] <= x2)
                    & (pts_2d[:, 1] >= y1)
                    & (pts_2d[:, 1] <= y2)
                )
                if det.cls_type in use_masks:
                    seg_mask = self._rasterize_det_mask(det, cam.width, cam.height)
                    if seg_mask is not None:
                        ui = np.clip(np.round(pts_2d[in_box, 0]).astype(np.int32), 0, cam.width - 1)
                        vi = np.clip(np.round(pts_2d[in_box, 1]).astype(np.int32), 0, cam.height - 1)
                        sub_idx = np.where(in_box)[0]
                        in_box = np.zeros(n_ng, dtype=bool)
                        in_box[sub_idx[seg_mask[vi, ui]]] = True
                n_det_pts = int(np.sum(in_box))
                fg_z = float(np.percentile(depth_z[in_box], 25)) if n_det_pts >= 3 else 1e9
                det_stats[(cam_name, det_idx)] = (in_box, n_det_pts, fg_z)

        clusters: List[_CandidateCluster] = []
        min_pts = int(self.config.lidar_first_min_pts)
        vox_res = float(self.config.lidar_first_voxel_res_m)

        for cid, comp_idx in comp_to_indices.items():
            non_ped = comp_idx[~ped_claimed_mask[comp_idx]]
            clean_idx = (
                non_ped
                if (len(non_ped) >= min_pts and len(non_ped) >= int(0.75 * len(comp_idx)))
                else comp_idx
            )
            if len(clean_idx) < min_pts:
                continue

            pts_c = non_ground_pts[clean_idx, :3]
            med_xy = np.median(pts_c[:, :2], axis=0)
            gz = ground_est.ground_z(float(med_xy[0]), float(med_xy[1]))
            z_top = float(np.percentile(pts_c[:, 2], 99))
            h_obs = z_top - gz
            if h_obs < 0.75:
                continue

            vox_xy = _voxelize_bev_xy(pts_c[:, :2], res=vox_res)
            if len(vox_xy) < 3:
                continue
            centered = vox_xy - np.mean(vox_xy, axis=0)
            cov = np.cov(centered, rowvar=False)
            _evals, evecs = np.linalg.eigh(cov)
            rot_v = centered @ evecs
            v_p1, v_p99 = np.percentile(rot_v, 1, axis=0), np.percentile(rot_v, 99, axis=0)
            L_lidar = float(np.max(v_p99 - v_p1))
            if L_lidar < 1.0:
                continue

            matches: List[Tuple[str, int, Det2D, int, float, float, float, int]] = []
            max_in_fov_n = 0
            multi_car_merge = False

            for cam_name, cam_dets in veh_by_cam.items():
                cam = calib.cameras.get(cam_name)
                if cam is None or cam_name not in proj_cache:
                    continue
                pts_2d, depth_z, in_fov = proj_cache[cam_name]
                in_cam = in_fov[clean_idx]
                nv = int(np.sum(in_cam))
                if nv < 3:
                    continue
                max_in_fov_n = max(max_in_fov_n, nv)
                c_fov_idx = clean_idx[in_cam]
                c_p2d = pts_2d[c_fov_idx]
                proj_box = (
                    float(np.percentile(c_p2d[:, 0], 2)),
                    float(np.percentile(c_p2d[:, 1], 2)),
                    float(np.percentile(c_p2d[:, 0], 98)),
                    float(np.percentile(c_p2d[:, 1], 98)),
                )

                seg_car_hits: List[Tuple[Det2D, np.ndarray]] = []
                for det_idx, det, is_low_seg in cam_dets:
                    if is_low_seg and len(clean_idx) < 80:
                        continue
                    in_det_mask, n_det_pts, fg_z = det_stats[(cam_name, det_idx)]
                    hits_mask = in_det_mask[clean_idx]
                    n_hits = int(np.sum(hits_mask))
                    if n_hits < 3:
                        continue
                    hit_global_idx = clean_idx[hits_mask]
                    comp_cover = float(n_hits) / float(nv)
                    det_share = float(n_hits) / float(max(1, n_det_pts))
                    comp_med_z = float(np.median(depth_z[hit_global_idx]))
                    box_iou = _bbox_iou_xyxy(proj_box, det.box2d)

                    if comp_med_z > fg_z + max(2.2, 0.22 * fg_z):
                        continue
                    if det_share < 0.20 and not (comp_cover >= 0.50 and comp_med_z <= fg_z + 1.5):
                        continue
                    if not (
                        (comp_cover >= 0.30 and (box_iou >= 0.15 or det_share >= 0.25))
                        or (n_hits >= 40 and det_share >= 0.35)
                    ):
                        continue

                    matches.append(
                        (cam_name, det_idx, det, n_hits, comp_cover, det_share, box_iou, n_det_pts)
                    )
                    if det.branch == "seg" and det.cls_type == "car" and n_hits >= 15:
                        seg_car_hits.append((det, np.median(non_ground_pts[hit_global_idx, :2], axis=0)))

                if len(seg_car_hits) >= 2:
                    for i_a in range(len(seg_car_hits)):
                        for i_b in range(i_a + 1, len(seg_car_hits)):
                            if _bbox_iou_xyxy(seg_car_hits[i_a][0].box2d, seg_car_hits[i_b][0].box2d) < 0.08:
                                dist_ab = float(np.linalg.norm(seg_car_hits[i_a][1] - seg_car_hits[i_b][1]))
                                if dist_ab >= 2.5:
                                    multi_car_merge = True
                                    break
                        if multi_car_merge:
                            break
                if multi_car_merge:
                    break

            if not matches or multi_car_merge:
                continue

            has_seg = any(m[2].branch == "seg" for m in matches)
            votes: Dict[str, float] = {}
            for cam_name, _di, det, _nh, comp_cover, _ds, _biou, _ndp in matches:
                if has_seg and det.branch == "open_vocab":
                    continue
                cam_obj = calib.cameras.get(cam_name)
                is_trunc = self._is_det_truncated(det, cam_obj) if cam_obj is not None else False
                w = (
                    (2.0 if det.branch == "seg" else 1.0)
                    * float(det.confidence)
                    * (0.85 if is_trunc else 1.25)
                    * (0.4 + 0.6 * comp_cover)
                )
                if L_lidar >= 7.2:
                    if det.cls_type in ("truck", "bus", "trailer"):
                        w *= 1.40
                    elif det.cls_type == "car":
                        w *= 0.45
                elif L_lidar <= 5.2 and h_obs <= 2.1 and det.cls_type == "car":
                    w *= 1.25
                votes[det.cls_type] = votes.get(det.cls_type, 0.0) + w

            if not votes:
                continue
            win_cls = max(votes.items(), key=lambda kv: kv[1])[0]
            if win_cls == "trailer" and not has_seg and (L_lidar < 6.0 or h_obs < 2.0):
                continue

            win_matches = [m for m in matches if m[2].cls_type == win_cls]
            if not win_matches:
                win_matches = matches
            best_m = max(
                win_matches,
                key=lambda m: (
                    1 if (m[0] in calib.cameras and not self._is_det_truncated(m[2], calib.cameras[m[0]])) else 0,
                    1 if m[2].branch == "seg" else 0,
                    m[3],
                    float(m[2].confidence),
                ),
            )
            primary_cam = best_m[0]
            score2d = max(float(m[2].confidence) for m in win_matches)

            matched_cams = {m[0] for m in matches}
            any_trunc = any(
                (m[0] in calib.cameras) and self._is_det_truncated(m[2], calib.cameras[m[0]])
                for m in matches
            )
            fov_partial = (len(matched_cams) >= 2) or any_trunc or (max_in_fov_n < int(0.75 * len(clean_idx)))

            cam_obs = [(m[0], m[2]) for m in matches]
            clusters.append(
                _CandidateCluster(
                    cls_type=win_cls,
                    score2d=score2d,
                    point_indices=clean_idx,
                    cam_obs=cam_obs,
                    primary_cam=primary_cam,
                    comp_id=int(cid),
                    fov_partial=fov_partial,
                    lidar_first=True,
                    trailer_conf=max((float(m[2].confidence) for m in matches if m[2].cls_type == "trailer"), default=0.0),
                )
            )
            claimed_lidar_mask[clean_idx] = True
            claimed_comp_ids.add(int(cid))
            for cam_name, _di, det, n_hits, _cc, det_share, _biou, n_det_pts in matches:
                if det_share >= 0.30 or n_hits >= int(0.40 * n_det_pts):
                    covered_det_ids.add((cam_name, id(det)))

        return clusters, claimed_lidar_mask, covered_det_ids, claimed_comp_ids

    def _extract_sparse_vehicle_clusters(
        self,
        non_ground_pts: np.ndarray,
        calib: NuScenesFrameCalib,
        veh_by_cam: Dict[str, List[Tuple[int, Det2D, bool]]],
        proj_cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]],
        vru_claimed_by_cam: Dict[str, List[Tuple[Det2D, np.ndarray, float]]],
        claimed_lidar_mask: np.ndarray,
        covered_det_ids: set[Tuple[str, int]],
        pt_to_comp: Optional[np.ndarray] = None,
        comp_to_indices: Optional[Dict[int, np.ndarray]] = None,
    ) -> List[_CandidateCluster]:
        """Branch A2: Camera-frustum fallback for sparse/distant or unmerged vehicles."""
        clusters: List[_CandidateCluster] = []
        use_masks = set(self.config.use_mask_classes)

        for cam_name, veh_dets in veh_by_cam.items():
            cam = calib.cameras.get(cam_name)
            if cam is None or not veh_dets or cam_name not in proj_cache:
                continue
            pts_2d, depth_z, in_fov = proj_cache[cam_name]
            vru_claimed = vru_claimed_by_cam.get(cam_name, [])

            for _det_idx, det, is_low_seg in veh_dets:
                if (cam_name, id(det)) in covered_det_ids:
                    continue
                cls_type = det.cls_type
                clusterer = self._clusterer_for_class(cls_type)
                seg_mask = (
                    self._rasterize_det_mask(det, cam.width, cam.height)
                    if cls_type in use_masks
                    else None
                )
                f_mask = clusterer.extract_frustum_mask(
                    pts_2d,
                    in_fov,
                    np.asarray(det.box2d, dtype=np.float64),
                    seg_mask_2d=seg_mask,
                    use_mask=(seg_mask is not None),
                )
                f_mask[claimed_lidar_mask] = False
                if vru_claimed:
                    for v_det, v_idx, v_depth in vru_claimed:
                        if _bbox_iou_xyxy(det.box2d, v_det.box2d) > 0.02:
                            cur_idx = np.where(f_mask)[0]
                            remaining = np.setdiff1d(cur_idx, v_idx, assume_unique=False)
                            if len(remaining) >= 4:
                                rem_depth = float(np.median(depth_z[remaining]))
                                if rem_depth > v_depth + 1.0:
                                    f_mask[v_idx] = False

                idx_all = np.where(f_mask)[0]
                if len(idx_all) < self._min_pts_for_class(cls_type):
                    continue
                if len(idx_all) >= clusterer.min_samples or self.config.enable_adaptive_frustum_grow:
                    lbl_ov = self._adaptive_grow_labels(
                        cls_type, non_ground_pts[idx_all], pts_2d[idx_all], det.box2d
                    )
                    res = clusterer.cluster_and_select_foreground(
                        non_ground_pts[idx_all],
                        pts_2d[idx_all],
                        np.asarray(det.box2d, dtype=np.float64),
                        labels_override=lbl_ov,
                    )
                    if res.selected_cluster_id != -1 and len(res.cluster_labels) == len(idx_all):
                        chosen_idx = idx_all[res.cluster_labels == res.selected_cluster_id]
                    else:
                        chosen_idx = idx_all
                else:
                    chosen_idx = idx_all

                if len(chosen_idx) >= self._min_pts_for_class(cls_type):
                    if is_low_seg and pt_to_comp is not None and comp_to_indices is not None:
                        cids = pt_to_comp[chosen_idx]
                        valid_cids = cids[cids >= 0]
                        if len(valid_cids) == 0:
                            continue
                        u_c, u_n = np.unique(valid_cids, return_counts=True)
                        top_cid = int(u_c[int(np.argmax(u_n))])
                        if len(comp_to_indices.get(top_cid, ())) < 80:
                            continue
                    clusters.append(
                        _CandidateCluster(
                            cls_type=cls_type,
                            score2d=det.confidence,
                            point_indices=chosen_idx,
                            cam_obs=[(cam_name, det)],
                            primary_cam=cam_name,
                        )
                    )

        return clusters

    def _merge_cross_camera_clusters(
        self,
        clusters: List[_CandidateCluster],
        non_ground_pts: np.ndarray,
        calib: Optional[NuScenesFrameCalib] = None,
        pt_to_comp: Optional[np.ndarray] = None,
        comp_to_indices: Optional[Dict[int, np.ndarray]] = None,
        claimed_comp_ids: Optional[set[int]] = None,
    ) -> List[_CandidateCluster]:
        """Step 4: Merge detections of the same physical object across cameras & components."""
        if not clusters:
            return clusters

        lidar_first_clusters = [c for c in clusters if c.lidar_first]
        other_clusters = [c for c in clusters if not c.lidar_first]

        if pt_to_comp is not None and other_clusters:
            skip_cids = claimed_comp_ids or set()
            for cand in other_clusters:
                if cand.cls_type in VEHICLE_CLASSES and len(cand.point_indices) > 0:
                    cids = pt_to_comp[cand.point_indices]
                    valid_cids = cids[cids >= 0]
                    if len(valid_cids) > 0:
                        u_c, u_n = np.unique(valid_cids, return_counts=True)
                        best_i_cid = int(np.argmax(u_n))
                        top_cid = int(u_c[best_i_cid])
                        if top_cid not in skip_cids and float(u_n[best_i_cid]) / float(len(cand.point_indices)) >= 0.45:
                            cand.comp_id = top_cid

        clusters_sorted = sorted(other_clusters, key=lambda c: len(c.point_indices), reverse=True)
        merged: List[_CandidateCluster] = []
        centroids: List[np.ndarray] = []
        idx_sets: List[set[int]] = []

        for cand in clusters_sorted:
            c_set = set(cand.point_indices.tolist())
            c_xy = np.median(non_ground_pts[cand.point_indices, :2], axis=0)
            dist_thr = 1.2 if cand.cls_type in VEHICLE_CLASSES else 0.70

            best_i = -1
            for i, prev in enumerate(merged):
                same_cam = cand.primary_cam == prev.primary_cam
                both_rigid_veh = (
                    cand.cls_type in VEHICLE_CLASSES and prev.cls_type in VEHICLE_CLASSES
                )
                if both_rigid_veh and cand.comp_id >= 0 and prev.comp_id == cand.comp_id:
                    best_i = i
                    break

                inter_n = len(c_set & idx_sets[i])
                min_n = max(1, min(len(c_set), len(idx_sets[i])))
                pts_overlap = inter_n / float(min_n)

                if same_cam:
                    if both_rigid_veh and pts_overlap >= 0.35:
                        best_i = i
                        break
                    continue

                if prev.cls_type != cand.cls_type:
                    if both_rigid_veh and pts_overlap >= 0.40:
                        best_i = i
                        break
                    continue

                xy_d = float(np.linalg.norm(c_xy - centroids[i]))
                if pts_overlap >= 0.25 or xy_d <= dist_thr:
                    best_i = i
                    break

            if best_i >= 0:
                target = merged[best_i]
                union_idx = np.unique(np.concatenate([target.point_indices, cand.point_indices]))
                target.point_indices = union_idx
                target.cam_obs.extend(cand.cam_obs)
                if target.comp_id < 0 and cand.comp_id >= 0:
                    target.comp_id = cand.comp_id
                if cand.score2d > target.score2d:
                    target.score2d = cand.score2d
                    target.primary_cam = cand.primary_cam
                if cand.keypoints_2d is not None and (
                    target.keypoints_2d is None or cand.score2d >= target.score2d
                ):
                    target.keypoints_2d = cand.keypoints_2d
                idx_sets[best_i] = set(union_idx.tolist())
                centroids[best_i] = np.median(non_ground_pts[union_idx, :2], axis=0)
            else:
                merged.append(cand)
                idx_sets.append(c_set)
                centroids.append(c_xy)

        for target in merged:
            if target.cls_type not in VEHICLE_CLASSES:
                continue
            obs_cams = {cn for cn, _d in target.cam_obs}
            any_trunc = False
            if calib is not None:
                any_trunc = any(
                    self._is_det_truncated(d, calib.cameras[cn])
                    for cn, d in target.cam_obs
                    if cn in calib.cameras
                )
            if (
                target.comp_id >= 0
                and comp_to_indices is not None
                and target.comp_id in comp_to_indices
                and (
                    len(obs_cams) >= 2
                    or any_trunc
                    or target.cls_type in ("truck", "bus", "trailer", "construction_vehicle")
                )
            ):
                full_comp = comp_to_indices[target.comp_id]
                orig_n = len(target.point_indices)
                merged_comp = np.union1d(target.point_indices, full_comp)
                if len(merged_comp) > orig_n and orig_n < int(0.75 * len(merged_comp)):
                    target.fov_partial = True
                target.point_indices = merged_comp

            if len(target.cam_obs) > 1:
                has_seg = any(
                    d.branch == "seg" and d.cls_type in VEHICLE_CLASSES for _cn, d in target.cam_obs
                )
                votes: Dict[str, float] = {}
                for cn, d in target.cam_obs:
                    if has_seg and d.branch == "open_vocab":
                        continue
                    cam_obj = calib.cameras.get(cn) if calib is not None else None
                    trunc = self._is_det_truncated(d, cam_obj) if cam_obj is not None else False
                    w = (2.0 if d.branch == "seg" else 1.0) * float(d.confidence) * (
                        0.85 if trunc else 1.25
                    )
                    votes[d.cls_type] = votes.get(d.cls_type, 0.0) + w
                if votes:
                    win_cls = max(votes.items(), key=lambda kv: kv[1])[0]
                    target.cls_type = win_cls
                    win_scores = [
                        float(d.confidence) for _cn, d in target.cam_obs if d.cls_type == win_cls
                    ]
                    if win_scores:
                        target.score2d = max(win_scores)

        return lidar_first_clusters + merged

    def _couple_riders_to_bikes(
        self,
        clusters: List[_CandidateCluster],
        non_ground_pts: np.ndarray,
        calib: NuScenesFrameCalib,
    ) -> List[_CandidateCluster]:
        """Step 5: Couple riders seated on bicycles/motorcycles while keeping parked bikes."""
        if not self.config.enable_rider_coupling or not clusters:
            return clusters

        bike_indices = [i for i, c in enumerate(clusters) if c.cls_type in TWO_WHEELER_CLASSES]
        ped_indices = [i for i, c in enumerate(clusters) if c.cls_type == "pedestrian"]
        if not bike_indices or not ped_indices:
            return clusters

        absorbed_peds = set()
        for bi in bike_indices:
            bike_c = clusters[bi]
            bike_pts = non_ground_pts[bike_c.point_indices]
            best_pi = -1
            best_dist = 1e9
            for pi in ped_indices:
                if pi in absorbed_peds:
                    continue
                ped_c = clusters[pi]
                ped_pts = non_ground_pts[ped_c.point_indices]
                rider_kpts_3d = None
                if ped_c.keypoints_2d is not None and ped_c.primary_cam in calib.cameras:
                    cam = calib.cameras[ped_c.primary_cam]
                    p2d, _, _ = project_lidar_points_to_cam(ped_pts[:, :3], cam)
                    z_g = float(np.min(ped_pts[:, 2]))
                    rider_kpts_3d = self._pose_fitter.lift_keypoints_to_3d(
                        ped_c.keypoints_2d, ped_pts[:, :3], p2d, ground_z=z_g
                    )

                ok = self._pose_fitter.check_rider_bike_coupling(
                    ped_pts[:, :3],
                    bike_pts[:, :3],
                    rider_kpts_3d=rider_kpts_3d,
                    max_bev_dist=0.85,
                    min_z_diff=0.10,
                    max_z_diff=1.30,
                )
                if ok:
                    d = float(
                        np.linalg.norm(
                            np.median(ped_pts[:, :2], axis=0) - np.median(bike_pts[:, :2], axis=0)
                        )
                    )
                    if d < best_dist:
                        best_dist = d
                        best_pi = pi

            if best_pi >= 0:
                absorbed_peds.add(best_pi)
                ped_c = clusters[best_pi]
                bike_c.point_indices = np.unique(
                    np.concatenate([bike_c.point_indices, ped_c.point_indices])
                )
                bike_c.cam_obs.extend(ped_c.cam_obs)
                bike_c.keypoints_2d = ped_c.keypoints_2d
                bike_c.rider_merged = True

        return [c for i, c in enumerate(clusters) if i not in absorbed_peds]

    def _fit_oriented_box(
        self,
        cls_type: str,
        pts_xyz: np.ndarray,
        cam_obs: List[Tuple[str, Det2D]],
        calib: NuScenesFrameCalib,
        ground_est: _LocalGroundEstimator,
        keypoints_2d: Optional[np.ndarray],
        primary_cam: str,
        fov_partial: bool = False,
        lidar_first: bool = False,
        occ_by_det: Optional[Dict[Tuple[str, int], DetMaskOcclusion]] = None,
        ray_index: Optional[FrameRayIndex] = None,
    ) -> Optional[Tuple[np.ndarray, float, int, str]]:
        """Step 6: Per-class 3D box fitting + multi-camera 2D reprojection optimization."""
        prior_l, prior_w, prior_h = [float(v) for v in self.config.class_priors[cls_type]]
        lo_s, hi_s = self.config.size_bounds.get(cls_type, (0.75, 1.30))

        # Rotationally symmetric traffic cone
        if cls_type == "traffic_cone":
            med = np.median(pts_xyz[:, :2], axis=0)
            gz = ground_est.ground_z(float(med[0]), float(med[1]))
            z_top = float(np.percentile(pts_xyz[:, 2], 98)) + 0.03
            obs_span = np.ptp(pts_xyz[:, :2], axis=0)
            l_val = float(np.clip(max(float(obs_span[0]), prior_l), prior_l * lo_s, prior_l * hi_s))
            w_val = float(np.clip(max(float(obs_span[1]), prior_w), prior_w * lo_s, prior_w * hi_s))
            h_val = float(np.clip(max(z_top - gz, prior_h * 0.85), prior_h * lo_s, prior_h * hi_s))
            box7 = np.array([med[0], med[1], gz + 0.5 * h_val, l_val, w_val, h_val, 0.0], dtype=np.float64)
            best_iou = max(
                (compute_box_reprojection_iou(box7, calib.cameras[cn], d.box2d) for cn, d in cam_obs if cn in calib.cameras),
                default=0.0,
            )
            return box7, best_iou, 0, "cone_centroid"

        # Barrier: nuScenes GT encodes thickness along local X (l ~ 0.62) and barrier length along local Y (w ~ 2.07).
        if cls_type == "barrier":
            pts_xy = pts_xyz[:, :2].astype(np.float64)
            pca_yaw = self._lshape_fitter.estimate_yaw_pca(pts_xy)
            best_score = -1e9
            best_box: Optional[np.ndarray] = None
            med = np.median(pts_xy, axis=0)
            gz = ground_est.ground_z(float(med[0]), float(med[1]))
            z_top = float(np.percentile(pts_xyz[:, 2], 98)) + 0.03
            h_val = float(np.clip(max(z_top - gz, prior_h * 0.85), prior_h * 0.75, prior_h * 1.25))

            for base_y in (wrap_angle(pca_yaw + math.pi / 2.0), wrap_angle(pca_yaw - math.pi / 2.0)):
                yaw = base_y
                c, s = math.cos(-yaw), math.sin(-yaw)
                R = np.array([[c, -s], [s, c]], dtype=np.float64)
                pr = pts_xy @ R.T
                mn, mx = np.percentile(pr, 4, axis=0), np.percentile(pr, 96, axis=0)
                obs_l = float(mx[0] - mn[0])
                obs_w = float(mx[1] - mn[1])
                c_xy = ((mn + mx) * 0.5) @ R
                if self.config.barrier_size_mode == "fit":
                    cand_l = float(np.clip(0.5 * obs_l + 0.5 * prior_l, 0.35, max(0.85, prior_l * 1.35)))
                    cand_w = float(np.clip(max(obs_w, 1.20), max(0.95, prior_w * 0.70), prior_w * hi_s))
                else:
                    cand_l = prior_l
                    cand_w = float(np.clip(obs_w, prior_w, prior_w * hi_s))
                    if self.config.barrier_size_mode == "prior_shift":
                        # The scan sees the face toward the sensor: push the centre back by the unseen thickness.
                        ex = np.array([math.cos(yaw), math.sin(yaw)], dtype=np.float64)
                        away = 1.0 if float(c_xy @ ex) >= 0.0 else -1.0
                        c_xy = c_xy + away * ex * 0.5 * max(0.0, prior_l - obs_l)
                trial = np.array([c_xy[0], c_xy[1], gz + 0.5 * h_val, cand_l, cand_w, h_val, yaw], dtype=np.float64)
                iou = max(
                    (compute_box_reprojection_iou(trial, calib.cameras[cn], d.box2d) for cn, d in cam_obs if cn in calib.cameras),
                    default=0.0,
                )
                score = iou + (0.25 if obs_w >= obs_l else -0.25)
                if score > best_score:
                    best_score = score
                    best_box = trial
            if best_box is None:
                return None
            best_iou = max(
                (compute_box_reprojection_iou(best_box, calib.cameras[cn], d.box2d) for cn, d in cam_obs if cn in calib.cameras),
                default=0.0,
            )
            return best_box, best_iou, 0, "barrier_pca"

        # Pedestrian (+ rider-free VRU with pose branch)
        if cls_type == "pedestrian":
            med = np.median(pts_xyz[:, :2], axis=0)
            gz = ground_est.ground_z(float(med[0]), float(med[1]))
            cam = calib.cameras.get(primary_cam)
            if self.config.enable_pose_branch and cam is not None and len(pts_xyz) >= 3:
                pts_2d_p, _, _ = project_lidar_points_to_cam(pts_xyz[:, :3], cam)
                pose_res = self._pose_fitter.fit_3d_box_detailed(
                    points_3d=pts_xyz[:, :3],
                    kpts_2d=keypoints_2d,
                    points_2d_proj=pts_2d_p,
                    ground_z=gz,
                    obj_type="Pedestrian",
                    enable_anti_flip=self.config.enable_anti_flip,
                    enable_ground_snap=True,
                )
                box7 = pose_res.box_3d.astype(np.float64)
                box7[3] = float(np.clip(box7[3], prior_l * lo_s, prior_l * hi_s))
                box7[4] = float(np.clip(box7[4], prior_w * lo_s, prior_w * hi_s))
                box7[5] = float(np.clip(box7[5], prior_h * lo_s, prior_h * hi_s))
                box7[2] = gz + 0.5 * box7[5]
                yaw_source = pose_res.yaw_source
                if self.config.vru_heading_mode == "simplified":
                    yaw_source = self._apply_simplified_heading(box7, keypoints_2d, cam, pts_xyz, pts_2d_p)
                best_iou = max(
                    (compute_box_reprojection_iou(box7, calib.cameras[cn], d.box2d) for cn, d in cam_obs if cn in calib.cameras),
                    default=0.0,
                )
                return box7, best_iou, pose_res.valid_keypoints_count, yaw_source

        # Vehicles & two-wheelers: voxelized L-shape / PCA + multi-cam 2D reprojection optimization
        pts_xy = pts_xyz[:, :2].astype(np.float64)
        use_vox = cls_type in VEHICLE_CLASSES and len(pts_xyz) >= 35
        vox_xy = (
            _voxelize_bev_xy(pts_xy, res=self.config.lidar_first_voxel_res_m)
            if use_vox
            else pts_xy
        )
        base_yaw = self._lshape_fitter.estimate_yaw_l_shape(vox_xy)
        pca_yaw = self._lshape_fitter.estimate_yaw_pca(vox_xy)
        med = np.median(vox_xy, axis=0)
        ray_yaw = math.atan2(float(med[1]), float(med[0]))
        ego_yaw = math.atan2(float(calib.ego_forward_xy[1]), float(calib.ego_forward_xy[0]))

        gz = ground_est.ground_z(float(med[0]), float(med[1]))
        z_pct = 99.0 if (cls_type in VEHICLE_CLASSES and len(pts_xyz) >= 40) else 98.0
        z_top = float(np.percentile(pts_xyz[:, 2], z_pct)) + 0.04
        final_h = float(np.clip(max(z_top - gz, prior_h * 0.85), prior_h * lo_s, prior_h * hi_s))
        center_z = gz + 0.5 * final_h

        seeds = [
            base_yaw,
            base_yaw + math.pi / 2.0,
            pca_yaw,
            pca_yaw + math.pi / 2.0,
            ray_yaw,
            ray_yaw + math.pi / 2.0,
            ego_yaw,
            ego_yaw + math.pi / 2.0,
        ]
        # Only need unique angles within [0, pi) initially; 180-deg flip is resolved in Step 8/9
        cand_yaws_set = set()
        for sd in seeds:
            for d_deg in (-18, -10, -5, 0, 5, 10, 18):
                a = wrap_angle(sd + math.radians(d_deg))
                if a < 0:
                    a += math.pi
                cand_yaws_set.add(round(a, 3))

        valid_cams = [(cn, det, calib.cameras[cn]) for cn, det in cam_obs if cn in calib.cameras]
        cam_trunc = [self._is_det_truncated(det_obj, cam_obj) for _cn, det_obj, cam_obj in valid_cams]
        all_trunc = bool(valid_cams) and all(cam_trunc)
        cam_weights = np.array([0.15 if t else 1.0 for t in cam_trunc], dtype=np.float64)
        # Untruncated 2D boxes show the object's whole extent; they may shorten a prior-floored length.
        size_cams = (
            [(det_o, cam_o) for (_cn, det_o, cam_o), t in zip(valid_cams, cam_trunc) if not t]
            if cls_type in self.config.camera_size_classes
            else []
        )

        best_score = -1e9
        best_box: Optional[np.ndarray] = None
        best_iou = 0.0

        sparse = len(pts_xyz) < 12
        # Read by extract_frame_candidates: the tracker trusts a camera-shortened length only among frames whose
        # length the camera could check (a bus leaving the image edge cannot say it is long).
        self._fit_size_checked = bool(size_cams) and not sparse
        heavy_cls = cls_type in ("truck", "bus", "trailer", "construction_vehicle")
        dense_large = heavy_cls and len(pts_xyz) >= 40
        dense_lf = lidar_first and len(pts_xyz) >= int(self.config.lidar_first_dense_pts)

        # Estimate major LiDAR span along PCA axis for heavy-vehicle LiDAR-dominant detection
        major_span_lidar = 0.0
        if heavy_cls and len(vox_xy) >= 6:
            c_m = vox_xy - np.mean(vox_xy, axis=0)
            _ev, evec = np.linalg.eigh(np.cov(c_m, rowvar=False))
            r_m = c_m @ evec
            major_span_lidar = float(np.max(np.percentile(r_m, 99, axis=0) - np.percentile(r_m, 1, axis=0)))

        if dense_lf and (
            all_trunc or fov_partial or len(valid_cams) >= 2 or (heavy_cls and major_span_lidar >= 6.0)
        ):
            reproj_w, inlier_w, close_w, lshape_w, area_pen = 0.12, 0.65, 0.35, 0.12, 0.04
            yaw_source = "lidar_first_lshape"
        elif dense_lf:
            reproj_w, inlier_w, close_w, lshape_w, area_pen = 0.55, 0.45, 0.30, 0.08, 0.03
            yaw_source = "lidar_first_reproj"
        elif (all_trunc or fov_partial) and dense_large:
            reproj_w, inlier_w, close_w, lshape_w, area_pen = 0.15, 0.60, 0.25, 0.15, 0.02
            yaw_source = "l_shape_reproj"
        else:
            reproj_w = self.config.reproj_refine_weight
            inlier_w = self.config.inlier_refine_weight
            close_w = 0.15
            lshape_w = 0.05
            area_pen = 0.0
            yaw_source = "l_shape_reproj"

        # Precompute FGR Stage II left/right frustum BEV lines once for the best untruncated, unoccluded camera
        fgr_lines: Optional[Tuple[Tuple[np.ndarray, float], Tuple[np.ndarray, float]]] = None
        if self.config.enable_fgr_ray_proposal and cls_type in VEHICLE_CLASSES and valid_cams:
            best_cam_area = -1.0
            for (cn, det_o, cam_o), is_tr in zip(valid_cams, cam_trunc):
                if is_tr:
                    continue
                occ_e = occ_by_det.get((cn, id(det_o))) if occ_by_det else None
                if occ_e is not None and occ_e.edge_occ_ratio >= 0.25:
                    continue
                bx = det_o.box2d
                area_2d = max(0.0, float(bx[2] - bx[0])) * max(0.0, float(bx[3] - bx[1]))
                if area_2d > best_cam_area:
                    best_cam_area = area_2d
                    fgr_lines = frustum_side_lines_bev(cam_o.K, cam_o.T_lidar_to_cam, bx, center_z)

        use_occ_dice = bool(
            self.config.enable_occlusion_mask_dice
            and occ_by_det
            and cls_type in self.config.occlusion_dice_classes
        )
        dice_blend = float(np.clip(self.config.occlusion_mask_dice_blend, 0.0, 1.0))
        front_w = float(max(0.0, self.config.front_ray_weight))
        free_w = (
            float(max(0.0, self.config.free_space_ray_weight))
            if (ray_index is not None and cls_type in self.config.free_space_ray_classes)
            else 0.0
        )
        wedge_xyz = (
            slice_wedge_rays(ray_index, med, max(prior_l, prior_w) * 0.85 + 2.0)
            if (free_w > 0.0 and ray_index is not None)
            else np.empty((0, 3), dtype=np.float64)
        )

        for yaw_cand in cand_yaws_set:
            c, s = math.cos(-yaw_cand), math.sin(-yaw_cand)
            R = np.array([[c, -s], [s, c]], dtype=np.float64)
            pts_eval = vox_xy @ R.T
            if use_vox and len(vox_xy) >= 30:
                mn_x, mx_x = float(np.percentile(pts_eval[:, 0], 1)), float(np.percentile(pts_eval[:, 0], 99))
                mn_y, mx_y = float(np.percentile(pts_eval[:, 1], 2)), float(np.percentile(pts_eval[:, 1], 98))
            else:
                mn_x, mx_x = float(np.percentile(pts_eval[:, 0], 3)), float(np.percentile(pts_eval[:, 0], 97))
                mn_y, mx_y = float(np.percentile(pts_eval[:, 1], 3)), float(np.percentile(pts_eval[:, 1], 97))
            obs_l = mx_x - mn_x
            obs_w = mx_y - mn_y

            l_upper_bound = prior_l * hi_s
            w_upper_bound = prior_w * hi_s
            if sparse:
                cand_l = float(np.clip(0.35 * obs_l + 0.65 * prior_l, prior_l * lo_s, prior_l * hi_s))
                cand_w = float(np.clip(0.35 * obs_w + 0.65 * prior_w, prior_w * lo_s, prior_w * hi_s))
            elif dense_large:
                if cls_type in self.config.dense_large_length_classes:
                    l_upper_bound = max(prior_l * hi_s, min(14.5, obs_l * 1.05))
                w_upper_bound = min(3.35, max(prior_w * hi_s, obs_w * 1.02))
                cand_l = float(np.clip(max(obs_l, prior_l * 0.90), prior_l * lo_s, l_upper_bound))
                cand_w = float(np.clip(max(obs_w, prior_w * 0.88), prior_w * lo_s, w_upper_bound))
            else:
                cand_l = float(np.clip(max(obs_l, prior_l * 0.90), prior_l * lo_s, prior_l * hi_s))
                cand_w = float(np.clip(max(obs_w, prior_w * 0.90), prior_w * lo_s, prior_w * hi_s))

            if size_cams and not sparse and obs_l < cand_l - 0.5:
                alt_l = float(max(obs_l, prior_l * lo_s))

                def _cam_iou(length: float) -> float:
                    cx_l = mn_x + 0.5 * length if abs(mn_x) < abs(mx_x) else mx_x - 0.5 * length
                    c_l = np.array([cx_l, 0.5 * (mn_y + mx_y)], dtype=np.float64) @ R
                    t = np.array([c_l[0], c_l[1], center_z, length, cand_w, final_h, yaw_cand], dtype=np.float64)
                    return float(np.mean([compute_box_reprojection_iou(t, cam_o, det_o.box2d) for det_o, cam_o in size_cams]))

                if _cam_iou(alt_l) >= _cam_iou(cand_l) + float(self.config.camera_size_margin):
                    cand_l = alt_l

            # Sensor origin is at (0,0), so anchor the face closer to origin
            near_x = mn_x + 0.5 * cand_l if abs(mn_x) < abs(mx_x) else mx_x - 0.5 * cand_l
            mid_x = 0.5 * (mn_x + mx_x)
            near_y = mn_y + 0.5 * cand_w if abs(mn_y) < abs(mx_y) else mx_y - 0.5 * cand_w
            mid_y = 0.5 * (mn_y + mx_y)

            x_cands = (near_x, mid_x) if sparse else (near_x, 0.5 * (near_x + mid_x), mid_x)
            y_cands = (near_y, mid_y) if sparse else (near_y, 0.5 * (near_y + mid_y), mid_y)
            box_cands: List[Tuple[float, float, float, float]] = [
                (cx_r, cy_r, cand_l, cand_w) for cx_r in x_cands for cy_r in y_cands
            ]
            if fgr_lines is not None:
                fgr_prop = propose_fgr_frustum_box_rot(
                    pts_eval,
                    R,
                    mn_x,
                    mx_x,
                    mn_y,
                    mx_y,
                    fgr_lines[0],
                    fgr_lines[1],
                    l_range=(prior_l * lo_s, l_upper_bound),
                    w_range=(prior_w * lo_s, w_upper_bound),
                )
                if fgr_prop is not None:
                    box_cands.append(fgr_prop)

            for cx_r, cy_r, box_l, box_w in box_cands:
                c_xy = np.array([cx_r, cy_r], dtype=np.float64) @ R
                trial = np.array([c_xy[0], c_xy[1], center_z, box_l, box_w, final_h, yaw_cand], dtype=np.float64)
                if valid_cams:
                    if use_occ_dice:
                        corners = _box_corners_3d(trial)
                        cam_scores: List[float] = []
                        gate_scores: List[float] = []
                        for cn, det_obj, cam_obj in valid_cams:
                            biou = compute_box_reprojection_iou(trial, cam_obj, det_obj.box2d)
                            occ_e = occ_by_det.get((cn, id(det_obj))) if occ_by_det else None
                            if occ_e is not None:
                                mdice = compute_occluded_mask_dice(
                                    corners, cam_obj.K, cam_obj.T_lidar_to_cam, occ_e
                                )
                                if occ_e.edge_occ_ratio >= 0.15:
                                    cam_scores.append(mdice)
                                else:
                                    cam_scores.append((1.0 - dice_blend) * biou + dice_blend * mdice)
                                gate_scores.append(max(biou, mdice))
                            else:
                                cam_scores.append(biou)
                                gate_scores.append(biou)
                        weighted_iou = float(np.average(cam_scores, weights=cam_weights))
                        max_iou = float(np.max(gate_scores))
                    else:
                        ious = [
                            compute_box_reprojection_iou(trial, cam_obj, det_obj.box2d)
                            for _cn, det_obj, cam_obj in valid_cams
                        ]
                        weighted_iou = float(np.average(ious, weights=cam_weights))
                        max_iou = float(np.max(ious))
                else:
                    weighted_iou = 0.0
                    max_iou = 0.0

                in_x = np.abs(pts_eval[:, 0] - cx_r) <= (box_l * 0.53)
                in_y = np.abs(pts_eval[:, 1] - cy_r) <= (box_w * 0.53)
                inlier_ratio = float(np.mean(in_x & in_y))
                closeness = _lshape_closeness_score(pts_eval, cx_r, cy_r, box_l, box_w)
                front_ray = (
                    front_surface_ray_score(pts_eval, cx_r, cy_r, box_l, box_w)
                    if front_w > 0.0
                    else 0.0
                )
                free_pen = (
                    free_space_ray_penalty(trial, wedge_xyz)
                    if (free_w > 0.0 and len(wedge_xyz) > 0)
                    else 0.0
                )
                ang_lshape = abs(math.sin(2.0 * (yaw_cand - base_yaw)))
                area_ratio = (box_l * box_w) / max(1.0, prior_l * prior_w)

                score = (
                    reproj_w * weighted_iou
                    + inlier_w * inlier_ratio
                    + close_w * closeness
                    + front_w * front_ray
                    - free_w * free_pen
                    - lshape_w * ang_lshape
                    - area_pen * area_ratio
                )
                if score > best_score:
                    best_score = score
                    best_box = trial
                    best_iou = max_iou

        if best_box is None:
            return None

        # Check pose override if a rider was coupled onto a motorcycle/bicycle
        valid_kpts = 0
        if (
            cls_type in TWO_WHEELER_CLASSES
            and keypoints_2d is not None
            and primary_cam in calib.cameras
            and self.config.enable_pose_branch
        ):
            pts_2d_b, _, _ = project_lidar_points_to_cam(pts_xyz[:, :3], calib.cameras[primary_cam])
            pose_res = self._pose_fitter.fit_3d_box_detailed(
                points_3d=pts_xyz[:, :3],
                kpts_2d=keypoints_2d,
                points_2d_proj=pts_2d_b,
                ground_z=gz,
                obj_type="Cyclist",
                enable_anti_flip=self.config.enable_anti_flip,
                enable_ground_snap=True,
            )
            valid_kpts = pose_res.valid_keypoints_count
            if self.config.vru_heading_mode == "simplified":
                simple_src = self._apply_simplified_heading(
                    best_box, keypoints_2d, calib.cameras[primary_cam], pts_xyz, pts_2d_b
                )
                if simple_src != "vru_none":
                    yaw_source = simple_src
            elif valid_kpts >= 4:
                best_box[6] = float(pose_res.box_3d[6])
                yaw_source = pose_res.yaw_source

        return best_box, best_iou, valid_kpts, yaw_source

    @staticmethod
    def _apply_simplified_heading(
        box7: np.ndarray,
        keypoints_2d: Optional[np.ndarray],
        cam: NuScenesCameraCalib,
        pts_xyz: np.ndarray,
        pts_2d: np.ndarray,
    ) -> str:
        """Mentor's simplified VRU heading: set ``box7`` yaw from pose when it can decide.

        Returns the yaw source (``vru_pose3d_near`` / ``vru_pose2d_ray``), or ``vru_none``
        when the pose cannot decide; the yaw is then left as fitted and tracking or the
        reviewer settles it.
        """
        res = simplified_vru_heading(
            keypoints_2d, cam.T_lidar_to_cam, pts_xyz[:, :3], pts_2d, (float(box7[0]), float(box7[1]))
        )
        if res.yaw is None:
            return "vru_none"
        box7[6] = float(res.yaw)
        return f"vru_{res.source}"

    def _split_articulated(
        self, box7: np.ndarray, pts_xyz: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, int, int]:
        """Split one box over a tractor and its trailer (heading already decided) into a truck box at the front and
        a trailer box hitched behind it. Returns (truck box7, trailer box7, truck points, trailer points)."""
        yaw = float(box7[6])
        u = np.array([math.cos(yaw), math.sin(yaw)], dtype=np.float64)
        length = float(box7[3])
        front = np.asarray(box7[:2], dtype=np.float64) + 0.5 * length * u
        bottom = float(box7[2]) - 0.5 * float(box7[5])
        hitch = float(self.config.articulated_hitch_m)
        truck_l = min(float(self.config.class_priors["truck"][0]), length - 1.0)
        tl, tw, th = (float(v) for v in self.config.class_priors["trailer"])
        trailer_l = max(tl, length - truck_l + hitch)
        truck = np.array(box7, dtype=np.float64)
        truck[:2] = front - 0.5 * truck_l * u
        truck[3] = truck_l
        trailer_front = front - (truck_l - hitch) * u
        c_tr = trailer_front - 0.5 * trailer_l * u
        trailer = np.array([c_tr[0], c_tr[1], bottom + 0.5 * th, trailer_l, tw, th, yaw], dtype=np.float64)
        along = (np.asarray(pts_xyz[:, :2], dtype=np.float64) - front) @ u   # 0 at the front, negative behind
        n_truck = int(np.count_nonzero(along >= -truck_l))
        n_trailer = int(np.count_nonzero(along < -(truck_l - hitch)))
        return truck, trailer, n_truck, n_trailer

    @staticmethod
    def _rays_through_trailer_space(
        trailer7: np.ndarray, truck_box7: np.ndarray, cluster_xyz: np.ndarray, frame_xyz: np.ndarray
    ) -> int:
        """Scan points beyond ``trailer7`` whose ray from the LiDAR crosses the trailer box behind the cluster's rear
        end, at body height (1 m above the bottom to 0.3 m under the cluster's 95th-percentile top). Each one saw
        through the space the trailer would fill."""
        if len(cluster_xyz) == 0 or len(frame_xyz) == 0:
            return 0
        yaw = float(truck_box7[6])
        u = np.array([math.cos(yaw), math.sin(yaw)], dtype=np.float64)
        v = np.array([-u[1], u[0]], dtype=np.float64)
        front = np.asarray(truck_box7[:2], dtype=np.float64) + 0.5 * float(truck_box7[3]) * u
        bottom = float(truck_box7[2]) - 0.5 * float(truck_box7[5])
        rear_end = float(-np.min((np.asarray(cluster_xyz[:, :2], dtype=np.float64) - front) @ u))
        top = float(np.percentile(np.asarray(cluster_xyz[:, 2], dtype=np.float64) - bottom, 95)) - 0.3
        if top <= 1.0:
            return 0
        c = np.asarray(trailer7[:2], dtype=np.float64)
        half_l, half_w = 0.5 * float(trailer7[3]), 0.5 * float(trailer7[4])
        pts = np.asarray(frame_xyz[:, :3], dtype=np.float64)
        r = np.hypot(pts[:, 0], pts[:, 1])
        near = max(float(np.linalg.norm(c)) - math.hypot(half_l, half_w), 0.5)
        pts = pts[r > near]
        if len(pts) == 0:
            return 0
        # Only rays whose bearing falls inside the box's bearing span can cross it.
        corners = np.array([c + sx * half_l * u + sy * half_w * v for sx in (-1, 1) for sy in (-1, 1)])
        ang_c = np.arctan2(corners[:, 1], corners[:, 0])
        ref = math.atan2(c[1], c[0])
        rel_c = (ang_c - ref + np.pi) % (2 * np.pi) - np.pi
        rel_p = (np.arctan2(pts[:, 1], pts[:, 0]) - ref + np.pi) % (2 * np.pi) - np.pi
        pts = pts[(rel_p >= rel_c.min()) & (rel_p <= rel_c.max())]
        if len(pts) == 0:
            return 0
        ts = np.linspace(0.05, 1.0, 40)
        samp = pts[:, None, :2] * ts[None, :, None]
        d = samp - c
        inside = (np.abs(d @ u) <= half_l) & (np.abs(d @ v) <= half_w)
        along = (samp - front) @ u
        h = pts[:, None, 2] * ts[None, :] - bottom
        hit = inside & (along < -rear_end - 0.5) & (h > 1.0) & (h < top)
        return int(np.count_nonzero(hit.any(axis=1)))

    def _disambiguate_heading_ego_frame(
        self,
        yaw: float,
        center_xy: np.ndarray,
        pts_xyz: np.ndarray,
        calib: NuScenesFrameCalib,
    ) -> float:
        """Step 8: Traffic-flow + bumper density 180-degree heading disambiguation in LIDAR_TOP."""
        fwd_x, fwd_y = calib.ego_forward_xy
        e_fwd = np.array([fwd_x, fwd_y], dtype=np.float64)
        e_yaw = math.atan2(fwd_y, fwd_x)
        # Right-hand vector perpendicular to ego_forward
        e_right = np.array([fwd_y, -fwd_x], dtype=np.float64)

        left_hand_traffic = "singapore" in calib.location.lower()
        lateral_right = float(np.dot(center_xy[:2], e_right))
        u_yaw = np.array([math.cos(yaw), math.sin(yaw)], dtype=np.float64)

        # If aligned with ego travel axis (within ~50 deg), apply lane-direction rule
        if abs(float(np.dot(u_yaw, e_fwd))) >= 0.64:
            margin = self.config.lane_same_dir_margin_m
            if left_hand_traffic:
                # LHT (Singapore): left lane moves WITH ego, right lane moves OPPOSITE ego
                same_dir = lateral_right <= (0.0 if margin is None else float(margin))
            else:
                # RHT (Boston / default): right lane moves WITH ego, left lane moves OPPOSITE ego
                same_dir = lateral_right >= -(1.5 if margin is None else float(margin))
            desired = e_fwd if same_dir else -e_fwd
            if float(np.dot(u_yaw, desired)) < 0.0:
                yaw = wrap_angle(yaw + math.pi)
            return yaw

        if self.config.cross_heading_rule == "face_sensor":
            # Cross-street vehicle: point the front at the LiDAR (at the origin).
            if float(np.dot(center_xy[:2], u_yaw)) > 0.0:
                yaw = wrap_angle(yaw + math.pi)
            return yaw

        # Cross-street vehicle: check LiDAR bumper reflection balance along candidate heading
        pts_rot = pts_xyz[:, :2] @ u_yaw
        med_proj = float(np.median(pts_rot))
        # Front hood/engine typically leaves longer sparse slope than flat rear trunk facing sensor
        pos_span = float(np.percentile(pts_rot, 95)) - med_proj
        neg_span = med_proj - float(np.percentile(pts_rot, 5))
        if abs(pos_span - neg_span) > 0.35 and pos_span < neg_span:
            yaw = wrap_angle(yaw + math.pi)
        return yaw

    def _update_global_track(
        self,
        frame_idx: int,
        cls_type: str,
        box7: np.ndarray,
        calib: NuScenesFrameCalib,
    ) -> Tuple[int, np.ndarray]:
        """Step 9: Global-frame EKF/EMA tracking + dynamic velocity & static anti-flip lock."""
        if not self.config.enable_temporal_tracking or calib.T_lidar_to_global is None:
            tid = self._next_track_id
            self._next_track_id += 1
            return tid, box7

        T_l2g = np.asarray(calib.T_lidar_to_global, dtype=np.float64)
        T_g2l = np.linalg.inv(T_l2g)
        c_g = (T_l2g @ np.array([box7[0], box7[1], box7[2], 1.0], dtype=np.float64))[:3]
        h_l = np.array([math.cos(box7[6]), math.sin(box7[6]), 0.0], dtype=np.float64)
        h_g = (T_l2g[:3, :3] @ h_l)[:2]
        h_norm = float(np.linalg.norm(h_g))
        if h_norm > 1e-6:
            h_g /= h_norm

        best_tid = -1
        best_dist = self.config.track_match_dist_m
        for tid, tr in self._tracks.items():
            if tr.cls_type != cls_type:
                continue
            if frame_idx - tr.last_frame_idx > 4 or frame_idx <= tr.last_frame_idx:
                continue
            d = float(np.linalg.norm(c_g[:2] - tr.pos_global[:2]))
            if d < best_dist:
                best_dist = d
                best_tid = tid

        if best_tid < 0:
            tid = self._next_track_id
            self._next_track_id += 1
            self._tracks[tid] = _GlobalTrackState(
                track_id=tid,
                cls_type=cls_type,
                pos_global=c_g,
                heading_global=h_g,
                size_lwh=box7[3:6].copy(),
                vel_global=np.zeros(2, dtype=np.float64),
                last_timestamp=int(calib.timestamp),
                last_frame_idx=frame_idx,
            )
            return tid, box7

        tr = self._tracks[best_tid]
        dt_us = max(1, int(calib.timestamp) - int(tr.last_timestamp))
        dt = dt_us * 1e-6 if calib.timestamp > 0 and tr.last_timestamp > 0 else 0.5 * max(
            1, frame_idx - tr.last_frame_idx
        )
        dt = float(np.clip(dt, 0.1, 3.0))
        v_inst = (c_g[:2] - tr.pos_global[:2]) / dt
        v_sm = 0.65 * v_inst + 0.35 * tr.vel_global
        speed = float(np.linalg.norm(v_sm))

        # Heading anti-flip: lock dynamic objects along velocity, static objects to prior heading
        if cls_type != "traffic_cone":
            if speed >= 0.55 and cls_type in VEHICLE_CLASSES + TWO_WHEELER_CLASSES + ("pedestrian",):
                if float(np.dot(h_g, v_sm)) < 0.0:
                    h_g = -h_g
                if cls_type in VEHICLE_CLASSES:
                    v_unit = v_sm / speed
                    if abs(float(np.dot(h_g, v_unit))) > 0.70:
                        h_blended = 0.70 * h_g + 0.30 * v_unit
                        h_g = h_blended / max(1e-6, float(np.linalg.norm(h_blended)))
            elif self.config.enable_anti_flip:
                if cls_type == "barrier":
                    if float(np.dot(h_g, tr.heading_global)) < 0.0:
                        h_g = -h_g
                elif float(np.dot(h_g, tr.heading_global)) < 0.0:
                    h_g = -h_g

            h_back_l = T_g2l[:3, :3] @ np.array([h_g[0], h_g[1], 0.0], dtype=np.float64)
            box7[6] = wrap_angle(math.atan2(float(h_back_l[1]), float(h_back_l[0])))

        alpha = float(np.clip(self.config.track_ema_alpha, 0.2, 1.0))
        sm_size = alpha * box7[3:6] + (1.0 - alpha) * tr.size_lwh
        box7[3:6] = sm_size

        tr.pos_global = c_g
        tr.heading_global = h_g
        tr.size_lwh = sm_size
        tr.vel_global = v_sm
        tr.last_timestamp = int(calib.timestamp)
        tr.last_frame_idx = frame_idx
        tr.age += 1
        return best_tid, box7

    def _sparse_lidar_anchor_fallback(
        self,
        non_ground_pts: np.ndarray,
        dets_by_cam: Dict[str, List[Det2D]],
        calib: NuScenesFrameCalib,
        ground_est: _LocalGroundEstimator,
        proj_cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]],
        covered_items: List[Tuple[str, np.ndarray]],
        global_conf_floor: float,
    ) -> List[Tuple[str, np.ndarray, float, str, float, int, int, str]]:
        """Step 6b: Anchor sparse 1-6 pt 2D detections directly to real LiDAR depth before monocular fallback.

        Distant cars, pedestrians, and traffic cones frequently receive only 1-2 non-ground LiDAR returns
        (below DBSCAN min_cluster_pts) yet have strong 2D detections + segmentation masks. Anchoring a
        prior-sized cuboid directly to those LiDAR returns with directional surface-to-centre ray projection
        preserves centimetre-level depth accuracy instead of dropping the object or falling back to
        error-prone monocular ground-ray estimation.
        """
        if not self.config.enable_sparse_lidar_anchor or len(non_ground_pts) == 0:
            return []
        max_pts = max(1, int(self.config.sparse_anchor_max_pts))
        min_conf = float(self.config.sparse_anchor_min_conf)
        exclude = {str(c).strip().lower() for c in self.config.sparse_anchor_exclude_classes}
        veh_gate = float(self.config.sparse_anchor_veh_gate)
        small_gate = float(self.config.sparse_anchor_small_gate)
        score_scale = float(self.config.sparse_anchor_score_scale)
        use_masks = set(self.config.use_mask_classes)

        local_covered = list(covered_items)
        results: List[Tuple[str, np.ndarray, float, str, float, int, int, str]] = []

        for cam_name, dets in dets_by_cam.items():
            cam = calib.cameras.get(cam_name)
            if cam is None or not dets or cam_name not in proj_cache:
                continue
            pts_2d, _depth_z, in_fov = proj_cache[cam_name]
            for det in dets:
                cls_type = det.cls_type
                if cls_type in exclude or cls_type not in self.config.class_priors:
                    continue
                cls_thr = max(
                    float(global_conf_floor),
                    float(self.config.conf_thresholds.get(cls_type, 0.20)),
                    min_conf,
                )
                if float(det.confidence) < cls_thr:
                    continue
                is_trunc = self._is_det_truncated(det, cam)
                cov_thr = 0.10 if is_trunc else 0.25
                if any(
                    compute_box_reprojection_iou(cbox, cam, det.box2d) >= cov_thr
                    for _ccls, cbox in local_covered
                ):
                    continue

                x1, y1, x2, y2 = [float(v) for v in det.box2d]
                seg_m = self._rasterize_det_mask(det, cam.width, cam.height) if cls_type in use_masks else None
                if seg_m is not None:
                    sub = np.where(
                        in_fov
                        & (pts_2d[:, 0] >= x1)
                        & (pts_2d[:, 0] <= x2)
                        & (pts_2d[:, 1] >= y1)
                        & (pts_2d[:, 1] <= y2)
                    )[0]
                    if len(sub) > 0:
                        ui = np.clip(np.round(pts_2d[sub, 0]).astype(np.int32), 0, cam.width - 1)
                        vi = np.clip(np.round(pts_2d[sub, 1]).astype(np.int32), 0, cam.height - 1)
                        idx = sub[seg_m[vi, ui]]
                    else:
                        idx = sub
                else:
                    mx, my = 0.12 * (x2 - x1), 0.10 * (y2 - y1)
                    idx = np.where(
                        in_fov
                        & (pts_2d[:, 0] >= x1 + mx)
                        & (pts_2d[:, 0] <= x2 - mx)
                        & (pts_2d[:, 1] >= y1 + my)
                        & (pts_2d[:, 1] <= y2 - my)
                    )[0]
                if len(idx) == 0 or len(idx) > max_pts:
                    continue

                pts_c = non_ground_pts[idx, :3]
                pl, pw, ph = [float(v) for v in self.config.class_priors[cls_type]]
                max_r = CLASS_MAX_RANGE_M.get(cls_type, 45.0)
                valid_pts: List[Tuple[float, np.ndarray]] = []
                for p in pts_c:
                    r = math.hypot(float(p[0]), float(p[1]))
                    if 2.0 <= r <= max_r:
                        h_rel = float(p[2]) - ground_est.ground_z(float(p[0]), float(p[1]))
                        if 0.05 <= h_rel <= ph + 0.70:
                            valid_pts.append((r, p))
                if not valid_pts:
                    continue

                valid_pts.sort(key=lambda t: t[0])
                use_p = np.median([t[1] for t in valid_pts[:2]], axis=0)
                gz = ground_est.ground_z(float(use_p[0]), float(use_p[1]))
                r_xy_p = math.hypot(float(use_p[0]), float(use_p[1]))
                if r_xy_p < 1.0:
                    continue
                u_ray = np.array([float(use_p[0]) / r_xy_p, float(use_p[1]) / r_xy_p], dtype=np.float64)
                ego_yaw = math.atan2(calib.ego_forward_xy[1], calib.ego_forward_xy[0])

                if cls_type in VEHICLE_CLASSES:
                    best_b: Optional[np.ndarray] = None
                    best_iou = -1.0
                    for cand_y in (ego_yaw, wrap_angle(ego_yaw + math.pi / 2.0)):
                        u_y = np.array([math.cos(cand_y), math.sin(cand_y)], dtype=np.float64)
                        v_y = np.array([-u_y[1], u_y[0]], dtype=np.float64)
                        push = 0.45 * (pl * float(u_ray @ u_y) ** 2 + pw * float(u_ray @ v_y) ** 2)
                        b = np.array(
                            [
                                float(use_p[0]) + push * float(u_ray[0]),
                                float(use_p[1]) + push * float(u_ray[1]),
                                gz + 0.5 * ph,
                                pl,
                                pw,
                                ph,
                                cand_y,
                            ],
                            dtype=np.float64,
                        )
                        iou = compute_box_reprojection_iou(b, cam, det.box2d)
                        if iou > best_iou:
                            best_iou = iou
                            best_b = b
                    if best_b is None or best_iou < veh_gate:
                        continue
                    best_b[6] = self._disambiguate_heading_ego_frame(float(best_b[6]), best_b[:2], pts_c, calib)
                    box7, iou = best_b, best_iou
                else:
                    if cls_type == "pedestrian":
                        push, yaw = 0.15 * pw, wrap_angle(math.atan2(float(u_ray[1]), float(u_ray[0])))
                    elif cls_type == "traffic_cone":
                        push, yaw = 0.15 * pl, 0.0
                    elif cls_type == "barrier":
                        push, yaw = 0.35 * pl, wrap_angle(math.atan2(float(u_ray[1]), float(u_ray[0])))
                    else:
                        push, yaw = 0.30 * pw, ego_yaw
                    box7 = np.array(
                        [
                            float(use_p[0]) + push * float(u_ray[0]),
                            float(use_p[1]) + push * float(u_ray[1]),
                            gz + 0.5 * ph,
                            pl,
                            pw,
                            ph,
                            yaw,
                        ],
                        dtype=np.float64,
                    )
                    iou = compute_box_reprojection_iou(box7, cam, det.box2d)
                    if iou < small_gate:
                        continue

                if math.hypot(float(box7[0]), float(box7[1])) > max_r:
                    continue
                local_covered.append((cls_type, box7))
                results.append(
                    (
                        cls_type,
                        box7,
                        float(det.confidence) * score_scale,
                        cam_name,
                        float(iou),
                        len(valid_pts),
                        0,
                        "lidar_sparse_prior",
                    )
                )
        return results

    def _monocular_fallback(
        self,
        dets_by_cam: Dict[str, List[Det2D]],
        calib: NuScenesFrameCalib,
        ground_est: _LocalGroundEstimator,
        covered_items: List[Tuple[str, np.ndarray]],
        global_conf_floor: float,
        skip_det_ids: Optional[set[Tuple[str, int]]] = None,
    ) -> List[Tuple[str, np.ndarray, float, str, float, int, str]]:
        """Step 7: Ground-ray backprojection for sparse-LiDAR high-conf 2D detections."""
        if not self.config.enable_monocular_fallback:
            return []
        mono_results: List[Tuple[str, np.ndarray, float, str, float, int, str]] = []
        min_conf = max(float(global_conf_floor), float(self.config.monocular_min_conf))

        for cam_name, dets in dets_by_cam.items():
            cam = calib.cameras.get(cam_name)
            if cam is None or not dets:
                continue
            K_inv = np.linalg.inv(cam.K)
            T_c2l = np.linalg.inv(cam.T_lidar_to_cam)
            cam_origin_l = T_c2l[:3, 3]

            for det in dets:
                if skip_det_ids and (cam_name, id(det)) in skip_det_ids:
                    continue
                if det.confidence < min_conf:
                    continue
                x1, y1, x2, y2 = det.box2d
                if (x2 - x1) < 12.0 or (y2 - y1) < 14.0:
                    continue

                # Skip if any LiDAR-backed prediction already covers this 2D box (including truncated borders)
                already_covered = False
                is_trunc = self._is_det_truncated(det, cam)
                for _ccls, cbox in covered_items:
                    riou = compute_box_reprojection_iou(cbox, cam, det.box2d)
                    if riou >= 0.28 or (is_trunc and riou >= 0.10):
                        already_covered = True
                        break
                if already_covered:
                    continue

                # Cast ray from bottom-center pixel onto ground plane
                u_bc = 0.5 * (x1 + x2)
                v_bc = min(float(cam.height - 2), y2)
                ray_c = K_inv @ np.array([u_bc, v_bc, 1.0], dtype=np.float64)
                ray_l = T_c2l[:3, :3] @ ray_c
                if abs(ray_l[2]) < 1e-4 or ray_l[2] >= -1e-3:
                    continue

                # 2-iteration intersection with local ground grid
                z_g = -calib.lidar_height
                hit_xy = None
                for _ in range(2):
                    t = (z_g - float(cam_origin_l[2])) / float(ray_l[2])
                    if t <= 1.0:
                        hit_xy = None
                        break
                    pt = cam_origin_l + t * ray_l
                    dist = math.hypot(float(pt[0]), float(pt[1]))
                    max_r = CLASS_MAX_RANGE_M.get(det.cls_type, 45.0)
                    if dist < 2.0 or dist > max_r:
                        hit_xy = None
                        break
                    z_g = ground_est.ground_z(float(pt[0]), float(pt[1]))
                    hit_xy = pt[:2]
                if hit_xy is None:
                    continue

                pl, pw, ph = [float(v) for v in self.config.class_priors[det.cls_type]]
                ray_xy = ray_l[:2]
                rn = float(np.linalg.norm(ray_xy))
                if rn < 1e-6:
                    continue
                ray_unit = ray_xy / rn
                # Push center half a dimension deeper along viewing ray from front bottom edge
                depth_offset = 0.45 * min(pl, pw) if det.cls_type in VEHICLE_CLASSES else 0.35 * pw
                cx, cy = hit_xy[0] + depth_offset * ray_unit[0], hit_xy[1] + depth_offset * ray_unit[1]
                cz = z_g + 0.5 * ph

                ego_yaw = math.atan2(calib.ego_forward_xy[1], calib.ego_forward_xy[0])
                yaw = ego_yaw if det.cls_type in VEHICLE_CLASSES else wrap_angle(math.atan2(ray_unit[1], ray_unit[0]))
                box7 = np.array([cx, cy, cz, pl, pw, ph, yaw], dtype=np.float64)
                box7[6] = self._disambiguate_heading_ego_frame(yaw, box7[:2], np.zeros((2, 3)), calib)
                iou = compute_box_reprojection_iou(box7, cam, det.box2d)
                if iou < 0.08:
                    continue

                mono_results.append(
                    (
                        det.cls_type,
                        box7,
                        float(det.confidence * 0.55),
                        cam_name,
                        iou,
                        0,
                        "monocular_ground_ray",
                    )
                )
        return mono_results

    def extract_frame_candidates(
        self,
        points: np.ndarray,
        calib: NuScenesFrameCalib,
        dets_by_cam: Dict[str, List[Det2D]],
        *,
        global_confidence_floor: float = 0.0,
    ) -> List[FrameCandidate3D]:
        """Run Steps 1-8 + LQS + strict physical non-overlap NMS for one frame."""
        if points is None or len(points) == 0:
            return []

        # Step 1: Ego-vehicle radius & far-outlier exclusion
        r_xy = np.hypot(points[:, 0], points[:, 1])
        keep_pts = (
            (r_xy >= self.config.ego_exclusion_radius_m)
            & (np.abs(points[:, 0]) <= 60.0)
            & (np.abs(points[:, 1]) <= 60.0)
        )
        pts_clean = points[keep_pts]
        if len(pts_clean) < 10:
            return []

        # Step 2: 360-deg RANSAC + local 4m ground grid
        ground_est, ground_mask = self._fit_ground(pts_clean, calib.lidar_height)
        non_ground_pts = pts_clean[~ground_mask]
        if len(non_ground_pts) < 5:
            return []
        # Points of merged sweeps carry their age in a 5th column: which ones are the keyframe's own scan.
        is_key: Optional[np.ndarray] = (
            non_ground_pts[:, 4] <= 1e-3 if non_ground_pts.ndim == 2 and non_ground_pts.shape[1] >= 5 else None
        )
        # The keyframe's own scan (ground included), for free-space checks.
        frame_key_xyz = (
            pts_clean[pts_clean[:, 4] <= 1e-3, :3] if pts_clean.ndim == 2 and pts_clean.shape[1] >= 5 else pts_clean[:, :3]
        )

        # Step 2b: Global 360-deg rigid-vehicle connected components across camera seams
        pt_to_comp, comp_to_indices = self._extract_global_vehicle_components(
            non_ground_pts, ground_est
        )

        # Step 2c (Package C, optional): Batched Frustum-PointNet 3D head
        fpn_items, fpn_solved_det_ids = self._run_frustum_pointnet_branch(
            pts_clean, calib, ground_est, dets_by_cam, global_confidence_floor
        )
        if fpn_solved_det_ids and str(self.config.frustum_pointnet_mode).strip().lower() == "replace":
            geo_dets_by_cam = {
                cn: [d for d in dlist if (cn, id(d)) not in fpn_solved_det_ids]
                for cn, dlist in dets_by_cam.items()
            }
        else:
            geo_dets_by_cam = dets_by_cam

        # Step 3a: Precompute 6-camera projections & partition 2D detections
        proj_cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for cam_name, dets in geo_dets_by_cam.items():
            cam = calib.cameras.get(cam_name)
            if cam is not None and dets:
                proj_cache[cam_name] = project_lidar_points_to_cam(non_ground_pts[:, :3], cam)
        vru_by_cam, veh_by_cam = self._collect_valid_dets(geo_dets_by_cam, global_confidence_floor)

        # Step 3b (Branch B): Camera-first VRU & barrier extraction (marks pedestrian points first). People and
        # bikes move, so older sweeps would smear them: this branch sees the keyframe scan only.
        vru_proj = (
            proj_cache if is_key is None
            else {cn: (p2d, dz, fov & is_key) for cn, (p2d, dz, fov) in proj_cache.items()}
        )
        vru_clusters, vru_claimed_by_cam, ped_claimed_mask = self._extract_vru_and_barrier_clusters(
            non_ground_pts, calib, vru_by_cam, vru_proj
        )

        # Step 3c (Branch A1): LiDAR-first rigid vehicles from 360-deg 3D components -> 6-camera consensus
        lf_clusters, claimed_lidar_mask, covered_det_ids, claimed_comp_ids = (
            self._extract_lidar_first_vehicles(
                non_ground_pts,
                calib,
                ground_est,
                veh_by_cam,
                proj_cache,
                comp_to_indices,
                ped_claimed_mask,
            )
        )

        # Step 3d (Branch A2): Sparse/unclaimed vehicle frustum fallback
        sparse_veh_clusters = self._extract_sparse_vehicle_clusters(
            non_ground_pts,
            calib,
            veh_by_cam,
            proj_cache,
            vru_claimed_by_cam,
            claimed_lidar_mask,
            covered_det_ids,
            pt_to_comp=pt_to_comp,
            comp_to_indices=comp_to_indices,
        )

        # Step 4: Cross-camera + component-based merging (preserving LiDAR-first vehicles intact)
        merged_clusters = self._merge_cross_camera_clusters(
            lf_clusters + vru_clusters + sparse_veh_clusters,
            non_ground_pts,
            calib=calib,
            pt_to_comp=pt_to_comp,
            comp_to_indices=comp_to_indices,
            claimed_comp_ids=claimed_comp_ids,
        )

        # Step 5: 3D rider-bike coupling
        coupled_clusters = self._couple_riders_to_bikes(merged_clusters, non_ground_pts, calib)

        # Step 6: Per-class 3D fitting + 2D-3D consistency gate
        occ_by_det: Optional[Dict[Tuple[str, int], DetMaskOcclusion]] = (
            self._build_frame_occlusion_maps(calib, vru_by_cam, veh_by_cam, proj_cache)
            if (self.config.enable_occlusion_mask_dice or self.config.enable_fgr_ray_proposal)
            else None
        )
        ray_index: Optional[FrameRayIndex] = (
            build_frame_ray_index(frame_key_xyz)
            if float(self.config.free_space_ray_weight) > 0.0
            else None
        )
        fitted_items: List[Tuple[str, np.ndarray, float, str, float, int, int, str, bool, bool]] = list(fpn_items)
        covered_for_mono: List[Tuple[str, np.ndarray]] = [(it[0], it[1]) for it in fpn_items]
        for cl in coupled_clusters:
            pts_c = non_ground_pts[cl.point_indices]
            self._fit_size_checked = False
            fit_out = self._fit_oriented_box(
                cl.cls_type,
                pts_c[:, :3],
                cl.cam_obs,
                calib,
                ground_est,
                cl.keypoints_2d,
                cl.primary_cam,
                fov_partial=cl.fov_partial,
                lidar_first=cl.lidar_first,
                occ_by_det=occ_by_det,
                ray_index=ray_index,
            )
            if fit_out is None:
                continue
            box7, best_iou, valid_kpts, yaw_source = fit_out
            size_checked = bool(self._fit_size_checked)
            # Single-scan points from here on (gates, LQS, tracker).
            if is_key is not None:
                n_pts = int(np.count_nonzero(is_key[cl.point_indices]))
                if n_pts < int(self.config.sweep_min_key_pts):
                    continue      # only older sweeps: the trail of a moving object, or nothing the keyframe sees
            else:
                n_pts = len(pts_c)

            if math.hypot(float(box7[0]), float(box7[1])) > CLASS_MAX_RANGE_M.get(cl.cls_type, 50.0):
                continue

            gate = (
                self.config.reproj_iou_gate_vehicle
                if cl.cls_type in VEHICLE_CLASSES
                else self.config.reproj_iou_gate_other
            )
            all_trunc_obs = bool(cl.cam_obs) and all(
                (cn in calib.cameras) and self._is_det_truncated(d, calib.cameras[cn])
                for cn, d in cl.cam_obs
            )
            if (
                cl.cls_type in VEHICLE_CLASSES
                and cl.cls_type != "trailer"
                and n_pts >= 40
                and (all_trunc_obs or cl.fov_partial or len(cl.cam_obs) >= 2)
            ):
                gate = min(gate, 0.05)
            if best_iou < gate:
                continue

            gz_center = ground_est.ground_z(float(box7[0]), float(box7[1]))
            if float(np.median(pts_c[:, 2])) - gz_center > 3.2 and cl.cls_type not in (
                "bus",
                "truck",
                "trailer",
                "construction_vehicle",
            ):
                continue

            if cl.cls_type in VEHICLE_CLASSES and int(self.config.min_vehicle_pts) > 0 and n_pts < int(self.config.min_vehicle_pts):
                continue
            if cl.cls_type == "trailer" and n_pts < int(self.config.trailer_min_pts):
                continue
            if (
                float(self.config.overhead_ratio) > 0.0
                and (
                    (cl.cls_type in VEHICLE_CLASSES and not cl.lidar_first)
                    or cl.cls_type in self.config.overhead_extra_classes
                )
                and n_pts <= int(self.config.overhead_max_pts)
            ):
                roof_z = float(box7[2]) + 0.5 * float(box7[5])
                n_wall = _wall_over_cluster(pts_c[:, :3], points[:, :3], roof_z, float(self.config.overhead_gap_m))
                if n_wall >= max(3, float(self.config.overhead_ratio) * len(pts_c)):
                    # The box stands against a wall that carries on above it. Keep the 2D detection covered, or
                    # the monocular fallback would put the box back with no points at all.
                    covered_for_mono.append((cl.cls_type, box7))
                    continue

            if cl.cls_type in ("car", "truck", "bus") and n_pts < 10:
                obs_span = np.ptp(pts_c[:, :2], axis=0)
                if float(np.max(obs_span)) < 0.90 and best_iou < 0.28:
                    continue

            if cl.cls_type in VEHICLE_CLASSES or (
                cl.cls_type in TWO_WHEELER_CLASSES and not cl.rider_merged
            ):
                box7[6] = self._disambiguate_heading_ego_frame(
                    float(box7[6]), box7[:2], pts_c[:, :3], calib
                )

            if (
                cl.cls_type == "truck"
                and cl.trailer_conf > 0.0
                and float(self.config.articulated_min_len_m) > 0.0
                and float(box7[3]) >= float(self.config.articulated_min_len_m)
            ):
                key_pts = pts_c[is_key[cl.point_indices], :3] if is_key is not None else pts_c[:, :3]
                truck7, trailer7, n_truck, n_trailer = self._split_articulated(box7, key_pts)
                max_free = int(self.config.articulated_max_free_rays)
                rigid = False
                if max_free > 0:
                    world_xy = None
                    if calib.T_lidar_to_global is not None:
                        T_l2g = np.asarray(calib.T_lidar_to_global, dtype=np.float64)
                        world_xy = (T_l2g @ np.array([box7[0], box7[1], box7[2], 1.0]))[:2]
                    rigid = world_xy is not None and any(
                        float(np.linalg.norm(world_xy - w)) < 3.0 for w in self._rigid_trucks_world
                    )
                    if not rigid and self._rays_through_trailer_space(trailer7, box7, key_pts, frame_key_xyz) > max_free:
                        rigid = True
                        if world_xy is not None:
                            self._rigid_trucks_world.append(world_xy)
                if not rigid:
                    box7, n_pts = truck7, n_truck
                    covered_for_mono.append(("trailer", trailer7))
                    fitted_items.append(
                        ("trailer", trailer7, float(cl.trailer_conf), cl.primary_cam, float(best_iou), n_trailer,
                         0, yaw_source, False, False)
                    )

            covered_for_mono.append((cl.cls_type, box7))
            fitted_items.append(
                (
                    cl.cls_type,
                    box7,
                    float(cl.score2d),
                    cl.primary_cam,
                    float(best_iou),
                    n_pts,
                    valid_kpts,
                    yaw_source,
                    False,
                    size_checked,
                )
            )

        # Step 6b: Sparse 1-6 pt LiDAR-anchored prior recovery (before monocular fallback)
        if self.config.enable_sparse_lidar_anchor:
            sparse_items = self._sparse_lidar_anchor_fallback(
                non_ground_pts,
                dets_by_cam,
                calib,
                ground_est,
                proj_cache,
                covered_for_mono,
                global_confidence_floor,
            )
            for cls_type, box7, score2d, cam_name, iou, n_pts, valid_kpts, y_src in sparse_items:
                if cls_type in VEHICLE_CLASSES and int(self.config.min_vehicle_pts) > 0 and n_pts < int(self.config.min_vehicle_pts):
                    continue
                covered_for_mono.append((cls_type, box7))
                fitted_items.append(
                    (cls_type, box7, score2d, cam_name, iou, n_pts, valid_kpts, y_src, False, False)
                )

        # Step 7: Monocular fallback for unmatched high-conf 2D detections
        skip_for_mono = set(covered_det_ids) | fpn_solved_det_ids
        mono_items = self._monocular_fallback(
            dets_by_cam,
            calib,
            ground_est,
            covered_for_mono,
            global_confidence_floor,
            skip_det_ids=skip_for_mono,
        )
        for cls_type, box7, score2d, cam_name, iou, valid_kpts, y_src in mono_items:
            if cls_type in VEHICLE_CLASSES and int(self.config.min_vehicle_pts) > 0:
                continue
            if cls_type == "trailer" and int(self.config.trailer_min_pts) > 0:
                continue      # no LiDAR points at all
            fitted_items.append((cls_type, box7, score2d, cam_name, iou, 0, valid_kpts, y_src, True, False))

        # Score & apply strict non-overlap NMS
        cands: List[FrameCandidate3D] = []
        for cls_type, box7, score2d, cam_name, best_iou, n_pts, valid_kpts, y_src, is_mono, size_checked in fitted_items:
            lqs_cls = "Car" if cls_type in VEHICLE_CLASSES + ("barrier",) else "Pedestrian"
            lqs_res = self._lqs_scorer.evaluate(
                cls_type=lqs_cls,
                num_cluster_points=max(1, n_pts),
                valid_keypoints_3d=valid_kpts,
                yaw_source=y_src,
                reproj_iou_2d=best_iou,
            )
            fused_conf = float(np.clip(0.62 * score2d + 0.38 * lqs_res.lqs_score, 0.01, 0.99))
            branch_attr = "B_pose_guided" if cls_type in VRU_CLASSES else "A_vehicle_lshape"
            cands.append(
                FrameCandidate3D(
                    cls_type=cls_type,
                    box7=box7,
                    score2d=score2d,
                    fused_conf=fused_conf,
                    reproj_iou=best_iou,
                    num_pts=n_pts,
                    valid_kpts=valid_kpts,
                    yaw_source=y_src,
                    flag_color=lqs_res.flag_color,
                    branch_attr=branch_attr,
                    camera=cam_name,
                    is_monocular=is_mono,
                    camera_size_checked=size_checked,
                )
            )

        kept_cands, _ = apply_strict_non_overlap_nms(cands, config=self.config)
        return kept_cands

    def process_sequence(
        self,
        frames_data: List[Tuple[int, np.ndarray, NuScenesFrameCalib, Dict[str, List[Det2D]]]],
        *,
        global_confidence_floor: float = 0.0,
    ) -> Dict[int, List[CuboidPrediction3D]]:
        """Process a temporal nuScenes sequence with global Hungarian + RTS + yaw lock."""
        if not frames_data:
            return {}
        self._rigid_trucks_world = []
        if not self.config.enable_sequence_tracking:
            self.reset()
            return {
                fidx: self.process(
                    fidx, pts, calib, dets, global_confidence_floor=global_confidence_floor
                )
                for fidx, pts, calib, dets in frames_data
            }

        seq_records: List[Tuple[int, NuScenesFrameCalib, List[FrameCandidate3D]]] = []
        for fidx, pts, calib, dets in frames_data:
            cands = self.extract_frame_candidates(
                pts, calib, dets, global_confidence_floor=global_confidence_floor
            )
            seq_records.append((fidx, calib, cands))

        tracker = NuScenesGlobalTracker(self.config)
        return tracker.refine_sequence(seq_records)

    def process(
        self,
        frame_idx: int,
        points: np.ndarray,
        calib: NuScenesFrameCalib,
        dets_by_cam: Dict[str, List[Det2D]],
        *,
        global_confidence_floor: float = 0.0,
    ) -> List[CuboidPrediction3D]:
        """Run single-frame nuScenes inference + incremental tracking."""
        kept = self.extract_frame_candidates(
            points, calib, dets_by_cam, global_confidence_floor=global_confidence_floor
        )
        out: List[CuboidPrediction3D] = []
        for cand in kept:
            tid, box7_tracked = self._update_global_track(
                frame_idx, cand.cls_type, cand.box7.copy(), calib
            )
            flag_cvat = {"GREEN": "OK", "YELLOW": "REVIEW", "RED": "POOR"}.get(
                cand.flag_color, "REVIEW"
            )
            box7_list = [float(v) for v in box7_tracked[:7]]
            out.append(
                CuboidPrediction3D(
                    cls_type=cand.cls_type,
                    cuboid_points=box7_to_cvat_cuboid16(box7_list),
                    heading_points=(
                        box7_to_heading_cuboid16(box7_list)
                        if self.config.include_heading_pointer
                        else None
                    ),
                    confidence=round(float(cand.fused_conf), 4),
                    track_id=tid,
                    occluded=False,  # visibility is set by annotators, not by QC flags
                    attributes={
                        "lqs_flag": flag_cvat,
                        "lqs_score": f"{float(cand.fused_conf):.2f}",
                        "branch": cand.branch_attr,
                        "camera": cand.camera,
                    },
                )
            )
        return out
