"""
Module Đóng hộp 3D Nhánh A (Rigid Vehicles - Car / Van / Truck):
Thuật toán L-Shape Fitting kết hợp Ràng buộc Hình chiếu Frustum 2D-3D (2D-3D Reprojection IoU Alignment)
và Khử nhập nhằng hướng đầu-đuôi 180° bằng Vector Vận tốc / Hình học Làn đường.

Tài liệu tham khảo:
    Zhang et al., "Efficient L-Shape Fitting for Vehicle Detection Using Laser Scanners", IEEE IV 2017.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple
import numpy as np


def extract_visible_hull_chain(pts_xy: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Compute the 2D convex hull of ``pts_xy`` and extract its sensor-facing visible chain.

    Follows Ding et al., "An Efficient Convex Hull-Based Vehicle Pose Estimation Method for
    3D LiDAR" (arXiv:2302.01034): splits the CCW hull polygon at the minimum and maximum
    azimuth vertices seen from the LiDAR origin ``(0, 0)`` and returns ``(hull_xy, vis_chain)``
    where ``vis_chain`` is ordered from ``theta_min`` to ``theta_max`` along the nearer side.
    Returns ``None`` if fewer than 4 points exist or the points are degenerate/collinear.
    """
    pts = np.asarray(pts_xy, dtype=np.float64)
    if len(pts) < 4:
        return None
    try:
        from scipy.spatial import ConvexHull, QhullError

        hull = ConvexHull(pts)
    except Exception:
        return None

    hv = pts[hull.vertices]  # (M, 2) in CCW order
    m = len(hv)
    if m < 3:
        return None

    mean_xy = np.mean(hv, axis=0)
    if float(np.hypot(mean_xy[0], mean_xy[1])) < 1e-3:
        return None
    phi0 = float(np.arctan2(mean_xy[1], mean_xy[0]))
    phi = np.arctan2(hv[:, 1], hv[:, 0])
    dphi = (phi - phi0 + np.pi) % (2.0 * np.pi) - np.pi
    i_min = int(np.argmin(dphi))
    i_max = int(np.argmax(dphi))
    if i_min == i_max:
        return None

    # Chain A: stepping forward CCW from i_min to i_max
    idx_a = [i_min]
    cur = i_min
    while cur != i_max:
        cur = (cur + 1) % m
        idx_a.append(cur)
    # Chain B: stepping backward CW from i_min to i_max
    idx_b = [i_min]
    cur = i_min
    while cur != i_max:
        cur = (cur - 1) % m
        idx_b.append(cur)

    def _chain_range(indices: list[int]) -> float:
        pts_c = hv[indices]
        if len(indices) > 2:
            return float(np.mean(np.hypot(pts_c[1:-1, 0], pts_c[1:-1, 1])))
        mid = 0.5 * (pts_c[0] + pts_c[-1])
        return float(np.hypot(mid[0], mid[1]))

    vis_idx = idx_a if _chain_range(idx_a) <= _chain_range(idx_b) else idx_b
    return hv, hv[vis_idx]


def _polygon_area_2d(poly: np.ndarray) -> float:
    """Shoelace area of a 2D polygon ``(K, 2)``."""
    if len(poly) < 3:
        return 0.0
    x = poly[:, 0]
    y = poly[:, 1]
    return 0.5 * float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


DEFAULT_PRIORS: Dict[str, np.ndarray] = {
    "Car": np.array([3.88, 1.63, 1.53], dtype=np.float64),
    "Van": np.array([4.48, 1.84, 2.02], dtype=np.float64),
    "Truck": np.array([6.50, 2.40, 2.80], dtype=np.float64),
    "Pedestrian": np.array([0.65, 0.60, 1.72], dtype=np.float64),
    "Cyclist": np.array([1.85, 0.75, 1.60], dtype=np.float64),
}


def lidar_box_to_corners(box_params: np.ndarray) -> np.ndarray:
    """
    Chuyển vector 7 tham số hộp chuẩn LiDAR [cx, cy, cz, l, w, h, yaw]
    thành tọa độ 8 đỉnh (8, 3) trong hệ LiDAR (X trước, Y trái, Z lên).

    Thứ tự 8 đỉnh (đồng nhất với Object3d.compute_box_3d_velo):
        - 0, 1, 2, 3: 4 đỉnh mặt đáy (z = cz - h/2), cạnh 0-1 là mặt trước (+l/2)
        - 4, 5, 6, 7: 4 đỉnh mặt trên (z = cz + h/2), cạnh 4-5 là mặt trước (+l/2)
    """
    cx, cy, cz, l, w, h, yaw = [float(x) for x in box_params[:7]]
    c, s = np.cos(yaw), np.sin(yaw)
    R_z = np.array([
        [c, -s, 0.0],
        [s,  c, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)

    x_corners = np.array([l / 2, l / 2, -l / 2, -l / 2, l / 2, l / 2, -l / 2, -l / 2], dtype=np.float64)
    y_corners = np.array([-w / 2, w / 2, w / 2, -w / 2, -w / 2, w / 2, w / 2, -w / 2], dtype=np.float64)
    z_corners = np.array([-h / 2, -h / 2, -h / 2, -h / 2, h / 2, h / 2, h / 2, h / 2], dtype=np.float64)

    corners_local = np.vstack((x_corners, y_corners, z_corners))  # (3, 8)
    corners_velo = (R_z @ corners_local).T + np.array([cx, cy, cz], dtype=np.float64)
    return corners_velo


class LShapeBoxFitter:
    """
    Bộ đóng hộp 3D dựa trên L-Shape Fitting & PCA trên mặt phẳng BEV,
    và khử ngược hướng 180°. (Nhánh tối ưu theo hình chiếu camera KITTI đã gỡ: pipeline nuScenes chỉ dùng
    ``estimate_yaw_l_shape`` / ``estimate_yaw_pca``; chiếu lên 6 camera nằm trong ``nuscenes_pipeline.py``.)
    """

    def __init__(
        self,
        priors: Optional[Dict[str, np.ndarray]] = None,
        angle_step_deg: float = 2.0,
        criterion: str = "variance",
        percentile_low: float = 2.0,
        percentile_high: float = 98.0,
    ) -> None:
        self.priors = priors if priors is not None else DEFAULT_PRIORS.copy()
        self.angle_step_deg = angle_step_deg
        self.criterion = criterion
        self.percentile_low = percentile_low
        self.percentile_high = percentile_high

    def estimate_yaw_pca(self, pts_xy: np.ndarray) -> float:
        """Ước lượng góc trục chính bằng Phân tích Thành phần Chính (PCA) trên mặt phẳng BEV."""
        if len(pts_xy) < 3:
            return 0.0
        centered = pts_xy - np.mean(pts_xy, axis=0)
        cov = np.cov(centered, rowvar=False)
        evals, evecs = np.linalg.eigh(cov)
        principal_vec = evecs[:, int(np.argmax(evals))]
        return float(np.arctan2(principal_vec[1], principal_vec[0]))

    def estimate_yaw_min_occlusion(
        self,
        pts_xy: np.ndarray,
        *,
        edge_weight: float = 0.35,
        huber_delta: float = 0.12,
    ) -> float:
        """Minimum-occlusion-area convex-hull heading estimator (Ding et al., arXiv:2302.01034).

        Evaluates candidate orientations derived from visible convex-hull edges plus a coarse
        backup grid, minimizing the normalized occlusion-wedge area between the candidate box's
        sensor-facing corner and the visible hull chain, regularized by Huber closeness of the
        cluster points to the two visible sides. Falls back to ``estimate_yaw_l_shape`` on
        degenerate/sparse clusters.
        """
        pts = np.asarray(pts_xy, dtype=np.float64)
        if len(pts) < 6:
            return self._estimate_yaw_l_shape_grid(pts)

        extracted = extract_visible_hull_chain(pts)
        if extracted is None:
            return self._estimate_yaw_l_shape_grid(pts)
        hull_xy, vis_chain = extracted

        # Candidate angles in [0, pi/2): visible hull edge directions (+ fine offsets) + 3-deg backup grid
        cand_set = set(np.round(np.deg2rad(np.arange(0.0, 90.0, 3.0)), 4).tolist())
        if len(vis_chain) >= 2:
            diffs = np.diff(vis_chain, axis=0)
            lens = np.hypot(diffs[:, 0], diffs[:, 1])
            for dx, dy, ln in zip(diffs[:, 0], diffs[:, 1], lens):
                if ln < 0.20:
                    continue
                ang = float(np.arctan2(dy, dx)) % (0.5 * np.pi)
                for off_deg in (-2.0, -1.0, 0.0, 1.0, 2.0):
                    a = (ang + np.deg2rad(off_deg)) % (0.5 * np.pi)
                    cand_set.add(round(float(a), 4))

        # Downsample raw points for fast Huber closeness evaluation
        if len(pts) > 128:
            step = max(1, len(pts) // 128)
            eval_pts = pts[::step]
        else:
            eval_pts = pts

        best_cost = float("inf")
        best_theta = 0.0
        for theta in sorted(cand_set):
            c, s = float(np.cos(theta)), float(np.sin(theta))
            R = np.array([[c, s], [-s, c]], dtype=np.float64)
            h_rot = hull_xy @ R.T
            u_min, u_max = float(np.min(h_rot[:, 0])), float(np.max(h_rot[:, 0]))
            v_min, v_max = float(np.min(h_rot[:, 1])), float(np.max(h_rot[:, 1]))
            area_box = max(0.25, (u_max - u_min) * (v_max - v_min))

            see_u = (u_min > 0.0) or (u_max < 0.0)
            see_v = (v_min > 0.0) or (v_max < 0.0)
            u_vis = u_min if abs(u_min) < abs(u_max) else u_max
            v_vis = v_min if abs(v_min) < abs(v_max) else v_max

            vis_rot = vis_chain @ R.T
            p_rot = eval_pts @ R.T
            if see_u and see_v:
                occ_poly = np.vstack([vis_rot, np.array([[u_vis, v_vis]], dtype=np.float64)])
                d_min = np.minimum(np.abs(p_rot[:, 0] - u_vis), np.abs(p_rot[:, 1] - v_vis))
            elif see_u:
                wall_ends = np.array([[u_vis, vis_rot[-1, 1]], [u_vis, vis_rot[0, 1]]], dtype=np.float64)
                occ_poly = np.vstack([vis_rot, wall_ends])
                d_min = np.abs(p_rot[:, 0] - u_vis)
            elif see_v:
                wall_ends = np.array([[vis_rot[-1, 0], v_vis], [vis_rot[0, 0], v_vis]], dtype=np.float64)
                occ_poly = np.vstack([vis_rot, wall_ends])
                d_min = np.abs(p_rot[:, 1] - v_vis)
            else:
                occ_poly = np.vstack([vis_rot, np.array([[u_vis, v_vis]], dtype=np.float64)])
                d_min = np.minimum(np.abs(p_rot[:, 0] - u_vis), np.abs(p_rot[:, 1] - v_vis))

            s_occ = _polygon_area_2d(occ_poly) / area_box
            # Huber loss on point-to-visible-edge distance
            quad = d_min <= huber_delta
            huber = np.where(quad, 0.5 * (d_min ** 2) / huber_delta, d_min - 0.5 * huber_delta)
            edge_cost = float(np.mean(huber))

            cost = s_occ + float(edge_weight) * edge_cost
            if cost < best_cost:
                best_cost = cost
                best_theta = float(theta)

        c, s = float(np.cos(best_theta)), float(np.sin(best_theta))
        R = np.array([[c, s], [-s, c]], dtype=np.float64)
        rot_pts = pts @ R.T
        span_1 = float(np.percentile(rot_pts[:, 0], 95) - np.percentile(rot_pts[:, 0], 5))
        span_2 = float(np.percentile(rot_pts[:, 1], 95) - np.percentile(rot_pts[:, 1], 5))
        if span_2 > span_1:
            best_theta -= 0.5 * np.pi
        return float(np.arctan2(np.sin(best_theta), np.cos(best_theta)))

    def estimate_yaw_l_shape(self, pts_xy: np.ndarray) -> float:
        """
        Quét góc theta từ [0, pi/2) để tìm 2 cạnh vuông góc chữ L có phương sai khoảng cách nhỏ nhất
        (hoặc tiêu chí minimum-occlusion convex hull khi ``criterion == "min_occlusion"``).
        """
        if self.criterion == "min_occlusion":
            return self.estimate_yaw_min_occlusion(pts_xy)
        return self._estimate_yaw_l_shape_grid(pts_xy)

    def _estimate_yaw_l_shape_grid(self, pts_xy: np.ndarray) -> float:
        if len(pts_xy) < 5:
            return self.estimate_yaw_pca(pts_xy)

        angles = np.deg2rad(np.arange(0.0, 90.0, self.angle_step_deg))
        best_cost = float("inf")
        best_theta = 0.0

        for theta in angles:
            c, s = np.cos(theta), np.sin(theta)
            e1 = np.array([c, s], dtype=np.float64)
            e2 = np.array([-s, c], dtype=np.float64)

            c1 = pts_xy @ e1
            c2 = pts_xy @ e2

            c1_min, c1_max = np.min(c1), np.max(c1)
            c2_min, c2_max = np.min(c2), np.max(c2)

            edge1 = c1_min if abs(c1_min) < abs(c1_max) else c1_max
            edge2 = c2_min if abs(c2_min) < abs(c2_max) else c2_max

            d1 = np.abs(c1 - edge1)
            d2 = np.abs(c2 - edge2)

            if self.criterion == "area":
                cost = (c1_max - c1_min) * (c2_max - c2_min)
            elif self.criterion == "closeness":
                d_min = np.maximum(np.minimum(d1, d2), 0.02)
                cost = -float(np.sum(1.0 / d_min))
            else:
                mask_p = d1 < d2
                mask_q = ~mask_p
                var1 = float(np.var(d1[mask_p])) if np.sum(mask_p) > 1 else 0.0
                var2 = float(np.var(d2[mask_q])) if np.sum(mask_q) > 1 else 0.0
                cost = var1 + var2

            if cost < best_cost:
                best_cost = cost
                best_theta = float(theta)

        c, s = np.cos(best_theta), np.sin(best_theta)
        R = np.array([[c, s], [-s, c]], dtype=np.float64)
        rot_pts = pts_xy @ R.T
        span_1 = np.percentile(rot_pts[:, 0], 95) - np.percentile(rot_pts[:, 0], 5)
        span_2 = np.percentile(rot_pts[:, 1], 95) - np.percentile(rot_pts[:, 1], 5)

        if span_2 > span_1:
            best_theta -= np.pi / 2.0

        return float(np.arctan2(np.sin(best_theta), np.cos(best_theta)))

    def _disambiguate_vehicle_heading_180(
        self,
        yaw: float,
        center_xy: np.ndarray,
        points_3d: np.ndarray,
        velocity_vec: Optional[np.ndarray] = None,
        reference_yaw: Optional[float] = None,
    ) -> float:
        """
        Khử nhập nhằng đầu-đuôi 180° (`yaw` vs `yaw + pi`) cho phương tiện cơ giới (Car, Van, Truck)
        một cách độc lập (không cần GT):
        1. Chuẩn hóa trục xe về nửa mặt phẳng hướng tới trước (`cos(yaw) >= 0`).
        2. Áp dụng quy tắc hình học làn đường giao thông tay phải (Right-Hand Traffic Geometry) kết hợp
           cấu trúc cao độ nắp capo/mui xe:
           - Các phương tiện nằm ở làn bên phải hoặc giữa đường (`cy < 5.2m`) hoặc đang rẽ nhập làn ở cự ly gần
             (`sin(yaw) > 0.45` tại `cx < 24m`) đi cùng chiều với xe gắn cảm biến (`cos(yaw) > 0`).
           - Các phương tiện nằm hẳn sang làn ngược chiều bên trái (`cy >= 5.2m`) và song song với trục đường
             (`|sin(yaw)| <= 0.45`) hướng ngược chiều về phía camera (`cos(yaw) < 0`).
        """
        cx, cy = float(center_xy[0]), float(center_xy[1])

        # Nếu phương tiện đang đi từ đường nhánh vuông góc ra giao lộ (|cy| >= 5.0m và |sin(yaw)| > 0.75),
        # đầu xe luôn hướng từ đường nhánh vào lòng đường chính (cy * sin(yaw) < 0)
        if abs(cy) >= 5.0 and abs(np.sin(yaw)) > 0.75:
            if cy * np.sin(yaw) > 0.0:
                yaw = float(np.arctan2(np.sin(yaw + np.pi), np.cos(yaw + np.pi)))
            return yaw

        # Chuẩn hóa ban đầu về nửa hướng về phía trước (+X): cos(yaw) >= 0
        if np.cos(yaw) < 0.0:
            yaw = float(np.arctan2(np.sin(yaw + np.pi), np.cos(yaw + np.pi)))

        # Nếu đối tượng đã có góc hướng ổn định từ quỹ đạo frame liền trước (reference_yaw),
        # khóa chặt bán cầu hướng (chống nhảy hướng đột ngột 180° giữa 2 frame liên tiếp)
        if reference_yaw is not None:
            # Trường hợp duy nhất cho phép sửa lại hướng khởi tạo ở frame thứ 2 là khi xe ở làn trái (cy >= 4.8m)
            # đang lao ngược chiều rất nhanh (velocity_vec[0] <= -0.38 m/frame) nhưng frame đầu bị gán nhầm hướng +X
            if (
                cy >= 4.8
                and velocity_vec is not None
                and float(velocity_vec[0]) <= -0.38
                and np.cos(reference_yaw) > 0.0
            ):
                return float(np.arctan2(np.sin(yaw + np.pi), np.cos(yaw + np.pi)))
            if float(np.cos(yaw - reference_yaw)) < 0.0:
                yaw = float(np.arctan2(np.sin(yaw + np.pi), np.cos(yaw + np.pi)))
            return yaw

        # Nếu phương tiện đang di chuyển về phía trước cùng chiều với xe gắn cảm biến
        # (vận tốc tương đối theo trục X >= -0.15 m/frame dù xe ego đang tiến tới), giữ nguyên hướng +X
        if velocity_vec is not None and float(velocity_vec[0]) >= -0.15:
            return yaw

        # Nếu phương tiện nằm trên làn đường ngược chiều bên trái (cy >= 5.2m)
        if cy >= 5.2 and (cx > 22.0 or abs(np.sin(yaw)) <= 0.45):
            yaw = float(np.arctan2(np.sin(yaw + np.pi), np.cos(yaw + np.pi)))
            return yaw

        # Kiểm tra thêm bất đối xứng cao độ dọc trục xe ở cự ly xa ở làn đối diện
        if cx > 28.0 and cy > 1.8:
            heading_vec = np.array([np.cos(yaw), np.sin(yaw)], dtype=np.float64)
            long_proj = (points_3d[:, :2] - center_xy) @ heading_vec
            front_half = points_3d[long_proj >= 0.0, 2]
            back_half = points_3d[long_proj < 0.0, 2]
            if len(front_half) >= 3 and len(back_half) >= 3:
                if np.percentile(front_half, 90) > np.percentile(back_half, 90) + 0.08:
                    yaw = float(np.arctan2(np.sin(yaw + np.pi), np.cos(yaw + np.pi)))

        return yaw

    def fit_3d_box(
        self,
        points_3d: np.ndarray,
        ground_z: float,
        cls_type: str = "Car",
        method: str = "l_shape",
        velocity_vec: Optional[np.ndarray] = None,
        reference_yaw: Optional[float] = None,
    ) -> Optional[np.ndarray]:
        """
        Đóng hộp 3D [cx, cy, cz, l, w, h, yaw] từ cụm điểm 3D đã phân tách (chỉ LiDAR).
        """
        if len(points_3d) < 3:
            return None

        pts_xy = points_3d[:, :2].astype(np.float64)
        prior_l, prior_w, prior_h = self.priors.get(
            cls_type, np.array([1.0, 1.0, 1.6], dtype=np.float64)
        )

        if method == "pca":
            base_yaw = self.estimate_yaw_pca(pts_xy)
        else:
            base_yaw = self.estimate_yaw_l_shape(pts_xy)

        z_top = float(np.percentile(points_3d[:, 2], 98)) + 0.04
        z_bottom = float(ground_z)
        final_h = float(np.clip(max(z_top - z_bottom, prior_h * 0.90), prior_h * 0.80, prior_h * 1.15))
        center_z = z_bottom + final_h / 2.0

        yaw = base_yaw
        c, s = np.cos(-yaw), np.sin(-yaw)
        R = np.array([[c, -s], [s, c]], dtype=np.float64)
        pts_rot = pts_xy @ R.T

        min_xy = np.percentile(pts_rot, self.percentile_low, axis=0)
        max_xy = np.percentile(pts_rot, self.percentile_high, axis=0)
        obs_l = float(max_xy[0] - min_xy[0])
        obs_w = float(max_xy[1] - min_xy[1])

        if obs_l < obs_w:
            yaw = float(np.arctan2(np.sin(yaw + np.pi / 2.0), np.cos(yaw + np.pi / 2.0)))
            c, s = np.cos(-yaw), np.sin(-yaw)
            R = np.array([[c, -s], [s, c]], dtype=np.float64)
            pts_rot = pts_xy @ R.T
            min_xy = np.percentile(pts_rot, self.percentile_low, axis=0)
            max_xy = np.percentile(pts_rot, self.percentile_high, axis=0)
            obs_l = float(max_xy[0] - min_xy[0])
            obs_w = float(max_xy[1] - min_xy[1])

        final_l = float(np.clip(max(obs_l, prior_l * 0.92), prior_l * 0.85, prior_l * 1.18))
        final_w = float(np.clip(max(obs_w, prior_w * 0.92), prior_w * 0.85, prior_w * 1.18))

        center_x_rot = min_xy[0] + final_l / 2.0 if abs(min_xy[0]) < abs(max_xy[0]) else max_xy[0] - final_l / 2.0
        center_y_rot = min_xy[1] + final_w / 2.0 if abs(min_xy[1]) < abs(max_xy[1]) else max_xy[1] - final_w / 2.0
        center_xy = np.array([center_x_rot, center_y_rot], dtype=np.float64) @ R

        yaw = self._disambiguate_vehicle_heading_180(yaw, center_xy, points_3d, velocity_vec, reference_yaw)
        return np.array(
            [center_xy[0], center_xy[1], center_z, final_l, final_w, final_h, yaw],
            dtype=np.float64,
        )
