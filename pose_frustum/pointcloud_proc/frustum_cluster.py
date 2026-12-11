"""
Module Trích xuất Hình nón Frustum (từ 2D Box hoặc 2D SAM Mask) & Phân cụm 3D DBSCAN.

Quy trình xử lý:
1. Lọc điểm 3D rơi vào bên trong 2D Bounding Box (Baseline 1) hoặc 2D Pixel Mask (Baseline 2 / Ours).
2. Áp dụng Mask Erosion (ăn mòn nhẹ viền mask 2-3 pixels) để chống lỗi rò rỉ điểm nền ở mép vật thể.
3. Chạy thuật toán phân cụm mật độ DBSCAN trong không gian 3D để loại bỏ các cụm nhiễu nền phía sau
   (ví dụ: tách người đi bộ ở 8.5m ra khỏi chiếc ô tô bị che khuất ở 15.2m phía sau).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple
import cv2
import numpy as np
from sklearn.cluster import DBSCAN


@dataclass
class FrustumClusterResult:
    """Kết quả trích xuất Frustum và phân cụm DBSCAN cho 1 đối tượng."""
    frustum_points_3d: np.ndarray     # Toàn bộ điểm 3D trên mặt đất nằm trong Frustum (M, C)
    frustum_points_2d: np.ndarray     # Hình chiếu 2D tương ứng của các điểm trong Frustum (M, 2)
    cluster_points_3d: np.ndarray     # Cụm điểm 3D chính của đối tượng sau khi lọc DBSCAN (K, C)
    cluster_points_2d: np.ndarray     # Hình chiếu 2D của cụm điểm chính (K, 2)
    cluster_labels: np.ndarray        # Nhãn phân cụm DBSCAN của từng điểm trong Frustum (M,)
    selected_cluster_id: int          # ID của cụm được chọn (-1 nếu không tìm thấy cụm hợp lệ)


class FrustumDBSCANClusterer:
    """
    Trích xuất điểm 3D trong hình nón Frustum và lọc cụm đối tượng chính bằng DBSCAN.
    """

    def __init__(
        self,
        eps: float = 0.65,
        min_samples: int = 5,
        mask_erosion_pixels: int = 2,
    ) -> None:
        self.eps = eps
        self.min_samples = min_samples
        self.mask_erosion_pixels = mask_erosion_pixels

    def erode_mask(self, mask: np.ndarray) -> np.ndarray:
        """
        Ăn mòn nhẹ viền 2D Mask (2-3 pixels) để loại bỏ các điểm LiDAR nằm sát mép vật thể
        bị bắn trượt ra nền phía sau do sai số Calibration nhỏ.
        """
        if self.mask_erosion_pixels <= 0:
            return mask
        ksize = 2 * self.mask_erosion_pixels + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        eroded = cv2.erode(mask.astype(np.uint8), kernel, iterations=1)
        # Nếu vật thể quá nhỏ ở xa khiến ăn mòn làm mất hết mask, giữ nguyên mask gốc
        if np.sum(eroded > 0) < 12:
            return mask
        return eroded > 0

    def extract_frustum_mask(
        self,
        pts_2d: np.ndarray,
        fov_mask: np.ndarray,
        box2d: np.ndarray,
        seg_mask_2d: Optional[np.ndarray] = None,
        use_mask: bool = True,
    ) -> np.ndarray:
        """
        Tạo mặt nạ boolean chọn các điểm 3D có hình chiếu (u, v) rơi vào 2D Box hoặc 2D Segmentation Mask.
        """
        xmin, ymin, xmax, ymax = box2d[:4]
        in_box = (
            fov_mask
            & (pts_2d[:, 0] >= xmin)
            & (pts_2d[:, 0] <= xmax)
            & (pts_2d[:, 1] >= ymin)
            & (pts_2d[:, 1] <= ymax)
        )

        if not use_mask or seg_mask_2d is None:
            return in_box

        mask_to_use = self.erode_mask(seg_mask_2d)
        img_h, img_w = mask_to_use.shape[:2]

        valid_indices = np.where(in_box)[0]
        if len(valid_indices) == 0:
            return in_box

        u_int = np.clip(pts_2d[valid_indices, 0].astype(np.int32), 0, img_w - 1)
        v_int = np.clip(pts_2d[valid_indices, 1].astype(np.int32), 0, img_h - 1)
        inside_seg = mask_to_use[v_int, u_int] > 0

        # Nếu mask ăn mòn còn quá ít điểm (< 4 điểm), dùng mask gốc chưa ăn mòn
        if np.sum(inside_seg) < 4:
            inside_seg = seg_mask_2d[v_int, u_int] > 0

        final_mask = np.zeros_like(fov_mask, dtype=bool)
        final_mask[valid_indices[inside_seg]] = True
        return final_mask

    def cluster_and_select_foreground(
        self,
        frustum_pts_3d: np.ndarray,
        frustum_pts_2d: np.ndarray,
        box2d: np.ndarray,
        *,
        labels_override: Optional[np.ndarray] = None,
    ) -> FrustumClusterResult:
        """
        Chạy thuật toán DBSCAN trên các điểm trong Frustum và chọn cụm thuộc về đối tượng mục tiêu.

        Tiêu chí chọn cụm thông minh (Foreground-Aware Scoring):
        - Khi 2 vật thể chồng lấp trên 2D (ví dụ Người đi bộ ở 8.5m đứng trước Ô tô ở 15.2m):
          + Nếu hộp 2D mục tiêu có kích thước nhỏ/hẹp của vật thể đứng trước, cụm ở gần có mật độ điểm
            tập trung ngay tâm 2D Box sẽ được ưu tiên.
          + Nếu hộp 2D mục tiêu là chiếc Ô tô lớn phía sau bị người đi bộ che một góc, cụm Ô tô sẽ có
            độ phủ chiều ngang 2D khớp với bề rộng của 2D Box hơn.
        """
        if len(frustum_pts_3d) == 0:
            empty_3d = np.empty((0, frustum_pts_3d.shape[1] if frustum_pts_3d.ndim == 2 else 3), dtype=np.float32)
            empty_2d = np.empty((0, 2), dtype=np.float64)
            return FrustumClusterResult(empty_3d, empty_2d, empty_3d, empty_2d, np.empty((0,), dtype=int), -1)

        if len(frustum_pts_3d) < self.min_samples:
            labels = np.zeros(len(frustum_pts_3d), dtype=int)
            return FrustumClusterResult(
                frustum_pts_3d, frustum_pts_2d, frustum_pts_3d, frustum_pts_2d, labels, 0
            )

        if labels_override is not None and len(labels_override) == len(frustum_pts_3d):
            labels = np.asarray(labels_override, dtype=int)
        else:
            # Thuật toán DBSCAN trong không gian 3D (nén nhẹ trục Z để các vòng quét LiDAR dọc cơ thể dễ liên kết)
            scaled_xyz = frustum_pts_3d[:, :3].copy()
            scaled_xyz[:, 2] *= 0.65
            db = DBSCAN(eps=self.eps, min_samples=self.min_samples).fit(scaled_xyz)
            labels = db.labels_

        unique_labels = [lbl for lbl in np.unique(labels) if lbl != -1]
        if not unique_labels:
            # Nếu mọi điểm đều quá thưa, giữ nguyên tập điểm Frustum (gán nhãn 0 khớp selected_cluster_id=0)
            keep_labels = np.zeros(len(frustum_pts_3d), dtype=int)
            return FrustumClusterResult(
                frustum_pts_3d, frustum_pts_2d, frustum_pts_3d, frustum_pts_2d, keep_labels, 0
            )

        box_cx = 0.5 * (box2d[0] + box2d[2])
        box_cy = 0.5 * (box2d[1] + box2d[3])
        box_w = max(1.0, box2d[2] - box2d[0])
        box_h = max(1.0, box2d[3] - box2d[1])

        best_label = unique_labels[0]
        best_score = -1e9

        total_valid_pts = sum(int(np.sum(labels == l)) for l in unique_labels)

        for lbl in unique_labels:
            c_mask = labels == lbl
            c_pts_3d = frustum_pts_3d[c_mask]
            c_pts_2d = frustum_pts_2d[c_mask]
            count = len(c_pts_3d)

            # Khoảng cách từ tâm 2D của cụm tới tâm của 2D Bounding Box chuẩn hóa
            c_2d_median = np.median(c_pts_2d, axis=0)
            norm_2d_dist = np.hypot(
                (c_2d_median[0] - box_cx) / box_w,
                (c_2d_median[1] - box_cy) / box_h,
            )

            # Độ phủ chiều rộng 2D của cụm so với chiều rộng của 2D Box
            u_span = np.percentile(c_pts_2d[:, 0], 95) - np.percentile(c_pts_2d[:, 0], 5)
            width_coverage = np.clip(u_span / box_w, 0.0, 1.0)

            # Độ sâu trung vị của cụm (ưu tiên cụm gần cảm biến hơn để loại nhiễu nền phía sau)
            median_depth = float(np.linalg.norm(np.median(c_pts_3d[:, :2], axis=0)))
            point_ratio = count / max(1, total_valid_pts)

            # Hàm điểm kết hợp: Tỷ lệ số điểm + Độ phủ ngang 2D - Độ lệch tâm 2D - Phạt khoảng cách xa
            score = (
                1.8 * point_ratio
                + 1.2 * width_coverage
                - 1.5 * norm_2d_dist
                - 0.04 * median_depth
            )

            if score > best_score:
                best_score = score
                best_label = int(lbl)

        sel_mask = labels == best_label
        return FrustumClusterResult(
            frustum_points_3d=frustum_pts_3d,
            frustum_points_2d=frustum_pts_2d,
            cluster_points_3d=frustum_pts_3d[sel_mask],
            cluster_points_2d=frustum_pts_2d[sel_mask],
            cluster_labels=labels,
            selected_cluster_id=best_label,
        )
