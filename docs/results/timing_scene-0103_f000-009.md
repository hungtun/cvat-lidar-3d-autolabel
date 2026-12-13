# Đo thời gian thử: gán tay và dùng hệ thống (13/12/2026)

**Dữ liệu:** scene-0103 (nuScenes mini_val), frame 000–009, đám điểm đầy đủ và 6 ảnh camera. Model tự train và các ngưỡng của
pipeline chưa từng thấy scene này. GT theo guideline: 315 hộp (70 xe con, 245 người đi bộ), chấm theo Bảng 2 (mô phỏng
guideline trên dữ liệu nuScenes, không phải dữ liệu VinFast thật).

**Hai cách, mỗi cách một người:**
- **Gán tay:** một thành viên nhóm vẽ cuboid từ đầu trên CVAT, tự bấm giờ (đồng hồ ngoài, gồm cả lúc nghỉ).
- **Dùng hệ thống:** task #111 trên CVAT local. Auto Label chạy detector 2D trên Colab T4 (container `cvat_det2d_bridge`),
  rồi một thành viên khác duyệt và sửa bằng các tool review. Thời gian lấy từ log review của job #108.

| | Gán tay | Nhãn máy (chưa sửa) | Hệ thống (sau khi sửa) |
| --- | ---: | ---: | ---: |
| Thời gian | 95 phút | máy 4,2 phút (tìm T4 1,5 + chạy 2,7) | 25,3 phút thao tác / 29,3 phút đồng hồ |
| Hộp / hộp IoU 3D ≥ 0,5 | 125 / 87 | 326 / 182 | 234 / 181 |
| Recall / precision | 0,394 / 0,992 | 0,873 / 0,844 | 0,727 / 0,979 |
| IoU 3D trung bình | 0,578 | 0,543 | 0,594 |
| Hộp đạt dung sai size | 8,9% | 24,7% | 28,8% |
| "Chỉnh nhẹ" (trên hộp khớp) | 29,8% | 26,9% | 33,6% |
| Hộp lật | 0% | 0,7% | 0% |
| **Giây / hộp đúng (đồng hồ)** | **65,5** | — | **9,7** |

**Theo class** (recall / precision ghép theo tâm trong 2 m, như dòng "Recall / precision" ở bảng trên):

| | Gán tay | Nhãn máy (chưa sửa) | Hệ thống (sau khi sửa) |
| --- | ---: | ---: | ---: |
| Xe con (70 hộp GT) | 0,34 / 1,00 | 0,91 / 0,97 | 0,90 / 0,97 |
| IoU 3D trung bình, xe con | 0,68 | 0,64 | 0,67 |
| Người đi bộ (245 hộp GT) | 0,41 / 0,99 | 0,86 / 0,81 | 0,68 / 0,98 |
| IoU 3D trung bình, người đi bộ | 0,55 | 0,51 | 0,56 |

Theo giây trên mỗi hộp đúng, dùng hệ thống nhanh hơn khoảng **85%**. Với hệ thống, 85% số hộp máy đã được duyệt mà
không cần sửa.

**Giới hạn, phải nêu kèm con số:**
- Mỗi cách chỉ có một người, nên chênh lệch còn lẫn khác biệt tay nghề giữa hai người; chưa có khoảng tin cậy.
- Hai cách không ra cùng một sản phẩm: sau 95 phút, gán tay mới có 39% số hộp GT (21 track; frame 000 có 4 hộp). Vì vậy
  so theo giây trên hộp đúng, không so tổng thời gian, và không ngoại suy thời gian gán tay cho đủ 10 frame.
- Thời gian gán tay là đồng hồ ngoài; với hệ thống, dòng cuối dùng 29,3 phút đồng hồ (cả lúc chờ máy) để không thiên vị.
- Người dùng hệ thống đã xóa 92 hộp: khoảng một nửa là hộp sai, nửa còn lại khớp GT, phần lớn là người đi bộ ít điểm
  (recall người đi bộ 0,86 → 0,68). Guideline cần nói rõ có phải gán những người này không.

Nhãn gán tay (Datumaro 3D), script chấm và số liệu gốc: `datasets/nuscenes_cvat/timing_study/task111/` (không nằm trong git).
Ghi chép: `docs/EXPERIMENT_LOG.md` mục K.22.
