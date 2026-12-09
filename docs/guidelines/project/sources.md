# Guideline dự án lấy từ đâu

Bảng đối chiếu cho [guideline.md](guideline.md). File này để người làm dự án xem, không tải lên cho VLM đọc.

- **Bản gốc** là [instructions_nuscenes.md](../nuscenes/instructions_nuscenes.md).
- **Code** là pre-label và Auto QC trong `app/modules/lidar_3d/`.
- Chỗ nào code có quy ước riêng thì guideline theo code. Chỗ nào code không nói thì giữ bản gốc. Riêng năm điểm ở mục "Chủ dự án đã chốt" theo quyết định của chủ dự án.

## Khác bản gốc

| Nội dung | Bản gốc | Guideline dự án | Nằm ở đâu trong code |
| --- | --- | --- | --- |
| Số nhãn | 23 nhãn | 10 nhãn | `NUSC_DET_CLASSES` (`nuscenes_profile.py`), `_build_cvat_labels` (`scripts/nuscenes_prepare_cvat_task.py`) |
| Người | 4 nhãn: người lớn, trẻ em, công nhân, cảnh sát | 1 nhãn `pedestrian` | `NUSC_CATEGORY_TO_DET` (`nuscenes_profile.py`) |
| Xe buýt | 2 nhãn: khớp nối, thường | 1 nhãn `bus` | như trên |
| Khoảng cách gán | Không giới hạn | 50 m, 40 m, 30 m theo nhãn | `CLASS_RANGE_LIMIT_M` (`nuscenes_tracker.py`) |
| Vật mất rồi hiện lại | Không nói | Nội suy tối đa 2 frame | `gap_fill_max_frames` (`nuscenes_tuned_config.json`) |
| Vật không có điểm LiDAR | Cần ít nhất 1 điểm LiDAR hoặc RADAR | Vẫn gán nếu thấy rõ trên ảnh | `_monocular_fallback` (`nuscenes_pipeline.py`) |
| Vật đứng yên | Điểm xê dịch thì vẽ lại hộp ở từng frame | Giữ nguyên vị trí thật và hướng | `_refine_single_track` (`nuscenes_tracker.py`) |
| Kích thước trong một track | Không nói | Không đổi, lấy ở frame rõ nhất | `refine_tracks_with_anchor_frame` (`track_anchor_refiner.py`) |
| Vật chỉ thấy một phần | Dùng ảnh để kéo hộp phủ hết vật | Vẽ đủ kích thước, mặt gần LiDAR bám theo điểm | `_fit_oriented_box` (`nuscenes_pipeline.py`) |
| Kích thước thường gặp và cho phép | Không nói | Có bảng số | `_PRIORS` (`qc_rules.py`), `_builtin` (`tools/limits.py`) |
| Đáy hộp | Không nói | Trên mặt đất, lệch ít hơn 0,3 m | `QCConfig.float_gap_review_m` (`qc_rules.py`) |
| Góc xoay | Không nói | Chỉ xoay quanh trục đứng | `box7_to_cvat_cuboid16` (`pose_frustum_runner.py`) |
| Đầu kéo và rơ-moóc | Hai hộp | Hai hộp, được gối nhau tối đa 3 m | `hitched_pair` (`nuscenes_tracker.py`) |
| Hướng | Không nói rõ | Theo đầu xe, hướng đi hoặc thân người; barrier vuông góc với mặt rào | `_refine_single_track`, `_fit_oriented_box` |
| Người trong xe, hình phản chiếu, xe thu dữ liệu | Không nói | Không gán | `boxes_conflict` (`sequence_postprocess.py`), `_wall_over_cluster`, `ego_exclusion_radius_m` |
| Thuộc tính | Visibility, trạng thái xe, trạng thái người, có người lái | Không dùng; `occluded` do người gán đánh dấu | `_build_cvat_labels`, chú thích ở `refine_sequence` (`nuscenes_tracker.py`) |

## Chủ dự án đã chốt

Code không nói rõ các điểm này. Chốt ngày 2026-12-09.

| # | Nội dung | Guideline dự án |
| --- | --- | --- |
| 1 | Xe cảnh sát, xe cứu thương | Gán theo kiểu thân xe |
| 2 | Xe đạp trong giá; người ngồi xe lăn hoặc đứng trên ván trượt | Vẫn gán bicycle và pedestrian, như pre-label đang làm: nó nhận diện trên ảnh và không có lớp riêng cho xe lăn, ván trượt hay giá để xe (`SEG_CLASS_MAP` trong `nuscenes_detector2d.py`) |
| 3 | Vật ít hoặc không có điểm LiDAR | Vẫn gán nếu thấy rõ trên ảnh, như pre-label đang làm. Không đặt mức tối thiểu 3 điểm |
| 4 | `occluded` | Người gán đánh dấu khi vật bị vật khác che, không đặt ngưỡng |
| 5 | Cần cẩu của xe thi công | Không tính phần cao hơn 1,5 m |

## Có trong guideline nhưng pre-label chưa làm được

Người gán phải tự sửa các chỗ này.

- Xe buýt khớp nối: pre-label không tách từng khoang.
- Rào chắn cố định: pre-label không phân biệt được với rào chắn tạm, nên có thể vẽ thừa.
- Gương chiếu hậu, cần cẩu, đồ người đang mang: pre-label không xử lý riêng.
- Rơ-moóc có dưới 60 điểm LiDAR: pre-label bỏ, vì với ít điểm thì hầu hết là hộp sai (`trailer_min_pts`).
- Vật đang di chuyển mất quá 3 frame: pre-label mở track mới, người gán phải nối lại.
- Hướng đầu xe của xe đỗ: pre-label đoán, còn ngược khoảng 13–21% số xe (mục 7 của [TRACKING.md](../../TRACKING.md)).

## Không đưa vào guideline

Các ngưỡng để máy nhận diện tốt hơn, không phải quy định gán nhãn: độ tin cậy theo lớp, ngưỡng gom cụm điểm, ngưỡng lọc track yếu, ngưỡng loại hộp chồng nhau, trọng số khớp hộp.
