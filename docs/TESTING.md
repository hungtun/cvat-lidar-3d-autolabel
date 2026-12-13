# Tài liệu kiểm thử

Hệ thống được kiểm ở bốn tầng: unit test của mã nguồn, chấm chất lượng auto label trên dữ liệu có nhãn, đo thời gian gán nhãn
với người thật, và kiểm tra bản triển khai. Phần này nói mỗi tầng kiểm cái gì, chạy thế nào và kết quả của bản nộp.

## 1. Unit test

**Chạy:**

```bash
python3.11 -m venv .venv
./.venv/bin/pip install -r requirements-dev.txt
./.venv/bin/python -m unittest discover -s tests -t .
```

- Không cần trọng số model, không cần dữ liệu nuScenes: các test kiểm việc bật/tắt model dùng trọng số giả 1 byte
  (`tests/placeholder_weights.py`); phần gọi CVAT dùng server giả (`tests/mock_cvat_server.py`).
- **Kết quả bản nộp (13/12/2026):** 396 test trong 41 file, tất cả **OK**, chạy trên một bản clone sạch.

| Nhóm | File test (số test) | Kiểm cái gì |
| --- | --- | --- |
| Pipeline 3D từng frame | `test_nuscenes_pipeline` (37), `test_frustum_geometry` (12), `test_frustum_pointnet` (5), `test_frustum_dataset_split` (4), `test_pose_frustum_3d_and_taxonomy` (1), `test_size_floor` (6), `test_barrier_kind` (4), `test_nuscenes_sweeps` (4), `test_ground_field` (8) | Cắt frustum từ box 2D, dựng cuboid, sàn kích thước theo class, phân biệt barrier, gộp sweep LiDAR, mặt đất |
| 2D và chế độ chạy | `test_detector2d_nuimages` (3), `test_nuimages_to_yolo` (8), `test_det2d_remote` (7), `test_run_modes` (21), `test_optional_weights` (3) | Chuyển nhãn nuImages, gọi 2D từ xa (GPU bridge / Colab), chọn CPU / GPU / Cloud GPU, cảnh báo khi thiếu trọng số |
| Hướng (heading) | `test_heading_2d` (5), `test_heading_camera` (6), `test_vru_heading` (6) | Hướng từ ảnh, hướng người đi bộ và xe hai bánh |
| Chuỗi frame và tracking | `test_sequence_postprocess` (20), `test_track_occlusion` (20), `test_static_fill` (16), `test_track_anchor_refiner` (5), `test_joint_track_refiner` (4), `test_track_ground` (6), `test_ego_motion` (2) | Ghép track, giữ ID khi bị che, điền vật đứng yên, làm mượt theo track, bù chuyển động xe |
| Guideline và Auto QC | `test_guideline_gt` (10), `test_guideline_qc` (14), `test_qc_rules` (26), `test_qc_dashboard` (4), `test_nuscenes_profile` (10), `test_dual_guideline_and_raw_zip` (7) | Viết lại GT theo guideline, các luật QC, hai profile đầu ra |
| Công cụ cho người gán nhãn | `test_tools_base` (24), `test_tools_ground` (27), `test_tools_snap` (16), `test_tools_track` (14), `test_tools_check_id` (6) | Fit ground, Snap, lật hướng, công cụ track, CheckID, hoàn tác một bước |
| Tích hợp CVAT và hàng đợi | `test_3d_platform_and_cvat_integration` (3), `test_org_job_only_and_3d_download` (4), `test_batch_queue` (10) | Đọc / ghi task 3D trên CVAT, quyền theo organization và job, auto label nhiều task |
| Công cụ chấm điểm | `test_iou3d_and_report` (4), `test_timing_study` (4) | IoU 3D, sinh báo cáo, tính số liệu đo thời gian |

## 2. Chấm chất lượng auto label

Cách chấm đầy đủ ở [EVALUATION.md](EVALUATION.md); kết quả theo class ở [BAO_CAO_HE_THONG.md, mục 6](BAO_CAO_HE_THONG.md).

- **Chia dữ liệu để không tự lừa mình:**
  - chỉnh tham số chỉ trên `mini_train` và `dev30` (30 scene riêng);
  - số công bố lấy từ **50 scene của tập val chính thức nuScenes** (2.014 frame, 40.162 hộp GT), chấm một lần, không dùng
    để chỉnh gì. Không scene hay chuyến xe nào của tập này nằm trong dữ liệu train các model tự huấn luyện.
- **Hai bảng:**
  - Bảng 1: nuScenes gốc, 10 class (mAP, NDS_proxy, recall / precision, IoU 3D, lỗi hướng, tỉ lệ hộp lật 180°);
  - Bảng 2: các class và tiêu chí của guideline, **mô phỏng trên dữ liệu nuScenes, không phải dữ liệu VinFast thật**.
- **Kết quả bản nộp:** Bảng 1 mAP 0,605, NDS_proxy 0,618, hộp lật 2,0%; Bảng 2 mAP 0,527. Báo cáo gốc:
  [docs/results/](results/).
- **Chạy lại:** lệnh ở [BAO_CAO_HE_THONG.md, mục 8](BAO_CAO_HE_THONG.md).

## 3. Kiểm với người dùng: đo thời gian gán nhãn

Pilot trên 10 frame của scene-0103 (315 hộp GT): một người gán tay từ đầu, một người dùng Auto Label rồi duyệt và sửa;
thời gian lấy từ log review của hệ thống.

- Gán tay: 95 phút, 87 hộp đúng (IoU 3D ≥ 0,5) → **65,5 giây / hộp đúng**.
- Auto label rồi duyệt: 29,3 phút, 181 hộp đúng → **9,7 giây / hộp đúng** (ít hơn khoảng 85%).
- Giới hạn (mỗi cách một người, tay nghề còn lẫn vào) và bảng đầy đủ:
  [docs/results/timing_scene-0103_f000-009.md](results/timing_scene-0103_f000-009.md).

## 4. Kiểm bản triển khai

- **Cùng số trên máy phát triển và trong Docker:** chấm `mini_val` từ cùng cache 2D cho mAP, IoU 3D, recall, precision giống hệt
  ở cả hai bảng; image backend ghim phiên bản thư viện (`constraints-docker.txt`).
  Chi tiết: [BAO_CAO_HE_THONG.md, mục 6.8](BAO_CAO_HE_THONG.md).
- **CI/CD (GitHub Actions):** mỗi lần push lên `main` build image backend, UI, GPU bridge và landing page, đẩy lên registry rồi
  deploy lên Azure VM (`.github/workflows/`). Bản nộp: các lần chạy ngày 13/12 đều thành công. CI chưa chạy unit test; unit
  test được chạy tay trước mỗi lần push.
- **Kiểm sau khi deploy:** danh sách ở [DEPLOYMENT.md, mục 0](DEPLOYMENT.md):
  - `GET /api/health` (trọng số nào có mặt);
  - `GET /api/run-modes` (CPU / GPU / Cloud GPU dùng được không);
  - mở một task 3D trong CVAT và chạy Auto Label.
- **Giao diện:** kiểm tay trên trình duyệt với CVAT v2.85.0 chạy local. Lần rà soát giao diện, độ tương phản WCAG và bàn phím:
  [archive/UI_REVIEW.md](archive/UI_REVIEW.md).
