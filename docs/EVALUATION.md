# Báo cáo chấm điểm (điểm hiện tại)

Điểm hiện tại của auto label, các tool VinFast và Auto QC. Toàn bộ mốc cũ (02/12 → Pilot), các biến thể đã thử và số
huấn luyện 2D nằm ở [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md).

- mini_val = scene-0103, scene-0916: 81 frame. Không dùng để chọn tham số.
- mini_train = 8 scene còn lại: 323 frame. Dùng để chọn tham số, nên số lạc quan hơn.
- Auto label được chạy lại từ đầu với toàn bộ chuỗi dọn của adapter, đúng như khi upload lên CVAT.
- **Bảng 2 là mô phỏng guideline trên dữ liệu `nuScenes`, không phải dữ liệu VinFast thật.**

## 1. GT viết lại theo guideline

`scripts/guideline_gt_eval.py --stage convert` (code: `app/modules/lidar_3d/guideline_gt.py`) viết lại GT của 10
scene. Kết quả nằm ở `datasets/nuscenes_cvat/guideline_gt/`, và đã nạp vào CVAT ở project 12 (task 80–89) để xem.

| Quy tắc guideline | Cách làm trên GT nuScenes |
| --- | --- |
| 8 class, không có cone | bicycle và motorcycle → Two_wheels; bỏ 1378 box cone |
| Two_wheels gồm người lái | Pedestrian đứng trong khuôn xe có `cycle.with_rider` được gộp vào box xe. Box xe cao tới đầu người lái, rộng tối đa 0,95 m, một kích thước cho cả track. Gộp 35 box |
| Tầm: xe 50 m, người và xe hai bánh 40 m, barrier 30 m | bỏ 4462 box ngoài tầm |
| Che ≤ 6 frame giữ ID, lâu hơn thì ID mới | box có ≥ 1 điểm LiDAR là "thấy". Lỗ không thấy ≤ 6 frame giữ ID và bật `occluded`. Lỗ dài hơn, hoặc vật ra khỏi tầm, thì kết thúc track. Bỏ 744 box không thấy ở đầu, cuối hoặc trong lỗ dài |
| `occluded` khi bị che một phần | thêm cho box mà camera nuScenes đánh giá thấy 0–40% |
| Barrier chỉ gồm khối (quyết định của nhóm) | bỏ 3 vật hàng rào (123 box), cùng bộ lọc CLIP như auto label |

**Kết quả:**
- 11.622 box, 732 track trên 404 frame.
- 3170 box `occluded`: 2296 box do camera đánh giá bị che, 874 box nội suy không có điểm.
- Theo class: Car 5313, Pedestrian 3776, Barrier 1107, Two_wheels 541, Truck 474, Bus 226, Construction_vehicle 134,
  Trailer 51.

**Không sửa được từ nuScenes:**
- Kích thước giữ theo nuScenes, kể cả khi lệch bảng kích thước 4.3 của guideline. Tỉ lệ box nằm trong bảng:
  Pedestrian 91%, Barrier 89%, Car 85%, Two_wheels 84%, Truck 49%, Construction_vehicle 30%, Bus 10%, Trailer 0%.
- Box GT chỉ có yaw, không có pitch / roll.
- Mức "thấy khoảng 15–20% cuboid" không đo được trên GT, nên dùng mốc ≥ 1 điểm, giống benchmark nuScenes.

**Lỗi đã sửa ngày 2026-12-08:** bản đầu đo đỉnh đầu người lái theo z tuyệt đối rồi lấy max qua các frame. Trên đường
dốc, z của cùng một vật đổi theo frame, nên 11/33 track Two_wheels bị cao tới 2,5–6,7 m. Giờ chiều cao được đo từ đáy
xe trong cùng frame, cao nhất còn 1,93 m. GT trong CVAT đã được nạp lại.

## 2. Auto label: N1-01B hai bảng (2026-12-11)

Lệnh (0 CU, chạy trên cache 2D có sẵn):

```bash
.venv/bin/python scripts/eval_n1_01b_report.py --split mini_val \
  --cache-dir datasets/nuscenes_cvat/cache/det2d_yolo26x_seg_1280 --cache-only \
  --compare datasets/nuscenes_cvat/eval/n1_01b_baseline_mini_val.json
```

- **Bảng 1 — `nuScenes` thuần:** 10 class, GT nuScenes gốc, chạy profile `nuscenes_native` (`nuscenes_native_overrides` trong `nuscenes_tuned_config.json`: box đứng thẳng `fit_ground_tilt=false`, không chạy lọc hàng rào CLIP hay nội suy che khuất 0 điểm).
- **Bảng 2 — Mô phỏng guideline trên `nuScenes`:** 8 class, GT viết lại theo guideline (mục 1), 5 tiêu chí reviewer, chạy profile `vf_guideline` (chạy song song cùng cấu hình 3D gốc + Paper A + Gói C).
- Pilot = YOLO26x-seg 1280 + `yolo26x-pose` (GPU bridge / MPS) + `nuscenes_tuned_config.json`. CPU fallback =
  YOLO26m-seg 1280 với cùng cấu hình 3D (chế độ mặc định của Docker; xem [DEPLOYMENT.md](DEPLOYMENT.md)).
- Báo cáo đầy đủ theo class: `datasets/nuscenes_cvat/eval/n1_01b_pkgc_yolo26x_1280_<split>.md` (**hiện tại — Gói C**),
  `n1_01b_paper_ab_yolo26x_1280_<split>.md`, `n1_01b_nuscenes_v2_yolo26x_1280_<split>.md`,
  `n1_01b_pilot_yolo26x_1280_<split>.md` và `n1_01b_cpu_yolo26m_1280_tuned_<split>.md`. Thư mục `datasets/` không nằm trong git;
  báo cáo của bản nộp được chép vào [results/](results/): ba cấu hình trên 50 scene val (`n1_01b_bigval50_{live1212,algo,noclamp}`)
  và đo thời gian thử. Nội dung giữ nguyên, chỉ rút gọn đường dẫn tuyệt đối.

### Bảng 1 — `nuScenes` thuần (10 class), mini_val

| Cấu hình | mAP | NDS_proxy | R@2m / P@2m | IoU 3D mean / median | R@IoU0.25 / 0.50 | Yaw err (°) | mAOE (°) | Flip% |
| :--- | ---: | ---: | :---: | :---: | :---: | ---: | ---: | ---: |
| Baseline C3 (2D cũ, 3-model) | 0.5469 | 0.5757 | 0.764 / 0.838 | 0.489 / 0.511 | 0.663 / 0.401 | 31.54 | 30.3 | 10.5% |
| **Pilot: YOLO26x-seg 1280 + 3D tuned** | 0.6206 | 0.6142 | 0.807 / 0.842 | 0.472 / 0.502 | 0.661 / 0.406 | 33.22 | 29.3 | 9.5% |
| Pilot + Q3: phiếu camera có trọng số | 0.6206 | 0.6150 | 0.807 / 0.842 | 0.472 / 0.502 | 0.661 / 0.406 | 31.88 | 28.9 | 8.9% |
| Pilot + Q3 + Q2: sàn kích thước theo prior | 0.6206 | 0.6176 | 0.807 / 0.842 | 0.489 / 0.513 | 0.665 / 0.425 | 31.88 | 28.9 | 8.9% |
| Pilot + Q3 + Q2 + nuScenes Native v2 | 0.6915 | 0.6402 | 0.829 / 0.802 | 0.532 / 0.585 | 0.709 / 0.516 | 34.36 | 38.7 | 10.0% |
| + Paper A (H3 Heavy-Box L-BFGS) | 0.7003 | 0.6495 | 0.829 / 0.802 | 0.533 / 0.585 | 0.709 / 0.517 | 34.36 | 38.6 | 10.0% |
| **+ Gói C (FPN-Lite 7-cls + ConvNeXt Heading, hiện tại)** | **0.7609** | **0.7481** | **0.880 / 0.794** | **0.563 / 0.595** | **0.799 / 0.592** | **20.13** | **17.3** | **4.7%** |
| CPU fallback: YOLO26m-seg 1280 + 3D tuned | 0.5859 | 0.5741 | 0.796 / 0.813 | 0.476 / 0.507 | 0.666 / 0.407 | 33.97 | 37.0 | 11.9% |
| CPU fallback + Q3 + Q2 (ngưỡng chung) | 0.5859 | 0.5773 | 0.796 / 0.813 | 0.494 / 0.514 | 0.670 / 0.420 | 32.94 | 36.7 | 11.4% |

### Bảng 2 — Mô phỏng Guideline trên `nuScenes` (8 class, *không phải dữ liệu VF thật*), mini_val

| Cấu hình | mAP | Recall / Precision | IoU 3D mean | R@IoU0.50 | Size trong dung sai | Đáy ≤10 cm | Yaw err (°) | Flip% | ID switch | Track dự đoán |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline C3 (2D cũ, 3-model) | 0.6376 | 0.783 / 0.839 | 0.534 | 0.498 | 8.8% | 55.7% | 32.86 | 11.3% | 122 | 391 (GT 210) |
| **Pilot: YOLO26x-seg 1280 + 3D tuned** | 0.7177 | 0.815 / 0.836 | 0.513 | 0.486 | 8.2% | 56.5% | 34.71 | 10.1% | 154 | 447 (GT 210) |
| Pilot + Q3: phiếu camera có trọng số | 0.7177 | 0.815 / 0.836 | 0.513 | 0.486 | 8.2% | 56.5% | 32.41 | 8.9% | 154 | 447 (GT 210) |
| Pilot + Q3 + Q2: sàn kích thước theo prior | 0.7177 | 0.815 / 0.836 | 0.535 | 0.515 | 11.4% | 56.5% | 32.41 | 8.9% | 154 | 447 (GT 210) |
| + Paper A (H3 Heavy-Box L-BFGS) | 0.7287 | 0.815 / 0.836 | 0.535 | 0.515 | 11.4% | 56.5% | 32.41 | 9.0% | 154 | 447 (GT 210) |
| **+ Gói C (FPN-Lite 7-cls + ConvNeXt Heading, hiện tại)** | **0.7695** | **0.876 / 0.809** | **0.566** | **0.604** | **13.2%** | **53.9%** | **21.26** | **5.3%** | **114** | **542 (GT 210)** |
| CPU fallback: YOLO26m-seg 1280 + 3D tuned | 0.6634 | 0.807 / 0.826 | 0.520 | 0.487 | 7.9% | 57.2% | 34.90 | 12.4% | 152 | 450 (GT 210) |
| CPU fallback + Q3 + Q2 (ngưỡng chung) | 0.6634 | 0.807 / 0.826 | 0.544 | 0.511 | 10.6% | 57.2% | 33.55 | 11.7% | 152 | 450 (GT 210) |

### Bảng 1 — `nuScenes` thuần (10 class), mini_train

| Cấu hình | mAP | NDS_proxy | R@2m / P@2m | IoU 3D mean / median | R@IoU0.25 / 0.50 | Yaw err (°) | mAOE (°) | Flip% |
| :--- | ---: | ---: | :---: | :---: | :---: | ---: | ---: | ---: |
| Baseline C3 (2D cũ, 3-model) | 0.3916 | 0.4423 | 0.646 / 0.708 | 0.468 / 0.495 | 0.544 / 0.317 | 22.18 | 43.6 | 7.4% |
| **Pilot: YOLO26x-seg 1280 + 3D tuned** | 0.4898 | 0.5144 | 0.732 / 0.718 | 0.471 / 0.498 | 0.626 / 0.363 | 20.26 | 38.1 | 6.8% |
| Pilot + Q3: phiếu camera có trọng số | 0.4898 | 0.5518 | 0.732 / 0.718 | 0.471 / 0.498 | 0.626 / 0.363 | 16.58 | 21.0 | 4.1% |
| Pilot + Q3 + Q2: sàn kích thước theo prior | 0.4898 | 0.5536 | 0.732 / 0.718 | 0.495 / 0.518 | 0.631 / 0.387 | 16.58 | 21.0 | 4.1% |
| Pilot + Q3 + Q2 + nuScenes Native v2 | 0.5733 | 0.6041 | 0.773 / 0.705 | 0.541 / 0.576 | 0.691 / 0.495 | 18.16 | 23.5 | 4.5% |
| + Paper A (H3 Heavy-Box L-BFGS) | 0.5781 | 0.6084 | 0.773 / 0.705 | 0.542 / 0.577 | 0.692 / 0.495 | 18.15 | 23.4 | 4.5% |
| **+ Gói C (FPN-Lite 7-cls + ConvNeXt Heading, hiện tại)** | **0.6338** | **0.6930** | **0.816 / 0.718** | **0.580 / 0.608** | **0.760 / 0.596** | **10.62** | **7.0** | **1.7%** |
| CPU fallback: YOLO26m-seg 1280 + 3D tuned | 0.4754 | 0.4950 | 0.737 / 0.733 | 0.470 / 0.502 | 0.623 / 0.371 | 23.13 | 43.0 | 8.6% |
| CPU fallback + Q3 + Q2 (ngưỡng chung) | 0.4754 | 0.5117 | 0.737 / 0.733 | 0.494 / 0.523 | 0.628 / 0.397 | 20.06 | 36.2 | 6.2% |

### Bảng 2 — Mô phỏng Guideline trên `nuScenes` (8 class, *không phải dữ liệu VF thật*), mini_train

| Cấu hình | mAP | Recall / Precision | IoU 3D mean | R@IoU0.50 | Size trong dung sai | Đáy ≤10 cm | Yaw err (°) | Flip% | ID switch | Track dự đoán |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline C3 (2D cũ, 3-model) | 0.4143 | 0.645 / 0.719 | 0.501 | 0.375 | 9.4% | 57.5% | 22.10 | 7.3% | 318 | 1005 (GT 522) |
| **Pilot: YOLO26x-seg 1280 + 3D tuned** | 0.5070 | 0.735 / 0.726 | 0.503 | 0.428 | 7.9% | 57.8% | 20.79 | 6.5% | 353 | 1149 (GT 522) |
| Pilot + Q3: phiếu camera có trọng số | 0.5070 | 0.735 / 0.726 | 0.503 | 0.428 | 7.9% | 57.8% | 16.96 | 3.8% | 353 | 1149 (GT 522) |
| Pilot + Q3 + Q2: sàn kích thước theo prior | 0.5070 | 0.735 / 0.726 | 0.538 | 0.463 | 12.3% | 57.8% | 16.96 | 3.8% | 353 | 1149 (GT 522) |
| + Paper A (H3 Heavy-Box L-BFGS) | 0.5121 | 0.736 / 0.726 | 0.538 | 0.465 | 12.3% | 57.8% | 16.95 | 3.8% | 351 | 1149 (GT 522) |
| **+ Gói C (FPN-Lite 7-cls + ConvNeXt Heading, hiện tại)** | **0.5602** | **0.802 / 0.735** | **0.579** | **0.570** | **17.0%** | **57.2%** | **10.85** | **1.6%** | **260** | **1239 (GT 522)** |
| CPU fallback: YOLO26m-seg 1280 + 3D tuned | 0.4909 | 0.738 / 0.732 | 0.500 | 0.431 | 7.8% | 57.3% | 23.97 | 8.7% | 360 | 1188 (GT 522) |
| CPU fallback + Q3 + Q2 (ngưỡng chung) | 0.4909 | 0.738 / 0.732 | 0.536 | 0.471 | 12.6% | 57.3% | 20.59 | 6.2% | 360 | 1188 (GT 522) |

**Đọc số này thế nào:**
- So với Baseline C3 (2D cũ), Pilot tăng mAP, NDS_proxy, recall @2 m và R@IoU0.5 trên cả hai split và hai bảng.
- Trên mini_val, IoU 3D trung bình giảm nhẹ (0,489 → 0,472) và Yaw err tăng (31,5° → 33,2°): Pilot bắt thêm nhiều
  người đi bộ (+79 TP), xe máy (+41), cọc tiêu (+7), xe đạp (+6) mà baseline bỏ sót; các vật nhỏ, ít điểm này khó
  khít. Chi tiết ở [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md), C.5.
- CPU fallback (YOLO26m) dùng chung ngưỡng tune cho YOLO26x; trên mini_val nó thấp hơn chính YOLO26m với 3D mặc
  định (mAP 0,5859 so với 0,6010). Cần bộ ngưỡng riêng cho YOLO26m ([EXPERIMENT_LOG.md](EXPERIMENT_LOG.md), C.6).
- Chỗ yếu còn lại: số track dự đoán ~2× GT, kích thước trong dung sai ~8%, xe máy lật ~37%.
- Pilot + Q3 (10/12, đợt giảm lật 180°): chỉ đổi hướng của track đứng yên, nên mọi chỉ số khác giữ nguyên tuyệt
  đối. Yaw err giảm 1,3° (val) và 3,7° (train); NDS_proxy train 0,5144 → 0,5518. Xe máy val vẫn lật 36,7%: Orient
  Anything không phân biệt được đầu / đuôi xe máy đỗ ([EXPERIMENT_LOG.md](EXPERIMENT_LOG.md), Phần F).
- Pilot + Q3 + Q2 (10/12, đợt độ khít): box cuối được nâng lên tối thiểu bằng prior của class (xe con L / W / H
  1,0 / 0,95 / 1,0 × prior, người đi bộ và xe buýt chỉ H), tâm BEV giữ nguyên nên mAP, recall, track id và hướng
  không đổi. Bảng 2 val: IoU median 0,557 → 0,588, R@IoU0.5 0,486 → 0,515, size trong dung sai 8,2% → 11,4%
  ([EXPERIMENT_LOG.md](EXPERIMENT_LOG.md), Phần G).
- **Pilot + Q3 + Q2 + nuScenes Native v2 (10/12, tối ưu chuyên sâu Bảng 1 `nuScenes` thuần):** cô lập hoàn toàn trong
  khối `nuscenes_native_overrides` nên Bảng 2 (`vf_guideline`) giữ nguyên `Δ = 0.000` ở cả hai split. Trên tập held-out
  `mini_val` (Bảng 1), mAP nhảy **0,6206 → 0,6915 (+0,0709)**, NDS_proxy **0,6176 → 0,6402 (+0,0226)**, IoU 3D mean /
  median **0,489 / 0,513 → 0,532 / 0,585**, R@IoU0.5 **0,425 → 0,516 (+0,091)**, sai số trục Yaw trung vị **3,51°**;
  cả 7/7 class có GT trên `mini_val` đều tăng AP và IoU 3D. Trên `mini_train`, mAP **0,4898 → 0,5733 (+0,0835)**,
  NDS_proxy **0,5536 → 0,6041 (+0,0505)**, R@IoU0.5 **0,387 → 0,495 (+0,108)**. Điểm cần lưu ý: Yaw mean trên `mini_val`
  tăng nhẹ (31,88° → 34,36°, Flip 8,9% → 10,0%) do bắt thêm +8 TP xe đạp khó (AP 0,303 → 0,446) và 1 track xe máy đỗ
  trong hàng ở `scene-0916` lật 180° ([EXPERIMENT_LOG.md](EXPERIMENT_LOG.md), Phần H).
- **+ Paper A (H3 Heavy-Box L-BFGS, 11/12, bật cho cả hai profile `nuscenes_native` và `vf_guideline`):** tối ưu L-BFGS-B
  đạo hàm giải tích (Visible-L Closeness + Enclosure + CTRV Kinematic Smoothness + WYSIWYG free-space verify gate) cho
  nhóm xe thùng phẳng đang di chuyển (`truck`, `bus`, `trailer`; giữ nguyên kích thước `optimize_size=false`). Thắng
  sạch cả 2 bảng trên `mini_train` và khái quát mạnh sang tập held-out `mini_val`: Bảng 1 `mini_val` **vượt mốc 0,700**
  (`mAP 0,6915 → 0,7003 (+0,0088)`, `NDS_proxy 0,6402 → 0,6495 (+0,0093)`, `mATE 0,388 → 0,359 m`, riêng `bus`:
  `AP 0,638 → 0,700`, `IoU 3D 0,777 → 0,820`, `ATE −20,2 cm`); Bảng 2 `mini_val` `mAP 0,7177 → 0,7287 (+0,0110)`. Các
  nhánh thử nghiệm khác (Paper B1/B2 cho Auto-Label, Cubic Hermite, tối ưu size/static/car/2W) đều được đo cô lập và giữ
  `OFF` cho Auto-Label; riêng **Paper B1 + B2** thắng sạch trên công cụ tương tác `Snap` (held-out `mini_val`: `Snap this
  frame` `<0,3 m 52,2% → 54,0% (+1,8%)`, `BEV_IoU 0,624 → 0,630`, `AOE 6,18° → 5,81°`; `Snap the sequence` `<0,3 m
  70,8% → 71,5% (+0,7%)`, `BEV_IoU 0,654 → 0,655`). Chi tiết toàn bộ ablation: [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md),
  Phần I.
- **+ Gói C (`FrustumPointNetLite` 7 class đơn cam + `LetterboxHeading2DNet` ConvNeXt-Tiny, 11/12, bật chung cả 2 profile, train trên toàn bộ 10 blob `nuScenes v1.0-trainval`, loại cứng `MINI_VAL_SCENES` khỏi cả train & val):** phá vỡ trần hình học 1-sweep trong khi giữ đúng kiến trúc frustum 2D→3D N1-01B và chạy mượt trên CPU ONNX Docker (`5,2 MB` + `107 MB`). Trên tập độc lập `mini_val` (zero data leakage):
  - **Bảng 1 (`nuScenes` 10 class):** `mAP` **0,7003 → 0,7609 (+0,0606)**, `NDS_proxy` **0,6495 → 0,7481 (+0,0986)**, `IoU 3D` **0,533 / 0,585 → 0,563 / 0,595**, `R@IoU0.5` **0,517 → 0,592 (+0,075)**, `mATE` **0,359 → 0,271 m (−8,8 cm)**, `Yaw` **34,36° → 20,13° (−14,23°)**, `Flip` **10,0% → 4,7%** (riêng `motorcycle` trên `mini_val`: `AP 0,860`, `IoU 0,427`, `R@0.5 0,245`, `Flip 14,4%`).
  - **Bảng 2 (`vf_guideline` 8 class):** `mAP` **0,7287 → 0,7695 (+0,0408)**, `IoU 3D` **0,535 / 0,588 → 0,566 / 0,603**, `R@IoU0.5` **0,515 → 0,604 (+0,089)**, `Yaw` **32,41° → 21,26°**, `Flip` **9,0% → 5,3%**, `Size OK` **11,4% → 13,2%**, `ID switches` **154 → 114 (−26%)**.
  - Lưu ý minh bạch: số track dự đoán Bảng 2 trên `mini_val` tăng `447 → 542` do bắt thêm nhiều TP ở xa (`Recall 0,815 → 0,876`), và `Đáy ≤10 cm` giảm nhẹ `56,5% → 53,9%` vì các hộp mới ở xa nằm ngoài vùng mặt đường dày. Chi tiết đầy đủ: [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md), Phần J.
- **Sau góp ý của mentor (12/12):** mAP, NDS, yaw không đổi; thêm sàn bề rộng xe tải / xe buýt và ngưỡng gán nhãn. Bộ nhãn
  ghi vào CVAT trên mini_val: Precision 80,9% → **89,5%**, Recall 87,6% → 86,0%, ID switch 114 → **80**, track sai hoàn
  toàn 278 → **46**. Hộp "duyệt luôn" 5,9%, "chỉnh nhẹ" 26,3%. Chi tiết: [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md), Phần K, và
  [MENTOR_REPORT_2026-12-12.md](MENTOR_REPORT_2026-12-12.md).
- **Luật size mới (12/12):** xe con chỉ còn sàn chiều dài, barrier lấy kích thước chuẩn (Bảng 2). mini_val: size đạt 14,1% →
  **20,0%**, "duyệt luôn" 5,9% → **8,8%**, "chỉnh nhẹ" 26,3% → 27,7%; mAP không đổi. Báo cáo `n1_01b_size2_yolo26x_1280_*`,
  chi tiết ở Phần K.8.
- **Đếm theo vật (12/12):** mini_val có 166 hộp lật nhưng chỉ ở 22 vật, 12 vật ngược ở đa số frame (thuật toán: 261 hộp, 16
  vật). Người đứng yên lệch hướng trung vị 29,8°, người đang đi 6,5°. Báo cáo `n1_01b_byobject_model_{on,off}_*`.
- **Đính chính:** cả 8 scene mini_train nằm trong dữ liệu train Gói C, nên các dòng "+ Gói C" trên mini_train là số lạc
  quan. Chỉ mini_val được giữ riêng.
- **Gói C train sạch (tối 12/12, trọng số `weights/clean_1212/`, pipeline dùng từ 13/12):** không dùng scene val, scene mini hay scene cùng
  chuyến xe. mini_train chưa thấy khi train: mAP 0,578 (thuật toán) → **0,630**, R@IoU0.5 0,495 → **0,583**. mini_val: mAP **0,754**
  (bản 11/12: 0,761), recall **0,858** (0,880), yaw **15,7°** (20,1°), hộp lật **48** (138). Trên mini_train, xe con không bớt lật so với
  thuật toán. Bảng đầy đủ: [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md), K.11.
- **50 scene val chính thức (13/12, 2.014 frame, chỉ chấm, không chỉnh theo tập này):** mAP tắt kẹp 0,413 → thuật toán 0,520 → **đang dùng
  0,605**; recall **0,822**, IoU 3D **0,565**, yaw **12,1°**, hộp lật **2,0%** (Bảng 2: 1,9%), hộp đạt size **15,7%**; vật "duyệt luôn" **4,2%**, "chỉnh nhẹ"
  **24,2%** (Bảng 2, mô phỏng). Đây là số nên trích dẫn; mini_val (0,754) chỉ có 2 scene ban ngày nên lạc quan. Báo cáo
  `n1_01b_bigval50_*` ([results/](results/)), chi tiết ở [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md), K.12.
- **Thời gian gán nhãn (13/12, đo thử, mỗi cách một người):** scene-0103 frame 000–009. Gán tay 95 phút được 87 hộp đúng
  (IoU ≥ 0,5), recall 0,39; dùng hệ thống (Auto Label rồi duyệt, sửa) 29,3 phút được 181 hộp đúng, recall 0,73. Giây trên
  mỗi hộp đúng **65,5 → 9,7**, nhanh hơn khoảng 85%. Chưa tách được khác biệt giữa người, và gán tay chưa xong hết các vật;
  bảng và giới hạn đầy đủ: [results/timing_scene-0103_f000-009.md](results/timing_scene-0103_f000-009.md), K.22.

## 3. Tool VinFast

Lệnh: `python scripts/eval_tools.py <tool> --gt guideline`. Cách đo: lấy box GT, làm nhiễu như một người gán nhãn
hoặc auto label sẽ làm sai, chạy tool, rồi so với GT. Mục tiêu "90%" lấy từ tài liệu VinFast.

| Tool | Bộ đo | Trước tool | Sau tool | Mục tiêu |
| --- | --- | --- | --- | --- |
| Fit ground | 10.748 box, 10 scene, z dịch ±0,3–1,5 m | — | **53,3%** đáy lệch < 10 cm (trung vị 9,1 cm) | ≥ 90%, chưa đạt |
| Snap this frame | 1541 box ≥ 10 điểm, ≤ 40 m (scene-0061, 0655); tâm ±0,5 m, yaw ±15°, kích thước ±20% | tâm < 0,3 m: 25,0% | **50,9%**, AOE 7,7° → 3,9° | ≥ 90%, chưa đạt |
| Snap + measure | như trên | 25,0% | 49,6% | |
| Snap the sequence | 214 track, 3486 box (scene-0061, 0655); nhiễu từng frame + kích thước cả track | tâm < 0,3 m: 28,7%, ADE 0,38 m | **71,3%**, ADE 0,27 m, AOE 2,0° | |
| Fix 180° flips | 2 frame lật mỗi track | — | precision 1,00, recall 1,00 (228 frame) | |
| CheckID, track GT bị cắt | 10 scene, 166 chỗ cắt 5–20 frame | — | precision top 10: 1,00; top-k: 0,83; recall 0,93 | precision ≥ 0,9 ở top đề xuất: đạt |
| CheckID, track thật của auto label | 10 scene, 1206 track, 136 cặp cần nối | — | precision top 20: 0,40 (0,90 khi bỏ cặp cả hai track không có GT); recall 77/136 | chưa đạt |

**Đọc số này thế nào:**
- **Fit ground** cho cùng kết quả như khi fit từ chính box GT ở 97,5% số box. Như vậy tool hồi phục gần hết độ lệch z.
  Phần còn lại là chênh giữa mặt đất đo được và đáy box GT nuScenes (lệch khoảng 10 cm, mặt đất mỗi frame nghiêng
  0,2–0,8°).
  - Theo nguồn mặt đất: L1 (vành quanh box) chiếm 47,5% box, đúng 65,8%; L4 (mặt phẳng quanh LiDAR) chiếm 10,7%,
    đúng 16,9%.
  - Theo khoảng cách: dưới 20 m đúng 68,5%, 35–50 m chỉ 24,7%.
- **Snap** một frame chỉ thấy một hai mặt xe, nên phía bị che phải đoán theo kích thước. Car chỉ đạt 38,6%, barrier
  74,3%, pedestrian 64,9%. Snap the sequence gộp nhiều frame nên tốt hơn hẳn.
- **CheckID trên track GT** giảm so với GT nuScenes gốc (top-k 0,92 → 0,83). 19 trong 37 đề xuất bị tính "sai" thực ra
  là hai track của cùng một vật, mà GT guideline tách vì vật bị che quá 6 frame. Nối các cặp này là trái guideline,
  nên CheckID cần một ngưỡng khoảng mất theo guideline: cảnh báo, nhưng không đề xuất Merge khi khoảng mất quá 6 frame.
- **CheckID trên track thật:** nối mảnh ở auto label (TRACKING.md, mục 20) đã giảm số track từ 1458 xuống 1206. Phần
  còn lại chủ yếu là track 1–2 frame của box sai: 90 cặp có cả hai track không khớp GT.

## 4. Auto QC

Lệnh: `python scripts/qc_tune.py --job-id <id>` trên job 73, 74 (task 80, 81: GT guideline của mini_val) và job 75
(task 82, scene-0061). Script coi annotation hiện có là đúng, gây lỗi giả (khoảng 8% mỗi loại), rồi đo QC bắt được bao
nhiêu. Script chỉ đọc, không ghi gì vào CVAT.

**QC bắt được lỗi giả** (ngưỡng mặc định: nổi/chìm 0,40 m, trùng IoU 0,30):

| Job (scene) | Box | Kích thước | Nổi / chìm | Trùng | Lật 180° | Báo nhầm thêm |
| --- | --- | --- | --- | --- | --- | --- |
| 73 (scene-0103) | 1514 | 100% | 95% | 93% | 99% | 0,55% |
| 74 (scene-0916) | 2063 | 100% | 98% | 97% | 97% | 0,33% |
| 75 (scene-0061) | 2093 | 100% | 99% | 98% | 98% | 0,40% |

Lỗi nổi/chìm giả lệch 0,45–1,0 m. Ngưỡng 0,30 m bắt thêm 1–2 điểm nhưng báo nhầm thêm 0,5–0,8%. Ngưỡng 0,50 m chỉ
bắt được 87–88%. "Báo nhầm thêm" phần lớn là các box kề box bị gây lỗi trong cùng track.

**QC báo gì trên chính GT** (annotation đúng theo guideline, chưa gây lỗi):

| Luật | Job 73 | Job 74 | Job 75 | Nhận xét |
| --- | --- | --- | --- | --- |
| `floating_or_sunk` | 5 (trước 386) | 4 (trước 553) | 2 | Luật mới, xem bên dưới |
| `size_abnormal` | 2 (trước 65) | 2 (trước 37) | 0 | Luật mới, xem bên dưới |
| `occluded_check` | 56 | 81 | 32 | Đúng một phần: box GT bật `occluded` theo camera nhưng LiDAR vẫn thấy rõ, hoặc ngược lại |
| `size_table` | 20 | 10 | 18 | Box GT nuScenes nằm ngoài bảng 4.3 của guideline |
| `near_range` / `sparse` | 33 | 16 | 56 | Gợi ý xem lại, đúng như thiết kế |
| `duplicate` | 0 | 0 | 13 | Cặp box GT chồng nhau, chưa xem |
| **Box bị gắn ít nhất một lỗi** | **112 (7,4%, trước 33%)** | **110 (5,3%, trước 31%)** | **110 (5,3%)** | |

QC chạy 11–17 giây mỗi job (khoảng 40 frame) khi đã có point cloud.

**Vì sao luật nổi/chìm cũ báo nhầm 1/3 số box.** GT không sai. Khung LiDAR chúc/ngóc theo xe ego tới khoảng 1° giữa hai
frame liên tiếp, nên mặt đường ở 40 m trong tọa độ cảm biến lên xuống 0,5–1,8 m. Luật cũ tin mặt phẳng đường "của
frame" khi vòng điểm quanh hộp không khớp nó, mà ở xa thì luôn không khớp. Mặt đất đo quanh hộp cũng không đủ tin ở xa:
Fit ground lệch đáy GT trên 0,3 m ở 4% box gần (dưới 20 m, nguồn L1) nhưng 40–70% box ngoài 30 m.

**Luật nổi/chìm mới** chỉ kết luận ở nơi điểm đủ để kết luận:
- **Nhảy trong track:** đáy box so với các box của cùng track trong khoảng ±2 frame. Độ cao lấy so với mặt đường dưới
  xe ego của từng frame, nên phần chúc/ngóc của cảm biến bị triệt tiêu. Trên GT chỉ 0,1% box lệch quá 0,4 m.
- **Cả track lệch đường:** trung vị khoảng cách đáy–đường trên các box mà Fit ground thấy đường quanh hộp ở ba phía
  (L1, trong 25 m), cần ít nhất 2 box. Mỗi track báo một lần. Box đơn lẻ (không thuộc track) cũng xét theo cách này.
- Nơi không thấy đường quanh hộp thì không xét độ cao tuyệt đối.
- Khi kết luận hộp "chìm", mặt đường tìm được phải đặc: còn từ 3 điểm LiDAR nằm dưới nó trong vành quanh hộp thì đó là
  mái che hoặc bục phía trên vật (gặp ở một người đi bộ GT bị báo chìm 2,1 m), không phải đường.

**Luật kích thước mới:**
- Kích thước mà bảng 4.3 của guideline chấp nhận (cộng sai số cho phép) thì không coi là bất thường.
- Một track giữ một kích thước nên chỉ báo một lần cho mỗi kích thước khác nhau, không báo lại ở mọi frame.
- `size_table` không báo lại vật mà `size_abnormal` đã báo.

**Luật `points_outside` (12/12):** nhiều điểm của vật nằm ngay ngoài hộp (vành 0,3 m, bỏ 35% chiều cao dưới cùng, từ 20 điểm,
tỉ lệ ngoài hộp ≥ 30%). Track sai ở đa số frame chỉ báo một lần. Đo offline trên GT guideline, mỗi hộp một lỗi giả:

| | Báo nhầm trên GT | Hộp nhỏ hơn 25–40% | Hộp lệch ngang 0,4–0,7 bề rộng |
| --- | ---: | ---: | ---: |
| mini_train (chọn ngưỡng, 1889 / 6938 hộp đủ điểm) | 0,43% | 61% | 15% |
| mini_val (xác nhận, 856 / 3577 hộp đủ điểm) | 0,42% | 64% | 21% |

Cột lỗi chỉ tính hộp đủ điểm. Trên GT mini_val, luật báo 6 mục trong danh sách QC.

## 5. Lịch sử

Các mốc trên GT nuScenes gốc (02/12–08/12), bảng 5 tiêu chí ngày 08/12 với 2D cũ, các biến thể 2D và mọi thử nghiệm đã
bỏ: [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md).

## 6. Kịch bản demo và cách đo lại

Tài liệu cho buổi trình bày. Phần demo đi qua một vòng **dựng → duyệt → soát → nộp** trong CVAT. Phần đo lấy các số
mentor yêu cầu:

- giây mỗi cuboid;
- tỉ lệ chấp nhận không sửa;
- điểm theo 5 tiêu chí reviewer của guideline;
- độ chính xác của Auto QC.


### Chuẩn bị

- CVAT đã deploy bằng `./cvat-ui-integration/build-and-deploy.sh` (có Auto Label, review tools, VinFast tools, theme).
  Kiểm tra bằng `curl -s http://localhost:8080/autolabel/api/health`.
- Sau khi sửa code Python, khởi động lại sidecar (`docker restart cvat_autolabel`) để code mới có hiệu lực. Sau khi
  sửa `.env`, chạy lại `./cvat-ui-integration/build-and-deploy.sh --backend-only --dev` (`docker restart` không nạp lại
  `.env`).
- Chọn preset 2D trong `.env` ([DEPLOYMENT.md](DEPLOYMENT.md)): mặc định YOLO26m-seg ONNX trên CPU (~15 phút cho 40
  frame); muốn giống Pilot và nhanh thì bật GPU bridge (YOLO26x-seg).
- Máy chạy demo nên có hai file `.onnx` trong `weights/clean_1212/`: thiếu thì auto label vẫn chạy nhưng hộp kém khít và xe
  đứng yên lật hướng nhiều hơn. Kiểm tra bằng
  `curl -s http://localhost:8080/autolabel/api/health` (trường `optional_weights`); dashboard cũng cảnh báo trước khi chạy.
- Hỗ trợ cả 2 cách tạo task CVAT 3D:
  - Tạo sẵn bằng `scripts/nuscenes_prepare_cvat_task.py --create-task` (nhúng `# NUSCENES_*` trong `.pcd`, hoặc dùng thêm `--plain-pcd --include-calib nuscenes_meta` để tạo ZIP `.pcd` thuần).
  - Hoặc tạo task thủ công trên CVAT từ file ZIP bình thường (`.pcd` thuần không sửa header + `related_images/` + thư mục `calib/*.json`, bộ JSON `v1.0-mini/*.json`, hoặc sidecar `.jpg.json` chuẩn CVAT/Supervisely): backend tự đọc trực tiếp từ `cvat_data` (chỉ đọc), nên Auto-label, chiếu hộp 3D→2D, Best-View Camera, Global Map và toàn bộ Mi-CVAT tools đều chạy bình thường.
  - Với task `.pcd` thuần không có ảnh camera/calib: toàn bộ tool LiDAR (Fit ground, Snap, Track, CheckID, Global Map) vẫn chạy mượt bằng `identity` / ước lượng ego-motion ICP.
- Ngay trong drawer **Auto Label**, có thể chọn trực tiếp chuẩn **Annotation guideline** trên cùng 1 task: `VF Guideline (mô phỏng)` (8 class, pitch/roll theo đường) hoặc `nuScenes standard` (đủ 10 class gồm `traffic_cone`, hộp đứng thẳng `pitch=roll=0`).
- Project **12 "nuScenes-mini — guideline GT"** (task 80–89) chứa GT đã viết lại theo guideline cho cả 10 scene. Dùng
  project này để xem một bản gán nhãn đúng guideline trông thế nào, và để so với prelabel.
  - Task 80–81 là mini_val, task 82–89 là mini_train.
  - GT nằm ở nguồn `manual`, nên nếu chạy Auto Label lên các task này, box mới sẽ nằm chồng lên GT. Muốn demo dựng
    tự động thì tạo task mới.

### Kịch bản demo (khoảng 6 phút)

1. **Vấn đề (1 phút).** Mở một frame trống và vẽ tay một cuboid cho một chiếc xe: kéo hộp, chỉnh ở 3 view
   Top / Side / Front, mở từng ảnh camera để xác nhận class. Bấm giờ để người xem thấy vì sao chậm.
2. **Dựng tự động (1 phút).** Bấm **Auto Label** trên header → chọn task → *Start Auto-Labeling* →
   *Upload to Original CVAT Task* → *Reload CVAT*.
   - Prelabel xuất hiện cho cả chuỗi frame, có track và đúng 8 class của guideline.
   - Vật bị che tối đa 6 frame giữ ID, box nội suy có `occluded` bật.
3. **Duyệt (2 phút).** Bấm vào một chiếc truck: các camera thấy nó tự dồn lên đầu ("best view"), hộp được chiếu lên
   ảnh để đối chiếu. Sửa nhanh một hộp sai bằng tool Auto ▸ (Snap, Fit ground, Snap the sequence), chấp nhận các hộp
   đúng. Thời gian duyệt được ghi tự động.
4. **Soát (1 phút).** Mở lại Auto Label → **Auto QC** → *Run Auto QC*.
   - Lỗi xếp POOR trước. Mỗi lỗi ghi tiêu chí reviewer (Taxonomy & Completeness, Cuboid Accuracy, Heading & Yaw, Size
     Consistency, Track ID & Interpolation; hiện khi rê chuột) và loại vấn đề của guideline (UNCERTAIN_CLASS,
     LOW_VISIBILITY…).
   - Mục "Check first" là prelabel chưa ai sửa mà pipeline không chắc.
   - Bấm một lỗi: CVAT nhảy tới đúng frame và chọn sẵn hộp.
   - Thẻ **QC overview** đếm lỗi theo 5 tiêu chí, cộng số cặp CheckID nghi đổi ID.
5. **Kết quả (1 phút).** Mục **Review timing** cho giây mỗi hộp và tỉ lệ chấp nhận không sửa, tách prelabel
   (`auto`) với hộp vẽ tay (`manual`). Đặt cạnh số vẽ tay ở bước 1 và bảng điểm trong
   [EVALUATION.md](EVALUATION.md).

### Đo baseline vẽ tay so với duyệt prelabel

> Nhóm đã đo thử theo cách đơn giản hơn (một người gán tay, một người dùng hệ thống, 10 frame): kết quả ở
> [results/timing_scene-0103_f000-009.md](results/timing_scene-0103_f000-009.md). Thiết kế chín task dưới đây vẫn sẵn trên CVAT local.

Chín task đã tạo sẵn trong project "N1-01B đo thời gian gán nhãn" trên CVAT ở máy (`scripts/timing_study.py`).

**Người làm:**
1. Mỗi người đăng nhập bằng tài khoản riêng và làm 3 task mang số của mình ("Người 1 · bài 1", "bài 2", "bài 3"), đúng thứ
   tự. Chỉ có một người thì làm 3 task của Người 1; kết quả khi đó còn lẫn khác biệt giữa các đoạn.
2. Trước khi tính giờ, tập vài phút trên một task khác.
3. Gán mọi vật nhìn thấy trong point cloud (đã cắt ở 30 m) trên cả 5 frame, theo guideline, vẽ bằng **Track**. Bài "Duyệt
   nhãn máy" thì kiểm tra hết, sửa hộp sai, xoá hộp thừa, thêm vật sót.
4. Cả ba bài được dùng mọi tool như nhau (Snap, Fit ground, Apply to all, lật cả track). Không bấm Auto Label.
5. Làm một mạch, rồi bấm Save. Dừng tay quá 20 giây thì đồng hồ tự bỏ qua.

**Lấy kết quả:** `python scripts/timing_study.py report` (lưu ở `datasets/nuscenes_cvat/timing_study/report.md`).

- So bằng **giây / hộp đúng**, kèm recall và precision sau khi sửa.
- Mục Review timing trên dashboard vẫn cho giây mỗi hộp của từng job. Số đó chỉ tính lúc hộp được chọn, nên không dùng để
  so với vẽ tay.

### Số đo chất lượng

| Câu hỏi | Lệnh | Kết quả lưu ở |
| --- | --- | --- |
| Viết lại GT nuScenes theo guideline | `python scripts/guideline_gt_eval.py --stage convert` | `datasets/nuscenes_cvat/guideline_gt/` |
| N1-01B hai bảng (nuScenes thuần / mô phỏng guideline) | `python scripts/eval_n1_01b_report.py --split mini_val --cache-dir datasets/nuscenes_cvat/cache/det2d_yolo26x_seg_1280 --cache-only` | `datasets/nuscenes_cvat/eval/n1_01b_report_<split>.md` |
| Prelabel đạt bao nhiêu theo 5 tiêu chí | `python scripts/guideline_gt_eval.py --stage score --split mini_val` (và `mini_train`) | `datasets/nuscenes_cvat/eval/guideline_score_<split>.md` |
| Tool VinFast sửa được bao nhiêu | `python scripts/eval_tools.py {ground,snap,track,checkid,checkid-real} --gt guideline` | `--json <file>` |
| Auto QC bắt được bao nhiêu lỗi | `python scripts/qc_tune.py --job-id <id>` (job có GT, ví dụ job 73 / 74) | `--json <file>` |

Cần bộ nuScenes v1.0-mini tại `datasets/nuscenes` (`https://www.nuscenes.org/data/v1.0-mini.tgz`, 4,2 GB, giấy phép
CC BY-NC-SA 4.0, chỉ dùng phi thương mại).
