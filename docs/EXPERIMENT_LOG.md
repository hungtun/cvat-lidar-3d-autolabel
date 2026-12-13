# Nhật ký thực nghiệm (Progression Log)

Mọi mốc số liệu của auto label 3D, từ bản tune đầu tiên (02/12) tới Pilot N1-01B (10/12), gom về một chỗ để trích
thẳng vào báo cáo N1-01B. Chi tiết kỹ thuật của từng lần sửa nằm ở [TRACKING.md](TRACKING.md) (số mục giữ nguyên);
điểm hiện tại nằm ở [EVALUATION.md](EVALUATION.md).

**Quy ước chung**

- mini_val = scene-0103, scene-0916 (81 frame). Chỉ dùng để kiểm tra, không chọn tham số trên đó.
- mini_train = 8 scene còn lại (323 frame, có 3 scene đêm / mưa). Dùng để chọn tham số, nên số lạc quan hơn.
- **Ba thước đo khác nhau theo thời gian, không so thẳng số của phần này với phần kia:**
  - Phần A (02/12–08/12): GT nuScenes gốc, bộ chấm cũ của `nuscenes_tune_eval.py` (10 class, có cone).
  - Phần B (08/12): GT nuScenes viết lại theo guideline, 5 tiêu chí reviewer (`guideline_gt_eval.py`).
  - Phần C (09/12–10/12): bộ chấm hai bảng N1-01B (`scripts/eval_n1_01b_report.py`). Bảng 1 tắt 4 luật riêng của
    guideline (`--nuscenes-native`: bỏ lọc hàng rào, gộp người lái, luật che khuất, fit mặt đất); Bảng 2 bật cả 4.
- **Bảng 2 là "Mô phỏng Guideline trên dữ liệu `nuScenes`", không phải dữ liệu VinFast thật.**

**Tóm tắt một dòng (mini_val):** mAP 0,403 / NDS 0,416 (02/12, thước A) → 0,569 / 0,549 (08/12, thước A) →
Baseline C3 0,5469 / 0,5757 → **Pilot 0,6206 / 0,6142** (thước C, Bảng 1).

---

## Phần A — Pipeline 3D trên GT nuScenes gốc (02/12–08/12, 2D cũ: YOLOv8s-seg + YOLO-World)

Số là trước → sau của từng lần sửa, đo tại thời điểm sửa. "val" = mini_val, "train" = mini_train.

| Ngày | TRACKING | Thay đổi | Số đo |
| --- | --- | --- | --- |
| 02/12 | — | Bản tune đầu tiên | val mAP 0,403, NDS 0,416 |
| 04/12 | §2 | Tracking "đứng yên trước" cho xe và xe hai bánh | val xe: đổi ID 112 → 40; mảnh/vật 1,99 → 1,31; BEV IoU ≥ 0,7: 49% → 73%; mAP 0,403 → 0,443, NDS 0,453; xe lật 41,7% |
| 04/12 | §4 | Dọn cuối chuỗi (bỏ track yếu, gỡ hộp va chạm) | val: cặp va chạm nặng 36 → 4; precision 0,737 → 0,799 |
| 05/12 | §6 | Gộp sweep LiDAR (opt-in, mặc định **tắt**) | 3 sweep: F1 +0,005 train, +0,006 val; 10 sweep thẳng: F1 val 0,718 → 0,624 |
| 05/12 | §7 | Bật mask, reproj 0,5, người đi theo vận tốc, luật làn 4 m, xe ngang quay về cảm biến | val precision 0,829 → 0,862 (mask); AOE người 1,39 → 0,63; xe lật 41,7% → 20,9%; mAP 0,440, NDS 0,467 |
| 05/12 | §8 | Tách đầu kéo + rơ-moóc | train: trailer đúng 0 → 41, mAP 0,183 → 0,254 |
| 05/12 | §9 | Bỏ box xe dựng trên mặt tường (xe trong gương) | train: −108 box, không mất xe đúng; val: −61 box, mất 5 xe đúng |
| 05/12 | §10 | Bus ngắn: camera quyết định độ dài | shuttle 9,82 → 7,42 m; bus AP train 0,244 → 0,259 |
| 06/12 | §11 | Điền vật đứng yên vào frame bị sót (static fill) | val mAP 0,439 → 0,557, recall 0,632 → 0,759; train mAP 0,256 → 0,293; NDS val 0,535 |
| 06/12 | §12 | Barrier / cone: kích thước theo prior, luật tường | train barrier AP 0,156 → 0,220, ASE 0,583 → 0,264 |
| 07/12 | §13 | Bộ dò 2D 4 lớp trên nuImages (YOLOv8s), thay barrier + construction_vehicle | 2D mAP50: cone 0,919, barrier 0,847, cv 0,671, trailer 0,414. train mAP 0,304 → 0,361; barrier AP 0,220 → 0,605; cv AP 0 → 0,146 |
| 07/12 | §14 | Barrier: bỏ box trùng lệch hướng, hạ điểm track ngắn | train barrier AP 0,605 → 0,630 (−531 box, mất 21 box đúng) |
| 07/12 | §15 | Xe tải liền khối không bị tách nhầm | train mAP 0,364 → 0,381; trailer AP 0,652 → 0,778 |
| 07/12 | §16 | Hướng xe con đứng yên theo hình dạng | val lật 18,9% → 13,7%; car AOE 0,84 → 0,58 |
| 07/12 | §17 | Hướng xe từ camera (Orient Anything), bỏ phiếu theo track | val lật 13,7% → 9,6%, NDS 0,541 → 0,571; truck AOE 1,31 → 0,03; train lật 9,1% → 6,7% |
| 07/12 | §18 | Gộp người lái vào box xe hai bánh | val precision pedestrian 0,841 → 0,866, recall không đổi |
| 07/12 | §19 | Barrier chỉ giữ khối, bỏ hàng rào (CLIP) | train: bỏ 11/11 track hàng rào thật, ~50 box không phải barrier, 2 track khối |
| 08/12 | §20 | Che khuất ≤ 6 frame giữ ID, nối mảnh track | val: lỗ trong track 134 → 0; mAP 0,558 → 0,569, NDS 0,536 → 0,549 (lần chạy riêng); train mAP 0,381 → 0,386 |
| 08/12 | §21 | Xuất theo guideline: 8 class, không thuộc tính | (đổi định dạng, không đổi điểm) |

Ghi chú: NDS 0,536 trước khi sửa §20 đo trong một lần chạy riêng, khác dòng 07/12 (0,571), nên không nối hai dòng.

## Phần B — Auto label theo 5 tiêu chí reviewer (08/12, GT viết lại theo guideline, 2D cũ)

Lệnh: `python scripts/guideline_gt_eval.py --stage score --split <split>`. Lưu ở
`datasets/nuscenes_cvat/eval/guideline_score_<split>.{json,md}`. Đây là mốc trước khi đổi 2D; Bảng 2 ở phần C là cùng
bộ luật, chạy lại trên code và 2D mới.

| Tiêu chí | Số đo | mini_val | mini_train |
| --- | --- | --- | --- |
| Taxonomy & Completeness | mAP | **0,655** | 0,397 |
| | Recall / Precision | 0,764 / 0,898 | 0,632 / 0,748 |
| | Box ngoài tầm của class | 0 | 2 |
| Cuboid Accuracy | Sai số tâm, trung vị | 0,18 m | 0,19 m |
| | Sai số đáy, trung vị / trong 10 cm | 8,3 cm / 56% | 8,1 cm / 59% |
| | Cả 3 chiều trong dung sai (xe 5%, khác 10%) | 9,1% | 9,5% |
| Heading & Yaw | Box quay ngược hướng | 9,5% | 6,4% |
| | Sai số hướng trung bình | 30,1° | 20,6° |
| Size Consistency | Track có L/W/H đổi quá 5% | 0,3% | 0,2% |
| Track ID & Interpolation | Đổi ID / số track GT | 81 / 210 | 267 / 522 |
| | ID dự đoán phủ nhiều track GT | 22 | 55 |
| | Lỗ trong track dự đoán | 0 | 0 |
| | `occluded`: precision / recall | 0,74 / 0,26 | 0,71 / 0,30 |

| Class | mini_val: GT / AP / R / P | mini_train: GT / AP / R / P |
| --- | --- | --- |
| Car | 2113 / 0,673 / 0,77 / 0,93 | 3200 / 0,524 / 0,65 / 0,84 |
| Truck | 95 / 0,854 / 0,92 / 0,76 | 379 / 0,227 / 0,50 / 0,44 |
| Bus | 33 / 0,598 / 0,73 / 1,00 | 193 / 0,260 / 0,48 / 0,64 |
| Trailer | không có | 51 / 0,778 / 0,80 / 0,91 |
| Construction_vehicle | không có | 134 / 0,146 / 0,38 / 0,84 |
| Pedestrian | 1078 / 0,695 / 0,77 / 0,87 | 2698 / 0,497 / 0,59 / 0,88 |
| Two_wheels | 258 / 0,457 / 0,62 / 0,82 | 283 / 0,129 / 0,27 / 0,79 |
| Barrier | không có | 1107 / 0,614 / 0,86 / 0,55 |

Đọc số: mini_val cao hơn mini_train vì hai scene val ban ngày, nhiều xe đỗ; mini_train có 3 scene đêm, dốc
(scene-0553), nhiều truck / bus / barrier. "Cả 3 chiều trong dung sai" chỉ ~9% vì tiêu chí rất chặt (5% cho xe) và
LiDAR chỉ thấy 1–2 mặt. `occluded` recall thấp vì 2/3 box occluded của GT đến từ đánh giá camera "thấy 0–40%", LiDAR
không đo được.

## Phần C — N1-01B: 2D thống nhất 10 class (YOLO26-seg) + frustum 3D (09/12–10/12)

### C.1 Huấn luyện 2D (nuImages, loại các chuyến xe của nuScenes-mini)

| Model | Huấn luyện | Box mAP50 / 50-95 | Mask mAP50 / 50-95 | Ghi chú |
| --- | --- | --- | --- | --- |
| YOLOv8s 4 lớp (07/12, §13) | 30 ep, 1280, Colab A100 | cone .919, barrier .847, cv .671, trailer .414 (mAP50 từng lớp) | — | Chỉ thay barrier + cv trong luồng 2D cũ |
| RT-DETR-x 10 lớp | dừng sớm | không ổn định | — | **Bỏ**: `optimizer=auto` đẩy LR lên ~0,029, Transformer dao động; không có mask |
| **YOLO26x-seg 10 lớp** | 16 ep, 1280, toàn bộ nuImages (60.991 ảnh train, ×2 ảnh đêm, 544K mask RLE), A100 | **0,7895 / 0,5716** (14.953 ảnh val) | **0,7613 / 0,4784** | Model chính trên GPU / MPS |
| YOLO26m-seg 10 lớp | 17/18 ep (hội tụ), 1280, A100 | 0,7657 / 0,5466 (`val_fast`, 3.000 ảnh) | 0,7293 / 0,4504 | Fallback CPU, có bản ONNX 90 MB |

Box mAP50 theo lớp của YOLO26x-seg: car 0,903, motorcycle 0,896, traffic_cone 0,882, pedestrian 0,844, barrier 0,836,
bicycle 0,819, bus 0,790, truck 0,789, construction_vehicle 0,682, trailer 0,454. Log huấn luyện (`results.csv`) còn ở
`runs/colab_2d/<run>/`.

### C.2 Các biến thể 3D C1 / C2 / C3 (module FGR + SLF, `frustum_geometry.py`)

| Mốc | Nội dung | Số đo lưu được |
| --- | --- | --- |
| C1 | Adaptive frustum grow (SLF) | Không có JSON lưu riêng |
| C2 | FGR stage II ray proposal | Không có JSON lưu riêng. Bật FGR trên 323 frame mini_train: **−1,34% mAP, −1,47% NDS** → giữ `enable_fgr_ray_proposal=false` (kiểm lại với box YOLO26x-seg, vẫn tắt) |
| C3 | Adaptive grow + SLF occlusion-aware Mask Dice + front-ray visibility (`front_ray_weight` 0,35) | **Trước hậu xử lý chuỗi:** val mAP / NDS 0,4347 / 0,4610; train 0,3650 / 0,4256. Sau toàn bộ hậu xử lý: dòng "Baseline C3" ở C.3 |

"Baseline C3" trong các báo cáo N1-01B = code 3D C3 + cache 2D cũ (`cache/det2d`, YOLOv8s-seg + YOLO-World + nuImages
4 lớp). Mốc "ground" (`ground_mode=field`) đã thử trước đó và giữ `ransac`; không có số đo lưu riêng.

### C.3 Bảng N1-01B: từ Baseline C3 qua các biến thể 2D tới Pilot

Sinh từ `datasets/nuscenes_cvat/eval/n1_01b_*.json` (mỗi dòng có `.md` cùng tên). "3D mặc định" = cấu hình 3D trước khi
tune cho YOLO26; "3D tuned" = `nuscenes_tuned_config.json` hiện tại (C.4).

**Bảng 1 — `nuScenes` thuần (10 class), mini_val**

| Cấu hình | mAP | NDS_proxy | R@2m / P@2m | IoU 3D mean / median | R@IoU0.25 / 0.50 | Yaw err (°) | mAOE (°) | Flip% |
| :--- | ---: | ---: | :---: | :---: | :---: | ---: | ---: | ---: |
| Baseline C3 (2D cũ, 3-model) | 0.5469 | 0.5757 | 0.764 / 0.838 | 0.489 / 0.511 | 0.663 / 0.401 | 31.54 | 30.3 | 10.5% |
| YOLO26m-seg 1280, 3D mặc định | 0.6010 | 0.5865 | 0.808 / 0.809 | 0.472 / 0.502 | 0.671 / 0.405 | 35.12 | 35.6 | 12.6% |
| YOLO26x-seg 1600, 3D mặc định | 0.5878 | 0.5980 | 0.798 / 0.821 | 0.474 / 0.508 | 0.660 / 0.409 | 32.28 | 28.2 | 10.0% |
| YOLO26x-seg 1280 + SAM 2.1b, 3D mặc định | 0.6279 | 0.6023 | 0.814 / 0.835 | 0.478 / 0.502 | 0.686 / 0.410 | 37.23 | 36.4 | 12.3% |
| YOLO26x-seg 1280, 3D mặc định | 0.6282 | 0.6105 | 0.810 / 0.833 | 0.469 / 0.497 | 0.660 / 0.400 | 34.71 | 33.0 | 10.3% |
| **Pilot: YOLO26x-seg 1280 + 3D tuned** | 0.6206 | 0.6142 | 0.807 / 0.842 | 0.472 / 0.502 | 0.661 / 0.406 | 33.22 | 29.3 | 9.5% |
| CPU fallback: YOLO26m-seg 1280 + 3D tuned | 0.5859 | 0.5741 | 0.796 / 0.813 | 0.476 / 0.507 | 0.666 / 0.407 | 33.97 | 37.0 | 11.9% |

**Bảng 2 — Mô phỏng Guideline trên `nuScenes` (8 class, *không phải dữ liệu VF thật*), mini_val**

| Cấu hình | mAP | Recall / Precision | IoU 3D mean | R@IoU0.50 | Size trong dung sai | Đáy ≤10 cm | Yaw err (°) | Flip% | ID switch | Track dự đoán |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline C3 (2D cũ, 3-model) | 0.6376 | 0.783 / 0.839 | 0.534 | 0.498 | 8.8% | 55.7% | 32.86 | 11.3% | 122 | 391 (GT 210) |
| YOLO26m-seg 1280, 3D mặc định | 0.6831 | 0.817 / 0.820 | 0.516 | 0.487 | 8.8% | 56.8% | 36.19 | 13.3% | 156 | 459 (GT 210) |
| YOLO26x-seg 1600, 3D mặc định | 0.6825 | 0.807 / 0.817 | 0.517 | 0.483 | 7.5% | 55.7% | 34.29 | 10.8% | 157 | 455 (GT 210) |
| YOLO26x-seg 1280 + SAM 2.1b, 3D mặc định | 0.7226 | 0.820 / 0.833 | 0.522 | 0.504 | 8.4% | 55.9% | 38.75 | 13.1% | 124 | 450 (GT 210) |
| YOLO26x-seg 1280, 3D mặc định | 0.7214 | 0.813 / 0.829 | 0.511 | 0.478 | 8.3% | 57.7% | 36.42 | 11.2% | 151 | 450 (GT 210) |
| **Pilot: YOLO26x-seg 1280 + 3D tuned** | 0.7177 | 0.815 / 0.836 | 0.513 | 0.486 | 8.2% | 56.5% | 34.71 | 10.1% | 154 | 447 (GT 210) |
| CPU fallback: YOLO26m-seg 1280 + 3D tuned | 0.6634 | 0.807 / 0.826 | 0.520 | 0.487 | 7.9% | 57.2% | 34.90 | 12.4% | 152 | 450 (GT 210) |

**Bảng 1 — `nuScenes` thuần (10 class), mini_train**

| Cấu hình | mAP | NDS_proxy | R@2m / P@2m | IoU 3D mean / median | R@IoU0.25 / 0.50 | Yaw err (°) | mAOE (°) | Flip% |
| :--- | ---: | ---: | :---: | :---: | :---: | ---: | ---: | ---: |
| Baseline C3 (2D cũ, 3-model) | 0.3916 | 0.4423 | 0.646 / 0.708 | 0.468 / 0.495 | 0.544 / 0.317 | 22.18 | 43.6 | 7.4% |
| YOLO26x-seg 1280, 3D mặc định | 0.4834 | 0.5063 | 0.736 / 0.677 | 0.464 / 0.493 | 0.618 / 0.360 | 21.06 | 38.0 | 6.8% |
| **Pilot: YOLO26x-seg 1280 + 3D tuned** | 0.4898 | 0.5144 | 0.732 / 0.718 | 0.471 / 0.498 | 0.626 / 0.363 | 20.26 | 38.1 | 6.8% |
| CPU fallback: YOLO26m-seg 1280 + 3D tuned | 0.4754 | 0.4950 | 0.737 / 0.733 | 0.470 / 0.502 | 0.623 / 0.371 | 23.13 | 43.0 | 8.6% |

**Bảng 2 — Mô phỏng Guideline trên `nuScenes` (8 class, *không phải dữ liệu VF thật*), mini_train**

| Cấu hình | mAP | Recall / Precision | IoU 3D mean | R@IoU0.50 | Size trong dung sai | Đáy ≤10 cm | Yaw err (°) | Flip% | ID switch | Track dự đoán |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline C3 (2D cũ, 3-model) | 0.4143 | 0.645 / 0.719 | 0.501 | 0.375 | 9.4% | 57.5% | 22.10 | 7.3% | 318 | 1005 (GT 522) |
| YOLO26x-seg 1280, 3D mặc định | 0.5023 | 0.737 / 0.700 | 0.494 | 0.421 | 8.1% | 57.7% | 21.19 | 6.6% | 403 | 1234 (GT 522) |
| **Pilot: YOLO26x-seg 1280 + 3D tuned** | 0.5070 | 0.735 / 0.726 | 0.503 | 0.428 | 7.9% | 57.8% | 20.79 | 6.5% | 353 | 1149 (GT 522) |
| CPU fallback: YOLO26m-seg 1280 + 3D tuned | 0.4909 | 0.738 / 0.732 | 0.500 | 0.431 | 7.8% | 57.3% | 23.97 | 8.7% | 360 | 1188 (GT 522) |

### C.4 Những gì đổi trong cấu hình 3D của Pilot (tune trên mini_train, kiểm trên mini_val)

| Thay đổi | Lý do / số đo |
| --- | --- |
| `use_mask_classes` 6 → 9 lớp (+trailer, +construction_vehicle, +barrier; cone vẫn theo bbox) | construction_vehicle precision 0,806 → 0,966, IoU 0,383 → 0,469; barrier precision 0,460 → 0,558, IoU 0,365 → 0,394 |
| `camera_heading_classes` + motorcycle, + bicycle | val: motorcycle lật 49,5% → 36,7%, mAOE 33,0° → 29,3° |
| `enable_fgr_ray_proposal` giữ `false` | xem C.2 |
| `conf_thresholds` chỉnh lại cho xác suất của YOLO26x-seg (tối đa `0,65·NDS_proxy + 0,35·F1@2m` trên 323 frame train) | car 0,18 → 0,45; truck 0,30 → 0,40; construction_vehicle 0,22 → 0,15; motorcycle 0,14 → 0,35; bicycle 0,40 → 0,22; traffic_cone 0,08 → 0,15; barrier 0,06 → 0,22; bus 0,22, trailer 0,30, pedestrian 0,12 giữ nguyên |
| `enable_adaptive_frustum_grow` (7 lớp xe), `enable_occlusion_mask_dice` (5 lớp xe), `front_ray_weight` 0,35 | Module C3 |

### C.5 Đọc kết quả Pilot so với Baseline C3 (mini_val)

- **Tăng:** Bảng 1 mAP +0,0737, NDS_proxy +0,0385, R@2m 0,764 → 0,807, P@2m 0,838 → 0,842, R@IoU0.5 0,401 → 0,406;
  Bảng 2 mAP +0,0801, recall 0,783 → 0,815. mini_train tăng mạnh hơn: Bảng 1 mAP +0,0982, NDS +0,0721; Bảng 2 mAP
  +0,0927.
- **Giảm nhẹ:** IoU 3D trung bình 0,489 → 0,472 (−0,016) và Yaw err 31,54° → 33,22° (+1,68°). Lý do: Pilot bắt thêm
  nhiều vật nhỏ, ít điểm mà baseline bỏ sót. Số TP @2 m tăng: pedestrian 801 → 880 (+79), motorcycle 147 → 188 (+41),
  traffic_cone 19 → 26 (+7), bicycle 9 → 15 (+6); car chỉ +7. Các box mới này khó khít nên IoU trung bình của chính
  các lớp đó thấp hơn (motorcycle 0,357 → 0,291, pedestrian 0,437 → 0,411); car giữ nguyên (0,520 → 0,523).
- **Pilot so với YOLO26x-seg + 3D mặc định trên mini_val:** mAP 0,6282 → 0,6206 (−0,0076) nhưng NDS 0,6105 → 0,6142,
  Yaw 34,71° → 33,22°, mAOE 33,0° → 29,3°, lật 10,3% → 9,5%. Tham số được chọn trên mini_train (mAP 0,4834 → 0,4898,
  NDS 0,5063 → 0,5144), nên mini_val chỉ dùng để xác nhận, không chỉnh theo nó.
- **Còn yếu (mục tiêu đợt sau):** số track dự đoán 447 so với 210 track GT (~2,1×), ID switch 154 (val) / 353 (train);
  kích thước trong dung sai 8,2%; motorcycle lật 36,7% và IoU 0,291; construction_vehicle lật ~73% (train).

### C.6 Chế độ CPU fallback (Docker mặc định)

Docker CPU chạy YOLO26m-seg ONNX 1280 + `yolov8s-pose`, với cùng `nuscenes_tuned_config.json` (ngưỡng tune theo
YOLO26x). Số trong C.3 dòng "CPU fallback" chấm trên cache `det2d_yolo26m_seg_1280` (cache dựng với pose `yolo26x-pose`,
nên phần pose không trùng hệt Docker).

| | mini_val (Bảng 1) | mini_train (Bảng 1) |
| --- | --- | --- |
| CPU fallback so với Pilot | mAP 0,5859 / 0,6206 (−0,035), NDS 0,5741 / 0,6142 (−0,040), lật 11,9% / 9,5% | mAP 0,4754 / 0,4898 (−0,014), NDS 0,4950 / 0,5144 (−0,019), lật 8,6% / 6,8% |
| CPU fallback so với Baseline C3 (2D cũ) | mAP +0,039, NDS −0,002 | mAP +0,084, NDS +0,053 |

- Trên mini_val, YOLO26m + cấu hình tuned **thấp hơn** YOLO26m + 3D mặc định (mAP 0,5859 so với 0,6010, NDS 0,5741 so
  với 0,5865, mAOE 37,0° so với 35,6°). Ngưỡng `conf_thresholds` được tune cho xác suất của YOLO26x-seg; YOLO26m cần
  bộ ngưỡng riêng (tune trên mini_train). Chưa làm trong đợt dọn dẹp 10/12 vì không đổi logic / cấu hình 3D.
- Bảng 2 (mô phỏng guideline): mini_val mAP 0,6634 (Pilot 0,7177, Baseline 0,6376); mini_train 0,4909 (Pilot 0,5070,
  Baseline 0,4143).
- Báo cáo: `datasets/nuscenes_cvat/eval/n1_01b_cpu_yolo26m_1280_tuned_<split>.{json,md}`.

### C.7 Tốc độ 2D đo được (ảnh nuScenes 1600×900)

| Runtime | Model, `imgsz` | Tốc độ | ≈ 240 ảnh (1 task) |
| --- | --- | ---: | ---: |
| Colab A100-40GB | YOLO26x-seg `.pt` 1280, FP16 | ~0,010 s/ảnh | ~2,5 s GPU (~20 s cả tar + pose) |
| Apple M2 MPS | YOLO26x-seg `.pt` 1280, FP32 | 0,84 s/ảnh | ~3,4 phút (0 CU) |
| Apple M2 CPU | YOLO26m-seg `.pt` 960 | 0,742 s/ảnh | ~3,0 phút |
| Apple M2 CPU | YOLO26m-seg `.onnx` 1280 | 2,569 s/ảnh | ~10,3 phút |
| Apple M2 CPU | YOLO26m-seg `.pt` 1280 | 3,185 s/ảnh | ~12,7 phút |
| Apple M2 CPU | YOLO26x-seg `.pt` 1280 | 6,253 s/ảnh | ~25,0 phút |
| **Docker `cvat_autolabel` (arm64 CPU)** | **YOLO26m-seg `.onnx` 1280, ORT 1.32** | **3,718 s/ảnh** | **~14,9 phút (mặc định)** |
| Docker `cvat_autolabel` (arm64 CPU) | YOLO26m-seg `.pt` 1280 | 4,716 s/ảnh | ~18,9 phút |
| Docker `cvat_autolabel` (arm64 CPU) | YOLO26m-seg `.pt` 960 | 2,628 s/ảnh | ~10,5 phút (nhanh nhất; chưa chấm 3D) |

### C.8 Chạy thật trên CVAT local (10/12, Project 11, task 70–79)

YOLO26x-seg 1280 qua GPU bridge Colab T4 + cấu hình Pilot, upload `replace_auto_only`: **1.594 track / 11.645
cuboid trong 2.142 s (0,77 CU)**. GT đối chiếu ở Project 12 (task 80–89, chỉ đọc).

| Task | Scene | Frame | Track dự đoán | Cuboid | Thời gian | Track GT |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 70 | mini_val scene-0103 | 40 | 243 | 1.607 | 309,9 s | 109 (#80) |
| 71 | mini_val scene-0916 | 41 | 218 | 1.902 | 274,3 s | 169 (#81) |
| 72 | scene-0061 | 39 | 294 | 2.216 | 246,4 s | 129 (#82) |
| 73 | scene-0553 | 41 | 90 | 1.054 | 198,0 s | 28 (#83) |
| 74 | scene-0655 | 41 | 227 | 1.374 | 260,3 s | 118 (#84) |
| 75 | scene-0757 | 41 | 74 | 612 | 175,2 s | 24 (#85) |
| 76 | scene-0796 | 40 | 88 | 442 | 153,9 s | 44 (#86) |
| 77 | scene-1077 (đêm) | 41 | 137 | 484 | 158,3 s | 66 (#87) |
| 78 | scene-1094 (đêm mưa) | 40 | 165 | 1.268 | 193,7 s | 84 (#88) |
| 79 | scene-1100 (đêm) | 40 | 58 | 688 | 167,6 s | 29 (#89) |

Chỉ số "Thời gian / cuboid" của N1-01B cần người dùng sửa 1–2 task trên CVAT với Review timing log, rồi truyền
`--time-baseline-sec` / `--time-pilot-sec` vào `eval_n1_01b_report.py`. Chưa đo.

## Phần D — Đã thử và bỏ

| Thử | Kết quả | Quyết định |
| --- | --- | --- |
| Đổi bộ dò 2D sang VLM (05/12) | YOLO đã thấy 87% vật có điểm; phần mất nằm ở 3D (thưa điểm) | Không đổi |
| Gộp 10 sweep thẳng | F1 val 0,718 → 0,624 | Tắt; 3 sweep có tuổi điểm là opt-in |
| Dựng box đứng yên trên đám điểm gộp cả scene | ATE val 0,309 → 0,331 | Bỏ |
| Câu mô tả mới cho YOLO-World (barrier) | precision 2D ~14%, AP giảm | Bỏ |
| Ngưỡng số điểm cho barrier | bỏ ~1 box đúng cho mỗi 2 box sai | Bỏ |
| Static-first cho người đi bộ | đổi ID 66 → 95–129 | Chỉ dùng cho xe, xe hai bánh |
| `vru_heading_mode=simplified` | lật người + xe hai bánh val 21,7% so với 17,3% | Giữ `full` |
| `ground_mode=field` | đã thử, giữ `ransac` | Không ưu tiên thử lại |
| `camera_size_classes` cho truck | ASE truck tệ đi | Chỉ bus |
| FGR stage II (C2) | −1,34% mAP, −1,47% NDS (train) | Tắt |
| YOLO26x-seg ở 1600 px | val mAP −0,040 so với 1280 | Giữ 1280 |
| YOLO26x-seg + SAM 2.1b ghi đè mask | chậm ~3×; NDS, Yaw, Two_wheels kém hơn | Không dùng (code giữ làm tùy chọn trong worker) |
| RT-DETR-x 10 lớp | huấn luyện không ổn định, không có mask | Bỏ (trọng số đã xoá 10/12) |

## Phần E — Đợt Q1: vỡ track (10/12, chỉ cache `det2d_yolo26x_seg_1280`, 0 CU)

**Chỉ số mới:** `axial_yaw_err_median_deg`, sai số yaw gấp theo mod 180° (trung vị), có trong `nuscenes_eval.py`
(tổng và theo class), `guideline_eval.py` (mục Heading) và bảng tóm tắt của `eval_n1_01b_report.py`. Pilot mini_val:
Yaw trung bình 33,22° nhưng sai số trục chỉ 3,38° (Bảng 2: 34,71° / 3,36°); mini_train 20,26° / 2,58°. Sai số Yaw gần
như hoàn toàn là lật 180°, không phải trục thân xe lệch (motorcycle val 77,9° / 3,4°).

**Chẩn đoán** (Bảng 2, Pilot; cách đo: khớp tâm ≤ 2 m cùng class như `GuidelineScore`):

- Tracker theo frame (`enable_temporal_tracking`) **không chạy** trong chế độ chuỗi: `process_sequence` gọi
  `extract_frame_candidates`, không gọi `process`. Không có hai lớp tracking chồng nhau.
- Không có ID switch nào do nhảy class (car, truck, bus, trailer, construction_vehicle chung nhóm "vehicle", class
  chốt theo phiếu của cả track).
- Phần lớn switch xảy ra không mất frame nào (val 105/154, train 222/353): `max_track_age` không phải nguyên nhân chính.
  `max_track_age` 2 / 4 / 6 trên train: IDSW 357 / 352 / 335, precision giảm khi tăng.
- Track thừa: val 447 track (170 không khớp GT nào), train 1149 (485). Track có TP so với track GT: 277/210 (val),
  664/522 (train) ≈ 1,3×. Khoảng 60% phần thừa là FP của bộ dò, chủ yếu track 1 frame (val 163, 122 là FP).
- IDSW theo bước (val / train): tracker 123 / 388 → `postprocess_sequence` 121 / 377 → `fill_static_tracks`
  153 / 406 → ... → `stitch_track_pieces` 147 / 332 → `apply_occlusion_rule` 163 / 355 → cuối 154 / 353.
- Nguyên nhân cụ thể tìm được:
  1. Box xe đứng yên xoay ~90° giữa hai frame (nhầm dài / rộng): cổng ghép theo trục (dọc 2,0 m, ngang 1,4 m) và
     bước nối (trục lệch ≤ 30°) loại nó. val: 18/27 lần vỡ xe con có trục lệch > 30°.
  2. `fill_static_tracks` duyệt track theo ID tăng dần: track mảnh có ID nhỏ điền trước và chặn track chính (A…B…A).
  3. Xe chạy được dò lác đác thành chuỗi track 1 frame: bước ghép đầu tiên của track mới đòi frame sau xác nhận.

**Sàng** (harness: cache ứng viên 3D + cache Orient Anything, tái lập Pilot khớp tuyệt đối):

| Biến thể | train: T1 mAP / NDS · T2 mAP · IDSW · track | val: T1 mAP / NDS · T2 mAP · IDSW · track · Yaw |
| --- | --- | --- |
| Pilot | 0,4898 / 0,5144 · 0,5070 · 353 · 1149 | 0,6206 / 0,6142 · 0,7177 · 154 · 447 · 33,22° |
| Fill theo độ dài track | 0,4903 / 0,5148 · 0,5073 · 344 · 1143 | 0,6210 / 0,6144 · 0,7177 · 151 · 444 · 33,32° |
| Cổng tròn 2 m cho box xoay > 45° (mọi nhóm) | 0,4908 / 0,5133 · 0,5068 · 344 · 1131 | 0,6154 / 0,6098 · 0,7104 · 115 · 417 (motorcycle AP −0,037: gộp xe đỗ thành hàng) |
| Như trên, chỉ nhóm xe (`rotveh`) | 0,4908 / 0,5133 · 0,5068 · 344 · 1132 | 0,6207 / 0,6135 · 0,7178 · 112 · 417 · 34,12° |
| `single_frame_min_conf` 0,45 | 0,4890 / 0,5134 · 0,5070 · 344 · 1090 | 0,6219 / 0,6150 · 0,7183 · 151 · 426 · 33,23° |
| Bỏ track 1 frame có conf < 0,5 / 0,4 / 0,35 | mAP 0,4871 / 0,4888 / 0,4896; track 975 / 1061 / 1085 | — (mất TP, mAP giảm) |
| Ghép track 1 frame vào track lân cận | 0,4895 / 0,5141 · 0,5066 · 345 · 1137 | — |
| Bước đầu không cần xác nhận khi frame sau trống (`lenient`) | 0,4928 / **0,5237** · 0,5107 · 330 · 1121 (bicycle AP 0,159 → 0,198) | 0,6191 / 0,6133 · 0,7140 · 154 · 445 (Two_wheels T2 AP −0,016) |
| `rotveh` + fill + `single_frame_min_conf` 0,45 | 0,4905 / 0,5128 · 0,5071 · 326 · 1072 | 0,6220 / 0,6144 · 0,7185 · **109** · **398** · 34,13° |

Đã thử và bỏ: xoay box về trục của track khi ghép (Yaw val 39,6°), giảm trọng số quan sát xoay (recall và IoU giảm).
Chưa chốt biến thể nào vào `nuscenes_tuned_config.json` (đang chờ quyết định, xem báo cáo Đợt 1).

## Phần F — Đợt Q3: giảm lật 180° (10/12)

Chỉ dùng cache `det2d_yolo26x_seg_1280` (0 CU). Sàng trên mini_train, kiểm trên mini_val, cùng harness với Phần E.

**Chẩn đoán** (TP của Bảng 1, lật = sai số > 150°, theo nguồn quyết định hướng của track đứng yên):

- Phiếu camera đã quyết thì gần như luôn đúng (xe con train 0/798, val 8/940). Lật đến từ track camera không quyết
  được (trung bình p_front trong ±0,1 quanh 0,5) và track không được coi là đứng yên (độ lệch tâm > 0,3 m).
- Xe con không quyết: phiếu từng box rất chắc nhưng ngược nhau theo thời gian (scene-0103: ~0,1 lúc nhìn ngang,
  0,8–0,99 lúc nhìn từ đầu xe). Tiền xử lý DINOv2 cắt hình vuông giữa crop, nên ảnh nhìn ngang xe dài mất hai đầu xe.
  Trung bình không trọng số để nhiều phiếu ngang, không chắc, lấn át vài phiếu chắc.
- Xe máy val: 68/69 lần lật thuộc 3 track trong một hàng ~10 xe máy đỗ ở scene-0916. Mọi phiếu ~0,5: Orient Anything
  không phân biệt được đầu / đuôi xe máy đỗ. Luật vận tốc (gợi ý 2) không áp dụng vì các xe này đứng yên; luật vận
  tốc cho xe hai bánh đang chạy đã có sẵn trong tracker (≥ 0,65 m/s).
- construction_vehicle train: track scene-0757 t51 (35 box), phiếu chủ yếu 0,4–0,5, vài phiếu 0,21.

**Sàng** (train: T1 NDS_proxy · Yaw · lật; val: T1 NDS_proxy · Yaw · lật; mAP, IoU, recall, IDSW không đổi trừ khi ghi):

| Biến thể | mini_train | mini_val |
| --- | --- | --- |
| Pilot | 0,5144 · 20,26° · 6,8% | 0,6142 · 33,22° · 9,5% |
| Crop vuông lấy thêm ngữ cảnh ảnh | 0,5138 · 21,26° · 7,4% (xe con lật 125 → 158) | — |
| Crop vuông viền xám (letterbox) | 0,5133 · — · 8,1% (xe con 190) | — |
| Trọng số theo tỉ lệ crop | 0,5148 · 19,63° · 6,3% | — |
| **Trọng số theo độ chắc \|p − 0,5\|** | 0,5516 · 16,85° · 4,3% | 0,6150 · 31,90° · 8,9% |
| Trọng số tỉ lệ × độ chắc | 0,5516 · 16,85° · 4,3% | 0,6145 · 32,76° · 9,4% |
| Độ chắc + margin 0,02 / 0,05 / 0,15 / 0,2 | lật 6,3% / 5,8% / 6,1% / 5,9% (0,1 tốt nhất) | — |
| Độ chắc + trung vị có trọng số | 0,5368 · 17,33° · 4,7% | — |
| Độ chắc + đa số phiếu chắc (> 0,15) | 0,5417 · 19,06° · 6,0% | — |
| Độ chắc + bỏ construction_vehicle khỏi camera | 0,5323 · 17,64° · 4,9% (CV lật 16 → 41) | — |
| Độ chắc + thêm pedestrian vào camera | không đổi | — |
| Độ chắc + đồng thuận hàng xe đỗ lân cận | không đổi | 0,6153 · 31,49° · 8,6% (xe con 142 → 135) |
| **Độ chắc + ngưỡng đứng yên 0,6 m** | **0,5518 · 16,58° · 4,1%** (xe con 74 → 65) | **0,6150 · 31,88° · 8,9%** |
| Độ chắc + ngưỡng đứng yên 1,0 m | 0,5517 · 16,69° · 4,2% | — |

Lật theo class (Pilot → Q3 chốt): train xe con 125 → 65 / 2356, truck 15 → 4, construction_vehicle 41 → 16 / 57,
xe máy 28 → 0 / 72, bicycle 7 → 7, pedestrian 103 → 103; val xe con 158 → 142 / 1536, xe máy 69 → 69 / 192.

Đồng thuận hàng xe đỗ chỉ có tác dụng trên val, không có bằng chứng trên train, nên chưa đưa vào.

**Chốt vào `nuscenes_tuned_config.json`:** `camera_heading_weighted: true`, `heading_standing_spread_m: 0.6` (code:
`ShapeHeadingConfig.camera_weighted`, adapter và `nuscenes_tune_eval.py` truyền hai trường mới). Bộ chấm chính thức
`eval_n1_01b_report.py` (so với Pilot):

| Split | T1 mAP / NDS_proxy | T1 Yaw / mAOE / lật | T2 mAP | T2 Yaw / lật | IoU, R@IoU, R/P @2 m, IDSW |
| --- | --- | --- | --- | --- | --- |
| mini_val | 0,6206 / 0,6150 (+0,0008) | 31,88° / 28,9° / 8,9% (Pilot 33,22° / 29,3° / 9,5%) | 0,7177 | 32,41° / 8,9% (Pilot 34,71° / 10,1%) | không đổi |
| mini_train | 0,4898 / 0,5518 (+0,0374) | 16,58° / 21,0° / 4,1% (Pilot 20,26° / 38,1° / 6,8%) | 0,5070 | 16,96° / 3,8% (Pilot 20,79° / 6,5%) | không đổi |

**Kiểm lại ứng viên Q1 trên nền Q3:**

| Biến thể | mini_train: T1 mAP / NDS · T2 mAP · IDSW · track · lật | mini_val: T1 mAP / NDS · T2 mAP · IDSW · track · Yaw · R@IoU0.5 |
| --- | --- | --- |
| Q3 | 0,4898 / 0,5518 · 0,5070 · 353 · 1149 · 4,1% | 0,6206 / 0,6150 · 0,7177 · 154 · 447 · 31,88° · 0,406 |
| Q3 + `rotveh` + fill + `single_frame_min_conf` 0,45 | 0,4905 / 0,5261 · 0,5071 · 326 · 1072 · 4,7% | 0,6220 / 0,6159 · 0,7185 · 109 · 398 · 31,76° · 0,403 |
| Q3 + `lenient` | 0,4928 / 0,5611 · 0,5107 · 330 · 1121 · 3,9% | 0,6191 / 0,6142 · 0,7140 · 154 · 445 · 31,91° · 0,406 |

- Ứng viên Q1 làm NDS train giảm 0,026: track construction_vehicle t51 được ghép thêm một frame có phiếu chắc sai
  (0,84), phiếu này thắng trong trung bình có trọng số và lật cả 36 box (CV lật 16 → 46). Trên val nó vẫn tốt
  (IDSW 154 → 109) nhưng R@IoU0.5 giảm 0,003.
- `lenient` vẫn tốt trên train và làm tụt mAP val (T2 0,7177 → 0,7140), như ở Phần E.
- Chưa chốt Q1.

## Phần G — Đợt Q2: độ khít IoU 3D và R@IoU ≥ 0,5 (10/12)

Nền: Q3 đã chốt. Cache `det2d_yolo26x_seg_1280` (0 CU). Sàng trên mini_train, kiểm trên mini_val.

**Phân rã lỗi** (TP Bảng 1, sai số pred − GT trong hệ trục của GT; "oracle" = IoU khi thay một phần box bằng GT):

| Class (train / val) | IoU | ΔL / ΔW / ΔH (median) | Δđáy | Δtâm theo tia | IoU oracle size / xy / z |
| --- | --- | --- | --- | --- | --- |
| car | 0,561 / 0,523 | −0,53 −0,18 −0,20 / −0,47 +0,01 −0,16 | +0,04 / +0,02 | −0,04 / +0,07 | 0,646 0,598 0,719 / 0,574 0,557 0,715 |
| pedestrian | 0,417 / 0,411 | −0,03 −0,01 −0,07 / +0,08 +0,04 −0,05 | −0,07 / −0,07 | −0,03 / −0,00 | 0,469 0,549 0,504 / 0,448 0,562 0,498 |
| motorcycle | 0,308 / 0,291 | −0,48 −0,20 −0,09 / −0,10 +0,07 +0,07 | −0,28 / −0,12 | +0,03 / +0,20 | 0,372 0,377 0,440 / 0,292 0,470 0,402 |
| bus | 0,572 / 0,675 | −1,09 −0,35 −0,30 / −0,45 −0,32 −0,33 | −0,12 / +0,15 | −0,29 / −0,36 | 0,665 0,608 0,734 / 0,747 0,730 0,776 |

- Nguyên nhân chính của xe con: bộ fit từng frame lấy L, W tối thiểu 0,9 × prior và H tối thiểu 0,85 × prior. Có 73–75%
  box xe con dừng ở đúng 4,155 m (0,9 × 4,617), 81% ở W 1,78 m, phần lớn ở H 1,39 m; GT trung vị 4,62 × 1,96 × 1,64 m
  (train), 4,53 × 1,79 × 1,61 m (val). Tracker khoá kích thước bằng trung vị các frame, nên cả track giữ mức sàn.
- Xe máy val (một hàng xe đỗ ở scene-0916): tâm bị đẩy xa cảm biến +0,20 m; train chỉ +0,03 m. Dịch tâm 0,15 m về
  phía cảm biến cho val IoU 0,291 → 0,390 nhưng train chỉ 0,308 → 0,320, nên không đưa vào (dễ overfit một cảnh).
- H xe máy prior 1,633 m so với GT val 1,32 m: box dự đoán đã ~1,39 m (sàn 0,85 × prior), lệch H không phải lỗi chính.

**Sàng** (mini_train; "sau tracker" = khi khoá kích thước track; "cuối" = trên box cuối, tâm BEV giữ nguyên):

| Biến thể | T1 mAP / NDS | T1 IoU mean / med · R@0.5 | T2 IoU · R@0.5 · IDSW | Ghi chú |
| --- | --- | --- | --- | --- |
| Nền Q3 | 0,4898 / 0,5518 | 0,471 / 0,498 · 0,363 | 0,503 · 0,428 · 353 | |
| Gom hình học đa frame (trung vị world) cho track đứng yên | không đổi | không đổi | không đổi | tracker đã khoá kích thước / vị trí track đứng yên |
| Sàn 1,0 × prior trong bộ fit, chỉ xe con | 0,4883 / 0,5521 | 0,485 / 0,512 · 0,380 | 0,522 · — · 352 | mAP giảm (đổi NMS / tracker) |
| Sàn 1,0 × prior trong bộ fit, mọi class | 0,4838 / 0,5219 | 0,486 / 0,512 · 0,382 | 0,522 · — · 356 | bus AP −0,04, CV lật |
| Khoá kích thước: phân vị 0,75 các frame | 0,4896 / 0,5521 | 0,477 / 0,504 · 0,371 | 0,511 · — · 355 | |
| Khoá kích thước: sàn 1,0 × prior | 0,4908 / 0,5536 | 0,495 / 0,517 · 0,388 | 0,536 · — · 351 | lật 4,1% → 4,7% (W rộng làm shape heading không quyết) |
| Cuối, xe con 1,0 / 1,0 / 1,0, sau bước hướng | 0,4898 / 0,5534 | 0,494 / 0,516 · 0,386 | 0,535 · — · 354 | val IDSW 154 → 162 (nối mảnh / che khuất / fit ground dùng kích thước) |
| Cuối, xe con 1,0 / 1,0 / 1,0, T2 sau fit ground | 0,4898 / 0,5534 | 0,494 / 0,516 · 0,386 | 0,536 · 0,458 · 353 | val size trong dung sai 8,2% → 7,4% |
| Như trên, W 0,95 | 0,4898 / 0,5534 | 0,493 / 0,516 · 0,384 | 0,534 · 0,457 · 353 | val không tụt chỉ số nào |
| Như trên, W 0,90 / H 0,95 / L 0,97 | NDS 0,5531–0,5533 | IoU 0,487–0,492 | 0,527–0,534 | kém hơn |
| + xe máy, xe đạp 1,0 × prior | 0,4898 / 0,5556 | 0,495 / 0,516 · 0,387 | 0,537 · — · 353 | val NDS 0,6150 → 0,6148 (xe máy đỗ val nhỏ hơn prior) |
| + H người đi bộ 1,0 × prior | 0,4898 / 0,5535 | 0,495 / 0,517 · 0,387 | 0,538 · 0,461 · 353 | |
| + H xe buýt 1,0 × prior | 0,4898 / 0,5534 | 0,493 / 0,516 · 0,384 | 0,535 · 0,459 · 353 | |
| + H xe tải 1,0 × prior | 0,4898 / 0,5531 | 0,492 / 0,515 · 0,384 | 0,534 · 0,456 · 353 | kém hơn |
| **Chốt: xe con 1,0 / 0,95 / 1,0 + H người đi bộ + H xe buýt** | 0,4898 / 0,5536 | 0,495 / 0,518 · 0,387 | 0,538 · 0,463 · 353 | |

Trên Bảng 1 (không fit ground), H xe con tăng quanh tâm: giữ đáy làm R@0.5 xe con val giảm (0,491 → 0,488).

**Chốt vào `nuscenes_tuned_config.json`:** `size_floor_factors` (car [1,0, 0,95, 1,0], pedestrian [0, 0, 1,0],
bus [0, 0, 1,0]) và `size_floor_centre_classes` ["car"]. Code: `size_floor.floor_box_sizes`, bước cuối của chuỗi
(adapter sau fit ground; `nuscenes_tune_eval.postprocess_scene`). Bộ chấm chính thức (so với Q3):

| Split | T1 mAP / NDS | T1 IoU mean / med · R@0.25 / 0.5 | T2 mAP | T2 IoU mean / med · R@0.5 · size OK | Yaw, lật, R/P, IDSW |
| --- | --- | --- | --- | --- | --- |
| mini_val | 0,6206 / 0,6176 (Q3 0,6150) | 0,489 / 0,513 · 0,665 / 0,425 (Q3 0,472 / 0,502 · 0,661 / 0,406) | 0,7177 | 0,535 / 0,588 · 0,515 · 11,4% (Q3 0,513 / 0,557 · 0,486 · 8,2%) | không đổi |
| mini_train | 0,4898 / 0,5536 (Q3 0,5518) | 0,495 / 0,518 · 0,631 / 0,387 (Q3 0,471 / 0,498 · 0,626 / 0,363) | 0,5070 | 0,538 / 0,569 · 0,463 · 12,3% (Q3 0,503 / 0,535 · 0,428 · 7,9%) | không đổi |

Mục tiêu đợt (median IoU 0,58+, R@0.5 0,52+): Bảng 2 val đạt median 0,588, R@0.5 0,515 (thiếu 0,005). Phần còn lại
lớn nhất: tâm xy của người đi bộ (oracle xy val 0,613 so với 0,427) và xe hai bánh (Bảng 2 val IoU 0,327, R@0.5 0,08).

**Vòng tâm XY người đi bộ (10/12, dừng, không chốt).** Tâm = 0,65 × tâm thân (keypoint hông / vai nâng lên 3D)
+ 0,35 × tâm khung bao điểm (`pose_box_fitter.fit_3d_box_detailed`); tracker đã làm mượt vị trí (RTS). Sàng trên
mini_train (trích lại ứng viên):

| Biến thể | T1 mAP / NDS · IoU mean / med · R@0.5 | T2 mAP · R / P · IoU · IDSW |
| --- | --- | --- |
| Nền Q3 + Q2 | 0,4898 / 0,5536 · 0,495 / 0,518 · 0,387 | 0,5070 · 0,735 / 0,726 · 0,538 · 353 |
| Trọng số keypoint 0,35 | 0,4893 / 0,5533 · 0,496 / 0,521 · 0,390 | 0,5063 · 0,733 / 0,724 · 0,540 · 355 |
| Trọng số keypoint 0 (chỉ khung bao) | 0,4890 / 0,5530 · 0,496 / 0,521 · 0,389 | 0,5062 · 0,732 / 0,725 · 0,540 · 355 |
| Trọng số keypoint 1,0 | 0,4899 / 0,5533 · 0,495 / 0,516 · 0,387 (lật 4,3%) | 0,5072 · 0,735 / 0,725 · 0,537 · 347 |
| Tâm khung bao đẩy xa cảm biến 0,10 m | 0,4902 / 0,5538 · 0,496 / 0,521 · 0,390 | 0,5062 · 0,733 / 0,723 · 0,540 · 353 |

Không biến thể nào thắng sạch trên train (mAP hoặc precision Bảng 2 giảm), nên dừng ở đây theo điều kiện đã đặt.

### G.2 Ngưỡng riêng cho CPU fallback YOLO26m (10/12, không chốt)

Cache `det2d_yolo26m_seg_1280`, cấu hình hiện tại (Q3 + Q2), bộ chấm chính thức:

| Ngưỡng `conf_thresholds` | mini_train T1 mAP / NDS | mini_val T1 mAP / NDS | mini_val T2 mAP |
| --- | --- | --- | --- |
| Ngưỡng tune theo YOLO26x (hiện tại) | 0,4754 / 0,5117 | 0,5859 / 0,5773 | 0,6634 |
| Tune lại trên mini_train bằng surrogate của `nuscenes_tune_eval` (car 0,25, bus 0,12, xe máy 0,22, xe đạp 0,064, cọc 0,18, barrier 0,176) | 0,4742 / 0,5383 | 0,5769 / 0,5749 | 0,6589 |
| Ngưỡng mặc định của `NuScenesPipelineConfig` | 0,4702 / 0,5094 | 0,5973 / 0,5891 | 0,6745 |

- Surrogate (mAP train 0,447 → 0,464) bỏ qua hậu xử lý và nới NMS, nên lợi không sang pipeline thật: mAP giảm cả
  hai split.
- Ngưỡng mặc định tốt hơn trên val nhưng kém hơn trên train, cùng chiều với YOLO26x (3D mặc định val 0,6282 so với
  tuned 0,6206): khoảng cách 0,6010 / 0,5859 trước đây là do cấu hình tuned khái quát kém sang val, không riêng
  YOLO26m.
- Không ứng viên nào thắng sạch, nên không thêm cấu hình riêng cho YOLO26m; bản CPU vẫn dùng chung ngưỡng.

### G.3 Đẩy lại cấu hình chốt (Pilot + Q3 + Q2) lên CVAT local (10/12, Project 11, task 70–79)

YOLO26x-seg 1280 qua GPU bridge, upload `replace_auto_only`, `AUTOLABEL_DET2D_FALLBACK_LOCAL=0`. Task 70–72 chạy GPU
Mac M2 (MPS, `run_on=gpu`), task 73–79 chạy Colab T4 (`run_on=cloud`, 0,52 CU) vì Mac thiếu RAM (swap 13,7/15 GB)
làm task 72 mất 21 phút. Tổng **1.587 track / 11.573 cuboid trong 4.014 s**; số trên CVAT khớp `predictions.jsonl`
(task 76 còn thêm 6 track semi-auto của người dùng, giữ nguyên).

| Task | Scene | Chạy ở | Track | Cuboid | Thời gian | C.8 (track / cuboid) |
| --- | --- | --- | ---: | ---: | ---: | --- |
| 70 | mini_val scene-0103 | M2 MPS | 245 | 1.580 | 591,2 s | 243 / 1.607 |
| 71 | mini_val scene-0916 | M2 MPS | 211 | 1.933 | 515,5 s | 218 / 1.902 |
| 72 | scene-0061 | M2 MPS | 294 | 2.180 | 1.286,8 s | 294 / 2.216 |
| 73 | scene-0553 | Colab T4 | 90 | 1.054 | 291,2 s | 90 / 1.054 |
| 74 | scene-0655 | Colab T4 | 228 | 1.373 | 507,4 s | 227 / 1.374 |
| 75 | scene-0757 | Colab T4 | 74 | 612 | 159,1 s | 74 / 612 |
| 76 | scene-0796 | Colab T4 | 87 | 399 | 138,4 s | 88 / 442 |
| 77 | scene-1077 (đêm) | Colab T4 | 137 | 484 | 150,7 s | 137 / 484 |
| 78 | scene-1094 (đêm mưa) | Colab T4 | 164 | 1.271 | 198,7 s | 165 / 1.268 |
| 79 | scene-1100 (đêm) | Colab T4 | 57 | 687 | 174,5 s | 58 / 688 |

Thời gian task 73 gồm 2 phút mở phiên Colab và upload trọng số. Số track gần như bằng C.8; khác biệt nhỏ do Q3 + Q2
(và GPU khác nhau ở task 70–72).

**Lỗi NMS bị cắt (đã sửa).** Lần đẩy đầu trong ngày qua MPS cho task 70 chỉ 106 track (C.8: 243), task 71 121,
task 76 59: Ultralytics 8.4 giới hạn NMS mỗi lô `2 + 0,05 × batch` giây, quá hạn thì các ảnh còn lại trong lô trả
0 box, chỉ có cảnh báo `NMS time limit … exceeded` (288 lần trong log bridge). Mac thiếu RAM nên gần như lô nào cũng
quá hạn. `det2d_remote_worker.lift_nms_time_limit()` nâng hạn lên 60 s/ảnh cho bridge và 2D trong sidecar; sau sửa
log bridge có 0 cảnh báo. Số của lần đẩy đầu không dùng; cả 10 task đã được đẩy lại như bảng trên. Cache dùng để chấm không
có dấu hiệu bị cắt: ảnh 0 box chiếm tỉ lệ gần nhau ở cả ba cache (YOLO26x 183, YOLO26m 155, baseline `det2d` 223
trên 2.424 ảnh) và dồn vào CAM_FRONT_LEFT / CAM_BACK_LEFT, tức khung trống thật, còn lỗi cắt sẽ rơi theo lô.

## Phần H — Tối ưu chuyên sâu nhánh `nuScenes` thuần (`nuScenes Native v2`, 2026-12-10)

**Bối cảnh & mục tiêu:** ưu tiên tối đa hóa điểm benchmark chuẩn `nuScenes` 10 class (Bảng 1 N1-01B), vẫn giữ nguyên
tuyệt đối nhánh mô phỏng guideline VF (`vf_guideline`, Bảng 2: `Δ = 0.000`). Toàn bộ 9 nâng cấp được cô lập trong khối
`nuscenes_native_overrides` của `app/modules/lidar_3d/nuscenes_tuned_config.json`, nạp qua
`load_tuned_config(guideline_profile="nuscenes_native")`. Mọi ablation đều sàng thuần trên `mini_train` (323 frame,
cache `det2d_yolo26x_seg_1280`, 1 sweep keyframe, 0 CU); `mini_val` (81 frame) chỉ dùng để kiểm chứng cuối.

### H.1 Sàng từng thành phần trên `mini_train` (Bảng 1 `nuScenes` 10 class)

Nền so sánh: Pilot + Q3 + Q2 (`mAP 0,4898`, `NDS_proxy 0,5536`, `IoU 0,495 / med 0,518`, `R@0.5 0,387`, `R@2m 0,732`,
`P@2m 0,718`, `mATE 0,368 m`, `mASE 0,286`, `mAOE 21,0°`, `Flip 4,1%`).

| Thành phần (thêm độc lập hoặc nối tiếp trên `mini_train`) | Tác động chính trên `mini_train` | Quyết định |
| --- | --- | --- |
| 1. `fit_ground(tilt=False)` + mở rộng sàn kích thước 9 class (`size_floor_factors`, giữ đáy) | IoU 0,495 → 0,535 (med 0,571), R@0.5 0,387 → 0,470, mASE 0,286 → 0,247, NDS +0,0048; box vẫn đứng thẳng `pitch=roll=0` đúng chuẩn nuScenes | **Chốt** |
| 2. `calibrate_track_confidence` (`mean_blend=0.8`, `len_full=6`, `len_power=0.50`, `interp=0.80`, `zero_pts=0.70`) | mAP 0,4898 → 0,5119 (+0,0221), NDS 0,5536 → 0,5726 (+0,0190), không xóa box nào | **Chốt** |
| 3. `asymmetric_overlap_resolution` (vật nhỏ không đè vehicle, barrier không đè 2W) + bỏ ngưỡng `track_min_mean_conf` cho `bicycle` / `bus` | `construction_vehicle` AP 0,227 → 0,311 (+0,084), `bicycle` AP 0,159 → 0,289 (+0,130), `bus` AP 0,470 → 0,503 (+0,033); mAP → 0,5282 | **Chốt** |
| 4. Thêm `traffic_cone` vào `use_mask_classes` (10/10 class dùng mask) | `traffic_cone` AP 0,584 → 0,722 (+0,138), mAP +0,0139, NDS +0,0098, mATE −0,010 m | **Chốt** |
| 5. `dense_large_length_classes = [truck, bus, trailer]` (bỏ `construction_vehicle` khỏi luật ép dài 14,5 m) | Ngăn máy xúc cạnh hàng barrier bị phình >13 m: mAP +0,0084, NDS 0,5615 → 0,5890 (+0,0275), mATE −0,043 m, mAOE −7,1° | **Chốt** |
| 6. `_sparse_lidar_anchor_fallback` (neo cụm 1–6 điểm vào tia LiDAR thật trước monocular; `min_conf=0.25`, loại `trailer`/`barrier`) | mAP +0,0134 trên nền (4)+(5), NDS +0,0082; `traffic_cone` AP → 0,789, `pedestrian` → 0,671, `car` → 0,657 | **Chốt** |
| 7. `tracker_move_lookahead_frames = 3` với kiểm tra lookahead **3 trạng thái** (`_step_confirm_status`: `+1` xác nhận, `−1` bác bỏ dừng ngay, `0` thiếu box mới xét frame sau) | Nối xe đạp / ô tô chạy bị rớt 1–2 frame mà không ghép nhầm hàng xe đỗ: `bicycle` AP 0,289 → 0,350, `bicycle` AOE 66,4° → 50,0°, mAP +0,0064, NDS +0,0090 | **Chốt** |
| 8. `absorb_riders(margin_m=0.0)` | Đúng định nghĩa GT nuScenes (người lái nằm trong box xe hai bánh): `pedestrian` P 0,815 → 0,820, AP 0,610 → 0,614; `bicycle` IoU 0,323 → 0,346 (+0,023) | **Chốt** |
| 9. `shift_boxes_radially({"barrier": +0.10})` (bù lệch mặt trước sau tracking, không ảnh hưởng cổng chiếu lại 2D) | IoU 0,5357 → 0,5414 (+0,0057), R@0.5 0,4888 → 0,4960, mAP +0,0009, mATE −0,003 m | **Chốt** |

**Đã thử và loại trên `mini_train`:**
- `barrier_size_mode="prior_shift"` (làm barrier AP tụt 0,678 → 0,659 vì đẩy tâm trước cổng 2D reprojection).
- `camera_size_classes=[]` (bus AP tụt 0,503 → 0,486).
- Hạ `min_cluster_pts_large=2` (lật tăng 4,5% → 6,4%, NDS giảm).
- Hạ `conf_thresholds` chung (NDS tụt 0,5615 → 0,5303, mAOE 27,2° → 43,5°).
- Hạ `monocular_min_conf=0.25`, nới `reproj_gate`, đẩy tâm tia cho `pedestrian` (tâm người đi bộ lệch tia chỉ −0,028 m nên đẩy làm giảm IoU), tắt `enable_rider_coupling`, chuyển xe 2 bánh sang tracker legacy.
- Sửa kiểm tra `r_stay` / `r_move` sang so sánh `d_stay` / `d_move` chung toàn cục (vì làm đổi hành vi nhánh `vf_guideline` `la=1`: Bảng 2 mAP 0,7177 → 0,7166, IDSW 154 → 157; đã giữ nguyên công thức gốc cho `la=1` và chỉ dùng lookahead 3 trạng thái cho `nuscenes_native`).

### H.2 Kết quả chính thức (`eval_n1_01b_report.py`, 0 CU)

Báo cáo đầy đủ: `datasets/nuscenes_cvat/eval/n1_01b_nuscenes_v2_yolo26x_1280_{mini_val,mini_train}.{json,md}`.

| Split | Cấu hình | T1 mAP | T1 NDS_proxy | T1 IoU mean / med | T1 R@0.25 / 0.50 | T1 R@2m / P@2m | T1 Yaw / Ax / mAOE / Flip | T2 (VF 8 cls) |
| --- | --- | ---: | ---: | :---: | :---: | :---: | :---: | --- |
| `mini_val` | Baseline C3 | 0,5469 | 0,5757 | 0,489 / 0,511 | 0,663 / 0,401 | 0,764 / 0,838 | 31,54° / — / 30,3° / 10,5% | mAP 0,6376 |
| `mini_val` | Pilot + Q3 + Q2 | 0,6206 | 0,6176 | 0,489 / 0,513 | 0,665 / 0,425 | 0,807 / 0,842 | 31,88° / 3,38° / 28,9° / 8,9% | mAP 0,7177 · IDSW 154 |
| **`mini_val`** | **nuScenes Native v2** | **0,6915** | **0,6402** | **0,532 / 0,585** | **0,709 / 0,516** | **0,829 / 0,802** | **34,36° / 3,51° / 38,7° / 10,0%** | **mAP 0,7177 · IDSW 154 (`Δ = 0.000`)** |
| `mini_train` | Baseline C3 | 0,3916 | 0,4423 | 0,468 / 0,495 | 0,544 / 0,317 | 0,646 / 0,708 | 22,18° / — / 43,6° / 7,4% | mAP 0,4143 |
| `mini_train` | Pilot + Q3 + Q2 | 0,4898 | 0,5536 | 0,495 / 0,518 | 0,631 / 0,387 | 0,732 / 0,718 | 16,58° / 2,58° / 21,0° / 4,1% | mAP 0,5070 · IDSW 353 |
| **`mini_train`** | **nuScenes Native v2** | **0,5733** | **0,6041** | **0,541 / 0,576** | **0,691 / 0,495** | **0,773 / 0,705** | **18,16° / 2,64° / 23,5° / 4,5%** | **mAP 0,5070 · IDSW 353 (`Δ = 0.000`)** |

**Theo class trên tập held-out `mini_val` (Pilot + Q3 + Q2 → nuScenes Native v2):**
- `car`: AP 0,665 → **0,693**, IoU 0,564 → **0,601**, R@0.5 0,511 → **0,619**, Flip 9,4%.
- `truck`: AP 0,862 → **0,887**, IoU 0,663 → **0,682**, R@0.5 0,800 → **0,863**, Yaw 3,0°, Flip 0,0%.
- `bus`: AP 0,635 → **0,638**, IoU 0,697 → **0,777**, R@0.5 0,788 → **0,818**, Yaw 1,3°, Flip 0,0%.
- `pedestrian`: AP 0,741 → **0,789**, IoU 0,427 → **0,451**, R@0.5 0,330 → **0,410**, Flip 3,3%.
- `motorcycle`: AP 0,732 → **0,767**, IoU 0,291 → **0,339**, R@0.5 0,019 → **0,066** (Flip 36,7% → 51,0% do 1 track đỗ trong hàng ở `scene-0916`).
- `bicycle`: AP 0,303 → **0,446** (+0,143), Recall 0,417 → **0,639** (+8 TP), R@0.5 0,083 → **0,167** (Flip 0,0% → 17,4% ở 4 box mới bắt được).
- `traffic_cone`: AP 0,407 → **0,619** (+0,212), Recall 0,703 → **0,784**, IoU 0,169 → **0,181**.

Kiểm thử tự động sau khi nối vào `adapter.py`, `nuscenes_tune_eval.py`, `eval_n1_01b_report.py`: **352/352 unit tests OK**; container Docker `cvat_autolabel` (Python 3.11) đã khởi động lại, `/autolabel/api/health` trả `ok`, kiểm tra tách 2 profile `nuscenes_native` / `vf_guideline` khớp tuyệt đối.

## Phần I — Triển khai và Ablation Paper A (L-BFGS-B), Paper B1/B2 (Convex Hull + WYSIWYG) & Cubic Hermite (2026-12-11)

**Mục tiêu & nguyên tắc thực nghiệm:** triển khai trọn gói 4 mô-đun thuần hình học CPU (không cần GPU, 0 CU, 1-sweep
keyframe `.pcd`), đo cô lập **từng bước riêng** trên `mini_train` (323 frame, cache `det2d_yolo26x_seg_1280`) và trên
`Snap` (`scene-0061, scene-0655`, `--gt guideline`) để tách rõ phần nào giúp, phần nào gây hại. Chỉ bật mặc định cấu
hình thắng sạch; cấu hình nào thắng sạch cả Bảng 1 (`nuscenes_native`) và Bảng 2 (`vf_guideline`) được bật chung cho
cả 2 profile. Tập held-out `mini_val` (81 frame) chỉ chạm một lần duy nhất ở bước xác nhận cuối.

**4 mô-đun đã triển khai (đều có cờ bật/tắt):**
1. **Paper B1 — Minimum-Occlusion Convex Hull** (`pose_frustum/box_fitting/l_shape_fitter.py`, `extract_visible_hull_chain`, `estimate_yaw_min_occlusion`, `lshape_criterion="min_occlusion"`, Ding et al., `arXiv:2302.01034`).
2. **Paper B2 — WYSIWYG 3D Free-Space Ray-Casting** (`app/modules/lidar_3d/frustum_geometry.py`, `FrameRayIndex`, `build_frame_ray_index`, `slice_wedge_rays`, `free_space_ray_penalty` lọc lõi đặc bỏ gầm `<0,35 m` và kính trên `40%`, có cache O(1) trong `FrameCloud.memo["free_space_ray_index"]`, Hu et al., CVPR 2020 `arXiv:1912.04986`).
3. **Bước 3 — Nội suy cong C1 Cubic Hermite** (`app/modules/lidar_3d/track_math.py`, `cubic_hermite_xy_yaw`, nối cờ `enable_hermite_interp` vào `nuscenes_tracker.py` và `OcclusionConfig.use_hermite` trong `track_occlusion.py`).
4. **Paper A — Joint Differentiable Analytical L-BFGS-B Track Refiner** (`app/modules/lidar_3d/joint_track_refiner.py`, thuần NumPy/SciPy đạo hàm giải tích kiểm chứng `scipy.optimize.check_grad < 1e-4`, gồm chế độ tĩnh 5-DoF đa khung và chế độ di chuyển `(3T+2)`-DoF với Visible-L Closeness, Enclosure, CTRV Kinematic Smoothness không làm bẹt góc cua, Kinematic Alignment, WYSIWYG free-space verify gate; lấy cảm hứng từ Li, Tong & Hong `arXiv:2609.34103` / `arXiv:2409.09312` + 3DAL CVPR 2021).

### I.1 Ablation cô lập trên `mini_train` — Auto-Label (323 frame, 2 bảng)

Nền so sánh (`BASE`): `nuScenes Native v2` (Bảng 1) + `Pilot + Q3 + Q2` (Bảng 2).

| Biến thể (trên `mini_train`) | T1 mAP | T1 NDS | T1 IoU (m/med) | T1 R@0.5 | T1 ATE (m) | T1 Yaw / Flip | T2 mAP | T2 IoU / R@0.5 | T2 Yaw / IDSW | Quyết định |
| --- | ---: | ---: | :---: | ---: | ---: | :---: | ---: | :---: | :---: | --- |
| `BASE` (hiện tại) | 0,5733 | 0,6041 | 0,541 / 0,576 | 0,495 | 0,359 | 18,16° / 4,5% | 0,5070 | 0,538 / 0,463 | 16,96° / 353 | Nền |
| `B1` (`min_occlusion`, Auto-Label) | 0,5810 | 0,5848 | 0,542 / 0,579 | 0,495 | 0,350 | 20,7° / 6,6% | 0,5040 | 0,535 / 0,458 | 20,41° / 356 | **Giữ OFF** (tụt NDS, Flip +2,1%) |
| `B2` (`free_space=0.20`, Auto-Label) | 0,5645 | 0,5957 | 0,541 / 0,577 | 0,497 | 0,377 | 17,9° / 4,2% | 0,5033 | 0,538 / 0,462 | 16,9° / 361 | **Giữ OFF** (tia 32-beam xuyên khung xe máy/gầm) |
| `H1` (`Cubic Hermite` ở tracker) | 0,5727 | 0,6040 | 0,541 / 0,576 | 0,495 | 0,359 | 18,16° / 4,5% | 0,5069 | 0,538 / 0,463 | 16,93° / 352 | **Giữ OFF** (vận tốc 1-sweep nhiễu nhẹ) |
| `A1` Paper A Static (all-7, fix size) | 0,5716 | 0,5995 | 0,542 / 0,574 | 0,495 | 0,373 | 18,2° / 4,5% | 0,5020 | 0,539 / 0,463 | 16,81° / 350 | **Loại** (kéo tụt mAP/ATE) |
| `A2`/`A4` Paper A (+`optimize_size`) | — | — | — | — | — | ASE 0,265→0,277 | — | — | — | **Loại** (phá ASE trên 1-sweep) |
| `A3` Paper A Moving (all-7, fix size) | 0,5779 | 0,6083 | 0,541 / 0,576 | 0,495 | 0,357 | 17,95° / 4,5% | 0,5150 | 0,538 / 0,463 | 16,81° / 348 | Phân tích per-class |
| `M2` Paper A Moving (rigid-5, tight) | 0,5768 | 0,6074 | 0,541 / 0,576 | 0,495 | 0,356 | 18,03° / 4,5% | 0,5113 | 0,538 / 0,463 | 16,89° / 347 | Bỏ 2W/car bị âm |
| `H1` Heavy(`truck/bus/trailer`) Mov M2 | 0,5770 | 0,6073 | 0,541 / 0,577 | 0,496 | 0,352 | 18,15° / 4,5% | 0,5113 | 0,538 / 0,464 | 16,95° / 351 | Thắng sạch |
| `H2` Heavy Stat+Mov M2 (`= H6 +FSGate`) | 0,5749 | 0,6067 | 0,542 / 0,578 | 0,495 | 0,349 | 18,14° / 4,5% | 0,5083 | 0,538 / 0,464 | 16,94° / 350 | `bus` tĩnh kéo tụt AP |
| **`H3` Heavy(`truck/bus/trailer`) Mov A3** | **0,5781** | **0,6084** | **0,542 / 0,577** | **0,495** | **0,349** | **18,15° / 4,5%** | **0,5121** | **0,538 / 0,465** | **16,95° / 351** | **CHỐT (cả 2 profile)** |
| `H4` Heavy Stat+Mov A3 | 0,5757 | 0,6067 | 0,542 / 0,576 | 0,495 | 0,351 | 18,15° / 4,5% | 0,5058 | 0,538 / 0,462 | 16,95° / 350 | T2 tụt do `bus` tĩnh |
| `H5` Heavy+CV Stat+Mov M2 | 0,5747 | 0,6064 | 0,542 / 0,578 | 0,495 | 0,357 | 18,11° / 4,5% | 0,5076 | 0,539 / 0,464 | 16,92° / 350 | `CV` máy xúc giảm IoU −0,014 |
| `H7` Heavy Stat+Mov M2 + `VF_Hermite` | 0,5749 | 0,6067 | 0,542 / 0,578 | 0,495 | 0,349 | 18,14° / 4,5% | 0,5080 | 0,538 / 0,464 | 16,95° / 353 | Hermite kéo T2 IDSW 350→353 |

**Phát hiện vật lý theo class của Paper A:** thành xe phẳng dạng hộp (`truck`: `dAP +0,0200, dIoU +0,0052, dATE −3,8 cm`;
`bus`: `dAP +0,0278, dIoU +0,0097, dR50 +0,0155, dATE −6,1 cm, dYaw −0,25°`; `trailer` tĩnh: `dIoU +0,054, dATE −7,5 cm`)
hợp tuyệt đối với Visible-L Closeness + CTRV Smoothness, trong khi `motorcycle/bicycle` (người ngồi giữa khung hở: `dIoU −0,020`),
`construction_vehicle` (cần cẩu/máy xúc không phải khối hộp: `dIoU −0,014`), và `car` (nắp capo/kính chắn gió nghiêng:
`dAP −0,004`) lại kém đi. Vì vậy chốt `H3` chỉ áp cho `["truck", "bus", "trailer"]`, `optimize_moving=true`, `optimize_static=false`,
`optimize_size=false`, `use_free_space_verify=true` (0 false rejection) ở cấp cao nhất của `nuscenes_tuned_config.json`.

### I.2 Ablation trên công cụ tương tác `Snap` (`--gt guideline`)

**Sàng trên `mini_train` (`scene-0061, scene-0655`):**

| Công cụ / Cấu hình | Số mẫu | `<0,3 m` | ADE (m) | med_c (m) | BEV IoU | AOE (°) | Quyết định |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `Snap this frame` BASE (`variance, free=0`) | N=1.541 | 52,6% | — | 0,288 | 0,644 | 5,76° | Nền |
| `Snap this frame` + B1 (`min_occlusion, free=0`) | N=1.541 | 52,9% | — | 0,287 | 0,647 | 5,36° | Tốt |
| `Snap this frame` + B2 (`variance, free=0.25/0.50`) | N=1.541 | 52,8% / 53,1% | — | 0,287 / 0,285 | 0,644 / 0,643 | 5,76° | Tốt |
| **`Snap this frame` + B1+B2 (`min_occ, free=0.35`)** | N=1.541 | **52,9%** | — | **0,286** | **0,648** | **5,36°** | **CHỐT (`SnapConfig` mặc định)** |
| `Snap the sequence` BASE (`variance, free=0`) | Tr=196, N=3.275 | 71,8% | 0,278 | 0,212 | 0,643 | 3,40° | Nền |
| `Snap the sequence` + B1 ONLY (`min_occ, free=0`) | Tr=196, N=3.275 | 69,6% | 0,275 | 0,205 | 0,644 | 3,53° | **Loại** (`<0,3m −2,2%`) |
| **`Snap the sequence` + B2 ONLY (`var, free=0.35`)** | Tr=196, N=3.275 | **72,3%** | **0,274** | **0,205** | **0,647** | **3,41°** | **CHỐT (`snap_sequence` mặc định)** |
| `Snap the sequence` + Paper A L-BFGS (mọi class) | Tr=196, N=3.275 | 51,4% | 0,372 | 0,295 | 0,563 | 4,63° | **Giữ OFF** (`use_joint_lbfgs=False`) |

**Kiểm chứng độc lập trên held-out `mini_val` (`scene-0103, scene-0916`, chưa từng dùng khi tune):**

| Công cụ / Cấu hình | Số mẫu | `<0,3 m` | ADE (m) | med_c (m) | BEV IoU | AOE (°) | Thời gian |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Snap this frame` BASE (`variance, free=0`) | N=1.660 | 52,2% | — | 0,289 | 0,624 | 6,18° | 52,5 s |
| **`Snap this frame` MỚI (`min_occ, free=0.35`)** | N=1.660 | **54,0% (+1,8%)** | — | **0,282 (−7 mm)** | **0,630 (+0,006)** | **5,81° (−0,37°)** | 54,8 s |
| `Snap the sequence` BASE (`variance, free=0`) | Tr=172, N=3.378 | 70,8% | 0,242 | 0,215 | 0,654 | 3,12° | 271,0 s |
| **`Snap the sequence` MỚI (`var, free=0.35`)** | Tr=172, N=3.378 | **71,5% (+0,7%)** | 0,243 | 0,215 | **0,655 (+0,001)** | **3,11° (−0,01°)** | 273,3 s |

### I.3 Kết quả chính thức Auto-Label (`eval_n1_01b_report.py`, 0 CU)

Báo cáo đầy đủ: `datasets/nuscenes_cvat/eval/n1_01b_paper_ab_yolo26x_1280_{mini_val,mini_train}.{json,md}`.

| Split | Cấu hình | T1 mAP | T1 NDS_proxy | T1 IoU (m/med) | T1 R@0.25 / 0.50 | T1 mATE (m) | T1 Yaw / Ax / mAOE | T2 mAP | T2 IoU / R@0.5 / IDSW |
| --- | --- | ---: | ---: | :---: | :---: | ---: | :---: | ---: | :---: |
| `mini_val` | nuScenes Native v2 | 0,6915 | 0,6402 | 0,532 / 0,585 | 0,709 / 0,516 | 0,388 | 34,36° / 3,51° / 38,7° | 0,7177 | 0,535 / 0,515 / 154 |
| **`mini_val`** | **+ Paper A (H3 Heavy-Box L-BFGS)** | **0,7003** | **0,6495** | **0,533 / 0,585** | **0,709 / 0,517** | **0,359** | **34,36° / 3,51° / 38,6°** | **0,7287** | **0,535 / 0,515 / 154** |
| `mini_train` | nuScenes Native v2 | 0,5733 | 0,6041 | 0,541 / 0,576 | 0,691 / 0,495 | 0,359 | 18,16° / 2,64° / 23,5° | 0,5070 | 0,538 / 0,463 / 353 |
| **`mini_train`** | **+ Paper A (H3 Heavy-Box L-BFGS)** | **0,5781** | **0,6084** | **0,542 / 0,577** | **0,692 / 0,495** | **0,349** | **18,15° / 2,60° / 23,4°** | **0,5121** | **0,538 / 0,465 / 351** |

**Điểm nổi bật trên tập held-out `mini_val` (zero data leakage):**
- Bảng 1 `mAP` **lần đầu vượt 0,700** (`0,6915 → 0,7003`, `+0,0088`), `NDS_proxy` **`+0,0093`** (`0,6402 → 0,6495`), `mATE` giảm mạnh **`−2,9 cm`** (`0,388 → 0,359 m`), riêng `bus`: `AP 0,638 → 0,700 (+0,062)`, `IoU 3D 0,777 → 0,820 (+0,043)`, `ATE 0,716 → 0,514 m (−20,2 cm)`, `Yaw 1,3° → 0,8°`.
- Bảng 2 (`vf_guideline`) `mAP` tăng **`+0,0110`** (`0,7177 → 0,7287`), riêng `Bus`: `AP 0,635 → 0,690`, `IoU 3D 0,743 → 0,781`, không tụt bất kỳ chỉ số nào (`IDSW 154`).
- Kiểm thử tự động: **358/358 unit tests OK** (thêm `test_joint_track_refiner.py` kiểm chứng đạo hàm `check_grad < 1e-4`, tọa độ ego-pose đa khung, nội suy cua tròn, Cubic Hermite + `TestPaperB1MinOcclusionHullAndB2FreeSpace` trong `test_frustum_geometry.py`); Docker `cvat_autolabel` (Python 3.11) đã khởi động lại, `/autolabel/api/health` trả `ok` và nạp chuẩn cả 2 profile.

## Phần J — Gói C: `FrustumPointNetLite` (CPU ONNX 5,2 MB) + `LetterboxHeading2DNet` (`ConvNeXt-Tiny`) huấn luyện trên toàn bộ 10 blob `nuScenes v1.0-trainval` (2026-12-11)

**Mục tiêu & nguyên tắc zero-leakage:** phá trần độ khít 3D và giảm lật 180° trên 1-sweep `.pcd` mà vẫn bám sát hoàn toàn đề tài `N1-01B` (frustum 2D→3D) và chạy nhẹ trên CPU ONNX Docker (`cvat_autolabel`). Khi trích xuất dữ liệu từ **toàn bộ 10/10 blob `nuScenes v1.0-trainval`** (tải stream trên Colab A100 qua `aria2c` 16 luồng ~350 MiB/s + `pigz` + 4 worker trích xuất song song, tổng chi phí Colab `45,75 CU`, đã tắt sạch về `0,00 CU/hr`), `extract_nuscenes_frustum_dataset.py` **loại cứng `MINI_VAL_SCENES` (`scene-0103`, `scene-0916`) khỏi cả tập train lẫn tập val** (không dùng kể cả cho early stopping). Toàn bộ ablation cấu hình chạy thuần trên `mini_train` (0 CU); `mini_val` chỉ chấm 1 lần duy nhất sau khi chốt cấu hình.

### J.1 Huấn luyện 3 model Gói C trên Colab A100 (10/10 blob `v1.0-trainval`)

Dữ liệu trích xuất 1-sweep (`n_sweeps=1`, khớp mật độ `.pcd` CVAT): **1.109.358 frustum train / 60.399 frustum val** (10 class) và **324.412 crop train / 38.775 crop val** (7 class phương tiện, letterbox 160×160 giữ nguyên tỷ lệ khung hình, không cắt cụt đầu/đuôi xe dài hay xe máy).

| Model / File (`weights/`) | Kiến trúc & Dung lượng ONNX | Tốc độ CPU ONNX | Kết quả tốt nhất trên tập val `trainval` (chưa lọc `mini_val`) |
| --- | --- | --- | --- |
| `frustum_pointnet_lite.onnx` | `FrustumPointNetLite` (`hidden_scale=1.5`, 3 stage: Seg + T-Net + Box/12-bin Heading/IoU), **5,15 MB** | **25,3 ms / 30 box** (~1 frame) | Ep 39/45 (60.399 frustum): **IoU 0,637 / med 0,682**, **R@0.50 = 0,810**, R@0.25 = 0,946 (`car 0,727/0,935`, `truck 0,659/0,860`, `bus 0,700/0,911`, `ped 0,586/0,806`, `moto 0,556/0,726`, `bike 0,549/0,705`, `cone 0,521/0,635`, `barrier 0,525/0,602`) |
| `heading_2d_letterbox.onnx` (**Chốt**) | `LetterboxHeading2DNet` (`ConvNeXt-Tiny`, 36-bin von Mises + `sin/cos`), **107,01 MB** | **14,19 ms / crop** | Ep 19/22 (38.775 crop): **`pfront_acc 96,14%`**, **Flip 3,83%**, **MAE 9,65°** (`car 97,9% / 2,0%`, `truck 97,0% / 3,1%`, `bus 96,4% / 3,6%`, **`motorcycle 95,3% / 4,7%`**, `bicycle 82,8% / 17,2%`) |
| `heading_2d_mobilenet.onnx` (dự phòng nhẹ) | `LetterboxHeading2DNet` (`MobileNetV3-Large`), **12,31 MB** | **1,29 ms / crop** | Ep 24/25 (38.775 crop): `pfront_acc 95,13%`, Flip 4,79%, MAE 11,98° (`car 97,2%`, `motorcycle 88,5%`) |

### J.2 Phát hiện hình học then chốt: lệch hình bao 2D→3D (`tight YOLO26x` vs `3D cuboid projection`)

Khi thử trực tiếp `FrustumPointNetLite` với bbox 2D gốc của `YOLO26x-seg` trên `mini_train` (đợt 1), `mASE` tăng `0,265 → 0,338` vì bbox 2D của `YOLO26x` ôm sát viền pixel vật thể (nhãn `nuImages`), hẹp hơn **15–55%** so với hình bao 8 đỉnh 3D chiếu xuống ảnh dùng khi trích xuất train (`_project_box7_hull_2d`), đồng thời polygon mask lõm của YOLO đánh dấu `in_mask=0` lên nhiều điểm bánh xe / chân / ghi-đông.

Đo tỷ lệ trung vị `gt_3d_proj / yolo26x_2d` trên `mini_train` và kiểm tra mở rộng hình bao 2D (`EXP`) + tắt mask lõm (`noMask`, để Stage 1 tự phân đoạn 3D):

| Class (`mini_train` đối chứng trực tiếp) | Tỷ lệ mở rộng `[fw, fh]` | IoU 3D thô `RAW` | `EXP` (giữ YOLO mask) | **`EXP + noMask`** | Cải thiện |
| --- | :---: | ---: | ---: | ---: | ---: |
| `car` | `[1.18, 1.15]` | 0,399 | 0,443 | **0,449** | **+0,050** |
| `construction_vehicle` | `[1.19, 1.25]` | 0,376 | 0,493 | **0,492** | **+0,116** |
| `pedestrian` | `[1.55, 1.08]` | 0,283 | 0,393 | **0,413** | **+0,130** |
| `motorcycle` | `[1.48, 1.17]` | 0,224 | 0,399 | **0,465** | **+0,241** |
| `bicycle` | `[1.31, 1.09]` | 0,338 | 0,394 | **0,424** | **+0,086** |
| `traffic_cone` | `[1.47, 1.09]` | 0,342 | 0,448 | **0,464** | **+0,122** |
| `barrier` | `[1.24, 1.15]` | 0,332 | 0,354 | **0,357** | **+0,025** |

### J.3 Ablation cô lập trên `mini_train` (323 frame, 2 bảng, 0 CU, `mini_val` chưa đụng)

Nền (`BASE`): Paper A/B (`T1 mAP 0,5781 / NDS 0,6084 / IoU 0,542/0,577 / R@0.5 0,495 / ATE 0,349 / ASE 0,265 / Yaw 18,15° / Flip 4,5%`; `T2 mAP 0,5121 / IoU 0,538 / R@0.5 0,465 / Yaw 16,95° / Flip 3,8% / IDSW 351`).
Cũng đã sửa lỗi rò nhánh `ground_z_batch` trong `_extract_global_vehicle_components` (chỉ gọi khi `ground_mode == "field"`), khôi phục khớp tuyệt đối 100% baseline khi tắt FPN.

| Biến thể (`mini_train`) | T1 mAP | T1 NDS | T1 IoU (m/med) | T1 R@0.5 | T1 ATE / ASE | T1 Yaw / Flip | T2 mAP | T2 IoU / R@0.5 | T2 Yaw / Flip / IDSW | Quyết định |
| --- | ---: | ---: | :---: | ---: | :---: | :---: | ---: | :---: | :---: | --- |
| `BASE` (Paper A/B) | 0,5781 | 0,6084 | 0,542 / 0,577 | 0,495 | 0,349 / 0,265 | 18,15° / 4,5% | 0,5121 | 0,538 / 0,465 | 16,95° / 3,8% / 351 | Nền |
| `P2_MOB` (`MobileNetV3`, chưa FPN) | 0,5772* | 0,6197 | 0,542 / 0,577 | 0,496 | 0,348 / 0,265 | 16,53° / 3,4% | 0,5116* | 0,538 / 0,463 | 16,87° / 3,9% / 353 | Kém `ConvNeXt` |
| `V1_P2_CNX_ONLY` (`ConvNeXt`, chưa FPN) | 0,5781 | 0,6214 | 0,542 / 0,577 | 0,495 | 0,349 / 0,265 | 15,97° / 3,1% | 0,5121 | 0,538 / 0,465 | 16,59° / 3,6% / 351 | **Chốt Trụ 2** (`NDS +0,0130`) |
| `P1+P2` all-10-cls thô (chưa EXP) | 0,5499 | 0,5808 | 0,537 / 0,555 | 0,489 | 0,324 / 0,338 | 18,47° / 4,8% | 0,4798 | 0,515 / 0,433 | 18,65° / 4,6% / 300 | Loại (`trailer −0,520`, `truck −0,073`) |
| **`V2_FPN7_EXP` (7-cls + EXP + noMask + `barrier_shift=0`)** | **0,6338** | **0,6930** | **0,580 / 0,608** | **0,596** | **0,277 / 0,226** | **10,62° / 1,7%** | **0,5602** | **0,579 / 0,570** | **10,85° / 1,6% / 260** | **CHỐT (thắng sạch cả 2 bảng)** |
| `V3_FPN6_NOCAR` (bỏ `car` khỏi FPN) | 0,6299 | 0,6895 | 0,568 / 0,597 | 0,563 | 0,282 / 0,230 | 11,30° / 1,6% | 0,5508 | 0,567 / 0,530 | 10,94° / 1,4% / 260 | Kém `V2` (`car R50 −0,089`) |
| `V4_FPN7_CAR_SP35` (FPN `car` chỉ `<35 pts`) | 0,6319 | 0,6909 | 0,567 / 0,598 | 0,574 | 0,282 / 0,229 | 11,74° / 2,0% | 0,5569 | 0,563 / 0,541 | 12,11° / 2,0% / 302 | Trộn nhánh tăng IDSW +42 |
| `V5_FPN7_EGO_M06` (`car` ego-heading + `margin=0.06`) | 0,6338 | 0,6918 | 0,580 / 0,608 | 0,596 | 0,277 / 0,226 | 10,72° / 1,7% | 0,5602 | 0,579 / 0,570 | 10,92° / 1,6% / 263 | Kém `V2` nhẹ |
| `V6_FPN7_FLR_CB` (thêm sàn L/W cone & barrier) | 0,6338 | 0,6933 | 0,582 / 0,611 | 0,588 | 0,277 / 0,224 | 10,62° / 1,7% | 0,5602 | 0,579 / 0,570 | 10,85° / 1,6% / 260 | Kéo `barrier R50 −0,059` |
| `V7_FPN8_TRUCK` (thêm `truck` vào FPN) | 0,5560 | 0,5762 | 0,580 / 0,608 | 0,596 | 0,357 / 0,326 | 11,53° / 2,2% | 0,4687 | 0,580 / 0,575 | 11,51° / 2,0% / 267 | Phá `_split_articulated` (`trailer AP 0,000`) |

*\*`P2_MOB` chạy ở đợt 1 trước khi sửa nhánh `ground_z_batch` trong `_extract_global_vehicle_components`.*

**Lý do tách class vật lý rõ ràng:** 3 class xe dài khớp nối (`truck`, `bus`, `trailer`) thường cắt ngang biên 2 camera kề nhau và cần tách đầu kéo/rơ-moóc `_split_articulated`, nên **giữ nguyên trên nhánh 360° LiDAR-first + Paper A L-BFGS**; 7 class đơn cam (`car`, `construction_vehicle`, `pedestrian`, `motorcycle`, `bicycle`, `traffic_cone`, `barrier`) chạy `FrustumPointNetLite` (`mode=replace`, `min_pts=2`, `min_iou=0.18`, `iou_blend=0.35`, `use_mask=false`, `ego_heading=[construction_vehicle]`, kèm `frustum_pointnet_box_expand`). Khi FPN dự đoán tâm amodal trực tiếp cho `barrier`, đặt `barrier_radial_shift_m = 0.0` trong `nuscenes_native_overrides`.

### J.4 Kết quả chính thức (`eval_n1_01b_report.py`, 0 CU — kiểm chứng độc lập trên `mini_val`)

Báo cáo đầy đủ: `datasets/nuscenes_cvat/eval/n1_01b_pkgc_yolo26x_1280_{mini_val,mini_train}.{json,md}`.

| Split | Cấu hình | T1 mAP | T1 NDS_proxy | T1 IoU (m/med) | T1 R@0.25 / 0.50 | T1 mATE / mASE | T1 Yaw / Ax / mAOE / Flip | T2 mAP | T2 IoU (m/med) / R@0.5 / Flip / IDSW |
| --- | --- | ---: | ---: | :---: | :---: | :---: | :---: | ---: | :---: |
| `mini_val` | Paper A/B (trước Gói C) | 0,7003 | 0,6495 | 0,533 / 0,585 | 0,709 / 0,517 | 0,359 / 0,264 | 34,36° / 3,51° / 38,6° / 10,0% | 0,7287 | 0,535 / 0,588 · 0,515 · 9,0% · 154 |
| **`mini_val`** | **+ Gói C (`V2_FPN7_EXP`, độc lập)** | **0,7609** | **0,7481** | **0,563 / 0,595** | **0,799 / 0,592** | **0,271 / 0,247** | **20,13° / 3,35° / 17,3° / 4,7%** | **0,7695** | **0,566 / 0,603 · 0,604 · 5,3% · 114** |
| `mini_train` | Paper A/B (trước Gói C) | 0,5781 | 0,6084 | 0,542 / 0,577 | 0,692 / 0,495 | 0,349 / 0,265 | 18,15° / 2,60° / 23,4° / 4,5% | 0,5121 | 0,538 / 0,570 · 0,465 · 3,8% · 351 |
| **`mini_train`** | **+ Gói C (`V2_FPN7_EXP`)** | **0,6338** | **0,6930** | **0,580 / 0,608** | **0,760 / 0,596** | **0,277 / 0,226** | **10,62° / 2,46° / 7,0° / 1,7%** | **0,5602** | **0,579 / 0,602 · 0,570 · 1,6% · 260** |

**Điểm nổi bật theo class trên tập độc lập `mini_val` (zero data leakage):**
- `car`: `AP 0,760`, `IoU 0,622`, `R@0.5 0,701`, `ATE 0,338 m`, `Yaw 16,8°`, `Flip 4,7%`.
- `truck` / `bus` (giữ 360° LiDAR-first + Paper A): `truck AP 0,868`, `IoU 0,686`, `R@0.5 0,842`, `Flip 0,0%`; `bus AP 0,722`, `IoU 0,805`, `R@0.5 0,909`, `Flip 0,0%`.
- `pedestrian`: `AP 0,824`, `IoU 0,472`, `R@0.5 0,450`, `ATE 0,194 m`, `Flip 3,3%`.
- `motorcycle`: `AP 0,860`, `IoU 0,427` (từ `0,339`), **`R@0.5 0,245`** (từ `0,066`), **`Flip 14,4%`** (giảm mạnh từ `51,0%` trên hàng xe máy đỗ `scene-0916`).
- `bicycle`: **`AP 0,642`** (từ `0,446`), **`IoU 0,479`**, **`R@0.5 0,389`**, **`Flip 0,0%`**.
- `traffic_cone`: `AP 0,650`, **`IoU 0,443`** (từ `0,181`), **`ATE 0,077 m`**.
- Kiểm thử tự động: **365/365 unit tests OK** (`test_frustum_pointnet.py`, `test_heading_2d.py` + test round-trip cấu hình Gói C); Docker `cvat_autolabel` (Python 3.11 + `onnxruntime 1.32.0`) đã khởi động lại, `/autolabel/api/health` trả `ok`, xác nhận nạp và suy luận trực tiếp cả `frustum_pointnet_lite.onnx` và `heading_2d_letterbox.onnx` trên CPU trong container.

## Phần K — Sau góp ý của mentor: chỉ số mới, ngưỡng gán nhãn, sàn bề rộng xe lớn (2026-12-12, 0 CU)

Báo cáo trả lời mentor: [MENTOR_REPORT_2026-12-12.md](MENTOR_REPORT_2026-12-12.md). Số chính thức:
`datasets/nuscenes_cvat/eval/n1_01b_labelset_yolo26x_1280_{mini_val,mini_train}.{json,md}`.

### K.1 Đính chính: mini_train nằm trong dữ liệu train Gói C

`_split_scenes` của `extract_nuscenes_frustum_dataset.py` chỉ bỏ scene-0103 và scene-0916; tính lại hash thì cả 8 scene
mini_train vào **train**. "Zero leakage" ở Phần J chỉ đúng với mini_val. Số mini_train có Gói C, kể cả ablation J.3, là số
lạc quan. Script báo cáo giờ tự ghi cảnh báo này.

### K.2 Chỉ số mới (`guideline_eval.py`, `eval_n1_01b_report.py`)

Hộp dùng được ngay (hai mức), phân bố sai số hướng, MOTA / IDF1, track sai hoàn toàn, kết quả theo khoảng cách / số điểm /
ngày đêm mưa, và bảng "bộ nhãn đưa lên CVAT". Mọi chỉ số cũ khớp tuyệt đối với báo cáo Gói C trước khi đổi cấu hình.

### K.3 Ngưỡng gán nhãn (`label_min_track_score`, `drop_low_score_tracks`)

Điểm track = trung bình `calibrate_track_confidence`. Track dưới ngưỡng không ghi vào CVAT; mAP vẫn tính trên đủ hộp.
Chọn trên mini_train (Bảng 2), lấy mức mà khoảng điểm bị bỏ chỉ đúng dưới ~25%:

| Biến thể (mini_train) | Bỏ (track / hộp) | mAP | P / R | IDSW | IDF1 | Track sai |
| --- | ---: | ---: | :---: | ---: | ---: | ---: |
| Không lọc | 0 | 0,5602 | 0,735 / 0,802 | 260 | 0,720 | 611 / 1239 |
| xe con 0,30, người 0,15 | 455 / 802 | 0,5606 | 0,798 / 0,792 | 200 | 0,753 | 228 / 784 |
| **xe con 0,35, người 0,20 (chốt)** | 567 / 1157 | 0,5606 | 0,828 / 0,785 | 164 | 0,768 | 147 / 672 |
| xe con 0,40, người 0,25 | 655 / 1567 | 0,5558 | 0,853 / 0,765 | 126 | 0,774 | 107 / 584 |
| xe con 0,45, người 0,30 | 756 / 2253 | 0,5402 | 0,895 / 0,726 | 79 | 0,775 | 62 / 483 |

Chốt thêm: construction_vehicle 0,3, barrier 0,2, traffic_cone 0,25. Xe đạp không đặt ngưỡng (hộp điểm 0,15–0,2 trên
mini_train đúng 36/46). mini_val: P 0,809 → 0,895, R 0,876 → 0,860, IDSW 114 → 80, track sai 278 → 46.

### K.4 Sàn bề rộng xe tải / xe buýt ở `vf_guideline`

Bề rộng thường dừng ở 0,88 × prior nên size đạt 0%. Thêm sàn W 1,0 (profile `nuscenes_native` đã có):

| Split | IoU xe tải | IoU xe buýt | Size đạt | R@IoU0.5 |
| --- | :---: | :---: | :---: | :---: |
| mini_train | 0,649 → 0,674 | 0,611 → 0,629 | 17,0% → 17,1% | 0,5699 → 0,5714 |
| mini_val | 0,697 → 0,707 | 0,758 → 0,803 | 13,2% → 14,1% | 0,6044 → 0,6041 |

Thêm cả sàn H cho xe tải thì IoU xe tải mini_train kém hơn (0,667), nên không chọn. Xe buýt mini_val chỉ có 1 track.

### K.5 Đổi ID: các hướng đã thử và không chốt (mini_train)

- Nới điều kiện nối mảnh track (cổng khoảng cách, tỉ lệ size, độ mơ hồ, trục): IDSW 264 → 253–265 (replay không có fit
  ground). Mức tốt nhất phải bỏ hẳn kiểm tra trục của hộp, dễ nối nhầm.
- Ghép người đi bộ (giảm vận tốc, khớp vận tốc tuyến tính, đổi cổng 1,0–2,0 m, đổi trọng số IoU): IDSW 108 → 108–138.
- Sau ngưỡng gán nhãn, khi ghép với GT theo khoảng cách, khoảng một nửa số lần đổi ID là hai track tồn tại cùng lúc,
  phần lớn là người đi bộ gần nhau. Muốn giảm tiếp cần đặc trưng ngoại hình từ ảnh.

### K.6 Trần của các chỉ số còn yếu

- **Size:** một kích thước cố định tốt nhất cho xe con chỉ đạt 19% (mini_val) / 15% (mini_train).
- **Đáy:** theo ước lượng nhanh từ điểm quanh vật (xe con, người, ≤ 30 m), đáy GT cách mặt đường ≤ 10 cm chỉ ở 58% /
  50% hộp.
- **Lật:** 127/138 hộp lật trên mini_val là vật đứng yên.

### K.7 Tắt / bật hai model Gói C trên mini_val (0 CU)

Cùng cấu hình K.3 + K.4, chỉ đổi `enable_frustum_pointnet` và `camera_heading_backend` (tắt model hướng = `orient_anything`;
tắt FPN thì trả `barrier_radial_shift_m` về 0,10). Không chọn ngưỡng nào từ kết quả này. Báo cáo:
`n1_01b_ablation_{models_off,heading_only,frustum_only}_yolo26x_1280_mini_val.{json,md}`.

| Cấu hình | T1 mAP / NDS | T1 R@0.5 | T1 mATE | T1 Yaw / Flip | T2 IDSW | T2 R@0.5 vật 1–5 điểm |
| --- | :---: | ---: | ---: | :---: | ---: | ---: |
| Tắt cả hai (khớp Paper A/B) | 0,7003 / 0,6495 | 0,517 | 0,359 | 34,36° / 10,0% | 154 | 0,248 |
| Chỉ model hướng | 0,7003 / 0,6695 | 0,517 | 0,359 | 26,45° / 5,9% | 154 | 0,248 |
| Chỉ FPN | 0,7609 / 0,7259 | 0,592 | 0,271 | 25,26° / 7,7% | 114 | 0,405 |
| Cả hai (hiện tại) | 0,7609 / 0,7481 | 0,592 | 0,271 | 20,13° / 4,7% | 114 | 0,405 |

Vật trên 100 điểm: R@0.5 0,973 → 0,970, tức FPN chỉ có lợi khi thiếu điểm.

### K.8 Luật size mới: xe con chỉ sàn chiều dài, barrier lấy prior (2026-12-12, 0 CU)

Sàn kích thước xe con (Phần G, H) chỉnh cho bộ fit hình học. Với FPN, gộp size của model theo track đã đạt khoảng 21% trên
mini_val, nhưng sàn W / H kéo về 11%. Chọn trên mini_train (Bảng 2), rồi xác nhận trên mini_val:

| Biến thể (Bảng 2) | mini_train size / IoU | mini_val size / IoU | Quyết định |
| --- | :---: | :---: | --- |
| Sàn cũ [1,0; 0,95; 1,0] | 17,1% / 0,5803 | 14,1% / 0,5667 | Nền |
| Bỏ hết sàn xe con | 17,1% / 0,5808 | 19,6% / 0,5707 | Kém trên train |
| Chỉ sàn W 0,95 | 17,1% / 0,5811 | 20,0% / 0,5706 | Kém trên train |
| **Chỉ sàn L 1,0** | **18,0% / 0,5808** | **20,0% / 0,5690** | **Chốt (cả hai profile)** |
| Barrier = prior (`prior_size_classes`) | 19,9% / 0,5832 | không có barrier | **Chốt, chỉ `vf_guideline`** (Bảng 1 R@0.5 0,596 → 0,591) |
| Kéo size track về prior theo số điểm (xe con, người) | 21,5% (so với 20,8%) | 18,9% (so với 20,0%) | Loại: prior lấy từ mini_train nên tập đó thiên vị |

Kết quả chính thức `n1_01b_size2_yolo26x_1280_*`: mini_val size 14,1% → 20,0%, duyệt luôn 5,9% → 8,8%, chỉnh nhẹ 26,3% →
27,7%; mini_train 17,1% → 20,8%, 5,8% → 8,3%, 31,9% → 36,5%. mAP, yaw, IDSW không đổi. R@0.5 mini_val 0,6041 → 0,6033;
"chỉnh nhẹ" cảnh đêm mini_train 28,9% → 25,3%. `floor_box_sizes` giờ giữ roll / pitch của bước fit mặt đất.

Thử nhanh đoán size từ ảnh: ridge trên đặc trưng đông cứng của model hướng, giữ riêng từng scene, 358 xe: size đạt 8%
(prior) → 10–11%, thêm hình học hộp 2D thì 13–16% (hộp 2D lấy từ GT nên hơi lạc quan). Có tín hiệu nhưng yếu, nên đưa vào
lần train sạch dưới dạng đầu ra phụ (`--with-size`).

### K.9 Rò rỉ còn lại và chuẩn bị train sạch

- Gói C train trên các scene cùng chuyến xe với scene-0103 và scene-0916.
- `class_priors` lấy từ mini_train; prior trailer trùng đúng kích thước của chiếc trailer chiếm gần hết GT.
- `--holdout-scenes-file` chia theo chuyến xe. Quy trình: [DEPLOYMENT.md](DEPLOYMENT.md), mục 7.5.

### K.10 Góp ý mentor lần 2: thống kê theo vật, nút lật cả track, đo thời gian (2026-12-12, 0 CU)

- `GuidelineScore.by_object` và `pedestrian_heading`: kết quả trong MENTOR_REPORT, mục 7.3 và 7.4. Không đổi số cũ nào.
- CVAT: nút "Flip the whole track 180°" (`src/vf-tools/flip-track.ts`), một bước hoàn tác. Đã thử trên task đo giờ, không lưu.
- Review log thêm hai loại `draw` và `work`. Entry cũ không có `kind` được hiểu là `box`.
- QC thêm luật `points_outside` (EVALUATION, mục 4).
- `scripts/timing_study.py`: 9 task (#101–#109) theo ô vuông Latin. Bán kính 20 m bị loại trước khi đo vì hai bộ nhãn gần như
  ngang nhau ở đó (hộp đúng 138 so với 132 trên 179 GT, thuật toán nhỉnh hơn); chốt 30 m (234 so với 256 trên 350).
- Ảnh giao diện trước đó giữ ở tag `sual/cvat-ui:v2.85.0-autolabel-before-flip-track`.

### K.11 Train sạch Gói C, luật đứng yên mới, hướng người từ ảnh (2026-12-12, khoảng 54 CU gồm hai lần hỏng)

Trọng số `weights/clean_1212/`, đưa vào `nuscenes_tuned_config.json` ngày 2026-12-13 (dòng `final`). Báo cáo `n1_01b_clean1212_<cấu hình>_yolo26x_1280_<split>`. Bảng 1:

| Cấu hình | val mAP | val R@2m | val R@0.5 | val yaw | val lật | train mAP | train R@0.5 | train yaw | train lật |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chỉ thuật toán (`algo`) | 0,7003 | 0,829 | 0,517 | 34,4° | 278 | 0,5781 | 0,495 | 18,2° | 223 |
| Chỉ thuật toán + luật mới (`algo_q50`) | 0,7003 | 0,829 | 0,517 | 31,3° | 233 | 0,5781 | 0,495 | 17,7° | 211 |
| Trọng số 11/12 (dùng tới 12/12) | 0,7609 | 0,880 | 0,592 | 20,1° | 138 | 0,6338 (đã thấy) | 0,597 | 10,6° | 89 |
| Trọng số 11/12 + luật mới (`old_q50`) | 0,7609 | 0,880 | 0,592 | 17,6° | 96 | — | — | — | — |
| Chỉ thay model hướng (`head`) | 0,7609 | 0,880 | 0,592 | 18,7° | 115 | — | — | — | — |
| Chỉ thay model hộp (`box`) | 0,7535 | 0,858 | 0,596 | 21,0° | 114 | — | — | — | — |
| Thay cả hai (`both`) | 0,7535 | 0,858 | 0,596 | 18,5° | 75 | 0,6303 | 0,583 | 17,9° | 307 |
| **Thay cả hai + luật mới + người từ ảnh (`final`)** | **0,7535** | **0,858** | **0,596** | **15,7°** | **48** | **0,6303** | **0,583** | **14,6°** | **192** |
| `final`, `frustum_pointnet_min_iou` 0,10 | 0,7513 | 0,854 | 0,591 | 15,8° | 45 | 0,6234 | 0,579 | 14,5° | 190 |

Dòng `algo` của val lấy từ `n1_01b_byobject_model_off`.

**Với YOLO26m (2D mặc định của Docker CPU), mini_val, Bảng 1** (`n1_01b_{before_swap1212,live1212}_yolo26m_1280_mini_val`):

| Cấu hình | mAP | R@2m | R@0.5 | yaw | lật |
| --- | ---: | ---: | ---: | ---: | ---: |
| Trọng số 11/12 | 0,7199 | 0,867 | 0,598 | 20,5° | 157 |
| `final` (dùng từ 13/12) | 0,7176 | 0,852 | 0,586 | 14,0° | 50 |

Cùng xu hướng với YOLO26x, trừ R@0.5: ở đây giảm 0,012 thay vì giữ nguyên. Chưa đo trên mini_train với YOLO26m.

- **Luật đứng yên mới** (`heading_standing_quantile` 0,5; mặc định 1,0 = như cũ): 5 xe đỗ ở mini_train bị lật dù model đọc đúng ở gần như mọi
  ảnh, vì một frame lệch quá 0,6 m loại cả track khỏi bước hướng. Chọn trên mini_train giữa 1,0 / 0,75 / 0,5 và 0,6 / 1,0 m.
- **Người từ ảnh:** thêm `pedestrian` vào `camera_heading_classes`. Chỉ có tác dụng rõ khi đi cùng luật mới, và chỉ dùng được với trọng số mới.
- **Size từ ảnh (đầu ra `size_res`): không dùng.** Trộn với size của pipeline ở mức 0,5 và 1,0, có và không có sàn, cho xe con, người, hai bánh,
  xe lớn: không mức nào hơn rõ trên mini_val (size đạt 23,7% → 17,8–23,7%) hay
  mini_train (17,9% → 15,2–18,5%, phần tăng chỉ ở xe lớn và không lặp lại trên mini_val).
- Xe công trình lật 73 hộp trên mini_train, gần hết thuộc 2 xe. Ở một xe, model hướng sai ở cả 38 ảnh.
- Trên tập dừng sớm, model hướng đúng đầu / đuôi 96,4% ở xe con, 73,2% ở xe công trình, 58,0% ở trailer, 87,4% ở người.

### K.12 Chấm trên 50 scene val chính thức (2026-12-13, khoảng 2,3 CU)

Tập `bigval50`: 50 scene chọn ngẫu nhiên, cố định từ trước trong 150 scene val chính thức (`weights/clean_1212/eval_subset.txt`), 2.014 frame, 12.084 ảnh.
Không trùng chuyến xe với dữ liệu train Gói C hay với nuImages (dữ liệu train detector 2D). **Chỉ chấm, không chỉnh tham số theo tập này.**
Trọng số 11/12 không được chấm ở đây vì đã thấy phần lớn các scene này khi train. 2D: YOLO26x-seg 1280 px.
Báo cáo `n1_01b_bigval50_{live1212,algo,noclamp}_yolo26x_1280`.

| Chỉ số | Tắt kẹp (`noclamp`) | Chỉ thuật toán (`algo`) | **Đang dùng (`live1212`)** |
| --- | ---: | ---: | ---: |
| mAP (Bảng 1) | 0,413 | 0,520 | **0,605** |
| NDS_proxy | 0,364 | 0,508 | **0,618** |
| Recall / Precision @ 2 m | 0,684 / 0,585 | 0,760 / 0,678 | **0,822 / 0,694** |
| IoU 3D trung bình | 0,222 | 0,513 | **0,565** |
| R@IoU0.5 | 0,069 | 0,437 | **0,549** |
| Yaw trung bình | 34,6° | 21,2° | **12,1°** |
| mAP (Bảng 2, mô phỏng) | 0,321 | 0,451 | **0,527** |
| Hộp lật (Bảng 2) | 6,9% | 6,3% | **1,9%** |
| Hộp đạt size (Bảng 2) | 0,0% | 9,0% | **15,7%** |
| Vật tìm thấy / 2.856 | 2.127 | 2.284 | **2.467** |
| Vật "duyệt luôn" / vật tìm thấy | 0,0% | 2,5% | **4,2%** |
| Vật "chỉnh nhẹ" / vật tìm thấy | 0,3% | 17,5% | **24,2%** |
| ID switch | 1.976 | 1.439 | **978** |
| Track sai hoàn toàn (trước ngưỡng gán nhãn) | 3.040 | **2.603** | 3.517 |

Chênh lệch `live1212` − `algo`, khoảng tin cậy 95% (bootstrap 5.000 lần theo scene): recall +4,8 đến +7,6 điểm; duyệt luôn +0,7 đến +2,7;
chỉnh nhẹ +4,8 đến +8,7; vật đạt size +3,7 đến +7,2; vật lật −7,1 đến −3,1; precision −0,8 đến +3,7 (chưa chắc có khác).
mAP theo từng scene: `live1212` cao hơn ở 45/50 scene.

- **Thấp hơn mini_val (0,754) nhiều, gần mini_train (0,630).** mini_val chỉ 2 scene ban ngày, 7/10 class, nên quá lạc quan.
- **Không phải class nào cũng tăng:** AP trailer 0,273 → 0,244, bus 0,459 → 0,454, truck gần như không đổi (0,418 → 0,420).
  Tăng rõ ở xe con (0,616 → 0,731), xe công trình, hai bánh, cọc tiêu, barrier.
- **Xe công trình vẫn ngược 36,5% hộp** (thuật toán 45,9%; Bảng 1). Trailer chỉ tìm được 45%.
- **Mưa ban ngày kém hơn ngày khô:** hộp duyệt luôn 3,5% so với 7,0%, hộp lật 2,4% so với 1,8%. Ban đêm chỉ có 628 hộp GT, chưa kết luận được.
- **`live1212` và `algo` khác nhau cả model lẫn vài luật size** (barrier và sàn kích thước), nên chênh lệch là của cả cấu hình, không riêng model.
- **`noclamp` là đối chứng thô:** hộp lấy đúng phần điểm LiDAR nhìn thấy, trừ vật 1–6 điểm vẫn dùng size chuẩn. Nó bỏ cả kẹp lẫn phần bù
  kích thước bị khuất, nên chênh lệch 0,413 → 0,520 là tác dụng của toàn bộ kiến thức kích thước, không riêng bước kẹp.
  Bản này chạy từ một bản sao code tạm; bản vá và config lưu cạnh báo cáo: `n1_01b_bigval50_noclamp.patch`, `n1_01b_bigval50_{noclamp,algo}_config.json`.

**Tạo lại nhãn "có model" cho task đo thời gian (13/12).** Trước khi ghi, kiểm tra 9 job (#98–#106, CVAT local): trạng thái `new`, không có
người được giao, review log rỗng, nhãn y như lúc tạo. Chỉ thay nhãn của 3 job "có model" (task #103, #105, #107) bằng nhãn của cấu hình đang
dùng (`timing_study/config_model_clean1212.json`, `prelabels_clean1212.pkl`); `prelabels.pkl` (11/12) giữ nguyên. Số track 35/30/30 →
34/31/29. Trên 3 đoạn, hộp đúng (IoU ≥ 0,5) / GT: thuật toán 234, model 11/12 256, model sạch 262 / 350. Recall từng đoạn A/B/C:
0,943/0,908/0,912 → 0,943/0,853/0,882; size đạt 35,3/34,3/24,2% → 38,4/37,6/26,7%.

### K.13 Tập riêng để chỉnh `dev30` (2026-12-13, khoảng 1,3 CU)

Từ nay mọi phân tích lỗi và chỉnh tham số làm trên `dev30` (và mini_train); `bigval50` chỉ chấm lại một lần ở cuối.

- **Cách chọn** (`datasets/nuscenes_cvat/dev30/pick_dev30.py`, chạy trên Colab với metadata đầy đủ): một scene được nhận khi chuyến xe của nó
  không nằm trong nuImages train và không là chuyến xe của 50 scene `bigval50`. Ưu tiên scene val chính thức chưa chấm (thứ tự ngẫu nhiên cố định,
  seed 1): trong 96 scene còn lại **chỉ 5 scene đạt**, vì 50 scene đã chấm phủ 16 chuyến xe. 25 scene còn lại lấy từ 92 scene dùng để dừng sớm
  khi train Gói C sạch (cùng seed): model chưa học trên các chuyến xe này, chúng chỉ dùng để chọn epoch.
- 30 scene, 7 chuyến xe, 1.195 frame, 24.538 hộp GT (Bảng 1), 4 scene đêm, không có scene mưa. Nguồn từng scene: `dev30/dev30_source.json`.
- Colab cũng xác nhận 50 scene `bigval50` không có chuyến xe nào trong nuImages train.

| Bảng 1 | `bigval50` thuật toán | `bigval50` đang dùng | `dev30` thuật toán | `dev30` đang dùng |
| --- | ---: | ---: | ---: | ---: |
| mAP | 0,520 | 0,605 | 0,475 | 0,524 |
| Recall / Precision @ 2 m | 0,760 / 0,678 | 0,822 / 0,694 | 0,745 / 0,620 | 0,796 / 0,654 |
| R@IoU0.5 | 0,437 | 0,549 | 0,407 | 0,486 |
| Yaw mean | 21,2° | 12,1° | 21,8° | 14,3° |
| Hộp lật | 6,8% | 2,0% | 6,7% | 2,8% |
| Size đạt (Bảng 2) | 9,0% | 15,7% | 9,4% | 13,2% |

`dev30` khó hơn `bigval50` nhưng cùng xu hướng: xe con, cọc tiêu, barrier tăng rõ; xe tải (0,428 → 0,405), xe buýt, trailer gần như không đổi;
xe máy không tăng (0,709 → 0,704). Báo cáo `n1_01b_dev30_{live1212,algo}_yolo26x_1280`.

### K.14 Xe lớn mất ở đâu (dev30, cấu hình đang dùng, 2026-12-13, 0 CU)

Mỗi hộp GT hợp lệ (luật Bảng 1) được xếp vào bước đầu tiên hỏng: (0) không camera nào thấy rõ; (2) detector 2D: không có box nào chồng
IoU ≥ 0,3 lên hộp GT chiếu vào ảnh / có nhưng sai class / đúng class nhưng dưới ngưỡng của pipeline; (3) 2D đúng nhưng không có hộp 3D cùng
class trong 2 m (cách khớp như `nuscenes_eval`); (4) khớp nhưng IoU 3D < 0,5; (5) tốt. Script và kết quả: `eval/dev30_error_analysis/`.

| Bước hỏng | xe tải (1.292 hộp, 90 vật) | xe buýt (440, 24) | rơ-moóc (311, 19) | xe công trình (589, 30) | xe con (10.399) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 không camera nào thấy rõ | 2,0% | 5,2% | 3,2% | 1,4% | 0,9% |
| 2 detector 2D: không thấy | 13,5% | 15,9% | 6,1% | 35,3% | 10,4% |
| 2 detector 2D: sai class | 9,0% (6,1% thành xe con) | 12,7% (8,4% thành xe con) | 6,4% (thành xe tải) | 9,7% (7,8% thành xe tải) | 1,1% |
| 2 detector 2D: dưới ngưỡng | 6,7% | 6,1% | 7,7% | 5,4% | 4,6% |
| 3 không có hộp 3D | 13,5% | 10,7% | **32,8%** | 11,2% | 8,5% |
| 4 khớp, IoU < 0,5 | 18,9% | 4,5% | 27,0% | 18,0% | 14,3% |
| 5 tốt | 36,3% | 44,8% | 16,7% | 19,0% | 60,2% |

- **Rơ-moóc hỏng ở bước 3D, không phải 2D:** 60% ca "không có hộp 3D" có hộp rơ-moóc lệch tâm 2–8 m (vật dài 16,7 m trên dev30). Hộp khớp thì
  rộng chỉ bằng 0,68–0,78 GT. Kích thước chuẩn đang dùng lấy từ mini_train (một chiếc): 14,0 × 2,33 × 3,9 m, kẹp tối đa 1,15 lần.
- **Xe tải hỏng rải đều:** 29% ở 2D (231/378 hộp là vật bị che trên 60%, khó tránh), 14% không có hộp 3D (85/149 có hộp xe tải lệch 2–4 m),
  19% IoU < 0,5 chủ yếu do rộng / cao lệch trên 20% hoặc tâm lệch trên 1 m.
- **Xe buýt:** 35% hỏng ở 2D nhưng 91/153 hộp thuộc 3 chiếc nhìn rõ (vis 80–100%), detector gắn nhãn "xe con" lên một phần thân xe hoặc bỏ sót.
- **Xe công trình:** số "2D không thấy" bị đếm cao vì hộp GT của xe có cần cẩu / gầu chiếu ra rộng hơn thân xe nhiều (box 2D đúng class nhưng
  IoU chỉ 0,1–0,3). Khi khớp, sai số hướng trục median 33° ở hộp IoU < 0,5.
- **Hộp dư:** xe công trình 180/273 là đúng vật nhưng tâm lệch 2–5 m (bị tính cả sót lẫn dư); xe tải 101/341 như vậy, 80/341 là xe con / xe
  công trình gán nhầm thành xe tải, 117/341 không có GT trong 5 m.
- IoU 2D giữa hộp GT chiếu và box 2D tốt nhất, ở các hộp đã khớp 3D: median 0,65, p10 0,43, nên ngưỡng 0,3 hợp lý trừ xe công trình.
- Số vật ít (19 rơ-moóc, 24 xe buýt, 30 xe công trình), nên mọi kết luận theo class xe lớn trên dev30 còn nhiễu.

**Thử ngay: kích thước chuẩn xe lớn lấy từ dữ liệu train sạch** (`weights/clean_1212/priors.txt`; báo cáo `n1_01b_dev30_trainpriors_*`):
mAP 0,524 → 0,521. Rơ-moóc R@IoU0.5 0,193 → **0,373**, IoU 3D 0,535 → 0,600; xe buýt AP 0,389 → 0,417; nhưng xe công trình R@IoU0.5
0,214 → 0,051 (model hộp xử lý class này) và yaw xe tải 3,3° → 9,3°. **Không dùng nguyên gói.** Nếu thử tiếp thì chỉ rơ-moóc và xe buýt,
và phải kiểm lại trên mini_train.

### K.15 Nhóm phổ biến: xe con, hai bánh, người đi bộ (dev30, cấu hình đang dùng, 2026-12-13, 0 CU)

Người dùng chọn tập trung vào nhóm phổ biến trên đường thay vì xe lớn. Cùng cách phân loại như K.14 (Bảng 1):

| Bước hỏng | xe con (10.399 hộp, 764 vật) | xe máy (323, 32) | xe đạp (260, 24) | người đi bộ (4.386, 312) |
| --- | ---: | ---: | ---: | ---: |
| 0 không camera nào thấy rõ | 0,9% | 2,2% | 0% | 0,1% |
| 2 detector 2D (không thấy / sai class / dưới ngưỡng) | 16,2% | 27,2% | 34,2% | 30,8% |
| 3 không có hộp 3D | 8,5% | 0,9% | 10,4% | 5,4% |
| 4 khớp, IoU < 0,5 | 14,3% | 24,1% | 39,2% | 25,3% |
| 5 tốt | 60,2% | 45,5% | 16,2% | 38,3% |

Người đi bộ lỗi 2D chủ yếu là người bị che trên 60% (692/1.210 hộp), median 3 điểm LiDAR. Xe con hợp lệ trên dev30: 65% có dưới 20 điểm LiDAR, 50% dưới 10 (median 9, 10.399 hộp GT; đo 13/12). Xe đạp: 8% hộp bị detector gọi là người.

**Trên bộ nhãn đưa lên CVAT (Bảng 2, hộp đã khớp), mục nào chặn mức "Duyệt luôn":**

| | Xe con (8.968 hộp) | Hai bánh (420) | Người (3.430) |
| --- | ---: | ---: | ---: |
| IoU ≥ 0,5 | 80% | 54% | 54% |
| Yaw ≤ 5° | 64% | 45% | 30% |
| Size trong dung sai (5% / 10%) | **14%** | **8%** | 16% |
| Đáy ≤ 10 cm | 49% | 54% | 50% |
| Duyệt luôn | 5,8% | 1,7% | 3,0% |
| Chỉ trượt mỗi size | **25,7%** | 17,9% | 9,4% |
| Dài / rộng / cao: dự đoán ÷ GT (median) | 1,02 / 1,00 / 0,98 | 1,06 / **1,10** / 1,04 | 1,02 / 1,05 / 1,01 |

- **Xe con:** size sai không lệch về một phía (median gần 1,00) mà phân tán: mỗi chiều chỉ 43–55% trong ±5%, 50% hộp đạt ±10% mọi chiều.
  Nếu size đúng, mức "Duyệt luôn" của xe con lên khoảng 31%. Đổi kích thước chuẩn không sửa được lỗi phân tán. Gộp điểm nhiều frame cho xe đứng
  yên (Paper A tĩnh, Phần I) đã thử và bị loại vì làm hỏng size trên dữ liệu 1 sweep.
- **Hai bánh: size lệch về một phía.** Hộp rộng hơn GT 10% (48% hộp thừa quá dung sai) và dài hơn 5,5%. Lỗi lệch một phía sửa được bằng hệ số
  hiệu chỉnh theo class, chọn trên mini_train, kiểm trên dev30.
- nuScenes (Boston, Singapore) có rất ít xe máy: dev30 chỉ 32 chiếc, bigval50 514 hộp. Số đo xe máy ở đây không đại diện cho đường Việt Nam.

### K.16 Hiệu chỉnh kích thước xe hai bánh: không áp dụng (2026-12-13, 0 CU)

Ý định (K.15): hộp xe hai bánh trên dev30 rộng hơn GT 10%, nên nhân kích thước với một hệ số theo class, chọn trên mini_train,
kiểm trên dev30. Đo tỷ số dự đoán ÷ GT (median, dài / rộng / cao) trên các hộp Two_wheels đã khớp, cấu hình đang dùng:

| | mini_train (chọn) | dev30 (kiểm) |
| --- | --- | --- |
| xe máy | 69 hộp: 1,05 / **0,89** / 1,02 | 271 hộp: 1,09 / **1,08** / 1,04 |
| xe đạp | 47 hộp: 0,99 / 1,01 / 1,03 | 149 hộp: 1,00 / **1,17** / 1,02 |
| GT xe máy, median (m) | 2,07 × 0,84 × 1,62 | 2,04 × 0,67 × 1,55 |
| Dự đoán xe máy, median (m) | 2,15 × 0,75 × 1,52 | 2,19 × 0,79 × 1,60 |

Hai tập lệch **ngược chiều**: trên mini_train hộp xe máy hẹp hơn GT, trên dev30 rộng hơn. Hệ số tốt nhất trên mini_train
(rộng × 1,05) sẽ làm dev30 tệ thêm. Dự đoán gần như đứng yên quanh kích thước chuẩn (rộng 0,75–0,79 m), còn GT thay đổi theo tập
(0,84 m so với 0,67 m), tức là loại xe ở mỗi nơi khác nhau. Một hệ số cố định không sửa được, nên không đưa vào cấu hình
(code thử đã gỡ). Với xe máy Việt Nam, kích thước chuẩn phải lấy từ dữ liệu VinFast có nhãn.

### K.17 Hướng người đi bộ đứng yên từ khung xương YOLO26-pose: không áp dụng (2026-12-13, 0 CU)

**Hiện trạng.** Từ khi dùng model Package C ở chế độ `replace`, hộp và hướng của người đi bộ do FrustumPointNetLite (điểm LiDAR)
quyết định. Khung xương 17 khớp (`PoseGuided3DBoxFitter`, keypoint YOLO26x-pose trong cache 2D) chỉ còn chạy cho người mà model
bỏ qua. Sau đó tracker gộp một hướng cho cả track đứng yên (trục 2 lần góc + bỏ phiếu chiều), và model ảnh `heading_2d_letterbox`
bỏ phiếu đầu/đuôi.

**Đo từng frame, trước tracker** (cùng người, `ped_probe.py` / `ped_cmp.py`), lệch so với GT, median:

| Người đứng yên | mini_train (28 người) | dev30 (105 người) |
| --- | ---: | ---: |
| model LiDAR, mỗi frame | 41° (lật 27%) | 60° (lật 34%) |
| khung xương, khi có đường vai | **13°** (lật 6%) | 31° (lật 12%) |
| model LiDAR trên cùng các hộp đó | 34° (lật 14%) | 42° (lật 24%) |
| khung xương, nhìn ngang (`side_limb`) | 63° | 47° |
| pose rút gọn (`vru_heading.py`) | 28° | 34° |
| **Kết quả cuối của cấu hình đang dùng** | 24° (lật 8%) | **25° (lật 15%)** |

Từng frame, khung xương tốt hơn model, nhất là khi thấy hai vai. Nhưng tracker và bước bỏ phiếu camera đã kéo kết quả cuối lên
hơn hẳn từng frame.

**Đưa vào pipeline** (tùy chọn thử `frustum_pointnet_pedestrian_pose_heading`: thay hướng model của người đi bộ bằng hướng pose
khi pose quyết được). Chọn trên mini_train, kiểm trên dev30. Người đứng yên: median / tỷ lệ < 15° / tỷ lệ > 105°:

| Biến thể | mini_train | dev30 | mAP dev30 |
| --- | --- | --- | ---: |
| đang dùng | 23,6° / 26% / 8% | 24,7° / 38% / 15% | 0,524 |
| pose rút gọn | 23,5° / 31% / 7% | – | – |
| chỉ đường vai | 19,7° / 32% / 4% | 27,3° / 32% / 20% | 0,524 |
| **khung xương 17 khớp (chọn trên mini_train)** | 21,9° / **41%** / 5% | 33,9° / **27%** / 13% | 0,524 |

Người đang đi không đổi (khoảng 7–8°, vì tracker lấy hướng theo quỹ đạo). Trên dev30 cả hai biến thể đều làm người đứng yên tệ hơn,
nên không áp dụng, code thử đã gỡ. mini_train chỉ có 28 người đứng yên, dev30 có 105, nên tin dev30 hơn.

Báo cáo: `eval/n1_01b_dev30_pose_{full,shoulder}_yolo26x_1280.*`; script, dữ liệu đo và báo cáo mini_train ở
`eval/dev30_error_analysis/`.

### K.18 Kích thước xe con: giới hạn nằm ở model từng frame, gộp theo track không cứu được (2026-12-13, 0 CU)

Nhãn đưa lên CVAT, xe con đã khớp, tỷ lệ hộp có cả dài, rộng, cao trong ±5% của GT (dung sai Guideline):

| | mini_train | dev30 |
| --- | ---: | ---: |
| Cấu hình đang dùng | 23,1% | 14,4% |
| Một kích thước chung cho mọi xe (median GT) | 13,6% | 10,0% |
| Xe nhiều điểm (GT > 200 điểm) | 16,6% | 19,4% |
| Riêng bề rộng trong ±5% | 47% | 48% |

Kích thước đã được chốt một giá trị cho cả track (dao động trong track = 0), nên lỗi là của cả xe chứ không phải nhiễu từng frame.
Model chỉ hơn "một cỡ chung" 4–10 điểm, kể cả xe gần.

**Gộp kích thước theo track** (`car_probe.py` ghi hộp model từng frame trước tracker, `car_agg.py` thử cách gộp, cùng một xe GT):

| Cách gộp | mini_train (chọn) | dev30 (kiểm) |
| --- | ---: | ---: |
| model từng frame, chưa gộp | 15,2% | 11,0% |
| đang dùng: trung vị có trọng số | 20,5% | 14,8% |
| trung vị thường | 16,2% | 14,1% |
| trọng số × số điểm (tốt nhất trên mini_train) | 21,7% | 13,1% |
| 3 frame nhiều điểm nhất | 17,5% | 9,9% |
| trung bình có trọng số | 19,6% | 16,6% |
| lấy khoảng trải của điểm làm cận dưới (3 chiều / chỉ dài) | 21,2% / 21,0% | 11,6% / 14,9% |
| chiều cao = đỉnh điểm − mặt đất | 12,4% | 5,0% |

Không cách nào thắng trên cả hai tập, chênh lệch chỉ ±2 điểm. Đo trực tiếp từ điểm không dùng được: đám điểm rộng hơn GT
(p90 bề rộng 1,17–1,22 × GT, có thể do gương hoặc điểm vật bên cạnh), còn chiều cao phụ thuộc mặt đất ước lượng (chỉ 11% trong ±5%
trên dev30, model 47%). Kéo về "mẫu xe": 20 mẫu lấy từ mini_train chỉ phủ 54% xe dev30 trong ±5% ngay cả khi chọn đúng mẫu.
Không đổi cấu hình.

Hướng còn lại cần huấn luyện: một model kích thước theo cả track (gộp điểm mọi frame của xe về hệ tọa độ xe, kiểu offboard 3DAL),
thay cho model từng frame. Việc này cần phiên Colab GPU.

### K.19 Hai ý tưởng của người dùng cho xe con: phồng box quanh tâm, và mẫu điểm theo track (2026-12-13, 0 CU)

**Ý tưởng 1: tìm tâm rồi phồng box đến khi phủ hết điểm của xe** (`grow_box.py`). Kích thước = 2 × khoảng cách xa nhất
của điểm tới tâm theo mỗi trục (lấy điểm trong hộp nới 0,15–0,6 m, phân vị 0,95–1,0). Chiều cao giữ của model. Tỷ lệ hộp có
cả 3 chiều trong ±5%:

| | mini_train | dev30 |
| --- | ---: | ---: |
| đang dùng | 20,5% (rộng 47%) | 14,8% (rộng 49%) |
| phồng quanh tâm model, tốt nhất | 14,1% (rộng 35%) | 9,2% (rộng 37%) |
| phồng quanh tâm **GT** (tâm và hướng đúng), tốt nhất | 23,0% (dài 69%, rộng 46%) | 16,2% (dài 70%, rộng 41%) |

Kém hơn model. Kể cả khi biết tâm và hướng đúng, bề rộng đo từ điểm chỉ đúng ±5% ở 34–35% frame dày (≥ 100 điểm). Tỷ số
2 × xa nhất ÷ GT có p10–p90 là 0,88–1,14: điểm LiDAR (gương, nhiễu đo, điểm vật sát bên) không trùng mép hộp GT ở mức 10 cm.
Chiều dài thì có tiềm năng (55% → 70% khi tâm đúng), nhưng chỉ khi tâm đúng, mà tâm của model chưa đủ chính xác. Không áp dụng.

**Ý tưởng 2: lấy một frame chuẩn của track, nhớ điểm của nó, khớp vào frame thiếu** (`template_track.py`). Mẫu = điểm trong
hộp (hệ tọa độ xe) của các frame thật. Khớp bằng tương quan lưới BEV 0,1 m, dịch ±1 m, xoay ±6°.

Trần lợi ích trước (`gap_ceiling.py`, xe con trên nhãn CVAT): hộp thiếu **giữa** track chỉ 1,3% GT (dev30), phần lớn dưới 10
điểm. Tracker đã nội suy 1.150 hộp, IoU ≥ 0,5 ở 70% (hộp thật 81%). Thiếu ở **hai đầu** track 9,5% GT, phần lớn 1–9 điểm. 14% xe
GT bị chia làm ≥ 2 track.

| Thử trên mini_train | kết quả |
| --- | --- |
| Tự kiểm tra: dịch hộp thật ±0,6 m, ±4°, khớp lại bằng mẫu của chính frame đó | về đúng chỗ, lệch tâm median 5 cm (IoU 0,58 → 0,77) |
| (a) Chỉnh hộp nội suy, mẫu từ 3 frame nhiều điểm nhất | IoU ≥ 0,5: 75% → 55%; 66% hộp xấu đi |
| (a) như trên, mẫu từ 2 frame thật gần nhất | 80% → 71%; 57% hộp xấu đi |
| (b) Nối dài track 1–3 frame ở hai đầu | 81 hộp mới (≥ 10 điểm): 15 đúng, 66 sai; không ngưỡng nào cho đúng > sai |

Phần khớp mẫu chạy đúng. Cái hỏng là mẫu lấy từ frame khác: góc nhìn đổi nên phần xe thấy được đổi. Trong frame thiếu điểm
thường ít, nên mẫu khớp vào chỗ khác. Hộp nối dài sai phần lớn rơi vào chỗ không có xe GT (40/66) hoặc trùng xe đã có hộp
(14/66). Không áp dụng. Chưa thử: dùng mẫu để nối hai mảnh track của cùng một xe (14% xe bị chia).

### K.20 Nối mảnh track xe con bị đứt: luật vị trí giúp, mẫu điểm không giúp (2026-12-13, 0 CU)

ID switch của xe con trên nhãn CVAT, dev30 (124 lần; mini_train 51), theo kiểu (`frag.py`):

| Kiểu | dev30 | mini_train |
| --- | ---: | ---: |
| Track A hết, B bắt đầu ngay frame sau (đứt 0 frame) | 40% | 27% |
| A vẫn sống sau đó (nhảy sang vật khác, hoặc hai hộp trùng) | 32% | 35% |
| Đứt 1–6 frame | 14% | 16% |
| B bắt đầu khi A chưa hết | 10% | 20% |
| Đứt > 6 frame (Guideline cho id mới) | 4% | 2% |

Bước nối có sẵn (`track_occlusion.stitch_track_pieces`) từ chối các cặp đứt 0–6 frame của cùng một xe vì (dev30, 67 cặp):
**trục hai mảnh lệch > 35°** 45%, vận tốc khác 24%, vị trí ngoài cổng 18%, mơ hồ 12%. Một mảnh có trục sai, thường là xe xa
chỉ thấy một đầu.

**Thử nối bằng mẫu điểm** (`link_pairs.py`: điểm 2 hộp cuối của A, khớp vào frame đầu của B theo hướng của A): điểm khớp
không tách được cặp cùng xe với cặp khác xe. Thêm điều kiện mẫu điểm làm mất gần hết cặp đúng (dev30: 2 cặp còn lại thay vì 21).

**Luật vị trí** (`link_rules.py`, chọn trên mini_train theo đúng − 2 × sai): nối cặp bước có sẵn từ chối khi đứt ≤ 1 frame,
đầu B cách chỗ A đang đi tới ≤ 2,5 m, kích thước lệch ≤ 1,15 lần, bỏ qua trục và vận tốc, không có ứng viên khác gần
(< 1,5 × khoảng cách + 0,3 m). Offline: mini_train 5 đúng / 0 sai; dev30 28 đúng / 3 sai / 4 không rõ (một đầu không khớp GT).

Đưa vào code: `OcclusionConfig.rescue_*`, cấu hình `stitch_rescue_classes` (mặc định rỗng = tắt). Chấm đầy đủ với
`["car"]` (`eval/n1_01b_dev30_rescue_yolo26x_1280.*`), mọi class:

| | mini_train đang dùng → nối thêm | dev30 đang dùng → nối thêm |
| --- | --- | --- |
| ID switch | 273 → 266 | 630 → **601** |
| id dự đoán phủ nhiều track GT | 67 → 68 | 123 → 128 |
| IDF1 | 0,719 → 0,720 | 0,689 → **0,694** |
| MOTA | 0,4846 → 0,4844 | 0,4003 → 0,4012 |
| mAP / recall / "Duyệt luôn" | không đổi | không đổi (0,524 / 0,796 / 4,7%) |

Giúp ít nhưng cùng chiều trên cả hai tập. Người dùng quyết định chưa bật (2026-12-13): code giữ lại, mặc định tắt.

### K.21 Ngưỡng 2D theo class cho nhóm phổ biến: không còn gì để lấy (2026-12-13, 0 CU)

Ngưỡng `conf_thresholds` được chọn từ trước Package C (Phần G). Thử hạ lại cho xe con, người, hai bánh với model sạch;
bộ lọc ngưỡng gán nhãn theo track (K.3) vẫn giữ. Bảng 1 và nhãn CVAT (Bảng 2) theo class, AP / recall / precision:

| Biến thể | T1 mAP | Xe con | Người | Hai bánh |
| --- | ---: | --- | --- | --- |
| mini_train, đang dùng | 0,6303 | 0,737 / 0,841 / 0,869 | 0,673 / 0,766 / 0,859 | 0,276 / 0,410 / 0,725 |
| A: xe con 0,45 → 0,35 | 0,6324 | 0,738 / 0,848 / 0,860 | như trên | như trên |
| B: xe con 0,25 | 0,6307 | 0,737 / 0,846 / 0,849 | như trên | như trên |
| C: người 0,08, xe máy 0,25, xe đạp 0,15 | 0,6267 | như trên | 0,669 / 0,762 / 0,845 | 0,281 / 0,413 / 0,705 |
| D: người 0,06, xe máy 0,18, xe đạp 0,10 | 0,6284 | như trên | 0,677 / 0,771 / 0,850 | 0,290 / 0,420 / 0,704 |
| dev30, đang dùng | 0,5242 | 0,646 / 0,791 / 0,842 | 0,620 / 0,726 / 0,755 | 0,517 / 0,641 / 0,736 |
| dev30, A (chọn trên mini_train) | 0,5224 | 0,648 / 0,794 / 0,844 | như trên | như trên |

Mọi thay đổi chỉ trong khoảng ±1 điểm. Hạ ngưỡng xe con từ 0,35 xuống 0,25 không thêm recall, nên hộp dưới ngưỡng không phải
nguồn mất chính; phần lớn chỗ detector 2D bỏ sót (K.15) là không có hộp nào (chưa đo riêng hộp dưới ngưỡng đi đâu). Không đổi cấu hình. Lấy lại recall ở bước 2D cần
detector khác hoặc huấn luyện thêm.

### K.22 Đo thời gian thử: gán tay và dùng hệ thống trên 10 frame (2026-12-13)

scene-0103 frame 000–009 (model và ngưỡng chưa từng thấy scene này), 315 hộp GT (70 xe con, 245 người đi bộ), chấm theo
Bảng 2. Mỗi cách một người. Gán tay: bạn trong nhóm, tự bấm giờ. Hệ thống: task #111, Auto Label trên Colab T4 qua
container `cvat_det2d_bridge`, rồi người duyệt và sửa; thời gian lấy từ log của job #108. Script và số liệu:
`datasets/nuscenes_cvat/timing_study/task111/`.

| | Gán tay | Nhãn máy (chưa sửa) | Hệ thống (sau khi sửa) |
| --- | ---: | ---: | ---: |
| Thời gian | 95 phút (đồng hồ) | máy 4,2 phút | 25,3 phút thao tác / 29,3 phút đồng hồ |
| Hộp / hộp IoU ≥ 0,5 | 125 / 87 | 326 / 182 | 234 / 181 |
| Recall / precision | 0,394 / 0,992 | 0,873 / 0,844 | 0,727 / 0,979 |
| IoU 3D trung bình | 0,578 | 0,543 | 0,594 |
| Size đạt | 8,9% | 24,7% | 28,8% |
| Chỉnh nhẹ (trên hộp khớp) | 29,8% | 26,9% | 33,6% |
| Giây / hộp đúng (đồng hồ) | 65,5 | — | 9,7 |

- Theo giây trên mỗi hộp đúng, hệ thống nhanh hơn khoảng 85%. Đây là số đo thử, chưa phải kết luận: mỗi cách chỉ có
  một người nên còn lẫn khác biệt giữa người, và gán tay bấm giờ bằng đồng hồ còn hệ thống lấy từ log.
- Hai cách không ra cùng một sản phẩm. Gán tay chỉ được 39% số hộp GT (21 track, frame 000 có 4 hộp). Khi duyệt, người
  dùng hệ thống xóa 92 hộp; khoảng một nửa khớp GT, phần lớn là người đi bộ (recall người 0,86 → 0,68).
