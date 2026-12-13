# Báo cáo Đánh giá N1-01B — Cấu hình pipeline đang dùng (model mới)

- **Split:** `bigval50 (50 scene val chính thức)` (2014 frames) | **Cache:** `datasets/nuscenes_cvat/cache/det2d_bigval50_yolo26x_seg_1280`
- **Thời gian chạy đánh giá:** 1980.5s

> **Lưu ý minh bạch:** Bảng 2 chấm theo bộ luật **Mô phỏng Guideline trên dữ liệu `nuScenes`** (GT `nuScenes` được quy đổi tự động sang 8 class + che khuất `≤ 6` frame + lọc hàng rào), **không phải dữ liệu thu thập thật của VinFast**.

---

## Cách đọc số

- **Box 2D đầu vào:** YOLO26x-seg (nuImages, 1280 px) + YOLO26x-pose; các chuyến xe của nuImages không trùng 50 scene này. Không dùng box chiếu từ GT.
- **mAP trung bình trên các class có GT trong split này:** Bảng 1 là 10 class (car, truck, bus, trailer, construction_vehicle, pedestrian, motorcycle, bicycle, traffic_cone, barrier); Bảng 2 là 8 class (Car, Truck, Trailer, Bus, Construction_vehicle, Pedestrian, Two_wheels, Barrier). mAP tính theo khoảng cách tâm (0,5 / 1 / 2 / 4 m) nên không cho biết hộp có khít không; xem IoU 3D và mục "Hộp dùng được ngay".
- **mAOE và Yaw mean:** mAOE là trung bình của từng class; Yaw mean là trung bình trên mọi hộp khớp, nên class đông (xe con, người đi bộ) nặng ký hơn.
- **Size trong dung sai:** cả dài, rộng, cao lệch GT không quá 5% (xe) hoặc 10% (class khác), cùng lúc.
- **Bảng 2 (8 class\*):** \* GT nuScenes quy đổi tự động sang 8 class của guideline, không phải dữ liệu VF thật.
- **ID switch:** số lần một vật GT đổi sang ID dự đoán khác; MOTA và IDF1 là bản đã chuẩn hoá.

## Tóm tắt 3 chỉ số chính đề bài `N1-01B`

| Chỉ số N1-01B | Bảng 1: Chuẩn nuScenes (10 cls, native) | Bảng 2: Mô phỏng VF trên nuScenes (8 cls) |
| :--- | :---: | :---: |
| **IoU 3D (mean / median)** | 0.565 / 0.596 | 0.570 / 0.604 |
| **Recall @ IoU 3D ≥ 0.25 / 0.50** | 0.753 / 0.549 | 0.751 / 0.547 |
| **Sai số orientation Yaw (mean)** | 12.06° (mAOE 22.4°) | 12.24° (lật 1.9%) |
| **Sai số trục Yaw (mod 180°, median)** | 2.20° | 2.30° |
| **mAP / NDS_proxy** | 0.6050 / 0.6182 | mAP 0.5273 |
| **Recall / Precision @ 2 m** | 0.822 / 0.694 | 0.816 / 0.707 |
| **Thời gian / cuboid (CVAT)** | *Đo thực nghiệm trên task CVAT (`--time-baseline-sec` / `--time-pilot-sec`)* | *—* |

---

## Bảng 1 — Chuẩn `nuScenes` thuần (10 class, tắt 4 luật riêng của guideline)

mAP **0.6050** · NDS_proxy **0.6182** · IoU 3D **0.565** (med 0.596) · mATE 0.375 m · mASE 0.314 · mAOE 0.390 rad (22.4°) · TP 32997/40162 (Pred 47573)

| Class | GT | Pred | TP@2m | Recall | Precision | AP | IoU 3D | R@IoU0.5 | ATE (m) | Yaw err (°) | Flip% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `car` | 19657 | 24023 | 16733 | 0.851 | 0.697 | 0.731 | 0.640 | 0.677 | 0.326 | 10.1 | 1.4% |
| `truck` | 3346 | 3267 | 2283 | 0.682 | 0.699 | 0.420 | 0.537 | 0.451 | 0.579 | 4.1 | 0.4% |
| `bus` | 732 | 858 | 535 | 0.731 | 0.624 | 0.454 | 0.642 | 0.649 | 0.670 | 3.4 | 0.8% |
| `trailer` | 641 | 362 | 287 | 0.448 | 0.793 | 0.244 | 0.536 | 0.315 | 0.619 | 26.8 | 8.7% |
| `construction_vehicle` | 458 | 537 | 290 | 0.633 | 0.540 | 0.424 | 0.445 | 0.229 | 0.475 | 86.2 | 36.5% |
| `pedestrian` | 6866 | 7197 | 5592 | 0.814 | 0.777 | 0.759 | 0.495 | 0.455 | 0.172 | 21.4 | 1.5% |
| `motorcycle` | 514 | 553 | 448 | 0.872 | 0.810 | 0.819 | 0.520 | 0.519 | 0.226 | 11.3 | 0.7% |
| `bicycle` | 610 | 698 | 511 | 0.838 | 0.732 | 0.768 | 0.449 | 0.370 | 0.212 | 35.0 | 12.5% |
| `traffic_cone` | 2813 | 4897 | 2605 | 0.926 | 0.532 | 0.757 | 0.400 | 0.306 | 0.189 | — | — |
| `barrier` | 4525 | 5181 | 3713 | 0.821 | 0.717 | 0.673 | 0.483 | 0.434 | 0.284 | 3.1 | — |

---

## Bảng 2 — Mô phỏng Guideline trên `nuScenes` (8 class — *không phải dữ liệu VF thật*)

mAP **0.5273** · Recall **0.816** · Precision **0.707** · IoU 3D **0.570** (med 0.604) · Yaw err **12.24°** (lật 1.9%) · Size OK 15.7% · Bottom ≤10 cm 51.9% · ID switches 978 (MOTA 0.453, IDF1 0.714, 2856 track GT) · Tracks >5% 0.1%

| Class (Guideline 8 cls) | GT | AP | Recall | Precision | IoU 3D | Size within tol |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Car` | 20447 | 0.729 | 0.866 | 0.686 | 0.630 | 0.166 |
| `Truck` | 3363 | 0.409 | 0.704 | 0.680 | 0.551 | 0.016 |
| `Trailer` | 638 | 0.255 | 0.475 | 0.806 | 0.540 | 0.000 |
| `Bus` | 729 | 0.412 | 0.702 | 0.710 | 0.657 | 0.041 |
| `Construction_vehicle` | 471 | 0.383 | 0.626 | 0.528 | 0.428 | 0.000 |
| `Pedestrian` | 7364 | 0.708 | 0.796 | 0.789 | 0.480 | 0.167 |
| `Two_wheels` | 1182 | 0.702 | 0.783 | 0.832 | 0.494 | 0.323 |
| `Barrier` | 4316 | 0.619 | 0.797 | 0.698 | 0.446 | 0.184 |

---

## Bộ nhãn đưa lên CVAT (sau ngưỡng gán nhãn)

mAP muốn giữ mọi hộp dù điểm thấp, còn người gán nhãn phải xoá từng hộp thừa. Vì vậy các track điểm thấp (`label_min_track_score`) vẫn được tính ở Bảng 1 và 2 nhưng không ghi vào CVAT.

| Bảng 2 (guideline) | Đầy đủ | Đưa lên CVAT |
| :--- | ---: | ---: |
| Precision | 70.7% | 82.3% |
| Recall | 81.6% | 78.6% |
| mAP | 0.5273 | 0.5145 |
| Track sai hoàn toàn | 3517 | 802 |
| Track dự đoán | 6589 | 3297 |
| ID switch | 978 | 592 |
| MOTA | 0.4529 | 0.6014 |
| IDF1 | 0.7135 | 0.7673 |

| Precision / Recall theo class (Bảng 1) | Đầy đủ | Đưa lên CVAT |
| :--- | ---: | ---: |
| `car` | 0.697 / 0.851 | 0.840 / 0.825 |
| `truck` | 0.699 / 0.682 | 0.699 / 0.682 |
| `bus` | 0.624 / 0.731 | 0.624 / 0.731 |
| `trailer` | 0.793 / 0.448 | 0.793 / 0.448 |
| `construction_vehicle` | 0.540 / 0.633 | 0.766 / 0.522 |
| `pedestrian` | 0.777 / 0.814 | 0.843 / 0.800 |
| `motorcycle` | 0.810 / 0.872 | 0.810 / 0.872 |
| `bicycle` | 0.732 / 0.838 | 0.732 / 0.838 |
| `traffic_cone` | 0.532 / 0.926 | 0.645 / 0.887 |
| `barrier` | 0.717 / 0.821 | 0.796 / 0.797 |

---

## Hộp dùng được ngay (Bảng 2)

Tỉ lệ hộp đạt cùng lúc IoU, hướng, kích thước và đáy.

| Mức | Điều kiện | Trên hộp khớp | Trên mọi vật GT | IoU đạt | Yaw đạt | Size đạt | Đáy đạt |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Duyệt luôn | IoU ≥ 0.5, yaw ≤ 5°, size ≤ 5% (xe) / 10%, đáy ≤ 10 cm | **6.3%** | 5.1% | 67.0% | 67.7% | 15.7% | 51.9% |
| Chỉnh nhẹ | IoU ≥ 0.5, yaw ≤ 10°, size ≤ 10% (xe) / 20%, đáy ≤ 20 cm | **30.6%** | 24.9% | 67.0% | 80.2% | 49.8% | 75.7% |

Hộp có cả ba chiều lệch không quá: 5% → 10.4%, 10% → 41.9%, 15% → 61.3%, 20% → 73.1%.

## Phân bố sai số hướng (Bảng 2)

| Class | Hộp khớp | <5° | 5-15° | 15-75° | 75-105 (~90)° | 105-165° | >=165 (~180)° |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tất cả | 31409 | 67.7% | 17.1% | 10.2% | 2.2% | 1.4% | 1.4% |
| `Car` | 17707 | 74.3% | 12.7% | 9.0% | 1.9% | 1.0% | 1.1% |
| `Truck` | 2366 | 88.2% | 8.8% | 1.7% | 0.7% | 0.2% | 0.5% |
| `Trailer` | 303 | 78.9% | 0.7% | 5.3% | 6.6% | 0.0% | 8.6% |
| `Bus` | 512 | 95.5% | 2.1% | 1.2% | 0.0% | 0.4% | 0.8% |
| `Construction_vehicle` | 295 | 19.7% | 21.0% | 10.5% | 3.0% | 9.2% | 36.6% |
| `Pedestrian` | 5860 | 31.0% | 36.9% | 23.0% | 4.8% | 3.6% | 0.6% |
| `Two_wheels` | 926 | 43.2% | 36.7% | 12.3% | 0.7% | 1.5% | 5.6% |
| `Barrier` | 3440 | 87.7% | 10.0% | 1.5% | 0.8% | 0.0% | 0.0% |

## Đếm theo vật (Bảng 2)

Kích thước và hướng được sửa một lần cho cả track, nên một vật sai ở 27 frame chỉ là một lần sửa. Vật được tính theo đa số hộp khớp của nó.

| Class | Vật GT | Tìm thấy | Vật bị lật | Hộp bị lật | Size đạt | Size lệch ≤ 2 lần dung sai | Duyệt luôn | Chỉnh nhẹ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tất cả | 2856 | 2467 | 65 | 527 | 335 (13.6%) | 1115 (45.2%) | 104 (4.2%) | 598 (24.2%) |
| `Car` | 1461 | 1298 | 37 | 231 | 197 (15.2%) | 747 (57.6%) | 66 (5.1%) | 446 (34.4%) |
| `Truck` | 211 | 151 | 4 | 13 | 1 (0.7%) | 12 (7.9%) | 1 (0.7%) | 8 (5.3%) |
| `Trailer` | 44 | 18 | 1 | 26 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `Bus` | 39 | 32 | 0 | 5 | 2 (6.2%) | 8 (25.0%) | 0 (0.0%) | 6 (18.8%) |
| `Construction_vehicle` | 36 | 25 | 10 | 112 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `Pedestrian` | 567 | 514 | 8 | 78 | 77 (15.0%) | 227 (44.2%) | 3 (0.6%) | 65 (12.6%) |
| `Two_wheels` | 91 | 75 | 5 | 62 | 20 (26.7%) | 42 (56.0%) | 5 (6.7%) | 22 (29.3%) |
| `Barrier` | 407 | 354 | 0 | 0 | 38 (10.7%) | 79 (22.3%) | 29 (8.2%) | 51 (14.4%) |

## Hướng người đi bộ: đang đi và đứng yên (Bảng 2)

| | Vật | Hộp khớp | Yaw median | <5° | 5-15° | 15-75° | 75-105 (~90)° | 105-165° | >=165 (~180)° |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Đang đi | 333 | 4089 | 6.42° | 39.7% | 41.0% | 16.6% | 1.2% | 1.2% | 0.3% |
| Đứng yên | 168 | 1758 | 22.85° | 10.9% | 27.5% | 37.8% | 13.3% | 9.2% | 1.2% |

## Theo khoảng cách (Bảng 2)

| Khoảng cách | GT | Recall | Precision | IoU 3D | R@IoU0.5 | Yaw median | Lật | Size đạt | Đáy ≤ 10 cm | Duyệt luôn | Chỉnh nhẹ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0-20 m | 14498 | 0.877 | 0.799 | 0.617 | 0.662 | 1.9° | 1.8% | 16.9% | 70.3% | 9.3% | 37.8% |
| 20-40 m | 19509 | 0.793 | 0.690 | 0.544 | 0.494 | 2.8° | 1.8% | 15.1% | 42.1% | 4.7% | 27.0% |
| >40 m | 4503 | 0.714 | 0.532 | 0.507 | 0.401 | 2.9° | 2.4% | 13.2% | 25.9% | 2.2% | 19.4% |

## Theo số điểm LiDAR trong hộp GT (Bảng 2)

| Số điểm | GT | Recall | Precision | IoU 3D | R@IoU0.5 | Yaw median | Lật | Size đạt | Đáy ≤ 10 cm | Duyệt luôn | Chỉnh nhẹ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2995 | 0.567 | 0.329 | 0.474 | 0.285 | 4.5° | 1.0% | 15.4% | 37.0% | 3.8% | 21.4% |
| 1-5 | 11336 | 0.731 | 0.635 | 0.481 | 0.364 | 5.4° | 2.5% | 15.7% | 37.3% | 3.0% | 20.3% |
| 6-20 | 9857 | 0.851 | 0.758 | 0.557 | 0.560 | 2.6° | 1.5% | 17.1% | 48.5% | 5.9% | 29.7% |
| 21-100 | 8583 | 0.898 | 0.847 | 0.620 | 0.679 | 1.5° | 1.4% | 15.7% | 59.8% | 8.3% | 36.9% |
| >100 | 5739 | 0.929 | 0.882 | 0.687 | 0.824 | 1.2° | 2.5% | 13.2% | 73.0% | 10.2% | 41.8% |

## Theo điều kiện (Bảng 2)

| Điều kiện | GT | Recall | Precision | IoU 3D | R@IoU0.5 | Yaw median | Lật | Size đạt | Đáy ≤ 10 cm | Duyệt luôn | Chỉnh nhẹ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ngày | 30804 | 0.819 | 0.704 | 0.569 | 0.550 | 2.6° | 1.8% | 17.0% | 54.9% | 7.0% | 32.2% |
| ngày + mưa | 7078 | 0.802 | 0.722 | 0.560 | 0.513 | 1.7° | 2.4% | 10.5% | 37.8% | 3.5% | 21.8% |
| đêm | 375 | 0.883 | 0.646 | 0.693 | 0.827 | 1.1° | 0.3% | 7.0% | 48.6% | 2.1% | 46.2% |
| đêm + mưa | 253 | 0.692 | 0.888 | 0.716 | 0.640 | 2.4° | 0.6% | 2.9% | 73.7% | 1.7% | 53.7% |
