# Báo cáo Đánh giá N1-01B — Chỉ thuật toán (không model)

- **Split:** `bigval50 (50 scene val chính thức)` (2014 frames) | **Cache:** `datasets/nuscenes_cvat/cache/det2d_bigval50_yolo26x_seg_1280`
- **Thời gian chạy đánh giá:** 1840.4s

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
| **IoU 3D (mean / median)** | 0.513 / 0.549 | 0.532 / 0.575 |
| **Recall @ IoU 3D ≥ 0.25 / 0.50** | 0.649 / 0.437 | 0.639 / 0.450 |
| **Sai số orientation Yaw (mean)** | 21.19° (mAOE 40.6°) | 19.77° (lật 6.3%) |
| **Sai số trục Yaw (mod 180°, median)** | 2.22° | 2.13° |
| **mAP / NDS_proxy** | 0.5203 / 0.5084 | mAP 0.4508 |
| **Recall / Precision @ 2 m** | 0.760 / 0.678 | 0.731 / 0.717 |
| **Thời gian / cuboid (CVAT)** | *Đo thực nghiệm trên task CVAT (`--time-baseline-sec` / `--time-pilot-sec`)* | *—* |

---

## Bảng 1 — Chuẩn `nuScenes` thuần (10 class, tắt 4 luật riêng của guideline)

mAP **0.5203** · NDS_proxy **0.5084** · IoU 3D **0.513** (med 0.549) · mATE 0.470 m · mASE 0.357 · mAOE 0.708 rad (40.6°) · TP 30530/40162 (Pred 45004)

| Class | GT | Pred | TP@2m | Recall | Precision | AP | IoU 3D | R@IoU0.5 | ATE (m) | Yaw err (°) | Flip% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `car` | 19657 | 20095 | 14855 | 0.756 | 0.739 | 0.616 | 0.606 | 0.569 | 0.375 | 18.5 | 5.6% |
| `truck` | 3346 | 3206 | 2254 | 0.674 | 0.703 | 0.418 | 0.533 | 0.437 | 0.577 | 13.2 | 5.5% |
| `bus` | 732 | 861 | 542 | 0.740 | 0.629 | 0.459 | 0.649 | 0.671 | 0.690 | 3.5 | 0.9% |
| `trailer` | 641 | 377 | 304 | 0.474 | 0.806 | 0.273 | 0.543 | 0.342 | 0.605 | 59.7 | 28.0% |
| `construction_vehicle` | 458 | 399 | 229 | 0.500 | 0.574 | 0.257 | 0.376 | 0.109 | 0.772 | 114.2 | 45.9% |
| `pedestrian` | 6866 | 6772 | 5314 | 0.774 | 0.785 | 0.700 | 0.446 | 0.355 | 0.217 | 31.2 | 4.8% |
| `motorcycle` | 514 | 565 | 419 | 0.815 | 0.742 | 0.718 | 0.416 | 0.341 | 0.270 | 45.1 | 16.2% |
| `bicycle` | 610 | 764 | 500 | 0.820 | 0.654 | 0.642 | 0.296 | 0.100 | 0.383 | 73.2 | 34.6% |
| `traffic_cone` | 2813 | 4806 | 2363 | 0.840 | 0.492 | 0.604 | 0.290 | 0.129 | 0.314 | — | — |
| `barrier` | 4525 | 7159 | 3750 | 0.829 | 0.524 | 0.517 | 0.396 | 0.244 | 0.497 | 6.5 | — |

---

## Bảng 2 — Mô phỏng Guideline trên `nuScenes` (8 class — *không phải dữ liệu VF thật*)

mAP **0.4508** · Recall **0.731** · Precision **0.717** · IoU 3D **0.532** (med 0.575) · Yaw err **19.77°** (lật 6.3%) · Size OK 9.0% · Bottom ≤10 cm 52.1% · ID switches 1439 (MOTA 0.405, IDF1 0.677, 2856 track GT) · Tracks >5% 0.1%

| Class (Guideline 8 cls) | GT | AP | Recall | Precision | IoU 3D | Size within tol |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Car` | 20447 | 0.588 | 0.732 | 0.764 | 0.609 | 0.100 |
| `Truck` | 3363 | 0.417 | 0.699 | 0.700 | 0.554 | 0.016 |
| `Trailer` | 638 | 0.281 | 0.506 | 0.816 | 0.542 | 0.000 |
| `Bus` | 729 | 0.433 | 0.745 | 0.730 | 0.652 | 0.039 |
| `Construction_vehicle` | 471 | 0.196 | 0.440 | 0.604 | 0.366 | 0.000 |
| `Pedestrian` | 7364 | 0.627 | 0.725 | 0.813 | 0.426 | 0.085 |
| `Two_wheels` | 1182 | 0.603 | 0.770 | 0.751 | 0.347 | 0.065 |
| `Barrier` | 4316 | 0.461 | 0.814 | 0.497 | 0.385 | 0.136 |

---

## Bộ nhãn đưa lên CVAT (sau ngưỡng gán nhãn)

mAP muốn giữ mọi hộp dù điểm thấp, còn người gán nhãn phải xoá từng hộp thừa. Vì vậy các track điểm thấp (`label_min_track_score`) vẫn được tính ở Bảng 1 và 2 nhưng không ghi vào CVAT.

| Bảng 2 (guideline) | Đầy đủ | Đưa lên CVAT |
| :--- | ---: | ---: |
| Precision | 71.7% | 79.0% |
| Recall | 73.1% | 70.0% |
| mAP | 0.4508 | 0.4369 |
| Track sai hoàn toàn | 2603 | 911 |
| Track dự đoán | 5718 | 3373 |
| ID switch | 1439 | 1002 |
| MOTA | 0.4050 | 0.4870 |
| IDF1 | 0.6768 | 0.7043 |

| Precision / Recall theo class (Bảng 1) | Đầy đủ | Đưa lên CVAT |
| :--- | ---: | ---: |
| `car` | 0.739 / 0.756 | 0.872 / 0.715 |
| `truck` | 0.703 / 0.674 | 0.703 / 0.674 |
| `bus` | 0.629 / 0.740 | 0.629 / 0.740 |
| `trailer` | 0.806 / 0.474 | 0.806 / 0.474 |
| `construction_vehicle` | 0.574 / 0.500 | 0.839 / 0.408 |
| `pedestrian` | 0.785 / 0.774 | 0.837 / 0.758 |
| `motorcycle` | 0.742 / 0.815 | 0.742 / 0.815 |
| `bicycle` | 0.654 / 0.820 | 0.654 / 0.820 |
| `traffic_cone` | 0.492 / 0.840 | 0.623 / 0.743 |
| `barrier` | 0.524 / 0.829 | 0.589 / 0.769 |

---

## Hộp dùng được ngay (Bảng 2)

Tỉ lệ hộp đạt cùng lúc IoU, hướng, kích thước và đáy.

| Mức | Điều kiện | Trên hộp khớp | Trên mọi vật GT | IoU đạt | Yaw đạt | Size đạt | Đáy đạt |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Duyệt luôn | IoU ≥ 0.5, yaw ≤ 5°, size ≤ 5% (xe) / 10%, đáy ≤ 10 cm | **3.7%** | 2.7% | 61.5% | 66.1% | 9.0% | 52.1% |
| Chỉnh nhẹ | IoU ≥ 0.5, yaw ≤ 10°, size ≤ 10% (xe) / 20%, đáy ≤ 20 cm | **22.6%** | 16.6% | 61.5% | 76.6% | 39.0% | 76.1% |

Hộp có cả ba chiều lệch không quá: 5% → 6.1%, 10% → 30.6%, 15% → 51.1%, 20% → 66.5%.

## Phân bố sai số hướng (Bảng 2)

| Class | Hộp khớp | <5° | 5-15° | 15-75° | 75-105 (~90)° | 105-165° | >=165 (~180)° |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tất cả | 28165 | 66.1% | 14.9% | 9.0% | 2.8% | 2.7% | 4.5% |
| `Car` | 14975 | 75.0% | 11.2% | 5.6% | 2.6% | 1.6% | 4.0% |
| `Truck` | 2352 | 83.6% | 8.0% | 2.0% | 0.8% | 1.1% | 4.5% |
| `Trailer` | 323 | 61.0% | 0.3% | 5.0% | 5.9% | 0.0% | 27.9% |
| `Bus` | 543 | 95.8% | 2.6% | 0.5% | 0.0% | 0.4% | 0.7% |
| `Construction_vehicle` | 207 | 14.5% | 0.0% | 15.5% | 9.2% | 19.8% | 41.1% |
| `Pedestrian` | 5342 | 27.8% | 32.7% | 25.5% | 3.4% | 7.5% | 3.2% |
| `Two_wheels` | 910 | 30.3% | 28.2% | 8.5% | 4.2% | 4.8% | 24.0% |
| `Barrier` | 3513 | 83.0% | 8.8% | 4.8% | 3.5% | 0.0% | 0.0% |

## Đếm theo vật (Bảng 2)

Kích thước và hướng được sửa một lần cho cả track, nên một vật sai ở 27 frame chỉ là một lần sửa. Vật được tính theo đa số hộp khớp của nó.

| Class | Vật GT | Tìm thấy | Vật bị lật | Hộp bị lật | Size đạt | Size lệch ≤ 2 lần dung sai | Duyệt luôn | Chỉnh nhẹ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tất cả | 2856 | 2284 | 159 | 1551 | 185 (8.1%) | 819 (35.9%) | 58 (2.5%) | 400 (17.5%) |
| `Car` | 1461 | 1139 | 90 | 697 | 107 (9.4%) | 530 (46.5%) | 34 (3.0%) | 297 (26.1%) |
| `Truck` | 211 | 149 | 10 | 128 | 1 (0.7%) | 12 (8.1%) | 1 (0.7%) | 9 (6.0%) |
| `Trailer` | 44 | 18 | 4 | 90 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `Bus` | 39 | 33 | 0 | 5 | 2 (6.1%) | 9 (27.3%) | 0 (0.0%) | 7 (21.2%) |
| `Construction_vehicle` | 36 | 16 | 7 | 92 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `Pedestrian` | 567 | 493 | 24 | 292 | 36 (7.3%) | 165 (33.5%) | 0 (0.0%) | 39 (7.9%) |
| `Two_wheels` | 91 | 76 | 24 | 247 | 5 (6.6%) | 29 (38.2%) | 0 (0.0%) | 5 (6.6%) |
| `Barrier` | 407 | 360 | 0 | 0 | 34 (9.4%) | 74 (20.6%) | 23 (6.4%) | 43 (11.9%) |

## Hướng người đi bộ: đang đi và đứng yên (Bảng 2)

| | Vật | Hộp khớp | Yaw median | <5° | 5-15° | 15-75° | 75-105 (~90)° | 105-165° | >=165 (~180)° |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Đang đi | 327 | 3746 | 7.31° | 35.9% | 40.5% | 18.1% | 1.4% | 2.9% | 1.3% |
| Đứng yên | 159 | 1589 | 36.97° | 8.9% | 14.3% | 42.9% | 8.0% | 18.3% | 7.5% |

## Theo khoảng cách (Bảng 2)

| Khoảng cách | GT | Recall | Precision | IoU 3D | R@IoU0.5 | Yaw median | Lật | Size đạt | Đáy ≤ 10 cm | Duyệt luôn | Chỉnh nhẹ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0-20 m | 14498 | 0.867 | 0.750 | 0.577 | 0.601 | 1.9° | 5.3% | 9.7% | 69.5% | 5.8% | 28.3% |
| 20-40 m | 19509 | 0.687 | 0.705 | 0.495 | 0.381 | 2.9° | 7.1% | 8.8% | 40.1% | 2.1% | 18.8% |
| >40 m | 4503 | 0.487 | 0.625 | 0.495 | 0.261 | 2.5° | 6.8% | 6.5% | 26.0% | 1.1% | 13.2% |

## Theo số điểm LiDAR trong hộp GT (Bảng 2)

| Số điểm | GT | Recall | Precision | IoU 3D | R@IoU0.5 | Yaw median | Lật | Size đạt | Đáy ≤ 10 cm | Duyệt luôn | Chỉnh nhẹ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2995 | 0.374 | 0.266 | 0.443 | 0.179 | 3.6° | 6.9% | 8.6% | 38.5% | 2.1% | 16.6% |
| 1-5 | 11336 | 0.541 | 0.681 | 0.420 | 0.218 | 6.0° | 9.4% | 7.9% | 37.0% | 1.5% | 13.8% |
| 6-20 | 9857 | 0.808 | 0.772 | 0.504 | 0.456 | 3.1° | 6.2% | 9.9% | 46.8% | 2.6% | 20.5% |
| 21-100 | 8583 | 0.885 | 0.798 | 0.572 | 0.611 | 1.7° | 4.8% | 8.5% | 57.4% | 4.0% | 25.6% |
| >100 | 5739 | 0.932 | 0.858 | 0.662 | 0.799 | 1.0° | 4.5% | 9.9% | 72.8% | 7.8% | 32.9% |

## Theo điều kiện (Bảng 2)

| Điều kiện | GT | Recall | Precision | IoU 3D | R@IoU0.5 | Yaw median | Lật | Size đạt | Đáy ≤ 10 cm | Duyệt luôn | Chỉnh nhẹ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ngày | 30804 | 0.732 | 0.719 | 0.528 | 0.446 | 2.6° | 6.3% | 10.0% | 54.9% | 4.2% | 24.1% |
| ngày + mưa | 7078 | 0.728 | 0.710 | 0.534 | 0.445 | 1.6° | 6.0% | 5.4% | 39.6% | 1.7% | 15.5% |
| đêm | 375 | 0.819 | 0.609 | 0.662 | 0.741 | 1.1° | 1.0% | 0.0% | 51.8% | 0.0% | 21.2% |
| đêm + mưa | 253 | 0.668 | 0.923 | 0.682 | 0.581 | 1.5° | 20.1% | 7.1% | 70.4% | 4.1% | 50.9% |
