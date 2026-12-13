# Báo cáo Đánh giá N1-01B — Chỉ thuật toán, tắt kẹp kích thước

- **Split:** `bigval50 (50 scene val chính thức)` (2014 frames) | **Cache:** `datasets/nuscenes_cvat/cache/det2d_bigval50_yolo26x_seg_1280`
- **Thời gian chạy đánh giá:** 1886.7s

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
| **IoU 3D (mean / median)** | 0.222 / 0.175 | 0.214 / 0.163 |
| **Recall @ IoU 3D ≥ 0.25 / 0.50** | 0.231 / 0.069 | 0.202 / 0.062 |
| **Sai số orientation Yaw (mean)** | 34.56° (mAOE 50.5°) | 34.63° (lật 6.9%) |
| **Sai số trục Yaw (mod 180°, median)** | 5.47° | 5.47° |
| **mAP / NDS_proxy** | 0.4129 / 0.3640 | mAP 0.3205 |
| **Recall / Precision @ 2 m** | 0.684 / 0.585 | 0.631 / 0.600 |
| **Thời gian / cuboid (CVAT)** | *Đo thực nghiệm trên task CVAT (`--time-baseline-sec` / `--time-pilot-sec`)* | *—* |

---

## Bảng 1 — Chuẩn `nuScenes` thuần (10 class, tắt 4 luật riêng của guideline)

mAP **0.4129** · NDS_proxy **0.3640** · IoU 3D **0.222** (med 0.175) · mATE 0.595 m · mASE 0.675 · mAOE 0.882 rad (50.5°) · TP 27466/40162 (Pred 46934)

| Class | GT | Pred | TP@2m | Recall | Precision | AP | IoU 3D | R@IoU0.5 | ATE (m) | Yaw err (°) | Flip% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `car` | 19657 | 21668 | 13009 | 0.662 | 0.600 | 0.347 | 0.256 | 0.099 | 0.928 | 39.4 | 7.4% |
| `truck` | 3346 | 3430 | 1712 | 0.512 | 0.499 | 0.223 | 0.364 | 0.145 | 0.905 | 34.7 | 6.8% |
| `bus` | 732 | 1075 | 201 | 0.275 | 0.187 | 0.101 | 0.363 | 0.086 | 0.927 | 24.2 | 1.5% |
| `trailer` | 641 | 399 | 202 | 0.315 | 0.506 | 0.092 | 0.392 | 0.109 | 0.758 | 74.8 | 24.8% |
| `construction_vehicle` | 458 | 429 | 233 | 0.509 | 0.543 | 0.260 | 0.243 | 0.026 | 0.872 | 88.2 | 9.4% |
| `pedestrian` | 6866 | 6706 | 5266 | 0.767 | 0.785 | 0.698 | 0.137 | 0.004 | 0.197 | 32.6 | 5.8% |
| `motorcycle` | 514 | 605 | 402 | 0.782 | 0.664 | 0.679 | 0.181 | 0.000 | 0.280 | 81.6 | 13.2% |
| `bicycle` | 610 | 746 | 477 | 0.782 | 0.639 | 0.637 | 0.171 | 0.002 | 0.283 | 74.7 | 13.6% |
| `traffic_cone` | 2813 | 4668 | 2295 | 0.816 | 0.492 | 0.586 | 0.203 | 0.048 | 0.302 | — | — |
| `barrier` | 4525 | 7208 | 3669 | 0.811 | 0.509 | 0.507 | 0.163 | 0.010 | 0.497 | 4.8 | — |

---

## Bảng 2 — Mô phỏng Guideline trên `nuScenes` (8 class — *không phải dữ liệu VF thật*)

mAP **0.3205** · Recall **0.631** · Precision **0.600** · IoU 3D **0.214** (med 0.163) · Yaw err **34.63°** (lật 6.9%) · Size OK 0.0% · Bottom ≤10 cm 53.3% · ID switches 1976 (MOTA 0.160, IDF1 0.564, 2856 track GT) · Tracks >5% 0.1%

| Class (Guideline 8 cls) | GT | AP | Recall | Precision | IoU 3D | Size within tol |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Car` | 20447 | 0.312 | 0.612 | 0.597 | 0.240 | 0.001 |
| `Truck` | 3363 | 0.214 | 0.513 | 0.481 | 0.357 | 0.000 |
| `Trailer` | 638 | 0.081 | 0.287 | 0.468 | 0.401 | 0.000 |
| `Bus` | 729 | 0.092 | 0.240 | 0.226 | 0.383 | 0.000 |
| `Construction_vehicle` | 471 | 0.219 | 0.480 | 0.592 | 0.244 | 0.000 |
| `Pedestrian` | 7364 | 0.617 | 0.716 | 0.787 | 0.125 | 0.000 |
| `Two_wheels` | 1182 | 0.574 | 0.734 | 0.733 | 0.174 | 0.001 |
| `Barrier` | 4316 | 0.455 | 0.780 | 0.513 | 0.172 | 0.000 |

---

## Bộ nhãn đưa lên CVAT (sau ngưỡng gán nhãn)

mAP muốn giữ mọi hộp dù điểm thấp, còn người gán nhãn phải xoá từng hộp thừa. Vì vậy các track điểm thấp (`label_min_track_score`) vẫn được tính ở Bảng 1 và 2 nhưng không ghi vào CVAT.

| Bảng 2 (guideline) | Đầy đủ | Đưa lên CVAT |
| :--- | ---: | ---: |
| Precision | 60.0% | 68.9% |
| Recall | 63.1% | 59.1% |
| mAP | 0.3205 | 0.3090 |
| Track sai hoàn toàn | 3040 | 1006 |
| Track dự đoán | 6358 | 3461 |
| ID switch | 1976 | 1331 |
| MOTA | 0.1597 | 0.2893 |
| IDF1 | 0.5638 | 0.5969 |

| Precision / Recall theo class (Bảng 1) | Đầy đủ | Đưa lên CVAT |
| :--- | ---: | ---: |
| `car` | 0.600 / 0.662 | 0.740 / 0.597 |
| `truck` | 0.499 / 0.512 | 0.499 / 0.512 |
| `bus` | 0.187 / 0.275 | 0.187 / 0.275 |
| `trailer` | 0.506 / 0.315 | 0.506 / 0.315 |
| `construction_vehicle` | 0.543 / 0.509 | 0.852 / 0.415 |
| `pedestrian` | 0.785 / 0.767 | 0.842 / 0.755 |
| `motorcycle` | 0.664 / 0.782 | 0.664 / 0.782 |
| `bicycle` | 0.639 / 0.782 | 0.639 / 0.782 |
| `traffic_cone` | 0.492 / 0.816 | 0.628 / 0.720 |
| `barrier` | 0.509 / 0.811 | 0.576 / 0.750 |

---

## Hộp dùng được ngay (Bảng 2)

Tỉ lệ hộp đạt cùng lúc IoU, hướng, kích thước và đáy.

| Mức | Điều kiện | Trên hộp khớp | Trên mọi vật GT | IoU đạt | Yaw đạt | Size đạt | Đáy đạt |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Duyệt luôn | IoU ≥ 0.5, yaw ≤ 5°, size ≤ 5% (xe) / 10%, đáy ≤ 10 cm | **0.0%** | 0.0% | 9.9% | 45.5% | 0.0% | 53.3% |
| Chỉnh nhẹ | IoU ≥ 0.5, yaw ≤ 10°, size ≤ 10% (xe) / 20%, đáy ≤ 20 cm | **0.6%** | 0.4% | 9.9% | 56.8% | 1.1% | 77.2% |

Hộp có cả ba chiều lệch không quá: 5% → 0.0%, 10% → 0.9%, 15% → 3.5%, 20% → 7.7%.

## Phân bố sai số hướng (Bảng 2)

| Class | Hộp khớp | <5° | 5-15° | 15-75° | 75-105 (~90)° | 105-165° | >=165 (~180)° |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tất cả | 24316 | 45.5% | 16.7% | 14.6% | 13.2% | 5.3% | 4.7% |
| `Car` | 12503 | 44.0% | 14.1% | 14.2% | 17.6% | 4.5% | 5.5% |
| `Truck` | 1725 | 56.6% | 7.6% | 7.6% | 20.0% | 1.4% | 6.7% |
| `Trailer` | 183 | 41.0% | 0.0% | 22.4% | 3.8% | 13.1% | 19.7% |
| `Bus` | 175 | 68.0% | 4.0% | 12.0% | 16.0% | 0.0% | 0.0% |
| `Construction_vehicle` | 226 | 8.8% | 6.2% | 16.4% | 21.7% | 36.7% | 10.2% |
| `Pedestrian` | 5269 | 25.6% | 34.1% | 24.1% | 4.3% | 8.8% | 3.2% |
| `Two_wheels` | 867 | 12.3% | 7.3% | 17.4% | 35.2% | 14.1% | 13.7% |
| `Barrier` | 3368 | 86.3% | 8.7% | 3.6% | 1.4% | 0.0% | 0.0% |

## Đếm theo vật (Bảng 2)

Kích thước và hướng được sửa một lần cho cả track, nên một vật sai ở 27 frame chỉ là một lần sửa. Vật được tính theo đa số hộp khớp của nó.

| Class | Vật GT | Tìm thấy | Vật bị lật | Hộp bị lật | Size đạt | Size lệch ≤ 2 lần dung sai | Duyệt luôn | Chỉnh nhẹ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tất cả | 2856 | 2127 | 152 | 1449 | 0 (0.0%) | 14 (0.7%) | 0 (0.0%) | 6 (0.3%) |
| `Car` | 1461 | 1035 | 94 | 828 | 0 (0.0%) | 8 (0.8%) | 0 (0.0%) | 4 (0.4%) |
| `Truck` | 211 | 123 | 11 | 121 | 0 (0.0%) | 1 (0.8%) | 0 (0.0%) | 0 (0.0%) |
| `Trailer` | 44 | 16 | 4 | 36 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `Bus` | 39 | 21 | 0 | 0 | 0 (0.0%) | 1 (4.8%) | 0 (0.0%) | 1 (4.8%) |
| `Construction_vehicle` | 36 | 17 | 3 | 24 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `Pedestrian` | 567 | 487 | 26 | 309 | 0 (0.0%) | 3 (0.6%) | 0 (0.0%) | 0 (0.0%) |
| `Two_wheels` | 91 | 78 | 14 | 131 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `Barrier` | 407 | 350 | 0 | 0 | 0 (0.0%) | 1 (0.3%) | 0 (0.0%) | 1 (0.3%) |

## Hướng người đi bộ: đang đi và đứng yên (Bảng 2)

| | Vật | Hộp khớp | Yaw median | <5° | 5-15° | 15-75° | 75-105 (~90)° | 105-165° | >=165 (~180)° |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Đang đi | 323 | 3724 | 7.67° | 33.8% | 41.1% | 18.4% | 1.8% | 3.6% | 1.3% |
| Đứng yên | 159 | 1540 | 44.35° | 6.0% | 17.1% | 37.7% | 10.3% | 21.2% | 7.8% |

## Theo khoảng cách (Bảng 2)

| Khoảng cách | GT | Recall | Precision | IoU 3D | R@IoU0.5 | Yaw median | Lật | Size đạt | Đáy ≤ 10 cm | Duyệt luôn | Chỉnh nhẹ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0-20 m | 14498 | 0.814 | 0.646 | 0.273 | 0.134 | 4.0° | 6.1% | 0.0% | 68.2% | 0.0% | 1.2% |
| 20-40 m | 19509 | 0.561 | 0.578 | 0.158 | 0.020 | 10.8° | 7.8% | 0.1% | 41.3% | 0.0% | 0.0% |
| >40 m | 4503 | 0.348 | 0.478 | 0.160 | 0.014 | 25.9° | 6.8% | 0.1% | 25.8% | 0.0% | 0.2% |

## Theo số điểm LiDAR trong hộp GT (Bảng 2)

| Số điểm | GT | Recall | Precision | IoU 3D | R@IoU0.5 | Yaw median | Lật | Size đạt | Đáy ≤ 10 cm | Duyệt luôn | Chỉnh nhẹ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2995 | 0.256 | 0.123 | 0.141 | 0.008 | 7.8° | 7.6% | 0.3% | 37.8% | 0.0% | 0.8% |
| 1-5 | 11336 | 0.440 | 0.540 | 0.125 | 0.009 | 15.3° | 8.6% | 0.1% | 37.3% | 0.0% | 0.1% |
| 6-20 | 9857 | 0.706 | 0.698 | 0.147 | 0.016 | 9.1° | 6.7% | 0.0% | 47.7% | 0.0% | 0.1% |
| 21-100 | 8583 | 0.788 | 0.758 | 0.217 | 0.045 | 5.8° | 7.2% | 0.0% | 58.0% | 0.0% | 0.1% |
| >100 | 5739 | 0.843 | 0.793 | 0.410 | 0.303 | 1.7° | 5.0% | 0.0% | 73.7% | 0.0% | 2.7% |

## Theo điều kiện (Bảng 2)

| Điều kiện | GT | Recall | Precision | IoU 3D | R@IoU0.5 | Yaw median | Lật | Size đạt | Đáy ≤ 10 cm | Duyệt luôn | Chỉnh nhẹ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ngày | 30804 | 0.649 | 0.619 | 0.210 | 0.062 | 6.5° | 6.4% | 0.0% | 54.9% | 0.0% | 0.7% |
| ngày + mưa | 7078 | 0.555 | 0.523 | 0.222 | 0.055 | 4.6° | 7.0% | 0.0% | 44.4% | 0.0% | 0.2% |
| đêm | 375 | 0.643 | 0.505 | 0.330 | 0.205 | 5.4° | 24.9% | 0.0% | 53.1% | 0.0% | 0.0% |
| đêm + mưa | 253 | 0.553 | 0.800 | 0.325 | 0.103 | 71.7° | 33.6% | 0.0% | 75.0% | 0.0% | 0.0% |
