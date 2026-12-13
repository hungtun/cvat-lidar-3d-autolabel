# N1-01B: báo cáo sau góp ý của mentor (12/12/2026)

Tài liệu này trả lời từng góp ý, sửa những chỗ báo cáo trước ghi chưa rõ, và nêu kết quả sau đợt chỉnh nhanh.
Báo cáo đầy đủ: `datasets/nuscenes_cvat/eval/n1_01b_size2_yolo26x_1280_{mini_val,mini_train}.md`. Phép đo tắt / bật model tự train:
`n1_01b_ablation_{models_off,heading_only,frustum_only}_yolo26x_1280_mini_val.md` trong cùng thư mục (chỉ có trên máy chạy
đánh giá, không nằm trong git; báo cáo của bản nộp ở `docs/results/`).

**Góp ý lần 2 (12:24 ngày 12/12) được trả lời ở mục 7.** Tối 12/12 nhóm đã train lại Gói C trên dữ liệu sạch: kết quả và các chỗ phải
đính chính ở **mục 8**. Từ 13/12 pipeline chạy trọng số sạch (mục 8.4). Chấm trên 50 scene val chính thức ở **mục 9**,
đo thời gian thử ở **mục 10**.

**Số đại diện từ 13/12 là mục 9: 50 scene val chính thức, 2.014 frame, model chưa thấy, nhóm chỉ chấm và không chỉnh gì theo tập này.**
mAP: thuật toán 0,520, bản đang dùng **0,605**. Số này thấp hơn mini_val (0,754) nhiều, vì mini_val chỉ có 2 scene ban ngày.
Các số ở mục 1–7 là của bản train ngày 11/12, đo trên mini_val / mini_train, giữ lại làm lịch sử. Chữ "hiện tại" ở các mục đó
nghĩa là "tại thời điểm 12/12".

## 1. Nhóm có tự train model, và lý do

**Nhóm xin nói rõ trước:** pipeline hiện tại không còn là pipeline cổ điển thuần. Số mAP 0,76 đã gửi có dùng model do
nhóm tự train, và báo cáo trước chưa ghi điều này. Góp ý "pipeline không cần train" đúng với bản ý tưởng ban đầu, không
còn đúng với bản này.

### 1.1 Tóm tắt lý do

> Nhóm bắt đầu bằng thuật toán hình học và chỉ train sau khi đã thử nhiều cách cải tiến nó. Đến mức mAP 0,700, các cải
> tiến hình học tiếp theo gần như không làm hộp khít hơn. Lý do là thiếu thông tin: vật ở xa hoặc bị che chỉ có vài điểm
> LiDAR, nên việc fit hộp vào điểm không cho biết phần không nhìn thấy. Con người xử lý ca này bằng kinh nghiệm về hình
> dáng vật, và model học đúng kinh nghiệm đó từ 1,1 triệu mẫu. Trên 2 scene model chưa từng thấy, chỉ bật hai model tự
> train, mọi thứ khác giữ nguyên, tỉ lệ vật có hộp khít (IoU ≥ 0,5) tăng từ 51,7% lên 59,2% và số hộp lật 180° giảm một
> nửa ở Bảng 1 (Bảng 2 đếm theo vật thì giảm ít hơn: 16 → 12 vật, mục 7.3). Luồng của đề tài không đổi: vẫn là bbox 2D → frustum → cuboid. Model chỉ thay bước fit hộp và đoán hướng, là hai
> bước thuật toán yếu nhất. Chỗ nào thuật toán tốt hơn, nhóm vẫn giữ thuật toán.
>
> **Cập nhật 13/12, trên 50 scene val chính thức** (mục 9, Bảng 1): mAP 0,520 → **0,605**, tỉ lệ hộp khít (IoU ≥ 0,5) 43,7% →
> **54,9%**, hộp lật 6,8% → **2,0%**. Bản có model cao hơn ở 45/50 scene. Cấu hình có model còn khác thuật toán ở vài luật size, nên
> đây là mức tăng của cả cấu hình, không riêng model.

### 1.2 Vẫn đúng đề tài

Đề tài N1-01B là "Cuboid từ bbox 2D chiếu sang LiDAR (frustum)".

| Bước | Cách làm hiện tại | Tự train? |
| --- | --- | --- |
| 1. Bbox 2D trên ảnh | YOLO26x-seg, train tiếp trên nuImages để có đủ 10 class | Có |
| 2. Chiếu bbox thành frustum, lấy điểm LiDAR | Hình học + calib | Không |
| 3. Fit cuboid trong frustum | `FrustumPointNetLite` cho 7 class; xe tải, xe buýt, trailer vẫn dùng thuật toán | Một phần |
| 4. Hướng của xe | Hình học, cộng `LetterboxHeading2DNet` đọc ảnh để phân biệt đầu / đuôi | Một phần |
| 5. Mặt đất, tracking, lọc hộp, ghi vào CVAT | Thuật toán | Không |

Học cách fit hộp ngay trong frustum là hướng đã được công bố: Frustum PointNets (Qi và cộng sự, CVPR 2018). Nhóm không
thay đề tài bằng một detector 3D chạy trên toàn bộ point cloud.

### 1.3 Thuật toán đã tới trần với những cách nhóm đã thử

| Cải tiến hình học, sau mốc Native v2 | Kết quả |
| --- | --- |
| Fit theo bao lồi ít che khuất (Paper B1) | Không bật: lật tăng 4,5% → 6,6% (mini_train) |
| Kiểm tra vùng trống bằng tia LiDAR (Paper B2) | Không bật: mAP 0,573 → 0,565 (mini_train) |
| Nội suy cong giữa các frame | Không đổi (mini_train) |
| Tối ưu hộp trên cả track (Paper A) | Có bật: mAP +0,009, nhưng R@IoU0.5 chỉ 0,516 → 0,517 (mini_val) |
| Đổi kích thước kẹp theo class | Một kích thước cố định tốt nhất cho xe con cũng chỉ đạt dung sai ở 19% hộp (mini_val) |

### 1.4 Đo riêng phần đóng góp của model tự train

Cùng pipeline, cùng bbox 2D, trên mini_val (Bảng 1). Khi tắt model, hộp do thuật toán fit và hướng xe đứng yên lấy từ
Orient Anything, một model có sẵn.

| Cấu hình | mAP | R@IoU0.5 | Sai số tâm | Yaw mean | Hộp lật 180° |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tắt cả hai model | 0,700 | 0,517 | 0,359 m | 34,4° | 278 (10,0%) |
| Chỉ bật model hướng | 0,700 | 0,517 | 0,359 m | 26,5° | 165 (5,9%) |
| Chỉ bật model fit hộp | 0,761 | 0,592 | 0,271 m | 25,3° | 229 (7,7%) |
| **Bật cả hai (bản 11/12)** | **0,761** | **0,592** | **0,271 m** | **20,1°** | **138 (4,7%)** |

Model giúp đúng chỗ thuật toán thiếu dữ liệu (Bảng 2, mini_val):

| Số điểm LiDAR trên vật | Số vật | Recall: thuật toán → model | R@IoU0.5: thuật toán → model |
| --- | ---: | :---: | :---: |
| 0 điểm | 275 | 0,462 → **0,564** | 0,284 → **0,345** |
| 1–5 điểm | 1127 | 0,671 → **0,821** | 0,248 → **0,405** |
| 6–20 điểm | 1065 | 0,893 → **0,917** | 0,538 → **0,630** |
| 21–100 điểm | 738 | 0,959 → 0,955 | 0,749 → **0,783** |
| Trên 100 điểm | 372 | 1,000 → 1,000 | 0,973 → 0,970 |

Vật nhiều điểm thì hai cách như nhau. Vật có 1–5 điểm chiếm gần một phần ba số vật, và ở đó model tăng số hộp khít
khoảng 1,6 lần. Hai bảng này đo trước khi đổi luật size ở mục 4.3; luật mới không đổi mAP và lệch R@IoU0.5 không quá 0,003.

### 1.5 Model thay được phần nào của thuật toán và của người

| Việc | Thuật toán chưa tốt vì | Người vẽ tay vất vả vì | Model làm được (mini_val) |
| --- | --- | --- | --- |
| Dựng hộp khi vật ít điểm | Chỉ fit được phần nhìn thấy, phải kẹp về kích thước trung bình | Phải đoán phần khuất, kéo tay 7 tham số | R@IoU0.5 với vật 1–5 điểm: 0,248 → 0,405 |
| Đặt tâm vật | Tâm bị kéo về phía mặt gần LiDAR | Phải xoay nhiều góc nhìn để căn | Sai số tâm 0,359 → 0,271 m |
| Đầu / đuôi xe đứng yên | Hình hộp đối xứng, xe đỗ không có quỹ đạo | Phải mở từng ảnh camera để xem | Xe con bị lật 9,4% → 4,7% |
| Hướng người đi bộ | Đám điểm gần tròn, dễ lệch 90° | Khó thấy trong point cloud | Lệch quanh 90°: 6,4% → 1,7% |
| Vật nhỏ: xe đạp, xe máy, cọc tiêu | Quá ít điểm để thấy hình hộp | Khó tìm trong point cloud | IoU 3D: xe đạp 0,336 → 0,479; xe máy 0,339 → 0,427; cọc tiêu 0,181 → 0,443 |
| Giữ ID qua các frame | Hộp nhảy giữa các frame nên nối nhầm | Phải nối lại track bằng tay | ID switch 154 → 114 |

Model không thay người duyệt. Người vẫn duyệt và sửa, vì mới 8,8% hộp đạt mức "Duyệt luôn" (mục 4.3). Bản chỉ dùng thuật
toán là 3,6%. Nhóm chưa đo số giây tiết kiệm được.

### 1.6 Cái giá phải trả, và cách nhóm kiểm soát

- **Chỗ model chưa tốt hơn:** đáy hộp ≤ 10 cm giảm 56,5% → 53,9%; precision giảm 83,6% → 80,9% và track sai tăng
  170 → 278. Bộ lọc mới đưa track sai về 46 (mục 4.2). Nhóm đã thử giao cả xe tải cho model nhưng mAP giảm, nên giữ
  thuật toán.
- **Cần dữ liệu train:** không chấm thẳng được trên tập val đầy đủ của nuScenes nếu chưa train lại (mục 2).
- **Bằng chứng còn nhỏ:** mini_val chỉ có 2 scene ban ngày. *Cập nhật 13/12:* đã xác nhận trên 50 scene val chính thức (mục 9).
  Mức tăng còn đó nhưng số tuyệt đối thấp hơn: mAP 0,605 thay vì 0,754.
- **Vẫn chạy nhẹ:** model fit hộp 5,2 MB, khoảng 25 ms cho 30 hộp; model hướng 107 MB, khoảng 14 ms mỗi ảnh xe. Cả hai
  chạy trên CPU. Đợt train tốn khoảng 46 CU Colab.
- **Không phụ thuộc hoàn toàn:** tắt hai model này thì pipeline tự quay về thuật toán, ở mức mAP 0,700 trên mini_val (bản chỉ
  thuật toán đạt 0,520 trên 50 scene).

**Đề xuất:** giữ bản thuật toán làm baseline và bản có model làm bản chính, luôn báo cáo hai số cạnh nhau. Nếu mentor
đồng ý, bước tiếp theo là train lại trên phần dữ liệu không chứa các scene val, rồi chấm trên tập lớn để có số độc lập.
*Cả hai bước đã làm: mục 8 và mục 9.*

## 2. Đính chính về mini_train

**mini_train không phải tập độc lập đối với Gói C.** Hai model của Gói C (`FrustumPointNetLite` và
`LetterboxHeading2DNet`) được train trên nuScenes trainval, chỉ loại scene-0103 và scene-0916. Cả 8 scene mini_train
nằm trong dữ liệu train đó, và ngưỡng cũng được chọn trên mini_train. Vì vậy:

- mini_val là tập duy nhất model chưa thấy, nhưng chỉ có 2 scene ban ngày (81 frame).
- Các scene khác **cùng chuyến xe** với 2 scene đó vẫn nằm trong dữ liệu train. Một chiếc xe đỗ có thể xuất hiện ở hai
  scene liền nhau, nên mini_val cũng chưa độc lập tuyệt đối. Nhóm chưa đo được ảnh hưởng này.
- Kích thước chuẩn của từng class cũng lấy từ mini_train. Rõ nhất là trailer: gần như mọi hộp đến từ một chiếc, và kích
  thước chuẩn chính là của chiếc đó, nên số trailer ở mục 4.6 không có ý nghĩa đánh giá.
- Số mini_train (323 frame, đủ 10 class, có đêm và mưa) là số lạc quan. Không dùng làm số đại diện được.
- Pipeline hiện đã có phần train, nên chưa thể chấm thẳng trên tập val đầy đủ của nuScenes. Cần train lại Gói C mà
  không dùng các scene val. *Đã làm: train lại ở mục 8, chấm 50 scene val ở mục 9.*

Số gần nhất với "mini_train chưa bị lẫn" là cấu hình ngay trước Gói C: mAP 0,578 (ngưỡng vẫn chọn trên chính tập này).

## 3. Làm rõ benchmark

| Câu hỏi | Trả lời |
| --- | --- |
| Pipeline có train không? | Có, ba phần: detector 2D, model fit hộp và model hướng (mục 1). |
| Box 2D từ đâu? | YOLO26x-seg 1280, 10 class, train trên nuImages, đã loại các chuyến xe của nuScenes-mini. Các chuyến xe của nuImages cũng không trùng 50 scene ở mục 9. Không dùng box chiếu từ GT. |
| mAP tính trên mấy class? | Chỉ các class có GT. mini_val: 7 class ở Bảng 1, 5 class ở Bảng 2 (không có trailer, construction_vehicle, barrier). mini_train và 50 scene: đủ 10 và 8 class. |
| Dấu `*` ở Bảng 2? | GT nuScenes quy đổi tự động sang 8 class guideline. Không phải dữ liệu VF thật. |
| mAOE 17,3° khác yaw mean 20,1°? | mAOE là trung bình của từng class. Yaw mean là trung bình trên mọi hộp khớp. |
| "Size trong dung sai"? | Cả ba chiều cùng lệch không quá 5% (xe) hoặc 10% (class khác). |
| ID switch không có mẫu số? | Đã thêm MOTA, IDF1 và số track GT. |

## 4. Kết quả

### 4.1 Từ baseline tới bản 11/12 (Bảng 1, nuScenes)

| Cấu hình | mini_val mAP | mini_val R@IoU0.5 | mini_val yaw mean | mini_train mAP |
| --- | ---: | ---: | ---: | ---: |
| Baseline C3 (2D cũ) | 0,547 | 0,401 | 31,5° | 0,392 |
| Pilot: YOLO26x-seg | 0,621 | 0,406 | 33,2° | 0,490 |
| + hướng từ camera, sàn kích thước | 0,621 | 0,425 | 31,9° | 0,490 |
| + cấu hình nuScenes Native v2 | 0,692 | 0,516 | 34,4° | 0,573 |
| + Paper A (xe lớn đang chạy), **mốc thuật toán cuối** | 0,700 | 0,517 | 34,4° | 0,578 |
| + Gói C: hai model 3D / hướng tự train (bản 11/12) | 0,761 | 0,592 | 20,1° | 0,634 (có lẫn dữ liệu train) |
| **Gói C train sạch + luật ở mục 8.3 (dùng từ 13/12)** | **0,754** | **0,596** | **15,7°** | **0,630** (chưa thấy) |

Trên 50 scene val (mục 9): tắt kẹp kích thước 0,413, thuật toán 0,520, bản đang dùng **0,605**.

### 4.2 Bộ nhãn đưa lên CVAT

Ngưỡng cũ được chọn để tối đa mAP, nên giữ cả những track rất ít khả năng đúng: trên mini_val, 278/542 track dự đoán
không khớp vật nào. Giờ track điểm thấp không được ghi vào CVAT nữa. Bảng mAP vẫn tính trên đầy đủ hộp.

| Bảng 2 | mini_val trước | mini_val sau | mini_train trước | mini_train sau |
| --- | ---: | ---: | ---: | ---: |
| Precision | 80,9% | **89,5%** | 73,5% | **82,8%** |
| Recall | 87,6% | 86,0% | 80,2% | 78,5% |
| Track sai hoàn toàn | 278 | **46** | 611 | **147** |
| ID switch | 114 | **80** | 260 | **164** |
| MOTA | 0,638 | **0,736** | 0,480 | **0,602** |
| IDF1 | 0,794 | **0,839** | 0,720 | **0,768** |

Cọc tiêu (Bảng 1, mini_val): precision 0,400 → **0,694**, recall 0,757 → 0,676. Xe đạp không đổi (0,549): trên
mini_train, xe đạp điểm thấp phần lớn là đúng, nên không có ngưỡng nào hợp lý.

### 4.3 Hộp dùng được ngay (Bảng 2, trên hộp khớp)

| Mức | Điều kiện | mini_val | mini_train |
| --- | --- | ---: | ---: |
| Duyệt luôn | IoU ≥ 0,5; yaw ≤ 5°; size ≤ 5% / 10%; đáy ≤ 10 cm | 5,9% → **8,8%** | 5,8% → 8,3% |
| Chỉnh nhẹ | IoU ≥ 0,5; yaw ≤ 10°; size ≤ 10% / 20%; đáy ≤ 20 cm | 26,3% → **27,7%** | 31,9% → 36,5% |
| Riêng size | Cả ba chiều ≤ 5% / 10% | 14,1% → **20,0%** | 17,1% → 20,8% |

Mức tăng đến từ hai luật size mới. Với xe con, bỏ mức kẹp tối thiểu cho bề rộng và chiều cao, vì mức kẹp cũ làm hỏng
kích thước đúng mà model đã dự đoán: size xe con đạt 11,1% → 21,1% (mini_val). Với barrier, dùng thẳng kích thước chuẩn
(mini_train; mini_val không có barrier). mAP, recall, yaw và ID switch không đổi. Có hai chỗ giảm: R@IoU0.5 trên mini_val
0,604 → 0,603, và "Chỉnh nhẹ" của cảnh đêm trên mini_train 28,9% → 25,3%.

Ngưỡng yaw và IoU do nhóm tự đặt, guideline không quy định. Size là nút thắt: nếu size đúng hết, mức "Duyệt luôn" lên
khoảng 29% (mini_val) và 35% (mini_train); sửa riêng từng mục khác chỉ lên 6–9%. Dung sai 5% rất chặt: trên mini_val,
14,8% hộp đạt mức 5% cho mọi chiều, 39,3% đạt mức 10% và 64,5% đạt mức 15%.

### 4.4 Phân bố sai số hướng (mini_val, Bảng 2)

| Class | < 5° | 5–15° | 15–75° | ~90° | 105–165° | ~180° |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tất cả | 58,5% | 19,2% | 11,7% | 2,8% | 3,3% | 4,4% |
| Xe con | 71,9% | 13,1% | 5,1% | 3,9% | 1,9% | 4,1% |
| Người đi bộ | 31,9% | 28,0% | 28,0% | 1,7% | 7,0% | 3,5% |
| Hai bánh | 46,3% | 36,6% | 2,3% | 0,5% | 0,9% | 13,4% |

### 4.5 Theo khoảng cách và điều kiện (Bảng 2)

| Nhóm | GT | Recall | Precision | R@IoU0.5 | Đáy ≤ 10 cm | Chỉnh nhẹ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mini_val 0–20 m | 1476 | 0,928 | 0,908 | 0,682 | 67,5% | 35,0% |
| mini_val 20–40 m | 1856 | 0,855 | 0,787 | 0,558 | 46,0% | 23,0% |
| mini_val > 40 m | 245 | 0,727 | 0,510 | 0,473 | 19,7% | 14,0% |
| mini_train ngày | 5334 | 0,803 | 0,700 | 0,582 | 55,8% | 41,8% |
| mini_train đêm | 1258 | 0,866 | 0,825 | 0,657 | 62,7% | 25,3% |
| mini_train đêm + mưa | 1453 | 0,742 | 0,804 | 0,489 | 57,0% | 26,9% |

Riêng ban đêm không kém ban ngày; đêm có mưa giảm recall và độ khít. Bảng theo số điểm LiDAR ở báo cáo đầy đủ.

### 4.6 mini_train theo class (Bảng 1, có lẫn dữ liệu train)

| Class | GT | Recall | Precision | AP | IoU 3D | R@IoU0.5 | Yaw | Lật |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| car | 3204 | 0,844 | 0,705 | 0,742 | 0,681 | 0,745 | 8,0° | 1,4% |
| truck | 358 | 0,634 | 0,538 | 0,486 | 0,673 | 0,561 | 5,0° | 1,3% |
| bus | 193 | 0,694 | 0,702 | 0,533 | 0,642 | 0,674 | 4,5° | 1,5% |
| trailer | 51 | 0,804 | 0,976 | 0,778 | 0,757 | 0,804 | 1,2° | 0% |
| construction_vehicle | 131 | 0,565 | 0,632 | 0,457 | 0,575 | 0,405 | 8,0° | 0% |
| pedestrian | 2505 | 0,794 | 0,816 | 0,718 | 0,512 | 0,485 | 19,6° | 2,3% |
| motorcycle | 128 | 0,516 | 0,835 | 0,415 | 0,579 | 0,375 | 3,8° | 0% |
| bicycle | 126 | 0,809 | 0,823 | 0,591 | 0,412 | 0,397 | 9,9° | 0% |
| traffic_cone | 711 | 0,972 | 0,652 | 0,871 | 0,487 | 0,570 | — | — |
| barrier | 1143 | 0,828 | 0,672 | 0,750 | 0,486 | 0,500 | 2,7° | — |

## 5. Trả lời lộ trình mentor gợi ý

| # | Gợi ý | Trạng thái |
| --- | --- | --- |
| 1 | Size | Đã sửa bề rộng xe tải / xe buýt thường hẹp 12% so với kích thước chuẩn: size đạt 13,2% → 14,1%. Bỏ mức kẹp cũ của xe con: → **20,0%** (mục 4.3). Đã thử 8 cách gộp size theo track, không cách nào hơn rõ trên cả hai tập. Bước tiếp theo là train lại, cho model đọc size từ cả ảnh camera. |
| 2 | Snap đáy theo mặt đất cục bộ | Pipeline đã làm từ trước. Theo ước lượng nhanh, đáy của chính GT cũng chỉ 50–58% nằm trong 10 cm so với mặt đường quanh vật, nên mốc này khó vượt xa hiện tại. |
| 3 | Chống lật bằng quỹ đạo | 127/138 hộp lật trên mini_val là vật đứng yên, không có quỹ đạo. Cần tín hiệu từ ảnh. |
| 4 | Hướng từ pose cho xe máy, người | 27/29 hộp hai bánh bị lật thuộc một chiếc xe đang đỗ. Người đi bộ lệch chủ yếu 15–75°, là phần cần cải thiện. |
| 5 | Lọc hộp thừa | Đã làm (mục 4.2). |
| 6 | Tracking | ID switch 114 → 80 nhờ bỏ track sai. Nới điều kiện nối track và đổi cách ghép người đi bộ không giúp thêm đáng kể, nên giữ nguyên. |

## 6. Còn thiếu

- **Thời gian mỗi cuboid so với vẽ tay:** đã chuẩn bị 9 task và công cụ đo (mục 7.1), chưa có người làm. Nhãn "có model" đã
  được tạo lại bằng trọng số sạch (13/12).
- **Đánh giá trên tập lớn và sạch:** đã xong (mục 9).
- **Baseline tắt kẹp kích thước:** đã chạy trên 50 scene (mục 9.1), dưới dạng đối chứng thô. **Detector 3D pretrained:** chưa chạy.
- **Nhãn cạnh con trỏ chuột trong CVAT:** cần xác nhận lại nội dung muốn hiện.

## 7. Trả lời góp ý lần 2

Nhóm định theo thứ tự mentor gợi ý: đo thời gian trước, dừng thêm model, hoàn thiện công cụ, train lại sạch một lần ở cuối.
Thực tế nhóm đã train lại sạch trước khi có số đo thời gian, vì việc đo cần 3 người và chưa xếp được lịch.
Lúc viết mục này, số đại diện là mini_val (2 scene ban ngày); từ 13/12 là 50 scene ở mục 9. Bản thuật toán là baseline, bản có model là
bản chính.

| Góp ý | Trạng thái |
| --- | --- |
| Đo thời gian: vẽ tay, thuật toán, có model | Đã sẵn sàng để đo, **chưa có số** (7.1) |
| Công cụ review và 4 luật QC | Đã có từ đầu tháng 12 nhưng báo cáo trước không nhắc tới. Vừa thêm một luật (7.2) |
| Nút "lật cả track" | Đã làm (7.2) |
| Lấy size theo cả track | Đã có sẵn: mỗi track một size, chỉ 0,7% track lệch quá 5%. Cái sai là giá trị của size đó (7.3) |
| Thống kê theo vật | Đã thêm vào báo cáo tự động (7.3) |
| Dung sai size, hướng người đi bộ | Đã đối chiếu guideline, còn 2 câu cần xác nhận (7.4) |
| Train lại sạch, chấm tập lớn | Đã xong (mục 8, mục 9) |

### 7.1 Đo thời gian

- **Chín task trong một project riêng trên CVAT:** 3 đoạn × 3 cách (vẽ tay, duyệt nhãn thuật toán, duyệt nhãn có model). Mỗi
  người làm 3 task, mỗi task một đoạn khác và một cách khác, nên không ai gặp lại đoạn cũ. Đủ 3 người thì mọi đoạn được làm
  bằng mọi cách.
- **Dữ liệu:** scene-0103, mỗi đoạn 5 frame, vật trong 30 m, 105–136 hộp GT. Nhóm thử 20 m trước, nhưng ở đó nhãn thuật
  toán và nhãn model gần như ngang nhau, vì model giúp chủ yếu ở vật ít điểm.
- **Tên task không ghi nhãn do bản nào tạo**, để người duyệt không bị ảnh hưởng.
- **Đồng hồ đã sửa:** log cũ chỉ tính lúc hộp đã tồn tại, nên bỏ sót thời gian vẽ. Giờ log cả thời gian vẽ và thời gian
  làm việc trong job, bỏ khoảng dừng trên 20 giây.
- **Báo cáo:** giây / hộp và giây / hộp đúng (IoU ≥ 0,5), kèm recall, precision và size sau khi sửa, vì làm nhanh mà sai thì
  không phải là tiết kiệm.

Chất lượng nhãn trước khi người sửa, trên đúng 3 đoạn này (hộp đúng / GT): thuật toán 234 / 350, có model 256 / 350. Chênh
lệch vừa phải, nên có thể kết quả đo sẽ là model chỉ tiết kiệm thêm ít so với thuật toán.

*Cập nhật 13/12:* nhãn "có model" của 3 task (#103, #105, #107) đã được tạo lại bằng trọng số sạch, trước khi có ai mở task. Hộp
đúng / GT: thuật toán 234 / 350, model 11/12 256 / 350, **model sạch 262 / 350**. Model sạch fit size tốt hơn nhưng recall ở đoạn B và C
thấp hơn bản 11/12 (0,853 so với 0,908 và 0,882 so với 0,912). Nhãn thuật toán và task vẽ tay giữ nguyên.

### 7.2 Công cụ review và Auto QC

| Công cụ review | Trạng thái |
| --- | --- |
| Cuboid chiếu lên ảnh camera | Có |
| Camera thấy vật rõ nhất tự lên đầu | Có |
| Áp size / hướng / cả hộp của một frame cho cả track | Có |
| **Lật cả track 180°** | **Mới:** một nút, cả track quay đầu, Ctrl+Z một lần là hoàn tác |
| Snap hộp vào điểm, Fit ground, CheckID (nghi đổi ID) | Có |
| Hỏi đáp AI về guideline | Chưa làm |

Nút lật cần thiết vì tool cũ chỉ sửa các frame lật lẻ trong track. Ở nhãn đưa lên CVAT của mini_val, 149 hộp lật nằm ở 17
vật, trong đó 9 vật ngược ở quá nửa số frame: mỗi vật như vậy giờ chỉ cần một lần bấm.

| Luật QC | Bắt lỗi giả (GT mini_val) | Ghi chú |
| --- | ---: | --- |
| Kích thước bất thường | 100% | |
| Lơ lửng / chìm | 95–98% | |
| Trùng hộp | 93–97% | |
| Lật 180° giữa track | 97–99% | Không thấy track ngược từ đầu tới cuối |
| **Điểm nằm ngoài hộp (mới)** | 64% | Hộp nhỏ hơn 25–40%, vật có từ 20 điểm; báo nhầm 0,4% số hộp |
| Sót vật | — | Chưa làm |

Bốn luật đầu là số đo ngày 08/12. Luật mới chọn ngưỡng trên mini_train (61%, báo nhầm 0,4%). Luật này bắt kém hộp lệch
ngang (21%), vì LiDAR chỉ thấy mặt gần, và không xét được vật dưới 20 điểm (khoảng ba phần tư số hộp).

### 7.3 Thống kê theo vật (mini_val, Bảng 2, đầy đủ hộp)

Một vật được tính theo đa số hộp khớp của nó.

| | Thuật toán | Có model |
| --- | ---: | ---: |
| Vật GT | 210 | 210 |
| Tìm thấy | 193 | **201** |
| Vật bị lật (số hộp lật) | 16 (261) | **12** (166) |
| Size đạt dung sai | 16 | **37** |
| Size lệch không quá 2 lần dung sai | 79 | **105** |
| Chỉnh nhẹ | 30 | **48** |
| Duyệt luôn | 3 | **11** |

- **Đếm theo hộp làm phần lật trông tốt hơn thực tế:** hộp lật giảm 36% (Bảng 1: 10,0% → 4,7%), nhưng vật bị lật chỉ giảm 16 → 12.
- Phần lợi rõ nhất của model là size và độ khít, không phải lật.
- Chỉ có 210 vật, nên chênh lệch vài vật có thể là ngẫu nhiên.

### 7.4 Dung sai size và hướng người đi bộ

**Size.** Guideline ghi dung sai ở hai chỗ: lệch so với kích thước đúng không quá ±5% (xe) hoặc ±10% (người, hai bánh, vật
tĩnh); và trong cùng track không lệch quá ±5%. Vậy mức 5% là của guideline, nhóm không tự đặt. Nhưng với một xe con cỡ
4,6 × 2,0 × 1,6 m, 5% là 23 cm dài, 10 cm rộng và 8 cm cao, rất nhỏ khi LiDAR chỉ thấy một hai mặt xe. Nhóm đạt yêu cầu
thứ hai (99,3% track), chưa đạt yêu cầu thứ nhất (20% hộp trên mini_val; 15,7% trên 50 scene ở mục 9).

**Hướng người đi bộ.** Guideline ghi yaw theo hướng chuyển động, hoặc đầu xe nếu đứng yên. Người đứng yên không được nhắc tới.

| Người đi bộ (mini_val) | Vật | Yaw median: thuật toán → model | Lệch dưới 15° (model) |
| --- | ---: | :---: | ---: |
| Đang đi | 43 | 8,3° → **6,5°** | 75% |
| Đứng yên | 23 | 57,0° → **29,8°** | 25% |

Phần sai nằm ở người đứng yên, đúng chỗ guideline chưa có luật. Trên 50 scene với trọng số sạch (mục 9), yaw median của người
đang đi là 6,4° (thuật toán 7,3°, 333 vật) và của người đứng yên là 22,9° (thuật toán 37,0°, 168 vật).

**Cần mentor hoặc người viết guideline xác nhận:**

1. Vật ít điểm có được dùng mức size rộng hơn ±5% không, ví dụ chỉ cần nằm trong bảng kích thước 4.3?
2. Người đứng yên lấy hướng theo thân người, hay không chấm hướng?

## 8. Train lại Gói C trên dữ liệu sạch (tối 12/12)

**Cách làm:** bỏ khỏi dữ liệu train toàn bộ 150 scene val chính thức, 10 scene mini, và mọi scene cùng chuyến xe với chúng. Còn 535
scene để train và 92 scene để chọn thời điểm dừng. Vì vậy mini_train giờ là dữ liệu **model chưa thấy**, và có đủ 10 class, đêm, mưa.
Một số ngưỡng của pipeline vẫn được chọn trên mini_train, nên số ở đó chưa độc lập hoàn toàn.

### 8.1 Model có lợi thật không (Bảng 1)

Cột "Thuật toán" và "Model sạch" dùng cùng luật mới ở mục 8.3.

| | Thuật toán | Model 11/12 | Model sạch |
| --- | ---: | ---: | ---: |
| **mini_train** (8 scene, 323 frame) | | *đã thấy khi train* | *chưa thấy* |
| mAP | 0,578 | 0,634 | **0,630** |
| R@IoU0.5 | 0,495 | 0,597 | **0,583** |
| Yaw mean | 17,7° | 10,6° | **14,6°** |
| Hộp lật | 211 (4,3%) | 89 (1,7%) | **192 (3,6%)** |
| **mini_val** (2 scene, 81 frame) | | *chưa thấy, có scene cùng chuyến xe* | *chưa thấy* |
| mAP | 0,700 | 0,761 | **0,754** |
| Recall | 0,829 | 0,880 | **0,858** |
| R@IoU0.5 | 0,517 | 0,592 | **0,596** |
| Yaw mean | 31,3° | 20,1° | **15,7°** |
| Hộp lật | 233 (8,4%) | 138 (4,7%) | **48 (1,7%)** |

- **Độ khít là lợi ích chắc chắn.** Trên cả 10 scene model chưa thấy, mAP tăng khoảng 0,05 và R@IoU0.5 tăng 0,08–0,09 so với thuật toán.
- **Nhãn dùng được cũng tăng** (Bảng 2, đếm theo vật): size đạt dung sai 48 → 82 / 522 vật trên mini_train và 16 → 43 / 210 trên
  mini_val; mức "Chỉnh nhẹ" 124 → 174 và 30 → 50.

### 8.2 Đính chính

- **"Model giảm một nửa số hộp lật" không đúng ở mọi nơi.** Trên mini_val thì đúng. Trên mini_train, với model chưa thấy dữ liệu, số hộp
  xe con bị lật ngang thuật toán (76 so với 75), phần giảm là nhờ người đi bộ (108 → 35). Số 1,7% đã báo cho mini_train là do model
  cũ đã thấy chính các scene đó.
- **Xe công trình bị lật nhiều hơn:** 23 → 73 hộp, tập trung ở 2 xe. Model đọc ngược một xe ở mọi ảnh. Dữ liệu train có ít loại xe này.
- Trên mini_val, model sạch kém bản cũ một chút về mAP (−0,007) và recall (−0,022), chủ yếu ở vật 1–5 điểm. Hai lý do có thể là bản cũ đã
  thấy các scene cùng chuyến xe, hoặc bản mới có ít dữ liệu train hơn. Nhóm chưa tách được hai lý do này.

### 8.3 Hai thay đổi đi kèm

1. **Luật "đứng yên".** Bước đoán đầu / đuôi chỉ chạy cho vật đứng yên, và luật cũ đòi mọi frame lệch không quá 0,6 m. Một frame đặt hộp
   lệch là đủ để bỏ qua cả chiếc xe đỗ. Luật mới dùng độ lệch trung vị. Riêng luật này, với model 11/12, đưa hộp lật trên mini_val từ
   138 xuống 96 và không đổi mAP.
2. **Hướng người đi bộ đứng yên đọc từ ảnh**, vì model sạch được train thêm class này. Yaw median của người đứng yên, so với thuật toán:
   30,6° → 23,6° (mini_train) và 57,0° → 25,9° (mini_val).

Cả hai được chọn trên mini_train rồi xác nhận trên mini_val. Nhóm cũng thử lấy kích thước từ ảnh, nhưng không tốt hơn nên không dùng.

### 8.4 Trạng thái

Trọng số sạch để ở `weights/clean_1212/`. **Từ 13/12 cấu hình pipeline dùng trọng số này** cùng hai thay đổi ở mục 8.3.
Nhóm chấp nhận mAP và recall trên mini_val giảm nhẹ để có số đo không dính dữ liệu trùng. Trọng số 11/12 vẫn giữ trong `weights/`. Chi phí: lần train thành
công khoảng 27 CU, hai lần hỏng trước đó khoảng 27 CU.

## 9. Chấm trên 50 scene val chính thức (13/12)

**Tập đo:** 50 scene chọn ngẫu nhiên trong 150 scene val chính thức của nuScenes; danh sách cố định từ trước khi train
(`weights/clean_1212/eval_subset.txt`). Tổng 2.014 frame, 12.084 ảnh, 40.162 hộp GT, đủ 10 class, có mưa và một ít cảnh đêm.
Không scene nào, và không chuyến xe nào, nằm trong dữ liệu train Gói C sạch hay trong nuImages (dữ liệu train detector 2D).

**Nguyên tắc:** chỉ chấm, không chỉnh ngưỡng hay luật nào theo tập này, kể cả khi số thấp hơn mini_val. Trọng số 11/12 không được
chấm ở đây vì đã thấy phần lớn các scene này khi train. Detector 2D: YOLO26x-seg 1280 px, chạy trên Colab T4 (khoảng 2,3 CU).
Báo cáo đầy đủ: `docs/results/n1_01b_bigval50_{live1212,algo,noclamp}_yolo26x_1280.md`.

### 9.1 Ba cấu hình

| | Tắt kẹp kích thước | Chỉ thuật toán | **Đang dùng (model sạch)** |
| --- | ---: | ---: | ---: |
| **Bảng 1 (nuScenes, 10 class)** | | | |
| mAP | 0,413 | 0,520 | **0,605** |
| NDS_proxy | 0,364 | 0,508 | **0,618** |
| Recall / Precision @ 2 m | 0,684 / 0,585 | 0,760 / 0,678 | **0,822 / 0,694** |
| IoU 3D trung bình | 0,222 | 0,513 | **0,565** |
| R@IoU0.5 | 0,069 | 0,437 | **0,549** |
| Sai số tâm (mATE) | 0,595 m | 0,470 m | **0,375 m** |
| Yaw mean | 34,6° | 21,2° | **12,1°** |
| Hộp lật 180° | 7,3% | 6,8% | **2,0%** |
| **Bảng 2 (mô phỏng guideline\*)** | | | |
| mAP | 0,321 | 0,451 | **0,527** |
| Hộp đạt dung sai size | 0,0% | 9,0% | **15,7%** |
| Đáy ≤ 10 cm | 53,3% | 52,1% | 51,9% |
| Vật tìm thấy / 2.856 vật GT | 2.127 | 2.284 | **2.467** |
| Vật bị lật | 152 | 159 | **65** |
| Vật "Duyệt luôn" / vật tìm thấy | 0 (0,0%) | 58 (2,5%) | **104 (4,2%)** |
| Vật "Chỉnh nhẹ" / vật tìm thấy | 6 (0,3%) | 400 (17,5%) | **598 (24,2%)** |

\* GT nuScenes quy đổi tự động sang 8 class guideline, không phải dữ liệu VF thật.

**Bộ nhãn đưa lên CVAT** (sau ngưỡng lọc track, Bảng 2), thuật toán → đang dùng: precision 79,0% → **82,3%**, recall 70,0% → **78,6%**,
track sai hoàn toàn 911 → **802**, ID switch 1.002 → **592**, MOTA 0,487 → **0,601**, IDF1 0,704 → **0,767**.

**Độ chắc của chênh lệch:** lấy lại mẫu theo scene 5.000 lần (bootstrap), khoảng 95% của mức chênh "đang dùng − thuật toán":

| Chỉ số | Chênh lệch | Khoảng 95% |
| --- | ---: | :---: |
| Recall @ 2 m | +6,1 điểm | +4,8 đến +7,6 |
| Precision @ 2 m | +1,5 điểm | −0,8 đến +3,7 (chưa chắc có khác) |
| Vật "Duyệt luôn" / vật tìm thấy | +1,7 điểm | +0,7 đến +2,7 |
| Vật "Chỉnh nhẹ" / vật tìm thấy | +6,7 điểm | +4,8 đến +8,7 |
| Vật đạt size / vật tìm thấy | +5,5 điểm | +3,7 đến +7,2 |
| Vật bị lật / vật tìm thấy | −5,2 điểm | −7,1 đến −3,1 |

mAP tính riêng từng scene: bản đang dùng cao hơn thuật toán ở 45/50 scene; 5 scene còn lại thấp hơn tối đa 0,031.

**Cách đọc ba cột:**
- "Chỉ thuật toán" tắt cả hai model và dùng bộ luật size của chính nó. Bản đang dùng khác nó cả ở model lẫn vài luật size
  (barrier, sàn kích thước), nên chênh lệch là của cả cấu hình, không riêng model.
- "Tắt kẹp kích thước" là đối chứng thô: hộp lấy đúng phần điểm LiDAR nhìn thấy, trừ vật 1–6 điểm vẫn dùng kích thước chuẩn.
  Nó bỏ cả phần bù kích thước bị khuất, không chỉ bước kẹp. Vì vậy 0,413 → 0,520 là tác dụng của toàn bộ kiến thức về
  kích thước vật. Bản vá nằm cạnh báo cáo: `n1_01b_bigval50_noclamp.patch`.

### 9.2 So với mini

| Bảng 1 | mini_val (2 scene) | mini_train (8 scene) | **50 scene** |
| --- | ---: | ---: | ---: |
| mAP thuật toán | 0,700 | 0,578 | **0,520** |
| mAP đang dùng | 0,754 | 0,630 | **0,605** |
| R@IoU0.5 đang dùng | 0,596 | 0,583 | **0,549** |
| Yaw mean đang dùng | 15,7° | 14,6° | **12,1°** |

mini_val lạc quan khoảng 0,15 mAP: chỉ 2 scene ban ngày, 7 class. Mức tăng so với thuật toán trên 50 scene (+0,085) lớn hơn trên
mini_val (+0,053) và mini_train (+0,052).

### 9.3 Model giúp ở đâu (Bảng 2, theo số điểm LiDAR trong hộp GT)

| Số điểm | Hộp GT | Recall: thuật toán → đang dùng | R@IoU0.5: thuật toán → đang dùng |
| --- | ---: | :---: | :---: |
| 0 | 2.995 | 0,374 → **0,567** | 0,179 → **0,285** |
| 1–5 | 11.336 | 0,541 → **0,731** | 0,218 → **0,364** |
| 6–20 | 9.857 | 0,808 → **0,851** | 0,456 → **0,560** |
| 21–100 | 8.583 | 0,885 → **0,898** | 0,611 → **0,679** |
| Trên 100 | 5.739 | 0,932 → 0,929 | 0,799 → **0,824** |

Giống kết luận ở mục 1.4: lợi nhiều nhất ở vật ít điểm, và vật 0–5 điểm chiếm 37% số hộp GT. Theo khoảng cách, recall ở trên 40 m
tăng 0,487 → **0,714**.

### 9.4 Theo class (Bảng 1)

| Class | GT | AP: thuật toán → đang dùng | R@IoU0.5: thuật toán → đang dùng | Lật: thuật toán → đang dùng |
| --- | ---: | :---: | :---: | :---: |
| car | 19.657 | 0,616 → **0,731** | 0,569 → **0,677** | 5,6% → **1,4%** |
| truck | 3.346 | 0,418 → 0,420 | 0,437 → 0,451 | 5,5% → **0,4%** |
| bus | 732 | 0,459 → 0,454 | 0,671 → 0,649 | 0,9% → 0,8% |
| trailer | 641 | 0,273 → *0,244* | 0,342 → *0,315* | 28,0% → **8,7%** |
| construction_vehicle | 458 | 0,257 → **0,424** | 0,109 → **0,229** | 45,9% → 36,5% |
| pedestrian | 6.866 | 0,700 → **0,759** | 0,356 → **0,455** | 4,8% → **1,5%** |
| motorcycle | 514 | 0,718 → **0,819** | 0,341 → **0,520** | 16,2% → **0,7%** |
| bicycle | 610 | 0,642 → **0,768** | 0,100 → **0,370** | 34,6% → **12,5%** |
| traffic_cone | 2.813 | 0,604 → **0,757** | 0,129 → **0,306** | — |
| barrier | 4.525 | 0,517 → **0,673** | 0,244 → **0,434** | — |

Xe tải, xe buýt, trailer vẫn do thuật toán fit hộp (mục 1.2), nên không tăng; AP trailer còn giảm 0,029.

### 9.5 Chỗ còn yếu

- **Phần lớn nhãn vẫn phải sửa tay.** Chỉ 4,2% vật đạt "Duyệt luôn", 24,2% đạt "Chỉnh nhẹ". Bản này hợp làm nhãn nháp, chưa thể tự duyệt.
- **Size vẫn là nút thắt:** 15,7% hộp đạt dung sai; với mức 10% cho mọi chiều thì 41,9%, mức 15% thì 61,3%.
- **Xe công trình vẫn ngược 36,5% hộp** (10 / 25 vật tìm thấy). **Trailer chỉ tìm được 18 / 44 vật.**
- **Mưa ban ngày kém hơn ngày khô:** hộp "Duyệt luôn" 3,5% so với 7,0%, "Chỉnh nhẹ" 21,8% so với 32,2%. Cảnh đêm chỉ có 628 hộp GT,
  chưa đủ để kết luận.
- **Trước ngưỡng lọc track, bản đang dùng có nhiều track sai hơn thuật toán** (3.517 so với 2.603); sau ngưỡng thì ít hơn (802 so với 911).
- **Người đứng yên:** yaw median 22,9° (thuật toán 37,0°), vẫn cần mentor xác nhận cách chấm (mục 7.4).
- **Chưa đo thời gian gán nhãn.** Các số trên chỉ cho biết chất lượng nhãn trước khi người sửa. (Đã đo thử sau đó, mục 10.)

## 10. Đo thời gian thử (13/12)

Nhóm chọn cách đo đơn giản hơn thiết kế 9 task ở mục 7.1: **một người gán tay, một người dùng hệ thống**, cùng 10 frame
(scene-0103, frame 000–009, 315 hộp GT: 70 xe con, 245 người đi bộ). Model và ngưỡng chưa từng thấy scene này. Hệ thống =
Auto Label (detector 2D chạy trên Colab T4) rồi duyệt và sửa bằng tool review; thời gian lấy từ Review timing log. Gán tay
tự bấm giờ.

| | Gán tay | Nhãn máy (chưa sửa) | Hệ thống (sau khi sửa) |
| --- | ---: | ---: | ---: |
| Thời gian | 95 phút | máy 4,2 phút | 25,3 phút thao tác / 29,3 phút đồng hồ |
| Hộp / hộp IoU 3D ≥ 0,5 | 125 / 87 | 326 / 182 | 234 / 181 |
| Recall / precision | 0,394 / 0,992 | 0,873 / 0,844 | 0,727 / 0,979 |
| IoU 3D trung bình | 0,578 | 0,543 | 0,594 |
| Hộp đạt dung sai size | 8,9% | 24,7% | 28,8% |
| **Giây / hộp đúng (đồng hồ)** | **65,5** | — | **9,7** |

- Theo giây trên mỗi hộp đúng, dùng hệ thống nhanh hơn khoảng **85%**; 85% số hộp máy được duyệt không cần sửa.
- **Giới hạn:** mỗi cách một người (chưa tách khác biệt giữa người, chưa có khoảng tin cậy). Gán tay sau 95 phút mới có 39%
  số hộp GT, nên chỉ so giây trên hộp đúng, không so tổng thời gian. Người dùng hệ thống đã xóa 92 hộp, khoảng một nửa
  khớp GT, phần lớn là người đi bộ ít điểm (recall người đi bộ 0,86 → 0,68): nhóm cần mentor xác nhận guideline có yêu
  cầu gán những người này không.
- Bảng đầy đủ: `docs/results/timing_scene-0103_f000-009.md`.

