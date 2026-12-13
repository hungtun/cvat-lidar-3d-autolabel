# Báo cáo tổng thể hệ thống: Auto Label cuboid 3D LiDAR trên CVAT (phiên bản chốt)

| | |
| --- | --- |
| Đề tài | N1-01B: cuboid 3D từ bbox 2D chiếu sang LiDAR (frustum) |
| Phiên bản | Bản nộp ngày 13/12/2026, nhánh `submission/n1-01b-final` |
| Nền tảng | CVAT v2.85.0 (bản gốc, không sửa server) + giao diện vá thêm + sidecar `cvat_autolabel` + bridge GPU Colab |
| Dữ liệu chấm | nuScenes; 50 scene val chính thức, chỉ chấm một lần, không chỉnh tham số theo tập này |

## 0. Tóm tắt

- Hệ thống gắn vào CVAT một nút **Auto Label** cho task 3D: chạy detector 2D trên 6 camera, đưa mỗi bbox 2D thành một frustum
  trong đám điểm LiDAR, dựng cuboid 3D, nối thành track qua các frame, rồi ghi nhãn nháp vào CVAT để người gán nhãn duyệt và sửa.
- Đi kèm là bộ công cụ cho người duyệt: chỉnh hộp theo mặt đất và theo điểm LiDAR, sửa hướng cả track, kiểm tra ID, Auto QC
  theo tiêu chí của guideline, camera nhìn rõ hộp nhất, và log thời gian duyệt từng hộp.
- **Kết quả trên 50 scene val chính thức (Bảng 1, nuScenes 10 class):** mAP **0,605**, NDS_proxy **0,618**, recall / precision
  **0,822 / 0,694**, IoU 3D trung bình **0,565**, sai số yaw trung bình **12,1°**, hộp lật 180° **2,0%**.
- **Bảng 2 (8 class của guideline, mô phỏng trên dữ liệu nuScenes, không phải dữ liệu VinFast thật):** mAP **0,527**.
  4,2% vật tìm thấy đạt mức "duyệt luôn", 24,2% đạt mức "chỉnh nhẹ". Nhãn máy là **nhãn nháp**, cần người duyệt.
- **Thời gian gán nhãn (đo thử, mỗi cách một người, 10 frame):** 65,5 giây cho mỗi hộp đúng khi gán tay, 9,7 giây khi dùng hệ
  thống, nhanh hơn khoảng 85%.

| Bảng 1 (50 scene val) | Chỉ hình học, không có kiến thức kích thước | Chỉ thuật toán | **Bản chốt (thuật toán + 2 model tự train)** |
| --- | ---: | ---: | ---: |
| mAP | 0,413 | 0,520 | **0,605** |
| NDS_proxy | 0,364 | 0,508 | **0,618** |
| Recall / precision @ 2 m | 0,684 / 0,585 | 0,760 / 0,678 | **0,822 / 0,694** |
| IoU 3D trung bình / R@IoU0.5 | 0,222 / 0,069 | 0,513 / 0,437 | **0,565 / 0,549** |
| Sai số tâm (mATE) | 0,595 m | 0,470 m | **0,375 m** |
| Yaw trung bình / hộp lật 180° | 34,6° / 7,3% | 21,2° / 6,8% | **12,1° / 2,0%** |
| mAP Bảng 2 (mô phỏng guideline) | 0,321 | 0,451 | **0,527** |

## 1. Bài toán và phạm vi

- **Đầu vào:** task 3D của CVAT gồm đám điểm LiDAR (`.pcd`, LIDAR_TOP của nuScenes, 32 tia) và 6 ảnh camera mỗi frame, kèm
  hiệu chỉnh (calibration). Thiếu ảnh hoặc hiệu chỉnh ở frame nào thì lần chạy dừng và báo lỗi, không đoán.
- **Đầu ra:** track cuboid 3D (tâm, kích thước, yaw; pitch/roll theo mặt đường ở profile guideline) ghi vào CVAT, có thể hoàn tác.
- **Hai bộ nhãn** chọn trên dashboard, chạy trên cùng một task:
  - `nuscenes_native`: 10 class nuScenes (car, truck, bus, trailer, construction_vehicle, pedestrian, motorcycle, bicycle,
    traffic_cone, barrier). Dùng để chấm Bảng 1.
  - `vf_guideline`: 8 class của `3D_Cuboid_Annotation_Guideline_V1` (Car, Truck, Trailer, Bus, Construction_vehicle,
    Pedestrian, Two_wheels, Barrier), giới hạn tầm theo class (xe 50 m, người và hai bánh 40 m, barrier 30 m), luật che khuất
    tối đa 6 frame giữ nguyên ID. Dùng để chấm Bảng 2.
- **Chưa có dữ liệu VinFast có nhãn.** Bảng 2 là mô phỏng: GT nuScenes được quy đổi tự động sang luật của guideline.

## 2. Kiến trúc

```mermaid
flowchart LR
    subgraph Browser["Trình duyệt: CVAT UI"]
        C["Canvas 3D + bản vá<br/>nút Auto Label, công cụ VinFast,<br/>công cụ review, global map"]
        D["Dashboard /autolabel/"]
    end
    subgraph Sidecar["cvat_autolabel (Docker, FastAPI)"]
        J["Hàng đợi job"] --> P2["Detector 2D"] --> P3["Frustum 3D"] --> T["Tracking + hậu xử lý"] --> M["Ghi vào CVAT<br/>(có hoàn tác)"]
        Q["Auto QC, công cụ, log review"]
    end
    B["cvat_det2d_bridge<br/>Colab T4"]
    C --> D
    D <--> J
    C <--> Q
    P2 -.->|"Cloud GPU"| B
    M --> S["CVAT server"]
```

| Thành phần | Vai trò |
| --- | --- |
| CVAT v2.85.0 | Nền tảng gán nhãn gốc. Server không bị sửa; chỉ mount thêm một file cấu hình HTTPS/CSRF. |
| Giao diện vá (`cvat-ui-integration/`, 7 bản vá + mã nguồn `src/`) | Nút Auto Label, công cụ VinFast, công cụ review, global map, điều khiển hiển thị đám điểm, giao diện Mi - CVAT. Build thành image `cvat-ui`. |
| Sidecar `cvat_autolabel` | FastAPI sau Traefik ở `/autolabel/`. Chạy auto label, Auto QC, các công cụ tính toán, log review. Đọc dữ liệu task từ volume của CVAT ở chế độ chỉ đọc. |
| Bridge `cvat_det2d_bridge` | Chạy detector 2D của cả task trên GPU Colab (T4) khi người gán nhãn chọn **Cloud GPU**. Tự dừng phiên Colab sau 15 phút rảnh. |
| Ghi nhãn (`app/cvat/merger.py`) | Kiểm tra nhãn với label của task, bỏ hộp trùng, chỉ thay nhãn máy cũ (giữ nhãn người làm), sao lưu trước khi ghi, hoàn tác một lần bấm. |

## 3. Thuật toán

### 3.1 Phát hiện 2D

- Một model **YOLO26-seg 10 class** tự huấn luyện trên nuImages cho cả box và mask, kèm model **pose 17 điểm** để đoán hướng
  người và ghép người lái với xe hai bánh.
- Hai đường chạy, người gán nhãn chọn trên dashboard ("Where to run"):
  - **Cloud GPU / GPU của máy:** YOLO26x-seg 1280 px + YOLO26x-pose. **Đây là cấu hình đã chấm điểm.**
  - **CPU của server:** YOLO26m-seg (ONNX) 1280 px + YOLOv8s-pose. Chạy được mọi nơi nhưng chậm hơn và tìm ít hơn.

### 3.2 Dựng cuboid 3D trong từng frame

1. **Mặt đất:** RANSAC theo từng ô.
2. **Xe con, xe công trình, người, hai bánh, cọc tiêu, barrier:** model **FrustumPointNet Lite** (tự train) nhận các điểm
   LiDAR trong frustum của bbox 2D (bbox được nới theo tỷ lệ riêng từng class) và dự đoán hộp 3D cùng độ tin cậy IoU. Frustum
   quá ít điểm hoặc model không chắc thì quay về nhánh hình học.
3. **Xe tải, xe buýt, rơ-moóc:** đi theo LiDAR trước: gom cụm điểm 360° qua ranh giới các camera, tách đầu kéo và rơ-moóc, để
   xe dài không bị cắt khi nằm vắt qua hai camera.
4. **Nhánh hình học** (khi không dùng model): DBSCAN trong frustum cắt theo mask, mở rộng frustum thích ứng và Mask Dice có
   tính che khuất (theo SLF), fit chữ L / PCA cho xe, fit theo khung xương cho người, neo 1–6 điểm LiDAR cho vật thưa điểm.
5. **Độ tin cậy:** gộp điểm 2D, IoU dự đoán của model và điểm chất lượng LQS, rồi NMS trên mặt phẳng BEV.

### 3.3 Chuỗi frame

1. **Tracking** trong toạ độ thế giới, ưu tiên vật đứng yên, rồi tinh chỉnh theo frame neo.
2. **Dọn chuỗi:** bỏ track yếu, xử lý hộp chồng nhau, điền vật đứng yên vào frame bị sót, gộp người lái vào xe hai bánh, bỏ
   barrier dạng hàng rào (lọc bằng CLIP), nối mảnh track bị đứt.
3. **Hướng vật đứng yên:** bỏ phiếu theo cả track, dựa vào hình dạng đám điểm và model **Letterbox Heading 2D** (tự train) đọc
   đầu / đuôi xe và hướng người từ ảnh camera.
4. **Xe lớn đang chạy:** tinh chỉnh quỹ đạo cả track bằng L-BFGS-B.
5. **Kích thước:** sàn kích thước theo kích thước chuẩn từng class, khoá kích thước theo track.
6. **Theo guideline:** áp mặt đường (pitch/roll), luật che khuất ≤ 6 frame giữ ID, rồi bỏ các track điểm thấp trước khi ghi
   vào CVAT (precision bộ nhãn ghi vào tăng từ 70,7% lên 82,3% trên 50 scene, recall giảm từ 81,6% xuống 78,6%).

Mọi tham số nằm trong một file cấu hình (`app/modules/lidar_3d/nuscenes_tuned_config.json`). Ngưỡng chỉ được chọn trên
mini_train và tập dev30, không chọn trên 50 scene dùng để chấm. Chi tiết từng bước và tác dụng đo được: `docs/TRACKING.md`.

## 4. Model dùng trong bản chốt

| Model | Việc | Nguồn / dữ liệu train | Số đo khi train | Cỡ, tốc độ |
| --- | --- | --- | --- | --- |
| `nuimages_10cls_yolo26x_seg.pt` | 2D box + mask, đường GPU | Tự train trên nuImages (60.991 ảnh, gấp đôi ảnh đêm), loại các chuyến xe của nuScenes-mini | Box mAP50 0,790, mask mAP50 0,761 (14.953 ảnh val nuImages) | 135 MB; ~0,01 s/ảnh trên A100 |
| `nuimages_10cls_yolo26m_seg.onnx` | 2D box + mask, đường CPU | Như trên, model cỡ vừa | Box mAP50 0,766, mask mAP50 0,729 (3.000 ảnh val) | 90 MB; 3,7 s/ảnh trên CPU Docker |
| `yolo26x-pose.pt`, `yolov8s-pose.pt` | Khung xương 17 điểm (GPU / CPU) | Ultralytics, huấn luyện sẵn trên COCO | — | 120 MB / 22 MB |
| `clean_1212/frustum_pointnet_lite.onnx` | Hộp 3D trong frustum, 7 class | Tự train trên nuScenes trainval (535 scene train, 92 scene dừng sớm, chia theo chuyến xe) | Trên 92 scene dừng sớm: IoU 3D 0,625 (trung vị 0,672), R@IoU0.5 0,800 | 5,2 MB; ~14 ms cho 30 hộp trên CPU |
| `clean_1212/heading_2d_letterbox.onnx` | Đầu / đuôi xe và hướng người từ ảnh (ConvNeXt-Tiny, crop 160×160 giữ tỷ lệ) | Tự train, cùng cách chia | Đúng đầu / đuôi: xe con 96,3%, người 87,6%, xe công trình 73,3%, rơ-moóc 56,8% | 107 MB; ~12 ms/crop trên CPU |
| `clip/ViT-B-32.pt` | Phân biệt barrier với hàng rào | OpenAI CLIP, dùng nguyên bản | — | 338 MB |

- **Không rò rỉ dữ liệu chấm:** 156 scene val và mini được giữ riêng khi train hai model Gói C, cùng 67 scene khác vì chung
  chuyến xe. 50 scene chấm điểm không trùng chuyến xe nào với dữ liệu train của cả hai model 3D lẫn detector 2D.
- Model 2D được huấn luyện trên nuImages nên chỉ dùng phi thương mại; trọng số không đưa lên git, gửi riêng cho người triển khai
  kèm checksum (`docs/DEPLOYMENT.md`, mục 0).
- **Đã thử và không dùng:** RT-DETR-x (huấn luyện không ổn định), SAM 2.1 tinh chỉnh mask (chậm gấp 3, kém hơn), YOLO26x ở
  1600 px (mAP thấp hơn 0,04), VLM thay detector 2D, FGR stage II, Orient Anything (thay bằng model hướng tự train). Danh sách
  đầy đủ: `docs/EXPERIMENT_LOG.md`, phần D.

## 5. Công cụ cho người gán nhãn

### 5.1 Auto Label (dashboard trong CVAT)

- Mở từ nút **Auto Label** trên thanh trên cùng của task hoặc job 3D.
- **Kiểm tra trước khi chạy:** khớp label của task với bộ nhãn, tìm hiệu chỉnh cho từng frame, cảnh báo khi thiếu trọng số.
- **Chọn nơi chạy:** máy chủ (CPU), GPU của máy, hoặc Cloud GPU (nút **Find a T4**, ước lượng thời gian theo số frame, báo
  rõ khi bridge chưa đăng nhập hay thiếu trọng số).
- **Chọn bộ nhãn** (`vf_guideline` hoặc `nuscenes_native`) và cách ghi (chỉ thay nhãn máy cũ, giữ nhãn người làm).
- Xem trước kết quả, ghi vào CVAT, **hoàn tác** cả lần ghi bằng một nút; hàng đợi nhiều task.

### 5.2 Công cụ kiểu VinFast (menu Auto và thanh bên của canvas)

| Nhóm | Công cụ | Chạy ở |
| --- | --- | --- |
| Một frame | Snap this frame (kèm đo kích thước), Snap every box, Fit ground, Fit ground every box, Align heading to motion | Sidecar |
| Cả track | Snap the sequence, Fit ground on the track, Fix 180° flips, Align heading (track), Analyze track | Sidecar |
| Cả track | Flip the whole track 180°, Rotate axes +90° (chế độ nhiều frame) | Trình duyệt |
| Áp cho mọi frame | Apply size + heading, Apply orientation, Apply full 3D box (xe đỗ) | Trình duyệt |
| Khác | Multi-frame mode, Global map (chồng đám điểm nhiều frame, phát lại, ID hộp), CheckID (đề xuất nối track), timeline tô màu theo giới hạn kích thước | Cả hai |

Mỗi lần áp công cụ là **một bước Ctrl+Z**, và giữ nguyên ID track. Số đo trên GT (làm nhiễu hộp GT rồi chạy công cụ):

| Công cụ | Kết quả | Mục tiêu 90% của tài liệu VinFast |
| --- | --- | --- |
| Fit ground | 53,3% hộp có đáy lệch < 10 cm (trung vị 9,1 cm) | Chưa đạt |
| Snap this frame | Tâm lệch < 0,3 m: 25,0% → 50,9%; sai số hướng 7,7° → 3,9° | Chưa đạt |
| Snap the sequence | Tâm lệch < 0,3 m: 28,7% → 71,3% | Chưa đạt |
| Fix 180° flips | Precision 1,00, recall 1,00 (228 frame) | Đạt |
| CheckID (track GT bị cắt) | Precision top 10: 1,00; recall 0,93 | Đạt |

### 5.3 Auto QC

Luật chỉ đọc trên nhãn hiện có của job, mỗi lỗi gắn với tiêu chí của reviewer trong guideline (Taxonomy & Completeness, Cuboid
Accuracy, Heading & Yaw, Size Consistency, Track ID & Interpolation): kích thước so với bảng của guideline, khoá kích thước
theo track (5%), hộp nổi / chìm, hộp trùng, lật 180° trong track, tên class, tầm, khoảng mất giữ ID, cờ `occluded` so với số
điểm LiDAR. Khi gây lỗi giả 8% mỗi loại trên 3 job GT, QC bắt được 93–100% lỗi, báo nhầm thêm 0,3–0,6% hộp; chạy 11–17 giây
mỗi job khoảng 40 frame.

### 5.4 Công cụ review và đo thời gian

- **Best-view camera:** tô sáng camera nhìn rõ hộp đang chọn nhất.
- **Log thời gian duyệt:** ghi mỗi hộp được chọn bao lâu và có bị sửa không (bỏ qua các khoảng nghỉ trên 20 giây); xem tổng hợp
  hoặc tải CSV theo job. Đây là cách đo chỉ số "thời gian / cuboid" của đề tài.
- **Hiển thị đám điểm:** độ sáng, cỡ điểm, tô màu theo khoảng cách / độ cao / cường độ, lọc theo khoảng, vòng khoảng cách,
  chiếu cuboid lên ảnh camera.

## 6. Đánh giá

### 6.1 Cách chấm

- **Tập chấm:** 50 scene chọn ngẫu nhiên, cố định từ trước khi train, trong 150 scene val chính thức của nuScenes. 2.014 frame,
  12.084 ảnh, 40.162 hộp GT, đủ 10 class, có mưa và cảnh đêm. Chỉ chấm, không chỉnh tham số theo tập này.
- **Bảng 1:** mAP theo khoảng cách tâm (0,5 / 1 / 2 / 4 m) như nuScenes, NDS_proxy, IoU 3D, sai số yaw, tỷ lệ lật.
- **Bảng 2:** cùng dự đoán chấm theo luật guideline (8 class, tầm, che khuất ≤ 6 frame, bỏ hàng rào), cộng các chỉ số của
  reviewer: dung sai kích thước (5% xe, 10% class khác), đáy ≤ 10 cm, đổi ID, MOTA / IDF1, và hai mức "hộp dùng được":
  - **Duyệt luôn:** IoU ≥ 0,5, yaw ≤ 5°, kích thước trong dung sai, đáy ≤ 10 cm.
  - **Chỉnh nhẹ:** IoU ≥ 0,5, yaw ≤ 10°, kích thước trong 2 lần dung sai, đáy ≤ 20 cm.
- **Ba cấu hình** để thấy phần đóng góp: bỏ kiến thức kích thước (hộp chỉ ôm phần điểm thấy được), chỉ thuật toán (tắt hai model
  Gói C), bản chốt.
- **Độ chắc chắn:** lấy lại mẫu theo scene 5.000 lần (bootstrap). Bản chốt hơn "chỉ thuật toán" về recall +4,8 đến +7,6 điểm,
  vật "chỉnh nhẹ" +4,8 đến +8,7 điểm, vật bị lật −7,1 đến −3,1 điểm (khoảng 95%); precision chưa chắc khác (−0,8 đến +3,7).
  mAP từng scene của bản chốt cao hơn ở 45/50 scene.

### 6.2 Bảng 1 theo class

Cột có mũi tên: chỉ thuật toán → bản chốt; **đậm** là tốt hơn, *nghiêng* là kém hơn (chênh từ 0,01, hoặc 1 điểm phần trăm, trở lên). Các cột còn lại là số của bản chốt.

| Class | GT | AP | Recall @ 2 m | Precision @ 2 m | IoU 3D | R@IoU0.5 | Sai số tâm | Yaw | Hộp lật |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| car | 19.657 | 0,616 → **0,731** | 0,851 | 0,697 | 0,640 | 0,677 | 0,33 m | 10,1° | 5,6% → **1,4%** |
| truck | 3.346 | 0,418 → 0,420 | 0,682 | 0,699 | 0,537 | 0,451 | 0,58 m | 4,1° | 5,5% → **0,4%** |
| bus | 732 | 0,459 → 0,454 | 0,731 | 0,624 | 0,642 | 0,649 | 0,67 m | 3,4° | 0,9% → 0,8% |
| trailer | 641 | 0,273 → *0,244* | 0,448 | 0,793 | 0,536 | 0,315 | 0,62 m | 26,8° | 28,0% → **8,7%** |
| construction_vehicle | 458 | 0,257 → **0,424** | 0,633 | 0,540 | 0,445 | 0,229 | 0,48 m | 86,2° | 45,9% → **36,5%** |
| pedestrian | 6.866 | 0,700 → **0,759** | 0,814 | 0,777 | 0,495 | 0,455 | 0,17 m | 21,4° | 4,8% → **1,5%** |
| motorcycle | 514 | 0,718 → **0,819** | 0,872 | 0,810 | 0,520 | 0,519 | 0,23 m | 11,3° | 16,2% → **0,7%** |
| bicycle | 610 | 0,642 → **0,768** | 0,838 | 0,732 | 0,449 | 0,370 | 0,21 m | 35,0° | 34,6% → **12,5%** |
| traffic_cone | 2.813 | 0,604 → **0,757** | 0,926 | 0,532 | 0,400 | 0,306 | 0,19 m | — | — |
| barrier | 4.525 | 0,517 → **0,673** | 0,821 | 0,717 | 0,483 | 0,434 | 0,28 m | 3,1° | — |

### 6.3 Bảng 2 theo class (mô phỏng guideline)

mAP **0,527**, recall **0,816**, precision **0,707**, IoU 3D **0,570**, sai số yaw **12,2°**, hộp lật **1,9%**, hộp đạt kích
thước **15,7%**, đáy ≤ 10 cm **51,9%**, đổi ID 978 (MOTA 0,453, IDF1 0,714). Sau ngưỡng ghi vào CVAT: precision 82,3%, recall
78,6%, đổi ID 592, MOTA 0,601, IDF1 0,767.

Cột có mũi tên: chỉ thuật toán → bản chốt; **đậm** là tốt hơn, *nghiêng* là kém hơn (chênh từ 0,01, hoặc 1 điểm phần trăm, trở lên). Các cột còn lại là số của bản chốt.

| Class | GT | AP | Recall @ 2 m | Precision @ 2 m | IoU 3D | Hộp đạt kích thước |
| --- | ---: | :---: | :---: | :---: | :---: | :---: |
| Car | 20.447 | 0,588 → **0,729** | 0,732 → **0,866** | 0,764 → *0,686* | 0,609 → **0,630** | 10,0% → **16,6%** |
| Truck | 3.363 | 0,417 → 0,409 | 0,699 → 0,704 | 0,700 → *0,680* | 0,554 → 0,551 | 1,6% → 1,6% |
| Trailer | 638 | 0,281 → *0,255* | 0,506 → *0,475* | 0,816 → 0,806 | 0,542 → 0,540 | 0,0% → 0,0% |
| Bus | 729 | 0,433 → *0,412* | 0,745 → *0,702* | 0,730 → *0,710* | 0,652 → 0,657 | 3,9% → 4,1% |
| Construction_vehicle | 471 | 0,196 → **0,383** | 0,440 → **0,626** | 0,604 → *0,528* | 0,366 → **0,428** | 0,0% → 0,0% |
| Pedestrian | 7.364 | 0,627 → **0,708** | 0,725 → **0,796** | 0,813 → *0,789* | 0,426 → **0,480** | 8,5% → **16,7%** |
| Two_wheels | 1.182 | 0,603 → **0,702** | 0,770 → **0,783** | 0,751 → **0,832** | 0,347 → **0,494** | 6,5% → **32,3%** |
| Barrier | 4.316 | 0,461 → **0,619** | 0,814 → *0,797* | 0,497 → **0,698** | 0,385 → **0,446** | 13,6% → **18,4%** |

Precision trước ngưỡng ghi giảm ở xe con, người đi bộ, xe tải, xe công trình vì bản chốt giữ nhiều hộp hơn; sau ngưỡng, precision bộ nhãn ghi vào CVAT là 82,3%.

### 6.4 Vật dùng được theo class

Một vật (một track GT) được tính theo đa số hộp khớp của nó; phần trăm là trên số vật tìm thấy. Chỉ thuật toán → bản chốt.

| Class | Vật GT | Vật tìm thấy | "Duyệt luôn" | "Chỉnh nhẹ" | Vật bị lật |
| --- | ---: | :---: | :---: | :---: | :---: |
| Tất cả | 2.856 | 2.284 → 2.467 | 58 (2,5%) → 104 (4,2%) | 400 (17,5%) → 598 (24,2%) | 159 → 65 |
| Car | 1.461 | 1.139 → 1.298 | 34 (3,0%) → 66 (5,1%) | 297 (26,1%) → 446 (34,4%) | 90 → 37 |
| Truck | 211 | 149 → 151 | 1 (0,7%) → 1 (0,7%) | 9 (6,0%) → 8 (5,3%) | 10 → 4 |
| Trailer | 44 | 18 → 18 | 0 (0,0%) → 0 (0,0%) | 0 (0,0%) → 0 (0,0%) | 4 → 1 |
| Bus | 39 | 33 → 32 | 0 (0,0%) → 0 (0,0%) | 7 (21,2%) → 6 (18,8%) | 0 → 0 |
| Construction_vehicle | 36 | 16 → 25 | 0 (0,0%) → 0 (0,0%) | 0 (0,0%) → 0 (0,0%) | 7 → 10 |
| Pedestrian | 567 | 493 → 514 | 0 (0,0%) → 3 (0,6%) | 39 (7,9%) → 65 (12,6%) | 24 → 8 |
| Two_wheels | 91 | 76 → 75 | 0 (0,0%) → 5 (6,7%) | 5 (6,6%) → 22 (29,3%) | 24 → 5 |
| Barrier | 407 | 360 → 354 | 23 (6,4%) → 29 (8,2%) | 43 (11,9%) → 51 (14,4%) | 0 → 0 |

Xe công trình tìm thêm 9 vật nhưng số vật bị lật tăng từ 7 lên 10; rơ-moóc, xe tải và xe buýt gần như không có vật đạt mức dùng được.

### 6.5 Theo điều kiện (Bảng 2, bản chốt)

| Nhóm | Hộp GT | Recall | IoU 3D | Duyệt luôn | Chỉnh nhẹ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0–20 m | 14.498 | 0,877 | 0,617 | 9,3% | 37,8% |
| 20–40 m | 19.509 | 0,793 | 0,544 | 4,7% | 27,0% |
| > 40 m | 4.503 | 0,714 | 0,507 | 2,2% | 19,4% |
| 0 điểm LiDAR trong hộp GT | 2.995 | 0,567 | 0,474 | 3,8% | 21,4% |
| 1–5 điểm | 11.336 | 0,731 | 0,481 | 3,0% | 20,3% |
| 6–20 điểm | 9.857 | 0,851 | 0,557 | 5,9% | 29,7% |
| > 100 điểm | 5.739 | 0,929 | 0,687 | 10,2% | 41,8% |
| Ngày | 30.804 | 0,819 | 0,569 | 7,0% | 32,2% |
| Ngày + mưa | 7.078 | 0,802 | 0,560 | 3,5% | 21,8% |
| Đêm | 375 | 0,883 | 0,693 | 2,1% | 46,2% |
| Đêm + mưa | 253 | 0,692 | 0,716 | 1,7% | 53,7% |

Cảnh đêm chỉ có 628 hộp GT nên chưa đủ để kết luận. Hai model tự train giúp nhiều nhất ở vật ít điểm: recall của vật 1–5 điểm tăng
từ 0,541 lên 0,731 so với "chỉ thuật toán".

### 6.6 Thời gian gán nhãn (đo thử)

Scene-0103, frame 000–009, 315 hộp GT (70 xe con, 245 người đi bộ). Một thành viên gán tay từ đầu; một thành viên khác dùng
Auto Label (Cloud GPU T4) rồi duyệt và sửa; thời gian lấy từ log review.

| | Gán tay | Nhãn máy (chưa sửa) | Dùng hệ thống (sau khi sửa) |
| --- | ---: | ---: | ---: |
| Thời gian | 95 phút | 4,2 phút máy | 29,3 phút (25,3 phút thao tác) |
| Hộp / hộp IoU 3D ≥ 0,5 | 125 / 87 | 326 / 182 | 234 / 181 |
| Recall / precision @ 2 m | 0,394 / 0,992 | 0,873 / 0,844 | 0,727 / 0,979 |
| Xe con: recall / precision | 0,34 / 1,00 | 0,91 / 0,97 | 0,90 / 0,97 |
| Người đi bộ: recall / precision | 0,41 / 0,99 | 0,86 / 0,81 | 0,68 / 0,98 |
| **Giây / hộp đúng** | **65,5** | — | **9,7** |

Giới hạn: mỗi cách một người nên còn lẫn tay nghề; gán tay mới phủ 39% GT sau 95 phút nên chỉ so theo giây trên hộp đúng; người
duyệt đã xoá 92 hộp, khoảng nửa trong đó đúng (chủ yếu người đi bộ ít điểm), nên recall người đi bộ giảm từ 0,86 xuống 0,68.

### 6.7 Tốc độ

| Bước | Tốc độ |
| --- | --- |
| 2D trên Colab A100 (YOLO26x-seg 1280) | ~0,01 s/ảnh; một task 240 ảnh khoảng 20 s cả truyền ảnh |
| 2D trên CPU Docker (YOLO26m-seg ONNX 1280) | 3,7 s/ảnh; một task 240 ảnh khoảng 15 phút |
| Model hộp 3D / model hướng (CPU) | ~14 ms cho 30 hộp / ~12 ms mỗi crop |
| 10 frame task đo giờ, Cloud GPU T4 | 4,2 phút (1,5 phút tìm T4 + 2,7 phút chạy) |

### 6.8 Môi trường triển khai cho ra cùng số

Chấm mini_val từ cùng một cache 2D trên máy phát triển và trong image Docker của server: mAP, IoU 3D, recall, precision **giống
hệt** ở cả hai bảng. Chỉ phần hướng lấy từ ảnh khác rất nhỏ do khác phiên bản OpenCV (NDS_proxy 0,752 trên máy, 0,758 trong
Docker). Image backend ghim phiên bản thư viện (`constraints-docker.txt`) theo đúng bản đã tạo ra số liệu.

## 7. Hạn chế

- **Nhãn vẫn cần người sửa:** 4,2% vật đạt "duyệt luôn", 24,2% "chỉnh nhẹ".
- **Kích thước là nút thắt:** 15,7% hộp đạt dung sai của guideline. LiDAR 32 tia của nuScenes rất thưa: trên tập dev, 65% xe con
  có dưới 20 điểm (trung vị 9).
- **Detector 2D bỏ sót trước khi tới 3D:** trên tập dev, mất 16% xe con, 31% người đi bộ, 34% xe đạp.
- **Xe lớn yếu:** rơ-moóc chỉ tìm được 18/44 vật, xe công trình vẫn ngược 36,5% hộp; AP xe buýt và rơ-moóc giảm nhẹ so với chỉ
  thuật toán.
- **Mưa ban ngày kém hơn ngày khô** ("duyệt luôn" 3,5% so với 7,0%); cảnh đêm chưa đủ dữ liệu.
- **Công cụ chưa đạt mục tiêu 90%** của tài liệu VinFast ở Fit ground và Snap.
- **Chưa có dữ liệu VinFast có nhãn**; Bảng 2 là mô phỏng trên nuScenes. Đo thời gian mới là thử với một người mỗi cách.
- **Đường CPU** (YOLO26m) chưa được chấm trên 50 scene; số trên chỉ đúng khi chọn Cloud GPU hoặc GPU của máy.

## 8. Triển khai và tái lập

- **Triển khai:** `./cvat-ui-integration/build-and-deploy.sh` (local) hoặc `--pull` với image dựng sẵn (server). Danh sách bàn
  giao cho người triển khai (trọng số kèm SHA-256, `.env`, đăng nhập Colab một lần, các bước kiểm tra): `docs/DEPLOYMENT.md`,
  mục 0. GitHub Actions build image và triển khai lên Azure khi merge vào `main`.
- **Kiểm thử:** `pip install -r requirements-dev.txt` rồi `python -m unittest discover -s tests -t .` (391 test, không cần
  trọng số hay dữ liệu).
- **Chấm lại 50 scene** (cần nuScenes trainval đã tải và cache 2D; không tốn GPU):

```bash
.venv/bin/python scripts/eval_n1_01b_report.py \
  --dataroot datasets/nuscenes_cvat/bigval50 --ds-version v1.0-bigval50 \
  --scenes-file weights/clean_1212/eval_subset.txt --split-name "bigval50 (50 scene val chính thức)" \
  --gt-dir datasets/nuscenes_cvat/guideline_gt_bigval50 \
  --cache-dir datasets/nuscenes_cvat/cache/det2d_bigval50_yolo26x_seg_1280 --cache-only \
  --jobs 3 --out <thư mục>/n1_01b_bigval50_live
```

## 9. Tài liệu kèm theo

| Tài liệu | Nội dung |
| --- | --- |
| [results/](results/) | Báo cáo đầy đủ của ba cấu hình trên 50 scene (theo class, khoảng cách, số điểm, thời tiết, phân bố sai số hướng) và báo cáo đo thời gian |
| [EVALUATION.md](EVALUATION.md) | Cách chấm, GT theo guideline, điểm của công cụ và Auto QC, kịch bản demo |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Thành phần, luồng dữ liệu, các công tắc cấu hình |
| [TRACKING.md](TRACKING.md) | Từng bước sau khi dựng hộp và tác dụng đo được |
| [DEPLOYMENT.md](DEPLOYMENT.md) | Bàn giao, trọng số, Docker, `.env`, bridge Colab, train lại model |
| [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) | Toàn bộ thí nghiệm, kể cả những gì đã thử và bỏ |
