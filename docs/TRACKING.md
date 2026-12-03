# Tracking và gộp hộp giữa các camera

Tài liệu này mô tả các bước nằm giữa "fit hộp trong từng frame" và "ghi prelabel vào CVAT":
gộp các hộp trùng nhau trong cùng một frame, nối hộp qua các frame thành track, dọn cuối chuỗi, rồi
chọn frame nào ghi làm keyframe của track.
Code: `app/modules/lidar_3d/nuscenes_tracker.py`, `app/modules/lidar_3d/track_anchor_refiner.py`,
`app/modules/lidar_3d/sequence_postprocess.py`, `app/modules/lidar_3d/track_keyframes.py` và
`app/cvat/track_interpolation.py`.

## 1. Gộp hộp trùng trong một frame

Một vật nằm trong vùng nhìn của hai camera sẽ có hai bbox 2D, hai frustum và hai hộp 3D.
Hàm `apply_strict_non_overlap_nms` giữ lại một hộp cho mỗi vật.

1. **Xếp hạng hộp.** Hộp có điểm LiDAR đứng trước hộp chỉ dựa vào ảnh. Trong cùng nhóm, hộp có
   độ tin cậy cao hơn đứng trước; hộp đã khớp với track từ 2 frame trở lên được cộng thêm 0.15.
2. **Duyệt từ trên xuống**, mỗi hộp so với các hộp đã giữ bằng độ chồng nhìn từ trên xuống
   (`bev_oriented_overlap`, tính trên hình chữ nhật xoay):
   - IoU = phần giao / phần hợp.
   - IoS = phần giao / diện tích hộp nhỏ hơn, để bắt trường hợp hộp nhỏ nằm gọn trong hộp lớn.
3. **Ngưỡng loại theo cặp class:**

| Cặp | Loại khi |
| --- | --- |
| Hai xe cùng class | IoU ≥ 0.08 hoặc IoS ≥ 0.22 (`nms_bev_iou_same`, `nms_bev_ios_same`) |
| Hai xe khác class (car và truck…) | IoU ≥ 0.08 hoặc IoS ≥ 0.25 (`nms_bev_iou_cross`, `nms_bev_ios_cross`) |
| Hai xe 2 bánh | IoU ≥ 0.15 hoặc IoS ≥ 0.35 |
| Người, cone, barrier nằm trong xe | tâm nằm trong 92% đáy xe, hoặc IoS ≥ 0.50 |
| Hai người / hai cone | IoU ≥ 0.20, IoS ≥ 0.45, hoặc hai tâm cách nhau < 0.40 m |

Ngưỡng của xe thấp vì hai chiếc xe thật không thể chồng lên nhau; người đứng sát nhau thì có thể,
nên ngưỡng của người cao hơn.

## 2. Nối hộp qua các frame (tracking)

`NuScenesGlobalTracker.refine_sequence` chạy trên cả chuỗi frame.

1. **Đổi sang toạ độ thế giới.** Mỗi hộp được đổi từ toạ độ LiDAR sang toạ độ thế giới bằng pose của
   xe (`T_lidar_to_global`; với dữ liệu không có pose thì dùng ego-motion ước lượng từ point cloud).
   Nhờ vậy xe đứng yên vẫn đứng yên dù xe thu dữ liệu đang chạy.
2. **Dự đoán vị trí.** Mỗi track đang mở dự đoán vị trí ở frame mới bằng vận tốc không đổi:
   `vị trí cuối + vận tốc × Δt`. Vận tốc được làm mượt: `0.65 × vận tốc mới + 0.35 × vận tốc cũ`.
3. **Ghép bằng thuật toán Hungarian, theo nhóm class.** Chỉ ghép trong cùng nhóm (xe, xe 2 bánh,
   người, cone, barrier). Chi phí của một cặp = `khoảng cách tâm − 1.5 × IoU`. Cặp xa hơn ngưỡng thì
   không được ghép:

| Nhóm | Ngưỡng ghép |
| --- | --- |
| Xe | 3.5 m |
| Xe 2 bánh | 2.2 m |
| Người | 1.5 m |
| Cone, barrier | 1.2 m |

   Ngưỡng nới thêm 35% cho mỗi frame track bị mất, để bắt lại vật vừa bị che.
4. **Vòng đời track.** Track không ghép được tối đa `max_track_age` = 3 frame thì đóng. Hộp không
   ghép với track nào mở một track mới với ID mới.
5. **Làm mượt từng track** (`_refine_single_track`):
   - Class của track = class được bỏ phiếu nhiều nhất, có trọng số theo số điểm và độ tin cậy.
   - Track được coi là đứng yên khi tổng dịch chuyển < 0.8 m và tốc độ trung vị < 0.45 m/s. Với track
     đứng yên, hướng được khoá theo đồng thuận của mọi frame (tính trên góc nhân đôi để coi hướng
     ngược 180° là cùng một trục), giúp loại các lần lật 90° hoặc 180° lẻ tẻ.
   - Vị trí được làm mượt bằng bộ làm mượt RTS (Kalman chạy xuôi rồi chạy ngược).
   - Lỗ hổng tối đa 2 frame được lấp bằng nội suy.
6. **Gộp track trùng.** Hai track cùng nhóm trùng nhau trên ≥ 50% số frame cùng xuất hiện (xe: tâm
   cách < 1.3 m, nhóm khác: < 0.55 m) thì giữ track nặng ký hơn.
7. **Lọc lần cuối** bằng bước gộp hộp ở mục 1, có tính số lần track đã khớp.

## 3. Tinh chỉnh theo frame neo

`refine_tracks_with_anchor_frame` chạy sau tracking:

- Với mỗi track, chọn frame "neo" nhìn rõ vật nhất (nhiều điểm, đủ mặt, gần cảm biến, độ tin cậy cao,
  kích thước hợp lý).
- Lấy kích thước (dài, rộng, cao), class và hướng của frame neo áp cho cả track, vì kích thước một vật
  không đổi theo thời gian.
- Đặt lại tâm từng frame bám theo mặt hướng về cảm biến và giữ đáy hộp trên mặt đất.

## 4. Dọn cuối chuỗi

`postprocess_sequence` (`sequence_postprocess.py`) chạy sau frame neo, ngay trước khi ghi prelabel vào
CVAT. Script eval (`scripts/nuscenes_tune_eval.py`) gọi đúng hàm này nên số đo khớp với cái người dùng thấy.

1. **Bỏ track yếu** (`filter_weak_tracks`, chỉ cho nuScenes có camera). Track có độ tin cậy trung bình dưới
   ngưỡng của class thì bỏ cả track. Xét theo track chứ không theo từng hộp, nên track thật có vài frame
   yếu vẫn được giữ.

| Class | Ngưỡng | | Class | Ngưỡng |
| --- | --- | --- | --- | --- |
| car | 0.35 | | pedestrian | 0.25 |
| truck | 0.45 | | motorcycle | 0.25 |
| bus | 0.55 | | bicycle | 0.38 |
| traffic_cone | 0.20 | | barrier, trailer, construction_vehicle | không lọc |

   Mỗi ngưỡng là giá trị cho F1 @ 2 m cao nhất của class đó trên 8 scene mini_train. Luật "bỏ track ngắn"
   đã thử và làm F1 giảm nên không dùng.
2. **Gỡ hộp va chạm** (`resolve_overlaps`). Frame neo đổi kích thước và tâm hộp *sau* NMS của tracker, nên
   có thể tạo ra hộp chồng nhau; bước này gỡ lại. Trong mỗi frame, hộp mạnh hơn được giữ (có điểm LiDAR,
   rồi độ tin cậy trung bình của track, track ≥ 3 frame được cộng 0.15). Luật va chạm (`boxes_conflict`)
   gồm các cặp ở mục 1 cộng thêm các cặp NMS chưa có: xe 2 bánh nằm trong xe (IoS ≥ 0.30), hai barrier
   (IoU ≥ 0.20 hoặc IoS ≥ 0.40), barrier với xe 2 bánh (IoS ≥ 0.40).

Kết quả trên mini_val (2 scene không dùng để chỉnh, 81 frame):

| | Precision | Recall | F1 @ 2 m | mAP | Cặp va chạm nặng* | Cặp chạm nhau* |
| --- | --- | --- | --- | --- | --- | --- |
| Trước (tracker + frame neo) | 0.737 | 0.630 | 0.679 | 0.406 | 36 | 105 |
| Sau (+ bỏ track yếu + gỡ va chạm) | 0.799 | 0.620 | 0.698 | 0.403 | 4 | 54 |

\* Phần giao 3D chiếm ≥ 30% (nặng) hoặc ≥ 10% (chạm) thể tích hộp nhỏ hơn, mọi cặp class. GT nuScenes
cũng có cặp "chạm" (người đứng sát nhau, barrier sát xe) nhưng không có cặp xe–xe hay xe 2 bánh–xe nào.

Trên mini_val, tắt frame neo cho F1 0.712 và mAP 0.421 (trên mini_train hai cách ngang nhau). Frame neo
vẫn bật mặc định vì nó giữ kích thước một vật không đổi suốt track.

Khi upload lại, dashboard mặc định thay auto-label cũ trong các frame đó (`replace_auto_only`), và ở chế
độ `safe_append` một cuboid mới chồng ≥ 50% IoU lên cuboid đã có sẽ bị bỏ qua dù khác label, để chạy lại
không tạo ra hộp chồng lên lần trước.

## 5. Keyframe thưa khi ghi lên CVAT

Trước đây mỗi frame của track là một keyframe. Người duyệt sửa kích thước hay hướng ở một frame thì
phải sửa lại ở mọi frame. CVAT tự nội suy các frame nằm giữa hai keyframe, nên chỉ cần ghi những frame
mà CVAT không tự dựng lại được.

1. **Chọn keyframe** (`select_keyframes`). Mỗi đoạn liên tục của track được xét riêng. Hộp đầu và
   hộp cuối đoạn luôn được giữ. Giữa hai keyframe, hộp mà CVAT dựng lại lệch nhiều nhất sẽ được giữ
   nếu độ lệch vượt ngưỡng, rồi lặp lại cho hai nửa (thuật toán Ramer–Douglas–Peucker).
2. **Ngưỡng.** Tâm 0.20 m, hướng 5°, kích thước 0.10 m. Chỉnh bằng một tham số `keyframe_tolerance_m`
   (mặc định 0.20, từ 0.05 đến 1.0); ngưỡng hướng và kích thước đổi theo cùng tỉ lệ.
3. **Nội suy giống hệt CVAT.** `interpolate_cuboid` chép đúng cách CVAT 2.81 nội suy cuboid
   (`CuboidTrack.interpolatePosition`): mọi giá trị đi tuyến tính, góc đi theo cung ngắn nhất. Vì vậy
   hộp người duyệt thấy trên CVAT lệch khỏi hộp của pipeline không quá ngưỡng.
4. **Báo keyframe không tự tin.** Ở frame nội suy, CVAT lấy `occluded` và thuộc tính của keyframe bên
   trái. Vì vậy hộp nào có trạng thái duyệt khác hộp ngay trước nó thì được giữ làm keyframe. Trạng
   thái duyệt gồm `lqs_flag`, `lqs_action`, `size_clamped`, "kém tin cậy" (`lqs_score` thuộc 15% thấp
   nhất của job, mức cắt kẹp trong 0.10–0.40) và `occluded` (prelabel không còn tự bật cờ này, nhưng
   vẫn được xét). Nhờ vậy CVAT hiện các cờ này trên đúng những frame như khi ghi mỗi frame một
   keyframe. Hộp kém tin cậy nhất của mỗi track cũng luôn là keyframe, để luật QC `prelabel_hint` chỉ
   đúng hộp như trước. Các thuộc tính chỉ để tham khảo (con số `lqs_score`, `camera`, `branch`) trên
   frame nội suy mang giá trị của keyframe bên trái.
5. **Đóng track.** Khi track biến mất, một keyframe `outside` được đặt ngay sau hộp cuối của đoạn.
6. Đặt `sparse_keyframes = false` để quay lại cách cũ: mỗi frame một keyframe.

Mọi bước sau đều tính trên những frame CVAT thực sự hiển thị: keyframe, frame được nội suy, và phần
đuôi của track chưa đóng.

- **Auto QC** đọc cả frame được nội suy, và phần đuôi của track chưa đóng đến frame cuối của job. Luật
  mặt đất và luật trùng hộp chạy trên mọi hộp. `track_size` lấy trung vị kích thước trên mọi frame
  track hiển thị, nhưng chỉ báo ở keyframe, nơi người duyệt sửa được. Các luật còn lại chạy trên
  keyframe.
- **Merger** dùng `track_frame_shapes` cho kiểm tra trùng và chế độ "bỏ qua frame đã gán nhãn". Track
  người gán trong CVAT vốn đã thưa, nên các frame nội suy và phần đuôi của track đó cũng được bảo vệ.
  Riêng phạm vi xoá của "thay nhãn tự động" chỉ tính đến keyframe cuối của track, để phần đuôi không
  kéo thêm track tự động cũ nào vào danh sách xoá.

**Đo trên 4 run đã lưu** (chạy trước khi có bước dọn cuối chuỗi ở mục 4). scene-0103 có 40 frame;
scene-0916 có 41 frame. Chuỗi được chạy hết qua `build_track_records`, merger, rồi dựng lại hộp CVAT
hiển thị:

| Run | Hộp | Keyframe | Tỉ lệ | Giữ để duyệt |
| --- | --- | --- | --- | --- |
| task_36 (scene-0103) | 1445 | 1223 | 85% | 351 |
| task_37 (scene-0916) | 1427 | 1281 | 90% | 396 |
| task_38 (scene-0103) | 1064 | 852 | 80% | 304 |
| task_39 (scene-0916) | 1187 | 1035 | 87% | 340 |

Cột cuối đếm keyframe giữa đoạn được giữ vì cờ đổi hoặc vì là hộp kém tin cậy nhất của track.

- Với cả 640 track, CVAT hiển thị đúng những frame như trước, và không frame nào hiện cờ khác trước.
  Độ lệch lớn nhất bằng đúng ngưỡng.
- Sai số so với nhãn nuScenes gần như không đổi. Sai số tâm: 0.310 → 0.313, 0.449 → 0.450,
  0.276 → 0.280 và 0.385 → 0.388 m. Sai số hướng và kích thước không xấu đi; tỉ lệ lật 180° tăng
  nhiều nhất 0.1 điểm %.
- Nới ngưỡng thì số keyframe giảm (các số dưới đây chưa tính keyframe giữ để duyệt):
  - 0.3 m: còn 62–80%, sai số tâm tăng khoảng 0.01 m;
  - 0.5 m: còn 50–68%, sai số tâm tăng khoảng 0.04 m.

**Vì sao chỉ giảm 10–20%.**

- CVAT nội suy trong toạ độ cảm biến của từng frame. Xe thu dữ liệu chạy và rẽ, nên ngay cả xe đứng
  yên cũng vạch đường cong trong toạ độ cảm biến.
- Tâm hộp fit từng frame còn rung. Đây là lý do chính: bỏ tiêu chí tâm thì chỉ còn 42–48% keyframe
  (chưa tính keyframe giữ để duyệt).
- Keyframe giữ để duyệt (cờ đổi, hoặc hộp kém tin cậy nhất của track) chiếm 24–29% số hộp.

Nếu task CVAT đặt point cloud trong một toạ độ thế giới chung (dùng ego pose), số keyframe cần giữ
trên các đoạn track từ 5 hộp trở lên sẽ giảm (chưa tính keyframe giữ để duyệt):

| Scene | Đường đi của xe thu | Toạ độ cảm biến | Toạ độ thế giới |
| --- | --- | --- | --- |
| scene-0103 | đi gần thẳng | 68–69% | 50–51% |
| scene-0916 | rẽ 84° | 81–84% | 42–52% |

Việc này đổi cách chuẩn bị task (`scripts/nuscenes_prepare_cvat_task.py`), loader, đầu ra của adapter
và phép chiếu cuboid lên camera trên UI. Chưa làm.

## 6. Đo

- `evaluate_temporal_and_overlap` (`nuscenes_eval.py`) đếm số cặp xe còn chồng nhau sau gộp, số cặp hộp
  va chạm theo `boxes_conflict` (`conflict_pairs`, mọi cặp class) và độ nhảy hướng của xe đứng yên giữa hai
  frame liên tiếp.
- `evaluate_nuscenes` báo tỷ lệ lật 180° theo class, theo khoảng cách và riêng cho vật đứng yên.
- Auto QC (`qc_rules.py`, luật `track_flip`) bắt các lần hướng nhảy hơn 150° trong cùng một track trên
  nhãn đã duyệt.
