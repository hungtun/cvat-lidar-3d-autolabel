# Pipeline auto label: gộp hộp, tracking và các lần sửa lỗi

Tài liệu này mô tả các bước nằm giữa "fit hộp trong từng frame" và "ghi prelabel vào CVAT", rồi ghi lại từng lần
sửa lỗi sau đó. Mỗi lần sửa có ba phần: lỗi gì, sửa thế nào, được bao nhiêu.

- Mục 1–5: các bước của pipeline. Code nằm ở `nuscenes_tracker.py`, `track_anchor_refiner.py` và
  `sequence_postprocess.py`.
- Mục 6–23: các lần sửa, theo thứ tự thời gian. Code trỏ tới tài liệu này bằng số mục, nên số mục được giữ nguyên.
- Mọi mốc số liệu gom theo thời gian (để trích vào báo cáo) nằm ở [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md).
- Số đo trong mục 1–19 là số **trên GT nuScenes gốc, tại thời điểm sửa**, chỉ để so trước/sau của lần sửa đó.
  Điểm hiện tại, chấm trên GT viết lại theo guideline, nằm ở [EVALUATION.md](EVALUATION.md).
- mini_train (8 scene) dùng để chọn tham số; mini_val (scene-0103 và scene-0916) chỉ dùng để kiểm tra.

Thứ tự các bước sau tracking trong adapter (và trong `nuscenes_tune_eval.postprocess_scene`, để số đo khớp với cái
người dùng thấy):

1. Dọn cuối chuỗi (mục 4).
2. Bỏ hàng rào (mục 19).
3. Điền vật đứng yên (mục 11).
4. Gộp người lái vào xe hai bánh (mục 18).
5. Dọn barrier (mục 14).
6. Hướng xe đứng yên theo hình dạng và camera (mục 16, 17).
7. Nối mảnh track và quy tắc che khuất (mục 20).
8. Fit mặt đất cho cả track.
9. Xuất theo guideline: 8 class, không thuộc tính (mục 21).

## 1. Gộp hộp trùng trong một frame

Một vật nằm trong vùng nhìn của hai camera sẽ có hai bbox 2D, hai frustum và hai hộp 3D.
`apply_strict_non_overlap_nms` giữ lại một hộp cho mỗi vật:

1. **Xếp hạng.** Hộp có điểm LiDAR đứng trước hộp chỉ dựa vào ảnh. Trong cùng nhóm, hộp có độ tin cậy cao hơn đứng
   trước. Hộp đã khớp với track từ 2 frame trở lên được cộng 0,15.
2. **Duyệt từ trên xuống.** Mỗi hộp được so với các hộp đã giữ bằng độ chồng nhìn từ trên xuống
   (`bev_oriented_overlap`, trên hình chữ nhật xoay). Có hai số đo:
   - IoU = phần giao / phần hợp;
   - IoS = phần giao / diện tích hộp nhỏ hơn.
3. **Ngưỡng loại theo cặp class:**

| Cặp | Loại khi |
| --- | --- |
| Hai xe cùng class | IoU ≥ 0,08 hoặc IoS ≥ 0,22 |
| Hai xe khác class (car và truck…) | IoU ≥ 0,08 hoặc IoS ≥ 0,25 |
| Hai xe hai bánh | IoU ≥ 0,15 hoặc IoS ≥ 0,35 |
| Người, cone, barrier nằm trong xe | tâm nằm trong 92% đáy xe, hoặc IoS ≥ 0,50 |
| Hai người / hai cone | IoU ≥ 0,20, IoS ≥ 0,45, hoặc hai tâm cách nhau < 0,40 m |

Ngưỡng của xe thấp vì hai xe thật không thể chồng lên nhau. Người đứng sát nhau thì có thể, nên ngưỡng cao hơn.

## 2. Nối hộp qua các frame (tracking)

`NuScenesGlobalTracker.refine_sequence` chạy trên cả chuỗi frame:

1. **Đổi sang toạ độ thế giới** bằng pose của xe (`T_lidar_to_global`). Nhờ vậy xe đứng yên vẫn đứng yên dù xe thu
   dữ liệu đang chạy.
2. **Ghép bằng Hungarian, trong từng nhóm class** (xe, xe hai bánh, người, cone, barrier).
3. **Xe và xe hai bánh: "đứng yên trước"** (`_match_static_first`). Mỗi track ở một trong hai chế độ:
   - **Đứng yên** (mặc định của track mới): vị trí dự đoán là trung vị có trọng số các vị trí đã thấy. Cổng ghép là
     elip theo trục xe: xe 2,0 × 1,4 m, xe hai bánh 1,3 × 1,0 m. Cổng không nới khi mất frame.
   - **Đang chạy**: vận tốc khớp bình phương tối thiểu trên 4 lần thấy gần nhất. Cổng 3,0 × 1,6 m (xe hai bánh
     2,2 × 1,2 m), nới 35% cho mỗi frame mất.

   Lý do: khi xe ego chạy qua một xe đỗ, tâm hộp của xe đỗ dao động tới 1,5 m dọc trục, còn xe đỗ kế bên chỉ cách
   5–8 m. Ghép theo vận tốc đưa nhiễu này vào vận tốc, nên track trượt dần sang xe kế bên.

   Track chuyển từ đứng yên sang đang chạy theo một trong hai cách:
   - **Bước chạy đầu tiên** (track ≤ 3 lần thấy): có hộp trống phía trước theo trục xe, và frame sau xác nhận
     (`_step_confirmed`). Cần frame sau vì nhìn trong một frame, hàng xe đỗ trông giống một xe đang chạy.
   - **Trôi chậm** (track ≥ 4 lần thấy): đường vận tốc không đổi khớp tốt hơn hẳn một điểm cố định, tốc độ
     ≥ 0,6 m/s và quãng trôi ≥ 1,2 m.
4. **Người, cone, barrier** (`_match_legacy`): vị trí cuối + vận tốc làm mượt. Chi phí = khoảng cách tâm − 1,5 × IoU.
   Ngưỡng: người 1,5 m, cone và barrier 1,2 m. Đã thử "đứng yên trước" cho người: đổi ID tăng từ 66 lên 95–129.
5. **Vòng đời.** Track không ghép được quá 3 frame thì đóng. Track đứng yên đã thấy từ 3 lần được chờ 6 frame.
6. **Nối mảnh xe đỗ** (`_stitch_static_tracks`): hai track đứng yên không có frame chung, điểm neo trong cổng của nhau,
   lệch trục ≤ 30°. Trên mini_val, 20/22 lần nối là đúng.
7. **Làm mượt từng track** (`_refine_single_track`):
   - Class của track lấy theo bỏ phiếu, có trọng số theo số điểm và độ tin cậy.
   - Track đứng yên có một vị trí và một hướng. Hướng lấy trên góc nhân đôi, nên hướng ngược 180° tính là cùng trục.
   - Track đang chạy được làm mượt bằng Kalman xuôi rồi ngược (RTS).
   - Lỗ hổng tối đa 2 frame được nội suy ngay ở đây. Lỗ dài hơn do mục 20 xử lý.
8. **Gộp track trùng**: hai track cùng nhóm trùng nhau trên ≥ 50% số frame chung thì giữ track nặng ký hơn.
9. **Lọc lần cuối** bằng bước gộp hộp ở mục 1.

**Kết quả khi đổi sang "đứng yên trước"** (xe, mini_val):
- đổi ID 112 → 40;
- số mảnh mỗi vật 1,99 → 1,31;
- BEV IoU ≥ 0,7: 49% → 73%;
- mAP 0,403 → 0,443.

Nhược điểm: track liền hơn nên hướng sai bị khoá cho cả track. Mục 7, 16, 17 sửa phần này.

## 3. Tinh chỉnh theo frame neo

`refine_tracks_with_anchor_frame` chọn mỗi track một frame "neo" nhìn rõ vật nhất (nhiều điểm, đủ mặt, gần, kích thước
hợp lý). Kích thước, class và hướng của frame neo được áp cho cả track. Tâm từng frame bám theo mặt hướng về cảm biến,
đáy hộp giữ trên mặt đất.

## 4. Dọn cuối chuỗi

`postprocess_sequence` gồm hai bước:

1. **Bỏ track yếu** (`filter_weak_tracks`). Bỏ cả track khi độ tin cậy trung bình dưới ngưỡng của class:

   | Class | Ngưỡng | Class | Ngưỡng |
   | --- | --- | --- | --- |
   | car | 0,35 | pedestrian | 0,25 |
   | truck | 0,45 | motorcycle | 0,25 |
   | bus | 0,55 | bicycle | 0,38 |
   | traffic_cone | 0,20 | barrier, trailer, construction_vehicle | không lọc |

   Mỗi ngưỡng là giá trị cho F1 @ 2 m cao nhất của class trên mini_train. Luật "bỏ track ngắn" làm F1 giảm nên không
   dùng.
2. **Gỡ hộp va chạm** (`resolve_overlaps`). Frame neo đổi kích thước sau NMS, nên có thể sinh hộp chồng nhau. Hộp mạnh
   hơn được giữ. Luật va chạm (`boxes_conflict`) gồm các cặp ở mục 1, thêm:
   - xe hai bánh nằm trong xe;
   - hai barrier chồng nhau;
   - barrier với xe hai bánh.

Kết quả trên mini_val: cặp va chạm nặng 36 → 4, precision 0,737 → 0,799.

Khi upload lại, chế độ `replace_auto_only` thay auto label cũ trong các frame đó và giữ box người đã vẽ hoặc đã sửa.

## 5. Đo

- `evaluate_temporal_and_overlap` (`nuscenes_eval.py`): cặp xe còn chồng nhau, cặp va chạm theo `boxes_conflict`, độ
  nhảy hướng của xe đứng yên.
- `evaluate_nuscenes`: tỉ lệ lật 180° theo class, khoảng cách và riêng vật đứng yên.
- `guideline_eval.py`: chấm theo 5 tiêu chí của reviewer trong guideline (xem [EVALUATION.md](EVALUATION.md)).

## 6. Vì sao mất xe, và gộp nhiều lần quét LiDAR (2026-12-05)

**Câu hỏi:** chất lượng box kém có phải do bước 2D (YOLO), và có nên đổi sang VLM không?

**Đo trên mini_val:**
- YOLO thấy 87% object có điểm LiDAR, pipeline bắt được 70%.
- Với car: YOLO thấy 91%, pipeline chỉ bắt 63%.

Phần lớn chỗ mất nằm ở bước 3D. Đổi sang VLM gỡ lại được nhiều nhất khoảng 12 điểm recall.

**Nguyên nhân:** 27,8% số car YOLO thấy không có cụm điểm nào, vì bản quét chính có trung vị 3 điểm trên xe đó. Tỉ lệ
mất theo số điểm: 1–5 điểm mất 82%, trên 100 điểm mất 0,3%.

**Thử gộp sweep** (`NuScenesMini(n_sweeps=N)`, mỗi điểm mang tuổi ở cột thứ 5, chỉ lấy sweep cũ ở xa từ 20 m):
- 3 sweep: F1 +0,005 trên mini_train, +0,006 trên mini_val.
- Gộp thẳng 10 sweep thì tệ hơn hẳn (F1 val 0,718 → 0,624): xe chạy để lại vệt, người bị nhoè.

**Quyết định:** mặc định **tắt** (`n_sweeps=1`). Muốn bật cho task CVAT thì PCD phải mang tuổi điểm, mà PCD hiện chỉ
có x y z intensity.

## 7. Kiểm lại các giả thuyết về box ma, box lỏng và lật hướng (2026-12-05)

| Giả thuyết | Đo được | Quyết định |
| --- | --- | --- |
| Mask YOLO-seg bị tắt | Bật: precision val 0,829 → 0,862 | Bật |
| Trọng số reproj 1,0 lấn át | 0,5 nhỉnh hơn; 0,25 làm hướng tệ hẳn | Dùng 0,5 |
| Kẹp kích thước `max(obs, 0,9·prior)` làm box lỏng | car mASE 0,28, không phải chỗ mất chính | Giữ |
| Box monocular là box ma | Tắt: mAP train −0,013 | Giữ bật |
| Người đi bộ không xoay theo vận tốc | AOE người val 1,39 → 0,63 | Sửa |
| Luật làn cứng làm xe lật 180° | Xe lật val 41,7% → 20,9% | Sửa |

Hai nguồn lật của xe:
- **Xe dọc trục ego:** ranh giới làn cũ (1,5 m Boston, 0 m Singapore) lật mọi xe ở làn bên cạnh cùng chiều. Ranh
  giới 4 m (`lane_same_dir_margin_m`) đúng 88–90% trên GT xe đỗ.
- **Xe cắt ngang:** luật "mật độ cản xe" chỉ đúng khoảng 43%. Đã đổi sang "đầu xe quay về phía cảm biến"
  (`cross_heading_rule = face_sensor`), đúng 60–71%.

## 8. Đầu kéo và rơ-moóc (2026-12-05)

**Lỗi:** xe đầu kéo + rơ-moóc (scene-0553, GT 6,4 m + 14 m) ra thành một box truck dài 11,4 m. Lớp trailer gần như luôn
sai: mini_train có 54 box trailer, chỉ 1 box đúng.

**Sửa:**
- Cụm truck dài từ 8 m, có phát hiện 2D lớp trailer, được tách thành truck + trailer gối nhau 1,9 m
  (`articulated_min_len_m`).
- `hitched_pair()` cho cặp truck–trailer nối nhau không bị NMS và bước gộp xoá.
- Bỏ box trailer có dưới 60 điểm (`trailer_min_pts`).

**Kết quả:** mini_train trailer đúng 0 → 41, mAP 0,183 → 0,254. Bộ mini chỉ có một xe đầu kéo, nên đây là ví dụ,
chưa phải bằng chứng thống kê. Mục 15 chặn trường hợp tách nhầm.

## 9. Xe trong gương: box dựng trên mặt tường (2026-12-05)

**Lỗi:** camera thấy một xe phản chiếu trong cửa kính toà nhà (YOLO 0,76). Nhánh frustum lấy điểm của mặt tiền và dựng
một box car sát tường, tồn tại suốt 41 frame.

**Dấu hiệu:** xe thật có trời hoặc tán cây phía trên. Điểm tường thì ngay phía trên còn điểm tường.

**Sửa** (`_wall_over_cluster`): bỏ box xe của nhánh frustum khi ≥ 50% điểm của cụm nằm dưới một mặt đứng, chỉ xét box
≤ 30 điểm. Phải đếm theo từng điểm của cụm; đếm theo cả vùng chân box thì mất xe đỗ sát tường.

**Kết quả:** bỏ 108 box trên mini_train mà không mất xe đúng nào; bỏ 61 box trên mini_val, mất 5 xe đúng.

## 10. Bus ngắn: để camera quyết định độ dài (2026-12-05)

**Lỗi:** bus shuttle dài 7,41 m bị đặt dài 9,82 m, đúng bằng mức sàn 0,9 × prior của lớp bus.

**Sửa** (`camera_size_classes = ["bus"]`):
- Khi LiDAR đo ngắn hơn mức sàn, bộ fit thử thêm box theo độ dài đo được.
- Box ngắn được giữ nếu chiếu khớp các box 2D không bị cắt ở mép ảnh tốt hơn ít nhất 0,02 IoU.
- Tracker khoá độ dài theo các frame mà camera kiểm được.

**Kết quả:** shuttle 9,82 → 7,42 m. Bus AP train 0,244 → 0,259; val không đổi. Bật cho cả truck thì ASE truck tệ đi.

## 11. Điền vật đứng yên vào frame bị sót (2026-12-06)

**Lỗi:** vật đứng yên đã bắt ở frame khác vẫn bị sót ở frame nó xa hoặc bị che (trung vị 14 điểm trong frame, 829 điểm
nếu gộp cả scene). mini_val sót 586/1674 box xe đứng yên.

**Sửa** (`static_fill.py`): track đứng yên (≥ 3 box, tâm thế giới lệch ≤ 0,3 m) được chép sang frame thiếu, khi:
- còn trong tầm của lớp;
- frame đó có ít nhất 1 điểm LiDAR trong box;
- không va chạm với box nào theo `boxes_conflict`.

**Kết quả:** mAP val 0,439 → 0,557, recall 0,632 → 0,759; mAP train 0,256 → 0,293.
- Box thêm của car và người đúng 75–80%.
- Box thêm của cone và barrier chỉ đúng 35–40%: track sai của vật đứng yên cũng bị nhân ra.

**Đã thử và bỏ:** dựng lại box trên đám điểm gộp của cả scene. ATE kém hơn, vì phần lớn xe chỉ thấy một mặt.

## 12. Barrier và cone: kích thước và box sai ở chân tường (2026-12-06)

**Chẩn đoán** (1143 barrier GT, mini_train):
- 53% không có box 2D nào;
- box barrier bị ép về cận dưới, vì LiDAR chỉ thấy mặt trước;
- 272/351 box sai là đế biển tên, tủ điện, vỉa hè sơn.

**Sửa:**
- `barrier_size_mode = prior`: độ dày theo prior 0,62 m.
- Luật tường của mục 9 áp thêm cho barrier và cone.

**Kết quả:** barrier AP train 0,156 → 0,220, ASE 0,583 → 0,264.

**Đã thử và bỏ:** đổi câu mô tả cho YOLO-World. Phủ thêm barrier nhưng precision 2D chỉ 14%, AP giảm.

## 13. Bộ dò 2D huấn luyện trên nuImages (2026-12-07)

**Vì sao:** 2/3 số barrier mất ngay ở 2D, và construction_vehicle có AP 0.

**Cách làm:**
- `scripts/nuimages_to_yolo.py` chuyển nhãn nuImages thành bộ YOLO bốn lớp (cone, barrier, construction_vehicle,
  trailer).
- Ảnh thuộc 8 chuyến xe của nuScenes mini bị loại khỏi dữ liệu huấn luyện. Thực tế không có ảnh nào trùng chuyến.
- `scripts/train_nuimages_det.py` huấn luyện YOLOv8s, ảnh 1280, 30 epoch trên Colab A100 (script này đã gỡ ngày
  2026-12-10; huấn luyện 2D nay dùng `scripts/colab_train_2d.py`, xem mục 23).
- Rò rỉ còn lại: cùng thành phố, có thể cùng con đường vào ngày khác. Số trên mini có thể lạc quan hơn dữ liệu VinFast.

**2D trên val nuImages** (mAP50):

| Lớp | mAP50 |
| --- | --- |
| cone | 0,919 |
| barrier | 0,847 |
| construction_vehicle | 0,671 |
| trailer | 0,414 |

**Chọn lớp theo số đo 3D:** chỉ thay **barrier và construction_vehicle** (`nuimages_conf = 0,15`).
- mini_train: mAP 0,304 → 0,361, barrier AP 0,220 → 0,605, construction_vehicle AP 0 → 0,146.
- Trailer và cone không hơn YOLO-World, nên giữ YOLO-World cho hai lớp này.

**Giấy phép:** nuImages chỉ dùng phi thương mại; trọng số `weights/nuimages_det_yolov8s.pt` cũng vậy.

## 14. Barrier: bỏ box trùng lệch hướng và hạ điểm track ngắn (2026-12-07)

**Chẩn đoán:**
- 822/1379 box barrier sai nằm trong 2 m của một barrier đã đúng, lệch hướng trung vị 27°.
- Barrier thật cạnh nhau chỉ lệch 1,7°.
- Track barrier 1–4 box chỉ 13% là thật.

**Sửa** (`clean_barrier_tracks`):
- Track barrier có `n` box giữ `sqrt(min(1, n / 5))` điểm tin cậy.
- Mỗi frame bỏ box cách một barrier đã giữ dưới 1,5 m mà trục lệch hơn 15°.

**Kết quả** (mini_train): bớt 531 box barrier, mất 21 box đúng; barrier AP 0,605 → 0,630.

**Đã thử và bỏ:** ngưỡng số điểm LiDAR. Barrier thật thường chỉ có 0–3 điểm, nên ngưỡng nào cũng bỏ khoảng 1 box đúng
cho mỗi 2 box sai.

## 15. Xe tải liền khối dài bị tách nhầm thành đầu kéo + rơ-moóc (2026-12-07)

**Lỗi** (task 56, scene-0061): xe tải thùng 10,2 m bị YOLO-World gọi là "trailer" và bị mục 8 tách đôi. Khi xe ra sau
lưng ego, box ngắn lại, tracker mở track mới với hướng trôi.

**Sửa:**
- `articulated_max_free_rays = 40`: đếm tia LiDAR xuyên qua phần rơ-moóc giả định. Quá 40 tia thì chỗ đó trống, cụm vẫn
  là một truck. Rơ-moóc thật có 0–29 tia, xe tải liền khối 31–6581 tia.
- Ghi nhớ vị trí thế giới của xe đã xác định là liền khối.
- Cổng tĩnh của tracker nới thêm nửa phần chênh độ dài giữa track và box.

**Kết quả:** scene-0061 frame 0–9 còn một track 9,8 m, lệch hướng 4°. mini_train mAP 0,364 → 0,381, trailer AP
0,652 → 0,778.

## 16. Hướng xe: bỏ lật 180° cho xe con đứng yên bằng hình dạng (2026-12-07)

**Lỗi:** 18,9% box đúng vị trí trên mini_val bị lật 180°, gần như tất cả là xe đứng yên. Xe đứng yên không có chuyển
động để biết đầu xe.

**Sửa** (`static_fill.orient_standing_tracks`, chỉ cho car):
1. Gom điểm của mọi frame trong box thế giới.
2. So chiều cao hai đầu (một phần ba ngoài cùng của dải điểm, phân vị 90).
3. Đầu nào thấp hơn quá 0,05 m là đầu xe, vì mui trước thấp hơn mui sau và cốp. Dấu hiệu này đúng 92–96% trên box GT
   của car.

**Kết quả:** lật trên mini_val 18,9% → 13,7%, car AOE 0,84 → 0,58. Khoảng 25% quyết định "quay" vẫn sai: SUV/van có
mui gần bằng nhau, hoặc xe bị che một đầu.

## 17. Hướng xe từ ảnh camera: Orient Anything, bỏ phiếu theo track (2026-12-07)

**Mô hình:** Orient Anything (Wang và cs., ICML 2025), bản nhỏ cho ảnh crop (DINOv2 ViT-S/14 + MLP).
- Giấy phép CC-BY-4.0: dùng được cả thương mại, phải ghi nguồn.
- Trọng số `weights/orient_anything_small_crop.pt`. Không có file thì bước này bị bỏ qua, có cảnh báo trong log.
- `heading_camera.py` viết lại mạng bằng PyTorch thuần. Trên CPU mất khoảng 25 ms mỗi crop.

**Độ đúng đầu/đuôi trên từng crop:**

| Lớp | Đúng |
| --- | --- |
| truck | 93% |
| car | 75% |
| motorcycle | 57% |

**Cách làm:**
- Mỗi box của track đứng yên được crop ở camera thấy rõ nhất.
- `p_front` của các box được lấy trung bình: trên 0,6 thì giữ hướng, dưới 0,4 thì quay 180°.
- Car dùng camera trước, camera không quyết được thì mới dùng hình dạng (mục 16).
- Truck, bus, trailer, construction_vehicle chỉ dùng camera.
- Motorcycle không dùng, vì `p_front` gần như luôn 0,5.

**Kết quả:**
- Lật trên mini_val 13,7% → 9,6%, NDS 0,541 → 0,571.
- Truck AOE 1,31 → 0,03.
- mini_train: lật 9,1% → 6,7%.

## 18. Người lái xe đạp / xe máy bị đánh thêm một box pedestrian (2026-12-07)

**Lỗi:** xe có người lái ra hai box, một pedestrian và một bicycle/motorcycle. Guideline (và nuScenes) tính người lái
trong box xe. Có 26 box thừa trên mini_val và 21 trên mini_train.

**Sửa** (`absorb_riders`):
- Box pedestrian có tâm trong khuôn xe hai bánh, nới 0,3 m, là người lái. Box đó bị bỏ, và nóc box xe được nâng tới
  đầu người lái.
- Track pedestrian có từ nửa số box là người lái thì bỏ cả track.

**Kết quả:** precision pedestrian val 0,841 → 0,866, recall không đổi.

**Còn lại:** người lái mà xe không có box ở frame nào vẫn bị đánh là pedestrian. Dữ liệu VinFast nhiều xe máy hơn, nên
lỗi này ở đó sẽ hay gặp hơn.

## 19. Barrier: chỉ giữ khối bê tông và khối nhựa, bỏ lưới rào / hàng rào (2026-12-07)

**Yêu cầu:** barrier chỉ gán cho khối bê tông và khối nhựa. Lưới rào, hàng rào, lan can không gán. Đây là quyết định
của nhóm, hẹp hơn guideline: guideline tính cả rào kim loại tạm.

**Nhãn tay** (199 track barrier trên mini):
- 114 khối;
- 12 lưới rào / hàng rào;
- 73 không phải barrier.

**Sửa** (`barrier_kind.drop_fence_barriers`, chạy trước static fill):
- CLIP ViT-B/32 zero-shot trên tối đa 32 crop mỗi track.
- Điểm của track là trung bình (logit nhóm hàng rào − logit nhóm khối). Trên 0,5 thì bỏ cả track.
- Không dùng cách cộng xác suất theo nhóm: nhóm có nhiều câu mô tả hơn sẽ ăn xác suất của nhóm kia.

**Kết quả** (mini_train): bỏ cả 11 track hàng rào thật, khoảng 50 box không phải barrier, và 2 track khối (một track
lẫn, một khối chụp ban đêm). Thêm khoảng 0,08 s mỗi frame.

**Còn lại:** lưới B40 và rào tôn ở Việt Nam cần kiểm lại trên dữ liệu VinFast.

## 20. Che khuất và ID track theo guideline (2026-12-08)

**Guideline 4.2:**
- Vật bị che rồi hiện lại trên cùng đường đi thì giữ `track_id`.
- Các keyframe bị che có box nội suy, cùng kích thước, bật `occluded`, tối đa 6 keyframe.
- Che lâu hơn, hoặc không chắc là cùng vật, thì kết thúc track cũ và mở track mới.
- `occluded` và `outside` không bao giờ cùng bật.

Trước khi sửa, output có 134 lỗ hổng bên trong track trên mini_val và không box nào bật `occluded`.

**Sửa** (`track_occlusion.py`, chạy sau mục 17 và trước fit mặt đất):
1. **Nối mảnh** (`stitch_track_pieces`).
   - Track được cắt thành các đoạn liền, rồi nối lại theo chi phí: sai số vị trí dự đoán + 0,3 m cho mỗi frame mất.
   - Cổng nới theo tốc độ.
   - Bỏ link mơ hồ: link tốt thứ hai không kém hơn 0,6 lần link tốt nhất.
   - Link cũ của tracker được giữ làm phương án dự phòng.
   - Track nối xong lấy kích thước của đoạn thấy rõ nhất. Đoạn xe ngược hướng được quay lại.
2. **Quy tắc che khuất** (`apply_occlusion_rule`).
   - Lỗ ≤ 6 frame: điền box nội suy trong toạ độ thế giới, bật `occluded`.
   - Tách track mới khi lỗ dài hơn 6 frame, đường đi ra ngoài tầm của lớp, đụng box khác (IoU ≥ 0,2 hoặc
     IoS ≥ 0,4), hoặc hai đầu ngược hướng nhau.
   - Box nào LiDAR vẫn thấy (≥ max(3, 0,2 × số điểm trung bình của các box thấy gần nhất)) thì tắt lại `occluded`:
     vật có đó, chỉ là bộ dò bỏ sót.

**Kết quả** (GT nuScenes, mini_val):
- lỗ trong track 134 → 0;
- box `occluded` 0 → 246;
- mAP 0,558 → 0,569, NDS 0,536 → 0,549.

Trên mini_train, 40/43 lần nối là đúng, mAP 0,381 → 0,386.

**Còn lại:** khoảng 41% track chỉ dài 1–2 frame, phần lớn là box sai của bộ dò (79/120 không có GT). Occluded có recall
thấp (0,26 trên GT guideline), vì phần lớn box occluded của GT đến từ camera nuScenes đánh giá "0–40% thấy được". LiDAR
không đo được mức này.

## 21. Xuất theo guideline: 8 class, không thuộc tính, gợi ý chuyển sang Auto QC (2026-12-08)

**Class:** 8 class của guideline: Car, Truck, Trailer, Bus, Construction_vehicle, Pedestrian, Two_wheels, Barrier.
- bicycle và motorcycle → Two_wheels.
- traffic_cone không có trong guideline, nên bị bỏ ở output. Pipeline vẫn dò cone bên trong để gỡ va chạm.
- Map nằm ở `guideline.py`. Script tạo task (`nuscenes_prepare_cvat_task.py`) tạo đúng 8 nhãn này.

**Thuộc tính:** chỉ có `occluded` / `outside` có sẵn của CVAT. Các thuộc tính cũ (`lqs_flag`, `lqs_score`,
`size_clamped`) bị bỏ.

**Gợi ý duyệt** (`prelabel_hints.py`): những gì pipeline không chắc được lưu trong `predictions.jsonl` của run, không
upload. Auto QC đọc lại và báo theo 5 loại vấn đề của guideline:

| Loại | Khi nào |
| --- | --- |
| UNCERTAIN_CLASS | độ tin cậy nằm ở 15% thấp nhất của job |
| LOW_VISIBILITY | track có tối đa dưới 10 điểm, hoặc kích thước bị kẹp ở biên |
| ATTRIBUTE_CHECK | mỗi đoạn box nội suy (`occluded`) |
| UNCERTAIN_TRACK | chỗ nối mảnh, hoặc chỗ tách vì không chắc |
| UNCERTAIN_SCOPE | không có gợi ý; chỉ luật QC dùng (gần ranh giới tầm, quá ít điểm) |

Các luật của Auto QC xếp theo 5 tiêu chí của reviewer. Xem README, mục Auto QC.

## 22. Frustum không cần huấn luyện: FGR + SLF (2026-12-09)

**Vì sao:** sau §6, chỗ mất chính là vật có ít điểm trong frustum và box không khít với mask 2D.

**Cách làm** (`frustum_geometry.py`, nối vào `nuscenes_pipeline.py` và `frustum_cluster.py`):
- **C1 — Adaptive frustum grow** (SLF, ECCV 2024): cụm thưa hoặc bị cắt ở mép frustum được nới ra theo điểm lân cận
  (`enable_adaptive_frustum_grow`, 7 lớp xe).
- **C2 — FGR stage II** (ICRA 2021): đề xuất box từ tia camera (`enable_fgr_ray_proposal`).
- **C3 — C1 + Mask Dice có xét che khuất + phạt tia phía trước** (`enable_occlusion_mask_dice`, 5 lớp xe,
  `occlusion_mask_dice_blend` 0,5, `front_ray_weight` 0,35).

**Kết quả:**
- C1 và C2 không có JSON lưu riêng.
- C2 (FGR) làm mini_train mAP −1,34%, NDS −1,47% → tắt. Kiểm lại với box YOLO26x-seg (§23), vẫn tắt.
- C3, trước hậu xử lý chuỗi: mini_val mAP / NDS 0,4347 / 0,4610; mini_train 0,3650 / 0,4256. Đây là code 3D của
  "Baseline C3" trong các báo cáo N1-01B (EXPERIMENT_LOG C.2–C.3).

## 23. 2D thống nhất 10 lớp (YOLO26-seg) và tune lại 3D (2026-12-10)

**Vì sao:** luồng 2D cũ ghép 3 model (YOLOv8s-seg cho lớp COCO, YOLO-World cho cone / barrier / trailer /
construction_vehicle, YOLOv8s nuImages 4 lớp) nên dễ vỡ, và mask chỉ có cho lớp COCO.

**Cách làm:**
- Huấn luyện YOLO26x-seg và YOLO26m-seg 10 lớp trên toàn bộ nuImages (loại các chuyến xe của nuScenes-mini) bằng
  `scripts/colab_train_2d.py` (Colab A100). Box mAP50 0,7895 (x) / 0,7657 (m). Xem EXPERIMENT_LOG C.1.
- GPU bridge HTTP để sidecar CPU gửi cả task sang GPU (Colab, Mac MPS, server CUDA), có fallback CPU (ONNX).
- Tune 3D trên mini_train cho xác suất của YOLO26x-seg: `conf_thresholds` mới, `use_mask_classes` 6 → 9 lớp,
  `camera_heading_classes` thêm motorcycle và bicycle (EXPERIMENT_LOG C.4).

**Kết quả** (Pilot so với Baseline C3, Bảng 1 `nuScenes` thuần):
- mini_val: mAP 0,5469 → 0,6206, NDS 0,5757 → 0,6142, R@IoU0.5 0,401 → 0,406; IoU 3D 0,489 → 0,472 và Yaw
  31,5° → 33,2° vì bắt thêm nhiều người đi bộ, xe máy, cọc tiêu khó.
- mini_train: mAP 0,3916 → 0,4898, NDS 0,4423 → 0,5144.
- Motorcycle lật trên mini_val 49,5% → 36,7% nhờ hướng từ camera.

**Đã thử và bỏ:** ảnh 1600 px (mAP val −0,040), SAM 2.1b ghi đè mask (chậm ~3×, hướng kém hơn), RT-DETR-x (huấn
luyện không ổn định, không có mask).

**Còn lại:** track gấp ~2× GT (ID switch 154 val / 353 train), kích thước trong dung sai ~8%, xe máy lật ~37%,
construction_vehicle lật ~73% (train). Thứ tự đợt sau: vỡ track → lật 180° xe hai bánh và construction_vehicle →
gom điểm nhiều frame để lấy kích thước.


## 24. Hướng track đứng yên: phiếu camera có trọng số (2026-12-10)

- `orient_standing_tracks` lấy trung bình p_front của Orient Anything có trọng số theo độ chắc |p − 0,5|
  (`camera_heading_weighted`). Tiền xử lý DINOv2 cắt hình vuông giữa crop: ảnh nhìn ngang một xe dài mất hai đầu
  xe, cho phiếu gần 0,5 hoặc sai. Ảnh nhìn từ đầu / đuôi xe giữ đủ xe và cho phiếu chắc. Trung bình thường để
  nhiều phiếu ngang lấn át các phiếu này.
- Ngưỡng "đứng yên" cho bước hướng là `heading_standing_spread_m` 0,6 m (fill vẫn dùng 0,3 m), để xe đỗ có tâm
  dao động 0,3–0,6 m cũng được bỏ phiếu.
- Đã thử và bỏ: crop vuông (thêm ngữ cảnh hoặc viền xám), trung vị, đa số phiếu, margin khác 0,1, bỏ
  construction_vehicle khỏi camera. Số liệu: [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md), Phần F.
- **2026-12-12:** `heading_standing_quantile` là tỉ lệ hộp phải nằm trong mức 0,6 m đó. Mặc định 1,0 (mọi hộp, như cũ); 0,5 (trung vị) giữ được
  xe đỗ có một hai frame đặt lệch. Bật (0,5) từ 2026-12-13. Số liệu: EXPERIMENT_LOG, K.11.
- Xe máy đỗ vẫn lật (val 36,7%): Orient Anything cho ~0,5 với mọi crop xe máy, nên chưa có nguồn hướng nào cho chúng.

## 25. Sàn kích thước theo prior trên box cuối (2026-12-10)

- Bộ fit từng frame giữ L, W tối thiểu 0,9 × prior và H tối thiểu 0,85 × prior; ba phần tư box xe con dừng ở đúng
  mức đó và tracker giữ nguyên (khoá kích thước bằng trung vị các frame).
- `size_floor.floor_box_sizes` là bước cuối của chuỗi: box nhỏ hơn `size_floor_factors × prior` được nới ra, tâm BEV
  giữ nguyên, H tăng lên trên (giữ đáy), trừ class trong `size_floor_centre_classes` khi đáy chưa được fit ground.
- Đặt ở cuối để không đổi NMS, tracker, phiếu hướng, nối mảnh và che khuất: nâng sàn ngay trong bộ fit làm mAP giảm,
  ở bước khoá kích thước làm lật tăng, ngay sau bước hướng làm IDSW Bảng 2 tăng. Số liệu:
  [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md), Phần G.

**Cập nhật 2026-12-12:** với `FrustumPointNetLite`, xe con chỉ còn sàn L (`[1.0, 0, 0]`), vì sàn W / H làm hỏng size model dự
đoán. `prior_size_classes` (`vf_guideline`: barrier) gán thẳng prior. Bước này giữ roll / pitch của mặt đường.

## 26. Tối ưu nhánh `nuScenes` thuần (`nuscenes_native_overrides`, 2026-12-10)

**Vì sao:** nhánh `nuscenes_native` trước đây chỉ tắt 4 luật VF (CLIP barrier, gộp rider, nội suy che khuất, fit
ground) nhưng dùng nguyên bộ tham số đã tune cho `vf_guideline`, khiến nhiều điểm yếu của Bảng 1 chuẩn nuScenes chưa
được xử lý (thiếu neo LiDAR cho vật 1–6 điểm, barrier đè construction_vehicle, không hạ đáy mặt đất phẳng, confidence
chưa hiệu chuẩn theo độ dài track).

**Cách làm** (cô lập hoàn toàn qua `nuscenes_native_overrides` trong `nuscenes_tuned_config.json`, nạp bằng
`load_tuned_config(guideline_profile="nuscenes_native")`, nối đồng bộ vào `adapter.py`, `nuscenes_tune_eval.py`,
`eval_n1_01b_report.py`; nhánh `vf_guideline` giữ nguyên 100%, `Δ = 0.000`):
- **Tiền xử lý & 3D từng frame (`nuscenes_pipeline.py`):** thêm `traffic_cone` vào `use_mask_classes` (10/10 class);
  giới hạn nhánh ép chiều dài `dense_large` 14,5 m cho `[truck, bus, trailer]` (bỏ `construction_vehicle`); thêm bước
  6b `_sparse_lidar_anchor_fallback` neo các detection 2D có 1–6 điểm LiDAR trực tiếp vào độ sâu LiDAR thật với bù bán
  kính hướng tia trước khi rơi về monocular.
- **Tracker (`nuscenes_tracker.py`):** `tracker_move_lookahead_frames = 3` kèm kiểm tra 3 trạng thái
  (`_step_confirm_status` / `_step_confirmed_multi`: `+1` xác nhận, `−1` bác bỏ dừng ngay khi có xe đứng yên tại chỗ,
  `0` thiếu box mới xét bước tiếp theo) để nối xe đạp / ô tô chạy bị rớt frame mà không gộp hàng xe đỗ.
- **Hậu xử lý chuỗi (`sequence_postprocess.py`):** giải xung đột bất đối xứng (`asymmetric_overlap_resolution=True`),
  bỏ sàn `track_min_mean_conf` cho `bicycle` / `bus`, gộp người lái đúng khung `absorb_riders(margin_m=0.0)`, fit mặt
  đất phẳng không nghiêng (`fit_ground=True, fit_ground_tilt=False` giữ `pitch=roll=0`), dịch tâm tia `barrier`
  `+0.10 m` (`shift_boxes_radially`), mở rộng sàn kích thước 9 class (`size_floor_factors`), và hiệu chuẩn confidence
  theo độ dài track / điểm LiDAR (`calibrate_track_confidence`).

**Kết quả** (chính thức `eval_n1_01b_report.py`, Bảng 1 `nuScenes` 10 class, so với Pilot + Q3 + Q2):
- `mini_val` (held-out): mAP **0,6206 → 0,6915 (+0,0709)**, NDS_proxy **0,6176 → 0,6402 (+0,0226)**, IoU 3D mean /
  median **0,489 / 0,513 → 0,532 / 0,585**, R@IoU0.5 **0,425 → 0,516 (+0,091)**; 7/7 class đều tăng AP và IoU 3D.
- `mini_train`: mAP **0,4898 → 0,5733 (+0,0835)**, NDS_proxy **0,5536 → 0,6041 (+0,0505)**, IoU 3D **0,495 → 0,541**,
  R@IoU0.5 **0,387 → 0,495 (+0,108)**.
- Bảng 2 (`vf_guideline`, 8 class): giữ nguyên tuyệt đối `Δ = 0.000` ở cả hai split. Chi tiết:
  [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md), Phần H.

## 27. Tinh chỉnh quỹ đạo L-BFGS-B đạo hàm giải tích (Paper A) & Convex Hull / WYSIWYG (Paper B1/B2) (2026-12-11)

**Vì sao:** sau bước tracking và bỏ phiếu hướng tĩnh, các xe thùng lớn (`truck`, `bus`, `trailer`) di chuyển qua nhiều
góc nhìn vẫn có sai số tâm và góc yaw nhỏ do fit độc lập từng frame rồi chỉ làm mượt tuyến tính RTS (làm phẳng góc cua
và không tận dụng lại hình học mặt L nhìn thấy của toàn chuỗi); ở công cụ tương tác `Snap` (thuần LiDAR, không có mask
2D), L-Shape `variance` và neo mặt nhìn thấy vẫn có thể bị nhiễu bởi điểm mái/nội thất hoặc bị phình vào vùng không gian
trống phía sau xe.

**Cách làm (4 mô-đun thuần CPU, có cờ bật/tắt đầy đủ, đo cô lập từng bước trên `mini_train` trước khi chốt):**
- **Paper A (`app/modules/lidar_3d/joint_track_refiner.py`, `joint_refiner_config_from_pipeline`, chạy sau
  `orient_standing_tracks` và trước `occlusion_rule`/`fit_ground_sequence` trong cả `adapter.py` và
  `nuscenes_tune_eval.py`):** tối ưu L-BFGS-B đạo hàm giải tích (`scipy.optimize.check_grad < 1e-4`) trên hệ tọa độ thế
  giới gồm Visible-L Closeness (Pseudo-Huber đơn vị độ dốc trên vỏ ngoài nhìn thấy), Enclosure, **CTRV Kinematic
  Smoothness** (triệt tiêu trượt ngang + mượt vận tốc tiến + mượt tốc độ quay, bằng 0 tuyệt đối trên cả đường thẳng lẫn
  đường cong tròn), Kinematic Alignment và cổng kiểm chứng WYSIWYG free-space. Ablation chỉ ra nhóm xe thùng phẳng đang
  di chuyển `["truck", "bus", "trailer"]` (`optimize_moving=true, optimize_static=false, optimize_size=false`) thắng
  sạch cả 2 bảng, còn `car`/`motorcycle`/`bicycle`/`construction_vehicle` và tối ưu `(l, w)` gây tụt nên loại khỏi danh
  sách bật. Bật chung cho cả `vf_guideline` và `nuscenes_native` trong `nuscenes_tuned_config.json`.
- **Paper B1 (`pose_frustum/box_fitting/l_shape_fitter.py`, `estimate_yaw_min_occlusion`) & Paper B2
  (`app/modules/lidar_3d/frustum_geometry.py`, `FrameRayIndex`, `free_space_ray_penalty`):** trong Auto-Label (đã có
  Mask Dice 6 cam + SLF front-ray), cả B1 lẫn B2 đều kéo tụt `mAP`/`NDS` nên giữ `OFF` (`lshape_criterion="variance"`,
  `free_space_ray_weight=0.0`). Ngược lại, trong công cụ tương tác thuần LiDAR `Snap` (với `FrameCloud.memo` cache chỉ
  mục tia O(1)/frame): `SnapConfig` bật `yaw_criterion="min_occlusion", free_space_weight=0.35` cho `Snap this frame`,
  còn `snap_sequence` dùng `SnapConfig(yaw_criterion="variance", free_space_weight=0.35)` (và giữ `use_joint_lbfgs=False`).
- **Bước 3 (`app/modules/lidar_3d/track_math.py`, `cubic_hermite_xy_yaw`):** nối sẵn cờ `enable_hermite_interp` vào
  tracker và `OcclusionConfig.use_hermite`, giữ `OFF` mặc định vì trên 1-sweep tốc độ đầu cuối nhiễu làm giảm nhẹ
  `mAP` (`−0,0006`) và tăng nhẹ `IDSW` (`+3`).

**Kết quả chính thức (`eval_n1_01b_report.py` & `Snap`, so với §26 `nuScenes Native v2`):**
- Held-out `mini_val`: Bảng 1 `mAP` **0,6915 → 0,7003 (+0,0088)**, `NDS_proxy` **0,6402 → 0,6495 (+0,0093)**, `mATE`
  **0,388 → 0,359 m** (riêng `bus`: `AP 0,638 → 0,700`, `IoU 3D 0,777 → 0,820`, `ATE −20,2 cm`); Bảng 2 (`vf_guideline`)
  `mAP` **0,7177 → 0,7287 (+0,0110)**, `IDSW 154` giữ nguyên.
- `mini_train`: Bảng 1 `mAP` **0,5733 → 0,5781 (+0,0048)**, `NDS_proxy` **0,6041 → 0,6084 (+0,0043)**, `mATE`
  **0,359 → 0,349 m**; Bảng 2 `mAP` **0,5070 → 0,5121 (+0,0051)**, `R@0.5` **0,463 → 0,465**, `IDSW` **353 → 351**.
- Held-out `mini_val` `Snap`: `Snap this frame` `<0,3 m` **52,2% → 54,0% (+1,8%)**, `BEV_IoU` **0,624 → 0,630**, `AOE`
  **6,18° → 5,81°**; `Snap the sequence` `<0,3 m` **70,8% → 71,5% (+0,7%)**, `BEV_IoU` **0,654 → 0,655**. Chi tiết toàn
  bộ bảng ablation: [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md), Phần I.

## 28. Gói C: `FrustumPointNetLite` (7 class đơn cam) + `LetterboxHeading2DNet` (`ConvNeXt-Tiny`) (2026-12-11)

**Vì sao:** sau §27, nhánh hình học 1-sweep đã chạm trần ở 3 điểm nghẽn cố hữu: (1) tâm và kích thước của vật nhỏ/thưa
điểm (`pedestrian`, `motorcycle`, `bicycle`, `traffic_cone`, `construction_vehicle`, xe con xa) chỉ thấy một mặt LiDAR;
(2) `Orient Anything` crop vuông giữa 224×224 cắt cụt đầu/đuôi xe dài và xe máy đỗ (`scene-0916` lật 36–51%); (3) vẫn
cần giữ đúng kiến trúc frustum 2D→3D của đề tài `N1-01B` và chạy nhẹ trên CPU ONNX Docker không cần GPU.

**Cách làm (huấn luyện trên toàn bộ 10/10 blob `nuScenes v1.0-trainval`, loại cứng `MINI_VAL_SCENES` khỏi cả train & val):**
- **Trụ 1 (`app/modules/lidar_3d/frustum_pointnet.py`, `weights/frustum_pointnet_lite.onnx`, 5,2 MB CPU ONNX, ~25 ms/30 box):**
  mạng 3 giai đoạn (3D Instance Seg → Light T-Net → Amodal 3D Box + 12-bin Heading + 3D IoU confidence) nhận 128 điểm
  trong frustum chuẩn hóa theo tia camera + `z_above_ground`. Tích hợp ở bước 2c trong `nuscenes_pipeline.py`
  (`enable_frustum_pointnet=true`, `mode="replace"`, `min_pts=2`, `min_iou=0.18`, `iou_blend=0.35`, `use_mask=false`) cho
  **7 class đơn cam** (`car`, `construction_vehicle`, `pedestrian`, `motorcycle`, `bicycle`, `traffic_cone`, `barrier`),
  kèm **mở rộng hình bao 2D→3D theo class** (`frustum_pointnet_box_expand`, khắc phục độ hẹp 15–55% giữa bbox pixel
  YOLO26x và hình bao chiếu 3D lúc train) và giữ nguyên `truck`, `bus`, `trailer` trên nhánh 360° LiDAR-first + tách đầu
  kéo `_split_articulated` + Paper A L-BFGS. Đồng thời đặt `barrier_radial_shift_m = 0.0` (vì FPN đã dự đoán tâm amodal)
  và giữ `_extract_global_vehicle_components` chỉ dùng `ground_z_batch` khi `ground_mode == "field"`.
- **Trụ 2 (`app/modules/lidar_3d/heading_2d_model.py`, `heading_camera.py`, `weights/heading_2d_letterbox.onnx`, 107 MB `ConvNeXt-Tiny`, ~14 ms/crop CPU):**
  thay `Orient Anything` bằng crop letterbox 160×160 giữ nguyên tỷ lệ khung hình, dự đoán phân bố góc nhìn 36-bin +
  `(sin, cos)`, tự động chọn khi `camera_heading_backend="auto"` (thiếu file thì tự lùi về `orient_anything_small_crop.pt`).

**Kết quả chính thức (`eval_n1_01b_report.py`, bật chung cả 2 profile, so với §27 Paper A/B):**
- Held-out `mini_val` (zero data leakage):
  - Bảng 1 (`nuScenes` 10 class): `mAP` **0,7003 → 0,7609 (+0,0606)**, `NDS_proxy` **0,6495 → 0,7481 (+0,0986)**, `IoU 3D`
    **0,533 / 0,585 → 0,563 / 0,595**, `R@0.50` **0,517 → 0,592 (+0,075)**, `mATE` **0,359 → 0,271 m**, `Yaw` **34,36° → 20,13°**, `Flip` **10,0% → 4,7%**.
  - Bảng 2 (`vf_guideline` 8 class): `mAP` **0,7287 → 0,7695 (+0,0408)**, `IoU 3D` **0,535 / 0,588 → 0,566 / 0,603**,
    `R@0.50` **0,515 → 0,604 (+0,089)**, `Yaw` **32,41° → 21,26°**, `Flip` **9,0% → 5,3%**, `IDSW` **154 → 114 (−26%)**.
- `mini_train`: Bảng 1 `mAP` **0,5781 → 0,6338**, `NDS_proxy` **0,6084 → 0,6930**, `R@0.50` **0,495 → 0,596**, `Flip`
  **4,5% → 1,7%**; Bảng 2 `mAP` **0,5121 → 0,5602**, `R@0.50` **0,465 → 0,570**, `IDSW` **351 → 260**. Chi tiết toàn bộ
  số liệu huấn luyện và ablation: [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md), Phần J.
