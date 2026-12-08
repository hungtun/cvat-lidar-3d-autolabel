# Pipeline auto label: gộp hộp, tracking và các lần sửa lỗi

Tài liệu này mô tả các bước nằm giữa "fit hộp trong từng frame" và "ghi prelabel vào CVAT", rồi ghi lại từng lần
sửa lỗi sau đó. Mỗi lần sửa có ba phần: lỗi gì, sửa thế nào, được bao nhiêu.

- Mục 1–5: các bước của pipeline. Code nằm ở `nuscenes_tracker.py`, `track_anchor_refiner.py` và
  `sequence_postprocess.py`.
- Mục 6–21: các lần sửa, theo thứ tự thời gian. Code trỏ tới tài liệu này bằng số mục, nên số mục được giữ nguyên.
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
- `scripts/train_nuimages_det.py` huấn luyện YOLOv8s, ảnh 1280, 30 epoch trên Colab A100.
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
