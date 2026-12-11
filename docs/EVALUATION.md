# Báo cáo chấm điểm

Mọi số trong tài liệu này được chấm trên **GT nuScenes v1.0-mini viết lại theo guideline gán nhãn**
(`3D_Cuboid_Annotation_Guideline_V1`). Lần chấm ngày 2026-12-08 dùng:

- code trong working tree, từ nhánh `main` (`d1d90d7`) cộng các thay đổi chưa commit;
- cấu hình đã tune;
- cache phát hiện 2D đúng phiên bản bộ dò hiện tại.

Pipeline 3D được chạy lại từ đầu, kèm toàn bộ chuỗi dọn của adapter, đúng như khi upload lên CVAT.

- mini_val = scene-0103, scene-0916: 81 frame. Không dùng để chọn tham số.
- mini_train = 8 scene còn lại: 323 frame. Dùng để chọn tham số, nên số lạc quan hơn.

Số đo trên GT nuScenes gốc trước ngày 2026-12-08 chỉ còn trong [TRACKING.md](TRACKING.md), ở dạng so sánh trước/sau
của từng lần sửa.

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

## 2. Auto label theo 5 tiêu chí reviewer

Lệnh: `python scripts/guideline_gt_eval.py --stage score --split mini_val` (và `mini_train`). Code:
`guideline_eval.py`. Box dự đoán khớp với box GT cùng class khi tâm cách nhau dưới 2 m, ghép tham lam theo độ tin cậy.
AP tính bằng bộ chấm của nuScenes.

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

Theo class:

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

**Đọc số này thế nào:**
- **mini_val cao hơn mini_train** vì hai scene val ban ngày, nhiều xe con đỗ. mini_train có 3 scene ban đêm (1077,
  1094, 1100), dốc (0553), nhiều xe tải, bus và barrier.
- **Kích thước trong dung sai chỉ khoảng 9%.** Tiêu chí này chặt: cả dài, rộng, cao phải lệch GT dưới 5% (xe) hoặc 10%
  (khác). Auto label lấy kích thước từ phần LiDAR thấy được và prior của class. Kích thước giữ đều trong track (0,3%
  đổi quá 5%), nhưng lệch GT. Đây là chỗ người duyệt phải sửa nhiều nhất.
- **Two_wheels trên mini_train yếu** (recall 0,27): xe đạp đỗ thành cụm và xe máy ban đêm.
- **`occluded` recall thấp:** 2/3 box `occluded` của GT đến từ đánh giá camera "thấy 0–40%", mà LiDAR không đo được.
  Auto label chỉ bật `occluded` cho box nội suy khi vật mất khỏi LiDAR.
- **Đổi ID:** còn nhiều track 1–2 frame. Phần lớn là box sai của bộ dò, không phải vật thật bị cắt.
- Bộ chấm đếm 33 (val) và 832 (train) box cone trong output nội bộ của pipeline. Adapter bỏ các box này trước khi
  upload, và chúng không được tính vào precision.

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

**Đọc track như CVAT hiển thị (2026-12-10, chưa đo lại).** Trước đây QC chỉ xét keyframe của track. Nay QC đọc cả các box
CVAT nội suy giữa hai keyframe (`app/cvat/track_interpolation.py`, giống cvat-core): luật nổi/chìm, `occluded_check` /
`sparse` và luật trùng xét cả các box này, mỗi đoạn giữa hai keyframe báo nhiều nhất một lỗi cho mỗi luật; các luật khác
vẫn chỉ xét keyframe. Luật mới `open_track`: keyframe cuối của track không bật outside thì CVAT giữ nguyên box đó tới
frame cuối của job. Luật báo một lần ở frame ngay sau keyframe cuối, mức POOR khi LiDAR không còn thấy vật trong box ở
ít nhất nửa số frame đó. Các bảng trên đo trước thay đổi này. Với job mà track có keyframe ở mọi frame thì không có box
nội suy, nên chỉ `open_track` có thể làm số thay đổi (nếu có track kết thúc mà không bật outside).

**Đếm theo vật, và ngưỡng kích thước của người đi bộ (2026-12-11, chưa đo lại).** Danh sách Auto QC và số "N to check"
giờ đếm theo vật (track hoặc shape): một track lệch kích thước ở 6 frame là một dòng, các lỗi của một vật thuộc nhiều luật
cũng gộp vào một dòng; `by_rule` vẫn đếm từng lỗi. `track_size` của người đi bộ: chiều dài và rộng chỉ báo khi lệch quá
10% và quá 8 cm (lấy mức lớn hơn), vì hai chiều này đổi theo bước chân và tay; chiều cao vẫn khóa 5%. Số false alarm của
`track_size` ở các bảng trên đo trước thay đổi này. Lỗi kích thước mà `qc_tune.py` chèn vào (dài ×0.45–0.65 hoặc
×1.6–2.1) vượt xa ngưỡng mới, nên recall không đổi.

## 5. Lịch sử, trên GT nuScenes gốc

Các mốc chính của auto label trên mini_val, đo trên GT nuScenes gốc (10 class, có cone), để thấy hướng đi. Chi tiết
từng lần sửa ở [TRACKING.md](TRACKING.md).

| Ngày | Thay đổi | mAP | NDS | Lật 180° |
| --- | --- | --- | --- | --- |
| 02/12 | Bản tune đầu tiên | 0,403 | 0,416 | |
| 04/12 | Tracking "đứng yên trước", dọn cuối chuỗi (mục 2, 4) | 0,443 | 0,453 | 41,7% (xe) |
| 05/12 | Sửa luật làn, mask, reproj 0,5 (mục 7) | 0,440 | 0,467 | 20,9% (xe) |
| 06/12 | Điền vật đứng yên (mục 11) | 0,557 | 0,535 | |
| 07/12 | Hướng xe từ hình dạng và camera (mục 16, 17) | 0,557 | 0,571 | 9,6% (mọi box) |
| 08/12 | Che khuất và nối mảnh theo guideline (mục 20) | 0,558 → 0,569 | 0,536 → 0,549* | |

\* Đo trong một lần chạy riêng, trước và sau khi sửa. NDS trước khi sửa của lần chạy này là 0,536, khác dòng 07/12,
nên không so thẳng hai dòng này với nhau. Từ 08/12, thước đo chính là 5 tiêu chí ở mục 2, không còn là NDS.

**Đã thử và bỏ, không nằm trong mục nào của TRACKING.md:** hướng người đi bộ "rút gọn" (`vru_heading_mode=simplified`,
pose chỉ chọn một trong 8 hướng). Tỉ lệ lật người + xe hai bánh trên mini_val là 21,7%, so với 17,3% của bản đầy đủ,
nên `full` vẫn là mặc định.
