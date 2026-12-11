# Kịch bản demo và cách đo

Tài liệu cho buổi trình bày. Phần demo đi qua một vòng **dựng → duyệt → soát → nộp** trong CVAT. Phần đo lấy các số
mentor yêu cầu:

- giây mỗi cuboid;
- tỉ lệ chấp nhận không sửa;
- điểm theo 5 tiêu chí reviewer của guideline;
- độ chính xác của Auto QC.

Điểm hiện tại nằm ở [EVALUATION.md](EVALUATION.md).

## Chuẩn bị

- CVAT đã deploy bằng `./cvat-ui-integration/build-and-deploy.sh` (có Auto Label, review tools, VinFast tools, theme).
  Kiểm tra bằng `curl -s http://localhost:8080/autolabel/api/health`.
- Sau khi sửa code Python, khởi động lại sidecar (`docker restart cvat_autolabel`) để code mới có hiệu lực. Sau khi
  sửa `.env`, chạy lại `./cvat-ui-integration/build-and-deploy.sh --backend-only --dev` (`docker restart` không nạp lại
  `.env`).
- Chọn preset 2D trong `.env` ([DEPLOYMENT.md](DEPLOYMENT.md)): mặc định YOLO26m-seg ONNX trên CPU (~15 phút cho 40
  frame); muốn giống Pilot và nhanh thì bật GPU bridge (YOLO26x-seg).
- Máy chạy demo nên có `orient_anything_small_crop.pt` trong `weights/`: thiếu thì auto label vẫn chạy nhưng xe đứng
  yên lật hướng nhiều hơn. Kiểm tra bằng
  `curl -s http://localhost:8080/autolabel/api/health` (trường `optional_weights`); dashboard cũng cảnh báo trước khi chạy.
- Hỗ trợ cả 2 cách tạo task CVAT 3D:
  - Tạo sẵn bằng `scripts/nuscenes_prepare_cvat_task.py --create-task` (nhúng `# NUSCENES_*` trong `.pcd`, hoặc dùng thêm `--plain-pcd --include-calib nuscenes_meta` để tạo ZIP `.pcd` thuần).
  - Hoặc tạo task thủ công trên CVAT từ file ZIP bình thường (`.pcd` thuần không sửa header + `related_images/` + thư mục `calib/*.json`, bộ JSON `v1.0-mini/*.json`, hoặc sidecar `.jpg.json` chuẩn CVAT/Supervisely): backend tự đọc trực tiếp từ `cvat_data` (chỉ đọc), nên Auto-label, chiếu hộp 3D→2D, Best-View Camera, Global Map và toàn bộ Mi-CVAT tools đều chạy bình thường.
  - Với task `.pcd` thuần không có ảnh camera/calib: toàn bộ tool LiDAR (Fit ground, Snap, Track, CheckID, Global Map) vẫn chạy mượt bằng `identity` / ước lượng ego-motion ICP.
- Ngay trong drawer **Auto Label**, có thể chọn trực tiếp chuẩn **Annotation guideline** trên cùng 1 task: `VF Guideline (mô phỏng)` (8 class, pitch/roll theo đường) hoặc `nuScenes standard` (đủ 10 class gồm `traffic_cone`, hộp đứng thẳng `pitch=roll=0`).
- Project **12 "nuScenes-mini — guideline GT"** (task 80–89) chứa GT đã viết lại theo guideline cho cả 10 scene. Dùng
  project này để xem một bản gán nhãn đúng guideline trông thế nào, và để so với prelabel.
  - Task 80–81 là mini_val, task 82–89 là mini_train.
  - GT nằm ở nguồn `manual`, nên nếu chạy Auto Label lên các task này, box mới sẽ nằm chồng lên GT. Muốn demo dựng
    tự động thì tạo task mới.

## Kịch bản demo (khoảng 6 phút)

1. **Vấn đề (1 phút).** Mở một frame trống và vẽ tay một cuboid cho một chiếc xe: kéo hộp, chỉnh ở 3 view
   Top / Side / Front, mở từng ảnh camera để xác nhận class. Bấm giờ để người xem thấy vì sao chậm.
2. **Dựng tự động (1 phút).** Bấm **Auto Label** trên header → chọn task → *Start Auto-Labeling* →
   *Upload to Original CVAT Task* → *Reload CVAT*.
   - Prelabel xuất hiện cho cả chuỗi frame, có track và đúng 8 class của guideline.
   - Vật bị che tối đa 6 frame giữ ID, box nội suy có `occluded` bật.
3. **Duyệt (2 phút).** Bấm vào một chiếc truck: các camera thấy nó tự dồn lên đầu ("best view"), hộp được chiếu lên
   ảnh để đối chiếu. Sửa nhanh một hộp sai bằng tool Auto ▸ (Snap, Fit ground, Snap the sequence), chấp nhận các hộp
   đúng. Thời gian duyệt được ghi tự động.
4. **Soát (1 phút).** Mở lại Auto Label → **Auto QC** → *Run Auto QC*.
   - Lỗi xếp POOR trước. Mỗi lỗi ghi tiêu chí reviewer (Taxonomy & Completeness, Cuboid Accuracy, Heading & Yaw, Size
     Consistency, Track ID & Interpolation; hiện khi rê chuột) và loại vấn đề của guideline (UNCERTAIN_CLASS,
     LOW_VISIBILITY…).
   - Mục "Check first" là prelabel chưa ai sửa mà pipeline không chắc.
   - Bấm một lỗi: CVAT nhảy tới đúng frame và chọn sẵn hộp.
   - Thẻ **QC overview** đếm lỗi theo 5 tiêu chí, cộng số cặp CheckID nghi đổi ID.
5. **Kết quả (1 phút).** Mục **Review timing** cho giây mỗi hộp và tỉ lệ chấp nhận không sửa, tách prelabel
   (`auto`) với hộp vẽ tay (`manual`). Đặt cạnh số vẽ tay ở bước 1 và bảng điểm trong
   [EVALUATION.md](EVALUATION.md).

## Đo baseline vẽ tay so với duyệt prelabel

- 3–5 người, cùng 2 scene (khoảng 10 frame mỗi scene). Mỗi người làm một scene bằng vẽ tay, scene còn lại bằng duyệt
  prelabel. Đổi chéo giữa các người để triệt tiêu chênh lệch giữa hai scene.
- Mỗi người đăng nhập bằng tài khoản riêng, để log thời gian tách theo người (`by_user`).
- Sau phiên đo: dashboard mục Review timing → *Download CSV*, hoặc
  `curl http://localhost:8080/autolabel/api/review-log/<job_id>/summary`.
- **Giới hạn cần nói rõ:**
  - Log tính thời gian từ lúc hộp đã tồn tại và được chọn. Thời gian kéo vẽ trước khi hộp xuất hiện không được tính,
    nên bấm giờ thêm cho toàn phiên (tổng thời gian / số hộp) để so công bằng.
  - Hộp chỉ lướt qua (dưới 2 giây, không sửa) được tách riêng, không tính là "đã duyệt".

## Số đo chất lượng

| Câu hỏi | Lệnh | Kết quả lưu ở |
| --- | --- | --- |
| Viết lại GT nuScenes theo guideline | `python scripts/guideline_gt_eval.py --stage convert` | `datasets/nuscenes_cvat/guideline_gt/` |
| N1-01B hai bảng (nuScenes thuần / mô phỏng guideline) | `python scripts/eval_n1_01b_report.py --split mini_val --cache-dir datasets/nuscenes_cvat/cache/det2d_yolo26x_seg_1280 --cache-only` | `datasets/nuscenes_cvat/eval/n1_01b_report_<split>.md` |
| Prelabel đạt bao nhiêu theo 5 tiêu chí | `python scripts/guideline_gt_eval.py --stage score --split mini_val` (và `mini_train`) | `datasets/nuscenes_cvat/eval/guideline_score_<split>.md` |
| Tool VinFast sửa được bao nhiêu | `python scripts/eval_tools.py {ground,snap,track,checkid,checkid-real} --gt guideline` | `--json <file>` |
| Auto QC bắt được bao nhiêu lỗi | `python scripts/qc_tune.py --job-id <id>` (job có GT, ví dụ job 73 / 74) | `--json <file>` |

Cần bộ nuScenes v1.0-mini tại `datasets/nuscenes` (`https://www.nuscenes.org/data/v1.0-mini.tgz`, 4,2 GB, giấy phép
CC BY-NC-SA 4.0, chỉ dùng phi thương mại).
