# Kế hoạch triển khai: Chọn Dual Guideline (`nuScenes` / `VF`) & Hỗ trợ Task CVAT ZIP Thủ Công (Không cần sửa `.pcd`)

- **Ngày lập:** 2026-12-10
- **Phạm vi:** `cvat-lidar-3d-autolabel` (Backend `cvat_autolabel` + Mi-CVAT Tools + CVAT UI integration)
- **Mục tiêu kép:**
  1. **Dual Guideline trên cùng 1 tập dữ liệu / cùng 1 task CVAT:** Người dùng bấm chọn trực tiếp giữa **Mô phỏng VF (`vf_guideline`)** và **Chuẩn nuScenes thuần (`nuscenes_native`)** ngay trong Auto-Label Drawer, khớp 1-1 với 2 bảng chấm điểm trong `scripts/eval_n1_01b_report.py`.
  2. **Tạo task CVAT bằng ZIP thủ công từ bất kỳ bộ `nuScenes` (hoặc bộ `.pcd` + `related_images` + `calib`) nào tải trên mạng — KHÔNG cần sửa `.pcd` và KHÔNG cần bước upload calib lại lần 2:** Toàn bộ **Mi-CVAT Tools** (Fit Ground, Snap, Track, Check-ID, Global Map, Apply Full 3D Box, Best-View Camera, Chiếu 3D→2D) và **Auto-label 2D→3D Frustum** tự động đọc luôn file calib có sẵn trong file ZIP mà người dùng vừa tạo task trên CVAT!

---

## 1. Kiểm toán thực tế: Vì sao task ZIP thủ công hiện đang bị chặn?

Hiện tại, bất kỳ task 3D nào được tạo thủ công trên CVAT (nén `pointcloud/*.pcd` + `related_images/<stem>_pcd/*.jpg` từ bộ `nuScenes` tải ngoài mạng, không đi qua `scripts/nuscenes_prepare_cvat_task.py`) đều bị chặn cứng ở **4 điểm** và dính thêm **2 lỗi ẩn về tên ảnh camera**:

| # | Thành phần | Vị trí trong code hiện tại | Nguyên nhân bị chặn với ZIP thủ công |
| :-: | :--- | :--- | :--- |
| 1 | **Auto-label (2D→3D Frustum)** | `app/modules/lidar_3d/adapter.py:380-413` | `_load_nuscenes_frame_calib()` chỉ đọc `# NUSCENES_*` từ header `.pcd` hoặc `datasets/nuscenes_cvat/calib_index.json`. Thiếu là ném `ConfigurationError` và dừng hẳn. |
| 2 | **Mi-CVAT Backend Tools** (`Fit ground`, `Snap`, `Track`, `Check-ID`, `Auto QC`) | `app/modules/lidar_3d/tools/pointcloud_cache.py:110-115` | `parse_frame()` bắt buộc phải có `# NUSCENES_POSE:` trong header `.pcd` — thiếu là ném `FrameDataError` ngay cả với tool chỉ cần 1 frame LiDAR (không hề cần world pose!). Ngoài ra dòng 248 kiểm tra chunk bằng `np.allclose(single.pose, first.pose)` cũng phụ thuộc pose header. |
| 3 | **Mi-CVAT Frontend Tools** (`Global Map`, `Apply full 3D box / Sync size`) | `cvat-ui-integration/src/vf-tools/pcd.ts:24-45`, `sync-size.ts:298`, `global-map.patch:763` | Chỉ đọc `# NUSCENES_POSE:` / `# POSE:` / `# LIDAR_TO_WORLD:` từ header `.pcd`. Không có thì `pose = null` → Global Map không xếp chồng được, `Apply full 3D box (world)` báo lỗi. |
| 4 | **Chiếu hộp 3D lên ảnh 2D & Best-View Camera** | `cvat-ui-integration/point-cloud-appearance.patch:1783-1802` | Đọc trực tiếp `# NUSCENES_K_*`, `# NUSCENES_T_*`, `# NUSCENES_WH_*` từ header `.pcd`. Không có thì không vẽ được khung 3D trên ảnh camera 2D và không chọn được Best-View Camera. |
| 5 | **Bug ẩn #1: Lỗi khớp tên camera nuScenes gốc** | `app/modules/lidar_3d/adapter.py:352-355` | Vòng lặp `for cu, cname in cam_upper_map.items(): if cu in suffix:` duyệt `CAM_FRONT` **trước** `CAM_FRONT_RIGHT` / `CAM_FRONT_LEFT`! Với file ảnh giữ tên gốc `nuScenes` (vd. `n008-...__CAM_FRONT_RIGHT__153315.jpg`), `CAM_FRONT` khớp nhầm trước và ghi đè sai camera! |
| 6 | **Bug ẩn #2: Chỉ đọc `.jpg`** | `app/modules/lidar_3d/adapter.py:342` | `glob(f"{prefix}*.jpg")` bỏ qua `.png` / `.jpeg` / `.webp` nếu người dùng nén ảnh camera định dạng khác. |

### Thực tế CVAT v2.85 + số đo calibration trên `nuScenes` (làm cơ sở thiết kế)

1. **Phát hiện quan trọng từ chính `cvat_server` (`cvat/server:v2.85.0`) đang chạy:**
   - Khi người dùng tạo task trên CVAT bằng **1 file ZIP thủ công** chứa đủ `pointcloud/`, `related_images/` và các file **`calib/`** (hoặc `v1.0-mini/*.json`, hoặc sidecar `.jpg.json` chuẩn Supervisely / `cvat-image-meta`):
     - `cvat/apps/engine/media_extractors.py:606` (`self._zip_source.extractall(...)`) giải nén **TOÀN BỘ** file thường trong ZIP vào `/home/django/data/data/<data_id>/raw/` trên Docker volume **`cvat_data`** và **GIỮ NGUYÊN** các file `calib/*.json`, `v1.0-mini/*.json`, `related_images/*/*.jpg.json`, `manifest.jsonl` trên ổ đĩa!
     - Lý do duy nhất trước đây `cvat_autolabel` không đọc được file calib trong ZIP là vì nó chỉ gọi HTTP API của CVAT (chỉ trả `.pcd` và `.jpg`), chứ chưa mount volume `cvat_data`.
     - Chỉ cần thêm **1 dòng mount chỉ-đọc** `- cvat_data:/cvat_data:ro` vào `cvat-ui-integration/docker-compose.autolabel.yml` (cùng Compose project `cvat`) + lưu `data_id` từ `GET /api/tasks/{id}` (`task["data"]`) là `cvat_autolabel` **tự động đọc trực tiếp mọi file calib nằm trong ZIP mà người dùng vừa upload tạo task** — **KHÔNG cần nút upload calib lần 2 trong Auto-Label và KHÔNG cần sửa `.pcd`!**
   - Ngoài ra, CVAT v2.85 hỗ trợ sẵn định dạng chuẩn `related_image_metadata` (`manifest.jsonl` và sidecar `<img.jpg>.json` dạng `cvat-image-meta` hoặc Supervisely `meta.sensorsData.{intrinsicMatrix,extrinsicMatrix}`).
2. **Ego-pose (`T_lidar_to_global`) CÓ THỂ ước lượng tự động khi ZIP chỉ có calib camera mà không có ego-pose:**
   - Repo đã có sẵn `app/modules/lidar_3d/ego_motion.py` (`estimate_sequence_poses` — BEV correlation + ICP giữa các frame LiDAR liên tiếp).
   - Vì vậy mọi tool LiDAR đơn frame (dùng `I_4`) và đa frame / Global Map (dùng `ego_pose` trong ZIP nếu có, không thì tự tính bằng `estimate_sequence_poses`) đều chạy chính xác **100% không cần sửa `.pcd`**.
3. **Camera Calibration (`K`, `T_lidar_to_cam`) cho 2D→3D Frustum — kết quả đo chênh lệch thực tế trên `nuScenes v1.0-mini`:**
   - Đo đối chiếu toàn bộ 10 scene (xe `n008` tại Boston vs xe `n015` tại Singapore):
     - **Cùng 1 chiếc xe:** `K` trùng khít `0,00 px`, góc xoay tĩnh `T_lidar_to_cam` lệch `< 0,16°`.
     - **Khác xe (`n008` vs `n015`):** `K` lệch **`43,38 px`**, góc xoay lệch **`2,4°–2,7°`** (ở 40 m lệch chiếu ~60–90 px).
     - **Chênh lệch tịnh tiến `dt` (5–37 cm):** do thời điểm chụp camera lệch LiDAR ~20–25 ms khi xe đang chạy.
   - **Hệ quả thiết kế:** Ưu tiên tuyệt đối đọc đúng file calib có sẵn trong ZIP của người dùng (`/cvat_data/data/<data_id>/raw/`); chỉ dùng fallback `nominal_nuscenes` (`n008`/`n015`) khi ZIP thật sự không hề có bất kỳ file calib nào và người dùng chủ động bật fallback.

---

## 2. Kiến trúc tổng thể & 4 Pha triển khai

Chia thành **2 Đợt độc lập** để giảm rủi ro và có giá trị dùng ngay:
- **Đợt 1 (Backend-only — Pha 1 + Pha 2 + Pha 3, KHÔNG cần rebuild `cvat_ui`):** Mở ngay dropdown chọn 2 guideline (`vf_guideline` | `nuscenes_native`), mở khóa toàn bộ Mi-CVAT Backend Tools và Auto-label cho mọi task ZIP thủ công.
- **Đợt 2 (Frontend UI — Pha 4, rebuild `cvat_ui`):** Mở khóa nốt `Global Map`, `Apply full 3D box (world)`, `3D→2D Projection` và `Best-View Camera` cho task ZIP thủ công (tự đọc calib/pose từ backend, **không thêm bước upload calib rườm rà nào trên UI**).

---

### Pha 1 — Chọn Dual Guideline (`vf_guideline` | `nuscenes_native`) trên cùng 1 task CVAT

**Mục tiêu:** Trên cùng 1 task CVAT (ví dụ Project `#11` đã có đủ 10 nhãn `nuScenes`), người dùng chọn được chuẩn gán nhãn ngay trên Auto-Label Drawer mà không phải tách 2 codebase hay train lại model.

#### Thay đổi chi tiết
1. **`app/modules/lidar_3d/adapter.py`:**
   - Thêm `ParameterSpec` mới ngay đầu danh sách tham số của `Lidar3DDetectionAdapter`:
     - `name="guideline_profile"`, `label="Annotation Guideline Profile"`, `type="select"`, `options=["vf_guideline", "nuscenes_native"]`, `default="vf_guideline"`.
     - Mô tả rõ ràng sự khác biệt giữa 2 profile để người dùng hiểu ngay trên UI.
   - Đồng bộ hóa hành vi ở **5 điểm duy nhất** để khớp **100% 1-1** với `postprocess_scene(..., nuscenes_native=True/False)` trong `scripts/nuscenes_tune_eval.py`:

| Bước xử lý | `guideline_profile="vf_guideline"` *(mặc định)* | `guideline_profile="nuscenes_native"` |
| :--- | :---: | :---: |
| Lọc class (`_labelled`) | Chỉ giữ 8 nhóm VF (bỏ `traffic_cone`; tự map `motorcycle`/`bicycle` → `Two_wheels` nếu task dùng bộ 8 nhãn VF) | **Giữ đủ 10 class `nuScenes`** (kể cả `traffic_cone`, tách riêng `motorcycle` & `bicycle`) |
| `drop_fence_barriers` (CLIP) | **Bật** | **Tắt** (giữ mọi `barrier`) |
| `absorb_riders` | **Bật** (gộp rider vào hộp xe 2 bánh) | **Tắt** (tách riêng `pedestrian` và `motorcycle`/`bicycle`) |
| `stitch_track_pieces` + `apply_occlusion_rule` | **Bật** (nội suy che khuất `≤ 6` frame) | **Tắt** (không tạo box ở frame 0 điểm LiDAR) |
| `fit_ground_sequence` | **Bật** (theo checkbox `fit_ground`, nghiêng `pitch`/`roll`) | **Tắt** (hộp luôn đứng thẳng `pitch=0, roll=0`, bỏ qua checkbox `fit_ground` để đảm bảo đúng chuẩn nuScenes) |
| `floor_box_sizes` (`centre_classes`) | `centre_classes=()` (đã có `fit_ground`) | `centre_classes=pipeline.config.size_floor_centre_classes` |

   - Cập nhật `preflight_check`: đọc `params.get("guideline_profile", "vf_guideline")`:
     - Nếu `vf_guideline`: kiểm khớp 8 nhóm VF (như hiện tại).
     - Nếu `nuscenes_native`: kiểm khớp đủ 10 class `NUSC_DET_CLASSES` (bao gồm `traffic_cone`) và cảnh báo nhẹ nếu task chỉ có 8 nhãn VF thiếu `traffic_cone` hoặc gộp `Two_wheels`.
   - Cập nhật `predict_frame` (chế độ 1 frame) cũng tôn trọng `guideline_profile` đối với `_labelled`.
   - **Sửa ngay 2 bug ẩn trong `_nuscenes_camera_paths()`:**
     - Duyệt `NUSC_CAMERAS` sắp xếp theo **độ dài tên giảm dần** (`sorted(NUSC_CAMERAS, key=len, reverse=True)`) để `CAM_FRONT_RIGHT` / `CAM_FRONT_LEFT` / `CAM_BACK_RIGHT` / `CAM_BACK_LEFT` luôn khớp trước `CAM_FRONT` / `CAM_BACK`.
     - Glob đủ đuôi `*.jpg`, `*.jpeg`, `*.png`, `*.webp`.
2. **Hỗ trợ benchmark trực tiếp cả 2 profile:**
   - Giữ nguyên `scripts/eval_n1_01b_report.py` (vốn đã chạy 1-pass cho cả Bảng 1 `nuscenes_native` & Bảng 2 `vf_guideline`!).
   - Bổ sung kiểm tra parity unit test: đảm bảo `adapter.predict_sequence(..., guideline_profile="nuscenes_native")` gọi đúng chuỗi hậu xử lý giống `postprocess_scene(..., nuscenes_native=True)`.

---

### Pha 2 — Gỡ bỏ phụ thuộc `# NUSCENES_POSE:` cho toàn bộ Mi-CVAT Backend Tools

**Mục tiêu:** Mọi tool backend (`Fit ground` 1 frame / track, `Snap` 1 frame / track, `Track`, `Check-ID`, `Auto QC`) đều chạy mượt trên **bất kỳ task 3D `.pcd` thủ công nào**, dù file `.pcd` hoàn toàn không có dòng `# NUSCENES_POSE:`.

#### Thay đổi chi tiết
1. **`app/modules/lidar_3d/tools/pointcloud_cache.py`:**
   - Thêm trường `pose_source: str = "pcd_header"` (`"pcd_header"` | `"task_calib"` | `"ego_motion_icp"` | `"identity"`) vào `FrameCloud`.
   - Sửa `parse_frame()` để **KHÔNG ném `FrameDataError`** khi thiếu `# NUSCENES_POSE:`:
     - Trả về `FrameCloud(..., pose=None)` hoặc `pose=np.eye(4)` kèm `pose_source="missing"`.
     - Chấp nhận thêm các dòng header chuẩn khác ngoài `# NUSCENES_POSE:` là `# POSE:` và `# LIDAR_TO_WORLD:` (đồng bộ với `pcd.ts` ở frontend!).
   - Sửa kiểm tra chunk tại `_load_chunks()` (dòng 248): thay vì chỉ so `np.allclose(single.pose, first.pose)` (vốn sẽ luôn bằng nhau nếu cả 2 đều là `I_4`!), so **chữ ký điểm LiDAR** (`single.points.shape == first.points.shape` và `np.allclose(single.points[:8], first.points[:8], atol=1e-4)`).
   - **Tự động bổ sung pose cho các job thiếu pose header trong `PointCloudCache.get_many(job_id, frames)`:**
     - **Ưu tiên 1:** Nếu file `.pcd` có `# NUSCENES_POSE:` / `# POSE:` / `# LIDAR_TO_WORLD:` → dùng trực tiếp (`pose_source="pcd_header"`).
     - **Ưu tiên 2:** Nếu task có calibration đính kèm từ Pha 3 (chứa `T_lidar_to_global`) → gán trực tiếp (`pose_source="task_calib"`).
     - **Ưu tiên 3 (Chỉ 1 frame được yêu cầu, vd. `fit_ground` 1 frame hoặc `snap` 1 frame):** Gán `pose = np.eye(4)` (`pose_source="identity"`), chạy tức thì không tốn thời gian đăng ký ICP!
     - **Ưu tiên 4 (Nhiều frame, vd. `fit_ground` on track, `track`, `check_id`, `Global Map`):**
       - Tải toàn bộ frame liên tiếp trong dải `[min(frames)..max(frames)]` (qua chunk download rất nhanh: ~2 s cho 40 frame) → gọi `ego_motion.estimate_sequence_poses()` (BEV correlation + ICP đã có sẵn trong `app/modules/lidar_3d/ego_motion.py`) **1 lần duy nhất cho `job_id`** → lưu kết quả vào cache `_estimated_poses[job_id]`!
       - Mọi lần gọi tool tiếp theo trên job đó dùng ngay pose đã cache (0 ms overhead).
2. **`app/tools_api.py`:**
   - Thêm endpoint read-only mới:
     - `GET /api/tools/job-metadata/{job_id}` (optional query `?include_cameras=1&frames=0,1,...`):
       - Trả về JSON gọn:
         ```json
         {
           "job_id": 123,
           "task_id": 70,
           "pose_source": "pcd_header | task_calib | ego_motion_icp | identity",
           "calib_source": "pcd_header | task_calib | dataroot_match | nominal_nuscenes | none",
           "poses": { "0": [16 floats], "1": [16 floats] },
           "cameras": { "0": { "CAM_FRONT": { "K": [...], "T": [...], "width": 1600, "height": 900 } } }
         }
         ```
       - Frontend (`Global Map`, `Sync size / Apply full 3D box`, `3D→2D Projection`, `Best-View Camera`) sẽ gọi endpoint này ở Pha 4 khi header `.pcd` không chứa `# NUSCENES_*`.
   - Trong `ToolResponse.summary`: nếu đang dùng `ego_motion_icp`, thêm ghi chú gọn *(vd. `"... (estimated LiDAR ego-motion)"`)* để người dùng biết minh bạch.

---

### Pha 3 — Tự động đọc Calibration ngay từ ZIP của task CVAT (KHÔNG sửa `.pcd`, KHÔNG cần upload lại!)

**Mục tiêu:** Người dùng chỉ cần tạo task CVAT bằng **1 file ZIP bình thường** (đã chứa sẵn `pointcloud/`, `related_images/` và file `calib` kèm theo), sau đó mở task là chạy thẳng Auto-label và toàn bộ Mi-CVAT Tools — **không cần sửa `.pcd` và không cần upload lại calib trong Auto-Label**.

#### Hạ tầng Docker (chỉ 1 dòng trong `cvat-ui-integration/docker-compose.autolabel.yml`)
- Mount read-only volume `cvat_data` có sẵn của CVAT vào `cvat_autolabel`:
  ```yaml
  volumes:
    - cvat_data:/cvat_data:ro
  ```
- Thêm biến môi trường `AUTOLABEL_CVAT_DATA_DIR: "/cvat_data"` và đọc thêm trường `data_id = task_json["data"]` vào `TaskMetadata` (`app/cvat/task_service.py`).
- Khi bất kỳ tool hay Auto-label nào chạy trên `task_id` / `job_id`, backend tra thẳng thư mục giải nén nguyên bản của ZIP người dùng tại **`/cvat_data/data/<data_id>/raw/`** (chỉ đọc, tuyệt đối không ghi sửa gì vào volume của CVAT).

#### Thiết kế module mới: `app/modules/lidar_3d/calibration_resolver.py`

Bộ resolver thống nhất dùng chung cho `adapter.py`, `pointcloud_cache.py`, và `/api/tools/job-metadata/{job_id}`, tự động quét theo **5 tầng ưu tiên rõ ràng**:

1. **Tầng 1 — Tự động đọc thẳng từ ZIP người dùng đã upload lên CVAT (`/cvat_data/data/<data_id>/raw/`):** *(Chính — Zero extra step!)*
   Tự nhận diện đồng thời **tất cả các kiểu đóng gói calib phổ biến trong ZIP 3D**:
   - **(1a) Chuẩn CVAT v2.85 & Supervisely tích hợp sẵn:** đọc `manifest.jsonl` (`related_image_metadata`) hoặc các file sidecar `<image>.jpg.json` nằm cạnh ảnh trong `related_images/<stem>_pcd/` (hỗ trợ cả schema `cvat-image-meta` lẫn Supervisely `meta.sensorsData.{intrinsicMatrix,extrinsicMatrix}`).
   - **(1b) Bộ JSON metadata gốc của `nuScenes` nằm trong ZIP** (bất kỳ thư mục con nào như `v1.0-mini/`, `calib/`, `metadata/`, hay ở root ZIP chứa `calibrated_sensor.json`, `ego_pose.json`, `sample_data.json`, `sensor.json`, `sample.json`):
     - Khớp tự động từng frame theo 4 mức: (i) tên file gốc `LIDAR_TOP` (`n008-...__LIDAR_TOP__<ts>.pcd`), (ii) chuỗi timestamp 16 chữ số trong tên `.pcd`, (iii) tên gốc ảnh camera trong `related_images`, hoặc (iv) thứ tự frame của scene duy nhất trong metadata.
     - Lấy đủ cả **`K`**, **`T_lidar_to_cam`** (có bù timestamp chuyển động chính xác 100%) **LẪN `T_lidar_to_global`**!
   - **(1c) Thư mục `calib/*.json` hoặc file `calib.json` đặt trong ZIP:** hỗ trợ cả per-frame (`calib/<stem>.json` theo chuẩn `NuScenesFrameCalib.to_json_dict()` hoặc `{cameras: ..., pose: ...}`) lẫn 1 file static rig `calib.json` dùng chung cho mọi frame.
   - **(1d) `calib/*.txt` kiểu KITTI đặt trong ZIP** (`P2`, `R0_rect`, `Tr_velo_to_cam`) — tự chuyển đổi sang `NuScenesFrameCalib` cho camera có mặt.
   - *Lưu ý về Ego-Pose:* Nếu file calib trong ZIP chỉ có `(K, T_lidar_to_cam)` mà không có `ego_pose` (vd. định dạng `cvat-image-meta` hoặc Supervisely `.jpg.json`), `PointCloudCache` và `adapter.py` tự động gọi `ego_motion.estimate_sequence_poses()` để bổ sung pose liên khung hình!
2. **Tầng 2 — Header `# NUSCENES_*` trong `.pcd` (`pcd_header`):**
   - Tương thích ngược 100% với toàn bộ task cũ tạo bởi `nuscenes_prepare_cvat_task.py` (không làm thay đổi 1 bit nào với task hiện có).
3. **Tầng 3 — Tự động khớp bộ `nuScenes` có sẵn trên máy chủ (`dataroot_match`):**
   - Nếu người dùng tạo ZIP chỉ gồm `.pcd` + `related_images` (quên cho `calib/` vào ZIP) nhưng giữ nguyên tên/timestamp gốc `nuScenes` và trên server có gắn `datasets/nuscenes` (`AUTOLABEL_NUSCENES_DATAROOT`), resolver tự khớp chính xác 100%.
4. **Tầng 4 — Sidecar legacy (`datasets/nuscenes_cvat/calib_index.json`):**
   - Giữ tương thích ngược cho các scene đã chuẩn bị trước đây.
5. **Tầng 5 — Fallback opt-in khi ZIP hoàn toàn không có calib (`nominal_nuscenes`):**
   - Với chế độ mặc định `calibration_mode="auto"`, nếu qua đủ Tầng 1–4 vẫn không thấy calib nào → Preflight báo rõ *"ZIP không có file calibration (hỗ trợ: `calib/*.json`, metadata `nuScenes`, hoặc sidecar `.jpg.json` chuẩn CVAT/Supervisely)"* (không crash giữa chừng).
   - Cung cấp tùy chọn nâng cao `calibration_mode="nominal_nuscenes_auto"` (`n008` Boston / `n015` Singapore từ file tĩnh `nuscenes_nominal_rigs.json`, tự nhận theo tiền tố `n008-`/`n015-`) cho trường hợp test nhanh ZIP thiếu calib.
   - *(Chỉ dành cho triển khai từ xa khi `cvat_autolabel` chạy khác máy chủ với `cvat_server`, không mount được `cvat_data`: có thể bổ sung API dự phòng `POST /api/tasks/{task_id}/calibration` nếu cần sau, **không hiển thị hay yêu cầu trên UI bình thường**.)*

#### Cập nhật Preflight (`POST /api/jobs/preflight`)
- Báo rõ nguồn calibration tự tìm thấy ngay trong 1 dòng summary (vd. `Calibration: auto-detected from CVAT ZIP (nuScenes metadata, 40/40 frames)` hoặc `Calibration: CVAT native related_image_metadata (40/40 frames)`), giúp người dùng yên tâm không cần thao tác thừa nào.

#### Hỗ trợ kiểm thử ZIP thủ công
- Lưu ý: CVAT 3D hỗ trợ `.pcd` và `.bin` (nhưng KITTI `.bin` là 4 cột float32, còn `nuScenes` `.pcd.bin` gốc là 5 cột — nên khi đóng gói ZIP thủ công cho CVAT, điểm LiDAR vẫn cần ở dạng `.pcd` chuẩn 4 cột `x y z intensity`, chỉ **không cần** nhúng comment `# NUSCENES_*`).
- Thêm tùy chọn `--plain-pcd` vào `scripts/nuscenes_prepare_cvat_task.py` (xuất `.pcd` sạch không có `# NUSCENES_*`, đặt `calib/*.json` hoặc metadata `nuScenes` ngay trong ZIP) để tạo bộ test tự động mô phỏng y hệt người dùng bình thường đóng ZIP thủ công!

---

### Pha 4 — Mở khóa Mi-CVAT Frontend Tools cho task ZIP thủ công (`cvat-ui-integration/`)

**Mục tiêu:** Khi mở 1 task tạo từ ZIP thủ công (`.pcd` không có `# NUSCENES_*`), toàn bộ giao diện Mi-CVAT vẫn hoạt động đầy đủ như task chuẩn.

#### Thay đổi chi tiết (cần rebuild `cvat_ui` bằng `./cvat-ui-integration/build-and-deploy.sh --ui-only`)
1. **Shared Metadata Loader (`cvat-ui-integration/src/vf-tools/job-metadata.ts` — file mới, ~60 dòng):**
   - Gọi `GET /autolabel/api/tools/job-metadata/${jobId}` **tối đa 1 lần cho mỗi `jobId`** (cache Promise theo `jobId`, xóa khi đổi job), trả về `poses` (`Map<number, THREE.Matrix4>`) và `cameras` (`Map<number, Record<string, CameraCalib>>`).
2. **Global Map & Apply Full 3D Box (`cvat-ui-integration/src/vf-tools/pcd.ts`, `sync-size.ts`, `global-map.patch`):**
   - Trong `pcd.ts`: nếu `poseFromHeader(header)` trả `null`, tự động lấy `pose` từ `job-metadata.ts` (backend đã tính sẵn bằng `task_calib` hoặc `ego_motion_icp`)!
   - Kết quả: **Global Map** xếp chồng điểm LiDAR đa frame và **Apply full 3D box (world)** chạy trơn tru trên mọi task `.pcd` thủ công, không còn báo lỗi *"does not carry a LiDAR-to-World pose header (# NUSCENES_POSE)"*!
3. **3D→2D Box Projection & Best-View Camera (`cvat-ui-integration/point-cloud-appearance.patch`):**
   - Nếu header `.pcd` không có `# NUSCENES_K_*` / `# NUSCENES_T_*`, fallback đọc `cameras[frame]` từ `job-metadata.ts`!
   - Đồng thời sửa logic `matchCameraCalib` theo tên camera dài nhất trước (`CAM_FRONT_RIGHT` trước `CAM_FRONT`) để khớp chuẩn cả ảnh camera giữ tên gốc `nuScenes`.
4. **Hiển thị nguồn Calibration gọn trong Auto-Label Drawer (`cvat-ui-integration/src/components/common/auto-label-button.tsx` & `app/ui/`):**
   - Chỉ hiển thị 1 dòng badge trạng thái từ kết quả Preflight (vd. `Calibration: CVAT ZIP (nuScenes metadata, 40/40f)` hoặc `Calibration: Supervisely sidecar (40/40f)`) — **không thêm nút upload calib rườm rà nào** vì hệ thống đã tự đọc trực tiếp từ ZIP của task!

---

## 3. Lộ trình thực thi & Ước lượng khối lượng

| Đợt | Pha | Phạm vi file | Cần rebuild Docker? | Giá trị đạt được ngay sau đợt |
| :-: | :--- | :--- | :---: | :--- |
| **Đợt 1A** | **Pha 1** (Dual Guideline + sửa bug camera name) | `adapter.py`, `tests/` | Chỉ `docker restart cvat_autolabel` (chế độ `--dev`) | Chọn được **`vf_guideline`** hay **`nuscenes_native`** ngay trên UI CVAT cho cùng 1 task/dataset; sửa lỗi nhận nhầm `CAM_FRONT_RIGHT`. |
| **Đợt 1B** | **Pha 2** (Bỏ chặn `# NUSCENES_POSE:` cho Backend Tools) | `pointcloud_cache.py`, `tools_api.py`, `tests/` | Chỉ `docker restart cvat_autolabel` | Toàn bộ **Mi-CVAT Backend Tools** (`Fit ground`, `Snap`, `Track`, `Check-ID`, `Auto QC`) chạy mượt trên mọi task `.pcd` ZIP thủ công (0 cần sửa `.pcd`). |
| **Đợt 1C** | **Pha 3** (Mount `cvat_data:ro` + Calibration Resolver đọc thẳng từ ZIP) | `docker-compose.autolabel.yml`, `task_service.py`, `calibration_resolver.py` (mới), `nuscenes_nominal_rigs.json` (mới), `adapter.py`, `tests/` | Recreate `cvat_autolabel` (`build-and-deploy.sh --backend-only --dev`, ~3s) | **Auto-label tự đọc calib ngay trong file ZIP tạo task của CVAT** (`calib/*.json`, `v1.0-mini/*.json`, `.jpg.json` chuẩn CVAT/Supervisely, `calib/*.txt`) — **0 sửa `.pcd`, 0 upload calib lần 2**! |
| **Đợt 2** | **Pha 4** (Frontend Tools đọc pose/calib từ backend) | `cvat-ui-integration/src/vf-tools/`, `point-cloud-appearance.patch`, `global-map.patch`, `auto-label-button.tsx` | Rebuild **`cvat_ui`** (`./cvat-ui-integration/build-and-deploy.sh --ui-only`) | **Global Map**, **Apply Full 3D Box**, **Chiếu 3D→2D**, **Best-View Camera** chạy trọn vẹn trên task ZIP thủ công. |

---

## 4. Kế hoạch kiểm thử & Tiêu chuẩn nghiệm thu bắt buộc

### A. Kiểm chứng không hồi quy (Zero Regression)
1. **Unit tests:** Toàn bộ suite hiện có (`319+` tests) + thêm tối thiểu 15–20 unit test mới cho:
   - `guideline_profile="vf_guideline"` vs `"nuscenes_native"` (khẳng định `traffic_cone`, `absorb_riders`, `drop_fence_barriers`, `occlusion_rule`, `fit_ground`, `floor_box_sizes` hoạt động chính xác).
   - `_nuscenes_camera_paths()` với tên ảnh gốc `n008-...__CAM_FRONT_RIGHT__<ts>.jpg` và `.png`.
   - `PointCloudCache` với `.pcd` không có `# NUSCENES_POSE:` (single-frame identity + multi-frame `ego_motion_icp` + chunk verification bằng point signature).
   - `CalibrationResolver` đọc đủ các định dạng ngay trong thư mục `raw/` của CVAT (`manifest.jsonl` / `.jpg.json` chuẩn CVAT & Supervisely, bộ JSON `nuScenes`, `calib/*.json`, `calib/*.txt`, header `.pcd`, và `dataroot_match`).
2. **Offline N1-01B regression:** Chạy `scripts/eval_n1_01b_report.py` trên `mini_val` & `mini_train` với cache `det2d_yolo26x_seg_1280` → xác nhận **`Δ = 0.000`** so với mốc Pilot mới nhất.

### B. Kiểm thử End-to-End thực tế với 3 kịch bản ZIP thủ công trên CVAT local
Tạo 1 project test riêng tạm trên CVAT local (tuyệt đối không đụng Project `#11`, `#12`, `labdev.me`) với 3 task ZIP **không có bất kỳ dòng `# NUSCENES_*` nào trong `.pcd`**:

1. **Kịch bản 1 — ZIP thủ công chuẩn gồm `pointcloud/*.pcd` (plain) + `related_images/*_pcd/*.jpg` + `calib/` (hoặc `v1.0-mini/*.json` hoặc sidecar `.jpg.json` chuẩn Supervisely/CVAT):**
   - Người dùng chỉ upload **1 lần duy nhất** lúc tạo task trên CVAT → kiểm tra `cvat_autolabel` tự đọc calib từ `/cvat_data/data/<data_id>/raw/` khớp `40/40` frame!
   - Chạy Auto-label ở cả 2 profile `vf_guideline` và `nuscenes_native` → xác nhận bản `nuscenes_native` có `traffic_cone`, `pitch=roll=0`, tách rider; bản `vf_guideline` có pitch/roll, gộp rider, không có `traffic_cone`.
   - Kiểm tra toàn bộ Mi-CVAT tools (`Fit ground`, `Snap`, `Track`, `Global Map`, `Best-View Camera`, chiếu 3D→2D) chạy trơn tru không lỗi.
2. **Kịch bản 2 — ZIP thủ công chỉ có plain `.pcd` + `related_images` (quên bỏ `calib/` vào ZIP):**
   - Nếu giữ tên/timestamp gốc `nuScenes` và có `datasets/nuscenes` trên server → `dataroot_match` tự khớp `40/40` frame.
   - Nếu tắt `dataroot_match` → Preflight báo rõ thiếu calib; khi chuyển `calibration_mode=nominal_nuscenes_auto` thì chạy được kèm cảnh báo rõ ràng.
3. **Kịch bản 3 — ZIP thuần `.pcd` LiDAR không có ảnh camera (`related_images` rỗng, không calib):**
   - Kiểm tra `Fit ground` (1 frame & track), `Snap` (1 frame & track), `Track`, `Check-ID`, `Global Map`, `Apply full 3D box` đều chạy mượt bằng `identity` / `ego_motion_icp`.
   - Kiểm tra Auto-label báo preflight rõ ràng rằng thiếu ảnh camera (không ném 500 Internal Server Error).

---

## 5. Ranh giới an toàn & Lưu ý triển khai

- **Không làm phình hệ thống:** Dùng chung 1 lõi pipeline, 1 file `nuscenes_tuned_config.json`, 1 bộ trọng số `YOLO26x-seg` / `YOLO26m-seg` cho cả 2 guideline; không thêm UI upload thừa khi `cvat_data:ro` đã có sẵn toàn bộ file từ ZIP gốc.
- **Bảo mật mount `cvat_data`:** Bắt buộc mount **chỉ đọc (`:ro`)** trong `docker-compose.autolabel.yml`, chỉ đọc đúng thư mục `/cvat_data/data/<int(data_id)>/raw/` (ép kiểu `int` và kiểm tra path nằm trong root `cvat_data`).
- **Giữ nguyên các ranh giới repo:** Không `git commit`/`push` khi chưa có lệnh, không đụng Project `#12` (`#80`–`#89`), không đụng `labdev.me`, không đụng 3 file cá nhân (`T019*.md`, `T019*.html`, `docs/Tong_hop_tool_CVAT_VinFast.docx`), giữ Colab `0.00 CU/hr`.
- **Tránh xung đột giữa các agent:** Nếu agent khác (Claude) đang sửa `adapter.py` trong đợt Q2/26m hiện tại, cần đợi đợt đó hoàn tất rồi mới chạy Đợt 1A–1C theo kế hoạch này.
