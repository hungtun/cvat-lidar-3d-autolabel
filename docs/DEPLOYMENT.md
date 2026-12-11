# Triển khai: Docker sidecar, trọng số, `.env` và GPU Bridge

Cách chạy `cvat_autolabel` trên máy local / server và chọn nơi chạy bộ dò 2D. Kiến trúc tổng thể ở
[ARCHITECTURE.md](ARCHITECTURE.md); số đo tốc độ và độ chính xác của từng preset ở
[EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) (C.3, C.6, C.7).

## 1. Trọng số (`weights/`, không có trong git)

| File | Dùng ở đâu | Bắt buộc? |
| --- | --- | --- |
| `nuimages_10cls_yolo26x_seg.pt` (135 MB) | 2D chính trên GPU / MPS (GPU Bridge, CUDA) | Cho preset C, D |
| `nuimages_10cls_yolo26m_seg.onnx` (90 MB) | 2D mặc định của Docker CPU | Cho preset A |
| `nuimages_10cls_yolo26m_seg.pt` (52 MB) | Bản gốc của file `.onnx` trên; dùng khi dựng cache 2D YOLO26m | Không (giữ để export lại `.onnx`) |
| `yolo26x-pose.pt` (120 MB) | Pose 17 điểm khi chạy trên GPU Bridge / MPS / CUDA | Cho preset C, D |
| `yolov8s-pose.pt` | Pose mặc định của Docker CPU (không đặt `AUTOLABEL_DET2D_POSE_MODEL`) | Có (adapter kiểm tra file này) |
| `yolov8s-seg.pt` | Luồng 2D cũ (khi không đặt `AUTOLABEL_DET2D_UNIFIED_MODEL`); adapter kiểm tra file này | Có |
| `yolov8s-worldv2.pt`, `nuimages_det_yolov8s.pt` | Luồng 2D cũ (bản deploy Azure hiện tại vẫn dùng) | Tùy luồng |
| `clip/ViT-B-32.pt` | YOLO-World (luồng cũ) và `barrier_kind.py` (bỏ barrier dạng hàng rào) | Có |
| `frustum_pointnet_lite.onnx` (5,2 MB) | Package C Trụ 1 (`frustum_pointnet.py`): dự đoán hộp 3D trong frustum cho 7 class (`car`, `construction_vehicle`, `pedestrian`, `motorcycle`, `bicycle`, `traffic_cone`, `barrier`), chạy CPU ONNX (~25 ms/30 box) | Tùy chọn (khuyên dùng; thiếu thì tự về nhánh hình học) |
| `heading_2d_letterbox.onnx` (107 MB) | Package C Trụ 2 (`heading_2d_model.py`, `ConvNeXt-Tiny`): hướng xe đứng yên từ crop giữ tỷ lệ 160×160 (~14 ms/crop CPU), ưu tiên tự động khi `camera_heading_backend=auto` | Tùy chọn (khuyên dùng; thiếu thì tự về `orient_anything`) |
| `heading_2d_mobilenet.onnx` (12,3 MB) | Bản dự phòng siêu nhẹ Trụ 2 (`MobileNetV3-Large`, ~1,3 ms/crop CPU, chọn qua `camera_heading_weights`) | Không |
| `orient_anything_small_crop.pt` | `heading_camera.py`: dự phòng hướng xe đứng yên từ camera (CC-BY-4.0) khi thiếu `heading_2d_letterbox.onnx` | Tùy chọn |

`GET /autolabel/api/health` liệt kê trọng số tùy chọn đang có; dashboard cảnh báo trước khi chạy nếu thiếu.
Trọng số huấn luyện trên nuImages (`nuimages_*`) chỉ dùng phi thương mại và không được công bố.

## 2. Chạy Docker local

```bash
cp .env.example .env        # điền CVAT_USERNAME / CVAT_PASSWORD hoặc CVAT_TOKEN
./cvat-ui-integration/build-and-deploy.sh                    # build + deploy cvat_ui và cvat_autolabel
./cvat-ui-integration/build-and-deploy.sh --backend-only --dev   # chỉ sidecar, chạy code của checkout này
curl -fsS http://localhost:8080/autolabel/api/health
```

- `--dev` mount `app/` và `pose_frustum/` (chỉ đọc) vào container và không build image.
  - Sửa Python: `docker restart cvat_autolabel`.
  - **Sửa `.env`: chạy lại `build-and-deploy.sh --backend-only --dev`.** `docker restart` không nạp lại `.env`
    (`env_file` chỉ được đọc khi tạo container).
  - Sửa `requirements.txt`: build lại image (chạy không có `--dev`).
- Các cờ khác của script: `--build-only`, `--pull` (lấy image GHCR), `--stage-only <dir>`, `--ui-only`,
  `--backend-only`, `--gpu` (image CUDA + `docker-compose.autolabel.gpu.yml`), `--no-glass`, `--no-review-tools`,
  `--no-vf-tools`. Xem `--help`.
- Image backend: Python 3.11, PyTorch CPU, `ultralytics>=8.4.210,<8.5` (YOLO26 cần ≥ 8.4), `onnxruntime`. Kiểm tra:
  `docker exec cvat_autolabel python -c "import onnxruntime, ultralytics; print(onnxruntime.__version__, ultralytics.__version__)"`.
- Mỗi run tải frame của task vào `workspaces/<task>_run_<id>/frames/` rồi xoá sau khi chạy xong
  (`cleanup_frames_after_run`, mặc định `true` từ 10/12). Upload dùng `predictions.jsonl` + dữ liệu CVAT mới tải; Undo
  dùng receipt + bản backup trước upload, cả hai vẫn được giữ. Gửi `"cleanup_frames_after_run": false` trong
  `POST /api/jobs` nếu cần giữ frame để gỡ lỗi.

## 3. Ba preset 2D (`.env`)

| Preset | Dùng khi | Cấu hình | Tốc độ 2D / task 240 ảnh |
| --- | --- | --- | --- |
| **A (mặc định)** | Docker CPU, offline | `AUTOLABEL_DET2D_BACKEND=local`, `AUTOLABEL_DET2D_UNIFIED_MODEL=weights/nuimages_10cls_yolo26m_seg.onnx`, `AUTOLABEL_DET2D_IMGSZ=1280`; pose `yolov8s-pose.pt` | ~14,9 phút |
| **C (Pilot, chính xác nhất)** | Có GPU bridge (Colab, Mac MPS, server CUDA) | `AUTOLABEL_DET2D_BACKEND=remote_http`, `AUTOLABEL_DET2D_REMOTE_URL=http://host.docker.internal:8777`; bridge chạy YOLO26x-seg 1280 + `yolo26x-pose` | ~20 s (A100), ~3,4 phút (M2 MPS) |
| D | CUDA ngay trong container (`--gpu`) | `BACKEND=local`, `UNIFIED_MODEL=weights/nuimages_10cls_yolo26x_seg.pt`, `AUTOLABEL_DET2D_POSE_MODEL=weights/yolo26x-pose.pt` | phụ thuộc GPU |

**Pose:** Docker CPU (A) dùng `yolov8s-pose.pt` cho nhẹ. GPU Bridge / MPS / CUDA (C, D) dùng `yolo26x-pose.pt`.
Cache dùng để chấm N1-01B được dựng với `yolo26x-pose`, nên số của preset A trong EXPERIMENT_LOG C.6 lệch nhẹ ở phần
pose so với Docker thật.

Biến khác: `AUTOLABEL_DET2D_FALLBACK_LOCAL` (1 = remote lỗi thì chạy local), `AUTOLABEL_DET2D_REMOTE_TOKEN`,
`AUTOLABEL_DET2D_REMOTE_TIMEOUT` (mặc định 600 s; Mac 16 GB chạy cả cụm CVAT nên đặt 2400), `AUTOLABEL_DET2D_MAX_DET` (300). Không đặt
`AUTOLABEL_DET2D_UNIFIED_MODEL` thì sidecar chạy luồng 2D cũ (YOLOv8s-seg + YOLO-World + nuImages 4 lớp).

### Người label chọn nơi chạy (ô "Where to run" trên dashboard)

Bước 1 của dashboard có ô chọn, gửi tham số `run_on` cho run (`app/modules/lidar_3d/run_modes.py`):

| Lựa chọn | Chạy ở đâu | Ghi chú |
| --- | --- | --- |
| This computer (`cpu`) | CPU trong container, YOLO26m-seg (preset A) | Luôn có; chậm nhất, sót nhiều hơn một chút |
| GPU on this computer (`gpu`) | GPU của máy chạy bridge (Apple MPS hoặc NVIDIA CUDA), YOLO26x-seg | Cần bridge `--mode local-gpu` hoặc `both`; không tốn tiền |
| Cloud GPU (`cloud`) | Colab GPU (mặc định T4) qua bridge, YOLO26x-seg | Cần bridge `--mode colab` hoặc `both`; người label bấm **Find a T4** trước; tốn CU Colab từ lúc tìm được máy đến 15 phút sau run cuối (bridge tự tắt khi rảnh 15 phút) |

`GET /autolabel/api/run-modes` hỏi `/health` của bridge rồi trả lựa chọn nào chạy được và lựa chọn mặc định:
`AUTOLABEL_DET2D_BACKEND=local` thì mặc định CPU, `remote_http` thì GPU của máy nếu có rồi mới đến Cloud (chỉ khi T4
đã sẵn sàng). Dashboard nhớ lựa chọn cuối trên trình duyệt, và hỏi lại khi người label quay lại tab (thay cho nút
"Check again" cũ).

**Find a T4.** Thẻ Cloud GPU chỉ chọn được khi bridge đã có máy Colab sẵn sàng. Nút **Find a T4** gọi
`POST /autolabel/api/run-modes/cloud/start`, sidecar gọi `POST /warm` của bridge; bridge mở phiên Colab và nạp
model ở nền (khoảng 2 phút), `/health` báo `state` = `off` / `starting` / `ready` / `failed` kèm `error`
(`no_gpu_free`: Colab hết T4 hoặc tài khoản chạm giới hạn; `sign_in_expired`: cần `colab` đăng nhập lại trên máy chạy
bridge; `start_failed`: lỗi khác). Dashboard hỏi lại mỗi 4 s; tìm được thì tự chọn Cloud GPU, người label bấm Start
như thường. Tìm không được thì bridge dừng phiên dở để không tốn CU. Run xong máy vẫn giữ thêm 15 phút
(`--idle-minutes`) để task tiếp theo dùng luôn, khỏi mở lại 1,5–2 phút; rảnh đủ 15 phút thì bridge tự tắt. Chưa chạy thử với Colab thật (chỉ có test giả
lập); qua API và hàng đợi batch, `run_on=cloud` vẫn tự mở phiên khi cần như trước. Hàng đợi `POST /api/batch` nhận thêm `"run_on"`. Tham số cũ `det2d_backend`
(`local` / `remote_http`) vẫn dùng được qua API. Muốn người label có cả ba lựa chọn: giữ preset A, đặt thêm
`AUTOLABEL_DET2D_REMOTE_URL`, rồi chạy bridge `--mode both` (mục 4).

## 4. GPU Bridge (`scripts/colab_gpu_bridge.py`)

HTTP service nhận một `.tar` ảnh của cả task (`POST /infer/sequence`) và trả `.json.gz` (`vf_det2d_v1`, không dùng
pickle). Cùng giao thức cho Colab, Mac MPS và server CUDA, nên đổi nơi chạy không cần đổi code.

```bash
# Colab (T4 / L4 / A100), tự dừng sau 15 phút rảnh:
.venv/bin/python scripts/colab_gpu_bridge.py --mode colab --gpu T4 --host 0.0.0.0 --port 8777 \
  --model weights/nuimages_10cls_yolo26x_seg.pt --pose-model yolo26x-pose.pt --imgsz 1280

# Mac M2 MPS, offline, 0 CU:
.venv/bin/python scripts/colab_gpu_bridge.py --mode local-gpu --device mps --host 0.0.0.0 --port 8777 \
  --model weights/nuimages_10cls_yolo26x_seg.pt --pose-model weights/yolo26x-pose.pt --imgsz 1280
```

Rồi đặt preset C trong `.env` và chạy lại `build-and-deploy.sh --backend-only --dev`.

`--mode both` gộp hai cách trên vào một bridge để người label tự chọn trên dashboard: GPU của máy (CUDA hoặc MPS, tự
dò; nạp model ở run đầu tiên) và Colab (`--gpu`, mặc định T4; chỉ mở phiên khi có run chọn Cloud GPU):

```bash
.venv/bin/python scripts/colab_gpu_bridge.py --mode both --host 0.0.0.0 --port 8777 \
  --model weights/nuimages_10cls_yolo26x_seg.pt --pose-model yolo26x-pose.pt --imgsz 1280
```

`--pose-model` để tên trần: Colab tự tải, GPU của máy dùng `weights/yolo26x-pose.pt` nếu có.

Máy không có GPU NVIDIA hay Apple thì `both` chỉ phục vụ Colab; máy không cài `colab` CLI thì chỉ phục vụ GPU của
máy. Trên Windows có NVIDIA: dùng `.venv\Scripts\python` và PyTorch bản CUDA; Docker Desktop có sẵn
`host.docker.internal` (chưa chạy thử trên Windows).

**NMS không còn bị cắt giữa chừng (10/12).** Ultralytics cho NMS mỗi lô `2 + 0,05 × batch` giây; quá hạn thì các ảnh
còn lại trong lô trả về 0 box, chỉ có dòng cảnh báo `NMS time limit … exceeded`. Trên Mac M2 MPS thiếu RAM (swap) gần
như lô nào cũng quá hạn, làm task 70 chỉ còn 106 track thay vì 243. `det2d_remote_worker.lift_nms_time_limit()` nâng
hạn lên 60 s/ảnh cho bridge và cho 2D trong sidecar.

**Vệ sinh Colab:** sau mọi việc GPU, dừng phiên và kiểm tra `colab sessions` → `No active sessions`,
`colab usage` → `Usage rate: 0.00/hr`. Ở chế độ Colab truyền `--pose-model yolo26x-pose.pt` (Colab tự tải từ GitHub)
thay vì upload 120 MB. `colab upload` đọc cả file vào RAM: dùng cho `.pt` và tar từng scene, không dùng cho bộ dữ liệu
nhiều GB. `colab drivemount` mở cửa sổ OAuth, không dùng trong script tự động. Không dùng L4 để huấn luyện.

## 5. Dựng cache 2D và chấm N1-01B (0 CU)

```bash
# Dựng cache 2D riêng (script từ chối ghi vào cache baseline datasets/nuscenes_cvat/cache/det2d).
# --via local (CPU/MPS máy này), --via http (bridge đang chạy), --via colab (mở phiên Colab, tự dừng):
.venv/bin/python scripts/colab_cache_det2d.py --via local \
  --model weights/nuimages_10cls_yolo26m_seg.pt --pose-model weights/yolov8s-pose.pt \
  --imgsz 1280 --out-cache-dir datasets/nuscenes_cvat/cache/det2d_<tên_mới>

# Chấm hai bảng trên cache có sẵn:
.venv/bin/python scripts/eval_n1_01b_report.py --split mini_val \
  --cache-dir datasets/nuscenes_cvat/cache/det2d_yolo26x_seg_1280 --cache-only \
  --compare datasets/nuscenes_cvat/eval/n1_01b_pilot_yolo26x_1280_mini_val.json --out <prefix>
```

Không truyền `--out` thì báo cáo ghi vào `datasets/nuscenes_cvat/eval/n1_01b_report_<split>.{json,md}`.

| Cache (`datasets/nuscenes_cvat/cache/`) | Nội dung | Trạng thái |
| --- | --- | --- |
| `det2d` | 2D cũ (YOLOv8s-seg + YOLO-World + nuImages 4 lớp) | Baseline, không ghi đè |
| `det2d_yolo26x_seg_1280` | YOLO26x-seg 1280 + yolo26x-pose | Pilot |
| `det2d_yolo26m_seg_1280` | YOLO26m-seg 1280 + yolo26x-pose | CPU fallback |
| `det2d_yolo26x_seg_1600` | YOLO26x-seg 1600 | Đã thử, bỏ (giữ để tái lập) |
| `det2d_yolo26x_seg_sam2_1280` | YOLO26x-seg + SAM 2.1b, chỉ mini_val | Đã thử, bỏ (giữ để tái lập) |

## 6. Deploy Azure (GitHub Actions)

`.github/workflows/build-and-push-images.yml` build và đẩy image lên GHCR / Docker Hub, rồi (tùy chọn) deploy lên VM
Azure. Bước tải trọng số trên VM hiện chỉ lấy bộ của **luồng 2D cũ** (`yolov8s-seg`, `yolov8s-worldv2`,
`yolov8s-pose`, `clip`, Orient Anything, và `nuimages_det_yolov8s.pt` qua secret `NUIMAGES_DET_WEIGHTS_URL`). Muốn VM
chạy YOLO26 thì cần đưa `nuimages_10cls_yolo26m_seg.onnx` lên VM qua link riêng và đặt preset A trong
`.env` của VM.

**Bật luồng Colab GPU Bridge trên VM Azure:**
- `docker-compose.autolabel.yml` đã khai báo `extra_hosts: ["host.docker.internal:host-gateway"]` để container
  `cvat_autolabel` trên Linux gọi được bridge trên host VM, và workflow đã tự đồng bộ `scripts/colab_gpu_bridge.py` +
  `app/modules/lidar_3d/det2d_remote_worker.py` lên VM.
- Trên host VM Azure: cài `colab` CLI (đăng nhập OAuth 1 lần), `fastapi`, `uvicorn`; copy
  `weights/nuimages_10cls_yolo26x_seg.pt` vào `weights/`; chạy bridge lắng nghe `--host 0.0.0.0 --port 8777` kèm
  `--token <secret>` (nhớ **không** mở cổng 8777 ra internet trong Azure NSG).
- Trong `.env` trên VM Azure: đặt `AUTOLABEL_DET2D_REMOTE_URL=http://host.docker.internal:8777`,
  `AUTOLABEL_DET2D_REMOTE_TOKEN=<secret>`, `AUTOLABEL_DET2D_REMOTE_TIMEOUT=900` (giữ `AUTOLABEL_DET2D_BACKEND=local`
  nếu muốn mặc định CPU và để người label chọn **Cloud GPU** trên dashboard). Sau khi sửa `.env`, chạy lại
  `./cvat-ui-integration/build-and-deploy.sh --pull --backend-only` để recreate container.
