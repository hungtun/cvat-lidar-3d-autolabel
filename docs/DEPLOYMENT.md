# Triển khai: Docker sidecar, trọng số, `.env` và GPU Bridge

Cách chạy `cvat_autolabel` trên máy local / server và chọn nơi chạy bộ dò 2D. Kiến trúc tổng thể ở
[ARCHITECTURE.md](ARCHITECTURE.md); số đo tốc độ và độ chính xác của từng preset ở
[EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) (C.3, C.6, C.7).

## 0. Bàn giao cho devops (bản nộp 13/12, nhánh `submission/n1-01b-final`)

Nhánh đã gộp `main` (CVAT v2.85.0, cấu hình HTTPS/CSRF). **Merge vào `main` là chạy CI và deploy lên VM Azure**, nên
chỉ merge khi đã có đủ trọng số trên VM. Image và compose giống nhau ở local và server; khác nhau chỉ ở trọng số và `.env`.

**1. Trọng số phải chép tay lên `weights/` của thư mục deploy** (CI không tải, vì là trọng số tự train hoặc train trên
nuImages, chỉ dùng phi thương mại). Thiếu chúng hệ thống vẫn chạy, nhưng nhãn kém hơn số trong báo cáo, và dashboard
cảnh báo trước mỗi lần chạy.

| File trong `weights/` | Cỡ | Dùng cho |
| --- | ---: | --- |
| `nuimages_10cls_yolo26m_seg.onnx` | 90 MB | 2D trên CPU của sidecar (preset A, mặc định) |
| `nuimages_10cls_yolo26x_seg.pt` | 135 MB | 2D trên Colab qua bridge ("Cloud GPU") |
| `clean_1212/frustum_pointnet_lite.onnx` | 5,2 MB | Hộp 3D (Gói C trụ 1) |
| `clean_1212/heading_2d_letterbox.onnx` | 107 MB | Hướng vật đứng yên từ camera (Gói C trụ 2) |

CI tự tải `yolov8s-seg.pt`, `yolov8s-pose.pt`, `clip/ViT-B-32.pt` (bắt buộc) và Orient Anything (không còn dùng trong cấu
hình hiện tại). `yolo26x-pose.pt` (120 MB) chỉ cần cho preset D (CUDA trong container). Kiểm tra sau khi chép: lưu khối
dưới thành `weights/SHA256SUMS`, rồi chạy `cd weights && sha256sum -c SHA256SUMS`.

```text
d4ba643e2a8361e3e92c0114956b2b08d75303633d658a9b6dd7100cfb320df1  nuimages_10cls_yolo26m_seg.onnx
e099f29ddbc56293f747eed360ba896e0c9b7beeff2929a168618272592b581e  nuimages_10cls_yolo26x_seg.pt
f860ad6c9197409b753e4e4122d4c89d7624f6ac04176d7e309f31f223788dd1  clean_1212/frustum_pointnet_lite.onnx
4b219405df5ff64ef3e614b84d0763192739fabb68ceb1215e16276e700ddea8  clean_1212/heading_2d_letterbox.onnx
0bac0770b55e5eb5b76a61bc535673288dcec36c2bc0cd25ee0d584c632f3413  yolov8s-seg.pt
234314cd8baf62616791aceb9ea6ad5c19f26cf6c0d8f3a1bfce1e23b186cfb3  yolov8s-pose.pt
40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af  clip/ViT-B-32.pt
08ed9e01d22a6f248b04f2f9992016aca9a32250b9ab57057d886a09d026700d  yolo26x-pose.pt
```

**2. `.env` trên VM** (chép từ `.env.example`): tài khoản CVAT cho sidecar, preset A như trong file mẫu
(`AUTOLABEL_DET2D_UNIFIED_MODEL=weights/nuimages_10cls_yolo26m_seg.onnx`; thiếu dòng này sidecar chạy luồng 2D cũ), và
một chuỗi ngẫu nhiên cho `AUTOLABEL_DET2D_REMOTE_TOKEN` (sidecar và bridge cùng đọc). Sửa `.env` xong phải tạo lại
container (`build-and-deploy.sh --pull --backend-only`), `docker restart` không đọc lại `.env`.

**3. Sau lần deploy đầu:**
- Đăng nhập Colab cho bridge, một lần trên VM (mục 4.0): `docker exec -it cvat_det2d_bridge colab whoami`. CU trừ vào
  tài khoản Google đăng nhập ở đây, nên dùng tài khoản của nhóm. Bridge tự dừng phiên Colab sau 15 phút rảnh.
- Kiểm tra: `docker ps` có `cvat_autolabel` và `cvat_det2d_bridge` ở trạng thái `healthy`;
  `curl -fsS http://<host>/autolabel/api/health` trả về danh sách trọng số tùy chọn, có hai file `clean_1212/`.
- Mở một task 3D trong CVAT, bấm **Auto Label**: dashboard hiện ba nơi chạy (CPU, GPU on this computer, Cloud GPU).

**4. Cần biết:**
- Nếu VM còn chạy CVAT v2.74.1 thì CI sẽ nâng lõi CVAT lên v2.85.0 (có migrate DB): sao lưu DB trước khi merge.
- Image bridge chỉ có trên registry sau khi CI chạy trên `main`. Khi chưa có, `build-and-deploy.sh --pull` tự build từ
  `Dockerfile.bridge`; không build được thì deploy phần còn lại và Cloud GPU tắt.
- Image backend CPU ghim phiên bản theo `constraints-docker.txt` (đúng bản đã tạo ra số liệu trong báo cáo). Image CUDA
  (`--gpu`) không ghim.
- Container chạy bằng root. `cvat-sdk` 2.82 in cảnh báo phiên bản khi nối CVAT 2.85; không ảnh hưởng.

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
| `clean_1212/frustum_pointnet_lite.onnx` (5,2 MB) | Package C Trụ 1 (`frustum_pointnet.py`): dự đoán hộp 3D trong frustum cho 7 class (`car`, `construction_vehicle`, `pedestrian`, `motorcycle`, `bicycle`, `traffic_cone`, `barrier`), chạy CPU ONNX (~25 ms/30 box) | Tùy chọn (khuyên dùng; thiếu thì tự về nhánh hình học) |
| `clean_1212/heading_2d_letterbox.onnx` (107 MB) | Package C Trụ 2 (`heading_2d_model.py`, `ConvNeXt-Tiny`): hướng xe đứng yên từ crop giữ tỷ lệ 160×160 (~14 ms/crop CPU), và hướng người đứng yên. Cấu hình đặt `camera_heading_backend=letterbox_2d` | Tùy chọn (khuyên dùng; **thiếu thì bỏ qua bước đoán hướng từ ảnh**, không tự về `orient_anything`) |
| `frustum_pointnet_lite.onnx`, `heading_2d_letterbox.onnx` (ngay trong `weights/`) | Bản train 11/12, giữ để quay lại (mục 7.5) | Không |
| `heading_2d_mobilenet.onnx` (12,3 MB) | Bản dự phòng siêu nhẹ Trụ 2 (`MobileNetV3-Large`, ~1,3 ms/crop CPU, chọn qua `camera_heading_weights`) | Không |
| `orient_anything_small_crop.pt` | `heading_camera.py`: hướng xe đứng yên từ camera (CC-BY-4.0); chỉ dùng khi đặt `camera_heading_backend` là `auto` hoặc `orient_anything` | Tùy chọn |

`GET /autolabel/api/health` liệt kê trọng số tùy chọn đang có, gồm hai file `clean_1212/`; dashboard cảnh báo trước khi chạy nếu thiếu.
Workflow deploy Azure chưa tải hai file `clean_1212/`: chép tay lên VM như mục 0.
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
  - Sửa `requirements.txt`: build lại image (chạy không có `--dev`). Image CPU cài theo `constraints-docker.txt`
    (phiên bản cố định); muốn lên bản mới thì sửa file này, build, chạy test rồi mới deploy.
- Các cờ khác của script: `--build-only`, `--pull` (lấy image GHCR), `--stage-only <dir>`, `--ui-only`,
  `--backend-only`, `--gpu` (image CUDA + `docker-compose.autolabel.gpu.yml`), `--no-bridge` (không chạy container
  bridge Colab, mục 4.0), `--no-glass`, `--no-review-tools`, `--no-vf-tools`. Xem `--help`.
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
| **C (Pilot, chính xác nhất)** | Có GPU bridge (Colab, Mac MPS, server CUDA) | `AUTOLABEL_DET2D_BACKEND=remote_http`; sidecar gọi container `cvat_det2d_bridge` (mục 4.0), hoặc bridge chạy tay qua `AUTOLABEL_DET2D_BRIDGE_URL`; bridge chạy YOLO26x-seg 1280 + `yolo26x-pose` | ~20 s (A100), ~3,4 phút (M2 MPS) |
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

### 4.0 Bridge Colab chạy như một service (mặc định từ 13/12)

`build-and-deploy.sh` (cả `--pull` trên server) chạy thêm container **`cvat_det2d_bridge`** cạnh sidecar
(`Dockerfile.bridge`, image `cvat-det2d-bridge`, workflow CI build và đẩy cùng backend). Không cần mở terminal chạy
bridge bằng tay nữa:

- `restart: always`: bridge tự bật cùng Docker (máy khởi động lại, bridge bị lỗi), giống trên server.
- Bridge chỉ phục vụ Colab (`--mode colab`), không cần torch. Lựa chọn "GPU on this computer" vì vậy báo là bridge
  chỉ nối Cloud. Muốn dùng GPU của Mac: chạy bridge `--mode both` bằng tay như dưới, rồi đặt
  `AUTOLABEL_DET2D_BRIDGE_URL=http://host.docker.internal:8777` trong `.env`, rồi chạy lại `build-and-deploy.sh`
  (script đọc riêng `AUTOLABEL_DET2D_BRIDGE_URL`, `AUTOLABEL_COLAB_GPU`, `AUTOLABEL_COLAB_SESSION` từ `.env` cho compose).
- Sidecar gọi bridge qua mạng nội bộ `http://cvat_det2d_bridge:8777`; biến này đè `AUTOLABEL_DET2D_REMOTE_URL`
  trong `.env`. Cổng 8777 không mở ra ngoài. Đặt `AUTOLABEL_DET2D_REMOTE_TOKEN` trong `.env` thì cả hai cùng dùng.
- Khi khởi động, bridge dừng phiên Colab mà lần chạy trước để lại (ví dụ khi container bị restart lúc đang có T4), để
  không tốn CU mà không ai thấy. Khi dừng container, bridge dừng phiên đang mở (`stop_grace_period` 90 s).
- Không có trọng số `weights/nuimages_10cls_yolo26x_seg.pt` thì bridge không chết đi chết lại: dashboard báo
  "missing the detector weights". Trọng số này huấn luyện trên nuImages nên CI không tải; chép lên server một lần
  bằng `scp` vào `weights/` của thư mục deploy.
- Bỏ bridge: `--no-bridge`. Đổi GPU: `AUTOLABEL_COLAB_GPU=L4`.

**Đăng nhập Google một lần trên mỗi máy** (máy local và server, mỗi nơi một lần). Lệnh in ra một đường link; mở link,
đăng nhập tài khoản Google có Colab, chép mã Google hiện ra rồi dán vào terminal:

```bash
docker exec -it cvat_det2d_bridge colab whoami
```

Đăng nhập lưu trong volume Docker `cvat_det2d_bridge_auth` (file thường, ai đọc được volume Docker của máy thì đọc
được), nên giữ qua các lần restart và deploy lại; chỉ mất khi xóa volume. Chưa đăng nhập hoặc đăng nhập hết hạn thì
thẻ Cloud GPU báo "sign-in has expired" ngay từ đầu; đăng nhập xong bấm **Find a T4** lại.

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

**Bridge trên VM Azure (cập nhật 13/12):** bridge giờ chạy thành container `cvat_det2d_bridge` cùng stack (mục 4.0), không cần cài gì trên host VM. Sau lần deploy đầu: chép `weights/nuimages_10cls_yolo26x_seg.pt` vào `weights/` trên VM, đăng nhập Colab một lần bằng `docker exec -it cvat_det2d_bridge colab whoami`, và đặt `AUTOLABEL_DET2D_REMOTE_TOKEN` trong `.env` (sidecar và bridge cùng đọc biến này). Compose đặt `AUTOLABEL_DET2D_REMOTE_URL` của sidecar thành `http://cvat_det2d_bridge:8777`, đè lên giá trị trong `.env`. Muốn giữ bridge chạy trên host VM như hướng dẫn cũ dưới đây thì đặt `AUTOLABEL_DET2D_BRIDGE_URL=http://host.docker.internal:8777` trong `.env` và deploy với `--no-bridge`. Container bridge không mở cổng nào ra host, nên hai cách không tranh cổng 8777.

**Cách cũ: bridge chạy trên host VM Azure (11/12):**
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

## 7. Train lại model Gói C (Frustum-PointNet Lite + Letterbox 2D Heading)

Tài liệu này là quy trình chạy trọn gói (1 lệnh / bước) cho **Gói C** ngay khi bạn có Wi-Fi ổn định và mở Colab GPU. Toàn bộ mã nguồn suy luận (inference), cầu nối pipeline, xuất ONNX, unit test và smoke test offline đã được xây dựng và kiểm chứng sẵn trong repo.

> **Bảo đảm Zero Data Leakage:** Cả `scripts/extract_nuscenes_frustum_dataset.py` lẫn hai script train đều **cấm tuyệt đối** `scene-0103` và `scene-0916` (`MINI_VAL_SCENES`) lọt vào tập `train` (kể cả trên `v1.0-trainval`). Tập held-out `mini_val` chỉ dùng để chấm benchmark N1-01B sau khi train xong.


### 7.1 Kiến trúc 2 mô-đun của Gói C (đều chạy CPU ONNX trong Docker)

| Trụ cột | File nguồn | Trọng số đầu ra (`weights/`) | Kích thước / Tốc độ CPU | Mục tiêu cải thiện |
| :--- | :--- | :--- | :---: | :--- |
| **1. Frustum-PointNet Lite** (3D học máy trong frustum — đúng chuẩn đề tài N1-01B) | `app/modules/lidar_3d/frustum_pointnet.py`<br>`scripts/colab_train_frustum_pointnet.py` | `weights/frustum_pointnet_lite.onnx`<br>(+ `.pt`) | ~4–5 MB<br>~15–45 ms / frame (30 box) | Phá trần `IoU 3D` (`0,53 → 0,63–0,68`) & `R@IoU0.50` (`0,52 → 0,65–0,72`), cứu `motorcycle` & `pedestrian` |
| **2. Letterbox 2D Heading** (thay Orient Anything — giữ nguyên tỷ lệ đầu–đuôi) | `app/modules/lidar_3d/heading_2d_model.py`<br>`scripts/colab_train_heading_2d.py` | `weights/heading_2d_letterbox.onnx`<br>(+ `.pt`) | ~16–22 MB (`mobilenet_v3_large`)<br>~2–4 ms / crop | Kéo `Flip%` (`10,0% → 2–4%`), cứu `motorcycle` đỗ (`52% flip`), đẩy `NDS_proxy` (`+0,04–0,06`) |

**Từ 2026-12-13 pipeline dùng trọng số ở `weights/clean_1212/` (mục 7.5).** Phần dưới là trạng thái trước lần train 11/12.

**Cơ chế kích hoạt an toàn (khi còn chờ trọng số):**
- `nuscenes_tuned_config.json` khi đó đặt `"camera_heading_backend": "auto"` và `"enable_frustum_pointnet": false`.
- Khi chưa có file trong `weights/`, hệ thống chạy nguyên cấu hình hiện tại (`mini_val` Bảng 1 `mAP 0,7003 / NDS 0,6495`, Bảng 2 `mAP 0,7287`, `Δ = 0,000`).
- Khi đặt `weights/heading_2d_letterbox.onnx` vào `weights/`, chế độ `"auto"` **tự động** ưu tiên dùng bộ mới (vẫn cho phép ép lại `"orient_anything"` để so sánh A/B).
- Khi đặt `weights/frustum_pointnet_lite.onnx` vào `weights/`, bật `"enable_frustum_pointnet": true` (có sẵn cơ chế fallback tự động về nhánh hình học cho các detection `< 3` điểm hoặc `iou_pred < 0,20`).


### 7.2 Dữ liệu cần tải trên Colab (chiến lược Streaming từng blob — chỉ tốn <45 GB ổ cứng!)

`nuImages` không có nhãn góc yaw 3D và hộp 3D, nên Gói C train trực tiếp trên **`nuScenes v1.0-trainval`** (tải trực tiếp từ `nuscenes.org` về VM Colab bằng `curl`, không cần tải về Mac):

- **Bắt buộc:** `v1.0-trainval_meta.tgz` (~0,5 GB).
- **Khuyến nghị tối ưu chi phí / độ chính xác:** tải luân phiên **3–5 blob đầu** (`v1.0-trainval01_blobs.tgz` → `05_blobs.tgz`, ~250–425 scene ≈ 350.000–600.000 hộp 3D — gấp **40–70×** tập `mini_train`!), hoặc chạy hết cả 10 blob nếu muốn tối đa.
- Vì `extract_nuscenes_frustum_dataset.py` hỗ trợ cờ **`--append`** và tự bỏ qua các sample chưa tải blob, bạn **không bao giờ tràn đĩa Colab (~180 GB)**: tải 1 blob (~30 GB) → trích xuất nối tiếp vào `/content/pkgc_data` (~1–2 GB) → xóa ngay raw blob cũ → lặp lại.


### 7.3 Lệnh chạy trọn gói trên Colab A100 (hoặc T4)

#### Bước A — Trích xuất dữ liệu từng blob (streaming, không tràn đĩa)

```bash
mkdir -p /content/nuscenes /content/pkgc_data
# 1. Giải nén metadata một lần duy nhất:
curl -L "<URL_v1.0-trainval_meta.tgz>" | tar -xz -C /content/nuscenes

# 2. Lặp cho từng blob (ví dụ blob 01..05):
for URL in "<URL_blob01>" "<URL_blob02>" "<URL_blob03>" "<URL_blob04>" "<URL_blob05>"; do
  curl -L "$URL" -o /content/blob.tgz
  tar -xzf /content/blob.tgz -C /content/nuscenes samples/
  rm -f /content/blob.tgz

  python scripts/extract_nuscenes_frustum_dataset.py \
    --dataroot /content/nuscenes --version v1.0-trainval \
    --out-dir /content/pkgc_data --split both --n-sweeps 1 \
    --jitter-copies 2 --append

  # Xóa file raw của blob vừa trích xuất để giải phóng đĩa cho blob kế tiếp:
  rm -rf /content/nuscenes/samples/*
done
```

*(Mẹo: giữ `--n-sweeps 1` để phân bố mật độ điểm khớp 100% với file `.pcd` 1-sweep của CVAT local.)*

#### Bước B — Train Pillar 2: Letterbox 2D Heading (~15–25 phút trên A100, ~1–2 CU)

```bash
python scripts/colab_train_heading_2d.py \
  --data-dir /content/pkgc_data \
  --out-dir /content/runs/heading_2d_mobilenet \
  --backbone mobilenet_v3_large --pretrained \
  --epochs 25 --batch-size 128 --lr 3e-4 --workers 4
```

*(Tùy chọn bản mạnh hơn nếu có GPU / bridge: thêm 1 lần chạy `--backbone convnext_tiny --pretrained --lr 2e-4` và so `val_flip_pct` trên `car` & `motorcycle`.)*

#### Bước C — Train Pillar 1: Frustum-PointNet Lite (~30–60 phút trên A100, ~3–5 CU)

```bash
python scripts/colab_train_frustum_pointnet.py \
  --data-dir /content/pkgc_data \
  --out-dir /content/runs/frustum_pointnet \
  --epochs 45 --batch-size 256 --lr 1.5e-3 --workers 4
```

Cả hai script sẽ **tự động xuất `.onnx` + kiểm tra sai số số học với `onnxruntime` (`< 1e-3`) + đo độ trễ CPU** ngay cuối quá trình train.

#### Bước D — Tải trọng số về Mac & Tắt sạch Colab (`0 CU/hr`)

Chép 4 file từ Colab về thư mục `weights/` của repo trên Mac:
- `weights/frustum_pointnet_lite.onnx` (và `.pt`)
- `weights/heading_2d_letterbox.onnx` (và `.pt`)

**Bắt buộc tắt phiên Colab ngay sau khi tải xong (`colab stop`) để không tốn CU.**


### 7.4 Kiểm chứng & Chốt cấu hình sau khi có trọng số (0 CU trên Mac)

1. **Đo cô lập Pillar 2 (Heading 2D) trước trên `mini_train` → xác nhận trên `mini_val`:**
   - Đặt `weights/heading_2d_letterbox.onnx` vào `weights/` (giữ `"enable_frustum_pointnet": false`), chạy:
     ```bash
     .venv/bin/python scripts/eval_n1_01b_report.py --split mini_val \
       --label "Package C Pillar 2 (Letterbox Heading 2D)" \
       --cache-dir datasets/nuscenes_cvat/cache/det2d_yolo26x_seg_1280 --cache-only \
       --compare datasets/nuscenes_cvat/eval/n1_01b_paper_ab_yolo26x_1280_mini_val.json \
       --out datasets/nuscenes_cvat/eval/n1_01b_pkgc_h2d_mini_val
     ```
2. **Đo kết hợp Pillar 1 + Pillar 2 (`enable_frustum_pointnet: true`):**
   - Thử trên `mini_train` các mức `frustum_pointnet_min_iou` (`0.15 / 0.20 / 0.25`), `frustum_pointnet_mode` (`replace` vs `hybrid`), và tập `frustum_pointnet_classes` (toàn bộ 10 class vs loại `barrier`/`traffic_cone` nếu hình học thắng trên vật nhỏ).
   - Chốt ngưỡng tốt nhất trên `mini_train`, chạy kiểm chứng cuối trên `mini_val`:
     ```bash
     .venv/bin/python scripts/eval_n1_01b_report.py --split mini_val \
       --label "Package C Full (Frustum-PointNet + Letterbox Heading 2D)" \
       --cache-dir datasets/nuscenes_cvat/cache/det2d_yolo26x_seg_1280 --cache-only \
       --compare datasets/nuscenes_cvat/eval/n1_01b_paper_ab_yolo26x_1280_mini_val.json \
       --out datasets/nuscenes_cvat/eval/n1_01b_pkgc_full_mini_val
     ```
3. **Khởi động lại Docker `cvat_autolabel`** (`docker restart cvat_autolabel`) và kiểm tra `/autolabel/api/health` — container đã có sẵn `onnxruntime 1.32.0`, không cần rebuild image.


### 7.5 Lần train sạch (chạy xong tối 2026-12-12)

Lần train 11/12 chỉ loại scene-0103 và scene-0916. Các scene khác cùng chuyến xe với chúng vẫn nằm trong dữ liệu train, và
mini_train cùng phần lớn tập val chính thức cũng vậy. Lần này dùng `scripts/colab_package_c_pipeline.py`:

| Bước (`--stage`) | Việc | Cần GPU |
| --- | --- | --- |
| `check` | Tải metadata, lấy 150 scene val chính thức + 10 scene mini làm tập giữ riêng, loại luôn mọi scene cùng chuyến xe, báo trùng với nuImages (dữ liệu train của YOLO) | Không |
| `extract` | Tách dữ liệu train từ 10 blob, giữ file cảm biến của 50 scene val chọn ngẫu nhiên cố định để chấm | Không |
| `heading` | `LetterboxHeading2DNet` thêm người đi bộ và đầu ra size (`--with-size`) | Có |
| `box` | `FrustumPointNetLite`, cùng kiến trúc lần trước | Có |

- Phần dừng sớm (early stopping) cũng chia theo chuyến xe, không chia theo scene.
- Xem kết quả `check` trước khi chạy tiếp: nếu loại theo chuyến xe làm mất quá nhiều scene train thì phải cân nhắc lại.
- Kích thước chuẩn (`class_priors`) đang lấy từ mini_train. Khi có dữ liệu mới thì tính lại từ phần train sạch.
- Lần trước tốn 45,75 CU trên A100: tách dữ liệu 1 giờ 25 phút (không cần GPU), mỗi model khoảng 1 giờ 4 phút, gồm cả bản
  MobileNet không dùng. Lần này bỏ MobileNet.
- Đã chạy thử trên 2 scene mini ở máy: tách dữ liệu, train và xuất ONNX đều chạy được.

**Đã chạy (A100, 18:05–21:00, khoảng 27 CU):** tách dữ liệu 1 giờ 15 phút, model hộp khoảng 45 phút, model hướng khoảng 53 phút.
Chia dữ liệu: 535 scene train, 92 dừng sớm, 156 giữ riêng, 67 bỏ vì cùng chuyến xe. Trọng số, danh sách scene và log ở
`weights/clean_1212/`. Kết quả: [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md), K.11.

**Đã đưa vào pipeline ngày 2026-12-13** qua `nuscenes_tuned_config.json`: `frustum_pointnet_weights`, `camera_heading_weights`,
`camera_heading_backend` = `letterbox_2d`, thêm `pedestrian` vào `camera_heading_classes`, `heading_standing_quantile` = 0,5.
Quay lại bản 11/12: xoá ba khoá `frustum_pointnet_weights`, `camera_heading_weights`, `heading_standing_quantile`, đặt backend về `auto`,
bỏ `pedestrian` khỏi danh sách class, rồi khởi động lại `cvat_autolabel`.

Hai lần trước đó hỏng, tốn khoảng 27 CU. Lần sau cần nhớ:

- Gói mã nguồn đưa lên Colab phải có đủ `app scripts pose_frustum`.
- Việc chạy nền không làm kernel "bận". Phiên thứ hai bị Colab thu hồi sau 30 phút, có thể vì lý do này. Lần chạy được có một
  lệnh giữ kernel bận.
- Mọi lệnh `colab` ở máy cần giới hạn thời gian, vì kết nối có thể treo mà không báo lỗi.
- Ảnh camera của 50 scene chấm điểm **không** được giữ lại, chỉ có LiDAR: bước `extract` lập danh sách file khi ảnh chưa tải về. Đã sửa
  (`eval_sensor_files`), nhưng phải tải lại các blob để có ảnh.
- Chưa kiểm tra 50 scene này có trùng chuyến xe với nuImages ngay trong bước `check` (không đưa metadata nuImages lên). Phép kiểm tra
  làm ở máy cho kết quả không trùng.
