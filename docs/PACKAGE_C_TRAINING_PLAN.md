# Gói C — Hướng dẫn Train & Triển khai Frustum-PointNet Lite + Letterbox 2D Heading

Tài liệu này là quy trình chạy trọn gói (1 lệnh / bước) cho **Gói C** ngay khi bạn có Wi-Fi ổn định và mở Colab GPU. Toàn bộ mã nguồn suy luận (inference), cầu nối pipeline, xuất ONNX, unit test và smoke test offline đã được xây dựng và kiểm chứng sẵn trong repo.

> **Bảo đảm Zero Data Leakage:** Cả `scripts/extract_nuscenes_frustum_dataset.py` lẫn hai script train đều **cấm tuyệt đối** `scene-0103` và `scene-0916` (`MINI_VAL_SCENES`) lọt vào tập `train` (kể cả trên `v1.0-trainval`). Tập held-out `mini_val` chỉ dùng để chấm benchmark N1-01B sau khi train xong.

---

## 1. Kiến trúc 2 mô-đun của Gói C (đều chạy CPU ONNX trong Docker)

| Trụ cột | File nguồn | Trọng số đầu ra (`weights/`) | Kích thước / Tốc độ CPU | Mục tiêu cải thiện |
| :--- | :--- | :--- | :---: | :--- |
| **1. Frustum-PointNet Lite** (3D học máy trong frustum — đúng chuẩn đề tài N1-01B) | `app/modules/lidar_3d/frustum_pointnet.py`<br>`scripts/colab_train_frustum_pointnet.py` | `weights/frustum_pointnet_lite.onnx`<br>(+ `.pt`) | ~4–5 MB<br>~15–45 ms / frame (30 box) | Phá trần `IoU 3D` (`0,53 → 0,63–0,68`) & `R@IoU0.50` (`0,52 → 0,65–0,72`), cứu `motorcycle` & `pedestrian` |
| **2. Letterbox 2D Heading** (thay Orient Anything — giữ nguyên tỷ lệ đầu–đuôi) | `app/modules/lidar_3d/heading_2d_model.py`<br>`scripts/colab_train_heading_2d.py` | `weights/heading_2d_letterbox.onnx`<br>(+ `.pt`) | ~16–22 MB (`mobilenet_v3_large`)<br>~2–4 ms / crop | Kéo `Flip%` (`10,0% → 2–4%`), cứu `motorcycle` đỗ (`52% flip`), đẩy `NDS_proxy` (`+0,04–0,06`) |

**Cơ chế kích hoạt an toàn (hiện đang ở trạng thái chờ trọng số):**
- `nuscenes_tuned_config.json` hiện đặt `"camera_heading_backend": "auto"` và `"enable_frustum_pointnet": false`.
- Khi chưa có file trong `weights/`, hệ thống chạy nguyên cấu hình hiện tại (`mini_val` Bảng 1 `mAP 0,7003 / NDS 0,6495`, Bảng 2 `mAP 0,7287`, `Δ = 0,000`).
- Khi đặt `weights/heading_2d_letterbox.onnx` vào `weights/`, chế độ `"auto"` **tự động** ưu tiên dùng bộ mới (vẫn cho phép ép lại `"orient_anything"` để so sánh A/B).
- Khi đặt `weights/frustum_pointnet_lite.onnx` vào `weights/`, bật `"enable_frustum_pointnet": true` (có sẵn cơ chế fallback tự động về nhánh hình học cho các detection `< 3` điểm hoặc `iou_pred < 0,20`).

---

## 2. Dữ liệu cần tải trên Colab (chiến lược Streaming từng blob — chỉ tốn <45 GB ổ cứng!)

`nuImages` không có nhãn góc yaw 3D và hộp 3D, nên Gói C train trực tiếp trên **`nuScenes v1.0-trainval`** (tải trực tiếp từ `nuscenes.org` về VM Colab bằng `curl`, không cần tải về Mac):

- **Bắt buộc:** `v1.0-trainval_meta.tgz` (~0,5 GB).
- **Khuyến nghị tối ưu chi phí / độ chính xác:** tải luân phiên **3–5 blob đầu** (`v1.0-trainval01_blobs.tgz` → `05_blobs.tgz`, ~250–425 scene ≈ 350.000–600.000 hộp 3D — gấp **40–70×** tập `mini_train`!), hoặc chạy hết cả 10 blob nếu muốn tối đa.
- Vì `extract_nuscenes_frustum_dataset.py` hỗ trợ cờ **`--append`** và tự bỏ qua các sample chưa tải blob, bạn **không bao giờ tràn đĩa Colab (~180 GB)**: tải 1 blob (~30 GB) → trích xuất nối tiếp vào `/content/pkgc_data` (~1–2 GB) → xóa ngay raw blob cũ → lặp lại.

---

## 3. Lệnh chạy trọn gói trên Colab A100 (hoặc T4)

### Bước A — Trích xuất dữ liệu từng blob (streaming, không tràn đĩa)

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

### Bước B — Train Pillar 2: Letterbox 2D Heading (~15–25 phút trên A100, ~1–2 CU)

```bash
python scripts/colab_train_heading_2d.py \
  --data-dir /content/pkgc_data \
  --out-dir /content/runs/heading_2d_mobilenet \
  --backbone mobilenet_v3_large --pretrained \
  --epochs 25 --batch-size 128 --lr 3e-4 --workers 4
```

*(Tùy chọn bản mạnh hơn nếu có GPU / bridge: thêm 1 lần chạy `--backbone convnext_tiny --pretrained --lr 2e-4` và so `val_flip_pct` trên `car` & `motorcycle`.)*

### Bước C — Train Pillar 1: Frustum-PointNet Lite (~30–60 phút trên A100, ~3–5 CU)

```bash
python scripts/colab_train_frustum_pointnet.py \
  --data-dir /content/pkgc_data \
  --out-dir /content/runs/frustum_pointnet \
  --epochs 45 --batch-size 256 --lr 1.5e-3 --workers 4
```

Cả hai script sẽ **tự động xuất `.onnx` + kiểm tra sai số số học với `onnxruntime` (`< 1e-3`) + đo độ trễ CPU** ngay cuối quá trình train.

### Bước D — Tải trọng số về Mac & Tắt sạch Colab (`0 CU/hr`)

Chép 4 file từ Colab về thư mục `weights/` của repo trên Mac:
- `weights/frustum_pointnet_lite.onnx` (và `.pt`)
- `weights/heading_2d_letterbox.onnx` (và `.pt`)

**Bắt buộc tắt phiên Colab ngay sau khi tải xong (`colab stop`) để không tốn CU.**

---

## 4. Kiểm chứng & Chốt cấu hình sau khi có trọng số (0 CU trên Mac)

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
