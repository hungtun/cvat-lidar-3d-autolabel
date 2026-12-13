# Nhật ký tuần

Giai đoạn build: 26/11 – 13/12/2026. Nhật ký lấy từ lịch sử commit và nhật ký thực nghiệm
([EXPERIMENT_LOG.md](EXPERIMENT_LOG.md)). Số liệu từng đợt tune nằm ở đó; số chốt ở
[BAO_CAO_HE_THONG.md](BAO_CAO_HE_THONG.md).

## Tuần 1 (26/11 – 30/11): khung hệ thống

**Đã làm**
- Dựng khung: Auto Label nằm ngay trong CVAT, mở bằng một ngăn kéo trên giao diện, chạy bằng một sidecar Docker riêng.
  Traefik chuyển đường dẫn `/autolabel/` tới sidecar.
- Pipeline 3D đầu tiên: box 2D trên ảnh camera → cắt frustum trong đám mây điểm LiDAR → dựng cuboid.
- Làm mượt theo track (tinh chỉnh quanh frame neo), bù chuyển động của xe thu dữ liệu.
- Điều khiển hiển thị đám mây điểm trong CVAT: độ sáng, kích thước điểm, bảng màu, lọc theo khoảng cách và độ cao.

**Khó khăn:** CVAT không có sẵn chỗ cắm model 3D. Hướng chọn: sidecar riêng, giao diện là bản vá nhỏ trên CVAT gốc.

## Tuần 2 (01/12 – 07/12): giao diện, công cụ, CI/CD

**Đã làm**
- Giao diện dashboard Auto Label mới (stepper, hộp xác nhận, trạng thái, phím tắt), đạt tương phản WCAG trên 6 theme.
- Auto QC: tự đánh dấu hộp nghi sai để người duyệt xem trước.
- Công cụ cho người gán nhãn theo kiểu VinFast:
  - Fit ground, Snap, sửa hướng;
  - công cụ cho cả track, CheckID (đề xuất cặp track bị cắt);
  - hoàn tác một bước cho thao tác nhiều frame;
  - đo từng công cụ bằng `scripts/eval_tools.py`.
- Thu hẹp phạm vi về nuScenes (bỏ KITTI và chế độ chỉ LiDAR); bản đồ chung cho mọi frame của một job.
- Sửa lỗi theo từng loại vật:
  - tách đầu kéo và rơ-moóc;
  - bỏ xe ảo phản chiếu trên kính cửa hàng;
  - xe đứng vắt qua vỉa hè.
- CI/CD (Nguyễn Thành Tài): đẩy image lên GHCR và Docker Hub, deploy tự động lên Azure VM; sửa header responsive.

**Khó khăn:** LiDAR 32 tia của nuScenes thưa: nhiều xe ở xa chỉ có vài điểm, gộp sweep LiDAR chỉ giúp ít.

## Tuần 3 (08/12 – 13/12): độ chính xác, model tự train, nộp bài

**Đã làm**
- Đầu ra theo guideline 8 class và bộ chấm hai bảng; landing page; triển khai landing lên Azure.
- Nâng 2D lên một model YOLO26-seg 10 class tự train trên nuImages; frustum 3D với các biến thể hình học.
- Các đợt tune trên tập riêng:
  - Q1: vỡ track;
  - Q3: giảm hộp lật 180°;
  - Q2: độ khít IoU 3D.
- Model tự train: một model hộp 3D (`FrustumPointNetLite`, ONNX chạy được trên CPU) và một model hướng từ ảnh.
  - Sau góp ý mentor, train lại sạch (loại dữ liệu dùng để chấm khỏi dữ liệu train).
- Chạy 2D trên GPU của Google Colab qua một dịch vụ bridge, người dùng chọn chạy trên CPU / GPU / Cloud GPU.
- Chấm một lần trên 50 scene val chính thức: mAP 0,605 (thuật toán không model: 0,520).
- Đo thời gian gán nhãn với người thật: 65,5 → 9,7 giây mỗi hộp đúng.
- Công cụ review: lật hướng cả track, log thời gian duyệt.
- Nâng CVAT lên v2.85.0, deploy GPU / Colab bridge lên Azure (Nguyễn Thành Tài).
- Tài liệu nộp bài: báo cáo hệ thống, kiểm thử, nhật ký tuần.

**Khó khăn và cách xử lý**
- Kích thước đúng trong ±5% còn thấp, vì LiDAR thưa: đã ghi rõ trong phần hạn chế.
- Bộ 2D làm rơi một phần vật trước khi tới bước 3D: là nút thắt chính.
- Không có dữ liệu VinFast có nhãn: Bảng 2 ghi rõ là mô phỏng trên nuScenes.

## Hướng tiếp theo

- Chấm trên dữ liệu VinFast thật khi có nhãn.
- Bộ 2D mạnh hơn cho người đi bộ và xe hai bánh.
- Đo thời gian với nhiều người gán nhãn hơn.
