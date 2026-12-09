# Workflow: pre-label theo guideline

Chi tiết và tiến độ ở [GUIDELINE_PRELABEL_PLAN.md](GUIDELINE_PRELABEL_PLAN.md).

**Nói ngắn gọn:** VLM đọc guideline rồi chỉnh pre-label làm theo. Guideline đổi thì VLM đọc lại, chỉnh lại, chạy lại.

## Toàn bộ luồng

```mermaid
flowchart TD
    A["1. Tải guideline lên<br/>(Word, PDF, HTML, Markdown)"] --> B["2. VLM đọc từng dòng, bảng, ảnh<br/>thành mục ghi chú, code kiểm sót và sai"]
    B --> C["3. Lấy thông số pre-label từ các mục<br/>code kiểm lại với chính mục đó"]
    C --> D["4. QC: quyết mục phân vân<br/>sửa mục VLM hiểu sai"]
    D -. "Apply changes" .-> C
    D --> E["5. Bấm Start, chạy pre-label 3D<br/>không gọi VLM nữa"]
    E --> F["6. Upload, annotator duyệt trong CVAT"]
    F --> G["7. Auto QC và nộp"]
    F -. "Guideline được cập nhật" .-> A

    classDef moi fill:#E1F5EE,stroke:#0F6E56,color:#085041
    classDef cu fill:#F1EFE8,stroke:#5F5E5A,color:#444441
    class A,B,C,D moi
    class E,F,G cu
```

Màu xanh là phần thêm mới, màu xám là phần đã có. Bước 5 đã được sửa để nhận thông số từ guideline.

## Các phần trao đổi với nhau

```mermaid
sequenceDiagram
    actor U as Người dùng
    participant UI as Dashboard
    participant BE as Backend
    participant V as VLM
    participant P as Pipeline 3D
    participant C as CVAT

    U->>UI: Chọn file guideline
    UI->>BE: Tải file lên
    BE->>V: Gửi guideline đã đánh số từng dòng
    V-->>BE: Mục ghi chú cho từng dòng
    BE->>BE: Kiểm sót và sai, hỏi lại một lượt
    BE->>V: Gửi các mục ghi chú và bảng thông số
    V-->>BE: Mục nào đặt thông số nào
    BE->>BE: Kiểm giá trị với chính mục đó
    BE-->>UI: Thông số, mục phân vân, dòng nghi ngờ
    U->>UI: QC: quyết mục phân vân, sửa mục hiểu sai
    UI->>BE: Lưu mục đã sửa, Apply changes
    BE->>V: Gửi lại các mục ghi chú
    V-->>BE: Thông số theo bản đã sửa
    U->>UI: Bấm Start
    UI->>BE: Chạy với guideline đã chọn
    BE->>P: Thông số của lần chạy này
    P-->>BE: Hộp 3D
    U->>UI: Bấm Upload
    UI->>BE: Yêu cầu upload
    BE->>C: Ghi nhãn vào task
```

## Ví dụ

Guideline v2 đổi ba điều so với v1:

| Guideline v2 viết | VLM làm gì | Kết quả |
|---|---|---|
| "Rào chắn gán đến 40 m" (trước là 30 m) | Đặt khoảng cách của `barrier` = 40 | Pre-label gán cả rào chắn phát hiện được ở 30–40 m |
| "Xe con mất dấu tối đa 3 frame thì vẫn giữ hộp" (trước là 2) | Đặt số frame nội suy của `car` = 3 | Xe mất dấu 3 frame rồi hiện lại thì có hộp ở cả 3 frame đó |
| "Công nhân công trường gán lớp riêng" | Ghi vào "chưa làm theo được" | Annotator tự đổi lớp. Để pipeline tự làm thì cần hướng mở rộng: VLM nhìn ảnh |

## Khi có trục trặc

| Tình huống | Hệ thống làm gì |
|---|---|
| Guideline không nhắc tới một thông số | Giữ mặc định nuScenes |
| Câu mơ hồ, không có con số | Không đoán, ghi vào "chưa làm theo được" |
| Giá trị ngoài khả năng của pipeline, ví dụ nội suy 10 frame | Không áp dụng, ghi rõ giới hạn |
| VLM lỗi hoặc không trả lời | Báo lỗi và cho đọc lại, không tự dùng bản cũ |
| VLM hiểu sai | Người chạy thấy ở bước 4. Sửa câu trong guideline cho rõ hơn rồi tải lên lại |
| Guideline đổi khi đang chạy | Lần đang chạy giữ thông số cũ, lần sau dùng bản mới |
