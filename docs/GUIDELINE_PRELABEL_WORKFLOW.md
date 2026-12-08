# Workflow: pre-label theo guideline

Đây là luồng theo thiết kế, phần "thêm mới" chưa có code. Chi tiết ở [GUIDELINE_PRELABEL_PLAN.md](GUIDELINE_PRELABEL_PLAN.md).

**Nói ngắn gọn:** VLM đọc guideline rồi chỉnh pre-label làm theo. Guideline đổi thì VLM đọc lại, chỉnh lại, chạy lại.

## Toàn bộ luồng

```mermaid
flowchart TD
    A["1. Tải guideline lên<br/>(file Word)"] --> B["2. VLM đọc toàn bộ<br/>chữ, bảng, ảnh"]
    B --> C["3. Đổi thành thông số pre-label<br/>code kiểm lại giá trị và câu gốc"]
    C --> D["4. Hiện VLM hiểu gì<br/>và điều chưa làm theo được"]
    D --> E["5. Bấm Start, chạy pre-label 3D<br/>không gọi VLM nữa"]
    E --> F["6. Upload, annotator duyệt trong CVAT"]
    F --> G["7. Auto QC và nộp"]
    F -. "Guideline được cập nhật" .-> A

    classDef moi fill:#E1F5EE,stroke:#0F6E56,color:#085041
    classDef cu fill:#F1EFE8,stroke:#5F5E5A,color:#444441
    class A,B,C,D moi
    class E,F,G cu
```

Màu xanh là phần thêm mới, màu xám là phần đã có. Bước 5 đã có nhưng cần sửa để nhận thông số từ guideline.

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
    BE->>V: Gửi guideline và bảng thông số
    V-->>BE: Thông số và điều chưa làm theo được
    BE->>BE: Kiểm giá trị và câu gốc
    BE-->>UI: VLM hiểu là...
    U->>UI: Xem rồi bấm Start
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
