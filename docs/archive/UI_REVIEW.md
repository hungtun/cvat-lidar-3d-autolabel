# Rà soát giao diện (2026-12-03)

Kết quả giai đoạn 3 của [UI_REBUILD_PLAN.md](UI_REBUILD_PLAN.md). Tài liệu gộp hai lần rà trong cùng ngày:

1. Dashboard Auto Label và lớp theme của CVAT.
2. Chính giao diện CVAT: luồng annotation 3D, top bar, toolbar, danh sách object, canvas và trang danh sách task.

Lần rà dùng skill `better-interface` với 7 miền: accessibility, layout, writing, typography, colors, ui, motion.

**Kết luận: Approve.** Cả hai phần đều không còn lỗi HIGH hay MEDIUM sau khi sửa. Các màn P2 (Cloud Storages,
Organization, Models, Requests, tạo task) chỉ được kiểm qua SCSS, chưa mở để xem (Not reviewed).

## 1. Dashboard Auto Label và lớp theme

**Phạm vi:**
- `app/ui/*` ở 320 / 375 / 760 / 960 / 1180 px và zoom 200%, sáng và tối, ba tone aurora / ocean / sunset.
- Lớp theme CVAT (`liquid-glass.scss`, `antd-theme.ts`, `theme-toggle.tsx`, `auto-label-button.tsx`).

Ảnh trước / sau nằm ở `docs/archive/ui-baseline/`.

| Mức | Miền | Lỗi | Cách sửa |
| --- | --- | --- | --- |
| HIGH | Colors | Chữ phụ và màu trạng thái dưới 4,5:1 ở cả 6 tổ hợp theme | Đổi màu, mọi cặp ≥ 5,07:1 |
| HIGH | Colors | Viền input, select, nút chỉ 1,3–1,5:1 | Token viền riêng cho control, ≥ 3,1:1 |
| HIGH | Accessibility | Trạng thái, tiến độ, kết quả QC đổi mà trình đọc màn hình không đọc | `role="status"` / `role="alert"` có `aria-live` |
| HIGH | Accessibility | Undo upload dùng `window.confirm`, Settings không có `aria-expanded` | `<dialog>` có focus trap, Escape, trả focus |
| HIGH | Layout | Tên task dài và bảng tràn ngang ở 375 / 320 px | `min-width: 0`, ellipsis, container query |
| HIGH | Accessibility | Không có kiểu chuyển động giảm, thiếu viền focus ở nút theme | `prefers-reduced-motion`, viền `:focus-visible` 2 px |
| MEDIUM | Layout | Màn quản trị của CVAT còn khối trắng ở theme tối | Tô bằng token của theme |
| MEDIUM | Writing | Lỗi chỉ in nguyên văn, nút bị tắt không giải thích | Mỗi lỗi có nút khắc phục, nút tắt có lý do |
| MEDIUM | Accessibility | `role="img"` thừa trên icon trang trí | Bỏ |

Contrast đã đo bằng script:

| Cặp | Thấp nhất |
| --- | --- |
| Chữ | 5,07:1 |
| Viền control | 3,10:1 |

Không tràn ngang ở mọi độ rộng đã thử.

## 2. Giao diện CVAT

**Phạm vi:**
- Luồng annotation 3D ở 1024 / 1280 / 1440 px, sáng và tối.
- Trang Tasks ở 768 / 640 px.

Lần rà đầu là **Block**, còn 5 lỗi HIGH:

| Mức | Lỗi | Cách sửa | Kiểm lại |
| --- | --- | --- | --- |
| HIGH | Tab / Space / Enter bị phím tắt CVAT nuốt, bàn phím không tới được control | Trả các phím này cho trình duyệt khi control đang `:focus-visible`; F6 / Shift+F6 đi qua 5 vùng | Tab trên nút Save không bị chặn; sau click chuột Tab vẫn là "object kế" |
| HIGH | Khoảng 170 icon chỉ bấm được bằng chuột | `role="button"`, `tabindex`, tên theo hành động, `aria-pressed` (`a11y-controls.ts`) | Enter / Space bật tắt được "Hide object" |
| HIGH | Nút chỉ có icon và input không có tên | Thêm `aria-label` | Quét lại: 0 control không tên |
| HIGH | Animation của antd bỏ qua reduced motion | `motion: false` khi `prefers-reduced-motion` | Chỉ đọc mã |
| HIGH | `#root` cố định 1024 px, trang Tasks cuộn ngang ở 768 px | Dưới 1024 px (trừ trang annotation) bỏ min-width, header và bộ lọc xuống dòng | Tasks 768 → 768, Jobs 818 → 768 |
| MEDIUM | Nút Menu nền trắng, nút Save lệch chữ, "Actions" gãy dòng | Sửa trong `liquid-glass.scss` | Đo lại |

**Còn lại:**
- **LOW:** nhãn 10 px trên top bar, giữ nguyên có chủ ý vì CVAT gốc dùng 10 px.
- **Chưa kiểm:** trình đọc màn hình thật, nhấn phím thật (tool trình duyệt không gửi được phím), và các màn P2.
