# Rà soát giao diện CVAT (Giai đoạn 3)

**Ngày:** 2026-12-03
**Kế hoạch:** [UI_REBUILD_PLAN.md](UI_REBUILD_PLAN.md), Giai đoạn 3
**Skill:** `better-interface`, gồm 7 skill miền `better-accessibility` → `layout` → `writing` → `typography` →
`colors` → `ui` → `motion`
**Kết quả lần rà đầu:** Block (5 lỗi HIGH). Phần sửa và lần rà lại ở cuối tài liệu.

Báo cáo trước ([ui-review-2026-12-03.md](ui-review-2026-12-03.md)) rà dashboard Auto Label và lớp theme.
Báo cáo này rà chính giao diện CVAT: luồng annotation 3D, top bar, toolbar, danh sách object, canvas, và trang
danh sách task.

## Phạm vi và độ phủ

- **Phạm vi:**
  1. Luồng annotation 3D ở `/tasks/62/jobs/55`, rộng 1024 / 1280 / 1440px, theme sáng và tối (tone aurora).
  2. Trang danh sách task (`/tasks`) ở 768px và 640px. 640px tương đương zoom 200% trên cửa sổ 1280px.
- **Ngoài phạm vi:**
  - Các màn P2 (Cloud Storages, Models, Requests, Organization, tạo task). Báo cáo trước chỉ xem những màn này
    qua SCSS, báo cáo này cũng chưa mở. Coi là **Not reviewed**.
  - Trang Projects và Jobs: dùng chung khung lọc với Tasks nên được sửa cùng, nhưng chưa mở để kiểm tra.
- **Stack:**
  - cvat-ui v2.74.1, gồm React 18, antd 5.17.1 và mousetrap cho phím tắt.
  - Lớp theme: `cvat-ui-integration/src/liquid-glass/*`, gồm SCSS, token antd và hai script DOM nhỏ (`segmented.ts`).
  - Lớp patch: các file `*.patch`, áp lên bản CVAT gốc khi build.
- **Tài liệu quy ước:** chỉ có `docs/UI_REBUILD_PLAN.md`. Không có `CLAUDE.md`, `AGENTS.md`, `CONTRIBUTING.md`
  hay tài liệu design system.

| Miền | Đã kiểm tra | Kết quả |
| --- | --- | --- |
| Accessibility | Quét DOM trang annotation tìm phần tử có `onClick` của React mà không focus được, control không có tên, input không có nhãn. Đọc `utils/mousetrap-react.tsx` và keymap. Xem focus ring bằng `:focus-visible` | 4 HIGH |
| Layout | Đo chiều rộng tối thiểu ở 768 / 640px, tìm phần tử nào giữ chiều rộng (`#root`, header, hàng bộ lọc) | 1 HIGH, 1 MEDIUM |
| Writing | Chuỗi lỗi, rỗng, đang lưu trong `notifications-reducer.ts`, `objects-list.tsx`, `left-group.tsx` | Clear: lỗi đã nói cách sửa ở Giai đoạn 2 |
| Typography | Cỡ chữ đã render: nhãn nút header 10px, "CUBOID SHAPE" 10px. `tabular-nums` trên số frame và ID | 1 LOW |
| Colors | Tự tính contrast từ màu đã render, có tính chồng lớp alpha, cho 17 cặp chữ / icon ở theme sáng và tối | Clear: thấp nhất 4.82:1 (link Tasks trên header, theme sáng) |
| UI | Nút Menu và nút Save qua ảnh chụp người dùng gửi và số đo `getComputedStyle` | 2 MEDIUM |
| Motion | Keyframe của antd và của theme, guard `prefers-reduced-motion`, scale khi mở modal | 1 HIGH, 1 LOW |

## Phát hiện

| Mức | Miền | Vị trí | Trước | Sau | Lý do |
| --- | --- | --- | --- | --- | --- |
| HIGH | Accessibility | `cvat-ui/src/utils/mousetrap-react.tsx:64`, `canvas3d/canvas-wrapper3D.tsx:117` | Tab / Shift+Tab là phím tắt "object kế / trước", `stopCallback` gọi `preventDefault` với mọi phím thuộc một phím tắt, kể cả Space / Enter. Focus không đi được tới control nào trên trang annotation | Khi focus đang ở một control bằng bàn phím (`:focus-visible`), Tab / Shift+Tab / Space / Enter trả về cho trình duyệt. Thêm F6 / Shift+F6 để chuyển giữa các vùng: header, top bar, toolbar, sidebar, canvas | WCAG 2.1.1: không có đường bàn phím tới control. Người dùng chuột giữ nguyên phím tắt, vì sau khi click thì nút không ở trạng thái `:focus-visible` |
| HIGH | Accessibility | `top-bar/player-buttons.tsx:254` (7 nút), `controls-side-bar/move-control.tsx`, `draw-cuboid-control.tsx`, …, `objects-side-bar/object-item-buttons.tsx:79` (lock / occluded / hide / pin / menu × mỗi object), `labels-list` (lock / hide), `grid-layout/canvas-layout.tsx:270` (đóng / phóng to view), nút copy / link / search / delete cạnh tên frame | `<span class="anticon" role="img" aria-label="lock" onClick>`: chỉ bấm được bằng chuột. Lần quét đếm được hơn 180 phần tử | `role="button"`, `tabindex="0"`, tên theo hành động ("Lock object", "Next frame"…), `aria-pressed` cho nút bật/tắt, Enter / Space gọi `click()`. Script DOM ở lớp theme theo mẫu `segmented.ts` | WCAG 2.1.1 và 4.1.2. Tên hiện tại là tên glyph ("lock"), không phải hành động |
| HIGH | Accessibility | `canvas3d/canvas-wrapper3D.tsx:401-432` (4 chip mũi tên), `appearance-block.tsx:324` (Outlined borders), nút sửa range rings, ô số frame `player-navigation.tsx:261`, ô chọn workspace, ô sắp xếp, ô chọn nhãn của từng object | Nút chỉ có icon, input không có `aria-label` hay `<label>` | Tên: "Rotate camera up / left / down / right", "Border colour", "Edit range rings", "Frame number", "Workspace", "Sort objects by", "Object label" | WCAG 4.1.2 / 1.3.1. Thuộc nhóm trigger "control không có tên" |
| HIGH | Motion | `liquid-glass/antd-theme.ts:27` | Animation của antd (drawer trượt, collapse, notification, select, message) chạy cả khi `prefers-reduced-motion: reduce` | Token `motion: false` khi bật reduced motion. Popup và modal của theme vẫn mờ dần bằng opacity | Trigger: chuyển động bỏ qua `prefers-reduced-motion` |
| HIGH | Layout | `cvat-ui/src/styles.scss:147`, header `cvat-left-header`, `.cvat-tasks-page-filters-wrapper` | `#root { min-width: 1024px }`, header không xuống dòng (cần 914px), hàng bộ lọc không xuống dòng (867px). Ở 768px trang rộng 1024, phải cuộn ngang | Dưới 1024px (trừ trang annotation): `#root` bỏ min-width, header và hàng bộ lọc được xuống dòng. Ở 768 / 640px, `scrollWidth` bằng đúng độ rộng cửa sổ | WCAG 1.4.10, trigger zoom 200%. Kế hoạch hỗ trợ trang danh sách từ 768px |
| MEDIUM | UI | `liquid-glass.scss:260` | Nút Menu tô `var(--lg-raised)`, ở theme sáng gần như trắng, khác mọi nút khác trên header | Nền trong suốt, hover `var(--lg-hover)` như các nút header khác | Cùng một loại nút nhưng làm hai kiểu. Người dùng báo lỗi |
| MEDIUM | UI | `liquid-glass.scss` (Giai đoạn 2: nút Save) | `justify-content: flex-start` trên nút xếp cột làm icon và chữ lệch lên 5px | Bỏ dòng này, giữ `min-width: 104px` | Lỗi do Giai đoạn 2 gây ra. Người dùng báo lỗi |
| MEDIUM | Layout | `.cvat-actions-menu-button` (thẻ task) | Ở 768px chữ "Actions" gãy thành "Action / s" | `white-space: nowrap` dưới 1024px | Nhãn một từ bị tách giữa chừng |
| LOW | Motion | `liquid-glass.scss` (Giai đoạn 2: `lg-pop-in`) | Modal mở từ `scale(0.97)` | Modal mở từ `0.98`, popup giữ `0.97` | Mặt lớn scale nhỏ hơn mặt nhỏ |
| LOW | Typography | Nhãn nút header (10px), "CUBOID SHAPE" (10px) | Dưới mức sàn 12px | Giữ nguyên: CVAT gốc dùng 10px và top bar ở 1280px đã vừa khít. Ghi lại để tính khi làm lại top bar | Công cụ dày đặc. Contrast đạt 11.8:1 |

## Kiểm tra

**Đã chạy:**
- **Quét DOM:** tìm `__reactProps.onClick` trên phần tử không focus được, tìm control và input không có tên. Kết quả
  ở các dòng HIGH phía trên.
- **Đọc mã nguồn bàn phím:** `stopCallback` gọi `preventDefault` với mọi tổ hợp phím bắt đầu một phím tắt.
  `tab`, `shift+tab`, `space`, `enter` đều có trong keymap. F6 còn trống.
- **Contrast:** tính bằng script trong trang, có chồng các nền alpha. Theme sáng: thấp nhất 4.82:1 (link điều hướng
  14px). Theme tối: thấp nhất 6.13:1. Đều đạt 4.5:1.
- **Focus ring:** `.ant-btn:focus-visible` vẽ `2px solid` màu accent. Đã xem trên nút Save sau khi focus.
- **Độ rộng:** đo `scrollWidth` của trang Tasks ở 768 và 640px, trước và sau khi chèn tạm CSS sửa.
- **Test:** `./.venv/bin/python -m unittest tests.test_3d_platform_and_cvat_integration`.

**Not verified:**
- **Nhấn phím thật:** tool trình duyệt không gửi được phím vào trang (không có sự kiện `keydown` nào tới `window`).
  Vì vậy mới đọc mã nguồn bàn phím thay cho việc thử Tab, và phần sửa được kiểm tra bằng sự kiện bàn phím tổng hợp.
- **Trình đọc màn hình thật:** chưa thử VoiceOver / NVDA. Chỉ đọc tên và role từ DOM.
- **Các màn P2, Projects và Jobs.**
- **Tone ocean / sunset:** chỉ đổi màu accent, báo cáo trước đã đo.

## Kết luận

**Block** ở lần rà đầu: còn 5 lỗi HIGH. P2 chưa được rà (Not reviewed).

## Sau khi sửa (rà lại cùng ngày)

| Phát hiện | Cách sửa | Lớp | Kiểm tra lại |
| --- | --- | --- | --- |
| Tab / Space / Enter bị phím tắt nuốt | `stopCallback` trả các phím này về trình duyệt khi control đang `:focus-visible`. Thêm F6 / Shift+F6 đi qua 5 vùng: header, top bar, toolbar, sidebar object, các view canvas | `ui-rebuild.patch` (`utils/mousetrap-react.tsx`), `a11y-controls.ts` | Ép `:focus-visible`: Tab, Shift+Tab, Space trên nút Save không bị `preventDefault`. Khi focus do click chuột, Tab vẫn là "object kế" như cũ. F6 đi đủ 5 vùng, Shift+F6 đi ngược lại |
| Icon chỉ bấm được bằng chuột | 169 icon trên trang job 55 có `role="button"`, `tabindex="0"`, tên theo hành động (có ID object hoặc tên nhãn), `aria-pressed` cho lock / occluded / hide / pin / công cụ đang chọn. Enter / Space bấm được | `a11y-controls.ts` (lớp theme, cùng kiểu với `segmented.ts`) | Enter trên "Hide object 1": `aria-pressed` false → true, Space bật lại → false. Viền focus `2px` màu accent qua `[data-lg-button]:focus-visible` |
| Control / input không có tên | Đặt `aria-label` cho 4 chip mũi tên, 2 nút Appearance và các ô frame / workspace / sắp xếp / nhãn | `a11y-controls.ts` | Quét lại: 0 nút không tên, 0 input không nhãn |
| Animation antd bỏ qua reduced motion | `motion: false` trong token antd khi `prefers-reduced-motion: reduce` | `antd-theme.ts` | Chỉ đọc mã (tool không giả lập được `prefers-reduced-motion`) |
| `#root` cố định 1024px | Dưới 1024px (trừ trang annotation): bỏ `min-width`, header và hàng bộ lọc được xuống dòng, "Actions" không gãy | `liquid-glass.scss` | Tasks: 768 → 768, 640 → 640 (header 2–3 hàng). Projects: 768 → 768. Jobs: thanh lọc không có class `-page-filters-wrapper` nên cần selector riêng, sau khi thêm thì 818 → 768. Trang annotation ở 1024 vẫn giữ `min-width: 1024px` và không tràn |
| Nút Menu nền trắng | Nền trong suốt, hover `--lg-hover` | `liquid-glass.scss` | `background` = trong suốt |
| Nút Save lệch lên | Bỏ `justify-content: flex-start` | `liquid-glass.scss` | Icon và chữ của Save ở cùng độ cao với Undo (54 / 74px) |
| Modal scale 0.97 | `lg-pop-in-large` từ 0.98 | `liquid-glass.scss` | Đọc mã |

Một lỗi phát hiện khi kiểm tra lại: `a11y-controls.ts` ban đầu gom việc gắn tên bằng `requestAnimationFrame`,
mà rAF không chạy khi tab bị ẩn. Đã đổi sang `setTimeout` 50ms.

**Còn lại:**
- **LOW, Typography:** nhãn 10px, giữ nguyên có chủ ý.
- **Not reviewed / Not verified:** các màn P2, trình đọc màn hình thật, phím thật (tool trình duyệt không gửi được
  phím), và `prefers-reduced-motion` khi chạy thật.

**Kết luận lần rà lại: Approve** cho các miền đã rà. Không còn lỗi HIGH hay MEDIUM. P2 vẫn là Not reviewed.
