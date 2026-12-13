# Kế hoạch dựng lại giao diện CVAT

> **Trạng thái:** cả ba giai đoạn đã xong ngày 2026-12-03. Kết quả rà soát ở [UI_REVIEW.md](UI_REVIEW.md).

Tài liệu này là kế hoạch dựng lại giao diện CVAT (cvat-ui v2.74.1, build qua `cvat-ui-integration/`).
Dashboard Auto Label trong drawer không thuộc phạm vi này. Việc chia làm ba giai đoạn, mỗi giai đoạn dùng một
nhóm skill đã cài sẵn ở `.claude/skills/` (nguồn ghi trong [.claude/skills/SOURCES.md](../../.claude/skills/SOURCES.md)).

| Giai đoạn | Skill | Kết quả |
| --- | --- | --- |
| 1. Dựng khung và giao diện | `apple-design`, `adapt` | Bố cục và phân cấp mới cho từng màn hình, đúng ở mọi độ rộng được hỗ trợ |
| 2. Tương tác | `emil-design-eng`, `interaction-design` | Đủ trạng thái loading / empty / error / saved, chuyển động có mục đích |
| 3. Rà soát | `better-interface`, `better-accessibility` (cùng 6 skill `better-*` còn lại) | Một báo cáo xếp hạng; sửa hết lỗi HIGH và MEDIUM |

## Cách sửa CVAT: hai lớp

Mã nguồn CVAT không nằm trong repo này. Mọi thay đổi được áp lên một bản CVAT gốc khi build, qua hai lớp:

1. **Lớp theme**, gồm `src/liquid-glass/liquid-glass.scss` và `antd-theme.ts`.
   - Lớp này chỉ đổi CSS và token antd, không đụng JSX, nên ít vỡ khi nâng cấp CVAT.
   - Mọi thay đổi về màu, khoảng cách, bo góc, chữ và chuyển động CSS làm ở đây trước.
2. **Lớp patch**: thêm một file mới `cvat-ui-integration/ui-rebuild.patch`, áp sau cùng trong `build-and-deploy.sh`.
   - Chỉ dùng cho những gì CSS không sửa được: semantics (`<button>`, `aria-*`), thứ tự focus, gom lại cấu trúc
     top bar hoặc sidebar.
   - Patch này phải áp được chồng lên 4 patch hiện có:
     - `autolabel-ui.patch`
     - `point-cloud-appearance.patch`
     - `liquid-glass.patch`
     - `review-tools.patch`
   - Kiểm tra bằng `build-and-deploy.sh --stage-only <dir>`.

Nguyên tắc chọn lớp: dùng lớp theme nếu sửa được. Mỗi chỗ phải dùng lớp patch đều ghi lý do trong commit.

## Phạm vi và thứ tự ưu tiên

Ưu tiên theo luồng làm việc gán nhãn 3D LiDAR, theo ba mức:

| Mức | Màn hình | Thành phần chính trong `cvat-ui/src/components/` |
| --- | --- | --- |
| P0 | Màn annotation 3D (`/tasks/:tid/jobs/:jid`) | `annotation-page/top-bar/*` (menu, save, player, nút Auto Label), `standard3D-workspace/controls-side-bar`, `canvas/views/canvas3d` (4 view và chip điều khiển), `canvas/views/context-image` (ảnh camera), `standard-workspace/objects-side-bar/*` (Objects / Labels / Issues), `appearance-block.tsx` |
| P1 | Header, danh sách Tasks / Jobs / Projects, trang task (danh sách job), trang đăng nhập | `header/*`, `tasks-page`, `jobs-page`, `projects-page`, `task-page`, `login-page` |
| P2 | Tạo task / project, Cloud Storages, Organization, Models, Requests, Profile, Webhooks, Quality / Analytics, các modal (Settings, Shortcuts, Export / Import) | các thư mục cùng tên |

Các màn P2 trước đây chưa từng kiểm tra với theme. Giai đoạn 3 phải phủ cả những màn này.

## Ràng buộc giữ nguyên

- **Point cloud là sản phẩm chính.** Phần khung giao diện lùi lại phía sau.
- **Hướng thẩm mỹ: kính mờ** (đã chốt ngày 2026-12-03, thay cho hướng phẳng unslop). Hệ vật liệu mô tả ở mục
  [Hệ vật liệu kính](#hệ-vật-liệu-kính).
- **Giữ lại từ unslop:**
  - Nền màu mực trung tính, mỗi tone một accent (aurora / ocean / sunset).
  - Bo góc 6 / 8 / 12 / 14. Easing `cubic-bezier(0.22, 1, 0.36, 1)` trong 150ms.
  - Không chuyển động lặp, không glow, không gradient trên nút.
  - Ghi công unslop (CC BY 4.0) giữ nguyên trong SCSS.
- **Theme:** giữ nút đổi sáng/tối, cơ chế `cvat-lg-change`, và các khoá `cvat.liquidGlass*`. Dashboard trong drawer
  vẫn đổi theme theo CVAT.
- **Phím tắt CVAT:** không thay đổi hay chặn phím tắt nào (F/D đổi frame, N vẽ, Ctrl+S lưu, ...).
  - Khi đổi `<span>` thành `<button>`, phải thử lại Space và Enter, vì CVAT dùng các phím này làm phím tắt toàn cục.
- **Màu nhãn và `occluded`:** màu nhãn do người dùng đặt, giữ nguyên. Không có thay đổi giao diện nào được tự gán
  `occluded`.

## Hệ vật liệu kính

Hệ này theo mục 12 và 14 của `apple-design`: độ trong mờ dùng để thể hiện phân cấp, không dùng để trang trí.

### Kính chỉ đặt ở nơi có nội dung chạy bên dưới

Một tấm kính đặt trên nền tĩnh và phẳng trông y như màu đặc, nhưng vẫn tốn GPU. Vì vậy:

| Bề mặt | Phía sau là gì | Vật liệu |
| --- | --- | --- |
| Header, top bar trang danh sách | không có gì: danh sách CVAT cuộn trong khung riêng *bên dưới* header | **màu đặc** (đo ngày 2026-12-03). Kính ở header chỉ có nghĩa nếu P1 đổi bố cục để danh sách cuộn xuống dưới header (lớp patch). |
| Chip điều khiển trên canvas, tiêu đề view, chip player | point cloud 3D | kính mỏng |
| Popover, dropdown, menu, tooltip | bất kỳ | kính vừa |
| Modal | trang, có lớp tối phủ lên (dim để tập trung) | kính dày |
| Drawer Auto Label | màn annotation, không phủ tối (làm song song, không chặn luồng) | kính dày |
| Sidebar trái / phải ở màn annotation | nền trang tĩnh | **màu đặc** (sắc độ của kính dày) |
| Thẻ trên trang danh sách, dòng trong danh sách object | nằm trên một lớp khác | **màu đặc**, không chồng kính lên kính |

Phương án mở rộng, chốt trong giai đoạn 1: cho canvas tràn xuống dưới sidebar phải, và biến sidebar thành kính
thật. Đánh đổi là che mất một phần point cloud. Mặc định là không làm.

### Bậc vật liệu

Bề mặt càng lớn thì kính càng dày: blur mạnh hơn, đổ bóng sâu hơn.

| Bậc | Blur | Nền (tối / sáng) | Dùng cho |
| --- | --- | --- | --- |
| Kính mỏng | `blur(12px) saturate(160%)` | mực 62% (cả hai chế độ, vì canvas luôn tối) | chip trên canvas |
| Kính vừa | `blur(20px) saturate(170%)` | mực 80% / trắng 80% | popover, menu, thông báo |
| Kính dày | `blur(28px) saturate(180%)` | mực 84% / trắng 84% | modal, drawer |

Tooltip luôn tối, nền mực 80%, blur mỏng.

Ban đầu kính vừa và kính dày đặt 68–76%. Kết quả tính toán cho thấy mức đó không đủ: popup sáng nằm trên canvas đen,
hoặc popup tối nằm trên trang trắng, làm chữ phụ chỉ còn 2.6–3.8:1. Vì vậy đã nâng lên 80 / 84%. Bên trong các tấm
kính, chữ phụ (`--lg-ink-2`, `--lg-ink-3`) đổi sang `--lg-ink-vibrant`: `#3b4352` khi sáng, `#c4c9d4` khi tối.
Giai đoạn 3 sẽ đo lại trên giao diện thật.

### Quy tắc

- **Cạnh sáng:** viền trên 1px `inset` trắng 10–14%, gợi cảm giác ánh sáng bắt vào mép kính. Không dùng
  radial highlight, không dùng gradient trên nút.
- **Chữ trên kính:**
  - Dùng màu mực đầy đủ, không dùng xám nhạt.
  - Chữ nhỏ (12–13px) tăng một bậc độ đậm và thêm `letter-spacing: 0.01em`.
- **Màu đặt trên lớp đặc:** nút accent, chip nhãn và trạng thái là lớp đặc nằm trên kính, không pha màu vào chính
  tấm kính.
- **Mép cuộn:** chỗ danh sách cuộn dưới header dùng mask mờ dần thay cho đường kẻ cứng, và chỉ ở nơi thật sự có
  chồng lấn.
- **Nền phía sau:** nền trang là một mặt tĩnh, có sắc độ rất nhẹ theo tone. Không có blob động (`ambient.ts`), không
  có ánh sáng chạy theo chuột (`pointer-fx.ts`). Hai thứ đó là lý do bản kính cũ trông "AI slop".
- **Hành vi lấy từ `apple-design`:**
  - phản hồi tức thì,
  - chuyển động ngắt được giữa chừng,
  - popover mở ra từ nút bấm nó.

  Không thêm thư viện spring: CVAT không có thao tác kéo thả nào cần đến spring.

### Phương án dự phòng (bắt buộc)

| Điều kiện | Xử lý |
| --- | --- |
| Trình duyệt không hỗ trợ `backdrop-filter` (`@supports`) | dùng màu đặc của bậc tương ứng |
| `prefers-reduced-transparency: reduce` | dùng màu đặc, bỏ blur |
| `prefers-contrast: more` | dùng màu đặc, viền tương phản rõ |
| `?glass=off` | tắt hẳn theme, CVAT trở về giao diện gốc (như trước đây) |

Các token phẳng đang có trở thành giá trị đặc cho ba trường hợp đầu, nên không phải bỏ đi. Khi đo hiệu năng, so
kính với bản phẳng bằng cách giả lập `prefers-reduced-transparency` (DevTools Rendering), không dùng `?glass=off`.

### Hiệu năng trên canvas 3D

`backdrop-filter` phía trên canvas WebGL bắt trình duyệt dựng lại hình mỗi frame.

- **Đo:** chạy một job nuScenes, xoay camera liên tục, đo FPS khi bật và khi tắt kính.
- **Ngân sách:** FPS giảm không quá 10%.
- **Nếu vượt:** chip trên canvas bỏ blur, chỉ giữ nền 85–90% mờ đục. Kính vẫn giữ ở header, popover và modal.
- **Kết quả ngày 2026-12-03:**
  - Máy: Mac đang chạy CVAT. Cửa sổ 1440×900. Job 55 (nuScenes, 12 frame).
  - Canvas 3D vẽ lại mọi frame (`requestAnimationFrame`), kể cả khi không xoay camera.
  - So kính bật / tắt, mỗi lần 3 lượt 4 giây: 60.0–60.3 FPS cả hai bên, không có frame nào quá 20ms.
  - Thêm một tấm kính dày cỡ drawer (1180px) phủ lên canvas: vẫn 60 FPS, frame chậm nhất 17.7ms khi bật lẫn tắt.
  - Kết luận: không giảm FPS đo được, chip trên canvas giữ blur.
  - Chưa đo: GPU yếu hơn và màn 120Hz (chỉ đo đến mức trần 60Hz).

### Tham khảo từ bản kính cũ

Bản kính cũ nằm ở commit `42efb8a`. Xem bằng lệnh `git show 42efb8a:cvat-ui-integration/src/liquid-glass/liquid-glass.scss`.

- **Dùng lại:** mixin `lg-blur`, gồm `@supports` và nhánh dự phòng cho `prefers-reduced-transparency`.
- **Không dùng lại:**
  - gradient trên nút,
  - radial highlight,
  - glow màu accent,
  - wallpaper gradient,
  - `ambient.ts` và `pointer-fx.ts`.

## Hiện trạng (ghi nhận ngày 2026-12-03)

- **Lớp theme hiện tại là bản phẳng unslop, 1573 dòng SCSS.** Bản này đã phủ:
  - token sáng/tối, header, sidebar, toolbar trái, segmented control,
  - view panel, chip trên canvas, popup, modal/drawer, control,
  - trang danh sách, và các chỉnh màu cho dark mode.

  Bản này chưa dùng blur nào. Các token phẳng sẽ thành giá trị đặc cho phương án dự phòng.
- **Accessibility ở màn annotation còn rất yếu:**
  - Trong `annotation-page/**/*.tsx` chỉ có 1 `aria-label` và 1 `aria-pressed`.
  - Các công cụ ở toolbar trái (ví dụ `cursor-control.tsx`) là `<Icon onClick>`, tức một `span`. Chúng không có tên
    cho trình đọc màn hình và không focus được bằng bàn phím.
  - 37 file trong `annotation-page` dùng `Icon` theo kiểu này.
- **Responsive của CVAT:** chỉ có một breakpoint `$scroll-breakpoint: 1300px` (`base.scss`) và một media query ở
  `webhooks-page`. Bố cục annotation chưa được tính cho cửa sổ dưới 1300px.
- **Chuyển động:** theme có xử lý `prefers-reduced-motion` và tắt transition khi đổi theme.
  - Segmented control có thumb trượt (`segmented.ts`).
  - Popover và dropdown vẫn dùng animation mặc định của antd.

## Giai đoạn 1: Dựng khung và giao diện (`apple-design`, `adapt`)

**Đầu vào:**
- Chụp ảnh hiện trạng, lưu vào `docs/archive/ui-baseline/`, cho:
  - màn P0 ở cửa sổ 1920, 1440, 1280 và 1024px,
  - màn P1 ở 1440 và 768px,
  - trang đăng nhập ở 375px.
- Mỗi khung chụp cả theme tối lẫn sáng.

**Hệ vật liệu kính (làm đầu tiên):**

1. Thêm token cho ba bậc kính: nền, blur, cạnh sáng và bóng.
2. Thêm mixin `lg-material($tier)`, gồm `@supports`, `prefers-reduced-transparency` và `prefers-contrast` như
   mục [Phương án dự phòng](#phương-án-dự-phòng-bắt-buộc).
3. Thêm nền trang tĩnh, có sắc độ rất nhẹ theo tone.
4. Áp kính theo bảng vị trí đặt kính: chip trên canvas, tooltip, popover, modal, drawer. Header, sidebar và thẻ giữ màu đặc.
5. Đo FPS trên canvas ngay sau bước 4, trước khi làm tiếp. Nếu vượt ngân sách thì xử lý theo mục hiệu năng.

**Màn annotation 3D (P0):**

1. **Top bar.** Gom thành 3 nhóm cố định:
   - Trái: Menu, Save, Undo / Redo.
   - Giữa: điều khiển player và số frame.
   - Phải: chọn workspace, Filters, Auto Label, Info.

   Dưới 1280px, các nút ít dùng chuyển vào một menu "Thêm". Phần này cần lớp patch.

   Số đo ngày 2026-12-03, sau khi tách Auto QC và Timing thành nút riêng:
   - Bên phải có 6 nút: Auto Label, Auto QC, Timing, Fullscreen, Info, Filters, cùng ô chọn workspace.
   - Ở 1440px top bar vừa khít.
   - Ở 1280px top bar rộng 1416px, tràn 136px. Trước khi tách đã tràn sẵn khoảng 24px, chủ yếu do nhóm player
     rộng 665px.
   - Gom lại top bar là việc đầu tiên của P0.

   **Đã làm ngày 2026-12-03** (chỉ sửa lớp theme, chưa cần patch):
   - Hai nhóm hai bên giữ nguyên kích thước. Nhóm player chiếm phần còn lại (`contain: inline-size`).
   - Thanh trượt co từ 350px xuống tối thiểu 140px.
   - Dưới 1280px, nút trên header chỉ còn icon rộng 40px. Tên nút vẫn có cho trình đọc màn hình và trong tooltip.
     Ô chọn workspace còn 112px.
   - Kết quả đo:

     | Độ rộng | Kết quả |
     | --- | --- |
     | 1920 | thanh trượt 350px |
     | 1440 | thanh trượt 350px |
     | 1280 | vừa khít, đủ chữ, thanh trượt 214px |
     | 1279 | chế độ chỉ icon, thanh trượt 350px |

     Top bar cần tối thiểu 751px khi có chữ, 560px khi chỉ icon.
   - 1024px: cả trang từng rộng 1100px. Nguyên nhân là header điều hướng chung của CVAT (logo, Projects … Analytics,
     nút theme / GitHub / help, menu user), không phải phần làm việc: trang annotation chỉ cần 560px. Dưới 1280px,
     các mục điều hướng dùng padding 10px, khoảng cách 2px, và menu user chỉ còn icon (tên vẫn có cho trình đọc
     màn hình). Header còn khoảng 890px, nên ở 1024 trang không tràn nữa. Canvas 3D được khoảng 480px, sidebar
     giữ 320px: thu hẹp sidebar không làm lưới canvas rộng thêm, và người dùng vẫn thu gọn được sidebar.
2. **Toolbar trái.**
   - Nhóm công cụ theo việc: chọn / di chuyển, vẽ cuboid, nhóm / gộp / tách, công cụ khác. Giữa các nhóm có
     khoảng cách.
   - Công cụ đang chọn dùng nền accent nhạt, icon màu accent.
3. **Sidebar phải.**
   - Độ rộng `clamp(280px, 22vw, 360px)`.
   - Dưới 1280px, sidebar thu gọn được và trả chỗ cho canvas.
   - Danh sách object: dòng gọn, tên nhãn và ID dùng `tabular-nums`, các nút khoá / ẩn / màu cố định ở cột phải.
4. **View panel và ảnh camera.**
   - Khoảng cách giữa các panel đều nhau (8px).
   - Tiêu đề view (Top / Side / Front) là chip nhỏ góc trên trái.
   - Ảnh camera cố định tỉ lệ khung, không giật bố cục khi đổi frame.
5. **Typography:** thang chữ 12 / 13 / 14 / 16 / 20, Inter. Số liệu (frame, ID, kích thước hộp) dùng `tabular-nums`.

**Màn P1:**

- Header cao 48px, gồm logo, điều hướng chính và cụm phải: đổi theme, organization, tài khoản.
- Danh sách task / job / project:
  - Từ 1300px: thẻ dạng lưới.
  - Từ 768 đến 1299px: một cột.
  - Bộ lọc và sắp xếp nằm trên một hàng, xuống dòng khi hẹp.
- Trang task: danh sách job dạng bảng với cột trạng thái rõ ràng, có chữ đi kèm màu.
- Trang đăng nhập: một cột, chạy được ở 375px.

**Phạm vi `adapt`:**

| Màn | Độ rộng hỗ trợ |
| --- | --- |
| Màn annotation | 1024 đến 1920px trở lên. Điện thoại không phải mục tiêu, vì gán nhãn 3D cần chuột và bàn phím. |
| Trang danh sách và form | Từ 768px |
| Đăng nhập | Từ 375px |

Dùng `@media (pointer: coarse)` để tăng vùng bấm lên 44px cho máy có màn cảm ứng.

**Xong khi:**

- Các màn P0 và P1 không bị cắt mất nội dung hay chồng lấn ở mọi độ rộng trong bảng trên, cả theme tối lẫn sáng.
- Không có tấm kính nào nằm chồng lên một tấm kính khác.
- FPS khi xoay camera giảm không quá 10% so với lúc tắt kính.
- Cả 5 patch đều áp được. `build-and-deploy.sh --ui-only` chạy thành công.
- Ảnh chụp sau khi sửa được đặt cạnh ảnh hiện trạng để so sánh.

## Giai đoạn 2: Tương tác (`emil-design-eng`, `interaction-design`)

**Bảng trạng thái:** mỗi dòng phải có đủ trạng thái, hoặc ghi rõ vì sao không cần.

| Thành phần | Loading | Rỗng | Lỗi + cách sửa | Thành công / phản hồi |
| --- | --- | --- | --- | --- |
| Mở job | khung giữ chỗ cho 4 view và sidebar, không nháy trắng | | job lỗi → về trang task, có nút thử lại | |
| Đổi frame (tải point cloud) | chỉ báo nhỏ ở góc view, giữ frame cũ đến khi frame mới sẵn sàng | | lỗi tải frame → thông báo kèm số frame và nút thử lại | |
| Lưu annotation | nút Save báo đang lưu, giữ nguyên độ rộng | | lỗi lưu → thông báo không tự tắt, nút Lưu lại | "Đã lưu" hiện tạm cạnh nút |
| Danh sách object | | "Chưa có object" kèm gợi ý phím N để vẽ | | object vừa tạo được highlight ngắn |
| Danh sách task / job / project | khung giữ chỗ cho thẻ | trạng thái rỗng kèm nút tạo mới | lỗi tải danh sách → Thử lại | |
| Thông báo (antd notification) | | | lỗi phải nói cách khắc phục | không che toolbar hay sidebar |

**Chuyển động:** mọi giá trị lấy từ token sẵn có.

- **Không animate thao tác lặp nhiều lần:** đổi frame, chọn công cụ, chọn object trong danh sách, phím tắt. Phản
  hồi phải tức thì.
- **Popover, dropdown, menu, modal:** dùng kiểu "hiện vật liệu" chứ không chỉ fade.
  - Mở ra từ phía nút bấm (`transform-origin` theo vị trí).
  - Scale 0.97 → 1, opacity và độ blur cùng tăng trong 150ms.
  - Đóng nhanh hơn, 100ms.
  - Nếu animate độ blur làm giật trên canvas, chỉ giữ scale và opacity.
- **Đổi sáng/tối:**
  - Hiện tại transition bị tắt khi đổi theme, nên độ sáng nhảy đột ngột.
  - Thay bằng crossfade 200ms của cả trang (View Transitions API nếu trình duyệt hỗ trợ).
  - Khi `prefers-reduced-motion` thì đổi ngay.
- **Tooltip:** lần hover đầu có độ trễ. Hover sang nút kế bên thì hiện ngay, không trễ.
- **Nút khi nhấn:** `scale(0.97)` trong 100ms. Không áp cho nút player và nút trong toolbar.
- **Sidebar và panel thu gọn:** chuyển `grid-template-rows` hoặc `width`, ngắt được giữa chừng.
- **Segmented thumb:** giữ cách trượt hiện tại. Kiểm tra nó vẫn ngắt được giữa chừng.
- **`prefers-reduced-motion: reduce`:** bỏ scale và dịch chuyển, chỉ giữ đổi opacity.

**Đã làm ngày 2026-12-03** (lớp theme + patch mới `ui-rebuild.patch`, áp sau `review-tools.patch`):

| Thành phần | Trước | Sau |
| --- | --- | --- |
| Đổi frame | mỗi lần F / D, cả 4 view bị phủ lớp mờ 50% kèm spinner nên canvas nháy | lớp phủ trong suốt (vẫn chặn thao tác đến khi frame sẵn sàng), frame cũ vẫn hiện. Chỉ view phối cảnh có chip "Loading frame", và chỉ khi tải lâu hơn 300ms |
| Lưu | mỗi lần Ctrl+S bật modal chặn màn hình, chữ nút đổi "Save" → "Saving..." làm nút đổi độ rộng, lưu xong không báo gì | modal vẫn chặn ngay nhưng chỉ hiện sau 400ms. Nút giữ 104px: icon xoay + "Saving…", rồi dấu tích + "Saved" trong 2 giây (cả `role=status` cho trình đọc màn hình). "Saved" chỉ hiện khi không còn thay đổi chưa lưu |
| Lỗi lưu / mở job / tải frame / tải danh sách | "Could not save annotations", "Error during fetching a job", ... | thông báo nói cách khắc phục, ví dụ "Your changes are still in this tab: check the connection, then press Save again". Thông báo lỗi vốn không tự tắt |
| Danh sách object rỗng | trống trơn | "No objects on this frame" + gợi ý vẽ cuboid, chạy Auto Label, hoặc kiểm tra Filters |
| Thông báo | đè lên nút trên header | mở dưới header (56px), trong màn annotation dưới top bar (104px) |
| Tooltip | lần nào cũng trễ 250ms | lần đầu trễ 250ms; trong 300ms sau khi một tooltip đóng, tooltip kế bên hiện ngay, không animation |
| Popover, dropdown, select, modal | antd: zoom từ scale(0.8) / scaleY(0.8), modal phóng từ vị trí chuột | scale 0.97 → 1 + opacity, 150ms vào / 100ms ra. Popup giữ gốc phía nút bấm, modal mở từ tâm |
| Nút khi nhấn | không phản hồi | `scale: 0.97`, trừ chip trên canvas |
| Đổi sáng/tối | độ sáng nhảy đột ngột | crossfade 200ms bằng View Transitions; đổi ngay khi `prefers-reduced-motion` |

`prefers-reduced-motion: reduce` bỏ scale, chỉ giữ opacity.

Chưa làm (ghi lý do):
- Khung giữ chỗ khi mở job và ở danh sách task / job / project: CVAT vẫn dùng spinner giữa trang. Muốn có khung
  giữ chỗ thì phải viết lại trang danh sách, nên để sau.
- Highlight object vừa tạo: CSS không phân biệt được item mới tạo với item được dựng lại mỗi lần đổi frame,
  nên nếu làm bằng CSS thì mọi lần F / D đều nháy. Cần patch theo dõi clientID mới.
- Lỗi tải danh sách chưa có nút Thử lại ngay trong trang, mới chỉ có thông báo bảo tải lại trang.

**Xong khi:**

- Mọi ô trong bảng trên đều có trạng thái hiển thị thật. Ép lỗi bằng cách chặn request trong trình duyệt.
- Không còn trạng thái nào chỉ được báo bằng chuyển động.
- Chạy `emil-design-eng` để review, kết quả là bảng Before / After cho từng thay đổi.

## Giai đoạn 3: Rà soát (`better-interface`, `better-accessibility`)

`better-interface` nạp lần lượt các skill accessibility → layout → writing → typography → colors → ui → motion,
rồi gộp kết quả thành một bảng, tối đa 15 phát hiện, xếp HIGH / MEDIUM / LOW.

**Thứ tự rà:**
1. Luồng annotation 3D: mở job → vẽ cuboid → sửa → lưu.
2. Các màn P1.
3. Các màn P2.

**Các lỗi đã biết, chắc chắn ở mức HIGH:**

- Công cụ ở toolbar và các nút icon trong top bar / sidebar không có accessible name và không dùng được bằng bàn
  phím. Cách sửa: dùng `<button>` có `aria-label` (lớp patch), giữ nguyên tooltip.
- Control không có focus ring nhìn thấy được, đặc biệt các chip trên canvas và nút trong danh sách object.
- Độ tương phản của 6 tổ hợp theme (2 chế độ × 3 tone):
  - chữ thân và chữ trên control đạt 4.5:1,
  - viền control và icon đạt 3:1,
  - chip nhãn có chữ đậm trên màu nhãn sáng.

  Với chữ trên kính, đo ở nền xấu nhất phía sau:
  - chip trên canvas: đo trên vùng point cloud dày đặc và sáng nhất, và trên vùng nền trống;
  - popover và tooltip: đo khi nằm trên vùng trắng nhất của trang (theme sáng) và trên canvas.
- Ba phương án dự phòng chạy đúng: `prefers-reduced-transparency`, `prefers-contrast: more`, và trình duyệt không
  có `backdrop-filter`. Giả lập bằng DevTools Rendering, hoặc tạm tắt `@supports`.
- Trạng thái chỉ báo bằng màu (object khoá / ẩn, trạng thái job) phải có thêm icon hoặc chữ.
- Bố cục phải dùng được khi zoom 200% (màn danh sách) và ở 1024px (màn annotation).

**Xong khi:**

- Lưu báo cáo ở `docs/archive/UI_REVIEW.md`.
- Sửa hết lỗi HIGH và MEDIUM, chạy lại review với kết quả `Approve`.
- Đi hết luồng annotation chỉ bằng bàn phím (trừ thao tác trên canvas 3D). Phím tắt CVAT vẫn chạy đúng.

**Đã làm ngày 2026-12-03:** báo cáo ở [UI_REVIEW.md](UI_REVIEW.md). Lần rà đầu ra
Block với 5 lỗi HIGH, rà lại sau khi sửa ra Approve, P2 vẫn Not reviewed.
- **Phím tắt CVAT:** chỉ nhường Tab / Shift+Tab / Space / Enter khi control đang `:focus-visible`. Sau khi click
  chuột thì mọi phím tắt vẫn như cũ.
- **F6 / Shift+F6:** đi qua các vùng của trang.
- **Icon bấm được:** player, toolbar, các nút trong hàng object và hàng nhãn, các view có `role="button"`, tên
  theo hành động và `aria-pressed`. Phần này nằm ở `src/liquid-glass/a11y-controls.ts`.
- **Reduced motion:** token antd `motion: false` khi bật `prefers-reduced-motion`.
- **Trang danh sách:** dưới 1024px không còn cuộn ngang (Tasks / Projects / Jobs ở 768px, Tasks ở 640px).

## Cách kiểm tra mỗi giai đoạn

- **Build:** `cvat-ui-integration/build-and-deploy.sh --ui-only`. Kiểm tra patch bằng `--stage-only <dir>`.
- **Trong browser pane:**
  - Mở một job nuScenes 3D có sẵn object, ở các độ rộng của giai đoạn 1.
  - Theme tối và sáng, ba tone (`?tone=aurora|ocean|sunset`).
  - So sánh kính với bản đặc (giả lập `prefers-reduced-transparency`).
  - Bấm nút đổi theme khi drawer Auto Label đang mở.
- **FPS:** dùng tab Performance của DevTools, hoặc một bộ đếm `requestAnimationFrame` chạy tạm qua
  `javascript_tool`. Đo lúc xoay camera 10 giây, khi bật kính và khi tắt kính.
- **Test:** `pytest tests/test_3d_platform_and_cvat_integration.py`. Test này chỉ kiểm tra `autolabel-ui.patch`
  và nút Auto Label, không kiểm tra theme. Phần theme phải kiểm tra bằng mắt trong trình duyệt.

## Thứ tự và cách gọi skill

Các skill đã nạp sẵn trong session này và các session mới.

1. **Giai đoạn 1:** gọi `/apple-design` để định hướng phân cấp cho màn P0, rồi `/adapt` để chạy qua bảng độ rộng.
2. **Giai đoạn 2:**
   - Gọi `/interaction-design` để lập bảng trạng thái.
   - Gọi `/emil-design-eng` để soát từng chuyển động.
   - Muốn có số liệu cụ thể (duration, easing) thì gọi `/better-motion`.
3. **Giai đoạn 3:** gọi `/better-interface` theo thứ tự rà ở trên. Muốn soát riêng bàn phím và ARIA thì gọi
   `/better-accessibility`.

Mỗi giai đoạn, và trong giai đoạn 1 là mỗi màn P0 / P1, nên là một commit riêng để dễ so sánh và hoàn tác.
