# Kế hoạch đưa các tool kiểu VinFast vào bản CVAT local

Tài liệu này là kế hoạch triển khai các tool trong [Tong_hop_tool_CVAT_VinFast.docx](Tong_hop_tool_CVAT_VinFast.docx)
lên bản CVAT đang chạy ở máy local. Mục 2 của file Word liệt kê 21 tool; ở đây mỗi tool được gắn vào một giai đoạn,
có danh sách file cần sửa, cách kiểm thử và điều kiện xong.

## 1. Hiện trạng local (kiểm tra ngày 2026-12-04)

| Thành phần | Hiện trạng |
| --- | --- |
| CVAT | v2.74.1, mã nguồn ở `~/cvat-day2`, chạy bằng docker compose |
| Giao diện | Image `sual/cvat-ui:v2.74.1-autolabel`, build bằng `cvat-ui-integration/build-and-deploy.sh` |
| Sidecar | Container `cvat_autolabel` (FastAPI, cổng 8766), đi qua traefik ở `/autolabel` |
| Dữ liệu | nuScenes-mini trong `datasets/nuscenes`, GT để đánh giá trong `datasets/nuscenes_cvat` |
| Pose | Header PCD có dòng `# NUSCENES_POSE:` (do `nuscenes_profile.py` ghi), nên đổi được sang toạ độ global |

**Cách build giao diện.** Script chép `cvat-ui`, `cvat-core`, `cvat-canvas3d`... từ `~/cvat-day2` sang một thư mục
tạm, rồi áp các patch theo thứ tự:

1. `autolabel-ui.patch`
2. `point-cloud-appearance.patch`
3. `liquid-glass.patch`
4. `review-tools.patch`
5. `ui-rebuild.patch`
6. `global-map.patch`

Sau đó script build image và `docker compose up`.

**Sidecar.** Sidecar đã có sẵn những gì các tool cần:

- Client CVAT: `download_job_frame`, `get_job_annotations`.
- Mẫu endpoint đọc point cloud của job rồi chạy thuật toán: `/api/qc/run` → `run_job_qc`, có cache theo frame.
- Image không mount code, nên mỗi lần sửa Python phải build lại.

**Chưa commit.** Các thay đổi sau đang nằm ngoài git:

- `global-map.patch` (untracked), và phần sửa `build-and-deploy.sh` để áp patch này.
- Phần bỏ chế độ KITTI và LiDAR-only.
- File Word tổng hợp.

## 2. Kiến trúc: chia việc giữa trình duyệt và sidecar

### Nguyên tắc

1. **Thuật toán cần point cloud viết bằng Python trong sidecar.** Gồm Snap, Fit ground, Snap the sequence và chấm
   điểm CheckID. Code đặt trong package mới `app/modules/lidar_3d/tools/`. Lý do:
   - Dùng lại được tracker, refiner, L-Shape và các hàm mặt đất đã có.
   - Test được bằng `unittest`.
   - Đo được trên GT nuScenes bằng chính code đó, giống cách VinFast đo “90%”.
2. **Sidecar không ghi vào CVAT.**
   - Giao diện gửi lên các box hiện tại (kể cả thay đổi chưa lưu) cùng `job_id` và frame.
   - Sidecar tải point cloud (có cache) rồi trả về box đề xuất và báo cáo.
   - Giao diện hiện bản xem trước, người dùng bấm Apply thì mới ghi.
   - Người dùng vẫn quyết định khi nào Save.
3. **Tool không cần point cloud chạy thẳng trong trình duyệt**: tô màu timeline, Sync size to all, đặt anchor,
   Multi-frame mode, Global map. Các tool này phản hồi ngay, không cần gọi mạng.
4. **Bảng giới hạn kích thước chỉ có một nguồn**: sidecar trả về qua `GET /api/tools/size-limits`. Số liệu lấy từ
   `_PRIOR_BOUNDS` trong `qc_rules.py`, có thể ghi đè bằng file `app/config/size_limits.json` khi có guideline thật.
5. **Thiếu dữ liệu thì báo lỗi**, không đoán. Ví dụ PCD không có pose, hoặc frame không tải được. Quy ước này giống
   pipeline auto label hiện tại.

### Ghi kết quả về CVAT: một lần Ctrl+Z cho cả lô

Đã kiểm tra trong `~/cvat-day2/cvat-core`:

| Cách | Ưu | Nhược |
| --- | --- | --- |
| `ObjectState.save()` từng frame | Giữ nguyên ID của track (#5 vẫn là #5) | Mỗi frame là một bước Undo |
| `job.annotations.commit(created, deleted, frame)` | Cả lô là một bước Undo (`COMMIT_ANNOTATIONS`) | Xoá rồi tạo lại nên track đổi ID |
| Transaction của history (`beginTransaction` / `endTransaction` trong `annotations-history.ts`) | Giữ ID **và** một bước Undo | Chỉ dùng nội bộ trong cvat-core, cần patch nhỏ để mở ra ngoài |

**Chọn cách thứ ba** (spike ở giai đoạn 0 đã chạy được, xem mục 6).

- `vf-tools.patch` mở hàm `job.actions.transaction(fn)` trong `cvat-core`. Hàm này gọi `beginTransaction`, chạy `fn`
  (các `ObjectState.save()`), rồi gọi `endTransaction`; nếu `fn` ném lỗi thì gọi `abortTransaction` để trả lại như cũ.
  Bước Undo có tên `Applied tool`.
- Transaction gốc của cvat-core bắt mọi thao tác phải cùng một frame. Patch thêm tuỳ chọn `multiFrame` cho
  `HistoryTransaction`; frame của bước Undo là frame đầu tiên được sửa, và Ctrl+Z đưa người dùng về frame đó.
- Mỗi `save()` trên track tạo keyframe, nên các frame sau đó đổi giá trị nội suy. Tool phải tính xong mọi giá trị
  đích từ trạng thái ban đầu rồi mới ghi, không đọc lại frame sau khi đã ghi frame trước.
- Ghi xong thì gọi `fetchAnnotationsAsync()` của cvat-ui để redux cập nhật danh sách object và lịch sử Undo; nếu
  không, nút Undo và Ctrl+Z chưa thấy bước mới cho tới lần đổi frame sau.

Riêng việc gộp track cho CheckID thì dùng `job.annotations.merge(states)` có sẵn. CVAT 3D đã có Merge control, và
gộp xong là một bước Undo (`MERGED_OBJECTS`).

### Bố cục code mới

```
cvat-ui-integration/
  src/vf-tools/                 # chép vào cvat-ui/src/vf-tools khi build (giống liquid-glass, review-log)
    api.ts                      # gọi sidecar: `${getAutoLabelDashboardUrl()}/api/tools/...`
    cuboid.ts                   # ObjectState.points <-> box (x, y, z, l, w, h, yaw, pitch, roll); đổi H giữ đáy
    apply.ts                    # ghi kết quả trong một transaction
    pcd.ts                      # tải PCD của frame + pose từ header, cache LRU (tách ra từ map-builder.ts)
    tools.ts                    # danh mục tool của menu Auto ▸ (id, nhóm, phạm vi, chạy ở sidecar hay trình duyệt)
    menu.tsx                    # các mục thêm vào menu ⋮ của box
    host.tsx, run.ts            # gắn trong workspace 3D: chạy tool, mở bảng xem trước, phím tắt
    preview-dialog.tsx          # bảng xem trước dùng chung (giống hộp thoại Snap sequence)
    dev-debug.ts                # chỉ bản dev: window.vfDebug
    limits.ts, timeline/        # giai đoạn 2
    anchors/                    # giai đoạn 3
    multi-frame/                # giai đoạn 5
    check-id/                   # giai đoạn 7
  vf-tools.patch                # chỉ nối dây: menu object, nút top bar, phím tắt, transaction trong cvat-core
app/modules/lidar_3d/tools/
  boxes.py                      # điểm CVAT <-> box9; mở rộng cvat_cuboid_to_box7 thêm pitch/roll
  pointcloud_cache.py           # LRU theo (job_id, frame), dùng client.download_job_frame + pose header
  base.py                       # ToolBox / ToolInput / ToolResult, danh sách tool (registered_tools)
  limits.py                     # bảng kích thước dùng chung cho QC, timeline và tool
  raise_test.py                 # tool thử của giai đoạn 1
  ground.py, snap.py, track.py, check_id.py
app/tools_api.py                # router /api/tools/*, gắn vào app/server.py
tests/test_tools_*.py
scripts/eval_tools.py           # đo trên nuScenes-mini, GT bị làm nhiễu
```

`vf-tools.patch` áp **sau** `global-map.patch` (bước `[UI 4f/5]` của `build-and-deploy.sh`). Cờ `--no-vf-tools` bỏ
qua bước này, giống `--no-review-tools`.

## 3. Các giai đoạn

Thứ tự ưu tiên theo mục 5 của file Word:

| Giai đoạn | Nội dung | Ưu tiên | Ước lượng (1 người) |
| --- | --- | --- | --- |
| 0 | Chuẩn bị: commit hiện trạng, vòng lặp phát triển nhanh, spike Undo, dữ liệu thử | — | 2 ngày |
| 1 | Nền chung: `vf-tools`, `/api/tools`, cache point cloud, menu Auto ▸ | — | 3–4 ngày |
| 2 | Timeline tô màu theo giới hạn kích thước, chip Size / Warning | 1 | 2–3 ngày |
| 3 | Fit ground (chuỗi fallback) + Ground anchor | 1 | 1–1,5 tuần |
| 4 | Snap this frame / Snap + measure size / Snap every box / heading | 2 | 1,5 tuần |
| 5 | Multi-frame mode | 2 | 1–1,5 tuần |
| 6 | Tool cho cả track: Snap the sequence, Fix 180°, Sync size, Analyze track | 3 | 2 tuần |
| 7 | Hoàn thiện Global map + CheckID | 3 | 2 tuần |
| 8 | Dashboard QC | 4 | 1 tuần |

Tổng cộng khoảng 10–12 tuần nếu một người làm. Nếu nhóm có ba người, có thể chia như sau:

- Một bạn làm giao diện: giai đoạn 2, 5 và phần UI của 7.
- Một bạn làm thuật toán: giai đoạn 3, 4, 6 và phần chấm điểm của 7.
- Một bạn làm tích hợp và đo đạc: giai đoạn 0, 1, 8 và `scripts/eval_tools.py`.

Từ giai đoạn 2 trở đi, các giai đoạn chỉ phụ thuộc vào giai đoạn 1, trừ ba chỗ: giai đoạn 4 dùng `ground.py` của
giai đoạn 3; giai đoạn 6 dùng `snap.py` và `ground.py`; giai đoạn 7 dùng `pcd.ts`.

---

### Giai đoạn 0. Chuẩn bị — xong ngày 2026-12-04

**Commit hiện trạng.** Đã commit, mỗi phần một commit: `3d04551` Global map, `2915b78` bỏ KITTI / LiDAR-only,
`b68b144` tài liệu.

**Vòng lặp phát triển giao diện** (không phải build image mỗi lần sửa). Script `cvat-ui-integration/dev-ui.sh`:

```bash
cd cvat-ui-integration
./dev-ui.sh stage      # dựng ~/cvat-ui-dev: CVAT + mọi patch, cài package (khoảng 30 giây khi cache đã có)
./dev-ui.sh serve      # webpack dev server ở http://localhost:3000, tự reload khi sửa
./dev-ui.sh export     # đưa thay đổi về repo: src/vf-tools/ và vf-tools.patch
./dev-ui.sh check      # dựng thử vào thư mục tạm để chắc mọi patch còn áp được
```

- Trong `~/cvat-ui-dev`, tag `vf-base` là CVAT + các patch cũ (chưa có vf-tools). Sửa file CVAT và
  `cvat-ui/src/vf-tools/` ở đó; `export` lấy `git diff vf-base` (trừ `vf-tools/`) làm `vf-tools.patch`, kể cả file
  mới. `stage` từ chối chạy nếu còn thay đổi chưa export (`stage --force` để bỏ qua).
- Đăng nhập: cookie của `localhost` dùng chung giữa các cổng, nên đã đăng nhập ở `:8080` thì `:3000` cũng vào được.
- CSRF: Django từ chối lệnh ghi có `Origin: http://localhost:3000`. Khi `stage`, script sửa proxy của webpack để gửi
  `Origin` của API. Sửa này nằm trong `vf-base`, không vào patch, không vào image.
- Proxy chuyển mọi đường dẫn chứa `/api/` sang `localhost:8080`, kể cả `/autolabel/api/...`, nên gọi được sidecar.
- Chỉ ở bản dev: `src/vf-tools/dev-debug.ts` gắn `window.vfDebug` (`store`, `job()`) để thử cvat-core từ console.
  Bản production không có.

**Vòng lặp phát triển sidecar.**

```bash
./cvat-ui-integration/build-and-deploy.sh --backend-only --dev   # một lần: nạp docker-compose.autolabel.dev.yml
docker restart cvat_autolabel                                    # sau mỗi lần sửa app/ hoặc pose_frustum/
```

- `docker-compose.autolabel.dev.yml` mount `app/` và `pose_frustum/` (chỉ đọc) vào `/app`. Sửa `requirements.txt` thì
  vẫn phải build image.
- Trong vài giây sau `docker restart`, Traefik trả trang HTML của CVAT cho `/autolabel/...` thay vì lỗi. Đợi sidecar sẵn
  sàng bằng `docker exec cvat_autolabel curl -s --retry 10 --retry-connrefused http://127.0.0.1:8766/api/capabilities`.

**Spike Undo.** Đã chạy được: một bước Undo cho 31 frame, ID không đổi, Save đúng. Chi tiết ở mục 6.

**Dữ liệu thử.** Hai task mới, mỗi task 41 frame nuScenes-mini đủ 6 camera, GT nằm trong `datasets/nuscenes_cvat`:

| Task / job | Scene | Vì sao chọn |
| --- | --- | --- |
| 68 / 61 | `scene-0655` | Bãi đỗ xe, nhiều xe đỗ thành hàng: thử Snap, Sync size, CheckID |
| 69 / 62 | `scene-0553` | Dốc nhất trong nuScenes-mini (mặt đất nghiêng trung bình 3,1°, tối đa 3,6°): thử Fit ground, pitch/roll |

- Task 68 có kết quả auto label (chế độ track, run `run_b0f6a768e5`) làm điểm xuất phát cho các tool: 277 track
  (183 car, 47 traffic_cone, 12 truck, 12 pedestrian...). Task 69 để trống cho việc thử ghi.
- Track bị đứt nhiều: 196 track chỉ dài 1–4 frame, 61 track 5–14 frame, 20 track 15–29 frame, không track nào từ 30
  frame. Track car dài nhất có 25 frame. Run này dùng code trong working tree (sidecar chạy `--dev`), gồm cả tracker
  static-first chưa commit. Đây là đầu vào cho việc sửa tracking và cho CheckID ở giai đoạn 7.
- Auto label trên CPU: 573 giây cho 41 frame, khoảng 14 giây một frame.
- Task 56 (`scene-0061`, 10 frame) là dữ liệu cũ, không sửa.

**Xong khi:** UI dev chạy ở cổng 3000 và thấy được sidecar; sửa Python có hiệu lực sau khi restart; spike Undo có kết
luận. Cả ba đã đạt.

### Giai đoạn 1. Nền chung — xong ngày 2026-12-04

**Giao diện (`cvat-ui-integration/src/vf-tools`, nối dây trong `vf-tools.patch`):**

- `api.ts`, `cuboid.ts`, `apply.ts`, `pcd.ts` như mục 2.
  - `pcd.ts` lấy phần tải PCD và đọc pose từ `map-builder.ts`. Global map giờ đọc frame qua `pcd.ts` (cache LRU
    120 frame), nên Multi-frame và các tool sau dùng chung, mỗi frame chỉ tải một lần.
- Menu ⋮ của box cuboid 3D (`object-item-menu.tsx`) có thêm **Open in Multi-frame mode**, **Set as ground anchor
  (Alt+B)**, **Sync size to all** và **Auto ▸** với bốn nhóm: This frame / Track / Ground anchors / Developer.
  - Nhóm Developer chỉ có ở bản dev, chứa tool thử **Raise box 10 cm (test)**.
  - Menu chuột phải trên canvas 3D hiện lại chính object item này, nên có cùng các mục, không cần gắn thêm.
  - Mục của tool chạy ở sidecar chỉ bật khi `GET /api/tools` có tool đó; tool chạy trong trình duyệt bật khi có
    trong `BROWSER_TOOLS`. Các mục chưa làm thì mờ, rê chuột thấy "Not available yet".
- Phím tắt Alt+B và Alt+F đã đăng ký (scope `3D_ANNOTATION_WORKSPACE`), hiện trong bảng phím tắt của CVAT. Hiện tại
  bấm thì báo "Ground anchors are not available yet"; giai đoạn 3 gắn việc thật.
- `preview-dialog.tsx`: dòng tóm tắt, bảng có ô chọn từng dòng, nút **Apply N frame(s)** (hoặc **Apply N box(es)**
  khi có nhiều object). Cột Points in box / Quality / Note chỉ hiện khi tool có trả về trường đó.
- `host.tsx` gắn một lần trong workspace 3D: tải danh sách tool, chạy tool, mở bảng xem trước, Apply bằng
  `applyProposals` (một bước Undo), rồi gọi `fetchAnnotationsAsync()`.
- Phạm vi của tool (`tools.ts`): `box` (box đang chọn ở frame này), `frame` (mọi box của frame), `track` (object
  đang chọn ở mọi frame nó hiện, kể cả frame nội suy).

**Sidecar:**

- `tools/boxes.py`: điểm cuboid CVAT `[x, y, z, rx, ry, rz, sx, sy, sz, …]` ↔ box9, góc theo thứ tự three.js
  `'XYZ'` (R = Rx·Ry·Rz, giống canvas 3D). Có `points_in_box`, `to_box_frame`, `bottom_centre`.
- `tools/pointcloud_cache.py`: LRU theo `(job_id, frame)`, 200 frame, tải song song 4 luồng (mỗi luồng một client
  CVAT). Frame thiếu `NUSCENES_POSE` thì báo lỗi rõ frame nào. Đổi cài đặt CVAT thì xoá cache.
- `tools/limits.py`, `GET /api/tools/size-limits?labels=...`: bảng `[min, max]` của l, w, h và `slack`.
  - `qc_rules.size_range` và `check_size` giờ đọc bảng này, nên Auto QC, timeline (giai đoạn 2) và tool dùng một
    nguồn. Không có file ghi đè thì số liệu giữ nguyên như trước.
  - File ghi đè `app/config/size_limits.json` (hoặc đường dẫn trong `AUTOLABEL_SIZE_LIMITS`) được đọc lại khi đổi;
    file hỏng thì bỏ qua, giữ bảng mặc định và ghi lý do vào `source`.
- `app/tools_api.py`: `GET /api/tools` (danh sách tool + thống kê cache) và `POST /api/tools/{id}`.
  - Request: `job_id`, `frame`, `frames`, `boxes: [{client_id, label, frame, points, server_id}]`, `options`.
  - Response: `proposals: [{client_id, frame, points}]`, `report: [...]`, `summary`, `elapsed_ms`.
  - Lỗi dữ liệu (thiếu pose, tham số sai) trả 400 kèm lý do; tool không có trả 404; box sai dạng trả 422.
- Tool mới chỉ cần một module trong `tools/` có `SPEC = ToolSpec(...)` và thêm vào `registered_tools()`.
- Test: `tests/test_tools_base.py` (16 test: box, cache, bảng kích thước, API qua CVAT giả).

**Đã kiểm tra trên job 61 (task 68), UI dev cổng 3000:**

- Menu ⋮ của track #99 hiện đủ mục, các tool chưa làm bị mờ.
- Raise box 10 cm chạy trên cả track (25 frame): xem trước đúng. Bỏ chọn frame 14 và 15 rồi Apply 23 frame: 23 frame
  nâng đúng 0,10 m, hai frame bỏ chọn giữ nguyên. Có một bước `Applied tool` trong cả cvat-core lẫn redux, ID
  server giữ nguyên. Một lần Ctrl+Z trả lại cả 23 frame và nhảy về frame 13. Không Save.
- Global map vẫn dựng được 41 frame qua `pcd.ts`.
- `dev-ui.sh check`: áp đủ 7 patch không lỗi. `tsc --noEmit` của cvat-ui không có lỗi.

### Giai đoạn 2. Timeline tô màu theo giới hạn kích thước

- **Đọc dữ liệu**: dùng `job.annotations.export()` để đọc keyframe của mọi track và mọi shape.
  - Kích thước giữa hai keyframe là nội suy tuyến tính, nên chỉ cần kiểm tra tại keyframe.
  - Tính lại khi annotation thay đổi, debounce khoảng 300 ms.
- **Luật**:
  - Đỏ: kích thước nằm ngoài [min, max] của class.
  - Cam: chỉ vượt trong vùng đệm (`SIZE_SLACK` 10%), hoặc lệch hơn 3% so với kích thước chung của track.
  - Luật lấy giống `check_size` và `check_track_sizes` để kết quả khớp với Auto QC.
- **Vẽ**:
  - Dải màu mỏng dưới thanh trượt của player. CVAT có sẵn chỗ cắm `annotationPage.player.slider` trong
    `player-navigation.tsx`; nếu chỗ cắm không đủ thì patch thẳng vào file.
  - Chip **Size:N** và **Warning over size:N** cạnh ô số frame; bấm chip để nhảy tới frame lỗi tiếp theo.
  - Khi rê chuột: dãy ô số frame tô màu.
- **Xong khi:** số frame lỗi trên timeline khớp với kết quả `/api/qc/run` (phần size) trên cùng job, và sửa một box
  thì màu đổi trong dưới 1 giây.

### Giai đoạn 3. Fit ground + Ground anchor — làm xong 2026-12-05, chưa đạt mức 90%

> **Đã làm** (số đo ở mục 6):
>
> **Sidecar:** `tools/ground.py` có đủ L1–L5. `tools/ground_tools.py` có hai tool:
>
> - **Fit ground**;
> - **Fit ground on the track**: làm mượt z, pitch, roll theo thời gian.
>
> **Ghi chú trên mỗi kết quả:**
>
> - nguồn mặt đất;
> - Δz;
> - pitch / roll;
> - tỉ lệ điểm của object nằm dưới đáy box.
>
> **Anchor lưu khác kế hoạch:**
>
> - Chỉ lưu id object, không lưu mặt phẳng: key `vf-ground-anchors:{job}` trong `localStorage`, gồm server id (client
>   id khi object chưa lưu) và label.
> - Trình duyệt gửi box của anchor ở các frame đang fit. Vì vậy sửa box anchor thì mặt đất đi theo.
>
> **Trong giao diện:**
>
> - Alt+B đặt hoặc bỏ anchor.
> - Alt+F lần đầu vào chế độ Follow; bấm box để chọn follower.
> - Alt+F lần nữa chạy Fit ground với nguồn ép về L3, chỉ dùng anchor đó.
> - Esc thoát; thanh hướng dẫn nằm dưới thanh công cụ.
>
> Code ở `vf-tools/anchors/`, `host.tsx`, `menu.tsx`.
>
> **Pitch/roll** ghi vào `rx`, `ry`. Canvas 3D vẽ đúng box nghiêng (đã xem trên job 61).
>
> **Nhánh vỉa hè 3b (2026-12-05), `kerb_plane` trong `ground.py`:** dành cho xe có một bên bánh trên đường, bên kia
> trên vỉa hè. Chạy sau khi L1 / L2 đã chọn được mặt đường. Với mỗi cạnh dài của box:
>
> - mặt đất ngay ngoài cạnh đó = trung vị lớp thấp nhất của vành khuyên, trong dải rộng 1 m;
> - điểm chạm bánh = điểm thấp thứ hai trong dải 0,5 m dọc cạnh, bên trong box.
>
> Điều kiện để nghiêng box:
>
> - box rộng từ 1,2 m (xe);
> - điểm chạm của mỗi bên cách mặt đất bên đó không quá 6 cm. Nếu không thì đó là gầm xe, bánh bị che, hoặc mép
>   vỉa hè nằm cạnh xe chứ không nằm dưới xe;
> - hai bên chênh nhau 10–35 cm.
>
> Khi đủ điều kiện, box nằm trên mặt phẳng đi qua hai đường bánh xe: dốc dọc theo mặt đường, roll theo độ chênh.
> Độ cao được so sau khi bỏ độ dốc dọc heading. Nhờ vậy một “mức” RANSAC nằm chéo qua mép vỉa hè không làm lệch số
> đo. Ghi chú kết quả có dạng `kerb: left wheels 15 cm up`.
>
> Test: `test_l1_car_with_one_side_on_the_kerb_is_rolled` (bậc 15 cm) và `test_a_wall_is_not_a_kerb` (bậc 60 cm).
> Số đo ở mục 6.
>
> **Chưa đạt:**
>
> - Mức ≥ 90% |Δz| < 10 cm so với GT chưa đạt (50,5%), vì chính GT và pose của nuScenes-mini lệch:
>   - mặt đất mỗi frame nghiêng 0,2–0,8°;
>   - đáy từng box GT lệch khoảng 10 cm so với mặt đất.
> - So với kết quả fit từ chính box GT thì 96,3% trùng trong 10 cm.

**Sidecar, `tools/ground.py`.** Hàm `fit_ground(box, frame, anchors, neighbours)` trả về box mới và báo cáo
`{source, dz, pitch, roll, n_points, rms}`. Các bước thử lần lượt:

| Bước | Nguồn | Dựa trên code có sẵn |
| --- | --- | --- |
| L1 | Vành khuyên quanh đáy box, frame hiện tại, RANSAC | `local_ground_z`, `fit_ground_plane` (qc_rules) |
| L2 | Như L1 nhưng gộp ±k frame lân cận đã đổi sang global | `pointcloud_cache` + pose header |
| L3 | Ground anchor: trung vị, hoặc nội suy theo đoạn nối hai anchor | mới |
| L4 | Mặt phẳng từ gốc LiDAR / ego | `_LocalGroundEstimator.plane_z` |
| L5 | Mặt nghiêng của cả map (điểm thấp nhất từng ô lưới) | lưới 4 m của `_LocalGroundEstimator` |

- Mỗi bước có điều kiện nhận: số điểm tối thiểu, phủ ít nhất 3 phía box, dốc dưới 15°, RMS dưới 5 cm.
- Sau khi fit thì kiểm tra lại: điểm của object chìm dưới đáy box dưới 2%.
- Nhánh vỉa hè (histogram hai đỉnh, roll theo hai bên bánh xe) để làm **sau**, thành 3b, khi L1–L5 đã đo xong.
- Endpoint `POST /api/tools/fit-ground` nhận `{boxes, anchors, track: bool}`.
  - Khi `track` bật thì làm mượt z, pitch, roll theo thời gian bằng `rts_smooth` hoặc median trượt.

**Giao diện:**

- **Fit ground** và **Fit ground on the track** trong menu Auto ▸.
- Sau khi chạy hiện thông báo giống VinFast: “Ground fitted on N frame(s). Road under the box. Δz …, pitch / roll …”.
- **Anchor**:
  - Lưu theo job trong `localStorage`, dạng `{client_id, frame, plane}` trong toạ độ global.
  - Alt+B bật hoặc tắt anchor; box anchor có nhãn ⚓#id.
  - Alt+F vào chế độ Follow: bấm box để thêm hoặc bớt follower, Alt+F lần nữa để chạy, Esc để thoát; có thanh hướng
    dẫn ở trên cùng.
  - Khi chạy Follow, sidecar gọi `fit_ground` với nguồn ép về L3. Nhờ vậy toán của anchor chỉ có một nơi.

**Ghi pitch/roll.** Điểm cuboid CVAT có `rx` và `ry`. Cần kiểm tra canvas 3D vẽ box nghiêng đúng. Pipeline auto
label vẫn chỉ xuất yaw, không đổi.

**Đo** (`scripts/eval_tools.py ground`):

- Lấy box GT của nuScenes-mini, dịch z ngẫu nhiên ±0,3–1,5 m, chạy `fit_ground`.
- Tính tỉ lệ |Δz đáy| < 10 cm, tách theo nguồn L1–L5.

**Xong khi:**

- Đạt ≥ 90% với |Δz| < 10 cm, ngang mức VinFast nói.
- Mỗi kết quả ghi rõ nguồn mặt đất.
- Một Ctrl+Z hoàn tác cả track.
- Có test cho từng bước fallback bằng point cloud tổng hợp: mặt phẳng nghiêng, vùng trống, nhiễu.

### Giai đoạn 4. Snap / Autofit cho một frame — làm xong 2026-12-05, chưa đạt mức 90%

> **Đã làm:** `tools/snap.py`, `tools/snap_tools.py` (Snap this frame, Snap + measure size, Snap every box) và
> `tools/heading.py` (Align heading to motion, Check heading). Khác hoặc thêm so với kế hoạch:
>
> **Hướng:** L-Shape cho kết quả thô, sau đó tìm lại trong ±2° với bước 0,1°. Lưới 2° cũ lệch 4–6°.
>
> **Đặt box:**
>
> - Box đặt theo mặt nhìn thấy: chỉ coi là thấy một mặt khi các điểm trong dải 0,3 m của mặt đó trải ra ít nhất 40%
>   bề ngang của mặt.
> - Cụm điểm dài hơn box thì lấy cửa sổ dày điểm nhất.
>
> **Kết quả đáng ngờ** (cụm điểm bị cắt, hoặc giữ heading cũ) thì box dịch tối đa 0,4 m.
>
> **Đo kích thước:**
>
> - Chỉ đo cạnh mà mặt của nó thấy được; danh sách cạnh đã đo nằm trong `measured`.
> - Chiều cao chỉ tính phần điểm liền nhau từ dưới lên (`connected_top`), để tán cây phía trên xe không bị tính vào.
>
> **Snap every box:**
>
> - Box đã snap thì giữ điểm của nó.
> - Box chưa snap vẫn giữ những điểm gần tâm của nó hơn, tính theo khoảng cách chuẩn hoá theo kích thước box.
> - Nhờ vậy xe đỗ sát nhau không ăn mất điểm của nhau.
>
> **Chưa đạt:**
>
> - Mức ≥ 90% tâm < 0,3 m chưa đạt:
>   - 68% khi giữ kích thước;
>   - 54% khi kích thước cũng bị làm nhiễu ±20%.
>   Một frame chỉ thấy một phần xe, nên đo kích thước sai khoảng 10%.
> - Box không nuốt sang xe bên cạnh: số cặp box chồng nhau không tăng (59 → 53).

**Sidecar, `tools/snap.py`:**

1. Lấy điểm trong hình trụ quanh tâm box, bỏ điểm mặt đất (dùng `ground.py`) và điểm quá cao so với class.
2. Phồng dần từ tâm theo voxel 0,1–0,2 m.
   - Dừng khi hết voxel lân cận, khi box vượt kích thước tối đa của class, khi gặp khe trống dọc trục dài (xe đỗ
     sát nhau), hoặc khi gặp điểm đã thuộc box khác.
3. Fit hướng bằng L-Shape (`pose_frustum/box_fitting/l_shape_fitter.py`).
   - Giữ kích thước (**Snap this frame**) hoặc đo lại rồi kẹp trong [min, max] (**Snap + measure size**).
4. Căn box theo mặt nhìn thấy (logic của `_reanchor_xy` trong `track_anchor_refiner.py`), rồi gọi `fit_ground`.
5. Báo cáo từng box: “Points in box” trước → sau, Quality, và ghi chú `guessed (no cluster)` / `cut` / `class`.
   - Không tìm được cụm điểm thì không sửa box.

Hai tool hướng (cần vị trí box ở các frame lân cận, UI gửi kèm trong request):

- **Align heading to motion**: dùng hiệu vị trí trong toạ độ global; bỏ qua khi tốc độ dưới khoảng 1 m/s.
- **Check heading**: báo khi yaw lệch hướng chuyển động quá 30° hoặc gần 180°.

**Snap every box of this frame**: chạy lần lượt từ box nhiều điểm nhất, điểm đã có chủ thì loại ra.

**Đo** (`scripts/eval_tools.py snap`):

- Làm nhiễu GT: tâm ±0,5 m, yaw ±15°, kích thước ±20%.
- Dùng các hàm có sẵn trong `nuscenes_eval.py` để so trước và sau Snap: IoU 3D, ASE, AOE, sai số tâm.

**Xong khi:** ≥ 90% box có sai số tâm < 0,3 m sau Snap, và không box nào bị nuốt sang xe bên cạnh trên scene có xe đỗ
thành hàng.

### Giai đoạn 5. Multi-frame mode

Toàn bộ chạy trong trình duyệt, trong `vf-tools/multi-frame/`. Đây là một lớp phủ toàn màn hình giống Global map
(dùng `createPortal`), mở bằng nút trên top bar hoặc mục **Open in Multi-frame mode**.

**Thanh công cụ:**

- Exit multi-frame mode.
- Chọn object, hiện dạng “#id label (N f)”.
- Grid · 10 / Grid · 30, Row, Pin.
- Phân trang “P x/y · F#a-b”.
- Menu Auto Tools, gọi đúng các action của giai đoạn 3, 4 và 6.

**Mỗi ô:**

- Ba view Top / Side / Front, vẽ bằng Canvas 2D. Trình duyệt chỉ cho khoảng 16 WebGL context cùng lúc, nên không dùng
  WebGL cho 30 ô.
- Point cloud được cắt quanh box và xoay theo yaw.
- Frame không có object thì ô màu xám; frame có lỗi kích thước (giai đoạn 2) thì viền đỏ.
- Bấm vào ô thì CVAT chuyển tới frame đó (`changeFrameAsync`).

**Sửa trực tiếp trong ô** (kéo góc ở Top, kéo cạnh ở Side/Front) để làm **5b**, sau khi bản chỉ xem đã dùng ổn.

**Xong khi:** Grid · 30 của một track 40 frame vẽ xong trong dưới 2 giây khi đã có cache, và các tool Auto chạy được từ
thanh công cụ.

### Giai đoạn 6. Tool cho cả track — làm xong 2026-12-05

> **Đã làm:** `tools/track.py` có **Snap the sequence**, **Fix 180° flips**, **Align heading to motion (track)**,
> **Analyze track**. **Sync size to all** chạy trong trình duyệt (`vf-tools/sync-size.ts`). Khác kế hoạch:
>
> **Khoá kích thước:**
>
> - Mỗi cạnh lấy weighted quantile 0,6 (trọng số là quality).
> - Chỉ dùng các frame đo được cạnh đó và có cụm điểm nằm trong box của người gán nhãn.
> - Cạnh không frame nào đo được thì giữ trung vị kích thước của các box.
>
> **Làm mượt** dùng một hàm mới, `rts_weighted`, thay cho `rts_smooth`. Đây là Kalman + RTS có độ tin riêng cho từng frame:
>
> - Frame snap được: sai số chuẩn 0,1–0,5 m, tuỳ quality.
> - Frame không có điểm: dùng box của người gán nhãn với sai số chuẩn 0,6 m.
> - Frame snap lệch quá 3σ khỏi đường đã làm mượt bị loại.
> - Frame snap dịch quá xa, hoặc có cụm điểm nằm ngoài box của người gán nhãn, cũng không được dùng.
>
> **Track đứng yên** (quãng đi theo bình phương tối thiểu dưới 1 m):
>
> - Dùng trung vị có trọng số làm vị trí chung.
> - Lấy yaw theo trục chung; chiều đầu xe theo số đông box của người gán nhãn.
>
> **Lặp** tối đa 3 vòng, dừng khi mọi frame đổi dưới 5 cm. Sau đó chạy Fit ground on the track.
>
> **Fix 180°:** khi ít nhất 80% track chạy ngược hướng mũi xe thì chỉ ghi “reversing?” và không sửa.
>
> **Analyze track** chỉ đọc, báo:
>
> - flip;
> - kích thước ngoại lai;
> - tốc độ nhảy (giới hạn gia tốc theo nhóm class, bước nhảy ít nhất 3 m/s);
> - frame thiếu;
> - box không có điểm.
>
> **Sync size to all:** giữ mặt quay về phía sensor theo từng trục, và giữ đáy box.
>
> **Hàm dùng chung (2026-12-05):** `app/modules/lidar_3d/track_math.py` gom các hàm tính trên mảng numpy:
>
> - `axis_yaw`, `axis_offsets`, `axis_angle_diff`, `interp_angle`;
> - `weighted_quantile`, `weighted_median`;
> - `rts_smooth` (một mức nhiễu cho mọi frame) và `rts_weighted` (mỗi frame một mức nhiễu).
>
> Tracker giữ tên cũ (`_axis_yaw`...) làm bí danh. Refiner và `ground_tools.py` bỏ bản sao trung vị có trọng số
> của mình. `tools/track.py` không còn import tên private của tracker. Output auto label không đổi: scene-1077 và
> scene-0796 ra đúng các box như trước.
>
> **Đã kiểm tra trên job 61:**
>
> - Snap the sequence 16 frame: Apply là một bước Ctrl+Z, box nghiêng vẽ đúng.
> - Lần đầu mất 22,7 giây vì tải 19 PCD từ CVAT; khi đã có cache mất 3,1 giây.
>
> **Chưa kiểm:** “chip Size về 0” chưa kiểm vì cần chip của giai đoạn 2.

**Sidecar, `tools/track.py`.** Hàm `snap_sequence(track_boxes, ...)` trả về đề xuất cho từng frame và một dòng tóm
tắt giống hộp thoại của VinFast (points in box, size, ground, seed, số vòng lặp). Thứ tự xử lý:

1. Đổi các box sang toạ độ global.
2. Chạy Snap từng frame.
3. Chọn frame seed.
4. Khoá kích thước cho cả track.
5. Frame không có cụm điểm thì nội suy bằng Kalman + RTS.
6. Đồng thuận yaw theo trục.
7. Fit ground cho cả track.
8. Lặp lại tới khi ổn định.

Dùng lại code có sẵn:

- `rts_smooth`, `_axis_yaw`, `_weighted_quantile` (khoá kích thước) trong `nuscenes_tracker.py`.
- `_obs_quality` (chọn frame seed) và `_reanchor_xy` trong `track_anchor_refiner.py`.
- `ego_motion.py`.

Các hàm này hiện nhận `FrameCandidate3D` / `CuboidPrediction3D`. Cần tách phần tính toán thuần thành hàm nhận mảng
numpy, để dùng chung cho pipeline auto label và cho tool. Test hiện có phải vẫn qua.

**Các tool còn lại:**

- **Fix 180° flips** và **Align heading to motion (track)**: chạy ở sidecar, dùng cùng phần heading.
- **Sync size to all**: chạy trong trình duyệt. Lấy kích thước của box đang chọn áp cho mọi frame, giữ cố định mặt
  nhìn thấy và đáy box.
- **Analyze track**: chạy `check_track_flips`, `check_track_sizes`, kiểm tra vận tốc nhảy bất thường, liệt kê frame
  thiếu. Hiện kết quả trong `preview-dialog`, chỉ đọc.

**Giao diện:** dùng `preview-dialog.tsx`, với các cột Object / Frame / Points in box / Quality / Keyframe /
Pitch / roll / Note. Thời gian chạy:

- Track 91 frame lần đầu phải tải point cloud, có thể mất 10–30 giây.
- Bản đầu gọi đồng bộ, có thanh tiến độ, timeout 120 giây.
- Nếu chậm quá thì chuyển sang chạy nền, rồi giao diện hỏi lại kết quả theo id.

**Đo:**

- Làm nhiễu GT theo từng frame của track, so ADE / ASE / AOE trước và sau.
- Trên task thật: chip Size của track về 0 sau Snap the sequence.

**Xong khi:** cả hai điều trên đạt, Apply là một bước Ctrl+Z, và các track đứng yên không bị kéo lệch.

### Giai đoạn 7. Global map + CheckID — phần chấm điểm xong 2026-12-05, phần UI đang làm

> **Đã làm (chấm điểm, `tools/check_id.py`):**
>
> **Cặp ứng viên:** A kết thúc, B bắt đầu trong vòng 20 frame, cùng nhóm class.
>
> **Δ:** trung bình hai sai số, đo trong toạ độ global với giả định vận tốc không đổi:
>
> - dự đoán tiến từ cuối A tới đầu B;
> - dự đoán lùi từ đầu B về cuối A.
>
> **Mức cho phép theo nhóm** (cộng thêm theo mỗi giây mất dấu):
>
> | Nhóm | Mức cho phép |
> | --- | --- |
> | Xe | 1,5 m + 1,0 m/s |
> | Xe hai bánh | 1,0 + 0,8 |
> | Người đi bộ | 0,5 + 0,5 |
> | Khác | 0,5 + 0,3 |
>
> Nhờ mức cho phép theo nhóm, người đi bộ không còn chiếm đầu danh sách.
>
> **Điểm:** trung bình nhân có trọng số của năm phần:
>
> - vị trí 0,4;
> - độ dài khoảng mất 0,15;
> - kích thước 0,2;
> - heading 0,15;
> - vận tốc 0,1.
>
> **Vật che:** đoạn từ LiDAR tới vị trí dự đoán cắt box nào trên BEV thì box đó là vật che.
>
> **Ghép cặp:** tham lam, mỗi track chỉ ghép với một track; nối được từ 3 track trở lên thì thành chuỗi.
>
> **Endpoint:**
>
> - `POST /api/tools/check-id`: response `{pairs, chains, reviewed, summary}`, theo đúng định dạng
>   `vf-tools/check-id/api.ts` đang đọc.
> - `POST /api/tools/check-id/review`: quyết định `merged` / `rejected` / `dismissed` / `reopen`; quyết định khác
>   trả 422.
> - `GET /api/tools/check-id/{job_id}/reviewed`.
>
> **Lưu trữ:** file `workspaces/check_id/{job_id}.json`, khoá theo server id vì client id đổi mỗi lần tải trang. Cặp
> đã duyệt không được đề xuất lại.
>
> **Thử trên job 61 (277 track):**
>
> - Kết quả: 76 cặp, 14 chuỗi.
> - Thời gian: lần đầu 14 giây (tải PCD để lấy pose), khi đã có cache 3,1 giây.
> - Sau khi cache tải theo chunk (xem dưới): lần đầu còn 3,4 giây, vẫn 76 cặp / 14 chuỗi.
>
> **Tải theo chunk (`pointcloud_cache.py`):** khi thiếu từ 3 frame trở lên, cache tải cả chunk dữ liệu của CVAT
> (`/api/jobs/{id}/data?type=chunk`, một zip tới `chunk_size` frame) thay vì từng frame.
>
> - Job 61: 41 frame trong 2 giây, so với 0,6–1,5 giây mỗi frame khi tải lẻ.
> - Mỗi job kiểm tra một lần: frame đầu lấy từ chunk phải có cùng pose với frame tải lẻ. Sai thì quay về tải từng
>   frame và không thử chunk nữa cho job đó. Job liệt kê frame lẻ (`included_frames`) cũng tải từng frame.
>
> **Còn cho phần UI:**
>
> - Panel hiện lưu quyết định trong `localStorage` và chưa gọi `/check-id/review`; cần nối vào.
> - Panel có timeout 60 giây. Với chunk, job 61 (41 frame) chạy lần đầu 3,4 giây, nên job dài vài trăm frame vẫn
>   trong giới hạn.
>
> **Đo trên output thật của tracker (2026-12-05):** precision thấp hơn nhiều so với khi đo trên track GT bị cắt.
> Phần lớn đề xuất sai liên quan tới track không khớp object GT nào. Số đo ở mục 6.

**Global map:**

- Đưa `global-map.patch` vào `vf-tools`, dùng `pcd.ts` chung.
- Thêm lọc theo **#ID** và quỹ đạo của object đang chọn.
- Thêm nút **CheckID (N)**.

**Sidecar, `tools/check_id.py`:**

- **Tìm cặp ứng viên**: track A kết thúc, track B bắt đầu trong khoảng G_max frame sau; cùng nhóm class; không có frame
  nào hai track cùng xuất hiện.
- **Δ**: khoảng cách giữa vị trí dự đoán (vận tốc không đổi, toạ độ global) và vị trí thật của B.
- **Vật che**: bắn tia từ LiDAR tới vị trí dự đoán, cắt box nào thì box đó là vật che (“Hidden behind #id”).
- **Điểm**: kết hợp Δ, độ dài khoảng mất, độ giống kích thước, độ giống yaw, vận tốc trước và sau.
- **Chuỗi**: A → B → C gom thành “Chain”.
- Endpoint `POST /api/tools/check-id`. Giao diện gửi toàn bộ track của job (kể cả thay đổi chưa lưu).
- Danh sách đã duyệt (Reviewed / Reject) lưu ở `workspaces/check_id/{job_id}.json` để không đề xuất lại.

**Giao diện (panel trong Global map):**

- Hai tab To review / Reviewed.
- Mỗi thẻ cặp có Check / Merge / Reject; mỗi chuỗi có Dismiss.
- **Check**: phóng tới cặp, hiện box frame cuối của A và frame đầu của B, có Play the link.
- **Merge**: `job.annotations.merge([A, B])`.
- **Xem camera**: bản đầu chỉ chuyển CVAT tới frame và mở ảnh camera đang có (review-tools). Hộp thoại 8 camera riêng
  để làm sau.

**Đo:**

- Trên nuScenes-mini, cắt các track GT (bỏ 5–20 frame giữa chừng, đổi ID đoạn sau).
- Tính precision và recall của các đề xuất Merge.
- Đo thêm trên output thật của tracker, so với `instance_token`.

**Xong khi:** precision ≥ 0,9 ở top đề xuất, và Merge / Reject được lưu lại.

### Giai đoạn 8. Dashboard QC — xong 2026-12-05

> **Đã làm:** thẻ **QC overview** đứng đầu cột công cụ của dashboard `/autolabel`. Nút **Build overview** gọi
> `POST /api/qc/dashboard` (`app/pipeline/qc_dashboard.py`). Không ghi gì vào CVAT.
>
> **Lỗi theo loại**, mỗi dòng có số lượng và các frame; bấm vào thì mở CVAT tại frame đầu:
>
> - kích thước (`size_abnormal`, `track_size`);
> - nổi / chìm;
> - trùng;
> - lật heading;
> - nghi đổi ID (số cặp CheckID).
>
> **Auto label phải sửa bao nhiêu:** CVAT đổi source của object từ `auto` sang `semi-auto` ngay khi có người sửa
> (kể cả qua tool). Tỉ lệ sửa = semi-auto / (auto + semi-auto). Box và mũi tên heading cùng group chỉ đếm một lần.
>
> **Thời gian duyệt** lấy từ review log: trung vị mỗi box và tổng.
>
> **Top 5 cặp CheckID.**
>
> Track được trải ra từng frame như CVAT hiển thị: nội suy tuyến tính, góc theo đường ngắn nhất, dừng ở keyframe
> `outside`. Cả job được tải một lần qua chunk; `run_job_qc` nhận annotation, label và point cloud đã tải sẵn, nên
> số theo rule trùng với `/api/qc/run`.
>
> **Thử trên job 61:**
>
> - Lần đầu 5,4 giây, lần sau 3,3 giây.
> - Kết quả: kích thước 1, nổi/chìm 256, trùng 1, lật 0, nghi đổi ID 76.
> - 277 object từ auto label, 0% đã sửa. Duyệt: trung vị 48,6 giây mỗi box, tổng 53 phút.
>
> Test: `tests/test_qc_dashboard.py`.

- Thêm tab QC vào dashboard Auto Label ở `/autolabel`.
- Theo từng job: số lỗi theo loại (kích thước, nổi/chìm, trùng, lật heading, nghi đổi ID); thời gian duyệt từ review
  log; tỉ lệ box phải sửa sau auto label.
- Dữ liệu lấy từ `run_job_qc`, `check_id` và `/api/review-log/{job_id}/summary`.

## 4. Kiểm thử chung

| Mức | Cách làm |
| --- | --- |
| Unit | `tests/test_tools_*.py`, point cloud tổng hợp; chạy `.venv/bin/python -m unittest discover -s tests -t .` |
| Đo trên GT | `scripts/eval_tools.py {ground,snap,track,checkid}` trên nuScenes-mini; ghi kết quả vào cuối tài liệu này |
| Patch | `build-and-deploy.sh --stage-only <dir>` sau mỗi thay đổi patch; build ở chế độ production phải sạch |
| Thủ công | Checklist trên CVAT local cho từng tool: chạy, xem trước, Apply, Ctrl+Z, Save, reload trang thấy đúng |

## 5. Rủi ro

| Rủi ro | Cách giảm |
| --- | --- |
| Patch xung đột với 6 patch hiện có | Code mới để trong file riêng (`vf-tools/`); patch chỉ nối dây; kiểm tra bằng `--stage-only` |
| Track đổi ID khi ghi cả lô | Đã loại bỏ: transaction nhiều frame giữ ID (mục 6) |
| Trình duyệt chậm khi tải nhiều PCD | Một cache `pcd.ts` cho Global map và Multi-frame; giảm mẫu điểm theo voxel |
| Sidecar dùng tài khoản dịch vụ để tải frame | Chấp nhận ở local; khi nhiều người dùng thì chuyển token của người dùng sang sidecar |
| Chưa có số liệu guideline của VinFast | `size_limits.json` sửa được, không cần build lại |
| Tách hàm tracker làm hỏng pipeline auto label | Tách thành hàm thuần, giữ nguyên test cũ; chạy `nuscenes_tune_eval.py` trước và sau |

## 6. Kết quả spike và số đo

### Spike Undo (giai đoạn 0, 2026-12-04)

**Kết luận: dùng được.** Ghi cả lô bằng `job.actions.transaction(fn)` giữ ID của track và chỉ tạo một bước Undo.

Cách thử: UI dev ở cổng 3000, job 62 (task 69, trống). Tạo một track `car` có keyframe ở frame 0 và 40 rồi Save
(server ID 2483). Trong một transaction, sửa `z` của track trên 31 frame (5 đến 35), mỗi frame một `ObjectState.save()`.

| Kiểm tra | Kết quả |
| --- | --- |
| Lịch sử Undo sau khi ghi | Đúng một bước `['Applied tool', 5]` |
| ID của track | Không đổi: client ID 1, server ID 2483 trước và sau khi sửa, sau Undo |
| Undo bằng API | Cả 31 frame về giá trị cũ; bước chuyển sang Redo |
| Redo | Cả 31 frame có lại giá trị mới |
| Save sau khi sửa | Server có track 2483 với keyframe 0, 5–35, 40 |
| Ctrl+Z trong UI | Hoàn tác cả 31 frame một lần, UI nhảy về frame 5 |
| Ctrl+S sau khi Undo | Server còn track 2483 với keyframe 0 và 40 |
| `fn` ném lỗi giữa chừng | Mọi frame đã sửa được trả lại, không thêm bước Undo, không có thay đổi chưa lưu |
| Thời gian ghi 31 frame | 3 ms trong cvat-core (chưa tính vẽ lại) |
| Dữ liệu thật: track car 2582 của task 68 (auto label, 25 frame, 13–37) | Một bước `['Applied tool', 13]`; cả 25 frame đúng giá trị đích; ID giữ nguyên; Undo trả đúng từng frame. Không Save |

Điều rút ra cho các tool sau:

- Phải sửa `HistoryTransaction` của cvat-core để cho phép nhiều frame (tuỳ chọn `multiFrame`); bản gốc báo lỗi
  "All history actions in a transaction must target the same frame".
- Mỗi `save()` tạo keyframe nên đổi giá trị nội suy của các frame sau. Tính mọi giá trị đích trước khi ghi.
- Sau khi ghi phải gọi `fetchAnnotationsAsync()` để nút Undo và Ctrl+Z trong UI thấy bước mới.
- Patch nằm ở `cvat-ui-integration/vf-tools.patch` (cvat-core: `enums.ts`, `annotations-history.ts`, `session.ts`,
  `session-implementation.ts`; cvat-ui: `index.tsx` nạp `dev-debug`).

Sau khi thử đã xoá track và Save, task 69 trống lại.

### Nền chung (giai đoạn 1, 2026-12-04)

| Việc | Thời gian |
| --- | --- |
| Tool trên 5 frame chưa có trong cache (sidecar tải từ CVAT, 4 luồng) | 1,8 giây |
| Cùng request khi đã có cache | 39 ms (cả đường đi trình duyệt → proxy → sidecar) |
| Raise box trên 25 frame, 20 frame chưa có trong cache | 4,0 giây |
| Apply 23 frame trong trình duyệt | dưới 1 giây |

Một frame nuScenes chiếm khoảng 0,4 MB trong cache (35 nghìn điểm). Đếm điểm trong box khớp toạ độ: hai xe gần trên
frame 13 có 172 và 72 điểm. Track 2582 (#99) ở frame 13–17 cách xe 33–49 m nên chỉ có 0–5 điểm mỗi frame; tới
gần thì nhiều dần (frame 22: 94 điểm; cả track: 3413 điểm trên 25 frame).

### Số đo các giai đoạn 3, 4, 6, 7 (2026-12-05)

Đo bằng `scripts/eval_tools.py` trên nuScenes-mini. Cách đo:

- Box GT bị làm nhiễu như một người gán nhãn hoặc pipeline auto label sẽ làm sai, rồi chạy tool.
- So kết quả với GT.

**Lưu ý chung:** GT của nuScenes-mini cũng có sai số.

- Mặt đất mỗi frame nghiêng 0,2–0,8° theo pose.
- Đáy từng box GT lệch khoảng 10 cm so với mặt đất.

Vì vậy mức “< 10 cm so với GT” bị chặn trên bởi chính sai số này.

**Fit ground** (`ground --scenes all`): 4433 box, mỗi box bị dịch z ±0,3–1,5 m, 22,7 ms mỗi box.

| Nguồn | Tỉ lệ box | |Δz đáy| < 10 cm so với GT | Trung vị |
| --- | --- | --- | --- |
| L1 vành quanh box | 39,3% | 73,0% | 5,8 cm |
| L2 gộp frame lân cận | 28,1% | 54,3% | 9,1 cm |
| L4 mặt phẳng quanh LiDAR | 22,5% | 19,8% | 30,9 cm |
| L5 lưới của cả map | 7,7% | 27,1% | 20,8 cm |
| không tìm được | 2,4% | 0% | 89,5 cm |
| **Tất cả** | 100% | **50,5%** (p90 56 cm) | 9,8 cm |

So với kết quả Fit ground chạy từ chính box GT, 96,3% box ra cùng kết quả trong 10 cm. Như vậy tool hồi phục được gần
hết độ lệch z, phần còn lại là chênh giữa mặt đất đo được và đáy box GT.

**Snap** (`snap --scenes scene-0061,scene-0655 --min-points 10 --max-range 40`):

- 829 box có ít nhất 10 điểm, trong 40 m.
- Nhiễu: tâm ±0,5 m, yaw ±15°.
- 54,6 ms mỗi lần snap.

| | Tâm < 0,3 m | Trung vị sai số tâm | BEV IoU | AOE | Cặp box chồng nhau |
| --- | --- | --- | --- | --- | --- |
| Bị làm nhiễu | 24,0% | 0,41 m | 0,55 | 7,7° | 59 |
| Snap this frame | **68,0%** | 0,21 m | 0,68 | 4,6° | 53 |
| Snap + measure size (ASE 0,102) | 63,8% | 0,23 m | 0,66 | 4,6° | 50 |
| Snap this frame, kích thước cũng nhiễu ±20% | 53,8% | 0,28 m | 0,63 | 4,6° | 56 |
| Snap + measure, kích thước nhiễu ±20% | 51,6% | 0,29 m | 0,63 | 4,6° | 54 |

Mục tiêu 90% chưa đạt. Một frame chỉ thấy một hai mặt xe, nên:

- vị trí phía bị che phải đoán theo kích thước;
- đo kích thước sai khoảng 10%.

Snap the sequence gộp nhiều frame nên tốt hơn (bảng dưới).

**Snap the sequence** (`track`):

- Track GT có ít nhất 5 frame.
- Nhiễu:
  - từng frame: tâm ±0,5 m, yaw ±10°;
  - cả track: kích thước ±20%, giống nhau trên mọi frame, như khi track có một kích thước sai.

Hai scene scene-0061 và scene-0655: 179 track, 2707 box. Trung vị 123 ms mỗi frame.

| | ADE | Tâm < 0,3 m | BEV IoU | ASE | AOE |
| --- | --- | --- | --- | --- | --- |
| Bị làm nhiễu | 0,39 m | 26,4% | 0,46 | 0,251 | 4,9° |
| Sau Snap the sequence | 0,34 m | **70,9%** | 0,60 | 0,257 | 1,7° |

Tâm < 0,3 m sau Snap the sequence, theo class:

| Class | Tâm < 0,3 m |
| --- | --- |
| barrier | 88,7% |
| bicycle | 90,0% |
| motorcycle | 100% |
| pedestrian | 73,2% |
| traffic_cone | 68,8% |
| car | 59,1% |
| truck | 35,3% |
| construction_vehicle | 35,5% |

- **Cả scene-0061** (135 track, 3443 box): tâm < 0,3 m tăng từ 27,7% lên 81,5%; AOE 1,4°; xe con 66,3%; truck 56,7%.
- **Bước lọc `in_own_box`** (`min_inside_share`) gần như không đổi kết quả trên scene-0061, nên giữ giá trị 0,3:

  | `min_inside_share` | Tổng | Xe con |
  | --- | --- | --- |
  | 0 (tắt) | 81,2% | 66,9% |
  | 0,2 | 81,6% | 68,5% |
  | 0,3 | 81,5% | 66,3% |

- **Track đứng yên** (137 track): độ toả của tâm sau khi chạy là 0,05 m, bằng GT. Sai số trung bình 0,23 m.
- **Fix 180°** (mỗi track bị lật 2 frame): precision 1,00, recall 1,00, tìm đủ 140 frame.
- **Kích thước không được cải thiện:** ASE gần như giữ nguyên.
  - Kích thước khoá từ những frame chỉ thấy một phần xe.
  - Xe tải và xe công trình bị đo ngắn chiều dài, nên vị trí cũng kém.
  - Muốn cải thiện thì cần ghép điểm của nhiều frame trước khi đo; việc này để làm sau.

**CheckID** (`checkid`):

- Cắt các track GT dài ít nhất 15 frame với xác suất 0,5: bỏ 5–20 frame ở giữa, đoạn sau đổi ID.
- Một đề xuất là đúng khi nó nối lại đúng chỗ cắt.

| Bộ scene | Chỗ cắt | Đề xuất | Precision top 20 | Precision top-k (k = số chỗ cắt) | Điểm ≥ 0,5: precision / recall | Thời gian |
| --- | --- | --- | --- | --- | --- | --- |
| Cả 10 scene | 286 | 292 | 1,00 | 0,92 | 0,93 / 0,88 | 10,9 s |
| 2 scene val | 71 | 73 | 1,00 | 0,96 | 0,96 / 0,93 | 2,8 s |
| Cả 10 scene, seed 1 | 288 | 295 | 0,95 | 0,88 | 0,90 / 0,86 | 10,9 s |

Mục tiêu precision ≥ 0,9 ở top đề xuất đạt. Số này đo trên box GT không nhiễu.

### Số đo bổ sung (2026-12-05, sau đợt rà kế hoạch)

**CheckID trên output thật của tracker** (`checkid-real --scenes all --tracks-dir <thư mục>`):

- Chạy pipeline auto label (config đã tune, detection 2D trong cache, cùng bước dọn sequence như lúc upload) trên cả
  10 scene: 1458 track. `--tracks-dir` lưu track của từng scene để lần sau không phải chạy lại pipeline (46 giây mỗi
  scene); có track rồi thì CheckID cả 10 scene mất 9 giây.
- Mỗi track được gán object GT mà nó bám trên ít nhất nửa số frame: box gần nhất cùng nhóm class, cách tâm dưới 2 m.
- Cặp cần tìm: hai track liên tiếp của cùng một object GT, cách nhau tối đa 20 frame. Có 178 cặp.
- Một đề xuất là đúng khi hai track bám cùng một object GT.

| | Kết quả |
| --- | --- |
| Đề xuất | 378 |
| Precision top 10 / top 20 / tất cả | 0,40 / 0,55 / 0,25 |
| Precision top 10 / top 20, bỏ cặp mà cả hai track không khớp GT | 0,80 / 0,75 |
| Recall trên toàn bộ đề xuất | 89 / 178 (50%) |
| Điểm ≥ 0,5: precision / recall | 0,27 / 0,29 |

Đề xuất theo loại:

| Loại | Số cặp |
| --- | --- |
| Cả hai track không khớp GT | 122 |
| Một track không khớp GT | 99 |
| Đúng | 96 |
| Hai object GT khác nhau | 61 |

**Đọc số này thế nào:**

- Nhiều cặp đứng đầu bị tính “sai” là hai track barrier hoặc cone đứng yên, cách nhau 1–10 cm, cả hai không khớp
  GT. Đây gần như chắc chắn là các đoạn của cùng một vật mà nuScenes không gán nhãn. Gộp chúng không làm hỏng gì,
  nên con số chặt (0,55) đánh giá thấp CheckID.
- Mục tiêu precision ≥ 0,9 **chưa đạt** trên output thật, kể cả khi bỏ các cặp đó (0,75).

Lý do 89 cặp bị bỏ lỡ:

| Lý do | Số cặp |
| --- | --- |
| Là ứng viên nhưng thua khi ghép 1–1: một track khác, thường là track 1 frame, chiếm chỗ | 63 |
| Δ vượt 3 lần mức cho phép, phần lớn là track xe 1 frame (detection lệch) | 26 |
| Hai track cùng có mặt ở một frame (box trùng), ngoài phạm vi của CheckID | 25 |

**Đã thử nhưng không giữ lại:**

| Thử | Kết quả |
| --- | --- |
| Bỏ track ngắn hơn 2 / 3 / 4 frame | Recall còn 47 / 32 / 18 trên 178; precision top 20 vẫn 0,45–0,55 |
| Thêm phần điểm “độ dài track” (trọng số 0,1–0,4) | Recall 88–90, precision top 10 / top 20 không tăng |

Cái cần là ít track rác hơn từ tracker, hoặc ghép nhiều–nhiều thay cho tham lam 1–1. Việc này để làm sau.

**Nhánh vỉa hè 3b** (`ground --scenes all`): 12.557 box. Lần chạy này có nhiều box hơn lần đo 4433 box ở trên,
dù cùng lệnh; chưa tìm ra vì sao. Vì vậy chỉ so có / không có 3b trong cùng một lần chạy.

| `kerb_min_m` | Box bị nghiêng | Trong số đó < 10 cm | Roll trung vị | Toàn bộ < 10 cm |
| --- | --- | --- | --- | --- |
| tắt | 0 | — | — | 50,9% |
| 0,06 | 232 (1,8%): car 205, bus 14, truck 7, xe công trình 6 | 69,0% | 3,2° | 50,8% |
| 0,10 (mặc định) | 133 (1,1%): car 115, bus 12, xe công trình 4, truck 2 | 65,4% | 3,9° | 50,8% |

- Độ cao đáy gần như không đổi.
- Không kiểm được roll có đúng hay không, vì box GT của nuScenes chỉ có yaw.
- Chọn ngưỡng 10 cm vì vỉa hè thật thường cao 10–20 cm. Bậc 6–10 cm dễ là độ nghiêng ngang của mặt đường hoặc
  nhiễu hơn là vỉa hè.
- Nên kiểm thêm bằng mắt trên vài cảnh có xe đỗ lên vỉa hè.

