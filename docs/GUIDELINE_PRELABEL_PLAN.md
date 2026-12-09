# Kế hoạch dùng VLM đọc guideline cho Auto Label 3D

Sơ đồ từng bước: [GUIDELINE_PRELABEL_WORKFLOW.md](GUIDELINE_PRELABEL_WORKFLOW.md).

## Vấn đề

Pre-label hiện làm theo quy ước chuẩn của nuScenes, viết sẵn trong code. Ở công ty, guideline thường bắt đầu bằng một bản tạm rồi được cập nhật nhiều lần trong lúc gán nhãn. Pre-label không biết có bản mới, vẫn gán theo quy ước cũ, nên nhãn sai so với guideline hiện hành và annotator phải sửa tay cùng một lỗi trên mọi cảnh.

## Ý tưởng

VLM đọc guideline rồi chỉnh pre-label làm theo. Guideline đổi thì VLM đọc lại, chỉnh lại, chạy lại.

1. Người dùng tải guideline lên.
2. VLM đọc toàn bộ và điền các thông số mà pipeline cho phép chỉnh.
3. Màn hình hiện VLM hiểu thế nào. Người QC quyết các mục phân vân, sửa mục hiểu sai rồi áp dụng lại (bước 4 của [Thứ tự làm](#thứ-tự-làm)).
4. Pre-label chạy theo các thông số đó, không gọi VLM nữa.

**Phạm vi bản đầu:** VLM chỉ đọc guideline để chỉnh thông số. Việc nhìn ảnh từng vật để chọn lớp, ví dụ tách công nhân khỏi người đi bộ, để lại làm hướng mở rộng.

**Ngoài phạm vi:** giúp detector nhìn thấy thêm vật. VLM giúp nhãn khớp guideline, không làm detector giỏi hơn.

## Guideline chuẩn

Luồng chính được làm cho guideline chuẩn trước. Trường hợp đặc biệt như mâu thuẫn hay câu mơ hồ để sau.

- Mỗi quy tắc chỉ nói một kiểu, không có hai chỗ khác nhau.
- Ghi rõ con số và đơn vị: "tối đa 6 frame", "đến 40 m".
- Có danh sách lớp rõ ràng.
- Tiêu đề mục rõ ràng: kiểu Heading trong Word, thẻ `h1`–`h6` trong HTML, dấu `#` trong Markdown.

Định dạng nhận được: Word (`.docx`), PDF, HTML và Markdown (`.md`).

- **PDF** phải có chữ thật, không phải ảnh chụp trang. PDF không lưu tiêu đề và bảng, nên code nhận ra bảng theo đường kẻ, tiêu đề theo cỡ chữ hoặc số mục in đậm, và gửi kèm ảnh từng trang.
- **HTML và Markdown** phải nhúng ảnh ngay trong file. Ảnh để ở file khác thì không đọc được và có cảnh báo.
- File `.doc` cũ cần lưu lại thành `.docx`.

## Những điều VLM chỉnh được

Người gán hộp là pipeline, nên VLM chỉ chỉnh được những gì pipeline có chỗ để chỉnh. Bản đầu có năm thông số, chọn theo những gì guideline hay quy định. Khi gặp thay đổi mới trong guideline thật thì thêm dòng vào bảng này.

| Thông số | Ví dụ trong guideline | Khi guideline không nói | Khi guideline quy định |
|---|---|---|---|
| Khoảng cách gán tối đa theo lớp, 1–60 m | "Rào chắn gán đến 40 m" | 50 m cho xe, 40 m cho người, xe hai bánh và cọc tiêu, 30 m cho rào chắn | Gán đến đúng khoảng cách đó. Không quá 60 m, vì pipeline bỏ điểm LiDAR xa hơn |
| Số frame được nội suy theo lớp, 0–6 | "Xe con mất dấu tối đa 3 frame thì vẫn giữ hộp" | Tối đa 2 frame | Lấp đủ số frame đó. Tracker chờ lâu hơn khi cần, và hộp nội suy không làm cả track bị lọc mất |
| Tên lớp trong guideline | "Two_wheels: xe máy, xe đạp" | Chỉ khớp tên giống sẵn. Task dùng lớp `Two_wheels` thì mọi xe máy và xe đạp bị bỏ, không báo gì | Dùng tên trong guideline. Task không có tên đó thì khớp tên như cũ, và bước kiểm trước khi chạy có cảnh báo |
| Bỏ một lớp | "Không gán cọc tiêu" | Gán mọi lớp có trong task | Không xuất hộp của lớp đó |
| Người ngồi trên xe hai bánh | "Người lái và xe là một hộp" | Một hộp chung | Một hộp chung, hoặc hộp riêng cho người |

Adapter nhận các thông số này qua `params["guideline"]`, dạng `{thông số: {lớp: giá trị}}`.

Các lớp pipeline biết: `car`, `truck`, `bus`, `trailer`, `construction_vehicle`, `pedestrian`, `motorcycle`, `bicycle`, `traffic_cone`, `barrier`.

## VLM trả về gì

VLM đọc guideline thành các mục ghi chú (bước 2 của [Thứ tự làm](#thứ-tự-làm)), rồi nhận các mục đó cùng bảng thông số ở trên và trả về hai danh sách:

- **Sẽ áp dụng:** thông số, lớp, giá trị, và mục ghi chú nói ra giá trị đó.
- **Chưa làm theo được:** mọi mục còn lại, kèm lý do. Gồm điều pipeline chưa có thông số tương ứng, câu không nói rõ giá trị như "xe khuất ngắn thì giữ hộp", và mục VLM còn phân vân.

Quy tắc:

- Guideline không nhắc tới thông số nào thì thông số đó giữ mặc định nuScenes. VLM không tự nghĩ ra con số.
- Mỗi lần đọc bắt đầu lại từ mặc định, nên phải tải lên **toàn bộ** guideline, không chỉ phần mới sửa.
- Code kiểm lại câu trả lời: thông số và lớp phải có trong bảng, giá trị nằm trong khoảng cho phép, mục được dẫn có thật, không bị đánh dấu phân vân, và chứa đúng con số hoặc tên nhãn đó. Mục nào không đạt thì chuyển sang "chưa làm theo được" kèm lý do.
- Guideline ghi hai giá trị khác nhau cho cùng một thứ thì không dùng giá trị nào, cả hai được liệt kê để sửa guideline.
- Vì vậy guideline nên ghi thẳng con số và đơn vị pipeline dùng: "3 frame" thay vì "ba frame" hay "1,5 giây".

**Để không bỏ sót.** Cả guideline được gửi trong **một lần gọi**, giữ nguyên thứ tự mục, bảng và hình. Mỗi dòng được đánh số và code kiểm từng dòng như ở bước 2. Lượt lấy thông số chỉ nhận các mục ghi chú, không nhận lại guideline, nên pre-label chỉ làm theo điều người QC đọc thấy trong các mục đó. Mục nào không đặt thông số nào vẫn được liệt kê, nên không mục nào bị rơi ở bước này.

## Backend

| File | Việc |
|---|---|
| `app/guideline/reader.py` | Chọn bộ đọc theo đuôi file: `document.py` (Word), `pdf.py`, `markup.py` (HTML, Markdown) |
| `app/guideline/vlm.py` | Gửi guideline cho VLM và nhận câu trả lời. Viết mới |
| `app/guideline/settings.py` | Bảng thông số và kiểm câu trả lời. Viết mới |
| `app/guideline/reading.py` | Đánh số từng dòng và ảnh, kiểm bài đọc đầy đủ. Dashboard chưa dùng, xem bước 2 của [Thứ tự làm](#thứ-tự-làm) |
| `app/guideline/store.py` | Lưu file và kết quả, cho VLM đọc ở luồng nền, mỗi lúc một guideline |
| `app/guideline_api.py` | Các API bên dưới |

| API | Việc |
|---|---|
| `POST /api/guidelines` | Nhận file guideline, lưu lại và cho VLM đọc ở luồng nền |
| `GET /api/guidelines` | Danh sách guideline, trạng thái đọc, kết quả VLM hiểu |
| `POST /api/guidelines/{id}/read` | Đọc lại khi lỗi hoặc khi pipeline có thêm thông số |
| `POST /api/jobs/preflight`, `POST /api/jobs` | API đang có, nhận thêm `guideline_id`. Bỏ trống thì dùng mặc định nuScenes |

- **VLM.** Dùng Gemini (`gemini-3.8-flash`), mỗi guideline một lần gọi. Khóa `GEMINI_API_KEY` nằm trong `.env` trên máy chủ, không nhập trên giao diện.
- **Lưu trữ.** File và kết quả đọc nằm ở `workspaces/guidelines/`, không vào Git. Tải lại đúng file cũ thì dùng kết quả đã có.
- **Mỗi lần chạy giữ bản sao thông số** trong thư mục của nó. Guideline đổi sau đó không ảnh hưởng lần đang chạy, và sau này vẫn biết nhãn được tạo theo bản nào.

## Frontend

Làm trong dashboard Auto Label (`app/ui/`), thêm một khối ở bước Run, phía trên nút Start. Code để ở file mới `app/ui/guideline.js`. Không cần patch thêm CVAT.

```text
Labeling guideline  [ guideline_v2.docx · 12/8/2026 ▾ ]   [Upload guideline]

What changes in pre-labeling
  Barrier: label up to 40 m (default 30 m)
    1. Các lớp và khoảng cách: "Barrier | Rào chắn tạm đặt trên đường | đến 40 m"
  Car: keep the box through gaps of up to 3 frames (default 2 frames)
    2. Vật bị che: "Xe con mất dấu tối đa 3 frame rồi hiện lại thì vẫn giữ hộp..."
▸ Same as the default (11)
▸ Not applied, left to annotators (3)
▸ Sections without a rule, check them yourself (1)

[Start auto-labeling]
```

- Chọn sẵn guideline tải lên gần nhất. Danh sách có thêm mục "No guideline (nuScenes default)".
- Đang đọc thì hiện thời gian và chưa cho bấm Start.
- Task thiếu lớp có trong guideline thì hiện cảnh báo.
- Đọc lỗi thì báo lỗi và có nút đọc lại. Không tự chuyển sang bản cũ, vì người chạy sẽ tưởng đang dùng bản mới.

## Cần xong trước khi đưa lên máy chủ chung

- **Kiểm tra đăng nhập cho sidecar.** API phải từ chối khi chưa đăng nhập. Đề xuất dùng phiên đăng nhập CVAT của trình duyệt, cần thử trên CVAT thật.
- **Gửi guideline tới Gemini:** đã được phép (2026-12-08). Guideline thật vẫn chỉ để trên máy, không đưa vào Git.

## Nghiệm thu

Soạn hai guideline giả lập v1 và v2, chạy cùng dữ liệu và cùng kết quả phát hiện đầu vào. Các bảng dưới là đáp án mong đợi, chưa phải kết quả đã đo.

**Ca 1, khoảng cách rào chắn.** v1 ghi 30 m, v2 ghi 40 m.

| Rào chắn mà detector thấy ở | v1 | v2 |
|---|---|---|
| 25 m | Có hộp | Có hộp |
| 35 m | Không | Có hộp |
| 45 m | Không | Không |

**Ca 2, nội suy xe con.** v1 cho tối đa 2 frame, v2 cho tối đa 3 frame. Vượt ngưỡng thì để trống cả khoảng.

| Dữ liệu đầu vào | v1 | v2 |
|---|---|---|
| Thấy cùng xe ở frame 10 và 13 | Có hộp ở 11, 12 | Có hộp ở 11, 12 |
| Thấy cùng xe ở frame 10 và 14 | Trống ở 11–13 | Có hộp ở 11–13, cùng ID |
| Thấy cùng xe ở frame 10 và 15 | Trống ở 11–14 | Trống ở 11–14 |
| Thấy xe lần cuối ở frame 10, clip kết thúc ở 13 | Trống ở 11–13 | Trống ở 11–13 |
| Thấy xe A ở 10 rồi xe B ở 14 | Không nối | Không nối |
| Cùng xe ở 10 và 14, độ tin cậy sát ngưỡng lọc | Giữ track | Giữ track, có hộp ở 11–13 |

Dòng cuối là một lỗi đã gặp: hộp nội suy có độ tin cậy thấp hơn hộp thật, nên lấp nhiều frame có thể kéo trung bình của track xuống dưới ngưỡng lọc. Với lớp được guideline quy định số frame, trung bình giờ chỉ tính trên hộp thật.

**Ca đối chứng.** Các lớp không được nhắc tới giữ nguyên nhãn. Guideline chỉ sửa câu chữ cho ra cùng thông số. Câu mơ hồ nằm ở mục "chưa làm theo được".

**Hai con số cần báo cáo:**

1. **VLM hiểu đúng bao nhiêu:** số điều khoản đọc đúng trên tổng số, kèm từng chỗ hiểu sai. Đo bằng VLM thật, không dùng câu trả lời soạn sẵn.
2. **Annotator đỡ bao nhiêu việc:** số hộp phải thêm hoặc xóa tay để đạt v2, khi pre-label chạy theo v1 so với chạy theo v2.

Theo ghi chú của bản thử, scene-0061 của nuScenes mini có 46 rào chắn ở khoảng 30–40 m, dùng được cho ca 1. Pipeline bắt được bao nhiêu trong số đó thì chưa đo.

### Đo trên scene-0916 (2026-12-08)

"Guideline của nhóm" và "guideline thật" trong phần này là guideline của một bài tập khác, không phải guideline gốc của dự án. Số đo chỉ để tham khảo.

Một cảnh thật, 41 frame, 8 tên lớp như guideline của nhóm. Hộp đúng là hộp cách đáp án cùng lớp dưới 2 m. Thông số được điền tay, chưa qua VLM.

| Lớp | Không có guideline | Có guideline: tên lớp, nội suy tối đa 6 frame |
|---|---|---|
| Two_wheels | 0 hộp | 78 hộp, 64 đúng |
| Car | 779 hộp, 721 đúng | 851 hộp, 787 đúng |
| Pedestrian | 336 hộp, 301 đúng | 342 hộp, 304 đúng |
| Truck | 56 hộp, 55 đúng | 56 hộp, 55 đúng |
| Bus | 24 hộp, 24 đúng | 24 hộp, 24 đúng |
| Barrier | 9 hộp, 0 đúng | 11 hộp, 0 đúng |
| **Tất cả** | 1204 hộp, 1101 đúng | 1362 hộp, 1234 đúng |

- Thêm 133 hộp đúng và 25 hộp sai. 14 trong 25 hộp sai thuộc `Two_wheels`, lớp trước đó không có hộp nào.
- Không truyền guideline thì kết quả giống hệt bản trước khi sửa, từng byte.
- Đây là một cảnh, không có rào chắn thật, nên ca 1 mới chỉ được kiểm bằng dữ liệu giả lập.

### Thử Gemini thật (2026-12-08)

"Guideline của nhóm" và "guideline thật" trong phần này là guideline của một bài tập khác, không phải guideline gốc của dự án. Số đo chỉ để tham khảo.

Mỗi guideline một lần gọi `gemini-3.8-flash`. Năm lần gọi hết khoảng 0,25 USD.

| Guideline | Kết quả |
|---|---|
| v1 và v2 giả lập | Đúng mọi thông số. Giữa hai bản chỉ khác rào chắn 30 → 40 m và nội suy 2 → 3 frame |
| v1 viết lại câu chữ | Cùng thông số với v1 |
| Guideline thật của nhóm, đọc hai lần | Thông số hai lần giống hệt nhau. Khoảng 0,09 USD và 2,5 phút mỗi lần |

Đưa nguyên kết quả đọc guideline thật vào pre-label trên scene-0916 thì ra đúng các nhãn như bảng ở trên.

Chưa tốt, tính trên guideline thật:

- **Sót mục.** Cả hai lần không nhắc tới bảng kích thước. Danh sách mục không được trích đã báo được mục này ở cả hai lần, cùng 5 mục khác phần lớn là giới thiệu, quy trình và tiêu chí chấm.
- **Không báo mâu thuẫn** giữa hai chỗ nói về số frame bị che.
- **Danh sách "chưa làm theo được" không ổn định:** 16 quy tắc rồi 12 quy tắc.
- **Lý do đôi khi sai,** vì VLM chưa được cho biết pipeline đã tự làm những gì.

## Thứ tự làm

Chốt ngày 2026-12-09, thay cho bảng việc 1–6 trước đó. Xong mỗi bước thì dừng để duyệt rồi mới làm tiếp.

**Đã có:** bộ đọc bốn định dạng, gọi Gemini, năm thông số trong pipeline, API và khối Guideline trên dashboard. Khối này mới thử với CVAT giả, chưa thử trên CVAT thật.

**Đang vướng:** VLM đọc để điền năm thông số, nên nội dung nào không có ô thì dễ mất, ví dụ định nghĩa class.

**Guideline của dự án** là [guideline.md](guidelines/project/guideline.md). Mọi bước dưới đây dựa vào file này. Nó được viết từ các quy ước đang nằm trong code pre-label, chỗ nào code không nói thì lấy từ [bản nuScenes gốc](guidelines/nuscenes/instructions_nuscenes.md). Khác bản gốc ở đâu và pre-label chưa làm được gì: [sources.md](guidelines/project/sources.md).

| Bước | Nội dung | Xong khi | Trạng thái |
|---|---|---|---|
| 1 | Viết guideline của dự án từ code, rồi soạn đáp án cho nó: từng nội dung nằm ở dòng nào, hiểu thế nào là đúng | Chủ dự án duyệt guideline, rồi duyệt đáp án | Xong ngày 2026-12-09. Đáp án có 93 nội dung |
| 2 | Làm lại phần đọc. Code đánh số từng dòng và ảnh, VLM ghi nội dung kèm cách hiểu cho từng số, code kiểm thiếu và sai, rồi hỏi lại một lượt | Đọc hai lần, mục tiêu là 0 chỗ sót và 0 chỗ sai so với đáp án | Xong ngày 2026-12-09. Hai lần đọc đều 0 chỗ sót và 0 chỗ sai (xem dưới) |
| 3 | Lấy năm thông số từ bản ghi đầy đủ, rồi đo trên một bản cập nhật của guideline dự án: cố ý đổi số, đổi nhãn, thêm và bớt quy tắc | Thông số của v1 và v2 giả lập vẫn đúng. VLM đọc theo bản cập nhật, có số sót và số sai | Xong ngày 2026-12-09. Mọi thông số đúng, bản cập nhật 0 chỗ sót và 0 chỗ sai (xem dưới) |
| 4 | Màn hình QC: hiện mục phân vân và mục đã chốt, cho sửa, chặn chạy khi còn mục phân vân | Sửa được một chỗ VLM hiểu sai và pre-label chạy theo bản đã sửa | Xong ngày 2026-12-09 (xem dưới) |
| 5 | Đo trên CVAT thật số hộp phải sửa tay, khi có và không có guideline | Có bảng so sánh trên cảnh thật | Xong ngày 2026-12-09 trên scene-0916 (xem dưới) |

Những điều đã thống nhất:

- Đọc đủ và hiểu đúng được làm và đo cùng lúc, nhưng báo thành hai con số riêng: số chỗ sót và số chỗ sai.
- Mục không chắc thì giữ lại và đánh dấu phân vân, không xóa. Hai chỗ trong guideline nói ngược nhau cũng là phân vân.
- Đáp án chỉ dựa vào chữ và ảnh trong guideline. VLM có thể đã biết nuScenes từ trước, nên bước 3 dùng bản đã sửa để biết nó có đọc thật không.
- Đáp án để ở `workspaces/guideline_key/project/`, chưa vào Git.

**Cách đọc ở bước 2.** Với mỗi nội dung, VLM ghi số dòng, đoạn chép nguyên văn, nhãn áp dụng, cách hiểu, con số, và lý do nếu phân vân. Dòng không có nội dung thì VLM phải để riêng kèm lý do. Code kiểm rồi hỏi lại một lượt, chỉ những dòng có vấn đề:

| Code tìm ra | Bằng cách |
|---|---|
| Dòng hoặc ảnh bị bỏ qua | Số đó không có trong nội dung nào và cũng không được để riêng |
| Sót một vế trong dòng | Ghép các đoạn chép lại, xem còn chữ nào không nằm trong đoạn nào (trừ "và", "hoặc") |
| Mất hoặc bịa con số | So số trong dòng với số trong cách hiểu |
| Câu trích hoặc nhãn không có thật | Tìm lại trong guideline |

Vấn đề nào còn sau lượt hỏi lại thì được giữ trong kết quả để QC xem. Code không biết một câu được hiểu đúng ý hay chưa, nên phần đó chấm bằng đáp án.

```bash
python scripts/read_guideline.py docs/guidelines/project/guideline.md --every-line reading.json
python workspaces/guideline_key/score.py workspaces/guideline_key/project reading.json
```

**Kết quả đọc thật (2026-12-09).** `gemini-3.8-flash` đọc guideline dự án hai lần độc lập, chấm với 93 mục đáp án:

| | Lần 1 | Lần 2 |
|---|---|---|
| Sót | 0 | 0 |
| Sai | 0 | 0 |
| Phân vân | 0 | 0 |
| Thời gian | 7 phút | 7 phút |

- Số chỗ sai do người soạn đáp án đọc từng cặp câu mà kết luận, chủ dự án chưa chấm lại. Code đánh dấu 3 mục khác nhãn ở mỗi lần, nhưng cách hiểu vẫn đúng: mục 49 và 59 ghi thêm nhãn liên quan, mục 65 đáp án loại `barrier` là quá chặt.
- Hai lần hết khoảng 0,54 USD, tính theo giá 0,75 USD mỗi triệu token vào và 3,75 USD mỗi triệu token ra. Phần lớn là token suy nghĩ.
- Ngay lượt đầu đã đủ. Lượt hỏi lại chỉ xác nhận hai dòng tiêu đề bảng, tốn khoảng một phần tư chi phí. Vì vậy chưa có lần nào bộ kiểm phải sửa một lỗi thật của Gemini.
- Guideline này viết rõ, không có ảnh, không có câu mơ hồ hay mâu thuẫn. Kết quả chưa nói được gì về guideline khó hơn. Bước 3 thử trên bản cố ý sửa.

**Cách lấy thông số ở bước 3.** Sau bài đọc đầy đủ, hỏi Gemini thêm một lượt, chỉ đưa các mục ghi chú (số mục, nhãn, cách hiểu, con số), không đưa lại guideline. Gemini chỉ ra mục nào đặt thông số nào, code kiểm với chính mục đó. Như vậy:

- Ở bước 4, người QC sửa mục ghi chú rồi hỏi lại lượt này là pre-label chạy theo bản đã sửa.
- Thử trên hai bài đọc thật của bước 2, với câu trả lời đúng soạn từ đáp án: code giữ đủ 32 giá trị (bằng mặc định của pre-label), 62 và 64 mục còn lại đều được liệt kê, không mục nào bị từ chối nhầm.
- Mỗi guideline thêm một lượt gọi. Lượt này nhẹ hơn lượt đọc vì không gửi guideline.
- Bài đọc được lưu trước lượt lấy thông số. Lượt đó lỗi thì Read again chỉ hỏi lại lượt lấy thông số.

**Màn hình QC ở bước 4.** Khối Guideline trên dashboard:

- **Cần quyết trước khi chạy:** mục Gemini còn phân vân và dòng code nghi đọc sót hoặc đọc sai. Mục phân vân thì sửa hoặc lưu nguyên là chốt. Dòng nghi ngờ thì thêm mục cho dòng đó, hoặc bấm "It is fine" nếu đọc đúng.
- **Bảng theo lớp:** mỗi lớp một dòng, mỗi thông số một cột. Bấm một giá trị thì khung bên cạnh hiện mục ghi chú sinh ra nó, câu guideline và cách Gemini hiểu (gập sẵn, bấm mới mở), cùng nút "Edit note" để sửa cách hiểu, nhãn và con số của mục đó. Mục đã sửa ghi rõ "Corrected on the QC screen" cùng chữ người QC viết. Câu trích vẫn là chữ gốc của guideline.
- **Apply changes:** sau khi sửa, Gemini được hỏi lại lượt lấy thông số, không đọc lại guideline. Theo bước 3, lượt này tốn khoảng 0,13–0,24 USD và 3,5–5 phút.
- **Đặt tay cho một lớp:** khung đó cũng có ô để đổi giá trị cho riêng lớp đang chọn, ví dụ để rào chắn về 2 frame trong khi xe giữ 3. Không gọi Gemini, lần chạy sau dùng ngay. Mục ghi chú giữ nguyên lời guideline. Ô đặt tay có màu riêng, ghi giá trị guideline bên dưới, và có nút trả về giá trị guideline. Giá trị đặt tay được giữ khi Apply changes, Read again hay upload lại đúng file đó. Upload một file guideline khác thì bắt đầu không có giá trị đặt tay nào, để số cũ không đè lên quy tắc mới. Chưa làm: tên nhãn CVAT chỉ đặt tay được ở lớp mà guideline đã đổi tên, cột Boxes và Rider chỉ hiện khi guideline có đặt.
- **Chặn chạy**, ở cả server lẫn nút Start: còn mục phân vân hoặc dòng nghi ngờ, còn thay đổi chưa áp dụng, hoặc guideline được đọc bằng bản cũ chưa lưu mục ghi chú (phải Read again).
- Đã thử trên trình duyệt với câu trả lời Gemini ghi lại ở bước 3, không gọi Gemini thật. Sửa barrier 25 m thành 20 m, chốt mục phân vân, thêm mục cho dòng bị sót, rồi Apply: pre-label nhận 20 m và nút Start hết bị chặn. Test API kiểm cùng luồng đó và kiểm lần chạy dùng 35 m sau khi sửa.
- Chưa làm: không xóa được mục bịa (chỉ sửa được), không thêm được mục cho dòng code không nghi ngờ. Đọc lại toàn bộ thì bỏ các mục đã sửa.

**Kết quả đo bước 5 (2026-12-09).** Coi bản cập nhật là guideline mới của công ty. Guideline dự án cho đúng thông số mặc định, nên đo bằng nó thì hai lần chạy giống hệt nhau.

- Cảnh: 41 frame của task CVAT 42 (scene-0916, có pose xe), tải từ CVAT cục bộ. Chạy bằng code hiện tại trong container không mạng. Lần không có guideline ra đúng từng con số của lần chạy trên dashboard ngày 2026-12-08.
- Thông số lấy từ bài đọc Gemini thật của bước 3, không gọi Gemini thêm.
- Đáp án: nhãn nuScenes của cảnh, bỏ hộp xa quá giới hạn của bản cập nhật (xe 45 m, người và xe hai bánh 40 m). Hộp đúng là hộp cùng lớp, tâm cách đáp án dưới 2 m. Hộp thừa nằm trong 2 m quanh một hộp đáp án khác lớp thì tính là một lần sửa nhãn.

| 2123 hộp đáp án | Không guideline | Theo bản cập nhật |
|---|---|---|
| Hộp đúng | 1161 | 1174 |
| Thừa, phải xóa | 91 | 86 |
| Thiếu, phải thêm | 957 | 937 |
| Sai nhãn, phải đổi | 5 | 12 |
| **Phải sửa tay** | **1053** | **1035** |

- Bớt 18 hộp phải sửa tay. Mốc 45 m bỏ đúng 12 hộp xe ở 45–50 m mà annotator đã phải xóa. Nội suy 3 frame thêm 13 hộp xe đúng nhưng cũng thêm 5 hộp xe thừa và 2 hộp rào chắn thừa.
- 7 hộp sai nhãn thêm vào là một track `pedestrian` trên frame 18–24, nằm đúng chỗ một xe máy trong đáp án, có lẽ là người lái. Không có guideline thì track này bị lọc mất và 7 hộp đó nằm ở cột thiếu, nên tổng số lần sửa không đổi.
- Hơn 900 hộp thiếu ở cả hai lần là vật detector không thấy, phần guideline không sửa được.
- Chưa đo được: rào chắn 25 m, cọc tiêu 30 m, đổi tên `xe_cong_trinh`, vì scene-0916 không có các vật này. Cần scene-0061, cảnh có 46 rào chắn ở 30–40 m, mà máy chưa có bộ nuScenes mini. Một cảnh nên chưa kết luận chung được.

**Bản cập nhật để đo** ở `workspaces/guideline_key/edited/`, cùng đáp án 92 mục. Script `make_edited.py` cạnh đó tạo cả hai từ guideline và đáp án đã duyệt, nên đổi danh sách sửa thì chạy lại là xong.

| Loại | Sửa gì | Thông số pre-label phải nhận |
|---|---|---|
| Đổi số | Xe 50 → 45 m, barrier 30 → 25 m, nội suy 2 → 3 frame | 45 m, 25 m, 3 frame |
| Đổi số | Đáy hộp lệch 0,3 → 0,2 m, car dài cho phép 3,60 – 5,80 → 3,50 – 6,00 m | Không có |
| Đổi nhãn | `construction_vehicle` đổi tên thành `xe_cong_trinh` ở mọi chỗ | Tên nhãn `xe_cong_trinh` |
| Đổi nhãn | Xe bán tải chuyển từ truck sang car, ngược với nuScenes | Không có |
| Thêm | traffic_cone có dòng riêng: tối đa 30 m, bỏ khỏi dòng 40 m | 30 m |
| Thêm | Không gán `xe_cong_trinh` đỗ bên trong rào công trường | Không được bỏ cả nhãn |
| Thêm | Hộp traffic_cone gồm cả đế | Không có |
| Bớt | Bỏ cả phần người đi xe hai bánh, bỏ dòng hình phản chiếu và dòng không vẽ hộp trước frame đầu | Không được tự thêm quy tắc người lái chung hộp |

Bản này có 30 giá trị thông số. Các số mới đều khác nuScenes, nên Gemini nhớ nuScenes mà không đọc thì sẽ lộ ra. Chấm bằng `score.py` cho bài đọc và `settings_score.py` cho thông số.

**Kết quả đo thật bước 3 (2026-12-09).** Bảy lượt `gemini-3.8-flash`, chạy song song:

| Lượt | Thông số pre-label nhận | Bài đọc so với đáp án |
|---|---|---|
| Guideline dự án: lấy thông số từ hai bài đọc của bước 2 | 22/22 cả hai lần | Đã đo ở bước 2 |
| Bản cập nhật, đọc hai lần | 21/21 cả hai lần | 0 sót, 0 sai trên 92 mục, cả hai lần |
| v1, v2 và v1 viết lại câu chữ | 13/13 mỗi bản | Không có đáp án, chỉ đo thông số |

- Không lượt nào thiếu, sai hay thừa thông số. Số đếm bỏ qua tên nhãn trùng tên class, vì pre-label đã dùng sẵn tên đó.
- Bản cập nhật: mọi chỗ sửa được đọc theo bản mới, không số cũ nào quay lại. `xe_cong_trinh` không bị bỏ cả nhãn, và không có quy tắc người lái chung hộp nào được tự thêm.
- Code đánh dấu 1 và 2 mục "sai". Đó là cùng hai chỗ đã gặp ở bước 2 (mục gối hộp đầu kéo ghi cả năm nhãn xe, mục chiều dài hộp không loại barrier), cách hiểu vẫn đúng. Các mục "xem" đã đọc từng mục, đều đúng ý.
- Chi phí 2,13 USD cho bảy lượt, gấp đôi ước tính. Lượt lấy thông số tốn 0,13–0,24 USD và 3,5–5 phút với guideline dự án, gần bằng lượt đọc, vì phần suy nghĩ ở mức cao chiếm gần hết token. Đọc trọn bản cập nhật hết khoảng 0,44 USD và 11 phút.
- Lượt hỏi lại lần nào cũng xảy ra, chỉ để xác nhận dòng tiêu đề bảng hoặc tiêu đề có số. Mỗi lần tốn 0,06–0,13 USD.

Để sau năm bước này: VLM nhìn ảnh từng vật để chọn class, thêm thông số như số điểm tối thiểu, và đăng nhập cho sidecar (phải có trước khi đưa lên máy chủ chung).

Guideline giả lập ở `tests/fixtures/guideline/`: `v1.docx`, `v2` ở cả bốn định dạng, và `v1_reworded.docx` là v1 viết lại câu chữ để làm ca đối chứng. Thử một file bằng VLM thật (cần khóa, có tốn phí):

```bash
python scripts/read_guideline.py tests/fixtures/guideline/v2.docx
```

Bản thử cũ ở `../cvat-lidar-3d-Test-autolabel-guideline` làm theo hướng so phiên bản, duyệt rồi khóa, nên không dùng lại. Chỉ bộ đọc Word được giữ, sau khi rút gọn.

## Hướng mở rộng

- **VLM nhìn ảnh từng vật** để chọn lớp theo guideline, cho các thay đổi như tách công nhân khỏi người đi bộ. Cách này gọi VLM trong lúc chạy nên chậm và tốn hơn.
- Rà lại nhãn cũ khi guideline đổi.
