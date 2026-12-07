# Kế hoạch dùng VLM đọc guideline cho Auto Label 3D

## Mục tiêu

Khi nhóm cập nhật guideline, người phụ trách đưa bản mới vào dự án. VLM đọc toàn bộ tài liệu, gồm chữ, bảng, hình minh họa và ngoại lệ. Trước lần pre-label tiếp theo, người chạy thấy phiên bản nào sẽ được dùng, điều gì thay đổi trong nhãn và điểm nào còn cần làm rõ. Khi chạy, pipeline 3D dùng bộ quy tắc đã lưu cho phiên bản đó. VLM chỉ tham gia ở bước đọc guideline.

Mốc đầu tiên cần chứng minh một việc cụ thể. Trên cùng một đoạn xe con mất quan sát, đổi guideline từ “tối đa 2 frame” sang “tối đa 3 frame” phải làm xuất hiện hộp ở đúng ba frame quy định. Đây là phép thử về việc **làm đúng guideline**. Độ chính xác nhận diện xe, đầu–đuôi và kích thước là các chỉ số của một phép đánh giá riêng.

## Điểm xuất phát

- **Repo chính.** [Cấu hình nuScenes](../app/modules/lidar_3d/nuscenes_tuned_config.json) đặt `gap_fill_max_frames` bằng 2 cho các lớp dùng chung tracker. [Tracker](../app/modules/lidar_3d/nuscenes_tracker.py) đếm số frame thiếu giữa hai lần quan sát thuộc cùng track. [Adapter 3D](../app/modules/lidar_3d/adapter.py) nạp cấu hình và tạo mốc `outside` để CVAT biết lúc nào phải ẩn hộp. Cần nối phiên bản guideline vào luồng này và kiểm trên nhãn xuất ra.
- **Bản thử cục bộ.** Trong thư mục `../cvat-lidar-3d-Test-autolabel-guideline` đã có bộ đọc Word, đọc ảnh theo mục, lưu phiên bản, đối chiếu điều khoản và ghi lại nguồn. Kết quả 8/8 ghi trong báo cáo thử dùng câu trả lời soạn sẵn. Có thể tái sử dụng các phần đó và phải thử riêng khả năng đọc của VLM thật.

## Các bước triển khai

| Bước | Việc cần làm | Khi nào xong |
|---|---|---|
| 1. Chốt ví dụ và đáp án | Viết hai guideline mẫu v1, v2 và đánh dấu trước frame nào phải có hộp, frame nào phải trống. Dùng cùng dữ liệu và cùng kết quả phát hiện đầu vào cho hai lần chạy. | Người phụ trách có thể đọc guideline và tự điền được bảng nghiệm thu bên dưới. |
| 2. Đọc toàn bộ phiên bản | Đưa phần đọc tài liệu từ bản thử sang repo chính. Bắt đầu với Word có bảng và ảnh. Khi tài liệu dài, đọc theo mục rồi đối chiếu các mục liên quan, ví dụ và ngoại lệ. Nếu tài liệu là phụ lục, ghép với bản gốc mà phụ lục chỉ định. | Mỗi điều khoản có vị trí để mở lại trong nguồn. Trang hoặc hình đọc lỗi được chỉ rõ. Cả điều khoản thêm, sửa và bỏ đều xuất hiện khi so hai phiên bản. |
| 3. Chuyển điều khoản thành hành vi | Lập bảng khả năng nhỏ ngay trong code. Mỗi dòng ghi pipeline biết làm gì, áp dụng cho lớp nào, cần dữ liệu gì, nhận tham số nào và có ca kiểm thử nào. VLM đề xuất cách áp dụng, code đối chiếu với bảng. Thêm khả năng đầu tiên là ngưỡng nội suy riêng cho lớp xe con. | Quy tắc rõ và được hỗ trợ sinh ra cấu hình hợp lệ. Giá trị 3 dành cho xe con chỉ đổi hành vi của lớp đó. Khi bổ sung khả năng mới, người sửa code cập nhật dòng tương ứng cùng ca kiểm thử. |
| 4. Nối vào luồng Auto Label | Bổ sung chọn phiên bản trong [giao diện](../app/ui/app.js). Bước kiểm tra trước khi chạy hiển thị thay đổi và điểm còn vướng. Khi tạo job, [job runner](../app/pipeline/job_runner.py) lưu bản sao của quy tắc, mã nhận dạng nội dung tài liệu và cấu hình thực thi. Adapter lấy ngưỡng từ bản sao này. | Phiên bản hiển thị trước khi chạy khớp phiên bản job sử dụng. Hai job dùng v1 và v2 đồng thời vẫn cho đúng kết quả riêng. Chạy lại job với cùng phiên bản dùng bản đã lưu, số lần gọi VLM khi pre-label bằng 0. |
| 5. Chạy thử và nghiệm thu | Chạy ca kiểm thử có đáp án soạn sẵn để bắt lỗi code. Sau đó cho VLM thật đọc hai tài liệu mẫu từ đầu, đối chiếu với đáp án của người phụ trách, rồi chạy qua tracker, xuất track và xem các frame trong một task CVAT thử. | Báo cáo riêng kết quả đọc guideline và kết quả hộp theo frame. Ghi rõ lỗi ở bước đọc tài liệu, ghép track, nội suy hay xuất CVAT để sửa đúng chỗ. |

## Khi nào áp dụng, khi nào hỏi

| Điều khoản ví dụ | Cách xử lý |
|---|---|
| “Với xe con, nội suy khi cùng xe có quan sát ở cả hai đầu và thiếu tối đa 3 frame liên tiếp ở giữa.” | Khi pipeline đã hỗ trợ ngưỡng theo lớp và có đủ hai quan sát cùng track, áp dụng giá trị 3. |
| “Xe khuất ngắn thì giữ hộp.” | Trả về câu hỏi gắn với đúng mục của tài liệu. Chẳng hạn “Ngắn là tối đa mấy frame? Nếu xe chưa xuất hiện trở lại thì có giữ hộp không?” Lưu câu trả lời cùng phiên bản để lần chạy sau dùng lại. |
| “Chỉ nội suy khi xác nhận xe bị một vật khác che.” | Ý nghĩa đã rõ. Một đoạn mất quan sát cũng có thể do detector bỏ sót. Nếu pipeline chỉ biết track có khoảng trống, ghi rõ cần bổ sung khả năng xác nhận vật che trước khi áp dụng điều khoản này. |

Chỉ kích hoạt bản mới cho phạm vi chạy khi các điều khoản ảnh hưởng đến phạm vi đó đã có cách thực hiện. Nếu nguồn đọc lỗi, hai mục mâu thuẫn hoặc còn thiếu khả năng, hiển thị đúng lý do. Bản đang sử dụng vẫn sẵn cho các job chọn rõ phiên bản đó. Lần chạy cũ giữ bản quy tắc riêng để có thể kiểm tra lại về sau. Dự án chưa khai báo guideline tiếp tục dùng cấu hình mặc định hiện có.

## Ca nghiệm thu đầu tiên

Hai guideline giả lập quy định chỉ nội suy giữa hai quan sát của **cùng xe con**, tính theo số frame thiếu liên tiếp ở giữa. Nếu vượt ngưỡng thì để trống toàn bộ khoảng thiếu. Cả hai đều yêu cầu dừng hộp nếu chưa thấy xe trở lại. v1 đặt ngưỡng 2, v2 đặt ngưỡng 3. Đây là đáp án dự kiến để triển khai, chưa phải kết quả đã đo.

| Dữ liệu đầu vào | Nhãn mong đợi với v1 | Nhãn mong đợi với v2 |
|---|---|---|
| Thấy cùng xe ở frame 10 và 13 | Có hộp ở 11, 12 | Có hộp ở 11, 12 |
| Thấy cùng xe ở frame 10 và 14 | Trống ở 11–13 | Có hộp ở 11, 12, 13, cùng ID với xe ở hai đầu |
| Thấy cùng xe ở frame 10 và 15 | Trống ở 11–14 | Trống ở 11–14 |
| Thấy xe lần cuối ở frame 10, clip kết thúc ở 13 | Trống ở 11–13 | Trống ở 11–13 |
| Thấy xe A ở 10 rồi thấy xe B ở 14 | Không nối A với B | Không nối A với B |

Kiểm thêm một lớp ngoài phạm vi, chẳng hạn xe tải, và một bản guideline chỉ sửa câu chữ. Cả hai ca phải cho cùng nhãn như trước. Với ca 10–14, kiểm cả việc tracker ghép đúng xe ở hai đầu và việc CVAT thật sự hiện hoặc ẩn từng hộp. Nếu tracker gán hai ID khác nhau, ghi nhận lỗi ghép xe trước khi đánh giá bước nội suy.

Khi báo cáo, ghi số điều khoản VLM diễn giải đúng trên tổng số điều khoản mẫu, liệt kê từng chỗ hiểu sai và đếm số frame có hộp thừa hoặc thiếu so với bảng. Ca 10–14 đạt khi v1 có 0/3 hộp, v2 có 3/3 hộp ở khoảng thiếu và cả hai giữ đúng ID ở hai đầu.

## Thứ tự bàn giao

Triển khai theo bốn commit cục bộ có thể kiểm tra độc lập. Commit 1 gồm hai guideline mẫu, đáp án và bộ đọc tài liệu. Commit 2 gồm bảng khả năng, quy tắc theo lớp và xử lý điều khoản chưa rõ. Commit 3 nối phiên bản vào giao diện, job và tracker. Commit 4 bổ sung ca kiểm tra xuyên suốt và ghi lại kết quả nghiệm thu. Chỉ đưa tài liệu giả lập vào Git. Guideline nội bộ và kết quả chạy trên dữ liệu công ty nằm trong workspace cục bộ.

Sau khi ví dụ đầu tiên đạt đáp án ở cả bước đọc lẫn bước xuất nhãn, chọn điều khoản tiếp theo từ một thay đổi guideline thực tế. Bảng khả năng sẽ lớn dần theo những thao tác dự án thật sự dùng.
