# Guideline gán nhãn 3D cuboid của dự án

## 1. Phạm vi

- Dữ liệu là nuScenes: LiDAR 360 độ và 6 camera, 2 frame mỗi giây.
- Vẽ một hộp 3D (cuboid) cho mỗi vật thuộc danh sách nhãn ở mục 2, trong mọi frame mà quy định ở mục 4, 5 và 9 yêu cầu.
- Chỉ dùng 10 nhãn ở mục 2. Vật không thuộc nhãn nào thì không gán.
- Cảnh ban đêm hoặc trời mưa gán như cảnh ban ngày.

## 2. Danh sách nhãn

| Nhãn | Gồm những gì |
| --- | --- |
| car | Xe chủ yếu để chở người: sedan, hatchback, SUV, jeep, van, minivan. |
| truck | Xe chủ yếu để chở hàng: xe tải, xe bán tải (pickup), đầu kéo. Xe chở đất đá hoặc vật liệu xây dựng cũng là truck. |
| bus | Xe thiết kế để chở hơn 10 người: xe buýt, xe khách, xe đưa đón, xe buýt khớp nối. |
| trailer | Rơ-moóc của xe tải, xe con hoặc xe máy, kể cả khi đang đỗ rời. |
| construction_vehicle | Xe thiết kế để thi công, ví dụ máy xúc. |
| pedestrian | Người ở ngoài xe: người lớn, trẻ em, công nhân, cảnh sát. Ma-nơ-canh cũng là pedestrian. |
| motorcycle | Xe máy, xe tay ga, xe máy điện, và xe ba bánh nhẹ có mái che. |
| bicycle | Xe đạp và xe đạp điện. |
| traffic_cone | Mọi loại cọc tiêu giao thông. |
| barrier | Rào chắn tạm bằng kim loại, bê tông hoặc nhựa đổ nước, đặt để chuyển hướng xe hoặc người. |

### Trường hợp dễ nhầm nhãn

- Đầu kéo đang kéo rơ-moóc là hai vật: đầu kéo gán truck, rơ-moóc gán trailer.
- Xe đang bị xe khác kéo gán theo nhãn của chính nó, không gán trailer.
- Xe buýt khớp nối: mỗi khoang cứng là một hộp bus. Nếu không thấy khớp nối thì vẽ một hộp bus.
- Xe cảnh sát và xe cứu thương gán theo kiểu thân xe, như xe thường cùng kiểu.
- Các rào chắn nối liền hoặc đặt cạnh nhau: mỗi tấm là một hộp barrier.

## 3. Vật không gán

- Không gán giá để xe đạp. Xe đạp dựng trong giá vẫn gán bicycle, mỗi chiếc một hộp.
- Không gán xe đẩy em bé, xe lăn, ván trượt, xe đứng cá nhân. Người đẩy, ngồi hoặc đứng trên chúng vẫn gán pedestrian.
- Không gán động vật, vật đẩy kéo bằng tay (xe rùa, xe đẩy hàng, thùng rác có bánh), rác và vật rơi trên đường.
- Không gán rào chắn lắp cố định.
- Không gán người ngồi trong car, truck, bus hoặc construction_vehicle.
- Không gán hình phản chiếu của vật trong cửa kính hoặc gương.
- Không gán xe thu dữ liệu (xe mang LiDAR).

## 4. Khoảng cách gán

- Khoảng cách tính từ LiDAR đến tâm hộp, trên mặt phẳng ngang.
- Gán car, truck, bus, trailer và construction_vehicle ở khoảng cách tối đa 50 m.
- Gán pedestrian, motorcycle, bicycle và traffic_cone ở khoảng cách tối đa 40 m.
- Gán barrier ở khoảng cách tối đa 30 m.
- Frame nào vật ở xa hơn khoảng cách tối đa của nhãn thì không vẽ hộp trong frame đó.

## 5. Vật có ít điểm LiDAR

- Gán vật có ít nhất 1 điểm LiDAR. Vật không có điểm LiDAR nào vẫn gán nếu nhìn rõ trên ảnh camera và xác định được vị trí của nó.
- Với vật có ít điểm, dùng ảnh camera để kiểm vị trí, kích thước và hướng của hộp.

## 6. Cách vẽ hộp

- Mỗi vật chỉ có một hộp.
- Hộp của hai vật thuộc car, truck, bus, trailer hoặc construction_vehicle không được chồng lên nhau. Ngoại lệ: hộp đầu kéo và hộp rơ-moóc được gối lên nhau tối đa 3 m ở chỗ khớp nối.
- Hộp ôm sát thân vật: các điểm LiDAR của thân vật nằm trong hộp, không để khoảng trống thừa.
- Khi chỉ thấy một phần vật, vẽ hộp theo kích thước đầy đủ của vật, mặt hộp gần LiDAR đặt sát các điểm đo được.
- Đáy hộp nằm trên mặt đất, lệch ít hơn 0,3 m.
- Hộp chỉ xoay quanh trục thẳng đứng, không nghiêng theo mặt dốc.
- Hộp pedestrian gồm cả tay, chân và đồ người đó đang mang. Nhiều người cùng mang một vật thì chỉ hộp của một người gồm vật đó.
- Hộp của xe không gồm gương chiếu hậu, và không gồm cần cẩu hay bộ phận vươn ra ở cao hơn 1,5 m.

### Người đi xe hai bánh

- Người lái và người ngồi sau nằm chung một hộp với motorcycle hoặc bicycle, không có hộp pedestrian riêng.
- Người đứng cạnh hoặc dắt xe có hộp pedestrian riêng, không nằm trong hộp của xe.

## 7. Kích thước hộp

- Một vật giữ nguyên dài, rộng, cao ở mọi frame của track. Lấy kích thước ở frame nhìn rõ vật nhất.
- Nếu không frame nào thấy đủ vật thì dùng kích thước thường gặp trong bảng.
- Hộp có kích thước nằm ngoài khoảng cho phép trong bảng thì phải kiểm lại nhãn và hộp.
- Chiều dài của hộp là chiều theo hướng của hộp. Riêng barrier, chiều dài là bề dày của tấm rào, chiều rộng là chiều chạy dọc theo rào.

| Nhãn | Thường gặp: dài × rộng × cao (m) | Dài cho phép (m) | Rộng cho phép (m) | Cao cho phép (m) |
| --- | --- | --- | --- | --- |
| car | 4,62 × 1,98 × 1,64 | 3,60 – 5,80 | 1,62 – 2,35 | 1,34 – 2,50 |
| truck | 6,42 × 2,34 × 2,56 | 4,62 – 12,00 | 1,68 – 3,63 | 1,84 – 3,97 |
| bus | 10,91 × 2,91 × 3,37 | 7,42 – 14,50 | 1,98 – 3,84 | 2,29 – 4,45 |
| trailer | 14,01 × 2,33 × 3,89 | 7,00 – 16,11 | 1,17 – 2,68 | 1,95 – 4,47 |
| construction_vehicle | 4,55 × 2,52 × 2,35 | 3,55 – 7,51 | 1,97 – 4,16 | 1,83 – 3,88 |
| pedestrian | 0,76 × 0,68 × 1,75 | 0,45 – 1,00 | 0,45 – 0,95 | 1,25 – 2,24 |
| motorcycle | 2,07 × 0,71 × 1,63 | 1,35 – 2,48 | 0,46 – 0,85 | 1,06 – 1,96 |
| bicycle | 1,81 × 0,65 × 1,22 | 1,15 – 2,30 | 0,50 – 1,10 | 0,98 – 2,10 |
| traffic_cone | 0,46 × 0,47 × 0,73 | 0,32 – 0,64 | 0,33 – 0,66 | 0,51 – 1,02 |
| barrier | 0,62 × 2,07 × 1,05 | 0,37 – 0,99 | 1,24 – 3,31 | 0,63 – 1,68 |

## 8. Hướng của hộp

- Với car, truck, bus, construction_vehicle, motorcycle và bicycle, hướng của hộp là hướng đầu xe.
- Với trailer, hướng của hộp là hướng về phía đầu kéo.
- Với pedestrian đang đi, hướng của hộp là hướng đi. Với pedestrian đứng yên hoặc ngồi, hướng của hộp là hướng phía trước của thân người.
- Với barrier, hướng của hộp vuông góc với mặt rào, quay về phía nào cũng được.
- Với traffic_cone, hướng của hộp không quan trọng.
- Hướng của hộp không được lật ngược 180 độ giữa hai frame liền nhau của một track.

## 9. Track

- Một vật có đúng một track trong cả cảnh, kể cả khi vật biến mất rồi xuất hiện lại.
- Hai vật khác nhau không được chung một track.
- Một track chỉ có một nhãn ở mọi frame.
- Vật đứng yên giữ nguyên vị trí thật và hướng ở mọi frame, kể cả khi điểm LiDAR của nó xê dịch nhẹ giữa các frame.
- Với mọi nhãn, khi một vật biến mất rồi xuất hiện lại, nội suy hộp cho các frame bị mất nếu số frame bị mất tối đa là 2 frame. Mất lâu hơn thì không vẽ hộp ở các frame bị mất.
- Không vẽ hộp trước frame đầu tiên và sau frame cuối cùng thấy vật.

## 10. Thuộc tính

- Không gán mức độ nhìn thấy (visibility), trạng thái của xe (đỗ, dừng, chạy), trạng thái của người, và có người lái hay không.
- Thuộc tính occluded do người gán đánh dấu khi vật bị vật khác che.
- Các thuộc tính lqs_flag, lqs_score, branch, size_clamped và camera do chương trình pre-label ghi để người duyệt tham khảo.
