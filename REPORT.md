# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26s.pt` (trọng số COCO, giữ cố định cho cả `baseline`, `round0`, `round1` và `round2` cùng cấu hình 50 epoch, `imgsz=640`, `freeze=23`).
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): **30 ảnh** cố định từ 3 đoạn ghi (`R04`: 10, `R05`: 10, `R06`: 10; SHA-256 `c305e4c28be5da542ca2354b66c706b1af9e576c4cea823d78591c4231465da2`), gồm tổng cộng **98 box**: `car`: **81**, `truck`: **8**, `pedestrian`: **9** (trong đó có 3 ảnh rỗng hợp lệ với 0 box vì mọi xe ở xa đều có chiều cao dưới 16 px: `d19_068.jpg`, `d19_139.jpg`, `d19_267.jpg`).
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Thay vì lấy mẫu thuần ngẫu nhiên từ `init --seed 42` (dễ bị áp đảo bởi ảnh chỉ có `car`), tôi khảo sát toàn bộ 258 ảnh pool và chọn có chủ đích **20 ảnh** trải đều đủ 7 đoạn ghi (`R01`: 3, `R02`: 2, `R03`: 3, `R07`: 3, `R08`: 3, `R09`: 4, `R10`: 2), bảo đảm hai ảnh cùng đoạn ghi cách nhau ít nhất **4,5 giây** (≥ 3 giây). Mục tiêu là vừa bao phủ đa dạng ánh sáng/ngược sáng (`R01`, `R03`), bóng râm cây (`R07`, `R08`), giao lộ đông (`R09`), vừa tăng tỷ lệ hai lớp hiếm (`truck`: 10 box, `pedestrian`: 12 box, `car`: 57 box — tổng 79 box) và đưa vào các ca dễ nhầm theo guideline như xe pickup có giá nóc (`d19_151.jpg`), xe buýt (`d19_093.jpg`) và rơ-moóc khung lưới che xe kéo (`d19_258.jpg`, `d19_286.jpg`).
- **Quy ước tôi tự thêm khi gán nhãn:**
  - **Xe nhà di động / RV đỗ ngoài lề (`d19_272.jpg`):** Bỏ qua tương tự xe buýt/shuttle vì không phải xe con chở người (`car`) hay xe chở hàng/chuyên dụng (`truck`).
  - **Đầu kéo kéo rơ-moóc thùng kín (`d19_168.jpg`):** Chỉ vẽ box `truck` ôm phần đầu kéo (`[71.0, 149.0, 107.0, 185.0]`), loại bỏ hoàn toàn phần rơ-moóc phía sau.
  - **Rơ-moóc khung lưới che khuất xe kéo (`d19_258.jpg`, `d19_286.jpg`) và rơ-moóc biển mũi tên công trình (`d19_137.jpg`):** Không vẽ box cho rơ-moóc khi không nhìn thấy đủ xe kéo để nhận diện lớp.
  - **Xe bị chia đôi bởi cột đèn (`d19_253.jpg`, SUV đỏ bên phải):** Dùng một box duy nhất bao trùm cả hai phần nhìn thấy.
  - **Ngưỡng 16 px trên ảnh 480×300:** Kiểm tra chiều cao thực tế trên lưới pixel phóng đại 4×–8×, bỏ toàn bộ xe/người ở xa dưới 16 px (kể cả khi nhìn thấy mờ như trong `d19_068.jpg`, `d19_139.jpg`, `d19_267.jpg`).

## 2. Kết quả từng phase

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng IoU 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.613 | 0.726 | 0.786 | 0.755 | 0.788 | 0.341 | 0.710 |
| round0 | 20 | 0.698 | 0.809 | 0.776 | 0.792 | 0.836 | 0.618 | 0.640 |
| round1 | 35 | 0.711 | 0.790 | 0.806 | 0.798 | 0.874 | 0.693 | 0.567 |
| round2 | 50 | 0.712 | 0.757 | 0.827 | 0.790 | 0.860 | 0.616 | 0.661 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 54 / 1 / 2 / 15 / 3 | `d19_243.jpg` (uncertainty 0,9405): giao lộ ngược sáng hoàng hôn có nhiều xe đỗ/rẽ chồng lấn và xe ở xa kích thước nhỏ. `d19_271.jpg` (0,8886): bóng râm đậm che hàng xe đỗ và xe tải trắng bị cắt một phần ở mép phải (bị gán nhầm `car` thành `truck` khi soát). `d19_252.jpg` (0,8798): ngược sáng mạnh kèm box thừa trên bụi cây tối ở mép phải. |
| round2 | 15 / 15 | 35 / 0 / 0 / 10 / 1 | `d19_263.jpg` (uncertainty 0,7581): có người đi bộ đứng trong vùng bóng râm giữa hai xe đỗ bên phải bị pre-label bỏ sót hoàn toàn. `d19_140.jpg` (0,7156): model dự đoán đồng thời cả `car` và `truck` (IoU > 0,90) lên cùng một chiếc minivan bạc. `d19_223.jpg` (0,7135): có người đi bộ áo tối màu ở mép phải bị bỏ sót dù kích thước lớn (82 px). |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** Từ `baseline` (0 ảnh train) lên `round2` (50 ảnh train), **mAP50 tăng từ 0,613 lên 0,712 (+0,099)**, **Recall tăng từ 0,786 lên 0,827 (+0,041)** và **F1 tăng từ 0,755 lên 0,790 (+0,035)**. Đáng chú ý nhất, `baseline` chưa quen quy ước riêng của bài lab (hay nhận nhầm xe buýt, pickup và rơ-moóc thành `truck`, khiến `truck` chỉ đạt `AP50 = 0,341` với `11` FP ở ngưỡng 0,25), trong khi sau train `round0` số FP của `truck` giảm mạnh từ 11 xuống 2 và `AP50 truck` vọt lên 0,618 (`0,693` ở `round1`).
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - **Cải thiện nhiều nhất:** `truck` (tăng **+0,275** AP50 từ 0,341 lên 0,616 ở `round2`, đạt đỉnh 0,693 ở `round1`) và `car` (tăng **+0,072** AP50 từ 0,788 lên 0,860 ở `round2`, đạt đỉnh 0,874 ở `round1`). Nguyên nhân là tập train 50 ảnh cung cấp 160 box `car` và 21 box `truck` bám sát quy ước loại trừ xe buýt/rơ-moóc và phân biệt pickup (`car`) với xe tải thùng/xe van kín (`truck`), giúp head phân loại thích nghi nhanh dưới `freeze=23`.
  - **Kém nhất:** `pedestrian` (giảm nhẹ **−0,049** AP50 so với `baseline`: 0,710 → 0,640 → 0,567 → **0,661**). Dù `round2` đã phục hồi +0,094 AP50 so với `round1` ngay sau khi bổ sung 2 người đi bộ bị sót ở `d19_223.jpg` và `d19_263.jpg`, tổng số nhãn `pedestrian` tích lũy qua 50 ảnh mới chỉ đạt **15 box** (với chỉ 1 box ở `round1` và 2 box ở `round2`). Với `freeze=23` và số mẫu ít ỏi trên nền phức tạp, model mới tập trung tốt vào người đi bộ lớn ở lề đường nhưng Recall trên test vẫn chỉ đạt 5/9 (0,556) so với 7/9 (0,778) của trọng số COCO gốc.
- **Lỗi theo ID ảnh (trên `results/round2/`):**
  - **Bỏ sót (FN):** Trong `d19_253.jpg`, hai người đi bộ trên dải phân cách/vạch qua đường tại `[243.0, 148.0, 254.0, 178.0]` (h = 30 px) và `[261.0, 147.0, 271.0, 177.0]` (h = 30 px) bị model bỏ sót (không xuất hiện ở ngưỡng conf ≥ 0,25, trong khi người áo xanh bên phải `[296.0, 143.0, 307.0, 178.0]` được bắt đúng với `conf = 0,80`). *Giả thuyết:* hai người này có bề ngang hẹp (~10 px), đứng sát biển báo trắng nền trời chói sáng, trong khi tập train chỉ có 15 mẫu `pedestrian` và thiếu mẫu người kích thước trung bình đứng cạnh phông nền sáng. Ngoài ra, ở lớp `truck`, chiếc xe tải van kín trắng bên trái trong `d19_024.jpg` (`[40.0, 148.0, 86.0, 176.0]`) bị dự đoán khớp chặt (`IoU = 0,84`) nhưng sai thành `car` (`conf = 0,658`), vừa gây 1 FN `truck` vừa gây 1 FP `car`.
  - **Nhận nhầm (FP):** Trong `d19_253.jpg` (cũng hiển thị trong `results/round2/preview.jpg`), model dự đoán nhầm một `pedestrian` tại `[438.8, 126.3, 466.3, 178.5]` (`conf = 0,323`) lên **người đang đạp xe đạp màu vàng** ở mép phải. *Giả thuyết:* theo quy ước COCO gốc, người ngồi trên xe đạp vẫn kích hoạt đặc trưng `person` ở backbone (đã bị đóng băng bởi `freeze=23`), trong khi tập train 50 ảnh không chứa đủ ví dụ người đi xe đạp để head phân loại học cách ức chế hoàn toàn trường hợp này. Tương tự, chiếc pickup trắng có giá nóc trong `d19_037.jpg` bị gán nhầm `truck` (`[177.2, 123.1, 394.8, 208.5]`, `conf = 0,749`, `IoU = 0,84` với GT `car`), và hai ảnh rỗng `d19_068.jpg`, `d19_267.jpg` xuất hiện box FP do box dự đoán phình nhẹ quá ngưỡng 16 px hoặc nhận nhầm vật ven đường.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?** Ảnh tôi chọn ở vòng 0 được cân đối chủ đích qua cả 7 đoạn ghi (gồm cả `R09` nhiều giao lộ, xe tải và người đi bộ). Ngược lại, bộ chọn bất định (`1 − |2c − 1|` trung bình top 3 box) ưu tiên những ảnh có nhiều xe ở ngưỡng conf ≈ 0,50 như xe đỗ ngược sáng/bóng râm (`R01`, `R03`, `R07`, `R08`, ví dụ `d19_243.jpg`, `d19_140.jpg`) và bỏ qua các đoạn chỉ có 6 ảnh hoặc ảnh ít box tự tin trung bình. Tuy vậy, chính cơ chế này đã bắt được nhiều tình huống nhập nhằng thực sự như lỗi phân loại kép `car`/`truck` (`d19_140.jpg`) và 2 người đi bộ trong bóng râm (`d19_223.jpg`, `d19_263.jpg`), giúp `pedestrian` hồi phục ở vòng 2.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách diễn giải kết quả như thế nào?** Với 30 ảnh chỉ đến từ 3 đoạn ghi (`R04`, `R05`, `R06`), số lượng mẫu ở hai lớp thiểu số rất nhỏ (`truck`: 8 box, `pedestrian`: 9 box). Chỉ cần thay đổi dự đoán trên **1–2 box** (ví dụ nhận nhầm một pickup thành `truck` trong `d19_037.jpg` hoặc thêm/bớt một `pedestrian` trong `d19_253.jpg`) đã làm AP50 của lớp đó dao động ±0,08–0,12 và kéo `mAP50` chung biến động mạnh, nên chênh lệch nhỏ giữa `round1` (0,711) và `round2` (0,712) chưa đủ ý nghĩa thống kê để kết luận vòng 2 bão hòa hoàn toàn.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?** Tôi dừng ở **`round2`** (tổng 50 ảnh train) vì đã hoàn thành đầy đủ chu trình chính 2 vòng active learning của bài lab (giữ nguyên `selections/round3.txt` và `prelabels/round3.xml` do vòng 2 sinh ra với 15 ảnh, độ bất định 0,3458–0,7452). Nếu có thêm hai giờ, tôi sẽ: (1) kiểm tra và chạy tiếp `round3` cùng 1–2 vòng tiếp theo, kết hợp theo dõi đặc biệt những ảnh có `pedestrian` nhỏ và người đi xe đạp (ví dụ `d19_015.jpg` trong pool) để kéo recall lớp `pedestrian` lên ngang/vượt baseline; (2) bổ sung thêm ví dụ phân biệt van chở hàng kín với xe con/pickup và xe ở xa sát ngưỡng 16 px; (3) thử nghiệm bỏ đóng băng nhẹ một số tầng cổ/neck trong nhánh thí nghiệm riêng trên tập validation nội bộ (tách khỏi bộ test) để xem liệu việc thích nghi biểu diễn có giảm hiện tượng nhầm người đi xe đạp thành `pedestrian` hay không.
