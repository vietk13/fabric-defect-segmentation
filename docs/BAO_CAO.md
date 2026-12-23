# Báo cáo: phân vùng lỗi vải trên ảnh dây chuyền

Mọi con số dưới đây lấy từ `runs/*/log.csv`, `runs/*/results.json` và `docs/benchmark.json`.

## 1. Bài toán

**Vấn đề.** Vải lỗi lọt qua khâu kiểm vải sẽ bị cắt và may thành sản phẩm, lúc đó mới phát hiện thì phải thay thân hoặc bỏ hàng. Kiểm bằng mắt thì mỏi và không đều giữa các ca, nhất là với lỗi chỉ vài pixel.

**Người dùng.** Nhân viên kiểm vải ở kho và QC trước công đoạn cắt. Hệ thống không thay họ ra quyết định, mà chỉ đúng chỗ cần nhìn trên cây vải.

**Vì sao chọn segmentation.** Người cắt cần biết lỗi nằm đâu và dài bao nhiêu để né hoặc tính điểm vải. Classification chỉ trả lời có hay không. Nhiều lỗi là đường mảnh, chéo, nên khung chữ nhật của detection sẽ chứa phần lớn là vải tốt.

**Đo thành công bằng gì.**

| Metric | Vai trò | Lý do |
|---|---|---|
| Dice theo ảnh (macro) | Metric chính, dùng chọn model | Mỗi ảnh lỗi nặng ngang nhau. Nếu gộp mọi pixel, một lỗi 143.220 px sẽ át hàng chục lỗi 20 px |
| Tỉ lệ bắt được lỗi | Metric nghiệp vụ | Bỏ sót là sai lầm đắt nhất: vải lỗi đi tiếp vào cắt may |
| Số báo nhầm mỗi ảnh | Ràng buộc | Báo nhầm nhiều thì người kiểm sẽ bỏ qua cảnh báo |

Không dùng pixel accuracy: chỉ 0,19% pixel là lỗi, nên đoán "sạch hết" đã đạt 99,8%.

## 2. Dữ liệu

**Nguồn.** AITEX Fabric Image Database, ảnh xám chụp vải dệt thật, kích thước 4096x256, có mask từng pixel.

**Làm sạch.** Từ 106 ảnh lỗi và 141 ảnh sạch, loại 2 ảnh: `0100_025_08` không có mask, `0106_010_03` có mask rỗng. Hai ảnh `0044` và `0097` có 3 file mask, được gộp lại. Còn 245 ảnh.

**Chia tập.** Chia theo **ảnh** trước rồi mới cắt crop, để hai crop của cùng một dải vải không nằm ở hai tập. Chia phân tầng theo loại lỗi và loại vải, seed 42.

| | Train | Val | Test |
|---|---|---|---|
| Ảnh lỗi | 60 | 22 | 22 |
| Ảnh sạch | 85 | 28 | 28 |

![Tổng quan dữ liệu](figures/data_overview.png)

**Mất cân bằng ở ba mức:**
- Pixel: 0,19% là lỗi.
- Loại lỗi: xơ vón có 39 ảnh; nút sợi, dính tạp và nứt sợi ngang mỗi loại 1 ảnh. Ba loại này đưa hết vào train, nên **test không nói gì về chúng**.
- Kích thước: trung vị 98 px, 43/104 ảnh có tổng diện tích lỗi dưới 50 px.

**Xử lý và augmentation:**

| Kỹ thuật | Vì sao |
|---|---|
| Một nửa số crop lấy quanh vùng lỗi, chọn ảnh lỗi đều nhau | Cắt ngẫu nhiên thì phần lớn crop không có lỗi |
| Lật ngang, lật dọc | Lỗi lật lại vẫn là lỗi |
| Đổi sáng, tương phản, thêm nhiễu nhẹ | Ánh sáng và camera thay đổi giữa các ca |
| **Không** xoay góc bất kỳ, không làm mờ | Xoay làm sai hướng sợi dọc/ngang; làm mờ xoá mất lỗi vài pixel |

## 3. Phương pháp và huấn luyện

![Kiến trúc](figures/architecture.svg)

**Model.** U-Net với encoder MobileNetV2, khoảng 2,4 triệu tham số. Lý do:
- 60 ảnh lỗi để train là rất ít, model lớn dễ học thuộc.
- Đích đến là máy tính ở xưởng, thường không có GPU.
- Có thêm một nhánh ở độ phân giải gốc, vì lỗi 3x3 px sẽ biến mất sau vài lần giảm mẫu.
- Mạng tích chập hoàn toàn nên train trên crop 256x256 nhưng suy luận thẳng cả dải 4096x256, không phải ghép ô.

**Cấu hình chung.** AdamW, OneCycle với lr tối đa 1e-3, 15 epoch, 320 crop mỗi epoch, batch 8, loss BCE + Dice. Checkpoint và ngưỡng đều chọn trên val, sau đó áp nguyên lên test.

**Ablation.** Mỗi lần chỉ đổi một biến, cùng seed 42 và cùng chuỗi crop.

| Thí nghiệm | Biến đổi | Dice val | Dice test | Bắt lỗi test | Báo nhầm/ảnh test |
|---|---|---|---|---|---|
| Baseline | | 0,418 | 0,287 | 62,5% | 0,40 |
| Không dùng ImageNet | trọng số khởi tạo | 0,073 | 0,030 | 41,7% | 9,90 |
| Chỉ BCE | loss | 0,332 | 0,254 | 58,3% | 0,22 |

- **Pretrained quyết định phần lớn kết quả.** Với cùng 15 epoch, model học từ đầu gần như chưa học được gì. Có thể train lâu hơn sẽ khá lên, nên kết luận chỉ đúng trong ngân sách này.
- **Dice loss giúp bắt thêm lỗi.** BCE tính trung bình trên mọi pixel nên model thiên về im lặng: ít báo nhầm hơn nhưng sót nhiều hơn.

![Đường cong huấn luyện](figures/training_curves.png)

## 4. Đánh giá và phân tích lỗi

Phân tích để tìm hướng cải tiến được làm trên **val**; test không tham gia vào quyết định nào.

![Lỗi của baseline trên val](figures/errors_baseline_s42_val.png)

**Pattern 1: hoạ tiết dệt che mất lỗi nhỏ, nhạt màu.** Nep (kết xơ) chỉ bắt được 1/5. Ở `0096` và `0087`, Grad-CAM có sáng tại lỗi nhưng cũng sáng khắp nền dệt: model nhận ra điều gì đó, nhưng tín hiệu chìm trong hoạ tiết.

**Pattern 2: tô rộng hơn lỗi thật.** Với lỗi dưới 50 px, vùng dự đoán lớn gấp 3,1 lần mask (trung vị). Tìm đúng chỗ nhưng Dice vẫn thấp.

**Pattern 3: báo nhầm ở mép trên và mép dưới ảnh.** Thấy ở `0012_000_06` và `0006_000_06`. Mép ảnh thiếu ngữ cảnh và chịu ảnh hưởng của phần đệm số 0 trong tích chập.

**Pattern 4: nền trắng ngoài biên vải.** Ở `0063`, Grad-CAM dồn vào khoảng trắng bên ngoài mép vải. Khoảng trắng này còn làm lệch phép chuẩn hoá theo ảnh, khiến phần vải bị nén tương phản.

## 5. Vòng cải tiến

| Hướng thử (seed 42) | Nhắm vào | Dice val | Bắt lỗi val | Báo nhầm/ảnh val | Quyết định |
|---|---|---|---|---|---|
| Baseline | | 0,418 | 76,9% | 0,36 | |
| A. Dice tính riêng từng crop | Pattern 2 | 0,435 | 80,8% | 1,64 | Bỏ |
| B. Thêm kênh khử hoạ tiết | Pattern 1 | **0,455** | **80,8%** | 0,36 | **Chọn** |
| A + B | Cả hai | 0,333 | 88,5% | 5,66 | Bỏ |

**Hướng A thất bại và lý do.** Dice từng crop chỉ tính trên crop có lỗi, nên crop sạch mất phần phạt của Dice. Model bắt thêm được lỗi nhưng báo nhầm tăng 4,5 lần. Bài học: sửa loss cho lỗi nhỏ phải giữ áp lực trên vải sạch.

**Hướng B lặp lại với 3 seed (42, 43, 44):**

| | Dice test | IoU test | Bắt lỗi test | Báo nhầm/ảnh | Ảnh sạch bị báo | F1 mức ảnh |
|---|---|---|---|---|---|---|
| Trước | 0,315 ± 0,026 | 0,225 ± 0,021 | 65,3% ± 2,4 | 0,26 ± 0,14 | 6,0% ± 5,5 | 0,816 ± 0,019 |
| Sau | **0,437 ± 0,038** | **0,315 ± 0,030** | **81,9% ± 2,4** | 0,27 ± 0,10 | 11,9% ± 5,5 | **0,875 ± 0,021** |

Cả 3 seed đều tăng. Tiến bộ dồn vào đúng chỗ đã nhắm: với seed 42, ảnh có lỗi dưới 50 px từ bắt được 6/11 lên 11/11.

**Cái giá phải trả:**
- Tỉ lệ ảnh sạch bị báo nhầm tăng từ 6,0% lên 11,9%.
- Dice gộp pixel trên val giảm từ 0,734 xuống 0,431: vùng lỗi rất lớn bị tô thiếu nhiều hơn. Trên test thì gần như không đổi (0,378 và 0,401).
- Ca `0019_016_03` baseline bắt được thì bản mới lại sót (seed 42).

**Lỗi còn lại của bản mới trên test:**

![Lỗi của bản cải tiến trên test](figures/errors_improve_residual_s42_test.png)

- Lỗi 50 đến 1000 px, nhạt màu vẫn chỉ bắt được 3/7. Riêng xoăn sợi ngang chỉ có **1 ảnh** trong tập train.
- Một phần "sai" có thể do nhãn. `0042` có hai vết giống nhau nhưng chỉ một vết được gán. Ảnh "sạch" `0001_000_04` có đốm đen nhìn rõ. Cần người có chuyên môn xem lại.

## 6. Phần tự nghĩ thêm

### Kênh khử hoạ tiết dệt

Vải dệt là hoạ tiết lặp lại, nên trong miền tần số năng lượng dồn vào ít đỉnh nhọn. Lỗi thì không lặp nên trải ra khắp phổ. Cách làm trong `src/preprocess.py`:

1. Trừ nền sáng tối cục bộ.
2. Biến đổi Fourier, tìm các đỉnh vượt trội so với vùng lân cận và xoá chúng.
3. Biến đổi ngược, làm mượt nhẹ, đưa vào mạng làm kênh thứ hai.

![Minh hoạ kênh khử hoạ tiết](figures/residual_demo.png)

Ở cột "Broken pick", mắt thường gần như không thấy lỗi trong ảnh gốc, nhưng nó hiện thành một đường ở kênh mới. Phép này không cần học, không cần ảnh mẫu của từng loại vải và tốn khoảng 39 ms mỗi dải (gồm cả chuẩn hoá). Lọc Fourier cho vải không phải là mới; phần tự làm ở đây là đưa kết quả vào U-Net làm kênh phụ và kiểm chứng bằng thí nghiệm có đối chứng.

### Chấm điểm theo hệ 4 điểm

Ngành may nói chuyện bằng điểm vải, không bằng Dice. API đổi chiều dài lỗi ra điểm: tới 3 inch 1 điểm, tới 6 inch 2 điểm, tới 9 inch 3 điểm, dài hơn 4 điểm. Tỉ lệ mm/pixel đang là **giá trị giả định 0,2**, phải hiệu chuẩn theo camera thật trước khi dùng.

### Hướng tiếp theo

1. Che phần ngoài biên vải trước khi chuẩn hoá (pattern 4).
2. Đệm phản chiếu ở mép trên và dưới khi suy luận (pattern 3).
3. Thêm ảnh lỗi hiếm; trước mắt thử dán lỗi sang vải sạch. Code đã có tham số `paste_prob` nhưng **chưa chạy thí nghiệm**.
4. Giữ Dice từng crop nhưng thêm phần phạt cho crop sạch.
5. Thử trên loại vải chưa từng thấy khi train.

## 7. Triển khai

![Luồng xử lý](figures/pipeline.svg)

**Export.** ONNX opset 17, chiều rộng động. So với PyTorch trên 10 ảnh test cỡ 4096x256: lệch logit lớn nhất 2,2e-5, **0 trong 10.485.760 pixel đổi nhãn** ở ngưỡng 0,5.

**Tối ưu.** Lượng tử hoá INT8 tĩnh, hiệu chuẩn bằng 47 ảnh train. Đo trên 1 luồng CPU Intel Xeon 2,8 GHz, 20 lần, cả dải 4096x256, chưa tính tiền xử lý:

| Bản | p50 | p95 | Kích thước | Dice test | Bắt lỗi test |
|---|---|---|---|---|---|
| PyTorch FP32 | 1042 ms | 1108 ms | 9,8 MB | 0,455 | 83,3% |
| ONNX FP32 | 604 ms | 617 ms | 9,5 MB | 0,455 | 83,3% |
| ONNX INT8 | **282 ms** | **306 ms** | **2,8 MB** | 0,458 | 83,3% |

INT8 nhanh hơn PyTorch 3,7 lần mà không mất độ chính xác đo được, tương đương 3,5 dải mỗi giây. Model triển khai là seed 42, seed định sẵn từ đầu, không phải seed có điểm test cao nhất.

**API.** `POST /predict` nhận ảnh, trả kết luận, danh sách lỗi (vị trí, diện tích, chiều dài, độ tin cậy, điểm), ảnh tô vùng lỗi và thời gian xử lý. File hỏng, quá 20 MB hoặc sai kích thước đều có thông báo lỗi rõ. API không cần PyTorch.

**Web demo.** Chọn ảnh mẫu hoặc tải ảnh lên, kéo ngưỡng, bấm vào dòng lỗi để nhảy tới vị trí trên dải vải.

![Web demo](figures/web_demo.png)

## Giới hạn

- Test chỉ có 22 ảnh lỗi với 24 vùng lỗi, mỗi vùng tương ứng khoảng 4 điểm phần trăm.
- Ảnh chia theo tập có thể đến từ cùng cây vải, nên kết quả trên vải hoàn toàn mới có thể thấp hơn.
- Ảnh AITEX chụp trong điều kiện cố định. Dùng ở xưởng cần ảnh từ camera thật và huấn luyện bổ sung.
