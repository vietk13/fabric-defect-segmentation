# Kịch bản video (khoảng 8 phút)

Chuẩn bị: mở `slides/index.html` (phím mũi tên để chuyển), chạy sẵn `uvicorn api.main:app --port 8010`, mở http://localhost:8010. Nói bằng lời của bạn, phần dưới là ý chính.

| Thời gian | Slide | Ý cần nói |
|---|---|---|
| 0:00 | 1 | Giới thiệu tên, đề tài |
| 0:20 | 2. Bài toán | Vải lỗi lọt vào khâu cắt thì phải thay thân hoặc bỏ. Người dùng là nhân viên kiểm vải. Cần biết lỗi ở đâu nên chọn segmentation |
| 1:10 | 3. Dữ liệu | AITEX, 245 ảnh, chia theo ảnh để không rò rỉ. Chỉ 0,19% pixel là lỗi nên không dùng accuracy |
| 2:00 | 4. Cách làm | U-Net nhẹ vì ít dữ liệu và phải chạy trên CPU. Ablation: bỏ ImageNet thì Dice từ 0,287 còn 0,030 |
| 3:00 | 5. Lỗi | Chỉ vào từng hàng: hoạ tiết che lỗi, tô quá tay, báo nhầm ở mép |
| 4:00 | 6. Ý tưởng | Hoạ tiết lặp là đỉnh phổ Fourier, xoá đi thì lỗi lộ ra. Chỉ vào cột Broken pick |
| 4:50 | 7. Kết quả | 3 seed đều tăng: bắt lỗi 65,3% lên 81,9%. Kể cả hướng đổi loss thất bại và lý do |
| 5:40 | 8. Triển khai | ONNX khớp bản gốc, INT8 nhanh hơn 3,7 lần, không giảm độ chính xác |
| 6:10 | Web demo | Xem dưới |
| 7:30 | 9. Bài học | Điểm yếu còn lại và việc làm tiếp |

## Demo trực tiếp

1. Chọn `0012_006_02` (đứt sợi), bấm Kiểm tra. Chỉ vùng đỏ và bảng lỗi.
2. Chọn một ảnh xơ vón `019`: lỗi chỉ vài pixel vẫn bắt được.
3. Chọn `0064_022_00` (rách biên): model **bỏ sót**. Nói thẳng lý do: lỗi nhạt, nền trắng ngoài biên làm lệch chuẩn hoá.
4. Kéo ngưỡng xuống thấp để thấy bắt nhiều hơn thì báo nhầm cũng nhiều hơn.
5. Mở `/docs`, gọi thử `POST /predict`.

## Câu thầy có thể hỏi

- **Vì sao Dice chỉ 0,44?** Lỗi 10 đến 50 px nên lệch viền 1 px đã mất nhiều điểm. Vì vậy mình báo thêm tỉ lệ bắt được lỗi, 81,9%.
- **Sao biết không phải may mắn?** Chạy 3 seed, seed nào cũng tăng. Ngưỡng chọn trên val, không chọn trên test.
- **Kênh khử hoạ tiết có thay được model không?** Không. Nó chỉ làm lỗi nổi lên; mép vải và nếp sáng tối cũng nổi theo, nên vẫn cần mạng phân biệt.
- **Vì sao INT8 không giảm độ chính xác?** Hiệu chuẩn bằng ảnh train thật và lượng tử hoá trọng số theo từng kênh. Dice 0,458 so với 0,455 là dao động nhỏ, không phải INT8 tốt hơn.
- **Vì sao không dùng YOLO?** Lỗi là đường mảnh, chéo; khung chữ nhật chứa phần lớn vải tốt và không cho chiều dài thật.
- **Pattern lỗi nào chưa sửa?** Báo nhầm ở mép ảnh, nền trắng ngoài biên, loại lỗi chỉ có 1 ảnh train.
