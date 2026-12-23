# Bản ghi demo thật

Sáu ảnh trong tập **test** được gửi tới `POST /predict` (model INT8, ngưỡng 0,7). Số liệu chép nguyên từ câu trả lời của API. Mỗi hình cắt 512 px quanh vị trí đáng chú ý: trên là ảnh gốc, giữa là mask thật, dưới là vùng model tô đỏ.

## 1. Đứt sợi (broken yarn)

Ảnh `0012_006_02`. Kết luận của model: **LỖI**, 2 vùng, tổng 2 điểm. Model chạy 357 ms.

So với nhãn thật: có 2 lỗi, bắt được 2, báo nhầm 0 vùng.

| Vị trí x, y | Rộng x cao (px) | Diện tích (px) | Tin cậy | Điểm |
|---|---|---|---|---|
| 3220, 11 | 9 x 172 | 672 | 0.974 | 1 |
| 3216, 203 | 9 x 51 | 290 | 0.98 | 1 |

![Đứt sợi (broken yarn)](demo/0012_006_02.jpg)

## 2. Xơ vón (fuzzyball), lỗi rất nhỏ

Ảnh `0028_019_02`. Kết luận của model: **LỖI**, 1 vùng, tổng 1 điểm. Model chạy 330 ms.

So với nhãn thật: có 1 lỗi, bắt được 1, báo nhầm 0 vùng.

| Vị trí x, y | Rộng x cao (px) | Diện tích (px) | Tin cậy | Điểm |
|---|---|---|---|---|
| 3805, 188 | 5 x 5 | 18 | 0.911 | 1 |

![Xơ vón (fuzzyball), lỗi rất nhỏ](demo/0028_019_02.jpg)

## 3. Nếp gấp (crease)

Ảnh `0069_023_02`. Kết luận của model: **LỖI**, 1 vùng, tổng 1 điểm. Model chạy 292 ms.

So với nhãn thật: có 1 lỗi, bắt được 1, báo nhầm 0 vùng.

| Vị trí x, y | Rộng x cao (px) | Diện tích (px) | Tin cậy | Điểm |
|---|---|---|---|---|
| 3676, 3 | 23 x 247 | 1635 | 0.97 | 1 |

![Nếp gấp (crease)](demo/0069_023_02.jpg)

## 4. Vải sạch

Ảnh `0005_000_05`. Kết luận của model: **ĐẠT**, 0 vùng, tổng 0 điểm. Model chạy 264 ms.

So với nhãn thật: có 0 lỗi, bắt được 0, báo nhầm 0 vùng.

![Vải sạch](demo/0005_000_05.jpg)

## 5. Rách biên (cut selvage), ca model bỏ sót

Ảnh `0064_022_00`. Kết luận của model: **ĐẠT**, 0 vùng, tổng 0 điểm. Model chạy 275 ms.

So với nhãn thật: có 1 lỗi, bắt được 0, báo nhầm 0 vùng.

![Rách biên (cut selvage), ca model bỏ sót](demo/0064_022_00.jpg)

## 6. Đứt sợi ngang (broken pick)

Ảnh `0073_010_03`. Kết luận của model: **LỖI**, 7 vùng, tổng 8 điểm. Model chạy 300 ms.

So với nhãn thật: có 1 lỗi, bắt được 1, báo nhầm 1 vùng.

| Vị trí x, y | Rộng x cao (px) | Diện tích (px) | Tin cậy | Điểm |
|---|---|---|---|---|
| 1119, 171 | 603 x 39 | 4092 | 0.959 | 2 |
| 2582, 240 | 372 x 13 | 2228 | 0.931 | 1 |
| 1864, 211 | 257 x 23 | 1883 | 0.961 | 1 |
| 2160, 229 | 169 x 13 | 1115 | 0.958 | 1 |
| 2390, 238 | 160 x 9 | 774 | 0.926 | 1 |
| 3001, 248 | 165 x 7 | 614 | 0.889 | 1 |
| 1750, 207 | 82 x 8 | 329 | 0.922 | 1 |

![Đứt sợi ngang (broken pick)](demo/0073_010_03.jpg)

Điểm tính theo hệ 4 điểm với tỉ lệ giả định 0,2 mm/pixel, chưa hiệu chuẩn theo camera thật.
