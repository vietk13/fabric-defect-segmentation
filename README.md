# Phân vùng lỗi vải (Fabric Defect Segmentation)

Mini project cuối module Computer Vision, AI Engineer K08. Nhân viên kiểm vải đưa ảnh một dải vải 4096x256 vào, model tô ra **đúng vùng lỗi**, kèm vị trí, chiều dài và điểm theo hệ 4 điểm của ngành may.

**Mảng kỹ thuật kết hợp:** semantic segmentation (U-Net + MobileNetV2) + kênh khử hoạ tiết dệt bằng Fourier (ý tưởng riêng) + ONNX INT8 + FastAPI và web demo.

![Web demo](docs/figures/web_demo.png)

---

## 👩‍🏫 Dành cho thầy: cách xem bài

Thầy có thể xem theo 3 mức, từ nhanh đến sâu.

### Mức 1: chỉ đọc, không cần cài gì (khoảng 10 phút)

| Thứ tự | Xem gì | Để thấy gì |
|---|---|---|
| 1 | [docs/BAO_CAO.md](docs/BAO_CAO.md) | Đủ 7 mục của đề: bài toán, dữ liệu, phương pháp, phân tích lỗi, cải tiến, ý tưởng riêng, triển khai |
| 2 | [slides/slides.pdf](slides/slides.pdf) | 9 slide, xem ngay trên GitHub. File nguồn HTML: [slides/index.html](slides/index.html) |
| 3 | [docs/DEMO_TRANSCRIPT.md](docs/DEMO_TRANSCRIPT.md) | **Bản ghi demo thật** trên 6 ảnh test, có cả ca model **bỏ sót** và ca báo nhầm |
| 4 | [docs/results_table.md](docs/results_table.md) và [runs/](runs) | Kết quả 10 lần train, log từng epoch |

### Mức 2: tự chạy web demo, không cần GPU (khoảng 5 phút)

Cần Python 3.10 trở lên và Git. Model ONNX đã có sẵn trong repo.

```bash
git clone https://github.com/vietk13/fabric-defect-segmentation.git
cd fabric-defect-segmentation
python -m venv .venv
.venv\Scripts\activate             # Linux/macOS: source .venv/bin/activate
pip install -r requirements-serve.txt
python scripts/prepare_data.py     # tải AITEX khoảng 170 MB, để web có ảnh mẫu
uvicorn api.main:app --port 8010
```

Mở http://localhost:8010, chọn ảnh `0012_006_02` rồi bấm **Kiểm tra**. Tài liệu API ở http://localhost:8010/docs. Mặc định dùng bản INT8; muốn dùng FP32 thì đặt biến môi trường `MODEL=fp32`.

### Mức 3: huấn luyện lại từ đầu

Xem mục [Huấn luyện lại từ đầu](#huấn-luyện-lại-từ-đầu). Một lần train mất khoảng 12 đến 15 phút trên CPU 2 luồng.

---

## Kết quả chính

Kết quả trên tập test (trung bình ± độ lệch chuẩn của 3 seed):

| | Dice theo ảnh | Tỉ lệ bắt được lỗi | Báo nhầm mỗi ảnh |
|---|---|---|---|
| Baseline | 0,315 ± 0,026 | 65,3% ± 2,4 | 0,26 ± 0,14 |
| Thêm kênh khử hoạ tiết | **0,437 ± 0,038** | **81,9% ± 2,4** | 0,27 ± 0,10 |

Bản INT8 chạy 282 ms cho một dải 4096x256 trên 1 luồng CPU, nhanh hơn PyTorch 3,7 lần và nhỏ hơn 3,5 lần.

**Ý tưởng riêng.** Vải dệt là hoạ tiết lặp nên thành các đỉnh nhọn trong phổ Fourier. Xoá các đỉnh đó thì lỗi lộ ra, rồi đưa vào mạng làm kênh thứ hai.

![Kênh khử hoạ tiết](docs/figures/residual_demo.png)

**Điểm còn yếu.** Tập test nhỏ (22 ảnh lỗi, 24 vùng lỗi). Ảnh sạch bị báo nhầm tăng từ 6,0% lên 11,9%. Lỗi nhạt cỡ 50 đến 1000 px mới bắt được 3/7.

---

## Kiến trúc

![Luồng xử lý](docs/figures/pipeline.svg)

![Kiến trúc](docs/figures/architecture.svg)

## Huấn luyện lại từ đầu

```bash
pip install -r requirements.txt
python scripts/prepare_data.py                                   # tải và chia dữ liệu
python scripts/train.py configs/baseline.json --seed 42          # baseline
python scripts/evaluate.py runs/baseline_s42                     # chọn ngưỡng trên val, đo trên test
python scripts/error_analysis.py runs/baseline_s42 --split val   # hình lỗi và Grad-CAM
python scripts/train.py configs/improve_residual.json --seed 42  # bản cải tiến
python scripts/evaluate.py runs/improve_residual_s42
python scripts/export_onnx.py runs/improve_residual_s42          # ONNX FP32 và INT8, tự kiểm tra khớp số học
python scripts/benchmark.py runs/improve_residual_s42            # tốc độ, kích thước, độ chính xác
python scripts/make_figures.py                                   # hình và bảng cho báo cáo
```

`scripts/run_all.sh` chạy hết mọi thí nghiệm trong báo cáo (Linux/macOS/Git Bash). Một run mất khoảng 12 đến 15 phút trên CPU 2 luồng; có GPU thì script tự dùng. Kiểm thử: `python -m pytest`.

Chạy API bằng Docker (cấu hình này chưa được chạy thử):

```bash
docker build -t fabric-defect . && docker run -p 8010:8000 fabric-defect
```

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `src/` | dữ liệu, model, loss, metric, tiền xử lý |
| `scripts/` | tải dữ liệu, train, eval, phân tích lỗi, export, benchmark |
| `configs/` | mỗi file là một thí nghiệm, chỉ ghi phần khác mặc định |
| `runs/` | config, log từng epoch và kết quả của từng run |
| `api/`, `web/` | FastAPI và web demo |
| `models/` | ONNX FP32, INT8 và `meta.json` (ngưỡng, kết quả so khớp) |
| `docs/`, `slides/` | báo cáo, sơ đồ, hình, slide |

## Dữ liệu và nguồn

- AITEX Fabric Image Database: Silvestre-Blanes và cộng sự, *A Public Fabric Database for Defect Detection Methods and Results*, Autex Research Journal, 2019. Dữ liệu không nằm trong repo; script tải từ bản sao công khai [jraad/fabric_defect_detection](https://github.com/jraad/fabric_defect_detection).
- Trọng số ImageNet của MobileNetV2: [timm](https://github.com/huggingface/pytorch-image-models).
