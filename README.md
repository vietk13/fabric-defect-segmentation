# Phân vùng lỗi vải (Fabric Defect Segmentation)

Mini project cuối module Computer Vision. Model tô ra đúng vùng lỗi trên ảnh dải vải 4096x256, phục vụ qua FastAPI và web demo.

![Web demo](docs/figures/web_demo.png)

Kết quả trên tập test (trung bình ± độ lệch chuẩn của 3 seed):

| | Dice theo ảnh | Tỉ lệ bắt được lỗi | Báo nhầm mỗi ảnh |
|---|---|---|---|
| Baseline | 0,315 ± 0,026 | 65,3% ± 2,4 | 0,26 ± 0,14 |
| Thêm kênh khử hoạ tiết | **0,437 ± 0,038** | **81,9% ± 2,4** | 0,27 ± 0,10 |

Bản INT8 chạy 282 ms cho một dải 4096x256 trên 1 luồng CPU, nhanh hơn PyTorch 3,7 lần và nhỏ hơn 3,5 lần.

Báo cáo đầy đủ 7 mục: [docs/BAO_CAO.md](docs/BAO_CAO.md). Slide: mở `slides/index.html` bằng trình duyệt.

## Cài đặt

Cần Python 3.10 trở lên và `git`.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Chạy ngay web demo (đã có sẵn model ONNX)

```bash
python scripts/prepare_data.py     # tải AITEX khoảng 170 MB, để web có ảnh mẫu
uvicorn api.main:app --port 8000
```

Mở http://localhost:8000. Tài liệu API tự sinh ở http://localhost:8000/docs. Mặc định dùng bản INT8; muốn dùng FP32 thì đặt biến môi trường `MODEL=fp32` trước khi chạy.

```bash
curl -F file=@anh_vai.png "http://localhost:8000/predict?threshold=0.7&mm_per_px=0.2"
```

Chạy bằng Docker (không cần PyTorch, không có ảnh mẫu):

```bash
docker build -t fabric-defect . && docker run -p 8000:8000 fabric-defect
```

## Huấn luyện lại từ đầu

```bash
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

## Sơ đồ

![Luồng xử lý](docs/figures/pipeline.svg)

![Kiến trúc](docs/figures/architecture.svg)

## Dữ liệu và nguồn

- AITEX Fabric Image Database: Silvestre-Blanes và cộng sự, *A Public Fabric Database for Defect Detection Methods and Results*, Autex Research Journal, 2019. Dữ liệu không nằm trong repo; script tải từ bản sao công khai [jraad/fabric_defect_detection](https://github.com/jraad/fabric_defect_detection).
- Trọng số ImageNet của MobileNetV2: [timm](https://github.com/huggingface/pytorch-image-models).
