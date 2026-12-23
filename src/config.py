"""Đường dẫn và hằng số dùng chung."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "aitex"
SPLIT_FILE = ROOT / "splits" / "split_seed42.csv"
TILE = 256  # chiều cao ảnh AITEX = 256 nên crop vuông 256x256

# Mã lỗi theo bảng của bộ dữ liệu AITEX (Silvestre-Blanes và cộng sự, 2019)
DEFECT_NAMES = {
    "002": "Broken end (đứt sợi dọc)",
    "006": "Broken yarn (đứt sợi)",
    "010": "Broken pick (đứt sợi ngang)",
    "016": "Weft curling (xoăn sợi ngang)",
    "019": "Fuzzyball (xơ vón)",
    "022": "Cut selvage (rách biên)",
    "023": "Crease (nếp gấp)",
    "025": "Warp ball (vón sợi dọc)",
    "027": "Knots (nút sợi)",
    "029": "Contamination (dính tạp)",
    "030": "Nep (kết xơ)",
    "036": "Weft crack (nứt sợi ngang)",
}
