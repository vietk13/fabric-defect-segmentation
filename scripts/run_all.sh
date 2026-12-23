#!/usr/bin/env bash
# Chạy toàn bộ thí nghiệm. Run nào đã có results.json thì bỏ qua, nên có thể chạy tiếp khi bị ngắt.
set -euo pipefail
cd "$(dirname "$0")/.."
export MALLOC_TRIM_THRESHOLD_=2000000000 MALLOC_MMAP_THRESHOLD_=2000000000 MALLOC_TOP_PAD_=500000000
run() {
  local out="runs/$1_s$2"
  [ -f "$out/results.json" ] && return 0
  python3 scripts/train.py "configs/$1.json" --seed "$2"
  python3 scripts/evaluate.py "$out"
}
run baseline 42
run ablation_scratch 42
run ablation_bce 42
run improve_loss 42
run improve_residual 42
run improved 42
# Lặp lại hai cấu hình chính với seed khác để biết độ dao động
run baseline 43
run improve_residual 43
run baseline 44
run improve_residual 44
