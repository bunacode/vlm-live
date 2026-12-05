#!/usr/bin/env bash
# Reproduce the 4 benchmark runs (2 model sizes x 2 precisions), two extra
# runs without image tiling, then plot.
# Each run is its own process, so GPU memory and CUDA state start clean.
# Usage: bash scripts/run_bench.sh [extra bench.py args, e.g. --limit 20]
set -euo pipefail
cd "$(dirname "$0")/.."

for model in 256m 500m; do
  for precision in fp16 int8; do
    echo "=== ${model} ${precision} ==="
    python bench.py --model "$model" --precision "$precision" "$@"
  done
done

# Extra runs (not part of the required 4): SmolVLM's image tiling switched off.
for model in 256m 500m; do
  echo "=== ${model} fp16, no image splitting ==="
  python bench.py --model "$model" --precision fp16 --no-image-splitting "$@"
done

python scripts/plot.py
