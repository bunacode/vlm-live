#!/usr/bin/env bash
# Reproduce every benchmark run, then plot.
#   SmolVLM 256M and 500M at FP16 and INT8 (the original 4 runs),
#   the same two at FP16 with image tiling off,
#   and three other small VLMs at FP16 with their default image handling.
# Each run is its own process, so GPU memory and CUDA state start clean.
# Usage: bash scripts/run_bench.sh [extra bench.py args, e.g. --limit 20]
set -euo pipefail
cd "$(dirname "$0")/.."

for model in smolvlm-256m smolvlm-500m; do
  for precision in fp16 int8; do
    echo "=== ${model} ${precision} ==="
    python bench.py --model "$model" --precision "$precision" "$@"
  done
done

for model in smolvlm-256m smolvlm-500m; do
  echo "=== ${model} fp16, no image splitting ==="
  python bench.py --model "$model" --precision fp16 --no-image-splitting "$@"
done

for model in lfm2.5-450m qwen3.5-0.8b qwen3.5-2b; do
  echo "=== ${model} fp16 ==="
  python bench.py --model "$model" --precision fp16 "$@"
done

python scripts/plot.py
