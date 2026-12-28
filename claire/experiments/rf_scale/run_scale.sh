#!/usr/bin/env bash
# 3-seed scaling runs for RF-LM v2: 1M params (200 steps, 204,800 tokens) and
# 10M params (50 steps, 25,600 tokens, CPU-limited).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results

# 1M: T=128, B=8 -> 1024 tokens/step; 200 steps = 204,800 tokens (Debby's 1M protocol)
for seed in 1 2 3; do
  echo "=== 1M seed $seed ==="
  ./results/rf2_1m 200 2e-3 "$seed" | tee "results/rf2_1m_s${seed}.log"
done

# 1M equal-token comparison at 50 steps (51,200 tokens)
for seed in 1 2 3; do
  echo "=== 1M-50 seed $seed ==="
  ./results/rf2_1m 50 2e-3 "$seed" | tee "results/rf2_1m_50_s${seed}.log"
done

# 10M: T=64, B=8 -> 512 tokens/step; 50 steps = 25,600 tokens (CPU-limited)
for seed in 1 2 3; do
  echo "=== 10M seed $seed ==="
  ./results/rf2_10m 50 1e-3 "$seed" | tee "results/rf2_10m_s${seed}.log"
done
echo ALL_DONE
