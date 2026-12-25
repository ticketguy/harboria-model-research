#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results
for D in 1024 4096 16384 65536; do
  K=$((D / 32))
  gcc -O3 -march=native -fopenmp -DNBITS=$D -DKW=$K -DNPHASE=$D -DDV=$D -o results/e3_$D src/e3_fabric_bench.c -lm
  echo "=== D=$D k=$K ==="
  ./results/e3_$D
done
