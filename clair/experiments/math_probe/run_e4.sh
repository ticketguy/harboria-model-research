#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results
for E in 0.01 0.03 0.05 0.1; do
  gcc -O3 -march=native -fopenmp -DOFF=$E -o results/e4_$E src/e4_nonnormal.c -lm
  echo "OFF=$E"
  ./results/e4_$E
done
