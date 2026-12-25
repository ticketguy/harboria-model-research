#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results
for f in r1_slot_fabric r2_rls_approx r3_perm_binding r4_diffusion r5_bounded; do
  gcc -O3 -march=native -o results/$f src/$f.c -lm
  echo "=== $f ==="
  ./results/$f | tee results/$f.json
done
