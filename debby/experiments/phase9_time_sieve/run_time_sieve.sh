#!/usr/bin/env bash
set -euo pipefail

DIR="debby/experiments/phase9_time_sieve"
OUT="$DIR/results"
PY="$DIR/train_and_eval_time_sieve.py"
BIN="$DIR/build/bench_time_sieve_ssd"

mkdir -p "$OUT"
rm -f "$OUT"/shard_*.json "$OUT"/TIME_SIEVE_DONE

echo "=== [Step A] Pre-warming unseen OOD BPE cache ==="
python3 "$PY" --prep_cache_only

COMMON_ARGS="--threads 1 --steps 500 --batch 16 --t_train 32 --lr 4e-3 --gen_len 64 --out_dir $OUT"

echo "=== [Step B1] Wave 1 (4 concurrent 1-thread workers) ==="
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 "$PY" --only_model ruby_hbc_ts      --only_seed 42 $COMMON_ARGS --out_shard "$OUT/shard_ruby_hbc_ts_s42.json" & P1=$!
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 "$PY" --only_model ruby_hbc_ts      --only_seed 43 $COMMON_ARGS --out_shard "$OUT/shard_ruby_hbc_ts_s43.json" & P2=$!
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 "$PY" --only_model ruby_hbc_ts      --only_seed 44 $COMMON_ARGS --out_shard "$OUT/shard_ruby_hbc_ts_s44.json" & P3=$!
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 "$PY" --only_model ruby_hbc_slab_ts --only_seed 42 $COMMON_ARGS --out_shard "$OUT/shard_ruby_hbc_slab_ts_s42.json" & P4=$!
wait "$P1" "$P2" "$P3" "$P4"

echo "=== [Step B2] Wave 2 (4 concurrent 1-thread workers) ==="
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 "$PY" --only_model ruby_hbc_slab_ts   --only_seed 43 $COMMON_ARGS --out_shard "$OUT/shard_ruby_hbc_slab_ts_s43.json" & P5=$!
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 "$PY" --only_model ruby_hbc_slab_ts   --only_seed 44 $COMMON_ARGS --out_shard "$OUT/shard_ruby_hbc_slab_ts_s44.json" & P6=$!
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 "$PY" --only_model ruby_hbc_slab_cd15 --only_seed 42 $COMMON_ARGS --out_shard "$OUT/shard_ruby_hbc_slab_cd15_s42.json" & P7=$!
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 "$PY" --only_model ruby_hbc_slab_cd15 --only_seed 43 $COMMON_ARGS --out_shard "$OUT/shard_ruby_hbc_slab_cd15_s43.json" & P8=$!
wait "$P5" "$P6" "$P7" "$P8"

echo "=== [Step C] Merging 8 shards into exact summaries ==="
python3 "$PY" --merge_dir "$OUT"
rm -f "$OUT"/shard_*.json

echo "=== [Step D] Running Part B C11 AVX-512 & O_DIRECT SSD Benchmark with Part A measured E[tok/pass] ==="
ACC_FLAGS=$(python3 -c "
import json
d = json.load(open('$OUT/ts_summary.json'))['summary_means']['ruby_hbc_slab_ts']
print(
    f\"--acc_ng {d['T0_ngram']['e_tok_per_pass']:.4f} \"
    f\"--acc_hot {d['T1A_hot_core']['e_tok_per_pass']:.4f} \"
    f\"--acc_par {d['T1B_mtp_parallel']['e_tok_per_pass']:.4f} \"
    f\"--acc_w1 {d['T1D_hybrid_w1']['e_tok_per_pass']:.4f} \"
    f\"--acc_w2 {d['T1E_hybrid_beam2']['e_tok_per_pass']:.4f} \"
    f\"--acc_w4 {d['T1F_hybrid_beam4']['e_tok_per_pass']:.4f}\"
)
")
echo "Passing: $ACC_FLAGS"
"$BIN" $ACC_FLAGS --out_dir "$OUT"

echo "=== [Step E] Verifying temp slab cleanup ==="
if [ -e /tmp/ruby_time_sieve_slab.bin ]; then
    echo "ERROR: /tmp/ruby_time_sieve_slab.bin still exists!" >&2
    exit 1
fi
date -u +"%Y-%m-%dT%H:%M:%SZ" > "$OUT/TIME_SIEVE_DONE"
echo "=== TIME_SIEVE_DONE ==="
