#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p results

VARIANTS=(combo_a_swiglu d2_v2_par50 d2_v2_par75 d12_merged_sieve)
SEEDS=(7 8 9)
S5_SEEDS=(701 802 903)

BOOKS_CSV="results/v2_books.csv"
DIAG_CSV="results/v2_diag.csv"
SIEVE_CSV="results/v2_sieve.csv"
PASS_CSV="results/v2_passcode.csv"
S5_CSV="results/v2_s5.csv"

echo "variant,mode,seed,params,ffn_stored_p,ffn_active_p,steps,tokens,secs,tok_s,p3_1x,p3_4x,p3_delta_4_1,p3_4x_shuf,p3_shuf_gain,val13_1x,val13_4x,val13_delta_4_1,val13_4x_shuf,val13_shuf_gain,p3_bpb,val13_bpb" > "$BOOKS_CSV"
echo "variant,seed,split,nll_B0_top10,nll_B1_10_99,nll_B2_100_499,nll_B3_rare500,nll_BG_low,nll_BG_mid,nll_BG_high,nll_in_ctx,nll_novel,nll_bg_rep,nll_bg_nov,L0_gain,L1_gain,L2_gain,L0_cos,L1_cos,L2_cos" > "$DIAG_CSV"
echo "variant,seed,bits,top_k,exact_ppl,sieve_ppl,delta_ppl,top1_match_pct,target_recall_pct,mean_kl,exact_us_tok,sieve_us_tok,speedup_x,bw_fp32_ratio,bw_q4_ratio" > "$SIEVE_CSV"
echo "variant,seed,params,norm_params,secs,train_loss,acc_n32,cf_n32,acc_n64,cf_n64,acc_c3b,cf_c3b,c3b_drop" > "$PASS_CSV"
echo "variant,seed,params,norm_params,secs,final_loss,acc_L12,acc_L32,acc_L64" > "$S5_CSV"

rm -f results/V2_DONE results/tmp_*

echo "[$(date -u +%FT%TZ)] === Phase 8 Chunked V2 Shootout START (4 variants x 3 seeds = 48 runs) ==="

# ---------------- Suite 1A: Books Same-Data (400 steps) + Diagnostics + Timed 2-Bit Sieve (4-way 1T) ----------------
echo "[$(date -u +%FT%TZ)] Suite 1A: Books Same-Data + Root-Cause Diagnostics + Timed 2-Bit Sieve (12 runs, 4-way 1T)..."
pids=()
jobs=()
idx=0
for v in "${VARIANTS[@]}"; do
  for s in "${SEEDS[@]}"; do
    out="results/tmp_b_sd_${v}_s${s}.csv"
    dout="results/tmp_diag_${v}_s${s}.csv"
    sout="results/tmp_sieve_${v}_s${s}.csv"
    jobs+=("$v:$s:$out:$dout:$sout")
    OMP_NUM_THREADS=1 ./build/bench_v2_books --variant "$v" --mode samedata --seed "$s" \
      --steps 400 --eval-windows 80 --diag-out "$dout" --sieve-out "$sout" --no-header > "$out" &
    pids+=($!)
    idx=$((idx + 1))
    if (( ${#pids[@]} >= 4 )); then
      wait "${pids[0]}"
      pids=("${pids[@]:1}")
    fi
  done
done
for p in "${pids[@]}"; do wait "$p"; done
for j in "${jobs[@]}"; do
  IFS=':' read -r v s out dout sout <<< "$j"
  cat "$out" >> "$BOOKS_CSV"
  [ -f "$dout" ] && cat "$dout" >> "$DIAG_CSV"
  [ -f "$sout" ] && cat "$sout" >> "$SIEVE_CSV"
  rm -f "$out" "$dout" "$sout"
done
echo "[$(date -u +%FT%TZ)] Suite 1A DONE (12/12)."

# ---------------- Suite 1B: Books Same-Time (45s on 4T, sequential for clean wall-clock timing) ----------------
echo "[$(date -u +%FT%TZ)] Suite 1B: Books Same-Time 45s (12 runs, sequential 4T)..."
n_st=0
for v in "${VARIANTS[@]}"; do
  for s in "${SEEDS[@]}"; do
    n_st=$((n_st + 1))
    row=$(OMP_NUM_THREADS=4 ./build/bench_v2_books --variant "$v" --mode sametime --seed "$s" \
      --budget-sec 45.0 --eval-windows 80 --no-header)
    echo "$row" >> "$BOOKS_CSV"
    echo "[$(date -u +%FT%TZ)]   ST $n_st/12: $v s$s -> $(echo "$row" | awk -F, '{printf "tok/s=%s p3=%.2f val13=%.2f", $10, $11, $16}')"
  done
done
echo "[$(date -u +%FT%TZ)] Suite 1B DONE (12/12)."

# ---------------- Suite 2: 126K Passcode / C3b (4-way 1T) ----------------
echo "[$(date -u +%FT%TZ)] Suite 2: 126K Passcode / C3b (12 runs, 4-way 1T)..."
pids=()
pouts=()
for v in "${VARIANTS[@]}"; do
  for s in "${SEEDS[@]}"; do
    out="results/tmp_pc_${v}_s${s}.csv"
    pouts+=("$out")
    OMP_NUM_THREADS=1 ./build/bench_v2_passcode --variant "$v" --seed "$s" \
      --steps 3000 --eval-eps 24 --no-header > "$out" &
    pids+=($!)
    if (( ${#pids[@]} >= 4 )); then
      wait "${pids[0]}"
      pids=("${pids[@]:1}")
    fi
  done
done
for p in "${pids[@]}"; do wait "$p"; done
for out in "${pouts[@]}"; do cat "$out" >> "$PASS_CSV"; rm -f "$out"; done
echo "[$(date -u +%FT%TZ)] Suite 2 DONE (12/12)."

# ---------------- Suite 3: S5 H=4 Algebraic Reasoning (4-way 1T) ----------------
echo "[$(date -u +%FT%TZ)] Suite 3: S5 H=4 Algebraic Reasoning (12 runs, 4-way 1T)..."
pids=()
souts=()
for v in "${VARIANTS[@]}"; do
  for s in "${S5_SEEDS[@]}"; do
    out="results/tmp_s5_${v}_s${s}.csv"
    souts+=("$out")
    OMP_NUM_THREADS=1 ./build/bench_v2_s5 --variant "$v" --seed "$s" \
      --steps 1000 --no-header > "$out" &
    pids+=($!)
    if (( ${#pids[@]} >= 4 )); then
      wait "${pids[0]}"
      pids=("${pids[@]:1}")
    fi
  done
done
for p in "${pids[@]}"; do wait "$p"; done
for out in "${souts[@]}"; do cat "$out" >> "$S5_CSV"; rm -f "$out"; done
echo "[$(date -u +%FT%TZ)] Suite 3 DONE (12/12)."

python3 scripts/summarize_v2.py > results/v2_summary.md
date -u +%FT%TZ > results/V2_DONE
echo "[$(date -u +%FT%TZ)] === ALL 48 RUNS COMPLETE! V2_DONE WRITTEN ==="
