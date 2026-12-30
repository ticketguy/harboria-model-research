#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
RES="results"
mkdir -p "${RES}"

NATIVE_FFN="${NATIVE_FFN:-swiglu}"
PASS_STEPS="${PASS_STEPS:-3000}"

ensure_hdr() { [[ -s "$1" ]] || echo "$2" > "$1"; }
has_row()    { [[ -f "$1" ]] && grep -qE "^$2," "$1"; }

ensure_hdr "${RES}/p8b_books.csv" "variant,ffn,seed,mode,params,state_kb,steps,tokens,secs,tok_s,p3_1x,p3_4x,val13_1x,val13_4x"
ensure_hdr "${RES}/p8b_memory_c4b.csv" "variant,ffn,seed,params,steps,secs,acc_n32,acc_n64,acc_c3b,acc_c4b,stale_c4b"
ensure_hdr "${RES}/p8b_s5_h4.csv" "variant,seed,params,secs,final_loss,acc_L12,acc_L32,acc_L64"

VARS=(rope_base khl_v3_base b1_consolidated_lean b4_consolidated_surp b1_unified_noffn b2_swiglu b3_surprise_routed)
if [[ "${NATIVE_FFN}" != "swiglu" ]]; then
  VARS+=(b2_native b2_native_50)
fi

echo "=== [1/3] Phase 8B 1M Books (SD + ST interleaved, p3_test + val13, 3 seeds) ==="
for seed in 1 2 3; do
  for md in samedata sametime; do
    for v in "${VARS[@]}"; do
      if has_row "${RES}/p8b_books.csv" "${v},[^,]+,${seed},${md}"; then
        echo "[SKIP] books ${v} ${md} s=${seed}"
      else
        echo "[RUN ] books ${v} ${md} s=${seed}"
        ./build/bench_p8b_books --variant "${v}" --native-ffn "${NATIVE_FFN}" --seed "${seed}" --mode "${md}" --no-header \
          | tee -a "${RES}/p8b_books.csv"
      fi
    done
  done
done

echo "=== [2/3] Phase 8B 126K Memory Stress (N=32/64, C3b, C4b unflagged, 3 seeds) ==="
for seed in 1 2 3; do
  for v in "${VARS[@]}"; do
    if has_row "${RES}/p8b_memory_c4b.csv" "${v},[^,]+,${seed}"; then
      echo "[SKIP] mem ${v} s=${seed}"
    else
      echo "[RUN ] mem ${v} s=${seed}"
      ./build/bench_p8b_memory_c4b --variant "${v}" --native-ffn "${NATIVE_FFN}" --seed "${seed}" --steps "${PASS_STEPS}" --no-header \
        | tee -a "${RES}/p8b_memory_c4b.csv"
    fi
  done
done

echo "=== [3/3] Phase 8B S5 Shell Game H=4 (3 seeds) ==="
for seed in 101 202 303; do
  for v in rope_base khl_v3_base b1_consolidated_lean b4_consolidated_surp b1_unified_noffn b2_swiglu b3_surprise_routed; do
    if has_row "${RES}/p8b_s5_h4.csv" "${v},${seed}"; then
      echo "[SKIP] s5 ${v} s=${seed}"
    else
      echo "[RUN ] s5 ${v} s=${seed}"
      ./build/bench_p8b_s5_h4 --variant "${v}" --seed "${seed}" --no-header \
        | tee -a "${RES}/p8b_s5_h4.csv"
    fi
  done
done
echo "PHASE8B_DONE"
