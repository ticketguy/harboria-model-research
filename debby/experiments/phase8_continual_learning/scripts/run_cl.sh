#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
RES="results"
mkdir -p "${RES}"

NATIVE_FFN="${NATIVE_FFN:-swiglu}"

ensure_hdr() { [[ -s "$1" ]] || echo "$2" > "$1"; }
has_row()    { [[ -f "$1" ]] && grep -qE "^$2," "$1"; }

ensure_hdr "${RES}/cl1_books_sequential.csv" "variant,ffn,proto,seed,params,secs,A_afterA,B_afterA,C_afterA,A_afterB,B_afterB,C_afterB,A_afterC,B_afterC,C_afterC,forget_A,forget_B,bwt_mean,A_rec15,rec_pct"
ensure_hdr "${RES}/cl2_skills_sequential.csv" "variant,ffn,seed,params,secs,A_afterA,B_afterA,C_afterA_ic,A_afterB,B_afterB,C_afterB,A_afterC,B_afterC,C_afterC,A_rec15"

VARS=(rope_base khl_v3_base b2_swiglu)
if [[ "${NATIVE_FFN}" != "swiglu" ]]; then
  VARS+=(b2_native)
fi

echo "=== [1/2] CL-1: 1M Sequential 3-Domain Books (naive vs replay10, 3 seeds) ==="
for seed in 1 2 3; do
  for proto in naive replay10; do
    for v in "${VARS[@]}"; do
      if has_row "${RES}/cl1_books_sequential.csv" "${v},[^,]+,${proto},${seed}"; then
        echo "[SKIP] CL1 ${v} ${proto} s=${seed}"
      else
        echo "[RUN ] CL1 ${v} ${proto} s=${seed}"
        ./build/bench_cl1_books --variant "${v}" --native-ffn "${NATIVE_FFN}" --proto "${proto}" --seed "${seed}" --no-header \
          | tee -a "${RES}/cl1_books_sequential.csv"
      fi
    done
  done
done

echo "=== [2/2] CL-2: 126K Sequential Multi-Capability Transfer (3 seeds) ==="
for seed in 1 2 3; do
  for v in "${VARS[@]}"; do
    if has_row "${RES}/cl2_skills_sequential.csv" "${v},[^,]+,${seed}"; then
      echo "[SKIP] CL2 ${v} s=${seed}"
    else
      echo "[RUN ] CL2 ${v} s=${seed}"
      ./build/bench_cl2_skills --variant "${v}" --native-ffn "${NATIVE_FFN}" --seed "${seed}" --no-header \
        | tee -a "${RES}/cl2_skills_sequential.csv"
    fi
  done
done
echo "CL_DONE"
