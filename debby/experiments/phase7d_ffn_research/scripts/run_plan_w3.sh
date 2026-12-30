#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
RES="results"
mkdir -p "${RES}"

MODE="${1:-stage0}"
STEPS_PASS="${STEPS_PASS:-3000}"

ALL_FFNS=(
  swiglu sloane_givens_crf
  f1_sparse_hopfield f2_state_gated_bilinear f3_lista_cleanup f4_product_key_hybrid f5_polar_householder
  f6_wavelet_shrink f7_pade_spectral f8_potts_attractor f9_ginzburg_landau f10_tropical_poly f11_clifford_cl3
)

ensure_hdr() { [[ -s "$1" ]] || echo "$2" > "$1"; }
has_row()    { [[ -f "$1" ]] && grep -qE "^$2," "$1"; }

BOOKS_HDR="ffn,group,seed,mode,params,param_delta_pct,steps,tokens,secs,tok_s,ppl_1x,ppl_4x,delta_4_1,ffn_ms_per_step,ffn_pct_time"
S0B_HDR="arch,width_pct,d_ff,seed,mode,params,steps,tokens,secs,tok_s,ppl_1x,ppl_4x,delta_4_1,ffn_ms_per_step,ffn_pct_time"
PASS_HDR="arch,ffn,group,width_pct,seed,params,param_delta_pct,steps,secs,train_loss,acc_n32,cf_n32,acc_n64,cf_n64,acc_c3b,cf_c3b,c3b_drop,ffn_ms_per_step"

if [[ "${MODE}" == "stage0" ]]; then
  ensure_hdr "${RES}/stage0_books_ablation.csv" "${S0B_HDR}"
  ensure_hdr "${RES}/stage0_passcode_ablation.csv" "${PASS_HDR}"

  echo "=== [Stage 0A-1] 1M Books Same-Data (3 seeds x KHL/RoPE x 100/50/25/0%) ==="
  for seed in 1 2 3; do
    for arch in khl rope; do
      acsv="khl_v3"; [[ "${arch}" == "rope" ]] && acsv="rope"
      for wp in 100 50 25 0; do
        if has_row "${RES}/stage0_books_ablation.csv" "${acsv},${wp},[0-9]+,${seed},samedata"; then
          echo "[SKIP] S0A-SD ${acsv} w=${wp} s=${seed}"
        else
          echo "[RUN ] S0A-SD ${acsv} w=${wp} s=${seed}"
          ./build/bench_stage0_ffn_ablation --arch "${arch}" --width "${wp}" --seed "${seed}" --mode samedata --no-header \
            | tee -a "${RES}/stage0_books_ablation.csv"
        fi
      done
    done
  done

  echo "=== [Stage 0A-2] 1M Books Same-Time 45s (seed 1 x KHL/RoPE x 100/50/25/0%) ==="
  for arch in khl rope; do
    acsv="khl_v3"; [[ "${arch}" == "rope" ]] && acsv="rope"
    for wp in 100 50 25 0; do
      if has_row "${RES}/stage0_books_ablation.csv" "${acsv},${wp},[0-9]+,1,sametime"; then
        echo "[SKIP] S0A-ST ${acsv} w=${wp} s=1"
      else
        echo "[RUN ] S0A-ST ${acsv} w=${wp} s=1"
        ./build/bench_stage0_ffn_ablation --arch "${arch}" --width "${wp}" --seed 1 --mode sametime --no-header \
          | tee -a "${RES}/stage0_books_ablation.csv"
      fi
    done
  done

  echo "=== [Stage 0B] 126K Passcode N=32/64 + C3b (3 seeds, ${STEPS_PASS} steps) ==="
  for seed in 1 2 3; do
    for arch in khl rope; do
      acsv="khl_v3"; [[ "${arch}" == "rope" ]] && acsv="rope"
      for wp in 100 50 25 0; do
        if has_row "${RES}/stage0_passcode_ablation.csv" "${acsv},swiglu,Anchor-A,${wp},${seed}"; then
          echo "[SKIP] S0B ${acsv} w=${wp} s=${seed}"
        else
          echo "[RUN ] S0B ${acsv} w=${wp} s=${seed}"
          ./build/bench_stage1_passcode_c3b --arch "${arch}" --ffn swiglu --width "${wp}" --seed "${seed}" \
            --steps "${STEPS_PASS}" --no-header --out "${RES}/stage0_passcode_ablation.csv"
        fi
      done
    done
  done
  echo "STAGE0_DONE"

elif [[ "${MODE}" == "screen" ]]; then
  ensure_hdr "${RES}/stage1_books_shootout.csv" "${BOOKS_HDR}"
  ensure_hdr "${RES}/stage1_passcode_c3b.csv" "${PASS_HDR}"

  echo "=== [Stage 1A-1] 13-Way FFN Screen: 1M Books SD+ST (seed 1) ==="
  for ffn in "${ALL_FFNS[@]}"; do
    for md in samedata sametime; do
      if has_row "${RES}/stage1_books_shootout.csv" "${ffn},[^,]+,1,${md}"; then
        echo "[SKIP] S1A-Books ${ffn} ${md} s=1"
      else
        echo "[RUN ] S1A-Books ${ffn} ${md} s=1"
        ./build/bench_stage1_ffn_shootout --ffn "${ffn}" --seed 1 --mode "${md}" --no-header \
          | tee -a "${RES}/stage1_books_shootout.csv"
      fi
    done
  done

  echo "=== [Stage 1A-2] 13-Way FFN Screen: 126K Passcode N=32/64 + C3b (seed 1, ${STEPS_PASS} steps) ==="
  for ffn in "${ALL_FFNS[@]}"; do
    if has_row "${RES}/stage1_passcode_c3b.csv" "khl_v3,${ffn},[^,]+,100,1"; then
      echo "[SKIP] S1A-Pass ${ffn} s=1"
    else
      echo "[RUN ] S1A-Pass ${ffn} s=1"
      ./build/bench_stage1_passcode_c3b --arch khl --ffn "${ffn}" --seed 1 --steps "${STEPS_PASS}" \
        --no-header --out "${RES}/stage1_passcode_c3b.csv"
    fi
  done
  echo "SCREEN_DONE"

elif [[ "${MODE}" == "confirm" ]]; then
  shift || true
  if [[ "$#" -lt 2 ]]; then
    echo "Usage: $0 confirm <ffn1> <ffn2> [ffn3 ffn4]" >&2
    exit 1
  fi
  FINALISTS=("$@")
  ensure_hdr "${RES}/stage1_confirm_books.csv" "${BOOKS_HDR}"
  ensure_hdr "${RES}/stage1_confirm_unused_books.csv" "${BOOKS_HDR}"
  ensure_hdr "${RES}/stage1_confirm_passcode_c3b.csv" "${PASS_HDR}"

  echo "=== [Stage 1B] Anti-Luck Confirmation on Fresh Seeds 4,5,6: ${FINALISTS[*]} ==="
  for seed in 4 5 6; do
    for md in samedata sametime; do
      for ffn in "${FINALISTS[@]}"; do
        if has_row "${RES}/stage1_confirm_books.csv" "${ffn},[^,]+,${seed},${md}"; then
          echo "[SKIP] S1B-Books ${ffn} ${md} s=${seed}"
        else
          echo "[RUN ] S1B-Books ${ffn} ${md} s=${seed} (+val13)"
          ./build/bench_stage1_ffn_shootout --ffn "${ffn}" --seed "${seed}" --mode "${md}" \
            --val-tokens ../phase8_10m/data/val_tokens.bin --no-header \
            | tee -a "${RES}/stage1_confirm_books.csv"
        fi
      done
    done
    for ffn in "${FINALISTS[@]}"; do
      if has_row "${RES}/stage1_confirm_passcode_c3b.csv" "khl_v3,${ffn},[^,]+,100,${seed}"; then
        echo "[SKIP] S1B-Pass ${ffn} s=${seed}"
      else
        echo "[RUN ] S1B-Pass ${ffn} s=${seed}"
        ./build/bench_stage1_passcode_c3b --arch khl --ffn "${ffn}" --seed "${seed}" --steps "${STEPS_PASS}" \
          --no-header --out "${RES}/stage1_confirm_passcode_c3b.csv"
      fi
    done
  done
  echo "CONFIRM_DONE"

elif [[ "${MODE}" == "confirm_budget" ]]; then
  ensure_hdr "${RES}/stage1_confirm_books.csv" "${BOOKS_HDR}"
  ensure_hdr "${RES}/stage1_confirm_passcode_c3b.csv" "${PASS_HDR}"

  BOOKS_SPECS=(
    "swiglu:100" "swiglu:50" "sloane_givens_crf:100"
    "f2_state_gated_bilinear:100" "f2_state_gated_bilinear:50" "f2_state_gated_bilinear:25"
    "f1_sparse_hopfield:100" "f1_sparse_hopfield:50"
  )
  PASS_SPECS=(
    "swiglu:100" "swiglu:50" "sloane_givens_crf:100"
    "f2_state_gated_bilinear:100" "f2_state_gated_bilinear:50"
    "f1_sparse_hopfield:100" "f1_sparse_hopfield:50"
  )

  echo "=== [Stage 1B] Anti-Luck + Sub-Budget Confirmation on Fresh Seeds 4,5,6 ==="
  for seed in 4 5 6; do
    for md in samedata sametime; do
      for spec in "${BOOKS_SPECS[@]}"; do
        ffn="${spec%%:*}"; pct="${spec##*:}"
        lbl="${ffn}"; [[ "${pct}" != "100" ]] && lbl="${ffn}@${pct}"
        if has_row "${RES}/stage1_confirm_books.csv" "${lbl},[^,]+,${seed},${md}"; then
          echo "[SKIP] S1B-Books ${lbl} ${md} s=${seed}"
        else
          echo "[RUN ] S1B-Books ${lbl} ${md} s=${seed} (+val13)"
          ./build/bench_stage1_ffn_shootout --ffn "${ffn}" --scale-pct "${pct}" --seed "${seed}" --mode "${md}" \
            --val-tokens ../phase8_10m/data/val_tokens.bin --no-header \
            | tee -a "${RES}/stage1_confirm_books.csv"
        fi
      done
    done
    for spec in "${PASS_SPECS[@]}"; do
      ffn="${spec%%:*}"; pct="${spec##*:}"
      if has_row "${RES}/stage1_confirm_passcode_c3b.csv" "khl_v3,${ffn},[^,]+,${pct},${seed}"; then
        echo "[SKIP] S1B-Pass ${ffn}@${pct} s=${seed}"
      else
        echo "[RUN ] S1B-Pass ${ffn}@${pct} s=${seed}"
        ./build/bench_stage1_passcode_c3b --arch khl --ffn "${ffn}" --scale-pct "${pct}" --seed "${seed}" \
          --steps "${STEPS_PASS}" --no-header --out "${RES}/stage1_confirm_passcode_c3b.csv"
      fi
    done
  done
  echo "CONFIRM_BUDGET_DONE"
else
  echo "Unknown mode: ${MODE}" >&2
  exit 1
fi
