#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

RES="results"
CSV="${RES}/p8n_norms_summary.csv"
LOCK="${RES}/.p8n_norms_summary.lock"
LOG_DIR="${RES}/logs"
STEPS="${STEPS:-300}"
JOBS="${JOBS:-4}"

mkdir -p "${RES}" "${LOG_DIR}"
HEADER="mode,seed,params,norm_params,steps,tokens,secs,tok_s,p3_1x,p3_4x,p3_4x_shuf,val13_1x,val13_4x,bpb"
if [[ ! -s "${CSV}" ]]; then
  echo "${HEADER}" > "${CSV}"
fi

MODES=(
  N0_rmsnorm
  N1_l1_scalar
  N2_rational_soft
  N3_sphere_khl
  N3b_sphere_tied
  N4_ema_online_norm
)
SEEDS=(1 2 3)

has_row() {
  local m="$1" s="$2"
  [[ -f "${CSV}" ]] && grep -qE "^${m},${s}," "${CSV}"
}

run_one() {
  local m="$1" s="$2"
  if has_row "${m}" "${s}"; then
    echo "[SKIP] ${m} seed=${s}"
    return 0
  fi
  echo "[RUN ] ${m} seed=${s} steps=${STEPS}"
  local out
  out="$(OMP_NUM_THREADS=1 ./build/bench_p8n_norms --mode "${m}" --seed "${s}" --steps "${STEPS}" --no-header \
    2>"${LOG_DIR}/${m}_s${s}.err")"
  {
    flock -x 200
    if ! grep -qE "^${m},${s}," "${CSV}"; then
      printf '%s\n' "${out}" >> "${CSV}"
    fi
  } 200>"${LOCK}"
  echo "[DONE] ${out}"
}

export -f has_row run_one
export CSV LOCK LOG_DIR STEPS

echo "=== Phase 8 Norm Ablation (${#MODES[@]} modes x ${#SEEDS[@]} seeds, steps=${STEPS}, jobs=${JOBS}, OMP_NUM_THREADS=1) ==="
pids=()
active=0
for s in "${SEEDS[@]}"; do
  for m in "${MODES[@]}"; do
    if has_row "${m}" "${s}"; then
      echo "[SKIP] ${m} seed=${s}"
      continue
    fi
    run_one "${m}" "${s}" &
    pids+=("$!")
    active=$((active + 1))
    if (( active >= JOBS )); then
      wait "${pids[0]}"
      pids=("${pids[@]:1}")
      active=$((active - 1))
    fi
  done
done

fail=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then
    fail=1
  fi
done
if (( fail != 0 )); then
  echo "ERROR: One or more norm ablation jobs failed." >&2
  exit 1
fi
echo "P8N_NORM_ABLATION_DONE"
