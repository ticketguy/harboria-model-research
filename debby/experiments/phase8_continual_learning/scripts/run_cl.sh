#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
RES="results"
mkdir -p "${RES}"

NATIVE_FFN="${NATIVE_FFN:-swiglu}"
JOBS="${JOBS:-4}"

if ! command -v flock >/dev/null 2>&1; then
  echo "ERROR: flock is required for safe parallel CSV appends." >&2
  exit 1
fi
if ! [[ "${JOBS}" =~ ^[0-9]+$ ]] || (( JOBS < 1 )); then
  echo "ERROR: JOBS must be a positive integer (got '${JOBS}')." >&2
  exit 1
fi

ensure_hdr() { [[ -s "$1" ]] || echo "$2" > "$1"; }
has_row()    { [[ -f "$1" ]] && grep -qE "^$2," "$1"; }

CL1_CSV="${RES}/cl1_books_sequential.csv"
CL2_CSV="${RES}/cl2_skills_sequential.csv"
CL1_LOCK="${CL1_CSV}.lock"
CL2_LOCK="${CL2_CSV}.lock"

ensure_hdr "${CL1_CSV}" "variant,ffn,proto,seed,params,secs,A_afterA,B_afterA,C_afterA,A_afterB,B_afterB,C_afterB,A_afterC,B_afterC,C_afterC,forget_A,forget_B,bwt_mean,A_rec15,rec_pct"
ensure_hdr "${CL2_CSV}" "variant,ffn,seed,params,secs,A_afterA,B_afterA,C_afterA_ic,A_afterB,B_afterB,C_afterB,A_afterC,B_afterC,C_afterC,A_rec15"

VARS=(rope_base khl_v3_base b2_swiglu)
if [[ "${NATIVE_FFN}" != "swiglu" ]]; then
  VARS+=(b2_native)
fi

run_cl1_job() {
  local v="$1" proto="$2" seed="$3"
  local tmp
  tmp="$(mktemp "${RES}/.tmp_cl1_${v}_${proto}_s${seed}.XXXXXX")"
  # Eagerly quote path so trap remains safe under set -u after function scope exits.
  trap "rm -f $(printf '%q' "${tmp}")" EXIT
  echo "[RUN ] CL1 ${v} ${proto} s=${seed}"
  if OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       ./build/bench_cl1_books --variant "${v}" --native-ffn "${NATIVE_FFN}" --proto "${proto}" --seed "${seed}" --no-header > "${tmp}"; then
    if [[ ! -s "${tmp}" ]]; then
      echo "[FAIL] CL1 ${v} ${proto} s=${seed}: empty output" >&2
      return 1
    fi
    flock -x "${CL1_LOCK}" bash -c 'cat "$1" >> "$2" && cat "$1"' _ "${tmp}" "${CL1_CSV}"
  else
    local rc=$?
    echo "[FAIL] CL1 ${v} ${proto} s=${seed}: exit ${rc}" >&2
    return "${rc}"
  fi
}

run_cl2_job() {
  local v="$1" seed="$2"
  local tmp
  tmp="$(mktemp "${RES}/.tmp_cl2_${v}_s${seed}.XXXXXX")"
  # Eagerly quote path so trap remains safe under set -u after function scope exits.
  trap "rm -f $(printf '%q' "${tmp}")" EXIT
  echo "[RUN ] CL2 ${v} s=${seed}"
  if OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       ./build/bench_cl2_skills --variant "${v}" --native-ffn "${NATIVE_FFN}" --seed "${seed}" --no-header > "${tmp}"; then
    if [[ ! -s "${tmp}" ]]; then
      echo "[FAIL] CL2 ${v} s=${seed}: empty output" >&2
      return 1
    fi
    flock -x "${CL2_LOCK}" bash -c 'cat "$1" >> "$2" && cat "$1"' _ "${tmp}" "${CL2_CSV}"
  else
    local rc=$?
    echo "[FAIL] CL2 ${v} s=${seed}: exit ${rc}" >&2
    return "${rc}"
  fi
}

RUNNING=0
FAIL=0
wait_one() {
  if ! wait -n; then
    FAIL=1
  fi
  RUNNING=$((RUNNING - 1))
}

spawn_job() {
  while (( RUNNING >= JOBS )); do
    wait_one
  done
  "$@" &
  RUNNING=$((RUNNING + 1))
}

echo "=== Phase 8 CL Parallel Pool (JOBS=${JOBS}, OMP_NUM_THREADS=1/worker, NATIVE_FFN=${NATIVE_FFN}) ==="
echo "=== [1/2] CL-1: 1M Sequential 3-Domain Books (naive vs replay10, 3 seeds) ==="
for seed in 1 2 3; do
  for proto in naive replay10; do
    for v in "${VARS[@]}"; do
      if has_row "${CL1_CSV}" "${v},[^,]+,${proto},${seed}"; then
        echo "[SKIP] CL1 ${v} ${proto} s=${seed}"
      else
        spawn_job run_cl1_job "${v}" "${proto}" "${seed}"
      fi
    done
  done
done

echo "=== [2/2] CL-2: 126K Sequential Multi-Capability Transfer (3 seeds) ==="
for seed in 1 2 3; do
  for v in "${VARS[@]}"; do
    if has_row "${CL2_CSV}" "${v},[^,]+,${seed}"; then
      echo "[SKIP] CL2 ${v} s=${seed}"
    else
      spawn_job run_cl2_job "${v}" "${seed}"
    fi
  done
done

while (( RUNNING > 0 )); do
  wait_one
done

rm -f "${CL1_LOCK}" "${CL2_LOCK}"

if (( FAIL != 0 )); then
  echo "[ERROR] One or more Phase 8 CL workers failed; CL_DONE not emitted." >&2
  exit 1
fi

echo "CL_DONE"
