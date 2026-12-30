#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p results/raw results/logs

if [[ ! -x build/bench_ffn_diagnostics ]]; then
    make all
fi

LOCK="/tmp/debby_cpu_bench.lock"
SEEDS=(4 5 6)
VARIANTS=(swiglu_100 swiglu_50 noffn_0 sgb_100 sgb_50 scad_50)
JOBS=4

rm -f results/DIAG_DONE

echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Starting Phase 8 FFN Responsibility Diagnostics (18 jobs, JOBS=${JOBS}, OMP_NUM_THREADS=1)"

run_one() {
    local var="$1"
    local seed="$2"
    local log="results/logs/${var}_s${seed}.log"
    OMP_NUM_THREADS=1 ./build/bench_ffn_diagnostics \
        --variant "${var}" \
        --seed "${seed}" \
        --steps 400 \
        --eval-windows 80 \
        --out-dir results/raw > "${log}" 2>&1
    cat "${log}"
}

export -f run_one

flock "${LOCK}" bash -c '
    set -euo pipefail
    JOBS="'"${JOBS}"'"
    pids=()
    for seed in '"${SEEDS[*]}"'; do
        for var in '"${VARIANTS[*]}"'; do
            run_one "${var}" "${seed}" &
            pids+=($!)
            if (( ${#pids[@]} >= JOBS )); then
                wait "${pids[0]}"
                pids=("${pids[@]:1}")
            fi
        done
    done
    for pid in "${pids[@]}"; do
        wait "${pid}"
    done
'

python3 scripts/analyze_ffn_diagnostics.py
touch results/DIAG_DONE
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] DIAG_DONE written."
