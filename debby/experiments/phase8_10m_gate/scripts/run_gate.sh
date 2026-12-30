#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p results/logs

LOCK="/tmp/debby_cpu_bench.lock"
VARS=(frozen_khl_v3 khl_v3_rsln_p4_swiglu khl_v3_rsln_p4_sgb100)
SEEDS=(7 8 9)
S5_SEEDS=(701 802 903)

rm -f results/GATE_DONE results/gate_books.csv results/gate_passcode.csv results/gate_s5.csv results/gate_verdict.md

if [[ ! -s results/gradcheck_p8g_fp64.log ]] || ! grep -q "TOTAL FAILED: 0" results/gradcheck_p8g_fp64.log; then
    echo "FATAL: gradcheck_p8g_fp64.log missing or FAILED! Refusing to run gate." >&2
    exit 1
fi

echo "variant,mode,seed,params,norm_params,steps,tokens,secs,tok_s,p3_1x,p3_4x,p3_delta_4_1,p3_4x_shuf,p3_shuf_gain,val13_1x,val13_4x,val13_delta_4_1,val13_4x_shuf,val13_shuf_gain,p3_bpb,val13_bpb" > results/gate_books.csv
echo "variant,seed,params,norm_params,secs,train_loss,acc_n32,cf_n32,acc_n64,cf_n64,acc_c3b,cf_c3b,c3b_drop" > results/gate_passcode.csv
echo "variant,seed,params,norm_params,secs,final_loss,acc_L12,acc_L32,acc_L64" > results/gate_s5.csv

run_parallel_pool() {
    local csv="$1"
    shift
    local -a cmds=("$@")
    local JOBS=4
    local pids=()
    for cmd in "${cmds[@]}"; do
        (
            line=$(OMP_NUM_THREADS=1 bash -c "$cmd")
            echo "$line"
            flock "${csv}.lock" bash -c 'printf "%s\n" "$1" >> "$2"' _ "$line" "$csv"
        ) &
        pids+=($!)
        if (( ${#pids[@]} >= JOBS )); then
            wait "${pids[0]}"
            pids=("${pids[@]:1}")
        fi
    done
    for pid in "${pids[@]}"; do
        wait "${pid}"
    done
    rm -f "${csv}.lock"
}

echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Suite 1A: Books Same-Data (9 jobs, 4-way 1T)"
cmds_1a=()
for s in "${SEEDS[@]}"; do
    for v in "${VARS[@]}"; do
        cmds_1a+=("./build/bench_gate_books --variant ${v} --mode samedata --seed ${s} --steps 400 --eval-windows 80 --no-header")
    done
done
flock "${LOCK}" bash -c "$(declare -f run_parallel_pool); run_parallel_pool results/gate_books.csv $(printf '%q ' "${cmds_1a[@]}")"

echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Suite 1B: Books 45s Same-Time (9 jobs, sequential 4T)"
flock "${LOCK}" bash -c '
    set -euo pipefail
    for s in 7 8 9; do
        for v in frozen_khl_v3 khl_v3_rsln_p4_swiglu khl_v3_rsln_p4_sgb100; do
            line=$(OMP_NUM_THREADS=4 ./build/bench_gate_books --variant "${v}" --mode sametime --seed "${s}" --budget-sec 45.0 --eval-windows 80 --no-header)
            echo "${line}"
            echo "${line}" >> results/gate_books.csv
        done
    done
'

echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Suite 2: Passcode & C3b (9 jobs, 4-way 1T)"
cmds_2=()
for s in "${SEEDS[@]}"; do
    for v in "${VARS[@]}"; do
        cmds_2+=("./build/bench_gate_passcode --variant ${v} --seed ${s} --steps 3000 --eval-eps 24 --no-header")
    done
done
flock "${LOCK}" bash -c "$(declare -f run_parallel_pool); run_parallel_pool results/gate_passcode.csv $(printf '%q ' "${cmds_2[@]}")"

echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Suite 3: S5 H=4 Shell Game (9 jobs, 4-way 1T)"
cmds_3=()
for s in "${S5_SEEDS[@]}"; do
    for v in "${VARS[@]}"; do
        cmds_3+=("./build/bench_gate_s5 --variant ${v} --seed ${s} --steps 1000 --no-header")
    done
done
flock "${LOCK}" bash -c "$(declare -f run_parallel_pool); run_parallel_pool results/gate_s5.csv $(printf '%q ' "${cmds_3[@]}")"

python3 scripts/evaluate_gate.py
touch results/GATE_DONE
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] GATE_DONE written."
