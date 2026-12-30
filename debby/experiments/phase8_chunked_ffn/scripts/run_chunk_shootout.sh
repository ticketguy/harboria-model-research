#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p results/logs

LOCK="/tmp/debby_cpu_bench.lock"
VARS=(combo_a_swiglu combo_a_swiglu50 d1_chunk_coord d1_chunk_coord_sieve d2_compact_coord)
SEEDS=(7 8 9)
S5_SEEDS=(701 802 903)

rm -f results/CHUNK_DONE results/chunk_books.csv results/chunk_passcode.csv results/chunk_s5.csv results/chunk_sieve.csv results/chunk_summary.md results/sieve_tmp_*.csv

if [[ ! -s results/gradcheck_p8c_fp64.log ]] || ! grep -q "TOTAL FAILED: 0" results/gradcheck_p8c_fp64.log; then
    echo "FATAL: gradcheck_p8c_fp64.log missing or FAILED! Refusing to run shootout." >&2
    exit 1
fi

echo "variant,mode,seed,params,ffn_stored_p,ffn_active_p,steps,tokens,secs,tok_s,p3_1x,p3_4x,p3_delta_4_1,p3_4x_shuf,p3_shuf_gain,val13_1x,val13_4x,val13_delta_4_1,val13_4x_shuf,val13_shuf_gain,p3_bpb,val13_bpb" > results/chunk_books.csv
echo "variant,seed,params,norm_params,secs,train_loss,acc_n32,cf_n32,acc_n64,cf_n64,acc_c3b,cf_c3b,c3b_drop" > results/chunk_passcode.csv
echo "variant,seed,params,norm_params,secs,final_loss,acc_L12,acc_L32,acc_L64" > results/chunk_s5.csv
echo "variant,seed,bits,top_k,exact_ppl,sieve_ppl,delta_ppl,top1_match_pct,target_recall_pct,mean_kl,bw_ratio_fp32,bw_ratio_q4" > results/chunk_sieve.csv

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

echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Suite 1A: 1M Books Same-Data + LM-Head Sieve Audit (15 jobs, 4-way 1T)"
cmds_1a=()
for s in "${SEEDS[@]}"; do
    for v in "${VARS[@]}"; do
        cmds_1a+=("./build/bench_chunk_books --variant ${v} --mode samedata --seed ${s} --steps 400 --eval-windows 80 --sieve-out results/sieve_tmp_${v}_s${s}.csv --no-header")
    done
done
flock "${LOCK}" bash -c "$(declare -f run_parallel_pool); run_parallel_pool results/chunk_books.csv $(printf '%q ' "${cmds_1a[@]}")"

for s in "${SEEDS[@]}"; do
    for v in "${VARS[@]}"; do
        if [[ -f "results/sieve_tmp_${v}_s${s}.csv" ]]; then
            cat "results/sieve_tmp_${v}_s${s}.csv" >> results/chunk_sieve.csv
            rm -f "results/sieve_tmp_${v}_s${s}.csv"
        fi
    done
done

echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Suite 1B: 1M Books 45s Same-Time (15 jobs, sequential 4T)"
flock "${LOCK}" bash -c '
    set -euo pipefail
    for s in 7 8 9; do
        for v in combo_a_swiglu combo_a_swiglu50 d1_chunk_coord d1_chunk_coord_sieve d2_compact_coord; do
            line=$(OMP_NUM_THREADS=4 ./build/bench_chunk_books --variant "${v}" --mode sametime --seed "${s}" --budget-sec 45.0 --eval-windows 80 --no-header)
            echo "${line}"
            echo "${line}" >> results/chunk_books.csv
        done
    done
'

echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Suite 2: 126K Passcode & C3b (15 jobs, 4-way 1T)"
cmds_2=()
for s in "${SEEDS[@]}"; do
    for v in "${VARS[@]}"; do
        cmds_2+=("./build/bench_chunk_passcode --variant ${v} --seed ${s} --steps 3000 --eval-eps 24 --no-header")
    done
done
flock "${LOCK}" bash -c "$(declare -f run_parallel_pool); run_parallel_pool results/chunk_passcode.csv $(printf '%q ' "${cmds_2[@]}")"

echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Suite 3: S5 H=4 Shell Game (15 jobs, 4-way 1T)"
cmds_3=()
for s in "${S5_SEEDS[@]}"; do
    for v in "${VARS[@]}"; do
        cmds_3+=("./build/bench_chunk_s5 --variant ${v} --seed ${s} --steps 1000 --no-header")
    done
done
flock "${LOCK}" bash -c "$(declare -f run_parallel_pool); run_parallel_pool results/chunk_s5.csv $(printf '%q ' "${cmds_3[@]}")"

python3 scripts/summarize_chunk_shootout.py
touch results/CHUNK_DONE
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] CHUNK_DONE written."
