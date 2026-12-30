#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
P7D="${ROOT}/phase7d_ffn_research"
P8A="${ROOT}/phase8_fullstack_probes"
P8B="${ROOT}/phase8_khl_native_blocks"
P8C="${ROOT}/phase8_continual_learning"

echo "[$(date -u +%FT%TZ)] Queue watcher started. Waiting gently for STAGE1B_DONE (0% CPU)..."
while [[ ! -f "${P7D}/results/STAGE1B_DONE" ]]; do
  sleep 10
done
echo "[$(date -u +%FT%TZ)] Detected STAGE1B_DONE! Refreshing Burden Budget..."
python3 "${P7D}/scripts/calc_burden_budget.py" || echo "[WARN] calc_burden_budget.py returned nonzero"

# --- Stage 2: Phase 8A Full-Stack Transformer Probes (P1-P6) ---
if [[ ! -f "${P8A}/results/P8A_DONE" ]]; then
  echo "[$(date -u +%FT%TZ)] Starting Phase 8A Full-Stack Probes (P1-P6)..."
  (
    cd "${P8A}"
    mkdir -p results
    OMP_NUM_THREADS=4 ./build/bench_p8a_probes > results/p8a_probes.log 2>&1
    echo DONE > results/P8A_DONE
  )
  echo "[$(date -u +%FT%TZ)] Phase 8A COMPLETE (P8A_DONE)."
else
  echo "[$(date -u +%FT%TZ)] Phase 8A already DONE; skipping."
fi

# --- Select Native FFN Winner from Stage 1B (Burden-Budget / ST / Recall Pareto) ---
WIN_FFN="$(python3 - <<PY
import csv, statistics
from collections import defaultdict
from pathlib import Path
p7d = Path("${P7D}/results")
b_st = defaultdict(list)
for r in csv.DictReader((p7d / "stage1_confirm_books.csv").open()):
    if r["mode"] == "sametime":
        b_st[(r["ffn"], "p3")].append(float(r["ppl_1x"]))
    elif r["mode"] == "sametime_val13":
        b_st[(r["ffn"], "v13")].append(float(r["ppl_1x"]))
pc = defaultdict(list)
for r in csv.DictReader((p7d / "stage1_confirm_passcode_c3b.csv").open()):
    pc[(r["ffn"], int(r["width_pct"]))].append((float(r["acc_n32"]), float(r["acc_n64"]), float(r["acc_c3b"])))

def m(vals): return statistics.mean(vals) if vals else 9999.0
f1_st_p3  = m(b_st[("f1_sparse_hopfield@50", "p3")])
f1_st_v13 = m(b_st[("f1_sparse_hopfield@50", "v13")])
f2_st_p3  = m(b_st[("f2_state_gated_bilinear@50", "p3")])
f2_st_v13 = m(b_st[("f2_state_gated_bilinear@50", "v13")])
f1_rec = m([x[0] for x in pc[("f1_sparse_hopfield", 50)]])
f2_rec = m([x[0] for x in pc[("f2_state_gated_bilinear", 50)]])

# Prefer f1 if f1@50 ties/beats f2@50 on ST Pareto or clearly dominates recall without hurting ST > 3 PPL
if (f1_st_p3 <= f2_st_p3 + 2.0 and f1_st_v13 <= f2_st_v13 + 2.0 and f1_rec >= f2_rec):
    print("f1_sparse_hopfield")
else:
    print("f2_state_gated_bilinear")
PY
)"
mkdir -p "${P8B}/results"
echo "${WIN_FFN}" > "${P8B}/results/SELECTED_NATIVE_FFN.txt"
echo "[$(date -u +%FT%TZ)] Selected Stage 1B native FFN for Phase 8B & CL: ${WIN_FFN}"

# --- Stage 3: Phase 8B Complete Consolidated & Native Blocks ---
if [[ ! -f "${P8B}/results/P8B_DONE" ]]; then
  echo "[$(date -u +%FT%TZ)] Starting Phase 8B (NATIVE_FFN=${WIN_FFN})..."
  (
    cd "${P8B}"
    OMP_NUM_THREADS=4 NATIVE_FFN="${WIN_FFN}" ./scripts/run_p8b.sh > results/p8b_run.log 2>&1
    OMP_NUM_THREADS=4 ./build/bench_p8b_latency --native-ffn "${WIN_FFN}" > results/p8b_latency.csv
    OMP_NUM_THREADS=1 ./build/bench_p8b_latency --native-ffn "${WIN_FFN}" > results/p8b_latency_1t.csv
    echo DONE > results/P8B_DONE
  )
  python3 "${P7D}/scripts/calc_burden_budget.py" || true
  echo "[$(date -u +%FT%TZ)] Phase 8B COMPLETE (P8B_DONE)."
else
  echo "[$(date -u +%FT%TZ)] Phase 8B already DONE; skipping."
fi

# --- Stage 4: Phase 8 CL Continual Learning (CL-1 & CL-2) ---
if [[ ! -f "${P8C}/results/CL_DONE" ]]; then
  echo "[$(date -u +%FT%TZ)] Starting Phase 8 CL (NATIVE_FFN=${WIN_FFN})..."
  (
    cd "${P8C}"
    mkdir -p results
    OMP_NUM_THREADS=4 NATIVE_FFN="${WIN_FFN}" ./scripts/run_cl.sh > results/cl_run.log 2>&1
    echo DONE > results/CL_DONE
  )
  echo "[$(date -u +%FT%TZ)] Phase 8 CL COMPLETE (CL_DONE)."
else
  echo "[$(date -u +%FT%TZ)] Phase 8 CL already DONE; skipping."
fi

echo "[$(date -u +%FT%TZ)] ALL_QUEUED_STAGES_DONE"
