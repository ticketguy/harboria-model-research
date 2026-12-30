#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
LOG="${ROOT}/diag_then_gate.log"

{
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] === STARTING SEQUENTIAL QUEUE: FFN DIAGNOSTICS -> INTEGRATED 10M GATE ==="

    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] --- STAGE A: phase8_ffn_diagnostics (18 jobs, 4-way 1T) ---"
    (cd "${ROOT}/phase8_ffn_diagnostics" && bash scripts/run_ffn_diagnostics.sh)
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] --- STAGE A COMPLETE (DIAG_DONE) ---"

    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] --- STAGE B: phase8_10m_gate (36 jobs: Books SD/ST, Passcode/C3b, S5 H=4) ---"
    (cd "${ROOT}/phase8_10m_gate" && bash scripts/run_gate.sh)
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] --- STAGE B COMPLETE (GATE_DONE) ---"

    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] === QUEUE FINISHED CLEANLY ==="
} 2>&1 | tee "${LOG}"
