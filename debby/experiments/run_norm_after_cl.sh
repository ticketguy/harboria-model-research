#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
CL_DONE="${ROOT}/phase8_continual_learning/results/CL_DONE"
NORM="${ROOT}/phase8_norm_research"
NORM_RES="${NORM}/results"
NORM_DONE="${NORM_RES}/NORM_DONE"
NORM_SCRIPT="${NORM}/scripts/run_norm_ablation.sh"
NORM_LOG="${NORM_RES}/norm_ablation.log"
POLL_SECS="${POLL_SECS:-15}"

ts() { date -u +%FT%TZ; }

echo "[$(ts)] Norm watcher started (0% CPU, poll=${POLL_SECS}s). Waiting for ${CL_DONE}..."
while [[ ! -f "${CL_DONE}" ]]; do
  sleep "${POLL_SECS}"
done
echo "[$(ts)] Detected CL_DONE at ${CL_DONE}."

if [[ -f "${NORM_DONE}" ]]; then
  echo "[$(ts)] NORM_DONE already exists at ${NORM_DONE}; exiting cleanly."
  exit 0
fi

if [[ ! -d "${NORM}" ]]; then
  echo "[$(ts)] ERROR: ${NORM} does not exist yet; cannot run norm ablation." >&2
  exit 1
fi

if [[ ! -f "${NORM_SCRIPT}" ]]; then
  echo "[$(ts)] ERROR: Missing norm ablation script ${NORM_SCRIPT}." >&2
  exit 1
fi

mkdir -p "${NORM_RES}"
echo "[$(ts)] Starting Phase 8 Norm Ablation (${NORM_SCRIPT}) -> ${NORM_LOG}..."
cd "${NORM}"
if ./scripts/run_norm_ablation.sh > "${NORM_LOG}" 2>&1; then
  echo DONE > "${NORM_DONE}"
  echo "[$(ts)] Phase 8 Norm Ablation COMPLETE (${NORM_DONE})."
else
  rc=$?
  echo "[$(ts)] ERROR: run_norm_ablation.sh failed with exit ${rc}; NORM_DONE not written. See ${NORM_LOG}." >&2
  exit "${rc}"
fi
