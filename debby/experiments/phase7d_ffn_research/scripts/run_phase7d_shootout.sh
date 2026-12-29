#!/usr/bin/env bash
set -euo pipefail

# ============================================================================
#  PHASE 7D: KHL-NATIVE FFN REPLACEMENT RESEARCH — RESUMABLE SHOOTOUT RUNNER
#  - Phase A: Stage 0 FFN Necessity & Role-Attribution Diagnostic
#             (1M Gutenberg Books 3 seeds Same-Data + Same-Time, AND
#              126K Passcode N=32/64 + C3b denoising sweep for KHL-v3 vs RoPE)
#  - Phase B: Stage 1 Two-Wave 13-Way FFN Replacement Shootout
#             (Anchors A & B + Wave 1A F1..F5 + Wave 1B F6..F11)
#             1) Rapid 1-seed screen across all 13 (1M Books SD+ST + Passcode/C3b)
#             2) 3-seed confirmation for both Anchors + auto-selected top finalists
#
#  Resumable: automatically skips any key already present in its target CSV!
#  Usage:
#    ./scripts/run_phase7d_shootout.sh            # run all phases
#    ./scripts/run_phase7d_shootout.sh stage0     # run Phase A (Stage 0) only
#    ./scripts/run_phase7d_shootout.sh screen     # run Phase B.1 (13-way 1-seed screen)
#    ./scripts/run_phase7d_shootout.sh confirm    # run Phase B.2 (3-seed confirmation)
# ============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

RES_DIR="${ROOT_DIR}/results"
mkdir -p "${RES_DIR}"

STAGE0_BOOKS_CSV="${RES_DIR}/stage0_books_ablation.csv"
STAGE0_PASS_CSV="${RES_DIR}/stage0_passcode_ablation.csv"
STAGE1_BOOKS_CSV="${RES_DIR}/stage1_books_shootout.csv"
STAGE1_PASS_CSV="${RES_DIR}/stage1_passcode_c3b.csv"

MODE="${1:-all}"
TOP_K_FINALISTS="${TOP_K_FINALISTS:-4}"
PASSCODE_STEPS="${PASSCODE_STEPS:-3600}"

ALL_FFNS=(
    "swiglu"
    "sloane_givens_crf"
    "f1_sparse_hopfield"
    "f2_state_gated_bilinear"
    "f3_lista_cleanup"
    "f4_product_key_hybrid"
    "f5_polar_householder"
    "f6_wavelet_shrink"
    "f7_pade_spectral"
    "f8_potts_attractor"
    "f9_ginzburg_landau"
    "f10_tropical_poly"
    "f11_clifford_cl3"
)

ensure_header() {
    local csv="$1"
    local hdr="$2"
    if [[ ! -s "${csv}" ]]; then
        echo "${hdr}" > "${csv}"
    fi
}

csv_has_prefix() {
    local csv="$1"
    local pat="$2"
    [[ -f "${csv}" ]] && grep -qE "^${pat}," "${csv}"
}

ensure_binaries() {
    if [[ ! -x build/bench_stage0_ffn_ablation || ! -x build/bench_stage1_ffn_shootout || ! -x build/bench_stage1_passcode_c3b ]]; then
        echo "[BUILD] Building Phase 7D binaries..."
        make -j1
    fi
}

# ----------------------------------------------------------------------------
#  PHASE A: STAGE 0 FFN NECESSITY DIAGNOSTIC (100% / 50% / 25% / 0%)
# ----------------------------------------------------------------------------
run_stage0() {
    echo "============================================================================"
    echo "  PHASE A: STAGE 0 FFN NECESSITY DIAGNOSTIC (KHL-v3 vs RoPE, 3 Seeds)"
    echo "============================================================================"

    ensure_header "${STAGE0_BOOKS_CSV}" \
        "arch,width_pct,d_ff,seed,mode,params,steps,tokens,secs,tok_s,ppl_1x,ppl_4x,delta_4_1,ffn_ms_per_step,ffn_pct_time"
    ensure_header "${STAGE0_PASS_CSV}" \
        "arch,ffn,group,width_pct,seed,params,param_delta_pct,steps,secs,train_loss,acc_n32,cf_n32,acc_n64,cf_n64,acc_c3b,cf_c3b,c3b_drop,ffn_ms_per_step"

    for md in samedata sametime; do
        for seed in 1 2 3; do
            for arch in khl rope; do
                local arch_csv="khl_v3"
                [[ "${arch}" == "rope" ]] && arch_csv="rope"
                for wpct in 100 50 25 0; do
                    if csv_has_prefix "${STAGE0_BOOKS_CSV}" "${arch_csv},${wpct},[0-9]+,${seed},${md}"; then
                        echo "[SKIP] Stage 0 Books: ${arch_csv} width=${wpct}% seed=${seed} mode=${md}"
                        continue
                    fi
                    echo "[RUN ] Stage 0 Books: ${arch_csv} width=${wpct}% seed=${seed} mode=${md}"
                    ./build/bench_stage0_ffn_ablation \
                        --arch "${arch}" --width "${wpct}" --seed "${seed}" --mode "${md}" --no-header \
                        | tee -a "${STAGE0_BOOKS_CSV}"
                done
            done
        done
    done

    for seed in 1 2 3; do
        for arch in khl rope; do
            local arch_csv="khl_v3"
            [[ "${arch}" == "rope" ]] && arch_csv="rope"
            for wpct in 100 50 25 0; do
                if csv_has_prefix "${STAGE0_PASS_CSV}" "${arch_csv},swiglu,Anchor-A,${wpct},${seed}"; then
                    echo "[SKIP] Stage 0 Passcode: ${arch_csv} width=${wpct}% seed=${seed}"
                    continue
                fi
                echo "[RUN ] Stage 0 Passcode: ${arch_csv} width=${wpct}% seed=${seed}"
                ./build/bench_stage1_passcode_c3b \
                    --arch "${arch}" --ffn swiglu --width "${wpct}" --seed "${seed}" \
                    --steps "${PASSCODE_STEPS}" --no-header --out "${STAGE0_PASS_CSV}"
            done
        done
    done
}

# ----------------------------------------------------------------------------
#  PHASE B.1: STAGE 1 RAPID 1-SEED SCREEN ACROSS ALL 13 FFN VARIANTS
# ----------------------------------------------------------------------------
run_stage1_screen() {
    echo "============================================================================"
    echo "  PHASE B.1: STAGE 1 RAPID 1-SEED SCREEN (Anchors A&B + Wave 1A + Wave 1B)"
    echo "============================================================================"

    ensure_header "${STAGE1_BOOKS_CSV}" \
        "ffn,group,seed,mode,params,param_delta_pct,steps,tokens,secs,tok_s,ppl_1x,ppl_4x,delta_4_1,ffn_ms_per_step,ffn_pct_time"
    ensure_header "${STAGE1_PASS_CSV}" \
        "arch,ffn,group,width_pct,seed,params,param_delta_pct,steps,secs,train_loss,acc_n32,cf_n32,acc_n64,cf_n64,acc_c3b,cf_c3b,c3b_drop,ffn_ms_per_step"

    for ffn in "${ALL_FFNS[@]}"; do
        for md in samedata sametime; do
            if csv_has_prefix "${STAGE1_BOOKS_CSV}" "${ffn},[^,]+,1,${md}"; then
                echo "[SKIP] Stage 1 Books Screen: ${ffn} seed=1 mode=${md}"
            else
                echo "[RUN ] Stage 1 Books Screen: ${ffn} seed=1 mode=${md}"
                ./build/bench_stage1_ffn_shootout \
                    --ffn "${ffn}" --seed 1 --mode "${md}" --no-header \
                    | tee -a "${STAGE1_BOOKS_CSV}"
            fi
        done

        if csv_has_prefix "${STAGE1_PASS_CSV}" "khl_v3,${ffn},[^,]+,100,1"; then
            echo "[SKIP] Stage 1 Passcode/C3b Screen: ${ffn} seed=1"
        else
            echo "[RUN ] Stage 1 Passcode/C3b Screen: ${ffn} seed=1"
            ./build/bench_stage1_passcode_c3b \
                --arch khl --ffn "${ffn}" --seed 1 --steps "${PASSCODE_STEPS}" \
                --no-header --out "${STAGE1_PASS_CSV}"
        fi
    done
}

# ----------------------------------------------------------------------------
#  PHASE B.2: STAGE 1 3-SEED CONFIRMATION (BOTH ANCHORS + TOP FINALISTS)
# ----------------------------------------------------------------------------
run_stage1_confirm() {
    echo "============================================================================"
    echo "  PHASE B.2: STAGE 1 3-SEED CONFIRMATION (Anchors A&B + Top Finalists)"
    echo "============================================================================"

    if [[ ! -s "${STAGE1_BOOKS_CSV}" ]]; then
        echo "ERROR: ${STAGE1_BOOKS_CSV} missing. Run screen first!" >&2
        exit 1
    fi

    # Always include both Anchors + top K Debby candidates by Same-Data & Same-Time PPL@1x
    mapfile -t FINALISTS < <(python3 - "${STAGE1_BOOKS_CSV}" "${TOP_K_FINALISTS}" <<'PY'
import csv, sys
path, top_k = sys.argv[1], int(sys.argv[2])
sd, st = {}, {}
with open(path) as f:
    for r in csv.DictReader(f):
        if r["seed"] != "1":
            continue
        ffn = r["ffn"]
        ppl = float(r["ppl_1x"])
        if r["mode"] == "samedata":
            sd[ffn] = ppl
        elif r["mode"] == "sametime":
            st[ffn] = ppl

anchors = ["swiglu", "sloane_givens_crf"]
cands = [k for k in sd.keys() if k not in anchors]
by_sd = sorted(cands, key=lambda k: sd.get(k, 1e9))[:top_k]
by_st = sorted(cands, key=lambda k: st.get(k, 1e9))[:top_k]
selected = []
for k in anchors + by_sd + by_st:
    if k not in selected:
        selected.append(k)
for k in selected:
    print(k)
PY
    )

    echo "[INFO] 3-Seed Confirmation Set: ${FINALISTS[*]}"

    for ffn in "${FINALISTS[@]}"; do
        for seed in 1 2 3; do
            for md in samedata sametime; do
                if csv_has_prefix "${STAGE1_BOOKS_CSV}" "${ffn},[^,]+,${seed},${md}"; then
                    echo "[SKIP] Stage 1 Books Confirm: ${ffn} seed=${seed} mode=${md}"
                else
                    echo "[RUN ] Stage 1 Books Confirm: ${ffn} seed=${seed} mode=${md}"
                    ./build/bench_stage1_ffn_shootout \
                        --ffn "${ffn}" --seed "${seed}" --mode "${md}" --no-header \
                        | tee -a "${STAGE1_BOOKS_CSV}"
                fi
            done

            if csv_has_prefix "${STAGE1_PASS_CSV}" "khl_v3,${ffn},[^,]+,100,${seed}"; then
                echo "[SKIP] Stage 1 Passcode/C3b Confirm: ${ffn} seed=${seed}"
            else
                echo "[RUN ] Stage 1 Passcode/C3b Confirm: ${ffn} seed=${seed}"
                ./build/bench_stage1_passcode_c3b \
                    --arch khl --ffn "${ffn}" --seed "${seed}" --steps "${PASSCODE_STEPS}" \
                    --no-header --out "${STAGE1_PASS_CSV}"
            fi
        done
    done
}

ensure_binaries

case "${MODE}" in
    stage0)  run_stage0 ;;
    screen)  run_stage1_screen ;;
    confirm) run_stage1_confirm ;;
    all)
        run_stage0
        run_stage1_screen
        run_stage1_confirm
        ;;
    *)
        echo "Usage: $0 [all|stage0|screen|confirm]" >&2
        exit 1
        ;;
esac

echo "============================================================================"
echo "  PHASE 7D RUN COMPLETE (${MODE}). Results in ${RES_DIR}/"
echo "============================================================================"
