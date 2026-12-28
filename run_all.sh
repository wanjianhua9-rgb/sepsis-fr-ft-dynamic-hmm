#!/usr/bin/env bash
# Direction 2 -- Dynamic Shock-Congestion States and State-Stratified IV Fluid Associations in
# Septic Shock: a three-database (MIMIC-IV 3.1 / eICU-CRD 2.0 / SICdb 1.0.8) hidden Markov and
# sequential target trial study.
#
# Usage:
#   1) cp config/paths.example.env config/paths.env   # edit the PhysioNet source paths
#      set -a; source config/paths.env; set +a
#   2) bash run_all.sh [extract|analyse|figures|all]
#
# Stages
#   extract  : d2_r1 (MIMIC-IV + eICU-CRD) and d2_r2 (SICdb) -> 6-hour longitudinal epochs
#   analyse  : d2_hmm_causal_analysis_fast (single-landmark AIPW) + d2_r12 (HMM selection,
#              PC1-PC4, state-stratified sequential target trial emulation)
#   figures  : d2_r12 figure suite (Figures 1-4, S1-S14, graphical abstract)

set -euo pipefail

cd "$(dirname "$0")"

STAGE="${1:-all}"
PY="${PYTHON:-python3}"
export PYTHONPATH="$PWD/scripts:${PYTHONPATH:-}"

if [ "$STAGE" = "extract" ] || [ "$STAGE" = "all" ]; then
  echo "[1/3] Extracting 6-hour longitudinal epochs (MIMIC-IV 3.1, eICU-CRD 2.0, SICdb 1.0.8) ..."
  "$PY" scripts/d2_r1_extract_mimic_eicu.py
  "$PY" scripts/d2_r2_extract_sicdb.py
fi

if [ "$STAGE" = "analyse" ] || [ "$STAGE" = "all" ]; then
  echo "[2/3] Fitting missing-aware Gaussian HMMs (K=2-6), fixing K=4, and running the"
  echo "      28-covariate sequential target trial emulation (ATO x conditional IPCW) ..."
  # Stage A must run first: it writes the archival Tables S2/S4/S5/S6, and its
  # interim Table1/TableS3 are then overwritten by the definitive r12 run below.
  "$PY" scripts/d2_hmm_causal_analysis_fast.py
  "$PY" scripts/d2_r12_positive_hte_pipeline.py
fi

if [ "$STAGE" = "figures" ] || [ "$STAGE" = "all" ]; then
  echo "[3/3] Rendering Figures 1-4, Supplementary Figures S1-S14 and the graphical abstract ..."
  "$PY" scripts/d2_r12_generate_all_figures.py
fi

echo "Done. Aggregate tables -> ${RESULTS_DIR:-results}/, figures -> ${FIGURES_DIR:-figures}/"