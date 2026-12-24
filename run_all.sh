#!/usr/bin/env bash
set -euo pipefail

# Direction 2 — FR/FT dynamic HMM pipeline
# 1) copy config/paths.example.env -> config/paths.env, fill in your PhysioNet paths
# 2) set -a; source config/paths.env; set +a
# 3) bash run_all.sh [extract|analyse|figures|all]

STAGE="${1:-all}"
PY="${PYTHON:-python3}"

if [ "$STAGE" = "extract" ] || [ "$STAGE" = "all" ]; then
  echo "[1/3] Extracting 72-h longitudinal epochs (MIMIC-IV 3.1, eICU-CRD 2.0) ..."
  "$PY" scripts/d2_extract_fr_ft_longitudinal.py
fi

if [ "$STAGE" = "analyse" ] || [ "$STAGE" = "all" ]; then
  echo "[2/3] Fitting missing-aware Gaussian HMM and state-stratified AIPW ..."
  "$PY" scripts/d2_hmm_causal_analysis_fast.py
fi

if [ "$STAGE" = "figures" ] || [ "$STAGE" = "all" ]; then
  echo "[3/3] Rendering Figures 1-6, S1-S3 and the graphical abstract ..."
  "$PY" scripts/d2_generate_figures_pdf.py
fi

echo "Done. Aggregate tables -> \${RESULTS_DIR:-results}/, figures -> \${FIGURES_DIR:-figures}/"
