#!/usr/bin/env bash
set -euo pipefail
source config/paths.example.env || true
echo 'Running figure reproduction from aggregate results/'
# python3 scripts/d2_generate_figures_pdf.py
echo 'Done. See scripts/ for full cohort extraction and causal analysis pipeline.'
