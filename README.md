# Dynamic Four-Quadrant Fluid Responsiveness–Tolerance State Transitions and State-Stratified Fluid Effects in Septic Shock

> **Code, aggregate tables and publication figures** for the *Critical Care* submission
> **"Dynamic Four-Quadrant Fluid Responsiveness–Tolerance State Transitions and State-Stratified Fluid Effects in Septic Shock: A Three-Database Cross-Continental Hidden Markov and Causal Inference Study"**
> *(MIMIC-IV 3.1 · eICU-CRD 2.0 · SICdb 1.0.8 · 4,618 + 3,439 + 1,139 patients · 97,096 six-hour epochs · missing-aware Gaussian HMM + cross-fitted AIPW · MIT)*

![Graphical abstract](figures/Graphical_Abstract_Illustrated.jpg)

## What the study reports

The manuscript describes four recurrent FR/FT states — **Q1 FR+/FT+**, **Q2 FR+/FT−** (highest 28-day mortality: 56.9 % MIMIC-IV, 47.9 % eICU-CRD, 45.0 % SICdb), **Q3 FR−/FT+**, **Q4 FR−/FT−** — states that are highly dynamic over 72 h, with Q2 ("congested shock") behaving as a near-irreversible trap once occupied. State-stratified 28-day mortality risk differences for a >500 mL vs ≤500 mL six-hour fluid contrast are close to null in every state, i.e. the harm of fluid loading is mediated by *which state the patient is in*, not by volume alone.

## What this repository runs

| Script | Role | Reads | Writes |
| :--- | :--- | :--- | :--- |
| `scripts/d2_extract_fr_ft_longitudinal.py` | Builds 12 × 6-h epochs (0–72 h) for adult pure septic shock (vasopressor ≤24 h, ICU stay ≥24 h) | `$MIMIC_IV_DIR`, `$EICU_CRD_DIR` (PhysioNet) | `derived/mimic_d2_longitudinal_72h.csv`, `derived/eicu_d2_longitudinal_72h.csv`; `results/d2_strobe_counts.json` |
| `scripts/d2_hmm_causal_analysis_fast.py` | Masked-variance Gaussian HMM (K = 2–6, BIC + entropy), 4-state decoding, six-hour transition matrices, cross-fitted AIPW (5 folds, overlap weights), threshold sensitivity, CVP/infection-site subgroups, E-values, IVW/DL pooling | `derived/*_72h.csv` | `results/Table1_*.csv`, `TableS1`–`TableS6`, `d2_verified_bundle.json`; patient-level decoded epochs → `derived/` |
| `scripts/d2_generate_figures_pdf.py` | Figures 1–6, S1–S2 (Times New Roman, vector PDF + 300 dpi PNG) | `results/d2_verified_bundle.json` | `figures/` |

`scripts/_paths.py` resolves every path from environment variables (`DERIVED_DIR`, `RESULTS_DIR`, `FIGURES_DIR`, `MIMIC_IV_DIR`, `EICU_CRD_DIR`, `SICDB_DIR`); no script contains a machine-specific path.

**Archived but not generated here** (their source scripts are not part of the submission package): `figures/archive_submitted_v1/` keeps the submitted Figure S3 (SICdb zero-shot validation + Q1/Q2 vasopressor–restrictive contrast), the graphical abstract artwork, and `results/archive_submitted_v1/` keeps the submitted Table S7/S8 and the original submitted versions of Tables 1 and S1–S6.

## Verified reproduction (2026-12-24)

Environment: Python 3.9, pandas 2.3.3, scikit-learn 1.6.1, scipy, matplotlib. Extraction was not re-run (no local credentialled MIMIC/eICU copy is assumed); the analysis and figure stages were executed against the derived epoch tables.

| Stage | Result |
| :--- | :--- |
| `d2_hmm_causal_analysis_fast.py` | runs end-to-end in ~40 s; writes 7 tables + bundle |
| `d2_generate_figures_pdf.py` | renders Figures 1–6, S1, S2 (PDF + PNG) |
| HMM selected K = 4 (lowest BIC among entropy-feasible models) | reproduced |
| Transition-matrix concordance MIMIC-IV vs eICU-CRD | r = 1.000, p = 4.1e-24 (reproduced) |
| 28-day mortality RD pooled (>500 mL vs ≤500 mL) | Q1 −1.72 % (−6.21 to +2.77), Q2 −0.01 % (−3.04 to +3.02), Q3 −0.55 % (−2.07 to +0.97), Q4 +1.05 % (−0.68 to +2.79) |

Where the re-run differs from the submitted tables, the reason is a revised analysis script, not a random seed:

| Quantity | Submitted (`results/archive_submitted_v1/`) | Re-run with this code |
| :--- | :--- | :--- |
| MIMIC-IV epochs entering Q1 AIPW, patients | 18,553 / 3,057 | 13,478 / 2,492 |
| Patients switching state ≥ 1× | MIMIC 54.1 %, eICU 63.6 % | MIMIC 48.4 %, eICU 59.7 % |
| BIC at K = 2 | 522,807.6 | 522,807.8 |

`results/` therefore holds the **code-derived** tables that the shipped figure script consumes; the submitted versions are preserved untouched under `archive_submitted_v1/` for traceability. Headline manuscript numbers should be cited from the article or the archived tables, not from a fresh run.

## Repository layout

```text
sepsis-fr-ft-dynamic-hmm/
├── README.md / README_zh.md
├── LICENSE                       # MIT
├── CITATION.cff
├── requirements.txt
├── run_all.sh                    # extract | analyse | figures | all
├── config/paths.example.env
├── scripts/
│   ├── _paths.py
│   ├── d2_extract_fr_ft_longitudinal.py
│   ├── d2_hmm_causal_analysis_fast.py
│   └── d2_generate_figures_pdf.py
├── results/
│   ├── Table1_Baseline_Characteristics.csv
│   ├── TableS1_HMM_Model_Selection.csv
│   ├── TableS2_Emission_Profiles_MIMIC_eICU.csv
│   ├── TableS3_Transition_Matrices.csv
│   ├── TableS4_State_Fluid_Effects_AIPW.csv
│   ├── TableS5_Sensitivity_Fluid_Thresholds.csv
│   ├── TableS6_Subgroup_CVP_and_Pulmonary.csv
│   ├── d2_verified_bundle.json
│   └── archive_submitted_v1/     # submitted tables incl. Table S7/S8
└── figures/
    ├── Figure1…Figure6, FigureS1, FigureS2 (PDF + PNG)
    ├── Graphical_Abstract_Illustrated.jpg/.pdf
    └── archive_submitted_v1/     # submitted Figure S3 + original PDFs
```

## Quick start

```bash
pip install -r requirements.txt
cp config/paths.example.env config/paths.env      # fill in your PhysioNet paths
set -a; source config/paths.env; set +a

bash run_all.sh extract     # 72-h epoch extraction (needs credentialled MIMIC-IV / eICU-CRD)
bash run_all.sh analyse     # HMM + state-stratified AIPW  -> results/
bash run_all.sh figures     # Figures 1-6, S1, S2           -> figures/
```

## Data governance

MIMIC-IV, eICU-CRD and SICdb are credentialled PhysioNet resources. No patient-level row is stored in this repository: `derived/`, `data/`, `*.parquet`, `*.csv.gz` and the decoded epoch tables are excluded by `.gitignore`. Every file under `results/` is an aggregate table or a parameter bundle.

## Citation

See `CITATION.cff`. Please cite the article and this repository together.
