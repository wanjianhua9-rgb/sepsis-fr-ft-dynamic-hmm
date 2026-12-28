# Dynamic Shock–Congestion States and State-Stratified Intravenous Fluid Associations in Septic Shock

> **Reproducible code, aggregate tables, and publication figures** for the *Critical Care* manuscript:
> **"Dynamic Shock–Congestion States and State-Stratified Intravenous Fluid Associations in Septic Shock: A Hidden Markov and Sequential Target Trial Study"**
> *(MIMIC-IV v3.1 · eICU-CRD v2.0 [52 US hospitals] · SICdb v1.0.8 [University Hospital Salzburg, Austria] · N = 8,857 patients [4,618 + 3,439 + 800] · 94,447 six-hour epochs · pure instantaneous 6-channel missing-aware forward-filtered Gaussian HMM + 28-covariate ATO × covariate-conditional IPCW sequential target trial emulation · MIT License)*

Authors: Yiji Chen, Yingqing Xie, Jiabao Jin, Shixuan Xiong, Liang Xia, Jianhua Wan\* — Department of Gastroenterology, The First Affiliated Hospital, Jiangxi Medical College, Nanchang University, Nanchang, Jiangxi 330006, China. \*Correspondence: ndyfy07545@ncu.edu.cn

![Graphical abstract](figures/Graphical_Abstract_Illustrated.png)

## Headline findings

1. **Deterministic pure instantaneous 6-channel phenotyping (`PC1–PC4`).** Replacing time-accumulating cumulative fluid balance with instantaneous Kotani norepinephrine-equivalent (`NEE`) intensity alongside `log-lactate`, `MAP`, `log-UOP`, $\mathrm{PaO_2}/\mathrm{FiO_2}$ and `CVP` gives deterministic multi-seed convergence (**all-seed ARI = `1.000`**, **30-bootstrap median ARI = `0.953`**). K = 4 is the largest model that keeps the smallest state at **18.8%** prevalence with ARI = 1.000 and the best held-out log-likelihood; K = 5–6 collapse (ARI `0.823–0.872`, minimum prevalence `11.4–11.6%`). This enables **100% frozen external scaling** (no refitting, no re-standardisation) in US `eICU-CRD` and European `SICdb`.
   - States: **PC1** vasopressor-dependent uncongested shock, **PC2** congested oliguric shock, **PC3** haemodynamically resolved/off-vasopressor, **PC4** low-vasopressor preload-responsive uncongested.
   - Mutually exclusive 24-h landmark in-hospital mortality follows **PC2 > PC1 > PC4 > PC3 in all three databases** (PC2 40.6–59.8%; PC1 33.3–38.1%; PC4 17.1–19.4%; PC3 10.2–13.1%), with landmark counts summing exactly to cohort *N*. 72-h crossing rates are 85.3% (`MIMIC-IV`), 75.9% (`eICU-CRD`) and 89.4% (`SICdb`); external transition matrices reproduce with off-diagonal MAE 2.24 pp / 1.74 pp.

2. **Reproducible, cross-database `fluid × state` heterogeneity.** Under strict post-window temporal separation (*t−1* state and 28 harmonised lagged covariates → *t* completed 6-h IV exposure → ≥6(*t+1*) outcomes), overlap-weighted (ATO × covariate-conditional IPCW) active fluid loading (`>750` vs `≤750` mL/6 h) is **bidirectional**: congested oliguric shock (PC2) carries higher risk than low-vasopressor uncongested shock (PC4), with PC4 − PC2 differences of **−4.21 pp** (in-hospital mortality, *P* = 0.0017), **−4.24 pp** (ICU mortality, *P* = 0.0007) and **−6.01 pp** (post-12 h vasopressor escalation, *P* = 0.0150). Global 3-df interaction tests: *P* = 0.0131, 0.0057 and 0.0009 respectively, all surviving BH-FDR.
   - Dose separation (`>1000` vs `≤500` mL/6 h) preserves and strengthens the pattern: PC4 − PC2 **−5.22 pp** (in-hospital, *P* = 0.0019), **−4.66 pp** (ICU, *P* = 0.0025) and **−4.95 pp** (28-day mortality, *P* = 0.0363; global *P* = 0.0331).

3. **Robustness.** The state-dependent fluid signal is stable across soft-state posterior propagation ($\pi_{t-1,k}$), active-hour rate normalisation (>125 mL per active hour, retaining all **670** within-window ICU deaths), high-certainty posteriors (≥0.80), dense monitoring (≥4/6 channels) and a 100%-observed zero-missingness 3-channel subspace (`MAP`, `log-NEE`, `log-UOP`); see Tables S9, S12–S15.

## Data sources (never redistributed here)

| Database | Version | Role | Access |
|---|---|---|---|
| MIMIC-IV | 3.1 | Derivation (n = 4,618) | PhysioNet credentialed |
| eICU-CRD | 2.0 | External validation, 52 US hospitals (n = 3,439) | PhysioNet credentialed |
| SICdb | 1.0.8 | External validation, Europe (n = 800) | PhysioNet / SICdb credentialed |

Patient-level epoch tables, decoded posterior files and STROBE extracts are **deliberately excluded**; only aggregate tables and figure files are published.

## Reproducible Pipeline

- `scripts/_paths.py`: single source of truth for every input/output path (environment variables, no hard-coded locations).
- `scripts/d2_r1_extract_mimic_eicu.py` & `scripts/d2_r2_extract_sicdb.py`: raw database extraction & STROBE harmonization into 6-hour longitudinal epochs.
- `scripts/d2_hmm_causal_analysis_fast.py`: stage-A single-landmark state-stratified AIPW analysis (legacy; produces the archival Tables S2/S4/S5/S6 variants in ~40 s, and must run *before* r12 because both write Table 1 / Table S3 — r12 supersedes them).
- `scripts/d2_r12_positive_hte_pipeline.py`: pure instantaneous 6-channel HMM (`K=2..6`, 5-fold patient-CV, 16-seed & 30-bootstrap ARI, 7 ablations, de novo & out-of-sample calibration) + strict post-window Seq-TTE (`ATO × Conditional IPCW`, unified BH-FDR, MIMIC-IV 31-covariate isovolemic substitution).
- `scripts/d2_r12_generate_all_figures.py`: generates all 19 publication figures (`Graphical_Abstract_Illustrated` + `Figures 1–4` + `Figures S1–S14`) in 300 DPI PNG and vector PDF.
- `run_all.sh`: `extract` -> `analyse` -> `figures`, in that order.

The Word manuscript builder is not part of this release; the submitted documents are archived with the journal submission and the numbers in them are reproducible from `results/`.

## Quick start

```bash
git clone https://github.com/wanjianhua9-rgb/sepsis-fr-ft-dynamic-hmm.git
cd sepsis-fr-ft-dynamic-hmm
python -m pip install -r requirements.txt

cp config/paths.example.env config/paths.env
# edit MIMIC_IV_DIR / EICU_CRD_DIR / SICDB_DIR, then:
set -a; source config/paths.env; set +a

bash run_all.sh all        # or: extract | analyse | figures
```

Patient-level intermediates land in `DERIVED_DIR` (git-ignored), aggregate tables in `RESULTS_DIR`, figures in `FIGURES_DIR`. A full run takes roughly 1–3 h; HMM selection (5-fold patient-level CV, multi-seed refits, bootstrap ARI) dominates the runtime. Never commit `config/paths.env`.

- **Verified end-to-end.** From the shipped scripts on a clean checkout, `d2_r12_positive_hte_pipeline.py` regenerates all 24 tables byte-identically and `d2_r12_generate_all_figures.py` regenerates all 19 figures pixel-identically to the published versions (2026-12-28 check, 27.5 min + 2 min).

## Result inventory

**Main display items.** Table 1 (baseline by mutually exclusive 24-h landmark shock–congestion state, N = 8,857); Table 2 (state-stratified ATO × conditional-IPCW active IV fluid loading, `>750` vs `<=750` mL/6 h); Figure 1 HMM profiles and organ biomarkers; Figure 2 72-h dynamic transitions; Figure 3 state-stratified ATO forest plot; Figure 4 fluid decomposition and external validation.

**Supplementary tables** (`results/`). S1, S1b, S2 (reconciled emissions), S3, S3b, S5b, S6 (interaction tests), S7, S8, S9/S9a/S9b, S10/S10b, S11b, S12, S13/S13b, S14, S15, plus `TableS9_Missingness_By_Database.csv`.

Images of the **archival** tables are retained for auditability but are not regenerated by the shipped pipeline:
- `TableS2_Emission_Profiles_MIMIC_eICU.csv`, `TableS4_State_Fluid_Effects_AIPW.csv`, `TableS5_Sensitivity_Fluid_Thresholds.csv`, `TableS6_Subgroup_CVP_and_Pulmonary.csv` — stage-A output (`d2_hmm_causal_analysis_fast.py`), superseded in the manuscript by the sequential target trial tables.
- `TableS11_Independent_External_HMM.csv` — output of a retired exploratory re-analysis script that is not part of this release.

**Supplementary figures** (`figures/`). S1 cohort selection and Seq-TTE design; S2 HMM model selection; S3 missingness and retention; S4 72-h trajectories (eICU-CRD, SICdb); S5 covariate balance (Love plot); S6 28-day mortality stratified by state; S7 IPCW cap and hospital-cluster sensitivity; S8 non-circular physiological endpoints; S9 single-landmark, weight-normalised and equal-weight estimates; S10 unadjusted continuous dose–response; S11 subgroup interaction tests; S12 vasopressor-restrictive versus liberal upgrade (Q2); S13 HMM missingness and cumulative-balance sensitivity; S14 external validation, frozen versus de novo.

## Data and code availability

Code: this repository (MIT). Aggregate tables and figures: included. Patient-level data: not redistributable — obtain MIMIC-IV 3.1, eICU-CRD 2.0 and SICdb 1.0.8 from PhysioNet after completing the required training and data-use agreements, then run the quick start above.

## Citation & license

See `CITATION.cff`; please cite both the article and this repository. Licensed under MIT — see `LICENSE`.

## 中文说明

中文版见 [`README_zh.md`](README_zh.md)。