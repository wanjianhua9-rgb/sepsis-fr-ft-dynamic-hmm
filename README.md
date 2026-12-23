# Dynamic Fluid Responsiveness and Fluid Tolerance Phenotypes in Sepsis: A Multi-Continent Hidden Markov Model and Causal Analysis

> Official reproducible code, aggregate summary tables, and publication-grade Times New Roman figures for submission to *Critical Care*.

## Study Summary
N = 9,196 patients (97,096 6-h epochs) across MIMIC-IV, eICU-CRD (52 hospitals), and SICdb (Austria). Quantifies 4-state FR/FT transitions, Q2 (FR+/FT−) lock-in (96.7%–99.4%), and state-stratified AIPW fluid effects.

## Repository Structure
```text
sepsis-fr-ft-dynamic-hmm/
├── config/paths.example.env   # Portable data path template (zero hardcoded local paths)
├── scripts/                   # Extraction, causal modeling, and figure generation scripts
│   ├── _paths.py
│   ├── build_d2_docs.py
│   ├── d2_generate_figures_pdf.py
│   ├── d2_hmm_causal_analysis_fast.py
│   ├── d2_extract_fr_ft_longitudinal.py
├── results/                   # Aggregate summary CSV/JSON tables (de-identified, no patient-level rows)
├── figures/                   # Publication-grade 300 DPI Times New Roman PDFs & Graphical Abstract
├── requirements.txt
├── run_all.sh
└── LICENSE (MIT)
```

## Quick Start
```bash
pip install -r requirements.txt
export ICU_DATA_ROOT="/path/to/your/physionet_databases"
```

## Data Availability & Ethics
Individual-level ICU datasets (MIMIC-IV, eICU-CRD, HiRID, SICdb, NWICU) are credentialed PhysioNet resources and are **excluded** from this repository via `.gitignore`. Only aggregate summary tables and reproducible code are shared.
