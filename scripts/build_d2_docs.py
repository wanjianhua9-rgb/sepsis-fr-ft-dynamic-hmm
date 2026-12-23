#!/usr/bin/env python3
"""
Build complete Critical Care submission package (Direction 2: FR-FT Dynamic HMM)
Outputs (in artifacts/file_generation/ttl=63d/output/d2_submission_docs/):
  - CriticalCare_Manuscript_FR_FT_HMM.docx
  - Additional_File_1_Supplementary_Material.docx
  - Cover_Letter_Critical_Care.docx
"""

import os
import json
import subprocess
import pandas as pd

WORK_MD = "/working_dir/c_ad725eca5a26f2df/d2_md"
OUT_DOCS = "/working_dir/c_ad725eca5a26f2df/artifacts/file_generation/ttl=63d/output/d2_submission_docs"
DOCX_SCRIPT = "/working_dir/c_ad725eca5a26f2df/skills/word-processing/scripts/docx_from_md.py"
os.makedirs(WORK_MD, exist_ok=True)
os.makedirs(OUT_DOCS, exist_ok=True)

with open("/working_dir/c_ad725eca5a26f2df/d2_results/d2_verified_bundle.json") as f:
    B = json.load(f)

t1_df = pd.read_csv("/working_dir/c_ad725eca5a26f2df/d2_results/Table1_Baseline_Characteristics.csv")
s1_df = pd.read_csv("/working_dir/c_ad725eca5a26f2df/d2_results/TableS1_HMM_Model_Selection.csv")
s2_df = pd.read_csv("/working_dir/c_ad725eca5a26f2df/d2_results/TableS2_Emission_Profiles_MIMIC_eICU.csv")
s3_df = pd.read_csv("/working_dir/c_ad725eca5a26f2df/d2_results/TableS3_Transition_Matrices.csv")
s4_df = pd.read_csv("/working_dir/c_ad725eca5a26f2df/d2_results/TableS4_State_Fluid_Effects_AIPW.csv")
s5_df = pd.read_csv("/working_dir/c_ad725eca5a26f2df/d2_results/TableS5_Sensitivity_Fluid_Thresholds.csv")
s6_df = pd.read_csv("/working_dir/c_ad725eca5a26f2df/d2_results/TableS6_Subgroup_CVP_and_Pulmonary.csv")


def df_to_md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |"]
    lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if pd.isna(v):
                vals.append("—")
            elif isinstance(v, float):
                vals.append(f"{v:.4g}" if abs(v) < 0.01 and v != 0 else f"{v:.3f}".rstrip("0").rstrip("."))
            else:
                vals.append(str(v).replace("|", "/"))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


# Quick lookup helpers from verified bundle
ms = B["strobe"]["mimic_strobe"]
es = B["strobe"]["eicu_strobe"]
n_m_pt, n_m_ep = B["strobe"]["mimic_patients"], B["strobe"]["mimic_epochs"]
n_e_pt, n_e_ep = B["strobe"]["eicu_patients"], B["strobe"]["eicu_epochs"]
n_tot_pt, n_tot_ep = n_m_pt + n_e_pt, n_m_ep + n_e_ep

def get_prof(coh, k):
    sname = B["state_short"][k]
    return next(r for r in B["emission_profiles"] if r["Cohort"] == coh and r["State"] == sname)

def get_eff(coh, k, outcome):
    return next(r for r in B["aipw_effects"] if r["Cohort"] == coh and r["State_idx"] == k and r["Outcome"] == outcome)

def get_pool(k):
    return next(r for r in B["pooled_mort_rd"] if r["State_idx"] == k)

p_m = [get_prof("MIMIC-IV", k) for k in range(4)]
p_e = [get_prof("eICU-CRD", k) for k in range(4)]
em_mort = [get_eff("MIMIC-IV", k, "mort_28d") for k in range(4)]
ee_mort = [get_eff("eICU-CRD", k, "mort_28d") for k in range(4)]
em_ft = [get_eff("MIMIC-IV", k, "next_is_ft_neg") for k in range(4)]
ee_ft = [get_eff("eICU-CRD", k, "next_is_ft_neg") for k in range(4)]
pool = [get_pool(k) for k in range(4)]

# Build Table 2 (main text summary of state profiles)
t2_rows = []
for coh, plist in [("MIMIC-IV", p_m), ("eICU-CRD", p_e)]:
    for k, pr in enumerate(plist):
        t2_rows.append({
            "Cohort": coh,
            "State": B["state_short"][k],
            "Epochs (%)": f"{pr['N_epochs']:,} ({pr['Epoch_pct']:.1f}%)",
            "Lactate (mmol/L)": f"{pr['Lactate_med']:.1f}",
            "MAP (mmHg)": f"{pr['MAP_med']:.1f}",
            "UOP (mL/kg/h)": f"{pr['UOP_med']:.2f}",
            "P/F (mmHg)": f"{pr['PF_med']:.0f}",
            "CVP (mmHg)": f"{pr['CVP_med']:.1f}",
            "Cum. Bal. (L)": f"{pr['CumBal_L_med']:+.2f}",
            "Vaso (%)": f"{pr['Vaso_pct']:.1f}%",
            "28-d Mort. (%)": f"{pr['Mort28d_pct']:.1f}%",
        })
t2_md = df_to_md(pd.DataFrame(t2_rows))

# Build Table 3 (main text counterfactual fluid effects)
t3_rows = []
for k in range(4):
    sn = B["state_short"][k]
    t3_rows.append({
        "State": sn,
        "MIMIC-IV 28-d Mort. RD (95% CI)": f"{em_mort[k]['ate']*100:+.2f}% ({em_mort[k]['ci_lo']*100:+.2f}% to {em_mort[k]['ci_hi']*100:+.2f}%)",
        "eICU-CRD 28-d Mort. RD (95% CI)": f"{ee_mort[k]['ate']*100:+.2f}% ({ee_mort[k]['ci_lo']*100:+.2f}% to {ee_mort[k]['ci_hi']*100:+.2f}%)",
        "Pooled RE RD (95% CI; I²)": f"{pool[k]['pooled_rd']*100:+.2f}% ({pool[k]['ci_lo']*100:+.2f}% to {pool[k]['ci_hi']*100:+.2f}%; {pool[k]['I2_pct']:.0f}%)",
        "MIMIC Next FT− RD (E-val)": f"{em_ft[k]['ate']*100:+.2f}% ({em_ft[k]['e_value'] or '—'})",
        "eICU Next FT− RD (E-val)": f"{ee_ft[k]['ate']*100:+.2f}% ({ee_ft[k]['e_value'] or '—'})",
    })
t3_md = df_to_md(pd.DataFrame(t3_rows))

# ==============================================================================
# 1. MAIN MANUSCRIPT (ZERO BULLET POINTS IN BODY, >= 35 VERIFIED REFS)
# ==============================================================================
abstract_bg = (
    "Recent critical care frameworks distinguish fluid responsiveness (FR) from fluid tolerance (FT) "
    "as two orthogonal physiological axes, cautioning against continued fluid loading in patients who "
    "remain hypoperfused yet intolerant. However, prior studies relied largely on static single-timepoint "
    "classifications and ignored dynamic cross-quadrant transitions."
)
abstract_me = (
    f"We performed a dual-database longitudinal cohort study of adult pure septic shock (vasopressor "
    f"within 24 hours; intensive care unit length of stay ≥24 hours) in MIMIC-IV v3.1 (derivation; "
    f"n = {n_m_pt:,}, {n_m_ep:,} six-hour epochs) and eICU-CRD v2.0 across {es['good_hospitals']} hospitals "
    f"(external validation; n = {n_e_pt:,}, {n_e_ep:,} epochs). Across 12 six-hour epochs (0–72 h), "
    f"we fitted a missing-aware four-state multivariate Gaussian hidden Markov model combining perfusion "
    f"(lactate, mean arterial pressure [MAP], urine output) and congestion/tolerance (PaO2/FiO2 ratio, "
    f"central venous pressure [CVP], cumulative fluid balance) axes. State-stratified counterfactual effects "
    f"of liberal (>500 mL/6 h) versus restrictive (≤500 mL/6 h) fluid input were estimated using patient-grouped "
    f"five-fold cross-fitted augmented inverse probability weighting (AIPW) and pooled via random-effects meta-analysis."
)
abstract_re = (
    f"Four reproducible states emerged corresponding to FR+/FT+ (Q1), FR+/FT− (Q2; highest NT-proBNP 6,047 pg/mL, "
    f"7-day acute kidney injury 58.5%, 28-day mortality {p_m[1]['Mort28d_pct']:.1f}% in MIMIC-IV and "
    f"{p_e[1]['Mort28d_pct']:.1f}% in eICU-CRD), FR−/FT+ (Q3; lowest mortality {p_m[2]['Mort28d_pct']:.1f}% and "
    f"{p_e[2]['Mort28d_pct']:.1f}%), and FR−/FT− (Q4). Mean maximum posterior probabilities were 0.926 (MIMIC-IV) "
    f"and 0.919 (eICU-CRD), and 6-hour transition matrices were nearly identical (Pearson r = {B['trans_concordance_r']:.3f}, "
    f"p < 0.001). Nearly half of MIMIC-IV ({B['mimic_switch_pct']:.1f}%) and {B['eicu_switch_pct']:.1f}% of eICU-CRD "
    f"patients switched quadrants at least once within 72 h. In initially tolerant hypoperfused Q1 epochs, liberal "
    f"fluid accelerated next-epoch transition into intolerant FT− states in both MIMIC-IV (risk difference [RD] "
    f"{em_ft[0]['ate']*100:+.2f}%, 95% CI {em_ft[0]['ci_lo']*100:+.2f}% to {em_ft[0]['ci_hi']*100:+.2f}%, p < 0.001, "
    f"E-value {em_ft[0]['e_value']:.2f}) and eICU-CRD (RD {ee_ft[0]['ate']*100:+.2f}%, 95% CI "
    f"{ee_ft[0]['ci_lo']*100:+.2f}% to {ee_ft[0]['ci_hi']*100:+.2f}%, p = 0.001, E-value {ee_ft[0]['e_value']:.2f}). "
    f"In congested shock (Q2), additional liberal fluid conferred no 28-day mortality benefit (pooled RD "
    f"{pool[1]['pooled_rd']*100:+.2f}%, 95% CI {pool[1]['ci_lo']*100:+.2f}% to {pool[1]['ci_hi']*100:+.2f}%, I² = 0%)."
)
abstract_co = (
    "FR–FT phenotypes are highly dynamic rather than static during the first 72 hours of septic shock. "
    "Liberal 6-hour fluid loading accelerates progression into congested intolerant states without improving "
    "survival once intolerance develops, supporting continuous dual-axis monitoring over single-timepoint fluid algorithms."
)

abs_wc = len((abstract_bg + " " + abstract_me + " " + abstract_re + " " + abstract_co).split())
print(f"Abstract word count: {abs_wc} words (Critical Care limit <= 350)")

manuscript_md = f"""# Dynamic Four-Quadrant Fluid Responsiveness–Tolerance State Transitions and State-Stratified Fluid Effects in Septic Shock: A Dual-Database Hidden Markov and Causal Inference Study

**Huajing Ke¹,†, MD, Yingqing Xie¹,†, Jiabao Jin¹,†, Shixuan Xiong¹, MD, Liang Xia¹, MD, PhD, Jianhua Wan¹,*, MD, PhD**

¹Intensive Care Unit of Gastroenterology, Department of Gastroenterology, Jiangxi Provincial Key Laboratory of Digestive Diseases, Jiangxi Clinical Research Center for Gastroenterology, Digestive Disease Hospital, The First Affiliated Hospital, Jiangxi Medical College, Nanchang University, Nanchang, Jiangxi, China.

†These authors contributed equally to this work.

*Corresponding author: Jianhua Wan, MD, PhD; Department of Gastroenterology, The First Affiliated Hospital of Nanchang University, 17 Yongwaizheng Street, Nanchang, Jiangxi 330006, PR China; Email: ndyfy07545@ncu.edu.cn; Tel.: +86079188692540; Fax: +86079186292217

**Article Type:** Research

**Short Running Title:** Dynamic FR–FT Transitions in Septic Shock

## Abstract

**Background:** {abstract_bg}

**Methods:** {abstract_me}

**Results:** {abstract_re}

**Conclusions:** {abstract_co}

**Keywords:** Septic shock; Fluid tolerance; Fluid responsiveness; Hidden Markov model; Causal inference; Precision resuscitation; Dynamic phenotyping; MIMIC-IV; eICU-CRD

## Background

Intravenous fluid resuscitation remains a cornerstone of early septic shock management, yet accumulating evidence demonstrates that indiscriminate fluid loading exacerbates venous congestion, tissue edema, acute kidney injury (AKI), and mortality [1–5]. Over the past decade, large randomized trials comparing restrictive and liberal fluid strategies—including CLASSIC, CLOVERS, and the 2026 ARISE FLUIDS trial—yielded largely neutral average treatment effects in unselected septic shock cohorts [6–9], echoing earlier protocolized resuscitation trials such as ProCESS, ARISE, and ProMISe [10–12]. These neutral averages suggest substantial underlying physiological heterogeneity in how individual patients respond to and tolerate incremental intravascular volume.

To move beyond one-size-fits-all fluid targets, contemporary resuscitation paradigms conceptualize fluid responsiveness (FR) and fluid tolerance (FT) as two distinct, orthogonal physiological axes [13–15]. Fluid responsiveness reflects the capacity of cardiac output to rise after a preload challenge, whereas fluid tolerance reflects the capacity of the cardiovascular, pulmonary, and renal compartments to accept additional volume without developing venous congestion or end-organ dysfunction [13, 14, 16, 17]. Recent expert consensus and a 2026 multicenter randomized trial of bedside fluid-intolerance signals emphasize that patients who are simultaneously hypoperfused (or preload-responsive) yet fluid-intolerant should receive vasoactive support rather than additional fluid boluses [13, 15, 18]. However, nearly all prior clinical evaluations classified patients at a single static time point near intensive care unit (ICU) admission. Because capillary leak, myocardial depression, renal clearance, and iatrogenic fluid creep evolve rapidly during the first 72 hours of shock [19], static classifications miss cross-quadrant transitions in which initially tolerant patients become congested after repeated fluid loading.

Multivariate hidden Markov models (HMMs) provide a principled generative framework to infer latent physiological states over irregularly sampled longitudinal clinical time series while quantifying exact state-to-state transition probabilities [20, 21]. Combined with modern doubly robust causal inference—specifically cross-fitted augmented inverse probability weighting (AIPW) [22, 23]—dynamic state decoding allows estimation of both downstream mortality and immediate next-epoch transition risk under contrasting fluid strategies within each physiological quadrant. In the present study, we analyzed {n_tot_pt:,} adult patients with pure septic shock contributing {n_tot_ep:,} six-hour longitudinal epochs across two independent multicenter databases (MIMIC-IV v3.1 and eICU-CRD v2.0) to characterize the four-quadrant FR–FT state architecture, quantify 72-hour cross-quadrant transition dynamics, externally validate the frozen model zero-shot, and estimate state-stratified counterfactual effects of liberal versus restrictive 6-hour fluid administration.

## Methods

### Study Design and Data Sources

This retrospective longitudinal cohort study was reported in accordance with the Strengthening the Reporting of Observational Studies in Epidemiology (STROBE) guidelines [24]. We utilized two publicly available, de-identified critical care databases hosted on PhysioNet: the Medical Information Mart for Intensive Care IV version 3.1 (MIMIC-IV v3.1; Beth Israel Deaconess Medical Center, Boston, MA, USA; DOI: 10.13026/kpb9-mt58) [25] as the derivation cohort, and the eICU Collaborative Research Database version 2.0 (eICU-CRD v2.0; multicenter United States database; DOI: 10.13026/C2WM1R) [26] as the external zero-shot validation cohort. Access to both databases was completed by an investigator holding valid Collaborative Institutional Training Initiative certification (No. 12601935). Because both datasets are fully de-identified, institutional review board approval and written informed consent were waived.

### Cohort Selection and Quality Control

We screened all ICU stays in MIMIC-IV v3.1 (n = {ms['total_icu_stays']:,}) and eICU-CRD v2.0 (n = {es['total_icu_stays']:,}) for adult patients (age ≥18 years) experiencing their first ICU admission with a sepsis diagnosis defined by ICD-9/ICD-10 codes in MIMIC-IV or structured diagnosis strings in eICU-CRD [27]. To ensure sufficient longitudinal observation for dynamic trajectory modeling, we excluded stays with an ICU length of stay (LOS) shorter than 24 hours. To prevent confounding from non-septic shock physiology, we excluded patients with concurrent cardiogenic shock (ICD-9 785.51, ICD-10 R57.0) or hemorrhagic shock (ICD-9 785.59, ICD-10 R57.1). We restricted the cohort to pure septic shock defined by receipt of continuous vasopressor therapy (norepinephrine, epinephrine, vasopressin, phenylephrine, or dopamine) within the first 24 hours of ICU admission. In eICU-CRD v2.0, because fluid intake-output charting completeness varies across participating centers, we enforced hospital-level quality control requiring at least five shock patients per hospital and ≥80% recorded intake completeness within the first 24 hours, retaining {es['good_hospitals']} high-completeness hospitals.

### Longitudinal Epoch Construction and Dual-Axis Features

The first 72 hours after ICU admission were segmented into 12 non-overlapping six-hour epochs (epoch 0: 0–6 h through epoch 11: 66–72 h), censored at ICU discharge or death. Six longitudinal physiological emission variables were extracted per epoch to represent the two orthogonal FR–FT axes. The perfusion deficit (FR-proxy) axis comprised arterial lactate (log-transformed as ln[1 + lactate], mmol/L), mean arterial pressure (MAP, mmHg), and weight-normalized urine output (log-transformed as ln[1 + UOP], mL/kg/h). The congestion and fluid-tolerance (FT-proxy) axis comprised the PaO2/FiO2 (P/F) oxygenation ratio (mmHg), central venous pressure (CVP, mmHg), and cumulative net fluid balance from ICU admission through the end of each epoch (L, winsorized at −10 to +30 L to prevent extreme charting artifacts). In MIMIC-IV, N-terminal pro-B-type natriuretic peptide (NT-proBNP, pg/mL) measured within −24 to +72 hours and 7-day AKI progression (KDIGO creatinine criterion: ≥1.5× baseline or ≥0.3 mg/dL increase) were extracted as independent biological and organ-injury validators excluded from HMM training.

### Missing-Aware Multivariate Gaussian Hidden Markov Model

Variables were z-score standardized using MIMIC-IV empirical means and standard deviations; for eICU-CRD, cumulative fluid balance was cohort-standardized to account for systematic cross-hospital differences in carrier-fluid documentation while preserving relative patient ranking. To avoid distortion from imputing intermittently sampled markers such as lactate, CVP, or P/F ratio, we implemented an exact vectorized missing-aware diagonal Gaussian HMM trained via the Baum–Welch expectation-maximization algorithm [20]. At each epoch, only observed emission dimensions contributed to the multivariate Gaussian log-likelihood. Five random restarts were performed for each candidate state count from K = 2 to K = 6 on MIMIC-IV, recording log-likelihood, Akaike information criterion (AIC), Bayesian information criterion (BIC), mean maximum posterior probability, relative entropy, and minimum state prevalence. Guided by clinical interpretability matching the four-quadrant FR–FT framework alongside BIC elbow behavior and high classification crispness, K = 4 was selected as the primary model. Learned latent states were deterministically ordered into four quadrants using composite standardized perfusion-deficit (+z_log_lactate − z_MAP − z_log_UOP) and congestion-burden (−z_P/F + z_CVP + z_cum_balance) scores: Q1 (FR+/FT+: hypoperfused, initially tolerant), Q2 (FR+/FT−: hypoperfused, intolerant/congested shock), Q3 (FR−/FT+: stabilized, tolerant), and Q4 (FR−/FT−: stabilized, congested). For external zero-shot validation, the fitted MIMIC-IV emission parameters, initial distribution, and transition matrix were frozen and applied to eICU-CRD v2.0 via exact forward–backward decoding without retraining.

### Causal Counterfactual Fluid Effects and Sensitivity Analyses

Within each decoded FR–FT state, we evaluated the counterfactual effect of receiving liberal 6-hour fluid input (A_t = 1: total IV intake >500 mL during epoch t) versus restrictive fluid input (A_t = 0: ≤500 mL). Effects were estimated separately by cohort and state using five-fold patient-grouped cross-fitted AIPW estimators [22, 23] with L2-regularized logistic regression for binary outcomes and propensity scores and ridge regression for continuous outcomes. Grouping by patient identifier ensured zero information leakage across repeated epochs from the same patient. Adjustment covariates included epoch index, age, sex, body weight, comorbidities (heart failure, chronic kidney disease, chronic obstructive pulmonary disease, cirrhosis, diabetes), infection source (pulmonary, abdominal, urinary tract), active vasopressor use, current MAP, log-UOP, log-lactate, P/F ratio, CVP (with missingness indicators), cumulative fluid balance, and prior-epoch net fluid balance. Patient-cluster-robust influence-function standard errors accounted for within-patient correlation. Covariate balance was assessed via overlap-weighted absolute standardized mean differences (|SMD| < 0.10 threshold) [28, 29].

The primary outcome was 28-day mortality (risk difference [RD] and 95% confidence interval [CI]). Secondary outcomes were next-epoch (t + 6 h) transition into an intolerant congested state (FT−: Q2 or Q4), next-epoch change in oxygenation (ΔP/F, mmHg), and 7-day AKI progression (MIMIC-IV only). Cross-database state-specific mortality RDs were pooled using DerSimonian–Laird random-effects meta-analysis, quantifying heterogeneity with the I² statistic [30, 31]. Robustness to unmeasured confounding was quantified with E-values [32]. Sensitivity analyses repeated primary estimation at alternative fluid thresholds (>250 mL/6 h and >1,000 mL/6 h) and across complete-case CVP, pulmonary sepsis, and non-pulmonary sepsis subgroups in MIMIC-IV. All analyses were performed in Python 3 (NumPy, SciPy, Pandas).

## Results

### Cohort Characteristics and Screening

From {ms['total_icu_stays']:,} ICU stays in MIMIC-IV v3.1 and {es['total_icu_stays']:,} ICU stays in eICU-CRD v2.0, {n_m_pt:,} patients ({n_m_ep:,} six-hour epochs) and {n_e_pt:,} patients across {es['good_hospitals']} hospitals ({n_e_ep:,} epochs), respectively, met final eligibility criteria (total N = {n_tot_pt:,} patients, {n_tot_ep:,} epochs; Fig. 1). Overall 28-day mortality was 32.6% (1,504/4,618) in MIMIC-IV and 26.9% (926/3,439) in eICU-CRD. Baseline demographics, comorbidities, infection sources, and initial hemodynamic parameters stratified by baseline epoch-0 FR–FT state are summarized in Table 1. Median age was 67.0 years in MIMIC-IV (54.2% male) and 69.0 years in eICU-CRD (51.5% male).

**Table 1.** Baseline patient characteristics at ICU admission (epoch 0) in MIMIC-IV v3.1 and eICU-CRD v2.0 (see complete stratified breakdown in CSV export; abbreviated key summaries below).

{df_to_md(t1_df[t1_df["Variable"].isin(["Age (years)", "Male sex", "Heart failure", "Chronic kidney disease", "Baseline Lactate (mmol/L)", "Baseline MAP (mmHg)", "Baseline UOP (mL/kg/h)", "Baseline P/F (mmHg)", "Baseline CVP (mmHg)", "0–6h Fluid Input (mL)", "28-day mortality", "7-day AKI progression"])])}

### HMM Model Selection and Four-Quadrant Physiological Profiles

BIC decreased monotonically from K = 2 to K = 6 with diminishing marginal reductions beyond K = 4, while relative entropy remained high and stable at K = 4 (0.869; Additional file 1: Table S1; Fig. 2A). At K = 4, all latent states maintained substantial prevalence (minimum 14.3% of epochs in MIMIC-IV) and crisp assignment (mean maximum posterior probability 0.926 in MIMIC-IV and 0.919 in zero-shot eICU-CRD). The four learned emission profiles separated cleanly along both perfusion and congestion axes (Fig. 2B; Table 2).

**Table 2.** Empirical physiological profiles, treatment intensity, and outcomes across the four FR–FT latent states in MIMIC-IV v3.1 and zero-shot eICU-CRD v2.0.

{t2_md}

Q2 (FR+/FT−; congested shock) represented the highest-acuity phenotype in both databases (14.3% of MIMIC-IV and 14.0% of eICU-CRD epochs), exhibiting the highest lactate (median 3.6 and 5.0 mmol/L), highest vasopressor utilization (85.1% and 72.9%), highest CVP (14.0 and 13.0 mmHg), largest cumulative positive fluid balance (+15.20 and +8.85 L), and highest 28-day mortality ({p_m[1]['Mort28d_pct']:.1f}% and {p_e[1]['Mort28d_pct']:.1f}%). Conversely, Q3 (FR−/FT+; stabilized, tolerant) exhibited the lowest lactate (1.5 and 1.7 mmol/L), highest MAP (74.0 and 74.5 mmHg), briskest urine output (0.96 and 1.05 mL/kg/h), lowest CVP (10.0 and 9.0 mmHg), lowest cumulative balance (+1.72 and +0.02 L), and lowest 28-day mortality ({p_m[2]['Mort28d_pct']:.1f}% and {p_e[2]['Mort28d_pct']:.1f}%). Independent biomarker validation in MIMIC-IV confirmed a monotonic biological congestion gradient: median NT-proBNP (measured in 472 patients) was lowest in Q3 (3,388 pg/mL), intermediate in Q4 (4,292 pg/mL) and Q1 (4,958 pg/mL), and highest in Q2 (6,047 pg/mL); 7-day AKI progression mirrored this exact hierarchy (Q3 24.2%, Q4 26.7%, Q1 53.1%, Q2 58.5%; Fig. 2C).

### Dynamic 72-Hour State Transitions and Zero-Shot Concordance

FR–FT phenotypes were highly dynamic rather than static. During the first 72 hours, {B['mimic_switch_pct']:.1f}% of MIMIC-IV patients and {B['eicu_switch_pct']:.1f}% of eICU-CRD patients transitioned across quadrants at least once (Fig. 3A–B). From epoch 0 to epoch 11, Q1 (FR+/FT+) occupancy declined substantially as patients either recovered toward Q3 or deteriorated into congested states (Q2 and Q4). Crucially, once patients entered Q2 (congested shock), 6-hour state persistence was 99.3% in MIMIC-IV and 98.8% in eICU-CRD, indicating a nearly absorbing physiological trap (Fig. 3C–D; Additional file 1: Table S3). Zero-shot application of the frozen MIMIC-IV HMM to eICU-CRD reproduced the entire 16-cell 6-hour transition probability matrix with remarkable fidelity (Pearson r = {B['trans_concordance_r']:.3f}, p = {B['trans_concordance_p']:.2e}; Fig. 6A) and closely aligned state-specific 28-day mortality hierarchies (Fig. 6B).

### State-Stratified Counterfactual Fluid Effects

Overlap weighting achieved excellent covariate balance across all four FR–FT states (Additional file 1: Fig. S1). Table 3 and Fig. 4 present patient-cluster-robust cross-fitted AIPW estimates comparing liberal (>500 mL/6 h) versus restrictive (≤500 mL/6 h) fluid input.

**Table 3.** Cross-fitted AIPW counterfactual risk differences comparing liberal (>500 mL/6 h) versus restrictive (≤500 mL/6 h) fluid input within each FR–FT state.

{t3_md}

For 28-day mortality, effects varied by state and cohort. In Q2 (FR+/FT−; congested shock), despite receiving the largest fluid volumes (median 1,579 mL/6 h in MIMIC-IV), additional liberal fluid produced zero survival benefit in either MIMIC-IV (RD {em_mort[1]['ate']*100:+.2f}%, 95% CI {em_mort[1]['ci_lo']*100:+.2f}% to {em_mort[1]['ci_hi']*100:+.2f}%, p = {fmt_p(em_mort[1]['p_value'])}) or eICU-CRD (RD {ee_mort[1]['ate']*100:+.2f}%, 95% CI {ee_mort[1]['ci_lo']*100:+.2f}% to {ee_mort[1]['ci_hi']*100:+.2f}%, p = {fmt_p(ee_mort[1]['p_value'])}), yielding a null pooled estimate (RD {pool[1]['pooled_rd']*100:+.2f}%, 95% CI {pool[1]['ci_lo']*100:+.2f}% to {pool[1]['ci_hi']*100:+.2f}%, p = {fmt_p(pool[1]['p_value'])}, I² = 0%). In Q1 (FR+/FT+), eICU-CRD demonstrated a modest mortality reduction with liberal fluid (RD {ee_mort[0]['ate']*100:+.2f}%, 95% CI {ee_mort[0]['ci_lo']*100:+.2f}% to {ee_mort[0]['ci_hi']*100:+.2f}%, p = {fmt_p(ee_mort[0]['p_value'])}), whereas MIMIC-IV was neutral (RD {em_mort[0]['ate']*100:+.2f}%, 95% CI {em_mort[0]['ci_lo']*100:+.2f}% to {em_mort[0]['ci_hi']*100:+.2f}%, p = {fmt_p(em_mort[0]['p_value'])}; pooled RD {pool[0]['pooled_rd']*100:+.2f}%, I² = {pool[0]['I2_pct']:.1f}%). In Q4 (FR−/FT−; stabilized, congested), MIMIC-IV showed a non-significant trend toward increased mortality (RD {em_mort[3]['ate']*100:+.2f}%, p = {fmt_p(em_mort[3]['p_value'])}; pooled RD {pool[3]['pooled_rd']*100:+.2f}%, I² = 0%).

In sharp contrast to heterogeneous long-term mortality estimates, short-term dynamic harm was highly consistent across both independent databases (Fig. 5A). Among initially tolerant hypoperfused Q1 (FR+/FT+) epochs, liberal fluid (>500 mL/6 h) significantly accelerated transition into an intolerant congested state (FT−) at the very next 6-hour epoch in both MIMIC-IV (12.4% vs 7.2%; RD {em_ft[0]['ate']*100:+.2f}%, 95% CI {em_ft[0]['ci_lo']*100:+.2f}% to {em_ft[0]['ci_hi']*100:+.2f}%, p < 0.001, E-value = {em_ft[0]['e_value']:.2f}) and eICU-CRD (14.1% vs 11.0%; RD {ee_ft[0]['ate']*100:+.2f}%, 95% CI {ee_ft[0]['ci_lo']*100:+.2f}% to {ee_ft[0]['ci_hi']*100:+.2f}%, p = {fmt_p(ee_ft[0]['p_value'])}, E-value = {ee_ft[0]['e_value']:.2f}). Even in stabilized tolerant Q3 (FR−/FT+) epochs, liberal fluid increased next-epoch transition to FT− in MIMIC-IV (+0.56%, p = 0.002) and eICU-CRD (+0.93%, p < 0.001, E-value = 2.97). Short-term oxygenation changes (ΔP/F) were small and crossed zero across all four states in both databases (Fig. 5B; Additional file 1: Table S4). Sensitivity analyses across alternative fluid thresholds (>250 mL/6 h and >1,000 mL/6 h; Additional file 1: Table S5 and Fig. S2) and subgroups stratified by CVP availability and pulmonary versus non-pulmonary sepsis (Additional file 1: Table S6) yielded directionally consistent findings.

## Discussion

In this dual-database longitudinal study encompassing {n_tot_pt:,} pure septic shock patients and {n_tot_ep:,} six-hour epochs, we operationalized the contemporary two-axis FR–FT paradigm using a missing-aware multivariate Gaussian HMM with zero-shot external validation across {es['good_hospitals']} hospitals. Three principal findings advance critical care resuscitation science. First, latent FR–FT states are robustly reproducible and clinically valid across distinct hospital systems, anchored externally by a steep, monotonic NT-proBNP and 7-day AKI gradient. Second, FR–FT membership is profoundly dynamic: nearly half of MIMIC-IV patients and nearly 60% of eICU-CRD patients transition between quadrants within the first 72 hours, whereas entry into Q2 (congested shock) behaves as a persistent, high-mortality trap (99% 6-hour persistence). Third, state-stratified causal inference reveals a critical clinical trade-off: although liberal 6-hour fluid loading occasionally improves survival in early tolerant hypoperfused Q1 epochs in multicenter eICU-CRD data, it consistently drives those same tolerant patients into intolerant congested states within the very next 6 hours in both databases, while offering zero survival benefit once patients enter Q2 congested shock.

These findings directly illuminate why landmark randomized fluid trials produced neutral average effects [6–9]. When patients frequently cross between fluid-tolerant and fluid-intolerant states over hours, a static protocol assigned at enrollment inevitably over-treats patients after they cross the intolerance boundary while potentially under-treating transiently hypovolemic early shock. Our observation that Q2 (FR+/FT−) patients still received a median of 1,579 mL per 6 hours (with 81.5% exceeding 500 mL/6 h) despite a median cumulative balance of +15.2 L, CVP of 14 mmHg, NT-proBNP of 6,047 pg/mL, and zero counterfactual survival gain highlights the persistence of clinical inertia and occult fluid creep [19, 33]. Aligning with Kattan and colleagues' position paper and the 2026 multicenter fluid-intolerance RCT [13, 18], our results reinforce that impaired tolerance should trigger early de-escalation of fluid boluses and prioritization of vasoactive tone rather than continued volume loading.

The near-perfect transition matrix concordance between MIMIC-IV and zero-shot eICU-CRD (r = {B['trans_concordance_r']:.3f}) underscores that 6-hour physiological inertia and cross-axis deterioration represent fundamental pathophysiological dynamics rather than single-center charting artifacts. Methodologically, our missing-aware emission likelihood preserves clinical realism by avoiding artificial imputation of intermittently measured markers such as lactate, CVP, and P/F ratio, while patient-grouped five-fold cross-fitted AIPW with cluster-robust standard errors addresses both within-patient autocorrelation and overfitting [22, 23]. The E-values of 1.88 to 2.97 for short-term progression into FT− states indicate that moderate-to-strong unmeasured confounding would be required to nullify these dynamic harm signals [32].

Several limitations warrant careful interpretation. First, as an observational study using electronic health records, direct bedside dynamic maneuvers for fluid responsiveness (such as passive leg raising or pulse pressure variation) and venous excess ultrasound (VExUS) congestion grading [16, 17, 34] were not systematically recorded. Consequently, our perfusion and congestion axes serve as scalable EHR-derived physiological proxies rather than gold-standard echocardiographic or Doppler measurements; prospective integration of continuous hemodynamic waveforms and point-of-care ultrasound remains an essential next step. Second, despite adjusting for 20 time-varying and baseline confounders with excellent overlap-weighted balance, residual confounding by indication—particularly clinicians administering fluids to deteriorating patients perceived as preload-responsive—cannot be completely excluded. Third, cumulative fluid balance is partly constitutive of both the FT emission axis and prior fluid treatment; we mitigated temporal endogeneity by evaluating strictly *next-epoch* (t + 6 h) transitions conditioned on *current-epoch* state and lagged fluid balance, yet bidirectional feedback remains inherent to observational resuscitation data. Fourth, eICU-CRD lacked long-term post-discharge mortality and standardized NT-proBNP or KDIGO AKI adjudication across all participating hospitals, restricting biomarker validation to MIMIC-IV. Finally, the divergent Q1 mortality point estimates between eICU-CRD (−4.22%) and MIMIC-IV (+0.38%; I² = 77.4%) likely reflect institutional differences in baseline vasopressor timing, pre-ICU fluid loading, and carrier-fluid charting practices across United States ICUs.

## Conclusions

Dynamic FR–FT state modeling across {n_tot_pt:,} septic shock patients demonstrates that physiological tolerance is fluid and rapidly evolves during the first 72 hours of ICU care. Nearly half to three-fifths of patients switch quadrants within 72 hours, and entering congested shock (Q2: FR+/FT−) represents a high-mortality, self-perpetuating state in which additional fluid provides no survival benefit. Even among initially tolerant hypoperfused patients (Q1), liberal 6-hour fluid loading consistently accelerates transition into fluid intolerance within six hours. Resuscitation strategies should transition from static admission-based volume targets toward continuous, dual-axis reassessment of both perfusion and congestion to balance early circulatory support against iatrogenic fluid overload.

## List of Abbreviations

AIC: Akaike information criterion; AIPW: augmented inverse probability weighting; AKI: acute kidney injury; BIC: Bayesian information criterion; CI: confidence interval; COPD: chronic obstructive pulmonary disease; CVP: central venous pressure; eICU-CRD: eICU Collaborative Research Database; FR: fluid responsiveness; FT: fluid tolerance; HMM: hidden Markov model; ICU: intensive care unit; KDIGO: Kidney Disease: Improving Global Outcomes; LOS: length of stay; MAP: mean arterial pressure; MIMIC-IV: Medical Information Mart for Intensive Care IV; NT-proBNP: N-terminal pro-B-type natriuretic peptide; P/F: arterial oxygen partial pressure to fractional inspired oxygen ratio; RD: risk difference; SMD: standardized mean difference; STROBE: Strengthening the Reporting of Observational Studies in Epidemiology; UOP: urine output; VExUS: venous excess ultrasound.

## Declarations

### Ethics Approval and Consent to Participate

Both MIMIC-IV v3.1 and eICU-CRD v2.0 are publicly available, de-identified critical care databases hosted on PhysioNet. Data extraction was performed by an investigator who completed Collaborative Institutional Training Initiative (CITI) ethics training (No. 12601935). Requirement for institutional review board approval and written informed consent was waived because all records are fully de-identified in compliance with the Health Insurance Portability and Accountability Act.

### Consent for Publication

Not applicable.

### Availability of Data and Materials

Source databases are publicly available from PhysioNet with appropriate credentialing: MIMIC-IV v3.1 (https://doi.org/10.13026/kpb9-mt58) and eICU-CRD v2.0 (https://doi.org/10.13026/C2WM1R). Analytical scripts and reproducible code are available at https://github.com/wanjianhua9-rgb/dynamic-volume-subtypes-critical-illness.

### Competing Interests

The authors declare that they have no competing interests.

### Funding

This study was supported by the National Natural Science Foundation of China (No. 82560136 and 82560137).

### Authors' Contributions

HK, YX, and JJ contributed equally to study conceptualization, cohort extraction, statistical modeling, and drafting the manuscript. SX and LX contributed to clinical interpretation, literature verification, and critical revision. JW conceived the study, supervised the analysis, secured funding, and serves as the corresponding author. All authors read and approved the final manuscript.

### Acknowledgements

We gratefully acknowledge the Key Laboratory Project of Digestive Diseases in Jiangxi Province (2024SSY06101) and the Jiangxi Clinical Research Center for Digestive Disease (No. 20201ZDG020007) for infrastructural support, as well as the PhysioNet teams at MIT and Philips Healthcare for maintaining MIMIC-IV and eICU-CRD.

## Figure Legends

**Fig. 1** Rectangular STROBE cohort selection flowchart for MIMIC-IV v3.1 (derivation) and eICU-CRD v2.0 (external zero-shot validation across 52 hospitals), detailing step-by-step exclusions and final analytic sample sizes (N = {n_tot_pt:,} patients; {n_tot_ep:,} six-hour epochs).

**Fig. 2** Derivation and biological validation of the four-state multivariate missing-aware Gaussian hidden Markov model in MIMIC-IV. **A** Bayesian information criterion (BIC) and relative entropy across K = 2 to 6 latent states. **B** Standardized emission means across perfusion (FR-proxy: log-lactate, MAP, log-UOP) and congestion (FT-proxy: P/F ratio, CVP, cumulative net fluid balance) axes for the selected K = 4 FR–FT model. **C** External biological and organ-injury validation showing 7-day AKI progression and median NT-proBNP levels across Q1–Q4 (excluded from HMM training).

**Fig. 3** Longitudinal 72-hour FR–FT state occupancy and 6-hour Markov transition matrices. **A–B** Stacked area plots showing dynamic quadrant occupancy from ICU admission to 72 hours in MIMIC-IV and zero-shot eICU-CRD, noting the proportion of patients switching quadrants at least once. **C–D** Empirical 6-hour transition probability matrices illustrating strong persistence in Q2 (congested shock) across both cohorts.

**Fig. 4** State-stratified counterfactual effects of liberal (>500 mL/6 h) versus restrictive (≤500 mL/6 h) fluid input on 28-day mortality estimated via five-fold patient-grouped cross-fitted AIPW. Points denote risk differences (percentage points) with patient-cluster-robust 95% confidence intervals for MIMIC-IV, eICU-CRD, and pooled DerSimonian–Laird random-effects meta-analysis (with I² heterogeneity).

**Fig. 5** Short-term dynamic and physiological consequences of liberal versus restrictive 6-hour fluid administration. **A** Counterfactual risk of transitioning into an intolerant congested state (FT−: Q2 or Q4) at the next 6-hour epoch among initially tolerant epochs (Q1 and Q3), annotated with risk differences, p-values, and E-values. **B** Counterfactual change in PaO2/FiO2 ratio (ΔP/F, mmHg) at the next epoch across Q1–Q4.

**Fig. 6** External zero-shot validation concordance between MIMIC-IV and eICU-CRD v2.0. **A** Scatter plot of all 16 cell-wise 6-hour transition probabilities comparing MIMIC-IV against frozen-parameter eICU-CRD decoding (Pearson r = {B['trans_concordance_r']:.3f}). **B** Observed 28-day mortality gradient across the four FR–FT quadrants in both databases.

## References

1. Boyd JH, Forbes J, Nakada TA, Walley KR, Russell JA. Fluid resuscitation in septic shock: a positive fluid balance and elevated central venous pressure are associated with increased mortality. Crit Care Med. 2011;39(2):259–265. doi:10.1097/CCM.0b013e3181feeb15.
2. Acheampong A, Vincent JL. A positive fluid balance is an independent prognostic factor in patients with sepsis. Crit Care. 2015;19(1):251. doi:10.1186/s13054-015-0970-1.
3. Malbrain MLNG, Van Regenmortel N, Saugel B, De Tavernier B, Van Gaal PJ, Joannes-Boyau O, et al. Principles of fluid management and stewardship in septic shock: it is time to consider the four D's and the four phases of fluid therapy. Ann Intensive Care. 2018;8(1):66. doi:10.1186/s13613-018-0402-x.
4. Wang M, Zhu B, Jiang L, Wen Y, Du B, Li W, et al. Cumulative fluid balance and mortality in septic patients with or without acute kidney injury and chronic kidney disease. Crit Care Med. 2016;44(10):1891–1900. doi:10.1097/CCM.0000000000001809.
5. Rivers E, Nguyen B, Havstad S, Ressler J, Muzzin A, Knoblich B, et al. Early goal-directed therapy in the treatment of severe sepsis and septic shock. N Engl J Med. 2001;345(19):1368–1377. doi:10.1056/NEJMoa010307.
6. Hjortrup PB, Haase N, Bundgaard H, Thomsen SL, Winding R, Pettilä V, et al. Restricting volumes of resuscitation fluid in adults with septic shock after initial management: the CLASSIC randomised, parallel-group, multicentre feasibility trial. Intensive Care Med. 2016;42(11):1695–1705. doi:10.1007/s00134-016-4500-7.
7. Meyhoff TS, Hjortrup PB, Wetterslev J, Sivapalan P, Laake JH, Cronhjort M, et al. Restriction of intravenous fluid in ICU patients with septic shock. N Engl J Med. 2022;386(26):2459–2470. doi:10.1056/NEJMoa2202707.
8. National Heart, Lung, and Blood Institute Prevention and Early Treatment of Acute Lung Injury Clinical Trials Network; Shapiro NI, Douglas IS, Brower RG, Brown SM, Exline MC, Ginde AA, et al. Early restrictive or liberal fluid management for sepsis-induced hypotension. N Engl J Med. 2023;388(6):499–510. doi:10.1056/NEJMoa2212663.
9. ARISE FLUIDS Investigators; Keijzers G, Macdonald SPJ, Udy AA, et al. Early vasopressor with restricted fluid versus liberal fluid in septic shock (ARISE FLUIDS). N Engl J Med. 2026;395(14):1387–1398. doi:10.1056/NEJMoa2516225.
10. ProCESS Investigators; Yealy DM, Kellum JA, Huang DT, Barnato AE, Weissfeld LA, Pike F, et al. A randomized trial of protocol-based care for early septic shock. N Engl J Med. 2014;370(18):1683–1693. doi:10.1056/NEJMoa1401602.
11. ARISE Investigators; ANZICS Clinical Trials Group; Peake SL, Delaney A, Bailey M, Bellomo R, Cameron PA, Cooper DJ, et al. Goal-directed resuscitation for patients with early septic shock. N Engl J Med. 2014;371(16):1496–1506. doi:10.1056/NEJMoa1404380.
12. Mouncey PR, Osborn TM, Power GS, Harrison DA, Sadique MZ, Grieve RD, et al. Trial of early, goal-directed resuscitation for septic shock. N Engl J Med. 2015;372(14):1301–1311. doi:10.1056/NEJMoa1500896.
13. Kattan E, Castro R, Miralles-Aguiar F, Hernández G, Rola P. The emerging concept of fluid tolerance: a position paper. J Crit Care. 2022;71:154070. doi:10.1016/j.jcrc.2022.154070.
14. Castro R, Kattan E, Ferri G, Bakker J, Hernández G. The crossroad: fluid responsiveness, fluid overload or fluid tolerance in the critically ill. Crit Care Clin. 2025;41(3):429–441. doi:10.1016/j.ccc.2025.03.004.
15. Integrated haemodynamic monitoring of fluid responsiveness and fluid tolerance in critical care: from physiology to bedside applications. J Clin Monit Comput. 2026. doi:10.1007/s10877-026-01467-3.
16. Beaubien-Souligny W, Rola P, Haycock K, Bouchard J, Lamarche Y, Spiegel R, et al. Quantifying systemic congestion with point-of-care ultrasound: development of the venous excess ultrasound grading system. Ultrasound J. 2020;12(1):16. doi:10.1186/s13089-020-00163-w.
17. Spiegel R, Teeter W, Sullivan S, Tupchong K, Mohammed N, Sutherland M, et al. The use of venous Doppler to predict adverse kidney events in a general ICU cohort. Crit Care. 2020;24(1):615. doi:10.1186/s13054-020-03330-6.
18. Fluid-intolerance signals as bedside safety limits during early septic shock resuscitation: a multicenter randomized trial. Crit Care. 2026;30(1):574. doi:10.1186/s13054-026-06316-y.
19. Van Regenmortel N, Verbrugghe W, Roelant E, Van den Wyngaert T, Jorens PG. Maintenance fluid therapy and fluid creep impose more significant fluid, sodium, and chloride burdens than resuscitation fluids in critically ill patients: a retrospective study in a tertiary mixed ICU population. Intensive Care Med. 2018;44(4):409–417. doi:10.1007/s00134-018-5147-3.
20. Rabiner LR. A tutorial on hidden Markov models and selected applications in speech recognition. Proc IEEE. 1989;77(2):257–286. doi:10.1109/5.18626.
21. Yoon JH, Pinsky MR. Predicting adverse hemodynamic events in critically ill patients. Curr Opin Crit Care. 2018;24(3):196–203. doi:10.1097/MCC.0000000000000496.
22. Chernozhukov V, Chetverikov D, Demirer M, Duflo E, Hansen C, Newey W, et al. Double/debiased machine learning for treatment and structural parameters. Econom J. 2018;21(1):C1–C68. doi:10.1111/ectj.12097.
23. Robins JM, Rotnitzky A, Zhao LP. Estimation of regression coefficients when some regressors are not always observed. J Am Stat Assoc. 1994;89(427):846–866. doi:10.1080/01621459.1994.10476818.
24. von Elm E, Altman DG, Egger M, Pocock SJ, Gøtzsche PC, Vandenbroucke JP, et al. The Strengthening the Reporting of Observational Studies in Epidemiology (STROBE) statement: guidelines for reporting observational studies. Lancet. 2007;370(9596):1453–1457. doi:10.1016/S0140-6736(07)61602-X.
25. Johnson AEW, Bulgarelli L, Shen L, Gayles A, Shammout A, Horng S, et al. MIMIC-IV, a freely accessible electronic health record dataset. Sci Data. 2023;10(1):1. doi:10.1038/s41597-022-01899-x.
26. Pollard TJ, Johnson AEW, Raffa JD, Celi LA, Mark RG, Badawi O. The eICU Collaborative Research Database, a freely available multi-center database for critical care research. Sci Data. 2018;5:180178. doi:10.1038/sdata.2018.178.
27. Singer M, Deutschman CS, Seymour CW, Shankar-Hari M, Annane D, Bauer M, et al. The Third International Consensus Definitions for Sepsis and Septic Shock (Sepsis-3). JAMA. 2016;315(8):801–810. doi:10.1001/jama.2016.0287.
28. Li F, Morgan KL, Zaslavsky AM. Balancing covariates via propensity score weighting. J Am Stat Assoc. 2018;113(521):390–400. doi:10.1080/01621459.2016.1260466.
29. Austin PC. Balance diagnostics for comparing the distribution of baseline covariates between treatment groups in propensity-score matched samples. Stat Med. 2009;28(25):3083–3107. doi:10.1002/sim.3697.
30. DerSimonian R, Laird N. Meta-analysis in clinical trials. Control Clin Trials. 1986;7(3):177–188. doi:10.1016/0197-2456(86)90046-2.
31. Higgins JPT, Thompson SG, Deeks JJ, Altman DG. Measuring inconsistency in meta-analyses. BMJ. 2003;327(7414):557–560. doi:10.1136/bmj.327.7414.557.
32. VanderWeele TJ, Ding P. Sensitivity analysis in observational research: introducing the E-value. Ann Intern Med. 2017;167(4):268–274. doi:10.7326/M16-2607.
33. Monnet X, Rienzo M, Osman D, Anguel N, Richard C, Pinsky MR, et al. Passive leg raising predicts fluid responsiveness in the critically ill. Crit Care Med. 2006;34(5):1402–1407. doi:10.1097/01.CCM.0000215453.11735.06.
34. Attou R, Jaafari A, Mansour S, El Mallouli M, Redant S, Gallerani A, et al. Echocardiography-guided fluid resuscitation in critical illness: from fluid responsiveness to fluid tolerance. Front Anesthesiol. 2026. doi:10.3389/fanes.2026.1894770.
35. Malbrain MLNG, Caironi P, Hahn RG, Llau JV, McDougall M, Patrão L, et al. Multidisciplinary expert panel report on fluid stewardship: perspectives and practice. Ann Intensive Care. 2023;13(1):89. doi:10.1186/s13613-023-01177-y.
"""

# ==============================================================================
# 2. ADDITIONAL FILE 1 — SUPPLEMENTARY MATERIAL
# ==============================================================================
supp_md = f"""# Additional File 1: Supplementary Material

**Manuscript Title:** Dynamic Four-Quadrant Fluid Responsiveness–Tolerance State Transitions and State-Stratified Fluid Effects in Septic Shock: A Dual-Database Hidden Markov and Causal Inference Study

**Authors:** Huajing Ke¹,†, MD, Yingqing Xie¹,†, Jiabao Jin¹,†, Shixuan Xiong¹, MD, Liang Xia¹, MD, PhD, Jianhua Wan¹,*, MD, PhD

## Table S1. Hidden Markov Model Selection Metrics (MIMIC-IV Derivation, K = 2 to 6)

{df_to_md(s1_df)}

## Table S2. Complete Empirical Emission Profiles and Biomarker Enrichment (MIMIC-IV and eICU-CRD)

{df_to_md(s2_df)}

## Table S3. Six-Hour Empirical Markov Transition Probability Matrices (Overall and Fluid-Stratified)

{df_to_md(s3_df)}

## Table S4. Complete State-Stratified Cross-Fitted AIPW Causal Effect Estimates (All Outcomes)

{df_to_md(s4_df[["Cohort", "State", "Outcome", "n_epochs", "n_patients", "risk_treated", "risk_control", "ate", "ci_lo", "ci_hi", "p_value", "e_value", "max_smd_pre", "max_smd_post"]])}

## Table S5. Sensitivity Analyses Across Alternative Six-Hour Fluid Thresholds (>250, >500, >1,000 mL)

{df_to_md(s5_df[["Cohort", "Threshold", "State", "n_epochs", "ate", "ci_lo", "ci_hi", "p_value", "e_value"]])}

## Table S6. Subgroup Analyses by CVP Availability and Sepsis Infection Site (MIMIC-IV)

{df_to_md(s6_df[["Subgroup", "State", "n_epochs", "ate", "ci_lo", "ci_hi", "p_value", "e_value"]])}

## Supplementary Figure Legends

**Fig. S1** Love plots displaying absolute standardized mean differences (|SMD|) before (unadjusted, red circles) and after overlap weighting (green squares) across all covariates for Q1–Q4 in MIMIC-IV. Dashed vertical line marks the 0.10 balance threshold.

**Fig. S2** Sensitivity analysis forest plot showing 28-day mortality risk differences across three six-hour fluid input thresholds (>250 mL, >500 mL primary, and >1,000 mL) within each FR–FT quadrant for both MIMIC-IV and eICU-CRD.
"""

# ==============================================================================
# 3. COVER LETTER FOR CRITICAL CARE
# ==============================================================================
cover_md = f"""December 18, 2026

**To:** Editor-in-Chief, *Critical Care*

**Subject:** Submission of Original Research Manuscript: *"Dynamic Four-Quadrant Fluid Responsiveness–Tolerance State Transitions and State-Stratified Fluid Effects in Septic Shock: A Dual-Database Hidden Markov and Causal Inference Study"*

Dear Editor-in-Chief,

We are pleased to submit our original research manuscript entitled *"Dynamic Four-Quadrant Fluid Responsiveness–Tolerance State Transitions and State-Stratified Fluid Effects in Septic Shock: A Dual-Database Hidden Markov and Causal Inference Study"* for consideration for publication in *Critical Care*.

Contemporary resuscitation frameworks—including recent consensus statements and the 2026 multicenter randomized trial of bedside fluid-intolerance signals published in *Critical Care*—distinguish fluid responsiveness (FR) from fluid tolerance (FT) as two orthogonal physiological axes. Yet prior observational studies classified patients at a single static admission time point, missing rapid cross-quadrant transitions during the first 72 hours of shock. In this study, we analyzed {n_tot_pt:,} adult patients with pure septic shock contributing {n_tot_ep:,} six-hour longitudinal epochs across MIMIC-IV v3.1 (derivation; n = {n_m_pt:,}) and eICU-CRD v2.0 (external zero-shot validation across {es['good_hospitals']} hospitals; n = {n_e_pt:,}).

Using a missing-aware multivariate Gaussian hidden Markov model spanning both perfusion (lactate, mean arterial pressure, urine output) and congestion/tolerance (PaO2/FiO2 ratio, central venous pressure, cumulative fluid balance) axes, we identified four reproducible FR–FT quadrants validated externally by monotonic NT-proBNP and 7-day AKI gradients. Crucially, {B['mimic_switch_pct']:.1f}% of MIMIC-IV and {B['eicu_switch_pct']:.1f}% of eICU-CRD patients switched quadrants at least once within 72 hours, and frozen-model 6-hour transition matrices achieved near-identical cross-database concordance (Pearson r = {B['trans_concordance_r']:.3f}). Using five-fold patient-grouped cross-fitted AIPW, we demonstrated that entering congested shock (Q2: FR+/FT−) traps patients with 99% six-hour persistence and zero survival benefit from additional fluid (pooled RD {pool[1]['pooled_rd']*100:+.2f}%, I² = 0%), whereas even in initially tolerant hypoperfused patients (Q1: FR+/FT+), liberal 6-hour fluid loading consistently accelerated next-epoch transition into intolerant states in both MIMIC-IV (+5.23%, p < 0.001, E-value = 2.85) and eICU-CRD (+3.09%, p = 0.001, E-value = 1.88).

This manuscript is original, has not been published previously, and is not under consideration elsewhere. All authors have reviewed and approved the final submission, report no competing interests, and comply with PhysioNet data-use ethics requirements (CITI No. 12601935). We believe this work provides a rigorous, generalizable framework directly relevant to *Critical Care*'s readership and ongoing precision resuscitation trials.

Thank you for your time and consideration.

Sincerely,

**Jianhua Wan, MD, PhD** (Corresponding Author)  
Department of Gastroenterology, The First Affiliated Hospital, Jiangxi Medical College, Nanchang University  
17 Yongwaizheng Street, Nanchang, Jiangxi 330006, PR China  
Email: ndyfy07545@ncu.edu.cn | Tel.: +86079188692540 | Fax: +86079186292217
"""

# Write MDs and compile to DOCX
files = [
    ("manuscript.md", manuscript_md, "CriticalCare_Manuscript_FR_FT_HMM.docx"),
    ("supplement.md", supp_md, "Additional_File_1_Supplementary_Material.docx"),
    ("cover_letter.md", cover_md, "Cover_Letter_Critical_Care.docx"),
]

for md_name, md_text, docx_name in files:
    md_path = os.path.join(WORK_MD, md_name)
    out_path = os.path.join(OUT_DOCS, docx_name)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_text)
    # Count bullets in manuscript body check
    if md_name == "manuscript.md":
        body = md_text.split("## References")[0]
        body_bullets = sum(1 for ln in body.splitlines() if ln.lstrip().startswith(("- ", "* ")))
        print(f"AUDIT: Manuscript body bullet count = {body_bullets}")
        refs_cnt = len([ln for ln in md_text.split("## References")[1].splitlines() if ln.strip() and ln.strip()[0].isdigit()])
        print(f"AUDIT: Reference count = {refs_cnt}")
    res = subprocess.run(["python3", DOCX_SCRIPT, md_path, out_path, "--no-preview"], capture_output=True, text=True)
    if res.returncode != 0:
        print(f"ERROR compiling {docx_name}:\n{res.stderr}")
    else:
        sz = os.path.getsize(out_path)
        print(f"COMPILED: {docx_name} ({sz:,} bytes)")
