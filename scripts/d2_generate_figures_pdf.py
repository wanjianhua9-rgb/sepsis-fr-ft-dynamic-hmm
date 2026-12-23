#!/usr/bin/env python3
"""
Direction 2: Publication-Grade Editable Vector PDF Figure Suite for Critical Care
(pdf.fonttype = 42, zero overall embedded figure titles per BMC guidelines).
All numbers read directly from d2_results/d2_verified_bundle.json.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch

OUT_PDF = "/working_dir/c_ad725eca5a26f2df/artifacts/file_generation/ttl=63d/output/d2_figures_pdf"
OUT_PNG = "/working_dir/c_ad725eca5a26f2df/d2_fig_previews"
os.makedirs(OUT_PDF, exist_ok=True)
os.makedirs(OUT_PNG, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
})

# Colorblind-safe FR-FT palette
C_Q1 = "#2B6CB0"   # FR+/FT+ (Deep Blue)
C_Q2 = "#C53030"   # FR+/FT- (Crimson - congested shock)
C_Q3 = "#2F855A"   # FR-/FT+ (Forest Green - stabilized tolerant)
C_Q4 = "#D69E2E"   # FR-/FT- (Amber/Ochre - stabilized congested)
Q_COLORS = [C_Q1, C_Q2, C_Q3, C_Q4]

C_MIMIC = "#1F4E79"
C_EICU = "#D96B27"
C_POOL = "#222222"


def save_fig(fig, stem):
    fig.savefig(os.path.join(OUT_PDF, f"{stem}.pdf"), format="pdf", bbox_inches="tight", pad_inches=0.14)
    fig.savefig(os.path.join(OUT_PNG, f"{stem}.png"), format="png", dpi=180, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"Saved {stem}.pdf + .png", flush=True)


def make_figure1_strobe(b):
    """Classic rectangular orthogonal STROBE screening flow diagram."""
    m = b["strobe"]["mimic_strobe"]
    e = b["strobe"]["eicu_strobe"]

    fig, ax = plt.subplots(figsize=(10.2, 6.8))
    ax.set_xlim(0, 102)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#F8FAFC", ec="#2D3748", lw=1.0, fs=7.2, bold_first=True, tc="#1A202C"):
        rect = mpatches.Rectangle((x - w/2, y - h/2), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3)
        ax.add_patch(rect)
        lines = text.split("\n")
        if bold_first and len(lines) > 1:
            top_y = y + h * 0.24 if len(lines) == 2 else y + h * 0.30
            ax.text(x, top_y, lines[0], ha="center", va="center", fontsize=fs, fontweight="bold", color=tc, zorder=4)
            body_y = y - h * 0.18 if len(lines) == 2 else y - h * 0.14
            ax.text(x, body_y, "\n".join(lines[1:]), ha="center", va="center", fontsize=fs - 0.35, color=tc, linespacing=1.30, zorder=4)
        else:
            ax.text(x, y, text, ha="center", va="center", fontsize=fs, fontweight=("bold" if bold_first else "normal"), color=tc, linespacing=1.28, zorder=4)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.26", color="#2D3748", lw=0.95, shrinkA=0, shrinkB=0), zorder=2)

    # Column headers
    box(25, 95, 42, 5.4, "Derivation Cohort: MIMIC-IV v3.1 (USA)", fc="#1F4E79", ec="#1F4E79", fs=7.8, tc="white")
    box(75, 95, 44, 5.4, "External Validation: eICU-CRD v2.0 (52 Hospitals)", fc="#9C4221", ec="#9C4221", fs=7.8, tc="white")

    # Row 1: Total ICU stays
    box(18, 84, 24, 6.8, f"All ICU stays screened\nn = {m['total_icu_stays']:,}")
    box(68, 84, 24, 6.8, f"All ICU stays screened\nn = {e['total_icu_stays']:,}")

    # Row 2: Adult first sepsis stay
    box(18, 70, 24, 7.2, f"Adult first sepsis ICU stay\nn = {m['adult_first_sepsis_stays']:,}")
    box(68, 70, 24, 7.2, f"Adult first sepsis ICU stay\nn = {e['adult_first_sepsis_stays']:,}")
    arrow(18, 80.6, 18, 73.6)
    arrow(68, 80.6, 68, 73.6)

    # Side exclusion 1 (non-sepsis / repeat / <18y)
    box(41.0, 77, 18.5, 6.2, f"Excluded:\nNon-sepsis, age <18 y,\nor repeat stay", fc="#FFF5F5", ec="#9B2C2C", fs=6.4, bold_first=False, tc="#742A2A")
    ax.plot([18, 32], [77, 77], color="#2D3748", lw=0.9, zorder=2)
    arrow(30, 77, 32, 77)
    box(91.0, 77, 18.5, 6.2, f"Excluded:\nNon-sepsis, age <18 y,\nor repeat stay", fc="#FFF5F5", ec="#9B2C2C", fs=6.4, bold_first=False, tc="#742A2A")
    ax.plot([68, 82], [77, 77], color="#2D3748", lw=0.9, zorder=2)
    arrow(80, 77, 82, 77)

    # Row 3: LOS >= 24h & no competing shock
    box(18, 53.5, 24, 7.4, f"Eligible sepsis (LOS >=24 h)\nn = {m['eligible_sepsis_ge24h']:,}")
    box(68, 53.5, 24, 7.4, f"Eligible sepsis (LOS >=24 h)\nn = {e['eligible_sepsis_ge24h']:,}")
    arrow(18, 66.4, 18, 57.2)
    arrow(68, 66.4, 68, 57.2)

    box(41.0, 61.8, 18.5, 7.4, f"Excluded (n = {m['excl_los_lt_24h'] + m['excl_cardiogenic_hemorrhagic']:,}):\nICU LOS <24 h ({m['excl_los_lt_24h']:,})\nCardiogenic/hem. shock ({m['excl_cardiogenic_hemorrhagic']:,})", fc="#FFF5F5", ec="#9B2C2C", fs=6.2, bold_first=False, tc="#742A2A")
    ax.plot([18, 32], [61.8, 61.8], color="#2D3748", lw=0.9, zorder=2)
    arrow(30, 61.8, 32, 61.8)
    box(91.0, 61.8, 18.5, 7.4, f"Excluded (n = {e['excl_los_lt_24h'] + e['excl_cardiogenic_hemorrhagic']:,}):\nICU LOS <24 h ({e['excl_los_lt_24h']:,})\nCardiogenic/hem. shock ({e['excl_cardiogenic_hemorrhagic']:,})", fc="#FFF5F5", ec="#9B2C2C", fs=6.2, bold_first=False, tc="#742A2A")
    ax.plot([68, 82], [61.8, 61.8], color="#2D3748", lw=0.9, zorder=2)
    arrow(80, 61.8, 82, 61.8)

    # Row 4: Pure septic shock (vasopressor <=24h)
    box(18, 36.5, 24, 7.2, f"Pure septic shock (vaso <=24 h)\nn = {m['pure_septic_shock_stays']:,}")
    box(68, 36.5, 24, 7.2, f"Pure septic shock (vaso <=24 h)\nn = {e['shock_before_hosp_qc']:,}")
    arrow(18, 49.8, 18, 40.1)
    arrow(68, 49.8, 68, 40.1)

    box(41.0, 45.0, 18.5, 6.2, f"Excluded:\nNo vasopressor <=24 h\n(n = {m['excl_no_vasopressor_24h']:,})", fc="#FFF5F5", ec="#9B2C2C", fs=6.3, bold_first=False, tc="#742A2A")
    ax.plot([18, 32], [45.0, 45.0], color="#2D3748", lw=0.9, zorder=2)
    arrow(30, 45.0, 32, 45.0)
    box(91.0, 45.0, 18.5, 6.2, f"Excluded:\nNo vasopressor <=24 h\n(n = {e['excl_no_vasopressor_24h']:,})", fc="#FFF5F5", ec="#9B2C2C", fs=6.3, bold_first=False, tc="#742A2A")
    ax.plot([68, 82], [45.0, 45.0], color="#2D3748", lw=0.9, zorder=2)
    arrow(80, 45.0, 82, 45.0)

    # eICU Hospital I/O QC box
    box(91.0, 28.5, 18.5, 6.4, f"Excluded:\nHospital I/O <80%\n(n = {e['excl_hosp_io_qc']:,})", fc="#FFF5F5", ec="#9B2C2C", fs=6.3, bold_first=False, tc="#742A2A")
    ax.plot([68, 82], [28.5, 28.5], color="#2D3748", lw=0.9, zorder=2)
    arrow(80, 28.5, 82, 28.5)

    # Row 5: Final Cohort per database
    box(18, 20.5, 27, 8.8, f"Final MIMIC-IV Cohort\nn = {b['strobe']['mimic_patients']:,} patients\n{b['strobe']['mimic_epochs']:,} six-hour epochs (0–72 h)", fc="#EBF8FF", ec="#1F4E79", lw=1.4, fs=7.3)
    box(68, 20.5, 27, 8.8, f"Final eICU-CRD Cohort ({e['good_hospitals']} hosp.)\nn = {b['strobe']['eicu_patients']:,} patients\n{b['strobe']['eicu_epochs']:,} six-hour epochs (0–72 h)", fc="#FFFAF0", ec="#9C4221", lw=1.4, fs=7.3)
    arrow(18, 32.9, 18, 24.6)
    arrow(68, 32.9, 68, 24.6)

    # Pooled final box
    tot_p = b["strobe"]["mimic_patients"] + b["strobe"]["eicu_patients"]
    tot_ep = b["strobe"]["mimic_epochs"] + b["strobe"]["eicu_epochs"]
    ax.plot([18, 18], [16.1, 12.2], color="#2D3748", lw=1.0, zorder=2)
    ax.plot([68, 68], [16.1, 12.2], color="#2D3748", lw=1.0, zorder=2)
    ax.plot([18, 68], [12.2, 12.2], color="#2D3748", lw=1.0, zorder=2)
    arrow(43, 12.2, 43, 8.7)
    box(49.5, 5.0, 88, 7.4, f"Pooled Longitudinal Dynamic FR–FT Analysis: N = {tot_p:,} Patients ({tot_ep:,} Six-Hour Epochs)\n4-State Masked Gaussian HMM (MIMIC-IV Derivation -> eICU-CRD Zero-Shot Validation) & AIPW Causal Fluid Estimation", fc="#EDF2F7", ec="#1A202C", lw=1.4, fs=7.3)

    save_fig(fig, "Figure1_Cohort_Selection_Flow")


def make_figure2_hmm_profiles(b):
    """Panel A: BIC & Entropy; Panel B: K=4 standardized emission heatmap; Panel C: NT-proBNP & AKI validation."""
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.1), gridspec_kw={"width_ratios": [1.0, 1.35, 1.05]})

    # Panel A: BIC & Relative Entropy
    ms = b["hmm_model_selection"]
    Ks = [r["K"] for r in ms]
    bics = [r["BIC"] / 1e3 for r in ms]
    ents = [r["relative_entropy"] for r in ms]
    ax = axes[0]
    ax.plot(Ks, bics, "-o", color=C_MIMIC, lw=1.8, markersize=5.5, label="BIC (×1,000)")
    ax.axvline(4, color=C_Q2, ls="--", lw=1.1, alpha=0.85)
    ax.text(4.08, max(bics) - 3, "Selected\nK = 4", fontsize=7.0, color=C_Q2, fontweight="bold", va="top")
    ax.set_xlabel("Number of Latent States (K)")
    ax.set_ylabel("Bayesian Information Criterion (×10³)", color=C_MIMIC)
    ax.set_xticks(Ks)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(Ks, ents, "--s", color=C_Q3, lw=1.4, markersize=4.8, label="Rel. Entropy")
    ax2.set_ylabel("Relative Entropy", color=C_Q3)
    ax2.set_ylim(0.75, 0.96)
    ax.set_title("A. HMM Model Selection (MIMIC-IV)", loc="left", pad=8)

    # Panel B: K=4 emission z-score heatmap
    means = np.array(b["hmm_k4_means_z"])
    ax = axes[1]
    im = ax.imshow(means, cmap="RdBu_r", vmin=-1.8, vmax=1.8, aspect="auto")
    feat_labels = ["log\nLactate", "MAP", "log\nUOP", "P/F\nRatio", "CVP", "Cum.\nBalance"]
    ax.set_xticks(range(6))
    ax.set_xticklabels(feat_labels, fontsize=7.6)
    ax.set_yticks(range(4))
    ax.set_yticklabels(b["state_short"], fontsize=7.8, fontweight="bold")
    for i in range(4):
        for j in range(6):
            v = means[i, j]
            tc = "white" if abs(v) > 0.95 else "#1A202C"
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=7.3, fontweight="bold", color=tc)
    # Divider between perfusion and congestion axes
    ax.axvline(2.5, color="#1A202C", lw=1.5, ls="-")
    ax.text(1.0, -0.68, "Perfusion / FR Axis", ha="center", va="center", fontsize=7.1, fontweight="bold", color="#2D3748")
    ax.text(4.0, -0.68, "Congestion / FT Axis", ha="center", va="center", fontsize=7.1, fontweight="bold", color="#2D3748")
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cb.set_label("Standardized Emission Mean (z)", fontsize=7.4)
    ax.set_title("B. Learned K=4 FR–FT Emission Profiles", loc="left", pad=16)

    # Panel C: Biological validation (MIMIC-IV NT-proBNP & 7-day AKI)
    profs = [r for r in b["emission_profiles"] if r["Cohort"] == "MIMIC-IV"]
    x = np.arange(4)
    aki = [r["AKI7d_pct"] for r in profs]
    bnp = [r["NTproBNP_med"] / 1000.0 for r in profs]
    ax = axes[2]
    bars = ax.bar(x - 0.18, aki, width=0.35, color=Q_COLORS, alpha=0.88, edgecolor="#1A202C", lw=0.6, label="7-day AKI (%)")
    ax.set_ylabel("7-day AKI Progression (%)", color="#1A202C")
    ax.set_xticks(x)
    ax.set_xticklabels(["Q1\nFR+/FT+", "Q2\nFR+/FT−", "Q3\nFR−/FT+", "Q4\nFR−/FT−"], fontsize=7.2)
    ax.set_ylim(0, 72)
    ax_b = ax.twinx()
    ax_b.spines["top"].set_visible(False)
    ax_b.plot(x + 0.12, bnp, "-D", color="#553C9A", lw=1.6, markersize=5.2, label="NT-proBNP (×10³)")
    ax_b.set_ylabel("Median NT-proBNP (×10³ pg/mL)", color="#553C9A")
    ax_b.set_ylim(0, 7.6)
    for xi, val in zip(x, bnp):
        ax_b.text(xi + 0.12, val + 0.25, f"{val:.1f}k", ha="center", fontsize=6.6, color="#553C9A", fontweight="bold")
    ax.set_title("C. Biomarker & Organ Validation", loc="left", pad=8)

    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "Figure2_HMM_BIC_and_FR_FT_Profiles")


def make_figure3_transitions(b):
    """2x2: Longitudinal 72h occupancy & 6h Markov transition probability matrices."""
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.4))
    hours = np.arange(12) * 6 + 3
    labels = b["state_short"]

    for col, (coh_name, occ_key, tm_key) in enumerate([
        ("MIMIC-IV Derivation (n = 4,618)", "occupancy_mimic", "T_mimic_all"),
        ("eICU-CRD Zero-Shot (n = 3,439)", "occupancy_eicu", "T_eicu_all"),
    ]):
        # Row 0: Stacked area occupancy
        ax = axes[0, col]
        occ = np.array([b[occ_key][str(ep)] for ep in range(12)]) * 100.0
        ax.stackplot(hours, occ.T, labels=labels, colors=Q_COLORS, alpha=0.88, edgecolor="white", lw=0.4)
        ax.set_xlim(3, 69)
        ax.set_ylim(0, 100)
        ax.set_xticks(np.arange(0, 73, 12))
        ax.set_xlabel("Time Since ICU Admission (hours)")
        ax.set_ylabel("State Occupancy (%)")
        sw = b["mimic_switch_pct"] if col == 0 else b["eicu_switch_pct"]
        ax.set_title(f"{'AB'[col]}. {coh_name}\n     (Patients switching ≥1× in 72 h: {sw:.1f}%)", loc="left", pad=7, fontsize=8.8)
        if col == 1:
            ax.legend(loc="upper center", bbox_to_anchor=(-0.15, 1.24), ncol=4, frameon=False, fontsize=7.6)

        # Row 1: 6-h Markov Transition Matrix
        ax = axes[1, col]
        mat = np.array(b[tm_key]) * 100.0
        im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        ax.set_xticks(range(4))
        ax.set_xticklabels(["Q1", "Q2", "Q3", "Q4"], fontsize=8.2)
        ax.set_yticks(range(4))
        ax.set_yticklabels(["Q1", "Q2", "Q3", "Q4"], fontsize=8.2, fontweight="bold")
        ax.set_xlabel("State at Next Epoch (t + 6 h)")
        ax.set_ylabel("Current State (t)")
        for i in range(4):
            for j in range(4):
                v = mat[i, j]
                tc = "white" if v > 52 else "#1A202C"
                ax.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=7.8, fontweight="bold", color=tc)
        ax.set_title(f"{'CD'[col]}. 6-h Transition Matrix ({coh_name.split()[0]})", loc="left", pad=7, fontsize=8.8)
        cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
        cb.set_label("Transition Probability (%)", fontsize=7.3)

    fig.tight_layout(h_pad=2.2, w_pad=2.0)
    save_fig(fig, "Figure3_Dynamic_Transitions_72h")


def make_figure4_forest_mort(b):
    """State-stratified counterfactual 28-day mortality RD (>500mL vs <=500mL per 6h)."""
    aipw = [r for r in b["aipw_effects"] if r["Outcome"] == "mort_28d"]
    pooled = {r["State_idx"]: r for r in b["pooled_mort_rd"]}

    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    y_positions = []
    y_labels = []
    y = 0
    for k in [3, 2, 1, 0]:  # Bottom Q4 -> Top Q1
        sm = next(r for r in aipw if r["Cohort"] == "MIMIC-IV" and r["State_idx"] == k)
        se = next(r for r in aipw if r["Cohort"] == "eICU-CRD" and r["State_idx"] == k)
        sp = pooled[k]

        # Pooled diamond
        ax.plot([sp["ci_lo"]*100, sp["ci_hi"]*100], [y, y], color=C_POOL, lw=2.0, zorder=3)
        ax.plot(sp["pooled_rd"]*100, y, "D", color=C_POOL, markersize=7.2, zorder=4)
        ax.text(7.2, y, f"{sp['pooled_rd']*100:+5.2f}% ({sp['ci_lo']*100:+.2f} to {sp['ci_hi']*100:+.2f}%)  I²={sp['I2_pct']:.0f}%", va="center", fontsize=7.1, fontweight="bold", color=C_POOL)
        y_positions.append(y); y_labels.append(f"  Pooled RE ({b['state_short'][k]})")
        y += 0.9

        # eICU
        ax.plot([se["ci_lo"]*100, se["ci_hi"]*100], [y, y], color=C_EICU, lw=1.6, zorder=3)
        ax.plot(se["ate"]*100, y, "s", color=C_EICU, markersize=5.8, zorder=4)
        ax.text(7.2, y, f"{se['ate']*100:+5.2f}% ({se['ci_lo']*100:+.2f} to {se['ci_hi']*100:+.2f}%)  p={se['p_value']:.3f}", va="center", fontsize=7.0, color=C_EICU)
        y_positions.append(y); y_labels.append(f"  eICU-CRD (n={se['n_epochs']:,} ep.)")
        y += 0.85

        # MIMIC
        ax.plot([sm["ci_lo"]*100, sm["ci_hi"]*100], [y, y], color=C_MIMIC, lw=1.6, zorder=3)
        ax.plot(sm["ate"]*100, y, "o", color=C_MIMIC, markersize=6.0, zorder=4)
        ax.text(7.2, y, f"{sm['ate']*100:+5.2f}% ({sm['ci_lo']*100:+.2f} to {sm['ci_hi']*100:+.2f}%)  p={sm['p_value']:.3f}", va="center", fontsize=7.0, color=C_MIMIC)
        y_positions.append(y); y_labels.append(f"  MIMIC-IV (n={sm['n_epochs']:,} ep.)")
        if k > 0:
            ax.axhline(y + 0.65, color="#CBD5E0", lw=0.7, ls=":")
        y += 1.35

    ax.axvline(0, color="#C53030", lw=1.2, ls="--", zorder=2)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(y_labels, fontsize=7.6)
    ax.set_xlim(-9.2, 16.5)
    ax.set_xlabel("Risk Difference in 28-Day Mortality (percentage points): Liberal (>500 mL) − Restrictive (≤500 mL)")
    ax.text(-4.5, y - 0.55, "← Favors Liberal (>500 mL/6 h)", ha="center", fontsize=7.2, color="#2F855A", fontweight="bold")
    ax.text(4.0, y - 0.55, "Favors Restrictive (≤500 mL/6 h) →", ha="center", fontsize=7.2, color="#C53030", fontweight="bold")
    save_fig(fig, "Figure4_State_Stratified_Fluid_Effects")


def make_figure5_next_epoch_risk(b):
    """Panel A: Next-epoch FT- transition risk in initially tolerant states (Q1, Q3). Panel B: Delta P/F."""
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1))
    ft_rows = [r for r in b["aipw_effects"] if r["Outcome"] == "next_is_ft_neg"]
    dpf_rows = [r for r in b["aipw_effects"] if r["Outcome"] == "delta_pf_next"]

    # Panel A: Q1 & Q3 risk of transitioning to FT-
    ax = axes[0]
    combos = [
        ("MIMIC-IV", 0, "MIMIC-IV\nQ1: FR+/FT+"),
        ("eICU-CRD", 0, "eICU-CRD\nQ1: FR+/FT+"),
        ("MIMIC-IV", 2, "MIMIC-IV\nQ3: FR−/FT+"),
        ("eICU-CRD", 2, "eICU-CRD\nQ3: FR−/FT+"),
    ]
    x = np.arange(len(combos))
    r_ctrl, r_trt, labels = [], [], []
    for coh, k, lbl in combos:
        row = next(r for r in ft_rows if r["Cohort"] == coh and r["State_idx"] == k)
        r_ctrl.append(row["risk_control"] * 100)
        r_trt.append(row["risk_treated"] * 100)
        labels.append(lbl)
        # Annotate RD & E-value
        top = max(row["risk_control"], row["risk_treated"]) * 100
        ev_str = f"E={row['e_value']:.2f}" if row["e_value"] else ""
        p_str = "p<0.001" if row["p_value"] < 0.001 else f"p={row['p_value']:.3f}"
        ax.text(len(r_ctrl) - 1, top + 0.8, f"Δ{row['ate']*100:+.1f}%\n{p_str}\n{ev_str}", ha="center", va="bottom", fontsize=6.4, color="#9B2C2C", fontweight="bold")

    ax.bar(x - 0.18, r_ctrl, width=0.35, color="#4A5568", label="Restrictive (≤500 mL/6 h)", edgecolor="#1A202C", lw=0.6)
    ax.bar(x + 0.18, r_trt, width=0.35, color=C_Q2, label="Liberal (>500 mL/6 h)", edgecolor="#1A202C", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylabel("Next-Epoch (t+6 h) Transition to FT− State (%)")
    ax.set_ylim(0, 20.5)
    ax.legend(frameon=False, loc="upper right", fontsize=7.2)
    ax.set_title("A. Progression into Congestion (FT−)", loc="left", pad=8)

    # Panel B: Delta P/F across all 4 states
    ax = axes[1]
    x = np.arange(4)
    for coh, off, col, mk in [("MIMIC-IV", -0.15, C_MIMIC, "o"), ("eICU-CRD", +0.15, C_EICU, "s")]:
        ates = [next(r for r in dpf_rows if r["Cohort"] == coh and r["State_idx"] == k)["ate"] for k in range(4)]
        los = [next(r for r in dpf_rows if r["Cohort"] == coh and r["State_idx"] == k)["ci_lo"] for k in range(4)]
        his = [next(r for r in dpf_rows if r["Cohort"] == coh and r["State_idx"] == k)["ci_hi"] for k in range(4)]
        yerr = [np.array(ates) - np.array(los), np.array(his) - np.array(ates)]
        ax.errorbar(x + off, ates, yerr=yerr, fmt=mk, color=col, capsize=3, lw=1.4, markersize=5.5, label=coh)
    ax.axhline(0, color="#718096", ls="--", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(["Q1\nFR+/FT+", "Q2\nFR+/FT−", "Q3\nFR−/FT+", "Q4\nFR−/FT−"], fontsize=7.5)
    ax.set_ylabel("Counterfactual Δ P/F Ratio at Next Epoch (mmHg)")
    ax.legend(frameon=False, loc="best", fontsize=7.3)
    ax.set_title("B. Short-Term Oxygenation Change (Δ P/F)", loc="left", pad=8)

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, "Figure5_NextEpoch_Congestion_Risk")


def make_figure6_concordance(b):
    """External zero-shot concordance between MIMIC-IV and eICU-CRD."""
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.1))

    # Panel A: 16 transition probabilities scatter
    Tm = np.array(b["T_mimic_all"]).flatten() * 100
    Te = np.array(b["T_eicu_all"]).flatten() * 100
    ax = axes[0]
    ax.plot([0, 100], [0, 100], "--", color="#718096", lw=1.0, zorder=1)
    ax.scatter(Tm, Te, s=46, color=C_MIMIC, edgecolor="white", lw=0.7, zorder=3)
    ax.set_xlim(-3, 103); ax.set_ylim(-3, 103)
    ax.set_xlabel("MIMIC-IV 6-h Transition Probability (%)")
    ax.set_ylabel("eICU-CRD Zero-Shot Transition Probability (%)")
    ax.text(8, 86, f"Pearson r = {b['trans_concordance_r']:.3f}\np = {b['trans_concordance_p']:.1e}\n(16 state pairs)", fontsize=8.0, fontweight="bold", color=C_MIMIC, bbox=dict(boxstyle="round,pad=0.35", fc="#EBF8FF", ec=C_MIMIC, lw=0.8))
    ax.set_title("A. Transition Matrix Concordance", loc="left", pad=8)

    # Panel B: 28-day mortality gradient across Q1-Q4
    ax = axes[1]
    x = np.arange(4)
    pm = [r["Mort28d_pct"] for r in b["emission_profiles"] if r["Cohort"] == "MIMIC-IV"]
    pe = [r["Mort28d_pct"] for r in b["emission_profiles"] if r["Cohort"] == "eICU-CRD"]
    ax.bar(x - 0.18, pm, width=0.35, color=C_MIMIC, label="MIMIC-IV (n=4,618)", edgecolor="#1A202C", lw=0.5)
    ax.bar(x + 0.18, pe, width=0.35, color=C_EICU, label="eICU-CRD (n=3,439)", edgecolor="#1A202C", lw=0.5)
    for xi, vm, ve in zip(x, pm, pe):
        ax.text(xi - 0.18, vm + 0.9, f"{vm:.1f}%", ha="center", fontsize=6.5, color=C_MIMIC, fontweight="bold")
        ax.text(xi + 0.18, ve + 0.9, f"{ve:.1f}%", ha="center", fontsize=6.5, color=C_EICU, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["Q1\nFR+/FT+", "Q2\nFR+/FT−", "Q3\nFR−/FT+", "Q4\nFR−/FT−"], fontsize=7.6)
    ax.set_ylabel("Observed 28-Day Mortality (%)")
    ax.set_ylim(0, 58)
    ax.legend(frameon=False, loc="upper right", fontsize=7.4)
    ax.set_title("B. Cross-Database Mortality Gradient", loc="left", pad=8)

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, "Figure6_External_Validation_Concordance")


def make_figureS1_love_plot(b):
    """Overlap-weighted covariate balance Love plot across Q1-Q4 (MIMIC-IV)."""
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.6))
    for k, ax in enumerate(axes.flat):
        sname = b["state_short"][k]
        items = b["love_data_mimic"][sname]
        items = sorted(items, key=lambda t: t[1])
        names = [t[0] for t in items]
        pre = [t[1] for t in items]
        post = [t[2] for t in items]
        y = np.arange(len(names))
        ax.scatter(pre, y, color=C_Q2, s=26, marker="o", label="Unadjusted", zorder=3)
        ax.scatter(post, y, color=C_Q3, s=26, marker="s", label="Overlap-Weighted", zorder=4)
        ax.axvline(0.10, color="#4A5568", ls="--", lw=1.0)
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=6.4)
        ax.set_xlabel("Absolute Standardized Mean Difference (|SMD|)")
        ax.set_xlim(-0.02, max(max(pre) + 0.05, 0.25))
        ax.set_title(f"{'ABCD'[k]}. {sname}", loc="left", pad=6, fontsize=8.8)
        if k == 0:
            ax.legend(frameon=False, loc="lower right", fontsize=7.0)
    fig.tight_layout(h_pad=1.8, w_pad=2.0)
    save_fig(fig, "FigureS1_Covariate_Balance_LovePlot")


def make_figureS2_sensitivity(b):
    """Sensitivity analysis across 3 fluid thresholds (>250, >500, >1000 mL/6h)."""
    rows = b["sensitivity_thresholds"]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4), sharey=True)
    thrs = [">250 mL/6h", ">500 mL/6h (Primary)", ">1,000 mL/6h"]
    cols = ["#4A5568", C_MIMIC, C_Q2]
    mks = ["^", "o", "s"]

    for ci, coh in enumerate(["MIMIC-IV", "eICU-CRD"]):
        ax = axes[ci]
        x = np.arange(4)
        for ti, thr in enumerate(thrs):
            off = (ti - 1) * 0.22
            sub = [next(r for r in rows if r["Cohort"] == coh and r["Threshold"] == thr and r["State"] == b["state_short"][k]) for k in range(4)]
            ates = [r["ate"] * 100 for r in sub]
            los = [r["ci_lo"] * 100 for r in sub]
            his = [r["ci_hi"] * 100 for r in sub]
            yerr = [np.array(ates) - np.array(los), np.array(his) - np.array(ates)]
            ax.errorbar(x + off, ates, yerr=yerr, fmt=mks[ti], color=cols[ti], capsize=2.8, lw=1.3, markersize=5.2, label=thr)
        ax.axhline(0, color="#718096", ls="--", lw=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels(["Q1\nFR+/FT+", "Q2\nFR+/FT−", "Q3\nFR−/FT+", "Q4\nFR−/FT−"], fontsize=7.8)
        ax.set_ylabel("28-Day Mortality RD (percentage points)" if ci == 0 else "")
        ax.set_title(f"{'AB'[ci]}. {coh} — Fluid Threshold Sensitivity", loc="left", pad=8)
        ax.legend(frameon=False, loc="best", fontsize=7.1)
    fig.tight_layout(w_pad=1.6)
    save_fig(fig, "FigureS2_Sensitivity_Fluid_Thresholds")


def main():
    with open("d2_results/d2_verified_bundle.json") as f:
        b = json.load(f)
    make_figure1_strobe(b)
    make_figure2_hmm_profiles(b)
    make_figure3_transitions(b)
    make_figure4_forest_mort(b)
    make_figure5_next_epoch_risk(b)
    make_figure6_concordance(b)
    make_figureS1_love_plot(b)
    make_figureS2_sensitivity(b)
    print("\nALL 8 VECTOR PDF FIGURES GENERATED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
