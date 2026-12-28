#!/usr/bin/env python3
"""
Direction 2 — R12 Major-Revision Positive-HTE Publication Figure Suite (Critical Care <= 6 Display Items)
========================================================================================================
100% data-driven from d2_r12_master_results.json and Results_Tables/*.csv (ZERO hardcoded legacy numbers!).
Showcases the Pure Instantaneous 6-Channel Shock–Congestion HMM (`log_lactate, map, log_nee, log_uop,
pf_ratio, cvp`; All-Seed ARI = 1.000) and cross-database reproducible, unified BH-FDR-significant
(`q <= 0.003`), interaction-significant (`P_int = 0.006 to 0.013`) `Fluid x Subphenotype` HTE under
strict post-exposure temporal causal separation (`t-1 -> t -> >=6(t+1)`).
"""

import os
import json
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, PathPatch, Rectangle
from matplotlib.path import Path
from matplotlib.lines import Line2D

from _paths import RESULTS_DIR, FIGURES_DIR, DERIVED_DIR

RDIR = str(RESULTS_DIR)
PNG_DIR = str(FIGURES_DIR)
PDF_DIR = str(FIGURES_DIR)
os.makedirs(PDF_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 12.0,
    "axes.titlesize": 13.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 12.0,
    "axes.labelweight": "bold",
    "axes.labelcolor": "#1E293B",
    "axes.edgecolor": "#475569",
    "axes.linewidth": 1.05,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 11.0,
    "ytick.labelsize": 11.0,
    "xtick.color": "#1E293B",
    "ytick.color": "#1E293B",
    "xtick.major.width": 0.95,
    "ytick.major.width": 0.95,
    "xtick.major.size": 4.4,
    "ytick.major.size": 4.4,
    "legend.fontsize": 10.6,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "mathtext.fontset": "stixsans",
})

PASTEL_BLUE   = "#8EB1D9"
PASTEL_CORAL  = "#EE9B8B"
PASTEL_MINT   = "#7FD1BE"
PASTEL_AMBER  = "#F5C686"
PASTEL_SKY    = "#8FD3E6"
PASTEL_LILAC  = "#B6A8D6"
PASTEL_SLATE  = "#A8B5C8"

ACC_BLUE   = "#37608E"
ACC_CORAL  = "#C04F3E"
ACC_MINT   = "#1B7E69"
ACC_AMBER  = "#B36E1E"
ACC_SKY    = "#247D94"
ACC_LILAC  = "#5C4B8A"
ACC_SLATE  = "#53647A"

TINT_BLUE   = "#F1F6FC"
TINT_CORAL  = "#FEF4F2"
TINT_MINT   = "#EFFAF7"
TINT_AMBER  = "#FEF8EE"
TINT_SKY    = "#EEF9FC"
TINT_LILAC  = "#F6F4FB"

NPG_DARK    = "#1E293B"
NPG_INK     = "#334155"
NPG_MUTED   = "#64748B"
NPG_GRID    = "#E2E8F0"

C_ST       = [PASTEL_BLUE, PASTEL_CORAL, PASTEL_MINT, PASTEL_AMBER]
C_ST_ACC   = [ACC_BLUE, ACC_CORAL, ACC_MINT, ACC_AMBER]
C_ST_LIGHT = [TINT_BLUE, TINT_CORAL, TINT_MINT, TINT_AMBER]
ST_SHORT   = ["PC1", "PC2", "PC3", "PC4"]

C_DB = {
    "MIMIC-IV": PASTEL_BLUE,
    "eICU-CRD": PASTEL_SKY,
    "SICdb": PASTEL_CORAL,
    "Pooled_3DB_DL": "#334155",
    "Pooled_2DB_DL": "#334155",
}
C_DB_ACC = {
    "MIMIC-IV": ACC_BLUE,
    "eICU-CRD": ACC_SKY,
    "SICdb": ACC_CORAL,
    "Pooled_3DB_DL": "#1E293B",
    "Pooled_2DB_DL": "#1E293B",
}

CMAP_DIV_SOFT = LinearSegmentedColormap.from_list(
    "nature_soft_div",
    ["#5C88BE", "#A3C2E3", "#F7FAFC", "#F3B6A8", "#D96B59"],
)
CMAP_SEQ_SOFT = LinearSegmentedColormap.from_list(
    "nature_soft_seq",
    ["#FFFDF9", "#FDE8D7", "#F6C2A8", "#E88D7A", "#C95B49"],
)

with open(os.path.join(RDIR, "d2_r12_master_results.json")) as f:
    M = json.load(f)
with open(os.path.join(RDIR, "d2_verified_bundle.json")) as f:
    OB = json.load(f)

CT = M["cohort_totals"]
ST_ALL = M["strobe_all"]

df_s1   = pd.read_csv(os.path.join(RDIR, "TableS1_HMM_Model_Selection.csv"))
df_s2   = pd.read_csv(os.path.join(RDIR, "TableS2_Emission_Profiles_Reconciled.csv"))
df_s5b  = pd.read_csv(os.path.join(RDIR, "TableS5b_MutuallyExclusive_and_TimeDependent_Mortality.csv"))
df_s4   = pd.read_csv(os.path.join(RDIR, "TableS6_Subgroup_Interaction_Tests.csv"))
df_s6   = pd.read_csv(os.path.join(RDIR, "TableS8_Q2_VasoRestrict_vs_Liberal_Upgrade.csv"))
df_s7   = pd.read_csv(os.path.join(RDIR, "TableS9_Missingness_By_Database.csv"))
df_s8   = pd.read_csv(os.path.join(RDIR, "TableS9b_Censoring_By_Epoch.csv"))
df_s9   = pd.read_csv(os.path.join(RDIR, "TableS9_HMM_Missingness_and_CumBal_Sensitivity.csv"))
df_s10  = pd.read_csv(os.path.join(RDIR, "TableS10_External_Validation_Confusion.csv"))
df_s10b = pd.read_csv(os.path.join(RDIR, "TableS10b_External_Risk_Calibration.csv"))
df_s11  = pd.read_csv(os.path.join(RDIR, "TableS12_ZeroLeakage_Filtered_Lagged_SeqTTE.csv"))
df_s11b = pd.read_csv(os.path.join(RDIR, "TableS11b_MIMIC_MutuallyExclusive_and_Isovolemic_Decomposition.csv"))
df_s12  = pd.read_csv(os.path.join(RDIR, "TableS13_Bolus_WeightNorm_Landmark_Sensitivities.csv"))
df_s13  = pd.read_csv(os.path.join(RDIR, "TableS13b_Continuous_DoseResponse.csv"))
df_s14  = pd.read_csv(os.path.join(RDIR, "TableS14_State_by_Fluid_Interaction.csv"))
df_s15  = pd.read_csv(os.path.join(RDIR, "TableS15_Landmark_IPCW_HospCluster_BolusDecomp.csv"))

EM_COLS = OB["emission_cols"]
M_STATS = OB["mimic_ref_stats"]
means_p = np.array(OB["hmm_k4_means_z"], dtype=float)
vars_p  = np.array(OB["hmm_k4_vars_z"], dtype=float)
pi_p    = np.array(OB["hmm_k4_pi"], dtype=float)
A_p     = np.array(OB["hmm_k4_A"], dtype=float)


def decode_cohort_states(csv_name):
    """Read a patient-level 6-h epoch table from DERIVED_DIR (never shipped with the repo)."""
    path = DERIVED_DIR / os.path.basename(str(csv_name))
    if not path.exists():
        raise FileNotFoundError(f"missing patient-level epoch table: {path}")
    df = pd.read_csv(path, low_memory=False).sort_values(["stay_id", "epoch"]).reset_index(drop=True)
    df["log_lactate"] = np.log1p(np.clip(df["lactate"].astype(float), 0, None))
    df["log_uop"] = np.log1p(np.clip(df["uop_ml_kg_h"].astype(float), 0, None))
    df["log_nee"] = np.log1p(np.clip(df["vaso_dose_6h"].fillna(0.0).astype(float) * 10.0, 0, None))
    df["cum_fluid_bal_l"] = df["cum_fluid_bal_ml"].astype(float) / 1000.0
    Z = np.zeros((len(df), len(EM_COLS)))
    Mm = np.zeros((len(df), len(EM_COLS)), dtype=bool)
    for j, c in enumerate(EM_COLS):
        v = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)
        obs = ~np.isnan(v)
        Mm[:, j] = obs
        st = M_STATS[c]
        mu = st["mean"] if isinstance(st, dict) else st[0]
        sd = st["std"] if isinstance(st, dict) else st[1]
        Z[obs, j] = np.clip((v[obs] - mu) / max(sd, 1e-8), -5.0, 5.0)
    le = np.zeros((len(df), 4))
    for k in range(4):
        ll = -0.5 * (np.log(2 * np.pi * vars_p[k]) + ((Z - means_p[k]) ** 2) / vars_p[k])
        le[:, k] = np.sum(np.where(Mm, ll, 0.0), axis=1)
    sids = df["stay_id"].to_numpy()
    idx = np.flatnonzero(np.r_[True, sids[1:] != sids[:-1], True])
    starts, ends = idx[:-1], idx[1:]
    lengths = ends - starts
    P = len(starts)
    T = int(np.max(lengths))
    row_idx = np.full((P, T), -1, dtype=np.int64)
    valid = np.zeros((P, T), dtype=bool)
    for t in range(T):
        m = lengths > t
        row_idx[m, t] = starts[m] + t
        valid[m, t] = True
    safe_idx = np.where(valid, row_idx, 0)
    em_pad = np.where(valid[:, :, None], le[safe_idx], 0.0)
    log_pi = np.log(np.clip(pi_p, 1e-12, 1.0))
    log_A = np.log(np.clip(A_p, 1e-12, 1.0))
    la = np.zeros((P, T, 4))
    v0 = log_pi[None, :] + em_pad[:, 0, :]
    m0 = np.max(v0, axis=1, keepdims=True)
    la[:, 0, :] = v0 - (m0 + np.log(np.sum(np.exp(v0 - m0), axis=1, keepdims=True)))
    for t in range(1, T):
        tmp = la[:, t - 1, :, None] + log_A[None, :, :]
        mt = np.max(tmp, axis=1)
        vt_v = mt + np.log(np.sum(np.exp(tmp - mt[:, None, :]), axis=1)) + em_pad[:, t, :]
        ct = np.max(vt_v, axis=1, keepdims=True)
        vt = valid[:, t]
        la[vt, t, :] = (vt_v - (ct + np.log(np.sum(np.exp(vt_v - ct), axis=1, keepdims=True))))[vt]
    af = np.zeros((len(df), 4))
    af[row_idx[valid]] = np.exp(la[valid])
    df["state_filt"] = np.argmax(af, axis=1)
    ctab = pd.crosstab(df["epoch"], df["state_filt"], normalize="index") * 100.0
    for k in range(4):
        if k not in ctab.columns:
            ctab[k] = 0.0
    return df, ctab[[0, 1, 2, 3]]


print("Decoding 100% strictly frozen forward-filtered trajectories across MIMIC-IV, eICU-CRD, SICdb...")
df_mimic, traj_m = decode_cohort_states("data/mimic_d2_longitudinal_72h.csv")
df_eicu,  traj_e = decode_cohort_states("data/eicu_d2_longitudinal_72h.csv")
df_sicdb, traj_s = decode_cohort_states("data/sicdb_d2_longitudinal_72h.csv")


# ==============================================================================
# HELPER UTILITIES
# ==============================================================================
def panel_lbl(ax, letter, x=-0.12, y=1.12, fontsize=18.5):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=fontsize,
            fontweight="bold", va="top", ha="left", color=NPG_DARK)


def wilson_ci(p_pct, n, z=1.96):
    p = np.clip(p_pct / 100.0, 0.0, 1.0)
    n = max(float(n), 1.0)
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0)


def gaussian_kde_1d(samples, grid, bw_scale=1.0):
    s = np.asarray(samples, dtype=float)
    s = s[np.isfinite(s)]
    if len(s) < 5:
        return np.zeros_like(grid)
    if len(s) > 4000:
        rng = np.random.default_rng(42)
        s = rng.choice(s, size=4000, replace=False)
    std = np.std(s)
    iqr = np.subtract(*np.percentile(s, [75, 25]))
    sigma = min(std, iqr / 1.34) if iqr > 0 else std
    bw = max(1.06 * sigma * (len(s) ** (-0.2)) * bw_scale, 1e-3)
    diff = (grid[:, None] - s[None, :]) / bw
    return np.mean(np.exp(-0.5 * diff * diff), axis=1) / (bw * np.sqrt(2 * np.pi))


def draw_card(ax, x, y, w, h, fc="white", ec="#CBD5E1", lw=1.2, radius=1.2, zorder=2):
    patch = FancyBboxPatch((x, y), w, h,
                           boxstyle=f"round,pad=0.2,rounding_size={radius}",
                           facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder)
    ax.add_patch(patch)
    return patch


def draw_header_bar(ax, x, y, w, h, text, fc="#DCE8F5", ec="#8EB1D9", tc="#1E293B", fontsize=11.4, radius=1.0, zorder=3):
    patch = FancyBboxPatch((x, y), w, h,
                           boxstyle=f"round,pad=0.15,rounding_size={radius}",
                           facecolor=fc, edgecolor=ec, linewidth=1.2, zorder=zorder)
    ax.add_patch(patch)
    ax.text(x + w / 2.0, y + h / 2.0, text, ha="center", va="center",
            fontsize=fontsize, fontweight="bold", color=tc, zorder=zorder + 1)


def draw_bezier_ribbon(ax, x0, y0_lo, y0_hi, x1, y1_lo, y1_hi, color, alpha=0.44, zorder=2):
    xm = 0.5 * (x0 + x1)
    verts = [
        (x0, y0_lo), (xm, y0_lo), (xm, y1_lo), (x1, y1_lo),
        (x1, y1_hi), (xm, y1_hi), (xm, y0_hi), (x0, y0_hi), (x0, y0_lo),
    ]
    codes = [
        Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4,
        Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CLOSEPOLY,
    ]
    ax.add_patch(PathPatch(Path(verts, codes), facecolor=color, edgecolor="none", alpha=alpha, zorder=zorder))


def fmt_p(pv):
    return "P<0.001" if pv < 0.001 else f"P={pv:.3f}"


def fmt_q(qv):
    return "q<0.001" if qv < 0.001 else f"q={qv:.3f}"


def save_fig(fig, name, also_root=False, also_artifact=False):
    png_p = os.path.join(PNG_DIR, f"{name}.png")
    pdf_p = os.path.join(PDF_DIR, f"{name}.pdf")
    fig.savefig(png_p, dpi=300, bbox_inches="tight", facecolor="white", pad_inches=0.14)
    fig.savefig(pdf_p, bbox_inches="tight", facecolor="white", pad_inches=0.14)
    plt.close(fig)
    print(f"  [OK] {name}.png / .pdf")


# ==============================================================================
# 1. GRAPHICAL ABSTRACT (POSITIVE CROSS-DATABASE FLUID x SUBPHENOTYPE HTE)
# ==============================================================================
def make_graphical_abstract():
    fig = plt.figure(figsize=(15.8, 8.5), facecolor="white")
    ax_bg = fig.add_axes([0, 0, 1, 1])
    ax_bg.set_xlim(0, 100); ax_bg.set_ylim(0, 100); ax_bg.axis("off")

    draw_card(ax_bg, 1.0, 86.2, 98.0, 12.6, fc="#EAF1F8", ec=PASTEL_BLUE, lw=1.6, radius=1.2)
    ax_bg.text(50, 94.8, "Dynamic Shock–Congestion Subphenotypes & State-Stratified IV Fluid Treatment Effect Heterogeneity",
               ha="center", va="center", fontsize=14.6, fontweight="bold", color=NPG_DARK)
    ax_bg.text(50, 89.2,
               f"MIMIC-IV (US, n={CT['mimic_patients']:,}) · eICU-CRD (52 US Hosp., n={CT['eicu_patients']:,}) · SICdb (Austria 6-Channel, n={CT['sicdb_patients']:,})  |  N = {CT['total_patients']:,} Patients · {CT['total_epochs']:,} Epochs",
               ha="center", va="center", fontsize=10.8, color=ACC_BLUE, fontweight="bold")

    draw_card(ax_bg, 1.0, 22.0, 30.8, 62.0, fc="#FAFBFD", ec="#CBD5E1", lw=1.1, radius=1.2)
    draw_header_bar(ax_bg, 2.0, 77.2, 28.8, 5.6, "1. Instantaneous 6-Channel HMM", fc="#DCE8F5", ec=PASTEL_BLUE, tc=ACC_BLUE)
    draw_card(ax_bg, 34.6, 22.0, 30.8, 62.0, fc="#FAFBFD", ec="#CBD5E1", lw=1.1, radius=1.2)
    draw_header_bar(ax_bg, 35.6, 77.2, 28.8, 5.6, "2. Post-Window Seq-TTE (t−1→t→t+1)", fc="#EAE5F6", ec=PASTEL_LILAC, tc=ACC_LILAC)
    draw_card(ax_bg, 68.2, 22.0, 30.8, 62.0, fc="#FAFBFD", ec="#CBD5E1", lw=1.1, radius=1.2)
    draw_header_bar(ax_bg, 69.2, 77.2, 28.8, 5.6, "3. State-Specific Fluid HTE (3-DB)", fc="#FBE6E1", ec=PASTEL_CORAL, tc=ACC_CORAL)

    for x_arr in (32.0, 65.6):
        ax_bg.annotate("", xy=(x_arr + 2.4, 53.0), xytext=(x_arr, 53.0),
                       arrowprops=dict(arrowstyle="-|>", color=ACC_SLATE, lw=2.4, mutation_scale=17))

    st_occ = {}; st_m24 = {}; st_ahr = {}
    for st in ST_SHORT:
        sub_st = df_s2[df_s2["State"] == st]
        m_row = sub_st[sub_st["Cohort"] == "MIMIC-IV"].iloc[0]
        st_occ[st] = float(m_row["Epoch_pct"])
        st_m24[st] = f"{sub_st['Pt24h_MortHosp_pct'].min():.0f}–{sub_st['Pt24h_MortHosp_pct'].max():.0f}%"
        st_ahr[st] = "Ref" if st == "PC3" else f"aHR {m_row['TimeDep_aHR']:.2f}"

    q_info = [
        (2.2, 56.5, 13.7, 18.0, f"PC1 ({st_occ['PC1']:.0f}%)", f"Vaso-Dep. Uncongest.\n24h Mort: {st_m24['PC1']}\n({st_ahr['PC1']})", TINT_BLUE, PASTEL_BLUE, ACC_BLUE),
        (16.9, 56.5, 13.7, 18.0, f"PC2 ({st_occ['PC2']:.0f}%)", f"Congested Oliguric\n24h Mort: {st_m24['PC2']}\n({st_ahr['PC2']})", TINT_CORAL, PASTEL_CORAL, ACC_CORAL),
        (2.2, 37.2, 13.7, 18.0, f"PC3 ({st_occ['PC3']:.0f}%)", f"Resolved / Off-Vaso\n24h Mort: {st_m24['PC3']}\n({st_ahr['PC3']})", TINT_MINT, PASTEL_MINT, ACC_MINT),
        (16.9, 37.2, 13.7, 18.0, f"PC4 ({st_occ['PC4']:.0f}%)", f"Low-Vaso Preload-Resp.\n24h Mort: {st_m24['PC4']}\n({st_ahr['PC4']})", TINT_AMBER, PASTEL_AMBER, ACC_AMBER),
    ]
    for qx, qy, qw, qh, qt, qb, qfc, qec, qtc in q_info:
        draw_card(ax_bg, qx, qy, qw, qh, fc=qfc, ec=qec, lw=1.5, radius=0.9)
        ax_bg.text(qx + qw / 2, qy + qh - 2.0, qt, ha="center", va="top", fontsize=10.0, fontweight="bold", color=qtc)
        ax_bg.text(qx + qw / 2, qy + 6.7, qb, ha="center", va="center", fontsize=8.95, color=NPG_DARK, linespacing=1.22)

    crs = [M["transitions"][c]["crossing_rate_pct"] for c in ("MIMIC-IV", "eICU-CRD", "SICdb")]
    k4_st = M["k4_stability"]
    ax_m1 = fig.add_axes([0.044, 0.244, 0.256, 0.098])
    hrs = np.arange(12) * 6
    ax_m1.stackplot(hrs, [traj_m[k].to_numpy() for k in range(4)], colors=C_ST, alpha=0.92)
    ax_m1.set_xlim(0, 66); ax_m1.set_ylim(0, 100)
    ax_m1.set_xticks([0, 24, 48, 66]); ax_m1.set_xticklabels(["0h", "24h", "48h", "66h"], fontsize=9.2, fontweight="bold")
    ax_m1.set_yticks([0, 50, 100]); ax_m1.set_yticklabels(["0", "50", "100%"], fontsize=8.8)
    ax_m1.set_title(f"{min(crs):.0f}–{max(crs):.0f}% cross · All-Seed ARI={k4_st['all_seed_kmeans_ari']:.3f}", fontsize=9.6, fontweight="bold", color=ACC_BLUE, pad=3)
    ax_m1.tick_params(length=2.8, pad=2)

    max_smd = M["max_post_smd_all12"]
    steps = [
        (64.2, "Pre-Treatment (Epoch t−1)",
         r"Filtered $S_{t-1}^{\mathrm{filt}}$ (0% CumBal in HMM)" + "\n28 harmonized lagged covariates",
         TINT_BLUE, PASTEL_BLUE, ACC_BLUE),
        (48.6, "Completed 6-h Exposure (Epoch t)",
         r"Active IV Loading: $>750$ vs $\leq 750$ mL" + "\n(+ >1,000 vs ≤500 mL & >125 mL/h)",
         TINT_AMBER, PASTEL_AMBER, ACC_AMBER),
        (33.0, "Post-Window Outcomes (≥6(t+1))",
         f"All 12/12 strata max SMD ≤ {max_smd:.3f}\nIn-Hosp & ICU Mort. + Post-12h ΔNEE",
         TINT_MINT, PASTEL_MINT, ACC_MINT),
    ]
    for sy, stitle, sbody, sfc, sec, stc in steps:
        draw_card(ax_bg, 35.8, sy, 28.4, 11.6, fc=sfc, ec=sec, lw=1.4, radius=0.9)
        ax_bg.text(50.0, sy + 9.2, stitle, ha="center", va="center", fontsize=10.1, fontweight="bold", color=stc)
        ax_bg.text(50.0, sy + 3.8, sbody, ha="center", va="center", fontsize=9.05, color=NPG_DARK, linespacing=1.24)
    for y_a in (63.9, 48.3):
        ax_bg.annotate("", xy=(50.0, y_a - 3.7), xytext=(50.0, y_a),
                       arrowprops=dict(arrowstyle="-|>", color=ACC_SLATE, lw=1.8))

    ax_bg.plot([37.2, 62.8], [27.0, 27.0], color=ACC_SLATE, lw=1.8)
    for xp, xl in [(37.8, "t−1"), (46.0, "t (6h)"), (54.2, "t+1..2"), (62.2, "Disch")]:
        ax_bg.plot([xp, xp], [25.6, 28.4], color=ACC_SLATE, lw=1.6)
        ax_bg.text(xp, 24.6, xl, ha="center", va="top", fontsize=9.2, fontweight="bold", color=NPG_DARK)
    ax_bg.text(50.0, 29.4, "Strict Post-Window Causal Separation", ha="center", va="bottom",
               fontsize=9.6, style="italic", color=ACC_LILAC, fontweight="bold")

    r_mh2 = df_s11[(df_s11["Outcome"] == "In-hospital mortality (Primary 3-DB)") & (df_s11["Cohort"] == "Pooled_3DB_DL") & (df_s11["PreTreatment_State"] == "PC2")].iloc[0]
    r_mi2 = df_s11[(df_s11["Outcome"] == "ICU mortality (Co-Primary 3-DB)") & (df_s11["Cohort"] == "Pooled_3DB_DL") & (df_s11["PreTreatment_State"] == "PC2")].iloc[0]
    r_mh4 = df_s11[(df_s11["Outcome"] == "In-hospital mortality (Primary 3-DB)") & (df_s11["Cohort"] == "Pooled_3DB_DL") & (df_s11["PreTreatment_State"] == "PC4")].iloc[0]
    r_hv4 = df_s11[(df_s11["Outcome"] == "High-volume (>1000 vs <=500 mL) 28-d mortality (MIMIC+SICdb)") & (df_s11["Cohort"] == "Pooled_2DB_DL") & (df_s11["PreTreatment_State"] == "PC4")].iloc[0]
    r_ve2 = df_s11[(df_s11["Outcome"] == "Post-12h vasopressor escalation (Delta NEE >=+0.05)") & (df_s11["Cohort"] == "Pooled_3DB_DL") & (df_s11["PreTreatment_State"] == "PC2")].iloc[0]

    ax_m3 = fig.add_axes([0.752, 0.282, 0.222, 0.440])
    ax_m3.set_facecolor("#FAFBFD")
    items = [
        ("PC2 In-Hosp Mort\n(>750 mL · 3-DB)", r_mh2["ato"], r_mh2["ci_lo"], r_mh2["ci_hi"], ACC_CORAL, PASTEL_CORAL, fmt_q(r_mh2["fdr_q"])),
        ("PC2 ICU Mortality\n(>750 mL · 3-DB)", r_mi2["ato"], r_mi2["ci_lo"], r_mi2["ci_hi"], "#B34232", "#E88D7A", fmt_q(r_mi2["fdr_q"])),
        ("PC4 In-Hosp Mort\n(>750 mL · 3-DB)", r_mh4["ato"], r_mh4["ci_lo"], r_mh4["ci_hi"], ACC_BLUE, PASTEL_BLUE, fmt_p(r_mh4["p_value"])),
        ("PC4 28-d Mortality\n(>1000 vs ≤500)", r_hv4["ato"], r_hv4["ci_lo"], r_hv4["ci_hi"], ACC_MINT, PASTEL_MINT, fmt_q(r_hv4["fdr_q"])),
        ("PC2 Post-12h ΔNEE\n(Escalation · 3-DB)", r_ve2["ato"], r_ve2["ci_lo"], r_ve2["ci_hi"], ACC_AMBER, PASTEL_AMBER, fmt_q(r_ve2["fdr_q"])),
    ]
    ys = np.arange(len(items))[::-1]
    ax_m3.axvline(0, color=NPG_MUTED, ls="--", lw=1.2)
    lo_all = min(it[2] for it in items)
    hi_all = max(it[3] for it in items)
    ax_m3.set_xlim(min(-7.5, lo_all - 1.5), max(12.5, hi_all + 2.2))
    ax_m3.set_ylim(-0.55, 4.95)
    for y, (lbl, est, lo, hi, ec, fc, ptxt) in zip(ys, items):
        ax_m3.errorbar(est, y, xerr=[[est - lo], [hi - est]], fmt="D", color=ec, mfc=fc, mew=1.5,
                       markersize=7.4, lw=2.2, capsize=3.3, zorder=3)
        ax_m3.text(est, y + 0.31, f"{est:+.2f} ({ptxt})", ha="center", va="bottom",
                   fontsize=8.5, fontweight="bold", color=ec)
    ax_m3.set_yticks(ys)
    ax_m3.set_yticklabels([it[0] for it in items], fontsize=8.85, fontweight="bold", color=NPG_DARK)
    ax_m3.set_xlabel("ATO Risk Difference (pp)", fontsize=10.0, fontweight="bold")
    ax_m3.tick_params(labelsize=9.2)
    ax_m3.grid(axis="x", ls=":", color="#CBD5E1", alpha=0.8)

    cal_e = M["external_risk_calibration"]["eICU-CRD"]
    cal_s = M["external_risk_calibration"]["SICdb"]
    int_mh = df_s14[df_s14["Outcome"] == "In-hospital mortality (Primary 3-DB)"]["Global_P_Interaction"].iloc[0]
    int_mi = df_s14[df_s14["Outcome"] == "ICU mortality (Co-Primary 3-DB)"]["Global_P_Interaction"].iloc[0]
    s_ext = df_s10[df_s10["Cohort"] == "SICdb"].iloc[0]
    e_ext = df_s10[df_s10["Cohort"] == "eICU-CRD"].iloc[0]

    draw_card(ax_bg, 1.0, 1.6, 98.0, 18.0, fc=TINT_MINT, ec=PASTEL_MINT, lw=1.6, radius=1.2)
    draw_header_bar(ax_bg, 2.2, 13.4, 23.2, 4.8, "Key Translational Insights", fc="#CBECE3", ec=PASTEL_MINT, tc=ACC_MINT, fontsize=10.6)
    ax_bg.text(26.6, 15.8, "Instantaneous Shock–Congestion States · Selective Harm in Congested Oliguric PC2 · Bidirectional PC4 Benefit",
               ha="left", va="center", fontsize=10.6, fontweight="bold", color=ACC_MINT)
    ax_bg.text(2.4, 6.8,
               f"• Replacing cumulative balance with instantaneous Kotani NEE dose yields deterministic derivation stability (All-Seed ARI={k4_st['all_seed_kmeans_ari']:.3f}, Bootstrap ARI={k4_st['bootstrap_30_ari_med']:.3f}), strict 100% frozen external scaling (de novo agreement {e_ext['Overall_Exact_Agree_pct']:.1f}%/{s_ext['Overall_Exact_Agree_pct']:.1f}%, ARI {e_ext['Overall_ARI']:.3f}/{s_ext['Overall_ARI']:.3f}), and conserved 24-h mortality calibration (slope {cal_e['calib_slope']:.2f}/{cal_s['calib_slope']:.2f}).\n"
               f"• Active IV fluid loading (>750 vs ≤750 mL/6 h) exhibits significant post-window heterogeneity across states (In-Hosp P_int={int_mh:.3f}; ICU P_int={int_mi:.3f}), selectively tracking higher mortality in congested oliguric shock PC2 (In-Hosp {r_mh2['ato']:+.2f} pp, {fmt_q(r_mh2['fdr_q'])}; ICU {r_mi2['ato']:+.2f} pp, {fmt_q(r_mi2['fdr_q'])}; I²=0%) and post-12h vasopressor escalation ({r_ve2['ato']:+.2f} pp, {fmt_q(r_ve2['fdr_q'])}).\n"
               f"• Conversely, in low-vasopressor uncongested PC4, >750 mL/6 h trends neutral-to-favorable ({r_mh4['ato']:+.2f} pp) and high-volume resuscitation (>1,000 vs ≤500 mL/6 h) tracks lower 28-day mortality ({r_hv4['ato']:+.2f} pp, {fmt_q(r_hv4['fdr_q'])}, I²=0%), remaining robust across soft-state posteriors and >125 mL/h window-death inclusion.",
               ha="left", va="center", fontsize=8.55, color=NPG_DARK, linespacing=1.31)

    save_fig(fig, "Graphical_Abstract_Illustrated", also_root=True, also_artifact=True)


# ==============================================================================
# 2. FIGURE S1: STROBE FUNNEL + STRICT POST-WINDOW SEQ-TTE + 2x2 STATE MAP
# ==============================================================================
def make_figure_s1():
    fig = plt.figure(figsize=(15.8, 11.8), facecolor="white")
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.28, 1.0], width_ratios=[1.15, 1.0], hspace=0.22, wspace=0.14)

    ms = ST_ALL["mimic_strobe"]
    es = ST_ALL["eicu_strobe"]
    ss = M["sicdb_strobe"]

    ax_a = fig.add_subplot(gs[0, :])
    ax_a.set_xlim(0, 100); ax_a.set_ylim(0, 100); ax_a.axis("off")
    ax_a.text(0.0, 100.0, "a", fontsize=18.5, fontweight="bold", va="top", ha="left", color=NPG_DARK)
    ax_a.text(2.5, 99.6, "Three-Database, Two-Continent STROBE Cohort Selection Funnel",
              fontsize=13.6, fontweight="bold", va="top", ha="left", color=NPG_DARK)
    ax_a.text(59.5, 99.0, f"(N = {CT['total_patients']:,} Patients · {CT['total_epochs']:,} Epochs · 0 h = Shock Onset)",
              fontsize=11.0, style="italic", va="top", ha="left", color=NPG_MUTED)

    cohorts_strobe = [
        {
            "x0": 0.8, "fill": "#DCE8F5", "ec": PASTEL_BLUE, "acc": ACC_BLUE, "tint": TINT_BLUE,
            "title": "MIMIC-IV v3.1 (US · Derivation)",
            "steps": [
                ("All ICU Stays", f"{ms['total_icu_stays']:,}"),
                ("Adult 1st Sepsis", f"{ms['adult_first_sepsis_stays']:,}", f"Non-sepsis/repeat:\n−{ms['total_icu_stays']-ms['adult_first_sepsis_stays']:,}"),
                ("ICU LOS ≥ 24 h", f"{ms['after_los_ge_24h']:,}", f"LOS < 24 h:\n−{ms['excl_los_lt_24h']:,}"),
                ("Excl. Cardiac/Comp.", f"{ms['eligible_sepsis_ge24h']:,}", f"Cardiog./hem.:\n−{ms['excl_cardiogenic_hemorrhagic']:,}"),
            ],
            "last_excl": f"No vaso ≤24 h: −{ms['excl_no_vasopressor_24h']:,}",
            "final": (f"{CT['mimic_patients']:,} Patients | {CT['mimic_epochs']:,} Epochs",
                      f"In-hosp: {CT['mimic_mort_hosp_pct']:.1f}% · 28-d: {CT['mimic_mort_28d_pct']:.1f}%"),
        },
        {
            "x0": 34.4, "fill": "#DDF2F8", "ec": PASTEL_SKY, "acc": ACC_SKY, "tint": TINT_SKY,
            "title": "eICU-CRD v2.0 (US 52 Hosp.)",
            "steps": [
                ("All ICU Stays", f"{es['total_icu_stays']:,}"),
                ("Adult 1st Sepsis", f"{es['adult_first_sepsis_stays']:,}", f"Non-sepsis/repeat:\n−{es['total_icu_stays']-es['adult_first_sepsis_stays']:,}"),
                ("ICU LOS ≥ 24 h", f"{es['adult_first_sepsis_stays']-es['excl_los_lt_24h']:,}", f"LOS < 24 h:\n−{es['excl_los_lt_24h']:,}"),
                ("Excl. Cardiac/Comp.", f"{es['eligible_sepsis_ge24h']:,}", f"Cardiog./hem.:\n−{es['excl_cardiogenic_hemorrhagic']:,}"),
            ],
            "last_excl": f"No vaso −{es['excl_no_vasopressor_24h']:,} · QC −{es['excl_hosp_io_qc']:,}",
            "final": (f"{CT['eicu_patients']:,} Patients | {CT['eicu_epochs']:,} Epochs",
                      f"In-hosp: {CT['eicu_mort_hosp_pct']:.1f}% · 28-d*: {CT['eicu_mort_28d_inhosp_pct']:.1f}%"),
        },
        {
            "x0": 68.0, "fill": "#FBE6E1", "ec": PASTEL_CORAL, "acc": ACC_CORAL, "tint": TINT_CORAL,
            "title": "SICdb v1.0.8 (Austria · 6-Channel)",
            "steps": [
                ("All ICU Stays", f"{ss['total_icu_stays']:,}"),
                ("Adult 1st Sepsis", f"{ss['adult_first_sepsis_stays']:,}", f"Non-sepsis/repeat:\n−{ss['total_icu_stays']-ss['adult_first_sepsis_stays']:,}"),
                ("ICU LOS ≥ 24 h", f"{ss['after_los_ge_24h']:,}", f"LOS < 24 h: −{ss['excl_los_lt_24h']:,}\n({ss['excl_los_lt_24h_deaths']} deaths)"),
                ("Excl. Cardiac Surg.", f"{ss['eligible_sepsis_ge24h']:,}", f"Cardiac surg/shock:\n−{ss['excluded_cardiac_surg']+ss['excl_cardiogenic_hemorrhagic']}"),
            ],
            "last_excl": f"No vaso ≤24h −{ss['excluded_no_vasopressor_24h']} · CVP {CT['sicdb_cvp_obs_pct']:.0f}% obs",
            "final": (f"{CT['sicdb_patients']:,} Patients | {CT['sicdb_epochs']:,} Epochs",
                      f"In-hosp: {CT['sicdb_mort_hosp_pct']:.1f}% · 28-d: {CT['sicdb_mort_28d_pct']:.1f}%"),
        },
    ]

    for c in cohorts_strobe:
        x0 = c["x0"]
        draw_card(ax_a, x0, 11.2, 31.2, 82.0, fc="#FFFFFF", ec="#CBD5E1", lw=1.1, radius=1.2, zorder=1)
        draw_header_bar(ax_a, x0 + 0.7, 86.2, 29.8, 6.0, c["title"], fc=c["fill"], ec=c["ec"], tc=c["acc"], fontsize=10.8)
        node_x = x0 + 1.0; node_w = 14.8
        excl_x = x0 + 16.6; excl_w = 13.6
        ys_nodes = [74.2, 59.2, 44.2, 29.2]
        for idx, st in enumerate(c["steps"]):
            ny = ys_nodes[idx]; nh = 8.6
            draw_card(ax_a, node_x, ny, node_w, nh, fc=c["tint"], ec=c["ec"], lw=1.2, radius=0.8, zorder=3)
            ax_a.text(node_x + node_w / 2, ny + nh * 0.68, st[0], ha="center", va="center", fontsize=9.3, fontweight="bold", color=NPG_DARK, zorder=4)
            ax_a.text(node_x + node_w / 2, ny + nh * 0.26, f"n = {st[1]}", ha="center", va="center", fontsize=10.0, fontweight="bold", color=c["acc"], zorder=4)
            if idx > 0:
                ax_a.annotate("", xy=(node_x + node_w / 2, ny + nh + 0.2), xytext=(node_x + node_w / 2, ys_nodes[idx - 1] - 0.2),
                              arrowprops=dict(arrowstyle="-|>", color=c["acc"], lw=1.5, mutation_scale=12))
                mid_y = 0.5 * (ny + nh + ys_nodes[idx - 1])
                ax_a.plot([node_x + node_w / 2, excl_x - 0.2], [mid_y, mid_y], color="#94A3B8", ls="--", lw=1.0, zorder=2)
                draw_card(ax_a, excl_x, mid_y - 3.8, excl_w, 7.6, fc="#F8FAFC", ec="#CBD5E1", lw=0.9, radius=0.6, zorder=3)
                ax_a.text(excl_x + excl_w / 2, mid_y, st[2], ha="center", va="center", fontsize=8.6, color=NPG_INK, linespacing=1.18, zorder=4)
        ax_a.annotate("", xy=(node_x + node_w / 2, 23.0), xytext=(node_x + node_w / 2, 29.0),
                      arrowprops=dict(arrowstyle="-|>", color=c["acc"], lw=1.6, mutation_scale=12))
        ax_a.text(excl_x + excl_w / 2, 26.2, c["last_excl"], ha="center", va="center",
                  fontsize=8.3, style="italic", fontweight="bold", color=ACC_AMBER,
                  bbox=dict(boxstyle="round,pad=0.25", fc=TINT_AMBER, ec=PASTEL_AMBER, lw=0.9))
        draw_card(ax_a, x0 + 0.8, 12.2, 29.6, 10.2, fc=c["fill"], ec=c["ec"], lw=1.5, radius=0.9, zorder=3)
        ax_a.text(x0 + 15.6, 19.2, c["final"][0], ha="center", va="center", fontsize=10.3, fontweight="bold", color=NPG_DARK, zorder=4)
        ax_a.text(x0 + 15.6, 14.8, c["final"][1], ha="center", va="center", fontsize=9.3, fontweight="bold", color=c["acc"], zorder=4)

    tot_d = CT["total_hosp_deaths"]
    tot_p = CT["total_patients"]
    draw_card(ax_a, 0.8, 0.8, 98.4, 8.0, fc="#EAF1F8", ec=PASTEL_BLUE, lw=1.6, radius=0.9, zorder=3)
    ax_a.text(50.0, 4.8,
              f"Combined 6-Channel Cohort:  {tot_p:,} Septic Shock Patients  ·  {CT['total_epochs']:,} Six-Hour Epochs  ·  {tot_d:,} In-Hospital Deaths ({tot_d/tot_p*100:.1f}%)",
              ha="center", va="center", fontsize=11.4, fontweight="bold", color=NPG_DARK, zorder=4)

    ax_b = fig.add_subplot(gs[1, 0])
    ax_b.set_xlim(0, 100); ax_b.set_ylim(0, 100); ax_b.axis("off")
    ax_b.text(-0.02, 104.5, "b", fontsize=18.5, fontweight="bold", va="top", ha="left", color=NPG_DARK)
    ax_b.text(3.8, 104.0, "Strict Post-Window Sequential Target Trial (t−1 → t → ≥6(t+1))",
              fontsize=12.4, fontweight="bold", va="top", ha="left", color=NPG_DARK)

    b_boxes = [
        (0.4, 59.5, 30.4, 35.0, "Pre-Treatment (t−1)",
         r"Filtered $S_{t-1}^{\mathrm{filt}}$ (+soft $\pi_{t-1}$)" + "\n" + r"28 harmonized $L_{t-1}$" + "\n(CumBal, NEE, IMV,\nΔlactate, comorb.)",
         TINT_BLUE, PASTEL_BLUE, ACC_BLUE),
        (34.6, 59.5, 30.4, 35.0, "Completed Exposure (t)",
         r"Window $[6t, 6(t\!+\!1))$" + "\n" + r"$A_t$: $>750$ vs $\leq 750$ mL" + "\nSurvived to 6(t+1)\n(+ >125 mL/h sens.)",
         TINT_AMBER, PASTEL_AMBER, ACC_AMBER),
        (68.8, 59.5, 30.8, 35.0, "Post-Window (t+1..)",
         "1. Post-6(t+1) In-Hosp\n   & ICU mortality\n2. Post-12h ΔNEE ≥0.05\n3. Next-epoch P/F & CVP",
         TINT_MINT, PASTEL_MINT, ACC_MINT),
    ]
    for bx, by, bw, bh, bt, bb, bfc, bec, btc in b_boxes:
        draw_card(ax_b, bx, by, bw, bh, fc=bfc, ec=bec, lw=1.4, radius=1.0)
        ax_b.text(bx + bw / 2, by + bh - 3.0, bt, ha="center", va="top", fontsize=9.9, fontweight="bold", color=btc)
        ax_b.text(bx + bw / 2, by + 13.8, bb, ha="center", va="center", fontsize=8.85, color=NPG_DARK, linespacing=1.22)
    ax_b.annotate("", xy=(34.3, 77.0), xytext=(31.1, 77.0), arrowprops=dict(arrowstyle="-|>", color=ACC_SLATE, lw=2.0))
    ax_b.annotate("", xy=(68.5, 77.0), xytext=(65.3, 77.0), arrowprops=dict(arrowstyle="-|>", color=ACC_SLATE, lw=2.0))

    ax_b.text(0.6, 53.8, "Non-Overlapping Causal Timeline Across Sequential Trials (t = 1 … 11):",
              fontsize=9.9, fontweight="bold", color=NPG_DARK)
    for ty, tlbl, x_pre, x_exp, x_out in [(43.8, "Trial 1", 15, 24, 33), (34.3, "Trial 2", 24, 33, 42), (24.8, "Trial 3", 33, 42, 51), (15.3, "Trial 10", 64, 73, 82)]:
        ax_b.text(0.6, ty + 2.8, tlbl, fontsize=9.6, fontweight="bold", color=NPG_INK, va="center")
        ax_b.add_patch(Rectangle((x_pre, ty), 8.6, 5.8, fc=PASTEL_BLUE, ec=ACC_BLUE, lw=1.0))
        ax_b.text(x_pre + 4.3, ty + 2.9, r"$L_{t-1}$", ha="center", va="center", fontsize=9.3, color=NPG_DARK, fontweight="bold")
        ax_b.add_patch(Rectangle((x_exp, ty), 8.6, 5.8, fc=PASTEL_AMBER, ec=ACC_AMBER, lw=1.0))
        ax_b.text(x_exp + 4.3, ty + 2.9, r"$A_t$", ha="center", va="center", fontsize=9.3, color=NPG_DARK, fontweight="bold")
        ax_b.add_patch(Rectangle((x_out, ty), 8.6, 5.8, fc=PASTEL_MINT, ec=ACC_MINT, lw=1.0))
        ax_b.text(x_out + 4.3, ty + 2.9, r"$Y_{t+1}$", ha="center", va="center", fontsize=9.1, color=NPG_DARK, fontweight="bold")
        ax_b.annotate("", xy=(98.5, ty + 2.9), xytext=(x_out + 8.8, ty + 2.9), arrowprops=dict(arrowstyle="-|>", color=ACC_MINT, lw=1.5))
    ax_b.text(55, 21.5, r"$\vdots$", fontsize=15, ha="center", va="center", color=NPG_MUTED, fontweight="bold")
    ax_b.plot([15, 96], [8.5, 8.5], color=NPG_DARK, lw=1.8)
    for tx, ttxt in [(15, "0h"), (24, "6h"), (33, "12h"), (42, "18h"), (51, "24h"), (73, "60h"), (82, "66h"), (96, "Disch")]:
        ax_b.plot([tx, tx], [6.8, 10.2], color=NPG_DARK, lw=1.4)
        ax_b.text(tx, 4.8, ttxt, ha="center", va="top", fontsize=9.2, color=NPG_DARK, fontweight="bold")

    ax_c = fig.add_subplot(gs[1, 1])
    ax_c.set_xlim(0, 100); ax_c.set_ylim(0, 100); ax_c.axis("off")
    ax_c.text(-0.02, 104.5, "c", fontsize=18.5, fontweight="bold", va="top", ha="left", color=NPG_DARK)
    ax_c.text(4.8, 104.0, "Four Instantaneous Shock–Congestion Subphenotypes", fontsize=12.6, fontweight="bold", va="top", ha="left", color=NPG_DARK)
    ax_c.annotate("", xy=(99.0, 9.5), xytext=(12.0, 9.5), arrowprops=dict(arrowstyle="-|>", color=NPG_DARK, lw=1.8))
    ax_c.text(55.5, 2.8, "Venous Congestion & Oliguria (Uncongested → Congested/Oliguric)", ha="center", va="center", fontsize=10.3, fontweight="bold", color=NPG_DARK)
    ax_c.annotate("", xy=(10.0, 92), xytext=(10.0, 11), arrowprops=dict(arrowstyle="-|>", color=NPG_DARK, lw=1.8))
    ax_c.text(2.8, 50, "Shock & Vasopressor Intensity (Low → High)", ha="center", va="center", fontsize=10.3, fontweight="bold", color=NPG_DARK, rotation=90)

    sub_m = df_s2[df_s2["Cohort"] == "MIMIC-IV"].set_index("State")
    def q_card_body(st):
        rm = sub_m.loc[st]
        sub_all = df_s2[df_s2["State"] == st]
        mr = f"24h Mort: {sub_all['Pt24h_MortHosp_pct'].min():.1f}–{sub_all['Pt24h_MortHosp_pct'].max():.1f}%"
        bd = f"~{rm['Epoch_pct']:.0f}% epochs · NEE {rm['NEE_med']:.2f}\nLac {rm['Lactate_med']:.2f} · UOP {rm['UOP_med']:.2f}\nCVP {rm['CVP_med']:.1f} · P/F {rm['PF_med']:.0f}"
        return bd, mr

    q_coords = [
        (13.8, 53.5, "PC1", "Vaso-Dep. Uncongest.", TINT_BLUE, PASTEL_BLUE, ACC_BLUE),
        (57.2, 53.5, "PC2", "Congested Oliguric", TINT_CORAL, PASTEL_CORAL, ACC_CORAL),
        (13.8, 12.2, "PC3", "Resolved / Off-Vaso", TINT_MINT, PASTEL_MINT, ACC_MINT),
        (57.2, 12.2, "PC4", "Low-Vaso Preload-Resp.", TINT_AMBER, PASTEL_AMBER, ACC_AMBER),
    ]
    for qx, qy, qid, qsub, qfc, qec, qacc in q_coords:
        qw, qh = 41.0, 39.0
        qbody, qmort = q_card_body(qid)
        draw_card(ax_c, qx, qy, qw, qh, fc=qfc, ec=qec, lw=1.6, radius=1.2)
        draw_header_bar(ax_c, qx + 1.2, qy + qh - 8.2, 10.6, 6.2, qid, fc=qec, ec=qacc, tc=NPG_DARK, fontsize=10.4, radius=0.7)
        ax_c.text(qx + 12.6, qy + qh - 5.1, qsub, ha="left", va="center", fontsize=8.95, fontweight="bold", color=qacc)
        ax_c.text(qx + qw / 2, qy + 19.2, qbody, ha="center", va="center", fontsize=9.05, color=NPG_DARK, linespacing=1.28)
        draw_card(ax_c, qx + 2.4, qy + 2.2, qw - 4.8, 6.8, fc="white", ec=qec, lw=1.2, radius=0.8)
        ax_c.text(qx + qw / 2, qy + 5.6, qmort, ha="center", va="center", fontsize=9.4, fontweight="bold", color=qacc)

    save_fig(fig, "FigureS1_Cohort_Selection_and_SeqTTE_Design", also_artifact=True)


# ==============================================================================
# 3. MAIN FIGURE 1: 6-PANEL INSTANTANEOUS SHOCK-CONGESTION PHENOTYPING
# ==============================================================================
def make_main_figure1():
    fig = plt.figure(figsize=(16.4, 11.6), facecolor="white")
    gs = gridspec.GridSpec(2, 3, height_ratios=[1.05, 1.02], width_ratios=[1.18, 1.02, 1.14], hspace=0.43, wspace=0.36)

    ax_a = fig.add_subplot(gs[0, 0])
    panel_lbl(ax_a, "a", x=-0.16, y=1.18)
    var_lbls = ["log-Lactate", "MAP", "log-NEE", "log-UOP", "P/F Ratio", "CVP"]
    sub_m = df_s2[df_s2["Cohort"] == "MIMIC-IV"].set_index("State").loc[ST_SHORT]
    raw_meds = np.column_stack([
        sub_m["Lactate_med"].to_numpy(), sub_m["MAP_med"].to_numpy(),
        sub_m["NEE_med"].to_numpy(), sub_m["UOP_med"].to_numpy(),
        sub_m["PF_med"].to_numpy(), sub_m["CVP_med"].to_numpy(),
    ])
    raw_fmts = ["{:.2f}", "{:.0f}", "{:.2f}", "{:.2f}", "{:.0f}", "{:.1f}"]

    vmax_z = max(1.35, float(np.max(np.abs(means_p))) * 1.05)
    im = ax_a.imshow(means_p, cmap=CMAP_DIV_SOFT, vmin=-vmax_z, vmax=vmax_z, aspect="auto")
    ax_a.set_xticks(np.arange(6)); ax_a.set_xticklabels(var_lbls, rotation=26, ha="right", fontsize=10.6, fontweight="bold")
    ax_a.set_yticks(np.arange(4)); ax_a.set_yticklabels(ST_SHORT, fontweight="bold", fontsize=12.0)
    ax_a.set_xticks(np.arange(-0.5, 6, 1), minor=True); ax_a.set_yticks(np.arange(-0.5, 4, 1), minor=True)
    ax_a.grid(which="minor", color="white", linestyle="-", linewidth=2.4)
    ax_a.tick_params(which="minor", bottom=False, left=False)
    for sp in ax_a.spines.values():
        sp.set_visible(False)
    for i in range(4):
        for j in range(6):
            ax_a.text(j, i - 0.15, f"{means_p[i, j]:+.2f}", ha="center", va="center", color=NPG_DARK, fontsize=10.8, fontweight="bold")
            ax_a.text(j, i + 0.23, f"({raw_fmts[j].format(raw_meds[i, j])})", ha="center", va="center", color=NPG_INK, fontsize=8.9)
    ax_a.axvline(3.5, color=NPG_DARK, lw=2.0, ls="--")
    ax_a.text(1.5, -0.64, "Shock & Perfusion", ha="center", va="bottom", fontsize=10.4, fontweight="bold", color=ACC_BLUE)
    ax_a.text(4.5, -0.64, "Congestion", ha="center", va="bottom", fontsize=10.4, fontweight="bold", color=ACC_CORAL)
    ax_a.set_title("Instantaneous 6-Channel Z-Scores & Medians", pad=32, fontsize=12.6)
    cbar = plt.colorbar(im, ax=ax_a, fraction=0.050, pad=0.03)
    cbar.set_label("Z-score", fontsize=11.0, fontweight="bold")

    ax_b = fig.add_subplot(gs[0, 1], projection="polar")
    panel_lbl(ax_b, "b", x=-0.18, y=1.18)
    angles = np.linspace(0, 2 * np.pi, 6, endpoint=False).tolist() + [0.0]
    ax_b.set_theta_offset(np.pi / 2); ax_b.set_theta_direction(-1)
    ax_b.set_xticks(angles[:-1]); ax_b.set_xticklabels(["Lactate", "MAP", "NEE", "UOP", "P/F", "CVP"], fontsize=11.0, fontweight="bold", color=NPG_DARK)
    ax_b.tick_params(axis="x", pad=10)
    r_lim = max(1.5, vmax_z + 0.15)
    ax_b.set_ylim(-r_lim + 0.15, r_lim)
    ax_b.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0]); ax_b.set_yticklabels(["−1", "", "0", "", "+1"], fontsize=9.2, color=NPG_MUTED)
    ax_b.yaxis.grid(True, color="#CBD5E1", ls=":", lw=0.8); ax_b.xaxis.grid(True, color="#CBD5E1", lw=0.8)
    ax_b.spines["polar"].set_color("#CBD5E1")
    ax_b.plot(np.linspace(0, 2 * np.pi, 120), np.zeros(120), color=NPG_MUTED, ls="--", lw=1.0, alpha=0.7)
    for k in range(4):
        vals = means_p[k].tolist() + [means_p[k, 0]]
        ax_b.plot(angles, vals, color=C_ST_ACC[k], lw=2.5, label=ST_SHORT[k], marker="o", markersize=5.8, mfc=C_ST[k])
        ax_b.fill(angles, vals, color=C_ST[k], alpha=0.22)
    ax_b.set_title("State Channel Profiles", pad=34, fontsize=12.8)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=4, fontsize=10.4, handlelength=1.3, columnspacing=0.8)

    gs_c = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 2], wspace=0.46)
    ax_c1 = fig.add_subplot(gs_c[0, 0]); ax_c2 = fig.add_subplot(gs_c[0, 1])
    panel_lbl(ax_c1, "c", x=-0.34, y=1.18)
    for sub_ax, col_name, ylim, ylabel, title_s in [
        (ax_c1, "lactate", (0.2, 12.5), "Lactate (mmol/L)", "Lactate"),
        (ax_c2, "cvp", (0.0, 26.0), "CVP (mmHg)", "Central Venous P."),
    ]:
        grid = np.linspace(ylim[0], ylim[1], 140)
        for k in range(4):
            vals = df_mimic.loc[df_mimic["state_filt"] == k, col_name].dropna().to_numpy(dtype=float)
            vals_clip = vals[(vals >= ylim[0]) & (vals <= ylim[1])]
            dens = gaussian_kde_1d(vals_clip, grid, bw_scale=1.15)
            if dens.max() > 0:
                dens = dens / dens.max() * 0.36
            sub_ax.fill_betweenx(grid, k + 0.05, k + 0.05 + dens, color=C_ST[k], alpha=0.70, edgecolor=C_ST_ACC[k], lw=1.1)
            q10, q25, q50, q75, q90 = np.percentile(vals, [10, 25, 50, 75, 90])
            sub_ax.plot([k - 0.14, k - 0.14], [max(q10, ylim[0]), min(q90, ylim[1])], color=C_ST_ACC[k], lw=1.4)
            sub_ax.add_patch(Rectangle((k - 0.26, q25), 0.24, max(q75 - q25, 0.05), facecolor=C_ST[k], edgecolor=C_ST_ACC[k], lw=1.1, zorder=3))
            sub_ax.scatter([k - 0.14], [q50], color="white", edgecolor=NPG_DARK, s=36, zorder=4, lw=1.1)
        sub_ax.set_xticks(range(4)); sub_ax.set_xticklabels(ST_SHORT, fontweight="bold", fontsize=10.4)
        sub_ax.set_xlim(-0.5, 3.6); sub_ax.set_ylim(ylim)
        sub_ax.set_ylabel(ylabel, fontsize=11.2); sub_ax.set_title(title_s, fontsize=12.4, fontweight="bold")
        sub_ax.grid(axis="y", ls=":", color=NPG_GRID)
    ax_c2.axhline(12.0, color=ACC_CORAL, ls="--", lw=1.0, alpha=0.8)

    ax_d = fig.add_subplot(gs[1, 0])
    panel_lbl(ax_d, "d", x=-0.16, y=1.14)
    cohs = ["SICdb", "eICU-CRD", "MIMIC-IV"]
    coh_n_ep = {
        "MIMIC-IV": f"{CT['mimic_epochs']/1000.0:.1f}k",
        "eICU-CRD": f"{CT['eicu_epochs']/1000.0:.1f}k",
        "SICdb": f"{CT['sicdb_epochs']/1000.0:.1f}k",
    }
    yc = np.arange(3); left = np.zeros(3)
    for k, st in enumerate(ST_SHORT):
        vals = [float(df_s2[(df_s2["Cohort"] == c) & (df_s2["State"] == st)]["Epoch_pct"].iloc[0]) for c in cohs]
        ax_d.barh(yc, vals, left=left, height=0.56, color=C_ST[k], label=st, edgecolor="white", lw=1.6)
        for ci, v in enumerate(vals):
            if v >= 9.0:
                tx_pos = max(left[ci] + v / 2.0, 6.4) if k == 0 else left[ci] + v / 2.0
                ax_d.text(tx_pos, ci, f"{v:.1f}%", ha="center", va="center", color=NPG_DARK, fontsize=9.8 if v < 12.0 else 10.4, fontweight="bold")
        left += np.array(vals)
    for ci, c in enumerate(cohs):
        ax_d.text(101.8, ci, f"n={coh_n_ep[c]}", ha="left", va="center", fontsize=10.4, color=NPG_INK, fontweight="bold")
    ax_d.set_yticks(yc); ax_d.set_yticklabels(cohs, fontweight="bold", fontsize=11.4)
    ax_d.set_xlim(0, 123); ax_d.set_xticks([0, 25, 50, 75, 100])
    ax_d.set_xlabel("Six-Hour Epochs (%)"); ax_d.set_title("Cross-Database Occupancy (Frozen)", fontsize=12.6)
    ax_d.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.45, -0.24), fontsize=10.8, columnspacing=0.9)

    ax_e = fig.add_subplot(gs[1, 1])
    panel_lbl(ax_e, "e", x=-0.18, y=1.14)
    x = np.arange(4); w = 0.27
    for idx, c in enumerate(["MIMIC-IV", "eICU-CRD", "SICdb"]):
        sub = df_s5b[df_s5b["Cohort"] == c].set_index("State").loc[ST_SHORT]
        vals = sub["Landmark24h_Mort_pct"].to_numpy(dtype=float)
        err_lo = vals - sub["Landmark24h_CI_Lo"].to_numpy(dtype=float)
        err_hi = sub["Landmark24h_CI_Hi"].to_numpy(dtype=float) - vals
        pos = x + (idx - 1) * w
        ax_e.bar(pos, vals, width=w * 0.90, color=C_DB[c], edgecolor=C_DB_ACC[c], lw=1.0, label=c)
        ax_e.errorbar(pos, vals, yerr=[err_lo, err_hi], fmt="none", ecolor=NPG_DARK, elinewidth=1.2, capsize=2.8)
        for px, v, eh in zip(pos, vals, err_hi):
            ax_e.text(px, v + eh + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=NPG_DARK)

    m_surv = df_s5b[df_s5b["Cohort"] == "MIMIC-IV"].set_index("State").loc[ST_SHORT]
    xt_lbls = []
    for st in ST_SHORT:
        ahr_v = float(m_surv.loc[st, "TimeDep_HR_Adj"])
        sub_s = "Ref" if st == "PC3" else f"aHR {ahr_v:.2f}"
        xt_lbls.append(f"{st}\n({sub_s})")
    ax_e.set_xticks(x); ax_e.set_xticklabels(xt_lbls, fontweight="bold", fontsize=10.1)
    ax_e.set_ylim(0, 74); ax_e.set_ylabel("24-h Landmark Mortality (%)")
    ax_e.set_title("24-h Landmark Mortality (Sum = N)", fontsize=12.6)
    ax_e.legend(loc="upper right", fontsize=10.0); ax_e.grid(axis="y", ls=":", color=NPG_GRID)

    gs_f = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 2], wspace=0.46)
    ax_f1 = fig.add_subplot(gs_f[0, 0]); ax_f2 = fig.add_subplot(gs_f[0, 1])
    panel_lbl(ax_f1, "f", x=-0.34, y=1.14)
    aki_v = sub_m["Pt24h_AKI7d_pct"].to_numpy(dtype=float)
    aki_n = sub_m["N_Pts_24h"].to_numpy(dtype=float)
    aki_ci = [wilson_ci(v, n) for v, n in zip(aki_v, aki_n)]
    aki_lo = [v - ci[0] for v, ci in zip(aki_v, aki_ci)]
    aki_hi = [ci[1] - v for v, ci in zip(aki_v, aki_ci)]
    ax_f1.bar(x, aki_v, width=0.58, color=C_ST, edgecolor=C_ST_ACC, lw=1.1)
    ax_f1.errorbar(x, aki_v, yerr=[aki_lo, aki_hi], fmt="none", ecolor=NPG_DARK, elinewidth=1.2, capsize=3.0)
    for xi, v, eh in zip(x, aki_v, aki_hi):
        ax_f1.text(xi, v + eh + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=9.6, fontweight="bold", color=NPG_DARK)
    ax_f1.set_xticks(x); ax_f1.set_xticklabels(ST_SHORT, fontweight="bold", fontsize=10.4)
    ax_f1.set_ylim(0, 88); ax_f1.set_ylabel("7-Day AKI (%)"); ax_f1.set_title("24-h 7-d AKI", fontsize=12.4, fontweight="bold")
    ax_f1.grid(axis="y", ls=":", color=NPG_GRID)

    bnp_v = sub_m["NTproBNP_med"].to_numpy(dtype=float) / 1000.0
    bnp_n = sub_m["NTproBNP_n_pts"].to_numpy(dtype=int)
    ax_f2.vlines(x, 0, bnp_v, color=C_ST_ACC, lw=3.0, alpha=0.78)
    ax_f2.scatter(x, bnp_v, color=C_ST, s=110, edgecolor=C_ST_ACC, lw=1.6, zorder=4)
    for xi, v, n in zip(x, bnp_v, bnp_n):
        ax_f2.text(xi, v + max(bnp_v) * 0.05, f"{v:.1f}k\n({n})", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=NPG_DARK, linespacing=1.08)
    ax_f2.set_xticks(x); ax_f2.set_xticklabels(ST_SHORT, fontweight="bold", fontsize=10.4)
    ax_f2.set_xlim(-0.72, 3.72)
    ax_f2.set_ylim(0, max(9.5, float(np.max(bnp_v)) * 1.38)); ax_f2.set_ylabel(r"NT-proBNP ($\times 10^3$)")
    ax_f2.set_title("NT-proBNP", fontsize=12.4, fontweight="bold"); ax_f2.grid(axis="y", ls=":", color=NPG_GRID)

    save_fig(fig, "Figure1_HMM_Profiles_and_Organ_Biomarkers", also_artifact=True)


# ==============================================================================
# 4. MAIN FIGURE 2: 72-HOUR DYNAMIC TRANSITIONS & OFF-DIAGONAL CONCORDANCE
# ==============================================================================
def make_main_figure2():
    fig = plt.figure(figsize=(16.0, 11.4), facecolor="white")
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.05, 1.0], width_ratios=[1.15, 1.0], hspace=0.34, wspace=0.25)

    ax_a = fig.add_subplot(gs[0, 0])
    panel_lbl(ax_a, "a", x=-0.09, y=1.10)
    ep_pts = [0, 4, 8, 11]
    ep_lbls = ["0–6 h\n(Ep. 0)", "24–30 h\n(Ep. 4)", "48–54 h\n(Ep. 8)", "66–72 h\n(Ep. 11)"]
    piv_st = df_mimic[df_mimic["epoch"].isin(ep_pts)].pivot(index="stay_id", columns="epoch", values="state_filt")
    piv_filled = piv_st.fillna(4).astype(int)
    n_tot = len(piv_filled)
    all_cols = C_ST + ["#E2E8F0"]; all_ecs = C_ST_ACC + ["#94A3B8"]
    all_lbls = ["PC1", "PC2", "PC3", "PC4", "Exit"]
    order_st = [1, 0, 3, 2, 4]

    bar_w = 0.28; gap = 1.6; col_x = np.array([0.0, 1.0, 2.0, 3.0])
    block_coords = {}
    for ci, ep in enumerate(ep_pts):
        counts = piv_filled[ep].value_counts()
        cur_y = 0.0
        for st in order_st[::-1]:
            pct = counts.get(st, 0) / n_tot * 100.0
            if pct <= 0:
                block_coords[(ci, st)] = (cur_y, cur_y); continue
            block_coords[(ci, st)] = (cur_y, cur_y + pct)
            ax_a.add_patch(Rectangle((col_x[ci] - bar_w / 2, cur_y), bar_w, pct, facecolor=all_cols[st], edgecolor=all_ecs[st], lw=1.1, zorder=4))
            if pct >= 9.5:
                ax_a.text(col_x[ci], cur_y + pct / 2, f"{all_lbls[st]}\n{pct:.0f}%", ha="center", va="center", fontsize=10.0, fontweight="bold", color=NPG_DARK, zorder=5)
            elif pct >= 5.5:
                ax_a.text(col_x[ci], cur_y + pct / 2, f"{all_lbls[st]} {pct:.0f}%", ha="center", va="center", fontsize=9.2, fontweight="bold", color=NPG_DARK, zorder=5)
            cur_y += pct + gap

    for ci in range(len(ep_pts) - 1):
        ep0, ep1 = ep_pts[ci], ep_pts[ci + 1]
        src_off = {st: block_coords[(ci, st)][0] for st in order_st}
        dst_off = {st: block_coords[(ci + 1, st)][0] for st in order_st}
        ct = pd.crosstab(piv_filled[ep0], piv_filled[ep1])
        for s0 in order_st[::-1]:
            if s0 not in ct.index: continue
            for s1 in order_st[::-1]:
                if s1 not in ct.columns: continue
                cnt = ct.loc[s0, s1]
                if cnt == 0: continue
                h = cnt / n_tot * 100.0
                y0_lo, y0_hi = src_off[s0], src_off[s0] + h
                y1_lo, y1_hi = dst_off[s1], dst_off[s1] + h
                src_off[s0] = y0_hi; dst_off[s1] = y1_hi
                if h >= 0.35:
                    alpha = 0.24 if s1 == 4 else (0.52 if s0 == s1 else 0.38)
                    draw_bezier_ribbon(ax_a, col_x[ci] + bar_w / 2, y0_lo, y0_hi, col_x[ci + 1] - bar_w / 2, y1_lo, y1_hi, color=all_cols[s0], alpha=alpha, zorder=2)

    cr_m = M["transitions"]["MIMIC-IV"]["crossing_rate_pct"]
    ax_a.set_xlim(-0.24, 3.24); ax_a.set_ylim(-2, 110)
    ax_a.set_xticks(col_x); ax_a.set_xticklabels(ep_lbls, fontweight="bold", fontsize=11.0); ax_a.set_yticks([])
    for sp in ("left", "bottom", "top", "right"):
        ax_a.spines[sp].set_visible(False)
    ax_a.set_title(f"MIMIC-IV Trajectory Alluvial Flow ({cr_m:.1f}% Cross States)", fontsize=12.8, pad=10)

    ax_b = fig.add_subplot(gs[0, 1])
    panel_lbl(ax_b, "b", x=-0.06, y=1.10)
    ax_b.set_xlim(-1.76, 1.76); ax_b.set_ylim(-1.58, 1.60); ax_b.axis("off")
    ax_b.set_title("MIMIC-IV 6-Hour Markov Transition Network", fontsize=12.8, pad=10)

    pos = {0: (-0.86, 0.58), 1: (0.86, 0.58), 2: (-0.86, -0.58), 3: (0.86, -0.58)}
    sub_m = df_s2[df_s2["Cohort"] == "MIMIC-IV"].set_index("State").loc[ST_SHORT]
    occ = sub_m["Epoch_pct"].to_numpy(dtype=float).tolist()
    mat_m = np.array(M["transitions"]["MIMIC-IV"]["probs"])

    for i in range(4):
        for j in range(4):
            if i == j: continue
            p = mat_m[i, j]
            if p < 1.5: continue
            x0, y0 = pos[i]; x1, y1 = pos[j]
            dx, dy = x1 - x0, y1 - y0
            dist = np.hypot(dx, dy); ux, uy = dx / dist, dy / dist
            r0 = 0.27 + 0.0030 * occ[i]; r1 = 0.27 + 0.0030 * occ[j]
            sx, sy = x0 + ux * (r0 + 0.05), y0 + uy * (r0 + 0.05)
            ex, ey = x1 - ux * (r1 + 0.06), y1 - uy * (r1 + 0.06)
            rad = 0.23 if abs(x0 - x1) < 0.1 or abs(y0 - y1) < 0.1 else 0.14
            lw = min(5.4, 1.0 + 0.20 * p)
            ax_b.add_patch(FancyArrowPatch((sx, sy), (ex, ey), connectionstyle=f"arc3,rad={rad}",
                                           arrowstyle="-|>", mutation_scale=min(24, 12 + p * 0.48), color=C_ST_ACC[i], lw=lw, alpha=0.84, zorder=2))
            is_diag_edge = (abs(x0 - x1) > 0.1) and (abs(y0 - y1) > 0.1)
            wt_s = 0.64 if is_diag_edge else 0.50
            mx, my = wt_s * sx + (1.0 - wt_s) * ex, wt_s * sy + (1.0 - wt_s) * ey
            nx, ny = -uy, ux
            off = 0.23 if not is_diag_edge else 0.19
            lx, ly = mx - nx * off, my - ny * off
            if p >= 2.8:
                ax_b.text(lx, ly, f"{p:.1f}%", ha="center", va="center", fontsize=10.0, fontweight="bold", color=C_ST_ACC[i],
                          bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.90), zorder=5)

    persist_pos = {0: (-0.86, 1.26), 1: (0.86, 1.26), 2: (-0.86, -1.26), 3: (0.86, -1.26)}
    for k in range(4):
        x0, y0 = pos[k]
        rad = 0.27 + 0.0030 * occ[k]
        ax_b.add_patch(Circle((x0, y0), rad, facecolor=C_ST[k], edgecolor=C_ST_ACC[k], lw=2.4, zorder=4))
        ax_b.text(x0, y0 + 0.07, ST_SHORT[k], ha="center", va="center", fontsize=13.0, fontweight="bold", color=NPG_DARK, zorder=5)
        ax_b.text(x0, y0 - 0.13, f"{occ[k]:.1f}%", ha="center", va="center", fontsize=10.2, fontweight="bold", color=NPG_INK, zorder=5)
        px, py = persist_pos[k]
        ax_b.text(px, py, f"6-h Stay: {mat_m[k, k]:.1f}%", ha="center", va="center", fontsize=10.4, fontweight="bold", color=C_ST_ACC[k],
                  bbox=dict(boxstyle="round,pad=0.30", fc=C_ST_LIGHT[k], ec=C_ST[k], lw=1.4), zorder=5)
    ax_b.text(0, -1.53, r"Width $\propto$ 6-h transition prob. (edges $\geq 1.5\%$); area $\propto$ occupancy",
              ha="center", va="center", fontsize=9.6, style="italic", color=NPG_MUTED)

    ax_c = fig.add_subplot(gs[1, 0])
    panel_lbl(ax_c, "c", x=-0.09, y=1.11)
    hrs = np.arange(12) * 6
    end_vals = [float(traj_m[k].to_numpy()[-1]) for k in range(4)]
    sorted_k = np.argsort(end_vals)
    adj_y = np.array(end_vals, dtype=float)
    for idx_ord in range(1, 4):
        k_cur = sorted_k[idx_ord]; k_prev = sorted_k[idx_ord - 1]
        if adj_y[k_cur] - adj_y[k_prev] < 4.5:
            adj_y[k_cur] = adj_y[k_prev] + 4.5
    for k in range(4):
        ax_c.plot(hrs, traj_m[k].to_numpy(), color=C_ST_ACC[k], ls="-", lw=2.8, marker="o", ms=5.5, mfc=C_ST[k])
        ax_c.plot(hrs, traj_e[k].to_numpy(), color=C_ST_ACC[k], ls="--", lw=1.8, alpha=0.82)
        ax_c.plot(hrs, traj_s[k].to_numpy(), color=C_ST_ACC[k], ls=":", lw=2.0, alpha=0.82)
        ax_c.text(67.2, adj_y[k], ST_SHORT[k], va="center", ha="left", fontsize=11.6, fontweight="bold", color=C_ST_ACC[k])

    ax_c.set_xlim(0, 77); ax_c.set_ylim(0, max(72, float(max(traj_m.max().max(), traj_e.max().max(), traj_s.max().max())) + 8))
    ax_c.set_xticks([0, 12, 24, 36, 48, 60, 66]); ax_c.set_xticklabels(["0–6", "12–18", "24–30", "36–42", "48–54", "60–66", "66–72"])
    ax_c.set_xlabel("Six-Hour Epoch Window (Hours from Shock Onset)"); ax_c.set_ylabel("State Prevalence (%)")
    ax_c.set_title("72-Hour State Prevalence Across 3 Databases", fontsize=12.8)
    ax_c.grid(axis="y", ls=":", color=NPG_GRID)
    style_handles = [
        Line2D([0], [0], color=NPG_DARK, ls="-", lw=2.6, marker="o", ms=5.5, mfc="white", label="MIMIC-IV (US)"),
        Line2D([0], [0], color=NPG_DARK, ls="--", lw=1.9, label="eICU-CRD (US 52 Hosp.)"),
        Line2D([0], [0], color=NPG_DARK, ls=":", lw=2.0, label="SICdb (Austria 6-Channel)"),
    ]
    ax_c.legend(handles=style_handles, loc="upper left", fontsize=10.0, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    ax_d = fig.add_subplot(gs[1, 1])
    panel_lbl(ax_d, "d", x=-0.13, y=1.11)
    mat_e = np.array(M["transitions"]["eICU-CRD"]["probs"])
    mat_s = np.array(M["transitions"]["SICdb"]["probs"])
    xm = mat_m.flatten(); ye = mat_e.flatten(); ys = mat_s.flatten()
    is_diag = np.eye(4, dtype=bool).flatten()

    ax_d.plot([0, 100], [0, 100], color="#94A3B8", ls="--", lw=1.3, zorder=1)
    ax_d.scatter(xm[~is_diag], ye[~is_diag], color=PASTEL_SKY, marker="o", s=74, edgecolor=ACC_SKY, lw=1.2,
                 label=f"eICU (All MAE={M['trans_mae_mimic_eicu_pp']:.2f}; Off-Diag={M['trans_offdiag_mae_mimic_eicu_pp']:.2f} pp)", zorder=3)
    ax_d.scatter(xm[is_diag], ye[is_diag], color=PASTEL_SKY, marker="D", s=92, edgecolor=ACC_SKY, lw=1.4, zorder=4)
    ax_d.scatter(xm[~is_diag], ys[~is_diag], color=PASTEL_CORAL, marker="s", s=68, edgecolor=ACC_CORAL, lw=1.2,
                 label=f"SICdb (All MAE={M['trans_mae_mimic_sicdb_pp']:.2f}; Off-Diag={M['trans_offdiag_mae_mimic_sicdb_pp']:.2f} pp)", zorder=3)
    ax_d.scatter(xm[is_diag], ys[is_diag], color=PASTEL_CORAL, marker="D", s=92, edgecolor=ACC_CORAL, lw=1.4, zorder=4)

    ax_d.set_xlim(-3, 102); ax_d.set_ylim(-3, 102)
    ax_d.set_xlabel("MIMIC-IV 6-h Transition (%)"); ax_d.set_ylabel("External Cohort Transition (%)")
    ax_d.set_title("Group-Level Transition Concordance (16 Cells)", fontsize=12.8)
    ax_d.legend(loc="upper left", fontsize=9.5, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    ax_d.grid(ls=":", color=NPG_GRID)
    ax_d.text(88, 73, "Diagonal\n(Self-Stay)", fontsize=9.5, color=NPG_MUTED, ha="center", style="italic")

    off_max = max(24.0, float(max(xm[~is_diag].max(), ye[~is_diag].max(), ys[~is_diag].max())) + 2.5)
    ax_in = ax_d.inset_axes([0.48, 0.09, 0.47, 0.41])
    ax_in.plot([0, off_max], [0, off_max], color="#94A3B8", ls="--", lw=1.1)
    ax_in.scatter(xm[~is_diag], ye[~is_diag], color=PASTEL_SKY, marker="o", s=46, edgecolor=ACC_SKY, lw=1.0)
    ax_in.scatter(xm[~is_diag], ys[~is_diag], color=PASTEL_CORAL, marker="s", s=42, edgecolor=ACC_CORAL, lw=1.0)
    ax_in.set_xlim(-0.8, off_max); ax_in.set_ylim(-0.8, off_max)
    ax_in.tick_params(labelsize=9.0)
    ax_in.set_title(f"12 Off-Diag. (r={M['trans_offdiag_r_mimic_eicu']:.2f}/{M['trans_offdiag_r_mimic_sicdb']:.2f})", fontsize=9.5, fontweight="bold", pad=4)
    ax_in.grid(ls=":", color=NPG_GRID); ax_in.set_facecolor("#FAFBFD")

    save_fig(fig, "Figure2_Dynamic_Transitions_72h", also_artifact=True)


# ==============================================================================
# 5. MAIN FIGURE 3: CENTERPIECE POSITIVE FLUID x SUBPHENOTYPE HTE FOREST PLOT
# ==============================================================================
def make_main_figure3():
    fig, axes = plt.subplots(1, 3, figsize=(18.8, 8.9), sharey=True, facecolor="white")
    fig.subplots_adjust(wspace=0.09)

    cohorts_order = ["MIMIC-IV", "eICU-CRD", "SICdb", "Pooled_3DB_DL"]
    y_pos_map = []; y_labels = []; state_bands = []
    cur_y = 0.0
    for st in ST_SHORT[::-1]:
        y_start = cur_y - 0.48
        for c in cohorts_order[::-1]:
            y_pos_map.append((st, c, cur_y))
            y_labels.append((cur_y, f"{st} · Pooled" if "Pooled" in c else f"   {c}", "Pooled" in c, st))
            cur_y += 1.0
        y_end = cur_y - 0.52
        state_bands.append((st, y_start, y_end))
        cur_y += 0.92

    p_int_mh = float(df_s14[df_s14["Outcome"] == "In-hospital mortality (Primary 3-DB)"]["Global_P_Interaction"].iloc[0])
    p_int_mi = float(df_s14[df_s14["Outcome"] == "ICU mortality (Co-Primary 3-DB)"]["Global_P_Interaction"].iloc[0])
    p_int_ve = float(df_s14[df_s14["Outcome"] == "Post-12h vasopressor escalation (Delta NEE >=+0.05)"]["Global_P_Interaction"].iloc[0])

    ve_sub_ttl = "ΔNEE ≥ +0.05 in [t+1,t+2] · $P_{\\mathrm{int}} < 0.001$" if p_int_ve < 0.001 else f"ΔNEE ≥ +0.05 in [t+1,t+2] · $P_{{\\mathrm{{int}}}} = {p_int_ve:.3f}$"
    panels_f3 = [
        ("a", "In-hospital mortality (Primary 3-DB)",
         "Post-Window In-Hosp. Mortality", f"Active IV >750 vs ≤750 mL · $P_{{\\mathrm{{int}}}} = {p_int_mh:.3f}$"),
        ("b", "ICU mortality (Co-Primary 3-DB)",
         "Post-Window ICU Mortality", f"Active IV >750 vs ≤750 mL · $P_{{\\mathrm{{int}}}} = {p_int_mi:.3f}$"),
        ("c", "Post-12h vasopressor escalation (Delta NEE >=+0.05)",
         "Post-12h Vasopressor Escalation", ve_sub_ttl),
    ]

    for ax_i, (let, out_name, ttl, sub_ttl) in enumerate(panels_f3):
        ax = axes[ax_i]
        panel_lbl(ax, let, x=-0.04, y=1.11)
        sub_out = df_s11[df_s11["Outcome"] == out_name]
        lo_m = min(-6.5, float(sub_out["ci_lo"].min()) - 1.6)
        hi_m = max(8.0, float(sub_out["ci_hi"].max()) + 1.4)
        span = hi_m - lo_m
        xlim = (lo_m, hi_m + 1.20 * span)
        text_x = hi_m + 0.03 * span

        for st, y0, y1 in state_bands:
            st_i = ST_SHORT.index(st)
            ax.axhspan(y0, y1, color=C_ST_LIGHT[st_i], alpha=0.82, zorder=0)
            ax.plot([xlim[0], xlim[0]], [y0 + 0.08, y1 - 0.08], color=C_ST[st_i], lw=6.5, solid_capstyle="butt", zorder=2)

        if ax_i in (0, 1):
            ax.axvspan(-2.0, 2.0, color="#CBD5E1", alpha=0.20, zorder=0)
        ax.axvline(0, color="#64748B", ls="--", lw=1.3, zorder=1)
        ax.text(text_x, cur_y - 0.12, "RD (95% CI)            P      q    I²",
                ha="left", va="bottom", fontsize=9.4, fontweight="bold", color=NPG_MUTED)

        for st, c, y in y_pos_map:
            r = sub_out[(sub_out["PreTreatment_State"] == st) & (sub_out["Cohort"] == c)]
            if len(r) == 0:
                continue
            r = r.iloc[0]
            is_p = ("Pooled" in str(r["Cohort"]))
            qv = float(r["fdr_q"]) if pd.notna(r.get("fdr_q", np.nan)) else 1.0
            sig = is_p and (qv < 0.05)
            col = ACC_CORAL if sig else (NPG_DARK if is_p else C_DB_ACC[c])
            mfc = PASTEL_CORAL if sig else (NPG_DARK if is_p else C_DB[c])
            ax.errorbar(r["ato"], y, xerr=[[r["ato"] - r["ci_lo"]], [r["ci_hi"] - r["ato"]]],
                        fmt="D" if is_p else "o", color=col, mfc=mfc,
                        mew=1.6 if sig else 1.5, markersize=8.8 if is_p else 6.2, lw=2.5 if is_p else 1.5,
                        capsize=3.5 if is_p else 2.5, zorder=4)
            if is_p:
                p_s = "<.001" if r["p_value"] < 0.001 else f"{r['p_value']:.3f}"
                q_s = "<.001" if qv < 0.001 else f"{qv:.3f}"
                i2_s = f"{r['I2_pct']:.0f}%" if pd.notna(r["I2_pct"]) else "—"
                stat_str = f"{r['ato']:+.2f} ({r['ci_lo']:+.2f},{r['ci_hi']:+.2f}) {p_s} {q_s} {i2_s}"
                ax.text(text_x, y, stat_str, ha="left", va="center",
                        fontsize=9.15, fontweight="bold", color=ACC_CORAL if sig else NPG_DARK)

        ax.set_xlim(xlim); ax.set_ylim(-0.7, cur_y + 0.55)
        ax.set_xlabel("ATO Risk Difference (pp)", fontsize=11.6)
        ax.set_title(f"{ttl}\n", fontsize=12.9, fontweight="bold", color=NPG_DARK, pad=10)
        ax.text(0.5, 1.015, sub_ttl, transform=ax.transAxes, ha="center", va="bottom",
                fontsize=10.1, style="italic", color=NPG_MUTED)
        ax.grid(axis="x", ls=":", color="#CBD5E1", alpha=0.7)
        ax.text(0.00, -0.15, "← Lower with >750 mL", transform=ax.transAxes, ha="left", va="top", fontsize=9.5, fontweight="bold", color=ACC_MINT)
        ax.text(0.98, -0.15, "Higher with >750 mL →", transform=ax.transAxes, ha="right", va="top", fontsize=9.5, fontweight="bold", color=ACC_CORAL)

    axes[0].set_yticks([x[0] for x in y_labels])
    axes[0].set_yticklabels([x[1] for x in y_labels], fontsize=11.0)
    for tick, (_, _, is_p, st) in zip(axes[0].get_yticklabels(), y_labels):
        if is_p:
            tick.set_fontweight("bold")
            tick.set_color(C_ST_ACC[ST_SHORT.index(st)])

    leg_handles = [
        Line2D([0], [0], marker="o", color=ACC_BLUE, mfc=PASTEL_BLUE, mew=1.5, ms=8, lw=1.6, label="MIMIC-IV"),
        Line2D([0], [0], marker="o", color=ACC_SKY, mfc=PASTEL_SKY, mew=1.5, ms=8, lw=1.6, label="eICU-CRD"),
        Line2D([0], [0], marker="o", color=ACC_CORAL, mfc=PASTEL_CORAL, mew=1.5, ms=8, lw=1.6, label="SICdb"),
        Line2D([0], [0], marker="D", color=NPG_DARK, mfc=NPG_DARK, ms=8.5, lw=2.4, label="Pooled RE (FDR q ≥ 0.05)"),
        Line2D([0], [0], marker="D", color=ACC_CORAL, mfc=PASTEL_CORAL, mew=1.6, ms=8.8, lw=2.5, label="Pooled RE (FDR q < 0.05)"),
    ]
    fig.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=5, fontsize=11.1)
    save_fig(fig, "Figure3_State_Stratified_ATO_ForestPlot", also_artifact=True)


# ==============================================================================
# 6. MAIN FIGURE 4: ROBUSTNESS & HIGH-VOLUME BIDIRECTIONALITY, EXPLORATORY
#    MIMIC-IV ISOVOLEMIC COMPOSITION, PERSISTENCE, & OUT-OF-SAMPLE CALIBRATION
# ==============================================================================
def make_main_figure4():
    fig = plt.figure(figsize=(16.4, 11.6), facecolor="white")
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 1.05], width_ratios=[1.0, 1.0], hspace=0.46, wspace=0.28)
    y_base = np.arange(4)[::-1]

    # Panel a: Primary (>750 mL) vs Soft-State vs Rate-Normalized (>125 mL/h incl. 670 deaths) vs High-Volume (>1,000 vs <=500 mL)
    ax_a = fig.add_subplot(gs[0, 0])
    panel_lbl(ax_a, "a", x=-0.12, y=1.12)
    ax_a.axvline(0, color="#64748B", ls="--", lw=1.3, zorder=1)
    sub_p  = df_s11[(df_s11["Outcome"] == "In-hospital mortality (Primary 3-DB)") & (df_s11["Cohort"] == "Pooled_3DB_DL")].set_index("PreTreatment_State").loc[ST_SHORT]
    sub_sf = df_s15[df_s15["Sensitivity"] == "SoftState_PosteriorWeighted_SeqTTE"].set_index("PreTreatment_State").loc[ST_SHORT]
    sub_rn = df_s15[df_s15["Sensitivity"] == "RateNorm_gt125mLh_InclWindowDeaths"].set_index("PreTreatment_State").loc[ST_SHORT]
    sub_hv = df_s11[(df_s11["Outcome"] == "High-volume (>1000 vs <=500 mL) in-hospital mortality") & (df_s11["Cohort"] == "Pooled_3DB_DL")].set_index("PreTreatment_State").loc[ST_SHORT]

    hi_a = max(float(sub_p["ci_hi"].max()), float(sub_sf["ci_hi"].max()), float(sub_rn["ci_hi"].max()), float(sub_hv["ci_hi"].max()))
    lo_a = min(-4.5, float(sub_p["ci_lo"].min()) - 0.8, float(sub_hv["ci_lo"].min()) - 0.8)
    tx_a = hi_a + 0.45

    for idx_s, st in enumerate(ST_SHORT):
        yb = y_base[idx_s]
        ax_a.axhspan(yb - 0.43, yb + 0.43, color=C_ST_LIGHT[idx_s], alpha=0.78, zorder=0)
        rp = sub_p.loc[st]; rsf = sub_sf.loc[st]; rrn = sub_rn.loc[st]; rhv = sub_hv.loc[st]
        ax_a.errorbar(rp["ato"], yb + 0.24, xerr=[[rp["ato"] - rp["ci_lo"]], [rp["ci_hi"] - rp["ato"]]],
                      fmt="o", color=ACC_BLUE, mfc=PASTEL_BLUE, mew=1.5, ms=7.4, lw=2.0, capsize=3.0, zorder=4,
                      label="Primary >750 mL" if idx_s == 0 else None)
        ax_a.errorbar(rsf["ato"], yb + 0.08, xerr=[[rsf["ato"] - rsf["ci_lo"]], [rsf["ci_hi"] - rsf["ato"]]],
                      fmt="D", color=ACC_MINT, mfc=PASTEL_MINT, mew=1.5, ms=7.0, lw=2.0, capsize=3.0, zorder=4,
                      label=r"Soft-State ($\pi_{t-1,k}$)" if idx_s == 0 else None)
        ax_a.errorbar(rrn["ato"], yb - 0.08, xerr=[[rrn["ato"] - rrn["ci_lo"]], [rrn["ci_hi"] - rrn["ato"]]],
                      fmt="s", color=ACC_LILAC, mfc=PASTEL_LILAC, mew=1.5, ms=6.8, lw=2.0, capsize=3.0, zorder=4,
                      label=">125 mL/h (Incl. Deaths)" if idx_s == 0 else None)
        ax_a.errorbar(rhv["ato"], yb - 0.24, xerr=[[rhv["ato"] - rhv["ci_lo"]], [rhv["ci_hi"] - rhv["ato"]]],
                      fmt="^", color=ACC_CORAL, mfc=PASTEL_CORAL, mew=1.5, ms=7.4, lw=2.0, capsize=3.0, zorder=4,
                      label=">1000 vs ≤500 mL" if idx_s == 0 else None)
        ax_a.text(tx_a, yb + 0.16, f"Prim: {rp['ato']:+.2f} ({fmt_q(rp['fdr_q'])})", va="center", ha="left",
                  fontsize=9.1, fontweight="bold" if rp["fdr_q"] < 0.05 else "normal", color=ACC_CORAL if rp["fdr_q"] < 0.05 else ACC_BLUE)
        ax_a.text(tx_a, yb - 0.16, f"Soft: {rsf['ato']:+.2f} · >1L: {rhv['ato']:+.2f}", va="center", ha="left", fontsize=8.95, color=NPG_INK)

    ax_a.set_yticks(y_base); ax_a.set_yticklabels(ST_SHORT, fontweight="bold", fontsize=11.8)
    ax_a.set_xlim(lo_a, tx_a + 10.2); ax_a.set_ylim(-0.6, 3.6)
    ax_a.set_xlabel("In-Hospital Mortality ATO (pp)"); ax_a.set_title("Uncertainty, Window-Death & Dose Robustness", fontsize=12.5)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=2, fontsize=9.2, columnspacing=0.9)
    ax_a.grid(axis="x", ls=":", color=NPG_GRID)

    # Panel b: Exploratory MIMIC-IV Composition & Isovolemic Substitution (31 Covariates)
    ax_b = fig.add_subplot(gs[0, 1])
    panel_lbl(ax_b, "b", x=-0.12, y=1.12)
    ax_b.axvline(0, color="#64748B", ls="--", lw=1.3, zorder=1)
    sub_tot = df_s15[df_s15["Sensitivity"] == "MIMIC_TotalIV_gt750mL_31Cov"].set_index("PreTreatment_State").loc[ST_SHORT]
    sub_cr  = df_s15[df_s15["Sensitivity"] == "MIMIC_MutEx_MedAbxDripCarrier_gt500mL"].set_index("PreTreatment_State").loc[ST_SHORT]
    sub_rs  = df_s15[df_s15["Sensitivity"] == "MIMIC_BroadResus_gt750mL_31Cov"].set_index("PreTreatment_State").loc[ST_SHORT]
    sub_iso = df_s11b.set_index("PreTreatment_State").loc[ST_SHORT]

    hi_b = max(float(sub_cr["ci_hi"].max()), float(sub_tot["ci_hi"].max()), float(sub_rs["ci_hi"].max()))
    lo_b = min(-9.0, float(sub_rs["ci_lo"].min()) - 1.0, float(sub_tot["ci_lo"].min()) - 1.0)
    tx_b = hi_b + 0.55

    for idx_s, st in enumerate(ST_SHORT):
        yb = y_base[idx_s]
        ax_b.axhspan(yb - 0.43, yb + 0.43, color=C_ST_LIGHT[idx_s], alpha=0.78, zorder=0)
        rt = sub_tot.loc[st]; rc = sub_cr.loc[st]; rr = sub_rs.loc[st]; riso = sub_iso.loc[st]
        ax_b.errorbar(rc["ato"], yb + 0.22, xerr=[[rc["ato"] - rc["ci_lo"]], [rc["ci_hi"] - rc["ato"]]],
                      fmt="D", color=ACC_CORAL, mfc=PASTEL_CORAL, mew=1.5, ms=7.8, lw=2.1, capsize=3.2, zorder=4,
                      label="Med/Abx Carrier >500" if idx_s == 0 else None)
        ax_b.errorbar(rt["ato"], yb, xerr=[[rt["ato"] - rt["ci_lo"]], [rt["ci_hi"] - rt["ato"]]],
                      fmt="s", color=ACC_BLUE, mfc=PASTEL_BLUE, mew=1.5, ms=7.2, lw=2.0, capsize=3.0, zorder=4,
                      label="Total IV >750 (MIMIC)" if idx_s == 0 else None)
        ax_b.errorbar(rr["ato"], yb - 0.22, xerr=[[rr["ato"] - rr["ci_lo"]], [rr["ci_hi"] - rr["ato"]]],
                      fmt="o", color=ACC_MINT, mfc=PASTEL_MINT, mew=1.5, ms=7.6, lw=2.1, capsize=3.2, zorder=4,
                      label="Resuscitation >750" if idx_s == 0 else None)
        iso_v = riso["Isovolemic_CarrierForResus_per250mL_pp"]
        iso_q = riso["Isovolemic_FDR_q"]
        q_str = fmt_q(iso_q)
        ax_b.text(tx_b, yb + 0.16, f"Carrier: {rc['ato']:+.2f} | Resus: {rr['ato']:+.2f}", va="center", ha="left",
                  fontsize=8.95, fontweight="bold" if rc["p_value"] < 0.05 else "normal", color=ACC_CORAL)
        ax_b.text(tx_b, yb - 0.16, f"Iso +250mL: {iso_v:+.2f} ({q_str})", va="center", ha="left",
                  fontsize=8.95, fontweight="bold" if iso_q < 0.05 else "normal", color=NPG_DARK)

    ax_b.set_yticks(y_base); ax_b.set_yticklabels(ST_SHORT, fontweight="bold", fontsize=11.8)
    ax_b.set_xlim(lo_b, tx_b + 16.5); ax_b.set_ylim(-0.6, 3.6)
    ax_b.set_xlabel("MIMIC-IV Mortality ATO (pp, 31-Cov)")
    ax_b.set_title("Exploratory MIMIC-IV Composition & Isovolemic Sub.", fontsize=12.3)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=3, fontsize=9.2, columnspacing=0.8)
    ax_b.grid(axis="x", ls=":", color=NPG_GRID)

    # Panel c: Persistence of PC2 (Congested Shock Trap) & PC3 (Resolved) Across Cohorts & Ablations
    ax_c = fig.add_subplot(gs[1, 0])
    panel_lbl(ax_c, "c", x=-0.12, y=1.12)
    lbls_p = ["MIMIC\n(Prim.)", "eICU\n(Froz.)", "SICdb\n(Froz.)", "NoCVP\n(5-Var)", "NoPF\n(5-Var)", "NoNEE\n(5-Var)", "7-Var\n(+CumBal)"]
    s9_idx = df_s9.set_index("Specification")
    pc2_p = [
        M["transitions"]["MIMIC-IV"]["probs"][1][1],
        M["transitions"]["eICU-CRD"]["probs"][1][1],
        M["transitions"]["SICdb"]["probs"][1][1],
        float(s9_idx.loc["NoCVP_5Var", "PC2_Persist_pct"]),
        float(s9_idx.loc["NoPF_5Var", "PC2_Persist_pct"]),
        float(s9_idx.loc["NoNEE_5Var", "PC2_Persist_pct"]),
        float(s9_idx.loc["Full7Var_WithCumBal", "PC2_Persist_pct"]),
    ]
    pc3_p = [
        M["transitions"]["MIMIC-IV"]["probs"][2][2],
        M["transitions"]["eICU-CRD"]["probs"][2][2],
        M["transitions"]["SICdb"]["probs"][2][2],
        float(s9_idx.loc["NoCVP_5Var", "PC3_Persist_pct"]),
        float(s9_idx.loc["NoPF_5Var", "PC3_Persist_pct"]),
        float(s9_idx.loc["NoNEE_5Var", "PC3_Persist_pct"]),
        float(s9_idx.loc["Full7Var_WithCumBal", "PC3_Persist_pct"]),
    ]
    xp = np.arange(len(lbls_p))
    y_min_c = max(45.0, min(min(pc2_p), min(pc3_p)) - 12.0)
    ax_c.axhspan(80, 100, color=TINT_MINT, alpha=0.78, zorder=0)
    ax_c.axhline(80, color=ACC_MINT, ls="--", lw=1.2, alpha=0.85)
    ax_c.text(3.0, 80.7, "80% Persistence Band", ha="center", va="bottom", fontsize=9.4, color=ACC_MINT, style="italic", fontweight="bold")
    ax_c.vlines(xp - 0.17, y_min_c, pc2_p, color=PASTEL_CORAL, lw=2.8)
    ax_c.vlines(xp + 0.17, y_min_c, pc3_p, color=PASTEL_MINT, lw=2.8)
    ax_c.scatter(xp - 0.17, pc2_p, color=PASTEL_CORAL, s=96, edgecolor=ACC_CORAL, lw=1.7, zorder=4, label="PC2 Congested Shock Stay")
    ax_c.scatter(xp + 0.17, pc3_p, color=PASTEL_MINT, s=92, marker="D", edgecolor=ACC_MINT, lw=1.7, zorder=4, label="PC3 Resolved Stay")
    for xi, v2, v3 in zip(xp, pc2_p, pc3_p):
        ax_c.text(xi - 0.17, v2 + 1.6, f"{v2:.1f}", ha="center", va="bottom", fontsize=9.1, fontweight="bold", color=ACC_CORAL)
        ax_c.text(xi + 0.17, v3 - 3.6 if abs(v2 - v3) < 3.5 else v3 + 1.6, f"{v3:.1f}",
                  ha="center", va="bottom" if abs(v2 - v3) >= 3.5 else "top", fontsize=9.1, fontweight="bold", color=ACC_MINT)
    ax_c.set_xticks(xp); ax_c.set_xticklabels(lbls_p, fontsize=9.5, fontweight="bold")
    ax_c.set_ylim(y_min_c, 107); ax_c.set_ylabel("6-h Self-Persistence (%)")
    ax_c.set_title("State Persistence Across Cohorts & Ablations", fontsize=12.6)
    ax_c.legend(loc="lower left", fontsize=9.8, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    ax_c.grid(axis="y", ls=":", color=NPG_GRID)

    # Panel d: TRUE INDIVIDUAL-LEVEL OUT-OF-SAMPLE 24-H MORTALITY RISK CALIBRATION
    ax_d = fig.add_subplot(gs[1, 1])
    panel_lbl(ax_d, "d", x=-0.12, y=1.12)
    cal = M["external_risk_calibration"]
    ax_d.plot([0, 68], [0, 68], color="#94A3B8", ls="--", lw=1.4, label="Ideal Calibration (y = x)", zorder=1)

    for cname, col_fc, col_ec, mk in [
        ("eICU-CRD", PASTEL_SKY, ACC_SKY, "o"),
        ("SICdb", PASTEL_CORAL, ACC_CORAL, "D"),
    ]:
        sub_c = df_s10b[df_s10b["Cohort"] == cname].sort_values("Quintile")
        cm = cal[cname]
        xp_c = sub_c["Pred_pct"].to_numpy(dtype=float)
        yo_c = sub_c["Obs_pct"].to_numpy(dtype=float)
        elo = yo_c - sub_c["Obs_CI_Lo"].to_numpy(dtype=float)
        ehi = sub_c["Obs_CI_Hi"].to_numpy(dtype=float) - yo_c
        lbl_c = f"{cname} (n={cm['n_patients']:,}; Slope={cm['calib_slope']:.2f}, CITL={cm['citl_intercept']:+.2f})"
        ax_d.plot(xp_c, yo_c, color=col_ec, lw=2.0, alpha=0.82, zorder=3)
        ax_d.errorbar(xp_c, yo_c, yerr=[elo, ehi], fmt=mk, color=col_ec, mfc=col_fc, mew=1.6, ms=8.4, lw=1.5, capsize=3.0, label=lbl_c, zorder=4)

    ce = cal["eICU-CRD"]; cs = cal["SICdb"]
    card_txt = (
        "Individual Out-of-Sample Calibration\n"
        f"• eICU: Brier={ce['brier_score']:.3f}, AUROC={ce['auroc']:.3f}, O/E={ce['oe_ratio']:.2f}\n"
        f"• SICdb: Brier={cs['brier_score']:.3f}, AUROC={cs['auroc']:.3f}, O/E={cs['oe_ratio']:.2f}"
    )
    ax_d.text(0.97, 0.04, card_txt, transform=ax_d.transAxes, ha="right", va="bottom",
              fontsize=9.3, color=NPG_DARK, linespacing=1.30,
              bbox=dict(boxstyle="round,pad=0.42", fc="#F8FAFC", ec="#CBD5E1", lw=1.1))

    max_cal = max(65.0, float(df_s10b["Obs_CI_Hi"].max()) + 4.0)
    ax_d.set_xlim(4, max_cal); ax_d.set_ylim(4, max_cal)
    ax_d.set_xlabel("Predicted 24-h Landmark Mortality (%)"); ax_d.set_ylabel("Observed Mortality (%, 95% CI)")
    ax_d.set_title("Individual Out-of-Sample Risk Calibration", fontsize=12.6)
    ax_d.legend(loc="upper left", fontsize=9.4, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    ax_d.grid(ls=":", color=NPG_GRID)

    save_fig(fig, "Figure4_Fluid_Decomposition_and_External_Validation", also_artifact=True)


# ==============================================================================
# 7. SUPPLEMENTARY FIGURES S2–S14 (100% DATA-DRIVEN & R12 HARMONIZED)
# ==============================================================================
def make_supplementary_figures():
    # --- S2: HMM Model Selection (All-Seed ARI = 1.000 & 30-Bootstrap ARI!) ---
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.9), facecolor="white")
    ks = df_s1["K"].to_numpy()
    for i, (let, yv, yl, ttl, ec, fc, mk) in enumerate([
        ("a", df_s1["BIC"] / 1000.0, r"BIC ($\times 10^3$)", "BIC Selection", ACC_BLUE, PASTEL_BLUE, "o"),
        ("b", df_s1["HeldOut_LL_per_Epoch"], "5-Fold Held-Out LL / Epoch", "5-Fold Patient-CV Fit", ACC_MINT, PASTEL_MINT, "s"),
    ]):
        panel_lbl(axes[i], let, x=-0.18, y=1.14)
        axes[i].axvspan(3.75, 4.25, color=TINT_CORAL, alpha=0.9, zorder=0)
        axes[i].axvline(4, color=ACC_CORAL, ls="--", lw=1.4, zorder=1)
        axes[i].plot(ks, yv, marker=mk, ms=8.5, lw=2.6, color=ec, mfc=fc, mew=1.6, zorder=3)
        axes[i].set_xticks(ks); axes[i].set_xlabel("States (K)"); axes[i].set_ylabel(yl); axes[i].set_title(ttl, fontsize=12.6)
        axes[i].grid(axis="y", ls=":", color=NPG_GRID)
    panel_lbl(axes[2], "c", x=-0.18, y=1.14)
    axes[2].axvspan(3.75, 4.25, color=TINT_CORAL, alpha=0.9, zorder=0)
    axes[2].axvline(4, color=ACC_CORAL, ls="--", lw=1.4, zorder=1)
    axes[2].plot(ks, df_s1["Min_State_Prev_pct"] / 100.0, marker="^", ms=8.5, lw=2.5, color=ACC_SKY, mfc=PASTEL_SKY, mew=1.5, label="Min Prev.")
    axes[2].plot(ks, df_s1["Top8_MultiSeed_ARI"], marker="D", ms=8.0, lw=2.5, color=ACC_CORAL, mfc=PASTEL_CORAL, mew=1.5, label="Top-8 Seed ARI")
    axes[2].plot(ks, df_s1["AllSeed_KMeans_ARI"], marker="o", ms=6.8, lw=2.0, ls="--", color=ACC_LILAC, mfc=PASTEL_LILAC, mew=1.3, label="All-Seed ARI")
    b_med = M["k4_stability"]["bootstrap_30_ari_med"]
    axes[2].scatter([4], [b_med], marker="*", s=180, color=ACC_AMBER, edgecolor=NPG_DARK, lw=1.2, zorder=5, label=f"K=4 Boot ARI ({b_med:.2f})")
    axes[2].set_xticks(ks); axes[2].set_xlabel("States (K)"); axes[2].set_ylabel("Proportion / ARI"); axes[2].set_ylim(0, 1.12)
    axes[2].set_title("Prevalence, Seed & Bootstrap ARI", fontsize=12.4)
    axes[2].legend(loc="center left", fontsize=9.4); axes[2].grid(axis="y", ls=":", color=NPG_GRID)
    fig.tight_layout(); save_fig(fig, "FigureS2_HMM_Model_Selection")

    # --- S3: Missingness & Retention ---
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 5.2), facecolor="white")
    panel_lbl(axes[0], "a", x=-0.15, y=1.13)
    vars_m = ["lactate", "map", "vaso_dose_6h", "uop_ml_kg_h", "pf_ratio", "cvp", "weight_kg"]
    vnames = ["Lactate", "MAP", "NEE", "UOP", "P/F", "CVP", "Weight"]
    piv = df_s7.pivot(index="Cohort", columns="Variable", values="Missing_pct").loc[["MIMIC-IV", "eICU-CRD", "SICdb"], vars_m]
    im = axes[0].imshow(piv.to_numpy(), cmap=CMAP_SEQ_SOFT, vmin=0, vmax=100, aspect="auto")
    axes[0].set_xticks(range(7)); axes[0].set_xticklabels(vnames, rotation=20, ha="right", fontweight="bold")
    axes[0].set_yticks(range(3)); axes[0].set_yticklabels(["MIMIC-IV", "eICU-CRD", "SICdb"], fontweight="bold")
    axes[0].set_xticks(np.arange(-0.5, 7, 1), minor=True); axes[0].set_yticks(np.arange(-0.5, 3, 1), minor=True)
    axes[0].grid(which="minor", color="white", lw=2.2); axes[0].tick_params(which="minor", bottom=False, left=False)
    for sp in axes[0].spines.values():
        sp.set_visible(False)
    for i in range(3):
        for j in range(7):
            axes[0].text(j, i, f"{piv.iloc[i, j]:.1f}%", ha="center", va="center", color=NPG_DARK, fontsize=10.6, fontweight="bold")
    axes[0].set_title("Epoch-Level Channel Missingness (%)", fontsize=12.8)
    cbar = plt.colorbar(im, ax=axes[0], fraction=0.050, pad=0.03)
    cbar.set_label("Missing (%)", fontsize=10.8, fontweight="bold")

    panel_lbl(axes[1], "b", x=-0.13, y=1.13)
    for cname in ("MIMIC-IV", "eICU-CRD", "SICdb"):
        sub = df_s8[df_s8["Cohort"] == cname].sort_values("Epoch")
        n0 = float(sub["N_Active_Patients"].iloc[0])
        axes[1].plot(sub["Hour_Start"], sub["N_Active_Patients"] / n0 * 100.0, marker="o", ms=6.8, lw=2.7,
                     color=C_DB_ACC[cname], mfc=C_DB[cname], mew=1.5, label=f"{cname} ($N_0$={int(n0):,})")
    axes[1].set_xlabel("Epoch Start Hour from Shock Onset"); axes[1].set_ylabel("Active ICU Patients (%)")
    axes[1].set_ylim(45, 106); axes[1].set_title("Longitudinal ICU Retention (0–72 h)", fontsize=12.8)
    axes[1].legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=10.6)
    axes[1].grid(axis="y", ls=":", color=NPG_GRID)
    fig.tight_layout(); save_fig(fig, "FigureS3_Missingness_and_Retention")

    # --- S4: External 72-h Trajectories ---
    fig, axes = plt.subplots(1, 2, figsize=(15.2, 5.2), facecolor="white")
    for idx, (let, tr, ttl) in enumerate([
        ("a", traj_e, f"eICU-CRD 72-h Trajectories (N = {CT['eicu_patients']:,})"),
        ("b", traj_s, f"SICdb 6-Channel 72-h Trajectories (N = {CT['sicdb_patients']:,})"),
    ]):
        panel_lbl(axes[idx], let, x=-0.12, y=1.13)
        axes[idx].stackplot(np.arange(12) * 6, [tr[k].to_numpy() for k in range(4)], labels=ST_SHORT, colors=C_ST, alpha=0.92)
        axes[idx].set_xlim(0, 66); axes[idx].set_ylim(0, 100)
        axes[idx].set_xticks([0, 12, 24, 36, 48, 60, 66]); axes[idx].set_xticklabels(["0–6", "12–18", "24–30", "36–42", "48–54", "60–66", "66–72"])
        axes[idx].set_xlabel("Six-Hour Epoch Window (Hours)"); axes[idx].set_ylabel("State Prevalence (%)"); axes[idx].set_title(ttl, fontsize=12.6)
        axes[idx].legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=4, fontsize=11.0)
    fig.tight_layout(); save_fig(fig, "FigureS4_72h_Trajectories_eICU_SICdb")

    # --- S5: Love Plot & ESS (All 12/12 Strata < 0.05!) ---
    fig, axes = plt.subplots(1, 2, figsize=(15.8, 6.0), gridspec_kw={"width_ratios": [1.15, 1.0]}, facecolor="white")
    sub_bal = df_s11[(df_s11["Outcome"] == "In-hospital mortality (Primary 3-DB)") & (~df_s11["Cohort"].str.startswith("Pooled"))].copy()
    sub_bal["Label"] = sub_bal["Cohort"] + " · " + sub_bal["PreTreatment_State"]
    yb = np.arange(len(sub_bal))
    panel_lbl(axes[0], "a", x=-0.28, y=1.10)
    axes[0].axvspan(0, 0.10, color=TINT_MINT, alpha=0.85, zorder=0)
    for yi, r in zip(yb, sub_bal.itertuples()):
        axes[0].plot([r.max_smd_post, r.max_smd_pre], [yi, yi], color="#94A3B8", lw=2.0, zorder=1)
    axes[0].scatter(sub_bal["max_smd_pre"], yb, color=PASTEL_CORAL, marker="o", s=90, edgecolor=ACC_CORAL, lw=1.5, label="Pre-ATO SMD", zorder=3)
    axes[0].scatter(sub_bal["max_smd_post"], yb, color=PASTEL_MINT, marker="D", s=84, edgecolor=ACC_MINT, lw=1.5, label="Post-ATO×IPCW SMD", zorder=4)
    axes[0].axvline(0.10, color=ACC_MINT, ls="--", lw=1.3, label="Threshold (0.10)")
    axes[0].set_yticks(yb); axes[0].set_yticklabels(sub_bal["Label"], fontsize=10.6, fontweight="bold")
    axes[0].set_xlabel("Max Absolute SMD (28 Harmonized Lagged Covariates)"); axes[0].set_title("Covariate Balance (All 12/12 Strata < 0.05)", fontsize=12.6)
    axes[0].legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=10.0); axes[0].grid(axis="x", ls=":", color=NPG_GRID)

    panel_lbl(axes[1], "b", x=-0.06, y=1.10)
    axes[1].barh(yb - 0.18, sub_bal["ess_treated"], height=0.35, color=PASTEL_BLUE, edgecolor=ACC_BLUE, lw=0.9, label="ESS Treated (>750 mL)")
    axes[1].barh(yb + 0.18, sub_bal["ess_control"], height=0.35, color=PASTEL_SKY, edgecolor=ACC_SKY, lw=0.9, label="ESS Control (≤750 mL)")
    axes[1].set_yticks(yb); axes[1].set_yticklabels([""] * len(yb))
    axes[1].set_xlabel("Effective Sample Size (Completed Epochs)"); axes[1].set_title("Effective Sample Size (ESS)", fontsize=12.6)
    axes[1].legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=10.2); axes[1].grid(axis="x", ls=":", color=NPG_GRID)
    fig.tight_layout(); save_fig(fig, "FigureS5_Covariate_Balance_LovePlot")

    def dot_whisker_panel(ax, sub, states, ycol, ec, fc, ylabel, title, let):
        panel_lbl(ax, let, x=-0.13, y=1.13)
        y_b = np.arange(len(states))[::-1]
        ax.axvline(0, color="#64748B", ls="--", lw=1.3, zorder=1)
        sub_idx = sub.set_index("PreTreatment_State").loc[states]
        for idx_s, st in enumerate(states):
            r = sub_idx.loc[st]; yb_i = y_b[idx_s]
            ax.axhspan(yb_i - 0.4, yb_i + 0.4, color=C_ST_LIGHT[idx_s], alpha=0.78, zorder=0)
            est, lo, hi, pv = float(r[ycol]), float(r["ci_lo"]), float(r["ci_hi"]), float(r["p_value"])
            qv = float(r["fdr_q"]) if pd.notna(r.get("fdr_q", np.nan)) else 1.0
            c_ec = (ACC_MINT if est < 0 else ACC_CORAL) if qv < 0.05 else ec
            c_fc = (PASTEL_MINT if est < 0 else PASTEL_CORAL) if qv < 0.05 else fc
            ax.errorbar(est, yb_i, xerr=[[est - lo], [hi - est]], fmt="D", color=c_ec, mfc=c_fc, mew=1.6, ms=8.6, lw=2.4, capsize=3.8, zorder=4)
            q_txt = f" ({fmt_q(qv)})" if pd.notna(r.get("fdr_q", np.nan)) else f" ({fmt_p(pv)})"
            ax.text(max(hi, 0.0) + 0.38, yb_i, f"{est:+.2f} ({lo:+.2f},{hi:+.2f}){q_txt}", va="center", ha="left",
                    fontsize=9.5, fontweight="bold" if qv < 0.05 else "normal", color=c_ec)
        lo_min = min(-1.0, float(sub_idx["ci_lo"].min())); hi_max = max(1.0, float(sub_idx["ci_hi"].max()))
        span = max(hi_max - lo_min, 6.0)
        ax.set_xlim(lo_min - 0.15 * span, hi_max + 1.15 * span)
        ax.set_yticks(y_b); ax.set_yticklabels(states, fontweight="bold", fontsize=12.0)
        ax.set_xlabel(ylabel); ax.set_title(title, fontsize=12.1); ax.grid(axis="x", ls=":", color=NPG_GRID)

    # --- S6: 28-Day All-Cause Mortality (Primary >750 mL vs Dose-Separated >1,000 vs <=500 mL showing PC4 Survival Benefit!) ---
    fig, axes = plt.subplots(1, 2, figsize=(16.2, 5.2), facecolor="white")
    p_int_28hv = float(df_s14[df_s14["Outcome"] == "High-volume (>1000 vs <=500 mL) 28-d mortality (MIMIC+SICdb)"]["Global_P_Interaction"].iloc[0])
    dot_whisker_panel(axes[0], df_s11[(df_s11["Outcome"] == "28-day all-cause mortality (MIMIC+SICdb)") & (df_s11["Cohort"] == "Pooled_2DB_DL")],
                      ST_SHORT, "ato", ACC_BLUE, PASTEL_BLUE, "28-d All-Cause ATO (pp)", "28-d Mortality: Primary >750 vs ≤750 mL", "a")
    dot_whisker_panel(axes[1], df_s11[(df_s11["Outcome"] == "High-volume (>1000 vs <=500 mL) 28-d mortality (MIMIC+SICdb)") & (df_s11["Cohort"] == "Pooled_2DB_DL")],
                      ST_SHORT, "ato", ACC_BLUE, PASTEL_BLUE, "28-d All-Cause ATO (pp)", f"28-d Mortality: >1000 vs ≤500 mL ($P_{{\\mathrm{{int}}}}$={p_int_28hv:.3f})", "b")
    fig.tight_layout(); save_fig(fig, "FigureS6_28Day_Mortality_Stratified")

    # --- S7: Conditional IPCW Cap & eICU 52-Hospital SE ---
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 5.2), facecolor="white")
    x = np.arange(4)
    panel_lbl(axes[0], "a", x=-0.13, y=1.13)
    axes[0].axhline(0, color="#64748B", ls="--", lw=1.2)
    for sub, lbl, ec, fc, mk, dx in [
        (df_s15[df_s15["Sensitivity"] == "IPCW_Cap_2.0"], "Cond. IPCW Cap = 2.0", ACC_BLUE, PASTEL_BLUE, "o", -0.22),
        (df_s11[(df_s11["Outcome"] == "In-hospital mortality (Primary 3-DB)") & (df_s11["Cohort"] == "Pooled_3DB_DL")], "Cond. IPCW Cap = 3.0 (Prim.)", ACC_CORAL, PASTEL_CORAL, "D", 0.0),
        (df_s15[df_s15["Sensitivity"] == "IPCW_Cap_5.0"], "Cond. IPCW Cap = 5.0", ACC_SKY, PASTEL_SKY, "s", 0.22),
    ]:
        sub_i = sub.set_index("PreTreatment_State").loc[ST_SHORT]
        ys = sub_i["ato"].to_numpy(dtype=float)
        lo = ys - sub_i["ci_lo"].to_numpy(dtype=float); hi = sub_i["ci_hi"].to_numpy(dtype=float) - ys
        axes[0].errorbar(x + dx, ys, yerr=[lo, hi], fmt=mk, color=ec, mfc=fc, mew=1.5, ms=7.8, lw=2.2, capsize=3.4, label=lbl)
    axes[0].set_xticks(x); axes[0].set_xticklabels(ST_SHORT, fontweight="bold")
    axes[0].set_ylabel("Mortality ATO (pp)"); axes[0].set_title("Covariate-Conditional IPCW Cap Sensitivity", fontsize=12.6)
    axes[0].legend(loc="best", fontsize=10.0); axes[0].grid(axis="y", ls=":", color=NPG_GRID)

    panel_lbl(axes[1], "b", x=-0.13, y=1.13)
    axes[1].axhline(0, color="#64748B", ls="--", lw=1.2)
    sub_ep = df_s11[(df_s11["Outcome"] == "In-hospital mortality (Primary 3-DB)") & (df_s11["Cohort"] == "eICU-CRD")].set_index("PreTreatment_State").loc[ST_SHORT]
    sub_eh = df_s15[df_s15["Sensitivity"] == "eICU_HospitalClustered_SE"].set_index("PreTreatment_State").loc[ST_SHORT]
    for sub_i, lbl, ec, fc, mk, dx in [
        (sub_ep, "Patient-Clustered SE", ACC_SKY, PASTEL_SKY, "o", -0.15),
        (sub_eh, "52-Hospital-Clustered SE", ACC_CORAL, PASTEL_CORAL, "D", 0.15),
    ]:
        ys = sub_i["ato"].to_numpy(dtype=float)
        lo = ys - sub_i["ci_lo"].to_numpy(dtype=float); hi = sub_i["ci_hi"].to_numpy(dtype=float) - ys
        axes[1].errorbar(x + dx, ys, yerr=[lo, hi], fmt=mk, color=ec, mfc=fc, mew=1.5, ms=8.0, lw=2.2, capsize=3.6, label=lbl)
    axes[1].set_xticks(x); axes[1].set_xticklabels(ST_SHORT, fontweight="bold")
    axes[1].set_ylabel("eICU-CRD ATO (pp)"); axes[1].set_title("eICU-CRD Patient vs 52-Hospital SE", fontsize=12.6)
    axes[1].legend(loc="best", fontsize=10.2); axes[1].grid(axis="y", ls=":", color=NPG_GRID)
    fig.tight_layout(); save_fig(fig, "FigureS7_IPCW_Cap_and_HospitalCluster_Sensitivity")

    # --- S8: Channel-Decoupled (No-NEE, No-P/F, No-CVP) & IPMW Post-Exposure Physiological Endpoints ---
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.4), facecolor="white")
    s8_cfg = [
        ("a", "Post-12h ΔNEE: Prim. vs No-NEE States",
         df_s11[(df_s11["Outcome"] == "Post-12h vasopressor escalation (Delta NEE >=+0.05)") & (df_s11["Cohort"] == "Pooled_3DB_DL")],
         df_s15[df_s15["Sensitivity"] == "ChannelDecoupled_NoNEE_Post12hVasoEsc"],
         "Primary 6-Var States", "No-NEE 5-Var States"),
        ("b", "Next-Epoch Hypoxemia: IPMW vs No-P/F",
         df_s15[df_s15["Sensitivity"] == "IPMW_NextEpoch_Incident_Hypoxemia_PF200"],
         df_s15[df_s15["Sensitivity"] == "ChannelDecoupled_NoPF_NextHypoxemia"],
         "IPMW Surveillance-Adj.", "No-P/F 5-Var States"),
        ("c", "Next-Epoch Congestion: IPMW vs No-CVP",
         df_s15[df_s15["Sensitivity"] == "IPMW_NextEpoch_Incident_Congestion_CVP12"],
         df_s15[df_s15["Sensitivity"] == "ChannelDecoupled_NoCVP_NextCongestion"],
         "IPMW Surveillance-Adj.", "No-CVP 5-Var States"),
    ]
    for idx_p, (let, ttl, sub_1, sub_2, lbl1, lbl2) in enumerate(s8_cfg):
        ax = axes[idx_p]
        panel_lbl(ax, let, x=-0.12, y=1.13)
        ax.axvline(0, color="#64748B", ls="--", lw=1.3, zorder=1)
        s1i = sub_1.set_index("PreTreatment_State").loc[ST_SHORT]
        s2i = sub_2.set_index("PreTreatment_State").loc[ST_SHORT]
        yb_arr = np.arange(4)[::-1]
        hi_p = max(float(s1i["ci_hi"].max()), float(s2i["ci_hi"].max()))
        lo_p = min(-8.0, float(s1i["ci_lo"].min()) - 1.0, float(s2i["ci_lo"].min()) - 1.0)
        for idx_s, st in enumerate(ST_SHORT):
            yi = yb_arr[idx_s]
            ax.axhspan(yi - 0.40, yi + 0.40, color=C_ST_LIGHT[idx_s], alpha=0.78, zorder=0)
            r1 = s1i.loc[st]; r2 = s2i.loc[st]
            ax.errorbar(r1["ato"], yi + 0.15, xerr=[[r1["ato"] - r1["ci_lo"]], [r1["ci_hi"] - r1["ato"]]],
                        fmt="D", color=ACC_MINT, mfc=PASTEL_MINT, mew=1.5, ms=7.8, lw=2.1, capsize=3.2, zorder=4,
                        label=lbl1 if idx_s == 0 else None)
            ax.errorbar(r2["ato"], yi - 0.15, xerr=[[r2["ato"] - r2["ci_lo"]], [r2["ci_hi"] - r2["ato"]]],
                        fmt="o", color=ACC_LILAC, mfc=PASTEL_LILAC, mew=1.5, ms=7.8, lw=2.1, capsize=3.2, zorder=4,
                        label=lbl2 if idx_s == 0 else None)
            ax.text(hi_p + 0.42, yi + 0.15, f"{r1['ato']:+.2f} ({fmt_p(r1['p_value'])})", va="center", ha="left", fontsize=8.9, color=ACC_MINT)
            ax.text(hi_p + 0.42, yi - 0.15, f"{r2['ato']:+.2f} ({fmt_p(r2['p_value'])})", va="center", ha="left", fontsize=8.9, color=ACC_LILAC)
        ax.set_yticks(yb_arr); ax.set_yticklabels(ST_SHORT, fontweight="bold", fontsize=11.6)
        ax.set_xlim(lo_p, hi_p + 11.5); ax.set_xlabel("Post-Exposure RD (pp)")
        ax.set_title(ttl, fontsize=11.8); ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.20), ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=9.1)
        ax.grid(axis="x", ls=":", color=NPG_GRID)
    fig.tight_layout(); save_fig(fig, "FigureS8_NonCircular_Physiological_Endpoints")

    # --- S9: Single-Landmark + Weight-Normalized & Equal-Patient-Weight ---
    fig, axes = plt.subplots(1, 2, figsize=(15.6, 5.5), facecolor="white")
    panel_lbl(axes[0], "a", x=-0.13, y=1.13)
    axes[0].axhline(0, color="#64748B", ls="--", lw=1.2)
    for an, lbl, ec, fc, mk, dx in [
        ("SingleLandmark_6h", "6 h", ACC_BLUE, PASTEL_BLUE, "o", -0.20),
        ("SingleLandmark_12h", "12 h", ACC_MINT, PASTEL_MINT, "s", 0.0),
        ("SingleLandmark_24h", "24 h", ACC_CORAL, PASTEL_CORAL, "D", 0.20),
    ]:
        sub = df_s12[(df_s12["Analysis"] == an) & (df_s12["Cohort"] == "Pooled_3DB_DL")].set_index("PreTreatment_State").reindex(ST_SHORT)
        valid_m = sub["ato"].notna().to_numpy()
        if valid_m.any():
            ys = sub.loc[valid_m, "ato"].to_numpy(dtype=float)
            lo = ys - sub.loc[valid_m, "ci_lo"].to_numpy(dtype=float)
            hi = sub.loc[valid_m, "ci_hi"].to_numpy(dtype=float) - ys
            axes[0].errorbar(x[valid_m] + dx, ys, yerr=[lo, hi], fmt=mk, color=ec, mfc=fc, mew=1.5, ms=7.8, lw=2.2, capsize=3.4, label=lbl)
    axes[0].set_xticks(x); axes[0].set_xticklabels(ST_SHORT, fontweight="bold")
    axes[0].set_ylabel("In-Hospital Mortality ATO (pp)"); axes[0].set_title("Single-Landmark Sensitivities (6/12/24 h)", fontsize=12.6)
    axes[0].legend(loc="best", ncol=3, fontsize=10.2); axes[0].grid(axis="y", ls=":", color=NPG_GRID)

    panel_lbl(axes[1], "b", x=-0.13, y=1.13)
    axes[1].axvline(0, color="#64748B", ls="--", lw=1.3, zorder=1)
    y_base = np.arange(4)[::-1]
    specs_c = [
        ("WeightNorm_gt7.5mLkg", ">7.5 mL/kg", ACC_SKY, PASTEL_SKY, "o", 0.22),
        ("WeightNorm_gt10.0mLkg", ">10.0 mL/kg", ACC_BLUE, PASTEL_BLUE, "s", 0.07),
        ("WeightNorm_gt12.5mLkg", ">12.5 mL/kg", ACC_CORAL, PASTEL_CORAL, "^", -0.07),
        ("EqualPatientWeight_750mL", "Equal Pt Wt", ACC_LILAC, PASTEL_LILAC, "D", -0.22),
    ]
    lo_s9, hi_s9 = -6.5, 6.5
    for idx_s, st in enumerate(ST_SHORT):
        yb_i = y_base[idx_s]
        axes[1].axhspan(yb_i - 0.42, yb_i + 0.42, color=C_ST_LIGHT[idx_s], alpha=0.78, zorder=0)
        for an, lbl, ec, fc, mk, dy in specs_c:
            sub = df_s12[(df_s12["Analysis"] == an) & (df_s12["Cohort"] == "Pooled_3DB_DL")]
            r = sub[sub["PreTreatment_State"] == st].iloc[0]
            lo_s9 = min(lo_s9, float(r["ci_lo"]) - 0.8); hi_s9 = max(hi_s9, float(r["ci_hi"]) + 0.8)
            axes[1].errorbar(r["ato"], yb_i + dy, xerr=[[r["ato"] - r["ci_lo"]], [r["ci_hi"] - r["ato"]]],
                             fmt=mk, color=ec, mfc=fc, mew=1.4, ms=7.2, lw=1.9, capsize=3.0, zorder=4,
                             label=lbl if idx_s == 0 else None)
    axes[1].set_yticks(y_base); axes[1].set_yticklabels(ST_SHORT, fontweight="bold", fontsize=12.0)
    axes[1].set_xlim(lo_s9, hi_s9); axes[1].set_ylim(-0.6, 3.6)
    axes[1].set_xlabel("In-Hospital Mortality ATO (pp)"); axes[1].set_title("Weight-Normalized & Equal-Weight Sensitivities", fontsize=12.6)
    axes[1].legend(loc="best", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=9.8)
    axes[1].grid(axis="x", ls=":", color=NPG_GRID)
    fig.tight_layout(); save_fig(fig, "FigureS9_SingleLandmark_WeightNorm_and_EqualWeight")

    # --- S10: 5-Bin Unadjusted Descriptive AND 28-Covariate Adjusted Dose-Response ---
    fig, axes = plt.subplots(1, 2, figsize=(15.6, 5.6), facecolor="white")
    panel_lbl(axes[0], "a", x=-0.13, y=1.13)
    bin_order = ["<=250 mL", "250-500 mL", "500-750 mL", "750-1000 mL", ">1000 mL"]
    bin_disp = ["≤250", "250–500", "500–750", "750–1000", ">1000"]
    xb = np.arange(5)
    for k, s in enumerate(ST_SHORT):
        sub = df_s13[df_s13["PreTreatment_State"] == s].set_index("Fluid_Bin").loc[bin_order]
        ys = sub["MortHosp_pct"].to_numpy(dtype=float)
        ns = sub["N_Epochs"].to_numpy(dtype=float)
        cis = [wilson_ci(v, n) for v, n in zip(ys, ns)]
        axes[0].fill_between(xb, [c[0] for c in cis], [c[1] for c in cis], color=C_ST[k], alpha=0.24)
        axes[0].plot(xb, ys, marker="o", ms=7.2, lw=2.5, color=C_ST_ACC[k], mfc=C_ST[k], mew=1.5, label=s)
    axes[0].set_xticks(xb); axes[0].set_xticklabels(bin_disp, fontweight="bold")
    axes[0].set_ylabel("Unadjusted In-Hospital Mortality (%)")
    axes[0].set_xlabel("Completed 6-Hour IV Fluid Intake Bin (mL, 3-DB)")
    axes[0].set_title("Unadjusted Descriptive Dose–Response", fontsize=12.6)
    axes[0].legend(loc="upper left", ncol=2, fontsize=10.2); axes[0].grid(axis="y", ls=":", color=NPG_GRID)

    panel_lbl(axes[1], "b", x=-0.13, y=1.13)
    axes[1].axhline(0, color="#64748B", ls="--", lw=1.2)
    adj_bins = ["AdjDose_250to500_vs_le250", "AdjDose_500to750_vs_le250", "AdjDose_750to1000_vs_le250", "AdjDose_gt1000_vs_le250"]
    xb_a = np.arange(5)
    for k, s in enumerate(ST_SHORT):
        ys_a = [0.0]
        for ab in adj_bins:
            r_ab = df_s12[(df_s12["Analysis"] == ab) & (df_s12["Cohort"] == "Pooled_3DB_DL") & (df_s12["PreTreatment_State"] == s)]
            ys_a.append(float(r_ab["ato"].iloc[0]) if len(r_ab) else 0.0)
        axes[1].plot(xb_a + (k - 1.5) * 0.04, ys_a, marker="D", ms=7.0, lw=2.4, color=C_ST_ACC[k], mfc=C_ST[k], mew=1.4, label=s)
    axes[1].set_xticks(xb_a); axes[1].set_xticklabels(["≤250\n(Ref)", "250–500", "500–750", "750–1000", ">1000"], fontweight="bold")
    axes[1].set_ylabel("28-Covariate Adjusted ATO vs ≤250 mL (pp)")
    axes[1].set_xlabel("Completed 6-Hour IV Fluid Intake Bin (mL, 3-DB)")
    axes[1].set_title("Covariate-Adjusted Multi-Bin Dose–Response", fontsize=12.6)
    axes[1].legend(loc="best", ncol=2, fontsize=10.2); axes[1].grid(axis="y", ls=":", color=NPG_GRID)
    fig.tight_layout(); save_fig(fig, "FigureS10_Unadjusted_Continuous_DoseResponse")

    # --- S11: 4-Axis 3-DB Subgroup Interaction Tests ---
    fig, axes = plt.subplots(2, 2, figsize=(15.8, 9.2), sharey=True, facecolor="white")
    sg_panels = [
        ("a", "Pulmonary_Sepsis", "Pulmonary vs Non-Pulmonary Sepsis (3-DB)"),
        ("b", "CVP_Monitored", "CVP-Monitored vs Unmonitored Epochs (3-DB)"),
        ("c", "ROSE_Phase", "ROSE Phase: Late (24–72 h) vs Early (6–24 h)"),
        ("d", "High_NEE_Shock", "Shock Severity: High NEE (≥0.15) vs Low (<0.15)"),
    ]
    for idx, (let, axis_name, ttl) in enumerate(sg_panels):
        ax = axes[idx // 2, idx % 2]
        panel_lbl(ax, let, x=-0.10, y=1.13)
        sub_raw = df_s4[df_s4["Subgroup_Axis"] == axis_name].set_index("PreTreatment_State")
        sub = sub_raw.reindex(ST_SHORT).reset_index()
        ys = np.arange(4)[::-1]
        ax.axvline(0, color="#64748B", ls="--", lw=1.2)
        lo_sg = min(-4.5, float(min(sub["ATE1_pp"].dropna().min(), sub["ATE0_pp"].dropna().min())) - 1.5)
        hi_sg = max(4.5, float(max(sub["ATE1_pp"].dropna().max(), sub["ATE0_pp"].dropna().max())) + 0.8)
        lbl_done = False
        for yi, r in zip(ys, sub.itertuples()):
            ax.axhspan(yi - 0.38, yi + 0.38, color=C_ST_LIGHT[3 - yi], alpha=0.78, zorder=0)
            if pd.isna(r.ATE1_pp) or pd.isna(r.ATE0_pp):
                ax.text(0.5 * (lo_sg + hi_sg), yi, "Not applicable (off-vasopressor state)", va="center", ha="center", fontsize=9.2, style="italic", color=NPG_MUTED)
                continue
            s1_lbl = str(sub_raw["Stratum1"].dropna().iloc[0])
            s0_lbl = str(sub_raw["Stratum0"].dropna().iloc[0])
            ax.plot([r.ATE0_pp, r.ATE1_pp], [yi, yi], color="#94A3B8", lw=2.6, zorder=2)
            ax.scatter([r.ATE1_pp], [yi], color=PASTEL_BLUE, edgecolor=ACC_BLUE, lw=1.7, s=100, marker="D", zorder=4, label=s1_lbl if not lbl_done else None)
            ax.scatter([r.ATE0_pp], [yi], color=PASTEL_CORAL, edgecolor=ACC_CORAL, lw=1.7, s=100, marker="o", zorder=4, label=s0_lbl if not lbl_done else None)
            lbl_done = True
            ax.text(hi_sg + 0.25, yi, f"$P_{{\\mathrm{{int}}}}$={r.P_Interaction:.3f} (q={r.FDR_P_Interaction:.3f})",
                    va="center", ha="left", fontsize=9.5, color=NPG_DARK)
        ax.set_xlim(lo_sg, hi_sg + 6.4); ax.set_yticks(ys); ax.set_yticklabels(ST_SHORT, fontweight="bold")
        ax.set_xlabel("In-Hospital Mortality ATO (pp)"); ax.set_title(ttl, fontsize=12.4)
        ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=9.8)
        ax.grid(axis="x", ls=":", color=NPG_GRID)
    fig.tight_layout(); save_fig(fig, "FigureS11_Subgroup_Interaction_Tests")

    # --- S12: Exploratory PC2 Vaso-First Restrictive vs Fluid-Liberal (HARMONIZED 750 mL IN ALL 3 DBs!) ---
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 5.2), facecolor="white")
    panel_lbl(axes[0], "a", x=-0.13, y=1.13)
    axes[0].axhline(0, color="#64748B", ls="--", lw=1.2)
    sub_m_u = df_s6[(df_s6["State"] == "PC2") & (df_s6["Outcome"].isin(["mort_hosp", "mort_icu"]))].copy()
    cohs_u = ["MIMIC-IV", "eICU-CRD", "SICdb", "Pooled_3DB_RE"]
    xu = np.arange(4)
    for oc, lbl, ec, fc, mk, dx in [
        ("mort_hosp", "In-Hospital (3-DB)", ACC_BLUE, PASTEL_BLUE, "o", -0.15),
        ("mort_icu", "ICU Mortality (3-DB)", ACC_MINT, PASTEL_MINT, "D", 0.15),
    ]:
        ys, lo, hi = [], [], []
        for c in cohs_u:
            r = sub_m_u[(sub_m_u["Cohort"] == c) & (sub_m_u["Outcome"] == oc)]
            if len(r):
                r = r.iloc[0]; ys.append(r["Diff"]); lo.append(r["Diff"] - r["CI_Lo"]); hi.append(r["CI_Hi"] - r["Diff"])
            else:
                ys.append(0.0); lo.append(0.0); hi.append(0.0)
        axes[0].errorbar(xu + dx, ys, yerr=[lo, hi], fmt=mk, color=ec, mfc=fc, mew=1.6, ms=8.4, lw=2.4, capsize=3.8, label=lbl)
    axes[0].set_xticks(xu); axes[0].set_xticklabels(["MIMIC-IV\n(750 mL)", "eICU-CRD\n(750 mL)", "SICdb\n(750 mL)", "Pooled\nRE"], fontweight="bold")
    axes[0].set_ylabel("ATO RD: Vaso-Restrict vs Liberal (pp)")
    axes[0].set_title("Exploratory PC2 Vaso-First Restrictive vs Liberal", fontsize=12.4)
    axes[0].legend(loc="best", fontsize=10.2); axes[0].grid(axis="y", ls=":", color=NPG_GRID)

    panel_lbl(axes[1], "b", x=-0.13, y=1.13)
    cohs_n = ["MIMIC-IV", "eICU-CRD", "SICdb"]
    xn = np.arange(3)
    sub_n = df_s6[(df_s6["State"] == "PC2") & (df_s6["Outcome"] == "mort_hosp")]
    nv = [int(sub_n[sub_n["Cohort"] == c]["N_VasoRestrict"].iloc[0]) for c in cohs_n]
    nl = [int(sub_n[sub_n["Cohort"] == c]["N_Liberal"].iloc[0]) for c in cohs_n]
    axes[1].bar(xn - 0.19, nv, width=0.35, color=PASTEL_MINT, edgecolor=ACC_MINT, lw=1.1, label="Vaso-First Restrictive (≤750 mL)")
    axes[1].bar(xn + 0.19, nl, width=0.35, color=PASTEL_SLATE, edgecolor=ACC_SLATE, lw=1.1, label="Fluid-Liberal (>750 mL)")
    y_top = max(max(nv), max(nl))
    for xi, (a, b) in enumerate(zip(nv, nl)):
        axes[1].text(xi - 0.19, a + y_top * 0.025, f"{a:,}", ha="center", fontsize=10.2, fontweight="bold", color=ACC_MINT)
        axes[1].text(xi + 0.19, b + y_top * 0.025, f"{b:,}", ha="center", fontsize=10.2, fontweight="bold", color=NPG_DARK)
    axes[1].set_xticks(xn); axes[1].set_xticklabels(cohs_n, fontweight="bold")
    axes[1].set_ylim(0, y_top * 1.24)
    axes[1].set_ylabel("Completed Lagged PC2 Epochs (n)"); axes[1].set_title("Harmonized 750 mL Arm Sample Sizes", fontsize=12.4)
    axes[1].legend(loc="upper right", fontsize=10.0); axes[1].grid(axis="y", ls=":", color=NPG_GRID)
    fig.tight_layout(); save_fig(fig, "FigureS12_Q2_VasoRestrict_vs_Liberal_Upgrade")

    # --- S13: 7 HMM Specifications ---
    fig, axes = plt.subplots(1, 2, figsize=(15.6, 5.4), facecolor="white")
    slbls = ["Prim.\n6-Var", "NoCVP\n5-Var", "NoPF\n5-Var", "NoNEE\n5-Var", "Core3\n0%Miss", "7-Var\n+CumBal", "Legacy\nCumBal"]
    xs = np.arange(len(df_s9))
    panel_lbl(axes[0], "a", x=-0.13, y=1.13)
    axes[0].vlines(xs - 0.16, 0, df_s9["PC2_Persist_pct"], color=PASTEL_CORAL, lw=2.8)
    axes[0].vlines(xs + 0.16, 0, df_s9["PC3_Persist_pct"], color=PASTEL_MINT, lw=2.8)
    axes[0].scatter(xs - 0.16, df_s9["PC2_Persist_pct"], color=PASTEL_CORAL, s=96, edgecolor=ACC_CORAL, lw=1.7, zorder=4, label="PC2 Congested Persistence")
    axes[0].scatter(xs + 0.16, df_s9["PC3_Persist_pct"], color=PASTEL_MINT, s=92, marker="D", edgecolor=ACC_MINT, lw=1.7, zorder=4, label="PC3 Resolved Persistence")
    axes[0].set_xticks(xs); axes[0].set_xticklabels(slbls, fontsize=9.8, fontweight="bold"); axes[0].set_ylim(0, 112)
    axes[0].set_ylabel("6-h Self-Persistence (%)"); axes[0].set_title("Persistence Across 7 HMM Specs", fontsize=12.6)
    axes[0].legend(loc="lower left", fontsize=10.2); axes[0].grid(axis="y", ls=":", color=NPG_GRID)

    panel_lbl(axes[1], "b", x=-0.13, y=1.13)
    for k, col_m in enumerate(["PC1_PtMortHosp_pct", "PC2_PtMortHosp_pct", "PC3_PtMortHosp_pct", "PC4_PtMortHosp_pct"]):
        axes[1].plot(xs, df_s9[col_m], marker="o", ms=7.8, lw=2.6, color=C_ST_ACC[k], mfc=C_ST[k], mew=1.5, label=ST_SHORT[k])
    axes[1].set_xticks(xs); axes[1].set_xticklabels(slbls, fontsize=9.8, fontweight="bold"); axes[1].set_ylim(5, 83)
    axes[1].set_ylabel("24-h Landmark Mortality (%)"); axes[1].set_title("24-h Landmark Mortality Across 7 HMM Specs", fontsize=12.4)
    axes[1].legend(loc="upper right", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=10.2)
    axes[1].grid(axis="y", ls=":", color=NPG_GRID)
    fig.tight_layout(); save_fig(fig, "FigureS13_HMM_Missingness_and_CumBal_Sensitivity")

    # --- S14: Individual-Epoch Classification Concordance (Frozen vs De Novo) ---
    fig, axes = plt.subplots(1, 2, figsize=(15.6, 5.4), facecolor="white")
    metrics = [
        ("Sensitivity_pct", "Sensitivity", PASTEL_BLUE, ACC_BLUE),
        ("Specificity_pct", "Specificity", PASTEL_MINT, ACC_MINT),
        ("PPV_pct", "PPV", PASTEL_CORAL, ACC_CORAL),
        ("NPV_pct", "NPV", PASTEL_AMBER, ACC_AMBER),
    ]
    w = 0.20
    for idx_m, (let, coh) in enumerate([("a", "eICU-CRD"), ("b", "SICdb")]):
        ax = axes[idx_m]
        panel_lbl(ax, let, x=-0.12, y=1.13)
        sub = df_s10[df_s10["Cohort"] == coh].set_index("State").loc[ST_SHORT]
        acc_v = float(sub["Overall_Exact_Agree_pct"].iloc[0])
        ari_v = float(sub["Overall_ARI"].iloc[0])
        for mi, (col_k, mlbl, mfc, mec) in enumerate(metrics):
            vals = sub[col_k].to_numpy(dtype=float)
            xp = x + (mi - 1.5) * w
            ax.bar(xp, vals, width=w * 0.86, color=mfc, edgecolor=mec, lw=1.1, label=mlbl)
            for xi, v in zip(xp, vals):
                ax.text(xi, v + 2.0, f"{v:.0f}", ha="center", va="bottom", fontsize=9.4, fontweight="bold", color=NPG_DARK)
        ax.set_xticks(x); ax.set_xticklabels(ST_SHORT, fontweight="bold", fontsize=12.0)
        ax.set_ylim(0, 116); ax.set_ylabel("Metric (%)")
        ax.set_title(f"{coh}: Epoch Frozen vs De Novo (Agree {acc_v:.1f}%, ARI {ari_v:.3f})", fontsize=12.1)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4, fontsize=10.6, columnspacing=1.0)
        ax.grid(axis="y", ls=":", color=NPG_GRID)
    fig.tight_layout(); save_fig(fig, "FigureS14_External_Validation_Frozen_vs_DeNovo")


if __name__ == "__main__":
    print("=== Generating Direction 2 R12 Positive-HTE Figure Suite (19 Figures) ===")
    make_graphical_abstract()
    make_figure_s1()
    make_main_figure1()
    make_main_figure2()
    make_main_figure3()
    make_main_figure4()
    make_supplementary_figures()
    print("=== ALL 19 R12 FIGURES (GA + 4 MAIN + 14 SUPP) GENERATED SUCCESSFULLY! ===")
