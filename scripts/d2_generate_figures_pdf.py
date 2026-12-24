import os, json, shutil, zipfile, subprocess
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

D2_ROOT = "/Volumes/万剑华硬盘/公共数据库挖掘/Direction2_FR_FT_Dynamic_HMM"
SUB = os.path.join(D2_ROOT, "CriticalCare_Submission_Final")
RES = os.path.join(SUB, "Results_Tables")
PDF_DIR = os.path.join(SUB, "Figures_PDF")
OPT_DIR = os.path.join(SUB, "Figures_Optimized_TopJournal")
REPO_DIR = os.path.join(D2_ROOT, "github_repo_direction2_fr_ft_dynamic_hmm")

# ---- Critical Care / NEJM / Nature Medicine Typography & Style ----
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#1F2937",
    "axes.linewidth": 1.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelsize": 13.5,
    "axes.titlesize": 14.5,
    "axes.titleweight": "bold",
    "xtick.labelsize": 12.0,
    "ytick.labelsize": 12.0,
    "legend.fontsize": 11.5,
    "figure.titlesize": 16.5,
    "figure.titleweight": "bold",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})

# Muted Clinical Palette
C_Q1 = "#2B6CB0"   # Steel Blue (FR+/FT+)
C_Q2 = "#B91C1C"   # Deep Crimson (FR+/FT- Lethal Lock-In)
C_Q3 = "#0F766E"   # Emerald Teal (FR-/FT+ Optimal)
C_Q4 = "#D97706"   # Warm Amber (FR-/FT- Congested)
NAVY = "#1B365D"
SLATE = "#475569"
RUST = "#9A3412"
PURPLE = "#5B21B6"
BG_RED = "#FEF2F2"
BG_TEAL = "#F0FDFA"
BG_BLUE = "#EFF6FF"
BG_AMBER = "#FFFBEB"

# Load verified data
with open(os.path.join(RES, "d2_verified_bundle.json"), "r") as f:
    B = json.load(f)

s1 = pd.read_csv(os.path.join(RES, "TableS1_HMM_Model_Selection.csv"))
s2 = pd.read_csv(os.path.join(RES, "TableS2_Emission_Profiles_MIMIC_eICU.csv"))
s3 = pd.read_csv(os.path.join(RES, "TableS3_Transition_Matrices.csv"))
s4 = pd.read_csv(os.path.join(RES, "TableS4_State_Fluid_Effects_AIPW.csv"))
s5 = pd.read_csv(os.path.join(RES, "TableS5_Sensitivity_Fluid_Thresholds.csv"))
s6 = pd.read_csv(os.path.join(RES, "TableS6_Subgroup_CVP_and_Pulmonary.csv"))
s7 = pd.read_csv(os.path.join(RES, "TableS7_SICdb_European_4State_Validation.csv"))
s8 = pd.read_csv(os.path.join(RES, "TableS8_Q2_VasoRestrict_vs_Liberal_Upgrade.csv"))

def save_fig(fig, stem):
    fig.savefig(os.path.join(PDF_DIR, f"{stem}.pdf"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(OPT_DIR, f"{stem}.pdf"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(OPT_DIR, f"{stem}.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}")

# =========================================================================
# FIGURE 1: Three-Continent Cohort Selection & Study Architecture (N=9,196)
# =========================================================================
fig, ax = plt.subplots(figsize=(16.5, 9.5))
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

def draw_box(x, y, w, h, title, body, fc="#FFFFFF", ec=NAVY, tc=NAVY, title_fs=12.2, body_fs=10.8, lw=1.6):
    rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.0",
                          facecolor=fc, edgecolor=ec, linewidth=lw)
    ax.add_patch(rect)
    ax.text(x + w/2, y + h - 1.6, title, ha="center", va="top", fontsize=title_fs, fontweight="bold", color=tc)
    ax.text(x + w/2, y + h/2 - 1.4, body, ha="center", va="center", fontsize=body_fs, color="#1F2937", linespacing=1.30)

def banner(x, y, w, h, text, fc):
    rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=0.8", facecolor=fc, edgecolor="none")
    ax.add_patch(rect)
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=12.5, fontweight="bold", color="white")

def arrow(x1, y1, x2, y2, col=NAVY, lw=1.8):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=lw, color=col, mutation_scale=14))

ax.text(50, 98.5, "Figure 1. Three-Continent Septic Shock Cohort Selection & Dynamic FR–FT Analytical Pipeline",
        ha="center", va="top", fontsize=16.5, fontweight="bold", color=NAVY)

# Three Cohort Columns
banner(3, 88, 29, 5.2, "Derivation: MIMIC-IV v3.1 (USA)", NAVY)
banner(35.5, 88, 29, 5.2, "External US: eICU-CRD (52 Hospitals)", RUST)
banner(68, 88, 29, 5.2, "External Europe: SICdb (Austria)", C_Q3)

# Row 1: Screened
draw_box(3, 74, 29, 10.5, "Adult ICU Stays Screened", "All ICU stays: n = 94,458\nAdult first sepsis stay: n = 12,158", fc="#F8FAFC", ec=NAVY)
draw_box(35.5, 74, 29, 10.5, "Adult ICU Stays Screened", "All ICU stays: n = 200,859\nAdult first sepsis stay: n = 22,032", fc="#F8FAFC", ec=RUST, tc=RUST)
draw_box(68, 74, 29, 10.5, "European ICU Validation Cohort", "Salzburg ICU Database (2013–2021)\nAdult septic shock (vaso ≤24 h, LOS ≥24 h)", fc="#F8FAFC", ec=C_Q3, tc=C_Q3)

arrow(17.5, 74, 17.5, 67, NAVY)
arrow(50.0, 74, 50.0, 67, RUST)
arrow(82.5, 74, 82.5, 67, C_Q3)

# Row 2: Exclusions
draw_box(3, 55, 29, 12, "Sequential Exclusions", "• ICU LOS <24 h / non-septic shock (n = 2,755)\n• No vasopressor within 24 h (n = 4,785)", fc=BG_RED, ec=C_Q2, tc=C_Q2, body_fs=10.4)
draw_box(35.5, 55, 29, 12, "Sequential Exclusions", "• ICU LOS <24 h / non-septic shock (n = 4,679)\n• No vasopressor ≤24 h (n = 12,173)\n• Hospital I/O completeness <80% (n = 1,741)", fc=BG_RED, ec=C_Q2, tc=C_Q2, body_fs=10.2)
draw_box(68, 55, 29, 12, "Harmonized Feature Extraction", "• Identical 6-hour epoch grid (0–72 h)\n• Standardized 6-feature FR–FT emission vector\n• Zero-shot inference (no refitting)", fc=BG_TEAL, ec=C_Q3, tc=C_Q3, body_fs=10.4)

arrow(17.5, 55, 17.5, 48, NAVY)
arrow(50.0, 55, 50.0, 48, RUST)
arrow(82.5, 55, 82.5, 48, C_Q3)

# Row 3: Final Cohorts
draw_box(3, 33, 29, 15, "Final MIMIC-IV Cohort", "n = 4,618 patients\n49,447 six-hour epochs (0–72 h)\n72-h Crossing: 51.1%  |  Q2 Mort: 56.9%", fc=BG_BLUE, ec=NAVY, tc=NAVY, lw=2.0)
draw_box(35.5, 33, 29, 15, "Final eICU-CRD Cohort", "n = 3,439 patients (52 hospitals)\n36,283 six-hour epochs (0–72 h)\n72-h Crossing: 61.8%  |  Q2 Mort: 47.9%", fc=BG_AMBER, ec=RUST, tc=RUST, lw=2.0)
draw_box(68, 33, 29, 15, "Final SICdb Europe Cohort", "n = 1,139 patients\n11,366 six-hour epochs (0–72 h)\n72-h Crossing: 50.2%  |  Q2 Mort: 45.0%", fc=BG_TEAL, ec=C_Q3, tc=C_Q3, lw=2.0)

# Merge arrows
ax.plot([17.5, 82.5], [29, 29], color=NAVY, lw=2.0)
ax.plot([17.5, 17.5], [33, 29], color=NAVY, lw=2.0)
ax.plot([50.0, 50.0], [33, 29], color=NAVY, lw=2.0)
ax.plot([82.5, 82.5], [33, 29], color=NAVY, lw=2.0)
arrow(50.0, 29, 50.0, 23.5, NAVY, lw=2.2)

# Row 4: Pooled Analytical Pipeline
draw_box(6, 11.5, 88, 12, "Pooled Three-Continent Dynamic FR–FT Study: N = 9,196 Septic Shock Patients (97,096 Six-Hour Epochs)",
         "Step 1: 4-State Masked Gaussian HMM (Q1 FR+/FT+, Q2 FR+/FT−, Q3 FR−/FT+, Q4 FR−/FT−)  •  Zero-Shot Cross-Continental Transfer\nStep 2: Cross-Fitted AIPW Causal Estimation (>500 / >250 / >1,000 mL/6 h) + Vasopressor-Restricted Salvage Fluid Strategy Meta-Analysis",
         fc="#F1F5F9", ec=NAVY, tc=NAVY, title_fs=12.8, body_fs=11.0, lw=2.0)

# Bottom Clinical Highlights Strip
draw_box(6, 1.5, 27.5, 8.2, "Key Finding 1: Dynamic Instability", "50.2%–61.8% cross FR–FT quadrants in 72 h\nQ2 (FR+/FT−) locks in: 96.7%–99.4% / 6 h", fc=BG_RED, ec=C_Q2, tc=C_Q2, title_fs=11.2, body_fs=10.0)
draw_box(36.25, 1.5, 27.5, 8.2, "Key Finding 2: Iatrogenic Congestion", "Liberal fluids in Q1/Q3 push FT+ → FT−\n(+2.3% to +3.0% / 6 h, P ≤ 0.002, E = 1.9–2.8)", fc=BG_AMBER, ec=C_Q4, tc="#92400E", title_fs=11.2, body_fs=10.0)
draw_box(66.5, 1.5, 27.5, 8.2, "Key Finding 3: Precision Fluid Effect", "Q1 premature restriction harms (+2.05 pp, P=0.037)\nQ4 liberal >250 mL harms (+4.1 pp, P=0.001)", fc=BG_TEAL, ec=C_Q3, tc=C_Q3, title_fs=11.2, body_fs=10.0)

save_fig(fig, "Figure1_Cohort_Selection_Flow")

# =========================================================================
# FIGURE 2: 4-Panel Phenotype Discovery, 2D FR-FT Map, Heatmap & Organ Injury
# =========================================================================
fig, axes = plt.subplots(2, 2, figsize=(16.5, 12.2), gridspec_kw={"wspace": 0.32, "hspace": 0.36})

# Panel A: HMM Model Selection
ax = axes[0, 0]
k_vals = s1["K"].values
bic = s1["BIC"].values / 1000.0
ent = s1["relative_entropy"].values
ax.plot(k_vals, bic, "-o", color=NAVY, lw=2.5, markersize=8.5, label="BIC (×10³)")
ax.axvline(4, color=C_Q2, linestyle="--", lw=1.8)
ax.axvspan(3.75, 4.25, color=C_Q2, alpha=0.08)
ax.text(4.12, 514, "Selected K = 4\n(2×2 FR–FT Grid;\nMin Prev = 16.9%)", color=C_Q2, fontsize=11.2, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor=BG_RED, edgecolor=C_Q2, lw=1.1))
ax.set_xlabel("Number of Latent States (K)", fontweight="bold")
ax.set_ylabel("Bayesian Information Criterion (×10³)", color=NAVY, fontweight="bold")
ax.set_xticks(k_vals)
ax.grid(True, linestyle=":", alpha=0.4)
ax2 = ax.twinx()
ax2.spines["top"].set_visible(False)
ax2.plot(k_vals, ent, "--s", color=C_Q3, lw=2.2, markersize=7.5, label="Relative Entropy")
ax2.set_ylabel("Relative Entropy", color=C_Q3, fontweight="bold")
ax2.set_ylim(0.76, 0.96)
ax.set_title("A. Masked Gaussian HMM Model Selection (MIMIC-IV)", loc="left", pad=12)

# Panel B: 2D FR-FT Quadrant Bubble Map (Perfusion Deficit vs Congestion Axis)
ax = axes[0, 1]
means_z = np.array(B["hmm_k4_means_z"])  # shape (4, 6): [logLact, MAP, logUOP, PF, CVP, CumBal]
# Perfusion Deficit score: +logLact - MAP - logUOP; Congestion score: -PF + CVP + CumBal
perf_sc = means_z[:, 0] - means_z[:, 1] - means_z[:, 2]
cong_sc = -means_z[:, 3] + means_z[:, 4] + means_z[:, 5]
m_s2 = s2[s2["Cohort"] == "MIMIC-IV"].reset_index(drop=True)
st_cols = [C_Q1, C_Q2, C_Q3, C_Q4]
st_short = ["Q1: FR+/FT+\n(37.5% ep. | Mort 35.1%)", "Q2: FR+/FT−\n(16.9% ep. | Mort 59.0%)",
            "Q3: FR−/FT+\n(22.0% ep. | Mort 16.7%)", "Q4: FR−/FT−\n(23.6% ep. | Mort 22.6%)"]

ax.axhline(0, color="#64748B", linestyle="--", lw=1.2)
ax.axvline(0, color="#64748B", linestyle="--", lw=1.2)
# Shaded quadrant backgrounds
ax.fill_between([0, 3.0], 0, 3.0, color=C_Q2, alpha=0.06)
ax.fill_between([-2.8, 0], -2.8, 0, color=C_Q3, alpha=0.06)
ax.text(2.85, 2.75, "HIGHEST RISK\nLethal Lock-In Zone", ha="right", va="top", fontsize=10.5, fontweight="bold", color=C_Q2)
ax.text(-2.65, -2.55, "OPTIMAL ZONE\nPerfused & Tolerant", ha="left", va="bottom", fontsize=10.5, fontweight="bold", color=C_Q3)

label_pos_b = [
    (-2.65, 1.55, "left"),    # Q1: upper-left quadrant
    ( 1.95, 0.90, "right"),   # Q2: upper-right quadrant (below bubble)
    (-1.40, -1.25, "left"),   # Q3: lower-left quadrant (above-right of bubble)
    ( 0.72, -1.75, "left"),   # Q4: lower-right quadrant
]
for i in range(4):
    sz = m_s2.loc[i, "Epoch_pct"] * 26
    ax.scatter(cong_sc[i], perf_sc[i], s=sz, color=st_cols[i], alpha=0.88, edgecolor="#111827", lw=1.6, zorder=5)
    lx, ly, ha = label_pos_b[i]
    ax.annotate(st_short[i], xy=(cong_sc[i], perf_sc[i]), xytext=(lx, ly),
                ha=ha, va="center", fontsize=10.4, fontweight="bold", color=st_cols[i],
                arrowprops=dict(arrowstyle="-|>", color=st_cols[i], lw=1.2, shrinkA=2, shrinkB=8),
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=st_cols[i], alpha=0.95, lw=1.0))

ax.set_xlim(-2.8, 3.0); ax.set_ylim(-2.8, 3.0)
ax.set_xlabel("Congestion / Fluid Intolerance Score (FT− Axis →)", fontweight="bold")
ax.set_ylabel("Hypoperfusion / Fluid Need Score (FR+ Axis →)", fontweight="bold")
ax.set_title("B. Two-Dimensional FR–FT Clinical Quadrant Architecture", loc="left", pad=12)
ax.grid(True, linestyle=":", alpha=0.35)

# Panel C: Standardized 6-Feature Emission Heatmap (ZERO title overlap!)
ax = axes[1, 0]
im = ax.imshow(means_z, cmap="RdBu_r", vmin=-1.5, vmax=1.5, aspect="auto")
ax.axvline(2.5, color="#111827", lw=2.2)
for r in range(4):
    for c in range(6):
        val = means_z[r, c]
        tc = "white" if abs(val) > 0.85 else "#111827"
        ax.text(c, r, f"{val:+.2f}", ha="center", va="center", fontsize=11.8, fontweight="bold", color=tc)
ax.set_xticks(range(6))
ax.set_xticklabels(["log\nLactate", "MAP", "log\nUOP", "P/F\nRatio", "CVP", "Cum.\nBalance"], fontsize=11.5, fontweight="bold")
ax.set_yticks(range(4))
ax.set_yticklabels(["Q1: FR+/FT+", "Q2: FR+/FT−", "Q3: FR−/FT+", "Q4: FR−/FT−"], fontsize=11.8, fontweight="bold")
ax.text(1.0, -0.66, "Perfusion / FR Axis", ha="center", va="center", fontsize=11.8, fontweight="bold", color=NAVY)
ax.text(4.0, -0.66, "Congestion / FT Axis", ha="center", va="center", fontsize=11.8, fontweight="bold", color=C_Q2)
cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
cbar.set_label("Standardized Emission Mean (z)", fontweight="bold", fontsize=11.5)
ax.set_title("C. Learned 4-State Physiological Emission Profiles", loc="left", pad=30)

# Panel D: Multi-Organ Injury & Cardiac Stretch Triad (7-d AKI, Vasopressor %, NT-proBNP)
ax = axes[1, 1]
x = np.arange(4); w = 0.34
aki = m_s2["AKI7d_pct"].values
vaso = m_s2["Vaso_pct"].values
bnp = m_s2["NTproBNP_med"].values / 1000.0

b1 = ax.bar(x - w/2, aki, width=w, color=st_cols, alpha=0.88, edgecolor="#111827", lw=1.0, label="7-Day AKI Progression (%)")
b2 = ax.bar(x + w/2, vaso, width=w, color="#CBD5E1", alpha=0.85, edgecolor="#334155", lw=1.0, hatch="//", label="Vasopressor Use (%)")
for px, v in zip(x - w/2, aki):
    ax.text(px, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=10.5, fontweight="bold", color="#111827")
for px, v in zip(x + w/2, vaso):
    ax.text(px, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=10.0, color="#334155")

ax.set_xticks(x); ax.set_xticklabels(["Q1\nFR+/FT+", "Q2\nFR+/FT−", "Q3\nFR−/FT+", "Q4\nFR−/FT−"], fontsize=11.8, fontweight="bold")
ax.set_ylabel("Organ Dysfunction & Vasopressor Burden (%)", fontweight="bold")
ax.set_ylim(0, 114)
ax.grid(axis="y", linestyle=":", alpha=0.4)

ax2 = ax.twinx()
ax2.spines["top"].set_visible(False)
ax2.plot(x, bnp, "-D", color=PURPLE, lw=2.4, markersize=8.5, markeredgecolor="white", markeredgewidth=1.0, label="Median NT-proBNP (×10³ pg/mL)", zorder=6)
bnp_offsets = [(-0.18, 0.35), (-0.18, 0.42), (-0.18, 0.38), (-0.18, 0.35)]
for xi, bv, (dx, dy) in zip(x, bnp, bnp_offsets):
    ax2.text(xi + dx, bv + dy, f"{bv:.1f}k", ha="center", va="bottom", fontsize=10.8, fontweight="bold", color=PURPLE,
             bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88), zorder=7)
ax2.set_ylabel("Median NT-proBNP (×10³ pg/mL)", color=PURPLE, fontweight="bold")
ax2.set_ylim(0, 8.2)

h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=10.2)
ax.set_title("D. Organ-Injury & Cardiac-Stretch Validation (MIMIC-IV)", loc="left", pad=12)

fig.suptitle("Figure 2. Discovery and Biological Validation of Four Dynamic FR–FT Phenotypes in Septic Shock", y=0.995)
save_fig(fig, "Figure2_HMM_BIC_and_FR_FT_Profiles")

# =========================================================================
# FIGURE 3: 4-Panel Dynamic State Evolution, Directed Lock-In Network & 3-Continent Persistence
# =========================================================================
fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.8), gridspec_kw={"wspace": 0.28, "hspace": 0.34})
hrs = np.arange(3, 72, 6)
occ_m = np.array([B["occupancy_mimic"][str(i)] for i in range(12)]) * 100.0  # shape (12, 4)
occ_e = np.array([B["occupancy_eicu"][str(i)] for i in range(12)]) * 100.0

for idx, (occ, title, sw) in enumerate([
    (occ_m, "A. MIMIC-IV 72-h State Trajectory (n = 4,618)", "51.1% cross ≥1 quadrant in 72 h"),
    (occ_e, "B. eICU-CRD 72-h Zero-Shot Trajectory (n = 3,439)", "61.8% cross ≥1 quadrant in 72 h"),
]):
    ax = axes[0, idx]
    ax.stackplot(hrs, occ[:, 0], occ[:, 1], occ[:, 2], occ[:, 3],
                 labels=["Q1: FR+/FT+", "Q2: FR+/FT− (Lethal)", "Q3: FR−/FT+ (Optimal)", "Q4: FR−/FT− (Congested)"],
                 colors=[C_Q1, C_Q2, C_Q3, C_Q4], alpha=0.88, edgecolor="white", linewidth=0.8)
    ax.set_xlim(3, 69); ax.set_ylim(0, 100)
    ax.set_xticks([6, 18, 30, 42, 54, 66])
    ax.set_xticklabels(["6h", "18h", "30h", "42h", "54h", "66h"], fontweight="bold")
    ax.set_xlabel("Time Since ICU Admission", fontweight="bold")
    ax.set_ylabel("State Occupancy (%)", fontweight="bold")
    ax.set_title(title, loc="left", pad=12)
    ax.text(36, 92, sw, ha="center", va="center", fontsize=11.5, fontweight="bold", color="#111827",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#111827", alpha=0.92))

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=4, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=11.8)

# Panel C: Directed Clinical State-Transition Network ("One-Way Congestion Lock-In Trap")
ax = axes[1, 0]
ax.set_xlim(-1.45, 1.45); ax.set_ylim(-1.35, 1.35); ax.axis("off")
ax.set_title("C. Directed 6-Hour Transition Network (One-Way Congestion Lock-In)", loc="left", pad=10)

# Node positions (2x2 clinical grid)
pos = {
    "Q1": (-0.75,  0.65),
    "Q2": ( 0.75,  0.65),
    "Q3": (-0.75, -0.65),
    "Q4": ( 0.75, -0.65),
}
node_info = {
    "Q1": ("Q1: FR+/FT+\nSelf: 88.4%", C_Q1, BG_BLUE),
    "Q2": ("Q2: FR+/FT−\nLOCK-IN: 98.4%", C_Q2, BG_RED),
    "Q3": ("Q3: FR−/FT+\nSelf: 93.1%", C_Q3, BG_TEAL),
    "Q4": ("Q4: FR−/FT−\nLOCK-IN: 98.0%", C_Q4, BG_AMBER),
}
# Shaded right half = Irreversible Congestion Trap
ax.add_patch(FancyBboxPatch((0.06, -1.18), 1.36, 2.38, boxstyle="round,pad=0.05,rounding_size=0.12",
                            facecolor="#FEF2F2", edgecolor=C_Q2, linestyle="--", lw=1.3, alpha=0.6))
ax.text(0.74, 1.07, "IRREVERSIBLE CONGESTION TRAP (FT−)", ha="center", va="center", fontsize=9.8, fontweight="bold", color=C_Q2)

for k, (px, py) in pos.items():
    txt, ec, fc = node_info[k]
    ax.add_patch(FancyBboxPatch((px-0.46, py-0.24), 0.92, 0.48, boxstyle="round,pad=0.04,rounding_size=0.10",
                                facecolor=fc, edgecolor=ec, lw=2.3, zorder=5))
    ax.text(px, py, txt, ha="center", va="center", fontsize=11.5, fontweight="bold", color=ec, zorder=6)

def curved_edge(p1, p2, label, rad=0.15, col=NAVY, lw=2.0, ls="-", lpos=0.5, loff=(0, 0)):
    arr = FancyArrowPatch(p1, p2, connectionstyle=f"arc3,rad={rad}",
                          arrowstyle="-|>", mutation_scale=16, lw=lw, linestyle=ls, color=col, zorder=4)
    ax.add_patch(arr)
    mx = p1[0]*(1-lpos) + p2[0]*lpos + loff[0]
    my = p1[1]*(1-lpos) + p2[1]*lpos + loff[1]
    ax.text(mx, my, label, ha="center", va="center", fontsize=10.4, fontweight="bold", color=col,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=col, alpha=0.95, lw=0.8), zorder=7)

# Key transitions (MIMIC-IV Overall)
curved_edge((-0.28, 0.72), (0.28, 0.72), "2.7%\n(3.9% Liberal)", rad=-0.16, col=C_Q2, lw=2.6, loff=(0, 0.16))
curved_edge((0.28, 0.56), (-0.28, 0.56), "0.0% return", rad=-0.16, col="#94A3B8", lw=1.4, ls="--", loff=(0, -0.14))
curved_edge((-0.85, 0.40), (-0.85, -0.40), "4.3%", rad=0.18, col=C_Q3, lw=2.2, loff=(-0.22, 0))
curved_edge((-0.65, -0.40), (-0.65, 0.40), "5.6%", rad=0.18, col=C_Q1, lw=2.2, loff=(0.22, 0))
curved_edge((-0.32, 0.42), (0.36, -0.42), "4.6%\n(6.5% Lib.)", rad=0.12, col=C_Q4, lw=2.4, loff=(-0.10, -0.02))
curved_edge((0.86, 0.40), (0.86, -0.40), "1.5%", rad=-0.18, col=SLATE, lw=1.8, loff=(0.22, 0))
curved_edge((0.64, -0.40), (0.64, 0.40), "1.4%", rad=-0.18, col=C_Q2, lw=1.8, loff=(-0.22, 0))
curved_edge((0.28, -0.68), (-0.28, -0.68), "0.6% exit", rad=0.15, col="#94A3B8", lw=1.4, ls="--", loff=(0, -0.16))

# Panel D: Three-Continent 6-h Self-Persistence Comparison (MIMIC, eICU, SICdb)
ax = axes[1, 1]
st_codes = ["Q1_FR+_FT+", "Q2_FR+_FT-", "Q3_FR-_FT+", "Q4_FR-_FT-"]
st_disp = ["Q1: FR+/FT+", "Q2: FR+/FT−\n(Lock-In)", "Q3: FR−/FT+", "Q4: FR−/FT−\n(Lock-In)"]
cohs_p = [("MIMIC-IV", "MIMIC-IV (USA)", NAVY), ("eICU-CRD", "eICU-CRD (USA)", C_Q4), ("SICdb_Europe", "SICdb (Austria)", C_Q3)]
y = np.arange(4)[::-1]; h = 0.24
for j, (ck, clab, col) in enumerate(cohs_p):
    vals = [s7[(s7["Cohort"] == ck) & (s7["State"] == sc)]["Self_Persistence_pct"].iloc[0] for sc in st_codes]
    pos_y = y + (1 - j)*h - h/2 + 0.12
    ax.barh(pos_y, vals, height=h*0.88, color=col, alpha=0.88, edgecolor="#111827", lw=0.7, label=clab)
    for py, v in zip(pos_y, vals):
        ax.text(v + 0.5, py, f"{v:.1f}%", va="center", ha="left", fontsize=10.2, fontweight="bold", color=col)
ax.axvline(95.0, color=C_Q2, linestyle="--", lw=1.3)
ax.text(94.4, 3.32, "95% Lock-In\nThreshold", ha="right", va="top", fontsize=9.6, fontweight="bold", color=C_Q2)
ax.set_yticks(y); ax.set_yticklabels(st_disp, fontsize=11.5, fontweight="bold")
ax.set_xlim(75, 105.5)
ax.set_xlabel("6-Hour State Self-Persistence Probability (%)", fontweight="bold")
ax.set_title("D. Three-Continent 6-Hour State Lock-In Replication", loc="left", pad=12)
ax.set_ylim(-0.55, 4.25)
ax.legend(loc="upper center", ncol=3, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=9.8, columnspacing=0.9, handlelength=1.4)
ax.grid(axis="x", linestyle=":", alpha=0.4)

fig.subplots_adjust(top=0.89)
fig.suptitle("Figure 3. Dynamic 72-Hour FR–FT Transitions and One-Way Congestion Lock-In Across Three Continents", y=0.995)
save_fig(fig, "Figure3_Dynamic_Transitions_72h")

# =========================================================================
# FIGURE 4: 3-Panel Clinically Actionable Causal Fluid Strategy Atlas
# =========================================================================
fig = plt.figure(figsize=(17.2, 10.6))
gs = fig.add_gridspec(2, 2, width_ratios=[1.18, 1.0], wspace=0.34, hspace=0.36)

# Panel A (Left, spans both rows): Primary >500 mL/6h State-Stratified Mortality Forest Plot
ax = fig.add_subplot(gs[:, 0])
st_list = ["Q1: FR+/FT+", "Q2: FR+/FT−", "Q3: FR−/FT+", "Q4: FR−/FT−"]
pooled_m = {d["State"]: d for d in B["pooled_mort_rd"]}
rows_a = []
for si, st in enumerate(st_list):
    rm = s4[(s4["Cohort"] == "MIMIC-IV") & (s4["State"] == st) & (s4["Outcome"] == "mort_28d")].iloc[0]
    re_ = s4[(s4["Cohort"] == "eICU-CRD") & (s4["State"] == st) & (s4["Outcome"] == "mort_28d")].iloc[0]
    pm = pooled_m[st]
    rows_a.append((f"{st} | MIMIC-IV", rm["ate"]*100, rm["ci_lo"]*100, rm["ci_hi"]*100, f"P={rm['p_value']:.3f}", NAVY, "o", False))
    rows_a.append((f"{st} | eICU-CRD", re_["ate"]*100, re_["ci_lo"]*100, re_["ci_hi"]*100, f"P={re_['p_value']:.3f}", RUST, "s", False))
    rows_a.append((f"{st} | Pooled RE", pm["pooled_rd"]*100, pm["ci_lo"]*100, pm["ci_hi"]*100, f"I²={pm['I2_pct']:.0f}%", "#111827", "D", True))

y_a = np.arange(len(rows_a))[::-1]
ax.axvspan(-10.5, 0, color=C_Q3, alpha=0.05)
ax.axvspan(0, 15.5, color=C_Q2, alpha=0.05)
ax.axvline(0, color=C_Q2, linestyle="--", lw=1.5)
for sep in [2.5, 5.5, 8.5]:
    ax.axhline(sep, color="#CBD5E1", lw=1.0, linestyle=":")
for yi, (lbl, e, lo, hi, ptxt, col, mk, is_p) in zip(y_a, rows_a):
    ax.errorbar(e, yi, xerr=[[e-lo], [hi-e]], fmt=mk, color=col, ecolor=col,
                markersize=9.2 if is_p else 7.5, elinewidth=2.3 if is_p else 1.7, capsize=4, markeredgecolor="#111827")
    ax.text(6.6, yi, f"{e:+.2f}% ({lo:+.2f} to {hi:+.2f})  {ptxt}", va="center", ha="left",
            fontsize=10.6, fontweight="bold" if is_p else "normal", color=col)
ax.set_yticks(y_a); ax.set_yticklabels([r[0] for r in rows_a], fontsize=11.2)
ax.set_xlim(-10.2, 17.5)
ax.set_xlabel("28-Day Mortality RD (pp): Liberal (>500 mL/6 h) − Restrictive (≤500 mL/6 h)", fontweight="bold")
ax.set_ylim(-0.6, 12.35)
ax.text(-5.2, 11.68, "← Favors Liberal", ha="center", va="bottom", fontsize=11.2, fontweight="bold", color=C_Q3)
ax.text(3.8, 11.68, "Favors Restrictive →", ha="center", va="bottom", fontsize=11.2, fontweight="bold", color=C_Q2)
ax.set_title("A. Primary State-Stratified Fluid Effects (>500 mL/6 h)\n(Consistent Directional Inversion: Q2 vs. Q4, I² = 0%)", loc="left", pad=14)
ax.grid(axis="x", linestyle=":", alpha=0.35)

# Panel B (Top Right): Sharpest Clinically Significant Contrast (>250 mL/6 h Cutoff)
ax = fig.add_subplot(gs[0, 1])
sub250 = s5[s5["Threshold"] == ">250 mL/6h"].copy()
order_b = [("Q2: FR+/FT−", "MIMIC-IV"), ("Q2: FR+/FT−", "eICU-CRD"),
           ("Q4: FR−/FT−", "MIMIC-IV"), ("Q4: FR−/FT−", "eICU-CRD")]
y_b = np.arange(len(order_b))[::-1]
ax.axvline(0, color="#64748B", linestyle="--", lw=1.4)
ax.axhline(1.5, color="#CBD5E1", lw=1.1)
for yi, (st, coh) in zip(y_b, order_b):
    r = sub250[(sub250["State"] == st) & (sub250["Cohort"] == coh)].iloc[0]
    e, lo, hi, pv = r["ate"]*100, r["ci_lo"]*100, r["ci_hi"]*100, r["p_value"]
    col = C_Q3 if e < 0 else C_Q2
    ax.errorbar(e, yi, xerr=[[e-lo], [hi-e]], fmt="o", color=col, ecolor=col, markersize=9.0, elinewidth=2.2, capsize=4.5, markeredgecolor="#111827")
    sig = "*" if pv < 0.05 else ""
    ax.text(hi + 0.5, yi, f"{e:+.1f} pp (P={pv:.3f}{sig})", va="center", ha="left", fontsize=11.0, fontweight="bold" if pv < 0.05 else "normal", color=col)
ax.set_yticks(y_b); ax.set_yticklabels([f"{st}\n({coh})" for st, coh in order_b], fontsize=11.2, fontweight="bold")
ax.set_xlim(-13.5, 16.0)
ax.set_xlabel("28-Day Mortality RD at >250 mL/6 h Cutoff (pp)", fontweight="bold")
ax.set_title("B. Significant Effect Reversal at >250 mL/6 h Cutoff\n(Q2 Liberal Benefit vs. Q4 Liberal Harm)", loc="left", pad=12)
ax.grid(axis="x", linestyle=":", alpha=0.4)

# Panel C (Bottom Right): 3-Continent Salvage vs. Premature Fluid Restriction (Table S8)
ax = fig.add_subplot(gs[1, 1])
sub8 = s8[s8["Outcome"] == "mort_28d"]
order_c = [
    ("Q2_FR+_FT-", "MIMIC-IV", "Q2 | MIMIC-IV", False),
    ("Q2_FR+_FT-", "eICU-CRD", "Q2 | eICU-CRD", False),
    ("Q2_FR+_FT-", "SICdb_Europe", "Q2 | SICdb (EU)", False),
    ("Q2_FR+_FT-", "Pooled_3DB_RE", "Q2 | Pooled 3-DB", True),
    ("Q1_FR+_FT+", "MIMIC-IV", "Q1 | MIMIC-IV", False),
    ("Q1_FR+_FT+", "eICU-CRD", "Q1 | eICU-CRD", False),
    ("Q1_FR+_FT+", "SICdb_Europe", "Q1 | SICdb (EU)", False),
    ("Q1_FR+_FT+", "Pooled_3DB_RE", "Q1 | Pooled 3-DB", True),
]
y_c = np.arange(len(order_c))[::-1]
ax.axvline(0, color="#64748B", linestyle="--", lw=1.4)
ax.axhline(3.5, color="#CBD5E1", lw=1.1)
for yi, (st, coh, lbl, is_p) in zip(y_c, order_c):
    r = sub8[(sub8["State"] == st) & (sub8["Cohort"] == coh)].iloc[0]
    e, lo, hi, pv = r["Diff"], r["CI_Lo"], r["CI_Hi"], r["P_value"]
    col = C_Q2 if "Q2" in st else C_Q1
    ax.errorbar(e, yi, xerr=[[e-lo], [hi-e]], fmt="D" if is_p else "o", color=col, ecolor=col,
                markersize=8.8 if is_p else 7.2, elinewidth=2.2 if is_p else 1.7, capsize=3.8, markeredgecolor="#111827")
    sig = "*" if pv < 0.05 else ""
    ax.text(hi + 0.45, yi, f"{e:+.2f} pp (P={pv:.3f}{sig})", va="center", ha="left", fontsize=10.4,
            fontweight="bold" if (is_p or pv < 0.05) else "normal", color="#111827")
ax.set_yticks(y_c); ax.set_yticklabels([x[2] for x in order_c], fontsize=10.8, fontweight="bold")
ax.set_xlim(-7.2, 22.0)
ax.set_xlabel("28-Day Mortality RD: Vaso-Restricted vs. Liberal (pp)", fontweight="bold")
ax.set_title("C. Three-Continent Vasopressor-Restricted Fluid Strategy\n(Premature Q1 Restriction Harms: +2.05 pp, P = 0.037*)", loc="left", pad=12)
ax.grid(axis="x", linestyle=":", alpha=0.4)

fig.suptitle("Figure 4. State-Stratified Causal Fluid Effects, Threshold Reversal, and Three-Continent Restriction Audit", y=0.99)
save_fig(fig, "Figure4_State_Stratified_Fluid_Effects")

# =========================================================================
# FIGURE 5: 3-Panel Iatrogenic Congestion Progression, 7-Day AKI & Subgroup Signals
# =========================================================================
fig, axes = plt.subplots(1, 3, figsize=(18.0, 6.8), gridspec_kw={"wspace": 0.34})

# Panel A: Next-Epoch Transition into Congestion (FT-) with E-values
ax = axes[0]
cong_rows = [
    ("MIMIC-IV", "Q1: FR+/FT+", "MIMIC\nQ1"),
    ("eICU-CRD", "Q1: FR+/FT+", "eICU\nQ1"),
    ("MIMIC-IV", "Q3: FR−/FT+", "MIMIC\nQ3"),
    ("eICU-CRD", "Q3: FR−/FT+", "eICU\nQ3"),
]
x = np.arange(4); w = 0.34
r_ctrl, r_trt, ann = [], [], []
for coh, st, _ in cong_rows:
    r = s4[(s4["Cohort"] == coh) & (s4["State"] == st) & (s4["Outcome"] == "next_is_ft_neg")].iloc[0]
    r_ctrl.append(r["risk_control"]*100)
    r_trt.append(r["risk_treated"]*100)
    ev = f"\nE={r['e_value']:.2f}" if pd.notna(r["e_value"]) else ""
    pt = "P<0.001" if r["p_value"] < 0.001 else f"P={r['p_value']:.3f}"
    ann.append(f"+{r['ate']*100:.1f} pp\n{pt}{ev}")

ax.bar(x - w/2, r_ctrl, width=w, color=SLATE, alpha=0.88, edgecolor="#111827", label="Restrictive (≤500 mL/6 h)")
ax.bar(x + w/2, r_trt, width=w, color=C_Q2, alpha=0.88, edgecolor="#111827", label="Liberal (>500 mL/6 h)")
for xi, topv, txt in zip(x, r_trt, ann):
    ax.text(xi, topv + 0.7, txt, ha="center", va="bottom", fontsize=10.2, fontweight="bold", color=C_Q2)
ax.set_xticks(x); ax.set_xticklabels([c[2] for c in cong_rows], fontsize=11.5, fontweight="bold")
ax.set_ylabel("Next-Epoch (t+6 h) Congestion Transition (%)", fontweight="bold")
ax.set_ylim(0, 17.5)
ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=10.2)
ax.set_title("A. Iatrogenic Progression Into FT−\n(Consistent Across Both US Cohorts)", loc="left", pad=12)
ax.grid(axis="y", linestyle=":", alpha=0.4)

# Panel B: State-Stratified 7-Day AKI Causal Effect (MIMIC-IV)
ax = axes[1]
aki_df = s4[(s4["Cohort"] == "MIMIC-IV") & (s4["Outcome"] == "aki_7d")].reset_index(drop=True)
y_ak = np.arange(4)[::-1]
ax.axvline(0, color="#64748B", linestyle="--", lw=1.4)
ax.axvspan(-15, 0, color=C_Q3, alpha=0.05)
ax.axvspan(0, 8, color=C_Q2, alpha=0.05)
for yi, (_, r) in zip(y_ak, aki_df.iterrows()):
    e, lo, hi, pv = r["ate"]*100, r["ci_lo"]*100, r["ci_hi"]*100, r["p_value"]
    col = C_Q3 if pv < 0.05 else SLATE
    ax.errorbar(e, yi, xerr=[[e-lo], [hi-e]], fmt="D" if pv < 0.05 else "o", color=col, ecolor=col,
                markersize=9.5 if pv < 0.05 else 8.0, elinewidth=2.3 if pv < 0.05 else 1.8, capsize=4.5, markeredgecolor="#111827")
    pt = "P<0.0001*" if pv < 0.0001 else f"P={pv:.3f}"
    if pv < 0.05:
        ax.text(e, yi + 0.20, f"{e:+.2f} pp ({pt})", va="bottom", ha="center", fontsize=10.8,
                fontweight="bold", color=col,
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=col, alpha=0.92, lw=0.8))
    else:
        ax.text(hi + 0.45, yi, f"{e:+.2f} pp\n({pt})", va="center", ha="left", fontsize=10.6, color=col)
ax.set_yticks(y_ak); ax.set_yticklabels(["Q1: FR+/FT+", "Q2: FR+/FT−", "Q3: FR−/FT+", "Q4: FR−/FT−"], fontsize=11.5, fontweight="bold")
ax.set_xlim(-14.5, 9.2)
ax.set_xlabel("7-Day AKI Progression RD (pp): Liberal − Restrictive", fontweight="bold")
ax.set_title("B. 7-Day AKI Causal Effect (MIMIC-IV)\n(Q2 Renal Protection: −8.77 pp, E = 1.53)", loc="left", pad=12)
ax.grid(axis="x", linestyle=":", alpha=0.4)

# Panel C: Clinical Subgroup Heterogeneity (Pulmonary vs Non-Pulmonary Sepsis & CVP Measured, Table S6)
ax = axes[2]
sub_rows = [
    ("Q2: FR+/FT−", "Pulmonary Sepsis", "Q2 | Pulmonary"),
    ("Q2: FR+/FT−", "Non-Pulmonary Sepsis", "Q2 | Non-Pulm."),
    ("Q2: FR+/FT−", "CVP Measured", "Q2 | CVP Meas."),
    ("Q1: FR+/FT+", "Pulmonary Sepsis", "Q1 | Pulmonary"),
    ("Q4: FR−/FT−", "Pulmonary Sepsis", "Q4 | Pulmonary"),
    ("Q4: FR−/FT−", "Non-Pulmonary Sepsis", "Q4 | Non-Pulm."),
]
y_sg = np.arange(len(sub_rows))[::-1]
ax.axvline(0, color="#64748B", linestyle="--", lw=1.4)
ax.axhline(2.5, color="#CBD5E1", lw=1.1)
for yi, (st, sg, lbl) in zip(y_sg, sub_rows):
    r = s6[(s6["State"] == st) & (s6["Subgroup"] == sg)].iloc[0]
    e, lo, hi, pv = r["ate"]*100, r["ci_lo"]*100, r["ci_hi"]*100, r["p_value"]
    col = C_Q3 if e < -1.5 else (C_Q2 if e > 1.5 else NAVY)
    ax.errorbar(e, yi, xerr=[[e-lo], [hi-e]], fmt="o", color=col, ecolor=col, markersize=8.2, elinewidth=1.9, capsize=4, markeredgecolor="#111827")
    ax.text(hi + 0.5, yi, f"{e:+.1f} pp (P={pv:.3f})", va="center", ha="left", fontsize=10.2,
            fontweight="bold" if pv < 0.06 else "normal", color="#111827")
ax.set_yticks(y_sg); ax.set_yticklabels([r[2] for r in sub_rows], fontsize=11.0, fontweight="bold")
ax.set_xlim(-13.0, 17.5)
ax.set_xlabel("28-Day Mortality RD (pp): Liberal − Restrictive", fontweight="bold")
ax.set_title("C. Clinical Subgroup Sensitivity (MIMIC-IV)\n(Pulmonary vs. Non-Pulmonary & CVP)", loc="left", pad=12)
ax.grid(axis="x", linestyle=":", alpha=0.4)

fig.suptitle("Figure 5. Mechanistic Organ-Specific Effects: Congestion Progression, 7-Day AKI Protection, and Subgroups", y=1.03)
save_fig(fig, "Figure5_NextEpoch_Congestion_Risk")

# =========================================================================
# FIGURE 6: 3-Panel Three-Continent External Validation & Phenotype Stability
# =========================================================================
fig, axes = plt.subplots(1, 3, figsize=(18.2, 6.6), gridspec_kw={"wspace": 0.30})

# Panel A: Transition Matrix Concordance (r = 1.000)
ax = axes[0]
tm = np.array(B["T_mimic_all"]).flatten() * 100.0
te = np.array(B["T_eicu_all"]).flatten() * 100.0
ax.plot([0, 100], [0, 100], "--", color="#94A3B8", lw=1.4)
ax.scatter(tm, te, s=82, color=NAVY, edgecolor="white", lw=1.0, zorder=5)
ax.annotate("Q2 Lock-In\n(98.4% vs 96.1%)", xy=(98.4, 96.1), xytext=(44, 66),
            fontsize=10.5, fontweight="bold", color=C_Q2,
            arrowprops=dict(arrowstyle="-|>", color=C_Q2, lw=1.3),
            bbox=dict(boxstyle="round,pad=0.25", facecolor=BG_RED, edgecolor=C_Q2))
ax.text(6, 86, "Pearson r = 1.000\nP = 1.6 × $10^{-23}$\n(16 state pairs)", fontsize=11.5, fontweight="bold", color=NAVY,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=BG_BLUE, edgecolor=NAVY, lw=1.2))
ax.set_xlim(-3, 104); ax.set_ylim(-3, 104)
ax.set_xlabel("MIMIC-IV 6-h Transition Probability (%)", fontweight="bold")
ax.set_ylabel("eICU-CRD Zero-Shot Transition Probability (%)", fontweight="bold")
ax.set_title("A. Zero-Shot Transition Concordance", loc="left", pad=12)
ax.grid(True, linestyle=":", alpha=0.4)

# Panel B: Three-Continent 28-Day Mortality Gradient (MIMIC, eICU, SICdb)
ax = axes[1]
st_codes = ["Q1_FR+_FT+", "Q2_FR+_FT-", "Q3_FR-_FT+", "Q4_FR-_FT-"]
st_disp = ["Q1\nFR+/FT+", "Q2\nFR+/FT−", "Q3\nFR−/FT+", "Q4\nFR−/FT−"]
x = np.arange(4); w = 0.25
for j, (ck, clab, col) in enumerate([("MIMIC-IV", "MIMIC-IV (US)", NAVY),
                                     ("eICU-CRD", "eICU-CRD (US)", C_Q4),
                                     ("SICdb_Europe", "SICdb (Austria)", C_Q3)]):
    vals = [s7[(s7["Cohort"] == ck) & (s7["State"] == sc)]["Mort_28d_pct"].iloc[0] for sc in st_codes]
    pos_x = x + (j - 1)*w
    ax.bar(pos_x, vals, width=w*0.92, color=col, alpha=0.88, edgecolor="#111827", lw=0.8, label=clab)
    for px, v in zip(pos_x, vals):
        ax.text(px, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=col)
ax.set_xticks(x); ax.set_xticklabels(st_disp, fontsize=11.5, fontweight="bold")
ax.set_ylabel("Observed 28-Day Mortality (%)", fontweight="bold")
ax.set_ylim(0, 68)
ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=10.2)
ax.set_title("B. Three-Continent Mortality Gradient (~3× Gap)", loc="left", pad=12)
ax.grid(axis="y", linestyle=":", alpha=0.4)

# Panel C: Cross-Continental Physiological Phenotype Conservation (Lactate & Cum. Balance)
ax = axes[2]
for j, (ck, clab, col, mk) in enumerate([("MIMIC-IV", "MIMIC-IV (US)", NAVY, "o"),
                                         ("eICU-CRD", "eICU-CRD (US)", C_Q4, "s"),
                                         ("SICdb_Europe", "SICdb (Austria)", C_Q3, "D")]):
    lacs = [s7[(s7["Cohort"] == ck) & (s7["State"] == sc)]["Median_Lactate"].iloc[0] for sc in st_codes]
    ax.plot(x + (j-1)*0.08, lacs, f"-{mk}", color=col, lw=2.2, markersize=8.5, markeredgecolor="#111827", label=f"{clab}: Lactate")
ax.set_xticks(x); ax.set_xticklabels(st_disp, fontsize=11.5, fontweight="bold")
ax.set_ylabel("Median Lactate (mmol/L)", fontweight="bold", color=NAVY)
ax.set_ylim(0, 7.2)
ax.grid(axis="y", linestyle=":", alpha=0.4)

ax2 = ax.twinx()
ax2.spines["top"].set_visible(False)
for j, (ck, clab, col) in enumerate([("MIMIC-IV", "MIMIC", NAVY), ("eICU-CRD", "eICU", C_Q4), ("SICdb_Europe", "SICdb", C_Q3)]):
    bals = [s7[(s7["Cohort"] == ck) & (s7["State"] == sc)]["Median_CumBal_mL"].iloc[0] / 1000.0 for sc in st_codes]
    ax2.bar(x + (j-1)*0.22, bals, width=0.20, color=col, alpha=0.22, edgecolor=col, lw=1.0)
ax2.set_ylabel("Median Cumulative Balance (L, Shaded Bars)", fontweight="bold", color=SLATE)
ax2.set_ylim(-1.0, 19.5)
ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=9.8)
ax.set_title("C. Physiological Conservation (Lactate & Balance)", loc="left", pad=12)

fig.suptitle("Figure 6. Three-Continent Zero-Shot External Validation: Concordance, Mortality, and Physiology", y=1.03)
save_fig(fig, "Figure6_External_Validation_Concordance")

# ---- Sync to GitHub repo & rebuild D2 ZIP ----
for fn in sorted(os.listdir(OPT_DIR)):
    if (fn.endswith(".pdf") or fn == "Graphical_Abstract_Illustrated.jpg") and not fn.startswith("._"):
        shutil.copy2(os.path.join(OPT_DIR, fn), os.path.join(REPO_DIR, "figures", fn))
shutil.copy2("/tmp/build_d2_critical_care_master_figs.py", os.path.join(RES, "d2_generate_figures_pdf.py"))
shutil.copy2("/tmp/build_d2_critical_care_master_figs.py", os.path.join(REPO_DIR, "scripts", "d2_generate_figures_pdf.py"))

subprocess.run(["git", "add", "-A"], cwd=REPO_DIR, check=True)
st = subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_DIR, text=True).strip()
if st:
    subprocess.run(["git", "commit", "-m", "Redesign all 6 main figures in Critical Care multi-panel top-journal style highlighting clinically significant findings"], cwd=REPO_DIR, check=True, stdout=subprocess.DEVNULL)

zip_path = os.path.join(D2_ROOT, "Direction2_CriticalCare_Submission_Final.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for root_dir, _, files in os.walk(SUB):
        for fn in sorted(files):
            if fn.startswith(("._", "~$", ".DS_Store")): continue
            fp = os.path.join(root_dir, fn)
            zf.write(fp, os.path.relpath(fp, SUB))
print("ALL 6 CRITICAL CARE MASTER FIGURES BUILT, SYNCED & ZIPPED!")
