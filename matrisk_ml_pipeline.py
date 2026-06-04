#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║             MatRisk AI — Predictive Material-Financial Risk ML              ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Primary   │ DS3: Infrastructure Bridge Risk Classification                 ║
║            │   Target → is_high_risk  (condition_rating ≤ 5 = "At Risk")   ║
║            │   Models → XGBoostClassifier  vs  RandomForestClassifier       ║
║  Secondary │ DS1: Material Stability Classification                         ║
║            │   Target → is_stable (1 = thermodynamically stable)            ║
║            │   Models → same reusable Pipeline                              ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Section 1 │ Exploratory Data Analysis (EDA Checklist + Visualisations)    ║
║  Section 2 │ Data Preprocessing Pipeline (Imputation, Encoding, Scaling)   ║
║  Section 3 │ Model Training & Baseline Selection (CV comparison)           ║
║  Section 4 │ Evaluation Metrics (Confusion Matrix, ROC-AUC, PR Curve)      ║
║  Section 5 │ Model Export (Joblib Pipeline + Inference Script)              ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Requirements: Python 3.10+ │ pandas │ scikit-learn │ xgboost              ║
║                matplotlib   │ seaborn │ joblib │ numpy                     ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

# ─────────────────────────────────────────────────────────────────────────────
# IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
import warnings
import textwrap
import joblib
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                          # Non-interactive backend — safe for CI/servers
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional

# Scikit-learn — preprocessing & pipeline
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# Scikit-learn — model selection
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate,
)

# Scikit-learn — models
from sklearn.ensemble import RandomForestClassifier

# Scikit-learn — metrics
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    roc_auc_score,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
    f1_score,
    accuracy_score,
)

# XGBoost
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)

# ── Output directories ──────────────────────────────────────────────────────
PLOTS_DIR  = Path("outputs/plots")
MODELS_DIR = Path("outputs/models")
REPORTS_DIR = Path("outputs/reports")
for _d in [PLOTS_DIR, MODELS_DIR, REPORTS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ── Data paths  (local sample datasets supplied with the assignment) ─────────
DATA_DIR = Path(os.environ.get(
    "MATRISK_DATA_DIR",
    Path.home() / "Downloads" / "MatRisk Data Set Sample",
))
DS1_PATH = DATA_DIR / "DS1_material_properties_5500.csv"
DS3_PATH = DATA_DIR / "DS3_infrastructure_bridges_5000.csv"

# ── Plot aesthetics ─────────────────────────────────────────────────────────
PALETTE = {
    "primary":   "#2E86AB",   # steel blue   – infrastructure / material
    "secondary": "#A23B72",   # magenta      – financial signal
    "accent":    "#F18F01",   # amber        – risk highlight
    "safe":      "#4CAF50",   # green        – good condition
    "danger":    "#E53935",   # red          – high risk
    "neutral":   "#607D8B",   # slate        – background / grid
}

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.05)
plt.rcParams.update({
    "figure.dpi":     150,
    "savefig.dpi":    150,
    "savefig.bbox":   "tight",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "font.family":    "DejaVu Sans",
})


# ══════════════════════════════════════════════════════════════════════════════
#  ███████╗███████╗ ██████╗████████╗██╗ ██████╗ ███╗   ██╗    ██╗
#  ██╔════╝██╔════╝██╔════╝╚══██╔══╝██║██╔═══██╗████╗  ██║    ██║
#  ███████╗█████╗  ██║        ██║   ██║██║   ██║██╔██╗ ██║    ██║
#  ╚════██║██╔══╝  ██║        ██║   ██║██║   ██║██║╚██╗██║    ╚═╝
#  ███████║███████╗╚██████╗   ██║   ██║╚██████╔╝██║ ╚████║    ██╗
#  ╚══════╝╚══════╝ ╚═════╝   ╚═╝   ╚═╝ ╚═════╝ ╚═╝  ╚═══╝   ╚═╝
#  EXPLORATORY DATA ANALYSIS (EDA) CHECKLIST
# ══════════════════════════════════════════════════════════════════════════════
# EDA CHECKLIST
# ─────────────────────────────────────────────────────────────────────────────
# ☐ DS3 (Bridges):
#     [1] Dataset shape, dtypes, missing value audit
#     [2] Target class distribution  →  class imbalance check
#     [3] Condition rating histogram
#     [4] Material type frequencies
#     [5] Age × condition scatter coloured by risk class
#     [6] Corrosion rate by environment (boxplot)
#     [7] Condition rating by material (violin)
#     [8] Pearson correlation heatmap of numeric features
#     [9] Engineered features: thickness loss % and life consumed %
# ☐ DS1 (Materials):
#    [10] Crystal system distribution
#    [11] Stability target balance
#    [12] Formation energy split by is_stable
#    [13] Bulk vs shear modulus scatter
#    [14] Physics constraint validation: E = 2G(1+ν) = 3K(1−2ν)
#    [15] Poisson ratio — verify bounds −1 < ν < 0.5
# ─────────────────────────────────────────────────────────────────────────────

def load_bridge_data() -> pd.DataFrame:
    """Load DS3 (infrastructure bridges) and apply target engineering."""
    df = pd.read_csv(DS3_PATH)

    # ── Target engineering ───────────────────────────────────────────────────
    # NBI standard: 9=Excellent … 5=Fair … 1=Imminent Failure
    # Threshold ≤5 ("Fair or worse") triggers engineering review / loan watch.
    df["is_high_risk"] = (df["condition_rating"] <= 5).astype(int)

    # ── Feature engineering ──────────────────────────────────────────────────
    # Percentage of structural thickness already lost to corrosion.
    # Higher loss → faster crack propagation (Paris' Law).
    df["thickness_loss_pct"] = (
        (df["original_thickness_mm"] - df["remaining_thickness_mm"])
        / df["original_thickness_mm"].clip(lower=1e-6)
    ) * 100

    # Fraction of design life already consumed — proxy for remaining life.
    df["life_consumed_pct"] = (
        df["age_years"] / df["design_life_years"].clip(lower=1)
    ) * 100

    # Years elapsed since the last inspection (staleness of condition data).
    df["last_inspection_date"] = pd.to_datetime(
        df["last_inspection_date"], errors="coerce"
    )
    ref_date = pd.Timestamp("2024-01-01")
    df["years_since_inspection"] = (
        (ref_date - df["last_inspection_date"]).dt.days / 365.25
    ).fillna(df["age_years"].median())

    print(f"[DS3] Loaded {len(df):,} bridges | "
          f"At-Risk (≤5): {df['is_high_risk'].sum():,} "
          f"({df['is_high_risk'].mean()*100:.1f}%)")
    return df


def load_material_data() -> pd.DataFrame:
    """Load DS1 (material properties) — target is is_stable."""
    df = pd.read_csv(DS1_PATH)

    # Physics constraint flags — used in EDA only, not features
    df["poisson_valid"]   = df["poisson_ratio"].between(-1.0, 0.5)
    df["moduli_positive"] = (df["bulk_modulus_GPa"] > 0) & (df["shear_modulus_GPa"] > 0)

    # Elastic consistency: Young's modulus from K and G must match
    # E_K = 3K(1−2ν)   |   E_G = 2G(1+ν)   →   difference should be ≈ 0
    df["E_from_K"] = 3 * df["bulk_modulus_GPa"]  * (1 - 2 * df["poisson_ratio"])
    df["E_from_G"] = 2 * df["shear_modulus_GPa"] * (1 + df["poisson_ratio"])
    df["elastic_residual_pct"] = (
        (df["E_from_K"] - df["E_from_G"]).abs()
        / df["E_from_K"].abs().clip(lower=1e-6)
    ) * 100

    stable_pct = df["is_stable"].mean() * 100
    violations = (~df["poisson_valid"]).sum()
    print(f"[DS1] Loaded {len(df):,} materials | "
          f"Stable: {stable_pct:.1f}% | "
          f"Poisson violations: {violations}")
    return df


def eda_section1_bridge_overview(df: pd.DataFrame) -> None:
    """EDA Figure 1 — Bridge dataset: target, distributions, correlations."""
    fig = plt.figure(figsize=(18, 14))
    gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.45)
    fig.suptitle(
        "MatRisk AI │ EDA Section 1 — Infrastructure Bridge Dataset (DS3)",
        fontsize=14, fontweight="bold", y=0.98,
    )

    # ── Panel A: Class distribution ─────────────────────────────────────────
    ax_a = fig.add_subplot(gs[0, 0])
    counts = df["is_high_risk"].value_counts().sort_index()
    colors = [PALETTE["safe"], PALETTE["danger"]]
    bars = ax_a.bar(["Normal (0)", "High Risk (1)"], counts.values,
                    color=colors, edgecolor="white", linewidth=1.5, width=0.55)
    for bar, val in zip(bars, counts.values):
        ax_a.text(bar.get_x() + bar.get_width() / 2,
                  bar.get_height() + 30, f"{val:,}", ha="center",
                  va="bottom", fontsize=10, fontweight="bold")
    ax_a.set_title("A  Target Class Balance", fontweight="bold")
    ax_a.set_ylabel("Count")
    ratio = counts[0] / max(counts[1], 1)
    ax_a.text(0.97, 0.92, f"Imbalance ratio\n{ratio:.1f} : 1",
              transform=ax_a.transAxes, ha="right", fontsize=9,
              color=PALETTE["danger"],
              bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff3e0", alpha=0.9))

    # ── Panel B: Condition rating histogram ──────────────────────────────────
    ax_b = fig.add_subplot(gs[0, 1])
    cmap_vals = df["condition_rating"].value_counts().sort_index()
    bar_colors = [
        PALETTE["danger"] if r <= 5 else PALETTE["safe"]
        for r in cmap_vals.index
    ]
    ax_b.bar(cmap_vals.index, cmap_vals.values, color=bar_colors,
             edgecolor="white", linewidth=1.2)
    ax_b.axvline(5.5, color=PALETTE["accent"], linestyle="--",
                 linewidth=1.8, label="Risk threshold (≤5)")
    ax_b.set_title("B  Condition Rating Distribution", fontweight="bold")
    ax_b.set_xlabel("NBI Condition Rating (1–9)")
    ax_b.set_ylabel("Count")
    ax_b.legend(fontsize=8)
    ax_b.set_xticks(range(0, 10))

    # ── Panel C: Material type frequency ─────────────────────────────────────
    ax_c = fig.add_subplot(gs[0, 2])
    mat_counts = df["material"].value_counts()
    ax_c.barh(mat_counts.index, mat_counts.values,
              color=PALETTE["primary"], alpha=0.85)
    ax_c.set_title("C  Material Type Frequency", fontweight="bold")
    ax_c.set_xlabel("Count")
    ax_c.invert_yaxis()

    # ── Panel D: Age vs condition scatter ────────────────────────────────────
    ax_d = fig.add_subplot(gs[1, :2])
    scatter_colors = df["is_high_risk"].map(
        {0: PALETTE["safe"], 1: PALETTE["danger"]}
    )
    ax_d.scatter(df["age_years"], df["condition_rating"],
                 c=scatter_colors, alpha=0.35, s=12, linewidths=0)
    ax_d.axhline(5.5, color=PALETTE["accent"], linestyle="--",
                 linewidth=1.5, label="Risk boundary")
    ax_d.set_title("D  Age vs Condition Rating  (green = Normal, red = At Risk)",
                   fontweight="bold")
    ax_d.set_xlabel("Bridge Age (years)")
    ax_d.set_ylabel("Condition Rating")
    ax_d.legend(fontsize=8)

    # ── Panel E: Corrosion rate by environment ───────────────────────────────
    ax_e = fig.add_subplot(gs[1, 2])
    env_order = ["Mild", "Moderate", "Severe", "Extreme"]
    env_present = [e for e in env_order if e in df["corrosion_environment"].unique()]
    sns.boxplot(
        data=df, y="corrosion_environment", x="corrosion_rate_mm_yr",
        order=env_present, ax=ax_e,
        palette=[PALETTE["safe"], PALETTE["neutral"],
                 PALETTE["accent"], PALETTE["danger"]][:len(env_present)],
        linewidth=1.2, fliersize=3,
    )
    ax_e.set_title("E  Corrosion Rate by Environment", fontweight="bold")
    ax_e.set_xlabel("Corrosion Rate (mm/yr)")
    ax_e.set_ylabel("")

    # ── Panel F: Condition rating by material (violin) ───────────────────────
    ax_f = fig.add_subplot(gs[2, :])
    top_mats = df["material"].value_counts().head(6).index
    df_top = df[df["material"].isin(top_mats)]
    sns.violinplot(
        data=df_top, x="material", y="condition_rating",
        ax=ax_f, palette="muted", inner="box", linewidth=1.2,
    )
    ax_f.axhline(5.5, color=PALETTE["danger"], linestyle="--",
                 linewidth=1.5, label="Risk threshold")
    ax_f.set_title("F  Condition Rating by Material Type", fontweight="bold")
    ax_f.set_xlabel("")
    ax_f.set_ylabel("Condition Rating")
    ax_f.tick_params(axis="x", rotation=25)
    ax_f.legend(fontsize=8)

    path = PLOTS_DIR / "eda_01_bridge_overview.png"
    plt.savefig(path)
    plt.close(fig)
    print(f"  [Saved] {path}")


def eda_section2_bridge_correlation(df: pd.DataFrame) -> None:
    """EDA Figure 2 — Correlation heatmap + engineered feature distributions."""
    num_cols = [
        "age_years", "corrosion_rate_mm_yr", "adt",
        "tensile_strength_MPa", "yield_strength_MPa",
        "original_thickness_mm", "remaining_thickness_mm",
        "fatigue_cycles_millions", "loan_outstanding_M",
        "insurance_premium_K_yr", "thickness_loss_pct",
        "life_consumed_pct", "years_since_inspection",
        "condition_rating",
    ]
    corr = df[num_cols].corr()

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    fig.suptitle(
        "MatRisk AI │ EDA Section 2 — Feature Correlations & Engineered Variables",
        fontsize=13, fontweight="bold",
    )

    # ── Correlation heatmap ──────────────────────────────────────────────────
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr, mask=mask, ax=axes[0], cmap="RdYlBu_r",
        vmin=-1, vmax=1, center=0, square=True, linewidths=0.5,
        cbar_kws={"shrink": 0.7},
        annot=True, fmt=".2f", annot_kws={"size": 7},
    )
    axes[0].set_title("Pearson Correlation Matrix (DS3 Numeric Features)",
                      fontweight="bold")
    axes[0].tick_params(axis="x", rotation=45)
    axes[0].tick_params(axis="y", rotation=0)

    # ── Engineered features: thickness_loss_pct & life_consumed_pct ─────────
    ax2 = axes[1]
    ax2_twin = ax2.twinx()
    ax2.hist(df["thickness_loss_pct"], bins=40, color=PALETTE["primary"],
             alpha=0.65, label="Thickness Loss %")
    ax2_twin.hist(df["life_consumed_pct"], bins=40, color=PALETTE["secondary"],
                  alpha=0.55, label="Life Consumed %")
    ax2.set_xlabel("Value (%)")
    ax2.set_ylabel("Count  (Thickness Loss)", color=PALETTE["primary"])
    ax2_twin.set_ylabel("Count  (Life Consumed)", color=PALETTE["secondary"])
    ax2.set_title("Engineered Feature Distributions\n"
                  "(Thickness Loss % & Life Consumed %)", fontweight="bold")
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, fontsize=9)

    path = PLOTS_DIR / "eda_02_bridge_correlations.png"
    plt.savefig(path)
    plt.close(fig)
    print(f"  [Saved] {path}")


def eda_section3_material_overview(df: pd.DataFrame) -> None:
    """EDA Figure 3 — Material dataset: distributions and physics validation."""
    fig = plt.figure(figsize=(18, 12))
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.5, wspace=0.4)
    fig.suptitle(
        "MatRisk AI │ EDA Section 3 — Material Properties Dataset (DS1)",
        fontsize=13, fontweight="bold", y=0.99,
    )

    # ── Panel A: Crystal system distribution ─────────────────────────────────
    ax_a = fig.add_subplot(gs[0, 0])
    cs_counts = df["crystal_system"].value_counts()
    ax_a.barh(cs_counts.index, cs_counts.values, color=PALETTE["primary"], alpha=0.85)
    ax_a.set_title("A  Crystal System Distribution", fontweight="bold")
    ax_a.set_xlabel("Count")
    ax_a.invert_yaxis()

    # ── Panel B: is_stable balance ───────────────────────────────────────────
    ax_b = fig.add_subplot(gs[0, 1])
    stab = df["is_stable"].value_counts().sort_index()
    ax_b.bar(["Unstable (0)", "Stable (1)"], stab.values,
             color=[PALETTE["accent"], PALETTE["safe"]],
             edgecolor="white", linewidth=1.5, width=0.5)
    for i, v in enumerate(stab.values):
        ax_b.text(i, v + 30, f"{v:,}\n({v/len(df)*100:.0f}%)",
                  ha="center", fontsize=10, fontweight="bold")
    ax_b.set_title("B  Stability Target Balance", fontweight="bold")
    ax_b.set_ylabel("Count")

    # ── Panel C: Formation energy split by stability ──────────────────────────
    ax_c = fig.add_subplot(gs[0, 2])
    for label, color, name in [
        (0, PALETTE["accent"], "Unstable"),
        (1, PALETTE["safe"], "Stable"),
    ]:
        subset = df[df["is_stable"] == label]["formation_energy_per_atom_eV"]
        ax_c.hist(subset, bins=50, color=color, alpha=0.65, label=name, density=True)
    ax_c.axvline(0, color="black", linestyle="--", linewidth=1.5,
                 label="E_f = 0")
    ax_c.set_title("C  Formation Energy by Stability\n(E_f < 0 = thermodynamically stable)",
                   fontweight="bold")
    ax_c.set_xlabel("Formation Energy (eV/atom)")
    ax_c.set_ylabel("Density")
    ax_c.legend(fontsize=8)

    # ── Panel D: Bulk vs Shear modulus scatter ───────────────────────────────
    ax_d = fig.add_subplot(gs[1, 0])
    cs_unique = df["crystal_system"].unique()
    cs_palette = sns.color_palette("tab10", len(cs_unique))
    cs_cmap = dict(zip(cs_unique, cs_palette))
    for cs, grp in df.groupby("crystal_system"):
        ax_d.scatter(grp["bulk_modulus_GPa"], grp["shear_modulus_GPa"],
                     s=8, alpha=0.45, label=cs, color=cs_cmap[cs])
    ax_d.set_title("D  Bulk vs Shear Modulus by Crystal System",
                   fontweight="bold")
    ax_d.set_xlabel("Bulk Modulus K (GPa)")
    ax_d.set_ylabel("Shear Modulus G (GPa)")
    ax_d.legend(fontsize=6, ncol=2, markerscale=2)

    # ── Panel E: Physics constraint — Poisson ratio bounds ───────────────────
    ax_e = fig.add_subplot(gs[1, 1])
    ax_e.hist(df["poisson_ratio"], bins=60,
              color=PALETTE["primary"], alpha=0.80, edgecolor="white")
    ax_e.axvline(-1.0, color=PALETTE["danger"], linestyle="--",
                 linewidth=2, label="Lower bound (−1)")
    ax_e.axvline(0.5, color=PALETTE["danger"], linestyle="--",
                 linewidth=2, label="Upper bound (+0.5)")
    violations = (~df["poisson_ratio"].between(-1.0, 0.5)).sum()
    ax_e.set_title(
        f"E  Poisson Ratio — Physics Bounds Check\n"
        f"Violations: {violations} / {len(df):,}  "
        f"({'✓ PASS' if violations == 0 else '✗ FAIL'})",
        fontweight="bold",
    )
    ax_e.set_xlabel("Poisson Ratio ν")
    ax_e.set_ylabel("Count")
    ax_e.legend(fontsize=8)

    # ── Panel F: Elastic consistency — E_K vs E_G ────────────────────────────
    ax_f = fig.add_subplot(gs[1, 2])
    # Scatter of E_from_K vs E_from_G — points on the diagonal = consistent
    sample = df.sample(min(1000, len(df)), random_state=SEED)
    ax_f.scatter(sample["E_from_K"], sample["E_from_G"],
                 s=10, alpha=0.4, color=PALETTE["primary"])
    lims = [
        min(sample["E_from_K"].min(), sample["E_from_G"].min()),
        max(sample["E_from_K"].max(), sample["E_from_G"].max()),
    ]
    ax_f.plot(lims, lims, color=PALETTE["danger"], linewidth=2,
              linestyle="--", label="Perfect consistency (y = x)")
    mean_res = df["elastic_residual_pct"].mean()
    ax_f.set_title(
        f"F  Elastic Moduli Consistency Check\n"
        f"E = 2G(1+ν) = 3K(1−2ν) │ Mean residual: {mean_res:.1f}%",
        fontweight="bold",
    )
    ax_f.set_xlabel("$E_{from\\ K}$ = 3K(1−2ν)  (GPa)")
    ax_f.set_ylabel("$E_{from\\ G}$ = 2G(1+ν)  (GPa)")
    ax_f.legend(fontsize=8)

    path = PLOTS_DIR / "eda_03_material_overview.png"
    plt.savefig(path)
    plt.close(fig)
    print(f"  [Saved] {path}")


def run_eda(df_bridges: pd.DataFrame, df_materials: pd.DataFrame) -> None:
    print("\n" + "="*70)
    print("  SECTION 1 — EXPLORATORY DATA ANALYSIS")
    print("="*70)

    # Audit report
    print("\n[DS3] Bridge Dataset Audit:")
    print(f"  Shape       : {df_bridges.shape}")
    print(f"  Missing vals: {df_bridges.isnull().sum().sum()}")
    print(f"  Dtypes      : {df_bridges.dtypes.value_counts().to_dict()}")
    print(f"  is_high_risk: {df_bridges['is_high_risk'].value_counts().to_dict()}")

    print("\n[DS1] Material Dataset Audit:")
    print(f"  Shape       : {df_materials.shape}")
    print(f"  Missing vals: {df_materials.isnull().sum().sum()}")
    print(f"  Dtypes      : {df_materials.dtypes.value_counts().to_dict()}")
    print(f"  is_stable   : {df_materials['is_stable'].value_counts().to_dict()}")

    print("\nGenerating EDA plots...")
    eda_section1_bridge_overview(df_bridges)
    eda_section2_bridge_correlation(df_bridges)
    eda_section3_material_overview(df_materials)
    print("EDA complete.\n")


# ══════════════════════════════════════════════════════════════════════════════
#  ███████╗███████╗ ██████╗████████╗██╗ ██████╗ ███╗   ██╗    ██████╗
#  ██╔════╝██╔════╝██╔════╝╚══██╔══╝██║██╔═══██╗████╗  ██║    ╚════██╗
#  ███████╗█████╗  ██║        ██║   ██║██║   ██║██╔██╗ ██║     █████╔╝
#  ╚════██║██╔══╝  ██║        ██║   ██║██║   ██║██║╚██╗██║    ██╔═══╝
#  ███████║███████╗╚██████╗   ██║   ██║╚██████╔╝██║ ╚████║    ███████╗
#  ╚══════╝╚══════╝ ╚═════╝   ╚═╝   ╚═╝ ╚═════╝ ╚═╝  ╚═══╝   ╚══════╝
#  DATA PREPROCESSING PIPELINE
# ══════════════════════════════════════════════════════════════════════════════
# DESIGN RATIONALE
# ───────────────────────────────────────────────────────────────────────────
#  All preprocessing steps are wrapped inside sklearn Pipeline objects.
#  This is NON-NEGOTIABLE for preventing data leakage:
#    • SimpleImputer statistics (mean/median) are computed on training folds only.
#    • StandardScaler μ and σ are fitted on training data then applied to test.
#    • OneHotEncoder vocabulary is frozen after training fit.
#  Without Pipeline, fitting imputers/scalers on the full dataset before
#  train/test split lets test-set information contaminate training — this
#  inflates validation scores and produces over-optimistic production metrics.
# ─────────────────────────────────────────────────────────────────────────────

# ── Bridge feature lists ─────────────────────────────────────────────────────
BRIDGE_NUMERIC = [
    "age_years",               # Primary age driver of corrosion and fatigue
    "design_life_years",       # Structural design horizon
    "corrosion_rate_mm_yr",    # Material-specific degradation speed (Paris' Law input)
    "adt",                     # Average Daily Traffic — cumulative fatigue loading
    "deck_area_sqft",          # Structural scale proxy
    "tensile_strength_MPa",    # Material load capacity
    "yield_strength_MPa",      # Onset of plastic deformation (safety margin)
    "paris_C",                 # Paris' Law crack growth coefficient (material constant)
    "paris_m",                 # Paris' Law crack growth exponent
    "original_thickness_mm",   # Baseline structural thickness
    "remaining_thickness_mm",  # Current thickness after corrosion loss
    "fatigue_cycles_millions", # Accumulated service cycles
    "replacement_cost_M",      # Financial exposure (correlated with structural scale)
    "loan_outstanding_M",      # EAD proxy
    "insurance_premium_K_yr",  # Risk price signal (may reflect prior inspections)
    "thickness_loss_pct",      # Engineered: (original − remaining) / original × 100
    "life_consumed_pct",       # Engineered: age / design_life × 100
    "years_since_inspection",  # Engineered: data staleness proxy
]

BRIDGE_CATEGORICAL = [
    "bridge_type",             # Pedestrian / Highway / Rail — different loading profiles
    "material",                # Steel / Concrete / Composite — governs failure mode
    "location",                # Geographic + environmental context
    "corrosion_environment",   # Mild / Moderate / Severe / Extreme
]

# Columns to explicitly drop (leakage or identifiers)
BRIDGE_DROP = [
    "bridge_id",               # Identifier — no predictive value
    "year_built",              # Redundant with age_years
    "condition_rating",        # Source of the target — MUST drop to prevent leakage
    "structurally_deficient",  # Derived from condition_rating — LEAKAGE if kept
    "last_inspection_date",    # Raw date — replaced by years_since_inspection
]

# ── Material feature lists ───────────────────────────────────────────────────
MATERIAL_NUMERIC = [
    "n_elements",                    # Compositional complexity
    "spacegroup_number",             # Crystal symmetry (1–230)
    "formation_energy_per_atom_eV",  # Thermodynamic stability driver
    "energy_above_hull_eV",          # Stability margin (≈0 = convex hull)
    "band_gap_eV",                   # Electronic structure (0 = metal)
    "is_metal",                      # Binary indicator
    "bulk_modulus_GPa",              # Resistance to compression
    "shear_modulus_GPa",             # Resistance to shear deformation
    "poisson_ratio",                 # Lateral-to-axial strain ratio
    "density_g_cm3",                 # Mass per unit volume
    "nsites",                        # Atoms per unit cell
    "volume_A3",                     # Unit cell volume (Å³)
    "melting_point_K",               # Thermal stability indicator
]

MATERIAL_CATEGORICAL = [
    "crystal_system",  # Cubic / hexagonal / tetragonal / orthorhombic / etc.
    "category",        # Metal / Alloy / Oxide / Nitride / Chalcogenide / etc.
]

MATERIAL_DROP = [
    "material_id", "formula",           # Identifiers
    "poisson_valid", "moduli_positive",  # EDA-only derived flags
    "E_from_K", "E_from_G",             # EDA-only physics checks
    "elastic_residual_pct",              # EDA-only
]


def build_preprocessor(
    numeric_features: List[str],
    categorical_features: List[str],
) -> ColumnTransformer:
    """
    Build a ColumnTransformer that preprocesses numeric and categorical
    features in parallel, with all transformers fitted only on training data.

    Numeric pipeline:
      1. SimpleImputer(median)  → robust to outliers in material/bridge data
      2. StandardScaler         → zero mean / unit variance (required by distance-based
                                  downstream comparisons; harmless for trees but enables
                                  fair comparison if LogisticRegression is added later)

    Categorical pipeline:
      1. SimpleImputer(constant='Unknown')  → preserves category structure
      2. OneHotEncoder(handle_unknown='ignore', sparse_output=False)
         handle_unknown='ignore' → silently zeros unknown categories at inference time
         sparse_output=False     → dense array for XGBoost / feature importance access
    """
    numeric_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])

    categorical_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe,      numeric_features),
            ("cat", categorical_pipe,  categorical_features),
        ],
        remainder="drop",          # Drop any unlisted columns (identifiers, target)
        verbose_feature_names_out=True,   # Prefix col names: num__age_years, cat__material_Steel
    )
    return preprocessor


def prepare_datasets(
    df: pd.DataFrame,
    target_col: str,
    drop_cols: List[str],
    test_size: float = 0.20,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Drop leakage columns, split features/target, stratified train/test split.
    Stratification preserves the minority-class ratio in both splits.
    """
    # Drop explicitly flagged leakage / identifier columns that exist
    cols_to_drop = [c for c in drop_cols if c in df.columns]
    X = df.drop(columns=cols_to_drop + [target_col], errors="ignore")
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=SEED,
        stratify=y,     # Maintain minority-class proportion in both splits
    )
    print(f"  Train size : {len(X_train):,} | "
          f"Test size : {len(X_test):,} | "
          f"Positive rate (train): {y_train.mean()*100:.1f}%")
    return X_train, X_test, y_train, y_test


# ══════════════════════════════════════════════════════════════════════════════
#  ███████╗███████╗ ██████╗████████╗██╗ ██████╗ ███╗   ██╗    ██████╗
#  ██╔════╝██╔════╝██╔════╝╚══██╔══╝██║██╔═══██╗████╗  ██║    ╚════██╗
#  ███████╗█████╗  ██║        ██║   ██║██║   ██║██╔██╗ ██║     █████╔╝
#  ╚════██║██╔══╝  ██║        ██║   ██║██║   ██║██║╚██╗██║         ╚██╗
#  ███████║███████╗╚██████╗   ██║   ██║╚██████╔╝██║ ╚████║    ██████╔╝
#  ╚══════╝╚══════╝ ╚═════╝   ╚═╝   ╚═╝ ╚═════╝ ╚═╝  ╚═══╝   ╚═════╝
#  MODEL TRAINING & BASELINE SELECTION
# ══════════════════════════════════════════════════════════════════════════════

def build_xgboost_pipeline(
    preprocessor: ColumnTransformer,
    scale_pos_weight: float = 1.0,
) -> Pipeline:
    """
    Full XGBoost pipeline: preprocessor → XGBClassifier.

    Hyperparameter rationale (every parameter commented):
    ─────────────────────────────────────────────────────
    n_estimators=500
        More trees = lower variance; combined with low learning_rate (0.05)
        this is the standard 'slow-learn, many-trees' strategy.
        At 0.05 LR, ~500 trees typically converges before overfitting on
        tabular datasets of this size (~4k training rows).

    max_depth=6
        Depth 6 captures nonlinear interactions (e.g., corrosion_rate × age)
        without overfitting. Depths 3–4 underfit structural failure patterns;
        depths 8+ memorise training samples given limited data.

    learning_rate=0.05
        Low LR + high n_estimators = better generalisation than high LR + few trees.
        0.05 is the empirical sweet spot for structural/tabular problems.

    subsample=0.80
        80% row sampling per tree (stochastic gradient boosting).
        Introduces randomness → reduces overfitting and prevents any single
        training sample from dominating (important with 7.8% minority class).

    colsample_bytree=0.80
        80% feature sampling per tree. Reduces co-adaptation between
        correlated features (e.g., original_thickness & remaining_thickness).

    min_child_weight=5
        Minimum hessian sum in a leaf node (~5 samples).
        Prevents hyperspecific splits on rare bridge material-type combinations.

    reg_alpha=0.10  (L1)
        Lasso-like penalty: drives weak feature coefficients toward zero.
        Useful after OneHotEncoding (sparse, many near-zero material dummies).

    reg_lambda=1.0  (L2)
        Ridge-like penalty: smooth shrinkage across all features.
        Default=1.0 is a safe conservative starting point.

    scale_pos_weight = (neg_count / pos_count)
        Critical for imbalanced data (7.8% positive bridges).
        XGBoost internally weights the positive class to compensate:
        effectively treats each positive sample as if it appeared ~12× more.
        Without this, the model defaults to predicting majority class.

    eval_metric='logloss'
        Cross-entropy loss; measures probability calibration, not just
        rank order. Preferable to 'error' (accuracy) for imbalanced classes.
    """
    xgb = XGBClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.80,
        colsample_bytree=0.80,
        min_child_weight=5,
        reg_alpha=0.10,
        reg_lambda=1.0,
        scale_pos_weight=scale_pos_weight,
        random_state=SEED,
        eval_metric="logloss",
        verbosity=0,
    )
    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier",   xgb),
    ])


def build_random_forest_pipeline(
    preprocessor: ColumnTransformer,
) -> Pipeline:
    """
    Full Random Forest pipeline: preprocessor → RandomForestClassifier.

    Hyperparameter rationale:
    ─────────────────────────────────────────────────────
    n_estimators=300
        300 trees provides stable OOB error estimate and stabilised
        feature importance. Beyond ~300, marginal improvement plateaus.

    max_depth=None
        Fully-grown trees: RF relies on averaging to reduce variance,
        not early stopping (unlike GBTs). Shallow RF trees underfit
        the corrosion/fatigue/material interaction space.

    min_samples_split=10
        Minimum 10 samples required to split any node.
        Prevents overfitting to rare bridge-material-location combinations.

    min_samples_leaf=5
        Minimum 5 samples per leaf: smoothes probability estimates.
        Particularly important for calibrated probability outputs (ROC-AUC).

    max_features='sqrt'
        √p features per split (standard classification setting).
        Decorrelates individual trees → maximises ensemble diversity.
        With 20+ features, this means ~4–5 features considered per split.

    class_weight='balanced'
        Automatically sets weights inversely proportional to class frequency:
        weight_class_i = n_samples / (n_classes × count_class_i)
        This is the RF equivalent of XGBoost's scale_pos_weight —
        essential for the 12:1 imbalance in bridge risk labels.

    oob_score=True
        Free internal cross-validation using out-of-bag samples.
        Each tree's OOB score approximates the leave-one-out error
        without requiring a separate validation set.
    """
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=10,
        min_samples_leaf=5,
        max_features="sqrt",
        class_weight="balanced",
        oob_score=True,
        n_jobs=-1,
        random_state=SEED,
    )
    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier",   rf),
    ])


def cross_validate_models(
    pipelines: Dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = 5,
) -> Dict[str, Dict[str, Any]]:
    """
    Stratified K-fold CV comparison.

    StratifiedKFold(n_splits=5, shuffle=True) ensures each fold has the
    same minority-class proportion as the full training set — critical
    when positive rate is only ~7.8%.

    Scoring metrics:
      roc_auc      — primary metric; handles imbalance without thresholding
      f1           — harmonic mean of precision/recall; threshold-dependent
      average_precision — area under Precision-Recall curve; best for severe imbalance
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    results = {}
    scoring = ["roc_auc", "f1", "average_precision"]

    for name, pipe in pipelines.items():
        print(f"  Cross-validating [{name}] with {n_splits}-fold StratifiedKFold...")
        cv_res = cross_validate(
            pipe, X_train, y_train,
            cv=cv, scoring=scoring,
            return_train_score=True, n_jobs=-1,
        )
        results[name] = {
            metric: cv_res[f"test_{metric}"]
            for metric in scoring
        }
        for metric in scoring:
            scores = cv_res[f"test_{metric}"]
            print(f"    {metric:20s}: {scores.mean():.4f} ± {scores.std():.4f}")
    return results


def plot_cv_comparison(cv_results: Dict[str, Dict[str, Any]]) -> None:
    """Figure 4 — Cross-validation metric comparison."""
    metrics    = ["roc_auc", "f1", "average_precision"]
    label_map  = {
        "roc_auc":           "ROC-AUC",
        "f1":                "F1-Score",
        "average_precision": "Avg Precision (PR-AUC)",
    }
    model_names = list(cv_results.keys())
    colors = [PALETTE["primary"], PALETTE["secondary"]]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(
        "MatRisk AI │ Section 3 — Cross-Validation Metric Comparison\n"
        "(5-fold Stratified, Bridge Risk Classification)",
        fontsize=12, fontweight="bold",
    )

    for ax, metric in zip(axes, metrics):
        data_list  = [cv_results[m][metric] for m in model_names]
        bp = ax.boxplot(
            data_list,
            patch_artist=True,
            medianprops=dict(color="white", linewidth=2),
            whiskerprops=dict(linewidth=1.5),
            capprops=dict(linewidth=1.5),
            boxprops=dict(linewidth=1.5),
        )
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)

        # Overlay individual fold scores
        for i, (data, color) in enumerate(zip(data_list, colors), start=1):
            ax.scatter([i] * len(data), data, color=color, zorder=5, s=40, alpha=0.9)
            ax.text(i, data.mean() - 0.025,
                    f"μ={data.mean():.3f}\nσ={data.std():.3f}",
                    ha="center", fontsize=7.5, color="black")

        ax.set_xticks([1, 2])
        ax.set_xticklabels(model_names, fontsize=10)
        ax.set_title(label_map[metric], fontweight="bold")
        ax.set_ylabel("Score")
        ax.set_ylim(0, 1.05)

    path = PLOTS_DIR / "model_01_cv_comparison.png"
    plt.savefig(path)
    plt.close(fig)
    print(f"  [Saved] {path}")


def train_final_models(
    pipelines: Dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> Dict[str, Pipeline]:
    """Fit final pipelines on full training data."""
    fitted = {}
    for name, pipe in pipelines.items():
        print(f"  Training final [{name}]...")
        pipe.fit(X_train, y_train)
        fitted[name] = pipe

        # OOB score for RandomForest (free validation estimate)
        if hasattr(pipe.named_steps["classifier"], "oob_score_"):
            print(f"    RF OOB Score: {pipe.named_steps['classifier'].oob_score_:.4f}")
    return fitted


# ══════════════════════════════════════════════════════════════════════════════
#  ███████╗███████╗ ██████╗████████╗██╗ ██████╗ ███╗   ██╗    ██╗  ██╗
#  ██╔════╝██╔════╝██╔════╝╚══██╔══╝██║██╔═══██╗████╗  ██║    ██║  ██║
#  ███████╗█████╗  ██║        ██║   ██║██║   ██║██╔██╗ ██║    ███████║
#  ╚════██║██╔══╝  ██║        ██║   ██║██║   ██║██║╚██╗██║    ╚════██║
#  ███████║███████╗╚██████╗   ██║   ██║╚██████╔╝██║ ╚████║         ██║
#  ╚══════╝╚══════╝ ╚═════╝   ╚═╝   ╚═╝ ╚═════╝ ╚═╝  ╚═══╝         ╚═╝
#  EVALUATION METRICS
# ══════════════════════════════════════════════════════════════════════════════

def plot_confusion_matrices(
    fitted_models: Dict[str, Pipeline],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> None:
    """Figure 5 — Side-by-side confusion matrices (absolute counts + normalised)."""
    n_models = len(fitted_models)
    fig, axes = plt.subplots(2, n_models, figsize=(6 * n_models, 10))
    fig.suptitle(
        "MatRisk AI │ Section 4 — Confusion Matrices\n"
        "(Top: Raw Counts │ Bottom: Row-Normalised Rates)",
        fontsize=12, fontweight="bold",
    )

    class_names = ["Normal (0)", "High Risk (1)"]

    for col_idx, (name, pipe) in enumerate(fitted_models.items()):
        y_pred = pipe.predict(X_test)
        cm_raw  = confusion_matrix(y_test, y_pred)
        cm_norm = confusion_matrix(y_test, y_pred, normalize="true")

        # Raw counts
        ax_top = axes[0, col_idx] if n_models > 1 else axes[0]
        disp_raw = ConfusionMatrixDisplay(
            confusion_matrix=cm_raw,
            display_labels=class_names,
        )
        disp_raw.plot(ax=ax_top, colorbar=False, cmap="Blues")
        ax_top.set_title(f"{name} — Counts", fontweight="bold")
        ax_top.set_xlabel("Predicted Label")
        ax_top.set_ylabel("True Label")

        # Normalised (recall per class)
        ax_bot = axes[1, col_idx] if n_models > 1 else axes[1]
        disp_norm = ConfusionMatrixDisplay(
            confusion_matrix=cm_norm,
            display_labels=class_names,
        )
        disp_norm.plot(ax=ax_bot, colorbar=False, cmap="RdYlGn",
                       values_format=".2%")
        ax_bot.set_title(f"{name} — Normalised", fontweight="bold")
        ax_bot.set_xlabel("Predicted Label")
        ax_bot.set_ylabel("True Label")

        # Print classification report
        print(f"\n  [{name}] Classification Report:")
        print(classification_report(y_test, y_pred, target_names=class_names))

    plt.tight_layout()
    path = PLOTS_DIR / "eval_01_confusion_matrices.png"
    plt.savefig(path)
    plt.close(fig)
    print(f"  [Saved] {path}")


def plot_roc_curves(
    fitted_models: Dict[str, Pipeline],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> None:
    """Figure 6 — ROC curves for all models on the same axes (with AUC annotated)."""
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Random Classifier (AUC=0.50)")

    model_colors = [PALETTE["primary"], PALETTE["secondary"],
                    PALETTE["accent"], PALETTE["neutral"]]

    for (name, pipe), color in zip(fitted_models.items(), model_colors):
        y_prob = pipe.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc     = auc(fpr, tpr)
        ax.plot(fpr, tpr, linewidth=2.5, color=color,
                label=f"{name}  (AUC = {roc_auc:.4f})")

    ax.fill_between([0, 1], [0, 1], alpha=0.05, color="grey")
    ax.set_xlabel("False Positive Rate (1 − Specificity)", fontsize=11)
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=11)
    ax.set_title(
        "ROC Curves — Bridge Risk Classification\n"
        "(Higher AUC = better discrimination of at-risk vs. safe bridges)",
        fontweight="bold",
    )
    ax.legend(fontsize=10, loc="lower right")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.05)

    path = PLOTS_DIR / "eval_02_roc_curves.png"
    plt.savefig(path)
    plt.close(fig)
    print(f"  [Saved] {path}")


def plot_precision_recall_curves(
    fitted_models: Dict[str, Pipeline],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> None:
    """
    Figure 7 — Precision-Recall curves.

    PR curves are MORE informative than ROC for severely imbalanced classes.
    The no-skill baseline equals the positive class prevalence (≈7.8%).
    Average Precision (AP) = area under the PR curve.
    """
    positive_rate = y_test.mean()
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.axhline(positive_rate, color="grey", linestyle="--", linewidth=1.2,
               label=f"No-Skill Baseline (AP={positive_rate:.2f})")

    model_colors = [PALETTE["primary"], PALETTE["secondary"],
                    PALETTE["accent"], PALETTE["neutral"]]

    for (name, pipe), color in zip(fitted_models.items(), model_colors):
        y_prob = pipe.predict_proba(X_test)[:, 1]
        precision, recall, _ = precision_recall_curve(y_test, y_prob)
        ap = average_precision_score(y_test, y_prob)
        ax.plot(recall, precision, linewidth=2.5, color=color,
                label=f"{name}  (AP = {ap:.4f})")
        ax.fill_between(recall, precision, alpha=0.07, color=color)

    ax.set_xlabel("Recall  (True Positive Rate among Actual At-Risk Bridges)", fontsize=11)
    ax.set_ylabel("Precision  (Fraction of Flagged Bridges Truly At-Risk)", fontsize=11)
    ax.set_title(
        "Precision-Recall Curves — Bridge Risk Classification\n"
        "(Preferred metric for imbalanced classes; AP summarises the curve)",
        fontweight="bold",
    )
    ax.legend(fontsize=10, loc="upper right")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.05)

    path = PLOTS_DIR / "eval_03_pr_curves.png"
    plt.savefig(path)
    plt.close(fig)
    print(f"  [Saved] {path}")


def plot_feature_importance(
    fitted_models: Dict[str, Pipeline],
    top_n: int = 20,
) -> None:
    """Figure 8 — XGBoost feature importances (gain-based) — top N features."""
    xgb_key = next((k for k in fitted_models if "XGBoost" in k), None)
    rf_key  = next((k for k in fitted_models if "RandomForest" in k), None)

    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    fig.suptitle(
        "MatRisk AI │ Section 4 — Feature Importances\n"
        "(Left: XGBoost Gain │ Right: Random Forest Mean Impurity Decrease)",
        fontsize=12, fontweight="bold",
    )

    for ax, key, imp_type in zip(axes,
                                  [xgb_key, rf_key],
                                  ["gain", "impurity"]):
        if key is None:
            ax.set_visible(False)
            continue
        pipe  = fitted_models[key]
        model = pipe.named_steps["classifier"]
        feat_names = pipe.named_steps["preprocessor"].get_feature_names_out()
        importances = model.feature_importances_

        feat_df = (
            pd.DataFrame({"feature": feat_names, "importance": importances})
            .sort_values("importance", ascending=False)
            .head(top_n)
        )

        # Clean feature names: remove transformer prefix
        feat_df["feature"] = (
            feat_df["feature"]
            .str.replace(r"^num__|^cat__", "", regex=True)
            .str.replace("encoder__", "")
            .str[:45]
        )

        color = PALETTE["primary"] if imp_type == "gain" else PALETTE["secondary"]
        ax.barh(feat_df["feature"][::-1],
                feat_df["importance"][::-1],
                color=color, alpha=0.85)
        ax.set_title(f"{key} — Top {top_n} Features", fontweight="bold")
        ax.set_xlabel(
            "Feature Importance (Gain)"
            if imp_type == "gain"
            else "Feature Importance (Mean Decrease in Impurity)"
        )
        ax.set_ylabel("")

    plt.tight_layout()
    path = PLOTS_DIR / "eval_04_feature_importance.png"
    plt.savefig(path)
    plt.close(fig)
    print(f"  [Saved] {path}")


def print_evaluation_summary(
    fitted_models: Dict[str, Pipeline],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> None:
    """Print a consolidated evaluation summary table."""
    print("\n" + "─" * 70)
    print(f"  {'Model':<25} {'Accuracy':>9} {'ROC-AUC':>9} "
          f"{'F1':>8} {'Avg Precision':>14}")
    print("─" * 70)
    for name, pipe in fitted_models.items():
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        print(f"  {name:<25} "
              f"{accuracy_score(y_test, y_pred):>9.4f} "
              f"{roc_auc_score(y_test, y_prob):>9.4f} "
              f"{f1_score(y_test, y_pred):>8.4f} "
              f"{average_precision_score(y_test, y_prob):>14.4f}")
    print("─" * 70)


# ══════════════════════════════════════════════════════════════════════════════
#  ███████╗███████╗ ██████╗████████╗██╗ ██████╗ ███╗   ██╗    ███████╗
#  ██╔════╝██╔════╝██╔════╝╚══██╔══╝██║██╔═══██╗████╗  ██║    ██╔════╝
#  ███████╗█████╗  ██║        ██║   ██║██║   ██║██╔██╗ ██║    ███████╗
#  ╚════██║██╔══╝  ██║        ██║   ██║██║   ██║██║╚██╗██║    ╚════██║
#  ███████║███████╗╚██████╗   ██║   ██║╚██████╔╝██║ ╚████║    ███████║
#  ╚══════╝╚══════╝ ╚═════╝   ╚═╝   ╚═╝ ╚═════╝ ╚═╝  ╚═══╝   ╚══════╝
#  MODEL EXPORT — JOBLIB + INFERENCE SCRIPT
# ══════════════════════════════════════════════════════════════════════════════

def export_models(
    fitted_models: Dict[str, Pipeline],
    model_metadata: Dict[str, Any],
) -> Dict[str, Path]:
    """
    Serialise complete Pipeline objects (preprocessor + model) with joblib.

    Why joblib over pickle?
      • joblib uses memory-mapped numpy arrays → faster I/O for tree ensembles
        (XGBoost/RF store decision tree weights as large float arrays)
      • joblib compresses by default (compress=3) → 50–80% smaller file than pickle
      • Both are byte-compatible: joblib.load() returns the same Pipeline object

    The saved artifact IS the entire Pipeline (preprocessor + classifier).
    At inference time, pipeline.predict(raw_df) applies the SAME
    imputation / scaling / encoding that was fitted during training.
    There is NO separate preprocessing step at inference — leakage-proof by design.
    """
    saved_paths = {}
    for name, pipe in fitted_models.items():
        safe_name = name.replace(" ", "_").lower()
        path = MODELS_DIR / f"matrisk_{safe_name}.joblib"
        payload = {
            "pipeline":       pipe,
            "metadata":       model_metadata,
            "exported_at":    datetime.now().isoformat(),
            "sklearn_version": __import__("sklearn").__version__,
            "xgboost_version": __import__("xgboost").__version__,
        }
        joblib.dump(payload, path, compress=3)
        size_kb = path.stat().st_size / 1024
        print(f"  [Saved] {path}  ({size_kb:.1f} KB)")
        saved_paths[name] = path
    return saved_paths


def write_inference_script(model_path: Path) -> Path:
    """
    Write a standalone inference script alongside the saved model.
    This script is the production entry-point — it loads the serialised
    Pipeline and scores new bridge inspection records in batch.
    """
    inference_code = textwrap.dedent(f'''
    #!/usr/bin/env python3
    # -*- coding: utf-8 -*-
    """
    MatRisk AI — Production Inference Script
    =========================================
    Loads a serialised Pipeline and scores new bridge inspection records.

    Usage
    -----
        python inference.py --input new_bridges.csv --output predictions.csv

    Input CSV schema must include the same columns used during training:
        age_years, design_life_years, corrosion_rate_mm_yr, adt, deck_area_sqft,
        tensile_strength_MPa, yield_strength_MPa, paris_C, paris_m,
        original_thickness_mm, remaining_thickness_mm, fatigue_cycles_millions,
        replacement_cost_M, loan_outstanding_M, insurance_premium_K_yr,
        bridge_type, material, location, corrosion_environment,
        last_inspection_date   (format: YYYY-MM-DD)

    Optional: year_built (dropped automatically if present)

    Output columns added:
        is_high_risk_pred     — binary prediction (1 = at risk)
        risk_probability      — calibrated probability of being at risk [0, 1]
        risk_tier             — ["CRITICAL", "ELEVATED", "NORMAL"]
    """

    import argparse
    import joblib
    import numpy as np
    import pandas as pd
    from pathlib import Path
    from datetime import datetime

    MODEL_PATH = Path("{model_path.resolve()}")

    # ── Feature engineering  (must mirror training pipeline exactly) ───────
    def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
        """Apply the same feature engineering applied during training."""
        df = df.copy()

        # Thickness loss: core material degradation signal
        df["thickness_loss_pct"] = (
            (df["original_thickness_mm"] - df["remaining_thickness_mm"])
            / df["original_thickness_mm"].clip(lower=1e-6)
        ) * 100

        # Life consumed: fraction of design life used
        df["life_consumed_pct"] = (
            df["age_years"] / df["design_life_years"].clip(lower=1)
        ) * 100

        # Inspection staleness
        df["last_inspection_date"] = pd.to_datetime(
            df["last_inspection_date"], errors="coerce"
        )
        ref_date = pd.Timestamp("2024-01-01")
        df["years_since_inspection"] = (
            (ref_date - df["last_inspection_date"]).dt.days / 365.25
        ).fillna(df["age_years"].median())

        return df

    # ── Risk tier thresholds ────────────────────────────────────────────────
    def assign_risk_tier(prob: float) -> str:
        if prob >= 0.70:
            return "CRITICAL"
        elif prob >= 0.35:
            return "ELEVATED"
        else:
            return "NORMAL"

    def run_inference(input_path: str, output_path: str) -> None:
        print(f"Loading model from: {{MODEL_PATH}}")
        payload  = joblib.load(MODEL_PATH)
        pipeline = payload["pipeline"]
        meta     = payload["metadata"]

        print(f"Model: {{meta.get('model_name', 'Unknown')}}")
        print(f"Trained on: {{meta.get('train_date', 'Unknown')}}")
        print(f"Training ROC-AUC: {{meta.get('roc_auc', 'N/A')}}")

        # Load + preprocess input
        df = pd.read_csv(input_path)
        print(f"Loaded {{len(df):,}} records from {{input_path}}")

        df_feat = engineer_features(df)

        # Predict
        predictions  = pipeline.predict(df_feat)
        probabilities = pipeline.predict_proba(df_feat)[:, 1]

        # Attach outputs to original dataframe
        df["is_high_risk_pred"] = predictions
        df["risk_probability"]  = probabilities.round(4)
        df["risk_tier"] = [assign_risk_tier(p) for p in probabilities]

        # Summary
        n_critical = (df["risk_tier"] == "CRITICAL").sum()
        n_elevated = (df["risk_tier"] == "ELEVATED").sum()
        n_normal   = (df["risk_tier"] == "NORMAL").sum()
        print(f"\\nRisk Tier Summary:")
        print(f"  CRITICAL (prob ≥ 0.70): {{n_critical:,}}")
        print(f"  ELEVATED (0.35–0.70)  : {{n_elevated:,}}")
        print(f"  NORMAL   (< 0.35)     : {{n_normal:,}}")

        df.to_csv(output_path, index=False)
        print(f"\\nPredictions saved to: {{output_path}}")

    if __name__ == "__main__":
        parser = argparse.ArgumentParser(description="MatRisk AI Bridge Risk Scoring")
        parser.add_argument("--input",  required=True, help="Input CSV path")
        parser.add_argument("--output", default="matrisk_predictions.csv")
        args = parser.parse_args()
        run_inference(args.input, args.output)
    ''').strip()

    inference_path = MODELS_DIR / "inference.py"
    inference_path.write_text(inference_code)
    print(f"  [Saved] Inference script → {inference_path}")
    return inference_path


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN ORCHESTRATOR
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    print("\n" + "█"*70)
    print("  MatRisk AI — Complete ML Pipeline")
    print("█"*70)

    # ── Load data ────────────────────────────────────────────────────────────
    df_bridges   = load_bridge_data()
    df_materials = load_material_data()

    # ─────────────────────────────────────────────────────────────────────────
    # SECTION 1: EDA
    # ─────────────────────────────────────────────────────────────────────────
    run_eda(df_bridges, df_materials)

    # ─────────────────────────────────────────────────────────────────────────
    # SECTION 2: PREPROCESSING PIPELINE
    # ─────────────────────────────────────────────────────────────────────────
    print("\n" + "="*70)
    print("  SECTION 2 — DATA PREPROCESSING PIPELINE")
    print("="*70)

    bridge_preprocessor = build_preprocessor(BRIDGE_NUMERIC, BRIDGE_CATEGORICAL)
    print("[Bridge] Preprocessor built:")
    print(f"  Numeric  features : {len(BRIDGE_NUMERIC)}")
    print(f"  Categorical feat  : {len(BRIDGE_CATEGORICAL)}")
    print(f"  Dropped  columns  : {len(BRIDGE_DROP)}")
    print("[Bridge] Note: structurally_deficient EXCLUDED — derived from target (leakage risk)")

    print("\nPreparing train/test split...")
    X_train, X_test, y_train, y_test = prepare_datasets(
        df_bridges, "is_high_risk", BRIDGE_DROP,
    )

    # Class imbalance: scale_pos_weight = count(negatives) / count(positives)
    pos  = y_train.sum()
    neg  = len(y_train) - pos
    spw  = neg / max(pos, 1)
    print(f"\n  Class imbalance: {neg:.0f} Normal : {pos:.0f} High-Risk")
    print(f"  XGBoost scale_pos_weight = {spw:.2f}")

    # ─────────────────────────────────────────────────────────────────────────
    # SECTION 3: MODEL TRAINING & BASELINE SELECTION
    # ─────────────────────────────────────────────────────────────────────────
    print("\n" + "="*70)
    print("  SECTION 3 — MODEL TRAINING & BASELINE SELECTION")
    print("="*70)

    pipelines = {
        "XGBoost":      build_xgboost_pipeline(build_preprocessor(BRIDGE_NUMERIC, BRIDGE_CATEGORICAL), scale_pos_weight=spw),
        "RandomForest": build_random_forest_pipeline(build_preprocessor(BRIDGE_NUMERIC, BRIDGE_CATEGORICAL)),
    }

    print("\nRunning 5-fold Stratified Cross-Validation...")
    cv_results = cross_validate_models(pipelines, X_train, y_train, n_splits=5)
    plot_cv_comparison(cv_results)

    print("\nFitting final models on full training set...")
    fitted_models = train_final_models(pipelines, X_train, y_train)

    # ─────────────────────────────────────────────────────────────────────────
    # SECTION 4: EVALUATION METRICS
    # ─────────────────────────────────────────────────────────────────────────
    print("\n" + "="*70)
    print("  SECTION 4 — EVALUATION METRICS")
    print("="*70)

    print("\nGenerating confusion matrices...")
    plot_confusion_matrices(fitted_models, X_test, y_test)

    print("\nGenerating ROC curves...")
    plot_roc_curves(fitted_models, X_test, y_test)

    print("\nGenerating Precision-Recall curves...")
    plot_precision_recall_curves(fitted_models, X_test, y_test)

    print("\nGenerating feature importance charts...")
    plot_feature_importance(fitted_models, top_n=20)

    print_evaluation_summary(fitted_models, X_test, y_test)

    # ─────────────────────────────────────────────────────────────────────────
    # SECTION 5: MODEL EXPORT
    # ─────────────────────────────────────────────────────────────────────────
    print("\n" + "="*70)
    print("  SECTION 5 — MODEL EXPORT")
    print("="*70)

    # Select best model by ROC-AUC for metadata logging
    best_name = max(
        cv_results,
        key=lambda k: cv_results[k]["roc_auc"].mean(),
    )
    best_pipe = fitted_models[best_name]
    best_auc  = roc_auc_score(
        y_test, best_pipe.predict_proba(X_test)[:, 1]
    )

    metadata = {
        "model_name":          best_name,
        "target":              "is_high_risk",
        "threshold":           "condition_rating ≤ 5",
        "train_date":          datetime.now().strftime("%Y-%m-%d"),
        "train_samples":       len(X_train),
        "test_samples":        len(X_test),
        "positive_rate_train": float(y_train.mean()),
        "roc_auc":             round(best_auc, 4),
        "bridge_numeric_cols": BRIDGE_NUMERIC,
        "bridge_cat_cols":     BRIDGE_CATEGORICAL,
        "note": (
            "Complete sklearn Pipeline (preprocessor + classifier). "
            "Call pipeline.predict(raw_df) or pipeline.predict_proba(raw_df) "
            "after running engineer_features(raw_df)."
        ),
    }

    print(f"\nExporting all models...")
    saved_paths = export_models(fitted_models, metadata)

    print(f"\nWriting inference script...")
    best_path = saved_paths[best_name]
    write_inference_script(best_path)

    # ── Final summary ────────────────────────────────────────────────────────
    print("\n" + "█"*70)
    print("  PIPELINE COMPLETE")
    print("█"*70)
    print(f"\n  Best model     : {best_name}")
    print(f"  Test ROC-AUC   : {best_auc:.4f}")
    print(f"  Test AP        : {average_precision_score(y_test, best_pipe.predict_proba(X_test)[:,1]):.4f}")
    print(f"  Test F1        : {f1_score(y_test, best_pipe.predict(X_test)):.4f}")
    print(f"\n  Plots saved to : {PLOTS_DIR.resolve()}")
    print(f"  Models saved to: {MODELS_DIR.resolve()}")
    print(f"\n  Inference usage:")
    print(f"    python outputs/models/inference.py \\")
    print(f"      --input  new_bridges.csv \\")
    print(f"      --output matrisk_predictions.csv\n")


if __name__ == "__main__":
    main()
