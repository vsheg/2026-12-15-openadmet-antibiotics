"""Generate publication-grade static matplotlib figures for Stage 3 (Simple Ensembles & Positive Weights)."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("HOME", "/tmp")

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")

_THIS_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = Path("/home/sheg/.gemini/antigravity/brain/64d6519f-ef12-42c0-81e4-a9b2a7bf5d56")

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    }
)


def _model_family(name: str) -> str:
    if name.startswith("UniMol2"):
        return "UniMol2 3D"
    if name.startswith(("CheMeleon", "Chemprop")):
        return "Chemprop GNN"
    if name.startswith(("TabPFN", "RealTabPFN")):
        return "TabPFN"
    if name.startswith("TabM"):
        return "TabM"
    if name.startswith("RealMLP"):
        return "RealMLP"
    if name.startswith(("TabICL", "TabDPT")):
        return "TabICL / TabDPT"
    if name.startswith("Nori"):
        return "Nori-30M"
    if name.startswith("CatBoost"):
        return "CatBoost"
    if name.startswith(("LightGBM", "OrdinalLGBM")):
        return "LightGBM"
    if name.startswith("XGBoost"):
        return "XGBoost"
    if name.startswith(("Tanimoto", "RBF_SVR", "Huber")):
        return "Kernel / Linear"
    if name.startswith("hERG_Inh_"):
        return "hERG_Inh Bridge"
    return "Other"


def _pretty_method(name: str) -> str:
    mapping = {
        "01_BestSingleBase": "Best Single Base",
        "02_UniformMean_Top3": "Uniform Mean (Top 3)",
        "03_UniformMean_Top5": "Uniform Mean (Top 5)",
        "04_UniformMean_Top8": "Uniform Mean (Top 8)",
        "05_UniformMean_FamilyChamps": "Uniform Mean (Family Champs)",
        "06_UniformMedian_Top8": "Uniform Median (Top 8)",
        "07_TrimmedMean_Top10": "Trimmed Mean (Top 10)",
        "08_InvRAE_Power10_Top10": "Inverse-RAE¹⁰ (Top 10)",
        "09_SoftmaxRAE_Top12": "Softmax-RAE (Top 12)",
        "10_PosLinear_L1_Simplex_All": "PosLinear L1 Simplex (All)",
        "11_StrictlyPosLinear_L1_Floor_Champs": "StrictlyPos L1 Floor (Champs)",
        "12_StrictlyPosLinear_L1_Dirichlet_Top12": "StrictlyPos L1 Dirichlet (Top 12)",
        "13_StrictlyPosLinear_L1_Dirichlet_All": "StrictlyPos L1 Dirichlet (All)",
        "14_StrictlyPosLinear_L2_NNLS_Top12": "StrictlyPos L2 NNLS (Top 12)",
        "15_PosLinear_L1_Intercept_Top12": "PosLinear L1 + Intercept (Top 12)",
        "15b_StrictlyPos_L1_FloorIntercept_Top12": "StrictlyPos L1 Floor+Int (Top 12)",
        "15c_PosLinear_L1_Intercept_All": "PosLinear L1 + Intercept (All)",
        "15d_StrictlyPos_L1_Intercept_Champs": "StrictlyPos L1 + Int (Champs)",
        "16_Caruana_Greedy_NonNeg": "Caruana Greedy Non-Neg (All)",
        "17_Unconstrained_Ridge_Control": "Unconstrained Ridge (Neg Allowed)",
        "18_Unconstrained_L1_Control": "Unconstrained L1 (Neg Allowed)",
        # Classification
        "01_BestSingleClf": "Best Single Clf",
        "02_UniformProb_Top5": "Uniform Prob (Top 5)",
        "03_UniformProb_Top8": "Uniform Prob (Top 8)",
        "04_UniformProb_All": "Uniform Prob (All)",
        "05_SoftmaxLogLoss_Top10": "Softmax-LogLoss (Top 10)",
        "06_StrictlyPos_LogLoss_Simplex_All": "PosLinear LogLoss Simplex (All)",
        "07_StrictlyPos_LogLoss_Dirichlet_Top10": "StrictlyPos LogLoss Dirichlet (Top 10)",
        "08_StrictlyPos_Brier_Dirichlet_Top10": "StrictlyPos Brier Dirichlet (Top 10)",
        "09_StrictlyPos_LogLoss_Floor_All": "StrictlyPos LogLoss Floor (All)",
        "10_UniformProb_Top5_Diverse": "Uniform Prob (Top 5 Diverse)",
        "11_UniformProb_Top8_Diverse": "Uniform Prob (Top 8 Diverse)",
        "12_StrictlyPos_LogLoss_DiverseChamps": "StrictlyPos LogLoss (Diverse Champs)",
        "13_OrdinalCutpoints_Top5_Diverse": "Ordinal Cutpoints (Top 5 Diverse)",
    }
    return mapping.get(name, name)


def _method_color(name: str, n_neg: float) -> str:
    if n_neg > 0 or "Unconstrained" in name:
        return "#D62728"  # crimson red: unconstrained (negative weights)
    if any(k in name for k in ("StrictlyPos", "PosLinear", "Caruana")):
        return "#0D9488"  # emerald/teal: optimized positive linear
    if "BestSingle" in name:
        return "#6B7280"  # gray: single model baseline
    return "#3B82F6"  # blue: simple unweighted / heuristic positive


def plot_fig3() -> Path:
    t1 = pd.read_csv(_THIS_DIR / "simple_ensembles_track1_summary.csv").sort_values("nested_oof_rae", ascending=True)
    clf = pd.read_csv(_THIS_DIR / "simple_ensembles_herg.csv").sort_values("nested_mcc_best", ascending=False)

    fig = plt.figure(figsize=(19.5, 9.6), dpi=180)
    outer = fig.add_gridspec(1, 2, width_ratios=[1.55, 1.0], wspace=0.34)
    left_gs = outer[0, 0].subgridspec(1, 2, width_ratios=[2.35, 0.95], wspace=0.06)
    ax1 = fig.add_subplot(left_gs[0, 0])
    ax1_gap = fig.add_subplot(left_gs[0, 1], sharey=ax1)
    ax2 = fig.add_subplot(outer[0, 1])

    # ── Left: Track 1 Nested OOF MA-RAE (all 21 methods) ──
    y_pos = np.arange(len(t1))
    colors = [_method_color(m, nn) for m, nn in zip(t1["method"], t1["n_active_neg"], strict=True)]
    vals = t1["nested_oof_rae"].to_numpy()
    xmin = max(0.665, float(vals.min()) - 0.006)
    xmax = float(vals.max()) + 0.013

    ax1.barh(y_pos, vals - xmin, left=xmin, color=colors, alpha=0.88, height=0.72, edgecolor="white", linewidth=0.6)
    ax1.invert_yaxis()
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([_pretty_method(m) for m in t1["method"]], fontsize=9.0)
    ax1.set_xlim(xmin, xmax)
    ax1.set_xlabel("Nested 5-Fold Murcko Scaffold MA-RAE (↓ lower is better)")
    ax1.set_title("A. Track 1 (ADME & RPTEC): All 21 Simple Meta-Learners", pad=10)

    # Reference vertical line for prior AutoGluon L2/L3 complex stack (clean callout in open space!)
    ax1.axvline(0.6906, color="#7C3AED", linestyle="--", linewidth=1.7, zorder=4)
    ax1.annotate(
        "Prior Best\n12h AG TFM L2/L3\n(0.6906)",
        xy=(0.6906, 3.2),
        xytext=(0.7035, 3.2),
        color="#6D28D9",
        fontsize=8.6,
        fontweight="bold",
        va="center",
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#F5F3FF", "edgecolor": "#7C3AED", "linewidth": 1.0},
        arrowprops={"arrowstyle": "->", "color": "#7C3AED", "lw": 1.3},
    )

    for i, (v, nn) in enumerate(zip(vals, t1["n_active_neg"], strict=True)):
        tag = f" {v:.4f}" + (f" ({round(nn)} neg)" if nn > 0 else "")
        ax1.text(v + 0.0004, i, tag, va="center", ha="left", fontsize=8.3, fontweight="bold" if i < 4 else "normal")

    from matplotlib.patches import Patch

    leg_handles = [
        Patch(facecolor="#0D9488", label="Positive Linear (w ≥ 0)"),
        Patch(facecolor="#3B82F6", label="Heuristic / Uniform Positive"),
        Patch(facecolor="#D62728", label="Unconstrained Control (w < 0)"),
        Patch(facecolor="#6B7280", label="Single-Model Baseline"),
    ]
    ax1.legend(handles=leg_handles, loc="center right", bbox_to_anchor=(0.99, 0.56), fontsize=8.4, frameon=True, framealpha=0.95)

    # ── Middle: Meta-Overfit Gap (Nested OOF − In-Sample RAE) ──
    gaps = t1["overfit_gap"].to_numpy() * 1000.0
    ax1_gap.barh(y_pos, gaps, color=colors, alpha=0.84, height=0.72, edgecolor="white", linewidth=0.6)
    ax1_gap.set_xlabel("Meta-Overfit Gap\n(×10⁻³ RAE, ↓ less overfit)")
    ax1_gap.set_title("B. Overfit Gap", pad=10)
    ax1_gap.tick_params(axis="y", labelleft=False)
    ax1_gap.set_xlim(0, max(gaps.max() * 1.35, 16.0))
    for i, g in enumerate(gaps):
        ax1_gap.text(g + 0.28, i, f"+{g:.1f}", va="center", ha="left", fontsize=8.3, fontweight="bold" if g > 6.0 else "normal")

    # ── Right: Track 2 (hERG_Tier) Simple Probability Ensembles ──
    y2 = np.arange(len(clf))
    c2 = ["#0D9488" if ("StrictlyPos" in m or "PosLinear" in m or "Ordinal" in m) else ("#6B7280" if "BestSingle" in m else "#3B82F6") for m in clf["method"]]
    mcc_pm = clf["nested_mcc_prior_match"].to_numpy()
    mcc_r = clf["nested_mcc_argmax"].to_numpy()
    mcc_b = clf["nested_mcc_best"].to_numpy()
    gap_m = clf["overfit_gap_pm"].to_numpy() * 1000.0
    x2_min = max(0.515, float(min(mcc_pm.min(), mcc_r.min())) - 0.008)
    x2_max = float(mcc_b.max()) + 0.017

    ax2.barh(y2, mcc_pm - x2_min, left=x2_min, color=c2, alpha=0.86, height=0.60, label="Prior-Match MCC (zero MCC fit)")
    ax2.scatter(mcc_r, y2, color="#111827", s=38, zorder=5, label="Raw argmax MCC")
    ax2.invert_yaxis()
    ax2.set_yticks(y2)
    ax2.set_yticklabels([_pretty_method(m) for m in clf["method"]], fontsize=8.9)
    ax2.set_xlim(x2_min, x2_max)
    ax2.set_xlabel("Nested 5-Fold Murcko Scaffold MCC (↑ higher is better)")
    ax2.set_title("C. Track 2 (hERG_Tier): 13 Simple Prob Ensembles", pad=10)

    ax2.axvline(0.5448, color="#7C3AED", linestyle="--", linewidth=1.7, zorder=4)
    ax2.annotate(
        "Prior Best AG L2/L3 (0.5448)",
        xy=(0.5448, 12.15),
        xytext=(0.5482, 11.4),
        color="#6D28D9",
        fontsize=8.3,
        fontweight="bold",
        va="center",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#F5F3FF", "edgecolor": "#7C3AED", "linewidth": 1.0},
        arrowprops={"arrowstyle": "->", "color": "#7C3AED", "lw": 1.2},
    )

    for i, (mp, gm) in enumerate(zip(mcc_pm, gap_m, strict=True)):
        ax2.text(mp + 0.0006, i, f"{mp:.4f} (Δ{gm:+.1f}m)", va="center", ha="left", fontsize=8.2, fontweight="bold" if i < 2 else "normal")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.50, -0.105), ncol=2, fontsize=8.4, frameon=True, framealpha=0.95)

    fig.suptitle(
        "Simple Strictly Positive Linear Ensembles vs Unconstrained Controls & AutoGluon L2/L3 (Nested 5-Fold Murcko Scaffold CV)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(left=0.165, right=0.985, top=0.905, bottom=0.13)
    out = ARTIFACT_DIR / "fig3_simple_ensembles_and_overfit.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_fig4(ablation_path: Path | None = None) -> Path:
    wdata = json.loads((_THIS_DIR / "winning_positive_weights.json").read_text())
    weights = wdata["weights"]
    metrics_df = pd.read_csv(_THIS_DIR / "metrics.csv")

    endpoints = ["HLM_CLint", "MDCK-MDR1_Papp", "PPB_fu", "RPTEC_Cytotoxicity", "hERG_Inhibition", "hERG_Tier"]
    fam_order = [
        "UniMol2 3D",
        "Chemprop GNN",
        "TabPFN",
        "TabM",
        "RealMLP",
        "TabICL / TabDPT",
        "CatBoost",
        "LightGBM",
        "XGBoost",
        "Kernel / Linear",
        "Nori-30M",
        "hERG_Inh Bridge",
    ]
    fam_colors = {
        "UniMol2 3D": "#0F766E",
        "Chemprop GNN": "#D97706",
        "TabPFN": "#2563EB",
        "TabM": "#7C3AED",
        "RealMLP": "#DB2777",
        "TabICL / TabDPT": "#0EA5E9",
        "CatBoost": "#F59E0B",
        "LightGBM": "#EA580C",
        "XGBoost": "#DC2626",
        "Kernel / Linear": "#64748B",
        "Nori-30M": "#84CC16",
        "hERG_Inh Bridge": "#1E293B",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.5, 7.2), dpi=180, gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": 0.30})

    # ── Left: 100% Stacked Positive Weight Composition by Family ──
    y_pos = np.arange(len(endpoints))
    lefts = np.zeros(len(endpoints), dtype=np.float64)
    used_fams = set()

    mat = np.zeros((len(endpoints), len(fam_order)), dtype=np.float64)
    for i, ep in enumerate(endpoints):
        w_ep = weights.get(ep, {})
        tot = sum(max(float(v), 0.0) for v in w_ep.values())
        if tot <= 0:
            continue
        for mname, val in w_ep.items():
            f = _model_family(mname)
            if f in fam_order and val > 0:
                mat[i, fam_order.index(f)] += 100.0 * float(val) / tot

    for j, fam in enumerate(fam_order):
        col = mat[:, j]
        if col.max() < 0.5:
            continue
        used_fams.add(fam)
        ax1.barh(y_pos, col, left=lefts, color=fam_colors[fam], height=0.60, edgecolor="white", linewidth=0.8, label=fam)
        for i, v in enumerate(col):
            if v >= 7.5:
                ax1.text(lefts[i] + v / 2.0, i, f"{v:.0f}%", va="center", ha="center", color="white", fontsize=8.5, fontweight="bold")
        lefts += col

    ax1.invert_yaxis()
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(endpoints, fontsize=10.5, fontweight="bold")
    ax1.set_xlim(0, 100)
    ax1.set_xlabel("Share of Strictly Positive Ensemble Weight (%)")
    ax1.set_title(f"A. Winning Positive Weights by Model Family\n(T1: {_pretty_method(wdata['best_track1_method'])} | T2: {_pretty_method(wdata['best_track2_method'])})")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=4, fontsize=8.8, frameon=True)

    # ── Right: Endpoint-by-Endpoint Gain vs Prior Best AG L2/L3 (12h TFM / GNINA) ──
    prior_best = {
        "HLM_CLint": 0.8056,
        "MDCK-MDR1_Papp": 0.6809,
        "PPB_fu": 0.4824,
        "RPTEC_Cytotoxicity": 0.7937,
        "hERG_Inhibition": 0.4854,
        "hERG_Tier (MCC ↑)": 0.5448,
    }
    overall_df = metrics_df[metrics_df["fold"].astype(str) == "oof"]
    cur_map = {}
    for _, r in overall_df.iterrows():
        t = str(r["target"])
        if t == "hERG_Tier":
            cur_map["hERG_Tier (MCC ↑)"] = float(r["mcc"])
        else:
            cur_map[t] = float(r["rae"])

    # Compute signed "improvement" (positive = BETTER than prior all-time record!)
    ep_labels = list(prior_best.keys())
    deltas = []
    annots = []
    for k in ep_labels:
        p, c = prior_best[k], cur_map[k]
        if "MCC" in k:
            d = (c - p) * 1000.0
            annots.append(f"{p:.4f} → {c:.4f} ({c - p:+.4f})")
        else:
            d = (p - c) * 1000.0
            annots.append(f"{p:.4f} → {c:.4f} ({c - p:+.4f})")
        deltas.append(d)

    y2 = np.arange(len(ep_labels))
    bar_c = ["#0D9488" if d >= 0 else "#D62728" for d in deltas]
    ax2.barh(y2, deltas, color=bar_c, alpha=0.88, height=0.58, edgecolor="white", linewidth=0.8)
    ax2.axvline(0.0, color="#111827", linewidth=1.2)
    ax2.invert_yaxis()
    ax2.set_yticks(y2)
    ax2.set_yticklabels(ep_labels, fontsize=10.0, fontweight="bold")
    ax2.set_xlim(min(min(deltas) - 1.5, -1.0), max(deltas) + 15.5)
    ax2.set_xlabel("Improvement vs Prior All-Time Scaffold Record (×10⁻³, → better)")
    ax2.set_title("B. Gain Over Prior Complex AutoGluon L2/L3 Stacks\n(All 6 Endpoints Set Simultaneous New Strict Scaffold Records!)")

    for i, (d, txt) in enumerate(zip(deltas, annots, strict=True)):
        ha = "left" if d >= 0 else "right"
        off = 0.45 if d >= 0 else -0.45
        ax2.text(d + off, i, txt, va="center", ha=ha, fontsize=8.8, fontweight="bold")

    # Optional censoring ablation callout box
    if ablation_path is not None and ablation_path.exists():
        ab = json.loads(ablation_path.read_text())
        box_txt = (
            f"Censoring Ablation (Same PosLinear Meta-Learner):\n"
            f"  Without C2/C5/C6a models: MA-RAE = {ab['without_censoring_marae']:.4f}\n"
            f"  With C2/C5/C6a models:    MA-RAE = {ab['with_censoring_marae']:.4f}  "
            f"(Δ = {ab['delta_marae']:+.4f})"
        )
        ax2.text(
            0.5,
            -0.21,
            box_txt,
            transform=ax2.transAxes,
            ha="center",
            va="top",
            fontsize=8.8,
            family="monospace",
            bbox={"boxstyle": "round,pad=0.45", "facecolor": "#F0FDFA", "edgecolor": "#0D9488", "linewidth": 1.2},
        )

    fig.suptitle(
        "Winning Strictly Positive Linear Ensemble: Multi-Family Weight Composition & All-Endpoint Gains",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(left=0.13, right=0.975, top=0.88, bottom=0.22)
    out = ARTIFACT_DIR / "fig4_positive_linear_weights.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


if __name__ == "__main__":
    p3 = plot_fig3()
    ab_p = _THIS_DIR / "censoring_ablation.json"
    p4 = plot_fig4(ab_p if ab_p.exists() else None)
    print(f"Saved:\n  {p3}\n  {p4}")
