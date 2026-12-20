"""Generate clean static matplotlib figures for the ChEMBL/PubChem novelty audit & Butina Tc>=0.35 ensemble."""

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

ROOT = Path(__file__).resolve().parents[2]
_THIS_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = Path("/home/sheg/.gemini/antigravity/brain/64d6519f-ef12-42c0-81e4-a9b2a7bf5d56")
SPLIT_JSON = ROOT / "data" / "processed" / "butina_tc35_novel_5fold_splits.json"
NOVELTY_CSV = _THIS_DIR / "compound_novelty.csv"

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


def plot_fig1_novelty_and_butina() -> Path:
    nov = pd.read_csv(NOVELTY_CSV)
    sp = json.loads(SPLIT_JSON.read_text())
    nn = sp["nn_diagnostics"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.4), dpi=180, gridspec_kw={"width_ratios": [1.05, 1.25], "wspace": 0.28})

    # ── Panel A: Published vs New Provenance Breakdown (Train vs Test) ──
    cats = [
        ("published_chembl", "Published: ChEMBL 37", "#0F766E"),
        ("published_web_lit_patent", "Published: PubMed / Patent / Lit", "#2563EB"),
        ("web_vendor_catalog_only", "Vendor Catalog Only (0 Lit/Pat)", "#F59E0B"),
        ("novel_unpublished", "Novel / Unpublished (Not in Public DB)", "#DC2626"),
    ]
    splits_lbl = ["Train (6,509)", "Blind Test (2,789)"]
    x = np.arange(len(splits_lbl))
    bottoms = np.zeros(len(splits_lbl), dtype=np.float64)

    for key, label, col in cats:
        vals = []
        for s in ("train", "test"):
            sub = nov[nov["split"] == s]
            vals.append(100.0 * float((sub["provenance_status"] == key).mean()))
        ax1.bar(x, vals, bottom=bottoms, width=0.52, color=col, alpha=0.90, edgecolor="white", linewidth=1.0, label=label)
        for i, v in enumerate(vals):
            if v >= 3.2:
                ax1.text(x[i], bottoms[i] + v / 2.0, f"{v:.1f}%", ha="center", va="center", color="white", fontsize=9.0 if v < 5 else 9.5, fontweight="bold")
        bottoms += np.array(vals)

    ax1.set_xticks(x)
    ax1.set_xticklabels(splits_lbl, fontsize=11, fontweight="bold")
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Share of Compounds (%)")
    ax1.set_title("A. Compound Provenance (ChEMBL 37 + PubChem/Web XRefs)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8.8, frameon=True)

    # ── Panel B: Nearest-Neighbor ECFP4 Tanimoto Audit (Murcko vs Butina vs Blind Test) ──
    murcko_nn = np.array(nn["murcko_val_nn"], dtype=np.float64)
    butina_nn = np.array(nn["butina_val_nn"], dtype=np.float64)
    test_nn = np.array(nn["test_nn"], dtype=np.float64)
    bins = np.linspace(0.05, 1.0, 40)

    ax2.hist(murcko_nn, bins=bins, density=True, alpha=0.35, color="#7C3AED", edgecolor="#7C3AED", linewidth=1.2,
             label=f"Prior Murcko Scaffold Val→Train (med={np.median(murcko_nn):.3f})")
    ax2.hist(butina_nn, bins=bins, density=True, alpha=0.45, color="#0D9488", edgecolor="#0F766E", linewidth=1.3,
             label=f"NEW Butina Tc≥0.35 Novel Val→Train (med={np.median(butina_nn):.3f})")
    ax2.hist(test_nn, bins=bins, density=True, histtype="step", color="#DC2626", linewidth=2.4,
             label=f"Blind Test (2,789)→Train (med={np.median(test_nn):.3f})")

    ax2.axvline(0.35, color="#111827", linestyle="--", linewidth=1.4)
    ax2.text(0.335, ax2.get_ylim()[1] * 0.90, "Butina cutoff\nTc = 0.35", fontsize=8.8, fontweight="bold", color="#111827", ha="right")
    ax2.set_xlabel("Max Nearest-Neighbor ECFP4 Tanimoto Similarity to Training Fold")
    ax2.set_ylabel("Density")
    ax2.set_title("B. Out-of-Cluster Extrapolation Audit: Murcko vs Butina vs Blind Test")
    ax2.legend(loc="upper right", fontsize=8.8, frameon=True, framealpha=0.95)

    meta = sp["meta"]
    fig.suptitle(
        f"ChEMBL 37 + Web Provenance & Taylor–Butina (Tc ≥ {meta['tanimoto_threshold']:.2f}) Cluster-Disjoint Split "
        f"({meta['n_lit_train_only']:,} Lit Train-Only | {meta['n_novel_oof_val']:,} Novel OOF Val)",
        fontsize=13.0,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(left=0.07, right=0.97, top=0.87, bottom=0.20)
    out = ARTIFACT_DIR / "fig1_butina_novelty_and_extrapolation_audit.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_fig2_butina_ensembles() -> Path:
    import sys

    prev_dir = ROOT / "research" / "2026-12-19-positive-linear-ensemble-censoring"
    if str(prev_dir) not in sys.path:
        sys.path.insert(0, str(prev_dir))
    from plot_stage3_results import _method_color, _pretty_method

    t1 = pd.read_csv(_THIS_DIR / "simple_ensembles_track1_summary.csv").sort_values("nested_oof_rae", ascending=True)
    clf = pd.read_csv(_THIS_DIR / "simple_ensembles_herg.csv").sort_values("nested_mcc_best", ascending=False)

    fig = plt.figure(figsize=(19.5, 9.6), dpi=180)
    outer = fig.add_gridspec(1, 2, width_ratios=[1.55, 1.0], wspace=0.34)
    left_gs = outer[0, 0].subgridspec(1, 2, width_ratios=[2.35, 0.95], wspace=0.06)
    ax1 = fig.add_subplot(left_gs[0, 0])
    ax1_gap = fig.add_subplot(left_gs[0, 1], sharey=ax1)
    ax2 = fig.add_subplot(outer[0, 1])

    y_pos = np.arange(len(t1))
    colors = [_method_color(m, nn) for m, nn in zip(t1["method"], t1["n_active_neg"], strict=True)]
    vals = t1["nested_oof_rae"].to_numpy()
    xmin = float(vals.min()) - 0.008
    xmax = float(vals.max()) + 0.016

    ax1.barh(y_pos, vals - xmin, left=xmin, color=colors, alpha=0.88, height=0.72, edgecolor="white", linewidth=0.6)
    ax1.invert_yaxis()
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([_pretty_method(m) for m in t1["method"]], fontsize=9.0)
    ax1.set_xlim(xmin, xmax)
    ax1.set_xlabel("Nested 5-Fold Butina (Tc ≥ 0.35) Novel-OOF MA-RAE (↓ lower is better)")
    ax1.set_title("A. Track 1 (ADME & RPTEC): All 21 Meta-Learners on Novel Clusters", pad=10)

    for i, (v, nn) in enumerate(zip(vals, t1["n_active_neg"], strict=True)):
        tag = f" {v:.4f}" + (f" ({round(nn)} neg)" if nn > 0 else "")
        ax1.text(v + 0.0005, i, tag, va="center", ha="left", fontsize=8.3, fontweight="bold" if i < 4 else "normal")

    from matplotlib.patches import Patch

    leg_handles = [
        Patch(facecolor="#0D9488", label="Positive Linear (w ≥ 0)"),
        Patch(facecolor="#3B82F6", label="Heuristic / Uniform Positive"),
        Patch(facecolor="#D62728", label="Unconstrained Control (w < 0)"),
        Patch(facecolor="#6B7280", label="Single-Model Baseline"),
    ]
    ax1.legend(handles=leg_handles, loc="center right", bbox_to_anchor=(0.99, 0.50), fontsize=8.4, frameon=True, framealpha=0.95)

    gaps = t1["overfit_gap"].to_numpy() * 1000.0
    ax1_gap.barh(y_pos, gaps, color=colors, alpha=0.84, height=0.72, edgecolor="white", linewidth=0.6)
    ax1_gap.set_xlabel("Out-of-Cluster Overfit\n(×10⁻³ RAE, ↓ less)")
    ax1_gap.set_title("B. Overfit Gap", pad=10)
    ax1_gap.tick_params(axis="y", labelleft=False)
    ax1_gap.set_xlim(min(0.0, float(gaps.min()) - 1.5), max(float(gaps.max()) * 1.35, 16.0))
    for i, g in enumerate(gaps):
        ax1_gap.text(g + 0.3, i, f"{g:+.1f}", va="center", ha="left", fontsize=8.2, fontweight="bold" if g > 6.0 else "normal")

    y2 = np.arange(len(clf))
    c2 = ["#0D9488" if ("StrictlyPos" in m or "PosLinear" in m or "Ordinal" in m) else ("#6B7280" if "BestSingle" in m else "#3B82F6") for m in clf["method"]]
    mcc_b = clf["nested_mcc_best"].to_numpy()
    mcc_r = clf["nested_mcc_argmax"].to_numpy()
    # Pick matching overfit gap for the winning decision rule of each row
    gaps_b = []
    for _, r in clf.iterrows():
        if abs(r["nested_mcc_best"] - r["nested_mcc_tuned"]) < 1e-6:
            gaps_b.append(float(r["overfit_gap_mcc"]) * 1000.0)
        elif abs(r["nested_mcc_best"] - r["nested_mcc_prior_match"]) < 1e-6:
            gaps_b.append(float(r["overfit_gap_pm"]) * 1000.0)
        else:
            gaps_b.append(0.0)
    x2_min = float(min(mcc_b.min(), mcc_r.min())) - 0.010
    x2_max = float(mcc_b.max()) + 0.022

    ax2.barh(y2, mcc_b - x2_min, left=x2_min, color=c2, alpha=0.86, height=0.60, label="Best Nested MCC (ordinal / prior-match / argmax)")
    ax2.scatter(mcc_r, y2, color="#111827", s=36, zorder=5, label="Raw argmax MCC")
    ax2.invert_yaxis()
    ax2.set_yticks(y2)
    ax2.set_yticklabels([_pretty_method(m) for m in clf["method"]], fontsize=8.9)
    ax2.set_xlim(x2_min, x2_max)
    ax2.set_xlabel("Nested 5-Fold Butina (Tc ≥ 0.35) Novel-OOF MCC (↑ higher is better)")
    ax2.set_title("C. Track 2 (hERG_Tier): 13 Simple Prob Ensembles", pad=10)

    for i, (mb, mr, gm) in enumerate(zip(mcc_b, mcc_r, gaps_b, strict=True)):
        x_txt = max(mb, mr) + 0.0012
        ax2.text(x_txt, i, f"{mb:.4f} (Δ{gm:+.1f}m)", va="center", ha="left", fontsize=8.2, fontweight="bold" if i < 2 else "normal")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.50, -0.105), ncol=2, fontsize=8.2, frameon=True, framealpha=0.95)

    fig.suptitle(
        "Out-of-Cluster Extrapolation Benchmark: Simple Strictly Positive Ensembles on Butina (Tc ≥ 0.35) Novel Folds",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(left=0.165, right=0.985, top=0.905, bottom=0.13)
    out = ARTIFACT_DIR / "fig2_butina_simple_ensembles_and_overfit.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_fig3_weight_shift() -> Path:
    import sys

    prev_dir = ROOT / "research" / "2026-12-19-positive-linear-ensemble-censoring"
    if str(prev_dir) not in sys.path:
        sys.path.insert(0, str(prev_dir))
    from plot_stage3_results import _model_family, _pretty_method

    wdata = json.loads((_THIS_DIR / "winning_positive_weights.json").read_text())
    weights = wdata["weights"]
    sdf = pd.read_csv(_THIS_DIR / "murcko_vs_butina_weight_shift.csv")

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
        "hERG_Inh Bridge": "#1E293B",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.5, 7.2), dpi=180, gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": 0.30})

    y_pos = np.arange(len(endpoints))
    lefts = np.zeros(len(endpoints), dtype=np.float64)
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
        ax1.barh(y_pos, col, left=lefts, color=fam_colors[fam], height=0.60, edgecolor="white", linewidth=0.8, label=fam)
        for i, v in enumerate(col):
            if v >= 7.5:
                ax1.text(lefts[i] + v / 2.0, i, f"{v:.0f}%", va="center", ha="center", color="white", fontsize=8.5, fontweight="bold")
        lefts += col

    ax1.invert_yaxis()
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(endpoints, fontsize=10.5, fontweight="bold")
    ax1.set_xlim(0, 100)
    ax1.set_xlabel("Share of Extrapolation-Optimized Positive Weight (%)")
    ax1.set_title(f"A. Butina Tc≥0.35 Positive Ensemble Weights\n(T1: {_pretty_method(wdata['best_track1_method'])} | T2: {_pretty_method(wdata['best_track2_method'])})")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, fontsize=8.8, frameon=True)

    # Panel B: Family Weight Shift (Butina Extrapolation − Murcko Scaffold) across Track 1
    t1_s = (
        sdf[sdf["endpoint"].isin(["HLM_CLint", "MDCK-MDR1_Papp", "PPB_fu", "RPTEC_Cytotoxicity"])]
        .groupby("family", as_index=False)[["murcko_share", "butina_share", "delta_share"]]
        .mean()
    )
    t1_s = t1_s[(t1_s["murcko_share"] > 0.005) | (t1_s["butina_share"] > 0.005)].sort_values("delta_share", ascending=False)
    y2 = np.arange(len(t1_s))
    d_pct = t1_s["delta_share"].to_numpy() * 100.0
    bar_c = ["#0D9488" if d >= 0 else "#D62728" for d in d_pct]
    ax2.barh(y2, d_pct, color=bar_c, alpha=0.88, height=0.58, edgecolor="white")
    ax2.axvline(0.0, color="#111827", linewidth=1.2)
    ax2.invert_yaxis()
    ax2.set_yticks(y2)
    ax2.set_yticklabels(t1_s["family"].tolist(), fontsize=10.0, fontweight="bold")
    ax2.set_xlim(min(d_pct.min() - 12.0, -18.0), max(d_pct.max() + 12.0, 22.0))
    ax2.set_xlabel("Track 1 Mean Weight Shift: Butina − Murcko (percentage points)")
    ax2.set_title("B. Which Families Gain Weight Under Out-of-Cluster Extrapolation?")
    for i, (d, ms, bs) in enumerate(zip(d_pct, t1_s["murcko_share"] * 100, t1_s["butina_share"] * 100, strict=True)):
        ha = "left" if d >= 0 else "right"
        off = 0.4 if d >= 0 else -0.4
        ax2.text(d + off, i, f"{d:+.1f}pp ({ms:.0f}%→{bs:.0f}%)", va="center", ha=ha, fontsize=8.6, fontweight="bold")

    fig.suptitle(
        "Rewarding Out-of-Cluster Extrapolation: Butina Tc ≥ 0.35 Ensemble Composition & Family Weight Shifts",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(left=0.13, right=0.975, top=0.88, bottom=0.22)
    out = ARTIFACT_DIR / "fig3_butina_weights_and_shift.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


if __name__ == "__main__":
    p1 = plot_fig1_novelty_and_butina()
    print(f"Saved {p1}")
    if (_THIS_DIR / "simple_ensembles_track1_summary.csv").exists():
        p2 = plot_fig2_butina_ensembles()
        p3 = plot_fig3_weight_shift()
        print(f"Saved {p2}\nSaved {p3}")
