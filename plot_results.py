"""
plot_results.py
───────────────
All visualisations for the DLM project.
Compatible with Python 3.7+ and Jupyter notebooks.

matplotlib.use("Agg") is NOT called here so that inline display
(%matplotlib inline) works correctly in Jupyter.
Call setup_matplotlib_backend() explicitly if running as a script.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

sns.set_theme(style="whitegrid", palette="muted")

PALETTE = {
    "head-initial": "#2196F3",
    "head-final": "#FF5722",
}
LANG_ORDER = ["en", "it", "ja", "hi"]
LANG_LABELS = {
    "en": "English\n(head-initial)",
    "it": "Italian\n(head-initial)",
    "ja": "Japanese\n(head-final)",
    "hi": "Hindi\n(head-final)",
}

PLOTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "..", "results", "plots")


def setup_matplotlib_backend():
    """Call this when running as a script (not in Jupyter)."""
    import matplotlib
    matplotlib.use("Agg")


def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def plot_violin_dl(dl_df: pd.DataFrame,
                   output_dir: str = PLOTS_DIR,
                   save: bool = True) -> Optional[str]:
    """Side-by-side violin plots of dl_real vs. dl_baseline_mean per language."""
    _ensure_dir(output_dir)

    records = []
    for _, row in dl_df.iterrows():
        lang = row["lang"]
        records.append({"lang": lang, "dl": row["dl_real"], "type": "Real DL"})
        records.append({"lang": lang, "dl": row["dl_baseline_mean"], "type": "Baseline DL"})

    plot_df = pd.DataFrame(records).dropna(subset=["dl"])
    plot_df = plot_df[plot_df["lang"].isin(LANG_ORDER)]

    fig, axes = plt.subplots(1, 4, figsize=(16, 6), sharey=False)
    fig.suptitle(
        "Dependency Length Distributions: Real vs. Random Baseline",
        fontsize=14, fontweight="bold", y=1.01,
    )

    for ax, lang in zip(axes, LANG_ORDER):
        sub = plot_df[plot_df["lang"] == lang]
        if sub.empty:
            ax.set_visible(False)
            continue

        direction = dl_df[dl_df["lang"] == lang]["directionality"].iloc[0]
        color = PALETTE[direction]

        sns.violinplot(
            data=sub, x="type", y="dl", ax=ax,
            palette={"Real DL": color, "Baseline DL": "#9E9E9E"},
            inner="quartile", cut=0, linewidth=1.2,
        )
        ax.set_title(LANG_LABELS.get(lang, lang), fontsize=11)
        ax.set_xlabel("")
        ax.set_ylabel("Avg Dependency Length" if lang == "en" else "")
        ax.tick_params(axis="x", labelsize=9)

        for i, t in enumerate(["Real DL", "Baseline DL"]):
            med = sub[sub["type"] == t]["dl"].median()
            ax.text(i, med, f" {med:.2f}", va="bottom", ha="center",
                    fontsize=8, color="white", fontweight="bold")

    plt.tight_layout()
    fpath = None
    if save:
        fpath = os.path.join(output_dir, "violin_dl_real_vs_baseline.png")
        plt.savefig(fpath, dpi=150, bbox_inches="tight")
        print(f"  Saved -> {fpath}")
    plt.show()
    plt.close()
    return fpath


def plot_bar_slopes(slopes_df: pd.DataFrame,
                    output_dir: str = PLOTS_DIR,
                    save: bool = True) -> Optional[str]:
    """Horizontal bar chart of DLM slopes per language."""
    _ensure_dir(output_dir)

    df = slopes_df[slopes_df["lang"].isin(LANG_ORDER)].copy()
    df["label"] = df["lang"].map(LANG_LABELS)
    df["color"] = df["directionality"].map(PALETTE)
    df["_order"] = df["lang"].map({l: i for i, l in enumerate(LANG_ORDER)})
    df = df.sort_values("_order")

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(
        df["label"], df["slope"],
        color=df["color"].tolist(),
        edgecolor="white", linewidth=0.8, height=0.55,
    )

    def sig_star(p):
        if pd.isna(p):
            return ""
        if p < 0.001:
            return "***"
        if p < 0.01:
            return "**"
        if p < 0.05:
            return "*"
        return "ns"

    for bar, (_, row) in zip(bars, df.iterrows()):
        slope = row["slope"]
        star = sig_star(row.get("wilcoxon_p", np.nan))
        x_pos = slope - 0.005 if slope < 0 else slope + 0.005
        ha = "right" if slope < 0 else "left"
        ax.text(x_pos, bar.get_y() + bar.get_height() / 2,
                f"{slope:.3f} {star}",
                va="center", ha=ha, fontsize=10, fontweight="bold")

    ax.axvline(0, color="black", linewidth=1.2, linestyle="--")
    ax.set_xlabel("DLM Slope (real ~ baseline regression)", fontsize=11)
    ax.set_title(
        "Dependency Length Minimization Strength by Language\n"
        "(Negative slope = real DL below baseline = DLM present)",
        fontsize=12, fontweight="bold",
    )
    patches = [
        mpatches.Patch(color=PALETTE["head-initial"], label="Head-initial"),
        mpatches.Patch(color=PALETTE["head-final"], label="Head-final"),
    ]
    ax.legend(handles=patches, loc="lower right", fontsize=10)
    ax.set_xlim(min(df["slope"].min() * 1.4, -0.05),
                max(df["slope"].max() * 1.4, 0.05))

    plt.tight_layout()
    fpath = None
    if save:
        fpath = os.path.join(output_dir, "bar_dlm_slopes.png")
        plt.savefig(fpath, dpi=150, bbox_inches="tight")
        print(f"  Saved -> {fpath}")
    plt.show()
    plt.close()
    return fpath


def plot_scatter_regression(dl_df: pd.DataFrame, slopes_df: pd.DataFrame,
                             output_dir: str = PLOTS_DIR,
                             save: bool = True) -> Optional[str]:
    """2x2 scatter plots of real vs. baseline DL with OLS regression lines."""
    _ensure_dir(output_dir)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes_flat = axes.flatten()
    fig.suptitle(
        "Real vs. Baseline Dependency Length (per sentence)\nwith OLS Regression Lines",
        fontsize=13, fontweight="bold",
    )

    for ax, lang in zip(axes_flat, LANG_ORDER):
        sub = dl_df[dl_df["lang"] == lang].dropna(
            subset=["dl_real", "dl_baseline_mean"])
        if sub.empty:
            ax.set_visible(False)
            continue

        direction = sub["directionality"].iloc[0]
        color = PALETTE[direction]

        if len(sub) > 500:
            sub = sub.sample(500, random_state=42)

        ax.scatter(sub["dl_baseline_mean"], sub["dl_real"],
                   alpha=0.35, s=15, color=color)

        x_range = np.linspace(sub["dl_baseline_mean"].min(),
                               sub["dl_baseline_mean"].max(), 100)
        row = slopes_df[slopes_df["lang"] == lang]
        if not row.empty:
            slope = float(row["slope"].iloc[0])
            intercept = float(row["intercept"].iloc[0])
            r2 = float(row["r_squared"].iloc[0])
            p = float(row["p_value_slope"].iloc[0])
            ax.plot(x_range, intercept + slope * x_range,
                    color="black", linewidth=2,
                    label=f"slope={slope:.3f}, R2={r2:.3f}, p={p:.3f}")

        lim_max = max(sub["dl_real"].max(), sub["dl_baseline_mean"].max()) * 1.05
        ax.plot([0, lim_max], [0, lim_max], "k--", alpha=0.4,
                linewidth=1, label="y=x (no DLM)")

        ax.set_xlabel("Baseline DL (random tree)", fontsize=10)
        ax.set_ylabel("Real DL", fontsize=10)
        ax.set_title(LANG_LABELS.get(lang, lang), fontsize=11)
        ax.legend(fontsize=8)

    plt.tight_layout()
    fpath = None
    if save:
        fpath = os.path.join(output_dir, "scatter_real_vs_baseline.png")
        plt.savefig(fpath, dpi=150, bbox_inches="tight")
        print(f"  Saved -> {fpath}")
    plt.show()
    plt.close()
    return fpath


def plot_boxplot_dlm_score(dl_df: pd.DataFrame, group_results: Dict,
                            output_dir: str = PLOTS_DIR,
                            save: bool = True) -> Optional[str]:
    """Box plot of DLM score (baseline - real) grouped by directionality."""
    _ensure_dir(output_dir)

    df = dl_df.dropna(subset=["dl_real", "dl_baseline_mean"]).copy()
    df["dlm_score"] = df["dl_baseline_mean"] - df["dl_real"]

    fig, ax = plt.subplots(figsize=(8, 6))
    order = ["head-initial", "head-final"]

    sns.boxplot(
        data=df, x="directionality", y="dlm_score", order=order,
        palette=PALETTE, width=0.5, linewidth=1.5,
        flierprops=dict(marker="o", alpha=0.3, markersize=3), ax=ax,
    )
    sns.stripplot(
        data=df, x="directionality", y="dlm_score", order=order,
        palette=PALETTE, alpha=0.15, size=3, jitter=True, ax=ax,
    )

    ax.axhline(0, color="black", linestyle="--", linewidth=1.2,
               label="No DLM (score=0)")

    g = group_results.get("sentence_level", {})
    p_val = g.get("t_p", np.nan)
    if not np.isnan(p_val):
        y_top = df["dlm_score"].quantile(0.95) * 1.1
        ax.annotate(
            f"t-test p = {p_val:.4f}",
            xy=(0.5, y_top), xycoords=("axes fraction", "data"),
            ha="center", fontsize=11,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow",
                      edgecolor="gray", alpha=0.9),
        )

    ax.set_xlabel("Head Directionality", fontsize=12)
    ax.set_ylabel("DLM Score (baseline DL - real DL)", fontsize=12)
    ax.set_title("Dependency Length Minimization Score\nby Typological Group",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)

    plt.tight_layout()
    fpath = None
    if save:
        fpath = os.path.join(output_dir, "boxplot_dlm_score.png")
        plt.savefig(fpath, dpi=150, bbox_inches="tight")
        print(f"  Saved -> {fpath}")
    plt.show()
    plt.close()
    return fpath


def generate_all_plots(dl_df: pd.DataFrame, slopes_df: pd.DataFrame,
                       group_results: Dict,
                       output_dir: str = PLOTS_DIR,
                       save: bool = True) -> List[Optional[str]]:
    """Generate and optionally save all four plots."""
    print("\n-> Generating plots ...")
    paths = []
    paths.append(plot_violin_dl(dl_df, output_dir, save=save))
    paths.append(plot_bar_slopes(slopes_df, output_dir, save=save))
    paths.append(plot_scatter_regression(dl_df, slopes_df, output_dir, save=save))
    paths.append(plot_boxplot_dlm_score(dl_df, group_results, output_dir, save=save))
    return paths


if __name__ == "__main__":
    setup_matplotlib_backend()
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from analyze_stats import run_full_analysis

    np.random.seed(42)
    n = 400
    fake_dl = pd.DataFrame({
        "lang": ["en"] * n + ["it"] * n + ["ja"] * n + ["hi"] * n,
        "directionality": ["head-initial"] * n * 2 + ["head-final"] * n * 2,
        "dl_real": np.concatenate([
            np.random.lognormal(0.9, 0.4, n), np.random.lognormal(1.0, 0.4, n),
            np.random.lognormal(1.4, 0.5, n), np.random.lognormal(1.5, 0.5, n),
        ]),
        "dl_baseline_mean": np.concatenate([
            np.random.lognormal(1.2, 0.3, n), np.random.lognormal(1.3, 0.3, n),
            np.random.lognormal(1.6, 0.4, n), np.random.lognormal(1.7, 0.4, n),
        ]),
    })
    slopes_df, group_results = run_full_analysis(fake_dl)
    generate_all_plots(fake_dl, slopes_df, group_results)
    print("Demo plots saved.")
