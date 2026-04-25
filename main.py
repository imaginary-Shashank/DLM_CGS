"""
main.py
───────
Orchestrates the full DLM analysis pipeline.
Can be run as a script OR imported from a Jupyter notebook.

Script usage:
    python main.py --langs en it ja hi --max_sents 1000 --n_baselines 1000
    python main.py --synthetic --demo

Notebook usage:
    import sys; sys.path.insert(0, ".")
    from main import run_pipeline
    results = run_pipeline(langs=["en","it","ja","hi"], max_sents=300, n_baselines=100, synthetic=True)
"""
from __future__ import annotations

import os
import sys
import argparse
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

SRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from download_treebanks import load_language, build_stats_dataframe, TREEBANK_URLS
from compute_dl import compute_dl_dataframe
from analyze_stats import run_full_analysis, print_results_table
from plot_results import generate_all_plots

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
CSV_DIR = os.path.join(RESULTS_DIR, "csv")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")
SEED = 42
np.random.seed(SEED)


def run_pipeline(
    langs: List[str] = None,
    max_sents: int = 1000,
    n_baselines: int = 1000,
    synthetic: bool = False,
    skip_plots: bool = False,
    save_plots: bool = True,
    csv_dir: str = CSV_DIR,
    plots_dir: str = PLOTS_DIR,
) -> Dict:
    """
    Run the full DLM analysis pipeline.

    Parameters
    ----------
    langs        : list of language codes, e.g. ["en","it","ja","hi"]
    max_sents    : max sentences per language
    n_baselines  : random baselines per sentence
    synthetic    : force synthetic data (offline demo)
    skip_plots   : skip plot generation
    save_plots   : save PNG files (set False in notebook if only display needed)
    csv_dir      : output directory for CSV files
    plots_dir    : output directory for plot files

    Returns
    -------
    dict with keys: lang_sentences, stats_df, dl_df, slopes_df, group_results
    """
    if langs is None:
        langs = ["en", "it", "ja", "hi"]

    os.makedirs(csv_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    # ── Phase 1: Load data ────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  PHASE 1 - Loading Treebanks")
    print("=" * 65)

    lang_sentences = {}
    for lc in langs:
        info = TREEBANK_URLS[lc]
        print(f"\n-> {info['name']} ({info['directionality']})")
        sents, src = load_language(lc, max_sents, synthetic)
        lang_sentences[lc] = sents
        print(f"   Loaded {len(sents):,} sentences [{src}]")

    stats_df = build_stats_dataframe(lang_sentences)
    stats_df["directionality"] = stats_df["lang"].map(
        {lc: TREEBANK_URLS[lc]["directionality"] for lc in TREEBANK_URLS})

    stats_path = os.path.join(csv_dir, "sentence_stats.csv")
    stats_df.to_csv(stats_path, index=False)
    print(f"\n   Sentence stats -> {stats_path}")

    # ── Phase 2: Compute DL + baselines ──────────────────────────────
    print("\n" + "=" * 65)
    print("  PHASE 2 - Computing Dependency Lengths & Baselines")
    print("=" * 65)
    print(f"  max_sents={max_sents}, n_baselines={n_baselines}")

    dl_df = compute_dl_dataframe(lang_sentences, n_baselines=n_baselines,
                                  max_sents=max_sents)

    dl_path = os.path.join(csv_dir, "dl_real_baseline.csv")
    dl_df.to_csv(dl_path, index=False)
    print(f"\n   DL data ({len(dl_df):,} rows) -> {dl_path}")

    preview = (dl_df.groupby(["lang", "directionality"])
                    .agg(n=("dl_real", "count"),
                         avg_dl_real=("dl_real", "mean"),
                         avg_dl_baseline=("dl_baseline_mean", "mean"))
                    .round(3))
    print("\n  Per-language preview:")
    print(preview.to_string())

    # ── Phase 3: Statistics ───────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  PHASE 3 - Statistical Analysis")
    print("=" * 65)

    slopes_df, group_results = run_full_analysis(dl_df)

    slopes_path = os.path.join(csv_dir, "slopes.csv")
    slopes_df.to_csv(slopes_path, index=False)
    print(f"  Slopes -> {slopes_path}")
    print_results_table(slopes_df, group_results)

    # ── Phase 4: Plots ────────────────────────────────────────────────
    plot_paths = []
    if not skip_plots:
        print("\n" + "=" * 65)
        print("  PHASE 4 - Generating Plots")
        print("=" * 65)
        plot_paths = generate_all_plots(dl_df, slopes_df, group_results,
                                         plots_dir, save=save_plots)

    # ── Summary ───────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  PIPELINE COMPLETE")
    print("=" * 65)
    hi_slopes = slopes_df[slopes_df["directionality"] == "head-initial"]["slope"]
    hf_slopes = slopes_df[slopes_df["directionality"] == "head-final"]["slope"]
    sl_p = group_results.get("sentence_level", {}).get("t_p", float("nan"))
    print(f"  Head-initial DLM slope (mean): {hi_slopes.mean():.4f}")
    print(f"  Head-final   DLM slope (mean): {hf_slopes.mean():.4f}")
    if sl_p == sl_p:   # not NaN
        print(f"  Group t-test p-value         : {sl_p:.6f}")

    return {
        "lang_sentences": lang_sentences,
        "stats_df": stats_df,
        "dl_df": dl_df,
        "slopes_df": slopes_df,
        "group_results": group_results,
        "plot_paths": plot_paths,
    }


def parse_args():
    p = argparse.ArgumentParser(
        description="DLM Analysis - Dependency Length Minimization")
    p.add_argument("--langs", nargs="+", default=["en", "it", "ja", "hi"],
                   choices=list(TREEBANK_URLS.keys()))
    p.add_argument("--max_sents", type=int, default=1000)
    p.add_argument("--n_baselines", type=int, default=1000)
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--demo", action="store_true",
                   help="Fast demo: 200 sents x 100 baselines")
    p.add_argument("--skip_plots", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    # Set non-interactive backend only when running as script
    import matplotlib
    matplotlib.use("Agg")

    args = parse_args()
    if args.demo:
        args.max_sents = min(args.max_sents, 200)
        args.n_baselines = min(args.n_baselines, 100)
        print("  [DEMO MODE] max_sents=200, n_baselines=100")

    run_pipeline(
        langs=args.langs,
        max_sents=args.max_sents,
        n_baselines=args.n_baselines,
        synthetic=args.synthetic,
        skip_plots=args.skip_plots,
        save_plots=True,
    )
