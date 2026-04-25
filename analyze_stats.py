# # """
# # analyze_stats.py
# # ────────────────
# # Statistical analysis for DLM project.

# # Per language:
# #   OLS regression dl_real ~ dl_baseline_mean  (slope = DLM strength)
# #   Wilcoxon signed-rank test (real vs. baseline)

# # Group comparison:
# #   t-test and Mann-Whitney U: head-initial vs. head-final slopes

# # Compatible with Python 3.7+ and Jupyter notebooks.
# # """
# # from __future__ import annotations

# # import warnings
# # from typing import Dict, Tuple

# # import numpy as np
# # import pandas as pd
# # from scipy import stats
# # import statsmodels.api as sm

# # warnings.filterwarnings("ignore")

# # SEED = 42

# # LANG_DIRECTIONALITY = {
# #     "en": "head-initial",
# #     "it": "head-initial",
# #     "ja": "head-final",
# #     "hi": "head-final",
# # }

# # LANG_NAMES = {
# #     "en": "English",
# #     "it": "Italian",
# #     "ja": "Japanese",
# #     "hi": "Hindi",
# # }


# # def regression_dlm(df_lang: pd.DataFrame) -> Dict:
# #     """OLS regression dl_real ~ dl_baseline_mean for one language."""
# #     sub = df_lang.dropna(subset=["dl_real", "dl_baseline_mean"])
# #     if len(sub) < 5:
# #         return {"slope": np.nan, "intercept": np.nan,
# #                 "r_squared": np.nan, "p_value_slope": np.nan,
# #                 "n_obs": len(sub), "mean_dl_real": np.nan,
# #                 "mean_dl_baseline": np.nan, "dl_reduction_pct": np.nan}

# #     X = sm.add_constant(sub["dl_baseline_mean"].values)
# #     y = sub["dl_real"].values
# #     model = sm.OLS(y, X).fit()

# #     bl_mean = sub["dl_baseline_mean"].mean()
# #     real_mean = sub["dl_real"].mean()
# #     reduction = 100 * (bl_mean - real_mean) / bl_mean if bl_mean != 0 else np.nan

# #     return {
# #         "slope": float(model.params[1]),
# #         "intercept": float(model.params[0]),
# #         "r_squared": float(model.rsquared),
# #         "p_value_slope": float(model.pvalues[1]),
# #         "n_obs": int(len(sub)),
# #         "mean_dl_real": float(real_mean),
# #         "mean_dl_baseline": float(bl_mean),
# #         "dl_reduction_pct": float(reduction),
# #     }


# # def wilcoxon_real_vs_baseline(df_lang: pd.DataFrame) -> Dict:
# #     """Wilcoxon signed-rank test: H0 = dl_real == dl_baseline_mean."""
# #     sub = df_lang.dropna(subset=["dl_real", "dl_baseline_mean"])
# #     if len(sub) < 10:
# #         return {"wilcoxon_stat": np.nan, "wilcoxon_p": np.nan,
# #                 "median_diff": np.nan}

# #     diff = sub["dl_real"].values - sub["dl_baseline_mean"].values
# #     try:
# #         stat, p = stats.wilcoxon(diff, alternative="less")
# #     except ValueError:
# #         stat, p = np.nan, np.nan

# #     return {
# #         "wilcoxon_stat": float(stat) if not np.isnan(float(stat)) else np.nan,
# #         "wilcoxon_p": float(p) if not np.isnan(float(p)) else np.nan,
# #         "median_diff": float(np.median(diff)),
# #     }


# # def compare_groups_sentence_level(df: pd.DataFrame) -> Dict:
# #     """
# #     Compare sentence-level DLM scores (baseline - real) between
# #     head-initial and head-final groups.  More powerful than
# #     language-level comparison given only 2 languages per group.
# #     """
# #     df = df.dropna(subset=["dl_real", "dl_baseline_mean"]).copy()
# #     df["dlm_score"] = df["dl_baseline_mean"] - df["dl_real"]

# #     hi = df[df["directionality"] == "head-initial"]["dlm_score"]
# #     hf = df[df["directionality"] == "head-final"]["dlm_score"]

# #     t_stat, t_p = stats.ttest_ind(hi, hf, equal_var=False)
# #     u_stat, u_p = stats.mannwhitneyu(hi, hf, alternative="two-sided")

# #     pooled_std = np.sqrt((hi.std() ** 2 + hf.std() ** 2) / 2)
# #     cohens_d = (hi.mean() - hf.mean()) / pooled_std if pooled_std > 0 else np.nan

# #     return {
# #         "n_head_initial_sents": int(len(hi)),
# #         "n_head_final_sents": int(len(hf)),
# #         "mean_dlm_score_head_initial": float(hi.mean()),
# #         "mean_dlm_score_head_final": float(hf.mean()),
# #         "t_stat": float(t_stat),
# #         "t_p": float(t_p),
# #         "mann_whitney_u": float(u_stat),
# #         "mann_whitney_p": float(u_p),
# #         "cohens_d": float(cohens_d) if not np.isnan(cohens_d) else np.nan,
# #     }


# # def run_full_analysis(dl_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
# #     """
# #     Run the complete statistical analysis pipeline.

# #     Returns
# #     -------
# #     (slopes_df, group_results)
# #       slopes_df     : one row per language with regression + Wilcoxon results
# #       group_results : head-initial vs. head-final comparison
# #     """
# #     langs = sorted(dl_df["lang"].unique())
# #     records = []

# #     for lang in langs:
# #         sub = dl_df[dl_df["lang"] == lang]
# #         direction = LANG_DIRECTIONALITY.get(lang, "unknown")
# #         name = LANG_NAMES.get(lang, lang)
# #         reg = regression_dlm(sub)
# #         wilc = wilcoxon_real_vs_baseline(sub)
# #         records.append({
# #             "lang": lang,
# #             "language": name,
# #             "directionality": direction,
# #             **reg,
# #             **wilc,
# #         })

# #     slopes_df = pd.DataFrame(records)
# #     group_results = {
# #         "sentence_level": compare_groups_sentence_level(dl_df),
# #     }
# #     return slopes_df, group_results


# # def print_results_table(slopes_df: pd.DataFrame, group_results: Dict):
# #     """Print a formatted results table."""
# #     print("\n" + "=" * 78)
# #     print("  RESULTS TABLE - Dependency Length Minimization Analysis")
# #     print("=" * 78)

# #     cols = ["language", "directionality", "n_obs",
# #             "mean_dl_real", "mean_dl_baseline",
# #             "slope", "r_squared", "p_value_slope",
# #             "wilcoxon_p", "dl_reduction_pct"]
# #     avail = [c for c in cols if c in slopes_df.columns]
# #     display_df = slopes_df[avail].copy()
# #     for col in display_df.select_dtypes(include=[float]).columns:
# #         display_df[col] = display_df[col].apply(
# #             lambda x: f"{x:.4f}" if not np.isnan(x) else "NaN")
# #     print(display_df.to_string(index=False))

# #     print("\n  DLM Slope: negative -> real DL < baseline -> DLM present")
# #     print("  Wilcoxon p < 0.05 -> real DL significantly below baseline")
# #     print("-" * 78)

# #     g = group_results.get("sentence_level", {})
# #     print("\n  GROUP COMPARISON (sentence level) - Head-Initial vs. Head-Final:")
# #     for k, v in g.items():
# #         val = f"{v:.6f}" if isinstance(v, float) else str(v)
# #         print(f"    {k:<42}: {val}")

# #     hi_slope = slopes_df[slopes_df["directionality"] == "head-initial"]["slope"].mean()
# #     hf_slope = slopes_df[slopes_df["directionality"] == "head-final"]["slope"].mean()
# #     sl_p = g.get("t_p", np.nan)
# #     print(f"\n  HEADLINE:")
# #     print(f"    Head-initial DLM slope (mean): {hi_slope:.4f}")
# #     print(f"    Head-final   DLM slope (mean): {hf_slope:.4f}")
# #     if not np.isnan(sl_p):
# #         print(f"    Group t-test p-value         : {sl_p:.6f}")
# #     print("=" * 78)


# # if __name__ == "__main__":
# #     np.random.seed(SEED)
# #     n = 300
# #     fake_df = pd.DataFrame({
# #         "lang": ["en"] * n + ["it"] * n + ["ja"] * n + ["hi"] * n,
# #         "directionality": ["head-initial"] * n * 2 + ["head-final"] * n * 2,
# #         "dl_real": np.concatenate([
# #             np.random.normal(2.5, 0.8, n), np.random.normal(2.7, 0.9, n),
# #             np.random.normal(3.8, 1.1, n), np.random.normal(4.0, 1.2, n),
# #         ]),
# #         "dl_baseline_mean": np.concatenate([
# #             np.random.normal(3.2, 0.7, n), np.random.normal(3.4, 0.8, n),
# #             np.random.normal(4.2, 1.0, n), np.random.normal(4.5, 1.1, n),
# #         ]),
# #     })
# #     slopes_df, group_results = run_full_analysis(fake_df)
# #     print_results_table(slopes_df, group_results)









# """
# analyze_stats.py  (fixed)
# ────────────────
# Statistical analysis for DLM project.

# Key fixes from v1:
#   1. Slope interpretation: slope < 1 (not < 0) indicates DLM.
#      OLS: dl_real = intercept + slope * dl_baseline
#      slope < 1 => real DL grows SLOWER than baseline => DLM present.
#   2. Group comparison now uses per-language OLS SLOPES (the proper
#      DLM-strength metric from the proposal), not raw absolute scores.
#      Lower slope = stronger compression = more DLM.
#   3. Wilcoxon correctly tests dl_real < dl_baseline (one-sided).
#   4. Added dlm_strength = 1 - slope (0..1 scale, higher = more DLM).

# Compatible with Python 3.7+ and Jupyter notebooks.
# """
# from __future__ import annotations

# import warnings
# from typing import Dict, Tuple

# import numpy as np
# import pandas as pd
# from scipy import stats
# import statsmodels.api as sm

# warnings.filterwarnings("ignore")

# SEED = 42

# LANG_DIRECTIONALITY = {
#     "en": "head-initial",
#     "it": "head-initial",
#     "ja": "head-final",
#     "hi": "head-final",
# }

# LANG_NAMES = {
#     "en": "English",
#     "it": "Italian",
#     "ja": "Japanese",
#     "hi": "Hindi",
# }


# def regression_dlm(df_lang: pd.DataFrame) -> Dict:
#     """
#     OLS regression:  dl_real = intercept + slope * dl_baseline_mean

#     Interpretation:
#       slope < 1  => real DL grows SLOWER than baseline  => DLM present
#       slope = 1  => real tracks baseline perfectly       => no compression
#       slope > 1  => real grows FASTER than baseline      => anti-DLM

#     dlm_strength = 1 - slope  (positive when DLM is present; higher = stronger)
#     """
#     sub = df_lang.dropna(subset=["dl_real", "dl_baseline_mean"])
#     if len(sub) < 5:
#         return {
#             "slope": np.nan, "intercept": np.nan,
#             "r_squared": np.nan, "p_value_slope": np.nan,
#             "dlm_strength": np.nan,
#             "n_obs": len(sub),
#             "mean_dl_real": np.nan, "mean_dl_baseline": np.nan,
#             "dl_reduction_pct": np.nan,
#         }

#     X = sm.add_constant(sub["dl_baseline_mean"].values)
#     y = sub["dl_real"].values
#     model = sm.OLS(y, X).fit()

#     slope = float(model.params[1])
#     bl_mean = float(sub["dl_baseline_mean"].mean())
#     real_mean = float(sub["dl_real"].mean())
#     reduction = 100 * (bl_mean - real_mean) / bl_mean if bl_mean != 0 else np.nan

#     return {
#         "slope":          slope,
#         "intercept":      float(model.params[0]),
#         "r_squared":      float(model.rsquared),
#         "p_value_slope":  float(model.pvalues[1]),
#         # DLM strength: 1 - slope  (positive & higher = more minimisation)
#         "dlm_strength":   round(1.0 - slope, 6),
#         "n_obs":          int(len(sub)),
#         "mean_dl_real":   round(real_mean, 6),
#         "mean_dl_baseline": round(bl_mean, 6),
#         "dl_reduction_pct": round(reduction, 6),
#     }


# def wilcoxon_real_vs_baseline(df_lang: pd.DataFrame) -> Dict:
#     """
#     Wilcoxon signed-rank test (one-sided):
#       H0: dl_real == dl_baseline_mean
#       H1: dl_real <  dl_baseline_mean  (real DL is shorter = DLM)

#     p < 0.05 confirms real DL is significantly below the random baseline.
#     """
#     sub = df_lang.dropna(subset=["dl_real", "dl_baseline_mean"])
#     if len(sub) < 10:
#         return {"wilcoxon_stat": np.nan, "wilcoxon_p": np.nan,
#                 "median_diff": np.nan}

#     diff = sub["dl_real"].values - sub["dl_baseline_mean"].values
#     try:
#         stat, p = stats.wilcoxon(diff, alternative="less")
#     except ValueError:
#         stat, p = np.nan, np.nan

#     return {
#         "wilcoxon_stat": float(stat) if not np.isnan(float(stat if stat is not None else np.nan)) else np.nan,
#         "wilcoxon_p":    float(p)    if not np.isnan(float(p    if p    is not None else np.nan)) else np.nan,
#         "median_diff":   float(np.median(diff)),   # negative = real < baseline
#     }


# def compare_groups_by_slope(slopes_df: pd.DataFrame) -> Dict:
#     """
#     PRIMARY group comparison:
#     Compare per-language OLS slopes between head-initial and head-final groups.

#     Lower slope  => stronger DLM (real DL compressed more relative to baseline).
#     We expect head-initial slope < head-final slope.

#     With only 2 languages per group we report descriptive stats and note
#     the limitation; the sentence-level test below provides inferential power.
#     """
#     hi = slopes_df[slopes_df["directionality"] == "head-initial"]
#     hf = slopes_df[slopes_df["directionality"] == "head-final"]

#     hi_slopes = hi["slope"].dropna()
#     hf_slopes = hf["slope"].dropna()

#     return {
#         "head_initial_langs":       list(hi["language"]),
#         "head_final_langs":         list(hf["language"]),
#         "mean_slope_head_initial":  float(hi_slopes.mean()) if len(hi_slopes) else np.nan,
#         "mean_slope_head_final":    float(hf_slopes.mean()) if len(hf_slopes) else np.nan,
#         "mean_dlm_strength_head_initial": float(hi["dlm_strength"].mean()) if "dlm_strength" in hi else np.nan,
#         "mean_dlm_strength_head_final":   float(hf["dlm_strength"].mean()) if "dlm_strength" in hf else np.nan,
#         "note": (
#             "Only 2 languages per group: descriptive only. "
#             "See sentence_level test for inferential statistics."
#         ),
#     }


# def compare_groups_sentence_level(dl_df: pd.DataFrame,
#                                    slopes_df: pd.DataFrame) -> Dict:
#     """
#     INFERENTIAL group comparison using sentence-level DLM strength.

#     For each sentence we compute a normalised DLM score:
#         dlm_normed = (dl_baseline - dl_real) / dl_baseline
#     This is scale-free (0..1) so sentences of different lengths are comparable.

#     We then compare these normalised scores between groups.
#     Head-initial > head-final => hypothesis supported.

#     Note: absolute (dl_baseline - dl_real) is confounded by sentence length
#     because longer sentences have larger baselines; normalisation removes this.
#     """
#     df = dl_df.dropna(subset=["dl_real", "dl_baseline_mean"]).copy()

#     # Normalised DLM score (scale-free)
#     df["dlm_normed"] = (
#         (df["dl_baseline_mean"] - df["dl_real"]) / df["dl_baseline_mean"]
#     )
#     # Absolute DLM score (raw, for reference)
#     df["dlm_abs"] = df["dl_baseline_mean"] - df["dl_real"]

#     hi = df[df["directionality"] == "head-initial"]["dlm_normed"]
#     hf = df[df["directionality"] == "head-final"]["dlm_normed"]

#     t_stat, t_p = stats.ttest_ind(hi, hf, equal_var=False)
#     u_stat, u_p = stats.mannwhitneyu(hi, hf, alternative="two-sided")

#     pooled_std = np.sqrt((hi.std() ** 2 + hf.std() ** 2) / 2)
#     cohens_d = (hi.mean() - hf.mean()) / pooled_std if pooled_std > 0 else np.nan

#     # Also compare using per-language slope (true DLM-strength metric)
#     hi_slope_mean = slopes_df[slopes_df["directionality"]=="head-initial"]["slope"].mean()
#     hf_slope_mean = slopes_df[slopes_df["directionality"]=="head-final"]["slope"].mean()

#     return {
#         "metric":                        "normalised DLM score = (baseline-real)/baseline",
#         "n_head_initial_sents":          int(len(hi)),
#         "n_head_final_sents":            int(len(hf)),
#         # Normalised scores
#         "mean_dlm_normed_head_initial":  float(hi.mean()),
#         "mean_dlm_normed_head_final":    float(hf.mean()),
#         # Inferential tests on normalised score
#         "t_stat":                        float(t_stat),
#         "t_p":                           float(t_p),
#         "mann_whitney_u":                float(u_stat),
#         "mann_whitney_p":                float(u_p),
#         "cohens_d":                      float(cohens_d) if not np.isnan(cohens_d) else np.nan,
#         # Slope-based summary (the proposal's primary DLM metric)
#         "mean_slope_head_initial":       float(hi_slope_mean),
#         "mean_slope_head_final":         float(hf_slope_mean),
#         "slope_interpretation":          (
#             "slope < 1 = DLM present; lower slope = stronger DLM. "
#             f"head-initial ({hi_slope_mean:.4f}) "
#             + ("< " if hi_slope_mean < hf_slope_mean else "> ")
#             + f"head-final ({hf_slope_mean:.4f}) => hypothesis "
#             + ("SUPPORTED" if hi_slope_mean < hf_slope_mean else "NOT supported")
#             + " by slope metric."
#         ),
#     }


# def run_full_analysis(dl_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
#     """
#     Run the complete statistical analysis pipeline.

#     Returns
#     -------
#     (slopes_df, group_results)
#       slopes_df     : one row per language
#       group_results : group-level comparisons
#     """
#     langs = sorted(dl_df["lang"].unique())
#     records = []

#     for lang in langs:
#         sub = dl_df[dl_df["lang"] == lang]
#         direction = LANG_DIRECTIONALITY.get(lang, "unknown")
#         name = LANG_NAMES.get(lang, lang)
#         reg  = regression_dlm(sub)
#         wilc = wilcoxon_real_vs_baseline(sub)
#         records.append({
#             "lang":          lang,
#             "language":      name,
#             "directionality": direction,
#             **reg,
#             **wilc,
#         })

#     slopes_df = pd.DataFrame(records)

#     group_results = {
#         "slope_level":    compare_groups_by_slope(slopes_df),
#         "sentence_level": compare_groups_sentence_level(dl_df, slopes_df),
#     }
#     return slopes_df, group_results


# def print_results_table(slopes_df: pd.DataFrame, group_results: Dict):
#     """Print a formatted results table with corrected interpretations."""
#     print("\n" + "=" * 82)
#     print("  RESULTS TABLE — Dependency Length Minimization Analysis")
#     print("=" * 82)

#     cols = ["language", "directionality", "n_obs",
#             "mean_dl_real", "mean_dl_baseline", "dl_reduction_pct",
#             "slope", "dlm_strength", "r_squared",
#             "p_value_slope", "wilcoxon_p"]
#     avail = [c for c in cols if c in slopes_df.columns]
#     display_df = slopes_df[avail].copy()
#     for col in display_df.select_dtypes(include=[float]).columns:
#         display_df[col] = display_df[col].apply(
#             lambda x: f"{x:.4f}" if not np.isnan(x) else "NaN")
#     print(display_df.to_string(index=False))

#     print()
#     print("  Slope interpretation  : slope < 1 => DLM present (real DL grows")
#     print("                          slower than baseline); lower = stronger DLM.")
#     print("  DLM strength          : 1 - slope  (higher = more minimisation).")
#     print("  Wilcoxon p < 0.05     : real DL significantly below baseline.")
#     print("-" * 82)

#     sl = group_results.get("slope_level", {})
#     print("\n  SLOPE-LEVEL COMPARISON (primary DLM metric from proposal):")
#     print(f"    Head-initial ({', '.join(sl.get('head_initial_langs',[]))}) "
#           f"mean slope    : {sl.get('mean_slope_head_initial', np.nan):.4f}")
#     print(f"    Head-final   ({', '.join(sl.get('head_final_langs',[]))}) "
#           f"mean slope    : {sl.get('mean_slope_head_final', np.nan):.4f}")
#     print(f"    Head-initial mean DLM strength : "
#           f"{sl.get('mean_dlm_strength_head_initial', np.nan):.4f}")
#     print(f"    Head-final   mean DLM strength : "
#           f"{sl.get('mean_dlm_strength_head_final', np.nan):.4f}")
#     print(f"    Note: {sl.get('note','')}")

#     g = group_results.get("sentence_level", {})
#     print("\n  SENTENCE-LEVEL COMPARISON (inferential, normalised DLM score):")
#     print(f"    Metric: {g.get('metric','')}")
#     print(f"    Mean normalised DLM — head-initial : "
#           f"{g.get('mean_dlm_normed_head_initial', np.nan):.4f}")
#     print(f"    Mean normalised DLM — head-final   : "
#           f"{g.get('mean_dlm_normed_head_final', np.nan):.4f}")
#     print(f"    t-stat : {g.get('t_stat', np.nan):.4f}  "
#           f"p = {g.get('t_p', np.nan):.6f}")
#     print(f"    Mann-Whitney U : {g.get('mann_whitney_u', np.nan):.1f}  "
#           f"p = {g.get('mann_whitney_p', np.nan):.6f}")
#     print(f"    Cohen's d : {g.get('cohens_d', np.nan):.4f}")
#     print(f"\n    {g.get('slope_interpretation','')}")
#     print("=" * 82)


"""
analyze_stats.py  (fixed)
────────────────
Statistical analysis for DLM project.

Key fixes from v1:
  1. Slope interpretation: slope < 1 (not < 0) indicates DLM.
     OLS: dl_real = intercept + slope * dl_baseline
     slope < 1 => real DL grows SLOWER than baseline => DLM present.
  2. Group comparison now uses per-language OLS SLOPES (the proper
     DLM-strength metric from the proposal), not raw absolute scores.
     Lower slope = stronger compression = more DLM.
  3. Wilcoxon correctly tests dl_real < dl_baseline (one-sided).
  4. Added dlm_strength = 1 - slope (0..1 scale, higher = more DLM).

Compatible with Python 3.7+ and Jupyter notebooks.
"""
from __future__ import annotations

import warnings
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

warnings.filterwarnings("ignore")

SEED = 42

LANG_DIRECTIONALITY = {
    "en": "head-initial",
    "it": "head-initial",
    "ja": "head-final",
    "hi": "head-final",
}

LANG_NAMES = {
    "en": "English",
    "it": "Italian",
    "ja": "Japanese",
    "hi": "Hindi",
}


def regression_dlm(df_lang: pd.DataFrame) -> Dict:
    """
    OLS regression:  dl_real = intercept + slope * dl_baseline_mean

    Interpretation:
      slope < 1  => real DL grows SLOWER than baseline  => DLM present
      slope = 1  => real tracks baseline perfectly       => no compression
      slope > 1  => real grows FASTER than baseline      => anti-DLM

    dlm_strength = 1 - slope  (positive when DLM is present; higher = stronger)
    """
    sub = df_lang.dropna(subset=["dl_real", "dl_baseline_mean"])
    if len(sub) < 5:
        return {
            "slope": np.nan, "intercept": np.nan,
            "r_squared": np.nan, "p_value_slope": np.nan,
            "dlm_strength": np.nan,
            "n_obs": len(sub),
            "mean_dl_real": np.nan, "mean_dl_baseline": np.nan,
            "dl_reduction_pct": np.nan,
        }

    X = sm.add_constant(sub["dl_baseline_mean"].values)
    y = sub["dl_real"].values
    model = sm.OLS(y, X).fit()

    slope = float(model.params[1])
    bl_mean = float(sub["dl_baseline_mean"].mean())
    real_mean = float(sub["dl_real"].mean())
    reduction = 100 * (bl_mean - real_mean) / bl_mean if bl_mean != 0 else np.nan

    return {
        "slope":          slope,
        "intercept":      float(model.params[0]),
        "r_squared":      float(model.rsquared),
        "p_value_slope":  float(model.pvalues[1]),
        # DLM strength: 1 - slope  (positive & higher = more minimisation)
        "dlm_strength":   round(1.0 - slope, 6),
        "n_obs":          int(len(sub)),
        "mean_dl_real":   round(real_mean, 6),
        "mean_dl_baseline": round(bl_mean, 6),
        "dl_reduction_pct": round(reduction, 6),
    }


def wilcoxon_real_vs_baseline(df_lang: pd.DataFrame) -> Dict:
    """
    Wilcoxon signed-rank test (one-sided):
      H0: dl_real == dl_baseline_mean
      H1: dl_real <  dl_baseline_mean  (real DL is shorter = DLM)

    p < 0.05 confirms real DL is significantly below the random baseline.
    """
    sub = df_lang.dropna(subset=["dl_real", "dl_baseline_mean"])
    if len(sub) < 10:
        return {"wilcoxon_stat": np.nan, "wilcoxon_p": np.nan,
                "median_diff": np.nan}

    diff = sub["dl_real"].values - sub["dl_baseline_mean"].values
    try:
        stat, p = stats.wilcoxon(diff, alternative="less")
    except ValueError:
        stat, p = np.nan, np.nan

    return {
        "wilcoxon_stat": float(stat) if not np.isnan(float(stat if stat is not None else np.nan)) else np.nan,
        "wilcoxon_p":    float(p)    if not np.isnan(float(p    if p    is not None else np.nan)) else np.nan,
        "median_diff":   float(np.median(diff)),   # negative = real < baseline
    }


def compare_groups_by_slope(slopes_df: pd.DataFrame) -> Dict:
    """
    PRIMARY group comparison:
    Compare per-language OLS slopes between head-initial and head-final groups.

    Lower slope  => stronger DLM (real DL compressed more relative to baseline).
    We expect head-initial slope < head-final slope.

    With only 2 languages per group we report descriptive stats and note
    the limitation; the sentence-level test below provides inferential power.
    """
    hi = slopes_df[slopes_df["directionality"] == "head-initial"]
    hf = slopes_df[slopes_df["directionality"] == "head-final"]

    hi_slopes = hi["slope"].dropna()
    hf_slopes = hf["slope"].dropna()

    return {
        "head_initial_langs":       list(hi["language"]),
        "head_final_langs":         list(hf["language"]),
        "mean_slope_head_initial":  float(hi_slopes.mean()) if len(hi_slopes) else np.nan,
        "mean_slope_head_final":    float(hf_slopes.mean()) if len(hf_slopes) else np.nan,
        "mean_dlm_strength_head_initial": float(hi["dlm_strength"].mean()) if "dlm_strength" in hi else np.nan,
        "mean_dlm_strength_head_final":   float(hf["dlm_strength"].mean()) if "dlm_strength" in hf else np.nan,
        "note": (
            "Only 2 languages per group: descriptive only. "
            "See sentence_level test for inferential statistics."
        ),
    }


def compare_groups_sentence_level(dl_df: pd.DataFrame,
                                   slopes_df: pd.DataFrame) -> Dict:
    """
    INFERENTIAL group comparison using sentence-level DLM strength.

    For each sentence we compute a normalised DLM score:
        dlm_normed = (dl_baseline - dl_real) / dl_baseline
    This is scale-free (0..1) so sentences of different lengths are comparable.

    We then compare these normalised scores between groups.
    Head-initial > head-final => hypothesis supported.

    Note: absolute (dl_baseline - dl_real) is confounded by sentence length
    because longer sentences have larger baselines; normalisation removes this.
    """
    df = dl_df.dropna(subset=["dl_real", "dl_baseline_mean"]).copy()

    # Normalised DLM score (scale-free)
    df["dlm_normed"] = (
        (df["dl_baseline_mean"] - df["dl_real"]) / df["dl_baseline_mean"]
    )
    # Absolute DLM score (raw, for reference)
    df["dlm_abs"] = df["dl_baseline_mean"] - df["dl_real"]

    hi = df[df["directionality"] == "head-initial"]["dlm_normed"]
    hf = df[df["directionality"] == "head-final"]["dlm_normed"]

    t_stat, t_p = stats.ttest_ind(hi, hf, equal_var=False)
    u_stat, u_p = stats.mannwhitneyu(hi, hf, alternative="two-sided")

    pooled_std = np.sqrt((hi.std() ** 2 + hf.std() ** 2) / 2)
    cohens_d = (hi.mean() - hf.mean()) / pooled_std if pooled_std > 0 else np.nan

    # Also compare using per-language slope (true DLM-strength metric)
    hi_slope_mean = slopes_df[slopes_df["directionality"]=="head-initial"]["slope"].mean()
    hf_slope_mean = slopes_df[slopes_df["directionality"]=="head-final"]["slope"].mean()

    return {
        "metric":                        "normalised DLM score = (baseline-real)/baseline",
        "n_head_initial_sents":          int(len(hi)),
        "n_head_final_sents":            int(len(hf)),
        # Normalised scores
        "mean_dlm_normed_head_initial":  float(hi.mean()),
        "mean_dlm_normed_head_final":    float(hf.mean()),
        # Inferential tests on normalised score
        "t_stat":                        float(t_stat),
        "t_p":                           float(t_p),
        "mann_whitney_u":                float(u_stat),
        "mann_whitney_p":                float(u_p),
        "cohens_d":                      float(cohens_d) if not np.isnan(cohens_d) else np.nan,
        # Slope-based summary (the proposal's primary DLM metric)
        "mean_slope_head_initial":       float(hi_slope_mean),
        "mean_slope_head_final":         float(hf_slope_mean),
        "slope_interpretation":          (
            "slope < 1 = DLM present; lower slope = stronger DLM. "
            f"head-initial ({hi_slope_mean:.4f}) "
            + ("< " if hi_slope_mean < hf_slope_mean else "> ")
            + f"head-final ({hf_slope_mean:.4f}) => hypothesis "
            + ("SUPPORTED" if hi_slope_mean < hf_slope_mean else "NOT supported")
            + " by slope metric."
        ),
    }


def run_full_analysis(dl_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """
    Run the complete statistical analysis pipeline.

    Returns
    -------
    (slopes_df, group_results)
      slopes_df     : one row per language
      group_results : group-level comparisons
    """
    langs = sorted(dl_df["lang"].unique())
    records = []

    for lang in langs:
        sub = dl_df[dl_df["lang"] == lang]
        direction = LANG_DIRECTIONALITY.get(lang, "unknown")
        name = LANG_NAMES.get(lang, lang)
        reg  = regression_dlm(sub)
        wilc = wilcoxon_real_vs_baseline(sub)
        records.append({
            "lang":          lang,
            "language":      name,
            "directionality": direction,
            **reg,
            **wilc,
        })

    slopes_df = pd.DataFrame(records)

    group_results = {
        "slope_level":    compare_groups_by_slope(slopes_df),
        "sentence_level": compare_groups_sentence_level(dl_df, slopes_df),
    }
    return slopes_df, group_results


def print_results_table(slopes_df: pd.DataFrame, group_results: Dict):
    """Print a formatted results table with corrected interpretations."""
    print("\n" + "=" * 82)
    print("  RESULTS TABLE — Dependency Length Minimization Analysis")
    print("=" * 82)

    cols = ["language", "directionality", "n_obs",
            "mean_dl_real", "mean_dl_baseline", "dl_reduction_pct",
            "slope", "dlm_strength", "r_squared",
            "p_value_slope", "wilcoxon_p"]
    avail = [c for c in cols if c in slopes_df.columns]
    display_df = slopes_df[avail].copy()
    for col in display_df.select_dtypes(include=[float]).columns:
        display_df[col] = display_df[col].apply(
            lambda x: f"{x:.4f}" if not np.isnan(x) else "NaN")
    print(display_df.to_string(index=False))

    print()
    print("  Slope interpretation  : slope < 1 => DLM present (real DL grows")
    print("                          slower than baseline); lower = stronger DLM.")
    print("  DLM strength          : 1 - slope  (higher = more minimisation).")
    print("  Wilcoxon p < 0.05     : real DL significantly below baseline.")
    print("-" * 82)

    sl = group_results.get("slope_level", {})
    print("\n  SLOPE-LEVEL COMPARISON (primary DLM metric from proposal):")
    print(f"    Head-initial ({', '.join(sl.get('head_initial_langs',[]))}) "
          f"mean slope    : {sl.get('mean_slope_head_initial', np.nan):.4f}")
    print(f"    Head-final   ({', '.join(sl.get('head_final_langs',[]))}) "
          f"mean slope    : {sl.get('mean_slope_head_final', np.nan):.4f}")
    print(f"    Head-initial mean DLM strength : "
          f"{sl.get('mean_dlm_strength_head_initial', np.nan):.4f}")
    print(f"    Head-final   mean DLM strength : "
          f"{sl.get('mean_dlm_strength_head_final', np.nan):.4f}")
    print(f"    Note: {sl.get('note','')}")

    g = group_results.get("sentence_level", {})
    print("\n  SENTENCE-LEVEL COMPARISON (inferential, normalised DLM score):")
    print(f"    Metric: {g.get('metric','')}")
    print(f"    Mean normalised DLM — head-initial : "
          f"{g.get('mean_dlm_normed_head_initial', np.nan):.4f}")
    print(f"    Mean normalised DLM — head-final   : "
          f"{g.get('mean_dlm_normed_head_final', np.nan):.4f}")
    print(f"    t-stat : {g.get('t_stat', np.nan):.4f}  "
          f"p = {g.get('t_p', np.nan):.6f}")
    print(f"    Mann-Whitney U : {g.get('mann_whitney_u', np.nan):.1f}  "
          f"p = {g.get('mann_whitney_p', np.nan):.6f}")
    print(f"    Cohen's d : {g.get('cohens_d', np.nan):.4f}")
    print(f"\n    {g.get('slope_interpretation','')}")
    print("=" * 82)
