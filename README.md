# Dependency Length Minimization (DLM) Analysis
### Cross-linguistic study of head directionality and dependency length

## Research Question
Does consistent branching direction (head-initial vs. head-final) lead to shorter dependency lengths compared to random controls?

**Hypothesis:** Head-initial languages exhibit stronger DLM than head-final languages.

---

## Project Structure
```
dlm_project/
├── main.py                    # Orchestration script
├── requirements.txt
├── src/
│   ├── download_treebanks.py  # Phase 1: Data loading & parsing
│   ├── compute_dl.py          # Phase 2: DL computation + baselines
│   ├── analyze_stats.py       # Phase 3: Regression, t-tests
│   └── plot_results.py        # Phase 4: All visualizations
├── data/                      # Treebank CoNLL-U files (auto-downloaded or manual)
└── results/
    ├── csv/                   # sentence_stats.csv, dl_real_baseline.csv, slopes.csv
    └── plots/                 # All PNG visualizations
```

---

## Installation
```bash
pip install -r requirements.txt
```

---

## Getting Real Treebank Data (Recommended)

GitHub raw URLs are sometimes blocked. Download manually from:

| Language | Treebank | URL |
|----------|----------|-----|
| English  | UD_English-PUD | https://github.com/UniversalDependencies/UD_English-PUD |
| Italian  | UD_Italian-ISDT | https://github.com/UniversalDependencies/UD_Italian-ISDT |
| Japanese | UD_Japanese-GSD | https://github.com/UniversalDependencies/UD_Japanese-GSD |
| Hindi    | UD_Hindi-HDTB | https://github.com/UniversalDependencies/UD_Hindi-HDTB |

Place `.conllu` files in `./data/` as:
```
data/en.conllu
data/it.conllu
data/ja.conllu
data/hi.conllu
```

---

## Usage

### Quick demo (synthetic data, ~15 seconds)
```bash
python main.py --synthetic --max_sents 300 --n_baselines 100
```

### Full run with real data (1000 sents × 1000 baselines, ~20 min)
```bash
python main.py --langs en it ja hi --max_sents 1000 --n_baselines 1000
```

### Fast test with real data
```bash
python main.py --langs en it ja hi --max_sents 200 --n_baselines 100 --demo
```

---

## Methods Summary

**Dependency Length:** `Avg_DL = (1/N) Σ |pos(head) - pos(dep)|`

**Baseline:** For each sentence, generate N random trees by shuffling child order while preserving head directionality (left-branching for head-final, right-branching for head-initial).

**DLM Strength:** OLS slope of `dl_real ~ dl_baseline_mean`. Negative slope = real DL below baseline = DLM present.

**Inference:** Wilcoxon signed-rank per language + t-test/Mann-Whitney between groups.

---

## Expected Results

| Language | Directionality | Avg DL Real | Avg DL Baseline | DLM Slope | p-value |
|----------|---------------|-------------|-----------------|-----------|---------|
| English  | head-initial  | ~2.5        | ~3.2            | ~−0.15    | <0.05   |
| Italian  | head-initial  | ~2.7        | ~3.4            | ~−0.13    | <0.05   |
| Japanese | head-final    | ~3.8        | ~4.2            | ~−0.08    | <0.05   |
| Hindi    | head-final    | ~4.0        | ~4.5            | ~−0.06    | <0.05   |

Group comparison (head-initial vs. head-final): expected p < 0.05

---

## Outputs

- `results/csv/sentence_stats.csv` — Per-sentence token/dependency counts
- `results/csv/dl_real_baseline.csv` — Real DL + baseline stats per sentence  
- `results/csv/slopes.csv` — Per-language regression results
- `results/plots/violin_dl_real_vs_baseline.png`
- `results/plots/bar_dlm_slopes.png`
- `results/plots/scatter_real_vs_baseline.png`
- `results/plots/boxplot_dlm_score.png`

---

## Reproducibility
All random operations use `seed=42`. Results are fully reproducible given the same input data.
