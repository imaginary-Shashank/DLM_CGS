"""
compute_dl.py
─────────────
Core functions for dependency length (DL) computation and
random-baseline generation.

    Avg_DL = (1/N) * sum(|pos(head) - pos(dep)|)
    N = number of non-root dependency arcs

Compatible with Python 3.7+ and Jupyter notebooks.
"""
from __future__ import annotations

import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm
import conllu

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

LANG_DIRECTIONALITY = {
    "en": "head-initial",
    "it": "head-initial",
    "ja": "head-final",
    "hi": "head-final",
}


def filter_valid_tokens(sentence) -> List:
    """Return only tokens with integer id and integer head >= 0."""
    valid = []
    for tok in sentence:
        try:
            int(tok["id"])
            head = int(tok["head"])
        except (ValueError, TypeError):
            continue
        if head >= 0:
            valid.append(tok)
    return valid


def compute_avg_dl(sentence) -> Optional[float]:
    """
    Compute average dependency length for one sentence.

    DL_i = |pos(head_i) - pos(dep_i)|  for each non-root arc i
    Avg_DL = mean(DL_i)

    Returns None if sentence has no non-root arcs.

    Example
    -------
    Sentence: "The cat sat"
      Token 1 (The)  -> head 2 : DL = |2-1| = 1
      Token 2 (cat)  -> head 3 : DL = |3-2| = 1
      Token 3 (sat)  -> head 0 : root, skipped
      Avg_DL = (1 + 1) / 2 = 1.0
    """
    tokens = filter_valid_tokens(sentence)
    dls = []
    for tok in tokens:
        dep_pos = int(tok["id"])
        head_pos = int(tok["head"])
        if head_pos == 0:
            continue
        dls.append(abs(head_pos - dep_pos))
    return float(np.mean(dls)) if dls else None


def compute_dl_vector(sentence) -> np.ndarray:
    """Return array of per-arc DLs (excluding root arcs)."""
    tokens = filter_valid_tokens(sentence)
    dls = [abs(int(t["head"]) - int(t["id"]))
           for t in tokens if int(t["head"]) != 0]
    return np.array(dls, dtype=float)


def _tree_structure(sentence) -> Tuple[Optional[int], Dict[int, List[int]]]:
    """Extract root id and children dict {head_id: [child_ids]}."""
    tokens = filter_valid_tokens(sentence)
    root_id = None
    children: Dict[int, List[int]] = {}
    for tok in tokens:
        tid = int(tok["id"])
        hid = int(tok["head"])
        if hid == 0:
            root_id = tid
        else:
            children.setdefault(hid, []).append(tid)
    return root_id, children


def _generate_one_baseline(sentence, directionality: str,
                            rng: random.Random) -> Optional[float]:
    """
    Generate ONE random baseline DL for a sentence.

    Strategy:
    1. Extract tree structure (parent-child relationships).
    2. For each head, shuffle sibling ORDER randomly.
    3. Re-assign linear positions via DFS, placing children on the
       canonical side (left for head-final, right for head-initial).
    4. Compute avg DL on the new linear ordering.

    This preserves topology and directionality, randomises sibling order.
    """
    tokens = filter_valid_tokens(sentence)
    if not tokens:
        return None

    root_id, children = _tree_structure(sentence)
    if root_id is None:
        return None

    new_pos: Dict[int, int] = {}
    counter = [1]

    def dfs(node_id: int):
        kids = children.get(node_id, [])
        rng.shuffle(kids)
        if directionality == "head-final":
            for kid in kids:
                dfs(kid)
            new_pos[node_id] = counter[0]
            counter[0] += 1
        else:
            new_pos[node_id] = counter[0]
            counter[0] += 1
            for kid in kids:
                dfs(kid)

    dfs(root_id)

    for tok in tokens:
        tid = int(tok["id"])
        if tid not in new_pos:
            new_pos[tid] = counter[0]
            counter[0] += 1

    dls = []
    for tok in tokens:
        dep_id = int(tok["id"])
        head_id = int(tok["head"])
        if head_id == 0:
            continue
        dep_pos = new_pos.get(dep_id)
        head_pos = new_pos.get(head_id)
        if dep_pos is not None and head_pos is not None:
            dls.append(abs(head_pos - dep_pos))

    return float(np.mean(dls)) if dls else None


def generate_baselines(sentence, directionality: str,
                       n_baselines: int = 1000,
                       seed: int = SEED) -> np.ndarray:
    """
    Generate *n_baselines* random baseline DL values for one sentence.

    Parameters
    ----------
    sentence       : conllu.TokenList
    directionality : 'head-initial' or 'head-final'
    n_baselines    : number of random permutations
    seed           : random seed for reproducibility

    Returns
    -------
    numpy array of baseline DL values (may contain NaNs)
    """
    rng = random.Random(seed)
    values = []
    for _ in range(n_baselines):
        v = _generate_one_baseline(sentence, directionality, rng)
        values.append(v if v is not None else np.nan)
    return np.array(values, dtype=float)


def compute_dl_dataframe(lang_sentences: Dict,
                         n_baselines: int = 1000,
                         max_sents: Optional[int] = None) -> pd.DataFrame:
    """
    Compute real DL and baseline statistics for all sentences/languages.

    Returns DataFrame with columns:
        lang, directionality, sent_id, n_tokens, n_deps,
        dl_real, dl_baseline_mean, dl_baseline_std,
        dl_baseline_min, dl_baseline_max
    """
    rows = []

    for lang_code, sentences in lang_sentences.items():
        directionality = LANG_DIRECTIONALITY.get(lang_code, "unknown")
        sents_to_use = sentences[:max_sents] if max_sents else sentences

        print(f"\n  [{lang_code} / {directionality}] "
              f"Processing {len(sents_to_use):,} sentences "
              f"x {n_baselines} baselines ...")

        for idx, sent in enumerate(tqdm(sents_to_use, leave=False)):
            tokens = filter_valid_tokens(sent)
            n_tokens = len(tokens)
            deps = [t for t in tokens if int(t["head"]) != 0]
            n_deps = len(deps)

            dl_real = compute_avg_dl(sent)
            if dl_real is None:
                continue

            baselines = generate_baselines(sent, directionality, n_baselines)
            bl_valid = baselines[~np.isnan(baselines)]

            sent_id = sent.metadata.get("sent_id", f"{lang_code}-{idx}")

            rows.append({
                "lang": lang_code,
                "directionality": directionality,
                "sent_id": sent_id,
                "n_tokens": n_tokens,
                "n_deps": n_deps,
                "dl_real": round(dl_real, 6),
                "dl_baseline_mean": round(float(np.mean(bl_valid)), 6) if len(bl_valid) else np.nan,
                "dl_baseline_std": round(float(np.std(bl_valid)), 6) if len(bl_valid) else np.nan,
                "dl_baseline_min": round(float(np.min(bl_valid)), 6) if len(bl_valid) else np.nan,
                "dl_baseline_max": round(float(np.max(bl_valid)), 6) if len(bl_valid) else np.nan,
            })

    return pd.DataFrame(rows)


def self_test():
    """Verify compute_avg_dl on a hand-crafted example."""
    raw = "1\tThe\tthe\tDET\t_\t_\t2\tdet\t_\t_\n2\tcat\tcat\tNOUN\t_\t_\t3\tnsubj\t_\t_\n3\tsat\tsit\tVERB\t_\t_\t0\troot\t_\t_"
    sents = conllu.parse(raw)
    dl = compute_avg_dl(sents[0])
    assert abs(dl - 1.0) < 1e-9, f"Expected 1.0, got {dl}"
    bl = generate_baselines(sents[0], "head-initial", n_baselines=50, seed=42)
    assert len(bl) == 50
    print(f"  Self-test passed. Example DL={dl:.2f}, baseline mean={np.nanmean(bl):.2f}")


if __name__ == "__main__":
    self_test()
