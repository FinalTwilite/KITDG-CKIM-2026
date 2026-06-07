"""
arfd.py
=======
Association Rule Fidelity and Discovery (ARFD) Metric

Measures how faithfully synthetic data preserves the associative
structure of real data across two scored dimensions:

    P1 — Rule Preservation Rate   (structural)
    P2 — Rule Strength Fidelity   (probabilistic)
    ARFD = P1 × P2                (composite, bounded [0,1])

And one separate observation:

    DI — Discovery Indicator      (synthetic-only HQ rules)

Theoretical grounding:
    Agrawal & Srikant (1994)  — Apriori / support-confidence framework
    Tversky (1977)            — Asymmetric set similarity
    Van Rijsbergen (1979)     — Harmonic mean (F-measure)
    Kullback & Leibler (1951) — Relative deviation

Usage:
    result = compute_arfd(df_real, df_synth)
    print(result['arfd'])        # primary score
    print(result['p1'])          # structural sub-metric
    print(result['p2'])          # fidelity sub-metric
    print(result['di'])          # discovery indicator (separate)
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from mlxtend.frequent_patterns import apriori, association_rules
    from mlxtend.preprocessing import TransactionEncoder
    _MLXTEND_AVAILABLE = True
except ImportError:
    _MLXTEND_AVAILABLE = False
    warnings.warn(
        "mlxtend not installed. "
        "Install via: pip install mlxtend",
        ImportWarning,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _mine_rules(
    df: pd.DataFrame,
    min_support: float,
    min_confidence: float,
) -> pd.DataFrame:
    """
    Mine association rules from a DataFrame using Apriori.

    All columns are treated as categorical (string-converted).
    Rules are ranked by score = support × confidence descending.

    Parameters
    ----------
    df             : input DataFrame (all columns treated as items)
    min_support    : minimum support threshold for Apriori
    min_confidence : minimum confidence threshold for rule generation

    Returns
    -------
    DataFrame with columns:
        antecedents, consequents, support, confidence, score, key
    Sorted by score descending.
    Empty DataFrame if no rules mined.
    """
    if not _MLXTEND_AVAILABLE:
        raise ImportError("mlxtend is required. pip install mlxtend")

    # Convert to transaction records
    records  = df.astype(str).values.tolist()
    te       = TransactionEncoder()
    te_array = te.fit(records).transform(records)
    df_te    = pd.DataFrame(te_array, columns=te.columns_)

    try:
        freq_items = apriori(
            df_te,
            min_support=min_support,
            use_colnames=True,
        )
        if freq_items.empty:
            return pd.DataFrame()

        rules = association_rules(
            freq_items,
            metric="confidence",
            min_threshold=min_confidence,
        )
        if rules.empty:
            return pd.DataFrame()

    except Exception as exc:
        warnings.warn(f"[ARFD] Rule mining failed: {exc}")
        return pd.DataFrame()

    # Composite score for ranking
    rules["score"] = rules["support"] * rules["confidence"]

    # Canonical identity key: (frozenset antecedents, frozenset consequents)
    rules["key"] = rules.apply(
        lambda r: (frozenset(r["antecedents"]), frozenset(r["consequents"])),
        axis=1,
    )

    return rules.sort_values("score", ascending=False).reset_index(drop=True)


def _top_k_rules(rules_df: pd.DataFrame, k: int) -> pd.DataFrame:
    """Return the top-K rules by score. Returns all if fewer than K exist."""
    if rules_df.empty:
        return rules_df
    return rules_df.head(k).copy()


def _matched_rules(
    q_real: pd.DataFrame,
    q_synth: pd.DataFrame,
) -> Tuple[List, List]:
    """
    Find exact matches between top-K real and synthetic rules.

    A match requires identical antecedents AND identical consequents
    (frozenset equality).

    Returns
    -------
    matched_real  : list of row indices in q_real that matched
    matched_synth : list of row indices in q_synth that matched
    """
    keys_real  = {row["key"]: idx for idx, row in q_real.iterrows()}
    keys_synth = {row["key"]: idx for idx, row in q_synth.iterrows()}

    common_keys  = set(keys_real.keys()) & set(keys_synth.keys())
    matched_real  = [keys_real[k]  for k in common_keys]
    matched_synth = [keys_synth[k] for k in common_keys]

    return matched_real, matched_synth


def _per_rule_fidelity(
    row_real: pd.Series,
    row_synth: pd.Series,
    eps: float = 1e-8,
) -> Tuple[float, float, float]:
    """
    Compute per-rule fidelity components for a matched pair.

    fs  = support fidelity    = max(0, 1 - |sup_r - sup_s| / sup_r)
    fc  = confidence fidelity = max(0, 1 - |conf_r - conf_s| / conf_r)
    F   = harmonic mean of fs and fc

    Parameters
    ----------
    row_real  : Series with 'support', 'confidence' from real rules
    row_synth : Series with 'support', 'confidence' from synth rules
    eps       : numerical stability constant

    Returns
    -------
    fs, fc, F — all in [0, 1]
    """
    sup_r  = row_real["support"]
    sup_s  = row_synth["support"]
    conf_r = row_real["confidence"]
    conf_s = row_synth["confidence"]

    # Relative deviation → fidelity
    fs = max(0.0, 1.0 - abs(sup_r  - sup_s)  / (sup_r  + eps))
    fc = max(0.0, 1.0 - abs(conf_r - conf_s) / (conf_r + eps))

    # Harmonic mean — penalises if either component fails
    # Van Rijsbergen (1979)
    F = (2.0 * fs * fc) / (fs + fc + eps)

    return fs, fc, F


# ---------------------------------------------------------------------------
# Main metric function
# ---------------------------------------------------------------------------

def compute_arfd(
    df_real: pd.DataFrame,
    df_synth: pd.DataFrame,
    min_support: float = 0.1,
    min_confidence: float = 0.5,
    k: int = 20,
    eps: float = 1e-8,
    verbose: bool = True,
) -> Dict:
    """
    Compute the Association Rule Fidelity and Discovery (ARFD) metric.

    Parameters
    ----------
    df_real        : real training data (DataFrame, all columns as items)
    df_synth       : synthetic data (same schema as df_real)
    min_support    : Apriori minimum support threshold
    min_confidence : Apriori minimum confidence threshold
    k              : number of top rules to compare (default 20)
    eps            : numerical stability constant
    verbose        : print diagnostic summary

    Returns
    -------
    dict with keys:
        arfd          — primary composite score [0,1]
        p1            — Rule Preservation Rate [0,1]
        p2            — Rule Strength Fidelity [0,1]
        di            — Discovery Indicator [0, inf) SEPARATE observation
        n_rules_real  — total rules mined from real data
        n_rules_synth — total rules mined from synthetic data
        n_top_real    — qualifying top-K real rules
        n_top_synth   — qualifying top-K synthetic rules
        n_matched     — rules matched between top-K sets
        n_discovered  — synthetic-only rules in top-K
        per_rule      — list of per-rule fidelity diagnostics
        k             — K value used
        min_support   — threshold used
        min_confidence— threshold used
    """

    # ── Step 1: Mine rules ────────────────────────────────────────────────
    rules_real  = _mine_rules(df_real,  min_support, min_confidence)
    rules_synth = _mine_rules(df_synth, min_support, min_confidence)

    n_rules_real  = len(rules_real)
    n_rules_synth = len(rules_synth)

    # ── Step 2: Top-K qualifying sets ────────────────────────────────────
    q_real  = _top_k_rules(rules_real,  k)
    q_synth = _top_k_rules(rules_synth, k)

    n_top_real  = len(q_real)
    n_top_synth = len(q_synth)

    # ── Step 3: Matched rule set ──────────────────────────────────────────
    if q_real.empty or q_synth.empty:
        matched_real_idx  = []
        matched_synth_idx = []
    else:
        matched_real_idx, matched_synth_idx = _matched_rules(q_real, q_synth)

    n_matched = len(matched_real_idx)

    # ── Step 4: P1 — Rule Preservation Rate ──────────────────────────────
    # Tversky (1977) — asymmetric, real is reference
    p1 = n_matched / n_top_real if n_top_real > 0 else 0.0

    # ── Step 5: P2 — Rule Strength Fidelity ──────────────────────────────
    per_rule_details = []
    F_values = []

    for r_idx, s_idx in zip(matched_real_idx, matched_synth_idx):
        row_r = q_real.loc[r_idx]
        row_s = q_synth.loc[s_idx]

        fs, fc, F = _per_rule_fidelity(row_r, row_s, eps)
        F_values.append(F)

        per_rule_details.append({
            "antecedents":        row_r["antecedents"],
            "consequents":        row_r["consequents"],
            "support_real":       round(row_r["support"],    4),
            "support_synth":      round(row_s["support"],    4),
            "confidence_real":    round(row_r["confidence"], 4),
            "confidence_synth":   round(row_s["confidence"], 4),
            "fidelity_support":   round(fs, 4),
            "fidelity_confidence":round(fc, 4),
            "fidelity_harmonic":  round(F,  4),
        })

    # P2 = mean harmonic fidelity across matched rules
    # Convention: P2 = 0 if no matches (R_common empty)
    p2 = float(np.mean(F_values)) if F_values else 0.0

    # ── Step 6: ARFD ─────────────────────────────────────────────────────
    arfd = p1 * p2

    # ── Step 7: Discovery Indicator (separate, not scored) ───────────────
    if q_real.empty or q_synth.empty:
        di_set_size = n_top_synth  # all synthetic rules are discoveries
    else:
        keys_real_set = set(q_real["key"].tolist())
        di_set_size   = sum(
            1 for k_ in q_synth["key"] if k_ not in keys_real_set
        )

    # Normalised by |Q_r| for comparability across datasets
    di = di_set_size / n_top_real if n_top_real > 0 else 0.0

    # ── Verbose diagnostic ────────────────────────────────────────────────
    if verbose:
        print("\n" + "="*55)
        print("  ARFD — Association Rule Fidelity & Discovery")
        print("="*55)
        print(f"  K (top rules)       : {k}")
        print(f"  min_support         : {min_support}")
        print(f"  min_confidence      : {min_confidence}")
        print(f"  Rules mined (real)  : {n_rules_real}")
        print(f"  Rules mined (synth) : {n_rules_synth}")
        print(f"  Top-K real          : {n_top_real}")
        print(f"  Top-K synth         : {n_top_synth}")
        print(f"  Matched rules       : {n_matched}")
        print("-"*55)
        print(f"  P1  (preservation)  : {p1:.4f}")
        print(f"  P2  (fidelity)      : {p2:.4f}")
        print(f"  ARFD                : {arfd:.4f}")
        print("-"*55)
        print(f"  DI  (discovery)*    : {di:.4f}  "
              f"({di_set_size} synthetic-only rules)")
        print("  * DI is a separate observation, not scored")
        print("="*55)

        if per_rule_details:
            print("\n  Per-rule fidelity breakdown:")
            print(f"  {'Antecedents':<30} "
                  f"{'fs':>6} {'fc':>6} {'F':>6}")
            print("  " + "-"*52)
            for d in per_rule_details:
                ant_str = str(set(d["antecedents"]))[:28]
                print(f"  {ant_str:<30} "
                      f"{d['fidelity_support']:>6.3f} "
                      f"{d['fidelity_confidence']:>6.3f} "
                      f"{d['fidelity_harmonic']:>6.3f}")

    return {
        # Primary metric
        "arfd":           round(arfd, 4),

        # Sub-metrics
        "p1":             round(p1,   4),
        "p2":             round(p2,   4),

        # Discovery indicator — separate observation
        "di":             round(di,   4),
        "n_discovered":   di_set_size,

        # Diagnostics
        "n_rules_real":   n_rules_real,
        "n_rules_synth":  n_rules_synth,
        "n_top_real":     n_top_real,
        "n_top_synth":    n_top_synth,
        "n_matched":      n_matched,
        "per_rule":       per_rule_details,

        # Parameters used
        "k":              k,
        "min_support":    min_support,
        "min_confidence": min_confidence,
    }


# ---------------------------------------------------------------------------
# Sensitivity analysis across K values
# ---------------------------------------------------------------------------

def arfd_sensitivity(
    df_real: pd.DataFrame,
    df_synth: pd.DataFrame,
    min_support: float = 0.1,
    min_confidence: float = 0.5,
    k_values: List[int] = [10, 20, 30, 50],
) -> pd.DataFrame:
    """
    Compute ARFD across multiple K values to demonstrate metric stability.

    Parameters
    ----------
    df_real        : real data
    df_synth       : synthetic data
    min_support    : Apriori minimum support
    min_confidence : Apriori minimum confidence
    k_values       : list of K values to test

    Returns
    -------
    DataFrame with columns: k, arfd, p1, p2, di, n_matched
    """
    records = []
    for k in k_values:
        result = compute_arfd(
            df_real, df_synth,
            min_support=min_support,
            min_confidence=min_confidence,
            k=k,
            verbose=False,
        )
        records.append({
            "k":         k,
            "arfd":      result["arfd"],
            "p1":        result["p1"],
            "p2":        result["p2"],
            "di":        result["di"],
            "n_matched": result["n_matched"],
        })

    df_sens = pd.DataFrame(records)

    print("\n[ARFD Sensitivity across K]")
    print(df_sens.to_string(index=False))
    print(f"\nARFD std across K values: {df_sens['arfd'].std():.4f}")
    print("(Low std confirms metric stability)")

    return df_sens
