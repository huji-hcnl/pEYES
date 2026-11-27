"""
Machinery shared by lund2013_report_data.py and hfc_report_data.py: two detector "arms" compared through the
article's own `analysis/statistics/` functions, effect sizes with Cohen's benchmark categories, and the flip /
category-shift / sign-change flags the HTML report summarizes.

Arms (see lund2013_helpers.py): "pub" = published-equivalent (the article), "new" = all still-deferred Phase E
fixes merged (the corrected code). Flags are computed pub -> new.

Effect sizes (one per test family, each with the benchmark set the report cites):
    Friedman         Kendall's W = Q / (N (k - 1))       benchmarks 0.1 / 0.3 / 0.5  (N complete blocks, k groups)
    Kruskal-Wallis   eta^2_H = (H - k + 1) / (n - k)     benchmarks 0.01 / 0.06 / 0.14 (Tomczak & Tomczak, 2014)
    Wilcoxon (1-sided) matched-pairs rank-biserial r     benchmarks 0.1 / 0.3 / 0.5  (signed: + = onset > offset)
    proportions      Cohen's h between two rates         benchmarks 0.2 / 0.5 / 0.8
    means            Cohen's d, pooled SD                benchmarks 0.2 / 0.5 / 0.8
"""
import glob
import os
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scikit_posthocs as sp
import scipy.stats as st

import peyes
import analysis.utils as u

ALPHA, MARGINAL_ALPHA = 0.05, 0.075
ARMS = ("pub", "new")
PUB_ONLY_KEYS = ("idt_pub", "idvt_pub")     # PUB-arm columns that live in the second frozen directory
PUB_MAIN_KEYS = ("ivt", "ivvt", "engbert", "nh", "remodnav")    # PUB-arm columns that live in the first frozen directory
_BASE_DETECTORS = ("ivt", "ivvt", "idt", "idvt", "engbert", "nh", "remodnav")
NEW_KEYS = tuple(f"{d}_new" for d in _BASE_DETECTORS)
_DETECTOR_COLUMNS = frozenset(_BASE_DETECTORS) | frozenset(NEW_KEYS) | frozenset(PUB_ONLY_KEYS)

_THRESHOLDS = {
    "W": (0.1, 0.3, 0.5), "r": (0.1, 0.3, 0.5), "d": (0.2, 0.5, 0.8), "h": (0.2, 0.5, 0.8), "eta2": (0.01, 0.06, 0.14),
}
_CATEGORIES = ("negligible", "small", "medium", "large")
EFFECT_NAMES = {
    "W": "Kendall's W", "r": "rank-biserial r", "d": "Cohen's d", "h": "Cohen's h", "eta2": "eta squared (H)",
}


def canon(name: str) -> str:
    """ Detector name without its arm suffix ("idt_pub" / "engbert_new" -> "idt" / "engbert"). """
    for suffix in ("_pub", "_new"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def effect_category(value: float, kind: str) -> Optional[str]:
    if value is None or not np.isfinite(value):
        return None
    small, medium, large = _THRESHOLDS[kind]
    magnitude = abs(value)
    return _CATEGORIES[int(magnitude >= small) + int(magnitude >= medium) + int(magnitude >= large)]


def significance_symbol(p: float) -> str:
    """ The article's own notation (appendix legends): dagger p<0.075, * <0.05, ** <0.01, *** <0.001. """
    if p is None or not np.isfinite(p):
        return "n/a"
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < ALPHA:
        return "*"
    if p < MARGINAL_ALPHA:
        return "†"
    return "n.s."


def cohens_h(p1: float, p2: float) -> float:
    """ Cohen's h for two proportions in [0, 1] (signed: p2 relative to p1). """
    return float(2 * np.arcsin(np.sqrt(p2)) - 2 * np.arcsin(np.sqrt(p1)))


def cohens_d(mean1: float, sd1: float, n1: float, mean2: float, sd2: float, n2: float) -> float:
    """ Cohen's d with pooled SD (signed: group 2 relative to group 1). NaN when a pooled SD is unavailable. """
    if any(v is None or not np.isfinite(v) for v in (mean1, sd1, n1, mean2, sd2, n2)) or n1 + n2 <= 2:
        return float("nan")
    pooled = np.sqrt(((n1 - 1) * sd1 ** 2 + (n2 - 1) * sd2 ** 2) / (n1 + n2 - 2))
    return float((mean2 - mean1) / pooled) if pooled > 0 else float("nan")


########################################################################################################################
# frames: merging the PUB arm's second output directory, and restricting to one arm at a time
########################################################################################################################

def column_source(labeler: str) -> str:
    """ Where a labeler's pipeline output lives: "frozen_pub", "frozen_main" (PUB-arm detectors) or "v1" (NEW arm, raters). """
    if labeler in PUB_ONLY_KEYS:
        return "frozen_pub"
    return "frozen_main" if labeler in PUB_MAIN_KEYS else "v1"


def _take(frame: pd.DataFrame, keep: Callable[[str], bool]) -> pd.DataFrame:
    return frame.loc[:, [keep(pred) for pred in frame.columns.get_level_values(u.PRED_STR)]]


def _pipeline_order(head: pd.DataFrame, v1: pd.DataFrame) -> pd.DataFrame:
    """ `head`'s columns in the order the single article run wrote them: the v1 columns as they are, each published
    detector right before its `_new` counterpart. Unstacking a matrix follows column order, so this keeps the
    recordings' order (and with it every downstream frame) as it was. """
    names = list(head.columns.names)
    pred_level = names.index(u.PRED_STR)
    position = {column: i for i, column in enumerate(v1.columns)}

    def key(column: tuple) -> float:
        if column in position:
            return position[column]
        partner = list(column)
        partner[pred_level] = f"{column[pred_level]}_new"
        return position[tuple(partner)] - 0.5

    return head.iloc[:, np.argsort([key(c) for c in head.columns], kind="stable")]


def merge_pub_arm(v1: pd.DataFrame, frozen_main: pd.DataFrame, frozen_pub: pd.DataFrame) -> pd.DataFrame:
    """ One labeler-columned frame: the NEW-arm detectors (`*_new`) and the human raters from the v1 run, the PUB-arm
    `PUB_MAIN_KEYS` from the first frozen cache and `PUB_ONLY_KEYS` from the second. Never takes a HEAD-era `idt`/`idvt`
    or a drop-in `*_new` column from a frozen cache; raises if an expected column is missing or taken twice. """
    parts = {
        "v1": _take(v1, lambda pred: pred in NEW_KEYS or pred not in _DETECTOR_COLUMNS),
        "frozen_main": _take(frozen_main, lambda pred: pred in PUB_MAIN_KEYS),
        "frozen_pub": _take(frozen_pub, lambda pred: pred in PUB_ONLY_KEYS),
    }
    expected = {"v1": set(NEW_KEYS), "frozen_main": set(PUB_MAIN_KEYS), "frozen_pub": set(PUB_ONLY_KEYS)}
    seen: set = set()
    for name, part in parts.items():
        preds = set(part.columns.get_level_values(u.PRED_STR))
        if not expected[name] <= preds:
            raise ValueError(f"{name}: missing detector columns {sorted(expected[name] - preds)}")
        if seen & preds:
            raise ValueError(f"{name}: columns {sorted(seen & preds)} already taken from another source")
        seen |= preds
    head = pd.concat([parts["v1"], parts["frozen_main"]], axis=1)
    merged = pd.concat([_pipeline_order(head, parts["v1"]), parts["frozen_pub"]], axis=1)
    if not merged.columns.is_unique:
        raise ValueError("merged frame has duplicated columns")
    return merged


def refuse_populated_dir(directory: str) -> None:
    """ `full_pipeline` reuses any pickle it finds in its output directory, so a run into a populated one would silently
    mix old and new results. """
    found = [p for p in glob.glob(os.path.join(directory, "**", "*.pkl"), recursive=True)
             if not os.path.basename(p).startswith("report_bundle")]
    if found:
        raise SystemExit(f"Refusing to run: {directory} already holds pipeline pickles (e.g. {found[0]})")


def restrict(df: pd.DataFrame, pred_keys: Sequence[str], gt_cols: Sequence[str]) -> pd.DataFrame:
    """ One arm's view of a labeler-columned frame: only `pred_keys` (+ the human annotators in `gt_cols`, which the
    article's statistics functions expect present and drop themselves) as predictors, and only `gt_cols` as GT.
    Prevents the arms from being pooled into one 14-group test - and, for HFC, mirrors the notebooks' explicit
    removal of the 10 annotators that are neither RA nor MN. """
    cols = df.columns
    keep = cols.get_level_values(u.PRED_STR).isin(list(pred_keys) + list(gt_cols)) & \
        cols.get_level_values(u.GT_STR).isin(list(gt_cols))
    return df.loc[:, keep]


def metric_matrix(sub: pd.DataFrame, gt: str, metric: str, gt_cols: Sequence[str]) -> pd.DataFrame:
    """ trials x detectors matrix for one (metric, GT) exactly as `_statistical_analysis` builds it (sub's index is
    a single level of metric names; columns are (trial, gt, pred)). """
    series = sub.xs(gt, level=u.GT_STR, axis=1).loc[metric]
    matrix = series.unstack()
    return matrix.drop(columns=[c for c in gt_cols if c in matrix.columns]).astype(float)


########################################################################################################################
# test families
########################################################################################################################

def canon_frame(df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """ A detector-by-detector frame relabeled with canonical detector names (arm suffixes dropped). """
    return None if df is None else df.rename(index=canon, columns=canon)


def pooled_mean_ranks(matrix: pd.DataFrame) -> Dict[str, float]:
    """ Mean rank of each detector when every value of every detector is ranked jointly (ties averaged), NaN left out:
    what `scikit_posthocs.posthoc_nemenyi`, which treats the detectors as independent groups, compares. The block-aware
    test instead ranks the detectors within each recording. """
    values = matrix.to_numpy(dtype=float)
    present = ~np.isnan(values)
    ranks = np.full(values.shape, np.nan)
    ranks[present] = st.rankdata(values[present], method="average")
    return {canon(c): float(m) for c, m in zip(matrix.columns, np.nanmean(ranks, axis=0))}


def friedman_arm_result(matrix: pd.DataFrame, q: float, p: float, article_posthoc: Optional[pd.DataFrame] = None,
                        block_posthoc: Optional[pd.DataFrame] = None) -> dict:
    """ Kendall's W and mean ranks from the same trials x detectors matrix the article's Friedman test ran on, plus that
    matrix itself (complete recordings only, canonical detector names) and two post-hoc p-value matrices: the article's own
    (scikit_posthocs.posthoc_nemenyi, which treats the detectors as independent groups) and the block-aware Nemenyi
    test for Friedman designs (posthoc_nemenyi_friedman, within-recording ranks - the test the article's text describes).
    `pooled_ranks` are the mean ranks behind the first of these two (all values ranked jointly, incomplete recordings
    included, as the article's call sees them). `block_posthoc` is the block-aware matrix the article's own statistics
    machinery returns when run with the replacement post-hoc test (posthoc_corrected.py); it is checked against a direct
    call of `posthoc_nemenyi_friedman` on the complete recordings (`block_check`, the largest absolute difference). """
    complete = matrix.dropna()
    n_blocks, k = len(complete), matrix.shape[1]
    q_check = st.friedmanchisquare(*[complete[c].values for c in complete.columns]).statistic if n_blocks > 1 else np.nan
    w = q / (n_blocks * (k - 1)) if n_blocks > 0 and k > 1 else float("nan")
    values = complete.copy()
    values.columns = [canon(c) for c in values.columns]
    direct = None
    if n_blocks > 1:
        # .to_numpy(): constructing a DataFrame from a labelled DataFrame would re-align (all NaN), not relabel
        direct = pd.DataFrame(
            sp.posthoc_nemenyi_friedman(values.values).to_numpy(), index=values.columns, columns=values.columns)
    block_aware = canon_frame(block_posthoc) if block_posthoc is not None else direct
    block_check = (float(np.abs(block_aware.loc[direct.index, direct.columns].to_numpy() - direct.to_numpy()).max())
                   if block_aware is not None and direct is not None else float("nan"))
    return {
        "stat": float(q), "p": float(p), "n": int(n_blocks), "k": int(k),
        "effect": float(w), "effect_kind": "W", "category": effect_category(w, "W"),
        "mean_ranks": values.rank(axis=1).mean().to_dict() if n_blocks else {},
        "matches_recomputation": bool(np.isclose(q, q_check, rtol=1e-9)) if np.isfinite(q_check) else None,
        "matrix": values, "posthoc_article": canon_frame(article_posthoc), "posthoc_block": block_aware,
        "block_check": block_check, "pooled_ranks": pooled_mean_ranks(matrix), "n_incomplete": int(len(matrix) - n_blocks),
        "group_sizes": {canon(c): int(n) for c, n in matrix.notna().sum().items()},
    }


def kruskal_arm_result(h: float, p: float, ns: pd.Series, article_posthoc: Optional[pd.DataFrame] = None) -> dict:
    """ eta^2_H = (H - k + 1) / (n - k) from the per-detector observation counts the article's test ran on. """
    n = int(ns.sum())
    k = int((ns > 0).sum())
    eta2 = (h - k + 1) / (n - k) if n > k else float("nan")
    return {
        "stat": float(h), "p": float(p), "n": n, "k": k,
        "effect": float(eta2), "effect_kind": "eta2", "category": effect_category(eta2, "eta2"),
        "group_sizes": ns.to_dict(), "posthoc_article": canon_frame(article_posthoc),
    }


def wilcoxon_arm_result(diffs: pd.Series, alternative: str, onset: pd.Series, offset: pd.Series) -> dict:
    """ One-sided Wilcoxon signed-rank on onset-minus-offset d' differences, `zero_method="pratt"` exactly as in
    fig6-onset_offset_comparison.ipynb (direct scipy call, not analysis/statistics/'s wrapper). """
    n_nan = int(diffs.isna().sum())
    d = diffs.dropna().values
    w, p = st.wilcoxon(d, alternative=alternative, zero_method="pratt")
    ranks = st.rankdata(np.abs(d))
    t_plus, t_minus = float(ranks[d > 0].sum()), float(ranks[d < 0].sum())
    r = (t_plus - t_minus) / (t_plus + t_minus) if (t_plus + t_minus) > 0 else float("nan")
    return {
        "stat": float(w), "p": float(p), "n": int(len(d)), "k": 2, "n_nan_dropped": n_nan,
        "n_zero": int((d == 0).sum()), "t_plus": t_plus, "t_minus": t_minus,
        "effect": float(r), "effect_kind": "r", "category": effect_category(r, "r"),
        "median_onset": float(onset.median()), "median_offset": float(offset.median()),
        "mean_diff": float(np.mean(d)),
        "stat_matches_t_plus": bool(np.isclose(w, t_plus)),
    }


########################################################################################################################
# alignment metrics (Table 4 / Appendix J1) - verbatim from fig3-temporal_alignment.ipynb / hfc temporal_alignment
########################################################################################################################

def threshold_time_diffs(time_diffs: pd.DataFrame, max_abs: int = 20) -> pd.DataFrame:
    """ Only matches within +-`max_abs` samples count as "hits" (MATCHING_THRESHOLD = 20 in both notebooks). """
    return time_diffs.map(lambda vals: np.fromiter(filter(lambda v: abs(v) <= max_abs, vals), dtype=int))


def _count_events(csdt: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
    num_events = csdt.loc[(slice(None), ['P', 'PP'], 0)]      # keep only the positive counts
    num_events = num_events.droplevel(peyes.constants.THRESHOLD_STR)
    num_events = num_events.stack([u.GT_STR, u.PRED_STR], future_stack=True).sum(axis=1)
    num_events = num_events.reorder_levels(
        [u.GT_STR, u.PRED_STR, peyes.constants.METRIC_STR, peyes.constants.CHANNEL_TYPE_STR]
    ).sort_index()
    return (
        num_events.xs('P', level=peyes.constants.METRIC_STR).rename('num_gt'),
        num_events.xs('PP', level=peyes.constants.METRIC_STR).rename('num_pred'),
    )


def alignment_metrics(thresholded_td: pd.DataFrame, csdt: pd.DataFrame) -> pd.DataFrame:
    """ Hit-rate / PPV / f1 / RTO / RTD per (channel, GT, PRED); `calculate_alignment_metrics` of the notebooks, with
    `_calc_num_events` fed the already-loaded channel-SDT frame. """
    num_gt_events, num_pred_events = _count_events(csdt)
    aggregate_td = thresholded_td.unstack(0).unstack(0).apply(np.hstack, axis=1).apply(
        lambda vals: vals[~np.isnan(vals)]
    ).rename("time_diffs")
    aggregate_td = aggregate_td.reindex(u.sort_labelers(aggregate_td.index.get_level_values(u.PRED_STR)), level=u.PRED_STR)
    num_matches = aggregate_td.apply(len).rename('num_matches')
    hit_rate = (num_matches / num_gt_events).rename('hit_rate')
    ppv = (num_matches / num_pred_events).rename('ppv')
    f1 = (2 * (hit_rate * ppv) / (hit_rate + ppv)).rename('f1')
    rto = aggregate_td.apply(np.mean).rename('RTO')
    rtd = aggregate_td.apply(np.std).rename('RTD')
    alignment = pd.concat([num_gt_events, num_pred_events, num_matches, hit_rate, ppv, f1, rto, rtd], axis=1).unstack(
        [u.GT_STR, u.PRED_STR]).stack(0, future_stack=True)
    alignment.index.names = [peyes.constants.CHANNEL_TYPE_STR, peyes.constants.METRIC_STR]
    alignment.columns.names = [u.GT_STR, u.PRED_STR]
    return alignment


def alignment_cell(alignment: pd.DataFrame, channel: str, gt: str, pred: str) -> Dict[str, float]:
    cell = {}
    for metric in ("num_gt", "num_pred", "num_matches", "hit_rate", "ppv", "f1", "RTO", "RTD"):
        try:
            cell[metric] = float(alignment.loc[(channel, metric), (gt, pred)])
        except KeyError:
            cell[metric] = float("nan")
    return cell


########################################################################################################################
# arm comparison flags
########################################################################################################################

def compare_arms(arms: Dict[str, dict], base: str = "pub", other: str = "new") -> dict:
    """ Flags for one omnibus row, base -> other: crossing of alpha=0.05, change of the article's significance symbol,
    Cohen-benchmark category shift of the effect size, and (signed effects only) a sign change. """
    a, b = arms.get(base), arms.get(other)
    if not a or not b:
        return {"sig_flip": None, "level_change": None, "category_shift": None, "sign_change": False, "meaningful": False}
    sig_a, sig_b = a["p"] < ALPHA, b["p"] < ALPHA
    sig_flip = None if sig_a == sig_b else ("sig -> n.s." if sig_a else "n.s. -> sig")
    sym_a, sym_b = significance_symbol(a["p"]), significance_symbol(b["p"])
    cat_a, cat_b = a.get("category"), b.get("category")
    category_shift = None if (cat_a == cat_b or cat_a is None or cat_b is None) else (cat_a, cat_b)
    signed = a.get("effect_kind") == "r"
    sign_change = bool(signed and np.isfinite(a["effect"]) and np.isfinite(b["effect"])
                       and np.sign(a["effect"]) != np.sign(b["effect"]) and a["effect"] != 0 and b["effect"] != 0)
    return {
        "sig_flip": sig_flip,
        "level_change": None if sym_a == sym_b else (sym_a, sym_b),
        "category_shift": category_shift,
        "sign_change": sign_change,
        "meaningful": bool(sig_flip or category_shift or sign_change),
    }


def make_row(dataset: str, item: str, test: str, measure_key: str, measure: str, gt: str,
             arms: Dict[str, dict], published: Optional[float] = None, **extra) -> dict:
    row = {
        "dataset": dataset, "item": item, "test": test, "measure_key": measure_key, "measure": measure, "gt": gt,
        "published": published, "arms": arms, **extra,
    }
    row["flags"] = compare_arms(arms)
    return row


def reproduces_published(computed: float, published: float, decimals: int = 1) -> bool:
    """ True when `computed` rounds to the printed value (the article prints these to `decimals` places). """
    return bool(np.isfinite(computed) and np.isclose(round(computed, decimals), published, atol=10 ** -(decimals + 3)))
