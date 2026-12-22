"""
Pairwise post-hoc analysis for the merged-fix comparison, on top of the omnibus rows the report-data scripts build.

Two procedures follow every Friedman test in this module. "article" is what the article's code ran:
`scikit_posthocs.posthoc_nemenyi`, Nemenyi's test for Kruskal-Wallis designs, which ranks all observations jointly and
treats the detectors as independent groups. "block" is the test for a Friedman design, which the article's text says it
used: `posthoc_nemenyi_friedman`, detectors ranked within each recording (see posthoc_corrected.py, Phase E item A-17).
The block-aware test is the correct one and the primary procedure of every result below; the article's is kept for
comparison. Kruskal-Wallis tests are followed by Dunn's test, which is correct as it stands.

1. `validate_printed`: which procedure produced the article's printed pairwise tables (Appendices D3-H4, I3-I6, K4-K5).
2. `procedure_contrast`: the two procedures cell by cell on every Friedman test, per arm: significance changes, marker
   tier changes, and pairs whose order (A ahead of B) reverses between the pooled ranks the article's test compares and
   the within-recording ranks of the block-aware test. Includes a tie-corrected block-aware variant as a sensitivity check.
3. `engbert_analysis`: whether Engbert is really overtaken. For every Friedman test and arm, which detectors
   significantly outperform Engbert (so the article's claim "matched or outperformed all other detectors" holds when
   the list is empty), under both procedures. For the tests whose top-ranked detector changes, the top-two pair is also
   tested directly: paired Wilcoxon signed-rank on the per-recording scores plus the exact distribution-free
   (Hodges-Lehmann) interval of the paired median difference, which also gives the smallest symmetric margin within which
   the two detectors could be called equivalent (a 90% interval inside +-margin is a two one-sided tests equivalence
   conclusion at that margin). Non-significance alone is not equivalence.
4. `pairwise_flips`: every pairwise cell (Nemenyi after Friedman, Dunn after Kruskal-Wallis) that changes significance,
   or reverses direction, between the published-equivalent and the corrected detectors.
5. `independent_*` and `verify_matrices`: from-scratch implementations of both Nemenyi variants (own ranks, and the
   studentized range by direct integration), checked against the library on every test of both datasets.
"""
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.stats as st
from scipy import integrate

from analysis.v1_audit.builders import report_common as rc
from analysis.v1_audit.builders.published_posthoc import PRINTED_POSTHOC

ALPHA = 0.05
MARGINAL_ALPHA = 0.075           # the article's own "marginal" tier (marker: dagger)
REFERENCE_MARGIN_SD = 0.5        # Cohen's "medium" difference, in SDs of the per-recording scores; a convention, not a finding
ENGBERT = "engbert"
DETECTORS = ["ivt", "ivvt", "idt", "idvt", "engbert", "nh", "remodnav"]
PROCEDURES = {"block": "posthoc_block", "article": "posthoc_article"}          # correct first
RANK_KEYS = {"block": "mean_ranks", "article": "pooled_ranks"}                  # the ranks each procedure compares


def _ranks(res: dict, procedure: str) -> Dict[str, float]:
    return res[RANK_KEYS[procedure]]


########################################################################################################################
# exact Hodges-Lehmann interval and small helpers
########################################################################################################################

def _signed_rank_cdf(n: int) -> np.ndarray:
    """ P(T+ <= s) for s = 0..n(n+1)/2 under the sign-rank null (exact, by dynamic programming). """
    counts = np.zeros(n * (n + 1) // 2 + 1)
    counts[0] = 1.0
    for rank in range(1, n + 1):
        counts[rank:] = counts[rank:] + counts[:-rank].copy()
    return np.cumsum(counts) / 2.0 ** n


def hodges_lehmann(d: Sequence[float], confidence: float) -> Tuple[float, float, float]:
    """ Pseudo-median of paired differences and its exact distribution-free two-sided interval: the set of shifts the
    two-sided signed-rank test at level 1 - `confidence` does not reject, i.e. the [c+1, M-c]-th order statistics of the
    M = n(n+1)/2 Walsh averages, c the largest value with P(T+ <= c) <= alpha/2. """
    d = np.asarray(d, dtype=float)
    n = len(d)
    walsh = np.sort(np.array([(d[i] + d[j]) / 2.0 for i in range(n) for j in range(i, n)]))
    m = len(walsh)
    admissible = np.flatnonzero(_signed_rank_cdf(n) <= (1.0 - confidence) / 2.0)
    c = int(admissible.max()) if len(admissible) else -1
    if c < 0:
        return float(np.median(walsh)), float(walsh[0]), float(walsh[-1])
    return float(np.median(walsh)), float(walsh[c]), float(walsh[m - 1 - c])


def holm(pvalues: Sequence[float]) -> List[float]:
    """ Holm-adjusted p-values, in the input order. """
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted.tolist()


def _leader(ranks: Dict[str, float]) -> str:
    return max(ranks, key=ranks.get)


def _matrix_p(res: dict, procedure: str, a: str, b: str) -> float:
    frame = res.get(PROCEDURES[procedure])
    return float(frame.loc[a, b]) if frame is not None else float("nan")


def marker(p: float) -> str:
    """ The article's significance marker for a p-value (appendix legends). """
    return rc.significance_symbol(p)


########################################################################################################################
# from-scratch implementations of both Nemenyi variants
########################################################################################################################

def range_sf(w: float, k: int) -> float:
    """ P(range of k iid standard normals >= w): the studentized range with infinite degrees of freedom, by direct
    integration of its density (independent of scipy's `studentized_range`). """
    density = lambda x: k * st.norm.pdf(x) * (st.norm.cdf(x + w) - st.norm.cdf(x)) ** (k - 1)      # noqa: E731
    cdf, _ = integrate.quad(density, -12.0, 12.0, epsabs=1e-13, epsrel=1e-13, limit=400)
    return float(min(1.0, max(0.0, 1.0 - cdf)))


def _tie_factor(values: np.ndarray) -> float:
    """ Friedman's within-recording tie correction, 1 - sum(t^3 - t) / (n k (k^2 - 1)) over the tie groups of every
    recording (1 without ties). """
    n, k = values.shape
    tied = 0.0
    for row in values:
        counts = np.unique(row, return_counts=True)[1]
        tied += float(np.sum(counts ** 3 - counts))
    return 1.0 - tied / (n * k * (k ** 2 - 1.0))


def independent_block_nemenyi(values: np.ndarray, tie_correct: bool = False, exact_range: bool = True) -> np.ndarray:
    """ Nemenyi's test for a Friedman design from scratch: recordings (rows) rank the detectors (columns) among themselves,
    rank-sum differences are scaled by sqrt(k (k + 1) / (6 n)) and referred to the studentized range. With `tie_correct`
    the variance is multiplied by Friedman's tie factor. """
    n, k = values.shape
    mean = st.rankdata(values, axis=1).mean(axis=0)
    scale = np.sqrt(k * (k + 1.0) / (6.0 * n) * (_tie_factor(values) if tie_correct else 1.0))
    out = np.ones((k, k))
    for i in range(k):
        for j in range(i + 1, k):
            w = abs(mean[i] - mean[j]) / scale * np.sqrt(2.0)
            out[i, j] = out[j, i] = range_sf(w, k) if exact_range else float(st.studentized_range.sf(w, k, np.inf))
    return out


def independent_pooled_nemenyi(values: np.ndarray) -> np.ndarray:
    """ Nemenyi's test for independent groups from scratch (what `posthoc_nemenyi` computes without missing values): all
    n k observations ranked jointly, mean-rank differences scaled by sqrt(N (N + 1) / 12 (1/n_i + 1/n_j)) with the ties
    factor, chi-square with k - 1 degrees of freedom. """
    n_rec, k = values.shape
    total = n_rec * k
    ranks = st.rankdata(values.ravel()).reshape(values.shape)
    mean = ranks.mean(axis=0)
    counts = np.unique(ranks.ravel(), return_counts=True)[1]
    ties = min(1.0, 1.0 - float(np.sum(counts ** 3 - counts)) / (total ** 3 - total))
    a = total * (total + 1.0) / 12.0
    b = 2.0 / n_rec
    out = np.ones((k, k))
    for i in range(k):
        for j in range(i + 1, k):
            out[i, j] = out[j, i] = float(st.chi2.sf((mean[i] - mean[j]) ** 2 / (a * b * ties), k - 1))
    return out


def verify_matrices(rows: List[dict]) -> dict:
    """ Largest absolute differences between the library's post-hoc matrices in `rows` (both arms, every Friedman test)
    and the from-scratch implementations. """
    worst = {"block": 0.0, "article": 0.0, "tests": 0}
    for r in rows:
        if r["test"] != "Friedman":
            continue
        for res in r["arms"].values():
            if res.get("posthoc_block") is None or res["n_incomplete"]:
                continue
            values = res["matrix"][DETECTORS].to_numpy(float)
            block = res["posthoc_block"].loc[DETECTORS, DETECTORS].to_numpy()
            pooled = res["posthoc_article"].loc[DETECTORS, DETECTORS].to_numpy()
            worst["block"] = max(worst["block"], float(np.abs(independent_block_nemenyi(values) - block).max()))
            worst["article"] = max(worst["article"], float(np.abs(independent_pooled_nemenyi(values) - pooled).max()))
            worst["tests"] += 1
    return worst


########################################################################################################################
# 1. which post-hoc procedure produced the printed tables
########################################################################################################################

def _find_row(rows: List[dict], meta: dict, gt: str) -> Optional[dict]:
    for r in rows:
        if r["item"] != meta["item"] or r["gt"] != gt or r["measure_key"] != meta["measure_key"]:
            continue
        if meta["event"] and (r.get("event") != meta["event"] or r.get("channel") != meta["channel"]):
            continue
        return r
    return None


def validate_printed(dataset: str, rows: List[dict]) -> List[dict]:
    """ Published-equivalent post-hoc results against every printed pairwise table of `dataset`: the p-values (lower
    triangle) and the significance markers (upper triangle), for the article's own procedure and for the block-aware one,
    and whether each printed cell agrees with itself (the p-value printed for a pair versus the marker printed for the
    same pair on the other side of the diagonal). """
    out = []
    for label, meta in PRINTED_POSTHOC.items():
        if meta["dataset"] != dataset:
            continue
        tally = {"article": [0, 0], "block": [0, 0]}
        marker_ok, marker_total, block_marker_ok, block_marker_total, inconsistent, mismatches = 0, 0, 0, 0, 0, []
        measure, block_trivial = None, 0
        for (gt, b, a), printed in meta["printed"].items():             # b is the later detector
            row = _find_row(rows, meta, gt)
            if row is None or "pub" not in row["arms"]:
                continue
            measure = row["measure"]
            printed_marker = meta["symbols"][(gt, a, b)]
            printed_p = 0.0 if isinstance(printed, str) else printed
            self_consistent = marker(printed_p) == printed_marker
            inconsistent += int(not self_consistent)
            for procedure in tally:
                frame = row["arms"]["pub"].get(PROCEDURES[procedure])
                if frame is None:
                    continue
                mine = float(frame.loc[a, b])
                ok = mine < 1e-4 if isinstance(printed, str) else abs(mine - printed) <= 5.01e-5
                tally[procedure][0] += int(ok)
                tally[procedure][1] += 1
                if procedure == "block":
                    block_marker_total += 1
                    block_marker_ok += int(marker(mine) == printed_marker)
                    block_trivial += int(ok and (isinstance(printed, str) or printed >= 0.99995))
                if procedure == "article":
                    marker_total += 1
                    marker_ok += int(marker(mine) == printed_marker)
                    if not ok:
                        mismatches.append({"gt": gt, "pair": (a, b), "printed_p": printed, "printed_marker": printed_marker,
                                           "rerun_p": mine, "rerun_marker": marker(mine), "abs_diff": abs(mine - printed_p),
                                           "printed_self_consistent": self_consistent})
        out.append({"label": label, "dataset": dataset, "item": meta["item"], "measure_key": meta["measure_key"], "measure": measure,
                    "event": meta["event"], "channel": meta["channel"], "test": meta["test"],
                    "article_match": tally["article"][0], "article_total": tally["article"][1],
                    "block_match": tally["block"][0], "block_total": tally["block"][1],
                    "marker_match": marker_ok, "marker_total": marker_total,
                    "block_marker_match": block_marker_ok, "block_marker_total": block_marker_total,
                    "block_match_trivial": block_trivial,
                    "printed_inconsistent": inconsistent, "mismatches": mismatches})
    return out


########################################################################################################################
# 2. the two procedures, cell by cell
########################################################################################################################

def printed_friedman_labels() -> Dict[tuple, str]:
    """ (item, measure key, event, channel) -> label of the article's printed pairwise table, Friedman tables only. """
    return {(m["item"], m["measure_key"], m["event"], m["channel"]): label
            for label, m in PRINTED_POSTHOC.items() if m["test"] == "friedman"}


def _order(gap_article: float, gap_block: float) -> Optional[str]:
    """ How the order of a pair differs between the pooled ranks (article) and the within-recording ranks (block):
    "flip" if A is ahead under one and behind under the other, "tie" if exactly one of them cannot order the pair. """
    sign_a, sign_b = int(np.sign(gap_article)), int(np.sign(gap_block))
    if sign_a * sign_b < 0:
        return "flip"
    if (sign_a == 0) != (sign_b == 0):
        return "tie"
    return None


def procedure_contrast(rows: List[dict]) -> dict:
    """ The article's post-hoc procedure against the block-aware one, for the 21 pairs of every Friedman test and both
    arms. `printed` marks the tests whose pairwise table is printed in the article's supplement. Also the block-aware test
    with Friedman's tie correction (`p_tie`), because many recordings have exact ties between detectors (e.g. I-VT and
    I-VVT score identically when there is no smooth pursuit). """
    labels = printed_friedman_labels()
    cells, recordings, with_ties = [], 0, 0
    for r in rows:
        if r["test"] != "Friedman":
            continue
        label = labels.get((r["item"], r["measure_key"], r.get("event"), r.get("channel")))
        for arm, res in r["arms"].items():
            if res.get("posthoc_block") is None:
                continue
            if arm == "pub":
                scores = res["matrix"][DETECTORS].to_numpy(float)
                recordings += len(scores)
                with_ties += int(sum(len(np.unique(row)) < len(row) for row in scores))
            tie_p = independent_block_nemenyi(res["matrix"][DETECTORS].to_numpy(float), tie_correct=True, exact_range=False)
            for i, a in enumerate(DETECTORS):
                for j in range(i + 1, len(DETECTORS)):
                    b = DETECTORS[j]
                    p_article, p_block, p_tie = float(res["posthoc_article"].loc[a, b]), float(res["posthoc_block"].loc[a, b]), float(tie_p[i, j])
                    gap_article = res["pooled_ranks"][a] - res["pooled_ranks"][b]
                    gap_block = res["mean_ranks"][a] - res["mean_ranks"][b]
                    sig_article, sig_block = p_article < ALPHA, p_block < ALPHA
                    cells.append({
                        "dataset": r["dataset"], "item": r["item"], "measure": r["measure"], "measure_key": r["measure_key"],
                        "event": r.get("event"), "channel": r.get("channel"), "gt": r["gt"], "arm": arm, "pair": (a, b),
                        "label": label, "printed": label is not None,
                        "p_article": p_article, "p_block": p_block, "p_tie": p_tie,
                        "marker_article": marker(p_article), "marker_block": marker(p_block),
                        "sig_article": sig_article, "sig_block": sig_block, "sig_tie": p_tie < ALPHA,
                        "kind": "ns_to_sig" if (sig_block and not sig_article) else "sig_to_ns" if (sig_article and not sig_block) else None,
                        "tier_change": marker(p_article) != marker(p_block),
                        "gap_article": float(gap_article), "gap_block": float(gap_block),
                        "order": _order(gap_article, gap_block),
                    })
    return {"cells": cells, "recordings": recordings, "recordings_with_ties": with_ties}


def contrast_counts(cells: List[dict]) -> Dict[str, int]:
    """ Tallies of the cells of `procedure_contrast`: the article's procedure against the block-aware one. """
    tally = Counter(cells=len(cells))
    for c in cells:
        tally["ns_to_sig"] += c["kind"] == "ns_to_sig"
        tally["sig_to_ns"] += c["kind"] == "sig_to_ns"
        tally["tier_change"] += c["tier_change"]
        tally["order_flip"] += c["order"] == "flip"
        tally["order_tie"] += c["order"] == "tie"
        tally["flip_significant"] += c["order"] == "flip" and (c["sig_article"] or c["sig_block"])
        tally["sig_article"] += c["sig_article"]
        tally["sig_block"] += c["sig_block"]
        tally["tie_gain"] += c["sig_tie"] and not c["sig_block"]
        tally["tie_loss"] += c["sig_block"] and not c["sig_tie"]
    return dict(tally)


########################################################################################################################
# 3. is Engbert really overtaken?
########################################################################################################################

def engbert_status(res: dict, procedure: str) -> dict:
    ranks = _ranks(res, procedure)
    others = [d for d in ranks if d != ENGBERT]
    outperformed_by = [d for d in others if ranks[d] > ranks[ENGBERT] and _matrix_p(res, procedure, ENGBERT, d) < ALPHA]
    marginally_outperformed_by = [d for d in others if ranks[d] > ranks[ENGBERT]
                                  and ALPHA <= _matrix_p(res, procedure, ENGBERT, d) < MARGINAL_ALPHA]
    outperforms = [d for d in others if ranks[ENGBERT] > ranks[d] and _matrix_p(res, procedure, ENGBERT, d) < ALPHA]
    top = res["mean_ranks"]
    rival = max((d for d in others), key=top.get)
    return {"outperformed_by": outperformed_by, "marginally_outperformed_by": marginally_outperformed_by,
            "outperforms": outperforms, "matched_or_outperforms_all": not outperformed_by,
            "p_vs_others": {d: _matrix_p(res, procedure, ENGBERT, d) for d in others},
            "top_rival": rival, "p_vs_top_rival": _matrix_p(res, procedure, ENGBERT, rival),
            "rank_gap_rival_minus_engbert": top[rival] - top[ENGBERT]}


def _wilcoxon_p(d: np.ndarray, zero_method: str, method: str) -> float:
    try:
        return float(st.wilcoxon(d, alternative="two-sided", zero_method=zero_method, method=method).pvalue)
    except ValueError:
        return float("nan")


def pair_stats(matrix: pd.DataFrame, a: str, b: str) -> dict:
    """ Paired comparison of detectors `a` and `b` over the recordings of `matrix` (higher scores are better; the
    difference is a minus b): Wilcoxon signed-rank (two-sided, Pratt zeros, scipy's default method as the article's Fig. 6
    test, which is exact only when no difference is zero), the same test with the exact Pratt distribution and with zeros
    dropped as robustness variants, signed matched-pairs rank-biserial r, and the exact Hodges-Lehmann pseudo-median with
    95% and 90% intervals. """
    d = (matrix[a] - matrix[b]).to_numpy(dtype=float)
    if d.any():
        p = _wilcoxon_p(d, "pratt", "auto")
        variants = {"exact_pratt": _wilcoxon_p(d, "pratt", "exact"), "wilcox": _wilcoxon_p(d, "wilcox", "auto")}
    else:       # all differences zero
        p, variants = 1.0, {}
    ranks = st.rankdata(np.abs(d))
    t_plus, t_minus = float(ranks[d > 0].sum()), float(ranks[d < 0].sum())
    r = (t_plus - t_minus) / (t_plus + t_minus) if (t_plus + t_minus) > 0 else 0.0
    est, lo95, hi95 = hodges_lehmann(d, 0.95)
    _, lo90, hi90 = hodges_lehmann(d, 0.90)
    pooled_sd = float(np.sqrt((matrix[a].var(ddof=1) + matrix[b].var(ddof=1)) / 2.0))
    bound90 = max(abs(lo90), abs(hi90))
    return {"n": int(len(d)), "n_zero": int((d == 0).sum()), "p_direct": p, "p_direct_variants": variants,
            "p_direct_smallest": float(np.nanmin([p, *variants.values()])), "r": float(r), "median_a": float(matrix[a].median()),
            "median_b": float(matrix[b].median()), "hl": est, "ci95": (lo95, hi95), "ci90": (lo90, hi90),
            "equivalence_margin": float(bound90), "pooled_sd": pooled_sd,
            "equivalence_margin_sd": float(bound90 / pooled_sd) if pooled_sd > 0 else float("nan")}


def engbert_analysis(rows: List[dict]) -> dict:
    friedman = [r for r in rows if r["test"] == "Friedman" and r["arms"].get("pub") and r["arms"].get("new")]
    tests, focus = [], []
    for r in friedman:
        entry = {"dataset": r["dataset"], "item": r["item"], "measure": r["measure"], "measure_key": r["measure_key"],
                 "gt": r["gt"], "arms": {}}
        for arm in ("pub", "new"):
            res = r["arms"][arm]
            entry["arms"][arm] = {"leader": _leader(res["mean_ranks"]), "mean_ranks": res["mean_ranks"],
                                  "article": engbert_status(res, "article"), "block": engbert_status(res, "block")}
        entry["leader_changed"] = entry["arms"]["pub"]["leader"] != entry["arms"]["new"]["leader"]
        tests.append(entry)
        if not entry["leader_changed"]:
            continue
        ranks_new = r["arms"]["new"]["mean_ranks"]
        rival = max((d for d in ranks_new if d != ENGBERT), key=ranks_new.get)
        pair = {"dataset": r["dataset"], "item": r["item"], "measure": r["measure"], "gt": r["gt"], "rival": rival,
                "leader_pub": entry["arms"]["pub"]["leader"], "leader_new": entry["arms"]["new"]["leader"], "arms": {}}
        for arm in ("pub", "new"):
            res = r["arms"][arm]
            ranks = res["mean_ranks"]
            pair["arms"][arm] = {
                "rank_engbert": ranks[ENGBERT], "rank_rival": ranks[rival],
                "p_article": _matrix_p(res, "article", ENGBERT, rival), "p_block": _matrix_p(res, "block", ENGBERT, rival),
                **pair_stats(res["matrix"], ENGBERT, rival),
            }
        focus.append(pair)
    adjusted = holm([f["arms"]["new"]["p_direct"] for f in focus]) if focus else []
    for pair, p_holm in zip(focus, adjusted):
        new = pair["arms"]["new"]
        pair["rival_ahead_new"] = bool(new["rank_rival"] > new["rank_engbert"])
        pair["equivalent_at_reference"] = bool(new["equivalence_margin_sd"] <= REFERENCE_MARGIN_SD)
        set_direct_holm(pair, p_holm)
    return {"tests": tests, "focus": focus, "alpha": ALPHA}


def set_direct_holm(pair: dict, p_holm: float) -> None:
    """ Stores the Holm-adjusted paired p-value and the significance verdict. Only multiplicity-corrected p-values count:
    the two post-hoc procedures correct within their test, the paired Wilcoxon test is Holm-adjusted across the pairs. """
    new = pair["arms"]["new"]
    pair["p_direct_holm_new"] = p_holm
    significant = [new["p_block"] < ALPHA, new["p_article"] < ALPHA, p_holm < ALPHA]
    pair["n_significant"] = int(sum(significant))
    pair["verdict"] = ("no procedure significant" if not any(significant) else
                       ("all three procedures significant" if all(significant) else "procedure-dependent"))


########################################################################################################################
# 4. pairwise significance flips between the arms
########################################################################################################################

def pairwise_flips(rows: List[dict]) -> dict:
    """ Every detector pair of every Friedman (Nemenyi) and Kruskal-Wallis (Dunn) test, published-equivalent vs
    corrected: significance at 0.05, and (Friedman only) the direction by the ranks the procedure compares. Entries are
    `primary` when they belong to the correct analysis: block-aware for Friedman tests, Dunn for Kruskal-Wallis tests. """
    cells, flips = 0, []
    per_test = []
    for r in rows:
        if r["test"] not in ("Friedman", "Kruskal-Wallis") or not (r["arms"].get("pub") and r["arms"].get("new")):
            continue
        procedures = ("block", "article") if r["test"] == "Friedman" else ("article",)
        for procedure in procedures:
            pub_frame, new_frame = (r["arms"][arm].get(PROCEDURES[procedure]) for arm in ("pub", "new"))
            if pub_frame is None or new_frame is None:
                continue
            primary = procedure == "block" or r["test"] == "Kruskal-Wallis"
            counts = {"cells": 0, "sig_to_ns": 0, "ns_to_sig": 0, "reversed": 0}
            for i, a in enumerate(DETECTORS):
                for b in DETECTORS[i + 1:]:
                    p_pub, p_new = float(pub_frame.loc[a, b]), float(new_frame.loc[a, b])
                    sig_pub, sig_new = p_pub < ALPHA, p_new < ALPHA
                    direction = {}
                    if r["test"] == "Friedman":
                        for arm in ("pub", "new"):
                            ranks = _ranks(r["arms"][arm], procedure)
                            direction[arm] = int(np.sign(ranks[a] - ranks[b]))
                    kind = None
                    if sig_pub and not sig_new:
                        kind = "sig_to_ns"
                    elif sig_new and not sig_pub:
                        kind = "ns_to_sig"
                    elif sig_pub and sig_new and direction and direction["pub"] * direction["new"] < 0:
                        kind = "reversed"
                    counts["cells"] += 1
                    if kind:
                        counts[kind] += 1
                        flips.append({"dataset": r["dataset"], "item": r["item"], "measure": r["measure"], "gt": r["gt"],
                                      "test": r["test"], "procedure": procedure, "primary": primary, "pair": (a, b),
                                      "p_pub": p_pub, "p_new": p_new, "kind": kind})
            per_test.append({"dataset": r["dataset"], "item": r["item"], "measure": r["measure"], "gt": r["gt"],
                             "test": r["test"], "procedure": procedure, "primary": primary, **counts})
            cells += counts["cells"]
    return {"cells": cells, "flips": flips, "per_test": per_test, "alpha": ALPHA}


def analyze(dataset: str, rows: List[dict]) -> dict:
    from analysis.v1_audit.builders.article_claims import evaluate_claims
    return {"validation": validate_printed(dataset, rows), "contrast": procedure_contrast(rows),
            "claims": evaluate_claims(dataset, rows), "engbert": engbert_analysis(rows), "pairwise": pairwise_flips(rows)}


def main() -> None:
    """ Prints the post-hoc summary from the two report bundles (run the report-data scripts first). Pass `--verify` to
    also check the library's matrices against the from-scratch implementations (about two minutes). """
    import os
    import pickle
    import sys

    from analysis.v1_audit.builders.lund2013_helpers import PROCESSED_DATA_DIR

    results, bundles = {}, {}
    for dataset in ("lund2013", "hfc"):
        with open(os.path.join(PROCESSED_DATA_DIR, dataset, "report_bundle.pkl"), "rb") as f:
            bundles[dataset] = pickle.load(f)
        results[dataset] = analyze(dataset, bundles[dataset]["omnibus"])
    all_focus = [f for ds in ("lund2013", "hfc") for f in results[ds]["engbert"]["focus"]]
    for entry, adjusted in zip(all_focus, holm([f["arms"]["new"]["p_direct"] for f in all_focus]) if all_focus else []):
        set_direct_holm(entry, adjusted)

    print("printed pairwise tables reproduced by the published-equivalent arm (p-values / markers):")
    totals = Counter()
    for r in results.values():
        for v in r["validation"]:
            totals.update(p=v["article_match"], n=v["article_total"], markers=v["marker_match"], inconsistent=v["printed_inconsistent"])
    print(f"  {totals['p']}/{totals['n']} p-values, {totals['markers']}/{totals['n']} markers, "
          f"{totals['inconsistent']} printed cells contradict their own marker")

    print("\nthe article's procedure against the block-aware one, cell by cell:")
    for dataset, r in results.items():
        for arm in ("pub", "new"):
            for printed_only in (True, False):
                cells = [c for c in r["contrast"]["cells"] if c["arm"] == arm and (c["printed"] or not printed_only)]
                print(f"  {dataset:9s} {arm:3s} {'printed tables' if printed_only else 'all tests':14s} {contrast_counts(cells)}")

    print("\nthe article's statements that rest on Friedman post-hoc tables (published arm, GT rows):")
    for dataset, r in results.items():
        for c in r["claims"]:
            def cell(key: str, c: dict = c) -> str:
                return f"{c[key]['ok']}/{c[key]['n']}"
            print(f"  {c['key']:4s} {dataset:8s} GT {c['gt']} as printed {cell('article'):>7s} | correct test {cell('block'):>7s} "
                  f"| correct test, corrected detectors {cell('block_new'):>7s}")

    print("\nEngbert 'matched or outperformed all other detectors' (no detector significantly better):")
    for dataset, r in results.items():
        tests = r["engbert"]["tests"]
        for procedure in PROCEDURES:
            counts = {arm: sum(t["arms"][arm][procedure]["matched_or_outperforms_all"] for t in tests) for arm in ("pub", "new")}
            print(f"  {dataset:9s} {procedure:8s} published {counts['pub']}/{len(tests)}  corrected {counts['new']}/{len(tests)}")

    print("\ntests whose top-ranked detector changes:")
    for dataset, r in results.items():
        for f in r["engbert"]["focus"]:
            new = f["arms"]["new"]
            print(f"  {dataset:9s} {f['item'][:24]:24s} {f['measure'][:18]:18s} {f['gt']} {f['leader_pub']}->{f['leader_new']} "
                  f"p: block {new['p_block']:.3f} article {new['p_article']:.3f} paired {new['p_direct']:.3f} "
                  f"(Holm {f['p_direct_holm_new']:.3f}) | margin {new['equivalence_margin']:.3f} ({new['equivalence_margin_sd']:.2f} SD) "
                  f"| {f['verdict']}")

    print("\npairwise cells that change significance between the arms (primary = correct procedure):")
    for dataset, r in results.items():
        for procedure, primary in (("correct", True), ("article's", False)):
            per = [x for x in r["pairwise"]["per_test"] if x["primary"] == primary or (not primary and x["procedure"] == "article")]
            print(f"  {dataset:9s} {procedure:9s} cells {sum(x['cells'] for x in per)} | lose {sum(x['sig_to_ns'] for x in per)} "
                  f"| gain {sum(x['ns_to_sig'] for x in per)} | reversed {sum(x['reversed'] for x in per)}")

    if "--verify" in sys.argv:
        import json

        verified = {dataset: verify_matrices(bundles[dataset]["omnibus"]) for dataset in ("lund2013", "hfc")}
        for dataset, result in verified.items():
            print(f"\nfrom-scratch check, {dataset}:", result)
        with open(os.path.join(PROCESSED_DATA_DIR, "verify_matrices.json"), "w") as f:
            json.dump(verified, f)


if __name__ == "__main__":
    main()
