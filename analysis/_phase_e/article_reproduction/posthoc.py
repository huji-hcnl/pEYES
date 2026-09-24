"""
Pairwise post-hoc analysis for the merged-fix comparison, on top of the omnibus rows the report-data scripts build:

1. `validate_printed`: which post-hoc procedure produced the article's printed pairwise tables (Appendices D3-H4, I3-I6,
   K4-K5). The article's code calls `scikit_posthocs.posthoc_nemenyi`, which ranks all observations jointly and treats
   the detectors as independent groups; its text describes the block-aware Nemenyi test for Friedman designs
   (`posthoc_nemenyi_friedman`, ranks within each recording). The published-equivalent arm is checked against both.
2. `engbert_analysis`: whether Engbert is really overtaken. For every Friedman test and arm, which detectors
   significantly outperform Engbert (so the article's claim "matched or outperformed all other detectors" holds when
   the list is empty), under the article's post-hoc and the block-aware one. For the tests whose top-ranked detector
   changes, the top-two pair is also tested directly: paired Wilcoxon signed-rank on the per-recording scores plus the
   exact distribution-free (Hodges-Lehmann) interval of the paired median difference, which also gives the smallest
   symmetric margin within which the two detectors could be called equivalent (a 90% interval inside +-margin is a
   two one-sided tests equivalence conclusion at that margin). Non-significance alone is not equivalence.
3. `pairwise_flips`: every pairwise cell (Nemenyi after Friedman, Dunn after Kruskal-Wallis) that changes significance,
   or reverses direction, between the published-equivalent and the corrected detectors.
"""
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.stats as st

from analysis._phase_e.article_reproduction import report_common as rc
from analysis._phase_e.article_reproduction.published_posthoc import PRINTED_POSTHOC

ALPHA = 0.05
MARGINAL_ALPHA = 0.075           # the article's own "marginal" tier (marker: dagger)
REFERENCE_MARGIN_SD = 0.5        # Cohen's "medium" difference, in SDs of the per-recording scores; a convention, not a finding
ENGBERT = "engbert"
DETECTORS = ["ivt", "ivvt", "idt", "idvt", "engbert", "nh", "remodnav"]
PROCEDURES = {"article": "posthoc_article", "block": "posthoc_block"}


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


def marker(p: float) -> str:
    """ The article's significance marker for a p-value (appendix legends). """
    return rc.significance_symbol(p)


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
# 2. is Engbert really overtaken?
########################################################################################################################

def engbert_status(res: dict, procedure: str) -> dict:
    ranks = {k: v for k, v in res["mean_ranks"].items()}
    others = [d for d in ranks if d != ENGBERT]
    outperformed_by = [d for d in others if ranks[d] > ranks[ENGBERT] and _matrix_p(res, procedure, ENGBERT, d) < ALPHA]
    marginally_outperformed_by = [d for d in others if ranks[d] > ranks[ENGBERT]
                                  and ALPHA <= _matrix_p(res, procedure, ENGBERT, d) < MARGINAL_ALPHA]
    outperforms = [d for d in others if ranks[ENGBERT] > ranks[d] and _matrix_p(res, procedure, ENGBERT, d) < ALPHA]
    rival = max(others, key=ranks.get)
    return {"outperformed_by": outperformed_by, "marginally_outperformed_by": marginally_outperformed_by,
            "outperforms": outperforms, "matched_or_outperforms_all": not outperformed_by,
            "p_vs_others": {d: _matrix_p(res, procedure, ENGBERT, d) for d in others},
            "top_rival": rival, "p_vs_top_rival": _matrix_p(res, procedure, ENGBERT, rival),
            "rank_gap_rival_minus_engbert": ranks[rival] - ranks[ENGBERT]}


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
        pair["p_direct_holm_new"] = p_holm
        new = pair["arms"]["new"]
        significant = [new["p_article"] < ALPHA, new["p_block"] < ALPHA, new["p_direct"] < ALPHA]
        rival_ahead = new["rank_rival"] > new["rank_engbert"]
        pair["rival_ahead_new"] = bool(rival_ahead)
        pair["n_significant"] = int(sum(significant))
        pair["equivalent_at_reference"] = bool(new["equivalence_margin_sd"] <= REFERENCE_MARGIN_SD)
        pair["verdict"] = ("no procedure significant" if not any(significant) else
                           ("all three procedures significant" if all(significant) else "procedure-dependent"))
    return {"tests": tests, "focus": focus, "alpha": ALPHA}


########################################################################################################################
# 3. pairwise significance flips
########################################################################################################################

def pairwise_flips(rows: List[dict]) -> dict:
    """ Every detector pair of every Friedman (Nemenyi) and Kruskal-Wallis (Dunn) test, published-equivalent vs
    corrected: significance at 0.05, and (Friedman only) the direction by mean rank. """
    cells, flips = 0, []
    per_test = []
    for r in rows:
        if r["test"] not in ("Friedman", "Kruskal-Wallis") or not (r["arms"].get("pub") and r["arms"].get("new")):
            continue
        procedures = ("article", "block") if r["test"] == "Friedman" else ("article",)
        for procedure in procedures:
            pub_frame, new_frame = (r["arms"][arm].get(PROCEDURES[procedure]) for arm in ("pub", "new"))
            if pub_frame is None or new_frame is None:
                continue
            counts = {"cells": 0, "sig_to_ns": 0, "ns_to_sig": 0, "reversed": 0}
            for i, a in enumerate(DETECTORS):
                for b in DETECTORS[i + 1:]:
                    p_pub, p_new = float(pub_frame.loc[a, b]), float(new_frame.loc[a, b])
                    sig_pub, sig_new = p_pub < ALPHA, p_new < ALPHA
                    direction = {}
                    if r["test"] == "Friedman":
                        for arm in ("pub", "new"):
                            ranks = r["arms"][arm]["mean_ranks"]
                            direction[arm] = int(np.sign(ranks[a] - ranks[b]))
                    kind = None
                    if sig_pub and not sig_new:
                        kind = "sig_to_ns"
                    elif sig_new and not sig_pub:
                        kind = "ns_to_sig"
                    elif sig_pub and sig_new and direction and direction["pub"] != direction["new"]:
                        kind = "reversed"
                    counts["cells"] += 1
                    if kind:
                        counts[kind] += 1
                        flips.append({"dataset": r["dataset"], "item": r["item"], "measure": r["measure"], "gt": r["gt"],
                                      "test": r["test"], "procedure": procedure, "pair": (a, b), "p_pub": p_pub,
                                      "p_new": p_new, "kind": kind})
            per_test.append({"dataset": r["dataset"], "item": r["item"], "measure": r["measure"], "gt": r["gt"],
                             "test": r["test"], "procedure": procedure, **counts})
            cells += counts["cells"]
    return {"cells": cells, "flips": flips, "per_test": per_test, "alpha": ALPHA}


def analyze(dataset: str, rows: List[dict]) -> dict:
    return {"validation": validate_printed(dataset, rows), "engbert": engbert_analysis(rows),
            "pairwise": pairwise_flips(rows)}


def main() -> None:
    """ Prints the post-hoc summary from the two report bundles (run the report-data scripts first). """
    import os
    import pickle
    from collections import Counter

    from analysis._phase_e.article_reproduction.lund2013_helpers import PROCESSED_DATA_DIR

    results = {}
    for dataset in ("lund2013", "hfc"):
        with open(os.path.join(PROCESSED_DATA_DIR, dataset, "report_bundle.pkl"), "rb") as f:
            results[dataset] = analyze(dataset, pickle.load(f)["omnibus"])

    print("printed pairwise tables reproduced by the published-equivalent arm (p-values / markers):")
    totals = Counter()
    for dataset, r in results.items():
        for v in r["validation"]:
            totals.update(p=v["article_match"], n=v["article_total"], markers=v["marker_match"], inconsistent=v["printed_inconsistent"])
    print(f"  {totals['p']}/{totals['n']} p-values, {totals['markers']}/{totals['n']} markers, "
          f"{totals['inconsistent']} printed cells contradict their own marker")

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
                  f"p: article {new['p_article']:.3f} block {new['p_block']:.3f} paired {new['p_direct']:.3f} "
                  f"(Holm {f['p_direct_holm_new']:.3f}) | margin {new['equivalence_margin']:.3f} ({new['equivalence_margin_sd']:.2f} SD) "
                  f"| {f['verdict']}")

    print("\npairwise cells that change significance (published-equivalent to corrected):")
    for dataset, r in results.items():
        for procedure in PROCEDURES:
            per = [x for x in r["pairwise"]["per_test"] if x["procedure"] == procedure]
            print(f"  {dataset:9s} {procedure:8s} cells {sum(x['cells'] for x in per)} | lose {sum(x['sig_to_ns'] for x in per)} "
                  f"| gain {sum(x['ns_to_sig'] for x in per)} | reversed {sum(x['reversed'] for x in per)}")


if __name__ == "__main__":
    main()
