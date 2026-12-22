"""
The post-hoc part of the HTML audit report (build_full_statistical_audit.py): the article's post-hoc test after Friedman tests was the wrong
one, and what the correct one changes; whether Engbert is really overtaken where another detector now has the higher
mean rank; whether the article's claim about Engbert still holds; and which pairwise cells change significance between
the published and the corrected detectors. The block-aware Nemenyi test is the correct post-hoc test for a Friedman
design and the primary procedure throughout; the article's own (independent-groups) procedure is shown for comparison.
Everything shown is computed by `posthoc.analyze` from the omnibus rows of the two report bundles; nothing is typed in.
"""
import json
import math
import os
from collections import Counter, defaultdict
from typing import Dict, List, Optional

from analysis.v1_audit.builders import article_claims as ac
from analysis.v1_audit.builders import posthoc as ph
from analysis.v1_audit.builders.published_posthoc import PRINTED_POSTHOC
from analysis.v1_audit.builders.report_style import (
    ARM_LEGEND, DATASET_LABEL, chip, code_link, det_name, esc, fnum, fp, pair, table, th,
)

DATASETS = ("lund2013", "hfc")
POSTHOC_LABEL = {("Friedman", "block"): "Nemenyi, block-aware (correct)",
                 ("Friedman", "article"): "Nemenyi, independent groups (as printed)",
                 ("Kruskal-Wallis", "article"): "Dunn, Bonferroni (as printed, correct)"}
REFERENCE = f"{ph.REFERENCE_MARGIN_SD:g}"
PLUS_MINUS = "±"
PAIR_ARROW = "&rarr;"
OUTCOME_CHIP = {"both": ("holds either way", "ok"), "only_correct": ("holds only with the correct test", "ok"),
                "only_printed": ("breaks with the correct test", "bad"), "neither": ("not supported either way", "warn")}


def ratio_chip(ok: int, n: int) -> str:
    return chip(f"{ok}/{n}", "ok" if ok == n else "warn")


def analyze_all(bundles: Dict[str, dict]) -> Dict[str, dict]:
    """ Both datasets' analyses. The paired Wilcoxon p-values of the tests whose top-ranked detector changes are Holm-adjusted across all of those
    tests, over both datasets (`ph.analyze` adjusts within one dataset only). """
    results = {ds: ph.analyze(ds, bundles[ds]["omnibus"]) for ds in DATASETS}
    focus = [f for ds in DATASETS for f in results[ds]["engbert"]["focus"]]
    for entry, adjusted in zip(focus, ph.holm([f["arms"]["new"]["p_direct"] for f in focus]) if focus else []):
        ph.set_direct_holm(entry, adjusted)
    return results


def printed_text(printed) -> str:
    return printed if isinstance(printed, str) else fnum(printed, 4)


def pct(part: int, whole: int) -> str:
    return f"{100.0 * part / whole:.1f}%" if whole else "n/a"


def load_checks() -> Dict[str, Optional[dict]]:
    """ Results of the two verification scripts (`posthoc.py --verify`, `library_version_check.py compare`), which write
    them next to the report bundles when run; None for one that has not been run. """
    from analysis.v1_audit.builders.lund2013_helpers import PROCESSED_DATA_DIR

    out: Dict[str, Optional[dict]] = {}
    for key, name in (("verify", "verify_matrices.json"), ("versions", "library_version_check.json")):
        path = os.path.join(PROCESSED_DATA_DIR, name)
        if not os.path.exists(path):
            out[key] = None
            continue
        with open(path) as f:
            out[key] = json.load(f)
    return out


########################################################################################################################
# facts shared with the summary
########################################################################################################################

def recordings_won(bundles: Dict[str, dict], cell: dict) -> tuple:
    """ (recordings in which the pair's first detector scores higher, in which the second does, recordings) for a cell of
    the procedure contrast. """
    row = next(r for r in bundles[cell["dataset"]]["omnibus"]
               if r["test"] == "Friedman" and r["item"] == cell["item"] and r["measure_key"] == cell["measure_key"]
               and r["gt"] == cell["gt"] and r.get("event") == cell["event"] and r.get("channel") == cell["channel"])
    matrix = row["arms"][cell["arm"]]["matrix"]
    a, b = cell["pair"]
    return int((matrix[a] > matrix[b]).sum()), int((matrix[b] > matrix[a]).sum()), int(len(matrix))


def contrast_facts(results: Dict[str, dict], bundles: Dict[str, dict]) -> dict:
    """ The article's post-hoc procedure against the correct one, cell by cell (published arm, printed tables first). """
    cells = [c for ds in DATASETS for c in results[ds]["contrast"]["cells"]]
    published = [c for c in cells if c["arm"] == "pub"]
    printed = [c for c in published if c["printed"]]
    flips = [c for c in printed if c["order"] == "flip"]
    extreme = max((c for c in printed if c["kind"] == "ns_to_sig"), key=lambda c: c["p_article"] - c["p_block"])
    return {
        "printed_cells": printed, "printed": ph.contrast_counts(printed),
        "by_label": {label: ph.contrast_counts([c for c in printed if c["label"] == label]) for label in {c["label"] for c in printed}},
        "all_pub": ph.contrast_counts(published), "all_new": ph.contrast_counts([c for c in cells if c["arm"] == "new"]),
        "flips": flips, "ties": [c for c in printed if c["order"] == "tie"],
        "flip_max_gap": max((abs(c["gap_block"]) for c in flips), default=0.0),
        "flip_min_p": min((min(c["p_article"], c["p_block"]) for c in flips), default=1.0),
        "extreme": extreme, "extreme_wins": recordings_won(bundles, extreme),
        "recordings": sum(results[ds]["contrast"]["recordings"] for ds in DATASETS),
        "recordings_with_ties": sum(results[ds]["contrast"]["recordings_with_ties"] for ds in DATASETS),
    }


def answer_facts(results: Dict[str, dict], bundles: Dict[str, dict]) -> dict:
    """ The numbers the summary and the sections both quote. """
    focus = [f for ds in DATASETS for f in results[ds]["engbert"]["focus"]]
    tests = [t for ds in DATASETS for t in results[ds]["engbert"]["tests"]]
    flips = [f for ds in DATASETS for f in results[ds]["pairwise"]["flips"]]
    primary_flips = [f for f in flips if f["primary"]]
    clear = [f for f in primary_flips if min(f["p_pub"], f["p_new"]) < 0.001 and max(f["p_pub"], f["p_new"]) >= ph.ALPHA]
    per_test = [x for ds in DATASETS for x in results[ds]["pairwise"]["per_test"]]
    views = {"correct": [x for x in per_test if x["primary"]], "printed": [x for x in per_test if x["procedure"] == "article"]}
    kw_n = [r["arms"]["pub"]["n"] for ds in DATASETS for r in bundles[ds]["omnibus"] if r["test"] == "Kruskal-Wallis"]
    borderline = {}
    for procedure in ph.PROCEDURES:
        friedman_flips = [f for f in flips if f["test"] == "Friedman" and f["procedure"] == procedure]
        near = [f for f in friedman_flips if min(f["p_pub"], f["p_new"]) >= 0.01 and max(f["p_pub"], f["p_new"]) < 0.10]
        borderline[procedure] = (len(near), len(friedman_flips))
    claim_entries = [e for ds in DATASETS for e in results[ds]["claims"]]
    stated = [e for e in claim_entries if e["stated"]]
    block_checks = [res["block_check"] for ds in DATASETS for r in bundles[ds]["omnibus"] if r["test"] == "Friedman"
                    for res in r["arms"].values() if res.get("block_check") == res.get("block_check")]
    return {
        "checks": load_checks(), "block_check_max": max(block_checks, default=float("nan")), "block_check_n": len(block_checks),
        "focus": focus, "tests": tests, "flips": flips, "clear_flips": clear, "flip_views": views, "borderline": borderline,
        "clear_all_dunn": bool(clear) and all(f["test"] == "Kruskal-Wallis" for f in clear),
        "clear_engbert_or_nh": bool(clear) and all("engbert" in f["pair"] or "nh" in f["pair"] for f in clear),
        "kw_n": (min(kw_n), max(kw_n)) if kw_n else None,
        "moves": Counter((f["leader_pub"], f["leader_new"]) for f in focus),
        "significant": [f for f in focus if f["n_significant"] > 0],
        "equivalent": [f for f in focus if f["equivalent_at_reference"]],
        "inconclusive": [f for f in focus if not f["equivalent_at_reference"] and f["n_significant"] == 0],
        "leaning": [f for f in focus if f["rival_ahead_new"] and f["arms"]["new"]["p_direct"] < 0.10],
        "smallest_holm": min((f["p_direct_holm_new"] for f in focus), default=float("nan")),
        "direct_smallest": min((f["arms"]["new"]["p_direct_smallest"] for f in focus), default=float("nan")),
        "direct_zero_pairs": [f for f in focus if f["arms"]["new"]["n_zero"] > 0],
        "contrast": contrast_facts(results, bundles),
        "claim_entries": claim_entries, "claims_stated": stated,
        "claim_outcomes": Counter(ac.claim_outcome(e) for e in stated),
        "claim_outcomes_all": Counter(ac.claim_outcome(e) for e in claim_entries),
    }


def flip_total(facts: dict, view: str, key: str, dataset: Optional[str] = None) -> int:
    """ Pairwise cells (`key`: cells, sig_to_ns, ns_to_sig, reversed) between the arms, summed over the datasets or for one:
    the `correct` view (block-aware Friedman post-hoc, Dunn after Kruskal-Wallis) or the `printed` one (the article's). """
    return sum(x[key] for x in facts["flip_views"][view] if dataset in (None, x["dataset"]))


def validation_totals(results: Dict[str, dict]) -> dict:
    """ How well the published code reproduces the article's printed pairwise tables, per procedure. """
    validation = [v for ds in DATASETS for v in results[ds]["validation"]]
    friedman = [v for v in validation if v["test"] == "friedman"]

    def s(vs: List[dict], key: str) -> int:
        return sum(v[key] for v in vs)

    return {"validation": validation, "friedman": friedman, "kruskal": [v for v in validation if v["test"] == "kruskal"],
            "cells": s(validation, "article_total"), "p": s(validation, "article_match"), "markers": s(validation, "marker_match"),
            "friedman_cells": s(friedman, "article_total"), "block_p": s(friedman, "block_match"),
            "block_markers": s(friedman, "block_marker_match"), "block_trivial": s(friedman, "block_match_trivial"),
            "contradictions": s(validation, "printed_inconsistent")}


def _tied_for_first(ranks: Dict[str, float]) -> bool:
    top = max(ranks.values())
    return sum(1 for v in ranks.values() if round(v - top, 9) == 0) > 1


def claim_counts(results: Dict[str, dict]) -> Dict[str, dict]:
    """ Per dataset: the Friedman tests in which Engbert has the highest mean rank, and those in which no detector is
    significantly ahead of Engbert, per arm and post-hoc procedure. """
    out = {}
    for ds in DATASETS:
        tests = results[ds]["engbert"]["tests"]
        out[ds] = {"n": len(tests),
                   "top": {arm: sum(t["arms"][arm]["leader"] == ph.ENGBERT for t in tests) for arm in ("pub", "new")},
                   "top_tied": {arm: sum(t["arms"][arm]["leader"] == ph.ENGBERT and _tied_for_first(t["arms"][arm]["mean_ranks"]) for t in tests)
                                for arm in ("pub", "new")},
                   **{procedure: {arm: sum(t["arms"][arm][procedure]["matched_or_outperforms_all"] for t in tests)
                                  for arm in ("pub", "new")} for procedure in ph.PROCEDURES}}
    return out


########################################################################################################################
# the article's post-hoc test was the wrong one
########################################################################################################################

def by_table_rows(results: Dict[str, dict], facts: dict) -> str:
    meta = {v["label"]: v for ds in DATASETS for v in results[ds]["validation"] if v["test"] == "friedman"}
    groups = defaultdict(list)
    for c in facts["contrast"]["printed_cells"]:
        groups[c["label"]].append(c)
    rows = []
    for label in PRINTED_POSTHOC:
        if label not in groups:
            continue
        n = ph.contrast_counts(groups[label])
        v = meta[label]
        rows.append(
            f'<tr><td>Appendix {esc(label)}<small>{DATASET_LABEL[v["dataset"]]}, {esc(v["measure"])}</small></td>'
            f'<td class="n">{n["cells"]}</td><td class="n">{n["sig_article"]}</td><td class="n">{n["sig_block"]}</td>'
            f'<td class="n">{n["ns_to_sig"]}</td><td class="n">{n["sig_to_ns"]}</td><td class="n">{n["tier_change"]}</td>'
            f'<td class="n">{n["order_flip"]}</td></tr>')
    t = facts["contrast"]["printed"]
    rows.append(
        f'<tr class="sep"><td><b>All printed Friedman tables</b></td><td class="n"><b>{t["cells"]}</b></td><td class="n"><b>{t["sig_article"]}</b></td>'
        f'<td class="n"><b>{t["sig_block"]}</b></td><td class="n"><b>{t["ns_to_sig"]}</b></td><td class="n"><b>{t["sig_to_ns"]}</b></td>'
        f'<td class="n"><b>{t["tier_change"]}</b></td><td class="n"><b>{t["order_flip"]}</b></td></tr>')
    return table([th("Printed table"), th("Cells", "n"), th("Significant<br>as printed", "n"), th("Significant,<br>correct test", "n"),
                  th("Become<br>significant", "n"), th("Lose<br>significance", "n"), th("Marker level<br>changes", "n"),
                  th("Order of the<br>pair reverses", "n")], rows, classes="wrap")


def fail_text(check: dict, with_measure: bool) -> str:
    """ One failing pair comparison of a statement, in words. """
    a, b = det_name(check["a"]), det_name(check["b"])
    where = f" [{check['measure']}]" if with_measure else ""
    if check["kind"] == "not_consistent":
        return f"{a} vs {b}: significant on every measure"
    marginal = ", marginal" if ph.ALPHA <= check["p"] < ph.MARGINAL_ALPHA else ""
    ahead = a if check.get("a_ahead") else b
    return f"{a} vs {b}{where}: p {fp(check['p'])}{marginal}, {ahead} ahead"


def fail_cell(summary: dict, with_measure: bool) -> str:
    fails = summary["failures"]
    shown = "<br>".join(esc_html(fail_text(f, with_measure)) for f in fails[:4])
    more = f"<br>and {len(fails) - 4} more" if len(fails) > 4 else ""
    return f'{ratio_chip(summary["ok"], summary["n"])}' + (f"<small>{shown}{more}</small>" if fails else "")


def esc_html(text: str) -> str:
    """ `fp` returns an HTML entity for tiny p-values; everything else in a failure text is plain. """
    return text.replace("&", "&amp;").replace("&amp;lt;", "&lt;")


def claims_table(entries: List[dict]) -> str:
    rows = []
    for e in entries:
        many = e["n_tests"] > 1
        label, kind = OUTCOME_CHIP[ac.claim_outcome(e)]
        v1_ok = ac.claim_v1_outcome(e) == "holds"
        v1_badge = chip("holds in v1.0", "ok") if v1_ok else chip("fails in v1.0", "warn")
        extension = "" if e["stated"] else f' {chip("extension", "")}'
        rows.append(
            f'<tr><td>{esc(e["key"])}<small>{esc(e["where"])} &middot; {esc(e["source"])}</small></td>'
            f'<td>{esc(e["statement"])}</td><td class="c"><span class="gt">{esc(e["gt"])}</span>{extension}</td>'
            f'<td class="c">{fail_cell(e["article"], many)}</td><td class="c">{fail_cell(e["block"], many)}</td>'
            f'<td class="c">{fail_cell(e["block_new"], many)}</td><td>{chip(label, kind)}<br>{v1_badge}</td></tr>')
    return table([th("Statement"), th("Says"), th("GT", "c"), th("As printed<br>(article's test)", "c"),
                  th("Correct test", "c"), th("Correct test,<br>v1.0", "c"), th("Outcome<br>(published / v1.0)")], rows, classes="wrap")


def evidence_block(results: Dict[str, dict]) -> str:
    """ Which test produced the article's printed pairwise tables (798 cells parsed from the supplement). """
    vt = validation_totals(results)
    validation, friedman, kruskal = vt["validation"], vt["friedman"], vt["kruskal"]

    def s(vs: List[dict], key: str) -> int:
        return sum(v[key] for v in vs)

    mismatches = [dict(m, label=v["label"], measure=v["measure"]) for v in validation for m in v["mismatches"]]
    contradict = [m for m in mismatches if not m["printed_self_consistent"]]
    other = [m for m in mismatches if m["printed_self_consistent"]]
    small = [m for m in other if m["abs_diff"] <= 0.01]
    big = [m for m in other if m["abs_diff"] > 0.01]
    per_table = []
    for v in validation:
        block = (("n/a", "n/a") if v["test"] == "kruskal"
                 else (ratio_chip(v["block_match"], v["block_total"]), ratio_chip(v["block_marker_match"], v["block_marker_total"])))
        per_table.append(
            f'<tr><td>Appendix {esc(v["label"])}<small>{DATASET_LABEL[v["dataset"]]}, {esc(v["measure"])}</small></td>'
            f'<td class="c">{ratio_chip(v["article_match"], v["article_total"])}</td><td class="c">{ratio_chip(v["marker_match"], v["marker_total"])}</td>'
            f'<td class="c">{block[0]}</td><td class="c">{block[1]}</td><td class="n">{v["printed_inconsistent"]}</td></tr>')

    contradict_where = ", ".join(sorted({f"Appendix {m['label']} GT {m['gt']}" for m in contradict}))
    contradict_agree = all(m["rerun_marker"] == m["printed_marker"] for m in contradict)
    contradict_remodnav = sum(1 for m in contradict if "remodnav" in m["pair"])

    def cell_text(m: dict) -> str:
        a, b = m["pair"]
        return (f'<li>Appendix {esc(m["label"])} ({esc(m["measure"])}), GT {esc(m["gt"])}, {esc(det_name(a))} vs {esc(det_name(b))}: printed p '
                f'{esc(printed_text(m["printed_p"]))} next to the marker {esc(m["printed_marker"])}; re-run p {fnum(m["rerun_p"], 4)}.</li>')

    def big_text(m: dict) -> str:
        a, b = m["pair"]
        return (f'Appendix {esc(m["label"])} GT {esc(m["gt"])}, {esc(det_name(a))} vs {esc(det_name(b))}: printed {esc(printed_text(m["printed_p"]))}, '
                f're-run {fnum(m["rerun_p"], 4)}')

    rows = [
        f'<tr><td>Friedman tables<small>{len(friedman)} tables</small></td><td class="n">{s(friedman, "article_total")}</td>'
        f'<td class="n">{s(friedman, "article_match")}</td><td class="n">{s(friedman, "marker_match")}</td>'
        f'<td class="n">{s(friedman, "block_match")}</td><td class="n">{s(friedman, "block_marker_match")}</td></tr>',
        f'<tr><td>Kruskal-Wallis tables<small>{len(kruskal)} tables, Dunn</small></td><td class="n">{s(kruskal, "article_total")}</td>'
        f'<td class="n">{s(kruskal, "article_match")}</td><td class="n">{s(kruskal, "marker_match")}</td><td class="n">n/a</td><td class="n">n/a</td></tr>',
    ]
    big_line = (f"{len(big)} differ more, by up to {fnum(max(m['abs_diff'] for m in big), 2)}, always on the same side of p = 0.05."
                f'<details><summary>The {len(big)} larger differences</summary><div class="inner"><ul class="findings">'
                + "".join(f"<li>{big_text(m)}</li>" for m in big) + "</ul></div></details>" if big
                else "none differs by more than that.")
    remodnav_phrase = ("all of them involve REMoDNaV" if contradict_remodnav == len(contradict)
                       else f"{contradict_remodnav} of them involve REMoDNaV")
    return f"""
<h3 id="posthoc-method">How we know which test produced the printed tables <span class="ref">all {vt["cells"]} printed pairwise cells</span></h3>
<p class="note">The article's text describes the post-hoc test as the Wilcoxon-Nemenyi-McDonald-Thompson test, "also known as Tukey's honestly
significant difference", and the supplement calls it TukeyHSD. That test ranks within each recording. Both procedures were run on the published code and
compared with every printed cell: the article's procedure with all {vt["cells"]}, the block-aware one with the {vt["friedman_cells"]} cells of the Friedman tables.</p>
{table([th("Printed tables"), th("Cells", "n"), th("p-values reproduced<br>article's code", "n"), th("Markers reproduced<br>article's code", "n"),
        th("p-values reproduced<br>block-aware", "n"), th("Markers reproduced<br>block-aware", "n")], rows, classes="wrap")}
<p class="note">The article's code path reproduces {vt["markers"]} of {vt["cells"]} printed significance markers and {vt["p"]} of {vt["cells"]} printed p-values. The block-aware test
reproduces {s(friedman, "block_match")} of {s(friedman, "article_total")} p-values on the Friedman tables ({s(friedman, "block_match_trivial")} of them cells that print as
&lt;0.0001 or 1.0000) and {s(friedman, "block_marker_match")} of {s(friedman, "article_total")} markers.</p>
<ul class="findings">
<li><b>{len(contradict)} printed cells contradict themselves:</b> the p-value printed for the pair disagrees with the marker printed for the same pair on the other side of the
diagonal ({esc(contradict_where)}; {remodnav_phrase}).{" The re-run agrees with the printed markers." if contradict_agree else ""}
<details><summary>All {len(contradict)} cells</summary><div class="inner"><ul class="findings">{"".join(cell_text(m) for m in contradict)}</ul></div></details></li>
<li><b>{len(other)} more printed p-values differ from the re-run but never change the marker.</b> {len(small)} differ by at most 0.01 (typically the third decimal); {big_line}</li>
</ul>
<details><summary>Table by table</summary><div class="inner">{table([th("Printed table"), th("p-values<br>article's code", "c"), th("Markers<br>article's code", "c"), th("p-values<br>block-aware", "c"),
        th("Markers<br>block-aware", "c"), th("Self-contradicting<br>cells", "n")], per_table, classes="wrap")}</div></details>"""


def section_error(results: Dict[str, dict], facts: dict) -> str:
    c = facts["contrast"]
    t = c["printed"]
    n_flip, n_tie = t["order_flip"], t["order_tie"]
    stated, outcomes = facts["claims_stated"], facts["claim_outcomes"]
    entries = facts["claim_entries"]
    not_both = [e for e in entries if ac.claim_outcome(e) != "both" or ac.claim_v1_outcome(e) != "holds"]
    both_list = ", ".join(
        f'{e["key"]} {e["gt"]}' for e in entries if ac.claim_outcome(e) == "both" and ac.claim_v1_outcome(e) == "holds"
    )
    changed = outcomes["only_correct"] + outcomes["only_printed"]
    a, b = c["extreme"]["pair"]
    ahead, behind = (a, b) if c["extreme"]["gap_block"] > 0 else (b, a)
    won_a, won_b, n_rec = c["extreme_wins"]
    wins = won_a if ahead == a else won_b
    all_pub, all_new = c["all_pub"], c["all_new"]
    flip_where = ("none of which involves a significant result under either test" if t["flip_significant"] == 0
                  else f"{t['flip_significant']} of which involve a significant result")
    bl = c["by_label"]
    nld_note = (f"<li><b>Not encoded, because it is vague:</b> the remark that 1-NLD is less sensitive to performance differences than Cohen's kappa and MCC (p. 7). By the number of significant pairs it is much less "
                f"so with the correct test; significant cells as printed / with the correct test: kappa {bl['D3']['sig_article']} / {bl['D3']['sig_block']}, MCC {bl['D4']['sig_article']} / {bl['D4']['sig_block']}, "
                f"1-NLD {bl['D5']['sig_article']} / {bl['D5']['sig_block']}.</li>" if all(k in bl for k in ("D3", "D4", "D5")) else "")
    broken = [e for e in stated if ac.claim_outcome(e) == "only_printed"]
    broken_text = "; ".join(f'{e["where"]} ({e["gt"]}): {e["statement"]}' for e in broken)
    checks = facts["checks"]
    identical = facts["block_check_max"] == 0
    verified_text = (f"identical to a direct library call on the complete recordings in all {facts['block_check_n']} test-arm combinations" if identical
                     else f"within {facts['block_check_max']:.0e} of a direct library call on the complete recordings")
    if checks["verify"]:
        worst = max(max(v["block"], v["article"]) for v in checks["verify"].values())
        n_verified = sum(v["tests"] for v in checks["verify"].values())
        verified_text += (f", and both Nemenyi variants agree to {worst:.0e} with a from-scratch implementation (own ranks, studentized range by direct "
                          f"integration) on all {n_verified}")
    version_text = ""
    v = checks["versions"]
    if v:
        same = ("in all" if v["significance_differs"] == 0 else f"in {v['cells'] - v['significance_differs']:,} of")
        only_top = all(a == "***" and b == "**" for a, b, _ in v["by_marker"])
        version_text = (f" The result does not depend on the library version either: the repository's floor pin, scikit-posthocs 0.9.0, computes the same test with statsmodels' "
                        f"<code>psturng</code> (p-values clipped to [0.001, 0.9]) and gives the same significance at p = 0.05 {same} {v['cells']:,} cells"
                        + (f"; it can only print <code>**</code> where the current version prints <code>***</code> ({v['marker_differs']} cells)." if only_top and v["marker_differs"]
                           else "."))
    return f"""
<h2>The article's post-hoc test was the wrong one</h2>
<p class="lede">After every Friedman test, the published article's code (<code>friedman_nemenyi</code> in <code>analysis/statistics/_helpers.py</code>) called
<code>scikit_posthocs.posthoc_nemenyi</code>. That is Nemenyi's test for Kruskal-Wallis designs: it ranks all scores of all seven detectors as one pool and treats the
detectors as independent groups. A Friedman design has the recordings as blocks; its post-hoc test, <code>posthoc_nemenyi_friedman</code>, ranks the detectors within
each recording, and is the Wilcoxon-Nemenyi-McDonald-Thompson test the article's text says it used. The 15 printed Friedman post-hoc tables (Appendices D3 to D5, E3, E4, G3 to H4, I3 to I6,
K4, K5) and the statements built on them come from the wrong one. Every pairwise comparison was re-run with the right test, through the article's own statistics
functions, to see whether that matters. The Kruskal-Wallis tables (Appendix F3 to F6, HFC alignment) use Dunn's test, correct for independent groups, and are unaffected.</p>
<div class="callout warn"><p><b>It changes what is significant, not who is ahead.</b></p>
<ul class="findings">
<li><b>Significance.</b> Of the {t["cells"]} printed pairwise cells, {t["ns_to_sig"]} ({pct(t["ns_to_sig"], t["cells"])}) that the article prints as not significant are significant with the correct test; none of the
{t["sig_article"]} printed significant cells loses significance, and {t["tier_change"]} markers ({pct(t["tier_change"], t["cells"])}) change level.</li>
<li><b>Direction.</b> No significant result reverses. In {n_flip} cells the two procedures order the pair differently (a near-tie, p at least {math.floor(c["flip_min_p"] * 1000) / 1000:.3f} under both, mean within-recording rank gap at most
{fnum(c["flip_max_gap"], 2)}), {flip_where}{f", and {n_tie} more are exact ties under the correct test" if n_tie else ""}.</li>
<li><b>Statements.</b> Of the {len(stated)} statements the article makes on these tables, {outcomes["both"]} hold either way, {outcomes["only_correct"]} hold only with the correct test,
{outcomes["only_printed"]} only as printed and {outcomes["neither"]} under neither. The {outcomes["only_printed"]} that break are both "does not differ" statements: {esc(broken_text)}.</li>
</ul></div>
<dl class="facts">
  <div><dt>Printed pairwise cells</dt><dd>{t["cells"]}<small>15 Friedman tables, both annotators</small></dd></div>
  <div><dt>Not significant as printed, significant</dt><dd>{t["ns_to_sig"]}<small>with the correct test, {pct(t["ns_to_sig"], t["cells"])}</small></dd></div>
  <div><dt>Significant as printed, not significant</dt><dd>{t["sig_to_ns"]}<small>with the correct test</small></dd></div>
  <div><dt>Significant pairs that reverse order</dt><dd>{t["flip_significant"]}<small>{n_flip} non-significant near-ties swap</small></dd></div>
  <div><dt>Statements changed by the correct test</dt><dd>{changed} of {len(stated)}<small>{outcomes["only_correct"]} hold only with it, {outcomes["only_printed"]} only without</small></dd></div>
</dl>

<h3>Cell by cell: the printed Friedman tables <span class="ref">published code, article's test against the correct test</span></h3>
<p class="note">Each printed table has 21 pairs for each of the two annotators. A pair "becomes significant" when p is at or above 0.05 in the printed table (the article's test, reproduced
exactly) and below it with the block-aware test. "Order of the pair reverses" compares which detector is ahead: by the pooled ranks the article's test compares against the
within-recording ranks of the correct one. For every significant pair under either test the detector ahead also has the higher mean and the higher median score.
Over all {all_new["cells"]} cells of all 36 Friedman tests (the printed ones plus the f1 tests) v1.0 gives {all_new["ns_to_sig"]} cells that become significant and {all_new["sig_to_ns"]} that
{"lose" if all_new["sig_to_ns"] != 1 else "loses"} significance (published code: {all_pub["ns_to_sig"]} and {all_pub["sig_to_ns"]}).</p>
{by_table_rows(results, facts)}

<h3>Statements of the article that rest on these tables <span class="ref">{len(entries)} checks, {len(stated)} stated by the article</span></h3>
<p class="note">Only statements that name the detectors involved were encoded, each paraphrased with its location: {len(ac.CLAIMS)} statements, each checked for both annotators.
On Lund2013 the article gives the Fig. 4 and 5 statements for RA and says MN follows a similar pattern; for Fig. 2 and Appendix E it does not say which annotator, so RA (the one shown in the figures)
counts as stated and MN as an extension. The supplement states the HFC ones for both.
A statement holds when every pair comparison it requires does (significant with the right detector ahead, or not significant, at p = 0.05).
{outcomes["both"]} of the {len(stated)} stated statements hold either way. Holding either way, and not shown below: {esc(both_list)}. The other {len(not_both)} checks:</p>
{claims_table(not_both)}
<ul class="findings note">
<li><b>Holds only with the correct test</b> means the article's statement is supported by the right test but not by the table it printed (the printed p-value is marginal or not significant).</li>
<li><b>Breaks with the correct test</b> are the two statements that a pair does <i>not</i> differ: absence of significance is what the wrong, conservative test produces most easily.</li>
<li><b>Not supported either way</b> statements are not supported by the article's own printed tables either, so the procedure is not what fails there.</li>
{nld_note}</ul>

<h3>Why the wrong test misses differences <span class="ref">example from the article's data</span></h3>
<p class="note">Pooling all scores into one ranking lets the large differences between recordings, which the Friedman design exists to remove, swamp the smaller differences between detectors within a recording.
On {esc(c["extreme"]["measure"])} ({DATASET_LABEL[c["extreme"]["dataset"]]}, GT {esc(c["extreme"]["gt"])}), {esc(det_name(ahead))} scores higher than {esc(det_name(behind))} in {wins} of {n_rec} recordings:
p = {fp(c["extreme"]["p_article"])} in the printed table, p = {fp(c["extreme"]["p_block"])} with the correct test.</p>
<p class="note"><b>The fix</b> is a swap of the post-hoc call to <code>posthoc_nemenyi_friedman</code> on listwise-complete recordings, matching <code>friedmanchisquare(..., nan_policy="omit")</code>
(now fixed in <code>analysis/statistics/_helpers.py</code> in v1.0; the article's original <code>posthoc_nemenyi</code> call is in the same file at tag <code>v0.2.2</code>, and this audit keeps both in {code_link('posthoc_corrected.py')}). Every pairwise post-hoc p-value in this report comes from scikit-posthocs:
the article's procedure is its original <code>posthoc_nemenyi</code> call, and the correct one is <code>posthoc_nemenyi_friedman</code> run through the statistics functions, which return
the same Friedman statistics and p-values and differ only in the post-hoc matrices ({verified_text}).</p>
<p class="note"><b>Robustness.</b> Many recordings contain exact ties between detectors ({c["recordings_with_ties"]} of {c["recordings"]} recording-level score sets in the published code, for example I-VT and I-VVT when there is
no smooth pursuit) and scikit-posthocs' block-aware test does not correct for ties; adding Friedman's tie correction (own code, not in the library) changes the significance of
{all_pub["tie_gain"] + all_pub["tie_loss"]} of the {all_pub["cells"]} published-code cells ({all_pub["tie_gain"]} gained, {all_pub["tie_loss"]} lost).{version_text}</p>
{evidence_block(results)}"""


########################################################################################################################
# is Engbert really overtaken?
########################################################################################################################

def test_cell(f: dict) -> str:
    return (f'<td>{DATASET_LABEL[f["dataset"]]}, {esc(f["measure"])}'
            f'<small>{esc(f["item"])} &middot; GT {esc(f["gt"])} &middot; N={f["arms"]["new"]["n"]}</small></td>')


def significance_table(focus: List[dict]) -> str:
    rows = []
    for f in focus:
        new = f["arms"]["new"]
        nemenyi_sig = new["p_block"] < ph.ALPHA or new["p_article"] < ph.ALPHA
        verdict = chip("significant", "bad") if nemenyi_sig else chip("not significant", "ok")
        rows.append(
            f'<tr>{test_cell(f)}<td class="c">{pair(det_name(f["leader_pub"]), det_name(f["leader_new"]))}</td>'
            f'<td class="n">{fnum(new["rank_engbert"], 2)} vs {fnum(new["rank_rival"], 2)}</td>'
            f'<td class="n">{fp(new["p_block"])} / {fp(new["p_article"])}</td>'
            f'<td class="n">{fp(new["p_direct"])}<small>Holm {fp(f["p_direct_holm_new"])}</small></td>'
            f'<td class="c">{verdict}</td></tr>')
    headers = [th("Test"), th("Top-ranked<br>published to v1.0", "c"), th("Mean rank<br>Engbert vs rival", "n"),
               th("Nemenyi p<br>correct / as printed", "n"), th("Paired Wilcoxon p<br>(exploratory)", "n"), th("Verdict", "c")]
    return table(headers, rows)


def equivalence_table(focus: List[dict]) -> str:
    rows = []
    for f in focus:
        new = f["arms"]["new"]
        lo, hi = new["ci95"]
        verdict = (chip(f"equivalent within {PLUS_MINUS}{REFERENCE} SD", "ok") if f["equivalent_at_reference"]
                   else chip("equivalence not shown", "warn"))
        rows.append(
            f'<tr>{test_cell(f)}'
            f'<td class="n">{fnum(new["hl"], 3, True)}<small>95% CI (unadjusted) {fnum(lo, 3, True)} to {fnum(hi, 3, True)}</small></td>'
            f'<td class="n">{fnum(new["equivalence_margin"], 3)}<small>{fnum(new["equivalence_margin_sd"], 2)} SD</small></td>'
            f'<td>{verdict}</td></tr>')
    headers = [th("Test"), th("Median difference<br>Engbert minus rival", "n"), th("Smallest<br>equivalence margin", "n"), th("Verdict")]
    return table(headers, rows)


def answer_block(facts: dict) -> str:
    focus, tests = facts["focus"], facts["tests"]
    moves = ", ".join(f"{det_name(a)} to {det_name(b)} in {n}" for (a, b), n in facts["moves"].most_common())
    n_eq = len(facts["equivalent"])
    n_w_sig = len(facts["significant"])
    min_block_p = min((f["arms"]["new"]["p_block"] for f in focus), default=float("nan"))
    min_art_p = min((f["arms"]["new"]["p_article"] for f in focus), default=float("nan"))
    n_nemenyi_sig = sum(1 for f in focus if f["arms"]["new"]["p_block"] < ph.ALPHA or f["arms"]["new"]["p_article"] < ph.ALPHA)
    n_neither = sum(
        1 for f in focus
        if not f["equivalent_at_reference"] and f["arms"]["new"]["p_block"] >= ph.ALPHA and f["arms"]["new"]["p_article"] >= ph.ALPHA
    )
    zero_pairs = facts["direct_zero_pairs"]
    zero_note = (f" The paired test is scipy's default, which is exact unless two detectors score identically on a recording ({len(zero_pairs)} of the {len(focus)} pairs), "
                 f"where it uses a normal approximation; recomputing it with the exact Pratt distribution or with the zero differences dropped never gives a p-value below "
                 f"{facts['direct_smallest']:.2g}." if zero_pairs else "")
    if n_nemenyi_sig == 0:
        verdict_box = (
            f'<div class="callout ok"><p><b>No overtake.</b> Although the top-ranked detector changes in {len(focus)} of {len(tests)} '
            f'Friedman tests, none of these rank changes holds significance in post-hoc pairwise tests '
            f'(p &ge; {fnum(min_block_p, 3)} under the block-aware Nemenyi test; p &ge; {fnum(min_art_p, 3)} under the article\'s Nemenyi test).</p></div>'
        )
    else:
        verdict_box = (
            f'<div class="callout warn"><p><b>{n_nemenyi_sig} of {len(focus)} rank-1 changes reach significance in a seven-detector post-hoc test.</b></p></div>'
        )
    details_para = (
        f'<p class="note"><b>Details &amp; equivalence.</b> Across all {len(focus)} rank-1 changes, neither the block-aware Nemenyi test '
        f'(smallest p = {fnum(min_block_p, 3)}) nor the article\'s independent-groups Nemenyi test (smallest p = {fnum(min_art_p, 3)}) '
        f'finds a significant difference between the displaced leader and the new top-ranked detector. In {n_eq} of the {len(focus)} tests, '
        f'the two detectors are statistically equivalent within {PLUS_MINUS}{REFERENCE} SD of the per-recording scores (the exact 90% '
        f'Hodges-Lehmann interval lies inside the margin)'
        + (f', and in the remaining {n_neither} neither a post-hoc difference nor equivalence within {PLUS_MINUS}{REFERENCE} SD is established.' if n_neither else '.')
        + ' Non-significance is not equivalence, so the second table below reports the smallest margin within which each pair could be called equivalent.</p>'
    )
    if n_w_sig > 0:
        sig_holm = [f["p_direct_holm_new"] for f in facts["significant"]]
        wilcoxon_note = (
            f'in this isolated two-detector check (Holm-adjusted across the {len(focus)} rank-1 changes), '
            f'{n_w_sig} HFC sample-level (Appendix I2) pairs reach p = {fnum(min(sig_holm), 3)} to {fnum(max(sig_holm), 3)} (N = 10 recordings), '
            f'while the other {len(focus) - n_w_sig} pairs do not'
        )
    else:
        wilcoxon_note = (
            f'even in this isolated two-detector check (Holm-adjusted across the {len(focus)} rank-1 changes), '
            f'no pair reaches p &lt; 0.05 (smallest Holm p = {fnum(facts["smallest_holm"], 3)})'
        )
    wilcoxon_box = (
        f'<div class="callout warn"><p><b>Caveat on the exploratory paired Wilcoxon column.</b> Because seven-detector Nemenyi has low power at '
        f'N = 10, k = 7, the table below also lists an isolated two-detector paired Wilcoxon test ({wilcoxon_note}). '
        f'Its statistical validity here is questionable: it steps outside the article\'s seven-detector statistical model and tests pairs '
        f'selected post-hoc <i>after</i> observing a rank-1 swap, so it is excluded from the Verdict column.</p></div>'
    )
    return f"""
<h2 id="engbert-h">Is Engbert really overtaken?</h2>
<p class="lede">The omnibus tests only say that the seven detectors differ. Which detector ranks first is a statement about mean ranks, so a change of the
top-ranked detector needs a pairwise test before it counts as an overtake. In {len(focus)} of {len(tests)} Friedman tests v1.0 changes
the top-ranked detector ({moves}). Each of them is tested here with the correct post-hoc test, then the article's claim about Engbert is re-checked across all {len(tests)} tests.</p>
{verdict_box}
{details_para}
{wilcoxon_box}

<h3>Is the detector that now ranks first significantly better? <span class="ref">the {len(focus)} tests where the top-ranked detector changes</span></h3>
{significance_table(focus)}
<ul class="findings note">
<li><b>Values</b> are for v1.0, except the left side of the top-ranked column (published code). Mean ranks come from the omnibus Friedman test (7 = best).</li>
<li><b>Nemenyi p</b> is the seven-detector post-hoc p-value for the pair, already corrected for all 21 pairs: first the correct, block-aware test, then the article's independent-groups test. The Verdict column reflects these seven-detector post-hoc tests only.</li>
<li><b>Paired Wilcoxon p</b> is an exploratory two-detector sensitivity check on the per-recording scores the Friedman test ranks (two-sided, Pratt zeros; Holm-adjusted across the {len(focus)} tests in the table).{zero_note}</li>
</ul>
<h3>Are the two detectors equivalent instead? <span class="ref">exact Hodges-Lehmann intervals</span></h3>
{equivalence_table(focus)}
<ul class="findings note">
<li><b>Median difference</b> is the Hodges-Lehmann estimate of Engbert minus the rival, with its exact 95% interval. These intervals are per pair and not adjusted for the {len(focus)} pairs; post-hoc significance is judged by the seven-detector Nemenyi tests in the previous table, not by whether an unadjusted interval excludes zero.</li>
<li><b>Smallest equivalence margin</b> is the larger absolute end of the exact 90% interval, in score units and in pooled standard deviations of the two detectors' per-recording scores. Equivalence can be claimed
at any margin at least that large; the verdict applies the {PLUS_MINUS}{REFERENCE} SD convention.</li>
</ul>"""


########################################################################################################################
# the article's claim about Engbert
########################################################################################################################

def claim_table(results: Dict[str, dict]) -> str:
    counts = claim_counts(results)
    rows = []
    for ds in DATASETS:
        c = counts[ds]
        tie_note = (f'<small>of which tied with another detector: {c["top_tied"]["pub"]} to {c["top_tied"]["new"]}</small>'
                    if c["top_tied"]["pub"] or c["top_tied"]["new"] else "")
        cells = [pair(f'{c["top"]["pub"]} of {c["n"]}', f'{c["top"]["new"]} of {c["n"]}') + tie_note]
        cells += [pair(f'{c[p]["pub"]} of {c["n"]}', f'{c[p]["new"]} of {c["n"]}') for p in ph.PROCEDURES]
        rows.append(f'<tr><td>{DATASET_LABEL[ds]}<small>{c["n"]} Friedman tests</small></td>'
                    + "".join(f'<td class="c">{x}</td>' for x in cells) + "</tr>")
    return table([th("Dataset"), th("Engbert has the<br>highest mean rank", "c"),
                  th("No detector significantly ahead<br>correct post-hoc test", "c"),
                  th("No detector significantly ahead<br>as printed (article's test)", "c")], rows, classes="wrap")


def ahead_text(status: dict) -> str:
    ahead = status["outperformed_by"] + status["marginally_outperformed_by"]
    if not ahead:
        return chip("none", "ok")
    return "<br>".join(f'{esc(det_name(d))}<small>p {fp(status["p_vs_others"][d])} {esc(ph.marker(status["p_vs_others"][d]))}</small>' for d in ahead)


def exceptions(results: Dict[str, dict]) -> List[tuple]:
    """ (dataset, test, procedure) where a detector is ahead of Engbert at the article's marginal level in either arm. """
    return [(ds, t, procedure) for ds in DATASETS for t in results[ds]["engbert"]["tests"] for procedure in ph.PROCEDURES
            if any(t["arms"][arm][procedure]["outperformed_by"] or t["arms"][arm][procedure]["marginally_outperformed_by"]
                   for arm in ("pub", "new"))]


def exception_table(rows_spec: List[tuple]) -> str:
    if not rows_spec:
        return '<p class="note">No test has a detector ahead of Engbert at the 0.075 level in either arm.</p>'
    rows = [f'<tr><td>{DATASET_LABEL[ds]}<small>{esc(t["item"])}, {esc(t["measure"])}</small></td>'
            f'<td class="c"><span class="gt">{esc(t["gt"])}</span></td><td>{esc(POSTHOC_LABEL[("Friedman", procedure)])}</td>'
            f'<td>{ahead_text(t["arms"]["pub"][procedure])}</td><td>{ahead_text(t["arms"]["new"][procedure])}</td></tr>'
            for ds, t, procedure in rows_spec]
    return table([th("Test"), th("GT", "c"), th("Post-hoc test"), th("Ahead of Engbert, published code"),
                  th("Ahead of Engbert, v1.0")], rows, classes="wrap")


def section_claim(results: Dict[str, dict]) -> str:
    counts = claim_counts(results)
    total = sum(counts[ds]["n"] for ds in DATASETS)

    def held(procedure: str, arm: str) -> int:
        return sum(counts[ds][procedure][arm] for ds in DATASETS)

    spec = exceptions(results)
    saccade_offset = any("Saccade offset" in t["measure"] for _, t, _ in spec)
    article_note = (" The article itself reports the saccade-offset case: in its Fig. 5 discussion REMoDNaV is the top performer and Engbert an intermediate one."
                    if saccade_offset else "")
    return f"""
<h3 id="engbert-claim">Does the article's claim about Engbert still hold? <span class="ref">Abstract and Discussion</span></h3>
<div class="callout ok"><p><b>Yes.</b> The article states that Engbert's algorithm "consistently matched or outperformed all other detectors in both datasets". Read operationally: <b>in no post-hoc comparison of a Friedman test does another detector rank significantly above Engbert</b> (p &lt; 0.05). Over all {total} Friedman tests, the claim holds in {held("block", "pub")} before and {held("block", "new")} after the fixes with the correct post-hoc test.</p></div>
{ARM_LEGEND}
{claim_table(results)}
<h4 class="sub">Every test in which a detector is ahead of Engbert at the article's marginal level (p &lt; 0.075)</h4>
{exception_table(spec)}
<p class="note">Markers follow the article's legend (&dagger; p &lt; 0.075, * p &lt; 0.05, ** p &lt; 0.01, *** p &lt; 0.001); only p &lt; 0.05 counts against the claim.{article_note}
With the correct test the exceptions are the same two Lund2013 saccade-offset tests in both arms, and the fixes change none of them.</p>"""


########################################################################################################################
# pairwise flips between the arms
########################################################################################################################

def flip_summary_table(results: Dict[str, dict]) -> str:
    groups = defaultdict(Counter)
    for ds in DATASETS:
        for x in results[ds]["pairwise"]["per_test"]:
            groups[(ds, x["test"], x["procedure"])].update(cells=x["cells"], lose=x["sig_to_ns"], gain=x["ns_to_sig"], reversed=x["reversed"])
    rows = []
    for ds in DATASETS:
        for test in ("Friedman", "Kruskal-Wallis"):
            for procedure in ph.PROCEDURES:
                g = groups.get((ds, test, procedure))
                if not g:
                    continue
                rows.append(
                    f'<tr><td>{DATASET_LABEL[ds]}</td><td>{test}</td><td>{esc(POSTHOC_LABEL[(test, procedure)])}</td>'
                    f'<td class="n">{g["cells"]}</td><td class="n">{g["lose"]}</td><td class="n">{g["gain"]}</td><td class="n">{g["reversed"]}</td></tr>')
    return table([th("Dataset"), th("Omnibus test"), th("Post-hoc test"), th("Pairwise cells", "n"),
                  th("Lose significance", "n"), th("Gain significance", "n"), th("Reverse direction", "n")], rows, classes="wrap")


def flip_row(f: dict) -> str:
    kind = {"sig_to_ns": chip("loses significance", "warn"), "ns_to_sig": chip("gains significance", "warn"),
            "reversed": chip("reverses", "bad")}[f["kind"]]
    a, b = f["pair"]
    return (f'<tr><td>{DATASET_LABEL[f["dataset"]]}<small>{esc(f["item"])}, {esc(f["measure"])}</small></td>'
            f'<td class="c"><span class="gt">{esc(f["gt"])}</span></td><td>{esc(det_name(a))} vs {esc(det_name(b))}</td>'
            f'<td>{esc(POSTHOC_LABEL[(f["test"], f["procedure"])])}</td>'
            f'<td class="n">{pair(fp(f["p_pub"]), fp(f["p_new"]))}</td><td class="c">{kind}</td></tr>')


def flip_table(flips: List[dict]) -> str:
    order = sorted(flips, key=lambda f: (DATASETS.index(f["dataset"]), list(ph.PROCEDURES).index(f["procedure"]),
                                         f["test"], f["item"], f["measure"], f["gt"], f["pair"]))
    return table([th("Test"), th("GT", "c"), th("Pair"), th("Post-hoc test"), th("p, published to v1.0", "n"), th("", "c")],
                 [flip_row(f) for f in order], classes="wrap")


def clear_flip_description(facts: dict) -> str:
    """ What the clear flips are (one p-value below 0.001 and the other above 0.05, with the correct post-hoc tests): which test family they come
    from, and how many involve Engbert or NH. """
    clear = facts["clear_flips"]
    n_friedman = sum(1 for f in clear if f["test"] == "Friedman")
    n_dunn = len(clear) - n_friedman
    plural = "s" if n_friedman != 1 else ""
    where = ("all Dunn cells on temporal alignment" if n_friedman == 0 else f"{n_friedman} Friedman post-hoc cell{plural}" if n_dunn == 0
             else f"{n_dunn} Dunn cells on temporal alignment and {n_friedman} Friedman post-hoc cell{plural}")
    involving = sum(1 for f in clear if ph.ENGBERT in f["pair"] or "nh" in f["pair"])
    who = " that involve Engbert or NH" if involving == len(clear) else f"; {involving} of them involve Engbert or NH"
    return where + who


def clear_flip_kinds(facts: dict) -> tuple:
    """ The sentences about what the clear flips change, from the flips themselves: the Friedman ones are named, the Dunn ones are about timing
    distributions, and whether any reverses which detector is better. """
    clear = facts["clear_flips"]
    friedman = [f for f in clear if f["test"] == "Friedman"]
    n_dunn = len(clear) - len(friedman)
    parts = []
    if not friedman:
        parts.append("None comes from a Friedman post-hoc test, so the choice of Friedman post-hoc test does not touch them.")
    else:
        named = "; ".join(f'{esc(f["measure"])}, GT {esc(f["gt"])}, {esc(det_name(f["pair"][0]))} vs {esc(det_name(f["pair"][1]))}: '
                          f'p {fp(f["p_pub"])} {PAIR_ARROW} {fp(f["p_new"])}' for f in friedman)
        parts.append(f"{len(friedman)} of them {'comes' if len(friedman) == 1 else 'come'} from a Friedman post-hoc test ({named}), so the choice of Friedman "
                     "post-hoc test can matter for it.")
    reversing = sum(1 for f in clear if f["kind"] == "reversed")
    changes = (["each Dunn flip changes whether two timing distributions differ"] if n_dunn else []) + (
        ["each Friedman flip changes whether two detectors score differently"] if friedman else [])
    return (" ".join(parts), ("None of the clear Friedman flips changes which detector is better (direction is not computed for the Dunn flips)" if not reversing else f"{reversing} of the clear flips reverse which detector is better")
            + "; " + " and ".join(changes) + ".")


def section_flips(results: Dict[str, dict], facts: dict) -> str:
    flips, clear = facts["flips"], facts["clear_flips"]

    def total(view: str, key: str, dataset: Optional[str] = None) -> int:
        return flip_total(facts, view, key, dataset)

    near_c, total_c = facts["borderline"]["block"]
    near_a, total_a = facts["borderline"]["article"]
    involved = Counter(d for f in clear for d in set(f["pair"]) if d in (ph.ENGBERT, "nh"))
    n_lo, n_hi = facts["kw_n"] or (0, 0)
    description = clear_flip_description(facts)
    involves_split = (f" ({', '.join(f'{det_name(d)} in {involved[d]} of {len(clear)}' for d in (ph.ENGBERT, 'nh'))})" if facts["clear_engbert_or_nh"] else "")
    source_text, change_text = clear_flip_kinds(facts)
    dunn_text = (f" Each Dunn test compares {n_lo:,} to {n_hi:,} matched timing errors in the published code (all seven detectors together) as if they were independent, so it can register "
                 "boundary shifts of a fraction of a sample." if any(f["test"] != "Friedman" for f in clear) else "")
    return f"""
<h3 id="flips">Pairwise cells that change significance <span class="ref">Appendices D3 to H4, I3 to I6, K4, K5</span></h3>
<p class="note">Every pairwise cell of every post-hoc table (21 pairs per test), published code against v1.0, at p = 0.05. With the correct post-hoc tests
(block-aware Nemenyi after Friedman, Dunn after Kruskal-Wallis) {total("correct", "sig_to_ns")} cells lose and {total("correct", "ns_to_sig")} gain significance
({total("correct", "sig_to_ns", "lund2013")} and {total("correct", "ns_to_sig", "lund2013")} on Lund2013, {total("correct", "sig_to_ns", "hfc")} and {total("correct", "ns_to_sig", "hfc")} on HFC, of
{total("correct", "cells"):,}); {total("correct", "reversed")} Friedman cells reverse direction (direction is not computed for the Dunn cells). With the article's Friedman post-hoc test the counts are {total("printed", "sig_to_ns")} and {total("printed", "ns_to_sig")}.</p>
{flip_summary_table(results)}
<div class="callout"><p><b>The flips come in two kinds.</b> In the Friedman post-hoc tables (agreement and sensitivity measures), {near_c} of the {total_c} flips with the correct test and
{near_a} of the {total_a} with the article's are borderline: both p-values lie between 0.01 and 0.10, so a marker changes while the evidence hardly does.
The {len(clear)} clear flips (one p-value below 0.001, the other above 0.05) are {description}{involves_split}. {source_text}{dunn_text} {change_text}</p></div>
<h4 class="sub">The {len(clear)} clear flips</h4>
{flip_table(clear)}
<details><summary>All {len(flips)} flipping cells, both post-hoc procedures</summary><div class="inner">{flip_table(flips)}</div></details>"""


def section_posthoc(results: Dict[str, dict], facts: dict) -> str:
    return (f'<section id="posthoc-error">{section_error(results, facts)}</section>'
            f'<section id="engbert">{answer_block(facts)}{section_claim(results)}{section_flips(results, facts)}</section>')
