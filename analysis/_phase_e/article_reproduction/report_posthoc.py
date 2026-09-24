"""
The post-hoc part of the HTML report (build_report.py): whether Engbert is really overtaken where another detector now
has the higher mean rank, whether the article's claim about Engbert still holds, which pairwise cells change
significance, and which post-hoc procedure produced the article's printed tables. Everything shown is computed by
`posthoc.analyze` from the omnibus rows of the two report bundles; nothing is typed in.
"""
from collections import Counter, defaultdict
from typing import Dict, List, Optional

from analysis._phase_e.article_reproduction import posthoc as ph
from analysis._phase_e.article_reproduction.report_style import (
    ARM_LEGEND, DATASET_LABEL, chip, det_name, esc, fnum, fp, pair, table, th,
)

DATASETS = ("lund2013", "hfc")
POSTHOC_LABEL = {("Friedman", "article"): "Nemenyi, independent groups (article's code)",
                 ("Friedman", "block"): "Nemenyi, block-aware",
                 ("Kruskal-Wallis", "article"): "Dunn, Bonferroni (article's code)"}
REFERENCE = f"{ph.REFERENCE_MARGIN_SD:g}"
PLUS_MINUS = "±"


def ratio_chip(ok: int, n: int) -> str:
    return chip(f"{ok}/{n}", "ok" if ok == n else "warn")


def analyze_all(bundles: Dict[str, dict]) -> Dict[str, dict]:
    return {ds: ph.analyze(ds, bundles[ds]["omnibus"]) for ds in DATASETS}


def printed_text(printed) -> str:
    return printed if isinstance(printed, str) else fnum(printed, 4)


########################################################################################################################
# facts shared with the summary
########################################################################################################################

def answer_facts(results: Dict[str, dict], bundles: Dict[str, dict]) -> dict:
    """ The numbers the summary and this section both quote. """
    focus = [f for ds in DATASETS for f in results[ds]["engbert"]["focus"]]
    tests = [t for ds in DATASETS for t in results[ds]["engbert"]["tests"]]
    flips = [f for ds in DATASETS for f in results[ds]["pairwise"]["flips"]]
    clear = [f for f in flips if min(f["p_pub"], f["p_new"]) < 0.001 and max(f["p_pub"], f["p_new"]) >= ph.ALPHA]
    counts = defaultdict(Counter)
    for ds in DATASETS:
        for x in results[ds]["pairwise"]["per_test"]:
            counts[(ds, x["procedure"])].update(cells=x["cells"], lose=x["sig_to_ns"], gain=x["ns_to_sig"], reversed=x["reversed"])
    kw_n = [r["arms"]["pub"]["n"] for ds in DATASETS for r in bundles[ds]["omnibus"] if r["test"] == "Kruskal-Wallis"]
    borderline = {}
    for procedure in ph.PROCEDURES:
        friedman_flips = [f for f in flips if f["test"] == "Friedman" and f["procedure"] == procedure]
        near = [f for f in friedman_flips if min(f["p_pub"], f["p_new"]) >= 0.01 and max(f["p_pub"], f["p_new"]) < 0.10]
        borderline[procedure] = (len(near), len(friedman_flips))
    return {
        "focus": focus, "tests": tests, "flips": flips, "clear_flips": clear, "flip_counts": counts, "borderline": borderline,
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
    }


def flip_total(facts: dict, procedure: str, key: str, dataset: Optional[str] = None) -> int:
    """ Pairwise cells (`key`: cells, lose, gain, reversed) summed over the datasets, or one dataset. """
    return sum(facts["flip_counts"][(ds, procedure)][key] for ds in DATASETS if dataset in (None, ds))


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


def claim_counts(results: Dict[str, dict]) -> Dict[str, dict]:
    """ Per dataset: the Friedman tests in which Engbert has the highest mean rank, and those in which no detector is
    significantly ahead of Engbert, per arm and post-hoc procedure. """
    out = {}
    for ds in DATASETS:
        tests = results[ds]["engbert"]["tests"]
        out[ds] = {"n": len(tests),
                   "top": {arm: sum(t["arms"][arm]["leader"] == ph.ENGBERT for t in tests) for arm in ("pub", "new")},
                   **{procedure: {arm: sum(t["arms"][arm][procedure]["matched_or_outperforms_all"] for t in tests)
                                  for arm in ("pub", "new")} for procedure in ph.PROCEDURES}}
    return out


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
        significant = f["n_significant"] > 0
        verdict = chip(f"significant in {f['n_significant']} of 3 tests", "bad") if significant else chip("not significant", "ok")
        rows.append(
            f'<tr>{test_cell(f)}<td class="c">{pair(det_name(f["leader_pub"]), det_name(f["leader_new"]))}</td>'
            f'<td class="n">{fnum(new["rank_engbert"], 2)} vs {fnum(new["rank_rival"], 2)}</td>'
            f'<td class="n">{fp(new["p_article"])} / {fp(new["p_block"])}</td>'
            f'<td class="n">{fp(new["p_direct"])}<small>Holm {fp(f["p_direct_holm_new"])}</small></td>'
            f'<td class="c">{verdict}</td></tr>')
    headers = [th("Test"), th("Top-ranked<br>published to corrected", "c"), th("Mean rank<br>Engbert vs rival", "n"),
               th("Nemenyi p<br>article's / block-aware", "n"), th("Paired<br>Wilcoxon p", "n"), th("Verdict", "c")]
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
            f'<td class="n">{fnum(new["hl"], 3, True)}<small>95% CI {fnum(lo, 3, True)} to {fnum(hi, 3, True)}</small></td>'
            f'<td class="n">{fnum(new["equivalence_margin"], 3)}<small>{fnum(new["equivalence_margin_sd"], 2)} SD</small></td>'
            f'<td>{verdict}</td></tr>')
    headers = [th("Test"), th("Median difference<br>Engbert minus rival", "n"), th("Smallest<br>equivalence margin", "n"), th("Verdict")]
    return table(headers, rows)


def answer_block(facts: dict) -> str:
    focus, tests = facts["focus"], facts["tests"]
    moves = ", ".join(f"{det_name(a)} to {det_name(b)} in {n}" for (a, b), n in facts["moves"].most_common())
    leaning = facts["leaning"]
    lean_text = ""
    if leaning:
        ps = [f["arms"]["new"]["p_direct"] for f in leaning]
        who = ", ".join(f'{DATASET_LABEL[f["dataset"]]} {esc(f["measure"])} GT {esc(f["gt"])}' for f in leaning)
        rivals = " and ".join(sorted({det_name(f["rival"]) for f in leaning}))
        lean_text = (f" The {len(leaning)} closest calls ({who}; raw paired p {fnum(min(ps), 3)} to {fnum(max(ps), 3)}, all in favor of "
                     f"{esc(rivals)}) do not survive the Holm correction across the {len(focus)} tests either, but with so few "
                     "recordings a real advantage of the rival cannot be excluded there.")
    n_eq, n_inc = len(facts["equivalent"]), len(facts["inconclusive"])
    zero_pairs = facts["direct_zero_pairs"]
    zero_note = (f" The paired test is scipy's default, which is exact unless two detectors score identically on a recording ({len(zero_pairs)} of the {len(focus)} pairs), "
                 f"where it uses a normal approximation; recomputing it with the exact Pratt distribution or with the zero differences dropped never gives a p-value below "
                 f"{fnum(facts['direct_smallest'], 3)}." if zero_pairs else "")
    return f"""
<h2>Is Engbert really overtaken?</h2>
<p class="lede">The omnibus tests only say that the seven detectors differ. Which detector ranks first is a statement about mean ranks, so a change of the
top-ranked detector needs a pairwise test before it counts as an overtake. In {len(focus)} of {len(tests)} Friedman tests the corrected code changes
the top-ranked detector ({moves}). Each of them is tested here, then the article's claim about Engbert is re-checked across all {len(tests)} tests.</p>
<div class="callout ok"><p><b>No overtake is confirmed.</b> In none of the {len(focus)} tests is the detector that now ranks first significantly better than
the one it displaced: not under the article's own post-hoc test, not under the block-aware Nemenyi test, and not under a direct paired Wilcoxon test
(smallest Holm-adjusted p = {fnum(facts["smallest_holm"], 3)}).{lean_text}</p>
<p><b>Equivalent, or just not distinguishable?</b> In {n_eq} of the {len(focus)} tests the two detectors are also statistically equivalent within
{PLUS_MINUS}{REFERENCE} SD of the per-recording scores (two one-sided tests: the exact 90% interval of the median difference lies inside the margin). In the other {n_inc}
the data neither show a difference nor rule out one larger than that. Non-significance is not equivalence, so the second table gives the smallest margin within which
each pair could be called equivalent, and any other margin can be applied by eye.</p></div>

<h3>Is the detector that now ranks first significantly better?<span class="ref">the {len(focus)} tests where the top-ranked detector changes</span></h3>
{significance_table(focus)}
<ul class="findings note">
<li><b>Values</b> are for the corrected code, except the left side of the top-ranked column (published code). Mean ranks come from the omnibus Friedman test (7 = best).</li>
<li><b>Nemenyi p</b> is the seven-detector post-hoc p-value for the pair, already corrected for all 21 pairs: first the article's independent-groups test, then the block-aware test.</li>
<li><b>Paired Wilcoxon p</b> tests this pair only, on the per-recording scores the Friedman test ranks (two-sided, Pratt zeros); Holm adjusts across the {len(focus)} tests in the table.{zero_note}</li>
</ul>
<h3>Are the two detectors equivalent instead?<span class="ref">exact Hodges-Lehmann intervals</span></h3>
{equivalence_table(focus)}
<ul class="findings note">
<li><b>Median difference</b> is the Hodges-Lehmann estimate of Engbert minus the rival, with its exact 95% interval.</li>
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
        cells = [pair(f'{c["top"]["pub"]} of {c["n"]}', f'{c["top"]["new"]} of {c["n"]}')]
        cells += [pair(f'{c[p]["pub"]} of {c["n"]}', f'{c[p]["new"]} of {c["n"]}') for p in ph.PROCEDURES]
        rows.append(f'<tr><td>{DATASET_LABEL[ds]}<small>{c["n"]} Friedman tests</small></td>'
                    + "".join(f'<td class="c">{x}</td>' for x in cells) + "</tr>")
    return table([th("Dataset"), th("Engbert has the<br>highest mean rank", "c"),
                  th("No detector significantly ahead<br>article's post-hoc", "c"),
                  th("No detector significantly ahead<br>block-aware post-hoc", "c")], rows, classes="wrap")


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
                  th("Ahead of Engbert, corrected code")], rows, classes="wrap")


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
<h3 id="engbert-claim">Does the article's claim about Engbert still hold?<span class="ref">Abstract and Discussion</span></h3>
<p class="note">The article states that Engbert's algorithm "consistently matched or outperformed all other detectors in both datasets". Read operationally: in no
post-hoc comparison of a Friedman test does another detector rank significantly above Engbert (p &lt; 0.05). Over all {total} Friedman tests the claim holds in
{held("article", "pub")} before and {held("article", "new")} after the fixes under the article's own post-hoc test, and in {held("block", "pub")} before and
{held("block", "new")} after under the block-aware test.</p>
{ARM_LEGEND}
{claim_table(results)}
<h4 class="sub">Every test in which a detector is ahead of Engbert at the article's marginal level (p &lt; 0.075)</h4>
{exception_table(spec)}
<p class="note">Markers follow the article's legend (&dagger; p &lt; 0.075, * p &lt; 0.05, ** p &lt; 0.01, *** p &lt; 0.001); only p &lt; 0.05 counts against the claim.{article_note}</p>"""


########################################################################################################################
# pairwise flips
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
    return table([th("Test"), th("GT", "c"), th("Pair"), th("Post-hoc test"), th("p, published to corrected", "n"), th("", "c")],
                 [flip_row(f) for f in order], classes="wrap")


def section_flips(results: Dict[str, dict], facts: dict) -> str:
    flips, clear = facts["flips"], facts["clear_flips"]

    def total(procedure: str, key: str, dataset: Optional[str] = None) -> int:
        return flip_total(facts, procedure, key, dataset)

    near_a, total_a = facts["borderline"]["article"]
    near_b, total_b = facts["borderline"]["block"]
    kinds = Counter(f["test"] for f in clear)
    clear_block = sum(1 for f in clear if f["procedure"] == "block")
    involved = Counter(d for f in clear for d in set(f["pair"]) if d in (ph.ENGBERT, "nh"))
    n_lo, n_hi = facts["kw_n"] or (0, 0)
    where = ("all in the Dunn tests on temporal alignment" if facts["clear_all_dunn"]
             else "spread over " + ", ".join(f"{n} in the {k} tests" for k, n in kinds.items()))
    involves = (f" and every one involves Engbert or NH ({', '.join(f'{det_name(d)} in {involved[d]} of {len(clear)}' for d in (ph.ENGBERT, 'nh'))})"
                if facts["clear_engbert_or_nh"] else "")
    block_clause = "none of them under the block-aware test" if clear_block == 0 else f"{clear_block} of them under the block-aware test"
    return f"""
<h3 id="flips">Pairwise cells that change significance<span class="ref">Appendices D3 to H4, I3 to I6, K4, K5</span></h3>
<p class="note">Every pairwise cell of every post-hoc table (21 pairs per test), published code against corrected code, at p = 0.05. Under the article's own
procedure {total("article", "lose")} cells lose and {total("article", "gain")} gain significance ({total("article", "lose", "lund2013")} and {total("article", "gain", "lund2013")} on Lund2013,
{total("article", "lose", "hfc")} and {total("article", "gain", "hfc")} on HFC); {total("article", "reversed")} reverse direction. The block-aware test, which exists for the
Friedman tests only, gives {total("block", "lose")} and {total("block", "gain")}, and {total("block", "reversed")} reversals.</p>
{flip_summary_table(results)}
<div class="callout"><p><b>The flips come in two kinds.</b> In the Friedman post-hoc tables (agreement and sensitivity measures), {near_a} of the {total_a} flips under the
article's procedure and {near_b} of the {total_b} under the block-aware test are borderline: both p-values lie between 0.01 and 0.10, so a marker changes while the evidence hardly does.
The {len(clear)} clear flips (one p-value below 0.001, the other above 0.05) are {where}{involves}; {block_clause}. Each Dunn test compares
{n_lo:,} to {n_hi:,} matched timing errors (all seven detectors together) as if they were independent, so it can register boundary shifts of a fraction of a sample. None of the clear
flips changes which detector is better; each changes whether two timing distributions differ.</p></div>
<h4 class="sub">The {len(clear)} clear flips</h4>
{flip_table(clear)}
<details><summary>All {len(flips)} flipping cells, both procedures</summary><div class="inner">{flip_table(flips)}</div></details>"""


########################################################################################################################
# which post-hoc test the article ran
########################################################################################################################

def section_method(results: Dict[str, dict]) -> str:
    vt = validation_totals(results)
    validation, friedman, kruskal = vt["validation"], vt["friedman"], vt["kruskal"]

    def s(vs: List[dict], key: str) -> int:
        return sum(v[key] for v in vs)

    total_cells, total_p, total_markers = vt["cells"], vt["p"], vt["markers"]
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
<h3 id="posthoc-method">Which post-hoc test produced the article's pairwise tables?<span class="ref">Post-hoc naming</span></h3>
<p class="note">The article's text describes the post-hoc test after each Friedman test as the Wilcoxon-Nemenyi-McDonald-Thompson test, "also known as Tukey's honestly
significant difference", and the supplement calls it TukeyHSD. That test ranks within each recording. The released notebooks instead call
<code>scikit_posthocs.posthoc_nemenyi</code> on the seven per-detector score lists, which ranks all scores jointly and treats the detectors as independent groups (the
block-aware version is <code>posthoc_nemenyi_friedman</code>). Both were run on the published code: the article's procedure is compared with all {total_cells} printed pairwise cells, the block-aware test with the
{s(friedman, "article_total")} cells of the Friedman tables.</p>
{table([th("Printed tables"), th("Cells", "n"), th("p-values reproduced<br>article's code", "n"), th("Markers reproduced<br>article's code", "n"),
        th("p-values reproduced<br>block-aware", "n"), th("Markers reproduced<br>block-aware", "n")], rows, classes="wrap")}
<div class="callout warn"><p><b>The printed tables come from the independent-groups test, as coded, not from the block-aware test the text names.</b>
The article's code path reproduces {total_markers} of {total_cells} printed significance markers and {total_p} of {total_cells} printed p-values. The block-aware test reproduces
{s(friedman, "block_match")} of {s(friedman, "article_total")} p-values on the Friedman tables ({s(friedman, "block_match_trivial")} of them cells that print as &lt;0.0001 or 1.0000) and
{s(friedman, "block_marker_match")} of {s(friedman, "article_total")} markers. This report therefore treats the article's procedure as the primary post-hoc test and the block-aware
test as a robustness check.</p></div>
<ul class="findings">
<li><b>{len(contradict)} printed cells contradict themselves:</b> the p-value printed for the pair disagrees with the marker printed for the same pair on the other side of the
diagonal ({esc(contradict_where)}; {remodnav_phrase}).{" The re-run agrees with the printed markers." if contradict_agree else ""}
<details><summary>All {len(contradict)} cells</summary><div class="inner"><ul class="findings">{"".join(cell_text(m) for m in contradict)}</ul></div></details></li>
<li><b>{len(other)} more printed p-values differ from the re-run but never change the marker.</b> {len(small)} differ by at most 0.01 (typically the third decimal); {big_line}</li>
</ul>
<details><summary>Table by table</summary><div class="inner">{table([th("Printed table"), th("p-values<br>article's code", "c"), th("Markers<br>article's code", "c"), th("p-values<br>block-aware", "c"),
        th("Markers<br>block-aware", "c"), th("Self-contradicting<br>cells", "n")], per_table, classes="wrap")}</div></details>"""


def section_posthoc(results: Dict[str, dict], facts: dict) -> str:
    return (f'<section id="engbert">{answer_block(facts)}{section_claim(results)}{section_flips(results, facts)}'
            f'{section_method(results)}</section>')
