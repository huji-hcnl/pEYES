"""
The ten items of the comparison report (Table 1-4 and Fig. 1-6 of Nir & Deouell, 2026): for each one, the regenerated
published-code side, the regenerated v1.0 side, a mark for how much changed, and a short summary of what changed and why.
Everything is computed here from the audit's report bundle (lund2013_report_data.py) and from comparison_figures.py's
numbers.json, so this report agrees with the audit by construction; nothing is typed in except the published article's own
content (published_reference.py) and the static layout text of Table 3.

Terms (the audit's "published" arm is called "published code" here, its "corrected" arm "v1.0"):
    published       the article as published (the PDF): its figures, tables and values
    published code  the released code, re-run (I-DT and I-DVT with D-10 undone so the arm matches what the article ran)
    v1.0            every Phase E fix merged, the audit's "corrected" arm

Marks, by the largest percent change an item shows between published code and v1.0 (no effect sizes), measured on what the item shows:
    relative change     event counts, medians of durations and amplitudes (Fig. 1), agreement (Fig. 2), d' (Fig. 4 to 6)
    percentage points   hit rates (Table 4), coverage (Table 3)
    share of 5 samples  timing offsets and their spread (Table 4, Fig. 3); 5 samples is the tolerance of the article's boundary figures
    share of marks     the marks of Table 1 that change
    Unchanged           no value differs
    Slight change       largest change below 20%
    Visible change      largest change from 20% to 50%
    Large change        largest change above 50%, or a statistical test changes significance or direction
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from analysis._phase_e.article_reproduction import published_reference as pubref
from analysis._phase_e.article_reproduction import report_common as rc
from analysis._phase_e.article_reproduction.report_style import DETECTOR_NAMES, esc, fnum, table, th

DET = ["ivt", "ivvt", "idt", "idvt", "engbert", "nh", "remodnav"]
SLIGHT_PCT, LARGE_PCT = 20.0, 50.0             # percent change between the published code and v1.0
TIMING_WINDOW = 5                              # samples; the tolerance of the article's boundary figures (Fig. 4 to 6), the yardstick for timing offsets
EM_COLUMNS = [("FIXATION", "FIX"), ("SACCADE", "SAC"), ("PSO", "PSO"), ("SMOOTH_PURSUIT", "SP"), ("BLINK", "BLI")]
EM_NOUN = {"FIX": "fixation", "SAC": "saccade", "PSO": "PSO", "SP": "smooth-pursuit", "BLI": "blink"}
GROUPS = [("fixation", "onset"), ("fixation", "offset"), ("saccade", "onset"), ("saccade", "offset")]
TINT_FULL = {"hit": 8.0, "RTO": 0.8, "RTD": 0.6}      # change that fills a Table 4 tint: points for hit rate, samples for RTO and RTD


@dataclass
class Item:
    key: str                              # fig2, table4, ...
    kind: str                             # Figure | Table
    number: int
    title: str
    page: int                             # page of the published article
    verdict: Tuple[str, str]              # (mark, chip kind)
    summary: str                          # one line for the scorecard
    changed: str = ""                     # "What changed", one or two sentences (html); empty hides the text block
    why: str = ""                         # "Why", a short phrase (html)
    note: str = ""                        # html, shown under the item
    left_html: Optional[str] = None       # a regenerated table; figures get their images from the builder
    right_html: Optional[str] = None
    peak: Tuple[float, str] = (0.0, "")                           # the largest percent change the item shows, and what it is (sets the mark)
    cells: Optional[Tuple[int, int, str]] = None                  # tables: (cells that change, cells shown, what a cell is)


########################################################################################################################
# small helpers
########################################################################################################################

def name(det: str) -> str:
    return DETECTOR_NAMES.get(det, det)


def names(dets: Sequence[str]) -> str:
    items = [name(d) for d in dets]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def sg(x: float, digits: int = 2) -> str:
    return fnum(x, digits, True)


def rel_change(a: float, b: float) -> float:
    """ Percent change from `a` to `b`; nan when `a` is zero or either is not finite. """
    return 100 * (b - a) / abs(a) if np.isfinite(a) and np.isfinite(b) and abs(a) > 1e-9 else float("nan")


def pct_text(pct: float) -> str:
    """ "19%" from 10 up, "8.0%" below, so small changes keep a decimal. """
    return f"{pct:.0f}%" if pct >= 9.95 else f"{pct:.1f}%"


def tests_for(bundle: dict, item_key: str, event: Optional[str] = None) -> List[dict]:
    """ The omnibus tests behind an item, compared between the arms. """
    return [r for r in bundle["omnibus"] if r["item"] == item_key and r["arms"].get("pub") and r["arms"].get("new")
            and (event is None or r.get("event") == event)]


def posthoc_p(result: dict, a: str, b: str) -> float:
    """ The smaller of the two pairwise post-hoc p-values (the article's test and the blocked one) of detectors `a` and `b`; nan if absent. """
    ps = [float(result[k].loc[a, b]) for k in ("posthoc_article", "posthoc_block") if result.get(k) is not None]
    return min(ps) if ps else float("nan")


def verdict(pct: float = 0.0, changed: bool = True, tests: Sequence[dict] = ()) -> Tuple[str, str]:
    """ The mark of an item: its largest percent change (`pct`), and a test behind it that changes significance or direction. """
    if any(r["flags"]["sig_flip"] or r["flags"]["sign_change"] for r in tests) or pct > LARGE_PCT:
        return "Large change", "bad"
    if not changed:
        return "Unchanged", "ok"
    if pct >= SLIGHT_PCT:
        return "Visible change", "warn"
    return "Slight change", "info"


def why_updates(moves: Dict[str, float]) -> str:
    """ "Updated implementations of ..." with the detectors that move at least a third as much as the largest mover (their largest
    percent change, per detector). """
    finite = {d: v for d, v in moves.items() if np.isfinite(v) and v > 0}
    if not finite:
        return "Updated detector implementations."
    ranked = sorted(finite.items(), key=lambda kv: -kv[1])
    movers = [d for d, v in ranked if v >= ranked[0][1] / 3]
    if len(movers) <= 4:
        return f"Updated implementations of {names(movers)}."
    return f"Updated implementations of several detectors, mostly {names(movers[:2])}."


def move_summary(rows: Sequence[dict]) -> Tuple[Dict[str, float], Tuple[float, str]]:
    """ From rows of {pct: the percent change, det: the detector, what: what changed}: each detector's largest change, and the largest of all
    as (percent, "NH's ..."), which is what sets an item's mark. """
    rows = [r for r in rows if np.isfinite(r["pct"])]
    moves: Dict[str, float] = {}
    for r in rows:
        moves[r["det"]] = max(moves.get(r["det"], 0.0), abs(r["pct"]))
    top = max(rows, key=lambda r: abs(r["pct"]), default=None)
    return moves, ((abs(top["pct"]), f"{name(top['det'])}'s {top['what']}") if top else (0.0, ""))


def top_row(rows: Sequence[dict]) -> dict:
    """ The row with the largest percent change. """
    return max((r for r in rows if np.isfinite(r["pct"])), key=lambda r: abs(r["pct"]))


def alignment_rows(cells: Sequence[dict], hit_rate: bool) -> List[dict]:
    """ Table 4 and Fig. 3 as move_summary rows: the timing offset (RTO) and its spread (RTD) in samples as a share of TIMING_WINDOW, and for
    `hit_rate` the hit rate in percentage points. """
    rows = []
    for c in cells:
        a, b = c["arms"]["pub"], c["arms"]["new"]
        rows += [{"pct": 100 * abs(b[k] - a[k]) / TIMING_WINDOW, "det": c["detector"], "what": what}
                 for k, what in (("RTO", "timing offset"), ("RTD", "timing spread"))]
        if hit_rate:
            rows.append({"pct": 100 * abs(b["hit_rate"] - a["hit_rate"]), "det": c["detector"], "what": "hit rate"})
    return rows


def fmt_cov(v: float, published: float) -> str:
    """ A Table 3 coverage at the precision its published counterpart has: one decimal where the article gives one (97.2, 92.5),
    none for 100, otherwise two. """
    if abs(published - round(published)) < 1e-9:
        return f"{v:.0f}%"
    decimals = 1 if abs(published * 10 - round(published * 10)) < 1e-9 else 2
    return f"{v:.{decimals}f}%"


########################################################################################################################
# Table 1
########################################################################################################################

def table1(numbers: dict) -> Item:
    pub, new = numbers["pub"]["table1"], numbers["new"]["table1"]

    def present(arm: dict, det: str, label: str) -> bool:
        return arm["event_counts"][det].get(label, 0) > 0

    diffs = [(det, short, label, pub["event_counts"][det].get(label, 0), new["event_counts"][det].get(label, 0))
             for det in pubref.TABLE1 for label, short in EM_COLUMNS if present(pub, det, label) != present(new, det, label)]

    def render(side: str) -> str:
        rows = []
        for det, (published_name, _type, ref, _marks) in pubref.TABLE1.items():
            cells = []
            for label, _short in EM_COLUMNS:
                p, n = present(pub, det, label), present(new, det, label)
                moved = side == "right" and p != n
                mark = "&#10003;" if (p if side == "left" else n) else ("&ndash;" if moved else "")
                cells.append(f'<td class="c{" hit" if moved else ""}">{mark}</td>')
            rows.append(f'<tr><td>{esc(published_name)}</td><td>{esc(new["threshold_type"][det])}</td><td class="ref">{esc(ref)}</td>{"".join(cells)}</tr>')
        headers = [th("Algorithm"), th("Threshold type"), th("Ref.")] + [th(s, "c") for _, s in EM_COLUMNS]
        note = ('<p class="note">A check means the detector produced events of that type on the 20 image recordings.</p>' if side == "left"
                else '<p class="note">The orange cell differs from the published code.</p>' if diffs else "")
        return table(headers, rows) + note

    def sentence(det: str, short: str, n_pub: int, n_new: int) -> str:
        def count(n: int) -> str:
            return "none" if n == 0 else f"{n} {EM_NOUN[short]} event{'s' if n != 1 else ''}"
        return f"{name(det)}'s {short} mark: {count(n_pub)} with the published code, {count(n_new)} with v1.0."

    changed = " ".join(sentence(det, short, a, b) for det, short, _label, a, b in diffs) if diffs else "No mark changes."
    n_marks = len(pubref.TABLE1) * len(EM_COLUMNS)
    share = 100 * len(diffs) / n_marks
    return Item(
        "table1", "Table", 1, "Detectors implemented in pEYES", 3, verdict(share, changed=bool(diffs)), changed, changed,
        "Multiple implementation updates to the detectors.", left_html=render("left"), right_html=render("right"),
        peak=(share, f"{len(diffs)} of {n_marks} marks"), cells=(len(diffs), n_marks, "marks"))


########################################################################################################################
# Table 2
########################################################################################################################

def table2(bundle: dict) -> Item:
    stim = {"all": "All", "image": "Image", "video": "Video", "moving_dot": "Moving dot"}
    rows, last = [], None
    for r in bundle["table2"]["rows"]:
        reg = r["regenerated"]
        ev = reg["events"]["shipped_events"]
        first = stim[r["stimulus"]] if r["stimulus"] != last else ""
        last = r["stimulus"]
        rows.append(
            f'<tr class="{"sep" if first else ""}"><td>{first}</td><td>{esc(r["annotator"])}</td><td class="n">{int(reg["subjects"])}</td>'
            f'<td class="n">{int(reg["sessions"])}</td><td class="n">{int(reg["samples"]):,}</td><td class="n">{int(ev["n_events"]):,}</td>'
            + "".join(f'<td class="n">{fnum(v, 1)}</td>' for v in reg["pct_labels"])
            + "".join(f'<td class="n">{fnum(v, 1)}</td>' for v in ev["pct_events"]) + "</tr>")
    group = ('<tr class="grp"><th colspan="4"></th><th class="c" colspan="2"># Annotated</th><th class="c" colspan="6">% Labels</th>'
             '<th class="c" colspan="5">% Events</th></tr>')
    headers = ([th("Stimulus"), th("Annotator"), th("Subjects", "n"), th("Sessions", "n"), th("Samples", "n"), th("Events", "n")]
               + [th(n, "n") for n in ("U/I", "FIX", "SAC", "PSO", "SP", "BLI", "FIX", "SAC", "PSO", "SP", "BLI")])
    html = table(headers, rows, classes="t2", group_row=group)
    return Item(
        "table2", "Table", 2, "Distribution of eye movements in the extended lund2013+ dataset", 5, verdict(changed=False),
        "Raw annotation statistics, independent of the detectors.", left_html=html, right_html=html,
        cells=(0, len(bundle["table2"]["rows"]) * 15, "values"))


########################################################################################################################
# Table 3
########################################################################################################################

TABLE3_COLUMNS = [("duration", "Duration (ms)"), ("dispersion", "Dispersion (&deg;)"), ("peak_velocity", "Max. velocity (&deg;/s)"),
                  ("min_velocity", "Min. velocity (&deg;/s)")]
TABLE3_CRITERIA = {      # as published; the thresholds are inputs and do not change
    "fixation": {"duration": "55 &le; <i>dur.</i> &le; 2500", "dispersion": "<i>disp.</i> &le; 2.7", "peak_velocity": "<i>v<sub>max</sub></i> &le; 45", "min_velocity": "N/A"},
    "saccade": {"duration": "10 &le; <i>dur.</i> &le; 200", "dispersion": "2.7 &le; <i>disp.</i>", "peak_velocity": "45 &le; <i>v<sub>max</sub></i> &le; 1000", "min_velocity": "45 &le; <i>v<sub>min</sub></i>"},
    "pso": {"duration": "4 &le; <i>dur.</i> &le; 40", "dispersion": "N/A", "peak_velocity": "N/A", "min_velocity": "N/A"},
    "blink": {"duration": "20 &le; <i>dur.</i> &le; 2500", "dispersion": "N/A", "peak_velocity": "N/A", "min_velocity": "N/A"},
}


def table3(bundle: dict) -> Item:
    cells = {(c["event"], c["criterion"]): c for c in bundle["table3"]["published_cells"]}

    def shown(c: dict, which: str) -> str:
        return fmt_cov(c[which], c["published"])

    def render(side: str) -> str:
        rows = []
        for event, label in (("fixation", "Fixation"), ("saccade", "Saccade"), ("pso", "PSO"), ("blink", "Blink")):
            crit = "".join(f'<td class="crit">{TABLE3_CRITERIA[event][k]}</td>' for k, _ in TABLE3_COLUMNS)
            cov = []
            for key, _ in TABLE3_COLUMNS:
                c = cells.get((event, key))
                if c is None:
                    cov.append('<td class="n">N/A</td>')
                elif side == "right" and shown(c, "corrected") != shown(c, "shipped"):
                    cov.append(f'<td class="n hit">{shown(c, "corrected")}<small>{sg(c["delta_pp"], 1)} pp</small></td>')
                else:
                    cov.append(f'<td class="n">{shown(c, "shipped" if side == "left" else "corrected")}</td>')
            rows.append(f'<tr class="sep"><td>{label}</td><td class="k">criterion</td>{crit}</tr><tr><td></td><td class="k">coverage</td>{"".join(cov)}</tr>')
        headers = [th("Event type"), th(""), *[th(t, "n") for _, t in TABLE3_COLUMNS]]
        note = '<p class="note">Orange cells move; the small figure is the change in percentage points.</p>' if side == "right" else ""
        return table(headers, rows, classes="t3") + note

    moved = [c for c in bundle["table3"]["published_cells"] if shown(c, "corrected") != shown(c, "shipped")]
    top = max(moved, key=lambda c: abs(c["delta_pp"]), default=None)
    max_pp = abs(top["delta_pp"]) if top else 0.0
    velocity_only = all(c["criterion"] in ("peak_velocity", "min_velocity") for c in moved)
    changed = (f"{len(moved)} of the {len(cells)} coverage cells move" + (", all velocity-based" if velocity_only else "")
               + f", by up to {max_pp:.1f} percentage points.")
    what = f"the {top['event']} {top['criterion'].replace('_', ' ')} coverage" if top else ""
    return Item(
        "table3", "Table", 3, "Percentage of ground-truth events satisfying the default thresholds", 7,
        verdict(max_pp, changed=bool(moved)), changed, changed, "A fixed implementation for calculating angular velocities.",
        left_html=render("left"), right_html=render("right"), peak=(max_pp, what), cells=(len(moved), len(cells), "cells"))


########################################################################################################################
# Table 4 and Fig. 3
########################################################################################################################

def _shown(cell_arm: Optional[dict]) -> Optional[Tuple[float, float, float]]:
    if not cell_arm:
        return None
    return round(100 * cell_arm["hit_rate"], 1), round(cell_arm["RTO"], 1), round(cell_arm["RTD"], 1)


def table4(bundle: dict) -> Item:
    cells = [c for c in bundle["alignment_cells"] if c["item"] == "Table 4"]
    by = {(c["gt"], c["event"], c["channel"], c["detector"]): c for c in cells}
    metrics = (("hit_rate", 100, TINT_FULL["hit"]), ("RTO", 1, TINT_FULL["RTO"]), ("RTD", 1, TINT_FULL["RTD"]))

    def render(side: str) -> str:
        group_row = '<tr class="grp"><th colspan="2"></th>' + "".join(
            f'<th class="c" colspan="3">{e.title()} {ch}</th>' for e, ch in GROUPS) + "</tr>"
        headers = [th("GT"), th("Detector")] + [th(x, "n") for _ in GROUPS for x in ("Hit rate", "RTO", "RTD")]
        rows = []
        for gt in ("RA", "MN"):
            other = "MN" if gt == "RA" else "RA"
            for i, det in enumerate([other] + DET):
                human = det == other
                tds = [f'<td>{gt if i == 0 else ""}</td><td>{esc(det if human else name(det))}</td>']
                for e, ch in GROUPS:
                    c = by.get((gt, e, ch, det))
                    if not c or not c["arms"].get("new"):
                        tds += ['<td class="n">n/a</td>'] * 3
                        continue
                    a, b = c["arms"]["pub"], c["arms"]["new"]
                    sa, sb = _shown(a), _shown(b)
                    for j, (metric, mult, scale) in enumerate(metrics):
                        suffix = "%" if j == 0 else ""
                        if side == "left":
                            in_article = c["published"][j] if c["published"] is not None else None
                            small = (f'<small class="pr">&dagger;{fnum(in_article + 0.0, 1)}</small>' if in_article is not None and in_article != sa[j] else "")
                            tds.append(f'<td class="n">{fnum(sa[j] + 0.0, 1)}{suffix}{small}</td>')
                        elif sb[j] != sa[j] and not human:
                            strength = min(1.0, abs(b[metric] * mult - a[metric] * mult) / scale) * 42
                            style = f' style="background:color-mix(in srgb, var(--new) {strength:.0f}%, transparent)"' if strength > 2 else ""
                            tds.append(f'<td class="n"{style}>{fnum(sb[j] + 0.0, 1)}{suffix}<small>{sg(round(sb[j] - sa[j], 1) + 0.0, 1)}</small></td>')
                        else:
                            tds.append(f'<td class="n">{fnum(sb[j] + 0.0, 1)}{suffix}</td>')
                rows.append(f'<tr class="{"human " if human else ""}{"sep" if i == 0 else ""}">' + "".join(tds) + "</tr>")
        note = ('<p class="note">RTO and RTD in samples. A small orange figure with a dagger is the value published in the article, where it differs '
                'from the published code.</p>' if side == "left" else
                '<p class="note">Tinted cells differ from the published code; the small figure is the change (points for hit rate, '
                'samples for RTO and RTD).</p>')
        return table(headers, rows, classes="t4", group_row=group_row) + note

    comparable = [c for c in cells if c["arms"].get("pub") and c["arms"].get("new") and c["detector"] not in ("RA", "MN")]
    n_changed = sum(1 for c in comparable for j in range(3) if _shown(c["arms"]["pub"])[j] != _shown(c["arms"]["new"])[j])
    moves, peak = move_summary(alignment_rows(comparable, hit_rate=True))

    def hit_move(c: dict) -> float:
        return 100 * (c["arms"]["new"]["hit_rate"] - c["arms"]["pub"]["hit_rate"])

    def rto_move(c: dict) -> float:
        return c["arms"]["new"]["RTO"] - c["arms"]["pub"]["RTO"]

    top_hit, top_rto = max(comparable, key=lambda c: abs(hit_move(c))), max(comparable, key=lambda c: abs(rto_move(c)))
    hit_text = f"hit rates up to {fnum(abs(hit_move(top_hit)), 0)} points {'lower' if hit_move(top_hit) < 0 else 'higher'}"
    rto_text = f"timing offsets up to {fnum(abs(rto_move(top_rto)), 1)} samples"
    largest = (f"{name(top_hit['detector'])}'s ({hit_text}, {rto_text})" if top_hit["detector"] == top_rto["detector"]
               else f"{name(top_hit['detector'])}'s {hit_text} and {name(top_rto['detector'])}'s {rto_text}")
    changed = f"{n_changed} of the {3 * len(comparable)} detector values change. The largest moves are {largest}."
    published_cells = [c for c in cells if c["published"] is not None and c["arms"].get("pub")]
    differing = [c for c in published_cells if any(c["published"][j] != _shown(c["arms"]["pub"])[j] for j in range(3))]
    audit_counts = [k for k in bundle["checks"] if k["item"] == "Table 4" and k["printed_ok"] is not None]
    assert (len(differing), len(published_cells)) == (sum(1 for k in audit_counts if not k["printed_ok"]), len(audit_counts)), \
        "Table 4 published-vs-code count disagrees with the audit"
    committed = [k for k in bundle["checks"] if k["item"] == "Table 4" and k["exact_ok"] is not None]
    by_det: Dict[str, int] = {}
    for c in differing:
        by_det[c["detector"]] = by_det.get(c["detector"], 0) + 1
    lead = max(by_det, key=by_det.get)
    mostly = f", {by_det[lead]} of them {name(lead)}'s" if by_det[lead] >= 0.4 * len(differing) and lead not in ("RA", "MN") else ""
    note = (f"The published table differs from the published code in {len(differing)} of {len(published_cells)} cells{mostly}. The published code "
            f"reproduces the authors' own committed output in {sum(1 for k in committed if k['exact_ok'])} of {len(committed)} cells, "
            "so the published table does not match the authors' own output either. The cause is not known.")
    return Item(
        "table4", "Table", 4, "Temporal alignment of fixation and saccade boundaries", 10,
        verdict(peak[0], changed=n_changed > 0, tests=tests_for(bundle, "Table 4 / Fig. 3 / Appendix F2")),
        changed, changed, why_updates(moves), note, left_html=render("left"), right_html=render("right"), peak=peak,
        cells=(n_changed, 3 * len(comparable), "values"))


def fig3(bundle: dict) -> Item:
    cells = [c for c in bundle["alignment_cells"] if c["item"] == "Table 4" and c["gt"] == "RA"
             and c["detector"] in DET and c["arms"].get("pub") and c["arms"].get("new")]
    max_rto = max(abs(c["arms"]["new"]["RTO"] - c["arms"]["pub"]["RTO"]) for c in cells)
    max_rtd = max(abs(c["arms"]["new"]["RTD"] - c["arms"]["pub"]["RTD"]) for c in cells)
    moves, peak = move_summary(alignment_rows(cells, hit_rate=False))
    share = f"{pct_text(peak[0])} of {TIMING_WINDOW} samples"
    changed = (f"Mean timing offsets (RTO) and their spread (RTD) each shift by up to {max_rto:.1f} samples, {share}." if f"{max_rto:.1f}" == f"{max_rtd:.1f}"
               else f"Mean timing offsets (RTO) shift by up to {max_rto:.1f} samples and their spread (RTD) by up to {max_rtd:.1f}, at most {share}.")
    return Item(
        "fig3", "Figure", 3, "Distribution of temporal misalignments relative to RA's boundaries", 9,
        verdict(peak[0], tests=tests_for(bundle, "Table 4 / Fig. 3 / Appendix F2")), changed, changed, why_updates(moves), peak=peak)


########################################################################################################################
# Fig. 1
########################################################################################################################

def fig1(bundle: dict) -> Item:
    counts, medians = [], []
    for event in ("fixation", "saccade"):
        for det in DET:
            d = bundle["fig1"][event]["detectors"][det]
            counts.append({"pct": d["change"]["n_change_pct"], "det": det, "what": f"{event} count", "where": f"{event}s"})
            for what, unit in (("duration", " ms"), ("amplitude", "&deg;")):
                a, b = float(np.median(d["pub"][what])), float(np.median(d["new"][what]))
                medians.append({"pct": rel_change(a, b), "det": det, "what": f"median {event} {what}", "where": f"{event} {what}",
                                "values": f"{a:.1f}{unit} to {b:.1f}{unit}"})
    moves, peak = move_summary(counts + medians)
    top_count, top_median = top_row(counts), top_row(medians)
    changed = (f"Event counts change by up to {pct_text(abs(top_count['pct']))} ({name(top_count['det'])}'s {top_count['where']}), and medians of "
               f"durations and amplitudes by up to {pct_text(abs(top_median['pct']))} ({name(top_median['det'])}'s {top_median['where']}, {top_median['values']}).")
    return Item(
        "fig1", "Figure", 1, "Distribution of EM features across detectors and annotators", 3,
        verdict(peak[0]), changed, changed, why_updates(moves), peak=peak)


########################################################################################################################
# Fig. 2
########################################################################################################################

def fig2(bundle: dict, numbers: dict) -> Item:
    pub, new = numbers["pub"]["fig2_agreement_RA"], numbers["new"]["fig2_agreement_RA"]
    metrics = [("cohen's_kappa", "Cohen's kappa"), ("mcc", "MCC"), ("complement_nld", "1-NLD")]
    rows, order_changes = [], []
    for key, label in metrics:
        for d in DET:
            a, b = pub[key][d]["mean"], new[key][d]["mean"]
            rows.append({"pct": rel_change(a, b), "det": d, "what": f"mean {label}", "label": label, "values": f"{a:.2f} to {b:.2f}"})
        if sorted(DET, key=lambda d: -pub[key][d]["mean"]) != sorted(DET, key=lambda d: -new[key][d]["mean"]):
            order_changes.append(label)
    moves, peak = move_summary(rows)
    top = top_row(rows)
    order = "is unchanged." if not order_changes else f"changes for {', '.join(order_changes)}."
    changed = (f"Mean agreement changes by up to {pct_text(abs(top['pct']))} ({name(top['det'])}, {top['label']}: {top['values']}), "
               f"and the order of the detectors {order}")
    return Item(
        "fig2", "Figure", 2, "Distribution of sample-level agreement between annotator RA and the detectors", 8,
        verdict(peak[0], tests=tests_for(bundle, "Fig. 2 / Appendix D2")), changed, changed, why_updates(moves), peak=peak)


########################################################################################################################
# Fig. 4 and Fig. 5
########################################################################################################################

def boundary_item(bundle: dict, numbers: dict, event: str) -> Item:
    figure, item_key, page = (4, "Fig. 4 / Appendix G2", 11) if event == "fixation" else (5, "Fig. 5 / Appendix H2", 12)
    pub, new = numbers["pub"]["fig4_5_boundary_RA"][event], numbers["new"]["fig4_5_boundary_RA"][event]
    rows = []
    for channel in ("onset", "offset"):
        for d in DET:
            a, b = pub[channel]["at5"][d]["mean"], new[channel]["at5"][d]["mean"]
            rows.append({"pct": rel_change(a, b), "det": d, "what": f"d&prime; at {channel}s", "where": f"{channel}s", "values": f"{a:.2f} to {b:.2f}"})
    moves, peak = move_summary(rows)
    top = top_row(rows)
    tests = tests_for(bundle, item_key)
    moved_leaders, p_leaders = [], []
    for r in sorted((r for r in tests if r["gt"] == "RA"), key=lambda r: r["channel"] != "onset"):
        lp = max(r["arms"]["pub"]["mean_ranks"], key=r["arms"]["pub"]["mean_ranks"].get)
        ln = max(r["arms"]["new"]["mean_ranks"], key=r["arms"]["new"]["mean_ranks"].get)
        if lp == ln:
            continue
        moved_leaders.append((r["channel"], name(rc.canon(lp)), name(rc.canon(ln))))
        p_leaders += [posthoc_p(r["arms"][arm], lp, ln) for arm in ("pub", "new")]
    p_leaders = [p for p in p_leaders if np.isfinite(p)]
    verdict_text = "" if not p_leaders else (", not significantly" if min(p_leaders) >= 0.05 else ", significantly in a post-hoc test")
    ranking = ("The top-ranked detector is unchanged." if not moved_leaders else
               "The top-ranked detector changes at " + " and ".join(f"{ch}s ({a} to {b})" for ch, a, b in moved_leaders) + verdict_text + ".")
    changed = (f"d&prime; at the 5-sample window changes by up to {pct_text(abs(top['pct']))} ({name(top['det'])}, {top['where']}: {top['values']}). "
               f"{ranking}")
    return Item(
        f"fig{figure}", "Figure", figure, f"{event.title()} boundary sensitivity index across temporal thresholds, relative to RA", page,
        verdict(peak[0], tests=tests), changed, changed, why_updates(moves), peak=peak)


########################################################################################################################
# Fig. 6
########################################################################################################################

def fig6(bundle: dict, numbers: dict) -> Item:
    pub, new = numbers["pub"]["fig6_saccade"], numbers["new"]["fig6_saccade"]
    rows = []
    for gt in ("RA", "MN"):
        for boundary in ("onset", "offset"):
            for d in DET:
                a, b = pub[gt][boundary][d]["median"], new[gt][boundary][d]["median"]
                rows.append({"pct": rel_change(a, b), "det": d, "what": f"median d&prime; (GT {gt}, {boundary}s)",
                             "where": f"GT {gt}, {boundary}s", "values": f"{a:.2f} to {b:.2f}"})
    moves, peak = move_summary(rows)
    top = top_row(rows)
    tests = tests_for(bundle, "Fig. 6 / Appendix L3", event="saccade")
    all_sig = all(r["arms"][a]["p"] < 0.001 for r in tests for a in ("pub", "new"))
    changed = (f"Median d&prime; changes by up to {pct_text(abs(top['pct']))} ({name(top['det'])}, {top['where']}: {top['values']}). "
               "The onset advantage over offsets " + ("stays significant (p &lt; 0.001)." if all_sig else "changes significance."))
    medians = [pub["RA"][b]["remodnav"]["median"] for b in ("onset", "offset")]
    means = [numbers["pub"]["fig4_5_boundary_RA"]["saccade"][b]["at5"]["remodnav"]["mean"] for b in ("onset", "offset")]
    note = ("The REMoDNaV panel of the published Fig. 6 shows median d&prime; of about 2.4 (onsets) and 1.0 (offsets) for GT RA, read off the image. "
            f"The published code gives {fnum(medians[0], 1)} and {fnum(medians[1], 1)}. The published Fig. 5, which shows the same detector and boundaries "
            f"as means ({fnum(means[0], 1)} and {fnum(means[1], 1)}), and the authors' committed notebook output agree with the code. The cause is not known.")
    return Item(
        "fig6", "Figure", 6, "Detection sensitivity index (d&prime;) for saccade onsets and offsets", 13,
        verdict(peak[0], tests=tests), changed, changed, why_updates(moves), note, peak=peak)


########################################################################################################################

def build_items(bundle: dict, numbers: dict) -> List[Item]:
    items = {i.key: i for i in (table1(numbers), fig1(bundle), table2(bundle), table3(bundle), fig2(bundle, numbers), fig3(bundle), table4(bundle),
                                boundary_item(bundle, numbers, "fixation"), boundary_item(bundle, numbers, "saccade"), fig6(bundle, numbers))}
    order = ["table1", "fig1", "table2", "table3", "fig2", "fig3", "table4", "fig4", "fig5", "fig6"]       # the article's order
    return [items[k] for k in order]
