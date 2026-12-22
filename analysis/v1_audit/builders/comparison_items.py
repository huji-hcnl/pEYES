"""
The ten items of the comparison report (Table 1-4 and Fig. 1-6 of Nir & Deouell, 2026): for each one, the v1.0 side (the published
side is the article's own figure or table, cropped from the PDF by the builder), a mark for how much changed, and a short summary of
what changed and why. Everything is computed here from the audit's report bundle (lund2013_report_data.py) and from
comparison_figures.py's numbers.json, so this report agrees with the audit by construction; nothing is typed in except the published
article's own content (published_reference.py) and the static layout text of Table 3.

Terms:
    published   the article as published (the PDF): its figures, tables and values
    v1.0        the pEYES v1.0 package itself (plain create_detector and create_events; the audit's "v1.0" arm)

The published values the marks are measured against. The tables print their values (Table 1 marks, Table 2, 3 and 4 cells). A figure
prints none of the numbers behind it, so for the figures the published value is the one the article's released code produces (the audit's
"published" arm, which the audit checked against every statistic the article prints); the one place where a published figure was found
not to match that code, the REMoDNaV panel of Fig. 6, is read off the figure instead (comparison_published_crops.read_fig6_medians).
Where a difference from the published value is not v1.0's doing, the item's "Why" says so; published_provenance.py and provenance_rerun.py trace it.

Marks, by the largest percent change an item shows between the published value and v1.0 (no effect sizes), measured on what the item shows
(a cell whose published value is near zero, |value| below NEAR_ZERO[measure], is skipped, since a relative change from almost nothing says nothing,
and the item's text names it):
    relative change     counts and shares (Table 2), event counts, medians of durations and amplitudes (Fig. 1), agreement (Fig. 2), d' (Fig. 4 to 6)
    percentage points   hit rates (Table 4), coverage (Table 3)
    share of 20 samples timing offsets and their spread (Table 4, Fig. 3); 20 samples is the matching tolerance of Table 4 and Fig. 3 (|dt| <= 20 samples)
    share of marks      the marks of Table 1 that change
    Unchanged           no value differs
    Slight change       largest change below 20%
    Visible change      largest change from 20% to 50%
    Large change        largest change above 50% (the article's conclusions still hold)
    Contradicting finding   a statistical test changes significance, or an effect changes sign
"""
import math
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from analysis.v1_audit.builders import published_provenance as prov
from analysis.v1_audit.builders import published_reference as pubref
from analysis.v1_audit.builders import report_common as rc
from analysis.v1_audit.builders.report_style import DETECTOR_NAMES, esc, fnum, table, th

AUDIT_URL = "./full_statistical_audit.html"
DET = ["ivt", "ivvt", "idt", "idvt", "engbert", "nh", "remodnav"]
SLIGHT_PCT, LARGE_PCT = 20.0, 50.0             # percent change between the published value and v1.0
TIMING_WINDOW = 20                             # samples; the matching tolerance of Table 4 and Fig. 3 (|dt| <= 20 samples), the yardstick for timing offsets
EM_COLUMNS = [("FIXATION", "FIX"), ("SACCADE", "SAC"), ("PSO", "PSO"), ("SMOOTH_PURSUIT", "SP"), ("BLINK", "BLI")]
EM_NOUN = {"FIX": "fixation", "SAC": "saccade", "PSO": "PSO", "SP": "smooth-pursuit", "BLI": "blink"}
GROUPS = [("fixation", "onset"), ("fixation", "offset"), ("saccade", "onset"), ("saccade", "offset")]
DPRIME = "d'"
NEAR_ZERO = {DPRIME: 0.1}                        # per measure: a published value smaller than this in absolute value is skipped when computing percent changes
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
    right_html: Optional[str] = None      # the regenerated v1.0 table; figures get their images from the builder
    peak: Tuple[float, str] = (0.0, "")                           # the largest percent change from the published value, and what it is (sets the mark)
    cells: Optional[Tuple[int, int, str]] = None                  # tables: (cells that change, cells shown, what a cell is)
    outside_v1: bool = False              # part of the difference is not v1.0's: the published item disagrees with the article's own rows, figures or released code


########################################################################################################################
# small helpers
########################################################################################################################

def name(det: str) -> str:
    return DETECTOR_NAMES.get(det, det)


def names_of(items: Sequence[str]) -> str:
    """ "A", "A and B", "A, B and C". """
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def names(dets: Sequence[str]) -> str:
    return names_of([name(d) for d in dets])


def half_up(x: float, digits: int = 1) -> str:
    """ `x` rounded half up in decimal (binary floats print 0.95 as 0.9), as the article's table rounds. """
    return fnum(float(Decimal(repr(round(x, 9))).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)), digits)


def sg(x: float, digits: int = 2) -> str:
    return fnum(x, digits, True)


def near_zero(a: float, measure: Optional[str]) -> bool:
    """ Whether the published value `a` is too close to zero for a percent change of `measure` to mean anything (see NEAR_ZERO). """
    return measure in NEAR_ZERO and abs(a) < NEAR_ZERO[measure]


def rel_change(a: float, b: float, measure: Optional[str] = None) -> float:
    """ Percent change from `a` to `b`; nan when `a` is zero (or near zero for the `measure`, see NEAR_ZERO) or either is not finite. """
    if near_zero(a, measure):
        return float("nan")
    return 100 * (b - a) / abs(a) if np.isfinite(a) and np.isfinite(b) and abs(a) > 1e-9 else float("nan")


def values_text(a: float, b: float, digits: int = 2) -> str:
    """ "a to b" with `digits` decimals, or more where rounding would misrepresent the change (0.227 to 0.274 is 21%, 0.23 to 0.27 reads as 17%). """
    exact = rel_change(a, b)
    for d in range(digits, digits + 3):
        shown = rel_change(round(a, d), round(b, d))
        if not np.isfinite(exact) or (np.isfinite(shown) and abs(shown - exact) < 1.0):
            break
    return f"{a:.{d}f} to {b:.{d}f}".replace("-", "\u2212")


def skipped_text(rows: Sequence[dict], measure: str) -> str:
    """ Explains which near-zero baseline cells are omitted from relative-change and mark calculations; empty if none. """
    skipped = [r for r in rows if r.get("skipped")]
    if not skipped:
        return ""
    cells = "; ".join(f"{owner(r['det'])}, {r['where']}: {r['values'].replace('-', chr(0x2212))}" for r in skipped)
    shown = measure.replace("'", "&prime;")
    noun = "cells" if len(skipped) > 1 else "the cell"
    verb = "are" if len(skipped) > 1 else "is"
    return (f" Because near-zero baselines inflate relative percentages, {noun} with published |{shown}| &lt; {NEAR_ZERO[measure]:g} "
            f"{verb} omitted from the relative-change calculation and change-magnitude classification ({cells}).")


def pct_text(pct: float) -> str:
    """ "19%" from 10 up, "8.0%" below, so small changes keep a decimal; a value within half a point of a mark's threshold keeps its decimal too,
    so that it does not read as sitting on the wrong side of it ("49.6%", not "50%", for a change that is not above 50%). """
    near_threshold = any(abs(pct - t) < 0.5 for t in (SLIGHT_PCT, LARGE_PCT))
    return f"{pct:.0f}%" if pct >= 9.95 and not near_threshold else f"{pct:.1f}%"


def tests_for(bundle: dict, item_key: str, event: Optional[str] = None) -> List[dict]:
    """ The omnibus tests behind an item, compared between the arms. """
    return [r for r in bundle["omnibus"] if r["item"] == item_key and r["arms"].get("pub") and r["arms"].get("new")
            and (event is None or r.get("event") == event)]


def posthoc_p(result: dict, a: str, b: str) -> float:
    """ The smaller of the two pairwise post-hoc p-values (the article's test and the blocked one) of detectors `a` and `b`; nan if absent. """
    ps = [float(result[k].loc[a, b]) for k in ("posthoc_article", "posthoc_block") if result.get(k) is not None]
    return min(ps) if ps else float("nan")


def verdict(pct: float = 0.0, changed: bool = True, tests: Sequence[dict] = ()) -> Tuple[str, str]:
    """ The mark of an item: a test behind it that changes significance or an effect that changes sign contradicts the article's finding, whatever
    the size of the change; otherwise the mark follows the largest percent change (`pct`). """
    if any(r["flags"]["sig_flip"] or r["flags"]["sign_change"] for r in tests):
        return "Contradicting finding", "bad"
    if pct > LARGE_PCT:
        return "Large change", "large"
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
    return moves, ((abs(top["pct"]), f"{owner(top['det'])}'s {top['what']}") if top else (0.0, ""))


def top_row(rows: Sequence[dict]) -> dict:
    """ The row with the largest percent change. """
    return max((r for r in rows if np.isfinite(r["pct"])), key=lambda r: abs(r["pct"]))


def owner(det: str) -> str:
    """ Whose value a row is: a detector's, the pooled detectors' (Fig. 6's "All Detectors"), or the second human annotator's. """
    if det == "all":
        return "All Detectors"
    return name(det) if det in DET else "the second annotator"


def published_triple(c: dict) -> Optional[dict]:
    """ A Table 4 cell as published (hit rate in percent, RTO, RTD, one decimal) in the shape of an arm; None if the article has no such cell. """
    if c["published"] is None:
        return None
    hit, rto, rtd = c["published"]
    return {"hit_rate": hit / 100, "RTO": rto, "RTD": rtd}


def alignment_rows(cells: Sequence[dict], hit_rate: bool, against_published: bool = False) -> List[dict]:
    """ Table 4 and Fig. 3 as move_summary rows: the timing offset (RTO) and its spread (RTD) in samples as a share of TIMING_WINDOW, and for
    `hit_rate` the hit rate in percentage points. The change is v1.0 against the published-code arm, or, with `against_published`, against the
    published Table 4 cell (rows of cells the article does not print are left out). """
    rows = []
    for c in cells:
        a = published_triple(c) if against_published else c["arms"]["pub"]
        b = c["arms"]["new"]
        if a is None:
            continue
        cell = (c["gt"], c["detector"], c["event"], c["channel"])
        rows += [{"pct": 100 * abs(b[k] - a[k]) / TIMING_WINDOW, "det": c["detector"], "what": what, "metric": k, "cell": cell}
                 for k, what in (("RTO", "timing offset"), ("RTD", "timing spread"))]
        if hit_rate:
            rows.append({"pct": 100 * abs(b["hit_rate"] - a["hit_rate"]), "det": c["detector"], "what": "hit rate", "metric": "hit_rate", "cell": cell})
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

def thin_marks(numbers: dict) -> List[tuple]:
    """ Published Table 1 marks that the released code backs with fewer than three events, although the other detectors that carry the mark
    typically produce ten or more (name in the table, event type, events with the released code, events with v1.0, median events of the others). """
    then, now = numbers["pub"]["table1"]["event_counts"], numbers["new"]["table1"]["event_counts"]
    found = []
    for det, (published_name, _type, _ref, marks) in pubref.TABLE1.items():
        for label, short_label in EM_COLUMNS:
            peers = [then[d].get(label, 0) for d in pubref.TABLE1 if d != det and label in pubref.TABLE1[d][3]]
            if label in marks and peers and then[det].get(label, 0) < 3 and np.median(peers) >= 10:
                found.append((published_name, short_label, then[det].get(label, 0), now[det].get(label, 0), int(np.median(peers))))
    return found


def table1(numbers: dict) -> Item:
    new = numbers["new"]["table1"]

    def events(det: str, label: str) -> int:
        return new["event_counts"][det].get(label, 0)

    diffs = [(det, short, label in marks, events(det, label)) for det, (_n, _t, _r, marks) in pubref.TABLE1.items()
             for label, short in EM_COLUMNS if (label in marks) != (events(det, label) > 0)]

    def render() -> str:
        rows = []
        for det, (published_name, _type, ref, marks) in pubref.TABLE1.items():
            cells = []
            for label, _short in EM_COLUMNS:
                moved = (label in marks) != (events(det, label) > 0)
                mark = "&#10003;" if events(det, label) > 0 else ("&ndash;" if moved else "")
                cells.append(f'<td class="c{" hit" if moved else ""}">{mark}</td>')
            rows.append(f'<tr><td>{esc(published_name)}</td><td>{esc(new["threshold_type"][det])}</td><td class="ref">{esc(ref)}</td>{"".join(cells)}</tr>')
        headers = [th("Algorithm"), th("Threshold type"), th("Ref.")] + [th(s, "c") for _, s in EM_COLUMNS]
        note = ('<p class="note">A check means the detector produced events of that type on the 20 image recordings.'
                + (" The orange cell differs from the published table." if diffs else "") + "</p>")
        return table(headers, rows) + note

    def sentence(det: str, short: str, was_marked: bool, n_events: int) -> str:
        noun = EM_NOUN[short]
        if was_marked:
            return f"{name(det)}'s {short} mark is published, but v1.0 detects no {noun} events with it on the 20 image recordings."
        return (f"v1.0 detects {n_events} {noun} event{'s' if n_events != 1 else ''} with {name(det)} on the 20 image recordings, "
                "which the published table does not mark.")

    changed = " ".join(sentence(*d) for d in diffs) if diffs else "No mark changes."
    n_marks = len(pubref.TABLE1) * len(EM_COLUMNS)
    share = 100 * len(diffs) / n_marks
    # the one thin published mark, I-DT's blinks: the article's code relabeled the blink samples every detector starts from
    thin = [t for t in thin_marks(numbers) if t[:2] == ("I-DT", "BLI")]
    if thin:
        n_pub, n_v1 = thin[0][2], thin[0][3]
        unit = "event" if n_pub == 1 else "events"
        tail = f", backing the mark with {n_v1} events." if not diffs else f" (v1.0: {n_v1})."
        why = (f"In the article's code, I-DT overwrote initial blink labels as fixation or saccade, leaving its blink mark backed by "
               f"{n_pub} {unit}; v1.0 preserves blink labels{tail}")
    else:
        why = "Multiple implementation updates to the detectors."
    return Item(
        "table1", "Table", 1, "Detectors implemented in pEYES", 3, verdict(share, changed=bool(diffs)), changed, changed, why, right_html=render(),
        peak=(share, f"{len(diffs)} of {n_marks} marks"), cells=(len(diffs), n_marks, "marks"))


########################################################################################################################
# Table 2
########################################################################################################################

def table2(bundle: dict) -> Item:
    stim = {"all": "All", "image": "Image", "video": "Video", "moving_dot": "Moving dot"}
    rows, last, changes = [], None, []

    def cell(mismatched: dict, key: str, text: str, digits: int) -> str:
        m = mismatched.get(key)
        if m is None:
            return f'<td class="n">{text}</td>'
        delta = m["regenerated"] - m["printed"]
        small = f"{delta:+,.0f}".replace("-", "−") if digits == 0 else sg(delta, digits)
        return f'<td class="n hit">{text}<small>{small}</small></td>'

    for r in bundle["table2"]["rows"]:
        assert r["max_abs_diff_shipped_vs_corrected"] < 1e-9, "Table 2 is not expected to depend on the event constructor"
        reg, mismatched = r["regenerated"], r["mismatched_cells"]
        ev = reg["events"]["corrected_events"]
        first = stim[r["stimulus"]] if r["stimulus"] != last else ""
        last = r["stimulus"]
        values = [("subjects", f"{int(reg['subjects'])}", 0), ("sessions", f"{int(reg['sessions'])}", 0), ("samples", f"{int(reg['samples']):,}", 0),
                  ("events", f"{int(ev['n_events']):,}", 0)]
        values += [(f"%labels {n}", half_up(v, 1), 1) for n, v in zip(("U/I", "FIX", "SAC", "PSO", "SP", "BLI"), reg["pct_labels"])]
        values += [(f"%events {n}", half_up(v, 1), 1) for n, v in zip(("FIX", "SAC", "PSO", "SP", "BLI"), ev["pct_events"])]
        rows.append(f'<tr class="{"sep" if first else ""}"><td>{first}</td><td>{esc(r["annotator"])}</td>'
                    + "".join(cell(mismatched, key, text, digits) for key, text, digits in values) + "</tr>")
        changes += [{"pct": rel_change(m["printed"], m["regenerated"]), "key": key, "stimulus": stim[r["stimulus"]], "annotator": r["annotator"],
                     "printed": m["printed"], "regenerated": m["regenerated"]} for key, m in mismatched.items()]
    n_values = len(bundle["table2"]["rows"]) * len(values)
    group = ('<tr class="grp"><th colspan="4"></th><th class="c" colspan="2"># Annotated</th><th class="c" colspan="6">% Labels</th>'
             '<th class="c" colspan="5">% Events</th></tr>')
    headers = ([th("Stimulus"), th("Annotator"), th("Subjects", "n"), th("Sessions", "n"), th("Samples", "n"), th("Events", "n")]
               + [th(n, "n") for n in ("U/I", "FIX", "SAC", "PSO", "SP", "BLI", "FIX", "SAC", "PSO", "SP", "BLI")])
    html = table(headers, rows, classes="t2", group_row=group) + (
        '<p class="note">Orange cells differ from the published table; the small figure is the difference.</p>' if changes else "")
    if not changes:
        return Item("table2", "Table", 2, "Distribution of eye movement in the extended lund2013+ dataset", 5, verdict(changed=False),
                    "Raw annotation statistics, independent of the detectors.", right_html=html, cells=(0, n_values, "values"))
    combined = prov.table2_combined_events()

    def is_combined_typo(c: dict) -> bool:
        if c["stimulus"] != "All" or c["key"] != "events":
            return False
        others = [r for r in bundle["table2"]["rows"] if r["stimulus"] != "all" and r["annotator"] == c["annotator"]]
        parts_sum = sum(r["published"][3] for r in others)
        return abs(parts_sum - c["regenerated"]) < 0.5 and (combined is None or combined == c["printed"])

    typo_cells = [c for c in changes if is_combined_typo(c)]
    mark_changes = [c for c in changes if not is_combined_typo(c)]
    mark_top = max(mark_changes, key=lambda c: abs(c["pct"])) if mark_changes else None
    mark_pct = abs(mark_top["pct"]) if mark_top else 0.0
    counts = [c for c in changes if c["key"] in ("subjects", "sessions", "samples", "events")]
    percents = [c for c in changes if c not in counts]
    changed = f"{len(changes)} of the {n_values} values differ from the published table. "
    if percents:
        max_pp_diff = max(abs(c["regenerated"] - c["printed"]) for c in percents)
        changed += (f"{len(percents)} percentage cells differ by up to {max_pp_diff:.1f} percentage points "
                    f"(up to {pct_text(mark_pct)} relative) due to one-decimal rounding. ")
    if typo_cells:
        tc = typo_cells[0]
        changed += (f"In addition, the {tc['key'][:-1]} count for {tc['stimulus']} stimuli, {tc['annotator']} corrects a transcription typo "
                    f"in the published table ({tc['printed']:,.0f} printed vs. {tc['regenerated']:,.0f} in v1.0; omitted when classifying "
                    "the magnitude of change).")
    elif counts:
        top_c = max(counts, key=lambda c: abs(c["pct"]))
        changed += (f"The {top_c['key'][:-1]} count for {top_c['stimulus']} stimuli, {top_c['annotator']} is "
                    f"{top_c['printed']:,.0f} published vs. {top_c['regenerated']:,.0f} in v1.0.")
    why = "v1.0 does not alter human-annotation statistics: no detector is involved, and the published code and v1.0 produce identical numbers."
    if typo_cells:
        tc = typo_cells[0]
        others = [r for r in bundle["table2"]["rows"] if r["stimulus"] != "all" and r["annotator"] == tc["annotator"]]
        parts = [r["published"][3] for r in others]
        if combined == tc["printed"]:
            why += (f" In the published table, the {tc['stimulus']} / {tc['annotator']} event count ({tc['printed']:,.0f}) printed the combined "
                    f"RA + MN total (the BOTH row of the authors' committed output) rather than {tc['annotator']}'s "
                    f"{tc['regenerated']:,.0f} ({' + '.join(f'{p:,}' for p in parts)}).")
        else:
            why += f" The published count is not the sum of that annotator's published rows ({' + '.join(f'{p:,}' for p in parts)} = {sum(parts):,})."
    what = (f"the {mark_top['key'].replace('%labels ', '').replace('%events ', '')} share ({mark_top['stimulus']}, {mark_top['annotator']})"
            if mark_top else "one-decimal rounding")
    return Item(
        "table2", "Table", 2, "Distribution of eye movement in the extended lund2013+ dataset", 5, verdict(mark_pct, changed=True),
        changed.strip(), changed.strip(), why, right_html=html, peak=(mark_pct, what), cells=(len(changes), n_values, "values"), outside_v1=True)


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

    def moved(c: dict) -> bool:
        return fmt_cov(c["corrected"], c["published"]) != fmt_cov(c["published"], c["published"])

    def render() -> str:
        rows = []
        for event, label in (("fixation", "Fixation"), ("saccade", "Saccade"), ("pso", "PSO"), ("blink", "Blink")):
            crit = "".join(f'<td class="crit">{TABLE3_CRITERIA[event][k]}</td>' for k, _ in TABLE3_COLUMNS)
            cov = []
            for key, _ in TABLE3_COLUMNS:
                c = cells.get((event, key))
                if c is None:
                    cov.append('<td class="n">N/A</td>')
                elif moved(c):
                    cov.append(f'<td class="n hit">{fmt_cov(c["corrected"], c["published"])}<small>{sg(c["corrected"] - c["published"], 1)} pp</small></td>')
                else:
                    cov.append(f'<td class="n">{fmt_cov(c["corrected"], c["published"])}</td>')
            rows.append(f'<tr class="sep"><td>{label}</td><td class="k">criterion</td>{crit}</tr><tr><td></td><td class="k">coverage</td>{"".join(cov)}</tr>')
        headers = [th("Event type"), th(""), *[th(t, "n") for _, t in TABLE3_COLUMNS]]
        note = '<p class="note">Orange cells differ from the published table; the small figure is the change in percentage points.</p>'
        return table(headers, rows, classes="t3") + note

    changed_cells = [c for c in cells.values() if moved(c)]
    top = max(changed_cells, key=lambda c: abs(c["corrected"] - c["published"]), default=None)
    max_pp = abs(top["corrected"] - top["published"]) if top else 0.0
    velocity_only = all(c["criterion"] in ("peak_velocity", "min_velocity") for c in changed_cells)
    changed = (f"{len(changed_cells)} of the {len(cells)} coverage cells move" + (", all velocity-based" if velocity_only else "")
               + f", by up to {max_pp:.1f} percentage points.")
    what = f"the {top['event']} {top['criterion'].replace('_', ' ')} coverage" if top else ""
    return Item(
        "table3", "Table", 3, "Percentage of ground-truth events satisfying the default thresholds", 7,
        verdict(max_pp, changed=bool(changed_cells)), changed, changed, "Corrected linear pixel-to-degree conversion for angular velocities.",
        right_html=render(), peak=(max_pp, what), cells=(len(changed_cells), len(cells), "cells"))


########################################################################################################################
# Table 4 and Fig. 3
########################################################################################################################

def _shown(cell_arm: Optional[dict]) -> Optional[Tuple[float, float, float]]:
    if not cell_arm:
        return None
    return round(100 * cell_arm["hit_rate"], 1), round(cell_arm["RTO"], 1), round(cell_arm["RTD"], 1)


def table4_origin_text() -> str:
    """ Where the published Table 4 itself parts from the final released code, from the authors' two committed runs (published_provenance). """
    origin = prov.table4_origin()
    if not origin:
        return " Part of the difference is in the published table itself."
    early, late = origin["early only"], origin["late only"]
    return (f" Part of the difference is in the published table itself, which mixes two runs of the authors' code: {sum(early.values())} values "
            f"({names([d for d in DET if early[d]])}) come from an April 2025 notebook run that read the 500 Hz recordings as 500.0 Hz (both the final "
            f"released code and v1.0 read 499.9 Hz), {sum(late.values())} ({names([d for d in DET if late[d]])}) from a later run, "
            f"and {len(origin['neither'])} match neither run (typos).")


def table4_sign_typos() -> Dict[tuple, tuple]:
    """ Published Table 4 RTO values that are the sign-flipped value of what both of the authors' committed runs give: {(gt, detector, event,
    channel): (printed, value of the runs)}. """
    origin = prov.table4_origin()
    return {(gt, det, event, channel): (p, late) for gt, det, event, channel, metric, p, early, late in (origin["neither"] if origin else [])
            if metric == "RTO" and p != 0 and p == -early == -late}


def sign_typo_text(comparable: Sequence[dict]) -> str:
    """ Notes any published Table 4 RTO sign typo and explains that it is omitted from change-magnitude classification. """
    typos = table4_sign_typos()
    if not typos:
        return ""
    notes = []
    for (gt, det, event, channel), (printed, runs) in sorted(typos.items()):
        match = next((c for c in comparable if (c["gt"], c["detector"], c["event"], c["channel"]) == (gt, det, event, channel)), None)
        if match is None:
            continue
        v1 = match["arms"]["new"]["RTO"]
        notes.append(f"{owner(det)} {event} {channel} RTO for GT {gt}: printed {fnum(printed, 1)}, committed runs {fnum(runs, 1, True)}, v1.0 {fnum(v1, 2)}")
    if not notes:
        return ""
    noun = "Sign typos" if len(notes) > 1 else "A sign typo"
    verb = "were" if len(notes) > 1 else "was"
    return f" {noun} in the published table ({'; '.join(notes)}) {verb} omitted when classifying the magnitude of change."


def _alignment_rank_score(metric_idx: int, shown_triple: Tuple[float, float, float]) -> float:
    """ Lower is better: highest hit rate (idx 0), smallest |RTO| (idx 1), smallest RTD (idx 2). """
    if metric_idx == 0:
        return -shown_triple[0]
    if metric_idx == 1:
        return abs(shown_triple[1])
    return shown_triple[2]


def table4(bundle: dict) -> Item:
    cells = [c for c in bundle["alignment_cells"] if c["item"] == "Table 4"]
    by = {(c["gt"], c["event"], c["channel"], c["detector"]): c for c in cells}
    metrics = (("hit_rate", 100, TINT_FULL["hit"]), ("RTO", 1, TINT_FULL["RTO"]), ("RTD", 1, TINT_FULL["RTD"]))

    def render() -> str:
        top2_cutoffs: Dict[Tuple[str, str, str, int], float] = {}
        for gt in ("RA", "MN"):
            for e, ch in GROUPS:
                det_triples = [_shown(by[(gt, e, ch, d)]["arms"]["new"]) for d in DET
                               if by.get((gt, e, ch, d)) and by[(gt, e, ch, d)]["arms"].get("new")]
                if len(det_triples) >= 2:
                    for j in range(3):
                        top2_cutoffs[(gt, e, ch, j)] = sorted(_alignment_rank_score(j, st) for st in det_triples)[1]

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
                    b, published = c["arms"]["new"], c["published"]
                    sb = _shown(b)
                    for j, (metric, mult, scale) in enumerate(metrics):
                        suffix = "%" if j == 0 else ""
                        cutoff = top2_cutoffs.get((gt, e, ch, j))
                        is_top2 = (not human) and cutoff is not None and _alignment_rank_score(j, sb) <= cutoff + 1e-9
                        val_html = f"{fnum(sb[j] + 0.0, 1)}{suffix}"
                        if is_top2:
                            val_html = f"<b>{val_html}</b>"
                        if published is not None and sb[j] != published[j]:
                            strength = min(1.0, abs(b[metric] * mult - published[j]) / scale) * 42
                            style = f' style="background:color-mix(in srgb, var(--new) {strength:.0f}%, transparent)"' if strength > 2 else ""
                            tds.append(f'<td class="n"{style}>{val_html}<small>{sg(round(sb[j] - published[j], 1) + 0.0, 1)}</small></td>')
                        else:
                            tds.append(f'<td class="n">{val_html}</td>')
                rows.append(f'<tr class="{"human " if human else ""}{"sep" if i == 0 else ""}">' + "".join(tds) + "</tr>")
        note = ('<p class="note">RTO and RTD in samples. Within each column, the two best-performing detectors are shown in bold. '
                'Cells with a small figure differ from the published table (the tint shows the size of the change); the small figure is the change '
                '(points for hit rate, samples for RTO and RTD).</p>')
        return table(headers, rows, classes="t4", group_row=group_row) + note

    comparable = [c for c in cells if c["published"] is not None and c["arms"].get("new")]
    n_changed = sum(1 for c in comparable for j in range(3) if _shown(c["arms"]["new"])[j] != c["published"][j])
    typos = table4_sign_typos()
    against_printed = [r for r in alignment_rows(comparable, hit_rate=True, against_published=True)
                       if not (r["metric"] == "RTO" and r["cell"] in typos)]
    _, peak = move_summary(against_printed)
    # what v1.0 itself moves (against the released code), which is what the "Why" names
    moves, _ = move_summary(alignment_rows([c for c in comparable if c["detector"] in DET and c["arms"].get("pub")], hit_rate=True))

    def hit_move(c: dict) -> float:
        return 100 * c["arms"]["new"]["hit_rate"] - c["published"][0]

    def rto_move(c: dict) -> float:
        return c["arms"]["new"]["RTO"] - c["published"][1]

    non_typo_rto = [c for c in comparable if (c["gt"], c["detector"], c["event"], c["channel"]) not in typos]
    top_hit = max(comparable, key=lambda c: abs(hit_move(c)))
    top_rto = max(non_typo_rto or comparable, key=lambda c: abs(rto_move(c)))

    def direction(move: float) -> str:
        return "lower" if move < 0 else "higher"

    hit_where = f"GT {top_hit['gt']}, {top_hit['event']} {top_hit['channel']}s"
    rto_where = f"GT {top_rto['gt']}, {top_rto['event']} {top_rto['channel']}s"
    ra_cells = [c for c in non_typo_rto if c["gt"] == "RA"]
    ra_note = ""
    if top_rto["gt"] != "RA" and ra_cells:
        max_ra_rto = max(abs(rto_move(c)) for c in ra_cells)
        ra_note = f"; up to {fnum(max_ra_rto, 1)} samples for GT RA, matching Fig. 3"
    hit_text = f"hit rate, up to {fnum(abs(hit_move(top_hit)), 0)} pp {direction(hit_move(top_hit))} ({hit_where})"
    rto_text = f"RTO, up to {fnum(abs(rto_move(top_rto)), 1)} samples {direction(rto_move(top_rto))} ({rto_where}{ra_note})"
    largest = (f"{owner(top_hit['detector'])}'s {hit_text}, and its {rto_text}" if top_hit["detector"] == top_rto["detector"]
               else f"{owner(top_hit['detector'])}'s {hit_text}, and {owner(top_rto['detector'])}'s {rto_text}")
    changed = f"{n_changed} of the {3 * len(comparable)} values differ from the published table. The largest differences are {largest}.{sign_typo_text(comparable)}"
    # where the published table itself parts from the authors' released code (the audit has the cells)
    differing = [c for c in comparable if c["arms"].get("pub") and any(c["published"][j] != _shown(c["arms"]["pub"])[j] for j in range(3))]
    audit_counts = [k for k in bundle["checks"] if k["item"] == "Table 4" and k["printed_ok"] is not None]
    assert (len(differing), len(comparable)) == (sum(1 for k in audit_counts if not k["printed_ok"]), len(audit_counts)),         "Table 4 published-vs-released-code count disagrees with the audit"
    why = why_updates({d: v for d, v in moves.items() if d in DET}) + table4_origin_text()
    return Item(
        "table4", "Table", 4, "Temporal alignment of fixation and saccade boundaries", 10,
        verdict(peak[0], changed=n_changed > 0, tests=tests_for(bundle, "Table 4 / Fig. 3 / Appendix F2")),
        changed, changed, why, right_html=render(), peak=peak, cells=(n_changed, 3 * len(comparable), "values"), outside_v1=bool(differing))


def fig3(bundle: dict) -> Item:
    cells = [c for c in bundle["alignment_cells"] if c["item"] == "Table 4" and c["gt"] == "RA"
             and c["detector"] in DET and c["arms"].get("pub") and c["arms"].get("new")]

    def peak_where(metric: str) -> Tuple[float, str]:
        top_val = max(abs(c["arms"]["new"][metric] - c["arms"]["pub"][metric]) for c in cells)
        top_cells = [c for c in cells if abs(abs(c["arms"]["new"][metric] - c["arms"]["pub"][metric]) - top_val) < 1e-6]
        dets = names(sorted({c["detector"] for c in top_cells}, key=DET.index))
        bnds = names_of(sorted({f"{c['event']} {c['channel']}s" for c in top_cells}))
        return top_val, f"{dets}, {bnds}"

    max_rto, rto_who = peak_where("RTO")
    max_rtd, rtd_who = peak_where("RTD")
    moves, peak = move_summary(alignment_rows(cells, hit_rate=False))
    share = f"{pct_text(peak[0])} of the {TIMING_WINDOW}-sample matching window"
    if f"{max_rto:.1f}" == f"{max_rtd:.1f}" and rto_who == rtd_who:
        changed = f"Mean timing offsets (RTO) and their spread (RTD) each shift by up to {max_rto:.1f} samples ({rto_who}), {share}."
    elif rto_who == rtd_who:
        changed = (f"Mean timing offsets (RTO) shift by up to {max_rto:.1f} samples and their spread (RTD) by up to {max_rtd:.1f} samples "
                   f"(both {rto_who}), at most {share}.")
    else:
        changed = (f"Mean timing offsets (RTO) shift by up to {max_rto:.1f} samples ({rto_who}) and their spread (RTD) by up to "
                   f"{max_rtd:.1f} samples ({rtd_who}), at most {share}.")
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
            rows.append({"pct": rel_change(a, b), "det": d, "what": f"mean {label}", "label": label, "values": values_text(a, b)})
        before, after = (sorted(DET, key=lambda d: -arm[key][d]["mean"]) for arm in (pub, new))
        if before != after:
            order_changes.append((label, frozenset(d for i, d in enumerate(before) if after[i] != d), before))
    moves, peak = move_summary(rows)
    top = top_row(rows)
    leaders_pub = {max(DET, key=lambda d: pub[key][d]["mean"]) for key, _ in metrics}
    leaders_new = {max(DET, key=lambda d: new[key][d]["mean"]) for key, _ in metrics}
    same_top = (leaders_pub == leaders_new and len(leaders_new) == 1)
    top_leader_tail = f", while {name(next(iter(leaders_new)))} remains the top-performing detector across all three" if same_top else ""
    order = "is unchanged." if not order_changes else f"changes for {names_of([label for label, _, _ in order_changes])}"
    swapped = {moved for _, moved, _ in order_changes}
    if order_changes and len(swapped) == 1 and len(next(iter(swapped))) == 2:
        pair_ = next(iter(swapped))
        by_where: Dict[str, List[str]] = {}
        for label, _, before_order in order_changes:
            positions = sorted(before_order.index(d) for d in pair_)
            where = ("the bottom two" if positions == [len(DET) - 2, len(DET) - 1] else "the top two" if positions == [0, 1]
                     else f"places {positions[0] + 1} and {positions[1] + 1}")
            by_where.setdefault(where, []).append(label)
        detail = by_where and (next(iter(by_where)) if len(by_where) == 1 else "; ".join(f"{w} for {names_of(ls)}" for w, ls in by_where.items()))
        order += f", though only {names(sorted(pair_, key=DET.index))} swap places ({detail}){top_leader_tail}."
    elif order_changes:
        order += f"{top_leader_tail}."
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
            rows.append({"pct": rel_change(a, b, DPRIME), "det": d, "what": f"d&prime; at {channel}s", "where": f"{channel}s", "values": (f"{a:.3f} to {b:.3f}" if near_zero(a, DPRIME) else values_text(a, b)),
                         "skipped": near_zero(a, DPRIME)})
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
               f"{ranking}{skipped_text(rows, DPRIME)}")
    return Item(
        f"fig{figure}", "Figure", figure, f"{event.title()} boundary sensitivity index across temporal thresholds, relative to RA", page,
        verdict(peak[0], tests=tests), changed, changed, why_updates(moves), peak=peak)


########################################################################################################################
# Fig. 6
########################################################################################################################

def fig6(bundle: dict, numbers: dict, published: Dict[str, Dict[str, Dict[str, float]]]) -> Item:
    """ Fig. 6. `published` holds the median dots of the published figure (comparison_published_crops.read_fig6_medians); they are the
    reference, and v1.0's medians (the pooled "All Detectors" dots from the Wilcoxon tests behind the figure) are measured against them. """
    pub, new = numbers["pub"]["fig6_saccade"], numbers["new"]["fig6_saccade"]
    tests = tests_for(bundle, "Fig. 6 / Appendix L3", event="saccade")
    pooled = {r["gt"]: r["arms"]["new"] for r in tests}
    rows, fix_rows = [], []
    for gt in ("RA", "MN"):
        for boundary in ("onset", "offset"):
            for d in DET + ["all"]:
                b = pooled[gt][f"median_{boundary}"] if d == "all" else new[gt][boundary][d]["median"]
                a = published[gt][boundary][d]
                rows.append({"pct": rel_change(a, b, DPRIME), "det": d, "what": f"median d&prime; (GT {gt}, {boundary}s)", "where": f"GT {gt}, {boundary}s",
                             "values": (f"{a:.3f} to {b:.3f}" if near_zero(a, DPRIME) else values_text(a, b)), "skipped": near_zero(a, DPRIME)})
                if d in DET:
                    fix_rows.append({"pct": rel_change(pub[gt][boundary][d]["median"], b, DPRIME), "det": d, "what": ""})
    moves, _ = move_summary(fix_rows)
    _, peak = move_summary(rows)
    top = {k: top_row([r for r in rows if keep(r["det"])]) for k, keep in (
        ("remodnav", lambda d: d == "remodnav"), ("all", lambda d: d == "all"), ("rest", lambda d: d not in ("remodnav", "all")))}

    def higher(r: dict) -> str:
        return "higher" if r["pct"] > 0 else "lower"

    all_sig = all(r["arms"][a]["p"] < 0.001 for r in tests for a in ("pub", "new"))
    changed = (f"Median d&prime; is {higher(top['remodnav'])} than published for REMoDNaV (by up to {pct_text(abs(top['remodnav']['pct']))}, "
               f"{top['remodnav']['where']}: {top['remodnav']['values']}) and for the pooled All Detectors dots (up to {pct_text(abs(top['all']['pct']))}), "
               f"and changes by up to {pct_text(abs(top['rest']['pct']))} for the other detectors ({name(top['rest']['det'])}, {top['rest']['where']}: "
               f"{top['rest']['values']}). The onset advantage over offsets " + ("stays significant (p &lt; 0.001)." if all_sig else "changes significance.")
               + skipped_text(rows, DPRIME))
    dots = {d: [published["RA"][b][d] for b in ("onset", "offset")] for d in ("remodnav", "all")}
    then, now = prov.fig6_pooled_medians(prov.EARLY), prov.fig6_pooled_medians(prov.LATE)
    stale = bool(then and now) and all(abs(dots["all"][j] - then["RA"][j]) < 0.05 and abs(dots["all"][j] - now["RA"][j]) > 0.2 for j in (0, 1))
    gap = prov.rerun_fig6_gap()
    fig6_tail = "" if gap is None else f", to within {math.ceil(gap * 100) / 100:.2f} on the pooled medians"
    why = why_updates(moves) + (f" The published REMoDNaV and All Detectors dots come from an earlier code state: REMoDNaV's minimum saccade duration was "
                                f"still wrong (fixed in June 2025), and re-running that state with the 500 Hz recordings read as 500.0 Hz, as before May 2025, "
                                f"matches them{fig6_tail}. They differ from the article's own Fig. 5 and Appendix L3.{prov.fig6_nh_dots_text(published)}" if stale
                                else " Part of the difference is in the published figure itself.")
    off_code = any(abs(rel_change(pub[gt][boundary][d]["median"], published[gt][boundary][d])) >= SLIGHT_PCT
                   for gt in ("RA", "MN") for boundary in ("onset", "offset") for d in DET)
    return Item(
        "fig6", "Figure", 6, "Detection sensitivity index (d&prime;) for saccade onsets and offsets", 13,
        verdict(peak[0], tests=tests), changed, changed, why, peak=peak, outside_v1=off_code)


########################################################################################################################

def build_items(bundle: dict, numbers: dict, published_fig6: Dict[str, Dict[str, Dict[str, float]]]) -> List[Item]:
    items = {i.key: i for i in (table1(numbers), fig1(bundle), table2(bundle), table3(bundle), fig2(bundle, numbers), fig3(bundle), table4(bundle),
                                boundary_item(bundle, numbers, "fixation"), boundary_item(bundle, numbers, "saccade"), fig6(bundle, numbers, published_fig6))}
    order = ["table1", "fig1", "table2", "table3", "fig2", "fig3", "table4", "fig4", "fig5", "fig6"]       # the article's order
    return [items[k] for k in order]
