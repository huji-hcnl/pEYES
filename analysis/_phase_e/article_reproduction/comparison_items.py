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

Marks, by the largest change an item shows between published code and v1.0, each measured on the item's own scale: Cohen's d for
distributions and per-recording values (for the d' figures on each detector's per-recording d' values, never on the d' difference itself),
and a percent change for event counts, proportions (hit rates, coverage: percentage points) and timing offsets (samples, as a share of the
matching window of Table 4 and Fig. 3):
    Unchanged           no value differs
    Slight change       d below 0.2 and percent changes below 20%
    Visible change      d from 0.2 to 0.7 or percent changes from 20% to 50%
    Large change        a statistical test changes significance, an effect changes sign, d above 0.7 or percent changes above 50%
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from analysis._phase_e.article_reproduction import published_reference as pubref
from analysis._phase_e.article_reproduction import report_common as rc
from analysis._phase_e.article_reproduction.report_style import DETECTOR_NAMES, esc, fnum, table, th

DET = ["ivt", "ivvt", "idt", "idvt", "engbert", "nh", "remodnav"]
SLIGHT_D, LARGE_D = 0.2, 0.7                   # Cohen's d between the published code and v1.0
SLIGHT_PCT, LARGE_PCT = 20.0, 50.0             # percent change of an event count, a proportion (points) or a timing offset (share of the window)
MATCH_WINDOW = 20                              # samples; matches farther apart than this are not hits in Table 4 and Fig. 3 (the notebooks' MATCHING_THRESHOLD)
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
    effects: Dict[str, float] = field(default_factory=dict)      # per detector: the largest |Cohen's d| between the arms (d-based items only)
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


def d_between(a: dict, b: dict) -> float:
    return rc.cohens_d(a["mean"], a["sd"], a["n"], b["mean"], b["sd"], b["n"])


def tests_for(bundle: dict, item_key: str, event: Optional[str] = None) -> List[dict]:
    """ The omnibus tests behind an item, compared between the arms. """
    return [r for r in bundle["omnibus"] if r["item"] == item_key and r["arms"].get("pub") and r["arms"].get("new")
            and (event is None or r.get("event") == event)]


def posthoc_p(result: dict, a: str, b: str) -> float:
    """ The smaller of the two pairwise post-hoc p-values (the article's test and the blocked one) of detectors `a` and `b`; nan if absent. """
    ps = [float(result[k].loc[a, b]) for k in ("posthoc_article", "posthoc_block") if result.get(k) is not None]
    return min(ps) if ps else float("nan")


def verdict(max_effect: float = 0.0, max_pct: float = 0.0, changed: bool = True, tests: Sequence[dict] = (),
            sign_change: bool = False) -> Tuple[str, str]:
    """ The mark of an item: its largest Cohen's d (`max_effect`) and its largest percent change (`max_pct`). """
    large = (any(r["flags"]["sig_flip"] or r["flags"]["sign_change"] for r in tests) or sign_change
             or (np.isfinite(max_effect) and max_effect > LARGE_D) or max_pct > LARGE_PCT)
    if large:
        return "Large change", "bad"
    if not changed:
        return "Unchanged", "ok"
    if (np.isfinite(max_effect) and max_effect >= SLIGHT_D) or max_pct >= SLIGHT_PCT:
        return "Visible change", "warn"
    return "Slight change", "info"


def why_updates(moves: Dict[str, float], floor: float = SLIGHT_D) -> str:
    """ "Updated implementations of ..." with the detectors that move noticeably: at least `floor` (a Cohen's d by default; pass 0 for
    percent moves) and at least a third as much as the largest mover (the largest mover alone when none reaches the floor). """
    finite = {d: v for d, v in moves.items() if np.isfinite(v) and v > 0}
    if not finite:
        return "Updated detector implementations."
    ranked = sorted(finite.items(), key=lambda kv: -kv[1])
    movers = [d for d, v in ranked if v >= max(floor, ranked[0][1] / 3)] or [ranked[0][0]]
    if len(movers) <= 4:
        return f"Updated implementations of {names(movers)}."
    return f"Updated implementations of several detectors, mostly {names(movers[:2])}."


def alignment_movement(cells: Sequence[dict], hit_rate: bool) -> Dict[str, float]:
    """ Per detector, the largest change between the arms in the units Table 4 and Fig. 3 are read in, as a percentage: the timing offset
    (RTO) and its spread (RTD) in samples as a share of the matching window, and for `hit_rate` the hit rate in percentage points. """
    moves: Dict[str, float] = {}
    for c in cells:
        a, b = c["arms"]["pub"], c["arms"]["new"]
        shifts = [abs(b[k] - a[k]) for k in ("RTO", "RTD") if np.isfinite(b[k]) and np.isfinite(a[k])]
        pct = 100 * max(shifts, default=0.0) / MATCH_WINDOW
        if hit_rate:
            pct = max(pct, 100 * abs(b["hit_rate"] - a["hit_rate"]))
        moves[c["detector"]] = max(moves.get(c["detector"], 0.0), pct)
    return moves


def effect_clause(effects: Dict[str, float], mover: str) -> str:
    """ For the d' figures: the Cohen's d that sets the mark, quoted beside the raw d' change (of detector `mover`) so the two are not mistaken
    for each other. d is computed on each detector's per-recording d' values (the shift in units of their spread), not on the d' difference. """
    lead = max(effects, key=effects.get)
    return f"Cohen's d of the per-recording d&prime; values is at most {effects[lead]:.2f}" + ("" if lead == mover else f" ({name(lead)})")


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
    return Item(
        "table1", "Table", 1, "Detectors implemented in pEYES", 3, verdict(0.0, changed=bool(diffs)), changed, changed,
        "Multiple implementation updates to the detectors.", left_html=render("left"), right_html=render("right"),
        cells=(len(diffs), len(pubref.TABLE1) * len(EM_COLUMNS), "marks"))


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
        "table2", "Table", 2, "Distribution of eye movements in the extended lund2013+ dataset", 5, verdict(0.0, changed=False),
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
    max_pp = max((abs(c["delta_pp"]) for c in moved), default=0.0)
    velocity_only = all(c["criterion"] in ("peak_velocity", "min_velocity") for c in moved)
    changed = (f"{len(moved)} of the {len(cells)} coverage cells move" + (", all velocity-based" if velocity_only else "")
               + f", by up to {max_pp:.1f} percentage points.")
    return Item(
        "table3", "Table", 3, "Percentage of ground-truth events satisfying the default thresholds", 7,
        verdict(max_pct=max_pp, changed=bool(moved)), changed, changed, "A fixed implementation for calculating angular velocities.",
        left_html=render("left"), right_html=render("right"), cells=(len(moved), len(cells), "cells"))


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
    movement = alignment_movement(comparable, hit_rate=True)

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
    sign_change = any(c["change"]["RTO_sign_change"] for c in comparable)
    return Item(
        "table4", "Table", 4, "Temporal alignment of fixation and saccade boundaries", 10,
        verdict(max_pct=max(movement.values()), changed=n_changed > 0, tests=tests_for(bundle, "Table 4 / Fig. 3 / Appendix F2"), sign_change=sign_change),
        changed, changed, why_updates(movement, floor=0.0), note, left_html=render("left"), right_html=render("right"),
        cells=(n_changed, 3 * len(comparable), "values"))


def fig3(bundle: dict) -> Item:
    cells = [c for c in bundle["alignment_cells"] if c["item"] == "Table 4" and c["gt"] == "RA"
             and c["detector"] in DET and c["arms"].get("pub") and c["arms"].get("new")]
    max_rto = max(abs(c["arms"]["new"]["RTO"] - c["arms"]["pub"]["RTO"]) for c in cells)
    max_rtd = max(abs(c["arms"]["new"]["RTD"] - c["arms"]["pub"]["RTD"]) for c in cells)
    movement = alignment_movement(cells, hit_rate=False)
    share = f"{max(movement.values()):.0f}% of the {MATCH_WINDOW}-sample matching window"
    changed = (f"Mean timing offsets (RTO) and their spread (RTD) each shift by up to {max_rto:.1f} samples, {share}." if f"{max_rto:.1f}" == f"{max_rtd:.1f}"
               else f"Mean timing offsets (RTO) shift by up to {max_rto:.1f} samples and their spread (RTD) by up to {max_rtd:.1f}, at most {share}.")
    return Item(
        "fig3", "Figure", 3, "Distribution of temporal misalignments relative to RA's boundaries", 9,
        verdict(max_pct=max(movement.values()), tests=tests_for(bundle, "Table 4 / Fig. 3 / Appendix F2"),
                sign_change=any(c["change"]["RTO_sign_change"] for c in cells)),
        changed, changed, why_updates(movement, floor=0.0))


########################################################################################################################
# Fig. 1
########################################################################################################################

def fig1(bundle: dict) -> Item:
    f1 = bundle["fig1"]
    rows = []
    for event in ("fixation", "saccade"):
        for det in DET:
            ch = f1[event]["detectors"][det]["change"]
            rows.append({"event": event, "det": det, "pct": ch["n_change_pct"], "dur_d": ch["duration_d"], "amp_d": ch["amplitude_d"]})
    top = max(rows, key=lambda r: abs(r["pct"]))
    max_pct = abs(top["pct"])
    max_d = max(max(abs(r["dur_d"]), abs(r["amp_d"])) for r in rows)
    effects: Dict[str, float] = {}
    movement: Dict[str, float] = {}         # for naming the detectors that move: a count change of 20% weighs like d = 0.2
    for r in rows:
        d = max(abs(r["dur_d"]), abs(r["amp_d"]))
        effects[r["det"]] = max(effects.get(r["det"], 0.0), d)
        movement[r["det"]] = max(movement.get(r["det"], 0.0), d, abs(r["pct"]) / 100.0)
    shape = ("the duration and amplitude distributions barely move." if max_d < SLIGHT_D
             else f"the duration and amplitude distributions shift by up to d = {max_d:.2f}.")
    changed = f"Event counts shift by up to {max_pct:.0f}%, most for {name(top['det'])}'s {top['event']}s; {shape}"
    return Item(
        "fig1", "Figure", 1, "Distribution of EM features across detectors and annotators", 3,
        verdict(max_d, max_pct), changed, changed, why_updates(movement), effects=effects)


########################################################################################################################
# Fig. 2
########################################################################################################################

def fig2(bundle: dict, numbers: dict) -> Item:
    pub, new = numbers["pub"]["fig2_agreement_RA"], numbers["new"]["fig2_agreement_RA"]
    metrics = [("cohen's_kappa", "Cohen's kappa"), ("mcc", "MCC"), ("complement_nld", "1-NLD")]
    moves, order_changes, effects = [], [], {d: 0.0 for d in DET}
    for key, label in metrics:
        for d in DET:
            moves.append((abs(new[key][d]["mean"] - pub[key][d]["mean"]), d, label))
            effects[d] = max(effects[d], abs(d_between(pub[key][d], new[key][d])))
        if sorted(DET, key=lambda d: -pub[key][d]["mean"]) != sorted(DET, key=lambda d: -new[key][d]["mean"]):
            order_changes.append(label)
    top = max(moves)
    order = "is unchanged." if not order_changes else f"changes for {', '.join(order_changes)}."
    changed = f"Mean agreement moves by at most {top[0]:.3f} ({name(top[1])}, {top[2]}), and the order of the detectors {order}"
    return Item(
        "fig2", "Figure", 2, "Distribution of sample-level agreement between annotator RA and the detectors", 8,
        verdict(max(effects.values()), tests=tests_for(bundle, "Fig. 2 / Appendix D2")), changed, changed, why_updates(effects),
        effects=effects)


########################################################################################################################
# Fig. 4 and Fig. 5
########################################################################################################################

def boundary_item(bundle: dict, numbers: dict, event: str) -> Item:
    figure, item_key, page = (4, "Fig. 4 / Appendix G2", 11) if event == "fixation" else (5, "Fig. 5 / Appendix H2", 12)
    pub, new = numbers["pub"]["fig4_5_boundary_RA"][event], numbers["new"]["fig4_5_boundary_RA"][event]
    moves, effects = [], {d: 0.0 for d in DET}
    for channel in ("onset", "offset"):
        for d in DET:
            a, b = pub[channel]["at5"][d], new[channel]["at5"][d]
            moves.append({"channel": channel, "det": d, "delta": b["mean"] - a["mean"]})
            effects[d] = max(effects[d], abs(d_between(a, b)))
    top = max(moves, key=lambda m: abs(m["delta"]))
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
    changed = f"d&prime; at the 5-sample window moves by up to {abs(top['delta']):.2f} ({name(top['det'])}); {effect_clause(effects, top['det'])}. {ranking}"
    return Item(
        f"fig{figure}", "Figure", figure, f"{event.title()} boundary sensitivity index across temporal thresholds, relative to RA", page,
        verdict(max(effects.values()), tests=tests), changed, changed, why_updates(effects), effects=effects)


########################################################################################################################
# Fig. 6
########################################################################################################################

def fig6(bundle: dict, numbers: dict) -> Item:
    pub, new = numbers["pub"]["fig6_saccade"], numbers["new"]["fig6_saccade"]
    moves, effects = [], {d: 0.0 for d in DET}
    for gt in ("RA", "MN"):
        for boundary in ("onset", "offset"):
            for d in DET:
                a, b = pub[gt][boundary][d], new[gt][boundary][d]
                moves.append({"gt": gt, "det": d, "delta": b["median"] - a["median"]})
                effects[d] = max(effects[d], abs(d_between(a, b)))
    top = max(moves, key=lambda m: abs(m["delta"]))
    tests = tests_for(bundle, "Fig. 6 / Appendix L3", event="saccade")
    all_sig = all(r["arms"][a]["p"] < 0.001 for r in tests for a in ("pub", "new"))
    changed = (f"Median d&prime; moves by up to {abs(top['delta']):.2f} ({name(top['det'])}, GT {top['gt']}); {effect_clause(effects, top['det'])}. "
               "The onset advantage over offsets " + ("stays significant (p &lt; 0.001)." if all_sig else "changes significance."))
    medians = [pub["RA"][b]["remodnav"]["median"] for b in ("onset", "offset")]
    means = [numbers["pub"]["fig4_5_boundary_RA"]["saccade"][b]["at5"]["remodnav"]["mean"] for b in ("onset", "offset")]
    note = ("The REMoDNaV panel of the published Fig. 6 shows median d&prime; of about 2.4 (onsets) and 1.0 (offsets) for GT RA, read off the image. "
            f"The published code gives {fnum(medians[0], 1)} and {fnum(medians[1], 1)}. The published Fig. 5, which shows the same detector and boundaries "
            f"as means ({fnum(means[0], 1)} and {fnum(means[1], 1)}), and the authors' committed notebook output agree with the code. The cause is not known.")
    return Item(
        "fig6", "Figure", 6, "Detection sensitivity index (d&prime;) for saccade onsets and offsets", 13,
        verdict(max(effects.values()), tests=tests), changed, changed, why_updates(effects), note, effects=effects)


########################################################################################################################

def build_items(bundle: dict, numbers: dict) -> List[Item]:
    items = {i.key: i for i in (table1(numbers), fig1(bundle), table2(bundle), table3(bundle), fig2(bundle, numbers), fig3(bundle), table4(bundle),
                                boundary_item(bundle, numbers, "fixation"), boundary_item(bundle, numbers, "saccade"), fig6(bundle, numbers))}
    order = ["table1", "fig1", "table2", "table3", "fig2", "fig3", "table4", "fig4", "fig5", "fig6"]       # the article's order
    return [items[k] for k in order]
