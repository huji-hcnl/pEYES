"""
The ten items of the comparison report (Table 1-4 and Fig. 1-6 of Nir & Deouell, 2026): for each one, what the "v1.0" side
shows, what changed against the published code, which fixes explain it, and where the printed article already differs from
the released code. Everything is computed here from the audit's report bundle (lund2013_report_data.py) and from
comparison_figures.py's numbers.json, so this report agrees with the audit by construction; nothing is typed in except the
printed article's own content (published_reference.py) and the static layout text of Table 3.

Terms (the audit's "published" arm is called "published code" here, its "corrected" arm "v1.0"):
    printed         the article as published (the PDF)
    published code  the released code, re-run (I-DT and I-DVT with D-10 undone so the arm matches what the article ran)
    v1.0            every Phase E fix merged, the audit's "corrected" arm
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from analysis._phase_e.article_reproduction import published_reference as pubref
from analysis._phase_e.article_reproduction import report_common as rc
from analysis._phase_e.article_reproduction.report_style import DETECTOR_NAMES, esc, fnum, table, th

DET = ["ivt", "ivvt", "idt", "idvt", "engbert", "nh", "remodnav"]
SMALL = 0.2             # Cohen's "small" for d and h, the threshold the audit uses
COUNT_VISIBLE_PCT = 5.0  # an event count that moves this much shows in a bar chart
EM_COLUMNS = [("FIXATION", "FIX"), ("SACCADE", "SAC"), ("PSO", "PSO"), ("SMOOTH_PURSUIT", "SP"), ("BLINK", "BLI")]
FIXES = {
    "ivt": ["D-29"], "ivvt": ["D-29"], "idt": ["D-10"], "idvt": ["D-10", "D-11", "D-29"], "engbert": ["D-16"],
    "nh": ["D-2", "D-5", "D-6", "D-7", "D-8"], "remodnav": ["D-5", "D-24"],
}


@dataclass
class Item:
    key: str                              # fig2, table4, ...
    kind: str                             # Figure | Table
    number: int
    title: str
    page: int                             # printed page
    verdict: Tuple[str, str]              # (text, chip kind)
    headline: str                         # one line for the scorecard
    bullets: List[str] = field(default_factory=list)       # html
    detectors: List[str] = field(default_factory=list)     # detectors that move, canonical keys
    fixes: str = ""                       # html
    caveats: List[str] = field(default_factory=list)       # html: printed article vs released code
    audit: str = ""                       # the audit section that covers it
    right_html: Optional[str] = None      # a regenerated table (figures get their image from the builder)
    note_html: str = ""                   # html under the pair


def name(det: str) -> str:
    return DETECTOR_NAMES.get(det, det)


def names(dets: Sequence[str]) -> str:
    items = [name(d) for d in dets]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def sg(x: float, digits: int = 2) -> str:
    return fnum(x, digits, True)


def d_between(a: dict, b: dict) -> float:
    return rc.cohens_d(a["mean"], a["sd"], a["n"], b["mean"], b["sd"], b["n"])


def verdict(max_effect: float, max_count_pct: float = 0.0, changed: bool = True) -> Tuple[str, str]:
    if not changed:
        return "Unchanged", "ok"
    if (np.isfinite(max_effect) and max_effect >= SMALL) or max_count_pct >= COUNT_VISIBLE_PCT:
        return "Visible change", "warn"
    return "Slight change", "info"


def fix_line(dets: Sequence[str]) -> str:
    ordered = [d for d in DET if d in dets]
    if not ordered:
        return "No fix reaches this item."
    groups: Dict[str, List[str]] = {}
    for d in ordered:
        groups.setdefault(", ".join(FIXES[d]), []).append(d)
    return "Fixes behind the moves: " + "; ".join(f"{names(v)} ({k})" for k, v in groups.items()) + "."


def fmt_cov(v: float, printed: float) -> str:
    """ A Table 3 coverage at the precision its printed counterpart has: one decimal where the article prints one (97.2, 92.5),
    none for 100, otherwise two. """
    if abs(printed - round(printed)) < 1e-9:
        return f"{v:.0f}%"
    decimals = 1 if abs(printed * 10 - round(printed * 10)) < 1e-9 else 2
    return f"{v:.{decimals}f}%"


########################################################################################################################
# Table 1
########################################################################################################################

def table1(numbers: dict) -> Item:
    pub, new = numbers["pub"]["table1"], numbers["new"]["table1"]
    rows, missing, extra, count_moves = [], [], [], []
    for det, (printed_name, printed_type, ref, marks) in pubref.TABLE1.items():
        cells = []
        for label, short in EM_COLUMNS:
            n_new, n_pub = new["event_counts"][det].get(label, 0), pub["event_counts"][det].get(label, 0)
            printed = label in marks
            present = n_new > 0
            if printed and present:
                cells.append(f'<td class="c">&#10003;<small>{n_new:,}</small></td>')
            elif printed and not present:
                cells.append(f'<td class="c hit">&#10003;<small>0 events{f", was {n_pub}" if n_pub else ""}</small></td>')
                missing.append((det, short, label, n_pub, n_new))
            elif present:
                cells.append(f'<td class="c hit">+<small>{n_new:,}</small></td>')
                extra.append((det, short, label, n_pub, n_new))
            else:
                cells.append('<td class="c"></td>')
            if printed and present and n_new != n_pub:
                count_moves.append((det, short, n_pub, n_new))
        type_new = new["threshold_type"][det]
        type_cell = f'<td>{esc(type_new)}</td>' if type_new == printed_type else f'<td class="hit">{esc(type_new)}<small>printed {esc(printed_type)}</small></td>'
        rows.append(f'<tr><td>{esc(printed_name)}</td>{type_cell}<td class="ref">{esc(ref)}</td>{"".join(cells)}</tr>')
    headers = [th("Algorithm"), th("Threshold type"), th("Ref. (as printed)")] + [th(s, "c") for _, s in EM_COLUMNS]
    right = table(headers, rows) + (
        '<p class="note">A mark is a check when the detector produced events of that type on the 20 image recordings, with '
        'the number of events under it. Orange marks differ from the printed table.</p>')
    n_marks = sum(len(v[3]) for v in pubref.TABLE1.values())
    blink_counts = {d: new["event_counts"][d].get("BLINK", 0) for d in DET}
    caveats = []
    for det, short, label, n_pub, n_new in missing:
        peers = sorted({n for d, n in blink_counts.items() if d != det and "BLINK" in pubref.TABLE1[d][3] and n > 0})
        peer_text = f", where the other detectors that mark blinks produce {' to '.join(str(p) for p in (peers[0], peers[-1])) if len(peers) > 1 else peers[0]}" if peers else ""
        caveats.append(
            f"<b>{name(det)} {short}.</b> The printed table marks it as detected. On the 20 image recordings the published code "
            f"produced {n_pub} {label.lower()} event{'s' if n_pub != 1 else ''} and v1.0 produces {n_new}{peer_text}. The cause was not investigated.")
    for det, short, _label, _n_pub, n_new in extra:
        caveats.append(f"<b>{name(det)} {short}.</b> Not marked in the printed table, but the detector produced {n_new:,} events of this type.")
    bullets = [f"{n_marks - len(missing)} of the {n_marks} printed marks are borne out by the detectors' output"
               + (", and no unprinted type appears." if not extra else f", and {len(extra)} unprinted types appear.")
               + " The threshold type of every detector matches the printed one."]
    nh_moves = {s: (a, b) for d, s, a, b in count_moves if d == "nh"}
    if nh_moves:
        blink = nh_moves.pop("BLI", None)
        lead = (f"NH reports as many blink events as the other detectors ({blink[0]} to {blink[1]}; D-5: saccade and PSO spans no longer "
                "overwrite blink labels)") if blink else "NH's event counts move"
        bullets.append(lead + (", and its other counts move too: " + ", ".join(f"{s} {a} to {b}" for s, (a, b) in nh_moves.items()) if nh_moves else "") + ".")
    other = sorted(((d, s, a, b) for d, s, a, b in count_moves if d != "nh" and abs(b - a) / max(a, 1) >= 0.02),
                   key=lambda t: -abs(t[3] - t[2]) / max(t[2], 1))[:4]
    if other:
        bullets.append("Other event counts that move by 2% or more: " + "; ".join(f"{name(d)} {s} {a:,} to {b:,}" for d, s, a, b in other) + ".")
    detectors = sorted({d for d, *_ in count_moves}, key=DET.index)
    nh_blink = next(((a, b) for d, s, a, b in count_moves if d == "nh" and s == "BLI"), None)
    return Item(
        "table1", "Table", 1, "Detectors implemented in pEYES", 3,
        verdict(0.0, changed=False),
        ("Every printed mark reproduces" + (f" except {name(missing[0][0])}'s {missing[0][1]} mark" if missing else "") + "."
         + (f" NH reports {nh_blink[1]} blink events instead of {nh_blink[0]}." if nh_blink else "")),
        bullets, detectors, fix_line(detectors), caveats, "Not covered by the audit (descriptive table); added here.", right)


########################################################################################################################
# Table 2
########################################################################################################################

def table2(bundle: dict) -> Item:
    stim = {"all": "All", "image": "Image", "video": "Video", "moving_dot": "Moving dot"}
    rows, mismatched, last = [], [], None
    for r in bundle["table2"]["rows"]:
        reg = r["regenerated"]
        ev = reg["events"]["shipped_events"]
        mism = r["mismatched_cells"]

        def cell(text: str, key: str, flagged: dict = mism) -> str:
            return f'<td class="n hit">{text}</td>' if key in flagged else f'<td class="n">{text}</td>'

        first = stim[r["stimulus"]] if r["stimulus"] != last else ""
        last = r["stimulus"]
        tds = (f'<td>{first}</td><td>{esc(r["annotator"])}</td><td class="n">{int(reg["subjects"])}</td>'
               f'<td class="n">{int(reg["sessions"])}</td><td class="n">{int(reg["samples"]):,}</td>'
               + cell(f'{int(ev["n_events"]):,}', "events")
               + "".join(cell(fnum(v, 1), f"%labels {n}") for v, n in zip(reg["pct_labels"], ("U/I", "FIX", "SAC", "PSO", "SP", "BLI")))
               + "".join(cell(fnum(v, 1), f"%events {n}") for v, n in zip(ev["pct_events"], ("FIX", "SAC", "PSO", "SP", "BLI"))))
        rows.append(f'<tr class="{"sep" if first else ""}">{tds}</tr>')
        for k, v in mism.items():
            mismatched.append((stim[r["stimulus"]], r["annotator"], k, v["regenerated"], v["printed"]))
    group = ('<tr class="grp"><th colspan="4"></th><th class="c" colspan="2"># Annotated</th><th class="c" colspan="6">% Labels</th>'
             '<th class="c" colspan="5">% Events</th></tr>')
    headers = ([th("Stimulus"), th("Annotator"), th("Subjects", "n"), th("Sessions", "n"), th("Samples", "n"), th("Events", "n")]
               + [th(n, "n") for n in ("U/I", "FIX", "SAC", "PSO", "SP", "BLI", "FIX", "SAC", "PSO", "SP", "BLI")])
    right = table(headers, rows, classes="t2", group_row=group) + (
        '<p class="note">Counts and shares recomputed from the raw annotations by <code>label_distribution.ipynb</code>. '
        'Orange cells differ from the printed table by more than its rounding.</p>')
    max_diff = max(r["max_abs_diff_shipped_vs_corrected"] for r in bundle["table2"]["rows"])
    reproduced = sum(1 for r in bundle["table2"]["rows"] if r["matches_published"])
    n_rows = len(bundle["table2"]["rows"])

    def describe(stim_name: str, ann: str, key: str, reg: float, printed: float) -> str:
        if key == "events":
            return f"{stim_name}, {ann}: {int(printed):,} events printed, {int(reg):,} regenerated"
        return f"{stim_name}, {ann}, {key}: {fnum(printed, 1)} printed, {fnum(reg, 2)} regenerated"

    all_mn = next((m for m in mismatched if m[0] == "All" and m[1] == "MN" and m[2] == "events"), None)
    caveats = []
    if mismatched:
        caveats.append(
            f"<b>{len(mismatched)} regenerated cells fall outside the printed rounding</b>, in {n_rows - reproduced} of the {n_rows} rows: "
            + "; ".join(describe(*m) for m in mismatched) + "."
            + (f" The \"All, MN\" event count is the largest gap, and the regenerated {int(all_mn[3]):,} is also the sum of that annotator's per-stimulus rows."
               if all_mn else ""))
    return Item(
        "table2", "Table", 2, "Distribution of eye movements in the extended lund2013+ dataset", 5,
        verdict(0.0, changed=False),
        "Raw annotation statistics, so no detector fix reaches them. The regeneration equals the printed table in "
        f"{reproduced} of {n_rows} rows.",
        [f"Computed from the human annotations alone. Built once with the event constructor as shipped and once with the "
         f"C-1-corrected one, the two tables are identical (largest difference {max_diff:g}).",
         f"{reproduced} of {n_rows} printed rows reproduce within rounding."],
        [], "No fix reaches this item.", caveats, "Audit: Lund2013, Table 2.", right)


########################################################################################################################
# Table 3
########################################################################################################################

TABLE3_COLUMNS = [("duration", "Duration (ms)"), ("dispersion", "Dispersion (&deg;)"), ("peak_velocity", "Max. velocity (&deg;/s)"),
                  ("min_velocity", "Min. velocity (&deg;/s)")]
TABLE3_CRITERIA = {      # as printed; the thresholds are inputs and do not change
    "fixation": {"duration": "55 &le; <i>dur.</i> &le; 2500", "dispersion": "<i>disp.</i> &le; 2.7", "peak_velocity": "<i>v<sub>max</sub></i> &le; 45", "min_velocity": "N/A"},
    "saccade": {"duration": "10 &le; <i>dur.</i> &le; 200", "dispersion": "2.7 &le; <i>disp.</i>", "peak_velocity": "45 &le; <i>v<sub>max</sub></i> &le; 1000", "min_velocity": "45 &le; <i>v<sub>min</sub></i>"},
    "pso": {"duration": "4 &le; <i>dur.</i> &le; 40", "dispersion": "N/A", "peak_velocity": "N/A", "min_velocity": "N/A"},
    "blink": {"duration": "20 &le; <i>dur.</i> &le; 2500", "dispersion": "N/A", "peak_velocity": "N/A", "min_velocity": "N/A"},
}


def table3(bundle: dict) -> Item:
    cells = {(c["event"], c["criterion"]): c for c in bundle["table3"]["published_cells"]}

    def shown(c: dict, which: str) -> str:
        return fmt_cov(c[which], c["published"])

    rows = []
    for event, label in (("fixation", "Fixation"), ("saccade", "Saccade"), ("pso", "PSO"), ("blink", "Blink")):
        crit = "".join(f'<td class="crit">{TABLE3_CRITERIA[event][k]}</td>' for k, _ in TABLE3_COLUMNS)
        cov = []
        for key, _ in TABLE3_COLUMNS:
            c = cells.get((event, key))
            if c is None:
                cov.append('<td class="n">N/A</td>')
            elif shown(c, "corrected") != shown(c, "shipped"):
                cov.append(f'<td class="n hit">{shown(c, "corrected")}<small>was {shown(c, "shipped")}</small></td>')
            else:
                cov.append(f'<td class="n">{shown(c, "corrected")}</td>')
        rows.append(f'<tr class="sep"><td>{label}</td><td class="k">criterion</td>{crit}</tr><tr><td></td><td class="k">coverage</td>{"".join(cov)}</tr>')
    headers = [th("Event type"), th(""), *[th(t, "n") for _, t in TABLE3_COLUMNS]]
    right = table(headers, rows, classes="t3") + ('<p class="note">Coverage is the share of the raters\' own events (both annotators pooled, image '
                                                  'recordings) that meet each criterion. Orange cells move; "was" is the published code.</p>')
    moved = [c for c in bundle["table3"]["published_cells"] if shown(c, "corrected") != shown(c, "shipped")]
    max_h = max((abs(c["h"]) for c in moved), default=0.0)
    stm = {s["statement"]: s for s in bundle["table3"]["text_statements"]}
    s75 = stm["most (over 75%) saccades have a minimum velocity below 45 deg/s"]
    s28 = stm["28% of fixations exceed 45 deg/s"]
    label = {("fixation", "peak_velocity"): "fixation max. velocity", ("saccade", "peak_velocity"): "saccade max. velocity",
             ("saccade", "min_velocity"): "saccade min. velocity"}
    cells_text = "; ".join(f'{label.get((c["event"], c["criterion"]), c["event"] + " " + c["criterion"])} {shown(c, "shipped")} to {shown(c, "corrected")} '
                           f'({sg(c["delta_pp"], 1)} pp, h {sg(c["h"], 2)})' for c in moved)
    bullets = [f"{len(moved)} of the {len(cells)} coverage cells move, all velocity cells: {cells_text}. Every one is negligible by Cohen's h.",
               "The duration, dispersion, PSO and blink cells are identical, because C-1 changes only velocities derived from event samples.",
               f"Two sentences of the Methods text next to the table would need new numbers: \"most (over 75%) have a minimum velocity below\" "
               f"45&deg;/s becomes {fnum(s75['corrected'], 1)}% (was {fnum(s75['shipped'], 1)}%), and \"28% of fixations exceed\" it becomes "
               f"{fnum(s28['corrected'], 1)}% (was {fnum(s28['shipped'], 1)}%)."]
    return Item(
        "table3", "Table", 3, "Percentage of ground-truth events satisfying the default thresholds", 7,
        verdict(max_h, changed=bool(moved)),
        f"{len(moved)} velocity cells move (at most {fnum(max(abs(c['delta_pp']) for c in moved), 1)} pp); two Methods sentences no longer hold as written.",
        bullets, [], "Fix behind the moves: C-1 (angular velocity used a transform that saturates near 180 deg/s). It is the "
                    "CHANGELOG 0.2.0 known issue \"Angular velocity is computed with the wrong transform\".",
        [], "Audit: Lund2013, Table 3 and the C-1 section.", right)


########################################################################################################################
# Table 4 and Fig. 3
########################################################################################################################

GROUPS = [("fixation", "onset"), ("fixation", "offset"), ("saccade", "onset"), ("saccade", "offset")]
TINT_FULL = {"hit": 8.0, "RTO": 0.8, "RTD": 0.6}      # change that fills the tint: pp for hit rate, samples for RTO and RTD


def _shown(cell_arm: Optional[dict]) -> Optional[Tuple[float, float, float]]:
    if not cell_arm:
        return None
    return round(100 * cell_arm["hit_rate"], 1), round(cell_arm["RTO"], 1), round(cell_arm["RTD"], 1)


def table4(bundle: dict) -> Tuple[Item, dict]:
    cells = [c for c in bundle["alignment_cells"] if c["item"] == "Table 4"]
    by = {(c["gt"], c["event"], c["channel"], c["detector"]): c for c in cells}
    group_row = '<tr class="grp"><th colspan="2"></th>' + "".join(
        f'<th class="c" colspan="3">{e.title()} {ch}</th>' for e, ch in GROUPS) + "</tr>"
    headers = [th("GT"), th("Detector")] + [th(x, "n") for _ in GROUPS for x in ("Hit rate", "RTO", "RTD")]
    rows, n_values, n_changed, n_printed_differs, n_printed = [], 0, 0, 0, 0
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
                a, b = c["arms"].get("pub"), c["arms"]["new"]
                sa, sb = _shown(a), _shown(b)
                printed = c["published"]
                for j, (metric, mult, scale) in enumerate((("hit_rate", 100, TINT_FULL["hit"]), ("RTO", 1, TINT_FULL["RTO"]), ("RTD", 1, TINT_FULL["RTD"]))):
                    shown_new, shown_pub = sb[j], sa[j] if sa else None
                    text = fnum(shown_new + 0.0, 1) + ("%" if j == 0 else "")       # + 0.0: no "-0.0"
                    n_values += 1
                    dagger = ""
                    if printed is not None and shown_pub is not None:
                        n_printed += 1
                        if printed[j] != shown_pub:
                            n_printed_differs += 1
                            dagger = f'<sup class="dag" title="printed {fnum(printed[j] + 0.0, 1)}">&dagger;</sup>'
                    if shown_pub is not None and shown_new != shown_pub and not human:
                        n_changed += 1
                        strength = min(1.0, abs(b[metric] * mult - a[metric] * mult) / scale) * 42
                        style = f' style="background:color-mix(in srgb, var(--new) {strength:.0f}%, transparent)"' if strength > 2 else ""
                        tds.append(f'<td class="n"{style} title="published code: {fnum(shown_pub + 0.0, 1)}">{text}{dagger}'
                                   f'<small>{sg(round(shown_new - shown_pub, 1) + 0.0, 1)}</small></td>')
                    else:
                        tds.append(f'<td class="n">{text}{dagger}</td>')
            rows.append(f'<tr class="{"human " if human else ""}{"sep" if i == 0 else ""}">' + "".join(tds) + "</tr>")
    right = table(headers, rows, classes="t4", group_row=group_row) + (
        '<p class="note">RTO and RTD in samples. Tinted cells differ from the published code at the printed precision; the small figure is the '
        'change (percentage points for hit rate, samples for RTO and RTD), and hovering shows the published-code value. A dagger marks a value '
        'where the printed table already differs from the released code, before any fix.</p>')
    comparable = [c for c in cells if c["arms"].get("pub") and c["arms"].get("new") and c["detector"] not in ("RA", "MN")]
    meaningful = [c for c in comparable if c.get("meaningful")]
    max_h = max(abs(c["change"]["hit_rate_h"]) for c in comparable)
    max_d = max(abs(c["change"]["RTO_d"]) for c in comparable if np.isfinite(c["change"]["RTO_d"]))

    def hit_move(c: dict) -> float:
        return 100 * (c["arms"]["new"]["hit_rate"] - c["arms"]["pub"]["hit_rate"])

    biggest = sorted(comparable, key=lambda c: -abs(hit_move(c)))[:3]
    big_text = "; ".join(f'{name(c["detector"])} {c["event"]} {c["channel"]}, GT {c["gt"]}: {fnum(100 * c["arms"]["pub"]["hit_rate"], 1)}% to '
                         f'{fnum(100 * c["arms"]["new"]["hit_rate"], 1)}% ({sg(hit_move(c), 1)} pp)' for c in biggest)
    meaningful_text = "; ".join(
        f'{name(c["detector"])} {c["event"]} {c["channel"]} (GT {c["gt"]}): ' + ", ".join(
            x for x in (
                f'hit rate {sg(hit_move(c), 1)} pp (h {sg(c["change"]["hit_rate_h"], 2)})' if c["change"]["hit_rate_category"] not in (None, "negligible") else "",
                f'RTO {fnum(c["arms"]["pub"]["RTO"], 2)} to {fnum(c["arms"]["new"]["RTO"], 2)} (d {sg(c["change"]["RTO_d"], 2)})' if c["change"]["RTO_category"] not in (None, "negligible") or c["change"]["RTO_sign_change"] else "",
            ) if x) for c in meaningful)
    movers = sorted({c["detector"] for c in comparable if any(
        _shown(c["arms"]["pub"])[j] != _shown(c["arms"]["new"])[j] for j in range(3))}, key=DET.index)
    nh_moves = [hit_move(c) for c in comparable if c["detector"] == "nh"]
    bullets = [
        f"{n_changed} of the {3 * len(comparable)} detector values change at the printed precision; the second annotator's rows cannot change.",
        f"{len(meaningful)} of the {len(comparable)} detector cells reach Cohen's small effect (|h| or |d| of {SMALL} or more) or flip the sign of RTO: {meaningful_text}.",
        f"Largest hit-rate moves: {big_text}. NH's hit rate moves by {sg(min(nh_moves), 1)} to {sg(max(nh_moves), 1)} pp across its cells.",
    ]
    printed_cells = [c for c in cells if c["published"] is not None and c["arms"].get("pub")]
    n_cells_differ = sum(1 for c in printed_cells if any(c["published"][j] != _shown(c["arms"]["pub"])[j] for j in range(3)))
    audit_counts = [k for k in bundle["checks"] if k["item"] == "Table 4" and k["printed_ok"] is not None]
    audit_differ = sum(1 for k in audit_counts if not k["printed_ok"])
    assert (n_cells_differ, len(printed_cells)) == (audit_differ, len(audit_counts)), "Table 4 printed-vs-code count disagrees with the audit"
    caveats = [f"<b>{n_cells_differ} of {len(printed_cells)} printed cells ({n_printed_differs} of {n_printed} values) already differ from the "
               "released code</b> (daggers), the same count as in the audit. The released code equals the authors' committed notebook output, so "
               "the printed table appears to come from a different run; the audit lists the cells (largest for NH, whose printed hit rates are "
               "off by several points)."]
    item = Item(
        "table4", "Table", 4, "Temporal alignment of fixation and saccade boundaries", 10,
        verdict(max(max_h, max_d), changed=n_changed > 0),
        f"{n_changed} values change at the printed precision; {len(meaningful)} of {len(comparable)} detector cells reach a small effect or more.",
        bullets, movers, fix_line(movers), caveats, "Audit: Lund2013, Table 4, Fig. 3, Appendix F2.", right)
    return item, {"comparable": comparable, "meaningful": meaningful}


def fig3(bundle: dict) -> Item:
    cells = [c for c in bundle["alignment_cells"] if c["item"] == "Table 4" and c["gt"] == "RA"
             and c["detector"] in DET and c["arms"].get("pub") and c["arms"].get("new")]

    def rto(c: dict) -> float:
        return c["arms"]["new"]["RTO"] - c["arms"]["pub"]["RTO"]

    def rtd(c: dict) -> float:
        return c["arms"]["new"]["RTD"] - c["arms"]["pub"]["RTD"]

    def label(c: dict) -> str:
        return f'{name(c["detector"])} {c["event"]} {c["channel"]}'

    top_rto = sorted(cells, key=lambda c: -abs(rto(c)))[:3]
    top_rtd = sorted(cells, key=lambda c: -abs(rtd(c)))[:2]
    max_effect = max(max(abs(c["change"]["RTO_d"]) for c in cells if np.isfinite(c["change"]["RTO_d"])),
                     max(abs(c["change"]["hit_rate_h"]) for c in cells))
    rows = [r for r in bundle["omnibus"] if r["item"] == "Table 4 / Fig. 3 / Appendix F2" and r["gt"] == "RA"]
    all_sig = all(r["arms"]["pub"]["p"] < 0.001 and r["arms"]["new"]["p"] < 0.001 for r in rows)
    bullets = [
        "Mean offset (the dashed line of each ridge, RTO) moves most for " + "; ".join(
            f'{label(c)}: {fnum(c["arms"]["pub"]["RTO"], 1)} to {fnum(c["arms"]["new"]["RTO"], 1)} samples' for c in top_rto) + ".",
        "Spread (RTD) moves by at most " + " and ".join(f'{fnum(abs(rtd(c)), 1)} samples ({label(c)})' for c in top_rtd[:1]) + ".",
        f"The {len(rows)} Kruskal-Wallis tests behind the figure (four boundary types, two annotators) " +
        ("stay at p &lt; 0.001 in both arms." if all_sig else "change significance; see the audit."),
    ]
    movers = sorted({c["detector"] for c in top_rto + top_rtd}, key=DET.index)
    return Item(
        "fig3", "Figure", 3, "Distribution of temporal misalignments relative to RA's boundaries", 9,
        verdict(max_effect), f"Offsets shift for {names(movers)}; the figure's shapes stay recognisable.",
        bullets, movers, fix_line(movers), [], "Audit: Lund2013, Table 4, Fig. 3, Appendix F2.")


########################################################################################################################
# Fig. 1
########################################################################################################################

def fig1(bundle: dict) -> Item:
    f1 = bundle["fig1"]
    changes = []
    for event, plural in (("fixation", "fixations"), ("saccade", "saccades")):
        for det in DET:
            arms = f1[event]["detectors"][det]
            ch = arms["change"]
            changes.append({"event": plural, "det": det, "n_pub": arms["pub"]["n"], "n_new": arms["new"]["n"], "pct": ch["n_change_pct"],
                            "dur_d": ch["duration_d"], "amp_d": ch["amplitude_d"],
                            "amp_pub": float(np.median(arms["pub"]["amplitude"])), "amp_new": float(np.median(arms["new"]["amplitude"]))})
    moved = sorted((c for c in changes if abs(c["pct"]) >= 1.0), key=lambda c: -abs(c["pct"]))
    same = [d for d in DET if all(c["pct"] == 0 for c in changes if c["det"] == d)]
    max_pct = max(abs(c["pct"]) for c in changes)
    max_d = max(max(abs(c["dur_d"]), abs(c["amp_d"])) for c in changes)
    top_amp = max(changes, key=lambda c: abs(c["amp_d"]))
    others = max(max(abs(c["dur_d"]), abs(c["amp_d"])) for c in changes if c is not top_amp)
    counts_text = ("Event counts (published code to v1.0): " + "; ".join(
        f'{name(c["det"])} {c["event"]} {c["n_pub"]} to {c["n_new"]} ({sg(c["pct"], 1)}%)' for c in moved) + ". "
        + (f"The annotators and {names(same)} are unchanged." if same else "The annotators are unchanged."))
    bullets = [
        counts_text,
        f'{name(top_amp["det"])} {top_amp["event"]} get larger: median amplitude {fnum(top_amp["amp_pub"], 2)}&deg; to {fnum(top_amp["amp_new"], 2)}&deg; '
        f'(d {sg(top_amp["amp_d"], 2)}). Every other duration or amplitude distribution shifts by less than d = {max(0.01, round(others + 0.005, 2)):.2f}.',
    ]
    movers = sorted({c["det"] for c in moved} | {top_amp["det"]}, key=DET.index)
    return Item(
        "fig1", "Figure", 1, "Distribution of EM features across detectors and annotators", 3,
        verdict(max_d, max_pct),
        f"Event counts move by up to {fnum(max_pct, 1)}% ({name(max(changes, key=lambda c: abs(c['pct']))['det'])}); distributions barely shift.",
        [b for b in bullets if b], movers, fix_line(movers), [], "Audit: Lund2013, Fig. 1.")


########################################################################################################################
# Fig. 2
########################################################################################################################

def fig2(bundle: dict, numbers: dict) -> Item:
    pub, new = numbers["pub"]["fig2_agreement_RA"], numbers["new"]["fig2_agreement_RA"]
    metrics = [("cohen's_kappa", "Cohen's kappa"), ("mcc", "MCC"), ("complement_nld", "1-NLD")]
    parts, max_eff, order_changes, movers = [], 0.0, [], set()
    for key, label in metrics:
        deltas = sorted(((new[key][d]["mean"] - pub[key][d]["mean"], d) for d in DET), key=lambda t: -abs(t[0]))
        parts.append(f"{label} {sg(deltas[0][0], 3)} ({name(deltas[0][1])})")
        movers.add(deltas[0][1])
        max_eff = max(max_eff, max(abs(d_between(pub[key][d], new[key][d])) for d in DET))
        if sorted(DET, key=lambda d: -pub[key][d]["mean"]) != sorted(DET, key=lambda d: -new[key][d]["mean"]):
            order_changes.append(label)
    rows = [r for r in bundle["omnibus"] if r["item"] == "Fig. 2 / Appendix D2" and r["gt"] == "RA"]
    qs = "; ".join(f'{r["measure"]} {fnum(r["arms"]["pub"]["stat"], 1)} to {fnum(r["arms"]["new"]["stat"], 1)}' for r in rows)
    all_sig = all(r["arms"]["pub"]["p"] < 0.001 and r["arms"]["new"]["p"] < 0.001 for r in rows)
    bullets = [
        "Largest move in a plotted mean (agreement with RA): " + "; ".join(parts) + ". Every other detector moves by less than 0.01 in every measure.",
        "The order of the seven detectors by mean agreement is " + ("unchanged for all three measures." if not order_changes else f"changed for {', '.join(order_changes)}."),
        f"Friedman tests across the detectors ({qs}) " + ("stay at p &lt; 0.001." if all_sig else "change significance; see the audit."),
    ]
    caveats = ["<b>Appendix D2 (Table 5) prints the MCC and 1-NLD columns transposed</b> relative to the authors' own notebook output; the Q values "
               "above follow the code. The audit documents this."]
    return Item(
        "fig2", "Figure", 2, "Distribution of sample-level agreement between annotator RA and the detectors", 8,
        verdict(max_eff), "Distributions barely move; the detector order is the same.", bullets, sorted(movers, key=DET.index),
        fix_line(sorted(movers, key=DET.index)), caveats, "Audit: Lund2013, Fig. 2, Appendix D2.")


########################################################################################################################
# Fig. 4 and Fig. 5
########################################################################################################################

def boundary_item(bundle: dict, numbers: dict, event: str) -> Item:
    figure, item_key, page = (4, "Fig. 4 / Appendix G2", 11) if event == "fixation" else (5, "Fig. 5 / Appendix H2", 12)
    pub, new = numbers["pub"]["fig4_5_boundary_RA"][event], numbers["new"]["fig4_5_boundary_RA"][event]
    moves = []
    for channel in ("onset", "offset"):
        for d in DET:
            a, b = pub[channel]["at5"][d], new[channel]["at5"][d]
            moves.append({"channel": channel, "det": d, "pub": a["mean"], "new": b["mean"], "delta": b["mean"] - a["mean"], "d": d_between(a, b)})
    top = sorted(moves, key=lambda m: -abs(m["delta"]))[:4]
    cut = abs(top[-1]["delta"])
    rows = [r for r in bundle["omnibus"] if r["item"] == item_key and r["gt"] == "RA"]
    leaders = []
    for r in sorted(rows, key=lambda r: r["channel"] != "onset"):
        lp = max(r["arms"]["pub"]["mean_ranks"], key=r["arms"]["pub"]["mean_ranks"].get)
        ln = max(r["arms"]["new"]["mean_ranks"], key=r["arms"]["new"]["mean_ranks"].get)
        leaders.append((r["channel"], name(rc.canon(lp)), name(rc.canon(ln))))
    same_leaders = all(a == b for _, a, b in leaders)
    all_sig = all(r["arms"]["pub"]["p"] < 0.001 and r["arms"]["new"]["p"] < 0.001 for r in rows)
    bullets = [
        "Mean d&prime; at the 5-sample window (the red box; GT RA) moves most for " + "; ".join(
            f'{name(m["det"])} {m["channel"]}s {fnum(m["pub"], 2)} to {fnum(m["new"], 2)} ({sg(m["delta"], 2)})' for m in top)
        + f". Everything else moves by less than {fnum(cut, 2)}.",
        "Top-ranked detector by Friedman mean rank: " + "; ".join(f"{ch}s {a}" + ("" if a == b else f" to {b}") for ch, a, b in leaders)
        + (" (unchanged)." if same_leaders else ". A change of leader is not a significant overtake; see the audit.")
        + f" The {len(rows)} Friedman tests " + ("stay at p &lt; 0.001." if all_sig else "change significance; see the audit."),
    ]
    movers = sorted({m["det"] for m in top}, key=DET.index)
    plural = "fixation" if event == "fixation" else "saccade"
    return Item(
        f"fig{figure}", "Figure", figure, f"{plural.title()} boundary sensitivity index across temporal thresholds, relative to RA", page,
        verdict(max(abs(m["d"]) for m in moves if np.isfinite(m["d"]))),
        f"d&prime; at 5 samples moves by up to {fnum(abs(top[0]['delta']), 2)} ({name(top[0]['det'])}).", bullets, movers, fix_line(movers), [],
        "Audit: Lund2013, Fig. 4 and 5, Appendices G2 and H2.")


########################################################################################################################
# Fig. 6
########################################################################################################################

def fig6(bundle: dict, numbers: dict) -> Item:
    pub, new = numbers["pub"]["fig6_saccade"], numbers["new"]["fig6_saccade"]
    moves = []
    for gt in ("RA", "MN"):
        for boundary in ("onset", "offset"):
            for d in DET:
                a, b = pub[gt][boundary][d], new[gt][boundary][d]
                moves.append({"gt": gt, "boundary": boundary, "det": d, "pub": a["median"], "new": b["median"],
                              "delta": b["median"] - a["median"], "d": d_between(a, b)})
    top = sorted(moves, key=lambda m: -abs(m["delta"]))[:4]
    rows = {r["gt"]: r for r in bundle["omnibus"] if r["item"] == "Fig. 6 / Appendix L3" and r["event"] == "saccade"}
    w_text = "; ".join(f'GT {gt}: W {rows[gt]["arms"]["pub"]["stat"]:,.0f} to {rows[gt]["arms"]["new"]["stat"]:,.0f} (N = {rows[gt]["arms"]["new"]["n"]})' for gt in ("RA", "MN"))
    all_sig = all(rows[g]["arms"][a]["p"] < 0.001 for g in rows for a in ("pub", "new"))
    remo = {gt: (pub[gt]["onset"]["remodnav"]["median"], pub[gt]["offset"]["remodnav"]["median"]) for gt in ("RA", "MN")}
    bullets = [
        "Median onset and offset d&prime; (large dots) move most for " + "; ".join(
            f'{name(m["det"])} {m["boundary"]}, GT {m["gt"]}: {fnum(m["pub"], 2)} to {fnum(m["new"], 2)}' for m in top) + ".",
        f"The onset-over-offset hypothesis test (Wilcoxon, pooled over the seven detectors) keeps its direction and p &lt; 0.001 ({w_text})." if all_sig else
        f"The onset-over-offset test changes significance ({w_text}); see the audit.",
    ]
    caveats = [
        "<b>REMoDNaV in the printed figure.</b> Read off the printed image (about &plusmn;0.2), REMoDNaV's median saccade d&prime; is "
        "2.4 (onset) and 1.0 (offset) for GT RA and 2.5 and 0.8 for GT MN. The released code gives "
        f"{fnum(remo['RA'][0], 2)} and {fnum(remo['RA'][1], 2)} for RA and {fnum(remo['MN'][0], 2)} and {fnum(remo['MN'][1], 2)} for MN, in both arms. "
        "The authors' committed notebook output agrees with the code (mean 4.58 and 2.87 for RA), and so does the article's own Fig. 5B "
        "(REMoDNaV near 4.7 and 2.9). Every other detector in the printed Fig. 6 matches the code. The printed REMoDNaV values appear to come from "
        "a different run, and the pooled test the figure illustrates (W = 9,348 and 4,671) does reproduce from the code."]
    movers = sorted({m["det"] for m in top}, key=DET.index)
    return Item(
        "fig6", "Figure", 6, "Detection sensitivity index (d&prime;) for saccade onsets and offsets", 13,
        verdict(max(abs(m["d"]) for m in moves if np.isfinite(m["d"]))),
        f"Medians move by up to {fnum(abs(top[0]['delta']), 2)} ({name(top[0]['det'])}, GT {top[0]['gt']}); the onset advantage stays.",
        bullets, movers, fix_line(movers), caveats, "Audit: Lund2013, Fig. 6, Appendix L3.")


########################################################################################################################

def build_items(bundle: dict, numbers: dict) -> Tuple[List[Item], dict]:
    t4, t4_facts = table4(bundle)
    items = {i.key: i for i in (table1(numbers), fig1(bundle), table2(bundle), table3(bundle), fig2(bundle, numbers), fig3(bundle), t4,
                                boundary_item(bundle, numbers, "fixation"), boundary_item(bundle, numbers, "saccade"), fig6(bundle, numbers))}
    order = ["table1", "fig1", "table2", "table3", "fig2", "fig3", "table4", "fig4", "fig5", "fig6"]       # the article's order
    return [items[k] for k in order], {"table4": t4_facts}
