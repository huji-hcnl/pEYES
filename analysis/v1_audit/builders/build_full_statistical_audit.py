"""
Builds the HTML report comparing every in-scope published result of Nir & Deouell (2026) before and after the
pEYES v1.0 fixes, from the two bundles lund2013_report_data.py / hfc_report_data.py wrote, plus the post-hoc
pairwise analysis report_posthoc.py computes from them. Two arms are compared throughout: the published code, re-run
("published"), and pEYES v1.0, the released package ("v1.0"). One self-contained page:
inline CSS, inline SVG charts, no scripts.

Run: python -m analysis.v1_audit.builders.build_full_statistical_audit [--diff-url <url>] [output.html]
(PYTHONPATH with active worktree first; defaults to analysis/v1_audit/data/ and the tracked, published docs/audit/full_statistical_audit.html.)
"""
import argparse
import datetime
import math
import os
import pickle
from collections import Counter, defaultdict
from typing import Dict, List, Optional

import numpy as np

from analysis.v1_audit.builders import comparison_items as ci
from analysis.v1_audit.builders import published_provenance as prov
from analysis.v1_audit.builders import report_common as rc
from analysis.v1_audit.builders import report_posthoc as rp
from analysis.v1_audit.builders.lund2013_helpers import PROCESSED_DATA_DIR
from analysis.v1_audit.builders.report_style import (
    ARM_LEGEND, AUDIT_CODE_URL, CSS, DATASET_LABEL, DETECTOR_NAMES, FONTS_LINK, arrow, chip, code_link, det_name, dumbbell, esc,
    fnum, fp, pair, table, th,
)

_AUDIT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
_REPORTS_DIR = os.path.abspath(os.path.join(_AUDIT_DIR, "..", "..", "docs", "audit"))  # docs/audit/: published on GitHub Pages

TITLE = "pEYES v1.0 vs. Article: Full Statistical Audit"
DIFF_URL = "./main_text_diff.html"
DIFF_TITLE = "pEYES v1.0 vs. Article: Main-Text Figures & Tables"
DESCRIPTION = ("Every in-scope result of Nir & Deouell (2026) recomputed with the published code and with "
               "pEYES v1.0: omnibus and pairwise significance shifts, effect-size changes, post-hoc tests of rank-1 "
               "detector changes, and discrepancies between the printed article and its released code.")
DETECTOR_ORDER = list(DETECTOR_NAMES)
EFFECT_LABEL = {"W": "Kendall's W", "eta2": "η² (H)", "r": "rank-biserial r"}
MARK_SPECS = [
    ("Unchanged", "ok", "no value differs (0%)."),
    ("Slight change", "info", f"change below {ci.SLIGHT_PCT:g}%."),
    ("Visible change", "warn", f"change from {ci.SLIGHT_PCT:g}% to {ci.LARGE_PCT:g}%."),
    ("Large change", "large", f"change above {ci.LARGE_PCT:g}% (headline conclusions still hold)."),
    ("Contradicting finding", "bad", "an omnibus test crosses p = 0.05, or an onset-offset effect changes sign."),
]
MARK_KIND = {label: kind for label, kind, _ in MARK_SPECS}


def mark_chip(label: str) -> str:
    return chip(label, MARK_KIND[label])


def load_bundles() -> Dict[str, dict]:
    bundles = {}
    for ds in ("lund2013", "hfc"):
        with open(os.path.join(PROCESSED_DATA_DIR, ds, "report_bundle.pkl"), "rb") as f:
            bundles[ds] = pickle.load(f)
    return bundles


########################################################################################################################
# small renderers
########################################################################################################################

def leader_of(res: Optional[dict]) -> Optional[str]:
    ranks = (res or {}).get("mean_ranks")
    return rc.canon(max(ranks, key=ranks.get)) if ranks else None


def leaders_of(res: Optional[dict]) -> List[str]:
    """ Every detector sharing the highest mean rank (a tie gives more than one). """
    ranks = (res or {}).get("mean_ranks")
    if not ranks:
        return []
    top = max(ranks.values())
    return [rc.canon(k) for k in ranks if round(ranks[k] - top, 9) == 0]


def leader_label(res: Optional[dict]) -> str:
    names = [det_name(d) for d in leaders_of(res)]
    return f"{'/'.join(names)} (tie)" if len(names) > 1 else (names[0] if names else "n/a")


def printed_precision(x: float) -> str:
    """ A printed Table 3 value at the precision the article gives it (at most two decimals, trailing zeros dropped). """
    text = fnum(x, 2)
    return text.rstrip("0").rstrip(".") if "." in text else text


def bottom_of(res: Optional[dict]) -> Optional[str]:
    ranks = (res or {}).get("mean_ranks")
    return rc.canon(min(ranks, key=ranks.get)) if ranks else None


def omnibus_change(row: dict) -> tuple:
    """ Returns ((mark_label, chip_kind), eff_pct) using the same 5-tier classification as main_text_diff.html. """
    arms = row["arms"]
    pub, new = arms.get("pub"), arms.get("new")
    if not (pub and new):
        return ("n/a", ""), 0.0
    eff_pct = abs(ci.rel_change(pub["effect"], new["effect"]))
    if not np.isfinite(eff_pct):
        eff_pct = 0.0
    changed = abs(new["effect"] - pub["effect"]) > 1e-12 or abs(new["stat"] - pub["stat"]) > 1e-12
    return ci.verdict(eff_pct, changed=changed, tests=[row]), eff_pct


def align_cell_pct(cell: dict) -> float:
    """ Largest change of one detector alignment cell on main_text_diff.html's scale (pp for hit rate, % of 20 samples for RTO/RTD). """
    a, b = cell["arms"].get("pub"), cell["arms"].get("new")
    if not (a and b):
        return 0.0
    return max(
        100 * abs(b["hit_rate"] - a["hit_rate"]),
        100 * abs(b["RTO"] - a["RTO"]) / ci.TIMING_WINDOW,
        100 * abs(b["RTD"] - a["RTD"]) / ci.TIMING_WINDOW,
    )


def omnibus_row_html(row: dict, with_item: bool = False, show_leader: bool = True) -> str:
    arms = row["arms"]
    pub, new = arms.get("pub"), arms.get("new")
    ref = pub
    digits = 1 if row["test"] == "Wilcoxon signed-rank" else 2
    sub = ""
    if row["test"] == "Friedman":
        sub = f"N={ref['n']} recordings, k={ref['k']}"
    elif row["test"] == "Kruskal-Wallis":
        n_text = f"{ref['n']}" if not new or new["n"] == ref["n"] else f"{ref['n']} {arrow()} {new['n']}"
        sub = f"n={n_text} matched events, k={ref['k']}"
    else:
        sub = (f"N={ref['n']} pairs; medians {fnum(ref['median_onset'], 2)}/{fnum(ref['median_offset'], 2)}"
               f" {arrow()} {fnum((new or ref)['median_onset'], 2)}/{fnum((new or ref)['median_offset'], 2)}")

    def stat_td(res, cls):
        if not res:
            return '<td class="n">n/a</td>'
        return f'<td class="n"><span class="{cls}">{fnum(res["stat"], digits)}</span><small>p {fp(res["p"])}</small></td>'

    printed = row["published"]
    swapped = row["item"].startswith("Fig. 2") and row["measure_key"] in ("mcc", "complement_nld")
    differs = (printed is not None and pub and row["test"] != "Friedman" and not swapped
               and abs(round(printed, 1) - round(pub["stat"], 1)) > 0.15)
    printed_note = ("<small>columns swapped in Table 5</small>" if swapped
                    else "<small>differs from the re-run, see the reproduction section</small>" if differs else "")
    printed_td = (f'<td class="n">{fnum(printed, 1)}{printed_note}</td>'
                  if printed is not None else '<td class="n">-</td>')
    delta = (new["stat"] - pub["stat"]) if (pub and new) else None
    effect_td = "<td class=\"n\">n/a</td>"
    if pub and new:
        kind = pub["effect_kind"]
        effect_td = (f'<td class="n">{pair(fnum(pub["effect"], 3), fnum(new["effect"], 3))}'
                     f'<small>{EFFECT_LABEL[kind]}, {fnum(new["effect"] - pub["effect"], 3, True)}</small></td>')
    leader_td = ""
    if show_leader:
        if row["test"] == "Friedman" and pub and new:
            lp, ln = leader_of(pub), leader_of(new)
            kind = "warn" if lp != ln else ""
            leader_td = (f'<td class="c leader-col"><div class="vpair">{chip(leader_label(pub), kind)}'
                         f'<span class="barrow">&darr;</span>{chip(leader_label(new), kind)}</div></td>')
        else:
            leader_td = '<td class="c leader-col">-</td>'
    item_td = ""
    if with_item:
        item_td = f'<td>{DATASET_LABEL[row["dataset"]]}<small>{esc(row["item"])}</small></td>'
    v_mark, eff_pct = omnibus_change(row)
    pct_sub = f"<small>{ci.pct_text(eff_pct)}</small>" if eff_pct > 0 else ""
    return (f'<tr>{item_td}<td>{esc(row["measure"])}<small>{sub}</small></td>'
            f'<td class="c"><span class="gt">{esc(row["gt"])}</span></td>{printed_td}'
            f'{stat_td(pub, "pub")}{stat_td(new, "new")}'
            f'<td class="n">{fnum(delta, digits, True)}</td>{effect_td}{leader_td}'
            f'<td class="c">{chip(*v_mark)}{pct_sub}</td></tr>')


def omnibus_table(rows: List[dict], with_item: bool = False, show_leader: bool = True) -> str:
    headers = ([th("Dataset / item")] if with_item else []) + [
        th("Measure"), th("GT", "c"), th("Printed", "n"), th("Published code", "n"), th("pEYES v1.0", "n"),
        th("Stat. diff", "n"), th("Effect size", "n"),
    ] + ([th("Top-ranked", "c leader-col")] if show_leader else []) + [th("Change", "c")]
    body = [omnibus_row_html(r, with_item, show_leader) for r in rows]
    return table(headers, body, classes="wrap")


def effect_chart(rows: List[dict], with_dataset: bool = False) -> str:
    """ Dumbbell of the effect sizes of one item's rows (all rows share one effect-size family). """
    kind = next((r["arms"]["pub"]["effect_kind"] for r in rows if r["arms"].get("pub")), None)
    if kind is None:
        return ""
    spec = {"W": (0.0, 1.0, [0, 0.25, 0.5, 0.75, 1.0]),
            "eta2": (0.0, 0.9, [0, 0.2, 0.4, 0.6, 0.8]),
            "r": (-1.0, 1.0, [-1, -0.5, 0, 0.5, 1])}[kind]
    data = []
    for r in rows:
        a = r["arms"]
        prefix = ("Lund " if r["dataset"] == "lund2013" else "HFC ") if with_dataset else ""
        data.append({"label": f'{prefix}{r["measure"]} ({r["gt"]})', "pub": a["pub"]["effect"] if a.get("pub") else None,
                     "new": a["new"]["effect"] if a.get("new") else None})
    return dumbbell(data, spec[0], spec[1], spec[2], label_w=290, row_h=20)


########################################################################################################################
# Table 2 / Table 3 / Fig. 1 (Lund2013 descriptive results)
########################################################################################################################

def section_table2(lund: dict) -> str:
    rows = []
    stim_names = {"all": "All", "image": "Image", "video": "Video", "moving_dot": "Moving dot"}
    for r in lund["table2"]["rows"]:
        reg = r["regenerated"]
        ev = reg["events"]["shipped_events"]
        mism = r["mismatched_cells"]

        def cell(text: str, key: str, mism: dict = mism) -> str:
            if key in mism:
                return '<td class="n"><span class="new"><b>' + text + '</b></span></td>'
            return '<td class="n">' + text + '</td>'

        notes = "; ".join(f'{k}: {fnum(v["regenerated"], 2)} vs printed {fnum(v["printed"], 2)}' for k, v in mism.items())
        note_html = ('<small style="white-space:normal">' + esc(notes) + '</small>') if notes else ""
        zero = r["max_abs_diff_shipped_vs_corrected"] == 0
        if r["matches_published"]:
            row_chip = chip("reproduced", "ok")
        elif "events" in mism and r["stimulus"] == "all":
            row_chip = chip("printed typo", "info")
        else:
            row_chip = chip("rounding diff", "info")
        cells = (
            f'<td>{stim_names[r["stimulus"]]}</td><td class="c"><span class="gt">{esc(r["annotator"])}</span></td>'
            f'<td class="n">{int(reg["samples"]):,}</td>' + cell(f'{int(ev["n_events"]):,}', "events")
            + "".join(cell(fnum(v, 1), f"%labels {n}") for v, n in zip(reg["pct_labels"], ("U/I", "FIX", "SAC", "PSO", "SP", "BLI")))
            + "".join(cell(fnum(v, 1), f"%events {n}") for v, n in zip(ev["pct_events"], ("FIX", "SAC", "PSO", "SP", "BLI")))
            + '<td class="c">' + (chip("0", "ok") if zero else chip(fnum(r["max_abs_diff_shipped_vs_corrected"], 3), "bad")) + '</td>'
            + '<td>' + row_chip + note_html + '</td>'
        )
        rows.append("<tr>" + cells + "</tr>")
    group = ('<tr class="grp"><th colspan="4"></th><th class="c" colspan="6">% of samples by label</th>'
             '<th class="c" colspan="5">% of events by label</th><th colspan="2"></th></tr>')
    headers = [th("Stimulus"), th("Ann.", "c"), th("Samples", "n"), th("Events", "n")] +         [th(n, "n") for n in ("U/I", "FIX", "SAC", "PSO", "SP", "BLI", "FIX", "SAC", "PSO", "SP", "BLI")] +         [th("Published code vs v1.0 events, max diff", "c"), th("Printed Table 2 row")]
    return (
        '<h3>Raw annotation statistics <span class="ref">Table 2</span></h3>'
        '<p class="note">Regenerated from the raw annotations by the same code as <code>label_distribution.ipynb</code>, once '
        'with the event constructor of the published code and once with the v1.0 constructor. No detector is involved, and the v1.0 '
        'angular-velocity fix only changes derived velocity values, so both arms agree identically (next to last column). Cells in bold orange '
        'differ from the printed table only because of one-decimal rounding (0.1 to 0.2 pp) or the All / MN event-count transcription typo '
        '(6,939 printed vs. 1,612 actual; see the reproduction section).</p>'
        + table(headers, rows, group_row=group)
    )


def section_table3(lund: dict) -> str:
    t3 = lund["table3"]
    rows = []
    names = {"duration": "Duration", "dispersion": "Dispersion", "peak_velocity": "Peak velocity",
             "min_velocity": "Minimum velocity"}
    for c in t3["published_cells"]:
        changed = abs(c["delta_pp"]) > 0.005
        v_mark = ci.verdict(abs(c["delta_pp"]), changed=changed)
        rows.append(
            f'<tr><td>{"PSO" if c["event"] == "pso" else esc(c["event"].title())}</td><td>{names[c["criterion"]]}</td>'
            f'<td class="n">{printed_precision(c["published"])}</td>'
            f'<td class="n"><span class="pub">{fnum(c["shipped"], 2)}</span>'
            f'<small>{chip("reproduced", "ok") if c["reproduces_printed"] else chip("differs", "warn")}</small></td>'
            f'<td class="n"><span class="new">{fnum(c["corrected"], 2)}</span></td>'
            f'<td class="n">{fnum(c["delta_pp"], 2, True) if changed else "0.00"}</td>'
            f'<td class="n">{fnum(c["h"], 3, True)}</td>'
            f'<td class="c">{chip(*v_mark)}</td></tr>'
        )
    stmts = []
    for s in t3["text_statements"]:
        moved = abs(s["corrected"] - s["shipped"]) > 0.005
        v_stmt = ci.verdict(abs(s["corrected"] - s["shipped"]), changed=moved)
        stmts.append(
            f'<tr><td>{esc(s["statement"])}</td><td class="n">{fnum(s["shipped"], 2)}%</td>'
            f'<td class="n">{fnum(s["corrected"], 2)}%</td>'
            f'<td class="c">{chip(*v_stmt)}</td></tr>'
        )
    return (
        '<h3>Threshold coverage <span class="ref">Table 3</span></h3>'
        '<p class="note">Share of the raters\' own events (RA and MN pooled, image trials) that satisfy each default '
        'threshold. Only the velocity cells depend on <code>Event.velocities()</code>, whose nonlinear angular-velocity '
        'transform was fixed in v1.0; every other cell is identical before and '
        'after. Percentage-point change, Cohen\'s h, and the unified change mark are shown.</p>'
        + table([th("Event"), th("Criterion"), th("Printed", "n"), th("Published code", "n"), th("pEYES v1.0", "n"),
                 th("Diff, pp", "n"), th("Cohen's h", "n"), th("Change", "c")], rows)
        + '<h4 class="sub">Percentages quoted in the Methods text next to Table 3</h4>'
        + table([th("Statement"), th("Published code", "n"), th("pEYES v1.0", "n"), th("Change", "c")], stmts)
    )


def section_fig1(lund: dict) -> str:
    out = ['<h3>Event feature distributions <span class="ref">Fig. 1</span></h3>',
           '<p class="note">Number of events, median duration and median amplitude per labeler, image trials, outlier events '
           'excluded exactly as the figure does. The figure has no numbers in the article, so this is the only view of it. '
           'The angular-velocity fix in <code>Event.velocities()</code> cannot change which events are plotted: '
           '<code>configure_article_outlier_bounds()</code> in <code>analysis/utils.py</code> disables the velocity and '
           'acceleration outlier bounds for the article\'s analysis scripts. Cohen\'s d compares the pooled event-level duration or '
           'amplitude distributions between the two arms.</p>']
    f1 = lund["fig1"]
    for event in ("fixation", "saccade"):
        block = f1[event]
        rows = []
        for h, v in block["humans"].items():
            rows.append(
                f'<tr class="human"><td>Annotator {esc(h)}</td><td class="n" colspan="2">{v["n"]}</td><td class="n">-</td>'
                f'<td class="n">{fnum(np.median(v["duration"]), 0)}</td><td class="n">{fnum(np.median(v["amplitude"]), 2)}</td>'
                '<td class="c">-</td></tr>')
        for det in DETECTOR_ORDER:
            arms = block["detectors"][det]
            pub, new, ch = arms.get("pub"), arms.get("new"), arms.get("change")
            if not (pub and new):
                continue
            dur_pub, dur_new = float(np.median(pub["duration"])), float(np.median(new["duration"]))
            amp_pub, amp_new = float(np.median(pub["amplitude"])), float(np.median(new["amplitude"]))
            row_pct = max(abs(ch["n_change_pct"]), abs(ci.rel_change(dur_pub, dur_new)), abs(ci.rel_change(amp_pub, amp_new)))
            v_mark = ci.verdict(row_pct, changed=row_pct > 1e-9)
            pct_sub = f"<small>{ci.pct_text(row_pct)}</small>" if row_pct > 1e-9 else ""
            rows.append(
                f'<tr class="sep"><td>{DETECTOR_NAMES[det]}</td>'
                f'<td class="n"><span class="pub">{pub["n"]}</span></td>'
                f'<td class="n"><span class="new">{new["n"]}</span></td><td class="n">{fnum(ch["n_change_pct"], 1, True)}%</td>'
                f'<td class="n">{pair(fnum(dur_pub, 0), fnum(dur_new, 0))}'
                f'<small>d {fnum(ch["duration_d"], 2, True)}</small></td>'
                f'<td class="n">{pair(fnum(amp_pub, 2), fnum(amp_new, 2))}'
                f'<small>d {fnum(ch["amplitude_d"], 2, True)}</small></td>'
                f'<td class="c">{chip(*v_mark)}{pct_sub}</td></tr>')
        headers = [th("Labeler"), th("Events, published", "n"), th("Events, v1.0", "n"),
                   th("Count diff", "n"), th("Median duration, ms", "n"), th("Median amplitude, deg", "n"), th("Change", "c")]
        out.append(f'<h4 class="sub">{event.title()}s</h4>' + table(headers, rows))
    return "".join(out)


########################################################################################################################
# omnibus sections
########################################################################################################################

def rows_of(bundle: dict, item: str) -> List[dict]:
    return [r for r in bundle["omnibus"] if r["item"] == item]


def item_block(title: str, ref: str, note: str, rows: List[dict], show_leader: bool = True) -> str:
    return (f'<h3>{title} <span class="ref">{ref}</span></h3><p class="note">{note}</p>'
            + omnibus_table(rows, show_leader=show_leader) + effect_chart(rows))


def _align_rank_key(metric: str, val: float) -> float:
    if metric == "hit_rate":
        return -val
    if metric == "RTO":
        return abs(val)
    return val


def alignment_tables(bundle: dict, item: str, events: List[str], dataset_note: str) -> str:
    cells = [c for c in bundle["alignment_cells"] if c["item"] == item]
    gts = sorted({c["gt"] for c in cells}, key=["RA", "MN"].index)
    scale = {"hit": 8.0, "RTO": 0.8, "RTD": 0.6}
    metric_specs = (("hit_rate", 1, scale["hit"], 100), ("RTO", 2, scale["RTO"], 1), ("RTD", 2, scale["RTD"], 1))
    out = [ARM_LEGEND]
    for gt in gts:
        by = {(c["event"], c["channel"], c["detector"]): c for c in cells if c["gt"] == gt}
        other = "MN" if gt == "RA" else "RA"
        groups = [(e, ch) for e in events for ch in ("onset", "offset")]
        top2_cutoffs: Dict[tuple, float] = {}
        for arm_key in ("pub", "new"):
            for e, ch in groups:
                for metric, digits, _sc, mult in metric_specs:
                    scores = [
                        _align_rank_key(metric, round(by[(e, ch, d)]["arms"][arm_key][metric] * mult, digits))
                        for d in DETECTOR_ORDER
                        if by.get((e, ch, d)) and by[(e, ch, d)]["arms"].get(arm_key)
                    ]
                    if len(scores) >= 2:
                        top2_cutoffs[(arm_key, e, ch, metric)] = sorted(scores)[1]
        group_row = '<tr class="grp"><th></th>' + "".join(
            f'<th class="c" colspan="3">{e.title()} {ch}</th>' for e, ch in groups) + "</tr>"
        headers = [th(f"GT {gt}: detector")] + [th(x, "n") for _ in groups for x in ("Hit rate %", "RTO", "RTD")]
        rows = []
        for det in DETECTOR_ORDER + [other]:
            is_human = det == other
            tds = [f'<td>{esc(det if is_human else DETECTOR_NAMES[det])}{" (2nd annotator)" if is_human else ""}</td>']
            for e, ch in groups:
                c = by.get((e, ch, det))
                if not c:
                    tds += ['<td class="n">n/a</td>'] * 3
                    continue
                a, n = c["arms"].get("pub"), c["arms"].get("new")
                for metric, digits, sc, mult in metric_specs:
                    if not a:
                        tds.append('<td class="n">n/a</td>')
                    elif is_human or not n:
                        tds.append(f'<td class="n"><span class="pub">{fnum(a[metric] * mult, digits)}</span></td>')
                    else:
                        va, vn = a[metric] * mult, n[metric] * mult
                        ra_rnd, rn_rnd = round(va, digits), round(vn, digits)
                        cut_pub = top2_cutoffs.get(("pub", e, ch, metric))
                        cut_new = top2_cutoffs.get(("new", e, ch, metric))
                        sa = f"<b>{fnum(va, digits)}</b>" if cut_pub is not None and _align_rank_key(metric, ra_rnd) <= cut_pub + 1e-9 else fnum(va, digits)
                        sn = f"<b>{fnum(vn, digits)}</b>" if cut_new is not None and _align_rank_key(metric, rn_rnd) <= cut_new + 1e-9 else fnum(vn, digits)
                        strength = min(1.0, abs(vn - va) / sc) * 42
                        style = f' style="background:color-mix(in srgb, var(--new) {strength:.0f}%, transparent)"' if strength > 2 else ""
                        tds.append(f'<td class="n"{style}>{pair(sa, sn)}</td>')
            rows.append(f'<tr class="{"human sep" if is_human else ""}">' + "".join(tds) + "</tr>")
        out.append(table(headers, rows, group_row=group_row))
    out.append(f'<p class="note">{dataset_note} Within each column and arm, the two best-performing detectors are shown in bold. '
               'Cell shading scales with the size of the change (full tint at 8 pp for hit rate, 0.8 samples for RTO, 0.6 samples for RTD). '
               'RTO and RTD are in samples.</p>')
    det_cells = [c for c in cells if c["arms"].get("pub") and c["arms"].get("new") and c["detector"] not in ("RA", "MN")]
    biggest = sorted(det_cells, key=lambda c: -abs(c["arms"]["new"]["hit_rate"] - c["arms"]["pub"]["hit_rate"]))[:5]
    top_rto_cells = sorted(det_cells, key=lambda c: -abs(c["arms"]["new"]["RTO"] - c["arms"]["pub"]["RTO"]))[:5]
    lines = "".join(
        f'<li>{DETECTOR_NAMES[c["detector"]]}, {c["event"]} {c["channel"]}, GT {c["gt"]}: hit rate '
        f'{fnum(100 * c["arms"]["pub"]["hit_rate"], 1)}% {arrow()} {fnum(100 * c["arms"]["new"]["hit_rate"], 1)}% '
        f'({fnum(100 * (c["arms"]["new"]["hit_rate"] - c["arms"]["pub"]["hit_rate"]), 1, True)} pp; Cohen\'s h '
        f'{fnum(c["change"]["hit_rate_h"], 2, True)}) '
        f'{chip(*ci.verdict(100 * abs(c["arms"]["new"]["hit_rate"] - c["arms"]["pub"]["hit_rate"]), changed=abs(c["arms"]["new"]["hit_rate"] - c["arms"]["pub"]["hit_rate"]) > 1e-9))}</li>'
        for c in biggest)
    mlines = "".join(
        f'<li>{DETECTOR_NAMES[c["detector"]]}, {c["event"]} {c["channel"]}, GT {c["gt"]}: RTO '
        f'{fnum(c["arms"]["pub"]["RTO"], 2)} {arrow()} {fnum(c["arms"]["new"]["RTO"], 2)} samples '
        f'({100 * abs(c["arms"]["new"]["RTO"] - c["arms"]["pub"]["RTO"]) / ci.TIMING_WINDOW:.1f}% of {ci.TIMING_WINDOW}-sample window; '
        f'Cohen\'s d {fnum(c["change"]["RTO_d"], 2, True)}) '
        f'{chip(*ci.verdict(100 * abs(c["arms"]["new"]["RTO"] - c["arms"]["pub"]["RTO"]) / ci.TIMING_WINDOW, changed=abs(c["arms"]["new"]["RTO"] - c["arms"]["pub"]["RTO"]) > 1e-9))}</li>'
        for c in top_rto_cells)
    out.append('<h4 class="sub">Largest raw hit-rate changes</h4><ul class="findings">' + lines + '</ul>')
    out.append(f'<h4 class="sub">Largest timing-offset (RTO) shifts (all {mark_chip("Slight change")}, below {ci.SLIGHT_PCT:g}% of the {ci.TIMING_WINDOW}-sample matching window)</h4>'
               + (f'<ul class="findings">{mlines}</ul>' if mlines else '<p class="note">None.</p>'))
    return "".join(out)


########################################################################################################################
# reproduction section
########################################################################################################################

def check_counts(checks: List[dict]) -> List[dict]:
    groups = defaultdict(lambda: Counter())
    for c in checks:
        key = (c["dataset"], c["item"])
        if c["printed_ok"] is not None:
            groups[key]["printed_n"] += 1
            groups[key]["printed_ok"] += int(c["printed_ok"])
        if c["exact_ok"] is not None:
            groups[key]["exact_n"] += 1
            groups[key]["exact_ok"] += int(c["exact_ok"])
    return [{"dataset": k[0], "item": k[1], **v} for k, v in groups.items()]


def chip_ratio(ok: int, n: int) -> str:
    return chip(f"{ok}/{n}", "ok" if ok == n else "warn")


def cells_table(cells: List[dict]) -> str:
    if not cells:
        return ""
    rows = []
    for c in cells:
        if c["exact_ok"]:
            status = chip("matches committed", "ok")
        elif c["exact_ok"] is False:
            status = chip("differs from committed", "warn")
        else:
            status = "-"
        rows.append(
            f'<tr><td>{esc(c["measure"])}</td><td class="c"><span class="gt">{esc(c["gt"])}</span></td>'
            f'<td class="n">{" / ".join(fnum(v, 1) for v in c["printed"])}</td>'
            f'<td class="n">{" / ".join(fnum(v, 1) for v in c["computed"])}</td><td class="c">{status}</td></tr>')
    return table([th("Cell"), th("GT", "c"), th("Printed hit % / RTO / RTD", "n"), th("Re-run hit % / RTO / RTD", "n"),
                  th("Authors' committed output", "c")], rows)


def _runs_text(counter: Counter) -> str:
    return ", ".join(DETECTOR_NAMES[d] for d in DETECTOR_ORDER if counter.get(d))


def provenance_texts(printed_all_mn_events: Optional[float], fig6_dots: Optional[dict] = None) -> Dict[str, str]:
    """ HTML for the "Printed article versus released code" items whose cause the repository's history shows: Table 1's I-DT blink mark, the
    Table 2 "All / MN" count, Table 4 and Fig. 6. Read at build time from the authors' committed notebook runs (published_provenance, git history)
    and from the frozen re-runs of those two code states (provenance_results.json); an item whose source is missing is left without a cause. """
    out = {"table1_li": "", "table2_cause": "", "table4_cause": "", "fig6_li": ""}
    results = prov.rerun_results()
    commits = ("<code>8ac46d5</code> (2025-05-13) changed the sampling-rate estimate, so that the 500 Hz image recordings read 499.9 Hz instead of 500.0 Hz; "
               "<code>7836b89</code> (2025-06-18) fixed REMoDNaV's minimum saccade duration, which had been set to the fixation minimum (55 ms instead of 10 ms)")
    combined = prov.table2_combined_events()
    if combined is not None and printed_all_mn_events is not None and combined == printed_all_mn_events:
        out["table2_cause"] = (f" The printed {combined:,} is the combined RA and MN total, the BOTH row of the authors' own label-distribution "
                               "output, not MN's own count.")
    if results is not None and "blinks" in results:
        b = results["blinks"]
        idt = b["idt_published"]
        v1_blinks = None
        numbers_path = os.path.join(_AUDIT_DIR, "v1_figures", "numbers.json")
        if os.path.exists(numbers_path):
            import json as _json
            with open(numbers_path, encoding="utf-8") as nf:
                v1_blinks = _json.load(nf).get("new", {}).get("table1", {}).get("event_counts", {}).get("idt", {}).get("BLINK")
        v1_tail = (
            f"v1.0 preserves blink labels and resets short chunks before merging gaps, so the mark is now backed by {v1_blinks} events."
            if v1_blinks is not None and v1_blinks != b["blink_events"]
            else f"v1.0 preserves blink labels, so the same mark is now backed by {b['blink_events']} events."
        )
        out["table1_li"] = (
            f'<li><b>Table 1: the blink mark of I-DT.</b> In the article\'s code I-DT relabeled blink samples: of the {b["blink_samples"]:,} blink samples '
            f'({b["blink_events"]} events in the published arm) on the 20 image recordings, {idt["still_blink"]} stayed blinks (one event, at the end of a trial), '
            f'{idt["fixation"]:,} became fixation and {idt["saccade"]} saccade, so the mark was true but rested on one event. {v1_tail}</li>')
    origin = prov.table4_origin()
    if origin:
        early, late = origin["early only"], origin["late only"]
        neither = "; ".join(
            f'GT {gt}, {DETECTOR_NAMES.get(det, "the second annotator")} {event} {channel} {metric}: printed {p:.1f}, both runs {l:.1f}'
            for gt, det, event, channel, metric, p, e, l in origin["neither"])
        reruns = ""
        if results is not None:
            e24, l24 = results["early"]["table4_reproduced_of_24"], results["late"]["table4_reproduced_of_24"]
            reruns = (" Re-running the two code states reproduces the printed values (of 24 per detector, early run / later run): "
                      + ", ".join(f"{DETECTOR_NAMES[d]} {e24[d]} / {l24[d]}" for d in DETECTOR_ORDER) + ".")
        out["table4_cause"] = (
            f"<b>Traced cause:</b> the printed table mixes two runs of the authors' code, both in their notebook's git history. {sum(early.values())} printed values "
            f"({_runs_text(early)}) match only the run of 2025-04-29, made before the sampling-rate change; {sum(late.values())} ({_runs_text(late)}) match only the run of "
            f"2025-06-19, after it and after the REMoDNaV fix; {origin['both']} values are the same in both. {len(origin['neither'])} values match neither run, "
            f"and are typos: {neither}. {commits}.{reruns}")
    then, now = prov.fig6_pooled_medians(prov.EARLY), prov.fig6_pooled_medians(prov.LATE)
    if then and now and results is not None:
        rerun = results["early"]["pooled_saccade_dprime_median_onset_offset"]
        gap = prov.rerun_fig6_gap()

        def pair_text(v: tuple) -> str:
            return f"{v[0]:.3f} / {v[1]:.3f}"

        out["fig6_li"] = (
            "<li><b>Fig. 6 (and Appendix L3).</b> The published REMoDNaV panel and its pooled \"All Detectors\" dots come from an earlier code state than the "
            f"rest of the article. The figure's notebook output as committed before the final re-run (<code>15a4c9c</code>, 2025-06-17) has pooled saccade d' medians (onset / offset) of RA {pair_text(then['RA'])} and MN {pair_text(then['MN'])}; "
            f"the output of the final code is RA {pair_text(now['RA'])} and MN {pair_text(now['MN'])}, which is what the article's own Fig. 5 and Appendix L3 show. "
            f"Re-running the earlier state (REMoDNaV's minimum saccade duration unfixed, the 500 Hz image recordings read as 500.0 Hz) gives RA {pair_text(rerun['RA'])} and "
            f"MN {pair_text(rerun['MN'])}, within {math.ceil(gap * 100) / 100:.2f} of the notebook output.{prov.fig6_nh_dots_text(fig6_dots) if fig6_dots else ''} {commits}.</li>")
    return out



def published_fig6_dots() -> Optional[dict]:
    """ The median dots of the published Fig. 6 (read off the figure's crop, comparison_published_crops); None if the crop is not there. """
    from analysis.v1_audit.builders import comparison_published_crops as crops
    default_crops = os.path.join(_AUDIT_DIR, "published_crops")
    path = os.path.join(os.environ.get("PEYES_PUBLISHED_CROPS") or default_crops, "fig6.png")
    return crops.read_fig6_medians(path) if os.path.exists(path) else None


def section_reproduction(bundles: Dict[str, dict]) -> str:
    lund, hfc = bundles["lund2013"], bundles["hfc"]
    checks = lund["checks"] + hfc["checks"]
    printed = [c for c in checks if c["printed_ok"] is not None]
    exact = [c for c in checks if c["exact_ok"] is not None]
    p_ok, e_ok = sum(c["printed_ok"] for c in printed), sum(c["exact_ok"] for c in exact)

    count_rows = []
    for c in check_counts(checks):
        exact_cell = chip_ratio(c.get("exact_ok", 0), c["exact_n"]) if c.get("exact_n") else "-"
        printed_cell = chip_ratio(c.get("printed_ok", 0), c["printed_n"]) if c.get("printed_n") else "-"
        count_rows.append(f'<tr><td>{DATASET_LABEL[c["dataset"]]}</td><td>{esc(c["item"])}</td><td class="c">{exact_cell}</td>'
                          f'<td class="c">{printed_cell}</td></tr>')

    # deterministic detectors: every alignment cell equals the committed output
    det_status = {}
    for c in checks:
        if c["kind"] == "alignment" and c["exact_ok"] is not None:
            det_status.setdefault(c["measure"].split()[0], []).append(c["exact_ok"])
    deterministic = ["ivt", "ivvt", "idt", "idvt", "engbert"]
    det_ok = sum(sum(det_status.get(d, [])) for d in deterministic)
    det_n = sum(len(det_status.get(d, [])) for d in deterministic)
    adaptive_bad = sum(1 for d in ("nh", "remodnav") for ok in det_status.get(d, []) if not ok)

    # Table 5
    d2 = {(r["measure_key"], r["gt"]): r for r in rows_of(lund, "Fig. 2 / Appendix D2")}
    t5_rows = []
    for gt in ("RA", "MN"):
        mcc, nld = d2[("mcc", gt)], d2[("complement_nld", gt)]
        t5_rows.append(
            f'<tr><td class="c"><span class="gt">{gt}</span></td><td class="n">{fnum(mcc["published"], 1)}</td>'
            f'<td class="n">{fnum(nld["published"], 1)}</td><td class="n">{fnum(mcc["arms"]["pub"]["stat"], 2)}</td>'
            f'<td class="n">{fnum(nld["arms"]["pub"]["stat"], 2)}</td></tr>')
    # Table 32 (Lund fixation medians)
    l3 = {(r["event"], r["gt"]): r for r in rows_of(lund, "Fig. 6 / Appendix L3")}
    t32_rows = []
    for gt in ("RA", "MN"):
        r = l3[("fixation", gt)]
        full, pubres = r["published_full"], r["arms"]["pub"]
        t32_rows.append(
            f'<tr><td class="c"><span class="gt">{gt}</span></td><td class="n">{fnum(full[1], 1)} / {fnum(full[2], 1)}</td>'
            f'<td class="n">{fnum(pubres["median_onset"], 3)} / {fnum(pubres["median_offset"], 3)}</td></tr>')
    # Table 2
    t2_items, t2_other = [], []
    for r in lund["table2"]["rows"]:
        for k, v in r["mismatched_cells"].items():
            t2_items.append(f'<li>{esc(r["stimulus"])}, {esc(r["annotator"])}, {esc(k)}: printed {fnum(v["printed"], 2)}, '
                            f'regenerated {fnum(v["regenerated"], 2)}</li>')
            if k != "events":
                t2_other.append(f'{esc(r["stimulus"])}/{esc(r["annotator"])} {esc(k)}')
    all_mn = next(r for r in lund["table2"]["rows"] if r["stimulus"] == "all" and r["annotator"] == "MN")
    all_mn_events = int(all_mn["regenerated"]["events"]["shipped_events"]["n_events"])
    all_mn_parts = [int(r["regenerated"]["events"]["shipped_events"]["n_events"]) for r in lund["table2"]["rows"]
                    if r["annotator"] == "MN" and r["stimulus"] != "all"]

    # Table 4 / Table 28
    def unreproduced(bundle: dict, item: str) -> List[dict]:
        return [c for c in bundle["checks"] if c["item"] == item and c["printed_ok"] is False]

    t4_bad, t28_bad = unreproduced(lund, "Table 4"), unreproduced(hfc, "Appendix J1 (Table 28)")
    t4_all = [c for c in lund["checks"] if c["item"] == "Table 4" and c["printed_ok"] is not None]
    t28_all = [c for c in hfc["checks"] if c["item"] == "Appendix J1 (Table 28)" and c["printed_ok"] is not None]
    t4_exact = [c for c in lund["checks"] if c["item"] == "Table 4" and c["exact_ok"] is not None]
    t4_exact_ok = sum(c["exact_ok"] for c in t4_exact)
    by_det = Counter(c["measure"].split()[0] for c in t4_bad)
    nh_gaps = [abs(c["printed"][0] - c["computed"][0]) for c in t4_bad if c["measure"].startswith("nh ")]
    nh_text = (f"every NH cell is off by {min(nh_gaps):.1f} to {max(nh_gaps):.1f} hit-rate points" if nh_gaps else "")
    ann_rows = []
    for gt in ("RA", "MN"):
        a = hfc["annotations"][gt]
        fv, al = a["scopes"]["free_viewing"], a["scopes"]["all_trials"]
        ann_rows.append(
            f'<tr><td class="c"><span class="gt">{gt}</span></td><td class="n">{fnum(a["printed_pct"], 0)}% / {a["printed_events"]}</td>'
            f'<td class="n">{fnum(fv["pct_fixation"], 2)}% / {fv["fixation_events"]}<small>{fv["trials"]} recordings, {fv["samples"]:,} samples</small></td>'
            f'<td class="n">{fnum(al["pct_fixation"], 2)}% / {al["fixation_events"]}<small>{al["trials"]} recordings, {al["samples"]:,} samples</small></td></tr>')
    residual = [c for c in checks if c["exact_ok"] is False]
    res_items = "".join(f'<li>{DATASET_LABEL[c["dataset"]]}, {esc(c["item"])}: {esc(c["measure"])}, GT {esc(c["gt"])}. {esc(c["note"])}</li>'
                        for c in residual)
    kw_gaps = [abs(c["computed"] - c["exact"]) for c in residual if c["kind"] == "omnibus" and isinstance(c["exact"], float)]
    kw_text = f"largest omnibus statistic difference {max(kw_gaps):.2f}" if kw_gaps else ""

    t5_table = table([th("GT", "c"), th("Printed MCC", "n"), th("Printed 1-NLD", "n"), th("Re-run MCC", "n"),
                      th("Re-run 1-NLD", "n")], t5_rows)
    t32_table = table([th("GT", "c"), th("Printed onset / offset median d'", "n"), th("Re-run onset / offset median d'", "n")],
                      t32_rows)
    ann_table = table([th("GT", "c"), th("Printed: % fixation / events", "n"), th("Free-viewing subset (HFC-image)", "n"),
                       th("All HFC recordings", "n")], ann_rows)
    count_table = ('<div class="tablewrap"><table><thead><tr>' + th("Dataset") + th("Item") + th("Exact vs committed output", "c")
                   + th("Match vs printed", "c") + '</tr></thead><tbody>' + "".join(count_rows) + '</tbody></table></div>')
    by_det_text = ", ".join(f"{DETECTOR_NAMES.get(d, d)} {n}" for d, n in by_det.most_common())
    by_det28 = Counter(c["measure"].split()[0] for c in t28_bad)
    by_det28_text = ", ".join(f"{DETECTOR_NAMES.get(d, d)} {n}" for d, n in by_det28.most_common())
    cause = provenance_texts(all_mn["mismatched_cells"]["events"]["printed"] if "events" in all_mn["mismatched_cells"] else None, published_fig6_dots())
    table1_li, table2_cause, table4_cause, fig6_li = (cause[k] for k in ("table1_li", "table2_cause", "table4_cause", "fig6_li"))

    return f"""
<section id="repro"><h2>Does the published arm reproduce the article?</h2>
<p class="lede">A before/after comparison is only as good as its baseline. The published arm is the article's code (tag <code>v0.2.2</code>, prior to the post-tag fix for unlabeled trailing samples in I-DT and I-DVT), run once under the floor-pinned dependency set, stored, and verified against a fresh re-run. It is checked against two references:
the value printed in the article (to its printed precision) and the exact output the authors committed in their own notebooks.</p>
<dl class="facts">
  <div><dt>Against the authors' committed output</dt><dd>{e_ok}/{len(exact)}<small>exact to the recorded precision</small></dd></div>
  <div><dt>Against the printed article</dt><dd>{p_ok}/{len(printed)}<small>to the printed precision</small></dd></div>
  <div><dt>Deterministic detectors</dt><dd>{det_ok}/{det_n}<small>I-VT, I-VVT, I-DT, I-DVT, Engbert alignment cells exact</small></dd></div>
</dl>
<div class="callout"><p><b>Where the released code and the printed article part ways, the released code is the reference.</b>
The published arm equals the authors' committed notebook output except for {adaptive_bad} NH and REMoDNaV saccade-boundary cells and
a few Kruskal-Wallis values (below), while the printed article differs from that same committed output in the places listed under
"Printed article versus released code". None of those differences involve the fixes, so they are reported, not fixed.</p></div>
{count_table}

<h3>Residual differences from the committed output</h3>
<p class="note">The only entries where the published arm is not identical to the authors' committed output. All involve the two
adaptive-threshold detectors on saccade boundaries, consistent with a few boundary samples moving under a different numerical library
stack; they are tiny ({kw_text}).</p>
<ul class="findings">{res_items}</ul>

<h3>Printed article versus released code</h3>
<p class="note">Each item was found by regenerating the number rather than reading it, and is independent of the v1.0 fixes. Where the repository's history
shows where a printed value comes from, the cause is given.</p>
<ul class="findings">
<li><b>Appendix D2, Table 5: the MCC and 1-NLD columns are transposed.</b> The printed "MCC" values equal the authors' own notebook
output for 1-NLD, and the printed "1-NLD" values equal its MCC output.</li></ul>
{t5_table}
<ul class="findings">
<li><b>Appendix L3, Table 32: the Lund2013 fixation medians look transposed.</b> The printed rows show equal onset and offset medians
(RA 2.0 / 2.0, MN 2.8 / 2.8); the re-run and the notebook give onset medians near 2.0 and offset medians near 2.8 for both annotators,
which is also what the article's text claims (fixation offsets are easier to detect). W and N reproduce exactly.</li></ul>
{t32_table}
<ul class="findings">
{table1_li}
<li><b>Table 2.</b> The "All / MN" event count is printed as 6,939; the regenerated total is {all_mn_events:,}, which is also the sum of that
annotator's per-stimulus rows ({" + ".join(f"{n:,}" for n in all_mn_parts)}).{table2_cause} Other cells outside printed rounding: {"; ".join(t2_other) or "none"}.
<details><summary>All regenerated cells outside printed rounding</summary><div class="inner"><ul class="findings">{"".join(t2_items)}</ul></div></details></li>
<li><b>Table 4.</b> {len(t4_bad)} of {len(t4_all)} printed cells differ from the re-run ({by_det_text}). The re-run equals the authors' committed
notebook output in {t4_exact_ok} of {len(t4_exact)} cells. The differences: {nh_text} (for example NH
fixation onset, GT RA: printed 75.0%, committed and re-run 69.8%), I-DT and I-DVT differ by a few tenths, Engbert in two cells by a tenth of a hit-rate point, one I-VT RTO is printed with the
opposite sign, and the second annotator's fixation-offset hit rate for GT RA is printed as 95.2% where the output says 98.2%. {table4_cause}
<details><summary>All {len(t4_bad)} cells</summary><div class="inner">{cells_table(t4_bad)}</div></details></li>
<li><b>Appendix J1, Table 28.</b> RTO is listed without sign (absolute values), unlike Table 4. Comparing absolute values,
{len(t28_bad)} of {len(t28_all)} cells still differ from the re-run ({by_det28_text}), again equal to the committed output: I-DT and I-DVT by a few tenths, NH for GT MN by 0.1 in RTO, and
REMoDNaV for GT MN (printed hit rates 81.1% and 71.5%; output 82.5% and 74.0%).
<details><summary>All {len(t28_bad)} cells</summary><div class="inner">{cells_table(t28_bad)}</div></details></li>
{fig6_li}
<li><b>HFC results text.</b> "82% and 84% of samples ... 753 and 750 distinct fixation events" mixes two scopes: the percentages are
the 10 free-viewing recordings, while 753 and 750 are the fixation counts over all 70 HFC recordings. The free-viewing subset itself has 416
and 411 fixation events (the same GT counts Table 28's source output uses).</li></ul>
{ann_table}
<ul class="findings">
<li><b>Post-hoc test.</b> The article and supplement describe the post-hoc test after each Friedman test as Tukey HSD. In the published code, the shared helper every notebook goes through
(<code>friedman_nemenyi</code>) called <code>scikit_posthocs.posthoc_nemenyi</code>, Nemenyi's test for independent groups (a Kruskal-Wallis post-hoc; fixed to <code>posthoc_nemenyi_friedman</code> in v1.0), while the notebooks printed the label
"Tukey-HSD post-hoc test results". Every printed pairwise cell was regenerated: the printed tables come from that call, which is the wrong test for a Friedman design. See
<a href="#posthoc-error">The article's post-hoc test was the wrong one</a>.</li></ul>
</section>"""


########################################################################################################################
# summary
########################################################################################################################

def section_summary(bundles: Dict[str, dict], results: Dict[str, dict], commit: str, diff_url: str = DIFF_URL) -> str:
    lund, hfc = bundles["lund2013"], bundles["hfc"]
    facts = rp.answer_facts(results, bundles)
    claim = rp.claim_counts(results)
    vt = rp.validation_totals(results)
    rows = lund["omnibus"] + hfc["omnibus"]
    comparable = [r for r in rows if r["arms"].get("pub") and r["arms"].get("new")]
    n_tests = len(comparable)
    flips = [r for r in comparable if r["flags"]["sig_flip"]]
    signs = [r for r in comparable if r["flags"]["sign_change"]]
    omni_marks = Counter(omnibus_change(r)[0][0] for r in comparable)
    friedman = [r for r in comparable if r["test"] == "Friedman"]
    bottom_changes = [r for r in friedman if bottom_of(r["arms"]["pub"]) != bottom_of(r["arms"]["new"])]
    focus = facts["focus"]
    n_tie_start = sum(1 for r in friedman if leader_of(r["arms"]["pub"]) != leader_of(r["arms"]["new"]) and len(leaders_of(r["arms"]["pub"])) > 1)
    tie_start_text = f"; {n_tie_start} of them start from a published tie for first" if n_tie_start else ""
    n_tie_end = sum(1 for r in friedman if leader_of(r["arms"]["pub"]) == leader_of(r["arms"]["new"])
                    and len(leaders_of(r["arms"]["new"])) > 1 and set(leaders_of(r["arms"]["pub"])) != set(leaders_of(r["arms"]["new"])))
    tie_end_text = f"; {n_tie_end} more end in a tie for first" if n_tie_end else ""

    def top2(res: dict) -> set:
        return {rc.canon(k) for k in sorted(res["mean_ranks"], key=res["mean_ranks"].get, reverse=True)[:2]}

    def ranking_text(dataset: str) -> str:
        ds_rows = [r for r in friedman if r["dataset"] == dataset]
        changed = [r for r in ds_rows if leader_of(r["arms"]["pub"]) != leader_of(r["arms"]["new"])]
        if not changed:
            return f"{DATASET_LABEL[dataset]}: none of {len(ds_rows)} Friedman tests changes its top-ranked detector."
        pairs = Counter((leader_label(r["arms"]["pub"]).replace(" (tie)", ", tied for first,"), leader_label(r["arms"]["new"])) for r in changed)
        pair_text = ", ".join(f"{a} to {b} in {n}" for (a, b), n in pairs.most_common())
        kept = all(top2(r["arms"]["pub"]) == top2(r["arms"]["new"]) for r in changed)
        n_tie = sum(1 for r in changed if len(leaders_of(r["arms"]["pub"])) > 1)
        n_rev = len(changed) - n_tie
        verb = "changes its" if len(changed) == 1 else "change their"
        if not kept:
            tail = "."
        elif n_tie == 0:
            tail = ("; the same two detectors stay first and second and only their order reverses." if len(changed) == 1
                    else "; in every one the same two detectors stay first and second and only their order reverses.")
        else:
            tail = (f"; in every one the same two detectors stay first and second: in {n_rev} their order reverses, "
                    f"in {n_tie} a published tie for first is broken in the new leader's favor.")
        return f"{DATASET_LABEL[dataset]}: {len(changed)} of {len(ds_rows)} Friedman tests {verb} top-ranked detector ({pair_text})" + tail

    lund_ranking, hfc_ranking = ranking_text("lund2013"), ranking_text("hfc")
    cells = [c for c in lund["alignment_cells"] + hfc["alignment_cells"]
             if c.get("change") and c["detector"] not in ("RA", "MN")]
    visible_align = [c for c in cells if align_cell_pct(c) >= ci.SLIGHT_PCT]
    large_align = [c for c in cells if align_cell_pct(c) > ci.LARGE_PCT]
    biggest_hit = max(cells, key=lambda c: abs(c["arms"]["new"]["hit_rate"] - c["arms"]["pub"]["hit_rate"]))
    dhit = 100 * (biggest_hit["arms"]["new"]["hit_rate"] - biggest_hit["arms"]["pub"]["hit_rate"])
    biggest_q = max((r for r in comparable if r["test"] != "Wilcoxon signed-rank"),
                    key=lambda r: abs(r["arms"]["new"]["stat"] - r["arms"]["pub"]["stat"]))
    dq = biggest_q["arms"]["new"]["stat"] - biggest_q["arms"]["pub"]["stat"]
    biggest_w = max((r for r in comparable if r["test"] == "Wilcoxon signed-rank"),
                    key=lambda r: abs(r["arms"]["new"]["stat"] - r["arms"]["pub"]["stat"]))
    dw = biggest_w["arms"]["new"]["stat"] - biggest_w["arms"]["pub"]["stat"]
    biggest_eff = max(comparable, key=lambda r: abs(r["arms"]["new"]["effect"] - r["arms"]["pub"]["effect"]))
    deff = biggest_eff["arms"]["new"]["effect"] - biggest_eff["arms"]["pub"]["effect"]
    moved3 = [c for c in lund["table3"]["published_cells"] if abs(c["delta_pp"]) > 0.005]
    all_slight3 = all(abs(c["delta_pp"]) < ci.SLIGHT_PCT for c in moved3)
    n_lund = sum(1 for r in comparable if r["dataset"] == "lund2013")
    n_hfc = n_tests - n_lund

    ledger = sorted(comparable, key=lambda r: -omnibus_change(r)[1])
    callout_ok_text = (
        "<b>No conclusion stated in the original publication changes.</b> No omnibus statistical test changes significance or the sign of an effect."
        if not flips and not signs else
        f"<b>{len(flips)} significance flips and {len(signs)} direction changes across {n_tests} omnibus tests.</b>"
    )
    fixmap = [
        ("I-VT", "Converts velocity thresholds from deg/s to px/s with the linear per-pixel constant instead of the saturating spatial-extent transform (which inflated the 45 deg/s threshold by ~5.5% at Lund2013 geometry).", "all I-VT rows"),
        ("I-VVT", "Applies the same linear threshold conversion to both the saccade (45 deg/s) and smooth-pursuit (26 deg/s) thresholds.", "all I-VVT rows"),
        ("I-DT", "Preserves blink labels, labels trailing samples, requires full finite candidate windows (no NaN-diluted dispersion), and prevents consecutive fixation windows from coalescing across intervening saccades.", "I-DT and I-DVT rows; Table 1's BLI mark for I-DT; I-DT and I-DVT Fig. 1-5 and Table 4 / Table 28 cells"),
        ("I-DVT", "Inherits all I-DT window fixes, excludes NaN-velocity samples from smooth pursuit, and converts velocity thresholds linearly.", "all I-DVT rows"),
        ("Engbert", "Uses the Engbert and Kliegl (2003) axial velocity window span and normalizer.", "all Engbert rows"),
        ("NH", "Starts peak-threshold search at the highest data-supported velocity instead of 300 deg/s; preserves blinks and bounds searches/PSO windows at blinks; rounds even Savitzky-Golay windows up to odd; starts PSOs directly at saccade offset (no 1-sample gap) with active local-minimum and trial-end handling; enforces min_fixation_duration; and leaves uncomputable-velocity samples UNDEFINED.", "all NH rows"),
        ("REMoDNaV", "Preserves blink labels inside saccade/PSO spans and uses end-exclusive span indices so consecutive events do not overlap by 1 sample.", "all REMoDNaV rows"),
        ("BaseDetector & metrics", "Masks all raw missing_value samples to NaN before detection; resets short chunks (< min_event_samples) to UNDEFINED before merging same-label gaps (< min_event_samples, skipping UNDEFINED); breaks equidistant boundary ties symmetrically in pair_boolean_arrays; and returns F1 = 0.0 instead of NaN when TP == 0 and P + PP > 0.", "all detector rows and boundary/sample F1 cells"),
        ("Event class", "Computes Event.velocities() and accelerations() with the linear per-pixel angle instead of the spatial-extent transform that saturated at 180 deg/s.", "Table 3 only (Fig. 1 and Table 2 are unaffected)"),
    ]
    fix_rows = "".join(f"<tr><td>{a}</td><td>{c}</td><td>{d}</td></tr>" for a, c, d in fixmap)

    # post-hoc facts
    total_friedman = sum(claim[ds]["n"] for ds in rp.DATASETS)

    def held(procedure: str, arm: str) -> int:
        return sum(claim[ds][procedure][arm] for ds in rp.DATASETS)

    def ahead_names(names_list: List[str]) -> str:
        return ci.names_of([det_name(d) for d in names_list]) if names_list else "none"

    block_exc_tests = [
        t for t in facts["tests"]
        if t["arms"]["pub"]["block"]["outperformed_by"] or t["arms"]["new"]["block"]["outperformed_by"]
    ]
    same_exceptions = {(t["dataset"], t["measure"], t["gt"]) for t in facts["tests"] if t["arms"]["pub"]["block"]["outperformed_by"]} == \
        {(t["dataset"], t["measure"], t["gt"]) for t in facts["tests"] if t["arms"]["new"]["block"]["outperformed_by"]}
    n_flip = rp.flip_total(facts, "correct", "sig_to_ns") + rp.flip_total(facts, "correct", "ns_to_sig")
    n_cells = rp.flip_total(facts, "correct", "cells")
    n_reversed = rp.flip_total(facts, "correct", "reversed")
    pc = facts["contrast"]["printed"]
    outcomes = facts["claim_outcomes"]
    n_stated = len(facts["claims_stated"])
    n_changed = outcomes["only_correct"] + outcomes["only_printed"]
    exception_tests = [t for t in facts["tests"] if t["arms"]["new"]["block"]["outperformed_by"]]
    claim_title_tail = (f", apart from {len(exception_tests)} Lund2013 saccade-offset tests, a case the article itself reports"
                        if exception_tests and all("Saccade offset" in t["measure"] for t in exception_tests) else "")
    block_arrows = "; ".join(
        f'{esc(ahead_names(t["arms"]["pub"]["block"]["outperformed_by"]))} {arrow()} '
        f'{esc(ahead_names(t["arms"]["new"]["block"]["outperformed_by"]))} for GT {esc(t["gt"])}'
        for t in block_exc_tests
    )
    if same_exceptions and block_exc_tests and all(t["dataset"] == "lund2013" and "Saccade offset" in t["measure"] for t in block_exc_tests):
        gts_text = ci.names_of([f'GT {esc(t["gt"])}' for t in block_exc_tests])
        claim_block_sentence = (
            f'Under the correct (block-aware Nemenyi) post-hoc test, no detector ranks significantly above Engbert in '
            f'{held("block", "pub")} of {total_friedman} Friedman tests before the fixes and {held("block", "new")} of '
            f'{total_friedman} after. Both before and after, the only exceptions are Lund2013 saccade-offset d\' for '
            f'{gts_text} (detectors significantly ahead of Engbert, published {arrow()} v1.0: {block_arrows}).'
        )
    elif block_exc_tests:
        claim_block_sentence = (
            f'Under the correct (block-aware Nemenyi) post-hoc test, no detector ranks significantly above Engbert in '
            f'{held("block", "pub")} of {total_friedman} Friedman tests before the fixes and {held("block", "new")} of '
            f'{total_friedman} after ({block_arrows}).'
        )
    else:
        claim_block_sentence = (
            f'Under the correct (block-aware Nemenyi) post-hoc test, no detector ranks significantly above Engbert in '
            f'{held("block", "pub")} of {total_friedman} Friedman tests before the fixes and {held("block", "new")} of {total_friedman} after.'
        )
    art_exc_tests = [
        t for t in facts["tests"]
        if t["arms"]["pub"]["article"]["outperformed_by"] or t["arms"]["new"]["article"]["outperformed_by"]
    ]
    art_arrows = "; ".join(
        f'{esc(ahead_names(t["arms"]["pub"]["article"]["outperformed_by"]))} {arrow()} '
        f'{esc(ahead_names(t["arms"]["new"]["article"]["outperformed_by"]))} on '
        f'{DATASET_LABEL[t["dataset"]]} {esc(t["measure"])}, GT {esc(t["gt"])}'
        for t in art_exc_tests
    )
    claim_art_sentence = (
        f'Under the conservative independent-groups Nemenyi procedure printed in the article (which pools scores across '
        f'recordings instead of ranking within each recording), the claim holds in {held("article", "pub")} of {total_friedman} '
        f'tests in the published code and {held("article", "new")} of {total_friedman} in v1.0'
        + (f' ({art_arrows}).' if art_arrows else '.')
    )

    diff_ext = ' target="_blank" rel="noopener"' if diff_url.startswith(("http://", "https://")) else ""
    n_nemenyi_sig = sum(1 for f in focus if f["arms"]["new"]["p_block"] < rc.ALPHA or f["arms"]["new"]["p_article"] < rc.ALPHA)
    min_block_p = min((f["arms"]["new"]["p_block"] for f in focus), default=1.0)
    min_art_p = min((f["arms"]["new"]["p_article"] for f in focus), default=1.0)
    min_nemenyi_p = min(min_block_p, min_art_p)
    if n_nemenyi_sig == 0:
        overtake_callout = (
            f'<div class="callout ok"><p><b>No overtake of Engbert in either seven-detector post-hoc test.</b> '
            f'v1.0 changes which detector ranks first in {len(focus)} of {len(friedman)} Friedman tests{tie_end_text}, '
            f'but none of these rank changes is significant under the block-aware Nemenyi test (p &ge; {fnum(min_block_p, 3)}) '
            f'or the article\'s Nemenyi test (p &ge; {fnum(min_art_p, 3)}). Details in <a href="#engbert-h">Is Engbert really overtaken?</a></p></div>'
        )
    else:
        overtake_callout = (
            f'<div class="callout warn"><p><b>{n_nemenyi_sig} of {len(focus)} rank-1 changes reach significance in a seven-detector post-hoc test.</b> '
            f'Details in <a href="#engbert-h">Is Engbert really overtaken?</a></p></div>'
        )
    vis_dets = [DETECTOR_NAMES[d] for d in DETECTOR_ORDER if any(c["detector"] == d for c in visible_align)]
    n_unchanged_pct = 100.0 * (n_cells - n_flip) / n_cells if n_cells else 100.0
    rev_summary = "no Friedman pair reverses direction" if n_reversed == 0 else f"{n_reversed} Friedman pairs reverse direction"
    all_tiers = ("Contradicting finding", "Large change", "Visible change", "Slight change", "Unchanged")
    omni_mark_main = " &middot; ".join(f'{omni_marks[m]} {mark_chip(m)}' for m in all_tiers if omni_marks[m])
    omni_zero_sub = ", ".join(f'{omni_marks[m]} {mark_chip(m)}' for m in all_tiers if not omni_marks[m])
    marks_legend_rows = "".join(f"<dt>{mark_chip(label)}</dt><dd>{desc}</dd>" for label, _kind, desc in MARK_SPECS)
    marks_guide = f"""
<h3 id="marks">How changes are classified</h3>
<p class="note">Every comparison between the published arm and pEYES v1.0 carries one of five unified change marks (shared with <a href="{esc(diff_url)}"{diff_ext}>{esc(DIFF_TITLE)}</a>), determined by the magnitude of change on that item's scale:</p>
<div class="marks-grid">
  <div><h4 class="sub">Scale by metric</h4><dl class="defs">
    <dt>Relative change</dt><dd>omnibus effect sizes (Kendall's W, &eta;&sup2; (H), rank-biserial r), event counts, and median durations and amplitudes (Fig. 1).</dd>
    <dt>Percentage points</dt><dd>threshold coverages (Table 3) and boundary hit rates (Table 4, Table 28).</dd>
    <dt>Share of {ci.TIMING_WINDOW} samples</dt><dd>boundary timing offsets (RTO) and spreads (RTD), scaled to the |&Delta;t| &le; {ci.TIMING_WINDOW}-sample matching window (Table 4, Table 28).</dd>
  </dl></div>
  <div><h4 class="sub">Classification tiers</h4><dl class="defs">{marks_legend_rows}</dl></div>
</div>"""
    n_vis_only = len(visible_align) - len(large_align)
    return f"""
<section id="summary"><h2>What changed</h2>
<p class="lede">Every in-scope result of the article was recomputed with the published code and with pEYES v1.0 ("v1.0"). For visual side-by-side comparisons of the main-text figures and tables, see <a href="{esc(diff_url)}"{diff_ext}>{esc(DIFF_TITLE)}</a>.</p>
<div class="callout {"ok" if not flips and not signs else "warn"}"><p>{callout_ok_text}</p></div>
{marks_guide}
<dl class="facts facts-4">
  <div><dt>Omnibus tests compared</dt><dd>{n_tests}<small>{n_lund} Lund2013 image, {n_hfc} HFC image</small></dd></div>
  <div><dt>Significance flips</dt><dd>{len(flips)}<small>omnibus, crossing p = 0.05</small></dd></div>
  <div><dt>Direction changes</dt><dd>{len(signs)}<small>sign of the onset-offset effect</small></dd></div>
  <div><dt>Omnibus change marks</dt><dd>{omni_mark_main}<small>of {n_tests} tests ({omni_zero_sub})</small></dd></div>
  <div><dt>Top-ranked detector changed</dt><dd>{len(focus)}<small>of {len(friedman)} Friedman tests, by mean rank{tie_start_text}{tie_end_text}</small></dd></div>
  <div><dt>Significant rank-1 overtakes</dt><dd>{n_nemenyi_sig} of {len(focus)}<small>in both 7-detector Nemenyi post-hoc tests (p &ge; {fnum(min_nemenyi_p, 3)})</small></dd></div>
  <div><dt>Printed post-hoc cells the wrong test misjudges</dt><dd>{pc["ns_to_sig"]}<small>of {pc["cells"]}: not significant as printed, significant with the correct test; {pc["sig_to_ns"]} the other way</small></dd></div>
  <div><dt>Article statements changed by the correct test</dt><dd>{n_changed} of {n_stated}<small>{outcomes["only_correct"]} hold only with it, {outcomes["only_printed"]} only as printed</small></dd></div>
  <div><dt>Pairwise cells that flip between the arms</dt><dd>{n_flip}<small>of {n_cells:,}, with the correct post-hoc tests</small></dd></div>
  <div><dt>Alignment cells &ge; {ci.SLIGHT_PCT:g}% change</dt><dd>{len(visible_align)}<small>of {len(cells)} detector cells in Table 4 and Table 28 ({n_vis_only} {mark_chip("Visible change")}, {len(large_align)} {mark_chip("Large change")})</small></dd></div>
</dl>
<div class="callout warn"><p><b>The article ran the wrong post-hoc test after every Friedman test, understating significance.</b> The block-aware Nemenyi test makes {pc["ns_to_sig"]} of {pc["cells"]}
printed pairwise cells ({rp.pct(pc["ns_to_sig"], pc["cells"])}) significant that the article prints as not significant, and none the other way; no significant result reverses direction. Of the {n_stated} statements the article makes on these
tables, {outcomes["both"]} hold either way, {outcomes["only_correct"]} only with the correct test, {outcomes["only_printed"]} only as printed, and {outcomes["neither"]} under neither. Details in
<a href="#posthoc-error">The article's post-hoc test was the wrong one</a>.</p></div>
{overtake_callout}

<h3>Headline findings</h3>
<ul class="findings">
<li><b>Largest omnibus shifts.</b> Friedman / Kruskal-Wallis: {esc(biggest_q["item"])}, {esc(biggest_q["measure"])}, GT {biggest_q["gt"]} ({fnum(biggest_q["arms"]["pub"]["stat"], 1)} {arrow()} {fnum(biggest_q["arms"]["new"]["stat"], 1)}, {fnum(dq, 1, True)}). Wilcoxon: {esc(biggest_w["item"])}, {esc(biggest_w["measure"])}, GT {biggest_w["gt"]} ({fnum(biggest_w["arms"]["pub"]["stat"], 1)} {arrow()} {fnum(biggest_w["arms"]["new"]["stat"], 1)}, {fnum(dw, 1, True)}). Largest effect-size shift: {fnum(deff, 3, True)} ({DATASET_LABEL[biggest_eff["dataset"]]}, {esc(biggest_eff["measure"])}, GT {biggest_eff["gt"]}, {EFFECT_LABEL[biggest_eff["arms"]["pub"]["effect_kind"]]}).</li>
<li><b>Post-hoc validation.</b> The released code's independent-groups <code>posthoc_nemenyi</code> call reproduces {vt["markers"]} of {vt["cells"]} printed significance markers (versus {vt["block_markers"]} of {vt["friedman_cells"]} for <code>posthoc_nemenyi_friedman</code>), and {vt["contradictions"]} printed cells contradict their own marker across the table diagonal. Fixed in <code>analysis/statistics/_helpers.py</code> in v1.0; this audit compares the two procedures in {code_link('posthoc_corrected.py')}.</li>
<li><b>Rankings by dataset.</b> {lund_ranking} {hfc_ranking} None of these rank-1 changes is statistically significant in post-hoc pairwise comparisons (p &ge; {fnum(min_nemenyi_p, 3)}). The lowest-ranked detector changes in {len(bottom_changes)} of {len(friedman)} Friedman tests.</li>
<li><b>The article's claim about Engbert holds{claim_title_tail}.</b> {claim_block_sentence} {claim_art_sentence}</li>
<li><b>Pairwise post-hoc cells between the arms.</b> Across all {n_cells:,} pairwise comparisons (correct post-hoc tests), {n_cells - n_flip:,} ({n_unchanged_pct:.1f}%) keep the same significance verdict at p = 0.05; {n_flip} cells cross the threshold ({rp.flip_total(facts, "correct", "sig_to_ns")} lose and {rp.flip_total(facts, "correct", "ns_to_sig")} gain significance), and {rev_summary} (see <a href="#flips">Pairwise cells that flip</a>).</li>
<li><b>Event matching (<a href="#t4">Table 4</a>, <a href="#j1">Table 28</a>).</b> Hit rates show {mark_chip("Visible change")} increases (&ge; {ci.SLIGHT_PCT:g} pp; {len(large_align)} {mark_chip("Large change")}) in {len(visible_align)} of {len(cells)} detector cells, concentrated in {ci.names_of(vis_dets)} (up to {fnum(dhit, 1, True)} pp after fixing dispersion-window coalescence and velocity-threshold conversions), whereas all timing-offset (RTO) and spread (RTD) shifts across every detector are {mark_chip("Slight change")} (&lt; {ci.SLIGHT_PCT:g}% of the {ci.TIMING_WINDOW}-sample matching window).</li>
<li><b>Event velocities (<a href="#t3">Table 3</a>).</b> Angular-velocity calculation was corrected in v1.0, updating the event-level velocity coverages reported in Table 3 and the adjacent Methods text; all resulting changes are {mark_chip("Slight change") if all_slight3 else "modest"}.</li>
<li><b>Event feature distributions (<a href="#f1">Fig. 1</a>).</b> Improved and corrected implementations across all seven detectors alter the detected event counts and their associated feature distributions (such as duration and amplitude).</li>
<li><b>Untouched by the fixes.</b> Table 2 (raw annotations, identical under either event constructor) and the HFC annotation statistics, which depend only on human-rater labels.</li>
</ul>

<h3>Effect sizes before and after, all omnibus tests</h3>
{ARM_LEGEND}
<h4 class="sub">Friedman tests, Kendall's W</h4>{effect_chart([r for r in comparable if r["test"] == "Friedman"], with_dataset=True)}
<h4 class="sub">Kruskal-Wallis tests, eta squared</h4>{effect_chart([r for r in comparable if r["test"] == "Kruskal-Wallis"], with_dataset=True)}
<h4 class="sub">Onset versus offset, Wilcoxon signed-rank r</h4>{effect_chart([r for r in comparable if r["test"] == "Wilcoxon signed-rank"], with_dataset=True)}

<h4 class="sub">The eight largest relative effect-size changes</h4>
{omnibus_table(ledger[:8], with_item=True)}

<details><summary>Full ledger: all {n_tests} omnibus comparisons, largest relative effect-size change first</summary><div class="inner">
{omnibus_table(ledger, with_item=True)}</div></details>

<h3>Which fix reaches which result</h3>
<div class="tablewrap"><table><thead><tr>{th("Component")}{th("What changed in v1.0")}{th("Results it can move")}</tr></thead><tbody>{fix_rows}</tbody></table></div>

<h3>Scope and limits</h3>
<ul class="findings">
<li><b>Omnibus tests and every pairwise post-hoc cell</b> of the Friedman and Kruskal-Wallis tests were compared, with the correct post-hoc tests, at p = 0.05 (the article's tables also mark a marginal tier, p &lt;= 0.075).</li>
<li><b>Not reproduced:</b> Appendix M (the modified-REMoDNaV error analysis) and the 500 Hz-only robustness repetitions in the notebooks.</li>
<li><b>Equivalence needs a margin, and the margin is a choice.</b> &plusmn;{rp.REFERENCE} SD is used as a reference convention to count equivalent pairs; the smallest margin each pair supports is reported so any other can be applied. With 10 recordings on HFC and 14 to 20 on Lund2013, pairwise tests have little power, and "not significant" is weak evidence of no difference.</li>
<li><b>v1.0 is the pEYES v1.0 package.</b> Its detectors and events are plain <code>peyes.create_detector</code> and <code>create_events</code>, with no analysis-side substitutes; the published arm is the article's code, run once and stored. What is compared is the article's code against the package a user installs.</li>
<li>The published arm was run once and its outputs stored. The v1.0 pipeline and the report bundles this page reads were computed at commit <code>{esc(commit)}</code>. Pipelines ran under numpy 1.26.4, pandas 2.2.3, scipy 1.12.0 (the repository's floor pins); statistics and reports were built with scipy 1.18.1 and scikit-posthocs 0.16.1.</li>
</ul>
</section>"""


########################################################################################################################
# assembly
########################################################################################################################

def build(bundles: Dict[str, dict], commit: str, diff_url: str = DIFF_URL) -> str:
    lund, hfc = bundles["lund2013"], bundles["hfc"]
    results = rp.analyze_all(bundles)
    facts = rp.answer_facts(results, bundles)
    lund_sections = f"""
<section id="lund"><h2>Lund2013 image recordings</h2>
<p class="lede">The article's main dataset: 20 image recordings (87,790 samples; 14 of them annotated by both raters) and 7 detectors.</p>
<div id="t2">{section_table2(lund)}</div>
<div id="t3">{section_table3(lund)}</div>
<div id="f1">{section_fig1(lund)}</div>
<div id="f2">{item_block("Sample-by-sample agreement", "Fig. 2, Appendix D2",
        "Friedman tests across the seven detectors on per-recording Cohen's kappa, MCC and 1-NLD, one test per ground-truth annotator. Printed values for MCC and 1-NLD are transposed in the article (see the reproduction section); the printed column here follows the printed table.",
        rows_of(lund, "Fig. 2 / Appendix D2"))}</div>
<div id="e2">{item_block("Sample-level fixation and saccade sensitivity", "Appendix E2",
        "Friedman tests on per-recording sample-level d' and f1.", rows_of(lund, "Appendix E2"))}</div>
<div id="t4">{item_block("Temporal alignment", "Table 4, Fig. 3, Appendix F2",
        "Kruskal-Wallis tests on the matched onset and offset time differences (matches within 20 samples), pooled over recordings. Hit rate, RTO and RTD follow.",
        rows_of(lund, "Table 4 / Fig. 3 / Appendix F2"), show_leader=False)}
<h4 class="sub">Hit rate, RTO and RTD per detector</h4>
{alignment_tables(lund, "Table 4", ["fixation", "saccade"], "Each cell reads published code, then v1.0.")}</div>
<div id="f45">{item_block("Fixation boundary sensitivity", "Fig. 4, Appendix G2",
        "Friedman tests on per-recording d' for fixation onsets and offsets at a 5-sample window.", rows_of(lund, "Fig. 4 / Appendix G2"))}
{item_block("Saccade boundary sensitivity", "Fig. 5, Appendix H2",
        "The same for saccade onsets and offsets.", rows_of(lund, "Fig. 5 / Appendix H2"))}</div>
<div id="f6">{item_block("Onset versus offset sensitivity", "Fig. 6, Appendix L3 (Table 32)",
        "One-sided Wilcoxon signed-rank tests on onset minus offset d', pooled across the seven detectors (saccades: onset easier; fixations: offset easier). Effect size is the matched-pairs rank-biserial correlation, positive when onset d' exceeds offset d'.",
        rows_of(lund, "Fig. 6 / Appendix L3"), show_leader=False)}</div>
</section>"""

    ann = hfc["annotations"]
    hfc_sections = f"""
<section id="hfc"><h2>HFC image recordings</h2>
<p class="lede">The validation dataset: 10 free-viewing recordings at 300 Hz, binary fixation ground truth from 12 annotators (RA and MN used as in the article). Fixation-only throughout, so there are no saccade results.</p>
<div id="h-text"><h3>Annotation statistics <span class="ref">Results text</span></h3>
<p class="note">Raw-annotation numbers; no fix can change them. RA: {fnum(ann["RA"]["scopes"]["free_viewing"]["pct_fixation"], 2)}% fixation samples and {ann["RA"]["scopes"]["free_viewing"]["fixation_events"]} fixation events in the 10 recordings; MN: {fnum(ann["MN"]["scopes"]["free_viewing"]["pct_fixation"], 2)}% and {ann["MN"]["scopes"]["free_viewing"]["fixation_events"]}. The printed event counts (753, 750) belong to all 70 HFC recordings; see the reproduction section.</p></div>
<div id="i2">{item_block("Sample-level agreement and fixation sensitivity", "Appendix I2 (Table 23)",
        "Friedman tests on per-recording kappa, MCC, 1-NLD and fixation d' / f1.", rows_of(hfc, "Appendix I2 (Table 23)"))}</div>
<div id="j1">{item_block("Fixation temporal alignment", "Appendix J1 (Table 28)",
        "The article prints only the alignment table; the notebook also runs Kruskal-Wallis tests on the matched time differences, shown here.",
        rows_of(hfc, "Appendix J1 (Table 28)"), show_leader=False)}
<h4 class="sub">Hit rate, RTO and RTD per detector</h4>
{alignment_tables(hfc, "Appendix J1 (Table 28)", ["fixation"], "Each cell reads published code, then v1.0.")}</div>
<div id="k3">{item_block("Fixation boundary sensitivity", "Appendix K3 (Table 29)",
        "Friedman tests on d' for fixation onsets and offsets at a 5-sample window.", rows_of(hfc, "Appendix K3 (Table 29)"))}</div>
<div id="l">{item_block("Onset versus offset sensitivity", "Appendix L (Table 32, HFC rows)",
        "One-sided Wilcoxon signed-rank on fixation onset minus offset d', pooled across detectors (offset easier).",
        rows_of(hfc, "Appendix L (Table 32, HFC)"), show_leader=False)}</div>
</section>"""

    method = f"""
<section id="method"><h2>How this was computed</h2>
<dl class="defs">
<dt>Code</dt><dd>All of this report's code is public, in <a href="{AUDIT_CODE_URL}"><code>analysis/v1_audit/</code></a>.</dd>
<dt>Two arms</dt><dd><b>Published</b>: the article's code (tag <code>v0.2.2</code>, prior to the post-tag fix for unlabeled trailing samples in I-DT and I-DVT, verified to change the exact 250 and 127 trailing samples on Lund2013), run once, stored, and checked against the printed article and the authors' committed notebook outputs. <b>v1.0</b>: the pEYES v1.0 package (<code>peyes.create_detector</code> and <code>create_events</code> at the article's hyperparameters, including the linear angular-velocity transform).</dd>
<dt>Pipeline</dt><dd>The article's own <code>analysis/process/full_pipeline.py</code> on the real datasets: all 63 Lund2013 recordings processed and the 20 image recordings analysed; all 70 HFC recordings processed and the 10 free-viewing ones analysed. The floor-pinned dependency set is used because NH raises on trial-edge NaNs under recent scipy on 3 of the 20 Lund2013 image recordings and 1 of the 10 HFC free-viewing recordings (<a href="https://github.com/huji-hcnl/pEYES/issues/35">#35</a>).</dd>
<dt>Omnibus statistics</dt><dd>The article's own <code>analysis/statistics/</code> functions and notebook cells, unchanged: Friedman (7 detectors, recordings as blocks), Kruskal-Wallis on time differences truncated to 20 samples, one-sided Wilcoxon with the Pratt zero method. Nothing was re-implemented except the effect sizes, which are computed from the same matrices.</dd>
<dt>Pairwise post-hoc tests</dt><dd>The correct tests are primary: the block-aware Nemenyi test (<code>posthoc_nemenyi_friedman</code>, detectors ranked within each recording) after each Friedman test, run through the article's own <code>_statistical_analysis</code> (now the default in <code>analysis/statistics/_helpers.py</code>; this audit runs it through {code_link('posthoc_corrected.py')}), and Dunn's test with Bonferroni correction after each Kruskal-Wallis test (the article's own, correct as it stands). The article's procedure, <code>scikit_posthocs.posthoc_nemenyi</code> on the per-detector score lists (independent groups), is kept for comparison; it reproduces every printed marker. All p-values come from scikit-posthocs; this audit's own code ({code_link('posthoc.py')}) only cross-checks them, supplies the pooled ranks that define direction under the article's test, and adds Friedman's tie correction as a sensitivity check.</dd>
<dt>Direct pair tests</dt><dd>For the tests whose top-ranked detector changes: a two-sided paired Wilcoxon signed-rank test (Pratt zeros) on the per-recording scores of Engbert and the rival, Holm-adjusted across those tests; the Hodges-Lehmann pseudo-median of the paired differences with its exact distribution-free 95% and 90% intervals (the set of shifts the signed-rank test does not reject, valid when the differences are symmetric about the shift, as the test assumes). Equivalence within a margin is two one-sided signed-rank tests at 5%, which is the same as the exact 90% interval lying inside the margin. <i>Caveat:</i> this isolated two-detector check has questionable statistical validity here because it leaves the article's 7-detector model and tests pairs conditioned post-hoc on a rank-1 swap; it is included only as an exploratory sensitivity check given 7-detector Nemenyi's low power at N = 10, k = 7.</dd>
<dt>Effect sizes</dt><dd>Kendall's W = Q / (N (k - 1)); eta squared (H) = (H - k + 1) / (n - k); matched-pairs rank-biserial r from the signed ranks; Cohen's h for rate changes; and Cohen's d (pooled SD) for continuous distributions.</dd>
<dt>Change marks</dt><dd>Unified across both reports (see <a href="#marks">How changes are classified</a>): {mark_chip("Contradicting finding")} when an omnibus test crosses p = 0.05 or an onset-offset effect changes sign; otherwise {mark_chip("Unchanged")} (0%), {mark_chip("Slight change")} (&lt; {ci.SLIGHT_PCT:g}%), {mark_chip("Visible change")} ({ci.SLIGHT_PCT:g}% to {ci.LARGE_PCT:g}%), or {mark_chip("Large change")} (&gt; {ci.LARGE_PCT:g}%), measured by relative change on omnibus effect sizes, event counts, and medians, percentage points on coverages and hit rates, and share of the {ci.TIMING_WINDOW}-sample matching window on RTO and RTD.</dd>
<dt>Checks</dt><dd>Kendall's W is computed from the very matrix the article's Friedman function received (its recomputed Q equals the function's Q in every row), the Wilcoxon T+ equals scipy's W in every row, the published arm is compared value by value with both the printed article and the authors' committed notebook output, and the published arm's post-hoc matrices are compared with all 798 printed pairwise cells. The exact Hodges-Lehmann interval is unit-tested against the set of shifts that scipy's exact signed-rank test does not reject.</dd>
</dl>
</section>"""

    nav = """
<nav class="index" aria-label="Sections">
<p class="brand">pEYES v1.0 vs. Article<small>Full Statistical Audit &middot; Nir &amp; Deouell (2026)</small></p>
<h4>Overview</h4><a href="#summary">What changed</a><a href="#marks">How changes are classified</a><a href="#repro">Does the published arm reproduce the article</a><a href="#method">How this was computed</a>
<h4>Post-hoc tests</h4><a href="#posthoc-error">The wrong post-hoc test</a><a href="#posthoc-method">Which test the article ran</a><a href="#engbert">Is Engbert really overtaken</a><a href="#engbert-claim">The article's claim about Engbert</a><a href="#flips">Pairwise cells that flip</a>
<h4>Lund2013</h4><a href="#t2">Table 2</a><a href="#t3">Table 3</a><a href="#f1">Fig. 1</a><a href="#f2">Fig. 2, Appendix D2</a><a href="#e2">Appendix E2</a><a href="#t4">Table 4, Fig. 3, F2</a><a href="#f45">Fig. 4 and 5, G2, H2</a><a href="#f6">Fig. 6, L3</a>
<h4>HFC</h4><a href="#h-text">Annotation statistics</a><a href="#i2">Appendix I2</a><a href="#j1">Appendix J1</a><a href="#k3">Appendix K3</a><a href="#l">Appendix L</a>
</nav>"""

    header = f"""
<header class="top"><h1>{esc(TITLE)}</h1>
<p>{esc(DESCRIPTION)}</p>
<div class="meta"><span>{datetime.date.today().isoformat()}</span><span>peyes {esc(commit)}</span><span>Lund2013-image and HFC-image</span><span>7 detectors, 2 arms</span></div></header>"""

    return (f'<title>{esc(TITLE)}</title><meta name="viewport" content="width=device-width, initial-scale=1">{FONTS_LINK}<style>{CSS}</style>'
            f'<div class="shell">{nav}<main>{header}{section_summary(bundles, results, commit, diff_url)}{rp.section_posthoc(results, facts)}'
            f'{lund_sections}{hfc_sections}{section_reproduction(bundles)}{method}</main></div>')


# Code state at which the v1.0 pipeline, the report bundles and the figures this page reads were computed. A rebuild only
# re-renders those inputs, so the page names this commit, not the one it happens to be built from.
PIPELINE_COMMIT = "8603125"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out_pos", nargs="?", default=None, help="Output HTML path (positional)")
    parser.add_argument("--out", default=os.path.join(_REPORTS_DIR, "full_statistical_audit.html"))
    parser.add_argument("--diff-url", default=DIFF_URL)
    args = parser.parse_args(argv)
    out_path = args.out_pos or args.out
    page = build(load_bundles(), PIPELINE_COMMIT, args.diff_url).encode("ascii", "xmlcharrefreplace").decode("ascii")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"wrote {out_path} ({len(page) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
