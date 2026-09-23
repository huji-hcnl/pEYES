"""
Builds the HTML report comparing every in-scope published result of Nir & Deouell (2026) before and after the
merged Phase E fixes, from the two bundles lund2013_report_data.py / hfc_report_data.py wrote. One self-contained
page: inline CSS, inline SVG charts, no scripts.

Run: python -m analysis._phase_e.article_reproduction.build_report <output.html>
(PYTHONPATH at this worktree, PEYES_ANALYSIS_BASE_DIR at the base directory holding the pipeline caches.)
"""
import datetime
import os
import pickle
import subprocess
import sys
from collections import Counter, defaultdict
from typing import Dict, List, Optional

import numpy as np

from analysis._phase_e.article_reproduction import report_common as rc
from analysis._phase_e.article_reproduction.lund2013_helpers import PROCESSED_DATA_DIR
from analysis._phase_e.article_reproduction.report_style import (
    ARM_LEGEND, CSS, FONTS_LINK, chip, dumbbell, esc, fnum, fp, table, th,
)

TITLE = "pEYES Result Audit"
DESCRIPTION = ("Every in-scope result of Nir and Deouell (2026) recomputed before and after the merged detector "
               "fixes: significance flips, effect-size changes, and where the printed article and the released "
               "code disagree.")
DETECTOR_NAMES = {"ivt": "I-VT", "ivvt": "I-VVT", "idt": "I-DT", "idvt": "I-DVT", "engbert": "Engbert", "nh": "NH",
                  "remodnav": "REMoDNaV"}
DETECTOR_ORDER = list(DETECTOR_NAMES)
EFFECT_LABEL = {"W": "Kendall's W", "eta2": "η² (H)", "r": "rank-biserial r"}
CATEGORY_RANK = {"negligible": 0, "small": 1, "medium": 2, "large": 3}


def det_name(key: str) -> str:
    return DETECTOR_NAMES.get(rc.canon(key), key)


DATASET_LABEL = {"lund2013": "Lund2013", "hfc": "HFC"}


def load_bundles() -> Dict[str, dict]:
    bundles = {}
    for ds in ("lund2013", "hfc"):
        with open(os.path.join(PROCESSED_DATA_DIR, ds, "report_bundle.pkl"), "rb") as f:
            bundles[ds] = pickle.load(f)
    return bundles


########################################################################################################################
# small renderers
########################################################################################################################

def arrow() -> str:
    return '<span class="arrow">&rarr;</span>'


def pair(pub: str, new: str) -> str:
    return f'<span class="pub">{pub}</span>{arrow()}<span class="new">{new}</span>'


def leader_of(res: Optional[dict]) -> Optional[str]:
    ranks = (res or {}).get("mean_ranks")
    return rc.canon(max(ranks, key=ranks.get)) if ranks else None


def bottom_of(res: Optional[dict]) -> Optional[str]:
    ranks = (res or {}).get("mean_ranks")
    return rc.canon(min(ranks, key=ranks.get)) if ranks else None


def flag_chips(row: dict) -> str:
    f = row["flags"]
    chips = []
    if f["sig_flip"]:
        chips.append(chip(f["sig_flip"], "bad"))
    if f["category_shift"]:
        chips.append(chip(f"{f['category_shift'][0]} to {f['category_shift'][1]}", "warn"))
    if f["sign_change"]:
        chips.append(chip("sign change", "bad"))
    if f["level_change"]:
        chips.append(chip(f"{f['level_change'][0]} to {f['level_change'][1]}", "warn"))
    return " ".join(chips) if chips else chip("none", "ok")


def omnibus_row_html(row: dict, with_item: bool = False, show_leader: bool = True) -> str:
    arms = row["arms"]
    pub, head, new = arms.get("pub"), arms.get("head"), arms.get("new")
    ref = pub or head
    digits = 1 if row["test"] == "Wilcoxon signed-rank" else 2
    sub = ""
    if row["test"] == "Friedman":
        sub = f"N={ref['n']} recordings, k={ref['k']}"
    elif row["test"] == "Kruskal-Wallis":
        sub = f"n={ref['n']} matched events, k={ref['k']}"
    else:
        sub = (f"N={ref['n']} pairs; medians {fnum(ref['median_onset'], 2)}/{fnum(ref['median_offset'], 2)}"
               f" {arrow()} {fnum((new or ref)['median_onset'], 2)}/{fnum((new or ref)['median_offset'], 2)}")

    def stat_td(res, cls):
        if not res:
            return '<td class="n">n/a</td>'
        return f'<td class="n"><span class="{cls}">{fnum(res["stat"], digits)}</span><small>p {fp(res["p"])}</small></td>'

    printed = row["published"]
    swapped = row["item"].startswith("Fig. 2") and row["measure_key"] in ("mcc", "complement_nld")
    printed_td = (f'<td class="n">{fnum(printed, 1)}{"<small>columns swapped in Table 5</small>" if swapped else ""}</td>'
                  if printed is not None else '<td class="n">-</td>')
    delta = (new["stat"] - pub["stat"]) if (pub and new) else None
    effect_td = "<td class=\"n\">n/a</td>"
    cat_td = "<td class=\"c\">n/a</td>"
    if pub and new:
        kind = pub["effect_kind"]
        effect_td = (f'<td class="n">{pair(fnum(pub["effect"], 3), fnum(new["effect"], 3))}'
                     f'<small>{EFFECT_LABEL[kind]}, {fnum(new["effect"] - pub["effect"], 3, True)}</small></td>')
        changed = pub["category"] != new["category"]
        cat_td = (f'<td class="c">{chip(pub["category"], "")}{arrow()}{chip(new["category"], "warn" if changed else "")}</td>')
    leader_td = ""
    if show_leader:
        if row["test"] == "Friedman" and pub and new:
            lp, ln = leader_of(pub), leader_of(new)
            kind = "warn" if lp != ln else ""
            leader_td = f'<td class="c">{chip(det_name(lp), kind)}{arrow()}{chip(det_name(ln), kind)}</td>'
        else:
            leader_td = '<td class="c">-</td>'
    item_td = ""
    if with_item:
        item_td = f'<td>{DATASET_LABEL[row["dataset"]]}<small>{esc(row["item"])}</small></td>'
    return (f'<tr>{item_td}<td>{esc(row["measure"])}<small>{sub}</small></td>'
            f'<td class="c"><span class="gt">{esc(row["gt"])}</span></td>{printed_td}'
            f'{stat_td(pub, "pub")}{stat_td(head, "head")}{stat_td(new, "new")}'
            f'<td class="n">{fnum(delta, digits, True)}</td>{effect_td}{cat_td}{leader_td}'
            f'<td class="c">{flag_chips(row)}</td></tr>')


def omnibus_table(rows: List[dict], with_item: bool = False, show_leader: bool = True, stat_name: str = "Statistic") -> str:
    headers = ([th("Dataset / item")] if with_item else []) + [
        th("Measure"), th("GT", "c"), th("Printed", "n"), th("Published-equivalent", "n"), th("HEAD", "n"),
        th("All fixes", "n"), th("Change", "n"), th("Effect size", "n"), th("Cohen category", "c"),
    ] + ([th("Top-ranked", "c")] if show_leader else []) + [th("Flags", "c")]
    body = [omnibus_row_html(r, with_item, show_leader) for r in rows]
    return table(headers, body)


def effect_chart(rows: List[dict], with_dataset: bool = False) -> str:
    """ Dumbbell of the effect sizes of one item's rows (all rows share one effect-size family). """
    kind = next((r["arms"]["pub"]["effect_kind"] for r in rows if r["arms"].get("pub")), None)
    if kind is None:
        return ""
    spec = {"W": (0.0, 1.0, [0, 0.25, 0.5, 0.75, 1.0], [0.1, 0.3, 0.5], ["S", "M", "L"]),
            "eta2": (0.0, 0.9, [0, 0.2, 0.4, 0.6, 0.8], [0.01, 0.06, 0.14], ["S", "M", "L"]),
            "r": (-1.0, 1.0, [-1, -0.5, 0, 0.5, 1], [0.1, 0.3, 0.5], ["S", "M", "L"])}[kind]
    data = []
    for r in rows:
        a = r["arms"]
        prefix = ("Lund " if r["dataset"] == "lund2013" else "HFC ") if with_dataset else ""
        data.append({"label": f'{prefix}{r["measure"]} ({r["gt"]})', "pub": a["pub"]["effect"] if a.get("pub") else None,
                     "head": a["head"]["effect"] if a.get("head") else None,
                     "new": a["new"]["effect"] if a.get("new") else None})
    return dumbbell(data, spec[0], spec[1], spec[2], spec[3], spec[4], label_w=290, row_h=20) + \
        f'<p class="note">{EFFECT_LABEL[kind]}; dashed lines mark Cohen\'s small (S), medium (M) and large (L) benchmarks.</p>'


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

        def cell(text: str, key: str) -> str:
            if key in mism:
                return '<td class="n"><span class="new"><b>' + text + '</b></span></td>'
            return '<td class="n">' + text + '</td>'

        notes = "; ".join(f'{k}: {fnum(v["regenerated"], 2)} vs printed {fnum(v["printed"], 2)}' for k, v in mism.items())
        note_html = ('<small style="white-space:normal">' + esc(notes) + '</small>') if notes else ""
        zero = r["max_abs_diff_shipped_vs_corrected"] == 0
        cells = (
            f'<td>{stim_names[r["stimulus"]]}</td><td class="c"><span class="gt">{esc(r["annotator"])}</span></td>'
            f'<td class="n">{int(reg["samples"]):,}</td>' + cell(f'{int(ev["n_events"]):,}', "events")
            + "".join(cell(fnum(v, 1), f"%labels {n}") for v, n in zip(reg["pct_labels"], ("U/I", "FIX", "SAC", "PSO", "SP", "BLI")))
            + "".join(cell(fnum(v, 1), f"%events {n}") for v, n in zip(ev["pct_events"], ("FIX", "SAC", "PSO", "SP", "BLI")))
            + '<td class="c">' + (chip("0", "ok") if zero else chip(fnum(r["max_abs_diff_shipped_vs_corrected"], 3), "bad")) + '</td>'
            + '<td>' + (chip("reproduced", "ok") if r["matches_published"] else chip("differs", "warn")) + note_html + '</td>'
        )
        rows.append("<tr>" + cells + "</tr>")
    group = ('<tr class="grp"><th colspan="4"></th><th class="c" colspan="6">% of samples by label</th>'
             '<th class="c" colspan="5">% of events by label</th><th colspan="2"></th></tr>')
    headers = [th("Stimulus"), th("Ann.", "c"), th("Samples", "n"), th("Events", "n")] +         [th(n, "n") for n in ("U/I", "FIX", "SAC", "PSO", "SP", "BLI", "FIX", "SAC", "PSO", "SP", "BLI")] +         [th("Shipped vs corrected events, max diff", "c"), th("Printed Table 2 row")]
    return (
        '<h3>Raw annotation statistics<span class="ref">Table 2</span></h3>'
        '<p class="note">Regenerated from the raw annotations by the same code as <code>label_distribution.ipynb</code>, once '
        'with the shipped event constructor and once with the C-1-corrected one. No detector is involved, and C-1 only '
        'changes derived velocity values, so both must agree exactly. They do (next to last column). Cells in bold orange are '
        'regenerated values that fall outside the printed one-decimal rounding.</p>'
        + table(headers, rows, group_row=group)
    )


def section_table3(lund: dict) -> str:
    t3 = lund["table3"]
    rows = []
    names = {"duration": "Duration", "dispersion": "Dispersion", "peak_velocity": "Peak velocity",
             "min_velocity": "Minimum velocity"}
    for c in t3["published_cells"]:
        changed = abs(c["delta_pp"]) > 0.005
        rows.append(
            f'<tr><td>{"PSO" if c["event"] == "pso" else esc(c["event"].title())}</td><td>{names[c["criterion"]]}</td>'
            f'<td class="n">{fnum(c["published"], 2)}</td>'
            f'<td class="n"><span class="pub">{fnum(c["shipped"], 2)}</span>'
            f'<small>{chip("reproduced", "ok") if c["reproduces_printed"] else chip("differs", "warn")}</small></td>'
            f'<td class="n"><span class="new">{fnum(c["corrected"], 2)}</span></td>'
            f'<td class="n">{fnum(c["delta_pp"], 2, True) if changed else "0.00"}</td>'
            f'<td class="n">{fnum(c["h"], 3, True)}<small>{esc(c["category"])}</small></td></tr>'
        )
    stmts = []
    for s in t3["text_statements"]:
        moved = abs(s["corrected"] - s["shipped"]) > 0.005
        stmts.append(
            f'<tr><td>{esc(s["statement"])}</td><td class="n">{fnum(s["shipped"], 2)}%</td>'
            f'<td class="n">{fnum(s["corrected"], 2)}%</td>'
            f'<td class="c">{chip("unchanged", "") if not moved else chip("changed", "warn")}</td></tr>'
        )
    return (
        '<h3>Threshold coverage<span class="ref">Table 3</span></h3>'
        '<p class="note">Share of the raters\' own events (RA and MN pooled, image trials) that satisfy each default '
        'threshold. Only the velocity cells depend on an implementation detail that C-1 changes (the wrong '
        'angular-velocity transform in <code>Event.velocities()</code>); every other cell is identical before and '
        'after. Percentage-point change and Cohen\'s h between the two rates are shown.</p>'
        + table([th("Event"), th("Criterion"), th("Printed", "n"), th("Re-run, shipped", "n"), th("C-1 corrected", "n"),
                 th("Change, pp", "n"), th("Cohen's h", "n")], rows)
        + '<h4 class="sub">Percentages quoted in the Methods text next to Table 3</h4>'
        + table([th("Statement"), th("Shipped", "n"), th("C-1 corrected", "n"), th("", "c")], stmts)
    )


def section_fig1(lund: dict) -> str:
    out = ['<h3>Event feature distributions<span class="ref">Fig. 1</span></h3>',
           '<p class="note">Number of events, median duration and median amplitude per labeler, image trials, outlier events '
           'excluded exactly as the figure does. The figure has no numbers in the article, so this is the only view of it. '
           'C-1 cannot change which events are plotted: <code>analysis/utils.py</code> disables the velocity and '
           'acceleration outlier bounds for every analysis script. Cohen\'s d compares the pooled event-level duration or '
           'amplitude distributions between the two arms.</p>']
    f1 = lund["fig1"]
    for event in ("fixation", "saccade"):
        block = f1[event]
        rows = []
        for h, v in block["humans"].items():
            rows.append(
                f'<tr class="human"><td>Annotator {esc(h)}</td><td class="n" colspan="3">{v["n"]}</td><td class="n">-</td>'
                f'<td class="n">{fnum(np.median(v["duration"]), 0)}</td><td class="n">{fnum(np.median(v["amplitude"]), 2)}</td></tr>')
        for det in DETECTOR_ORDER:
            arms = block["detectors"][det]
            pub, head, new, ch = arms.get("pub"), arms.get("head"), arms.get("new"), arms.get("change")
            if not (pub and new):
                continue
            rows.append(
                f'<tr class="sep"><td>{DETECTOR_NAMES[det]}</td>'
                f'<td class="n"><span class="pub">{pub["n"]}</span></td><td class="n"><span class="head">{head["n"]}</span></td>'
                f'<td class="n"><span class="new">{new["n"]}</span></td><td class="n">{fnum(ch["n_change_pct"], 1, True)}%</td>'
                f'<td class="n">{pair(fnum(np.median(pub["duration"]), 0), fnum(np.median(new["duration"]), 0))}'
                f'<small>d {fnum(ch["duration_d"], 2, True)}, {esc(ch["duration_category"] or "")}</small></td>'
                f'<td class="n">{pair(fnum(np.median(pub["amplitude"]), 2), fnum(np.median(new["amplitude"]), 2))}'
                f'<small>d {fnum(ch["amplitude_d"], 2, True)}, {esc(ch["amplitude_category"] or "")}</small></td></tr>')
        headers = [th("Labeler"), th("Events, published-eq.", "n"), th("Events, HEAD", "n"), th("Events, all fixes", "n"),
                   th("Change", "n"), th("Median duration, ms", "n"), th("Median amplitude, deg", "n")]
        out.append(f'<h4 class="sub">{event.title()}s</h4>' + table(headers, rows))
    return "".join(out)


########################################################################################################################
# omnibus sections
########################################################################################################################

def rows_of(bundle: dict, item: str) -> List[dict]:
    return [r for r in bundle["omnibus"] if r["item"] == item]


def item_block(title: str, ref: str, note: str, rows: List[dict], show_leader: bool = True) -> str:
    return (f'<h3>{title}<span class="ref">{ref}</span></h3><p class="note">{note}</p>'
            + omnibus_table(rows, show_leader=show_leader) + effect_chart(rows))


def alignment_tables(bundle: dict, item: str, events: List[str], dataset_note: str) -> str:
    cells = [c for c in bundle["alignment_cells"] if c["item"] == item]
    gts = sorted({c["gt"] for c in cells}, key=["RA", "MN"].index)
    scale = {"hit": 8.0, "RTO": 0.8, "RTD": 0.6}
    out = [ARM_LEGEND]
    for gt in gts:
        by = {(c["event"], c["channel"], c["detector"]): c for c in cells if c["gt"] == gt}
        other = "MN" if gt == "RA" else "RA"
        groups = [(e, ch) for e in events for ch in ("onset", "offset")]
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
                for metric, digits, sc, mult in (("hit_rate", 1, scale["hit"], 100), ("RTO", 2, scale["RTO"], 1),
                                                 ("RTD", 2, scale["RTD"], 1)):
                    if not a:
                        tds.append('<td class="n">n/a</td>')
                    elif is_human or not n:
                        tds.append(f'<td class="n"><span class="pub">{fnum(a[metric] * mult, digits)}</span></td>')
                    else:
                        va, vn = a[metric] * mult, n[metric] * mult
                        strength = min(1.0, abs(vn - va) / sc) * 42
                        style = f' style="background:color-mix(in srgb, var(--new) {strength:.0f}%, transparent)"' if strength > 2 else ""
                        tds.append(f'<td class="n"{style}>{pair(fnum(va, digits), fnum(vn, digits))}</td>')
            rows.append(f'<tr class="{"human sep" if is_human else ""}">' + "".join(tds) + "</tr>")
        out.append(table(headers, rows, group_row=group_row))
    out.append(f'<p class="note">{dataset_note} Cell shading scales with the size of the change (full tint at 8 pp for '
               'hit rate, 0.8 samples for RTO, 0.6 samples for RTD). RTO and RTD are in samples.</p>')
    meaningful = [c for c in cells if c.get("meaningful")]
    biggest = sorted([c for c in cells if c["arms"].get("pub") and c["arms"].get("new") and c["detector"] not in ("RA", "MN")],
                     key=lambda c: -abs(c["arms"]["new"]["hit_rate"] - c["arms"]["pub"]["hit_rate"]))[:5]
    lines = "".join(
        f'<li>{DETECTOR_NAMES[c["detector"]]}, {c["event"]} {c["channel"]}, GT {c["gt"]}: hit rate '
        f'{fnum(100 * c["arms"]["pub"]["hit_rate"], 1)}% {arrow()} {fnum(100 * c["arms"]["new"]["hit_rate"], 1)}% '
        f'({fnum(100 * (c["arms"]["new"]["hit_rate"] - c["arms"]["pub"]["hit_rate"]), 1, True)} pp; Cohen\'s h '
        f'{fnum(c["change"]["hit_rate_h"], 2, True)}, {esc(c["change"]["hit_rate_category"])})</li>' for c in biggest)
    mlines = "".join(
        f'<li>{DETECTOR_NAMES[c["detector"]]}, {c["event"]} {c["channel"]}, GT {c["gt"]}: RTO '
        f'{fnum(c["arms"]["pub"]["RTO"], 2)} {arrow()} {fnum(c["arms"]["new"]["RTO"], 2)} samples (Cohen\'s d '
        f'{fnum(c["change"]["RTO_d"], 2, True)}, {esc(c["change"]["RTO_category"])})</li>'
        for c in sorted(meaningful, key=lambda c: -abs(c["change"]["RTO_d"])))
    out.append('<h4 class="sub">Largest raw hit-rate changes</h4><ul class="findings">' + lines + '</ul>')
    out.append(f'<h4 class="sub">Cells that reach Cohen\'s "small" or larger (|h| or |d| at least 0.2), or flip the sign of RTO at printed precision</h4>'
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
    head_checked = [c for c in checks if c.get("head_exact_ok") is not None]
    head_bad_cells = [c for c in head_checked if not c["head_exact_ok"]]
    head_bad = len(head_bad_cells)
    head_d10 = sum(1 for c in head_bad_cells if c["exact_ok"])        # HEAD misses that the published-equivalent arm gets right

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

    return f"""
<section id="repro"><h2>Does the "old" arm reproduce the article?</h2>
<p class="lede">A before/after comparison is only as good as its "before". The published-equivalent arm is HEAD's code with the one
shipped fix that changes labels (D-10) undone, run in the floor-pinned dependency set. It is checked against two references:
the value printed in the article (to its printed precision) and the exact output the authors committed in their own notebooks.</p>
<dl class="facts">
  <div><dt>Against the authors' committed output</dt><dd>{e_ok}/{len(exact)}<small>exact to the recorded precision</small></dd></div>
  <div><dt>Against the printed article</dt><dd>{p_ok}/{len(printed)}<small>to the printed precision</small></dd></div>
  <div><dt>Deterministic detectors</dt><dd>{det_ok}/{det_n}<small>I-VT, I-VVT, I-DT, I-DVT, Engbert alignment cells exact</small></dd></div>
  <div><dt>HEAD against the committed output</dt><dd>{len(head_checked) - head_bad}/{len(head_checked)}<small>alignment cells; {head_d10} of the {head_bad} misses are I-DT/I-DVT (D-10)</small></dd></div>
</dl>
<div class="callout"><p><b>Where the released code and the printed article part ways, the released code is the reference.</b>
The published-equivalent arm equals the authors' committed notebook output except for {adaptive_bad} NH and REMoDNaV saccade-boundary cells and
a few Kruskal-Wallis values (below), while the printed article differs from that same committed output in the places listed under
"Printed article versus released code". None of those differences involve the fixes, so they are reported, not corrected.</p></div>
{count_table}

<h3>Residual differences from the committed output</h3>
<p class="note">The only entries where the published-equivalent arm is not identical to the authors' committed output. All involve the two
adaptive-threshold detectors on saccade boundaries, consistent with a few boundary samples moving under a different numerical library
stack; they are tiny ({kw_text}).</p>
<ul class="findings">{res_items}</ul>

<h3>Printed article versus released code</h3>
<p class="note">Each item was found by regenerating the number rather than reading it, and is independent of the fixes.</p>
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
<li><b>Table 2.</b> The "All / MN" event count is printed as 6,939; the regenerated total is {all_mn_events:,}, which is also the sum of that
annotator's per-stimulus rows ({" + ".join(f"{n:,}" for n in all_mn_parts)}). Other cells outside printed rounding: {"; ".join(t2_other) or "none"}.
<details><summary>All regenerated cells outside printed rounding</summary><div class="inner"><ul class="findings">{"".join(t2_items)}</ul></div></details></li>
<li><b>Table 4.</b> {len(t4_bad)} of {len(t4_all)} printed cells differ from the re-run ({by_det_text}). The re-run equals the authors' committed
notebook output in {t4_exact_ok} of {len(t4_exact)} cells, so the printed table appears to come from a different run: {nh_text} (for example NH
fixation onset, GT RA: printed 75.0%, committed and re-run 69.8%), I-DT and I-DVT differ by a few tenths, Engbert in two cells by a tenth of a hit-rate point, one I-VT RTO is printed with the
opposite sign, and the second annotator's fixation-offset hit rate for GT RA is printed as 95.2% where the output says 98.2%.
<details><summary>All {len(t4_bad)} cells</summary><div class="inner">{cells_table(t4_bad)}</div></details></li>
<li><b>Appendix J1, Table 28.</b> RTO is listed without sign (absolute values), unlike Table 4. Comparing absolute values,
{len(t28_bad)} of {len(t28_all)} cells still differ from the re-run ({by_det28_text}), again equal to the committed output: I-DT and I-DVT by a few tenths, NH for GT MN by 0.1 in RTO, and
REMoDNaV for GT MN (printed hit rates 81.1% and 71.5%; output 82.5% and 74.0%).
<details><summary>All {len(t28_bad)} cells</summary><div class="inner">{cells_table(t28_bad)}</div></details></li>
<li><b>HFC results text.</b> "82% and 84% of samples ... 753 and 750 distinct fixation events" mixes two scopes: the percentages are
the 10 free-viewing recordings, while 753 and 750 are the fixation counts over all 70 HFC recordings. The free-viewing subset itself has 416
and 411 fixation events (the same GT counts Table 28's source output uses).</li></ul>
{ann_table}
<ul class="findings">
<li><b>Post-hoc naming.</b> The article and supplement describe the post-hoc test after each Friedman test as Tukey HSD. Every notebook
under <code>analysis/</code> calls <code>scikit_posthocs.posthoc_nemenyi</code> (Nemenyi's test) and only prints the label
"Tukey-HSD post-hoc test results". Pairwise post-hoc cells are outside this report's scope, so nothing here is affected.</li></ul>
</section>"""


########################################################################################################################
# summary
########################################################################################################################

def section_summary(bundles: Dict[str, dict], commit: str) -> str:
    lund, hfc = bundles["lund2013"], bundles["hfc"]
    rows = lund["omnibus"] + hfc["omnibus"]
    comparable = [r for r in rows if r["arms"].get("pub") and r["arms"].get("new")]
    n_tests = len(comparable)
    flips = [r for r in comparable if r["flags"]["sig_flip"]]
    shifts = [r for r in comparable if r["flags"]["category_shift"]]
    signs = [r for r in comparable if r["flags"]["sign_change"]]
    friedman = [r for r in comparable if r["test"] == "Friedman"]
    leader_changes = [r for r in friedman if leader_of(r["arms"]["pub"]) != leader_of(r["arms"]["new"])]
    bottom_changes = [r for r in friedman if bottom_of(r["arms"]["pub"]) != bottom_of(r["arms"]["new"])]

    def top2(res: dict) -> set:
        return {rc.canon(k) for k in sorted(res["mean_ranks"], key=res["mean_ranks"].get, reverse=True)[:2]}

    def ranking_text(dataset: str) -> str:
        ds_rows = [r for r in friedman if r["dataset"] == dataset]
        changed = [r for r in ds_rows if leader_of(r["arms"]["pub"]) != leader_of(r["arms"]["new"])]
        if not changed:
            return f"{DATASET_LABEL[dataset]}: none of {len(ds_rows)} Friedman tests changes its top-ranked detector."
        pairs = Counter((det_name(leader_of(r["arms"]["pub"])), det_name(leader_of(r["arms"]["new"]))) for r in changed)
        pair_text = ", ".join(f"{a} to {b} in {n}" for (a, b), n in pairs.most_common())
        kept = all(top2(r["arms"]["pub"]) == top2(r["arms"]["new"]) for r in changed)
        return (f"{DATASET_LABEL[dataset]}: {len(changed)} of {len(ds_rows)} Friedman tests change their top-ranked detector ({pair_text})"
                + ("; in every one the same two detectors stay first and second and only their order reverses." if kept else "."))

    lund_ranking, hfc_ranking = ranking_text("lund2013"), ranking_text("hfc")
    hfc_changed = [r for r in leader_changes if r["dataset"] == "hfc"]
    hfc_engbert_lost = [r for r in hfc_changed if leader_of(r["arms"]["pub"]) == "engbert"]
    hfc_friedman_n = sum(1 for r in friedman if r["dataset"] == "hfc")
    max_p = max(res["p"] for r in comparable for res in r["arms"].values())
    cats = Counter(r["arms"]["pub"]["category"] for r in comparable)
    cells = [c for c in lund["alignment_cells"] + hfc["alignment_cells"]
             if c.get("change") and c["detector"] not in ("RA", "MN")]
    meaningful_cells = [c for c in cells if c.get("meaningful")]
    hit_h_reached = [c for c in cells if c["change"]["hit_rate_category"] not in (None, "negligible")]
    biggest_hit = max(cells, key=lambda c: abs(c["arms"]["new"]["hit_rate"] - c["arms"]["pub"]["hit_rate"]))
    dhit = 100 * (biggest_hit["arms"]["new"]["hit_rate"] - biggest_hit["arms"]["pub"]["hit_rate"])

    def hit_range(dataset: str, det: str) -> str:
        deltas = [100 * (c["arms"]["new"]["hit_rate"] - c["arms"]["pub"]["hit_rate"])
                  for c in cells if c["dataset"] == dataset and c["detector"] == det]
        return f"{fnum(min(deltas), 1, True)} to {fnum(max(deltas), 1, True)} pp" if deltas else "n/a"

    eng_rto = [abs(c["arms"]["new"]["RTO"] - c["arms"]["pub"]["RTO"]) for c in cells if c["detector"] == "engbert"]
    biggest_q = max((r for r in comparable if r["test"] != "Wilcoxon signed-rank"),
                    key=lambda r: abs(r["arms"]["new"]["stat"] - r["arms"]["pub"]["stat"]))
    dq = biggest_q["arms"]["new"]["stat"] - biggest_q["arms"]["pub"]["stat"]
    biggest_eff = max(comparable, key=lambda r: abs(r["arms"]["new"]["effect"] - r["arms"]["pub"]["effect"]))
    deff = biggest_eff["arms"]["new"]["effect"] - biggest_eff["arms"]["pub"]["effect"]
    t3 = {(c["event"], c["criterion"]): c for c in lund["table3"]["published_cells"]}
    moved3 = [c for c in lund["table3"]["published_cells"] if abs(c["delta_pp"]) > 0.005]
    all_negligible3 = all(c["category"] == "negligible" for c in moved3)
    stm = {s["statement"]: s for s in lund["table3"]["text_statements"]}
    s75 = stm["most (over 75%) saccades have a minimum velocity below 45 deg/s"]
    s28 = stm["28% of fixations exceed 45 deg/s"]
    f1 = lund["fig1"]
    same_counts = [d for d in DETECTOR_ORDER if all(f1[e]["detectors"][d]["change"]["n_change_pct"] == 0 for e in ("fixation", "saccade"))]
    same_counts_shift = max((abs(f1[e]["detectors"][d]["change"][f"{feat}_d"]) for d in same_counts for e in ("fixation", "saccade")
                             for feat in ("duration", "amplitude")), default=0.0)
    nh_amp = f1["saccade"]["detectors"]["nh"]
    nh_amp_pub, nh_amp_new = float(np.median(nh_amp["pub"]["amplitude"])), float(np.median(nh_amp["new"]["amplitude"]))
    nh_counts = {e: f1[e]["detectors"]["nh"]["change"]["n_change_pct"] for e in ("fixation", "saccade")}
    eng_sac = f1["saccade"]["detectors"]["engbert"]["change"]["n_change_pct"]
    checks = lund["checks"] + hfc["checks"]
    head_checked = [c for c in checks if c.get("head_exact_ok") is not None]
    head_bad_cells = [c for c in head_checked if not c["head_exact_ok"]]
    head_bad = len(head_bad_cells)
    head_only_bad = [c for c in head_bad_cells if c["exact_ok"]]       # HEAD misses that the published-equivalent arm gets right
    head_only_text = ", ".join(sorted({DETECTOR_NAMES.get(c["measure"].split()[0], c["measure"].split()[0]) for c in head_only_bad}))
    n_lund = sum(1 for r in comparable if r["dataset"] == "lund2013")
    n_hfc = n_tests - n_lund

    def leader_line(r: dict) -> str:
        return (f'{esc(r["item"])}, {esc(r["measure"])}, GT {r["gt"]}: {det_name(leader_of(r["arms"]["pub"]))} '
                f'{arrow()} {det_name(leader_of(r["arms"]["new"]))}')

    ledger = sorted(comparable, key=lambda r: -abs(r["arms"]["new"]["effect"] - r["arms"]["pub"]["effect"]))
    none_changed = not (flips or shifts or signs)
    verdict = ("No omnibus test changed significance, effect-size category or direction." if none_changed else
               f"{len(flips)} significance flips, {len(shifts)} category shifts and {len(signs)} direction changes across {n_tests} omnibus tests.")
    cat_text = ", ".join(f"{n} {c}" for c, n in sorted(cats.items(), key=lambda kv: -CATEGORY_RANK[kv[0]]))
    fixmap = [
        ("I-VT", "D-29", "Velocity thresholds were converted from deg/s to px/s with the nonlinear spatial-extent transform, so the 45 deg/s threshold ended about 5.5% too high at Lund2013 geometry.", "all I-VT rows"),
        ("I-VVT", "D-29", "Same conversion error in both the saccade (45) and smooth-pursuit (26) thresholds.", "all I-VVT rows"),
        ("I-DT", "D-10 (HEAD only)", "Trailing samples of a trial were left unlabeled. Already shipped, so the merged arm equals HEAD; it only separates the published-equivalent arm from HEAD.", "I-DT and I-DVT rows"),
        ("I-DVT", "D-11, D-29 (+ D-10)", "Smooth-pursuit catch-all also swallowed NaN-velocity samples (D-11); its I-VT half uses the corrected threshold (D-29).", "all I-DVT rows"),
        ("Engbert", "D-16", "Axial velocity estimator deviated from Engbert and Kliegl's formula (different span and normaliser).", "all Engbert rows"),
        ("NH", "D-2, D-5, D-6, D-7, D-8", "Peak-threshold seeding used argmin instead of argmax (D-2); saccade and PSO spans overwrote blink labels (D-5); plus low-rate window, empty-slice and unbounded onset-search fixes (D-6, D-7, D-8).", "all NH rows"),
        ("REMoDNaV", "D-5, D-24", "Spans overwrote blink labels (D-5); label spans were written inclusively so consecutive events overlapped by a sample (D-24).", "all REMoDNaV rows"),
        ("Event class", "C-1", "Event.velocities() and accelerations() used a nonlinear transform that saturates near 180 deg/s.", "Table 3 only (Fig. 1 and Table 2 are unaffected)"),
    ]
    fix_rows = "".join(f'<tr><td>{a}</td><td class="mono">{b}</td><td>{c}</td><td>{d}</td></tr>' for a, b, c, d in fixmap)
    lund_lines = "; ".join(leader_line(r) for r in leader_changes if r["dataset"] == "lund2013")
    fig1_unchanged = (f"{', '.join(DETECTOR_NAMES[d] for d in same_counts)} keep identical event counts (their duration and amplitude distributions "
                      f"shift by less than {max(0.01, round(same_counts_shift + 0.005, 2)):.2f} SD)") if same_counts else "no detector keeps identical event counts"
    moved3_text = "; ".join(
        f'{c["event"]} {c["criterion"].replace("_", " ")} coverage {fnum(c["shipped"], 2)}% {arrow()} {fnum(c["corrected"], 2)}%' for c in moved3)
    ctx_a = (f"Every omnibus p-value in every arm is below {max_p:.1e}." if max_p < 0.001 else
             f"The largest omnibus p-value in any arm is {max_p:.3g}.")

    return f"""
<section id="summary"><h2>What changed</h2>
<p class="lede">Every in-scope result of the article was recomputed by the article's own analysis code, once with the detectors as published
and once with all still-deferred fixes merged. This section lists what moved; the sections after it show each result side by side.</p>
<dl class="facts">
  <div><dt>Omnibus tests compared</dt><dd>{n_tests}<small>{n_lund} Lund2013 image, {n_hfc} HFC image</small></dd></div>
  <div><dt>Significance flips</dt><dd>{len(flips)}<small>crossing p = 0.05</small></dd></div>
  <div><dt>Cohen category shifts</dt><dd>{len(shifts)}<small>Kendall's W, eta squared, rank-biserial r</small></dd></div>
  <div><dt>Direction changes</dt><dd>{len(signs)}<small>sign of the onset-offset effect</small></dd></div>
  <div><dt>Top-ranked detector changed</dt><dd>{len(leader_changes)}<small>of {len(friedman)} Friedman tests, by mean rank</small></dd></div>
  <div><dt>Matching cells at Cohen "small" or larger</dt><dd>{len(meaningful_cells)}<small>of {len(cells)} detector cells in Table 4 and Table 28</small></dd></div>
</dl>
<div class="callout {"ok" if none_changed else "warn"}"><p><b>{verdict}</b> {ctx_a} Effect sizes sit in the same Cohen band before and after ({cat_text}).</p></div>
<div class="callout warn"><p><b>What does move is who ranks first.</b> {len(leader_changes)} of {len(friedman)} Friedman tests change their top-ranked detector by mean rank, {len(hfc_engbert_lost)} of them on HFC where NH overtakes Engbert (descriptive; not a significance result).</p></div>

<h3>Findings</h3>
<ul class="findings">
<li><b>Omnibus statistics move, conclusions do not.</b> The largest change in a test statistic is {esc(biggest_q["item"])}, {esc(biggest_q["measure"])}, GT {biggest_q["gt"]}:
{fnum(biggest_q["arms"]["pub"]["stat"], 1)} {arrow()} {fnum(biggest_q["arms"]["new"]["stat"], 1)} ({fnum(dq, 1, True)}); the largest change in an effect size is {fnum(deff, 3, True)}
({DATASET_LABEL[biggest_eff["dataset"]]}, {esc(biggest_eff["measure"])}, GT {biggest_eff["gt"]}, {EFFECT_LABEL[biggest_eff["arms"]["pub"]["effect_kind"]]}).</li>
<li><b>Ranking (mean ranks, descriptive).</b> {lund_ranking} {("(" + lund_lines + ")") if lund_lines else ""} On the article's claim that saccade onsets are best identified by REMoDNaV and Engbert, both stay first and second on Lund2013.
{hfc_ranking} The article says Engbert "consistently matched or outperformed all other detectors in both datasets"; on HFC, NH now has the higher mean rank than Engbert in {len(hfc_engbert_lost)} of {hfc_friedman_n} Friedman tests. Mean ranks say which detector scored higher more often, not whether the difference is significant: that is a pairwise question this report does not evaluate.
The lowest-ranked detector changes in {len(bottom_changes)} of {len(friedman)} tests.</li>
<li><b>Event matching (Table 4, Table 28).</b> {len(meaningful_cells)} of {len(cells)} detector cells reach Cohen's "small" or larger, {len(hit_h_reached)} of them on hit rate. The largest raw change is
{DETECTOR_NAMES[biggest_hit["detector"]]}, {biggest_hit["event"]} {biggest_hit["channel"]}, GT {biggest_hit["gt"]} ({DATASET_LABEL[biggest_hit["dataset"]]}): hit rate {fnum(dhit, 1, True)} pp. NH's hit rate moves by
{hit_range("lund2013", "nh")} on Lund2013 and {hit_range("hfc", "nh")} on HFC, and Engbert's RTO by up to {fnum(max(eng_rto), 2)} samples.</li>
<li><b>Table 3 and C-1.</b> {len(moved3)} velocity cells move: {moved3_text}. {"All are negligible by Cohen's h, but" if all_negligible3 else "Some are beyond negligible by Cohen's h, and"} two sentences in the Methods text
would no longer be true as written: "most (over 75%) [saccades] have a minimum velocity below" 45 deg/s becomes {fnum(s75["corrected"], 1)}%, and "28% of fixations exceed" it becomes {fnum(s28["corrected"], 1)}%.</li>
<li><b>Fig. 1.</b> Detector event counts and amplitude distributions shift (NH saccades: median amplitude {fnum(nh_amp_pub, 2)} {arrow()} {fnum(nh_amp_new, 2)} deg; event counts {fnum(nh_counts["fixation"], 1, True)}% for NH fixations,
{fnum(nh_counts["saccade"], 1, True)}% for NH saccades, {fnum(eng_sac, 1, True)}% for Engbert saccades); {fig1_unchanged}.</li>
<li><b>Untouched by the fixes.</b> Table 2 (raw annotations, identical with either event constructor) and the HFC annotation statistics. I-DT differs from the published-equivalent arm only through D-10, which HEAD already ships.</li>
<li><b>The "before" is not exactly what HEAD produces.</b> HEAD already ships D-10, so re-running the article with today's <code>peyes</code> gives slightly different I-DT and I-DVT numbers than the article
({len(head_only_bad)} alignment cells that the published-equivalent arm reproduces exactly differ under HEAD, all {head_only_text or "none"}). Comparisons here use the published-equivalent arm as "before" and show HEAD as a middle column.</li>
</ul>

<h3>Effect sizes before and after, all omnibus tests</h3>
{ARM_LEGEND}
<h4 class="sub">Friedman tests, Kendall's W</h4>{effect_chart([r for r in comparable if r["test"] == "Friedman"], with_dataset=True)}
<h4 class="sub">Kruskal-Wallis tests, eta squared</h4>{effect_chart([r for r in comparable if r["test"] == "Kruskal-Wallis"], with_dataset=True)}
<h4 class="sub">Onset versus offset, Wilcoxon signed-rank r</h4>{effect_chart([r for r in comparable if r["test"] == "Wilcoxon signed-rank"], with_dataset=True)}

<h4 class="sub">The eight largest effect-size changes</h4>
{omnibus_table(ledger[:8], with_item=True)}

<details><summary>Full ledger: all {n_tests} omnibus comparisons, largest effect-size change first</summary><div class="inner">
{omnibus_table(ledger, with_item=True)}</div></details>

<h3>Which fix reaches which result</h3>
<div class="tablewrap"><table><thead><tr>{th("Detector")}{th("Fixes merged")}{th("What was wrong")}{th("Results it can move")}</tr></thead><tbody>{fix_rows}</tbody></table></div>

<h3>Scope and limits</h3>
<ul class="findings">
<li><b>Omnibus tests only.</b> The Friedman, Kruskal-Wallis and Wilcoxon tests were compared. The individual pairwise post-hoc cells (Appendices D3 to H4, I3 to I6, K4, K5, roughly 500 significance markers) were not, and they are the most likely place for a significance flip to appear; that is a natural follow-up.</li>
<li><b>Appendix M</b> (the modified-REMoDNaV error analysis) and the 500 Hz-only robustness repetitions in the notebooks are not reproduced.</li>
<li><b>The merged detectors are diagnostic.</b> They live in <code>analysis/</code> and are not part of the released package; nothing here decides which fixes ship.</li>
<li><b>Effect-size benchmarks are conventions,</b> not properties of the data: with 7 groups and 10 to 20 recordings, every Friedman test is in the top band both before and after, so category shifts are rare by construction. The change columns show the underlying numbers.</li>
<li>Reproduced at <code>{esc(commit)}</code>. Pipelines ran under numpy 1.26.4, pandas 2.2.3, scipy 1.11.4 (the repository's floor pins); statistics were extracted with scipy 1.18.1, because the article's own statistics helpers need <code>nan_policy</code> support that 1.11.4 lacks.</li>
</ul>
</section>"""


########################################################################################################################
# assembly
########################################################################################################################

def build(bundles: Dict[str, dict], commit: str) -> str:
    lund, hfc = bundles["lund2013"], bundles["hfc"]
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
{alignment_tables(lund, "Table 4", ["fixation", "saccade"], "Each cell reads published-equivalent, then all fixes merged.")}</div>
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
<div id="h-text"><h3>Annotation statistics<span class="ref">Results text</span></h3>
<p class="note">Raw-annotation numbers; no fix can change them. RA: {fnum(ann["RA"]["scopes"]["free_viewing"]["pct_fixation"], 2)}% fixation samples and {ann["RA"]["scopes"]["free_viewing"]["fixation_events"]} fixation events in the 10 recordings; MN: {fnum(ann["MN"]["scopes"]["free_viewing"]["pct_fixation"], 2)}% and {ann["MN"]["scopes"]["free_viewing"]["fixation_events"]}. The printed event counts (753, 750) belong to all 70 HFC recordings; see the reproduction section.</p></div>
<div id="i2">{item_block("Sample-level agreement and fixation sensitivity", "Appendix I2 (Table 23)",
        "Friedman tests on per-recording kappa, MCC, 1-NLD and fixation d' / f1.", rows_of(hfc, "Appendix I2 (Table 23)"))}</div>
<div id="j1">{item_block("Fixation temporal alignment", "Appendix J1 (Table 28)",
        "The article prints only the alignment table; the notebook also runs Kruskal-Wallis tests on the matched time differences, shown here.",
        rows_of(hfc, "Appendix J1 (Table 28)"), show_leader=False)}
<h4 class="sub">Hit rate, RTO and RTD per detector</h4>
{alignment_tables(hfc, "Appendix J1 (Table 28)", ["fixation"], "Each cell reads published-equivalent, then all fixes merged.")}</div>
<div id="k3">{item_block("Fixation boundary sensitivity", "Appendix K3 (Table 29)",
        "Friedman tests on d' for fixation onsets and offsets at a 5-sample window.", rows_of(hfc, "Appendix K3 (Table 29)"))}</div>
<div id="l">{item_block("Onset versus offset sensitivity", "Appendix L (Table 32, HFC rows)",
        "One-sided Wilcoxon signed-rank on fixation onset minus offset d', pooled across detectors (offset easier).",
        rows_of(hfc, "Appendix L (Table 32, HFC)"), show_leader=False)}</div>
</section>"""

    method = """
<section id="method"><h2>How this was computed</h2>
<dl class="defs">
<dt>Three arms</dt><dd><b>Published-equivalent</b>: I-VT, I-VVT, Engbert, NH and REMoDNaV as <code>peyes</code> builds them, plus I-DT and I-DVT with D-10 undone (verified to change exactly the 250 and 127 trailing samples that D-10's own commit reports on Lund2013). <b>HEAD</b>: <code>peyes.create_detector</code> today. <b>All fixes merged</b>: the diagnostic detectors of the earlier Phase E investigations combined, at the article's hyperparameters, plus corrected event velocities (C-1) wherever they can matter.</dd>
<dt>Pipeline</dt><dd>The article's own <code>analysis/process/full_pipeline.py</code> on the real datasets, all 63 Lund2013 recordings processed and the 20 image recordings analysed, all 70 HFC recordings processed and the 10 free-viewing ones analysed, exactly as the article's run scripts do. The floor-pinned dependency set is needed because NH crashes under current scipy on some recordings.</dd>
<dt>Statistics</dt><dd>The article's own <code>analysis/statistics/</code> functions and notebook cells, unchanged: Friedman (7 detectors, recordings as blocks), Kruskal-Wallis on time differences truncated to 20 samples, one-sided Wilcoxon with the Pratt zero method. Nothing was re-implemented except the effect sizes, which are computed from the same matrices.</dd>
<dt>Effect sizes</dt><dd>Kendall's W = Q / (N (k - 1)) with Cohen's 0.1 / 0.3 / 0.5; eta squared (H) = (H - k + 1) / (n - k) with 0.01 / 0.06 / 0.14; matched-pairs rank-biserial r from the same signed ranks with 0.1 / 0.3 / 0.5; Cohen's h for rate changes and Cohen's d (pooled SD) for RTO changes, both with 0.2 / 0.5 / 0.8.</dd>
<dt>Flags</dt><dd>A <i>significance flip</i> is a change across p = 0.05. A <i>category shift</i> is a change of Cohen band for the effect size. A <i>direction change</i> is a sign change of the onset-offset effect. All are computed published-equivalent to all-fixes-merged.</dd>
<dt>Checks</dt><dd>Kendall's W is computed from the very matrix the article's Friedman function received (its recomputed Q equals the function's Q in every row), the Wilcoxon T+ equals scipy's W in every row, and the published-equivalent arm is compared value by value with both the printed article and the authors' committed notebook output.</dd>
</dl>
</section>"""

    nav = """
<nav class="index" aria-label="Sections">
<p class="brand">pEYES Result Audit<small>Nir and Deouell (2026), before and after the merged fixes</small></p>
<h4>Overview</h4><a href="#summary">What changed</a><a href="#repro">Does the old arm reproduce the article</a><a href="#method">How this was computed</a>
<h4>Lund2013</h4><a href="#t2">Table 2</a><a href="#t3">Table 3</a><a href="#f1">Fig. 1</a><a href="#f2">Fig. 2, Appendix D2</a><a href="#e2">Appendix E2</a><a href="#t4">Table 4, Fig. 3, F2</a><a href="#f45">Fig. 4 and 5, G2, H2</a><a href="#f6">Fig. 6, L3</a>
<h4>HFC</h4><a href="#h-text">Annotation statistics</a><a href="#i2">Appendix I2</a><a href="#j1">Appendix J1</a><a href="#k3">Appendix K3</a><a href="#l">Appendix L</a>
</nav>"""

    header = f"""
<header class="top"><h1>{esc(TITLE)}</h1>
<p>{esc(DESCRIPTION)}</p>
<div class="meta"><span>{datetime.date.today().isoformat()}</span><span>peyes {esc(commit)}</span><span>Lund2013-image and HFC-image</span><span>7 detectors, 3 arms</span></div></header>"""

    return (f"<title>{esc(TITLE)}</title>{FONTS_LINK}<style>{CSS}</style>"
            f'<div class="shell">{nav}<main>{header}{section_summary(bundles, commit)}{lund_sections}{hfc_sections}'
            f'{section_reproduction(bundles)}{method}<footer>Generated by analysis/_phase_e/article_reproduction/build_report.py from the two report bundles.</footer></main></div>')


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001 - metadata only
        return "unknown"


def main():
    out_path = sys.argv[1]
    page = build(load_bundles(), git_commit()).encode("ascii", "xmlcharrefreplace").decode("ascii")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"wrote {out_path} ({len(page) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
