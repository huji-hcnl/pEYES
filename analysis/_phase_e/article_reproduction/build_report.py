"""
Builds the HTML report comparing every in-scope published result of Nir & Deouell (2026) before and after the
merged Phase E fixes, from the two bundles lund2013_report_data.py / hfc_report_data.py wrote, plus the post-hoc
pairwise analysis report_posthoc.py computes from them. Two arms are compared throughout: the published code, re-run
("published"), and pEYES v1.0, the released package ("v1.0"). One self-contained page:
inline CSS, inline SVG charts, no scripts.

Run: python -m analysis._phase_e.article_reproduction.build_report <output.html>
(PYTHONPATH at this worktree, PEYES_ANALYSIS_BASE_DIR at the base directory holding the pipeline caches.)
"""
import datetime
import math
import os
import pickle
import subprocess
import sys
from collections import Counter, defaultdict
from typing import Dict, List, Optional

import numpy as np

from analysis._phase_e.article_reproduction import published_provenance as prov
from analysis._phase_e.article_reproduction import report_common as rc
from analysis._phase_e.article_reproduction import report_posthoc as rp
from analysis._phase_e.article_reproduction.lund2013_helpers import PROCESSED_DATA_DIR
from analysis._phase_e.article_reproduction.report_style import (
    ARM_LEGEND, CSS, DATASET_LABEL, DETECTOR_NAMES, FONTS_LINK, arrow, chip, det_name, dumbbell, esc, fnum, fp, pair, table, th,
)

TITLE = "pEYES Result Audit"
DESCRIPTION = ("Every in-scope result of Nir and Deouell (2026) recomputed with the published code and with "
               "pEYES v1.0: significance flips, effect-size changes, post-hoc tests of whether Engbert is really "
               "overtaken, and where the printed article and the released code disagree.")
DETECTOR_ORDER = list(DETECTOR_NAMES)
EFFECT_LABEL = {"W": "Kendall's W", "eta2": "η² (H)", "r": "rank-biserial r"}
CATEGORY_RANK = {"negligible": 0, "small": 1, "medium": 2, "large": 3}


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
            leader_td = f'<td class="c">{chip(leader_label(pub), kind)}{arrow()}{chip(leader_label(new), kind)}</td>'
        else:
            leader_td = '<td class="c">-</td>'
    item_td = ""
    if with_item:
        item_td = f'<td>{DATASET_LABEL[row["dataset"]]}<small>{esc(row["item"])}</small></td>'
    return (f'<tr>{item_td}<td>{esc(row["measure"])}<small>{sub}</small></td>'
            f'<td class="c"><span class="gt">{esc(row["gt"])}</span></td>{printed_td}'
            f'{stat_td(pub, "pub")}{stat_td(new, "new")}'
            f'<td class="n">{fnum(delta, digits, True)}</td>{effect_td}{cat_td}{leader_td}'
            f'<td class="c">{flag_chips(row)}</td></tr>')


def omnibus_table(rows: List[dict], with_item: bool = False, show_leader: bool = True) -> str:
    headers = ([th("Dataset / item")] if with_item else []) + [
        th("Measure"), th("GT", "c"), th("Printed", "n"), th("Published code", "n"), th("pEYES v1.0", "n"),
        th("Change", "n"), th("Effect size", "n"), th("Cohen category", "c"),
    ] + ([th("Top-ranked", "c")] if show_leader else []) + [th("Flags", "c")]
    body = [omnibus_row_html(r, with_item, show_leader) for r in rows]
    return table(headers, body, classes="wrap")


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
    headers = [th("Stimulus"), th("Ann.", "c"), th("Samples", "n"), th("Events", "n")] +         [th(n, "n") for n in ("U/I", "FIX", "SAC", "PSO", "SP", "BLI", "FIX", "SAC", "PSO", "SP", "BLI")] +         [th("Published code vs v1.0 events, max diff", "c"), th("Printed Table 2 row")]
    return (
        '<h3>Raw annotation statistics<span class="ref">Table 2</span></h3>'
        '<p class="note">Regenerated from the raw annotations by the same code as <code>label_distribution.ipynb</code>, once '
        'with the event constructor of the published code and once with the v1.0 one (C-1). No detector is involved, and C-1 only '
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
            f'<td class="n">{printed_precision(c["published"])}</td>'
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
        + table([th("Event"), th("Criterion"), th("Printed", "n"), th("Published code", "n"), th("v1.0 (C-1)", "n"),
                 th("Change, pp", "n"), th("Cohen's h", "n")], rows)
        + '<h4 class="sub">Percentages quoted in the Methods text next to Table 3</h4>'
        + table([th("Statement"), th("Published code", "n"), th("v1.0 (C-1)", "n"), th("", "c")], stmts)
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
                f'<tr class="human"><td>Annotator {esc(h)}</td><td class="n" colspan="2">{v["n"]}</td><td class="n">-</td>'
                f'<td class="n">{fnum(np.median(v["duration"]), 0)}</td><td class="n">{fnum(np.median(v["amplitude"]), 2)}</td></tr>')
        for det in DETECTOR_ORDER:
            arms = block["detectors"][det]
            pub, new, ch = arms.get("pub"), arms.get("new"), arms.get("change")
            if not (pub and new):
                continue
            rows.append(
                f'<tr class="sep"><td>{DETECTOR_NAMES[det]}</td>'
                f'<td class="n"><span class="pub">{pub["n"]}</span></td>'
                f'<td class="n"><span class="new">{new["n"]}</span></td><td class="n">{fnum(ch["n_change_pct"], 1, True)}%</td>'
                f'<td class="n">{pair(fnum(np.median(pub["duration"]), 0), fnum(np.median(new["duration"]), 0))}'
                f'<small>d {fnum(ch["duration_d"], 2, True)}, {esc(ch["duration_category"] or "")}</small></td>'
                f'<td class="n">{pair(fnum(np.median(pub["amplitude"]), 2), fnum(np.median(new["amplitude"]), 2))}'
                f'<small>d {fnum(ch["amplitude_d"], 2, True)}, {esc(ch["amplitude_category"] or "")}</small></td></tr>')
        headers = [th("Labeler"), th("Events, published", "n"), th("Events, v1.0", "n"),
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
    out.append('<h4 class="sub">Cells that reach Cohen\'s "small" or larger (|h| or |d| at least 0.2), or flip the sign of RTO at printed precision</h4>'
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
        out["table1_li"] = (
            f'<li><b>Table 1: the blink mark of I-DT.</b> In the article\'s code I-DT relabeled blink samples: of the {b["blink_samples"]:,} blink samples '
            f'({b["blink_events"]} events) on the 20 image recordings, {idt["still_blink"]} stayed blinks (one event, at the end of a trial), '
            f'{idt["fixation"]:,} became fixation and {idt["saccade"]} saccade, so the mark was true but rested on one event. v1.0 keeps the blink labels (D-30), '
            f'so the same mark is now backed by {b["blink_events"]} events.</li>')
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
    from analysis._phase_e.article_reproduction import comparison_published_crops as crops
    from analysis._phase_e.article_reproduction.lund2013_helpers import FROZEN_P0_DIR
    path = os.path.join(os.environ.get("PEYES_PUBLISHED_CROPS") or os.path.join(os.path.dirname(FROZEN_P0_DIR), "published_crops"), "fig6.png")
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
<p class="lede">A before/after comparison is only as good as its "before". The published arm is the article's code (v0.2.2's code, that is the pre-v1.0 main line without D-10, the one
fix that changed labels in I-DT and I-DVT before v1.0 and landed after the tag), read from frozen caches that were run in the floor-pinned dependency set and verified against
a fresh re-run. It is checked against two references:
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
<p class="note">Each item was found by regenerating the number rather than reading it, and is independent of the fixes. Where the repository's history
shows where a printed value comes from, the cause is given (recorded as A-18 to A-20 in the project's local code review, <code>docs/CODE_REVIEW.md</code>, which is git-ignored and not in the repository).</p>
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
<li><b>Post-hoc test.</b> The article and supplement describe the post-hoc test after each Friedman test as Tukey HSD. The shared helper every notebook goes through
(<code>friedman_nemenyi</code>) calls <code>scikit_posthocs.posthoc_nemenyi</code>, Nemenyi's test for independent groups (a Kruskal-Wallis post-hoc), and the notebooks only print the label
"Tukey-HSD post-hoc test results". Every printed pairwise cell was regenerated: the printed tables come from that call, which is the wrong test for a Friedman design. See
<a href="#posthoc-error">The article's post-hoc test was the wrong one</a>.</li></ul>
</section>"""


########################################################################################################################
# summary
########################################################################################################################

def section_summary(bundles: Dict[str, dict], results: Dict[str, dict], commit: str) -> str:
    lund, hfc = bundles["lund2013"], bundles["hfc"]
    facts = rp.answer_facts(results, bundles)
    claim = rp.claim_counts(results)
    vt = rp.validation_totals(results)
    rows = lund["omnibus"] + hfc["omnibus"]
    comparable = [r for r in rows if r["arms"].get("pub") and r["arms"].get("new")]
    n_tests = len(comparable)
    flips = [r for r in comparable if r["flags"]["sig_flip"]]
    shifts = [r for r in comparable if r["flags"]["category_shift"]]
    signs = [r for r in comparable if r["flags"]["sign_change"]]
    friedman = [r for r in comparable if r["test"] == "Friedman"]
    bottom_changes = [r for r in friedman if bottom_of(r["arms"]["pub"]) != bottom_of(r["arms"]["new"])]
    focus = facts["focus"]
    n_tie_start = sum(1 for r in friedman if leader_of(r["arms"]["pub"]) != leader_of(r["arms"]["new"]) and len(leaders_of(r["arms"]["pub"])) > 1)
    tie_start_text = f"; {n_tie_start} of them start from a published tie for first" if n_tie_start else ""
    n_tie_end = sum(1 for r in friedman if leader_of(r["arms"]["pub"]) == leader_of(r["arms"]["new"])
                    and len(leaders_of(r["arms"]["new"])) > 1 and set(leaders_of(r["arms"]["pub"])) != set(leaders_of(r["arms"]["new"])))
    tie_end_text = f"; {n_tie_end} more end in a tie for first" if n_tie_end else ""
    not_top = [r for r in friedman if r["arms"]["pub"]["category"] != "large" or r["arms"]["new"]["category"] != "large"]
    top_band_text = ("every Friedman test is" if not not_top else
                     "all but " + ("one Friedman test (" if len(not_top) == 1 else f"{len(not_top)} Friedman tests (")
                     + "; ".join(f'{DATASET_LABEL[r["dataset"]]}, {r["measure"]}, GT {r["gt"]}: {r["arms"]["pub"]["category"]} to {r["arms"]["new"]["category"]}' for r in not_top)
                     + ") are")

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
        if not kept:
            tail = "."
        elif n_tie == 0:
            tail = "; in every one the same two detectors stay first and second and only their order reverses."
        else:
            tail = (f"; in every one the same two detectors stay first and second: in {n_rev} their order reverses, "
                    f"in {n_tie} a published tie for first is broken in the new leader's favour.")
        return f"{DATASET_LABEL[dataset]}: {len(changed)} of {len(ds_rows)} Friedman tests change their top-ranked detector ({pair_text})" + tail

    lund_ranking, hfc_ranking = ranking_text("lund2013"), ranking_text("hfc")
    max_p, worst_row, worst_arm = max(((res["p"], r, arm) for r in comparable for arm, res in r["arms"].items()), key=lambda t: t[0])
    worst_where = (f'{DATASET_LABEL[worst_row["dataset"]]}, {esc(worst_row["item"])}, {esc(worst_row["measure"])}, GT {worst_row["gt"]}, '
                   f'{"published code" if worst_arm == "pub" else "v1.0"}')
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
    top_rto = max(cells, key=lambda c: abs(c["arms"]["new"]["RTO"] - c["arms"]["pub"]["RTO"]))
    top_rto_delta = abs(top_rto["arms"]["new"]["RTO"] - top_rto["arms"]["pub"]["RTO"])
    biggest_q = max((r for r in comparable if r["test"] != "Wilcoxon signed-rank"),
                    key=lambda r: abs(r["arms"]["new"]["stat"] - r["arms"]["pub"]["stat"]))
    dq = biggest_q["arms"]["new"]["stat"] - biggest_q["arms"]["pub"]["stat"]
    biggest_w = max((r for r in comparable if r["test"] == "Wilcoxon signed-rank"),
                    key=lambda r: abs(r["arms"]["new"]["stat"] - r["arms"]["pub"]["stat"]))
    dw = biggest_w["arms"]["new"]["stat"] - biggest_w["arms"]["pub"]["stat"]
    biggest_eff = max(comparable, key=lambda r: abs(r["arms"]["new"]["effect"] - r["arms"]["pub"]["effect"]))
    deff = biggest_eff["arms"]["new"]["effect"] - biggest_eff["arms"]["pub"]["effect"]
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
    idt_fix = f1["fixation"]["detectors"]["idt"]
    n_lund = sum(1 for r in comparable if r["dataset"] == "lund2013")
    n_hfc = n_tests - n_lund

    ledger = sorted(comparable, key=lambda r: -abs(r["arms"]["new"]["effect"] - r["arms"]["pub"]["effect"]))
    none_changed = not (flips or shifts or signs)
    verdict = ("No omnibus test changed significance, effect-size category or direction." if none_changed else
               f"{len(flips)} significance flips, {len(shifts)} category shifts and {len(signs)} direction changes across {n_tests} omnibus tests.")
    cat_text = ", ".join(f"{n} {c}" for c, n in sorted(cats.items(), key=lambda kv: -CATEGORY_RANK[kv[0]]))
    blink_results = (prov.rerun_results() or {}).get("blinks")
    idt_blink_events = blink_results["blink_events"] if blink_results else "several"
    fixmap = [
        ("I-VT", "D-29", "Velocity thresholds were converted from deg/s to px/s with the nonlinear spatial-extent transform, so the 45 deg/s threshold ended about 5.5% too high at Lund2013 geometry.", "all I-VT rows"),
        ("I-VVT", "D-29", "Same conversion error in both the saccade (45) and smooth-pursuit (26) thresholds.", "all I-VVT rows"),
        ("I-DT", "D-10, D-30", "Trailing samples of a trial were left unlabeled (D-10, which landed on the main line after tag v0.2.2, so the published arm, v0.2.2's code, does not have it). The window loop also relabeled every blink sample as fixation or saccade, so I-DT could not output blinks (D-30): v1.0 keeps the blink labels.", f"I-DT and I-DVT rows; Table 1's BLI mark for I-DT, now backed by {idt_blink_events} events instead of one; I-DT's Fig. 2 agreement rises"),
        ("I-DVT", "D-11, D-29 (+ D-10)", "Smooth-pursuit catch-all also swallowed NaN-velocity samples (D-11); its I-VT half uses the fixed threshold (D-29).", "all I-DVT rows"),
        ("Engbert", "D-16", "Axial velocity estimator deviated from Engbert and Kliegl's formula (different span and normaliser).", "all Engbert rows"),
        ("NH", "D-2, D-5, D-6, D-7, D-8, D-31, D-35, D-40, D-41, D-42", "Peak-threshold seeding used argmin instead of argmax (D-2); saccade and PSO spans overwrote blink labels (D-5); plus low-rate window, empty-slice and unbounded onset-search fixes (D-6, D-7, D-8); the PSO-end search never ran (D-31); saccades at a trial edge got an unverified or truncated boundary (D-35); the boundary searches and the PSO window ran through blink samples (D-40, D-42); samples with no computable velocity were labeled fixation instead of UNDEFINED (D-41).", "all NH rows"),
        ("REMoDNaV", "D-5, D-24", "Spans overwrote blink labels (D-5); label spans were written inclusively so consecutive events overlapped by a sample (D-24).", "all REMoDNaV rows"),
        ("All detectors", "C-28 and loud failures", "The sampling-rate estimate is now robust to recording gaps and timestamp quantization (dropped samples still lower it) and rounds to 0.1 Hz; it gives the same rate as before on every article recording, so it changes no article number. Unsupported sampling rates and the trial-edge NaN crash of newer scipy (NH and REMoDNaV) now stop with a clear error.", "none (no article number changes)"),
        ("Event class", "C-1", "Event.velocities() and accelerations() used a nonlinear transform that saturates near 180 deg/s.", "Table 3 only (Fig. 1 and Table 2 are unaffected)"),
    ]
    fix_rows = "".join(f'<tr><td>{a}</td><td class="mono">{b}</td><td>{c}</td><td>{d}</td></tr>' for a, b, c, d in fixmap)
    fig1_unchanged = (f"{', '.join(DETECTOR_NAMES[d] for d in same_counts)} keep identical event counts (their duration and amplitude distributions "
                      f"shift by less than {max(0.01, round(same_counts_shift + 0.005, 2)):.2f} SD)") if same_counts else "no detector keeps identical event counts"
    moved3_text = "; ".join(
        f'{c["event"]} {c["criterion"].replace("_", " ")} coverage {fnum(c["shipped"], 2)}% {arrow()} {fnum(c["corrected"], 2)}%' for c in moved3)
    ctx_a = (f"Every omnibus p-value in every arm is below 0.001; the largest is {max_p:.2e} ({worst_where})." if max_p < 0.001 else
             f"The largest omnibus p-value in any arm is {max_p:.3g} ({worst_where}).")

    # post-hoc facts
    total_friedman = sum(claim[ds]["n"] for ds in rp.DATASETS)

    def held(procedure: str, arm: str) -> int:
        return sum(claim[ds][procedure][arm] for ds in rp.DATASETS)

    def exception_list(arm: str, procedure: str) -> str:
        found = [t for t in facts["tests"] if t["arms"][arm][procedure]["outperformed_by"]]
        return "; ".join(f'{DATASET_LABEL[t["dataset"]]} {esc(t["measure"])}, GT {esc(t["gt"])} ({", ".join(det_name(d) for d in t["arms"][arm][procedure]["outperformed_by"])})'
                         for t in found)

    pub_exception = exception_list("pub", "article")
    block_pub_exception = exception_list("pub", "block")
    block_exception = exception_list("new", "block")
    same_exceptions = {(t["dataset"], t["measure"], t["gt"]) for t in facts["tests"] if t["arms"]["pub"]["block"]["outperformed_by"]} == \
        {(t["dataset"], t["measure"], t["gt"]) for t in facts["tests"] if t["arms"]["new"]["block"]["outperformed_by"]}
    clear = facts["clear_flips"]
    n_eq, n_inc = len(facts["equivalent"]), len(facts["inconclusive"])
    n_flip = rp.flip_total(facts, "correct", "sig_to_ns") + rp.flip_total(facts, "correct", "ns_to_sig")
    n_cells = rp.flip_total(facts, "correct", "cells")
    n_flip_printed = rp.flip_total(facts, "printed", "sig_to_ns") + rp.flip_total(facts, "printed", "ns_to_sig")
    clear_what = rp.clear_flip_description(facts)
    near_c, total_c = facts["borderline"]["block"]
    n_reversed = rp.flip_total(facts, "correct", "reversed")
    reversals = ("none of the Friedman cells reverses direction (direction is not computed for the Dunn cells)" if n_reversed == 0
                 else f"{n_reversed} Friedman cells reverse direction (direction is not computed for the Dunn cells)")
    pc = facts["contrast"]["printed"]
    outcomes = facts["claim_outcomes"]
    n_stated = len(facts["claims_stated"])
    n_changed = outcomes["only_correct"] + outcomes["only_printed"]
    exception_tests = [t for t in facts["tests"] if t["arms"]["new"]["block"]["outperformed_by"]]
    claim_title_tail = (f", apart from {len(exception_tests)} Lund2013 saccade-offset tests, a case the article itself reports"
                        if exception_tests and all("Saccade offset" in t["measure"] for t in exception_tests) else "")
    claim_exceptions = (f"the exceptions are {block_exception}, the same tests before the fixes ({block_pub_exception})" if same_exceptions and block_exception
                        else (f"the exceptions after the fixes are {block_exception}; before: {block_pub_exception}" if block_exception else ""))

    return f"""
<section id="summary"><h2>What changed</h2>
<p class="lede">Every in-scope result of the article was recomputed by the article's own analysis code, once with the detectors as published
and once with pEYES v1.0 ("v1.0"). This section lists what moved; the next two sections show that the article's post-hoc test was the wrong one and ask whether Engbert is really
overtaken where another detector now ranks first, and the sections after them show each result side by side.</p>
<dl class="facts">
  <div><dt>Omnibus tests compared</dt><dd>{n_tests}<small>{n_lund} Lund2013 image, {n_hfc} HFC image</small></dd></div>
  <div><dt>Significance flips</dt><dd>{len(flips)}<small>omnibus, crossing p = 0.05</small></dd></div>
  <div><dt>Cohen category shifts</dt><dd>{len(shifts)}<small>Kendall's W, eta squared, rank-biserial r</small></dd></div>
  <div><dt>Direction changes</dt><dd>{len(signs)}<small>sign of the onset-offset effect</small></dd></div>
  <div><dt>Top-ranked detector changed</dt><dd>{len(focus)}<small>of {len(friedman)} Friedman tests, by mean rank{tie_start_text}{tie_end_text}</small></dd></div>
  <div><dt>Confirmed overtakes of Engbert</dt><dd>{len(facts["significant"])}<small>of {len(focus)}, by three pairwise tests corrected for multiple comparisons</small></dd></div>
  <div><dt>Printed post-hoc cells the wrong test misjudges</dt><dd>{pc["ns_to_sig"]}<small>of {pc["cells"]}: not significant as printed, significant with the correct test; {pc["sig_to_ns"]} the other way</small></dd></div>
  <div><dt>Article statements changed by the correct test</dt><dd>{n_changed} of {n_stated}<small>{outcomes["only_correct"]} hold only with it, {outcomes["only_printed"]} only as printed</small></dd></div>
  <div><dt>Pairwise cells that flip between the arms</dt><dd>{n_flip}<small>of {n_cells:,}, with the correct post-hoc tests</small></dd></div>
  <div><dt>Matching cells at Cohen "small" or larger, or an RTO sign flip</dt><dd>{len(meaningful_cells)}<small>of {len(cells)} detector cells in Table 4 and Table 28</small></dd></div>
</dl>
<div class="callout {"ok" if none_changed else "warn"}"><p><b>{verdict}</b> {ctx_a} Effect sizes sit in the same Cohen category before and after ({cat_text}).</p></div>
<div class="callout warn"><p><b>The article ran the wrong post-hoc test after every Friedman test, and it understated significance.</b> The correct, block-aware test makes {pc["ns_to_sig"]} of {pc["cells"]}
printed pairwise cells significant that the article prints as not significant, and none the other way; no significant result reverses direction. Of the {n_stated} statements the article makes on these
tables, {outcomes["both"]} hold either way, {outcomes["only_correct"]} only with the correct test and {outcomes["only_printed"]} only as printed. Details in
<a href="#posthoc-error">The article's post-hoc test was the wrong one</a>.</p></div>
<div class="callout"><p><b>No overtake of Engbert is confirmed.</b> v1.0 changes which detector ranks first in {len(focus)} of {len(friedman)} Friedman tests{tie_end_text},
but in none of them is the difference significant under the correct (block-aware) post-hoc test, the article's own test or a paired Wilcoxon test Holm-corrected across the {len(focus)} pairs, and in {n_eq} of the {len(focus)}
the two detectors are equivalent within &plusmn;{rp.REFERENCE} SD. Details in <a href="#engbert">Is Engbert really overtaken?</a></p></div>

<h3>Headline findings</h3>
<ul class="findings">
<li><b>Omnibus statistics move, conclusions do not.</b> The largest change in a Friedman or Kruskal-Wallis statistic is {esc(biggest_q["item"])}, {esc(biggest_q["measure"])}, GT {biggest_q["gt"]}:
{fnum(biggest_q["arms"]["pub"]["stat"], 1)} {arrow()} {fnum(biggest_q["arms"]["new"]["stat"], 1)} ({fnum(dq, 1, True)}); in a Wilcoxon statistic it is {esc(biggest_w["item"])}, {esc(biggest_w["measure"])}, GT {biggest_w["gt"]}:
{fnum(biggest_w["arms"]["pub"]["stat"], 1)} {arrow()} {fnum(biggest_w["arms"]["new"]["stat"], 1)} ({fnum(dw, 1, True)}); the largest change in an effect size is {fnum(deff, 3, True)}
({DATASET_LABEL[biggest_eff["dataset"]]}, {esc(biggest_eff["measure"])}, GT {biggest_eff["gt"]}, {EFFECT_LABEL[biggest_eff["arms"]["pub"]["effect_kind"]]}).</li>
<li><b>The article's post-hoc test after every Friedman test was the wrong one.</b> The released code calls the independent-groups <code>posthoc_nemenyi</code> (a Kruskal-Wallis post-hoc), not the block-aware
<code>posthoc_nemenyi_friedman</code> that the text describes as Tukey's HSD; the code path reproduces {vt["markers"]} of {vt["cells"]} printed markers, the block-aware test {vt["block_markers"]} of {vt["friedman_cells"]},
and {vt["contradictions"]} printed cells contradict their own marker. With the correct test, {pc["ns_to_sig"]} of the {pc["cells"]} printed Friedman pairwise cells ({rp.pct(pc["ns_to_sig"], pc["cells"])}) become significant and none loses
significance, {pc["tier_change"]} markers change level, and no significant result reverses (the order of {pc["order_flip"]} near-tied pairs differs). Of the {n_stated} statements the article makes on these tables, {outcomes["only_correct"]}
hold only with the correct test and {outcomes["only_printed"]} only as printed. The fix is recorded as finding A-17 in the project's local code review (<code>docs/CODE_REVIEW.md</code>, git-ignored and not in the repository); the corrected test is in <code>analysis/_phase_e/posthoc_corrected.py</code> and is not applied to <code>analysis/statistics/</code>.</li>
<li><b>Who ranks first changes in {len(focus)} of {len(friedman)} Friedman tests{tie_end_text}, but no change is a significant overtake.</b> {lund_ranking}
{hfc_ranking} Each pair was tested three ways (the correct block-aware Nemenyi test, the article's post-hoc test, a paired Wilcoxon test with Holm correction across the {len(focus)} pairs):
none differs significantly (smallest adjusted p = {fnum(facts["smallest_holm"], 3)}); {n_eq} pairs are equivalent within &plusmn;{rp.REFERENCE} SD and {n_inc} are inconclusive at these sample sizes.
The lowest-ranked detector changes in {len(bottom_changes)} of {len(friedman)} tests.</li>
<li><b>The article's claim about Engbert holds{claim_title_tail}.</b> With the correct post-hoc test no detector is significantly ahead of Engbert in {held("block", "new")} of {total_friedman}
Friedman tests after the fixes and {held("block", "pub")} before{"; " + claim_exceptions if claim_exceptions else ""}. With the article's own test the counts are {held("article", "new")} and {held("article", "pub")}{"; the exception before the fixes is " + pub_exception if pub_exception else ""}.</li>
<li><b>Pairwise post-hoc cells between the arms.</b> With the correct post-hoc tests (block-aware Nemenyi after Friedman, Dunn after Kruskal-Wallis), {rp.flip_total(facts, "correct", "sig_to_ns")} of {n_cells:,} cells lose and {rp.flip_total(facts, "correct", "ns_to_sig")} gain significance
({rp.flip_total(facts, "correct", "sig_to_ns", "lund2013")} and {rp.flip_total(facts, "correct", "ns_to_sig", "lund2013")} on Lund2013, {rp.flip_total(facts, "correct", "sig_to_ns", "hfc")} and {rp.flip_total(facts, "correct", "ns_to_sig", "hfc")} on HFC);
{reversals}. With the article's Friedman post-hoc test the total is {n_flip_printed}. Of the {total_c} Friedman flips with the correct test, {near_c} are borderline (both p-values between 0.01 and 0.10);
the {len(clear)} clear flips (p below 0.001 on one side, above 0.05 on the other) are {clear_what}.</li>
<li><b>Event matching (Table 4, Table 28).</b> {len(meaningful_cells)} of {len(cells)} detector cells reach Cohen's "small" or larger, or flip the sign of RTO, {len(hit_h_reached)} of them on hit rate. The largest raw change is
{DETECTOR_NAMES[biggest_hit["detector"]]}, {biggest_hit["event"]} {biggest_hit["channel"]}, GT {biggest_hit["gt"]} ({DATASET_LABEL[biggest_hit["dataset"]]}): hit rate {fnum(dhit, 1, True)} pp. NH's hit rate moves by
{hit_range("lund2013", "nh")} on Lund2013 and {hit_range("hfc", "nh")} on HFC, and RTO moves by up to {fnum(top_rto_delta, 2)} samples ({DETECTOR_NAMES[top_rto["detector"]]}, {DATASET_LABEL[top_rto["dataset"]]}; Engbert up to {fnum(max(eng_rto), 2)}).</li>
<li><b>Table 3 and C-1.</b> {len(moved3)} velocity cells move: {moved3_text}. {"All are negligible by Cohen's h, but" if all_negligible3 else "Some are beyond negligible by Cohen's h, and"} two sentences in the Methods text
would no longer be true as written: "most (over 75%) [saccades] have a minimum velocity below" 45 deg/s becomes {fnum(s75["corrected"], 1)}%, and "28% of fixations exceed" it becomes {fnum(s28["corrected"], 1)}%.</li>
<li><b>Fig. 1.</b> Detector event counts and amplitude distributions shift (NH saccades: median amplitude {fnum(nh_amp_pub, 2)} {arrow()} {fnum(nh_amp_new, 2)} deg; event counts {fnum(nh_counts["fixation"], 1, True)}% for NH fixations,
{fnum(nh_counts["saccade"], 1, True)}% for NH saccades, {fnum(eng_sac, 1, True)}% for Engbert saccades, {fnum(idt_fix["change"]["n_change_pct"], 1, True)}% for I-DT fixations,
{idt_fix["pub"]["n"]} {arrow()} {idt_fix["new"]["n"]}, because v1.0 keeps the blink labels, D-30); {fig1_unchanged}.</li>
<li><b>Untouched by the fixes.</b> Table 2 (raw annotations, identical with either event constructor) and the HFC annotation statistics. I-DT differs between the arms through D-10 (trailing samples labeled, which landed after v0.2.2) and D-30 (blink labels kept); neither can reach these two.</li>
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
<li><b>Omnibus tests and every pairwise post-hoc cell</b> of the Friedman and Kruskal-Wallis tests were compared, with the correct post-hoc tests, at p = 0.05 (the article's tables also mark a marginal tier, p &lt;= 0.075). Appendix M (the modified-REMoDNaV error analysis) and the 500 Hz-only robustness repetitions in the notebooks are not reproduced.</li>
<li><b>Equivalence needs a margin, and the margin is a choice.</b> &plusmn;{rp.REFERENCE} SD (Cohen's "medium") is a convention used to count equivalent pairs; the smallest margin each pair supports is reported so any other can be applied. With 10 recordings on HFC and 14 to 20 on Lund2013, pairwise tests have little power, and "not significant" is weak evidence of no difference.</li>
<li><b>v1.0 is the pEYES v1.0 package.</b> Its detectors and events are plain <code>peyes.create_detector</code> and <code>create_events</code>, with no analysis-side substitutes; the published arm is the article's code, read from frozen caches. What is compared is the article's code against the package a user installs.</li>
<li><b>Effect-size benchmarks are conventions,</b> not properties of the data: with 7 groups and 10 to 20 recordings, {top_band_text} in the top category both before and after, so category shifts are rare by construction. The change columns show the underlying numbers.</li>
<li>The published arm is read from frozen caches and is unchanged. The v1.0 pipeline ran at <code>f2475d8</code> (after the NH fixes D-31, D-35 and D-40 to D-42; against the earlier state <code>983ccf7</code> only NH labels differ, per the parity gate) and this report was built at <code>{esc(commit)}</code>. They ran under numpy 1.26.4, pandas 2.2.3, scipy 1.11.4 (the repository's floor pins); statistics were extracted with scipy 1.18.1 and scikit-posthocs 0.16.1, because the article's own statistics helpers need <code>nan_policy</code> support that 1.11.4 lacks (the post-hoc tables still reproduce the printed ones).</li>
</ul>
</section>"""


########################################################################################################################
# assembly
########################################################################################################################

def build(bundles: Dict[str, dict], commit: str) -> str:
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
<div id="h-text"><h3>Annotation statistics<span class="ref">Results text</span></h3>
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

    method = """
<section id="method"><h2>How this was computed</h2>
<dl class="defs">
<dt>Two arms</dt><dd><b>Published</b>: the article's code, which is v0.2.2's, that is the pre-v1.0 main line without D-10 (D-10 landed after the tag, on 2026-09-16; the arm was built with it undone, verified to change exactly the 250 and 127 trailing samples that D-10's own commit reports on Lund2013), read from frozen caches, so the arm reproduces what the article ran (see the reproduction section). <b>v1.0</b>: the pEYES v1.0 package, plain <code>peyes.create_detector</code> and <code>create_events</code> at the article's hyperparameters, so also with the corrected event velocities (C-1) wherever they can matter.</dd>
<dt>Pipeline</dt><dd>The article's own <code>analysis/process/full_pipeline.py</code> on the real datasets, all 63 Lund2013 recordings processed and the 20 image recordings analysed, all 70 HFC recordings processed and the 10 free-viewing ones analysed, exactly as the article's run scripts do. The floor-pinned dependency set is needed because NH stops with a clear error under current scipy on 3 of the 20 Lund2013 image recordings and on 1 of the 10 HFC free-viewing recordings (#35).</dd>
<dt>Omnibus statistics</dt><dd>The article's own <code>analysis/statistics/</code> functions and notebook cells, unchanged: Friedman (7 detectors, recordings as blocks), Kruskal-Wallis on time differences truncated to 20 samples, one-sided Wilcoxon with the Pratt zero method. Nothing was re-implemented except the effect sizes, which are computed from the same matrices.</dd>
<dt>Pairwise post-hoc tests</dt><dd>The correct tests are primary: the block-aware Nemenyi test (<code>posthoc_nemenyi_friedman</code>, detectors ranked within each recording) after each Friedman test, run through the article's own <code>_statistical_analysis</code> with only the post-hoc call swapped (<code>posthoc_corrected.py</code>), and Dunn's test with Bonferroni correction after each Kruskal-Wallis test (the article's own, correct as it stands). The article's procedure, <code>scikit_posthocs.posthoc_nemenyi</code> on the per-detector score lists (independent groups), is kept for comparison; it reproduces every printed marker. All p-values are scikit-posthocs'; my own code only cross-checks them, supplies the pooled ranks that define direction under the article's test, and adds Friedman's tie correction as a sensitivity check.</dd>
<dt>Direct pair tests</dt><dd>For the tests whose top-ranked detector changes: a two-sided paired Wilcoxon signed-rank test (Pratt zeros) on the per-recording scores of Engbert and the rival, Holm-adjusted across those tests; the Hodges-Lehmann pseudo-median of the paired differences with its exact distribution-free 95% and 90% intervals (the set of shifts the signed-rank test does not reject, valid when the differences are symmetric about the shift, as the test assumes). Equivalence within a margin is two one-sided signed-rank tests at 5%, which is the same as the exact 90% interval lying inside the margin.</dd>
<dt>Effect sizes</dt><dd>Kendall's W = Q / (N (k - 1)) with Cohen's 0.1 / 0.3 / 0.5; eta squared (H) = (H - k + 1) / (n - k) with 0.01 / 0.06 / 0.14; matched-pairs rank-biserial r from the same signed ranks with 0.1 / 0.3 / 0.5; Cohen's h for rate changes and Cohen's d (pooled SD) for RTO changes, both with 0.2 / 0.5 / 0.8.</dd>
<dt>Flags</dt><dd>A <i>significance flip</i> is a change across p = 0.05. A <i>category shift</i> is a change of Cohen category for the effect size. A <i>direction change</i> is a sign change of the onset-offset effect. All are computed published to v1.0.</dd>
<dt>Checks</dt><dd>Kendall's W is computed from the very matrix the article's Friedman function received (its recomputed Q equals the function's Q in every row), the Wilcoxon T+ equals scipy's W in every row, the published arm is compared value by value with both the printed article and the authors' committed notebook output, and the published arm's post-hoc matrices are compared with all 798 printed pairwise cells. The exact Hodges-Lehmann interval is unit-tested against the set of shifts that scipy's exact signed-rank test does not reject.</dd>
</dl>
</section>"""

    nav = """
<nav class="index" aria-label="Sections">
<p class="brand">pEYES Result Audit<small>Nir and Deouell (2026), published code versus pEYES v1.0</small></p>
<h4>Overview</h4><a href="#summary">What changed</a><a href="#repro">Does the published arm reproduce the article</a><a href="#method">How this was computed</a>
<h4>Post-hoc tests</h4><a href="#posthoc-error">The wrong post-hoc test</a><a href="#posthoc-method">Which test the article ran</a><a href="#engbert">Is Engbert really overtaken</a><a href="#engbert-claim">The article's claim about Engbert</a><a href="#flips">Pairwise cells that flip</a>
<h4>Lund2013</h4><a href="#t2">Table 2</a><a href="#t3">Table 3</a><a href="#f1">Fig. 1</a><a href="#f2">Fig. 2, Appendix D2</a><a href="#e2">Appendix E2</a><a href="#t4">Table 4, Fig. 3, F2</a><a href="#f45">Fig. 4 and 5, G2, H2</a><a href="#f6">Fig. 6, L3</a>
<h4>HFC</h4><a href="#h-text">Annotation statistics</a><a href="#i2">Appendix I2</a><a href="#j1">Appendix J1</a><a href="#k3">Appendix K3</a><a href="#l">Appendix L</a>
</nav>"""

    header = f"""
<header class="top"><h1>{esc(TITLE)}</h1>
<p>{esc(DESCRIPTION)}</p>
<div class="meta"><span>{datetime.date.today().isoformat()}</span><span>v1.0 pipeline f2475d8, report {esc(commit)}</span><span>Lund2013-image and HFC-image</span><span>7 detectors, 2 arms</span></div></header>"""

    return (f'<title>{esc(TITLE)}</title><meta name="viewport" content="width=device-width, initial-scale=1">{FONTS_LINK}<style>{CSS}</style>'
            f'<div class="shell">{nav}<main>{header}{section_summary(bundles, results, commit)}{rp.section_posthoc(results, facts)}'
            f'{lund_sections}{hfc_sections}{section_reproduction(bundles)}{method}'
            f'<footer>Generated by analysis/_phase_e/article_reproduction/build_report.py from the two report bundles.</footer></main></div>')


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
