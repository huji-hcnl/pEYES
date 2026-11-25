"""
Builds the mid-level comparison report: the six figures and four tables of the article's main text (Nir & Deouell, 2026),
each regenerated with the published code (left) and with the Phase E fixes merged, "pEYES v1.0" (right), with what changed
and why, and a check of the published-code side against the published article. One self-contained page.

Inputs (all produced earlier, none recomputed here):
    --bundle     the audit's lund2013 report bundle (lund2013_report_data.py); defaults to the one under PEYES_ANALYSIS_BASE_DIR
    --figures    comparison_figures.py's output directory (pub/figN.png, new/figN.png, numbers.json)
    --published  comparison_published_crops.py's output directory (figN.png, tableN.png): the published figures and tables, shown collapsed

Run (shared venv, PYTHONPATH at this worktree, PEYES_ANALYSIS_BASE_DIR at the pipeline caches):
    python -m analysis._phase_e.article_reproduction.build_comparison_report --figures <dir> --published <dir> --out <report.html>
"""
import argparse
import base64
import datetime
import io
import json
import os
import pickle
import subprocess
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from analysis._phase_e.article_reproduction import comparison_items as ci
from analysis._phase_e.article_reproduction import published_reference as pubref
from analysis._phase_e.article_reproduction import report_common as rc
from analysis._phase_e.article_reproduction.lund2013_helpers import PROCESSED_DATA_DIR
from analysis._phase_e.article_reproduction.report_style import CSS, FONTS_LINK, chip, esc, table, th

TITLE = "Article vs pEYES v1.0"
DESCRIPTION = ("The six figures and four tables of Nir and Deouell (2026) regenerated with the published code and with the Phase E "
               "fixes merged (pEYES v1.0), with what changed.")
AUDIT_URL = "https://claude.ai/artifact/WDyPzC3upEd6vsgY5dYBwk"
IMAGE_WIDTH = 1700

# layout: a wide page with a sticky index bar; every item is a two-column [published code | v1.0] pair
EXTRA_CSS = """
:root{--plate:#FFFFFF}
body::before{content:"";position:fixed;inset:0 0 auto;height:env(safe-area-inset-top,0px);z-index:10;background:var(--bg)}
.page{max-width:1640px;margin:0 auto;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px));padding-block:28px 72px}
.topnav{position:sticky;top:env(safe-area-inset-top,0px);z-index:6;display:flex;flex-wrap:wrap;gap:3px 15px;padding:9px 0;background:var(--bg);border-bottom:1px solid var(--rule);font-size:13px}
.topnav a{color:var(--muted);text-decoration:none;padding:2px 0;border-bottom:2px solid transparent}
.topnav a:hover,.topnav a:focus-visible{color:var(--ink);border-bottom-color:var(--new);outline:none}
.topnav .gap{flex-basis:100%;height:0}
section.item{padding-top:36px;scroll-margin-top:58px}
section.item > h2{display:flex;flex-wrap:wrap;align-items:baseline;gap:6px 12px;margin:0}
section.item > h2 .ref{font:500 12px/1 var(--mono);color:var(--muted);border:1px solid var(--rule);border-radius:3px;padding:3px 6px}
section.item > .sub{margin:2px 0 0;font:500 15px/1.35 var(--sans);color:var(--muted);max-width:90ch}
.cmp{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;margin:14px 0 10px}
.pane{min-width:0;background:var(--surface);border:1px solid var(--rule);display:flex;flex-direction:column}
.pane > .cap{display:flex;justify-content:space-between;align-items:baseline;gap:10px;padding:7px 12px;border-bottom:1px solid var(--rule-soft);font:600 12.5px/1.2 var(--sans);letter-spacing:.02em;color:var(--muted)}
.pane.pub > .cap{color:var(--pub)}
.pane.new > .cap{color:var(--new)}
.pane > .cap small{font:400 11px/1.2 var(--sans);letter-spacing:0;color:var(--faint)}
.pane .plate{background:var(--plate);flex:1;display:flex;align-items:flex-start}
.facts{grid-template-columns:repeat(4,minmax(0,1fr))}
.facts.about{grid-template-columns:repeat(6,minmax(0,1fr))}
.pane table{font-size:12px}
.pane th,.pane td{padding:4px 6px}
table.t3 td.crit{font:400 12px var(--sans);text-align:right;white-space:nowrap}
table.t3 td.k{color:var(--muted);font-size:11.5px}
table.t4 td.n,table.t2 td.n{font-size:10.5px;padding:3px 3px}
table.t4 td small{font-size:9px;line-height:1.15;white-space:nowrap}
table.t4 td small.pr{color:var(--warn)}
table.t4 th,table.t2 th{padding:4px 3px;font-size:9px;letter-spacing:.02em}
table.t4 td,table.t2 td{padding-left:3px;padding-right:3px}
.scorecard{min-width:640px}
button.zoom{display:block;width:100%;padding:8px;border:0;background:none;cursor:zoom-in}
button.zoom:focus-visible{outline:2px solid var(--new);outline-offset:-2px}
button.zoom img{display:block;width:100%;height:auto}
.pane .tablewrap{border:0;margin:0;background:transparent}
.pane p.note{margin:0;padding:8px 12px 10px;border-top:1px solid var(--rule-soft)}
td.hit,th.hit{background:color-mix(in srgb,var(--new) 20%,transparent)}
td.ref{white-space:normal;min-width:170px}
td small{white-space:normal}
sup.dag{color:var(--warn);font-weight:600;margin-left:1px}
.read{display:grid;grid-template-columns:minmax(0,3fr) minmax(0,2fr);gap:18px;margin:6px 0}
.read h4{margin:8px 0 4px;font:600 12px/1.3 var(--sans);letter-spacing:.07em;text-transform:uppercase;color:var(--muted)}
.read ul{margin:4px 0;padding-left:18px}.read li{margin:5px 0}
section.item .caveat{border-left:3px solid var(--warn);background:var(--warn-bg);padding:7px 11px;margin:6px 0 0;font-size:13px;max-width:96ch}
.read p{margin:4px 0}
.terms{margin:8px 0 4px;max-width:96ch}
.terms dt{white-space:nowrap}
.terms dd b{color:var(--ink)}
details.originals .inner{padding:10px 12px 14px}
.originals-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
.originals-grid figure{margin:0;min-width:0}
.originals-grid figcaption{font-size:12px;color:var(--muted);margin-top:4px}
.originals-grid .plate{background:var(--plate);border:1px solid var(--rule)}
.scorecard td:first-child{white-space:nowrap;font-weight:600}
.scorecard td a{color:var(--ink);text-decoration:none;border-bottom:1px solid var(--rule)}
.scorecard td a:hover{border-bottom-color:var(--new)}
.zoom-overlay{position:fixed;inset:0;z-index:30;background:color-mix(in srgb,var(--bg) 90%,transparent);overflow:auto;padding:max(16px,env(safe-area-inset-top,0px)) 16px 24px;cursor:zoom-out}
.zoom-overlay img{display:block;max-width:none;width:auto;margin:0 auto;background:var(--plate);box-shadow:0 2px 24px rgba(0,0,0,.35)}
@media (max-width:1100px){.facts.about{grid-template-columns:repeat(3,minmax(0,1fr))}}
@media (max-width:1000px){.facts{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media (max-width:900px){
  .cmp,.read,.originals-grid{grid-template-columns:minmax(0,1fr)}
  header.top h1{font-size:28px}
}
@media (max-width:520px){.facts,.facts.about{grid-template-columns:repeat(2,minmax(0,1fr))}}
"""

ZOOM_JS = """
(function(){
  var overlay=null;
  function close(){ if(overlay){ overlay.remove(); overlay=null; } }
  document.addEventListener('click',function(e){
    var b=e.target.closest('button.zoom');
    if(b){
      var img=b.querySelector('img'); close();
      overlay=document.createElement('div'); overlay.className='zoom-overlay'; overlay.setAttribute('role','dialog');
      overlay.setAttribute('aria-label','Enlarged image. Click or press Escape to close.');
      var big=document.createElement('img'); big.src=img.src; big.alt=img.alt; overlay.appendChild(big); document.body.appendChild(overlay);
      return;
    }
    if(e.target.closest('.zoom-overlay')){ close(); }
  });
  document.addEventListener('keydown',function(e){ if(e.key==='Escape'){ close(); } });
})();
"""

########################################################################################################################
# images
########################################################################################################################

_IMAGE_CACHE: Dict[str, str] = {}


def data_uri(path: str, width: int = IMAGE_WIDTH) -> str:
    """ A PNG data URI of at most `width` px, palette-reduced (these are flat-color charts and text, not photographs). """
    if path in _IMAGE_CACHE:
        return _IMAGE_CACHE[path]
    im = Image.open(path).convert("RGB")
    if im.width > width:
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    buffer = io.BytesIO()
    im.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(buffer, format="PNG", optimize=True)
    _IMAGE_CACHE[path] = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    return _IMAGE_CACHE[path]


def zoom_img(path: str, alt: str) -> str:
    return (f'<button class="zoom" type="button" aria-label="Enlarge: {esc(alt)}"><img src="{data_uri(path)}" alt="{esc(alt)}"></button>')


########################################################################################################################
# sections
########################################################################################################################

def anchor(item: ci.Item) -> str:
    return f"{item.kind.lower()}-{item.number}"


def short(item: ci.Item) -> str:
    return f"{'Fig.' if item.kind == 'Figure' else 'Table'} {item.number}"


MARKS = [
    ("Unchanged", "ok", "no value differs."),
    ("Slight change", "info", f"Cohen's d moves by less than {ci.SLIGHT_D} and percent changes are below {ci.SLIGHT_PCT:g}%."),
    ("Visible change", "warn", f"Cohen's d moves by {ci.SLIGHT_D} to {ci.LARGE_D}, or percent changes are {ci.SLIGHT_PCT:g}% to {ci.LARGE_PCT:g}%."),
    ("Large change", "bad", "a statistical test changes significance, an effect changes sign, "
                            f"Cohen's d moves by more than {ci.LARGE_D}, or percent changes are above {ci.LARGE_PCT:g}%."),
]

# the quantities the published-code side is checked on, by the audit's item key
CHECKED = [("Fig. 2 / Appendix D2", "Fig. 2: Friedman Q"), ("Table 4 / Fig. 3 / Appendix F2", "Fig. 3: Kruskal-Wallis H"),
           ("Table 4", "Table 4: hit rate, RTO and RTD cells"), ("Fig. 4 / Appendix G2", "Fig. 4: Friedman Q"),
           ("Fig. 5 / Appendix H2", "Fig. 5: Friedman Q"), ("Fig. 6 / Appendix L3", "Fig. 6: Wilcoxon W, N and medians")]


def item_section(item: ci.Item, figures_dir: str) -> str:
    key = item.key

    def pane(arm: str, label: str, small: str, html: Optional[str]) -> str:
        body = html if html is not None else (
            f'<div class="plate">{zoom_img(os.path.join(figures_dir, arm, f"{key}.png"), f"{short(item)} regenerated with the {label}")}</div>')
        return f'<div class="pane {arm}"><div class="cap">{label}<small>{small}</small></div>{body}</div>'

    cmp_html = (f'<div class="cmp">{pane("pub", "Published code", "re-run", item.left_html)}'
                f'{pane("new", "pEYES v1.0", "all Phase E fixes", item.right_html)}</div>')
    read = ""
    if item.changed:
        note = f'<div class="caveat">{item.note}</div>' if item.note else ""
        read = (f'<div class="read"><div><h4>What changed</h4><p>{item.changed}</p></div>'
                f'<div><h4>Why</h4><p>{item.why}</p></div></div>{note}')
    return (f'<section class="item" id="{anchor(item)}"><h2>{short(item)}<span class="ref">p. {item.page}</span>{chip(*item.verdict)}</h2>'
            f'<p class="sub">{item.title}</p>{cmp_html}{read}</section>')


def scorecard(items: List[ci.Item]) -> str:
    rows = [f'<tr><td><a href="#{anchor(it)}">{short(it)}</a></td><td class="c">{chip(*it.verdict)}</td><td>{it.summary}</td></tr>' for it in items]
    return table([th("Item"), th("Change"), th("What changed")], rows, classes="scorecard wrap")


def tiles(entries: List[tuple], css: str = "") -> str:
    body = "".join(f"<div><dt>{esc(label)}</dt><dd>{value}<small>{text}</small></dd></div>" for label, value, text in entries)
    return f'<dl class="facts {css}">{body}</dl>'


def about_section(items: List[ci.Item], bundle: dict, n_tests: int) -> str:
    image = next(r for r in bundle["table2"]["rows"] if r["stimulus"] == "image" and r["annotator"] == "RA")["regenerated"]
    scope = tiles([
        ("Tables", sum(1 for it in items if it.kind == "Table"), "Table 1 to 4"),
        ("Figures", sum(1 for it in items if it.kind == "Figure"), "Fig. 1 to 6"),
        ("Statistical tests", n_tests, "Friedman, Kruskal-Wallis and Wilcoxon, appendix versions included"),
        ("Detectors", len(ci.DET), ", ".join(ci.name(d) for d in ci.DET)),
        ("Recordings", int(image["sessions"]), f"Lund2013 images, {int(image['samples']):,} samples"),
        ("Human raters", 2, "RA and MN"),
    ], "about")
    terms = ('<dl class="defs terms"><dt>Published</dt><dd>a figure, table or value as it appears in the article</dd>'
             '<dt>Published code</dt><dd>the released code, re-run (the audit\'s "published" arm)</dd>'
             '<dt>v1.0</dt><dd>every Phase E fix merged (the audit\'s "corrected" arm)</dd></dl>')
    marks = "".join(f"<dt>{chip(mark, kind)}</dt><dd>{text}</dd>" for mark, kind, text in MARKS)
    return ('<section id="about"><h2>About this report</h2>'
            '<p class="lede">Each figure and table of the main article (appendices excluded) is regenerated using the published code (left) '
            'and the updated pEYES v1.0 (right). For a comprehensive and detailed audit of the differences, including the appendices, see the '
            f'<a href="{AUDIT_URL}" target="_blank" rel="noopener">pEYES Result Audit</a>.</p>'
            f'{scope}{terms}<h3>How each item is marked</h3>'
            '<p class="note">The mark is the largest change the item shows between the published code and v1.0, on the item\'s own scale. '
            'Cohen\'s d (in standard deviations) is used for distributions and per-recording values; for the d&prime; figures (Fig. 4 to 6) it is '
            'computed on each detector\'s per-recording d&prime; values, not on the d&prime; difference, which is in d&prime; units and quoted '
            'separately. A percent change is used for event counts, for hit rates and coverage (in percentage points) and for timing offsets '
            f'(in samples, as a share of the {ci.MATCH_WINDOW}-sample matching window of Table 4 and Fig. 3).</p>'
            f'<dl class="defs terms">{marks}</dl></section>')


def checked_records(bundle: dict, item_key: str) -> List[dict]:
    recs = [c for c in bundle["checks"] if c["item"] == item_key]
    if item_key == "Fig. 6 / Appendix L3":
        return [c for c in recs if c["measure"].startswith("Saccade")]          # Fig. 6 is the saccade figure; fixations are Appendix L
    return recs


def checks_table(bundle: dict) -> str:
    def ratio(recs: list, field: str) -> str:
        sub = [c for c in recs if c[field] is not None]
        if not sub:
            return "-"
        ok = sum(1 for c in sub if c[field])
        return chip(f"{ok}/{len(sub)}", "ok" if ok == len(sub) else "warn")

    rows = []
    for item_key, label in CHECKED:
        recs = checked_records(bundle, item_key)
        rows.append(f'<tr><td>{label}</td><td class="c">{ratio(recs, "printed_ok")}</td><td class="c">{ratio(recs, "exact_ok")}</td></tr>')
    return table([th("Quantity behind the item"), th("Published code matches the published value", "c"),
                  th("Published code matches the authors' committed output", "c")], rows)


def committed_agreement(bundle: dict) -> Tuple[int, int]:
    """ (quantities where the published code equals the authors' committed notebook output, quantities checked). """
    recs = [c for key, _ in CHECKED for c in checked_records(bundle, key) if c["exact_ok"] is not None]
    return sum(1 for c in recs if c["exact_ok"]), len(recs)


def residual_values(bundle: dict) -> List[dict]:
    """ The few values where the published code differs from the authors' committed output. """
    return [c for key, _ in CHECKED for c in checked_records(bundle, key) if c["exact_ok"] is False]


def thin_marks(numbers: dict) -> List[tuple]:
    """ Published Table 1 marks that the published code backs with fewer than three events, although the other detectors that carry the mark
    typically produce ten or more (name in the table, event type, events with the published code, events with v1.0, median events of the others). """
    then, now = numbers["pub"]["table1"]["event_counts"], numbers["new"]["table1"]["event_counts"]
    found = []
    for det, (published_name, _type, _ref, marks) in pubref.TABLE1.items():
        for label, short_label in ci.EM_COLUMNS:
            peers = [then[d].get(label, 0) for d in pubref.TABLE1 if d != det and label in pubref.TABLE1[d][3]]
            if label in marks and peers and then[det].get(label, 0) < 3 and np.median(peers) >= 10:
                found.append((published_name, short_label, then[det].get(label, 0), now[det].get(label, 0), int(np.median(peers))))
    return found


def baseline_notes(bundle: dict, numbers: dict, items: List[ci.Item]) -> str:
    """ Where the published article and the published code differ, and what is known about the cause. """
    notes = []
    then = numbers["pub"]["table1"]["event_counts"]
    n_marks = len(pubref.TABLE1) * len(ci.EM_COLUMNS)
    off = [(det, label) for det, (_n, _t, _r, marks) in pubref.TABLE1.items() for label, _s in ci.EM_COLUMNS if (label in marks) != (then[det].get(label, 0) > 0)]
    table1 = [f"All {n_marks} marks in the published table match what the published code produced" if not off
              else f"{n_marks - len(off)} of the {n_marks} marks in the published table match what the published code produced"]
    for published_name, short_label, n_pub, n_new, typical in thin_marks(numbers):
        noun = ci.EM_NOUN[short_label]
        table1.append(f"{esc(published_name)}'s {noun} mark rests on {n_pub} {noun} event{'s' if n_pub != 1 else ''} in the 20 image recordings "
                      f"(v1.0: {n_new}), against a median of {typical} for the other detectors that mark {noun}s. The cause is not known")
    notes.append("<b>Table 1.</b> " + ". ".join(table1) + ".")
    d2 = {(r["measure_key"], r["gt"]): r for r in bundle["omnibus"] if r["item"] == "Fig. 2 / Appendix D2"}
    counterpart = {"mcc": "complement_nld", "complement_nld": "mcc"}
    differ = [k for k, r in d2.items() if r["published"] is not None and not rc.reproduces_published(r["arms"]["pub"]["stat"], r["published"], 1)]
    swapped = [k for k in differ if k[0] in counterpart and rc.reproduces_published(d2[(counterpart[k[0]], k[1])]["arms"]["pub"]["stat"], d2[k]["published"], 1)]
    if differ:
        rest = len(differ) - len(swapped)
        cause = "all of them" if not rest else f"{len(swapped)} of them"
        notes.append(f"<b>Fig. 2.</b> {len(differ)} of the {len(d2)} published Q values differ from the code, {cause} because the article's Appendix D2 "
                     "lists the MCC and 1-NLD columns transposed" + (f", and {rest} for a reason not found." if rest else "."))
    for key, label in (("table4", "Table 4"), ("fig6", "Fig. 6")):
        item = next(it for it in items if it.key == key)
        if item.note:
            notes.append(f"<b>{label}.</b> {item.note}")
    resid = residual_values(bundle)
    omni, align = [c for c in resid if c["kind"] == "omnibus"], [c for c in resid if c["kind"] == "alignment"]
    if resid:
        largest = max((abs(c["computed"] - c["exact"]) for c in omni if isinstance(c["exact"], float)), default=0.0)
        scoped = (all("Saccade" in c["measure"] for c in omni)
                  and all(c["measure"].split()[0] in ("nh", "remodnav") and "saccade" in c["measure"] for c in align))
        notes.append(f"<b>Against the authors' committed output</b>, {len(omni)} Kruskal-Wallis values (largest difference {largest:.2f} in H) and {len(align)} Table 4 cells "
                     + ("(NH and REMoDNaV, saccade boundaries) differ slightly. The audit attributes this to a few boundary samples moving under a different "
                        "numerical library stack." if scoped else "differ; see the audit's list of residual differences."))
    return '<ul class="findings">' + "".join(f"<li>{n}</li>" for n in notes) + "</ul>"


def published_originals(items: List[ci.Item], published_dir: str) -> str:
    figures = "".join(
        f'<figure><div class="plate">{zoom_img(os.path.join(published_dir, f"{it.key}.png"), f"{short(it)} as published in the article")}</div>'
        f"<figcaption>{short(it)}, p. {it.page}</figcaption></figure>" for it in items)
    return (f'<details class="originals"><summary>Published figures and tables, as in the article</summary><div class="inner">'
            f'<div class="originals-grid">{figures}</div></div></details>')


def page(items: List[ci.Item], bundle: dict, numbers: dict, published_dir: str, figures_dir: str, commit: str) -> str:
    counts = {mark: 0 for mark, _, _ in MARKS}
    for it in items:
        counts[it.verdict[0]] += 1
    # the tests behind Fig. 2-6 (Lund2013): did any change significance, effect-size category or direction?
    behind = {"Fig. 2 / Appendix D2", "Table 4 / Fig. 3 / Appendix F2", "Fig. 4 / Appendix G2", "Fig. 5 / Appendix H2", "Fig. 6 / Appendix L3"}
    rows = [r for r in bundle["omnibus"] if r["item"] in behind and r["arms"].get("pub") and r["arms"].get("new")]
    flips = sum(1 for r in rows if r["flags"]["sig_flip"])
    shifts = sum(1 for r in rows if r["flags"]["category_shift"])
    signs = sum(1 for r in rows if r["flags"]["sign_change"])
    friedman = [r for r in rows if r["test"] == "Friedman"]
    leader_changes = sum(1 for r in friedman if max(r["arms"]["pub"]["mean_ranks"], key=r["arms"]["pub"]["mean_ranks"].get)
                         != max(r["arms"]["new"]["mean_ranks"], key=r["arms"]["new"]["mean_ranks"].get))
    changed_tables = [it for it in items if it.cells and it.cells[0] > 0]
    n_tables = sum(1 for it in items if it.kind == "Table")
    best = max(((v, det, it) for it in items for det, v in it.effects.items() if np.isfinite(v)), key=lambda t: t[0])
    broken = sum(1 for s in bundle["table3"]["text_statements"] if abs(s["corrected"] - s["shipped"]) > 0.005)
    words = {1: "One sentence", 2: "Two sentences", 3: "Three sentences"}
    none_changed = not (flips or shifts or signs)
    sections = "".join(item_section(it, figures_dir) for it in items)
    nav_items = "".join(f'<a href="#{anchor(it)}">{short(it)}</a>' for it in items)

    methods = (f" {words.get(broken, f'{broken} sentences')} of the Methods text next to Table 3 would need new numbers, because the fixed "
               "angular-velocity calculation changes the velocities that table counts." if broken else "")
    n_large = counts["Large change"]
    by_effect = [it for it in items if it.verdict[0] == "Large change" and it.effects and max(it.effects.values()) > ci.LARGE_D]
    reconcile = (f" {n_large} of the {len(items)} items carry the large-change mark only because a detector's values move by more than "
                 f"{ci.LARGE_D} in Cohen's d, not because a test changes." if none_changed and n_large and len(by_effect) == n_large else "")
    result_tiles = tiles([
        ("Large change", counts["Large change"], f"of {len(items)} items"),
        ("Visible change", counts["Visible change"], f"of {len(items)} items"),
        ("Slight change", counts["Slight change"], f"of {len(items)} items"),
        ("Unchanged", counts["Unchanged"], f"of {len(items)} items"),
        ("Tests changing significance", flips, f"of {len(rows)}; {shifts} change effect-size band, {signs} change direction"),
        ("Top-ranked detector changes", f"{leader_changes} of {len(friedman)}", "Friedman tests in which the top-ranked detector differs between the two sides"),
        ("Tables that change", f"{len(changed_tables)} of {n_tables}", " &middot; ".join(f"{short(it)}: {it.cells[0]} of {it.cells[1]} {it.cells[2]}" for it in changed_tables)),
        ("Largest effect", f"d = {best[0]:.2f}", f"{ci.name(best[1])} in {short(best[2])}"),
    ])
    summary = f"""
<section id="summary"><h2>What changed</h2>
<div class="callout {"ok" if none_changed else "warn"}"><p><b>{"No conclusion drawn from these items changes." if none_changed else "Some conclusions change; see the items marked as a large change."}</b>
{"No test behind Fig. 2-6 changes significance, effect-size category or direction. " if none_changed else ""}What moves is detector-level: event counts, timing offsets, hit rates and
d&prime; of individual detectors, and the velocity coverage in Table 3.{reconcile}{methods}</p></div>
{result_tiles}
<h3>Item by item</h3>
{scorecard(items)}
</section>"""

    agree, total = committed_agreement(bundle)
    checks = f"""
<section id="checks"><h2>Published code against the published article</h2>
<p class="lede">The published-code side is the released code, run again. It reproduces the authors' own committed notebook output in {agree} of {total} checked
quantities, yet the published article differs from that same code in the places below. Where the two disagree, the released code is the reference, as in the audit.
None of these differences involves v1.0.</p>
{checks_table(bundle)}
<h3>What the differences are</h3>
{baseline_notes(bundle, numbers, items)}
{published_originals(items, published_dir)}
</section>"""

    method = f"""
<section id="method"><h2>How this was made</h2>
<dl class="defs">
<dt>Published figures and tables</dt><dd>Cropped from rendered pages of the published PDF (<code>comparison_render_pdf.ps1</code>, <code>comparison_published_crops.py</code>) and kept, collapsed, in the section above.</dd>
<dt>Figures</dt><dd>The cells of <code>analysis/_article_results/lund2013/detector_analysis/fig1</code> to <code>fig6</code> that draw each figure, executed unchanged (<code>comparison_figures.py</code>);
the cells that load data are replaced by each arm's cached data. Images are written through headless Chrome because kaleido cannot start in this environment. One adapter applies Fig. 1's
detector colors by name: <code>feature_comparison</code> has parsed its <code>colors</code> keys as event labels since 0.2.0 (V-15), so the notebook's call would otherwise recolor the figure.</dd>
<dt>Tables</dt><dd>Tables 2 to 4 are the audit bundle's values (the same code as <code>label_distribution</code>, <code>event-features</code> and <code>fig3</code>), laid out as published.
Table 1 is read from the detector classes (threshold type) and from the events each detector produced on the 20 image recordings.</dd>
<dt>Effect sizes</dt><dd>Cohen's d (pooled SD), as in the audit. For figures, d compares each detector's per-recording values between the two sides.</dd>
<dt>Environment</dt><dd>The pipelines ran under the floor-pinned dependencies (numpy 1.26.4, pandas 2.2.3, scipy 1.11.4), because NH still crashes under current scipy (#35); the figures and this page were built
under the shared environment with plotly 7.0.0. Code state: <code>{esc(commit)}</code>.</dd>
<dt>Not reproduced</dt><dd>The appendices, the HFC dataset, the MN versions of the figures, and the post-hoc tables behind the text's claims about significantly distinct detector subsets, which the audit
re-examines (A-17).</dd>
</dl>
</section>"""

    header = f"""
<header class="top"><h1>{esc(TITLE)}</h1><p>{esc(DESCRIPTION)}</p>
<div class="meta"><span>{datetime.date.today().isoformat()}</span><span>peyes {esc(commit)}</span><span>Lund2013-image</span><span>7 detectors</span><span>published code vs v1.0</span></div></header>"""
    nav = (f'<nav class="topnav" aria-label="Sections"><a href="#about">About</a><a href="#summary">What changed</a>{nav_items}'
           '<a href="#checks">Code vs published article</a><a href="#method">Method</a></nav>')
    return (f'<title>{esc(TITLE)}</title><meta name="claude:viewport-fit-sides" content="cover">{FONTS_LINK}<style>{CSS}{EXTRA_CSS}</style>'
            f'<div class="page">{header}{nav}<main>{about_section(items, bundle, len(rows))}{summary}{sections}{checks}{method}</main>'
            f'<footer>Generated by analysis/_phase_e/article_reproduction/build_comparison_report.py.</footer></div><script>{ZOOM_JS}</script>')


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001 - metadata only
        return "unknown"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--bundle", default=os.path.join(PROCESSED_DATA_DIR, "lund2013", "report_bundle.pkl"))
    parser.add_argument("--figures", required=True)
    parser.add_argument("--published", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    with open(args.bundle, "rb") as f:
        bundle = pickle.load(f)
    with open(os.path.join(args.figures, "numbers.json"), encoding="utf-8") as f:
        numbers = json.load(f)
    items = ci.build_items(bundle, numbers)
    html_text = page(items, bundle, numbers, args.published, args.figures, git_commit()).encode("ascii", "xmlcharrefreplace").decode("ascii")
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(html_text)
    print(f"wrote {args.out} ({len(html_text) / 1024 / 1024:.1f} MB)")


if __name__ == "__main__":
    main()
