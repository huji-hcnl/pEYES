"""
Builds the mid-level comparison report: the six figures and four tables of the article's main text (Nir & Deouell, 2026),
each as printed (left) and regenerated with the Phase E fixes merged, "pEYES v1.0" (right), with what changed, which fixes
explain it, and how it relates to the CHANGELOG and to the full audit (build_report.py). One self-contained page.

Inputs (all produced earlier, none recomputed here):
    --bundle     the audit's lund2013 report bundle (lund2013_report_data.py); defaults to the one under PEYES_ANALYSIS_BASE_DIR
    --figures    comparison_figures.py's output directory (pub/figN.png, new/figN.png, numbers.json)
    --published  comparison_published_crops.py's output directory (figN.png, tableN.png)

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
from typing import Dict, List

from PIL import Image

from analysis._phase_e.article_reproduction import comparison_items as ci
from analysis._phase_e.article_reproduction import report_common as rc
from analysis._phase_e.article_reproduction.lund2013_helpers import PROCESSED_DATA_DIR
from analysis._phase_e.article_reproduction.report_style import CSS, FONTS_LINK, chip, esc, table, th

TITLE = "Article vs pEYES v1.0"
DESCRIPTION = ("The six figures and four tables of Nir and Deouell (2026) beside the same items regenerated with the Phase E "
               "fixes merged (pEYES v1.0), with what changed.")
AUDIT_URL = "https://claude.ai/artifact/WDyPzC3upEd6vsgY5dYBwk"
IMAGE_WIDTH = 1700

# layout: a wide page with a sticky index bar; every item is a two-column [printed | v1.0] pair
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
.pane.v1 > .cap{color:var(--new)}
.pane > .cap small{font:400 11px/1.2 var(--sans);letter-spacing:0;color:var(--faint)}
.pane .plate{background:var(--plate);flex:1;display:flex;align-items:flex-start}
.facts{grid-template-columns:repeat(4,minmax(0,1fr))}
.pane table{font-size:12px}
.pane th,.pane td{padding:4px 6px}
table.t3 td.crit{font:400 12px var(--sans);text-align:right;white-space:nowrap}
table.t3 td.k{color:var(--muted);font-size:11.5px}
table.t4 td.n,table.t2 td.n{font-size:11px;padding:3px 4px}
table.t4 td small{font-size:9.5px;line-height:1.15;white-space:nowrap}
table.t4 th,table.t2 th{padding:4px 4px;font-size:9.5px;letter-spacing:.03em}
.cmp.wide-right{grid-template-columns:minmax(0,10fr) minmax(0,11fr)}
.scorecard{min-width:760px}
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
.read .caveat{border-left:3px solid var(--warn);background:var(--warn-bg);padding:7px 11px;margin:8px 0;font-size:13px}
details.rerun{margin:8px 0}
details.rerun .inner{padding:8px 12px 12px}
details.rerun .plate{background:var(--plate);max-width:900px}
.scorecard td:first-child{white-space:nowrap;font-weight:600}
.scorecard td a{color:var(--ink);text-decoration:none;border-bottom:1px solid var(--rule)}
.scorecard td a:hover{border-bottom-color:var(--new)}
.scorecard td.fx{font-size:12px;color:var(--muted)}
.zoom-overlay{position:fixed;inset:0;z-index:30;background:color-mix(in srgb,var(--bg) 90%,transparent);overflow:auto;padding:max(16px,env(safe-area-inset-top,0px)) 16px 24px;cursor:zoom-out}
.zoom-overlay img{display:block;max-width:none;width:auto;margin:0 auto;background:var(--plate);box-shadow:0 2px 24px rgba(0,0,0,.35)}
.legend3{display:flex;flex-wrap:wrap;gap:6px 22px;font-size:13px;color:var(--muted);margin:10px 0 0}
.legend3 b{color:var(--ink)}
@media (max-width:1000px){.facts{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media (max-width:900px){
  .cmp,.cmp.wide-right,.read{grid-template-columns:minmax(0,1fr)}
  header.top h1{font-size:28px}
}
@media (max-width:520px){.facts{grid-template-columns:minmax(0,1fr)}}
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

FIX_ROWS = [
    ("C-1", "Event velocities and accelerations used a transform that saturates near 180 deg/s.",
     "Open as a known issue in CHANGELOG 0.2.0 (\"Angular velocity is computed with the wrong transform\"). v1.0 closes it.", "Table 3"),
    ("D-29", "I-VT and I-VVT converted their deg/s thresholds to px/s with the spatial-extent transform, so 45 deg/s ended about 5.5% too high at Lund2013 geometry.",
     "Not in the CHANGELOG.", "I-VT, I-VVT and I-DVT in Fig. 1-6 and Table 4"),
    ("D-16", "Engbert's axial velocity used a different span and normaliser than Engbert and Kliegl's formula.",
     "Not in the CHANGELOG.", "Engbert in Fig. 1-6 and Table 4"),
    ("D-2, D-5, D-6, D-7, D-8", "NH: peak-threshold seeding used argmin for argmax, spans overwrote blink labels, plus low-rate window, empty-slice and unbounded onset-search fixes.",
     "D-6 is the CHANGELOG 0.2.0 known issue \"NHDetector raises at sampling rates of roughly 120 Hz and below\". The others are not in the CHANGELOG.",
     "NH in Table 1, Fig. 1-6 and Table 4"),
    ("D-5, D-24", "REMoDNaV: spans overwrote blink labels; label spans were written inclusively, so consecutive events overlapped by a sample.",
     "Not in the CHANGELOG.", "{REMODNAV}"),
    ("D-11", "I-DVT's smooth-pursuit catch-all also took samples whose velocity is undefined.", "Not in the CHANGELOG.", "I-DVT"),
    ("D-10", "I-DT and I-DVT left the last samples of a trial unlabeled.",
     "In CHANGELOG [Unreleased] > Fixed (\"no effect on any reported result\") and already on <code>dev</code>. The published-code arm undoes it so it matches what the article ran.",
     "I-DT and I-DVT, slightly"),
    ("D-28, #35", "NHDetector crashes under recent scipy when a blink NaN sits near a trial's edge.",
     "In CHANGELOG [Unreleased] > Known issues. Still open in v1.0, so the pipelines ran under the floor-pinned dependencies.", "Environment only"),
]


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


def item_section(item: ci.Item, published_dir: str, figures_dir: str) -> str:
    key = item.key
    printed = zoom_img(os.path.join(published_dir, f"{key}.png"), f"{short(item)} as printed in the article")
    if item.right_html is not None:
        right = item.right_html
    else:
        right = f'<div class="plate">{zoom_img(os.path.join(figures_dir, "new", f"{key}.png"), f"{short(item)} regenerated with the Phase E fixes merged")}</div>'
    cmp_html = (
        f'<div class="cmp{" wide-right" if key in ("table2", "table4") else ""}">'
        f'<div class="pane printed"><div class="cap">Printed article<small>p. {item.page}</small></div><div class="plate">{printed}</div></div>'
        f'<div class="pane v1"><div class="cap">pEYES v1.0<small>regenerated</small></div>{right}</div></div>')
    caveats = "".join(f'<div class="caveat">{c}</div>' for c in item.caveats)
    rerun = ""
    if item.kind == "Figure":
        extra = (" It reproduces the printed figure except REMoDNaV (see the note above)." if key == "fig6"
                 else " It matches the printed figure, so the difference on the right comes from the code, not from the drawing.")
        rerun = (f'<details class="rerun"><summary>Same figure code on the published code (what the article ran)</summary><div class="inner">'
                 f'<p class="note">The authors\' notebook cells, executed unchanged on the audit\'s published arm.{extra}</p>'
                 f'<div class="plate">{zoom_img(os.path.join(figures_dir, "pub", f"{key}.png"), f"{short(item)} regenerated with the published code")}</div></div></details>')
    bullets = "".join(f"<li>{b}</li>" for b in item.bullets)
    return (
        f'<section class="item" id="{anchor(item)}"><h2>{short(item)}<span class="ref">p. {item.page}</span>{chip(*item.verdict)}</h2>'
        f'<p class="sub">{item.title}</p>{cmp_html}'
        f'<div class="read"><div><h4>What changed</h4><ul>{bullets}</ul></div>'
        f'<div><h4>Why</h4><p class="note">{item.fixes}</p><p class="note">{esc(item.audit)}</p>{caveats}</div></div>{rerun}</section>')


def scorecard(items: List[ci.Item]) -> str:
    rows = []
    for it in items:
        rows.append(f'<tr><td><a href="#{anchor(it)}">{short(it)}</a></td><td class="c">{chip(*it.verdict)}</td><td>{it.headline}</td>'
                    f'<td class="fx">{it.fixes.replace("Fixes behind the moves: ", "").replace("Fix behind the moves: ", "")}</td></tr>')
    return table([th("Item"), th("Against published code", "c"), th("What moves"), th("Fixes involved")], rows, classes="scorecard wrap")


def checks_table(bundle: dict) -> str:
    wanted = [("Fig. 2 / Appendix D2", "Fig. 2: Friedman Q"), ("Table 4 / Fig. 3 / Appendix F2", "Fig. 3: Kruskal-Wallis H"),
              ("Table 4", "Table 4: hit rate, RTO and RTD cells"), ("Fig. 4 / Appendix G2", "Fig. 4: Friedman Q"),
              ("Fig. 5 / Appendix H2", "Fig. 5: Friedman Q"), ("Fig. 6 / Appendix L3", "Fig. 6: Wilcoxon W, N and medians")]
    rows = []
    for item_key, label in wanted:
        recs = [c for c in bundle["checks"] if c["item"] == item_key]
        if item_key == "Fig. 6 / Appendix L3":
            recs = [c for c in recs if c["measure"].startswith("Saccade")]          # Fig. 6 is the saccade figure; fixations are Appendix L
        printed = [c for c in recs if c["printed_ok"] is not None]
        exact = [c for c in recs if c["exact_ok"] is not None]

        def ratio(sub: list, field: str) -> str:
            if not sub:
                return "-"
            ok = sum(1 for c in sub if c[field])
            return chip(f"{ok}/{len(sub)}", "ok" if ok == len(sub) else "warn")

        rows.append(f'<tr><td>{label}</td><td class="c">{ratio(printed, "printed_ok")}</td><td class="c">{ratio(exact, "exact_ok")}</td></tr>')
    # Fig. 2: which printed Q values differ, and are they the other column's value (Appendix D2 prints MCC and 1-NLD transposed)?
    d2 = {(r["measure_key"], r["gt"]): r for r in bundle["omnibus"] if r["item"] == "Fig. 2 / Appendix D2"}
    counterpart = {"mcc": "complement_nld", "complement_nld": "mcc"}
    differ = [k for k, r in d2.items() if r["published"] is not None and not rc.reproduces_published(r["arms"]["pub"]["stat"], r["published"], 1)]
    swapped = [k for k in differ if k[0] in counterpart and rc.reproduces_published(d2[(counterpart[k[0]], k[1])]["arms"]["pub"]["stat"], d2[k]["published"], 1)]
    note = (f'<p class="note">Fig. 2: {len(differ)} of the {len(d2)} printed Q values differ from the code, and {len(swapped)} of those equal the other column\'s code value '
            "(Appendix D2 prints the MCC and 1-NLD columns transposed). The other printed-value differences are explained in the item notes.</p>")
    # the few values that differ from the authors' committed output
    resid = [c for item_key, _ in wanted for c in bundle["checks"] if c["item"] == item_key and c["exact_ok"] is False
             and (item_key != "Fig. 6 / Appendix L3" or c["measure"].startswith("Saccade"))]
    omni = [c for c in resid if c["kind"] == "omnibus"]
    align = [c for c in resid if c["kind"] == "alignment"]
    if resid:
        largest = max((abs(c["computed"] - c["exact"]) for c in omni if isinstance(c["exact"], float)), default=0.0)
        scoped = (all("Saccade" in c["measure"] for c in omni)
                  and all(c["measure"].split()[0] in ("nh", "remodnav") and "saccade" in c["measure"] for c in align))
        note += (f'<p class="note">Against the authors\' committed output, {len(omni)} Kruskal-Wallis values (largest difference {largest:.2f} in H) and {len(align)} Table 4 cells '
                 + ("(NH and REMoDNaV) differ slightly, all on saccade boundaries. The audit reads this as a few boundary samples moving under a different numerical library stack."
                    if scoped else "differ; see the audit's list of residual differences.") + "</p>")
    return table([th("Quantity behind the item"), th("Published code equals the printed value", "c"),
                  th("Published code equals the authors' committed output", "c")], rows) + note


def remodnav_reach(bundle: dict, numbers: dict) -> str:
    """ What D-5 and D-24 do to the ten items, measured: REMoDNaV is the one detector they touch alone. """
    f1 = bundle["fig1"]
    d1 = max(abs(f1[e]["detectors"]["remodnav"]["change"][k]) for e in ("fixation", "saccade") for k in ("duration_d", "amplitude_d"))
    counts_same = all(f1[e]["detectors"]["remodnav"]["change"]["n_change_pct"] == 0 for e in ("fixation", "saccade"))
    pub, new = numbers["pub"], numbers["new"]
    d2 = max(abs(new["fig2_agreement_RA"][m]["remodnav"]["mean"] - pub["fig2_agreement_RA"][m]["remodnav"]["mean"]) for m in pub["fig2_agreement_RA"])
    d45 = max(abs(new["fig4_5_boundary_RA"][e][c]["at5"]["remodnav"]["mean"] - pub["fig4_5_boundary_RA"][e][c]["at5"]["remodnav"]["mean"])
              for e in ("fixation", "saccade") for c in ("onset", "offset"))
    d6 = max(abs(new["fig6_saccade"][g][b]["remodnav"]["median"] - pub["fig6_saccade"][g][b]["remodnav"]["median"]) for g in ("RA", "MN") for b in ("onset", "offset"))
    cells = [c for c in bundle["alignment_cells"] if c["item"] == "Table 4" and c["detector"] == "remodnav"]

    def shown(arm: dict) -> tuple:
        return round(100 * arm["hit_rate"], 1), round(arm["RTO"], 1), round(arm["RTD"], 1)

    moved = sum(1 for c in cells for j in range(3) if shown(c["arms"]["pub"])[j] != shown(c["arms"]["new"])[j])
    fig45 = max(d45, d6)
    return (f"REMoDNaV: next to nothing. Event counts {'are unchanged' if counts_same else 'move'}, Fig. 1 distributions shift by less than d = {d1 + 0.005:.2f}, "
            f"Fig. 2 means by less than {d2 + 0.0005:.3f}, Fig. 4 to 6 {'not at all' if fig45 == 0 else f'by at most {fig45:.2f}'}, and "
            f"{moved} of its {3 * len(cells)} Table 4 values {'moves' if moved == 1 else 'move'}.")


def fixes_table(remodnav_text: str) -> str:
    rows = [f'<tr><td class="mono">{esc(i)}</td><td>{esc(w)}</td><td>{c}</td><td>{esc(r.replace("{REMODNAV}", remodnav_text))}</td></tr>'
            for i, w, c, r in FIX_ROWS]
    return table([th("Fix"), th("What was wrong"), th("CHANGELOG"), th("Reaches")], rows, classes="wrap")


def page(items: List[ci.Item], bundle: dict, numbers: dict, facts: dict, published_dir: str, figures_dir: str, commit: str) -> str:
    n = {"Visible change": 0, "Slight change": 0, "Unchanged": 0}
    for it in items:
        n[it.verdict[0]] += 1
    # the tests behind Fig. 2-6 (Lund2013): did any change significance, effect-size category or direction?
    behind = {"Fig. 2 / Appendix D2", "Table 4 / Fig. 3 / Appendix F2", "Fig. 4 / Appendix G2", "Fig. 5 / Appendix H2", "Fig. 6 / Appendix L3"}
    rows = [r for r in bundle["omnibus"] if r["item"] in behind and r["arms"].get("pub") and r["arms"].get("new")]
    flips = sum(1 for r in rows if r["flags"]["sig_flip"])
    shifts = sum(1 for r in rows if r["flags"]["category_shift"])
    signs = sum(1 for r in rows if r["flags"]["sign_change"])
    friedman = [r for r in rows if r["test"] == "Friedman"]
    leader_changes = sum(1 for r in friedman if max(r["arms"]["pub"]["mean_ranks"], key=r["arms"]["pub"]["mean_ranks"].get)
                         != max(r["arms"]["new"]["mean_ranks"], key=r["arms"]["new"]["mean_ranks"].get))
    t4 = facts["table4"]
    cave_items = [it for it in items if it.caveats]
    new_findings = [it for it in items if it.key in ("fig6", "table1") and it.caveats]       # not in the audit yet
    new_text = " and ".join({"fig6": "Fig. 6 (REMoDNaV's d&prime;)", "table1": "Table 1 (I-DT's blink mark)"}[it.key] for it in new_findings)
    sections = "".join(item_section(it, published_dir, figures_dir) for it in items)
    nav_items = "".join(f'<a href="#{anchor(it)}">{short(it)}</a>' for it in items)
    none_changed = not (flips or shifts or signs)

    summary = f"""
<section id="summary"><h2>What changed</h2>
<p class="lede">Each figure and table of the article's main text appears twice below: as printed (left) and regenerated with the Phase E fixes
merged, which this page calls pEYES v1.0 (right). The figures are drawn by the authors' own notebook cells and the tables recomputed by their own
analysis code, all on the Lund2013 image recordings with seven detectors. A third state, the published code re-run, is the baseline for "what
changed": it is the released code as the article ran it, so any difference to v1.0 comes from the fixes.</p>
<dl class="facts">
  <div><dt>Items regenerated</dt><dd>{len(items)}<small>6 figures, 4 tables</small></dd></div>
  <div><dt>Visible change</dt><dd>{n["Visible change"]}<small>a detector moves by a small effect or more, or a count by 5%</small></dd></div>
  <div><dt>Slight change</dt><dd>{n["Slight change"]}<small>every change below a small effect</small></dd></div>
  <div><dt>Unchanged</dt><dd>{n["Unchanged"]}<small>raw annotations and descriptive table</small></dd></div>
  <div><dt>Tests behind Fig. 2-6</dt><dd>{len(rows)}<small>{flips} change significance, {shifts} change effect-size category, {signs} change direction</small></dd></div>
  <div><dt>Top-ranked detector changes</dt><dd>{leader_changes} of {len(friedman)}<small>Friedman tests; none is a significant overtake (audit)</small></dd></div>
  <div><dt>Table 4 cells at a small effect</dt><dd>{len(t4["meaningful"])} of {len(t4["comparable"])}<small>Cohen's |h| or |d| of 0.2 or more</small></dd></div>
  <div><dt>Printed differs from released code</dt><dd>{len(cave_items)} of {len(items)}<small>items carry a note (orange bar) where the printed article disagrees with the code before any fix</small></dd></div>
</dl>
<div class="callout {"ok" if none_changed else "warn"}"><p><b>{"No conclusion drawn from these items changes." if none_changed else "Some conclusions change; see the items."}</b>
{"No test behind Fig. 2-6 changes significance, effect-size category or direction." if none_changed else ""} What moves is detector-level: event counts, timing offsets, hit rates and
d&prime; of individual detectors, and the velocity coverage in Table 3. Two sentences of the Methods text next to Table 3 would need new numbers, because C-1 changes the velocities that
table counts.</p></div>
<div class="callout warn"><p><b>{new_text if new_text else "Nothing new"} disagree{"s" if len(new_findings) == 1 else ""} with the released code before any fix, and the audit does not list {"it" if len(new_findings) == 1 else "them"} yet.</b>
Each is marked in its item. Where the printed article and the released code differ, this page treats the released code as the reference, as the audit does.</p></div>
<h3>Item by item</h3>
{scorecard(items)}
<p class="legend3"><span><b>Printed</b> the article as published</span><span><b>Published code</b> the released code, re-run (the audit's "published" arm)</span><span><b>v1.0</b> every Phase E fix merged (the audit's "corrected" arm)</span></p>
</section>"""

    relation = f"""
<section id="relation"><h2>CHANGELOG and audit</h2>
<p class="lede">This report uses the audit's numbers and its fix IDs, and does not contradict the CHANGELOG. The CHANGELOG says the 0.2.x releases leave the
publication results unchanged from v0.1.0. That is the published-code column here, with D-10 undone because D-10 already sits on <code>dev</code>
(CHANGELOG [Unreleased]); the baseline check below shows how closely it reproduces the article. v1.0 is a different, unreleased code state: the Phase E detectors
live in <code>analysis/_phase_e/</code> and are not in <code>peyes/</code> yet, so the CHANGELOG has no entry for them.</p>
{fixes_table(remodnav_reach(bundle, numbers))}
<p class="note">If the fixes ship as v1.0, its CHANGELOG entry needs a section on changed results. The items above are the evidence for it: Table 3 (two Methods sentences),
Table 4 (the cells in the daggered table), and the detector-level moves in Fig. 1-6. The full audit, with every omnibus and post-hoc test and the A-17 post-hoc finding, is
<a href="{AUDIT_URL}" target="_blank" rel="noopener">pEYES Result Audit</a>.</p>
</section>"""

    checks = f"""
<section id="checks"><h2>Does the baseline reproduce the article?</h2>
<p class="lede">A comparison is only as good as its published-code column. The quantities behind each item were checked against the printed value (to its printed
precision) and against the exact output the authors committed in their notebooks. Figures 1 to 5 were also compared with the printed figures by eye, side by side
at page size, and the published-code re-runs match them closely. Fig. 6 matches except for REMoDNaV.</p>
{checks_table(bundle)}
<p class="note">Where the printed article and the released code disagree, the released code is the reference: the differences are listed in the item notes and in the audit, and none involves the fixes.</p>
</section>"""

    method = f"""
<section id="method"><h2>How this was made</h2>
<dl class="defs">
<dt>Printed originals</dt><dd>Cropped from rendered pages of the published PDF (<code>comparison_render_pdf.ps1</code>, <code>comparison_published_crops.py</code>). Tables include their printed caption.</dd>
<dt>Figures</dt><dd>The cells of <code>analysis/_article_results/lund2013/detector_analysis/fig1</code> to <code>fig6</code> that draw each figure, executed unchanged (<code>comparison_figures.py</code>);
the cells that load data are replaced by each arm's cached data. Images are written through headless Chrome because kaleido cannot start in this environment. One adapter applies Fig. 1's
detector colors by name: <code>feature_comparison</code> has parsed its <code>colors</code> keys as event labels since 0.2.0 (V-15), so the notebook's call would otherwise recolor the figure.</dd>
<dt>Tables</dt><dd>Tables 2 to 4 are the audit bundle's values (the same code as <code>label_distribution</code>, <code>event-features</code> and <code>fig3</code>), laid out as printed.
Table 1 is read from the detector classes (threshold type) and from the events each detector produced on the 20 image recordings.</dd>
<dt>Effect sizes</dt><dd>Cohen's d (pooled SD) and h with 0.2 as "small", as in the audit. For figures, d compares each detector's per-recording values between the arms.</dd>
<dt>Environment</dt><dd>The pipelines ran under the floor-pinned dependencies (numpy 1.26.4, pandas 2.2.3, scipy 1.11.4), because NH still crashes under current scipy (#35); the figures and this page were built
under the shared environment with plotly 7.0.0. Code state: <code>{esc(commit)}</code>.</dd>
<dt>Not reproduced</dt><dd>The appendices, the HFC dataset, the MN versions of the figures, and the post-hoc tables behind the text's claims about significantly distinct detector subsets, which the audit
re-examines (A-17).</dd>
</dl>
</section>"""

    header = f"""
<header class="top"><h1>{esc(TITLE)}</h1><p>{esc(DESCRIPTION)}</p>
<div class="meta"><span>{datetime.date.today().isoformat()}</span><span>peyes {esc(commit)}</span><span>Lund2013-image</span><span>7 detectors</span><span>published code vs v1.0</span></div></header>"""
    nav = (f'<nav class="topnav" aria-label="Sections"><a href="#summary">Summary</a>{nav_items}<a href="#relation">CHANGELOG and audit</a>'
           '<a href="#checks">Baseline check</a><a href="#method">Method</a></nav>')
    return (f'<title>{esc(TITLE)}</title><meta name="claude:viewport-fit-sides" content="cover">{FONTS_LINK}<style>{CSS}{EXTRA_CSS}</style>'
            f'<div class="page">{header}{nav}<main>{summary}{sections}{relation}{checks}{method}</main>'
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
    items, facts = ci.build_items(bundle, numbers)
    html_text = page(items, bundle, numbers, facts, args.published, args.figures, git_commit()).encode("ascii", "xmlcharrefreplace").decode("ascii")
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(html_text)
    print(f"wrote {args.out} ({len(html_text) / 1024 / 1024:.1f} MB)")


if __name__ == "__main__":
    main()
