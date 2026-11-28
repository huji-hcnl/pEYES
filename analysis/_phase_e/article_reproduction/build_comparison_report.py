"""
Builds the mid-level comparison report: the six figures and four tables of the article's main text (Nir & Deouell, 2026), each
as published (left, cropped from the article) and regenerated with the pEYES v1.0 package, "pEYES v1.0" (right), with a mark for
how much changed against the published value, and what changed and why. One self-contained page.

Inputs (all produced earlier, none recomputed here):
    --bundle     the audit's lund2013 report bundle (lund2013_report_data.py); defaults to the one under PEYES_ANALYSIS_BASE_DIR
    --figures    comparison_figures.py's output directory (new/figN.png for the v1.0 figures, numbers.json for the numbers behind them)
    --published  comparison_published_crops.py's output directory (figN.png, tableN.png): the published figures and tables, the left pane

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
from analysis._phase_e.article_reproduction import comparison_published_crops as crops
from analysis._phase_e.article_reproduction.lund2013_helpers import PROCESSED_DATA_DIR
from analysis._phase_e.article_reproduction.report_style import CSS, FONTS_LINK, chip, esc, table, th

TITLE = "Article vs pEYES v1.0"
DESCRIPTION = ("The six figures and four tables of Nir and Deouell (2026) as published and regenerated with pEYES v1.0, "
               "with what changed.")
AUDIT_URL = ci.AUDIT_URL
IMAGE_WIDTH = 1700

# layout: a wide page with a sticky index bar; every item is a two-column [published | v1.0] pair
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
.facts.marks{grid-template-columns:repeat(5,minmax(0,1fr))}
.chip.large{background:var(--warn-bg);color:var(--bad);box-shadow:inset 0 0 0 1px color-mix(in srgb,var(--bad) 40%,transparent)}
.pane table{font-size:12px}
.pane th,.pane td{padding:4px 6px}
table.t3 td.crit{font:400 12px var(--sans);text-align:right;white-space:nowrap}
table.t3 td.k{color:var(--muted);font-size:11.5px}
table.t4 td.n,table.t2 td.n{font-size:10.5px;padding:3px 3px}
table.t4 td small{font-size:9px;line-height:1.15;white-space:nowrap}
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
.read{display:grid;grid-template-columns:minmax(0,3fr) minmax(0,2fr);gap:18px;margin:6px 0}
.read h4{margin:8px 0 4px;font:600 12px/1.3 var(--sans);letter-spacing:.07em;text-transform:uppercase;color:var(--muted)}
.read ul{margin:4px 0;padding-left:18px}.read li{margin:5px 0}
.read p{margin:4px 0}
.terms{margin:8px 0 4px;max-width:96ch}
.terms dt{white-space:nowrap}
.terms dd b{color:var(--ink)}
.scorecard td:first-child{white-space:nowrap;font-weight:600}
.scorecard td a{color:var(--ink);text-decoration:none;border-bottom:1px solid var(--rule)}
.scorecard td a:hover{border-bottom-color:var(--new)}
.zoom-overlay{position:fixed;inset:0;z-index:30;background:color-mix(in srgb,var(--bg) 90%,transparent);overflow:auto;padding:max(16px,env(safe-area-inset-top,0px)) 16px 24px;cursor:zoom-out}
.zoom-overlay img{display:block;max-width:none;width:auto;margin:0 auto;background:var(--plate);box-shadow:0 2px 24px rgba(0,0,0,.35)}
@media (max-width:1100px){.facts.about,.facts.marks{grid-template-columns:repeat(3,minmax(0,1fr))}}
@media (max-width:1000px){.facts,.facts.marks{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media (max-width:900px){
  .cmp,.read{grid-template-columns:minmax(0,1fr)}
  header.top h1{font-size:28px}
}
@media (max-width:520px){.facts,.facts.about,.facts.marks{grid-template-columns:repeat(2,minmax(0,1fr))}}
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
    ("Slight change", "info", f"the largest change is below {ci.SLIGHT_PCT:g}%."),
    ("Visible change", "warn", f"the largest change is {ci.SLIGHT_PCT:g}% to {ci.LARGE_PCT:g}%."),
    ("Large change", "large", f"the largest change is above {ci.LARGE_PCT:g}%, and the article's conclusions still hold."),
    ("Contradicting finding", "bad", "a statistical test changes significance, or an effect changes sign."),
]

def item_section(item: ci.Item, figures_dir: str, published_dir: str) -> str:
    key = item.key
    published = (f'<div class="pane pub"><div class="cap">Published<small>article, p. {item.page}</small></div>'
                 f'<div class="plate">{zoom_img(os.path.join(published_dir, f"{key}.png"), f"{short(item)} as published in the article")}</div></div>')
    body = item.right_html if item.right_html is not None else (
        f'<div class="plate">{zoom_img(os.path.join(figures_dir, "new", f"{key}.png"), f"{short(item)} regenerated with pEYES v1.0")}</div>')
    regenerated = f'<div class="pane new"><div class="cap">pEYES v1.0<small>the pEYES v1.0 package</small></div>{body}</div>'
    read = ""
    if item.changed:
        read = (f'<div class="read"><div><h4>What changed</h4><p>{item.changed}</p></div>'
                f'<div><h4>Why</h4><p>{item.why}</p></div></div>')
    return (f'<section class="item" id="{anchor(item)}"><h2>{short(item)}<span class="ref">p. {item.page}</span>{chip(*item.verdict)}</h2>'
            f'<p class="sub">{item.title}</p><div class="cmp">{published}{regenerated}</div>{read}</section>')


def scorecard(items: List[ci.Item]) -> str:
    """ One row per item: its mark, with the largest change that sets it underneath. """
    rows = [f'<tr><td><a href="#{anchor(it)}">{short(it)}</a></td><td class="c">{chip(*it.verdict)}'
            f'{f"<small>{ci.pct_text(it.peak[0])}</small>" if it.peak[0] > 0 else ""}</td><td>{it.summary}</td></tr>' for it in items]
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
    terms = ('<dl class="defs terms"><dt>Published</dt><dd>a figure, table or value as it appears in the article; for Fig. 1 to 5, whose numbers the article does not print, the value produced by the article&rsquo;s released code</dd>'
             '<dt>v1.0</dt><dd>the pEYES v1.0 package, run as a user would run it (<code>create_detector</code>, <code>create_events</code>)</dd></dl>')
    measures = ('<dl class="defs terms"><dt>Relative change</dt><dd>counts (Table 2), event counts, medians of durations and amplitudes (Fig. 1), '
                'agreement (Fig. 2), d&prime; (Fig. 4 to 6)</dd>'
                '<dt>Percentage points</dt><dd>hit rates (Table 4), coverage (Table 3)</dd>'
                f'<dt>Share of {ci.TIMING_WINDOW} samples</dt><dd>timing offsets and their spread (Table 4, Fig. 3); {ci.TIMING_WINDOW} samples is the '
                'tolerance of the article\'s boundary figures (Fig. 4 to 6)</dd>'
                '<dt>Share of marks</dt><dd>the marks of Table 1 that change</dd></dl>')
    marks = "".join(f"<dt>{chip(mark, kind)}</dt><dd>{text}</dd>" for mark, kind, text in MARKS)
    near_zero = ", ".join(f"|{m.replace(chr(39), '&prime;')}| below {v:g}" for m, v in ci.NEAR_ZERO.items())
    return ('<section id="about"><h2>About this report</h2>'
            '<p class="lede">Each figure and table of the main article (appendices excluded) is shown as published (left) '
            'and regenerated with pEYES v1.0 (right). For a comprehensive and detailed audit of the differences, including the appendices, see the '
            f'<a href="{AUDIT_URL}" target="_blank" rel="noopener">pEYES Result Audit</a>.</p>'
            f'{scope}{terms}<h3>How each item is marked</h3>'
            '<p class="note">The mark is the largest percent change the item shows between the published value and v1.0, measured on what the item shows '
            '(<a href="#method">How this was made</a> says where the published values come from):</p>'
            f'{measures}<p class="note">A cell whose published value is near zero ({near_zero}) is skipped when taking the largest change, because a relative change '
            f'from almost nothing says nothing; the text of the item names any cell skipped.</p><dl class="defs terms">{marks}</dl></section>')


def page(items: List[ci.Item], bundle: dict, published_dir: str, figures_dir: str, commit: str) -> str:
    counts = {mark: 0 for mark, _, _ in MARKS}
    for it in items:
        counts[it.verdict[0]] += 1
    # the tests behind Fig. 2 to 6 (Lund2013): did any change significance, effect-size category or direction?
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
    best = max(items, key=lambda it: it.peak[0])
    broken = sum(1 for s in bundle["table3"]["text_statements"] if abs(s["corrected"] - s["shipped"]) > 0.005)
    words = {1: "One sentence", 2: "Two sentences", 3: "Three sentences"}
    none_changed = not (flips or signs)
    sections = "".join(item_section(it, figures_dir, published_dir) for it in items)
    nav_items = "".join(f'<a href="#{anchor(it)}">{short(it)}</a>' for it in items)

    methods = (f" {words.get(broken, f'{broken} sentences')} of the Methods text next to Table 3 would need new numbers, because the fixed "
               "angular-velocity calculation changes the velocities that table counts." if broken else "")
    outside = [short(it) for it in items if it.outside_v1]
    outside_text = (f" Part of the difference in {ci.names_of(outside)} is not v1.0's: the published item disagrees with the article's own numbers or with the "
                    "authors' own output (see the Why of each)." if outside else "")
    mark_tiles = tiles([(mark, counts[mark], f"of {len(items)} items")
                        for mark in ("Contradicting finding", "Large change", "Visible change", "Slight change", "Unchanged")], "marks")
    result_tiles = mark_tiles + tiles([
        ("Tests changing significance", flips, f"of {len(rows)}; {shifts} change effect-size band, {signs} change direction"),
        ("Top-ranked detector changes", f"{leader_changes} of {len(friedman)}", "Friedman tests in which the top-ranked detector differs between the two sides"),
        ("Tables that change", f"{len(changed_tables)} of {n_tables}", " &middot; ".join(f"{short(it)}: {it.cells[0]} of {it.cells[1]} {it.cells[2]}" for it in changed_tables)),
        ("Largest change", ci.pct_text(best.peak[0]), f"{best.peak[1]} in {short(best)}"),
    ])
    summary = f"""
<section id="summary"><h2>What changed</h2>
<div class="callout {"ok" if none_changed else "warn"}"><p><b>{"No conclusion drawn from these items changes." if none_changed else "Some conclusions change; see the items marked as a contradicting finding."}</b>
{"No test behind Fig. 2 to 6 changes significance or the sign of an effect. " if none_changed else ""}Apart from Table 2, what moves is detector-level: event counts, event durations and amplitudes, agreement, timing offsets, hit rates and
d&prime; of individual detectors, and the velocity coverage in Table 3.{methods}{outside_text}</p></div>
{result_tiles}
<h3>Item by item</h3>
{scorecard(items)}
</section>"""

    method = f"""
<section id="method"><h2>How this was made</h2>
<dl class="defs">
<dt>Published figures and tables</dt><dd>Cropped from rendered pages of the published PDF (<code>comparison_render_pdf.ps1</code>, <code>comparison_published_crops.py</code>) and shown as the left pane of each item.</dd>
<dt>Figures</dt><dd>The cells of <code>analysis/_article_results/lund2013/detector_analysis/fig1</code> to <code>fig6</code> that draw each figure, executed unchanged (<code>comparison_figures.py</code>);
the cells that load data are replaced by each arm's cached data. Images are written through headless Chrome because kaleido cannot start in this environment. One adapter applies Fig. 1's
detector colors by name: <code>feature_comparison</code> has parsed its <code>colors</code> keys as event labels since 0.2.0 (V-15), so the notebook's call would otherwise recolor the figure.</dd>
<dt>Tables</dt><dd>Tables 2 to 4 are the audit bundle's values (the same code as <code>label_distribution</code>, <code>event-features</code> and <code>fig3</code>), laid out as published.
Table 1 is read from the detector classes (threshold type) and from the events each detector produced on the 20 image recordings.</dd>
<dt>Marks</dt><dd>Each item's largest percent change between the published value and v1.0, measured as described under About. Tables 1 to 4 print their values, and the published value of Fig. 6 is read off its
median dots (<code>read_fig6_medians</code>: the d&prime; scale from the figure's gridlines, each dot the centre of its color's blob). Fig. 1 to 5 print none of the numbers behind them, so their published value is the
one the article's released code produces (the audit's "published" arm), which the audit compares with the statistics and tables the article prints; the differences it finds are listed there. The statistical tests are the audit's:
the article's analysis recomputed with and without the fixes, compared for significance, direction and effect-size band.</dd>
<dt>Environment</dt><dd>The pipelines ran under the floor-pinned dependencies (numpy 1.26.4, pandas 2.2.3, scipy 1.11.4), because NH stops with a clear error under current scipy on 3 of the 20 recordings (#35); the figures and this page were built
under the shared environment with plotly 7.0.0. Code state: <code>{esc(commit)}</code>.</dd>
<dt>Not reproduced</dt><dd>The appendices, the HFC dataset, the MN versions of the figures, and the post-hoc tables behind the text's claims about significantly distinct detector subsets, which the audit
re-examines (A-17).</dd>
</dl>
</section>"""

    header = f"""
<header class="top"><h1>{esc(TITLE)}</h1><p>{esc(DESCRIPTION)}</p>
<div class="meta"><span>{datetime.date.today().isoformat()}</span><span>peyes {esc(commit)}</span><span>Lund2013-image</span><span>7 detectors</span><span>published vs v1.0</span></div></header>"""
    nav = (f'<nav class="topnav" aria-label="Sections"><a href="#about">About</a><a href="#summary">What changed</a>{nav_items}'
           '<a href="#method">Method</a></nav>')
    return (f'<title>{esc(TITLE)}</title><meta name="viewport" content="width=device-width, initial-scale=1"><meta name="claude:viewport-fit-sides" content="cover">{FONTS_LINK}<style>{CSS}{EXTRA_CSS}</style>'
            f'<div class="page">{header}{nav}<main>{about_section(items, bundle, len(rows))}{summary}{sections}{method}</main>'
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
    items = ci.build_items(bundle, numbers, crops.read_fig6_medians(os.path.join(args.published, "fig6.png")))
    html_text = page(items, bundle, args.published, args.figures, git_commit()).encode("ascii", "xmlcharrefreplace").decode("ascii")
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(html_text)
    print(f"wrote {args.out} ({len(html_text) / 1024 / 1024:.1f} MB)")


if __name__ == "__main__":
    main()
