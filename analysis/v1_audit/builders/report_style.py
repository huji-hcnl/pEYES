"""
Static pieces of the HTML audit report (build_full_statistical_audit.py, report_posthoc.py): the stylesheet, the small HTML/SVG helpers and
the shared display labels. Kept apart from the report's content so build_full_statistical_audit.py reads as the report itself. All colors are theme tokens (light on bare
:root, dark redefined for both the OS preference and an explicit data-theme), so charts and chips follow the theme.
"""
import html
from typing import List, Optional, Sequence

import numpy as np

from analysis.v1_audit.builders import report_common as rc

FONTS_LINK = (
    '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Roboto+Condensed:wght@500;600;700'
    '&family=Roboto+Mono:wght@400;500;700&family=Roboto:ital,wght@0,400;0,500;0,700;1,400&display=swap">'
)

CSS = """
:root{
  --bg:#F3F5F8; --surface:#FFFFFF; --sunken:#EEF1F5; --ink:#17202E; --muted:#546074; --faint:#66738A;
  --rule:#D8DEE6; --rule-soft:#E7EBF0;
  --pub:#2A5A8C; --new:#C55E17;
  --ok:#23744F; --ok-bg:#DFF1E7; --warn:#8F6209; --warn-bg:#F7EBCB; --bad:#A63528; --bad-bg:#F5DEDA;
  --info:#2A5A8C; --info-bg:#E2EBF5; --neutral-bg:#E9EDF2;
  --sans:"Roboto", system-ui, -apple-system, "Segoe UI", Arial, sans-serif;
  --cond:"Roboto Condensed", "Roboto", system-ui, -apple-system, "Segoe UI", Arial, sans-serif;
  --mono:"Roboto Mono", ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
}
@media (prefers-color-scheme: dark){
  :root:not([data-theme="light"]){
    color-scheme:dark;
    --bg:#0D131B; --surface:#141C27; --sunken:#1A2331; --ink:#E5EAF2; --muted:#9BA8BA; --faint:#8593A6;
    --rule:#2A3646; --rule-soft:#212B39;
    --pub:#78AEE3; --new:#F09452;
    --ok:#5CC08F; --ok-bg:#16332A; --warn:#E3B653; --warn-bg:#382D14; --bad:#F08578; --bad-bg:#3B1E1B;
    --info:#78AEE3; --info-bg:#182B41; --neutral-bg:#1F2937;
  }
}
:root[data-theme="dark"]{
  color-scheme:dark;
  --bg:#0D131B; --surface:#141C27; --sunken:#1A2331; --ink:#E5EAF2; --muted:#9BA8BA; --faint:#8593A6;
  --rule:#2A3646; --rule-soft:#212B39;
  --pub:#78AEE3; --new:#F09452;
  --ok:#5CC08F; --ok-bg:#16332A; --warn:#E3B653; --warn-bg:#382D14; --bad:#F08578; --bad-bg:#3B1E1B;
  --info:#78AEE3; --info-bg:#182B41; --neutral-bg:#1F2937;
}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:var(--ink);font:400 14.5px/1.58 var(--sans);-webkit-text-size-adjust:100%}
.shell{display:grid;grid-template-columns:208px minmax(0,1fr);gap:28px;max-width:1920px;margin:0 auto;padding-inline:clamp(16px,1.8vw,28px);padding-block:28px 72px}
nav.index{position:sticky;top:env(safe-area-inset-top,0px);align-self:start;max-height:100vh;overflow-y:auto;padding:4px 0 24px;font-size:13px}
nav.index .brand{font:700 15px/1.25 var(--sans);margin:0 0 14px;letter-spacing:-.005em}
nav.index .brand small{display:block;font:400 11.5px/1.4 var(--sans);color:var(--muted);margin-top:3px;letter-spacing:0}
nav.index h4{margin:16px 0 4px;font:600 11px/1.2 var(--cond);letter-spacing:.08em;text-transform:uppercase;color:var(--faint)}
nav.index a{display:block;color:var(--muted);text-decoration:none;padding:3px 0 3px 10px;border-left:2px solid var(--rule-soft)}
nav.index a:hover,nav.index a:focus-visible{color:var(--ink);border-left-color:var(--pub);outline:none}
main{min-width:0}
header.top{padding-bottom:22px;border-bottom:1px solid var(--rule);margin-bottom:8px}
header.top h1{font:700 34px/1.15 var(--sans);margin:0 0 10px;letter-spacing:-.01em;text-wrap:balance}
header.top p{margin:0;color:var(--muted)}
header.top .meta{display:flex;flex-wrap:wrap;gap:6px 18px;margin-top:14px;font:400 12px/1.4 var(--mono);color:var(--muted)}
section{padding-top:34px}
section > h2{font:700 24px/1.22 var(--sans);margin:0 0 6px;letter-spacing:-.005em;text-wrap:balance}
section > .lede{margin:0 0 18px;color:var(--muted)}
h3{font:700 15.5px/1.3 var(--sans);margin:30px 0 4px}
h3 .ref{font:500 11.5px/1 var(--mono);color:var(--muted);margin-left:4px;padding:2px 6px;border:1px solid var(--rule);border-radius:3px;vertical-align:1px}
h4.sub{font:600 12px/1.3 var(--cond);letter-spacing:.06em;text-transform:uppercase;color:var(--muted);margin:20px 0 6px}
p{margin:8px 0}
.note{color:var(--muted);font-size:13px}
.callout{border-left:3px solid var(--info);background:var(--info-bg);padding:10px 14px;margin:14px 0;font-size:13.5px}
.callout.warn{border-left-color:var(--warn);background:var(--warn-bg)}
.callout.bad{border-left-color:var(--bad);background:var(--bad-bg)}
.callout.ok{border-left-color:var(--ok);background:var(--ok-bg)}
.callout p:first-child{margin-top:0}.callout p:last-child{margin-bottom:0}
.facts{display:grid;grid-template-columns:repeat(auto-fit,minmax(215px,1fr));gap:10px;margin:18px 0}
.facts.facts-4{grid-template-columns:repeat(4,minmax(0,1fr))}
.facts > div{background:var(--surface);border:1px solid var(--rule);padding:12px 14px}
.facts dt{font:600 11px/1.3 var(--cond);letter-spacing:.07em;text-transform:uppercase;color:var(--faint);margin:0 0 4px}
.facts dd{margin:0;font:500 22px/1.2 var(--mono);letter-spacing:-.01em}
.facts dd small{display:block;font:400 12px/1.4 var(--sans);color:var(--muted);letter-spacing:0;margin-top:3px}
ul.findings{margin:10px 0;padding-left:20px}
ul.findings li{margin:6px 0}
.tablewrap{overflow-x:auto;margin:10px 0 6px;border:1px solid var(--rule);background:var(--surface)}
table{border-collapse:collapse;width:100%;font-size:12.5px}
th,td{padding:5px 9px;text-align:left;vertical-align:top;border-bottom:1px solid var(--rule-soft)}
thead th{font:600 11px/1.25 var(--cond);letter-spacing:.06em;text-transform:uppercase;color:var(--muted);background:var(--sunken);border-bottom:1px solid var(--rule);white-space:nowrap;vertical-align:bottom}
thead tr.grp th{text-align:center;border-bottom:1px solid var(--rule-soft);letter-spacing:.08em}
tbody tr:last-child td{border-bottom:0}
td.n,th.n{text-align:right;font-family:var(--mono);font-variant-numeric:tabular-nums;white-space:nowrap}
td.c,th.c{text-align:center}
td small,.sub{display:block;font:400 11px/1.3 var(--sans);color:var(--faint);white-space:nowrap}
h4.sub,p.sub{white-space:normal}
td.n small{font-family:var(--mono)}
table.wrap td small{white-space:normal}
td .gt{font:500 11px/1 var(--mono);color:var(--muted);border:1px solid var(--rule);border-radius:3px;padding:1px 4px}
tr.sep td{border-top:1px solid var(--rule)}
tr.human td{color:var(--muted)}
.pub{color:var(--pub)} .new{color:var(--new)}
td.n .pub,td.n .new{font-weight:500}
td.n b{font-weight:700}
.arrow{color:var(--faint);padding:0 3px}
th.leader-col,td.leader-col{min-width:118px}
.vpair{display:inline-flex;flex-direction:column;align-items:center;gap:1px;line-height:1}
.barrow{color:var(--faint);font-size:11px;line-height:1}
.chip{display:inline-block;font:500 10.5px/1 var(--sans);letter-spacing:.03em;text-transform:none;vertical-align:1px;padding:3px 6px;border-radius:3px;background:var(--neutral-bg);color:var(--muted);box-shadow:inset 0 0 0 1px color-mix(in srgb,currentColor 40%,transparent);white-space:nowrap}
.facts dd .chip{vertical-align:3px}
.marks-grid{display:grid;grid-template-columns:minmax(0,1.15fr) minmax(0,1fr);gap:14px 28px;background:var(--surface);border:1px solid var(--rule);padding:12px 16px;margin:12px 0 16px}
.marks-grid h4.sub{margin:0 0 8px}
.chip.ok{background:var(--ok-bg);color:var(--ok)}
.chip.warn{background:var(--warn-bg);color:var(--warn)}
.chip.large{background:var(--warn-bg);color:var(--bad)}
.chip.bad{background:var(--bad-bg);color:var(--bad)}
.chip.info{background:var(--info-bg);color:var(--info)}
.legend{display:flex;flex-wrap:wrap;gap:6px 20px;font-size:12px;color:var(--muted);margin:8px 0}
.legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px;vertical-align:-1px}
.legend i.pub{background:var(--pub)}.legend i.new{background:var(--new)}
.chartwrap{overflow-x:auto;max-width:820px;margin:10px 0}
svg.chart{display:block;width:100%;min-width:680px;height:auto}
svg.chart text{font:400 11px var(--sans);fill:var(--muted)}
svg.chart .lbl{fill:var(--ink)}
svg.chart .tick{fill:var(--faint);font:400 10px var(--mono)}
svg.chart .grid{stroke:var(--rule-soft);stroke-width:1}
svg.chart .bench{stroke:var(--rule);stroke-width:1;stroke-dasharray:3 3}
svg.chart .rowline{stroke:var(--rule-soft);stroke-width:1}
svg.chart .link{stroke:var(--faint);stroke-width:1.5}
svg.chart .d-pub{fill:var(--pub)} svg.chart .d-new{fill:var(--new)}
details{margin:12px 0;border:1px solid var(--rule);background:var(--surface)}
details > summary{cursor:pointer;padding:9px 12px;font:600 13px var(--sans);list-style-position:inside}
details > summary:focus-visible{outline:2px solid var(--pub);outline-offset:-2px}
details[open] > summary{border-bottom:1px solid var(--rule)}
details > .inner{padding:4px 12px 12px}
code,.mono{font-family:var(--mono);font-size:.92em}
code,footer{overflow-wrap:anywhere}
a{color:var(--pub)}
dl.defs{display:grid;grid-template-columns:max-content minmax(0,1fr);gap:6px 18px;font-size:13px}
dl.defs dt{font-weight:600}dl.defs dd{margin:0;color:var(--muted)}
footer{margin-top:52px;padding-top:16px;border-top:1px solid var(--rule);color:var(--faint);font-size:12px}
@media (max-width:1100px){.facts.facts-4{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media (max-width:980px){
  .shell{grid-template-columns:minmax(0,1fr);gap:0;padding-inline:16px}
  .marks-grid{grid-template-columns:minmax(0,1fr)}
  nav.index{position:static;max-height:none;overflow:visible;padding-bottom:6px;display:flex;flex-wrap:wrap;gap:0 14px;align-items:baseline}
  nav.index .brand{flex-basis:100%}
  nav.index h4{flex-basis:100%;margin-top:8px}
  nav.index a{display:inline-block;border-left:0;padding:2px 0}
  header.top h1{font-size:29px}
}
@media (prefers-reduced-motion: reduce){html{scroll-behavior:auto}}
"""


def esc(x) -> str:
    return html.escape(str(x), quote=True)


def fnum(x: Optional[float], digits: int = 2, sign: bool = False) -> str:
    if x is None or (isinstance(x, (float, np.floating)) and not np.isfinite(x)):
        return "n/a"
    text = f"{x:+.{digits}f}" if sign else f"{x:.{digits}f}"
    if float(text) == 0:
        text = text.lstrip("+-")
    return text.replace("-", "−")


def fp(p: Optional[float]) -> str:
    if p is None or not np.isfinite(p):
        return "n/a"
    return "&lt;0.001" if p < 0.001 else f"{p:.3f}"


def chip(text: str, kind: str = "") -> str:
    return f'<span class="chip {kind}">{esc(text)}</span>'


AUDIT_CODE_URL = "https://github.com/huji-hcnl/pEYES/tree/main/analysis/v1_audit"
BUILDERS_URL = "https://github.com/huji-hcnl/pEYES/blob/main/analysis/v1_audit/builders"


def code_link(file: str, label: Optional[str] = None) -> str:
    """ A link to one of the audit builders on GitHub, shown as code. """
    return f'<a href="{BUILDERS_URL}/{file}"><code>{esc(label or file)}</code></a>'


def table(headers: Sequence[str], rows: Sequence[str], classes: str = "", group_row: Optional[str] = None) -> str:
    thead = (group_row or "") + "<tr>" + "".join(headers) + "</tr>"
    return (f'<div class="tablewrap"><table class="{classes}"><thead>{thead}</thead><tbody>'
            + "".join(rows) + "</tbody></table></div>")


def th(text: str, cls: str = "") -> str:
    return f'<th class="{cls}">{text}</th>'


def dumbbell(rows: List[dict], lo: float, hi: float, ticks: Sequence[float], bench: Sequence[float] = (),
             bench_names: Sequence[str] = (), width: int = 820, label_w: int = 250, row_h: int = 22) -> str:
    """ One horizontal dumbbell per row: published code (blue) and v1.0 (orange) on a shared axis, with optional
    benchmark thresholds as dashed verticals. `rows` are {"label", "pub", "new"} (either value may be None). """
    top, bottom, right = (26 if bench else 12), 26, 22
    height = top + row_h * len(rows) + bottom
    plot_w = width - label_w - right

    def x(v: float) -> float:
        return label_w + (v - lo) / (hi - lo) * plot_w

    out = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="Effect sizes before and after the fixes">']
    for t in ticks:
        out.append(f'<line class="grid" x1="{x(t):.1f}" y1="{top - 6}" x2="{x(t):.1f}" y2="{height - bottom}"/>')
        out.append(f'<text class="tick" x="{x(t):.1f}" y="{height - 8}" text-anchor="middle">{fnum(t, 2 if abs(t) < 0.1 and t != 0 else 1)}</text>')
    for b, name in zip(bench, bench_names):
        for sign in ((1, -1) if lo < 0 else (1,)):
            v = sign * b
            out.append(f'<line class="bench" x1="{x(v):.1f}" y1="{top - 6}" x2="{x(v):.1f}" y2="{height - bottom}"/>')
            out.append(f'<text class="tick" x="{x(v):.1f}" y="{top - 11}" text-anchor="middle">{esc(name)}</text>')
    for i, row in enumerate(rows):
        cy = top + row_h * i + row_h / 2
        out.append(f'<line class="rowline" x1="{label_w}" y1="{cy:.1f}" x2="{width - right}" y2="{cy:.1f}"/>')
        out.append(f'<text class="lbl" x="{label_w - 10}" y="{cy + 4:.1f}" text-anchor="end">{esc(row["label"])}</text>')
        pub, new = row.get("pub"), row.get("new")
        if pub is not None and new is not None:
            out.append(f'<line class="link" x1="{x(pub):.1f}" y1="{cy:.1f}" x2="{x(new):.1f}" y2="{cy:.1f}"/>')
        if pub is not None:
            out.append(f'<circle class="d-pub" cx="{x(pub):.1f}" cy="{cy:.1f}" r="4.6"/>')
        if new is not None:
            out.append(f'<circle class="d-new" cx="{x(new):.1f}" cy="{cy:.1f}" r="4.6"/>')
    out.append("</svg>")
    return '<div class="chartwrap">' + "".join(out) + "</div>"


ARM_LEGEND = (
    '<div class="legend"><span><i class="pub"></i>Published code, re-run</span>'
    '<span><i class="new"></i>pEYES v1.0</span></div>'
)

DETECTOR_NAMES = {"ivt": "I-VT", "ivvt": "I-VVT", "idt": "I-DT", "idvt": "I-DVT", "engbert": "Engbert", "nh": "NH",
                  "remodnav": "REMoDNaV"}
DATASET_LABEL = {"lund2013": "Lund2013", "hfc": "HFC"}


def det_name(key: str) -> str:
    """ Display name of a detector column key (`idt_pub`, `engbert_new`, ... map to the same detector). """
    return DETECTOR_NAMES.get(rc.canon(key), key)


def arrow() -> str:
    return '<span class="arrow">&rarr;</span>'


def pair(pub: str, new: str) -> str:
    """ A published-to-v1.0 value pair, colored by arm. """
    return f'<span class="pub">{pub}</span>{arrow()}<span class="new">{new}</span>'
