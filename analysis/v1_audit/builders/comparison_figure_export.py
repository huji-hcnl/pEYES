"""
Static PNG export of a plotly figure through headless Chrome, used by comparison_figures.py in place of
`Figure.write_image` (kaleido needs a Chrome it can launch itself, which this environment's kaleido cannot).

The page is the figure and nothing else, rendered by the plotly.js that ships with the installed `plotly`, so the
picture is what `write_image` would draw, up to the kaleido version's own plotly.js. Axis titles written as LaTeX
(`$d'$`, which only MathJax renders) are replaced by their italic-HTML equivalent.

Chrome is looked up in the PEYES_CHROME_PATH environment variable, then in the default Windows install locations.
"""
import os
import subprocess
import tempfile
from typing import Optional

import plotly
import plotly.graph_objects as go

CHROME_ENV = "PEYES_CHROME_PATH"
_CANDIDATES = (
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
)
_LATEX_D_PRIME = "$d'$"
_HTML_D_PRIME = "<i>d</i>\\u2032"       # as it appears inside a JSON string


def chrome_path() -> str:
    candidates = [os.environ.get(CHROME_ENV)] + list(_CANDIDATES)
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    raise FileNotFoundError(f"No Chrome/Edge found; set {CHROME_ENV} to its executable (looked in {candidates}).")


def _page(fig_json: str, width: int, height: int, plotly_js: str) -> str:
    return (
        '<!doctype html><meta charset="utf-8"><body style="margin:0;background:#fff">'
        f'<div id="g" style="width:{width}px;height:{height}px"></div>'
        f'<script src="file:///{plotly_js.replace(os.sep, "/")}"></script>'
        f"<script>const spec = {fig_json};"
        "Plotly.newPlot('g', spec.data, spec.layout, {staticPlot: true, displayModeBar: false});</script></body>"
    )


def export_png(fig: go.Figure, path: str, scale: float = 2.0, timeout: Optional[int] = 180) -> str:
    """ Writes `fig` to `path` as a PNG `scale` times its layout size; returns `path`. """
    width, height = int(fig.layout.width or 900), int(fig.layout.height or 600)
    plotly_js = os.path.join(os.path.dirname(plotly.__file__), "package_data", "plotly.min.js")
    out_dir = os.path.dirname(os.path.abspath(path))
    os.makedirs(out_dir, exist_ok=True)
    spec = fig.to_json().replace(_LATEX_D_PRIME, _HTML_D_PRIME)
    with tempfile.TemporaryDirectory(prefix="figpng_", dir=out_dir, ignore_cleanup_errors=True) as work:
        html_path = os.path.join(work, "figure.html")
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(_page(spec, width, height, plotly_js))
        command = [
            chrome_path(), "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--force-device-scale-factor={scale}",
            f"--user-data-dir={os.path.join(work, 'profile')}", f"--window-size={width},{height}",
            "--virtual-time-budget=20000", f"--screenshot={os.path.abspath(path)}", "file:///" + html_path.replace(os.sep, "/"),
        ]
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    if not os.path.isfile(path):
        raise RuntimeError(f"Chrome produced no image for {path} (exit {result.returncode}): {result.stderr[-400:]}")
    return path
