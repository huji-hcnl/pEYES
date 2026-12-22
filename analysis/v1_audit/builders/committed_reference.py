"""
Exact-precision reference values from the authors' own committed notebook outputs (`analysis/_article_results/`),
i.e. the last recorded run of the released code. The article prints most of these rounded to one decimal, and a few
of its tables disagree with these outputs (see published_reference.py / the report's reproduction section), so the
PUB arm is checked against both: the printed value (rounded) and this exact one.

Only text outputs are parsed; a notebook or cell without a recorded output simply yields no reference.
"""
import json
import os
import re
from typing import Dict, Optional, Tuple

_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "analysis", "_article_results")
_NUM = r"[-+]?\d[\d.]*(?:[eE][-+]?\d+)?"
_STAT_LINE = re.compile(rf"^\s*(?:(\S+)\s+)?(MN|RA)\s+({_NUM})\s+({_NUM})(?:\s+(?:True|False))?\s*$")
_WILCOXON_LINE = re.compile(rf"GT:\s*(MN|RA)\s+::\s+W=({_NUM}),\s+p=({_NUM}),.*N=(\d+)")
_MEDIAN_LINE = re.compile(rf"Median (Onset|Offset):\s+GT-RA:({_NUM})\s+GT-MN:({_NUM})")
ALIGNMENT_METRICS = ["num_gt", "num_pred", "num_matches", "hit_rate", "ppv", "f1", "RTO", "RTD"]

_LUND = "lund2013/detector_analysis/"
_HFC = "hfc/analysis/"
# (notebook, cell) of each recorded statistics table; the table's "group" column is the metric or channel.
_STAT_CELLS = {
    "lund2013": {
        "sample_agreement": (_LUND + "fig2-sample_level_agreement.ipynb", 6),
        "sample_sensitivity": (_LUND + "AppendixE-discriminability_sample_level.ipynb", 6),
        "temporal_fixation": (_LUND + "fig3-temporal_alignment.ipynb", 16),
        "temporal_saccade": (_LUND + "fig3-temporal_alignment.ipynb", 22),
        "boundary_fixation_onset": (_LUND + "fig4-fixation_sensitivity.ipynb", 9),
        "boundary_fixation_offset": (_LUND + "fig4-fixation_sensitivity.ipynb", 11),
        "boundary_saccade_onset": (_LUND + "fig5-saccade_sensitivity.ipynb", 9),
        "boundary_saccade_offset": (_LUND + "fig5-saccade_sensitivity.ipynb", 11),
    },
    "hfc": {
        "sample_agreement": (_HFC + "sample_by_sample.ipynb", 6),
        "sample_sensitivity": (_HFC + "sample_by_sample.ipynb", 12),
        "temporal_fixation": (_HFC + "temporal_alignment.ipynb", 14),
        "boundary_fixation_onset": (_HFC + "fixation_sensitivity.ipynb", 8),
        "boundary_fixation_offset": (_HFC + "fixation_sensitivity.ipynb", 10),
    },
}
_ALIGNMENT_CELLS = {   # (notebook, cell) -> (gt, channel, event or None)
    "lund2013": {
        (_LUND + "fig3-temporal_alignment.ipynb", 10): ("RA", "onset"), (_LUND + "fig3-temporal_alignment.ipynb", 11): ("RA", "offset"),
        (_LUND + "fig3-temporal_alignment.ipynb", 13): ("MN", "onset"), (_LUND + "fig3-temporal_alignment.ipynb", 14): ("MN", "offset"),
    },
    "hfc": {
        (_HFC + "temporal_alignment.ipynb", 8): ("RA", "onset"), (_HFC + "temporal_alignment.ipynb", 9): ("RA", "offset"),
        (_HFC + "temporal_alignment.ipynb", 11): ("MN", "onset"), (_HFC + "temporal_alignment.ipynb", 12): ("MN", "offset"),
    },
}
_WILCOXON_CELLS = {    # (notebook, cell) -> event
    "lund2013": {(_LUND + "fig6-onset_offset_comparison.ipynb", 11): "saccade",
                 (_LUND + "fig6-onset_offset_comparison.ipynb", 26): "fixation"},
    "hfc": {(_HFC + "onset_offset_comparison.ipynb", 12): "fixation"},
}


def _cell_text(notebook: str, cell: int) -> str:
    path = os.path.join(_ROOT, notebook)
    if not os.path.isfile(path):
        return ""
    with open(path, encoding="utf-8") as f:
        nb = json.load(f)
    parts = []
    for out in nb["cells"][cell].get("outputs", []):
        data = out.get("data", {})
        if "text/plain" in data:
            parts.append("".join(data["text/plain"]))
        elif out.get("output_type") == "stream":
            parts.append("".join(out["text"]))
    return "\n".join(parts)


def _parse_stat_table(text: str) -> Dict[Tuple[str, str], Tuple[float, float]]:
    result, group = {}, None
    for line in text.splitlines():
        m = _STAT_LINE.match(line)
        if not m:
            continue
        group = m.group(1) or group
        result[(group, m.group(2))] = (float(m.group(3)), float(m.group(4)))
    return result


def _parse_alignment(text: str) -> Dict[Tuple[Optional[str], str, str], float]:
    """ -> {(event, metric, pred): value}; `event` is None for single-event (HFC) tables. """
    result, preds, event = {}, None, None
    for line in text.splitlines():
        line = line.rstrip("\\").rstrip()
        if not line.strip():
            preds = None
            continue
        tokens = line.split()
        if tokens[0] == "pred":
            preds = tokens[1:]
            continue
        if tokens[0] in ("event", "metric") or preds is None:
            continue
        if tokens[0] in ("fixation", "saccade"):
            event, tokens = tokens[0], tokens[1:]
        metric, values = tokens[0], tokens[1:]
        if metric in ALIGNMENT_METRICS and len(values) == len(preds):
            for pred, value in zip(preds, values):
                result[(event, metric, pred)] = float(value)
    return result


def load_committed(dataset: str) -> dict:
    """
    {"stats":     {(table, group, gt): (statistic, p)},
     "alignment": {(gt, channel, event, pred, metric): value},          (event "fixation" for HFC)
     "wilcoxon":  {(event, gt): {"W": .., "p": .., "N": .., "median_onset": .., "median_offset": ..}}}
    """
    stats = {}
    for table, (notebook, cell) in _STAT_CELLS[dataset].items():
        for (group, gt), value in _parse_stat_table(_cell_text(notebook, cell)).items():
            stats[(table, group, gt)] = value
    alignment = {}
    for (notebook, cell), (gt, channel) in _ALIGNMENT_CELLS[dataset].items():
        for (event, metric, pred), value in _parse_alignment(_cell_text(notebook, cell)).items():
            alignment[(gt, channel, event or "fixation", pred, metric)] = value
    wilcoxon = {}
    for (notebook, cell), event in _WILCOXON_CELLS[dataset].items():
        text = _cell_text(notebook, cell)
        medians = {}
        for m in _MEDIAN_LINE.finditer(text):
            medians[(m.group(1).lower(), "RA")], medians[(m.group(1).lower(), "MN")] = float(m.group(2)), float(m.group(3))
        for m in _WILCOXON_LINE.finditer(text):
            gt = m.group(1)
            wilcoxon[(event, gt)] = {
                "W": float(m.group(2)), "p": float(m.group(3)), "N": int(m.group(4)),
                "median_onset": medians.get(("onset", gt)), "median_offset": medians.get(("offset", gt)),
            }
    return {"stats": stats, "alignment": alignment, "wilcoxon": wilcoxon}


def matches_exact(computed: float, reference: float, rel: float = 3e-6, abs_tol: float = 6e-7) -> bool:
    """ Committed outputs print 6 decimals (or 7 significant digits for p-values): compare at that precision. """
    return bool(abs(computed - reference) <= abs_tol + rel * abs(reference))
