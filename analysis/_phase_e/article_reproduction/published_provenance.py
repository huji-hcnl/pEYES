"""
Where published values that the released code does not reproduce come from, read from the authors' own committed notebook outputs at two
points of the git history (the repository keeps every run of those notebooks):

    EARLY   2025-06-17, "nit": the temporal-alignment notebook's outputs are those of a run of 2025-04-29, before the sampling rate was
            computed as 1000 / mean(dt) rounded to one decimal (commit 8ac46d5, 2025-05-13: 500.0 Hz became 499.9 Hz on the 500 Hz
            recordings) and before REMoDNaV's minimum saccade duration was fixed (commit 7836b89, 2025-06-18: it had been set to the
            fixation minimum, 55 ms, instead of the saccade minimum, 10 ms); the fig6 notebook's outputs are of a run of 2025-06-04 or later,
            with REMoDNaV still unfixed.
    LATE    2025-06-19, "update figs": the run after both changes, which the released code reproduces.

Everything here is read, not assumed: a notebook output that is missing from the history makes the reader return None.
"""
import collections
import json
import os
import re
import subprocess
from typing import Dict, Optional, Tuple

from analysis._phase_e.article_reproduction import published_reference as pubref

EARLY = "15a4c9ce81951dc18b988193be87643d8e3c56c0"      # 15a4c9c
LATE = "6fd26451f97590b0081767377b476f3adc35764d"       # 6fd2645
_LUND = "analysis/_article_results/lund2013/"
FIG3 = _LUND + "detector_analysis/fig3-temporal_alignment.ipynb"
FIG6 = _LUND + "detector_analysis/fig6-onset_offset_comparison.ipynb"
LABELS = _LUND + "rater_analysis/label_distribution.ipynb"
_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
_ALIGNMENT_CELLS = {("RA", "onset"): 10, ("RA", "offset"): 11, ("MN", "onset"): 13, ("MN", "offset"): 14}   # fig3 notebook, one table per GT and boundary
_METRICS = {"num_gt", "num_pred", "num_matches", "hit_rate", "ppv", "f1", "RTO", "RTD"}


def _notebook(rev: str, path: str) -> Optional[dict]:
    try:
        raw = subprocess.run(["git", "show", f"{rev}:{path}"], cwd=_REPO, capture_output=True, check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    return json.loads(raw.decode("utf-8"))


def _cell_text(notebook: dict, cell: int) -> str:
    """ The text outputs (stream and text/plain) of one cell. """
    parts = []
    for out in notebook["cells"][cell].get("outputs", []):
        if out.get("output_type") == "stream":
            parts.append("".join(out.get("text", [])))
        elif "text/plain" in out.get("data", {}):
            parts.append("".join(out["data"]["text/plain"]))
    return "\n".join(parts)


def table4_state(rev: str) -> Optional[Dict[tuple, float]]:
    """ {(gt, detector, event, channel, metric): value} of the temporal-alignment notebook's outputs at `rev`. """
    notebook = _notebook(rev, FIG3)
    if notebook is None:
        return None
    state: Dict[tuple, float] = {}
    for (gt, channel), cell in _ALIGNMENT_CELLS.items():
        columns, event = [], None
        for line in _cell_text(notebook, cell).splitlines():
            tokens = [t for t in line.split() if t != "\\"]
            if not tokens:
                continue
            if tokens[0] == "pred":
                columns = tokens[1:]
                continue
            if tokens[0] in ("fixation", "saccade"):
                event, tokens = tokens[0], tokens[1:]
            if tokens and tokens[0] in _METRICS and columns:
                for detector, value in zip(columns, tokens[1:]):
                    state[(gt, detector, event, channel, tokens[0])] = float(value)
    return state or None


def table4_origin() -> Optional[Dict[str, object]]:
    """ Each of the 192 published Table 4 values against the two committed runs, rounded as the table prints them:
    {"values": n, "early only": {detector: n}, "late only": {detector: n}, "neither": [(gt, detector, event, channel, metric, published, early, late)],
     "both": n}. A value is attributed to a run only where the other run gives a different number. """
    early, late = table4_state(EARLY), table4_state(LATE)
    if early is None or late is None:
        return None

    def shown(state: dict, gt: str, det: str, event: str, channel: str, j: int) -> float:
        metric = ("hit_rate", "RTO", "RTD")[j]
        value = state[(gt, det, event, channel, metric)]
        return round(100 * value if j == 0 else value, 1)

    out: Dict[str, object] = {"values": 0, "both": 0, "early only": collections.Counter(), "late only": collections.Counter(), "neither": []}
    for gt, detectors in pubref.TABLE4.items():
        for det, cells in detectors.items():
            for (event, channel), printed in cells.items():
                for j, name in enumerate(("hit rate", "RTO", "RTD")):
                    p, e, l = printed[j], shown(early, gt, det, event, channel, j), shown(late, gt, det, event, channel, j)
                    out["values"] += 1
                    if p == e == l:
                        out["both"] += 1
                    elif p == e:
                        out["early only"][det] += 1
                    elif p == l:
                        out["late only"][det] += 1
                    else:
                        out["neither"].append((gt, det, event, channel, name, p, e, l))
    return out


def fig6_pooled_medians(rev: str) -> Optional[Dict[str, Tuple[float, float]]]:
    """ {gt: (median onset d', median offset d')} of the detectors pooled (the figure's "All Detectors"), as the fig6 notebook printed them at `rev`. """
    notebook = _notebook(rev, FIG6)
    if notebook is None:
        return None
    text = _cell_text(notebook, 11)
    pattern = r"Median (Onset|Offset):\s+GT-RA:([\d.]+)\s+GT-MN:([\d.]+)"
    found = {m.group(1): (float(m.group(2)), float(m.group(3))) for m in re.finditer(pattern, text)}
    if set(found) != {"Onset", "Offset"}:
        return None
    return {"RA": (found["Onset"][0], found["Offset"][0]), "MN": (found["Onset"][1], found["Offset"][1])}


def table2_combined_events() -> Optional[int]:
    """ The events total of both annotators together (the BOTH row of "All" stimuli) in the authors' committed label-distribution output. """
    notebook = _notebook(LATE, LABELS)
    if notebook is None:
        return None
    for line in _cell_text(notebook, 13).splitlines():
        tokens = line.split()
        if tokens[:2] == ["ALL", "BOTH"]:
            return int(float(tokens[-1]))
    return None


def rerun_results() -> Optional[dict]:
    """ provenance_results.json under FROZEN_P0_DIR: the frozen re-runs of the two code states ("early", "late") and the blink counts ("blinks"). """
    from analysis._phase_e.article_reproduction.lund2013_helpers import FROZEN_P0_DIR
    path = os.path.join(FROZEN_P0_DIR, "provenance", "provenance_results.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def rerun_fig6_gap() -> Optional[float]:
    """ The largest absolute difference between the pooled saccade d' medians of the figure's notebook output (EARLY) and of the frozen re-run
    of that code state (500.0 Hz, REMoDNaV unfixed; provenance_results.json under FROZEN_P0_DIR); None if either is missing. """
    notebook, results = fig6_pooled_medians(EARLY), rerun_results()
    if notebook is None or results is None:
        return None
    rerun = results["early"]["pooled_saccade_dprime_median_onset_offset"]
    return max(abs(rerun[gt][j] - notebook[gt][j]) for gt in ("RA", "MN") for j in (0, 1))
