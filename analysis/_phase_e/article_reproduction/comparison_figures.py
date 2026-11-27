"""
Regenerates the article's six main-text figures (Nir & Deouell, 2026, Fig. 1-6) for the two detector arms of the article
reproduction (lund2013_helpers.py: PUB = the article's code, read from frozen caches; NEW = the v1.0 package), for the
side-by-side comparison report (build_comparison_report.py).

The figures are drawn by the authors' own notebook cells, executed verbatim (`analysis/_article_results/lund2013/
detector_analysis/fig*.ipynb`; only their code cells are read, never their saved outputs). Each notebook's data-loading
cells are replaced by the arm's data, loaded through the same `analysis/statistics/` loaders the audit used
(report_context.DatasetContext), so every plotted value comes from the pipeline caches of lund2013_run_processing.py (NEW) and the frozen caches (PUB).
PUB events are read from the frozen caches for count / duration / amplitude only: their velocities are computed lazily by
the current package, so no velocity-derived feature of a PUB event may be used.
Three things differ from a notebook run, none of them in what is drawn: `Figure.write_image` writes through headless Chrome
(comparison_figure_export.py), `Figure.show` does nothing, and `FIGURES_DIR` points at this script's output directory.

Also writes `numbers.json`: the per-detector values behind each figure (means / medians as plotted), per arm, which the
report turns into its "what changed" lines.

Run (shared venv; PYTHONPATH at this worktree, PEYES_ANALYSIS_BASE_DIR at the base directory holding the pipeline caches):
    python -m analysis._phase_e.article_reproduction.comparison_figures <output_dir> [--arms pub new] [--figs 1 2 ...]
"""
import argparse
import collections
import contextlib
import json
import os
import shutil
import time
import warnings
from typing import Dict, List, Optional, Sequence

import pandas as pd
import peyes
import plotly.basedatatypes as pbd

import analysis.utils as u
import analysis.statistics.channel_sdt as ch_sdt
import analysis.statistics.channel_time_diffs as ctd
import analysis.statistics.sample_metrics as sm
from analysis._phase_e.article_reproduction import report_common as rc
from analysis._phase_e.article_reproduction.comparison_figure_export import export_png
from analysis._phase_e.article_reproduction.lund2013_helpers import (
    DATASET_NAME, FROZEN_MAIN_DIR, FROZEN_PUB_DIR, GT1, GT2, MULTI_COMP, NEW_KEYS, PROCESSED_DATA_DIR, PUB_KEYS,
    STIMULUS_TYPE,
)
from analysis._phase_e.article_reproduction.lund2013_helpers import DETECTORS as DETECTORS_BY_KEY
from analysis._phase_e.article_reproduction.report_context import DatasetContext
from peyes._DataModels.Detector import IGlobalThresholdDetector

warnings.filterwarnings("ignore")

NOTEBOOKS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "_article_results", "lund2013", "detector_analysis")
KEYS = {"pub": PUB_KEYS, "new": NEW_KEYS}
MATCHING_THRESHOLD = 20         # samples; fig3-temporal_alignment.ipynb
BOUNDARY_THRESHOLD = 5          # samples; fig4/5/6 notebooks
DETECTORS = ["ivt", "ivvt", "idt", "idvt", "engbert", "nh", "remodnav"]
EXPORT_SCALE = 2.0              # the notebooks save at 3; 2 keeps the page light

# figure -> (notebook, cells to execute, in order). Skipped cells load data, run statistics, or draw the MN / 500 Hz variants.
FIGURE_CELLS = {
    1: ("fig1-detector_feature_comparisons.ipynb", [1, 5, 6, 7]),
    2: ("fig2-sample_level_agreement.ipynb", [1, 12, 14, 15, 17]),
    3: ("fig3-temporal_alignment.ipynb", [1, 27, 29, 31, 33, 34, 35]),
    4: ("fig4-fixation_sensitivity.ipynb", [1, 3, 7, 13, 15, 16]),
    5: ("fig5-saccade_sensitivity.ipynb", [1, 3, 7, 13, 15, 16]),
    6: ("fig6-onset_offset_comparison.ipynb", [1, 3, 4, 11]),
}
# the file each figure's last cell writes, and the name it is published under here
FIGURE_FILES = {1: "fig_1.png", 2: "fig_2-RA.png", 3: "fig3-RA.png", 4: "fig4-RA.png", 5: "fig5-RA.png", 6: "fig6-saccade.png"}

CTX = DatasetContext(DATASET_NAME, PROCESSED_DATA_DIR, FROZEN_MAIN_DIR, FROZEN_PUB_DIR, [GT1, GT2], KEYS, MULTI_COMP)


########################################################################################################################
# running the authors' notebook cells
########################################################################################################################

def notebook_cells(notebook: str, indices: Sequence[int]) -> List[tuple]:
    """ [(cell index, source)] of the requested code cells; only sources are read, outputs are never loaded into use. """
    with open(os.path.join(NOTEBOOKS_DIR, notebook), encoding="utf-8") as f:
        cells = json.load(f)["cells"]
    result = []
    for i in indices:
        if cells[i]["cell_type"] != "code":
            raise ValueError(f"{notebook} cell {i} is not a code cell")
        result.append((i, "".join(cells[i]["source"])))
    return result


@contextlib.contextmanager
def static_export(scale: float = EXPORT_SCALE):
    """ Figure.write_image -> headless Chrome; Figure.show -> nothing (the notebooks open a browser tab). """
    original_write, original_show = pbd.BaseFigure.write_image, pbd.BaseFigure.show

    def write_image(self, file, *args, **kwargs):
        export_png(self, str(file), scale=min(float(kwargs.get("scale") or scale), scale))

    pbd.BaseFigure.write_image = write_image
    pbd.BaseFigure.show = lambda self, *args, **kwargs: None
    try:
        yield
    finally:
        pbd.BaseFigure.write_image, pbd.BaseFigure.show = original_write, original_show


@contextlib.contextmanager
def colors_applied_by_sequence_name():
    """ `peyes.visualize.feature_comparison` parses the keys of its `colors` argument as event labels (V-15, 0.2.0), so the
    fig1 notebook's labeler-keyed dict ({"RA": ..., "ivt": ...}) is ignored and the sequences fall back to a positional
    palette, which is not the detector colors of every other figure. This applies that dict by sequence name instead, the way
    the notebook (written before V-15) intends. Nothing else about the figure changes. """
    original = peyes.visualize.feature_comparison

    def adapted(features, *event_sequences, **kwargs):
        colors = kwargs.get("colors") or {}
        fig = original(features, *event_sequences, **kwargs)
        for trace in fig.data:
            color = colors.get(trace.name)
            if color is None:
                continue
            if trace.type == "bar":
                trace.marker.color = color
            else:
                trace.line.color = color
        return fig

    peyes.visualize.feature_comparison = adapted
    try:
        yield
    finally:
        peyes.visualize.feature_comparison = original


def run_figure(figure: int, prepared: Dict[str, object], figures_dir: str, log_path: Optional[str] = None) -> str:
    """ Executes `figure`'s notebook cells in one namespace; `prepared` holds what the skipped data-loading cells produce.
    Returns the PNG the last cell wrote. """
    notebook, indices = FIGURE_CELLS[figure]
    os.makedirs(figures_dir, exist_ok=True)
    namespace: Dict[str, object] = {"__name__": f"fig{figure}_notebook"}
    cells = notebook_cells(notebook, indices)
    with static_export(), colors_applied_by_sequence_name(), \
            open(log_path or os.devnull, "w", encoding="utf-8") as log, contextlib.redirect_stdout(log):
        for i, (index, source) in enumerate(cells):
            exec(compile(source, f"{notebook}[cell {index}]", "exec"), namespace)
            if i == 0:                                   # imports done: now point the notebook at this arm's data and directory
                namespace.update(prepared)
                namespace["FIGURES_DIR"] = figures_dir
    path = os.path.join(figures_dir, FIGURE_FILES[figure])
    if not os.path.isfile(path):
        raise FileNotFoundError(f"fig{figure}: the notebook cells did not write {path}")
    return path


########################################################################################################################
# per-arm data (what each notebook's skipped data-loading cells produce)
########################################################################################################################

def to_arm(frames: Dict[str, pd.DataFrame], arm: str) -> pd.DataFrame:
    """ The arm's 7 detectors (+ the two annotators) of a labeler-columned frame, detectors under their canonical names. """
    return CTX.arm_frames(frames)[arm].rename(columns=rc.canon, level=u.PRED_STR)


def load_events(directory: str) -> pd.DataFrame:
    events = pd.read_pickle(os.path.join(directory, DATASET_NAME, f"{peyes.constants.EVENTS_STR}.pkl"))
    events = events.xs(1, level=peyes.constants.ITERATION_STR, axis=1)
    trials = u.get_trials_for_stimulus_type(DATASET_NAME, STIMULUS_TYPE)
    events = events.loc[:, events.columns.get_level_values(peyes.constants.TRIAL_ID_STR).isin(trials)]
    return events.dropna(axis=0, how="all")


def events_by_labeler(sources: Dict[str, pd.DataFrame], arm: str) -> Dict[str, pd.Series]:
    """ fig1 cell 3: one Series of events per labeler (annotators first, then the arm's detectors, canonical names). """
    result = {}
    for key in [GT1, GT2] + KEYS[arm]:
        source = sources[rc.column_source(key)]
        result[rc.canon(key)] = source.xs(key, level=peyes.constants.LABELER_STR, axis=1).stack().dropna()
    return result


def label_subset(by_labeler: Dict[str, pd.Series], label) -> Dict[str, pd.Series]:
    return {name: events[events.map(lambda evnt: evnt.label == label)] for name, events in by_labeler.items()}


class ArmInputs:
    """ Everything loaded once from the caches, all-arms; `prepared(arm)` slices one arm. """

    def __init__(self) -> None:
        start = time.time()
        global_measures = CTX.load(sm.load_global_metrics, stimulus_type=STIMULUS_TYPE, metric=None, iteration=1)
        self.global_measures = global_measures.drop(index=[peyes.constants.ACCURACY_STR, peyes.constants.BALANCED_ACCURACY_STR])
        self.time_diffs = {
            label: rc.threshold_time_diffs(CTX.load(ctd.load, label=label, stimulus_type=STIMULUS_TYPE), MATCHING_THRESHOLD)
            for label in (1, 2)
        }
        self.csdt = {}
        self.csdt_at_threshold = {}
        for label in (1, 2):
            csdt = CTX.load(ch_sdt.load, label=label, stimulus_type=STIMULUS_TYPE, channel_type=None)
            self.csdt[label] = csdt.drop(index=['P', 'PP', 'N', 'TP'], level=peyes.constants.METRIC_STR)
            at_threshold = CTX.load(ch_sdt.load, label=label, stimulus_type=STIMULUS_TYPE, threshold=BOUNDARY_THRESHOLD,
                                    channel_type=None)
            self.csdt_at_threshold[label] = at_threshold.drop(index=['P', 'PP', 'N', 'TP'], level=peyes.constants.METRIC_STR)
        self.events = {"v1": load_events(PROCESSED_DATA_DIR), "frozen_main": load_events(FROZEN_MAIN_DIR),
                       "frozen_pub": load_events(FROZEN_PUB_DIR)}
        print(f"loaded cached frames in {time.time() - start:.0f}s")

    def d_prime_wide(self, label: int, arm: str) -> pd.DataFrame:
        """ fig6 cell 7 (saccade = label 2): trials x (gt, pred) rows, one column per boundary, d' at 5 samples. """
        metrics = to_arm(self.csdt_at_threshold[label], arm).droplevel(peyes.constants.THRESHOLD_STR)
        d_prime = metrics.xs(peyes.constants.D_PRIME_STR, level=peyes.constants.METRIC_STR, axis=0, drop_level=True).T
        d_prime.columns.name = None
        return d_prime

    def prepared(self, figure: int, arm: str) -> Dict[str, object]:
        if figure == 1:
            by_labeler = events_by_labeler(self.events, arm)
            return {"fixations_by_labelers": label_subset(by_labeler, peyes._DataModels.EventLabelEnum.EventLabelEnum.FIXATION),
                    "saccades_by_labelers": label_subset(by_labeler, peyes._DataModels.EventLabelEnum.EventLabelEnum.SACCADE)}
        if figure == 2:
            return {"global_measures": to_arm(self.global_measures, arm)}
        if figure == 3:
            return {"fix_thresholded_time_diffs": to_arm(self.time_diffs[1], arm),
                    "sac_thresholded_time_diffs": to_arm(self.time_diffs[2], arm)}
        if figure in (4, 5):
            return {"csdt_metrics": to_arm(self.csdt[1 if figure == 4 else 2], arm)}
        if figure == 6:
            return {"d_prime": self.d_prime_wide(2, arm), "ALTERNATIVE": "greater"}
        raise ValueError(figure)


########################################################################################################################
# the numbers behind each figure
########################################################################################################################

def _per_detector(series: pd.Series) -> Dict[str, Dict[str, float]]:
    """ Series indexed (..., pred) -> {pred: {mean, median, sd, n}} """
    grouped = series.dropna().groupby(level=u.PRED_STR)
    return {str(pred): {"mean": float(g.mean()), "median": float(g.median()), "sd": float(g.std()), "n": int(g.count())}
            for pred, g in grouped}


def numbers_for_arm(inputs: ArmInputs, arm: str) -> dict:
    gm = to_arm(inputs.global_measures, arm).xs(GT1, level=u.GT_STR, axis=1)
    fig2 = {metric: _per_detector(gm.loc[metric]) for metric in gm.index}

    boundary = {}
    for label, event in ((1, "fixation"), (2, "saccade")):
        csdt = to_arm(inputs.csdt[label], arm).xs(GT1, level=u.GT_STR, axis=1)
        d_prime = csdt.xs(peyes.constants.D_PRIME_STR, level=peyes.constants.METRIC_STR, axis=0)
        boundary[event] = {}
        for channel in (peyes.constants.ONSET_STR, peyes.constants.OFFSET_STR):
            by_threshold = d_prime.xs(channel, level=peyes.constants.CHANNEL_TYPE_STR, axis=0)
            at5 = by_threshold.loc[BOUNDARY_THRESHOLD]
            curve = by_threshold.T.groupby(level=u.PRED_STR).mean().T          # thresholds x detectors, mean over recordings
            boundary[event][channel] = {
                "at5": _per_detector(at5),
                "curve": {str(pred): [float(v) for v in curve[pred].values] for pred in curve.columns},
                "thresholds": [int(t) for t in curve.index],
            }

    d_prime_saccade = inputs.d_prime_wide(2, arm)
    fig6 = {}
    for gt in (GT1, GT2):
        subset = d_prime_saccade.xs(gt, level=u.GT_STR, axis=0)
        fig6[gt] = {boundary_name: _per_detector(subset[boundary_name]) for boundary_name in (peyes.constants.ONSET_STR,
                                                                                               peyes.constants.OFFSET_STR)}
    return {"fig2_agreement_RA": fig2, "fig4_5_boundary_RA": boundary, "fig6_saccade": fig6, "table1": table1_for_arm(inputs, arm)}


def table1_for_arm(inputs: ArmInputs, arm: str) -> dict:
    """ Table 1, regenerated from the code and its output: a detector's threshold type is whether its class is a global-
    threshold detector, and its EM types are the labels it actually produced on the image recordings. """
    counts = {name: dict(collections.Counter(event.label.name for event in series))
              for name, series in events_by_labeler(inputs.events, arm).items()}
    all_detectors = {rc.canon(key): detector for key, detector in DETECTORS_BY_KEY.items()}
    threshold_type = {rc.canon(key): "Global" if isinstance(all_detectors[rc.canon(key)], IGlobalThresholdDetector)
                      else "Adaptive" for key in KEYS[arm]}
    return {"event_counts": {d: counts[d] for d in DETECTORS}, "threshold_type": threshold_type}


########################################################################################################################

def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("output_dir")
    parser.add_argument("--arms", nargs="+", default=list(KEYS), choices=list(KEYS))
    parser.add_argument("--figs", nargs="*", type=int, default=list(FIGURE_CELLS), choices=list(FIGURE_CELLS),
                        help="figures to draw (default all); give none (`--figs`) to only refresh numbers.json")
    args = parser.parse_args(argv)

    inputs = ArmInputs()
    numbers_path = os.path.join(args.output_dir, "numbers.json")
    numbers = json.load(open(numbers_path, encoding="utf-8")) if os.path.isfile(numbers_path) else {}
    for arm in args.arms:
        arm_dir = os.path.join(args.output_dir, arm)
        for figure in args.figs:
            start = time.time()
            path = run_figure(figure, inputs.prepared(figure, arm), os.path.join(arm_dir, "_work"),
                              log_path=os.path.join(arm_dir, f"fig{figure}.log"))
            final = os.path.join(arm_dir, f"fig{figure}.png")
            shutil.copyfile(path, final)
            print(f"[{arm}] fig {figure}: {final} ({os.path.getsize(final) / 1024:.0f} KB, {time.time() - start:.0f}s)", flush=True)
        numbers[arm] = numbers_for_arm(inputs, arm)
    with open(numbers_path, "w", encoding="utf-8") as f:
        json.dump(numbers, f, indent=1)
    print(f"numbers: {numbers_path}")


if __name__ == "__main__":
    main()
