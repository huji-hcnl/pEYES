"""
Re-runs the pipeline for the seven article detectors on the 20 Lund2013 image trials in the code state of one of the authors' two committed
runs (see published_provenance.py), and sets the result beside what the article published:

    early   the sampling rate computed as 1000 / median(dt) (500.0 Hz on the 500 Hz recordings; commit 8ac46d5 of 2025-05-13 changed it to
            round(1000 / mean(dt), 1), 499.9 Hz) and REMoDNaV with min_saccade_duration = 55 ms, the fixation minimum it was given by mistake
            until commit 7836b89 of 2025-06-18; I-DT and I-DVT as published (D-10 undone)
    late    the code as it is: what the released code does

It prints, per detector, the Table 4 cells (hit rate, RTO, RTD for fixation and saccade onsets and offsets, GT RA and GT MN) and how many of the
192 published values they reproduce, and the median saccade d' at 5 samples that Fig. 6 shows, with the pooled ("All Detectors") medians.
Expected: the early state reproduces the published NH, I-DT and I-DVT values and the published Fig. 6 (REMoDNaV panel and All Detectors dots),
the late state reproduces the published REMoDNaV values of Table 4.

NH and REMoDNaV raise under this environment's newer scipy when a blink touches the edge of a trial (#35: savgol_filter's edge fit checks for
NaN); scipy.linalg.lstsq is patched here to let NaN through, as the floor-pinned scipy did, and the late state reproduces the cached floor-venv run.

A third mode, `blinks`, follows the blink samples that BaseDetector hands every detector through I-VT, I-DT (as published and as released) and
I-DVT, to show why I-DT cannot output a blink although Table 1 marks it as detecting them.

Run (shared venv, PYTHONPATH at this worktree, PEYES_ANALYSIS_BASE_DIR at the pipeline caches; about ten minutes, the blinks mode one):
    python -m analysis._phase_e.article_reproduction.provenance_rerun <early|late> <scratch_dir>
    python -m analysis._phase_e.article_reproduction.provenance_rerun blinks
"""
import collections
import os
import shutil
import sys
import time
import warnings
from typing import Dict, List, Tuple

import numpy as np
import scipy.linalg

import peyes
import peyes._DataModels.Detector as detector_module
import analysis.utils as u
import analysis.statistics.channel_sdt as ch_sdt
import analysis.statistics.channel_time_diffs as ctd
from peyes._DataModels.EventLabelEnum import EventLabelEnum
from analysis.process.full_pipeline import full_pipeline
from analysis._phase_e.article_reproduction import published_reference as pubref
from analysis._phase_e.article_reproduction import report_common as rc
from analysis._phase_e.article_reproduction.published_detectors import PublishedIDTDetector, PublishedIDVTDetector

DETECTORS = ["ivt", "ivvt", "idt", "idvt", "engbert", "nh", "remodnav"]
EVENTS = {1: "fixation", 2: "saccade"}
MATCHING_THRESHOLD = 20          # samples, as in the authors' fig3 notebook


def _nan_tolerant_lstsq() -> None:
    original = scipy.linalg.lstsq

    def lstsq(a, b, *args, **kwargs):
        kwargs["check_finite"] = False
        return original(a, b, *args, **kwargs)
    scipy.linalg.lstsq = lstsq


def build_detectors(state: str) -> list:
    default = dict(missing_value=np.nan, min_event_duration=4, pad_blinks_time=0)
    raw = dict(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0)
    early = state == "early"
    detectors = {
        "ivt": peyes.create_detector(algorithm="ivt", saccade_velocity_threshold=45, **default),
        "ivvt": peyes.create_detector(algorithm="ivvt", saccade_velocity_threshold=45, smooth_pursuit_velocity_threshold=26, **default),
        "idt": PublishedIDTDetector(dispersion_threshold=2.7, **raw),
        "idvt": PublishedIDVTDetector(dispersion_threshold=2.7, **raw),
        "engbert": peyes.create_detector(algorithm="engbert", lambda_param=6, **default),
        "nh": peyes.create_detector(algorithm="nh", **default),
        "remodnav": peyes.create_detector(algorithm="remodnav", show_warnings=False, **({"min_saccade_duration": 55} if early else {}), **default),
    }
    for key, detector in detectors.items():
        detector.name = key
    return list(detectors.values())


def table4_cells(output_dir: str) -> Dict[Tuple[str, str, str, str], Tuple[float, float, float]]:
    """ {(gt, detector, event, channel): (hit rate in %, RTO, RTD)} as the authors' fig3 notebook computes them. """
    cells = {}
    for label, event in EVENTS.items():
        td = ctd.load("lund2013", output_dir, label=label, stimulus_type=peyes.constants.IMAGE_STR)
        csdt = ch_sdt.load(dataset_name="lund2013", output_dir=output_dir, label=label, stimulus_type=peyes.constants.IMAGE_STR, channel_type=None)
        alignment = rc.alignment_metrics(rc.threshold_time_diffs(td, MATCHING_THRESHOLD), csdt)
        for channel in ("onset", "offset"):
            for gt in ("RA", "MN"):
                for det in DETECTORS:
                    cell = rc.alignment_cell(alignment, channel, gt, det)
                    cells[(gt, det, event, channel)] = (100 * cell["hit_rate"], cell["RTO"], cell["RTD"])
    return cells


def fig6_medians(output_dir: str) -> Dict[str, Dict[str, Tuple[float, float]]]:
    """ {gt: {detector or "all": (median onset d', median offset d')}} of the saccade d' at 5 samples, as the fig6 notebook reads them. """
    metrics = ch_sdt.load(dataset_name="lund2013", output_dir=output_dir, label=2, stimulus_type=peyes.constants.IMAGE_STR, threshold=5, channel_type=None)
    metrics.drop(index=['P', 'PP', 'N', 'TP'], level=peyes.constants.METRIC_STR, inplace=True)
    metrics = metrics.droplevel('threshold')
    d_prime = metrics.xs(peyes.constants.D_PRIME_STR, level=peyes.constants.METRIC_STR, axis=0, drop_level=True).T
    onset, offset = peyes.constants.ONSET_STR, peyes.constants.OFFSET_STR
    out: Dict[str, Dict[str, Tuple[float, float]]] = {}
    for gt in ("RA", "MN"):
        out[gt] = {}
        for det in DETECTORS:
            sub = d_prime.xs((gt, det), level=[u.GT_STR, u.PRED_STR])
            out[gt][det] = (float(sub[onset].median()), float(sub[offset].median()))
        pooled = d_prime.drop(["MN", "RA"], level=u.PRED_STR, axis=0).xs(gt, level=u.GT_STR)
        out[gt]["all"] = (float(pooled[onset].median()), float(pooled[offset].median()))
    return out


def _runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    """ (start, end) of each run of True. """
    edges = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return list(zip(np.where(edges == 1)[0], np.where(edges == -1)[0]))


def blink_mechanism() -> None:
    warnings.filterwarnings("ignore")
    default = dict(missing_value=np.nan, min_event_duration=4, pad_blinks_time=0)
    raw = dict(missing_value=np.nan, min_event_duration=4, pad_blinks_ms=0)
    detectors = {
        "I-VT": peyes.create_detector(algorithm="ivt", saccade_velocity_threshold=45, **default),
        "I-DT (published, D-10 undone)": PublishedIDTDetector(dispersion_threshold=2.7, **raw),
        "I-DT (released, D-10)": peyes.create_detector(algorithm="idt", dispersion_threshold=2.7, **default),
        "I-DVT (released)": peyes.create_detector(algorithm="idvt", dispersion_threshold=2.7, **default),
    }
    dataset = u.load_dataset("lund2013", verbose=False)
    dataset = dataset[dataset["stimulus_type"] == peyes.constants.IMAGE_STR]
    blink, undefined = int(EventLabelEnum.BLINK), int(EventLabelEnum.UNDEFINED)
    totals = {name: collections.Counter() for name in detectors}
    survivors: Dict[str, list] = {name: [] for name in detectors}
    for trial_id in dataset["trial_id"].unique():
        trial = dataset[dataset["trial_id"] == trial_id]
        t, x, y = trial["t"].values, trial["x"].values, trial["y"].values
        distance, pixel = trial["viewer_distance"].iloc[0], trial["pixel_size"].iloc[0]
        for name, detector in detectors.items():
            final = np.array([int(label) for label in detector.detect(t, x.copy(), y.copy(), distance, pixel)[0]])
            mask = detector._detect_blinks(x, y)                      # the mask every detector starts from (the sampling rate was set by detect())
            labels = np.full_like(t, undefined, dtype=np.int8)
            labels[mask] = blink
            x_nan, y_nan = x.copy(), y.copy()
            x_nan[mask] = np.nan
            y_nan[mask] = np.nan
            after = np.asarray(detector._detect_impl(t, x_nan, y_nan, labels.copy(), distance, pixel), dtype=np.int8)
            c = totals[name]
            c["blink samples in the shared mask"] += int(mask.sum())
            c["blink events in the shared mask"] += len(_runs(mask))
            c["of them still BLINK after _detect_impl"] += int((after[mask] == blink).sum())
            c["of them relabeled FIXATION"] += int((after[mask] == int(EventLabelEnum.FIXATION)).sum())
            c["of them relabeled SACCADE"] += int((after[mask] == int(EventLabelEnum.SACCADE)).sum())
            c["blink events in the final labels"] += len(_runs(final == blink))
            survivors[name] += [(int(trial_id), int(a), int(b), len(t)) for a, b in _runs(final == blink)]
    for name, c in totals.items():
        print(f"== {name}")
        for key, value in c.items():
            print(f"   {key:42s} {value}")
        if 0 < len(survivors[name]) <= 3:
            print("   surviving blink events (trial, first sample, end, trial length):", survivors[name])


def main(state: str, scratch_dir: str) -> None:
    assert state in ("early", "late"), "state must be 'early' or 'late'"
    warnings.filterwarnings("ignore")
    _nan_tolerant_lstsq()
    real_load = u.load_dataset
    u.load_dataset = lambda name, *a, **k: (lambda ds: ds[ds["stimulus_type"] == peyes.constants.IMAGE_STR])(real_load(name, *a, **k))
    if state == "early":
        detector_module.calculate_sampling_rate = lambda ms: float(1000.0 / np.median(np.diff(ms)))
    target = os.path.join(scratch_dir, f"rerun_{state}")
    shutil.rmtree(target, ignore_errors=True)
    start = time.time()
    for pos in (None, 1, 2):
        full_pipeline(output_dir=target, dataset_name="lund2013", detectors=build_detectors(state), num_iterations=1, pos_labels=pos, verbose=False)
        print(f"pipeline pos_labels={pos} done after {time.time() - start:.0f}s", flush=True)

    cells = table4_cells(target)
    print(f"\nTable 4 against the published table, {state} state ('.' = reproduced, 'x' = not):")
    for det in DETECTORS:
        reproduced = total = 0
        marks = []
        for gt in ("RA", "MN"):
            for (event, channel), printed in pubref.TABLE4[gt][det].items():
                got = cells[(gt, det, event, channel)]
                for j in range(3):
                    total += 1
                    ok = round(got[j], 1) == printed[j]
                    reproduced += ok
                    marks.append("." if ok else "x")
        print(f"  {det:9s} {reproduced:2d} of {total} values   {''.join(marks)}")

    medians = fig6_medians(target)
    print(f"\nFig. 6, median saccade d' (onset, offset), {state} state:")
    for det in DETECTORS + ["all"]:
        print(f"  {det:9s} GT RA {medians['RA'][det][0]:.3f} {medians['RA'][det][1]:.3f}   GT MN {medians['MN'][det][0]:.3f} {medians['MN'][det][1]:.3f}")


if __name__ == "__main__":
    if sys.argv[1] == "blinks":
        blink_mechanism()
    else:
        main(sys.argv[1], sys.argv[2])
