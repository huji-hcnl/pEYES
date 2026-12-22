"""
Extracts every in-scope Lund2013 result (Table 2, Table 3, Fig. 1-6 and Appendices D2/E2/F2/G2/H2/L3) for the two
detector arms (see lund2013_helpers.py: PUB = the article's code, read from frozen caches and the frozen P0 report bundle;
NEW = the v1.0 package, computed here / read from `PROCESSED_DATA_DIR`) and compares them. Each section mirrors the article's own notebook cell for cell (named in its docstring), reusing
`analysis/statistics/` unchanged. Every Friedman and Kruskal-Wallis row also keeps the post-hoc p-value matrices behind
it (and, for Friedman, the per-recording score matrix); posthoc.py turns those into the pairwise analysis.

Prerequisites: lund2013_run_processing.py ran under the floor-pinned venv, and the frozen caches and P0 bundle exist.
This script only *reads* those caches, and must run under an environment whose scipy accepts `nan_policy` in
`friedmanchisquare` (>= 1.12; the floor-pinned 1.11.4 does not) - the project's shared venv works. PYTHONPATH must
point at this worktree and PEYES_ANALYSIS_BASE_DIR at the base directory holding the floor-run caches.

Run: python -m analysis.v1_audit.builders.lund2013_report_data [--out <bundle.pkl>]
"""
import argparse
import functools
import os
import pickle
import time
import warnings
from typing import List

import numpy as np
import pandas as pd
import peyes

import analysis.utils as u
import analysis.statistics.sample_metrics as sm
import analysis.statistics.channel_sdt as ch_sdt
import analysis.statistics.channel_time_diffs as ctd
from peyes._DataModels.EventLabelEnum import EventLabelEnum
from analysis.v1_audit.builders.event_features import (
    ORIG_THRESHOLDS, ANDERSSON_EXTENDED_THRESHOLDS, BIRAWO_THRESHOLDS, _load_image_events_series,
    _calc_threshold_percentiles, _labels_to_events, _events_df_to_series,
)
from analysis.v1_audit.builders import published_reference as pubref
from analysis.v1_audit.builders import report_common as rc
from analysis.v1_audit.builders.committed_reference import load_committed
from analysis.v1_audit.builders.report_context import (
    DatasetContext, attach_frozen_pub_arm, print_omnibus_rows, print_check_summary,
)
from analysis.v1_audit.builders.lund2013_helpers import (
    DATASET_NAME, FROZEN_MAIN_DIR, FROZEN_P0_DIR, FROZEN_PUB_DIR, PROCESSED_DATA_DIR, STIMULUS_TYPE, GT1, GT2,
    MULTI_COMP, PUB_KEYS, NEW_KEYS,
)

warnings.filterwarnings("ignore")

GT_COLS = [GT1, GT2]
KEYS = {"pub": PUB_KEYS, "new": NEW_KEYS}
CTX = DatasetContext(DATASET_NAME, PROCESSED_DATA_DIR, FROZEN_MAIN_DIR, FROZEN_PUB_DIR, GT_COLS, KEYS, MULTI_COMP)
FIXATION_LABEL, SACCADE_LABEL = 1, 2
THRESHOLD = 5           # samples; the article's dt<=5 convention for boundary sensitivity
MATCHING_THRESHOLD = 20  # samples; matches farther apart than this are not "hits" (fig3-temporal_alignment.ipynb)
EVENT_NAMES = {FIXATION_LABEL: "fixation", SACCADE_LABEL: "saccade"}
CHANNELS = (peyes.constants.ONSET_STR, peyes.constants.OFFSET_STR)
DETECTOR_ORDER = ["ivt", "ivvt", "idt", "idvt", "engbert", "nh", "remodnav"]


########################################################################################################################
# Table 2 - raw annotation statistics (regenerated, not assumed; label_distribution.ipynb)
########################################################################################################################

def _sample_stats(dataframe: pd.DataFrame, labeler: str) -> pd.DataFrame:
    """ label_distribution.ipynb cell 7, verbatim. """
    subset = dataframe[dataframe[labeler].notnull()]
    counts = pd.concat([
        subset.groupby("stimulus_type").size().rename("num_samples"),
        subset.groupby("stimulus_type")["subject_id"].nunique().rename("num_subjects"),
        subset.groupby("stimulus_type")["trial_id"].nunique().rename("num_trials"),
    ], axis=1)
    counts.loc["total"] = pd.Series(
        [len(subset), subset["subject_id"].nunique(), subset["trial_id"].nunique()], index=counts.columns
    )
    stats = pd.concat([
        subset[labeler].value_counts(dropna=True, normalize=True).sort_index().rename("total"),
        subset.groupby("stimulus_type")[labeler].value_counts(dropna=True, normalize=True).unstack().fillna(0).T,
    ], axis=1).T * 100
    return pd.concat([counts, stats], axis=1)


def _count_events(series: pd.Series) -> pd.DataFrame:
    """ label_distribution.ipynb cells 12-14 (`count_events` + percentages); `all_stim_counts` is built with a real
    MultiIndex instead of a list of tuples, otherwise identical. """
    lbl_counts = {}
    for lbl in EventLabelEnum:
        sub_series = series[series.map(lambda evnt, l=lbl: evnt.label == l)]
        counts = sub_series.groupby(level=[peyes.constants.STIMULUS_TYPE_STR, "annotator"]).size().unstack(1)
        counts["BOTH"] = counts.sum(axis=1)
        lbl_counts[lbl.name] = counts
    res = pd.concat(lbl_counts, axis=0, keys=lbl_counts.keys()).dropna(axis=0, how='all')
    res = res.unstack(0).stack(0, future_stack=True)
    all_stim = res.groupby(level=1).sum()
    all_stim.index = pd.MultiIndex.from_tuples([("ALL", lblr) for lblr in all_stim.index], names=res.index.names)
    res = pd.concat([res, all_stim], axis=0)
    res = res.reindex(["ALL", "image", "video", "moving_dot"], level=0, axis=0)
    res['total'] = res.sum(axis=1)
    return res


@functools.lru_cache(maxsize=1)
def frozen_bundle() -> dict:
    """ The report bundle the article's code produced (P0, frozen): the published arm's velocity-derived values cannot
    be recomputed from Event objects, whose velocities are computed lazily by the current package. """
    with open(os.path.join(FROZEN_P0_DIR, f"{DATASET_NAME}_report_bundle.pkl"), "rb") as f:
        return pickle.load(f)


def section_table2() -> dict:
    print("\n=== Table 2: raw annotation statistics (published events: frozen; v1.0 events: regenerated) ===")
    dataset = u.load_dataset(DATASET_NAME, verbose=False)
    stats = {annot: _sample_stats(dataset, annot) for annot in GT_COLS}
    frozen_rows = {(row["stimulus"], row["annotator"]): row for row in frozen_bundle()["table2"]["rows"]}
    counts = _count_events(_events_df_to_series(_labels_to_events(dataset, peyes.create_events), min_num_samples=2))
    stim_map = {"all": ("ALL", "total"), "image": ("image", "image"), "video": ("video", "video"),
                "moving_dot": ("moving_dot", "moving_dot")}
    label_cols = [0, 1, 2, 3, 4, 5]
    event_cols = ["FIXATION", "SACCADE", "PSO", "SMOOTH_PURSUIT", "BLINK"]
    rows = []
    for (stim, annot), published in pubref.TABLE2.items():
        ev_key, st_key = stim_map[stim]
        subj, sess, samples, n_events, pct_labels, pct_events = published
        st_row = stats[annot].loc[st_key]
        regenerated = {"subjects": st_row["num_subjects"], "sessions": st_row["num_trials"],
                       "samples": st_row["num_samples"],
                       "pct_labels": tuple(float(st_row.get(c, 0.0)) for c in label_cols)}
        row = counts.loc[(ev_key, annot)]
        per_events = {
            "shipped_events": frozen_rows[(stim, annot)]["regenerated"]["events"]["shipped_events"],
            "corrected_events": {"n_events": float(row["total"]),
                                 "pct_events": tuple(100.0 * float(row.get(c, 0.0)) / float(row["total"])
                                                     for c in event_cols)},
        }
        regenerated["events"] = per_events
        max_shipped_vs_corrected = float(max(
            abs(per_events["shipped_events"]["n_events"] - per_events["corrected_events"]["n_events"]),
            np.max(np.abs(np.array(per_events["shipped_events"]["pct_events"]) -
                          np.array(per_events["corrected_events"]["pct_events"]))),
        ))
        shipped = per_events["shipped_events"]
        printed_cells = {"subjects": (regenerated["subjects"], subj), "sessions": (regenerated["sessions"], sess),
                         "samples": (regenerated["samples"], samples), "events": (shipped["n_events"], n_events)}
        for name_, reg_v, pub_v in zip(("U/I", "FIX", "SAC", "PSO", "SP", "BLI"), regenerated["pct_labels"], pct_labels):
            printed_cells[f"%labels {name_}"] = (reg_v, pub_v)
        for name_, reg_v, pub_v in zip(("FIX", "SAC", "PSO", "SP", "BLI"), shipped["pct_events"], pct_events):
            printed_cells[f"%events {name_}"] = (reg_v, pub_v)
        # a value printed to one decimal is within 0.05 of the exact one; counts must match exactly
        mismatched = {
            k: {"regenerated": r, "printed": pr} for k, (r, pr) in printed_cells.items()
            if abs(r - pr) > (0.0 if k in ("subjects", "sessions", "samples", "events") else 0.0501)
        }
        rows.append({
            "stimulus": stim, "annotator": annot, "published": published, "regenerated": regenerated,
            "max_abs_diff_shipped_vs_corrected": max_shipped_vs_corrected, "matches_published": not mismatched,
            "mismatched_cells": mismatched,
        })
        detail = ", ".join(f"{k} {v['regenerated']:.2f} vs printed {v['printed']}" for k, v in mismatched.items())
        print(f"  {stim:>10}/{annot}: printed row reproduced: {not mismatched}" + (f" (differs: {detail})" if detail else "")
              + f"; shipped-vs-corrected events max abs diff: {max_shipped_vs_corrected:.3g}")
    return {"rows": rows}


########################################################################################################################
# Table 3 - threshold coverage (event-features.ipynb; C-1 is the only fix that can touch it)
########################################################################################################################

def _both(tables: dict, name: str, arm: str, label: str, feature: str, op: str) -> float:
    return float(tables[name][arm].loc[(label, "both"), (feature, op)])


def _table3_published_cells(tables: dict) -> List[dict]:
    """ Each printed Table 3 coverage cell, regenerated from the shipped and corrected events. Duration ranges are
    joint criteria: min-side and max-side failures are disjoint, so joint = min + max - 100. """
    ext = "andersson_extended"
    cells = []
    for (event, feature), published in pubref.TABLE3.items():
        label = event.upper()
        values = {}
        for arm in ("shipped", "corrected"):
            if feature == "duration":
                values[arm] = (_both(tables, ext, arm, label, "duration", "min")
                               + _both(tables, ext, arm, label, "duration", "max") - 100.0)
            elif feature == "dispersion":
                values[arm] = _both(tables, ext, arm, label, "dispersion", "max" if event == "fixation" else "min")
            elif (event, feature) == ("fixation", "peak_velocity"):
                values[arm] = _both(tables, ext, arm, label, "peak_velocity", "max")
            elif (event, feature) == ("saccade", "peak_velocity"):    # the printed criterion is 45 <= v_max <= 1000
                values[arm] = (_both(tables, ext, arm, label, "peak_velocity", "min")
                               + _both(tables, ext, arm, label, "peak_velocity", "max") - 100.0)
            elif (event, feature) == ("saccade", "min_velocity"):
                values[arm] = _both(tables, ext, arm, label, "min_velocity", "min")
        h = rc.cohens_h(values["shipped"] / 100, values["corrected"] / 100)
        tolerance = 0.0051 + (0.05 if abs(published * 10 - round(published * 10)) < 1e-9 else 0.0)
        cells.append({
            "event": event, "criterion": feature, "published": published, "shipped": values["shipped"],
            "corrected": values["corrected"], "delta_pp": values["corrected"] - values["shipped"],
            "h": h, "category": rc.effect_category(h, "h"),
            "reproduces_printed": bool(abs(values["shipped"] - published) <= tolerance),
        })
    return cells


def _table3_text_statements(tables: dict) -> List[dict]:
    """ Percentages quoted in the Methods text next to Table 3, before and after C-1. """
    ext = "andersson_extended"

    def both(arm, label, feature, op):
        return _both(tables, ext, arm, label, feature, op)

    return [
        {"statement": "over 99% of saccades exceed the velocity threshold (45 deg/s)",
         "shipped": both("shipped", "SACCADE", "peak_velocity", "min"),
         "corrected": both("corrected", "SACCADE", "peak_velocity", "min")},
        {"statement": "most (over 75%) saccades have a minimum velocity below 45 deg/s",
         "shipped": 100 - both("shipped", "SACCADE", "min_velocity", "min"),
         "corrected": 100 - both("corrected", "SACCADE", "min_velocity", "min")},
        {"statement": "28% of fixations exceed 45 deg/s",
         "shipped": 100 - both("shipped", "FIXATION", "peak_velocity", "max"),
         "corrected": 100 - both("corrected", "FIXATION", "peak_velocity", "max")},
        {"statement": "the dispersion threshold covers over 98% of fixations",
         "shipped": both("shipped", "FIXATION", "dispersion", "max"),
         "corrected": both("corrected", "FIXATION", "dispersion", "max")},
        {"statement": "the dispersion threshold covers 79% of saccades",
         "shipped": both("shipped", "SACCADE", "dispersion", "min"),
         "corrected": both("corrected", "SACCADE", "dispersion", "min")},
    ]


def section_table3() -> dict:
    print("\n=== Table 3: threshold coverage of the raters' own events (published: frozen; v1.0: regenerated) ===")
    corrected_series = _load_image_events_series(peyes.create_events)
    tables = {}
    for name, thresholds in (("orig", ORIG_THRESHOLDS), ("andersson_extended", ANDERSSON_EXTENDED_THRESHOLDS),
                             ("birawo", BIRAWO_THRESHOLDS)):
        tables[name] = {
            "shipped": frozen_bundle()["table3"]["tables"][name]["shipped"],
            "corrected": _calc_threshold_percentiles(corrected_series, thresholds),
        }
    published_cells = _table3_published_cells(tables)
    for cell in published_cells:
        print(f"  {cell['event']:>8} {cell['criterion']:<14} printed {cell['published']:>6} | shipped {cell['shipped']:.2f} "
              f"(reproduces: {cell['reproduces_printed']}) | corrected {cell['corrected']:.2f} "
              f"(h={cell['h']:+.3f} {cell['category']})")
    return {"tables": tables, "published_cells": published_cells, "text_statements": _table3_text_statements(tables)}


########################################################################################################################
# Fig. 1 - event count / duration / amplitude per labeler (fig1-detector_feature_comparisons.ipynb)
########################################################################################################################

def _distribution_shift(old: np.ndarray, new: np.ndarray) -> dict:
    if len(old) < 2 or len(new) < 2:
        return {"median_change": float("nan"), "d": float("nan"), "category": None}
    d = rc.cohens_d(np.mean(old), np.std(old, ddof=1), len(old), np.mean(new), np.std(new, ddof=1), len(new))
    return {"median_change": float(np.median(new) - np.median(old)), "d": d, "category": rc.effect_category(d, "d")}


def section_fig1() -> dict:
    """ Which events Fig. 1 plots is decided by `is_outlier`; in `analysis/` the velocity/acceleration outlier bounds
    are disabled (`analysis/utils.py`), so C-1 cannot change that - the pipeline's own events.pkl is used as is. """
    print("\n=== Fig. 1: event count / duration / amplitude per labeler (outlier events excluded, as plotted) ===")
    stim_trials = u.get_trials_for_stimulus_type(DATASET_NAME, STIMULUS_TYPE)

    def image_events(directory: str) -> pd.DataFrame:
        events = pd.read_pickle(os.path.join(directory, DATASET_NAME, f"{peyes.constants.EVENTS_STR}.pkl"))
        events = events.xs(1, level=peyes.constants.ITERATION_STR, axis=1)
        events = events.loc[:, events.columns.get_level_values(peyes.constants.TRIAL_ID_STR).isin(stim_trials)]
        return events.dropna(axis=0, how="all")

    sources = {"v1": image_events(PROCESSED_DATA_DIR)}
    if CTX.has_frozen_pub_dirs():
        sources["frozen_main"] = image_events(FROZEN_MAIN_DIR)
        sources["frozen_pub"] = image_events(FROZEN_PUB_DIR)
    frozen_f1 = frozen_bundle()["fig1"]

    def features(labeler: str, label: EventLabelEnum) -> dict:
        source_key = rc.column_source(labeler)
        source = sources[source_key]
        all_events = source.xs(labeler, level=peyes.constants.LABELER_STR, axis=1).stack().dropna()
        events = [e for e in all_events if e.label == label]
        summary = peyes.summarize_events(events) if events else pd.DataFrame()
        if summary.empty:
            return {"n_all": len(events), "n": 0, "duration": np.array([]), "amplitude": np.array([])}
        inliers = summary[~summary["is_outlier"]]
        return {"n_all": len(events), "n": int(len(inliers)),
                "duration": inliers[peyes.constants.DURATION_STR].dropna().values.astype(float),
                "amplitude": inliers[peyes.constants.AMPLITUDE_STR].dropna().values.astype(float)}

    result = {}
    for label, name in ((EventLabelEnum.FIXATION, "fixation"), (EventLabelEnum.SACCADE, "saccade")):
        result[name] = {"humans": {h: features(h, label) for h in GT_COLS}, "detectors": {}}
        for det in DETECTOR_ORDER:
            arms = {}
            for arm, keys in KEYS.items():
                if arm == "pub" and not CTX.has_frozen_pub_dirs():
                    arms["pub"] = frozen_f1[name]["detectors"][det]["pub"]
                    continue
                key = next(k for k in keys if rc.canon(k) == det)
                arms[arm] = features(key, label)
            a, b = arms.get("pub"), arms.get("new")
            if a and b:
                arms["change"] = {
                    "n_change_pct": 100.0 * (b["n"] - a["n"]) / a["n"] if a["n"] else float("nan"),
                    **{f"{feat}_{k}": v for feat in ("duration", "amplitude")
                       for k, v in _distribution_shift(a[feat], b[feat]).items()},
                }
            result[name]["detectors"][det] = arms
    return result


########################################################################################################################
# Fig. 2 / Appendix D2, Appendix E2 - sample-level Friedman tests
########################################################################################################################

def section_fig2_appendixD2() -> List[dict]:
    """ fig2-sample_level_agreement.ipynb cells 3-6. """
    print("\n=== Fig. 2 / Appendix D2: sample agreement (kappa / MCC / 1-NLD), Friedman ===")
    frame = CTX.load(sm.load_global_metrics, stimulus_type=STIMULUS_TYPE, metric=None, iteration=1)
    frame = frame.drop(index=[peyes.constants.ACCURACY_STR, peyes.constants.BALANCED_ACCURACY_STR])
    measures = {peyes.constants.COHENS_KAPPA_STR: "Cohen's kappa", peyes.constants.MCC_STR: "MCC",
                peyes.constants.COMPLEMENT_NLD_STR: "1-NLD"}
    rows = CTX.friedman_rows(
        CTX.arm_frames(frame), lambda sub: sm.friedman_nemenyi(sub, GT_COLS), lambda sub: sub, measures,
        "Fig. 2 / Appendix D2", pubref.SAMPLE_AGREEMENT_FRIEDMAN_Q, lambda key, gt: (key, gt),
        committed_key=lambda key: ("sample_agreement", key),
        extra=lambda key, gt: {"notebook_exact": pubref.FIG2_NOTEBOOK_OUTPUT.get((key, gt))},
    )
    print_omnibus_rows(rows)
    return rows


def section_appendixE2() -> List[dict]:
    """ AppendixE-discriminability_sample_level.ipynb cell 3 + 5 (fixation d'/f1 with iteration=1, saccade without,
    exactly as in the notebook - equivalent here since only iteration 1 exists). """
    print("\n=== Appendix E2: sample-level fixation/saccade sensitivity (d' / f1), Friedman ===")
    fixation = CTX.load(sm.load_sdt, label=FIXATION_LABEL, stimulus_type=STIMULUS_TYPE, metric=None, iteration=1)
    fixation = fixation.loc[[peyes.constants.D_PRIME_STR, peyes.constants.F1_STR]].rename(index=lambda i: f"fixation_{i}")
    saccade = CTX.load(sm.load_sdt, label=SACCADE_LABEL, stimulus_type=STIMULUS_TYPE, metric=None)
    saccade = saccade.loc[[peyes.constants.D_PRIME_STR, peyes.constants.F1_STR]].rename(index=lambda i: f"saccade_{i}")
    measures = {
        f"fixation_{peyes.constants.D_PRIME_STR}": "Fixation d'", f"fixation_{peyes.constants.F1_STR}": "Fixation f1",
        f"saccade_{peyes.constants.D_PRIME_STR}": "Saccade d'", f"saccade_{peyes.constants.F1_STR}": "Saccade f1",
    }
    rows = CTX.friedman_rows(
        CTX.arm_frames(pd.concat([fixation, saccade], axis=0)), lambda sub: sm.friedman_nemenyi(sub, GT_COLS),
        lambda sub: sub, measures, "Appendix E2", pubref.SAMPLE_SENSITIVITY_FRIEDMAN_Q, lambda key, gt: (key, gt),
        committed_key=lambda key: ("sample_sensitivity", key),
    )
    print_omnibus_rows(rows)
    return rows


########################################################################################################################
# Table 4 / Fig. 3 / Appendix F2 - temporal alignment (fig3-temporal_alignment.ipynb)
########################################################################################################################

def section_table4_fig3_appendixF2() -> dict:
    print("\n=== Table 4 / Fig. 3 / Appendix F2: temporal alignment, Kruskal-Wallis + hit-rate / RTO / RTD ===")
    omnibus, cells = [], []
    for label, event in EVENT_NAMES.items():
        td = CTX.load(ctd.load, label=label, stimulus_type=STIMULUS_TYPE)
        csdt = CTX.load(ch_sdt.load, label=label, stimulus_type=STIMULUS_TYPE, channel_type=None)
        thresholded = rc.threshold_time_diffs(td, MATCHING_THRESHOLD)
        alignment = rc.alignment_metrics(thresholded, csdt)

        results = {arm: ctd.kruskal_wallis_dunns(sub, GT_COLS, multi_comp=MULTI_COMP)
                   for arm, sub in CTX.arm_frames(thresholded).items()}
        for channel in CHANNELS:
            for gt in GT_COLS:
                arms = {arm: rc.kruskal_arm_result(h.loc[channel, gt], p.loc[channel, gt], ns.loc[channel, gt],
                                                   dunns.loc[channel, gt])
                        for arm, (h, p, dunns, ns) in results.items()}
                omnibus.append(rc.make_row(
                    DATASET_NAME, "Table 4 / Fig. 3 / Appendix F2", "Kruskal-Wallis", f"{event}_{channel}",
                    f"{event.title()} {channel} temporal misalignment", gt, arms,
                    published=pubref.TEMPORAL_ALIGNMENT_KRUSKAL_H.get((event, channel, gt)),
                    committed_key=(f"temporal_{event}", channel),
                ))
        for channel in CHANNELS:
            for gt in GT_COLS:
                other = GT2 if gt == GT1 else GT1
                for det in DETECTOR_ORDER + [other]:
                    published = pubref.TABLE4.get(gt, {}).get(det, {}).get((event, channel))
                    cells.append(CTX.alignment_cell_row("Table 4", event, channel, gt, det, alignment, published))
    print_omnibus_rows(omnibus)
    return {"omnibus": omnibus, "cells": cells}


########################################################################################################################
# Fig. 4 / Appendix G2 and Fig. 5 / Appendix H2 - boundary sensitivity (fig4-fixation_sensitivity.ipynb, fig5)
########################################################################################################################

def section_fig4_fig5() -> List[dict]:
    print(f"\n=== Fig. 4/5 / Appendix G2/H2: boundary sensitivity (d') at dt<={THRESHOLD}, Friedman ===")
    rows = []
    for label, event in EVENT_NAMES.items():
        csdt = CTX.load(ch_sdt.load, label=label, stimulus_type=STIMULUS_TYPE, channel_type=None)
        csdt = csdt.drop(index=['P', 'PP', 'N', 'TP'], level=peyes.constants.METRIC_STR)
        frames = CTX.arm_frames(csdt)
        item = "Fig. 4 / Appendix G2" if event == "fixation" else "Fig. 5 / Appendix H2"
        for channel in CHANNELS:
            rows += CTX.friedman_rows(
                frames, lambda sub, ch=channel: ch_sdt.friedman_nemenyi(sub, ch, THRESHOLD, GT_COLS),
                lambda sub, ch=channel: sub.xs((ch, THRESHOLD), level=[peyes.constants.CHANNEL_TYPE_STR,
                                                                        peyes.constants.THRESHOLD_STR], axis=0),
                {peyes.constants.D_PRIME_STR: f"{event.title()} {channel} d'"}, item,
                pubref.BOUNDARY_SENSITIVITY_FRIEDMAN_Q, lambda key, gt, e=event, ch=channel: (e, ch, gt),
                committed_key=lambda key, e=event, ch=channel: (f"boundary_{e}_{ch}", key),
                extra=lambda key, gt, e=event, ch=channel: {"event": e, "channel": ch},
            )
    print_omnibus_rows(rows)
    return rows


########################################################################################################################
# Fig. 6 / Appendix L3 - onset vs. offset d' (fig6-onset_offset_comparison.ipynb)
########################################################################################################################

def section_fig6_appendixL3() -> List[dict]:
    print("\n=== Fig. 6 / Appendix L3 (Table 32): onset vs. offset d', one-sided Wilcoxon signed-rank ===")
    rows = []
    for label, event, alternative in ((SACCADE_LABEL, "saccade", "greater"), (FIXATION_LABEL, "fixation", "less")):
        metrics = CTX.load(ch_sdt.load, label=label, stimulus_type=STIMULUS_TYPE, threshold=THRESHOLD, channel_type=None)
        metrics = metrics.drop(index=['P', 'PP', 'N', 'TP'], level=peyes.constants.METRIC_STR)
        metrics = metrics.droplevel(peyes.constants.THRESHOLD_STR)
        d_prime = metrics.xs(peyes.constants.D_PRIME_STR, level=peyes.constants.METRIC_STR, axis=0, drop_level=True).T
        d_prime.columns.name = None
        for gt in GT_COLS:
            arms = {}
            for arm, keys in KEYS.items():
                if not set(keys) <= set(d_prime.index.get_level_values(u.PRED_STR)):
                    continue
                subset = d_prime[d_prime.index.get_level_values(u.PRED_STR).isin(keys)].xs(gt, level=u.GT_STR)
                diffs = np.round(subset[peyes.constants.ONSET_STR] - subset[peyes.constants.OFFSET_STR], decimals=3)
                arms[arm] = rc.wilcoxon_arm_result(
                    diffs, alternative, subset[peyes.constants.ONSET_STR], subset[peyes.constants.OFFSET_STR]
                )
            published = pubref.ONSET_OFFSET_WILCOXON[(DATASET_NAME, event)][gt]
            rows.append(rc.make_row(
                DATASET_NAME, "Fig. 6 / Appendix L3", "Wilcoxon signed-rank", f"{event}_onset_vs_offset",
                f"{event.title()} onset vs. offset d' ({alternative})", gt, arms, published=published[3],
                published_full=published, event=event, alternative=alternative,
            ))
    print_omnibus_rows(rows)
    return rows


########################################################################################################################

def main():
    parser = argparse.ArgumentParser(description="Extracts the Lund2013 report bundle.")
    parser.add_argument("--out", default=os.path.join(PROCESSED_DATA_DIR, DATASET_NAME, "report_bundle.pkl"))
    out_path = parser.parse_args().out
    start = time.time()
    bundle = {"dataset": DATASET_NAME, "arms": KEYS, "stimulus_type": STIMULUS_TYPE}
    bundle["table2"] = section_table2()
    bundle["table3"] = section_table3()
    bundle["fig1"] = section_fig1()
    omnibus = section_fig2_appendixD2() + section_appendixE2()
    alignment = section_table4_fig3_appendixF2()
    omnibus += alignment["omnibus"] + section_fig4_fig5() + section_fig6_appendixL3()
    if not CTX.has_frozen_pub_dirs():
        attach_frozen_pub_arm(omnibus, alignment["cells"], frozen_bundle())
    bundle["omnibus"] = omnibus
    bundle["alignment_cells"] = alignment["cells"]
    bundle["checks"] = CTX.reproduction_checks(omnibus, alignment["cells"], load_committed(DATASET_NAME))
    print_check_summary(bundle["checks"])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(bundle, f)
    print(f"\nSaved report bundle to {out_path} ({time.time() - start:.0f}s)")


if __name__ == "__main__":
    main()
