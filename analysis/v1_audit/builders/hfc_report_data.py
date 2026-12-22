"""
Extracts every in-scope HFC-image result (Appendices I2/J1/K3/L, plus the annotation statistics quoted in the
results text; fixation-only - HFC has no saccade ground truth) for the same two detector arms as
lund2013_report_data.py (PUB = the article's code, read from frozen caches; NEW = the v1.0 package), through the same
`DatasetContext` code paths, including the post-hoc p-value matrices that posthoc.py analyzes. Each section names the
HFC notebook it mirrors. HFC has no Table 3 / Fig. 1 equivalents (no such notebook exists under
`analysis/_article_results/hfc/`).

Prerequisites, environment and run instructions: as lund2013_report_data.py (run after hfc_run_processing.py).

Run: python -m analysis.v1_audit.builders.hfc_report_data [--out <bundle.pkl>]
"""
import argparse
import os
import pickle
import time
import warnings
from typing import List

import numpy as np
import peyes

import analysis.utils as u
import analysis.statistics.sample_metrics as sm
import analysis.statistics.channel_sdt as ch_sdt
import analysis.statistics.channel_time_diffs as ctd
from peyes._DataModels.EventLabelEnum import EventLabelEnum
from analysis.v1_audit.builders import published_reference as pubref
from analysis.v1_audit.builders import report_common as rc
from analysis.v1_audit.builders.committed_reference import load_committed
from analysis.v1_audit.builders.report_context import (
    DatasetContext, attach_frozen_pub_arm, print_omnibus_rows, print_check_summary,
)
from analysis.v1_audit.builders.hfc_helpers import (
    DATASET_NAME, FROZEN_MAIN_DIR, FROZEN_P0_DIR, FROZEN_PUB_DIR, PROCESSED_DATA_DIR, STIMULUS_TYPE, GT1, GT2, MULTI_COMP,
    PUB_KEYS, NEW_KEYS,
)

warnings.filterwarnings("ignore")

GT_COLS = [GT1, GT2]
KEYS = {"pub": PUB_KEYS, "new": NEW_KEYS}
CTX = DatasetContext(DATASET_NAME, PROCESSED_DATA_DIR, FROZEN_MAIN_DIR, FROZEN_PUB_DIR, GT_COLS, KEYS, MULTI_COMP,
                     printed_rto_is_absolute=True)
FIXATION_LABEL = 1
THRESHOLD = 5           # samples
MATCHING_THRESHOLD = 20  # samples
CHANNELS = (peyes.constants.ONSET_STR, peyes.constants.OFFSET_STR)
DETECTOR_ORDER = ["ivt", "ivvt", "idt", "idvt", "engbert", "nh", "remodnav"]
ALL_DETECTOR_KEYS = sorted({k for keys in KEYS.values() for k in keys})


########################################################################################################################
# Annotation statistics quoted in the results text (rater_analysis/general.ipynb's sample_stats / count_events logic)
########################################################################################################################

def section_annotations() -> dict:
    """ "RA and MN classified 82% and 84% of samples as fixations, identifying 753 and 750 distinct fixation events"
    (results text, HFC-image = the 10 free-viewing recordings). Raw-annotation statistics: no detector or velocity is
    involved, so no fix can change them; regenerated in two scopes because the printed numbers turn out to come from
    different ones (see the report). Events shorter than 2 samples are not counted, as in the notebook. """
    print("\n=== HFC annotation statistics (results text) ===")
    dataset = u.load_dataset(DATASET_NAME, verbose=False)
    scopes = {"free_viewing": dataset[dataset[peyes.constants.STIMULUS_TYPE_STR] == STIMULUS_TYPE], "all_trials": dataset}
    result = {}
    for annot in GT_COLS:
        per_scope = {}
        for scope_name, scope in scopes.items():
            labels = scope[annot]
            annotated = labels.notnull()
            n_events = 0
            for _, trial in scope.groupby(peyes.constants.TRIAL_ID_STR):
                if trial[annot].isna().all():
                    continue
                events = peyes.create_events(
                    labels=trial[annot].values, t=trial[peyes.constants.T].values, x=trial[peyes.constants.X].values,
                    y=trial[peyes.constants.Y].values, pupil=trial[peyes.constants.PUPIL].values,
                    pixel_size=trial[peyes.constants.PIXEL_SIZE_STR].values[0],
                    viewer_distance=trial[peyes.constants.VIEWER_DISTANCE_STR].values[0],
                )
                n_events += sum(1 for e in events if e.label == EventLabelEnum.FIXATION and e.num_samples >= 2)
            per_scope[scope_name] = {
                "samples": int(annotated.sum()), "trials": int(scope[peyes.constants.TRIAL_ID_STR].nunique()),
                "pct_fixation": 100.0 * float((labels[annotated] == EventLabelEnum.FIXATION.value).mean()),
                "fixation_events": n_events,
            }
        printed_pct, printed_events = pubref.HFC_TEXT[annot]
        result[annot] = {
            "scopes": per_scope, "printed_pct": printed_pct, "printed_events": printed_events,
            "pct_matches_free_viewing": bool(round(per_scope["free_viewing"]["pct_fixation"]) == printed_pct),
            "events_match_free_viewing": per_scope["free_viewing"]["fixation_events"] == printed_events,
            "events_match_all_trials": per_scope["all_trials"]["fixation_events"] == printed_events,
        }
        fv, al = per_scope["free_viewing"], per_scope["all_trials"]
        print(f"  {annot}: free-viewing {fv['pct_fixation']:.2f}% fixation samples, {fv['fixation_events']} fixation "
              f"events ({fv['samples']} samples, {fv['trials']} trials) | all trials {al['pct_fixation']:.2f}%, "
              f"{al['fixation_events']} events ({al['samples']} samples, {al['trials']} trials) | "
              f"printed {printed_pct:.0f}%, {printed_events}")
    return result


########################################################################################################################
# Appendix I2 (Table 23) - sample-level Friedman tests (sample_by_sample.ipynb)
########################################################################################################################

def section_appendixI2() -> List[dict]:
    print("\n=== Appendix I2 (Table 23): sample agreement (kappa / MCC / 1-NLD) and fixation d' / f1, Friedman ===")
    glob = CTX.load(sm.load_global_metrics, stimulus_type=STIMULUS_TYPE, metric=None, iteration=1)
    glob = glob.drop(index=[peyes.constants.ACCURACY_STR, peyes.constants.BALANCED_ACCURACY_STR])
    fixation = CTX.load(sm.load_sdt, label=FIXATION_LABEL, stimulus_type=STIMULUS_TYPE, metric=None, iteration=1)
    fixation = fixation.loc[[peyes.constants.D_PRIME_STR, peyes.constants.F1_STR]].rename(index=lambda i: f"fixation_{i}")
    rows = CTX.friedman_rows(
        CTX.arm_frames(glob), lambda sub: sm.friedman_nemenyi(sub, GT_COLS), lambda sub: sub,
        {peyes.constants.COHENS_KAPPA_STR: "Cohen's kappa", peyes.constants.MCC_STR: "MCC",
         peyes.constants.COMPLEMENT_NLD_STR: "1-NLD"},
        "Appendix I2 (Table 23)", pubref.HFC_SAMPLE_FRIEDMAN_Q, lambda key, gt: (key, gt),
        committed_key=lambda key: ("sample_agreement", key),
    )
    rows += CTX.friedman_rows(
        CTX.arm_frames(fixation), lambda sub: sm.friedman_nemenyi(sub, GT_COLS), lambda sub: sub,
        {f"fixation_{peyes.constants.D_PRIME_STR}": "Fixation d'", f"fixation_{peyes.constants.F1_STR}": "Fixation f1"},
        "Appendix I2 (Table 23)", pubref.HFC_SAMPLE_FRIEDMAN_Q, lambda key, gt: (key, gt),
        committed_key=lambda key: ("sample_sensitivity", key),
    )
    print_omnibus_rows(rows)
    return rows


########################################################################################################################
# Appendix J1 (Table 28) - temporal alignment (temporal_alignment.ipynb)
########################################################################################################################

def section_appendixJ1() -> dict:
    print("\n=== Appendix J1 (Table 28): fixation temporal alignment (hit-rate / RTO / RTD) + Kruskal-Wallis ===")
    td = CTX.load(ctd.load, label=FIXATION_LABEL, stimulus_type=STIMULUS_TYPE)
    csdt = CTX.load(ch_sdt.load, label=FIXATION_LABEL, stimulus_type=STIMULUS_TYPE, channel_type=None)
    thresholded = rc.threshold_time_diffs(td, MATCHING_THRESHOLD)
    # the notebook drops the 10 annotators that are neither RA/MN nor a detector before computing anything
    kept = rc.restrict(thresholded, ALL_DETECTOR_KEYS, GT_COLS)
    alignment = rc.alignment_metrics(kept, csdt)

    omnibus, cells = [], []
    results = {arm: ctd.kruskal_wallis_dunns(sub, GT_COLS, multi_comp=MULTI_COMP)
               for arm, sub in CTX.arm_frames(kept).items()}
    for channel in CHANNELS:
        for gt in GT_COLS:
            arms = {arm: rc.kruskal_arm_result(h.loc[channel, gt], p.loc[channel, gt], ns.loc[channel, gt],
                                               dunns.loc[channel, gt])
                    for arm, (h, p, dunns, ns) in results.items()}
            omnibus.append(rc.make_row(
                DATASET_NAME, "Appendix J1 (Table 28)", "Kruskal-Wallis", f"fixation_{channel}",
                f"Fixation {channel} temporal misalignment", gt, arms, published=None,
                committed_key=("temporal_fixation", channel),
            ))
    for channel in CHANNELS:
        for gt in GT_COLS:
            other = GT2 if gt == GT1 else GT1
            for det in DETECTOR_ORDER + [other]:
                published = pubref.TABLE28.get(gt, {}).get(det, {}).get(channel)
                cells.append(CTX.alignment_cell_row("Appendix J1 (Table 28)", "fixation", channel, gt, det,
                                                    alignment, published))
    print_omnibus_rows(omnibus)
    return {"omnibus": omnibus, "cells": cells}


########################################################################################################################
# Appendix K3 (Table 29) - fixation boundary sensitivity (fixation_sensitivity.ipynb)
########################################################################################################################

def section_appendixK3() -> List[dict]:
    print(f"\n=== Appendix K3 (Table 29): fixation boundary sensitivity (d') at dt<={THRESHOLD}, Friedman ===")
    csdt = CTX.load(ch_sdt.load, label=FIXATION_LABEL, stimulus_type=STIMULUS_TYPE, channel_type=None)
    csdt = csdt.drop(index=['P', 'PP', 'N', 'TP'], level=peyes.constants.METRIC_STR)
    frames = CTX.arm_frames(csdt)
    rows = []
    for channel in CHANNELS:
        rows += CTX.friedman_rows(
            frames, lambda sub, ch=channel: ch_sdt.friedman_nemenyi(sub, ch, THRESHOLD, GT_COLS),
            lambda sub, ch=channel: sub.xs((ch, THRESHOLD), level=[peyes.constants.CHANNEL_TYPE_STR,
                                                                    peyes.constants.THRESHOLD_STR], axis=0),
            {peyes.constants.D_PRIME_STR: f"Fixation {channel} d'"}, "Appendix K3 (Table 29)",
            pubref.HFC_BOUNDARY_SENSITIVITY_FRIEDMAN_Q, lambda key, gt, ch=channel: ("fixation", ch, gt),
            committed_key=lambda key, ch=channel: (f"boundary_fixation_{ch}", key),
            extra=lambda key, gt, ch=channel: {"event": "fixation", "channel": ch},
        )
    print_omnibus_rows(rows)
    return rows


########################################################################################################################
# Appendix L (Table 32, HFC fixation rows) - onset vs. offset d' (onset_offset_comparison.ipynb)
########################################################################################################################

def section_appendixL() -> List[dict]:
    print("\n=== Appendix L (Table 32, HFC rows): fixation onset vs. offset d', one-sided Wilcoxon signed-rank ===")
    metrics = CTX.load(ch_sdt.load, label=FIXATION_LABEL, stimulus_type=STIMULUS_TYPE, threshold=THRESHOLD,
                       channel_type=None)
    metrics = metrics.droplevel(peyes.constants.THRESHOLD_STR)
    metrics = metrics.drop(index=['P', 'PP', 'N', 'TP'], level=peyes.constants.METRIC_STR)
    d_prime = metrics.xs(peyes.constants.D_PRIME_STR, level=peyes.constants.METRIC_STR, axis=0, drop_level=True).T
    d_prime.columns.name = None
    rows = []
    for gt in GT_COLS:
        arms = {}
        for arm, keys in KEYS.items():
            if not set(keys) <= set(d_prime.index.get_level_values(u.PRED_STR)):
                continue
            subset = d_prime[d_prime.index.get_level_values(u.PRED_STR).isin(keys)].xs(gt, level=u.GT_STR)
            diffs = np.round(subset[peyes.constants.ONSET_STR] - subset[peyes.constants.OFFSET_STR], decimals=3)
            arms[arm] = rc.wilcoxon_arm_result(
                diffs, "less", subset[peyes.constants.ONSET_STR], subset[peyes.constants.OFFSET_STR]
            )
        published = pubref.ONSET_OFFSET_WILCOXON[(DATASET_NAME, "fixation")][gt]
        rows.append(rc.make_row(
            DATASET_NAME, "Appendix L (Table 32, HFC)", "Wilcoxon signed-rank", "fixation_onset_vs_offset",
            "Fixation onset vs. offset d' (less)", gt, arms, published=published[3], published_full=published,
            event="fixation", alternative="less",
        ))
    print_omnibus_rows(rows)
    return rows


########################################################################################################################

def main():
    parser = argparse.ArgumentParser(description="Extracts the HFC report bundle.")
    parser.add_argument("--out", default=os.path.join(PROCESSED_DATA_DIR, DATASET_NAME, "report_bundle.pkl"))
    out_path = parser.parse_args().out
    start = time.time()
    bundle = {"dataset": DATASET_NAME, "arms": KEYS, "stimulus_type": STIMULUS_TYPE}
    bundle["annotations"] = section_annotations()
    omnibus = section_appendixI2()
    alignment = section_appendixJ1()
    omnibus += alignment["omnibus"] + section_appendixK3() + section_appendixL()
    if not CTX.has_frozen_pub_dirs():
        with open(os.path.join(FROZEN_P0_DIR, f"{DATASET_NAME}_report_bundle.pkl"), "rb") as f:
            attach_frozen_pub_arm(omnibus, alignment["cells"], pickle.load(f))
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
