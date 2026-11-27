"""
Dumps detector labels, metadata and event summaries for one arm over a real dataset, for exact comparison with
`compare.py`. Detection goes through `analysis.process.preprocess.detect_labels_and_events`, the same function the
article pipeline uses, so inputs (t, x, y, pupil, viewer distance, pixel size) are identical by construction.

Arms:
    published - PUB keys of the phase-E helpers (production detectors plus idt_pub/idvt_pub), `peyes.create_events`.
    dropin    - `*_new` keys of the phase-E helpers (merged_corrected classes), `create_corrected_events`.
    ported    - the same seven detectors built with plain `peyes.create_detector`, `peyes.create_events`.

Usage (run from the checkout under test, with PYTHONPATH set to it and PEYES_ANALYSIS_BASE_DIR set):
    python -m analysis._phase_e.port_parity.dump --arm ported --dataset lund2013 --out out.pkl --expect-root <root>
"""
from __future__ import annotations

import argparse
import contextlib
import importlib
import importlib.metadata as md
import os
import pickle
import platform
import subprocess
import sys
import time
from typing import Any, Callable, Dict, Iterator, List, Optional

import numpy as np
import pandas as pd

import peyes
import peyes._utils.constants as cnst

ARMS = ("published", "dropin", "ported")
DATASETS = ("lund2013", "hfc")
DETECTOR_ORDER = ["ivt", "ivvt", "idt", "idvt", "engbert", "nh", "remodnav"]
_PARAMS = dict(missing_value=np.nan, min_event_duration=4, pad_blinks_time=0)
_HELPERS = {
    "lund2013": "analysis._phase_e.article_reproduction.lund2013_helpers",
    "hfc": "analysis._phase_e.article_reproduction.hfc_helpers",
}
PEAK_ACCELERATION_COL = "peak_acceleration_deg_s2"
_PRIVATE_ATTRS = ("_metadata", "_sr", "_name")


def _norm(path: str) -> str:
    return os.path.normcase(os.path.abspath(path)).rstrip("\\/")


def assert_expected_root(expect_root: str) -> str:
    peyes_file = _norm(peyes.__file__)
    root = _norm(expect_root)
    if not (peyes_file == root or peyes_file.startswith(root + os.sep)):
        raise SystemExit(f"peyes imported from {peyes_file}, expected under {root}")
    return peyes_file


def git_head(root: str) -> str:
    out = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    return out.stdout.strip() or f"unavailable: {out.stderr.strip()}"


def build_ported_detectors() -> Dict[str, Any]:
    """The article's hyperparameters, built with the public factory only."""
    detectors = {
        "ivt": peyes.create_detector(algorithm="ivt", saccade_velocity_threshold=45, **_PARAMS),
        "ivvt": peyes.create_detector(
            algorithm="ivvt", saccade_velocity_threshold=45, smooth_pursuit_velocity_threshold=26, **_PARAMS
        ),
        "idt": peyes.create_detector(algorithm="idt", dispersion_threshold=2.7, **_PARAMS),
        "idvt": peyes.create_detector(algorithm="idvt", dispersion_threshold=2.7, **_PARAMS),
        "engbert": peyes.create_detector(algorithm="engbert", lambda_param=6, **_PARAMS),
        "nh": peyes.create_detector(algorithm="nh", **_PARAMS),
        "remodnav": peyes.create_detector(algorithm="remodnav", show_warnings=False, **_PARAMS),
    }
    for key, detector in detectors.items():
        detector.name = key
    return detectors


def _helpers(dataset: str) -> Any:
    return importlib.import_module(_HELPERS[dataset])


def build_detectors(arm: str, dataset: str) -> Dict[str, Any]:
    if arm == "ported":
        return build_ported_detectors()
    helpers = _helpers(dataset)
    pool = {**helpers.DETECTORS, **helpers.PUB_DETECTORS}
    keys = helpers.PUB_KEYS if arm == "published" else helpers.NEW_KEYS
    return {k: pool[k] for k in keys}


def detector_params(detector: Any) -> Dict[str, Any]:
    return {k: v for k, v in vars(detector).items() if k not in _PRIVATE_ATTRS}


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple, np.ndarray)) or isinstance(b, (list, tuple, np.ndarray)):
        return np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)
    if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
        return True
    return type(a) is type(b) and a == b


def check_ported_matches_dropin(dataset: str) -> List[str]:
    """Differences between the ported hyperparameters and the helpers' `*_new` detectors (empty when equal)."""
    ported = build_ported_detectors()
    dropin = build_detectors("dropin", dataset)
    problems = []
    for key in DETECTOR_ORDER:
        a, b = detector_params(ported[key]), detector_params(dropin[f"{key}_new"])
        for name in sorted(a.keys() | b.keys()):
            if name in a and name in b and _same(a[name], b[name]):
                continue
            problems.append(f"{key}.{name}: ported={a.get(name, '<missing>')!r} dropin={b.get(name, '<missing>')!r}")
    return problems


@contextlib.contextmanager
def _capture_metadata(detectors: Dict[str, Any]) -> Iterator[Dict[str, dict]]:
    """Records each detector's exact metadata dict from `detect`, which the pipeline otherwise flattens."""
    captured: Dict[str, dict] = {}
    for name, det in detectors.items():
        original = det.detect

        def wrapped(*args: Any, _orig: Callable = original, _name: str = name, **kwargs: Any) -> Any:
            labels, metadata = _orig(*args, **kwargs)
            captured[_name] = metadata
            return labels, metadata

        det.detect = wrapped
    try:
        yield captured
    finally:
        for det in detectors.values():
            det.__dict__.pop("detect", None)


@contextlib.contextmanager
def _event_constructor(arm: str) -> Iterator[None]:
    if arm != "dropin":
        yield
        return
    from analysis._phase_e.event_velocity_corrected import create_corrected_events
    original = peyes.create_events
    peyes.create_events = create_corrected_events
    try:
        yield
    finally:
        peyes.create_events = original


def _as_labels(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values)
    if values.dtype.kind == "f" and np.isnan(values).any():
        return values.astype(np.float64)
    cast = values.astype(np.int8)
    if not np.array_equal(cast, values):
        raise ValueError("int8 cast of label values is lossy")
    return cast


def _events_of(events: pd.DataFrame, key: tuple) -> list:
    return list(events[key].dropna().values.flatten())


def _peak_acceleration(event: Any) -> float:
    values = np.asarray(event.accelerations("deg"), dtype=np.float64)
    if values.size == 0 or np.isnan(values).all():
        return float("nan")
    return float(np.nanmax(values))


def summarize(event_list: list) -> pd.DataFrame:
    summary = peyes.summarize_events(event_list)
    summary[PEAK_ACCELERATION_COL] = np.array([_peak_acceleration(e) for e in event_list], dtype=np.float64)
    return summary


def library_versions() -> Dict[str, str]:
    versions = {"python": platform.python_version()}
    for lib in ("numpy", "scipy", "pandas", "remodnav"):
        try:
            versions[lib] = md.version(lib)
        except md.PackageNotFoundError:
            versions[lib] = "not installed"
    return versions


def run(arm: str, dataset_name: str, trials: Optional[List[int]], expect_root: str) -> dict:
    peyes_file = assert_expected_root(expect_root)
    import analysis.utils as u
    import analysis.process.preprocess as preprocess

    dataset = u.load_dataset(dataset_name, verbose=False)
    all_trials = list(dataset[peyes.constants.TRIAL_ID_STR].unique())
    trials = trials or all_trials
    missing = [t for t in trials if t not in all_trials]
    if missing:
        raise SystemExit(f"trials not in {dataset_name}: {missing}")
    annotators = [a for a in u.DATASET_ANNOTATORS[dataset_name] if a in dataset.columns]
    detectors = build_detectors(arm, dataset_name)

    full_trials = sorted(int(t) for t in all_trials)
    result: dict = {
        "arm": arm, "dataset": dataset_name, "trials": [int(t) for t in trials],
        "env": {
            **library_versions(), "git_head": git_head(expect_root), "peyes_file": peyes_file,
            "analysis_base_dir": u.BASE_DIR, "expect_root": os.path.abspath(expect_root),
            "detector_classes": {k: type(d).__name__ for k, d in detectors.items()},
            "detector_params": {k: detector_params(d) for k, d in detectors.items()},
            "all_trials": full_trials, "subset": sorted(int(t) for t in trials) != full_trials,
        },
        "detectors": {k: {} for k in detectors}, "raters": {a: {} for a in annotators}, "timings": {},
    }
    for i, tr in enumerate(trials, 1):
        start = time.time()
        trial_df = dataset[dataset[peyes.constants.TRIAL_ID_STR] == tr]
        with _capture_metadata(detectors) as captured, _event_constructor(arm):
            labels, _, events = preprocess.detect_labels_and_events(
                trial_df, list(detectors.values()), annotators, num_iterations=1, verbose=False
            )
        for name in detectors:
            key = (tr, name, 1)
            meta = {k: v for k, v in captured[name].items() if k != cnst.RUNTIME_STR}
            result["detectors"][name][int(tr)] = {
                "labels": _as_labels(labels[key].to_numpy()), "metadata": meta,
                "summary": summarize(_events_of(events, key)),
            }
        for annot in annotators:
            key = (tr, annot, 1)
            result["raters"][annot][int(tr)] = {
                "labels": _as_labels(labels[key].to_numpy()),
                "summary": summarize(_events_of(events, key)),
            }
        result["timings"][int(tr)] = time.time() - start
        print(f"[{i}/{len(trials)}] trial {tr}: {result['timings'][int(tr)]:.1f}s", flush=True)
    return result


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect-root", required=True)
    ap.add_argument("--trials", nargs="*", type=int, default=None)
    ap.add_argument("--check-params", action="store_true", help="also verify ported params equal the helpers' *_new")
    args = ap.parse_args(argv)

    if args.check_params:
        assert_expected_root(args.expect_root)
        problems = check_ported_matches_dropin(args.dataset)
        print("ported hyperparameters match dropin" if not problems else "\n".join(problems))
        if problems:
            return 1
    result = run(args.arm, args.dataset, args.trials, args.expect_root)
    with open(args.out, "wb") as f:
        pickle.dump(result, f, protocol=pickle.HIGHEST_PROTOCOL)
    n_det = sum(len(v) for v in result["detectors"].values())
    n_rat = sum(len(v) for v in result["raters"].values())
    print(f"saved {args.out}: {len(result['trials'])} trials, {n_det} detector items, {n_rat} rater items")
    return 0


if __name__ == "__main__":
    sys.exit(main())
