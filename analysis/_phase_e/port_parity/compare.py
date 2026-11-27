"""
Exact comparison of two `dump.py` pickles.

Detector names are matched after stripping a trailing `_pub` / `_new`. Labels are compared with exact array
equality, metadata dicts exactly, event summaries with `assert_frame_equal(check_exact=True)` (dtypes and NaN
positions included); human raters likewise. Exit code is non-zero on any mismatch, except for detectors listed in
`--expect-differ`, which must differ (an identical pair there is a failure, guarding against vacuous comparisons).
`--expect-differ` also takes `rater:RA` or `raters`. Zero compared items, or differing trial sets, also fail.

Usage:
    python -m analysis._phase_e.port_parity.compare a.pkl b.pkl [--expect-differ ivt,ivvt] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pandas.testing as pdt

_SUFFIX = re.compile(r"_(pub|new)$")


def canonical(name: str) -> str:
    return _SUFFIX.sub("", name)


def load(path: str) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


def _canonical_items(group: Dict[str, Dict[int, dict]]) -> Dict[str, Dict[int, dict]]:
    out: Dict[str, Dict[int, dict]] = {}
    for name, per_trial in group.items():
        key = canonical(name)
        if key in out:
            raise ValueError(f"two detectors collapse to the same name {key!r}")
        out[key] = per_trial
    return out


def values_equal(a: Any, b: Any) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(values_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple, np.ndarray)) or isinstance(b, (list, tuple, np.ndarray)):
        a_arr, b_arr = np.asarray(a), np.asarray(b)
        if a_arr.shape != b_arr.shape or a_arr.dtype != b_arr.dtype:
            return False
        if a_arr.dtype.kind == "f":
            return bool(np.array_equal(a_arr, b_arr, equal_nan=True))
        return bool(np.array_equal(a_arr, b_arr))
    if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
        return True
    return type(a) is type(b) and bool(a == b)


def metadata_diff(a: dict, b: dict) -> List[str]:
    return [str(k) for k in sorted(a.keys() | b.keys(), key=str) if k not in a or k not in b or not values_equal(a[k], b[k])]


def label_diff(a: np.ndarray, b: np.ndarray) -> Tuple[int, Optional[int]]:
    """(number of differing samples, first differing index); a length or dtype mismatch counts as differing."""
    if a.shape != b.shape:
        return max(a.size, b.size), 0
    a_f, b_f = a.astype(np.float64), b.astype(np.float64)
    bad = ~((a_f == b_f) | (np.isnan(a_f) & np.isnan(b_f)))
    count = int(bad.sum())
    if count == 0 and a.dtype != b.dtype:
        return a.size, 0
    return count, (int(np.argmax(bad)) if count else None)


def _series_equal(a: pd.Series, b: pd.Series) -> bool:
    """Exact, NaN-aware equality that also looks inside object cells (tuples/arrays holding NaN)."""
    if a.dtype != b.dtype or len(a) != len(b) or not a.index.equals(b.index):
        return False
    if a.dtype.kind != "O":
        try:
            pdt.assert_series_equal(a, b, check_exact=True)
            return True
        except AssertionError:
            return False
    return all(values_equal(x, y) for x, y in zip(a.tolist(), b.tolist()))


def summary_diff(a: pd.DataFrame, b: pd.DataFrame) -> Dict[str, Any]:
    """
    Empty dict when identical; otherwise differing columns with max abs difference where numeric.
    `assert_frame_equal(check_exact=True)` decides first; its failure is re-checked cell by cell only to absorb
    NaN-holding containers in object columns (e.g. `center_pixel`), which it always reports as different.
    """
    try:
        pdt.assert_frame_equal(a, b, check_exact=True)
        return {}
    except AssertionError as err:
        message = str(err).splitlines()[0]
    same_layout = list(a.columns) == list(b.columns) and a.shape == b.shape and a.index.equals(b.index)
    cols = {}
    if same_layout:
        cols = {str(c): _max_abs(a[c], b[c]) for c in a.columns if not _series_equal(a[c], b[c])}
        if not cols:
            return {}
    return {
        "message": message, "columns": cols,
        "only_in_a": [str(c) for c in a.columns if c not in b.columns],
        "only_in_b": [str(c) for c in b.columns if c not in a.columns],
        "shape": [list(a.shape), list(b.shape)],
    }


def _max_abs(a: pd.Series, b: pd.Series) -> Optional[float]:
    if len(a) != len(b):
        return None
    try:
        diff = np.abs(a.to_numpy(dtype=np.float64) - b.to_numpy(dtype=np.float64))
    except (TypeError, ValueError):
        return None
    return float(np.nanmax(diff)) if np.isfinite(diff).any() else 0.0


class Tally:
    def __init__(self) -> None:
        self.items: Dict[str, int] = defaultdict(int)
        self.samples = 0
        self.cells = 0
        self.mismatch: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.details: List[dict] = []

    def record(self, who: str, category: str, trial: int, detail: Any) -> None:
        self.mismatch[who][category] += 1
        self.details.append({"who": who, "category": category, "trial": trial, "detail": detail})


def _compare_group(
        who_prefix: str, a: Dict[str, Dict[int, dict]], b: Dict[str, Dict[int, dict]], trials: List[int],
        with_metadata: bool, tally: Tally,
) -> None:
    for name in sorted(a):
        who = f"{who_prefix}{name}"
        for tr in trials:
            ia, ib = a[name][tr], b[name][tr]
            tally.items["labels"] += 1
            tally.items["summaries"] += 1
            tally.samples += int(ia["labels"].size)
            tally.cells += int(ia["summary"].size)
            n_bad, first = label_diff(ia["labels"], ib["labels"])
            if n_bad:
                tally.record(who, "labels", tr, {"differing_samples": n_bad, "first_index": first})
            if with_metadata:
                tally.items["metadata"] += 1
                bad_keys = metadata_diff(ia["metadata"], ib["metadata"])
                if bad_keys:
                    tally.record(who, "metadata", tr, {"keys": bad_keys})
            sdiff = summary_diff(ia["summary"], ib["summary"])
            if sdiff:
                tally.record(who, "summary", tr, sdiff)


def compare(a: dict, b: dict, expect_differ: List[str]) -> Tuple[Tally, List[str]]:
    problems: List[str] = []
    if sorted(a["trials"]) != sorted(b["trials"]):
        return Tally(), [f"trial sets differ: {sorted(a['trials'])} vs {sorted(b['trials'])}"]
    if a["dataset"] != b["dataset"]:
        return Tally(), [f"datasets differ: {a['dataset']} vs {b['dataset']}"]
    trials = sorted(a["trials"])
    det_a, det_b = _canonical_items(a["detectors"]), _canonical_items(b["detectors"])
    if det_a.keys() != det_b.keys():
        return Tally(), [f"detector sets differ: {sorted(det_a)} vs {sorted(det_b)}"]
    if a["raters"].keys() != b["raters"].keys():
        return Tally(), [f"rater sets differ: {sorted(a['raters'])} vs {sorted(b['raters'])}"]
    tally = Tally()
    _compare_group("", det_a, det_b, trials, True, tally)
    _compare_group("rater:", a["raters"], b["raters"], trials, False, tally)

    unknown = [d for d in expect_differ if d not in det_a and d not in {f"rater:{r}" for r in a["raters"]}]
    if unknown:
        problems.append(f"--expect-differ names not in dumps: {unknown}")
    for name in sorted(det_a):
        n_mismatch = sum(tally.mismatch[name].values())
        if name in expect_differ and n_mismatch == 0:
            problems.append(f"{name}: expected to differ but is identical")
        if name not in expect_differ and n_mismatch:
            problems.append(f"{name}: {n_mismatch} mismatches")
    for name in sorted(a["raters"]):
        n_mismatch = sum(tally.mismatch[f"rater:{name}"].values())
        if f"rater:{name}" in expect_differ and n_mismatch == 0:
            problems.append(f"rater:{name}: expected to differ but is identical")
        if f"rater:{name}" not in expect_differ and n_mismatch:
            problems.append(f"rater:{name}: {n_mismatch} mismatches")
    if sum(tally.items.values()) == 0:
        problems.append("nothing compared")
    return tally, problems


def print_report(tally: Tally, a: dict, b: dict, expect_differ: List[str]) -> None:
    print(f"A: arm={a['arm']} git={a['env']['git_head'][:10]} {a['env']['peyes_file']}")
    print(f"B: arm={b['arm']} git={b['env']['git_head'][:10]} {b['env']['peyes_file']}")
    n_trials = len(a["trials"])
    n_det = len(a["detectors"])
    print(
        f"compared: {n_trials} trials x {n_det} detectors = {n_trials * n_det} detector items; "
        f"items by category {dict(tally.items)}; {tally.samples} label samples; {tally.cells} summary cells"
    )
    print(f"{'who':<18}{'labels':>8}{'metadata':>10}{'summary':>9}  verdict")
    for who in sorted({canonical(n) for n in a["detectors"]}) + [f"rater:{r}" for r in sorted(a["raters"])]:
        m = tally.mismatch.get(who, {})
        n_bad = sum(m.values())
        verdict = ("DIFFERS (expected)" if who in expect_differ else "DIFFERS") if n_bad else "identical"
        print(f"{who:<18}{m.get('labels', 0):>8}{m.get('metadata', 0):>10}{m.get('summary', 0):>9}  {verdict}")
    for d in tally.details[:40]:
        print(f"  {d['who']} trial {d['trial']} {d['category']}: {d['detail']}")
    if len(tally.details) > 40:
        print(f"  ... {len(tally.details) - 40} more (see --json)")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument(
        "--expect-differ", default="",
        help="comma-separated detector names (suffixes stripped), `rater:RA`, or `raters` for all raters",
    )
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    expect = [canonical(s.strip()) for s in args.expect_differ.split(",") if s.strip()]
    a, b = load(args.a), load(args.b)
    if "raters" in expect:
        expect = [e for e in expect if e != "raters"] + [f"rater:{r}" for r in a["raters"]]
    tally, problems = compare(a, b, expect)
    if tally.items:
        print_report(tally, a, b, expect)
    if args.json:
        payload = {
            "a": args.a, "b": args.b, "expect_differ": expect, "problems": problems,
            "items": dict(tally.items), "samples": tally.samples, "cells": tally.cells,
            "mismatch": {k: dict(v) for k, v in tally.mismatch.items()}, "details": tally.details,
        }
        with open(args.json, "w") as f:
            json.dump(payload, f, indent=1, default=str)
    if problems:
        print("FAIL:\n  " + "\n  ".join(problems))
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
