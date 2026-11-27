"""
Exact comparison of two `dump.py` pickles.

Detector names are matched after stripping a trailing `_pub` / `_new`. Labels are compared with exact array
equality, metadata dicts exactly, event summaries with `assert_frame_equal(check_exact=True)` (dtypes and NaN
positions included); human raters likewise. Exit code is non-zero on any mismatch, except for detectors listed in
`--expect-differ`, which must differ (an identical pair there is a failure, guarding against vacuous comparisons).
`--expect-differ` also takes `rater:RA` or `raters`, and the report lists per category (labels / metadata /
summary / raters) what differed. Floats are compared bitwise (-0.0 != 0.0) and container types must match.
Zero compared samples or cells, differing trial sets, dumps from the same source (git head, peyes file and arm; see
`--allow-same-source`), subset dumps (`--allow-subset`) and differing detector hyperparameters
(`--allow-param-diff`) also fail. A summary column present in only one dump, or dumps without stored
hyperparameters or trial lists (older tool), are reported as WARNINGs.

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


def float_equal(a: Any, b: Any) -> bool:
    a_nan, b_nan = bool(np.isnan(a)), bool(np.isnan(b))
    if a_nan or b_nan:
        return a_nan and b_nan
    return bool(np.float64(a).view(np.int64) == np.float64(b).view(np.int64))


def _array_equal(a: np.ndarray, b: np.ndarray) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype.kind == "O":
        return all(values_equal(x, y) for x, y in zip(a.ravel().tolist(), b.ravel().tolist()))
    if a.dtype.kind == "f":
        a_nan, b_nan = np.isnan(a), np.isnan(b)
        if not np.array_equal(a_nan, b_nan):
            return False
        ints = f"i{a.dtype.itemsize}"
        keep = ~a_nan
        return bool(np.array_equal(np.ascontiguousarray(a).view(ints)[keep], np.ascontiguousarray(b).view(ints)[keep]))
    return bool(np.array_equal(a, b))


def values_equal(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(values_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(values_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray):
        return _array_equal(a, b)
    if isinstance(a, (float, np.floating)):
        return float_equal(a, b)
    return bool(a == b)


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
    """Exact equality: floats bitwise (NaN == NaN only when both NaN), object cells compared recursively."""
    if a.dtype != b.dtype or len(a) != len(b) or not a.index.identical(b.index):
        return False
    if a.dtype.kind in "fO":
        return _array_equal(a.to_numpy(), b.to_numpy())
    try:
        pdt.assert_series_equal(a, b, check_exact=True)
        return True
    except AssertionError:
        return False


def summary_diff(a: pd.DataFrame, b: pd.DataFrame) -> Dict[str, Any]:
    """Empty dict when identical (layout, names, dtypes and every cell, bitwise); otherwise the differing columns."""
    same_layout = (
        a.shape == b.shape and a.columns.identical(b.columns) and a.index.identical(b.index)
        and list(a.dtypes) == list(b.dtypes)
    )
    if same_layout:
        cols = {str(c): _max_abs(a[c], b[c]) for c in a.columns if not _series_equal(a[c], b[c])}
        if not cols:
            return {}
        return {"message": "column values differ", "columns": cols}
    return {
        "message": "layout differs (shape, column or index names, order or dtypes)", "columns": {},
        "only_in_a": [str(c) for c in a.columns if c not in b.columns],
        "only_in_b": [str(c) for c in b.columns if c not in a.columns],
        "shape": [list(a.shape), list(b.shape)],
        "columns_names": [str(a.columns.names), str(b.columns.names)],
        "index_names": [str(a.index.names), str(b.index.names)],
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
        self.warnings: List[str] = []
        self.param_diffs: List[str] = []

    def record(self, who: str, category: str, trial: int, detail: Any) -> None:
        self.mismatch[who][category] += 1
        self.details.append({"who": who, "category": category, "trial": trial, "detail": detail})


def _common_columns(a: pd.DataFrame, b: pd.DataFrame, who: str, tally: Tally) -> Tuple[pd.DataFrame, pd.DataFrame]:
    only_a = [str(c) for c in a.columns if c not in b.columns]
    only_b = [str(c) for c in b.columns if c not in a.columns]
    if not only_a and not only_b:
        return a, b
    note = f"{who}: summary columns in one dump only (not compared) A={only_a} B={only_b}"
    if note not in tally.warnings:
        tally.warnings.append(note)
    common = [c for c in a.columns if c in b.columns]
    return a[common], b[common]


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
            sum_a, sum_b = _common_columns(ia["summary"], ib["summary"], who, tally)
            sdiff = summary_diff(sum_a, sum_b)
            if sdiff:
                tally.record(who, "summary", tr, sdiff)


def _canonical_value(value: Any) -> Any:
    if isinstance(value, str):
        return canonical(value)
    if isinstance(value, dict):
        return {k: _canonical_value(v) for k, v in value.items()}
    return value


def param_diffs(a: dict, b: dict) -> Optional[List[str]]:
    """Per-detector hyperparameter differences, or None when either dump stores no hyperparameters."""
    pa, pb = a["env"].get("detector_params"), b["env"].get("detector_params")
    if pa is None or pb is None:
        return None
    pa, pb = _canonical_items(pa), _canonical_items(pb)
    diffs = []
    for name in sorted(pa.keys() | pb.keys()):
        if name not in pa or name not in pb:
            diffs.append(f"{name}: hyperparameters stored in one dump only")
            continue
        da, db = _canonical_value(pa[name]), _canonical_value(pb[name])
        for key in sorted(da.keys() | db.keys()):
            if key in da and key in db and values_equal(da[key], db[key]):
                continue
            diffs.append(f"{name}.{key}: A={da.get(key, '<missing>')!r} B={db.get(key, '<missing>')!r}")
    return diffs


def _provenance_problems(a: dict, b: dict, allow_same_source: bool, allow_subset: bool, tally: Tally) -> List[str]:
    problems = []
    ea, eb = a["env"], b["env"]
    same_source = all(ea.get(k) == eb.get(k) for k in ("git_head", "peyes_file")) and a["arm"] == b["arm"]
    if same_source and not allow_same_source:
        problems.append("both dumps have the same git_head, peyes_file and arm (use --allow-same-source)")
    full_a, full_b = ea.get("all_trials"), eb.get("all_trials")
    if full_a is None or full_b is None:
        tally.warnings.append("dumps without a stored full trial list (older tool): subset status not verified")
        return problems
    if sorted(full_a) != sorted(full_b):
        problems.append("stored full trial lists differ between dumps")
    is_subset = (
        ea.get("subset") or eb.get("subset")
        or sorted(a["trials"]) != sorted(full_a) or sorted(b["trials"]) != sorted(full_b)
    )
    if is_subset and not allow_subset:
        problems.append("a dump covers only a subset of the dataset's trials (use --allow-subset)")
    return problems


def compare(
        a: dict, b: dict, expect_differ: List[str], allow_same_source: bool = False, allow_subset: bool = False,
        allow_param_diff: bool = False,
) -> Tuple[Tally, List[str]]:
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
    problems += _provenance_problems(a, b, allow_same_source, allow_subset, tally)
    diffs = param_diffs(a, b)
    if diffs is None:
        tally.warnings.append("detector hyperparameters were not compared (not stored in one or both dumps)")
    else:
        tally.param_diffs = diffs
        if diffs and not allow_param_diff:
            problems.append(f"detector hyperparameters differ ({len(diffs)}; use --allow-param-diff)")
    _compare_group("", det_a, det_b, trials, True, tally)
    _compare_group("rater:", a["raters"], b["raters"], trials, False, tally)

    unknown = [d for d in expect_differ if d not in det_a and d not in {f"rater:{r}" for r in a["raters"]}]
    if unknown:
        problems.append(f"--expect-differ names not in dumps: {unknown}")
    whos = sorted(det_a) + [f"rater:{r}" for r in sorted(a["raters"])]
    for who in whos:
        n_mismatch = sum(tally.mismatch[who].values())
        if who in expect_differ and n_mismatch == 0:
            problems.append(f"{who}: expected to differ but is identical")
        if who not in expect_differ and n_mismatch:
            problems.append(f"{who}: {n_mismatch} mismatches")
    if tally.samples == 0:
        problems.append("nothing compared: 0 label samples")
    if tally.cells == 0:
        problems.append("nothing compared: 0 summary cells")
    return tally, problems


def differ_audit(tally: Tally, whos: List[str]) -> Dict[str, Dict[str, List[str]]]:
    """Per waived name: categories that differed and categories that matched."""
    audit: Dict[str, Dict[str, List[str]]] = {}
    for who in whos:
        categories = ("labels", "summary") if who.startswith("rater:") else ("labels", "metadata", "summary")
        differed = [c for c in categories if tally.mismatch.get(who, {}).get(c, 0)]
        audit[who] = {"differed": differed, "identical": [c for c in categories if c not in differed]}
    return audit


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
    if expect_differ:
        print("expect-differ audit (waived names, by category):")
        for who, cats in differ_audit(tally, expect_differ).items():
            print(f"  {who}: differed={cats['differed']} identical={cats['identical']}")
    for d in tally.details[:40]:
        print(f"  {d['who']} trial {d['trial']} {d['category']}: {d['detail']}")
    if len(tally.details) > 40:
        print(f"  ... {len(tally.details) - 40} more (see --json)")
    for diff in tally.param_diffs:
        print(f"  PARAM DIFF {diff}")
    for w in tally.warnings:
        print(f"WARNING: {w}")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument(
        "--expect-differ", default="",
        help="comma-separated detector names (suffixes stripped), `rater:RA`, or `raters` for all raters",
    )
    ap.add_argument("--json", default=None)
    ap.add_argument("--allow-same-source", action="store_true", help="permit dumps from the same git head, file and arm")
    ap.add_argument("--allow-subset", action="store_true", help="permit dumps covering a subset of the dataset's trials")
    ap.add_argument("--allow-param-diff", action="store_true", help="report, but do not fail on, hyperparameter differences")
    args = ap.parse_args(argv)

    expect = [canonical(s.strip()) for s in args.expect_differ.split(",") if s.strip()]
    a, b = load(args.a), load(args.b)
    if "raters" in expect:
        expect = [e for e in expect if e != "raters"] + [f"rater:{r}" for r in a["raters"]]
    tally, problems = compare(a, b, expect, args.allow_same_source, args.allow_subset, args.allow_param_diff)
    if tally.items:
        print_report(tally, a, b, expect)
    if args.json:
        payload = {
            "a": args.a, "b": args.b, "expect_differ": expect, "problems": problems, "warnings": tally.warnings,
            "param_diffs": tally.param_diffs, "expect_differ_audit": differ_audit(tally, expect),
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
