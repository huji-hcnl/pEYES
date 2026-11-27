"""
Checks a `dump.py` pickle's labels against an existing pipeline cache (`labels.pkl` for lund2013, `raw_labels.pkl`
for hfc), to show the old caches are reproducible. Cache columns are (trial_id, labeler, iteration) with samples
NaN-padded to the longest trial; a dump label array must equal the cache column's leading samples exactly, with only
NaN padding after. Detector names map to cache labelers one to one (`ivt`, `ivt_new`, `idt_pub`, ...): looked up in
`--cache-dir` first, then in the sibling `<cache-dir parent>_pub/<dataset>` directory (override: `--pub-cache-dir`).
Human raters are checked too. Exit code is non-zero on any mismatch, or when nothing was compared.

Usage:
    python -m analysis._phase_e.port_parity.compare_cache dump.pkl --cache-dir <...>/merged_article_reproduction/lund2013
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

_LABEL_FILE = {"lund2013": "labels.pkl", "hfc": "raw_labels.pkl"}


def default_pub_dir(cache_dir: str) -> str:
    parent, dataset = os.path.split(os.path.normpath(cache_dir))
    return os.path.join(os.path.dirname(parent), f"{os.path.basename(parent)}_pub", dataset)


def load_cache(directory: str, dataset: str) -> Optional[pd.DataFrame]:
    path = os.path.join(directory, _LABEL_FILE[dataset])
    return pd.read_pickle(path) if os.path.isfile(path) else None


def column_matches(cache: pd.DataFrame, key: tuple, labels: np.ndarray) -> Optional[int]:
    """Number of mismatching samples against one cache column (None when the column is absent)."""
    if key not in cache.columns:
        return None
    col = cache[key].to_numpy(dtype=np.float64)
    n = labels.size
    if col.size < n:
        return n
    head, tail = col[:n], col[n:]
    expected = labels.astype(np.float64)
    differs = ~((head == expected) | (np.isnan(head) & np.isnan(expected)))
    return int(differs.sum() + (~np.isnan(tail)).sum())


def check(dump: dict, caches: List[pd.DataFrame]) -> Dict[str, Dict[str, int]]:
    """Per labeler: compared columns, mismatching columns, mismatching samples, samples compared, missing columns."""
    stats: Dict[str, Dict[str, int]] = {}
    groups = {**{n: v for n, v in dump["detectors"].items()}, **{r: v for r, v in dump["raters"].items()}}
    for name, per_trial in groups.items():
        s = stats.setdefault(name, dict(columns=0, bad_columns=0, bad_samples=0, samples=0, missing=0))
        for tr, item in per_trial.items():
            bad = None
            for cache in caches:
                bad = column_matches(cache, (tr, name, 1), item["labels"])
                if bad is not None:
                    break
            if bad is None:
                s["missing"] += 1
                continue
            s["columns"] += 1
            s["samples"] += int(item["labels"].size)
            s["bad_samples"] += bad
            s["bad_columns"] += int(bad > 0)
    return stats


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dump")
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--pub-cache-dir", default=None)
    args = ap.parse_args(argv)

    with open(args.dump, "rb") as f:
        dump = pickle.load(f)
    dataset = dump["dataset"]
    main_cache = load_cache(args.cache_dir, dataset)
    if main_cache is None:
        print(f"FAIL: no {_LABEL_FILE[dataset]} in {args.cache_dir}")
        return 1
    caches = [main_cache]
    pub_cache = load_cache(args.pub_cache_dir or default_pub_dir(args.cache_dir), dataset)
    if pub_cache is not None:
        caches.append(pub_cache)

    stats = check(dump, caches)
    print(f"dump arm={dump['arm']} dataset={dataset} trials={len(dump['trials'])}; caches loaded: {len(caches)}")
    print(f"{'labeler':<14}{'columns':>8}{'bad cols':>9}{'bad samples':>12}{'samples':>10}{'no column':>10}")
    problems = []
    for name, s in stats.items():
        print(f"{name:<14}{s['columns']:>8}{s['bad_columns']:>9}{s['bad_samples']:>12}{s['samples']:>10}{s['missing']:>10}")
        if s["missing"]:
            problems.append(f"{name}: {s['missing']} trials have no cache column")
        if s["bad_columns"]:
            problems.append(f"{name}: {s['bad_columns']} columns differ ({s['bad_samples']} samples)")
    total = sum(s["columns"] for s in stats.values())
    detectors_compared = {n for n in dump["detectors"] if stats[n]["columns"]}
    print(f"total columns compared: {total}; detectors with a cache column: {sorted(detectors_compared)}")
    if not total:
        problems.append("nothing compared")
    if problems:
        print("FAIL:\n  " + "\n  ".join(problems))
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
