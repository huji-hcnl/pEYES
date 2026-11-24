"""
Does the block-aware post-hoc result depend on the scikit-posthocs version? The report's block-aware p-values come from
the shared environment's scikit-posthocs (0.16.1: studentized range from scipy). The floor pin of the repository
(0.9.0) implements the same test with statsmodels' `psturng`, whose p-values are clipped to [0.001, 0.9]. This script
runs the floor version's `posthoc_nemenyi_friedman` on the very matrices of the report bundles and compares.

Three steps, two environments (both need PYTHONPATH at this worktree; `export` and `compare` also need
PEYES_ANALYSIS_BASE_DIR at the base directory holding the report bundles):

    shared venv   python -m analysis._phase_e.article_reproduction.library_version_check export <scratch dir>
    floor venv    python -m analysis._phase_e.article_reproduction.library_version_check run <scratch dir>
    shared venv   python -m analysis._phase_e.article_reproduction.library_version_check compare <scratch dir>

`compare` also writes library_version_check.json next to the report bundles, which the report builder quotes.
Result (recorded in docs/CODE_REVIEW.md, A-17): significance at 0.05 is identical in all 1,512 cells (72 tests x 21 pairs);
the only marker differences are 367 cells that print `***` with 0.16.1 and `**` with 0.9.0, because 0.9.0 cannot report
p below 0.001; p-values above 0.9 are clipped as well.
"""
import json
import os
import pickle
import sys
from typing import Dict, List

import numpy as np

DETECTORS = ["ivt", "ivvt", "idt", "idvt", "engbert", "nh", "remodnav"]


def export(out_dir: str) -> None:
    from analysis._phase_e.article_reproduction.lund2013_helpers import PROCESSED_DATA_DIR

    arrays: Dict[str, np.ndarray] = {}
    index: List[list] = []
    for dataset in ("lund2013", "hfc"):
        with open(os.path.join(PROCESSED_DATA_DIR, dataset, "report_bundle.pkl"), "rb") as f:
            bundle = pickle.load(f)
        for row in bundle["omnibus"]:
            if row["test"] != "Friedman":
                continue
            for arm, res in row["arms"].items():
                i = len(index)
                arrays[f"m{i}"] = res["matrix"][DETECTORS].to_numpy(float)
                arrays[f"new{i}"] = res["posthoc_block"].loc[DETECTORS, DETECTORS].to_numpy(float)
                index.append([dataset, row["item"], row["measure"], row["gt"], arm])
    np.savez(os.path.join(out_dir, "matrices.npz"), **arrays)
    with open(os.path.join(out_dir, "index.json"), "w") as f:
        json.dump(index, f)
    print("exported", len(index), "tests")


def run(out_dir: str) -> None:
    import scikit_posthocs as sp

    data = np.load(os.path.join(out_dir, "matrices.npz"))
    with open(os.path.join(out_dir, "index.json")) as f:
        n = len(json.load(f))
    np.savez(os.path.join(out_dir, "floor_p.npz"),
             **{f"old{i}": sp.posthoc_nemenyi_friedman(data[f"m{i}"]).to_numpy() for i in range(n)})
    print("scikit_posthocs", sp.__version__, "ran", n, "tests")


def compare(out_dir: str) -> None:
    from analysis._phase_e.article_reproduction.posthoc import marker

    data, floor = np.load(os.path.join(out_dir, "matrices.npz")), np.load(os.path.join(out_dir, "floor_p.npz"))
    with open(os.path.join(out_dir, "index.json")) as f:
        n = len(json.load(f))
    upper = np.triu_indices(len(DETECTORS), 1)
    cells = significance_differs = marker_differs = low = high = 0
    largest = 0.0
    by_marker: Dict[tuple, int] = {}
    for i in range(n):
        new, old = data[f"new{i}"][upper], floor[f"old{i}"][upper]
        cells += len(new)
        largest = max(largest, float(np.abs(new - old).max()))
        significance_differs += int(np.sum((new < 0.05) != (old < 0.05)))
        for a, b in zip(new, old):
            if marker(a) != marker(b):
                marker_differs += 1
                by_marker[(marker(a), marker(b))] = by_marker.get((marker(a), marker(b)), 0) + 1
        low += int(np.sum(old <= 0.0010000001))
        high += int(np.sum(old >= 0.8999999))
    print(f"tests {n}, cells {cells}; largest |p difference| {largest:.4f}")
    print(f"cells whose significance at 0.05 differs: {significance_differs}")
    print(f"cells whose marker differs: {marker_differs}, by (0.16.1 marker, 0.9.0 marker): {by_marker}")
    print(f"0.9.0 p-values on the clip bounds: <= 0.001 in {low}, >= 0.9 in {high}")

    from analysis._phase_e.article_reproduction.lund2013_helpers import PROCESSED_DATA_DIR

    result = {"tests": n, "cells": cells, "largest_p_difference": largest, "significance_differs": significance_differs,
              "marker_differs": marker_differs, "by_marker": [[a, b, count] for (a, b), count in by_marker.items()],
              "clipped_low": low, "clipped_high": high}
    with open(os.path.join(PROCESSED_DATA_DIR, "library_version_check.json"), "w") as f:
        json.dump(result, f)


if __name__ == "__main__":
    mode, directory = sys.argv[1], sys.argv[2]
    os.makedirs(directory, exist_ok=True)
    {"export": export, "run": run, "compare": compare}[mode](directory)
