"""
Regenerates `synthetic_slice_golden.pkl` from `synthetic_slice.pkl` by running the pipeline
(`tests/regression_tests/_harness.py::run_slice`).

Run this under the floor-pinned dependency versions declared in `pyproject.toml` (Python 3.12 with floor
`numpy`/`pandas`/`scipy` pins) so the golden pickle is readable across both floor and latest environments.

Usage (from the repo root, with PYTHONPATH set to the repo root):
    python tests/regression_tests/fixtures/generate_golden.py
"""
import os

import pandas as pd

import tests.regression_tests._harness as harness

_FIXTURES_DIR = os.path.dirname(os.path.abspath(__file__))
_INPUT_PATH = os.path.join(_FIXTURES_DIR, "synthetic_slice.pkl")
_GOLDEN_PATH = os.path.join(_FIXTURES_DIR, "synthetic_slice_golden.pkl")


def main() -> None:
    dataset = pd.read_pickle(_INPUT_PATH)
    golden = harness.run_slice(dataset)
    pd.to_pickle(golden, _GOLDEN_PATH)
    print(f"Wrote golden reference to {_GOLDEN_PATH}")
    for key, df in golden.items():
        print(f"  {key}: shape={df.shape}")


if __name__ == "__main__":
    main()
