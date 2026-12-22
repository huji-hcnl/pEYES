![peyes](https://github.com/user-attachments/assets/51d0138d-8e79-4530-96e9-1fce1393dcd3)
# pEYES
## A Python Package for Eye-Tracking Researchers

pEYES is a Python package for quantitative evaluation of eye-movement (EM) detection algorithms that classify raw gaze samples into events such as fixations and saccades. It implements seven widely used algorithms and benchmarks them against human-annotated ground-truth datasets across more than 20 sample-, event-, match-, and boundary-level metrics.

Using pEYES, [Nir & Deouell (2026)](https://doi.org/10.3758/s13428-026-02983-5) compared seven detection algorithms against two human-annotated datasets and found that no single algorithm is universally optimal: performance varied by
dataset, metric, and event type. However, adaptive-threshold algorithms - where detection thresholds are calculated from raw data - generally outperformed global-threshold algorithms that use an _a priori_ defined threshold.<br>
See the publication for the full methodology and comparison.

## Overview
- **Datasets (`peyes.datasets`)**: Download, cache, and parse four public, human-annotated eye-tracking datasets (`lund2013`, `irf`, `hfc`, `gazecom`) into a uniform `pandas.DataFrame` schema, or standardize custom recordings with `peyes.parse_data`.
- **Event Detection (`peyes.create_detector`)**: Configure and run seven velocity- and dispersion-based detection algorithms (`ivt`, `ivvt`, `idt`, `idvt`, `engbert`, `nh`, `remodnav`) on built-in or custom gaze data.
- **Evaluation & Matching (`sample_metrics`, `event_metrics`, `match_metrics`, `channel_metrics`)**: Quantify agreement against human annotations or between detectors at the sample, event, matched-pair, and onset/offset boundary levels.
- **Visualization (`peyes.visualize`)**: Generate Plotly figures (gaze trajectories, heatmaps, time series, event summaries, main-sequence plots, scarfplots) and export annotated gaze videos.

## Installation Instructions
Tested with Python `3.12` and `3.14` (`requires-python >= 3.12`).

Install from PyPI:
```bash
pip install peyes
```
For development, clone the repository and install it in editable mode:
```bash
git clone https://github.com/huji-hcnl/pEYES.git
cd pEYES
python -m venv env
env\Scripts\activate  # on Windows; use `source env/bin/activate` on macOS/Linux
pip install -e .
```

Upgrading or reproducing [Nir & Deouell (2026)](https://doi.org/10.3758/s13428-026-02983-5)? Version 1.0.0 fixes
article-facing issues and therefore changes reported values; run `pip install "peyes<1"` to reproduce the article's
pipeline, and see [Versioning](#versioning) and [CHANGELOG.md](https://github.com/huji-hcnl/pEYES/blob/main/CHANGELOG.md) for breaking changes and known issues.

## Usage
pEYES is designed for scientific use by anyone with basic Python familiarity. Public functions and submodules carry
docstrings accessible via `help()`:
```python
import peyes
help(peyes.create_detector)
help(peyes.event_metrics)
```
For a step-by-step walkthrough of the entire public API, see the [User Guide](https://github.com/huji-hcnl/pEYES/blob/main/docs/User%20Guide/README.md) notebooks in
`docs/User Guide/`.

## Citation & License
The pEYES package (`peyes/`, `tests/`, and `docs/`) is distributed under the MIT License (see [LICENSE](https://github.com/huji-hcnl/pEYES/blob/main/LICENSE));
the PyPI source distribution (`sdist`) ships only pure-MIT package and unit-test sources, excluding repository-only
`analysis/` and `tests/regression_tests/`. The `analysis/` directory (the scripts and notebooks behind the article) and
the article itself are licensed under CC BY 4.0 (see [analysis/LICENSE](https://github.com/huji-hcnl/pEYES/blob/main/analysis/LICENSE)). Individual datasets and upstream detection
libraries carry their own licenses; check each dataset's or detector's metadata before redistribution.

If you use this package in your research, please cite [Nir & Deouell (2026)](https://doi.org/10.3758/s13428-026-02983-5):
```bibtex
@article{nir2026systematic,
  title={Systematic classification differences across eye movement detection algorithms},
  author={Nir, Jonathan and Deouell, Leon Y},
  journal={Behavior Research Methods},
  volume={58},
  number={4},
  pages={109},
  year={2026},
  publisher={Springer}
}
```

Please also cite the original authors of any built-in dataset or detection algorithm you use. Dataset licenses and citations are available via `peyes.datasets.get_metadata("<dataset>")`, and detector citations and parameter docs via `print(peyes.create_detector(...).documentation())`.

## Acknowledgements
We are grateful for the support of the [Center for Interdisciplinary Data Science Research (CIDR)](https://cidr.huji.ac.il/) at the [Hebrew University of Jerusalem](https://new.huji.ac.il/). In particular, we thank Haimasree Bhattacharya from CIDR for her assistance in publishing this package.

## Versioning
[Nir & Deouell (2026)](https://doi.org/10.3758/s13428-026-02983-5) is based on pEYES v0.1.0. Releases 0.2.0 to 0.2.2
fix non-article-facing bugs, improve performance, and add Python 3.14 support while **reproducing v0.1.0's detection,
matching, and metric values bit-for-bit on the article's datasets and pipeline** (a few printed numbers in the paper
come from earlier notebook runs or transcription typos; see [CHANGELOG.md](https://github.com/huji-hcnl/pEYES/blob/main/CHANGELOG.md)).

Version 1.0.0 deliberately **departs** from the article: it resolves the deferred algorithmic and metric issues whose
correction alters reported numbers (angular velocities, velocity-threshold conversions, event matching and boundary
alignment, and the Engbert, NH, REMoDNaV, I-DVT, and I-DT detectors). Re-running the article's full analysis under
v1.0.0 changes none of its headline conclusions: no omnibus test changes significance or direction, and 52 of 54 keep
their effect-size band. Although the top-ranked detector shifts in 11 of 36 Friedman tests (including NH ahead of
Engbert in 10 of 14 on HFC), none of those rank changes is significant in any seven-detector Nemenyi post-hoc test
(`p >= 0.98`). Because underlying numerical values differ, see
[CHANGELOG.md](https://github.com/huji-hcnl/pEYES/blob/main/CHANGELOG.md) for the complete list of changes and their
measured impact on the published results.
