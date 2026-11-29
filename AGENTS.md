# AGENTS.md

This file provides guidance to AI coding agents when working with code in this repository.

## Project

pEYES is a Python package for quantitatively comparing eye-tracking event-detection (fixation/saccade/etc.)
algorithms against human-annotated ground truth. See [README.md](README.md) for the full description and citation.
Published on PyPI as `peyes`; the article's behavior is described in [Nir & Deouell (2026)](https://doi.org/10.3758/s13428-026-02983-5).
**v1.0 deliberately changes article-facing values** (C-1, D-29, D-11, D-16, NH, REMoDNaV and, with D-30, I-DT's
blinks; see `CHANGELOG.md`'s 1.0.0 section) without changing any significance verdict or conclusion of the article (on HFC NH now ranks first over Engbert in 8 of 14
Friedman tests, never significantly under corrected tests; CHANGELOG 1.0.0). The article's analysis pipeline
is reproduced bit-for-bit (a few printed values, Fig. 6, Table 4 and Table 2's All/MN, come from earlier notebook states or
are typos: CHANGELOG 1.0.0, A-18 to A-20) by v0.1.0 and v0.2.0 to v0.2.2 (`docs/CODE_REVIEW.md` §13 and §13b in the main checkout;
the tag v0.2.2 predates D-10). The reference data of this work live in the main checkout's git-ignored `output/phase_e/`
(not in worktrees): `frozen_p0/` (the published arm), `v1_release/<dataset>/report_bundle.pkl`, `parity/` (S6 and S7
dumps, S7 gate) and `reports/` (the audit and the comparison report). From this tree the published arm is read from
those frozen caches in `output/phase_e/frozen_p0/`, produced at the P0 commit `5905a8c` with `analysis/_phase_e/article_reproduction/published_detectors.py`
(I-DT/I-DVT with D-10 undone; `analysis/_phase_e` was removed in `f73b97f`, its last commit is `d18c2ae`: `git show d18c2ae:analysis/_phase_e/article_reproduction/published_detectors.py`, or `git checkout d18c2ae -- analysis/_phase_e` to restore it); this tree's `peyes` cannot recompute it. The port of the audited Phase E fixes plus D-30 matched them exactly on all 133 recordings
(63 Lund2013, 70 HFC): the parity gates of `analysis/_phase_e/port_parity` (dump, compare, compare_cache; run from `d18c2ae`, see above) passed, and
the only labels that differed from the drop-in versions of those fixes were I-DT's (D-30): 3,341 restored blink samples plus 28
neighbouring samples on Lund2013 (17,154 plus 61 on HFC). v1.0 then adds the NH changes (PSO end D-31, trial-edge saccades
D-35, blinks bounding the onset, offset and PSO-end searches, NaN-velocity samples UNDEFINED) and a REMoDNaV zero-pad warning
(values unchanged); the S7 gate (`output/phase_e/parity/gate_S7_vs_S6_<dataset>.json`) shows that only NH
differs from the earlier state, in 5,451 samples in 50 of 63 Lund2013 recordings and 2,454 samples in 63 of 70 HFC
recordings, with every other detector and the sampling rate identical. D-10 (I-DT's
trailing samples, 250 and 127 samples of I-DT and I-DVT on Lund2013) is part of v1.0 and has no meaningful effect on
its own. Any further change to `peyes/` or `analysis/` that could affect a computed value must be checked against
the frozen v1.0 report bundles (`output/phase_e/v1_release/<dataset>/report_bundle.pkl` in the main checkout,
regenerated after the NH changes; each holds the published and the v1.0 arm) and the parity dumps (the tooling that makes and compares them is no longer in this tree: restore it from `d18c2ae`, see above), not just against the test suite: the
tests do not cover this on their own (see T-2), and `tests/regression_tests/` is the one narrower guard that exists
(dependency-version drift, not correctness).

## Environment & commands

- Python 3.12 and 3.14 (per README); dependency ranges (floor and major-version cap) are declared in [pyproject.toml](pyproject.toml); the exact floor
  pins are in `ci.yml`.
  `requires-python` itself has no upper bound - only the floor (3.12) is enforced.
- Use the project's local venv at `<main-checkout-root>/.venv` for all Python commands in this repo (including from
  worktrees): do not create a new venv or use a global/system Python.
- Install (editable, dev): `pip install -e ".[dev]"` (add `analysis` to the extras for `analysis/`)
- Run the whole test suite: `python -m unittest discover -s tests`
- Run a single module by dotted path, e.g.: `python -m unittest tests.unit_tests.data_models.test_event`
- Run a single test case/method: append `.ClassName` or `.ClassName.test_method` to the dotted path above, e.g.
  `python -m unittest tests.unit_tests.utils.test_vector_utils.TestVectorUtils.test_merge_chunks`
- Tests use the stdlib `unittest` framework (`unittest.TestCase`), not pytest.
- Lint with `ruff check peyes tests` (configured in [pyproject.toml](pyproject.toml)); CI in
  [.github/workflows/ci.yml](.github/workflows/ci.yml) runs a ruff lint job (Python 3.12) and the test suite on Python 3.12
  (floor-pinned dependencies) and Python 3.14 (latest dependencies), on pushes to `main`/`dev`, pull requests, nightly
  and on manual dispatch; each test cell also writes a report-only coverage summary (no threshold) and uploads
  `coverage.xml`.
- `tests/regression_tests/` guards against dependency-version drift: it runs the real detect → match → metrics
  pipeline (several detector algorithms) on a small, real, checked-in Lund2013 slice and compares the result
  against a golden reference generated under floor-pinned dependencies. See its module docstrings
  (`_harness.py`, `fixtures/build_fixture.py`, `fixtures/generate_golden.py`) for how/when to regenerate the
  fixtures.
- NOTE: the shared venv's editable `peyes` install points at one specific checkout, so `import peyes` from a
  different worktree silently loads that checkout's code (and `python -m` / `python -c` put the current working
  directory at `sys.path[0]`). Run commands from the active worktree directory with `PYTHONPATH` pointing to it
  (`$env:PYTHONPATH = "<this worktree>"` in PowerShell, or `PYTHONPATH=<this worktree>` in POSIX shells) and confirm
  with `python -c "import peyes; print(peyes.__file__)"`.

## Architecture

The installable package lives in `peyes/`; `peyes/__init__.py` is the public API surface: it re-exports a small set
of top-level functions/submodules and hides everything else behind underscore-prefixed internal packages
(`_DataModels`, `_base`, `_utils`). When adding functionality, wire new public entry points through
`peyes/__init__.py` rather than having callers reach into `_DataModels`/`_base`/`_utils` directly.

**Pipeline shape:** raw gaze samples (`t`, `x`, `y`) → per-sample event **labels** (`EventLabelEnum`: UNDEFINED,
FIXATION, SACCADE, PSO, SMOOTH_PURSUIT, BLINK) → **Event objects** (label + its slice of samples) → **matching**
between two label/event sequences (e.g. detector output vs. human rater) → **metrics** computed over labels, events,
or matches.

- `peyes/_DataModels/Detector.py`: `BaseDetector` (ABC) implements the shared `detect()` pipeline (blink detection
  → NaN-out blink samples → algorithm-specific `_detect_impl` → merge/drop short chunks → parse labels). `detect()` also calls a
  per-detector `_check_sampling_rate` hook right after estimating the rate; `NHDetector` and `REMoDNaVDetector` use it to raise
  `peyes.UnsupportedSamplingRateError` (`peyes/_utils/errors.py`, with `TrialEdgeNaNError`; I-DT and I-DVT raise it from their
  window-size check). Each
  algorithm (IVT, IVVT, IDT, IDVT, Engbert, NH, REMoDNaV, …) is a subclass implementing `_detect_impl` and
  `get_default_params`. `peyes/_base/create.py::create_detector` is a string-keyed factory over these subclasses:
  add a new algorithm there too when adding a detector class.
- `peyes/_DataModels/Event.py`: `BaseEvent` (ABC) and its per-label subclasses (`FixationEvent`, `SaccadeEvent`,
  …), constructed via `BaseEvent.make`/`make_multiple` from a label + sample arrays.
- `peyes/_DataModels/EventMatcher.py`: static matching strategies (first/last/max/longest overlap, IoU, onset/offset
  difference, window-based, L2 timing, generic) between two event sequences; `peyes/_base/match.py::match` is the
  string-keyed dispatcher over these.
- `peyes/_DataModels/DatasetLoader.py`: one loader class per built-in human-annotated dataset (Lund2013, IRF, HFC,
  GazeCom), each downloading/parsing into a common `pd.DataFrame` shape; dispatched by
  `peyes/datasets/load_dataset.py`.
- `peyes/_DataModels/config.py`: shared defaults (viewer distance, screen/pixel geometry, per-label
  min/max duration and plot color via `EVENT_MAPPING`); `peyes/_base/set_config.py` lets callers override these
  globally.
- Metrics packages (`event_metrics/`, `sample_metrics/`, `match_metrics/`, `alignment_metrics/`) each wrap a private
  `_get_features.py`/similar module with a `__init__.py` of thin, specifically-named public functions (e.g.
  `event_metrics.saccade_rate`, `match_metrics.time_iou`): follow this wrap-and-re-export pattern when adding a
  metric rather than exposing generic parametrized functions. (`alignment_metrics`, exposed as `peyes.channel_metrics`, instead
  re-exports its private functions directly.)
- `peyes/visualize/`: Plotly-based figure builders (gaze trajectories/heatmaps, event/feature summaries,
  scarfplots, video export), re-exported as `peyes.visualization`.
- `analysis/` and `docs/User Guide/` are not part of the installed package: `analysis/` holds the scripts/notebooks
  that produced the article's figures and results (`_article_results`, by dataset/experiment; the Phase E audit and v1.0
  reproduction tooling `_phase_e` was removed in `f73b97f`, last at `d18c2ae`), and `docs/User Guide/` holds
  end-user tutorial notebooks.

## Git workflow

This repo uses a worktree-branch → `dev` → `origin/dev` → `main` (via PR) flow. Full details for each stage are in [docs/GIT_WORKFLOW.md](docs/GIT_WORKFLOW.md); read it before merging, rebasing, or pushing
anything in this repo. Summary:

- `main` is off limits except on an explicit, specific user instruction in the current session.
- `dev` is the integration branch; every session/agent works on its own branch (in a worktree under `.worktrees/<branch>` where supported)
  and rebases onto `dev`, never `main`.
- Every step that touches shared state (merging into `dev`, pushing to `origin/dev`, opening/merging the
  `dev` → `main` PR) happens only when the user explicitly asks for it, not automatically after a prior step
  succeeds.
- Commit small and often on the working branch; merge into `dev` with `--no-ff` only at meaningful checkpoints; tag
  `backup/<description>` refs before large rebases or after completing a body of work.
