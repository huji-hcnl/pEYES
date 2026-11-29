# AGENTS.md

This file provides guidance to AI coding agents when working with code in this repository.

## Project

pEYES (`peyes` on PyPI) quantitatively compares eye-tracking event-detection algorithms against human-annotated ground
truth; see [README.md](README.md) and [Nir & Deouell (2026)](https://doi.org/10.3758/s13428-026-02983-5).

- **Versioning vs. the article:** `v0.1.0` and `v0.2.0`-`v0.2.2` reproduce the article's committed notebook pipeline
  (`v0.2.2` predates `D-10`). **v1.0 deliberately changes article-facing values** (`C-1`, `D-29`, `D-11`, `D-16`, `NH`,
  `REMoDNaV`, and `I-DT` blinks `D-30`; see [CHANGELOG.md](CHANGELOG.md)) without changing any significance verdict or
  conclusion. Independent discrepancies in the printed paper (Fig. 6, Table 4, Table 2 `All/MN`, and the Friedman
  post-hoc call `A-17`) are documented in `CHANGELOG.md` and `docs/CODE_REVIEW.md` (`A-17`-`A-20`).
- **Local audit artifacts (main checkout only, git-ignored):** `docs/CODE_REVIEW.md` and `docs/v1_audit/`, which holds
  `article.pdf`, `supplementary.docx`, `main_text_diff.html`, `full_statistical_audit.html`, `builders/`
  (`build_main_text_diff.py`, `build_full_statistical_audit.py`), `published_crops/`, `v1_figures/`, and `data/`
  (`v1_release/{lund2013,hfc}/report_bundle.pkl`, `frozen_p0/` for the `5905a8c` published arm, and `parity/S7_*.pkl` +
  `gate_S7_*.json`).
- **Value-change guard:** Any change to `peyes/` or `analysis/` that could affect computed values must be verified
  against `docs/v1_audit/data/` (`v1_release` bundles and `S7` parity dumps), not just the unit test suite (`tests/regression_tests/`
  covers only a 3-trial dependency-drift slice). Unmigrated Phase E parity scripts (`port_parity/{dump,compare,compare_cache}.py`)
  are preserved in git history at `d18c2ae:analysis/_phase_e/`.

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
  metric rather than exposing generic parametrized functions. (`alignment_metrics` re-exports its private functions
  directly and is exposed on `peyes` under both `peyes.channel_metrics` and `peyes.alignment_metrics`.)
- `peyes/visualize/`: Plotly-based figure builders (gaze trajectories/heatmaps, event/feature summaries,
  scarfplots, video export), exposed as both `peyes.visualize` and `peyes.visualization`.
- `analysis/`, `docs/User Guide/`, and git-ignored `docs/v1_audit/` are not part of the installed wheel: `analysis/`
  holds the scripts and notebooks behind the article (`_article_results`, by dataset/experiment), `docs/User Guide/`
  holds end-user tutorial notebooks, and `docs/v1_audit/` (in the main checkout) holds the v1.0 vs. article HTML reports
  and their builders/data.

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
