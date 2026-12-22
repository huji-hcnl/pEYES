# AGENTS.md

This file provides guidance to AI coding agents when working with code in this repository.

## Project

pEYES (`peyes` on PyPI) quantitatively compares eye-tracking event-detection algorithms against human-annotated ground
truth; see [README.md](README.md) and [Nir & Deouell (2026)](https://doi.org/10.3758/s13428-026-02983-5).

- **Versioning vs. the article:** `v0.1.0` and `v0.2.0`-`v0.2.2` reproduce the article's committed notebook pipeline
  (`v0.2.2` predates `D-10`). **v1.0 deliberately departs from the article's values** (`C-1`, `D-29`, `D-11`, `D-16`,
  `NH`, `REMoDNaV`, `I-DT`/`I-DVT` blinks, valid-sample windows, and coalescence `D-30`/`DET-2`/`DET-13`, `BaseDetector`
  chunk order `DET-8`, matching `MAT-1`, and boundary/match metrics `MET-1`..`MET-4`/`MET-8`; see
  [CHANGELOG.md](CHANGELOG.md)), without altering any omnibus
  significance verdict or headline conclusion: `52` of `54` omnibus tests keep their effect-size band, the `11` of `36`
  Friedman rank-1 shifts (including `NH` ahead of `Engbert` in `10` of `14` on HFC) are non-significant in both
  7-detector Nemenyi post-hoc tests (`p >= 0.982`), and `110` of `1,008` pairwise post-hoc cells change significance.
  `analysis/statistics/_helpers.py::friedman_nemenyi` now calls block-aware `posthoc_nemenyi_friedman` (`A-17` fixed);
  independent discrepancies in the printed paper (Fig. 6, Table 4, Table 2 `All/MN`, Appendix D2 Table 5, and the printed
  Friedman post-hoc tables) are documented in `CHANGELOG.md` and `docs/CODE_REVIEW.md` (`A-17`-`A-20`).
- **Published audit reports (tracked):** `docs/audit/` holds `main_text_diff.html` and `full_statistical_audit.html`
  (CC BY 4.0, see `docs/audit/LICENSE`) plus an `index.html` landing page; `.github/workflows/pages.yml` publishes this
  folder, and only this folder, to GitHub Pages. Their builders write their output here; never keep other copies.
- **Audit builders (tracked, CC BY 4.0):** `analysis/v1_audit/` holds `builders/` (package
  `analysis.v1_audit.builders`; `build_main_text_diff.py`, `build_full_statistical_audit.py`, see its `README.md`),
  `published_crops/` and `v1_figures/`. The builders stamp `PIPELINE_COMMIT` (`8603125`), the code state their inputs
  were computed at, not the commit they are built from.
- **Local audit artifacts (main checkout only, git-ignored):** `docs/CODE_REVIEW.md`, and in `analysis/v1_audit/` the
  builders' private inputs: `article.pdf`, `supplementary.docx`, and `data/` (`v1_release/{lund2013,hfc}/report_bundle.pkl`,
  `frozen_p0/` for the `5905a8c` published arm and the provenance re-runs, and `parity/v1_0_baseline_{lund2013,hfc}.pkl`
  plus `parity_v1_0_vs_v0_1_{lund2013,hfc}.json`).
- **Value-change guard:** Any change to `peyes/` or `analysis/` that could affect computed values must be verified
  against `analysis/v1_audit/data/` (`v1_release` bundles and `v1_0_baseline_{lund2013,hfc}.pkl` parity baselines), not just
  the `404`-test suite (`396` synthetic unit tests in `tests/unit_tests/` plus `8` in `tests/regression_tests/`, whose
  `synthetic_slice.pkl` covers only a 3-trial synthetic dependency-drift slice). Unmigrated Phase E parity scripts
  (`port_parity/{dump,compare,compare_cache}.py`) remain in git history at `d18c2ae:analysis/_phase_e/`.

## Environment & commands

- Python 3.12 and 3.14 (per README); dependency ranges (floor and major-version cap) are declared in [pyproject.toml](pyproject.toml), and exact floor
  pins are in `ci.yml`.
  `requires-python` itself has no upper bound: only the floor (3.12) is enforced.
- Use the project's local venv at `<main-checkout-root>/.venv` for all Python commands in this repo (including from
  worktrees): do not create a new venv or use a global/system Python.
- Install (editable, dev): `pip install -e ".[dev]"` (add `analysis` to the extras for `analysis/`)
- Run the whole test suite: `python -m unittest discover -s tests`
- Run a single module by dotted path, e.g.: `python -m unittest tests.unit_tests.data_models.test_event`
- Run a single test case/method: append `.ClassName` or `.ClassName.test_method` to the dotted path above, e.g.
  `python -m unittest tests.unit_tests.utils.test_vector_utils.TestVectorUtils.test_merge_chunks`
- Tests use the stdlib `unittest` framework (`unittest.TestCase`), not pytest.
- Lint with `ruff check peyes tests "docs/User Guide"` (`ruff==0.16.5`, configured in [pyproject.toml](pyproject.toml));
  CI in [.github/workflows/ci.yml](.github/workflows/ci.yml) runs on pushes to `main`/`dev`, pull requests, nightly, and
  `workflow_dispatch`:
  1. `lint`: `ruff check peyes tests "docs/User Guide"` (Python 3.12).
  2. `package`: `python -m build`, `twine check --strict`, pure-MIT `sdist` check (verifying `analysis/` and
     `tests/regression_tests/` are excluded), and the `396` `tests/unit_tests/` against the built wheel.
  3. `test`: full `404`-test suite + `pip check` + report-only coverage (`coverage.xml`, no threshold) + Kaleido smoke
     test on `ubuntu-latest` Python 3.12 (floor-pinned deps), `ubuntu-latest` Python 3.14 (latest deps), and
     `windows-latest` Python 3.12 (latest deps).
- `tests/regression_tests/` guards against dependency-version drift (`8` tests across `test_dependency_drift.py` and
  `test_analysis_statistics.py`): it runs the detect -> events -> match -> metrics pipeline (all 7 detectors, event
  kinematics, matched features, and all 7 event-level SDT metrics) on a 100% synthetic 3-trial fixture
  (`synthetic_slice.pkl`) and compares against `synthetic_slice_golden.pkl` generated under floor-pinned dependencies.
  See `_harness.py`, `fixtures/build_fixture.py`, and `fixtures/generate_golden.py` for fixture regeneration.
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

- `peyes/_DataModels/Detector.py`: `BaseDetector` (ABC) implements the shared `detect()` pipeline (mask all raw
  `missing_value` samples to `NaN`, detect/pad `BLINK` runs, estimate and validate sampling rate via
  `_check_sampling_rate`, run algorithm-specific `_detect_impl` on `NaN`-masked coordinates, reset chunks
  `< min_event_samples` to `UNDEFINED` **before** merging same-label chunks separated by `< min_event_samples` without
  merging `UNDEFINED`, and parse labels). `NHDetector` and `REMoDNaVDetector` use `_check_sampling_rate` to raise
  `peyes.UnsupportedSamplingRateError` (`peyes/_utils/errors.py`, alongside `TrialEdgeNaNError`; `IDTDetector` and
  `IDVTDetector` raise it from their window-size check). Each algorithm (`IVT`, `IVVT`, `IDT`, `IDVT`, `Engbert`, `NH`,
  `REMoDNaV`) subclasses `BaseDetector` (`_detect_impl`, `get_default_params`); register any new detector in
  `peyes/_base/create.py::create_detector` as well.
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
- `analysis/`, `tests/regression_tests/`, `docs/User Guide/`, and `docs/audit/` are excluded from both the wheel and
  the pure-MIT `sdist` (which ships `peyes/` and the `396` unit tests in `tests/unit_tests/`): `analysis/` holds the
  CC BY 4.0 scripts and notebooks behind the article (`_article_results`, by dataset/experiment) and the audit builders
  (`v1_audit/`), `tests/regression_tests/` exercises `analysis.process` on `synthetic_slice.pkl`, `docs/User Guide/`
  holds end-user tutorial notebooks, and `docs/audit/` holds the published v1.0 vs. article HTML reports.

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
