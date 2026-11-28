# Changelog

All notable changes to pEYES are documented here. This project uses [semantic versioning](https://semver.org);
while the major version is `0`, breaking changes bump the **minor** version.

## [1.0.0] - not yet released

The release that applies the article-facing findings from the code review that earlier releases left open, because
fixing them changes values the article reports. **It is the first release in which reported results change relative
to [Nir & Deouell (2026)](https://doi.org/10.3758/s13428-026-02983-5)**, on purpose, and none of the changes alters a
conclusion of the article (see "Effect on the published results"). The article's pipeline (its committed notebook
outputs) is reproduced by 0.1.0 and by every 0.2.x release, not by 1.0.0; a few printed values differ for other reasons
(see below). As in 0.2.0, many of these fixes alter results silently rather than
raising, so read the breaking changes before upgrading.

### Breaking changes

| What changed | Before | After |
|---|---|---|
| `velocities(unit="deg"/"rad")` and `accelerations(unit="deg"/"rad")` of any event, and every feature built on them: `peak_velocity`, `median_velocity`, `min_velocity`, `peak_acceleration`, `summary()`, `event_summary`, the main-sequence figure (C-1) | the px/s rate went through a transform meant for a spatial extent, which saturates at 180 deg/s (a true 500 deg/s saccade read about 154 deg/s at the Lund2013 geometry) | the px/s rate is scaled by the linear per-pixel angle, so velocities are correct in absolute terms |
| `IVTDetector`, `IVVTDetector` and `IDVTDetector`: the saccade and smooth-pursuit velocity thresholds (D-29) | converted from deg/s to px/s with the same saturating transform, so the default 45 deg/s saccade threshold was 5.5% too high at the Lund2013 geometry (1.8% for the 26 deg/s smooth-pursuit threshold) | converted with the linear per-pixel constant, as `NHDetector` already did |
| `IDVTDetector`: smooth pursuit (D-11) | "neither fixation nor saccade", which also caught samples with no velocity (a trial's first sample, samples next to a blink) | an explicit condition: outside an I-DT fixation and at or below the saccade velocity threshold (a finite velocity) |
| `EngbertDetector`: axial velocity, and `deriv_window_size` (D-16) | summed three samples on each side and divided by 5, a different span and normaliser than the published estimator; an even window size was accepted | the Engbert and Kliegl (2003) estimator, `(x[n+2] + x[n+1] - x[n-1] - x[n-2]) / (6 dt)` at the default window of 5; an even, non-integer or smaller-than-3 `deriv_window_size` raises `ValueError` in the constructor |
| `NHDetector` (D-2, D-5, D-6, D-7, D-8) | the peak-threshold search always started at 300 deg/s; saccade and PSO spans overwrote blink labels; an even Savitzky-Golay window was used as is; PSO windows holding a NaN propagated it; a saccade whose onset or offset search found no local minimum got a boundary fabricated at the trial's edge | the search starts from the highest value the data supports; blink labels are kept; the window is rounded up to an odd length; PSO windows ignore NaN samples; such a saccade is skipped |
| `NHDetector`: low sampling rates | `RuntimeError` at 125.0 Hz and below (at the defaults); between 125.1 and 166.6 Hz no edge samples were dropped from the noise estimate, so saccade flanks inflated it and saccades could be missed | `UnsupportedSamplingRateError` (a `ValueError`, not a `RuntimeError`) at 125.0 Hz and below; at least one edge sample is always dropped, so 125.1 Hz and above are reliable |
| `REMoDNaVDetector` (D-5, D-24) | saccade and PSO spans overwrote blink labels; label spans included their end sample, so consecutive events overlapped by one | blink labels are kept; spans exclude their end sample, like `NHDetector`'s |
| `IDTDetector`: blinks (D-30) | the window loop relabeled every blink sample it reached as fixation or saccade, so I-DT output a blink only where the D-10 off-by-one left a trial's last samples unlabeled (1 event on the article's image recordings), although Table 1 of the article marks it as detecting them | blink samples keep their blink label, like every other detector; `IDVTDetector`'s labels are unchanged |

Closes the 0.2.0 known issue "Angular velocity is computed with the wrong transform". It also makes the default
`max_velocity` outlier threshold added in 0.2.0 reachable, since velocities no longer saturate at 180 deg/s.

### Added

- `peyes.UnsupportedSamplingRateError` and `peyes.TrialEdgeNaNError`, both `ValueError` subclasses. The first is
  raised by `detect()` when a detector's durations give an unusable sample count at the data's sampling rate
  (`NHDetector` and `REMoDNaVDetector`); the second names the trial-edge NaN crash of [#35].
- `REMoDNaVDetector` runs at sampling rates it used to reject. `remodnav` raised whenever its Savitzky-Golay window,
  `int(0.019 * sr)` samples, was even, which is about half of all rates (250 Hz among them). The length handed to it
  is now chosen so that the window is the next odd count, with identical labels wherever `remodnav` already ran. It
  refuses rates below 100 Hz (`UnsupportedSamplingRateError`: a duration would be 0 samples) and warns above about
  667 Hz (`RuntimeWarning`, silenced by `show_warnings=False`), where `remodnav`'s own filter reports spurious smooth
  pursuit.
- A nightly and a manual (`workflow_dispatch`) trigger for the CI workflow, and a report-only coverage summary and
  XML artifact in both test cells (no threshold; it cannot fail the build). `coverage` joins the `dev` extra.
- 135 new tests (212 to 347), covering the previously untested public API (metric and dataset wrappers, `parse_data`
  and `match_multiple`, figure smoke tests, `calculate_accelerations`) and every change above.

### Fixed

- The sampling rate is now estimated robustly (C-28): 1000 over the mean of the non-negative inter-sample intervals below 3 times
  the 75th percentile of the positive ones, rounded to 0.1 Hz. The previous plain mean was thrown off by recording
  gaps (one 2 s gap in a 60 s recording at 500 Hz read 483.9 Hz), while a median-based estimate would misread coarse
  timestamps (300 Hz with 1 ms timestamps: 333.3 Hz). The new estimate is right in both cases and equals the plain
  mean on every 1 ms-quantized integer rate from 30 to 3000 Hz. **It returns the same value on every one of the article's 133 recordings** (Lund2013:
  499.9 Hz on 32 of the 39 image and video recordings, 500.0 on the 24 moving-dot ones, 200.0 on the other 7; HFC: 300.0), so no label
  of the article's pipeline changes. Only gaps of 3 or more typical intervals are left out: single dropped samples, zero
  intervals and duplicated rows still count as rows (a recording with every row twice reads at its rows per second).
  NaN or infinite
  timestamps now raise `ValueError` (it was `RuntimeError`), and timestamps that never increase raise `RuntimeError`
  (decreasing ones used to return a negative rate).
- `peak_velocity`, `median_velocity`, `min_velocity` and `peak_acceleration` return NaN quietly for an event with no
  finite sample (e.g. a single-sample event), instead of emitting numpy's "All-NaN slice" `RuntimeWarning` per event.
  The value is unchanged.
- `NHDetector` and `REMoDNaVDetector` crash on blink-adjacent NaN samples near a trial's start or end under recent
  scipy versions ([#35]): `savgol_filter` cannot fit its edge window around a NaN (scipy 1.11 returned NaN silently,
  so the CI floor pin never crashed). The crash is now a `TrialEdgeNaNError` that names the cause and the fix (trim the
  trial so no missing sample lies in its first or last filter window), raised only when it really is that scipy error
  and a NaN lies in that window; every other `ValueError` propagates unchanged. REMoDNaV's check also counts the NaN
  gaps `remodnav` widens before filtering.
- `IDTDetector` (and `IDVTDetector`, which builds on it) now labels every sample in a trial, including the last few
  that a windowing off-by-one previously left unlabeled (D-10). On its own this has no meaningful effect: it changes
  250 I-DT and 127 I-DVT samples on Lund2013, and no comparison against either human rater changes significantly
  (Wilcoxon p >= 0.28).

### Effect on the published results

Re-running the article's analysis end to end on the real Lund2013 and HFC image data with all of the above (the
audit in `analysis/_phase_e/article_reproduction/`, which holds both the article's code and v1.0 side by side):

- **No conclusion changes.** None of the 54 omnibus tests (34 Lund2013, 20 HFC) changes significance (all 54 stay
  significant, largest p 1.7e-05), effect-size band (53 large, 1 medium, before and after) or direction. The
  top-ranked detector changes in 9 of 36 Friedman tests (2 Lund2013: REMoDNaV to Engbert in the saccade-onset d' of
  Fig. 5; 7 HFC: Engbert to NH), and in none of them is the difference between the old and the new leader
  significant in a post-hoc test (smallest p 0.98).
- Table 3: three velocity-coverage cells move: fixation peak velocity 71.66% to 68.15%, saccade peak velocity
  99.57% to 98.82%, saccade minimum velocity 23.36% to 25.51%. Two sentences of the Methods text next to it need new
  numbers: "most (over 75%) saccades have a minimum velocity below 45 deg/s" becomes 74.5%, and "28% of fixations
  exceed 45 deg/s" becomes 31.9%.
- Table 4 (Lund2013) and Table 28 (HFC), hit rates in percentage points: NH moves by -8.0 to -5.7 on Lund2013 and by
  +2.4 to +3.6 on HFC; I-VT by +0.5 to +1.0 and -5.6 to -5.3; I-DT (D-10 and D-30) by -0.2 to +0.7 and +2.2 to +3.6;
  Engbert by -0.2 to +0.8 and -2.4 to -1.9; I-VVT by -0.2 to +0.4 and -1.7 to -1.2. I-DVT and REMoDNaV do not move. The
  largest timing change is 0.86 samples (RTO: NH on Lund2013, Engbert 0.80 on HFC).
- Fig. 1 (event counts after outlier removal): NH detects 7.8% fewer fixations and 2.5% fewer saccades, I-DT 5.2% fewer
  fixations and 2.0% more saccades, Engbert 0.7% fewer fixations and 4.2% fewer saccades, I-VVT 2.5% more saccades, I-VT 1.6% more saccades (0.4% more fixations); NH's
  median saccade amplitude rises from 4.98 to 5.93 deg. I-DVT and REMoDNaV keep identical counts.
- D-30 in the I-DT items: Table 1's blink mark is now backed (I-DT reports 29 blink events on the 20 image
  recordings, 1 before), and I-DT's mean agreement with the first annotator in Fig. 2 rises (Cohen's kappa 0.23 to
  0.27, MCC 0.33 to 0.37, 1 - NLD 0.79 to 0.81). I-DVT's smooth-pursuit event count in Table 1 drops from 29 to 24
  (D-11).
- Unchanged: Table 2 (the raw annotation statistics) and the HFC annotation statistics.
- Separately from this release, a few printed values of the article come from other states of the authors' own
  notebooks or are typos: Fig. 6 and Table 4 mix runs that differ in the sampling-rate estimate and in REMoDNaV's
  minimum saccade duration, and the "All / MN" events count of Table 2 is the total over both annotators
  (docs/CODE_REVIEW.md A-18 to A-20).

### Known issues

- **Trial-edge NaN ([#35]).** Under recent scipy versions `NHDetector` and `REMoDNaVDetector` still cannot process a
  trial with a missing sample in its first or last filter window; they now raise a `TrialEdgeNaNError` instead of
  scipy's bare `ValueError`. On the article data and scipy 1.18 this affects 5 Lund2013 and 26 HFC trials for NH
  (more once an iterative pipeline NaNs out an edge saccade). Deferred rather than patched, since a real fix would
  change computed values around every blink in every trial, not just the ones that currently crash.
  A related, older (closed) upstream report is
  [psychoinformatics-de/remodnav#13](https://github.com/psychoinformatics-de/remodnav/issues/13).
- **`REMoDNaVDetector` above about 667 Hz** reports spurious smooth pursuit, because `remodnav`'s ill-conditioned
  low-pass filter misreads coordinates far from zero (a constant at 500 px comes back 260 px off at 1000 Hz). The
  detector warns; the cause is upstream and not fixable here without changing values.
- **`REMoDNaVDetector` with `pad_blinks_ms=0`** (the article's setting): `remodnav` then dilates the NaN mask until it
  stops changing, so its median-velocity first pass never fires in a trial that contains a NaN. Unchanged from
  earlier releases.
- **`REMoDNaVDetector` and dependency versions:** its labels differ between the floor-pinned and the latest dependency sets (scipy 1.11/numpy 1.26 vs scipy 1.18/numpy 2.5) on a few Lund2013
  trials (30 of 3,900 runs in the investigation); the regression harness does not catch this.
- **`NHDetector`:** a saccade skipped for lacking a local minimum (D-8) leaves its above-threshold samples labeled
  fixation, and the PSO-end search never tests its first index, so a PSO ends where its search starts (its last above-threshold
  sample, or for a high PSO the later saccade offset). Both are kept as they were, because a real fix changes labels.
- **The sampling-rate estimate** counts rows: dropped samples lower it (1% of rows dropped at 500 Hz reads 495.0 Hz) and
  duplicated rows raise it, because from the timestamps alone they cannot be told from coarse timestamps.

## [0.2.2] - 2026-09-10

Closes out the code-review findings that were deferred as article-facing (D-12, D-13, D-17, D-18, D-27, M-14, P-3,
V-4, V-5, A-4, A-6, A-9, T-2), plus a new one (C-27), each checked before being fixed (randomized regressions or
real data for the value-relevant ones; V-4/V-5 could not be checked against the article's own call site) rather than
left deferred indefinitely. Two value-affecting changes also ship here: `sample_metrics.d_prime`/`criterion` with `pos_labels=None` now raises `ValueError`
(it returned NaN; M-7), and with several positive labels a true positive is any positive label rather than the exact
same label, so values change (M-6). Publication results
([Nir & Deouell, 2026](https://doi.org/10.3758/s13428-026-02983-5)) are unchanged from v0.1.0: a real-data spot
check (I-VT and Engbert on 5 Lund2013 trials with both matching schemes, and the full HFC parse) is bit-for-bit
identical, by the same method as for 0.2.0.

### Fixed
- `events_to_labels` gained `t_start`/`t_end` parameters to anchor reconstructed labels to a recording's true
  start/end time (previously no way to detect a leading/trailing gap before/after the first/last event).
- Detector defaults (`IDTDetector`/`NHDetector`/`REMoDNaVDetector`) now respond to `set_event_configurations`
  when constructed with default arguments - previously frozen at class-definition time.
- `IDVTDetector`'s `__init__` no longer depends on a fragile MRO chain.
- Scarfplot colors are now correct regardless of which labels are present in a given row.
- The internal event-feature getter (`event_metrics._get_features.get_features`) now supports all 23 event-summary
  features (was 6).
- `gaze_heatmap`'s `scale` keyword now has an effect (V-13; it had none before), and the unused
  `_utils.event_utils.microsaccade_ratio` was removed (C-24).
- Stimulus-type constants are now a real `enum.StrEnum` instead of bare strings.
- Several lower-severity fixes: Engbert's negative-variance edge case, annotator plot colors decoupled from
  detector-list length, more robust matching-scheme parsing in `analysis/`.

### Changed
- Internal detection-pipeline label arrays use a real integer dtype instead of `object` (no behavior change).
- Engbert's axial-velocity computation is vectorized (no behavior change).
- `UnparsedEventLabelType`/`UnparsedEventLabelSequenceType` are now public (`peyes.UnparsedEventLabelType`).

### Added
- Direct unit tests for `EventMatcher` (previously reached only through `match()`) and `DatasetLoader` (previously
  untested), and real `detect()` coverage for all seven detectors.

## [0.2.1] - 2026-09-02

Declares and validates Python 3.14 support alongside the existing 3.12 floor. No breaking changes, no
dependency floor changes, and no functional code changes at all relative to 0.2.0 - confirmed by diff: only
the version string (`peyes/__init__.py`, `pyproject.toml`), `tests/`, CI configuration, and documentation changed. Publication
results ([Nir & Deouell, 2026](https://doi.org/10.3758/s13428-026-02983-5)) are therefore still unchanged from
v0.1.0, exactly as in 0.2.0 (a real-data spot check found v0.1.0's values bit-for-bit - see that entry below). A dedicated regression harness (see Added below) additionally confirmed the floor-pinned and
latest dependency versions produce the same detection/matching/metrics output on a 3-trial real Lund2013 slice (labels
exact, floats to 1e-9); it does not cover every trial (see [#35]). Safe upgrade from
either 0.1.0 or 0.2.0 - no new caveats beyond what's already documented for 0.2.0 below.

### Added
- `tests/regression_tests/`: runs the real detect/match/metrics pipeline (IVT, IDT, IDVT, Engbert, NH,
  REMoDNaV) on a small, real, checked-in Lund2013 slice and compares against a golden reference generated
  under floor-pinned dependencies - guards against a future dependency bump silently changing results.
- CI now tests Python 3.14 (latest dependencies) alongside Python 3.12 (floor-pinned dependencies).

### Changed
- `README.md` now states tested support for both Python 3.12 and 3.14.

## [0.2.0] - 2026-09-02

A correctness release. Fixes dozens of findings from a full review of the package plus several follow-up
passes, some of which change values that previous versions returned. **Read the breaking changes before
upgrading**: some of them alter results silently rather than raising. Publication results
([Nir & Deouell, 2026](https://doi.org/10.3758/s13428-026-02983-5)) are unchanged from v0.1.0: a diff audit plus
a real-data spot check (I-VT and Engbert on 5 Lund2013 trials, and the full HFC parse) came out bit-for-bit identical
(docs/CODE_REVIEW.md §13).

### Breaking changes

| What changed | Before | After |
|---|---|---|
| `match(..., match_by="offset difference")` | fell through to generic matching and returned one-to-many `list` values | returns one-to-one `Event` values, like every other alias |
| `match(...)` with `"onset"`, `"offset"`, `"l2"`, `"window"` and no explicit tolerance | tolerances defaulted to `0`, requiring exact onset/offset equality, so almost nothing matched | tolerances default to unbounded, matching `EventMatcher.generic_matching` |
| `create_boolean_channel(..., "offset", events)` | offsets marked one sample early; disagreed with the labels-based path | offsets land on the event's last sample; both paths now agree |
| `create_boolean_channel` from events / `events_to_labels` length | one sample short of the input (`create_boolean_channel` only when `min_num_samples` was passed: its default raised, see Fixed) | matches the input; the labels → events → labels round trip is lossless |
| `events_to_labels` | each event lost its final sample | every sample of every event is labeled |
| `summarize_events(...)` | 19 columns | 23 columns (adds `start_x`, `start_y`, `end_x`, `end_y`) |
| `summarize_events([])` | `(0, 0)` frame with no columns | `(0, 23)` frame carrying the full schema |
| `event_metrics.features_by_labels([])` | no feature columns, no `count` | full schema with zero counts |
| `saccade_rate`, `blink_rate` (via `event_rate`), `microsaccade_rate` | divided by the last event's absolute end time | divided by the span of the events (first onset to last offset), so the rate no longer depends on where the clock starts |
| `sample_metrics.transition_matrix`, `event_metrics.transition_matrix` | only the labels present in the sequence | always the full `EventLabelEnum`, so matrices are comparable across sequences |
| `create_detector(...)` with an unrecognised keyword | silently ignored, default used | raises `TypeError` naming the supported keywords |
| `match_metrics.match_ratio` with one-to-many matches | `AttributeError` | `TypeError` explaining which matching schemes are appropriate |
| `match_metrics.*` with `positive_label=None` | `TypeError` from iterating `None` | `ValueError` stating the argument is required |
| Invalid arguments to `Event(...)`, `set_viewer_distance`, `set_screen_monitor`, `calculate_velocities`, `sample_metrics.calculate` | `AssertionError`; under `python -O` the check was skipped (silently accepted, or a later unrelated error) | `ValueError`, including under `-O` |
| `events_to_labels([])` | `ValueError` from `min()` on an empty generator | `ValueError` naming the problem |
| `sample_metrics.calculate`, `match_metrics.features` and the internal event-feature getter (`event_metrics._get_features.get_features`) | returned a bare value when one metric/feature was requested, a dict when several were | always return a `Dict[str, ...]`, even for one requested metric/feature |

`match_metrics` true-positive counts now require **both** the ground-truth event and its matched prediction to
carry a positive label. This only changes results when cross-matching is enabled (`allow_xmatch=True`); with
the default `False`, matched predictions already share their ground-truth label and the counts are identical.

The single-metric/feature convenience functions (`sample_metrics.accuracy`, `event_metrics.durations`,
`match_metrics.onset_difference`, and their siblings) are unaffected by the `calculate`/`get_features` change
and still return a bare `float`/`np.ndarray` as before - only the lower-level entry points changed.

### Added

- `start_x` / `start_y` / `end_x` / `end_y` in `summary()` and `summarize_events()`, so a saccade's endpoints
  are recoverable - previously only the mean position (`center_pixel`) was reported ([#24]).
- `BaseEvent.summary_columns()`, the summary schema as a single source of truth.
- `peyes.__version__`.
- Optional dependency extras: `analysis` (for the scripts under `analysis/`) and `dev`.
- Ruff configuration and a GitHub Actions workflow running lint plus the test suite.
- `BaseEvent.get_outlier_reasons()` now also checks peak velocity and peak acceleration against configurable
  per-label thresholds (`set_event_configurations(..., min_velocity=, max_velocity=, min_acceleration=,
  max_acceleration=)`), in addition to the existing duration and screen-bounds checks. Defaults: saccade
  `max_velocity=1000` deg/s, fixation `max_acceleration=50000` deg/s^2 (both literature-sourced; see
  `_DataModels/config.py` for the alternative thresholds considered and their references). A threshold that's
  `None`/`NaN` disables that specific check. Closes [#26]. Note: given the "angular velocity is computed with
  the wrong transform" known issue below, these particular default values aren't reachable in practice yet -
  the mechanism itself is correct and works with any threshold actually within the current 0-180 deg range.
  (Corrected in 1.0.0: the transform is fixed there, so these defaults are reachable from 1.0.0 on.)

### Fixed

**Visualization**

- `visualization.create_video` passed its arguments to `create_frames` positionally and misaligned three of
  them; the function could not run on any input.
- `create_frames` raised `ValueError` on any NaN sample - i.e. on any recording with blinks or tracker loss.
- Gaze markers rendered with red and blue exchanged (RGB colours drawn into a BGR frame).
- `create_image` dereferenced the background image before the `None` check, so every call without a
  background image raised `AttributeError` - the documented default for `gaze_heatmap`, `gaze_trajectory`
  and `create_frames`.
- `feature_comparison` raised when given more than six event sequences, and silently used event-label colours
  below that.
- `gaze_heatmap` raised on off-screen gaze, and silently wrapped negative coordinates to the opposite edge.
- `event_summary(show_outliers=True)` raised `KeyError` on any trial with no outliers.
- `_write_video` raised when given a bare filename with no directory component.

**Detection and matching**

- `channel_metrics.onset_detection_metrics` / `offset_detection_metrics` raised `TypeError` for the
  documented scalar `threshold`.
- `create_boolean_channel(..., min_num_samples=None)` - the documented default - raised `TypeError`.
- `create_boolean_channel([], ..., min_num_samples=k)` raised `AxisError` for any integer `k`; it now returns `k`
  samples. `min_num_samples` is documented as a floor on the output length (which is how it already behaved).
- `REMoDNaVDetector` validated none of its parameters; a non-positive threshold now raises.
- `IDVTDetector` bypassed the saccade-velocity-threshold validation its parent performs.
- Blink padding was asymmetric, adding one fewer sample after each blink than before it.
- The `remodnav` logger level was raised process-wide and never restored.

**Metrics and data model**

- `_dprime_rates` normalised the correction name and then compared the raw string, so `"log linear"` and
  `"Log-Linear"` raised `ValueError` while `"loglinear"` worked.
- `top_pixel` / `bottom_pixel` / `left_pixel` / `right_pixel` returned `(nan, nan)` if any sample was NaN.
- `get_chunk_indices`, `merge_chunks` and `reset_short_chunks` silently returned wrong results (`merge_chunks` on `(1, n)` raised `IndexError`) for the
  `(1, n)` and `(n, 1)` shapes that `is_one_dimensional` accepts.
- `set_viewer_distance` and `set_screen_monitor` were silent no-ops for events built with default
  `viewer_distance` / `pixel_size`, because those defaults were bound at import time.
- `summarize_events([])` returned a column-less frame ([#25]).

**Packaging**

- `authors` carried a `website` key, which PEP 621 does not permit.
- No `requires-python`, so pip would install on 3.8 and fail at import.
- Dependency pins were near-meaningless (`numpy~=1.2` admits numpy 1.2 while excluding numpy 2.x).
- `scikit_posthocs` was a runtime dependency but is only used by `analysis/`.
- `kaleido==0.1.0post1` had no Linux wheel, so `pip install -e .` failed outright on Linux (including CI).
  Bumped to `kaleido>=1.0,<2` (requires `plotly>=6.1.1`, also bumped); callers of `write_image()`/`save_figure`
  should call `kaleido.get_chrome_sync()` once per environment first, since kaleido otherwise drives whatever
  Chrome/Chromium is already installed, which isn't always compatible - see `save_figure()`'s docstring ([#15]).
- `opencv-python~=4.1` excluded the current 5.x series; it is now `>=4.9,<6`.

### Documentation

- `BaseEvent.duration` now states the sample-count convention: duration is `end_time - start_time`, so an
  n-sample event spans `(n - 1) * dt` and a single-sample event has duration 0.
- `summary()` notes that `is_outlier` and `outlier_reasons` are derived at call time from mutable global
  configuration, so the same event can summarise differently after `set_event_configurations` ([#27]).

### Known issues

This release does **not** fix everything found in the review. The most important outstanding item:

- **Angular velocity is computed with the wrong transform.** `velocities(unit='deg')` converts a px/s rate
  through a transform meant for a spatial extent, so `peak_velocity`, `median_velocity` and `min_velocity`
  saturate at 180 deg/s and are compressed well below that - a true 500 deg/s saccade reports about
  156 deg/s (figure corrected in 1.0.0: about 154 deg/s at any viewing geometry). **Velocity features from this release
  are not trustworthy in absolute terms.** Fixed in 1.0.0.
- `NHDetector` raises at sampling rates of roughly 120 Hz and below, and produces an all-fixation result with
  no warning in a band around 150-166 Hz. (Corrected in 1.0.0: at the default settings it raises at exactly
  125.0 Hz and below. The all-fixation band was already fixed before 0.2.0 shipped, by D-1 in `8111547`, which is
  in 0.2.0; what 0.2.0 and later still did between 125.1 and 166.6 Hz was run with an inflated noise estimate that
  could miss saccades, which 1.0.0 fixes.)
- `is_outlier` still doesn't check dispersion (velocity and acceleration were added - see Added, [#26]).

## [0.1.0] - 2026

Initial release, as used for [Nir & Deouell (2026)](https://doi.org/10.3758/s13428-026-02983-5).

[#15]: https://github.com/huji-hcnl/pEYES/issues/15
[#24]: https://github.com/huji-hcnl/pEYES/issues/24
[#25]: https://github.com/huji-hcnl/pEYES/issues/25
[#26]: https://github.com/huji-hcnl/pEYES/issues/26
[#27]: https://github.com/huji-hcnl/pEYES/issues/27
[#35]: https://github.com/huji-hcnl/pEYES/issues/35
