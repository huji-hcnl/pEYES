# Changelog

All notable changes to pEYES are documented here. This project uses [semantic versioning](https://semver.org);
while the major version is `0`, breaking changes bump the **minor** version.

## [1.0.0] - not yet released

This release applies the article-facing fixes deferred from `0.2.x` because correcting them alters values reported in
[Nir & Deouell (2026)](https://doi.org/10.3758/s13428-026-02983-5), together with pre-release detection, matching,
metric, visualization, and packaging fixes. **It is the first release whose outputs deliberately depart from the
published article**, while leaving every omnibus significance verdict and headline conclusion intact: the top-ranked
detector shifts in 11 of 36 Friedman tests (including `NHDetector` ahead of Engbert's detector in 10 of 14 on HFC),
never significantly in any seven-detector Nemenyi post-hoc test (see "Effect on the published results"). To reproduce
the article's committed notebook pipeline, use `0.1.0` or any `0.2.x` release rather than `1.0.0` (a few printed values
in the paper differ for separate reasons noted below). Because many fixes alter outputs silently rather than raising,
review the breaking changes before upgrading.

### Breaking changes

| What changed | Before | After |
|---|---|---|
| `velocities(unit="deg"/"rad")` and `accelerations(unit="deg"/"rad")` on any event, plus derived features (`peak_velocity`, `median_velocity`, `min_velocity`, `peak_acceleration`, `summary()`, `event_summary`, `main_sequence`) | `px/s` rates passed through a spatial-extent transform that saturates at 180 deg/s (a true 500 deg/s saccade read ~154 deg/s) | `px/s` rates scale by the linear per-pixel angle, giving true angular velocities and accelerations |
| `IVTDetector`, `IVVTDetector`, `IDVTDetector`: saccade and smooth-pursuit velocity thresholds | converted from deg/s to px/s with the same saturating transform, inflating the default 45 deg/s saccade threshold by 5.5% at Lund2013 geometry (1.8% at 26 deg/s) | converted with the linear per-pixel constant, matching `NHDetector` |
| `IDVTDetector`: smooth pursuit | "neither fixation nor saccade", which also captured NaN-velocity samples (first sample of a trial or blink-adjacent samples) | outside an I-DT fixation and at or below the saccade velocity threshold, with a finite velocity |
| `EngbertDetector`: axial velocity and `deriv_window_size` | summed three samples per side and divided by 5, and accepted even window sizes | uses the Engbert & Kliegl (2003) estimator (`(x[n+2] + x[n+1] - x[n-1] - x[n-2]) / (6 dt)` at default window 5); non-`int` (including floats such as `5.0`), even, or `< 3` `deriv_window_size` raises `ValueError` in `__init__` |
| `NHDetector`: thresholds, filter window, and trial-edge saccades | peak-threshold search always started at 300 deg/s; saccade/PSO spans overwrote blinks; even Savitzky-Golay windows were used unchanged; PSO windows propagated `NaN`; saccades reaching a trial edge without a local minimum got an unverified boundary or dropped the final sample | search starts at the highest velocity supported by the data; blink labels are preserved; even filter windows round up to odd; PSO windows ignore `NaN`; saccades whose onset/offset search hits the trial start or end extend to that boundary (sample `0` or `len - 1`) |
| `NHDetector`: PSO spans, `min_fixation_duration`, blink boundaries, and missing velocities | PSO search started at `sac_offset_idx + 1` (leaving a 1-sample `UNDEFINED` gap before 69% of PSOs), PSO-end local-minimum search never ran, and trial-end PSOs dropped their final sample; `min_fixation_duration` was ignored during fixation labeling; searches crossed blinks; uncomputable-velocity samples were labeled `FIXATION` | PSOs start at `sac_offset_idx` (end-exclusive `[start_idx, end_idx)`, matching all span detectors) and end at the first local minimum below the offset threshold after the last above-threshold sample (or include that sample at trial end); fixations shorter than `min_fixation_duration` stay `UNDEFINED`; blinks bound searches and PSO windows; uncomputable-velocity samples stay `UNDEFINED` unless spanned by a saccade or PSO |
| `NHDetector`: low sampling rates | `RuntimeError` at `<= 125.0 Hz` (at defaults); at `125.1` to `166.6 Hz` zero edge samples were dropped from noise estimation, inflating thresholds | raises `UnsupportedSamplingRateError` (`ValueError` subclass) at `<= 125.0 Hz`; always drops at least one edge sample above `125.0 Hz` |
| `REMoDNaVDetector`: blinks and span endpoints | saccade and PSO spans overwrote blink labels; inclusive end indices caused consecutive events to overlap by 1 sample | blink labels are preserved; spans are end-exclusive like `NHDetector` |
| `IDTDetector` & `IDVTDetector`: blinks, finite windows, and consecutive-window coalescence | window loop overwrote blink samples, evaluated `< window_size` trailing or `NaN`-diluted windows (0 dispersion on 1 valid sample), and coalesced consecutive fixation windows directly across intervening saccades (`67%` of Lund2013 fixations exceeded `2.7` deg) | blink samples retain `BLINK`; a window holds `window_size` valid samples and crosses non-blink `NaN` samples, while a blink ends it like a data edge, so every I-DT fixation spans at least `window_size` valid samples; consecutive fixation windows are not merged across transitions when their combined dispersion reaches `dispersion_threshold` |
| `BaseDetector.detect()`: chunk post-processing and finite `missing_value` masks | ran `merge_chunks(..., <= min_event_samples)` before `reset_short_chunks` (merging `UNDEFINED` runs and 2-sample gaps at `min_event_samples=2`), and left `< min_event_samples` runs of finite `missing_value` (e.g., `(0, 0)`) unmasked in `x, y` | masks all raw `missing_value` samples to `NaN` before detection, resets chunks `< min_event_samples` to `UNDEFINED` first, and then merges same-label chunks separated by `< min_event_samples` (skipping `UNDEFINED`) |
| `EventMatcher` (`iou`, `max_overlap`, `first_overlap`, `last_overlap`, `generic_matching`) and `peyes.match()` | default `min_iou=0` and `min_overlap=0` used `>= 0`, matching completely disjoint (`0.0`-overlap) events; unknown `match_by` names or unknown keyword arguments were silently accepted | default `0` overlap/IoU thresholds require strictly positive overlap (`> 0`); unknown `match_by` values or unconsumed keyword arguments raise `ValueError` |
| `match_metrics.onset_difference`, `offset_difference`, `duration_difference`, `amplitude_difference`, and `azimuth_difference` | computed `gt - pred` (opposite sign to `alignment_metrics`) | compute `pred - gt` (positive = prediction later, longer, or larger), matching `alignment_metrics` across the package |
| `match_metrics` and `alignment_metrics`: `f1`, `pair_boolean_arrays`, `azimuth_difference`, and `d_prime` | `f1` returned `NaN` when `TP == 0` with `P + PP > 0`; `pair_boolean_arrays` broke equidistant ties in opposite temporal directions; `azimuth_difference` did not wrap across `+-180` deg; `_dprime_rates` returned finite `d'` when `FP > N` | `f1` returns `0.0` when `TP == 0` and `P + PP > 0` (matching `sample_metrics.f1_score`); `pair_boolean_arrays` breaks equidistant ties the same way in both directions (toward the later `arr2` index); `azimuth_difference` wraps into `(-180, 180]` deg; `_dprime_rates` validates `correction` upfront and returns `(NaN, NaN)` when `FP > N` |
| Input validation | these invalid inputs were accepted silently, or failed with an unrelated error: `IVVTDetector` with `smooth_pursuit_velocity_threshold >= saccade_velocity_threshold`; `IDTDetector` and `IDVTDetector` with a non-positive or non-finite `window_duration`, or a non-finite `dispersion_threshold`; `NHDetector` (`min_saccade_duration`, `min_fixation_duration`, `max_pso_duration`) and `REMoDNaVDetector` (its five duration parameters) with a negative or `NaN` duration; `parse_data` with a `status` column holding values other than `0`/`1`, or `NaN` (`KeyError`/`TypeError`); `BaseEvent` built with an empty `t`; `BaseEvent` with an infinite `viewer_distance` or `pixel_size`; `set_viewer_distance` and `set_screen_monitor` with infinite or `NaN` values; `set_event_configurations` with infinite or `NaN` durations, `min_duration > max_duration`, `min_velocity > max_velocity`, or `min_acceleration > max_acceleration` | each raises `ValueError` at construction or call time |

Closes the `0.2.0` known issue on angular velocity saturation and makes the default `max_velocity` / `max_acceleration`
outlier bounds added in `0.2.0` reachable.

### Added

- `LICENSE` (MIT, for `peyes/`, `tests/`, and `docs/`), `analysis/LICENSE` (CC BY 4.0, for the article's scripts and
  notebooks), and PEP 639 `license = "MIT"` + `license-files = ["LICENSE"]` metadata in `pyproject.toml`.
- PyPI classifiers in `pyproject.toml`: development status (production/stable), intended audience (science/research),
  topic (scientific/engineering), OS independence, and Python `3.12`, `3.13`, and `3.14`.
- `peyes.UnsupportedSamplingRateError` and `peyes.TrialEdgeNaNError` (both `ValueError` subclasses): raised by
  `detect()` when configured durations yield an unusable sample count at the recording's sampling rate (`NHDetector`,
  `REMoDNaVDetector`, and `IDTDetector`/`IDVTDetector` when `window_duration < 2` samples or `window_size > len(t)`,
  fixing a plain `ValueError` that printed samples as `"ms"`), and on the trial-edge `NaN` Savitzky-Golay failure
  ([#35]).
- Expanded `REMoDNaVDetector` sampling-rate support: adjusts the filter duration passed to `remodnav` when
  `int(0.019 * sr)` would be even (previously rejected ~half of all sampling rates, including 250 Hz) while preserving
  identical labels wherever `remodnav` already ran; raises `UnsupportedSamplingRateError` below 100 Hz; and emits a
  `RuntimeWarning` (silenced by `show_warnings=False`) above ~667 Hz (see "Known issues").
- `REMoDNaVDetector` emits a `RuntimeWarning` (silenced by `show_warnings=False`) when `pad_blinks_ms` converts to 0
  samples (`int(pad_blinks_ms / 1000 * sr) == 0`, including `pad_blinks_ms=0`) on a trial containing `NaN` samples,
  suggesting a `pad_blinks_ms` above `1000 / sr` ms (labels unchanged; see "Known issues").
- `create_boolean_channel` gained optional `t_start` and `t_end` parameters (sharing one sample-grid helper with
  `events_to_labels`), and `peyes.visualize.make_empty_figure` and `peyes.datasets.load_dataset` are now exported on
  their public subpackages.
- Expanded `.github/workflows/ci.yml`: added nightly and manual (`workflow_dispatch`) triggers, `permissions:
  contents: read`, `"docs/User Guide"` lint checks, a Windows (`windows-latest`, Python `3.12`) test cell, `pip check`
  on floor-pinned and latest dependencies, report-only coverage summaries, and a `package` job running `python -m build`,
  `twine check --strict`, pure-MIT `sdist` verification, and the `396` unit tests against the built wheel.
- 192 new tests (212 to 404: `396` in `tests/unit_tests/` plus `8` in `tests/regression_tests/`), and replaced the
  checked-in Lund2013 regression slice with a 100% synthetic 3-trial dependency-drift fixture (`synthetic_slice.pkl`)
  covering all 7 detectors, event kinematics, matched features, and all 7 event-level SDT metrics.

### Fixed

- Robust sampling-rate estimation: `1000` divided by the mean of non-negative inter-sample intervals below `3x` the 75th
  percentile of positive intervals, rounded to `0.1 Hz`. Ignores recording gaps (`>= 3` typical intervals) without
  misreading 1 ms-quantized timestamps (e.g., 300 Hz), and **returns the exact same rate as before on all 133 article
  recordings** (Lund2013: `499.9 Hz` on 32 image/video trials, `500.0 Hz` on 24 moving-dot trials, `200.0 Hz` on 7
  trials; HFC: `300.0 Hz` on all 70). `NaN`/infinite timestamps now raise `ValueError` (was `RuntimeError`), and
  non-increasing timestamps raise `RuntimeError` (decreasing timestamps previously returned a negative rate).
- `alignment_metrics` on `Event` sequences now anchors `gt` and `pred` boolean channels to a shared `(t_start, t_end)`
  timeline origin instead of independent earliest-event origins, and `events_to_labels` / `create_boolean_channel` use
  `np.round` consistently when allocating sample counts (eliminating a 1-sample `ceil` phantom tail at rates such as
  `300 Hz`).
- `gaze_heatmap` and `gaze_trajectory` now convert OpenCV BGRA background images to RGBA before passing them to
  `plotly.graph_objects.Image` (red and blue channels were previously swapped); `feature_comparison(..., colors=...)`
  honors sequence-name color keys and violin `line_width`; `make_empty_figure` uses `math.ceil` for grid rows;
  `scarfplot` preserves unscaled colorbar tick positions, string labels, and `scarf_height > 1`; and `create_video`
  streams frames lazily, checks `writer.isOpened()`, and releases the writer in `try / finally`.
- Global configuration setters (`set_event_configurations`, `set_viewer_distance`, `set_screen_monitor`) now validate
  finite positive values and `min <= max` atomically, propagate live event colors to `visualize`, and serve as defaults
  when `viewer_distance` / `pixel_size` are omitted in `detect()` and `create_events()`.
- `parse_data` now accepts integer/float `0`/`1` `status` columns and propagates pre-existing single-axis `NaN`s when
  `missing_data_value` is finite; `create_events` handles empty inputs; `calculate_accelerations` returns length-1
  `[NaN]` on 1-sample inputs; and `BaseEvent` canonicalizes `-0.0` and `NaN` in `__eq__` / `__hash__`, defines
  zero-duration overlap at identical timestamps, and silences all-`NaN` dispersion warnings on blinks.
- `peyes.match()` and `peyes.match_multiple()` parse each `ignore_events` entry as a label, so string labels (e.g.,
  `{"blink"}`) now exclude those events instead of being silently ignored, and unknown label names raise `KeyError`.
- `sample_metrics.calculate` accepts documented `"d'"`, `transition_matrix(..., normalize_rows=True)` yields `NaN` on
  absent-label rows, and `event_metrics` returns `dtype=object` arrays for `"outlier_reasons"`.
- `GazeComDatasetLoader.load_zipfile` uses `os.path` on extracted local filesystem paths, and `BaseDatasetLoader`
  returns a defensive copy of `_ARTICLES`.
- `NHDetector` metadata keys `saccade_peak_velocity_threshold_px` and `saccade_onset_velocity_threshold_px` now convert
  deg/s thresholds with the linear per-pixel constant instead of the spatial-extent transform (120 deg/s previously
  reported 6136 px/s instead of 3710 at Lund2013 geometry, and 200 deg/s a negative value; labels unchanged).
- `peak_velocity`, `median_velocity`, `min_velocity`, and `peak_acceleration` return `NaN` without emitting NumPy's
  `"All-NaN slice"` `RuntimeWarning` on events with no finite velocity/acceleration sample (e.g., single-sample events).
- `NHDetector` and `REMoDNaVDetector` wrap recent SciPy's Savitzky-Golay edge-`NaN` `ValueError` ([#35]) as
  `TrialEdgeNaNError` naming the cause and workaround (trim missing samples from the first/last filter window, accounting
  for `remodnav`'s blink dilation), while propagating unrelated `ValueError`s unchanged.
- `analysis/` configures its article outlier bounds explicitly in pipelines and experiment `_helpers.py` rather than
  mutating `peyes`'s global `EVENT_MAPPING` on `analysis.utils` import, no longer mutates `_SDT_METRICS` in place, and
  `analysis/statistics/_helpers.py::friedman_nemenyi` now calls block-aware `scikit_posthocs.posthoc_nemenyi_friedman`.
  Every statistical helper (`mann_whitney`, `wilcoxon`, `kruskal_wallis_dunns`, `friedman_nemenyi`, and
  `matched_features.wilcoxon_signed_rank`) now excludes human annotators from detector comparisons.
- Corrected docstrings of `BaseEvent.time_overlap`, `BaseEvent.center_distance`, `match_metrics.time_overlap`,
  `match_metrics.center_pixel_distance`, `sample_metrics.complement_nld`, `peyes.datasets`, `create_detector`,
  `NHDetector`, and `REMoDNaVDetector`.
- Raised `scipy` floor to `>=1.12,<2` and `remodnav` floor to `>=1.1.2,<2`, pinned `ruff==0.16.5` in `dev` and CI, and
  restricted the `hatchling` `sdist` to pure-MIT package and unit-test sources (`peyes/`, `tests/unit_tests/`,
  `LICENSE`, `README.md`, `CHANGELOG.md`, `pyproject.toml`), excluding repository-only `analysis/` and
  `tests/regression_tests/`.

### Effect on the published results

Re-running the article's analysis end to end on the 20 Lund2013 image recordings and 10 HFC free-viewing recordings:

- **No omnibus test changes significance, and no headline conclusion changes.** All 54 omnibus tests (34 Lund2013, 20
  HFC) keep their significance (`p <= 3.6e-04`, largest `p = 3.56e-04`) and direction, and 52 of 54 keep their Cohen
  effect-size band (`52` large, `1` medium, `1` small; the two Lund2013 saccade-offset `d'` Friedman tests narrow by one
  band as I-DT and I-DVT improve). Across all `1,008` pairwise post-hoc cells (`630` Lund2013, `378` HFC), `110` change
  significance under the correct post-hoc tests (`60` lose, `50` gain, `0` reverse direction; `78` under the article's
  Friedman post-hoc test). Under the block-aware Nemenyi post-hoc test, no detector significantly outperforms Engbert on
  HFC (`14/14` Friedman tests) or on `20/22` Lund2013 Friedman tests; the `2` saccade-offset exceptions where REMoDNaV
  leads match the article's own report.
- **Top-ranked detector shifts**: Rank-1 changes occur in `11` of `36` Friedman tests: `1` on Lund2013 (I-VT to Engbert
  on Appendix E2 fixation `d'`, GT MN) and `10` on HFC (Engbert to NH in `7` reversals and `3` broken ties). None is
  significant in either seven-detector Friedman Nemenyi post-hoc test (`p >= 0.982` under the block-aware test and
  `p >= 0.993` under the article's Nemenyi test).
- **Table 3 & Methods text**: Fixation peak-velocity coverage shifts `71.66%` -> `68.15%`, saccade peak-velocity
  `99.57%` -> `98.82%`, and saccade minimum-velocity `23.36%` -> `25.51%` (in the adjacent Methods text, `"over 75%"`
  becomes `74.5%` and `"28%"` becomes `31.9%`).
- **Table 4 (Lund2013) & Table 28 (HFC)**: Preventing consecutive-window coalescence across saccades and enforcing
  valid-sample, blink-bounded dispersion windows raises hit rates (in percentage points) by `+33.4` to `+36.4`
  (Lund2013) and `+40.4` to `+42.3` (HFC) for I-DT, and `+31.7` to `+33.8` and `+37.7` to `+38.7` for I-DVT. Other
  hit-rate shifts (Lund2013 / HFC): NH `-8.7` to `-5.6` / `+1.9` to `+2.2`; I-VT `+4.5` to `+5.8` / `+19.0` to `+21.9`;
  I-VVT `+0.9` to `+3.3` / `+0.5` to `+3.1`; Engbert `+0.4` to `+1.1` / `0.0` to `+0.5`; REMoDNaV `0.0` / `0.0`. Largest
  mean timing shifts (`|RTO|`): `3.03` samples on Lund2013 (I-DVT fixation onsets, GT MN; I-DT `2.89`) and `1.91`
  samples on HFC (NH fixation onsets, GT RA).
- **Fig. 1 (inlier events)**: Splitting coalesced dispersion windows and enforcing valid-sample, blink-bounded windows
  increases inlier fixation counts for I-DT (`+88.7%`, `345` -> `651`, median duration `372` -> `225` ms, amplitude
  `1.94` -> `1.46` deg; `+1.6%` saccades) and I-DVT (`+99.1%`, `327` -> `651`, `386` -> `225` ms, `1.94` -> `1.46` deg;
  `-0.4%` saccades), while enforcing `NHDetector.min_fixation_duration` and updated NH boundaries reduces NH inlier
  counts (`-8.2%` fixations, `-3.0%` saccades, median saccade amplitude `4.98` -> `5.97` deg). Linear
  velocity-threshold conversions shift I-VT (`+8.3%` fixations, `+7.3%` saccades) and I-VVT (`-1.7%` fixations,
  `+1.2%` saccades), Engbert moves slightly (`+0.8%` fixations, `-0.6%` saccades), and REMoDNaV is unchanged (`0.0%`
  fixations and saccades).
- **Table 1 & Fig. 2**: All seven detectors preserve all `33` blink events on the 20 image recordings (up from `1` for
  I-DT, `6` for NH, and `29` for the others in the published arm), leaving all `35` Table 1 marks unchanged. I-DT's mean
  agreement with RA in Fig. 2 rises from `0.23` -> `0.30` (Cohen's kappa; `0.227` -> `0.304`), `0.33` -> `0.39` (MCC),
  and `0.79` -> `0.81` (`1 - NLD`); I-DVT rises `0.27` -> `0.30` (kappa) and `0.37` -> `0.38` (MCC); NH rises `0.44` ->
  `0.46` (kappa), `0.48` -> `0.49` (MCC), and `0.82` -> `0.83` (`1 - NLD`).
- **Unchanged**: Raw human-annotation statistics (Table 2 and HFC text).
- **Independent discrepancies in the printed article**: Fig. 6 and Table 4 mix outputs from two historical notebook runs
  (before and after a May 2025 sampling-rate change and a June 2025 REMoDNaV minimum saccade duration fix) plus 4
  Table 4 transcription typos; Table 2's `"All / MN"` event count (`6,939`) prints the combined `RA + MN` total rather
  than `MN`'s `1,612`; Appendix D2 (Table 5) transposes the printed `MCC` and `1 - NLD` Friedman `Q` columns; and the
  article's 15 Friedman post-hoc tables were computed with independent-groups `scikit_posthocs.posthoc_nemenyi` instead
  of block-aware `posthoc_nemenyi_friedman` (causing `78` of `630` printed pairwise cells to gain significance under the
  correct test without reversing any significant direction; fixed in `analysis/statistics/_helpers.py` in `1.0.0`).

### Known issues

- **Trial-edge `NaN` ([#35])**: Under recent SciPy (`>= 1.18`), `NHDetector` and `REMoDNaVDetector` raise
  `TrialEdgeNaNError` when a missing sample lies in a trial's first or last Savitzky-Golay window (5 Lund2013 and 26 HFC
  trials on pass 1 for NH; SciPy 1.12 returns `NaN` silently). Left unpatched because interpolating or changing
  filtering would alter velocities around every blink across all trials. Related upstream issue:
  [psychoinformatics-de/remodnav#13](https://github.com/psychoinformatics-de/remodnav/issues/13).
- **`REMoDNaVDetector` above ~667 Hz**: Reports spurious smooth pursuit because `remodnav`'s 5th-order Butterworth
  filter in `(b, a)` form is ill-conditioned on non-centered pixel coordinates (a constant 500 px signal drifts by
  260 px at 1000 Hz). Upstream issue; pEYES emits a `RuntimeWarning`.
- **`REMoDNaVDetector` with 0-sample blink padding**: When `int(pad_blinks_ms / 1000 * sr) == 0` (including
  `pad_blinks_ms=0`) and a trial contains `NaN`, `remodnav` (`clf.py:882-883` in `1.1.2`) passes `iterations=0` to
  `scipy.ndimage.binary_dilation`, dilating the `NaN` mask across the entire trial and skipping its median-velocity
  first pass. Upstream issue; pEYES emits a `RuntimeWarning` (avoid with `pad_blinks_ms > 1000 / sr` ms).
- **`REMoDNaVDetector` dependency sensitivity**: Floor-pinned (`scipy 1.12` / `numpy 1.26`) vs. latest (`scipy 1.18` /
  `numpy 2.5`) dependencies produce slightly different REMoDNaV labels on a few Lund2013 trials (30 of 3,900 runs);
  both dependency sets agree on the synthetic regression slice and remain supported.
- **Sampling-rate row counting**: Single dropped samples (< 3 typical intervals) lower the estimated rate (1% dropped at
  500 Hz reads `495.0 Hz`) and duplicated rows raise it, because timestamp arrays alone cannot distinguish them from
  coarse clock quantization.
- **`IDTDetector` and `IDVTDetector` after a short dropout ([#41])**: When gaze moves during a non-blink dropout (fewer than
  `min_event_samples` missing samples), the first `min_event_samples` valid samples after the dropout are kept out of
  the next fixation, although gaze already rests at its new position (I-DT labels them `SACCADE`; I-DVT relabels them
  by velocity). The coalescence guard counts its `min_event_samples` gap from the first valid sample after the dropout,
  not from the end of the previous fixation. Counting the dropout would leave only `UNDEFINED` samples between the two
  fixations and drop the saccade event, so the guard is kept as is.

### Design notes (NHDetector)

- **Trial-start saccades**: A saccade whose onset search reaches sample 0 has no pre-onset window for local noise
  estimation, so its offset threshold falls back to the onset threshold (potentially ending slightly earlier than an
  identical profile mid-recording).
- **Strict local minimum**: Onset, offset, and PSO-end searches require a strict local minimum (`v[i] < v[i-1]` and
  `v[i] < v[i+1]`), assuming continuous noisy gaze rather than noiseless zero-variance synthetic step signals (where a
  flat plateau extends to the boundary; `0` adjacent velocity ties occur in the article datasets).
- **Short non-blink `NaN` gaps**: Only `BLINK` runs bound NH's searches; single-sample missing gaze or `NaN`-velocity
  samples inside a saccade or PSO span are crossed and keep that event's label.

## [0.2.2] - 2026-09-10

Resolves the remaining non-article-facing review items, each verified via randomized regressions or real-data checks.
Two edge-case metric behaviors also changed: `sample_metrics.d_prime`/`criterion` with `pos_labels=None` now raises
`ValueError` (previously returned `NaN`), and with multiple `pos_labels` any positive label counts as a true positive
rather than requiring exact label equality. Publication results
([Nir & Deouell, 2026](https://doi.org/10.3758/s13428-026-02983-5)) remain bit-for-bit identical to `v0.1.0` on real-data
verification (I-VT and Engbert on 5 Lund2013 trials with both matching schemes, plus the full HFC parse).

### Fixed
- `events_to_labels` gained `t_start`/`t_end` parameters to anchor reconstructed labels to a recording's true
  start/end time (previously no way to detect a leading/trailing gap before/after the first/last event).
- Detector defaults (`IDTDetector`/`NHDetector`/`REMoDNaVDetector`) now respond to `set_event_configurations`
  when constructed with default arguments - previously frozen at class-definition time.
- `IDVTDetector`'s `__init__` no longer depends on a fragile MRO chain.
- Scarfplot colors are now correct regardless of which labels are present in a given row.
- The internal event-feature getter (`event_metrics._get_features.get_features`) now supports all 23 event-summary
  features (was 6).
- `gaze_heatmap`'s `scale` keyword now has an effect (it had none before), and the unused
  `_utils.event_utils.microsaccade_ratio` was removed.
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
a real-data spot check (I-VT and Engbert on 5 Lund2013 trials, and the full HFC parse) came out bit-for-bit identical.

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
  125.0 Hz and below. The all-fixation band was already fixed before 0.2.0 shipped; what 0.2.0 and later still did
  between 125.1 and 166.6 Hz was run with an inflated noise estimate that could miss saccades, which 1.0.0 fixes.)
- `is_outlier` still doesn't check dispersion (velocity and acceleration were added - see Added, [#26]).

## [0.1.0] - 2026

Initial release, as used for [Nir & Deouell (2026)](https://doi.org/10.3758/s13428-026-02983-5).

[#15]: https://github.com/huji-hcnl/pEYES/issues/15
[#24]: https://github.com/huji-hcnl/pEYES/issues/24
[#25]: https://github.com/huji-hcnl/pEYES/issues/25
[#26]: https://github.com/huji-hcnl/pEYES/issues/26
[#27]: https://github.com/huji-hcnl/pEYES/issues/27
[#35]: https://github.com/huji-hcnl/pEYES/issues/35
[#41]: https://github.com/huji-hcnl/pEYES/issues/41
