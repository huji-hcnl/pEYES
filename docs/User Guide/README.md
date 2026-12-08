# pEYES User Guide

Tutorial notebooks for the `peyes` package, covering its public API end to end. Read them in order: each notebook
builds on earlier ones and covers 1 to 2 topics in increasing depth.

Prerequisites: `pip install -e .` from the repository root (see the main [README](../../README.md)), and a
Jupyter kernel using that environment. The first notebook to load a dataset downloads and caches it under `data/`
(git-ignored); later notebooks reuse the cache.

| # | Notebook | Covers |
|---|---|---|
| 1 | [Quick Start](<1 Quick Start.ipynb>) | The full pipeline end to end: load data -> detect -> build events -> summarize. |
| 2 | [Datasets](<2 Datasets.ipynb>) | The four built-in human-annotated datasets (`lund2013`, `irf`, `hfc`, `gazecom`). |
| 3 | [Parsing Custom Data & Configuration](<3 Parsing Custom Data & Configuration.ipynb>) | Standardizing custom recordings with `parse_data`; global configuration (`set_viewer_distance`, `set_screen_monitor`, `set_event_configurations`). |
| 4 | [Detection Algorithms](<4 Detection Algorithms.ipynb>) | `create_detector` in depth via I-VT and Engbert, plus a tour of the other five algorithms. |
| 5 | [Sample-Level Evaluation](<5 Sample-Level Evaluation.ipynb>) | `sample_metrics`: comparing two label sequences sample by sample. |
| 6 | [Events - Construction & Properties](<6 Events - Construction & Properties.ipynb>) | `create_events`, `Event` properties and outlier checks, `summarize_events`, `events_to_labels`. |
| 7 | [Event Metrics](<7 Event Metrics.ipynb>) | `event_metrics`: rates, counts, feature distributions, transition matrices. |
| 8 | [Event Matching & Match Evaluation](<8 Event Matching & Match Evaluation.ipynb>) | `match` strategies and `match_metrics` on paired events. |
| 9 | [Temporal Alignment Evaluation](<9 Temporal Alignment Evaluation.ipynb>) | `channel_metrics` (alias `alignment_metrics`): onset/offset timing precision without event pairing. |
| 10 | [Visualizing Gaze & Events](<10 Visualizing Gaze & Events.ipynb>) | `visualize` (alias `visualization`): `gaze_trajectory`, `gaze_heatmap`, `gaze_over_time`, and single-sequence event summaries. |
| 11 | [Visualizing Comparisons & Video](<11 Visualizing Comparisons & Video.ipynb>) | Multi-sequence feature/scarfplot comparisons and annotated gaze video export. |

[`_helpers.py`](_helpers.py) is a small shared module (`load_example_trial`) used from notebook 1 onward to skip
the boilerplate of extracting one trial from a loaded dataset; it is not part of the `peyes` public API.
