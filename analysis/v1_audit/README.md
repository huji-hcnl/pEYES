# pEYES v1.0 vs. article: audit builders

Code behind the two reports published in [`docs/audit/`](../../docs/audit/) (also on GitHub Pages), which compare the
results of [Nir & Deouell (2026)](https://doi.org/10.3758/s13428-026-02983-5) with pEYES v1.0:

- `main_text_diff.html`: every main-text figure and table, as published next to its v1.0 version.
- `full_statistical_audit.html`: every omnibus and pairwise post-hoc test, the HFC validation, and each place where the
  printed article differs from its released code.

Licensed under CC BY 4.0, like the rest of [`analysis/`](../LICENSE).

## Layout

| Path | What it is |
|---|---|
| `builders/build_full_statistical_audit.py` | Builds `full_statistical_audit.html` from the two report bundles |
| `builders/build_main_text_diff.py` | Builds `main_text_diff.html` from the Lund2013 bundle, `v1_figures/` and `published_crops/` |
| `builders/lund2013_report_data.py`, `hfc_report_data.py` | Extract every in-scope result for both arms into a report bundle |
| `builders/report_common.py`, `report_context.py`, `*_helpers.py`, `event_features.py` | Shared machinery: the two detector arms, run through the article's own `analysis/statistics/` functions |
| `builders/posthoc.py`, `posthoc_corrected.py`, `article_claims.py` | Pairwise post-hoc tests (the article's and the correct block-aware one) and the article's statements checked against them |
| `builders/published_reference.py`, `published_posthoc.py`, `committed_reference.py`, `published_provenance.py` | Values printed in the article and its supplement, the authors' committed notebook outputs, and where unreproducible printed values come from |
| `builders/comparison_figures.py`, `comparison_items.py`, `comparison_figure_export.py` | The v1.0 versions of Fig. 1-6 and the per-item text and marks of the main-text report |
| `builders/comparison_render_pdf.ps1`, `comparison_published_crops.py` | Render the article PDF's pages and crop its figures and tables (Windows only); read Fig. 6's medians off its dots |
| `builders/report_posthoc.py`, `report_style.py` | Post-hoc section and styling of the full audit |
| `published_crops/` | The article's Fig. 1-6 and Table 1-4, cropped from the published PDF (CC BY 4.0) |
| `v1_figures/` | The v1.0 versions of Fig. 1-6 and `numbers.json`, the values behind them |

Not in the repository (git-ignored): `data/` (the report bundles and parity baselines, derived from the Lund2013 and HFC
recordings), and the article PDF and supplement.

## Rebuilding the reports

From the repository root, in an environment with `pip install -e ".[analysis]"`:

```
python -m analysis.v1_audit.builders.build_full_statistical_audit
python -m analysis.v1_audit.builders.build_main_text_diff
```

Both write to `docs/audit/`. They need the report bundles in `analysis/v1_audit/data/v1_release/{lund2013,hfc}/`
(or a folder named by the `PEYES_V1_DATA_DIR` environment variable).

## Rebuilding the inputs

The bundles come from running the article's analysis twice on the public datasets: once with the article's code (tag
`v0.2.2`, the "published" arm) and once with the pEYES v1.0 package. Running the pipelines (`analysis/process/`) takes about
5.5 hours and needs the floor-pinned dependencies listed in `.github/workflows/ci.yml` on Python 3.12, because NH fails
on trial-edge missing samples under recent SciPy ([#35](https://github.com/huji-hcnl/pEYES/issues/35)). Then
`lund2013_report_data.py` and `hfc_report_data.py` (with `PEYES_ANALYSIS_BASE_DIR` pointing at the pipeline output) write
the bundles, and `comparison_figures.py` writes `v1_figures/`.
