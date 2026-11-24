"""
Phase E item A-17 (article-facing, diagnostic-only): the post-hoc test the article's Friedman analyses use.

`analysis/statistics/_helpers.py::friedman_nemenyi` follows every Friedman test with
`scikit_posthocs.posthoc_nemenyi(a=list(vals))`. That function is Nemenyi's test for Kruskal-Wallis designs: it ranks all
observations of all groups jointly, treats the groups as independent samples and refers the rank-sum differences to a
chi-square distribution. A Friedman design has the recordings as blocks, so its post-hoc test ranks the detectors within
each recording and refers the differences to the studentized range (`posthoc_nemenyi_friedman`): the
Wilcoxon-Nemenyi-McDonald-Thompson test the article's text says it used. Ignoring the pairing discards exactly the
between-recording variability the Friedman test exists to remove, so the printed p-values are far more conservative.

This module holds the replacement, kept out of `analysis/statistics/` like every other Phase E fix. It changes the
post-hoc result only: the Friedman test, the handling of missing recordings and the shape of the returned frames are
those of `friedman_nemenyi`. `block_aware_friedman_posthoc()` swaps it in for the duration of a `with` block, which
redirects every wrapper (`sample_metrics`, `channel_sdt`, `channel_time_diffs`, `matched_sdt`) and therefore every
notebook that calls them.
"""
from contextlib import contextmanager
from typing import Iterator, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import scikit_posthocs as sp
import scipy.stats as stats

import analysis.statistics._helpers as h


def complete_recordings(vals: Sequence[Sequence[float]]) -> np.ndarray:
    """ Recordings x detectors matrix restricted to the recordings present for every detector: the rows
    `friedmanchisquare(..., nan_policy="omit")` uses. """
    matrix = np.column_stack([np.asarray(v, dtype=float) for v in vals])
    return matrix[~np.isnan(matrix).any(axis=1)]


def block_nemenyi(vals: Sequence[Sequence[float]]) -> pd.DataFrame:
    """ Nemenyi's post-hoc test for a Friedman design (one array of per-recording values per detector). """
    return sp.posthoc_nemenyi_friedman(complete_recordings(vals))


def friedman_nemenyi_corrected(
        data: pd.DataFrame,
        gt_cols: Union[str, Sequence[str]],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """ `analysis.statistics._helpers.friedman_nemenyi` with the block-aware post-hoc test. """
    friedman_test = lambda vals: stats.friedmanchisquare(*vals, nan_policy="omit")  # noqa: E731
    return h._statistical_analysis(data, gt_cols, friedman_test, block_nemenyi)


@contextmanager
def block_aware_friedman_posthoc() -> Iterator[None]:
    """ Runs the article's own Friedman calls with the block-aware post-hoc test in place of its independent-groups one. """
    original = h.friedman_nemenyi
    h.friedman_nemenyi = friedman_nemenyi_corrected
    try:
        yield
    finally:
        h.friedman_nemenyi = original
