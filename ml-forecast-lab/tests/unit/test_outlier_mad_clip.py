"""``outlier_method: mad`` clips like a modified z-score (v2.64.0).

The documentation calls ``mad`` the gentler choice, "more forgiving on
heavy-tailed legitimate data". Up to v2.63.0 it clipped at
``median +/- 3.5 * MAD``, without the 0.6745 of the Iglewicz-Hoaglin
modified z-score: 2.4 standard deviations on normal data, cutting 2 % of
an ordinary sample. On a target that sits at a background level most of
the time the MAD measures the background alone, so the bound lay just
above it and every draw of an intermittent load was clipped to that
(most of its total use removed).

Since v2.64.0 the bound is ``median +/- (3.5 / 0.6745) * MAD`` and never
inside the bounds the ``quantile`` method would use.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml_forecast_lab.preprocessing import clip_outliers


def _normal(n=100_000, seed=0) -> pd.Series:
    return pd.Series(np.random.default_rng(seed).normal(50.0, 4.0, n))


def test_bound_is_the_modified_z_score_of_3_5():
    """On normal data MAD = 0.6745 sd, so the band is 3.5 sd either side."""
    s = _normal()
    # The default quantile bounds (0.1 % and 99.9 %) are 3.09 sd out, so
    # the MAD bound is the one that applies.
    clipped = clip_outliers(s, method="mad")
    sd = float(s.std())
    assert clipped.max() == pytest.approx(s.median() + 3.5 * sd, rel=0.02)
    assert clipped.min() == pytest.approx(s.median() - 3.5 * sd, rel=0.02)


def test_an_ordinary_sample_is_almost_untouched():
    """A 3.5-sd band cuts about 5 in 10 000; the old one cut 2 in 100."""
    s = _normal()
    clipped = clip_outliers(s, method="mad")
    assert (clipped != s).mean() < 0.002


def test_never_tighter_than_the_quantile_clip():
    """Background of 0.05 with a draw in a fifth of the intervals: the MAD
    is that of the background, and a bound from it alone lies below every
    draw."""
    rng = np.random.default_rng(1)
    draws = np.where(rng.random(5000) < 0.2, rng.uniform(0.5, 3.0, 5000), 0.0)
    s = pd.Series(0.05 + 0.01 * rng.random(5000) + draws)
    for kw in ({}, {"positive_only": True}, {"lower_bound": "zero"}):
        by_mad = clip_outliers(s, method="mad", **kw)
        by_quantile = clip_outliers(s, method="quantile", **kw)
        assert by_mad.max() >= by_quantile.max()
        assert by_mad.min() <= by_quantile.min()
        assert (by_mad != s).sum() <= (by_quantile != s).sum()
    assert clip_outliers(s, method="mad").sum() > 0.99 * s.sum()


def test_a_wild_value_is_still_clipped():
    s = _normal(2000)
    s.iloc[100] = 5000.0
    clipped = clip_outliers(s, method="mad")
    assert clipped.iloc[100] < 100.0
    assert (clipped.drop(100) != s.drop(100)).mean() < 0.01


def test_constant_series_and_off_are_returned_as_they_are():
    flat = pd.Series(np.full(100, 7.0))
    pd.testing.assert_series_equal(clip_outliers(flat, method="mad"), flat)
    s = _normal(500)
    pd.testing.assert_series_equal(clip_outliers(s, method="off"), s)


def test_quantile_method_is_unchanged():
    s = _normal(5000)
    clipped = clip_outliers(s, method="quantile", quantile=0.99)
    assert clipped.max() == pytest.approx(s.quantile(0.99))
    assert clipped.min() == pytest.approx(s.quantile(0.01))
