"""``recency_half_life_days`` weights every fit by one rule (v2.64.0).

Up to v2.63.0 only the benchmark's folds were weighted. The retrain that
publishes, the uncached production fit, the holdout chart's fit and the
tuning comparison's tabular fit used equal weights, so the setting moved
the ranking and never the forecast (a published forecast was identical
bit for bit with the half-life at 0 and at 3 days).

Since v2.64.0 ``features.recency_weights`` and
``features.window_recency_weights`` are the one rule: a row one half-life
older than another counts half as much, weights have mean one, and a
training window takes the weight of the row its labels occupy. The
benchmark's own arithmetic is unchanged.

The production and benchmark fits are compared end to end in
``test_audit_tuning_and_parity.py::TestRecencyWeighting``; this file pins
the rule and the window fits of the production paths.
"""
from __future__ import annotations

import asyncio

import numpy as np
import pytest

from ml_forecast_lab.features import recency_weights, window_recency_weights
from tests.unit.test_audit_tuning_and_parity import (
    STEPS_PER_DAY, _drifting_rows, _experiment, _FromPastDay, _HourlyLevel,
    _make_app, _recording,
)


class TestRule:
    def test_off_by_default(self):
        assert recency_weights(100, 0.0, 30) is None
        assert recency_weights(100, None, 30) is None
        assert recency_weights(100, "nonsense", 30) is None
        assert recency_weights(0, 7.0, 30) is None
        assert window_recency_weights(None, 10) is None

    @pytest.mark.parametrize("interval", [5, 30, 60])
    def test_a_half_life_older_counts_half(self, interval):
        per_day = 24 * 60 // interval
        w = recency_weights(10 * per_day, 2.0, interval)
        assert w[-1] / w[-1 - 2 * per_day] == pytest.approx(2.0)
        assert w.mean() == pytest.approx(1.0)
        assert (np.diff(w) > 0).all()

    def test_same_arithmetic_as_the_benchmark_always_used(self):
        """Bit for bit: a benchmark with the setting on scores as before."""
        n, half_life_days, interval = 500, 3.0, 30
        half_life = max(1, half_life_days * (24 * 60 / interval))
        old = np.exp(np.log(2) / half_life * np.arange(n))
        old = old / old.sum() * n
        np.testing.assert_array_equal(recency_weights(n, half_life_days, interval), old)

    def test_windows_take_the_newest_rows_weights(self):
        rows = recency_weights(100, 1.0, 30)
        np.testing.assert_array_equal(window_recency_weights(rows, 40), rows[-40:])

    def test_a_kept_window_keeps_its_own_weight(self):
        """With windows dropped for unmeasured labels, each survivor is
        weighted by its own position, not by a neighbour's."""
        rows = recency_weights(100, 1.0, 30)
        kept = np.array([0, 5, 59])
        w = window_recency_weights(rows, len(kept), kept=kept, n_all=60)
        np.testing.assert_array_equal(w, rows[[40, 45, 99]])


class TestProductionFits:
    HALF_LIFE_DAYS = 1

    def _app(self, tmp_path, monkeypatch, name, cls, **kw):
        backend = _recording(cls)
        exp = _experiment(
            models_enabled=[name], production_model=name, mode="production",
            days_history=14, future_periods=6, **kw,
        )
        app = _make_app(tmp_path, monkeypatch, exp, _drifting_rows(16), {name: backend})
        return app, exp, backend

    @staticmethod
    def _ratio(fit, days):
        w = np.asarray(fit["sample_weight"], dtype=float)
        assert len(w) == len(fit["y"])
        return float(w[-1] / w[-1 - days * STEPS_PER_DAY])

    @pytest.mark.parametrize("name, cls", [
        ("hourly_level", _HourlyLevel), ("from_past_day", _FromPastDay),
    ])
    def test_uncached_production_fit_is_weighted(self, tmp_path, monkeypatch, name, cls):
        """The path taken when no cached model exists yet."""
        app, exp, backend = self._app(
            tmp_path, monkeypatch, name, cls,
            recency_half_life_days=self.HALF_LIFE_DAYS,
        )
        asyncio.run(app._run_production_inference(exp))
        assert len(backend.fits) == 1
        assert self._ratio(backend.fits[0], self.HALF_LIFE_DAYS) == pytest.approx(2.0, rel=0.05)

    def test_window_fit_gets_one_weight_per_window(self, tmp_path, monkeypatch):
        app, exp, backend = self._app(
            tmp_path, monkeypatch, "from_past_day", _FromPastDay,
            recency_half_life_days=self.HALF_LIFE_DAYS,
        )
        asyncio.run(app._retrain_and_cache(exp))
        fit = backend.fits[0]
        assert len(fit["sample_weight"]) == len(fit["sequence_data"])
        # Consecutive windows, consecutive rows: one interval apart.
        step = np.log(2) / (self.HALF_LIFE_DAYS * STEPS_PER_DAY)
        np.testing.assert_allclose(
            np.diff(np.log(fit["sample_weight"])), step, rtol=1e-6,
        )

    def test_setting_at_zero_passes_no_weights(self, tmp_path, monkeypatch):
        """Equal weighting is the absence of weights, so an experiment that
        never set the option is fitted exactly as before."""
        app, exp, backend = self._app(tmp_path, monkeypatch, "hourly_level", _HourlyLevel)
        asyncio.run(app._retrain_and_cache(exp))
        assert backend.fits[0].get("sample_weight") is None
