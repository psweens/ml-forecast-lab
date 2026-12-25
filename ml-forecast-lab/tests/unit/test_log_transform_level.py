"""The level of a ``log_transform`` forecast (v2.64.0).

A model fitted to ``log1p(y)`` forecasts the mean of the logarithm, and
``expm1`` of that lies below the mean of ``y`` by more the wider the values
scatter. Up to v2.63.0 the back-transformed forecast was published as it
was, so every value and the daily total summed from them were low (a
seasonal profile on burst demand published 54-57 % of the measured total).

Since v2.64.0 the forecast is multiplied by a level factor: measured total
over forecast total, in the sensor's units, across forecasts the model
makes for the rows it was fitted on. These tests pin

- the factor itself (``preprocessing.log_level_factor``) and its form in
  log space (``level_log_forecast``);
- that a tabular backend's factor is read from whole-horizon recursive
  forecasts, the kind that is published, and never from a label after the
  fitted rows (``benchmark.runner.tabular_log_level_factor``);
- that the factor is kept with the cached model, survives a restart, and
  multiplies the published values and nothing else;
- that the benchmark scores each fold's forecasts with the factor of the
  model fitted in that fold;
- that an experiment without the transform is untouched.

The end-to-end level is pinned by
``test_audit_tuning_and_parity.py::TestLogTransformLevel``.
"""
from __future__ import annotations

import asyncio

import numpy as np
import pandas as pd
import pytest

from ml_forecast_lab.benchmark import runner as runner_module
from ml_forecast_lab.benchmark.runner import (
    LOG_LEVEL_MIN_ORIGINS, tabular_log_level_factor,
)
from ml_forecast_lab.main import (
    _cache_entry_from_meta, _cache_meta, _fitted_log_level_factor,
)
from ml_forecast_lab.models.seasonal_profile_backend import SeasonalProfileModel
from ml_forecast_lab.preprocessing import (
    LOG_LEVEL_FACTOR_BOUNDS, level_log_forecast, log_level_factor,
)
from tests.unit.test_audit_tuning_and_parity import (
    INTERVAL, STEPS_PER_DAY, _capture_published, _experiment, _grid,
    _HourlyLevel, _make_app, _reading_rows,
)


# ---------------------------------------------------------------------
# The factor
# ---------------------------------------------------------------------

class TestFactor:
    def test_lognormal_scatter_gives_exp_half_variance(self):
        """Values scattered log-normally about a typical value: the mean
        is exp(sd^2 / 2) times it."""
        rng = np.random.default_rng(0)
        sd = 0.8
        y = 500.0 * rng.lognormal(0.0, sd, 200_000)
        typical = np.full_like(y, np.log1p(500.0))
        factor = log_level_factor(np.log1p(y), typical)
        assert factor == pytest.approx(np.exp(sd ** 2 / 2), rel=0.02)

    def test_forecasts_then_total_what_was_measured(self):
        rng = np.random.default_rng(1)
        y = rng.gamma(2.0, 150.0, 5_000)
        forecast = np.log1p(np.full_like(y, np.exp(np.mean(np.log1p(y))) - 1))
        factor = log_level_factor(np.log1p(y), forecast)
        assert (factor * np.expm1(forecast)).sum() == pytest.approx(y.sum())

    def test_every_horizon_of_a_window_counts(self):
        """Two-dimensional input (windows x horizons) is one total."""
        y = np.log1p(np.array([[10.0, 30.0], [20.0, 40.0]]))
        f = np.log1p(np.array([[10.0, 10.0], [10.0, 20.0]]))
        assert log_level_factor(y, f) == pytest.approx(100.0 / 50.0)

    def test_weights_are_per_row(self):
        y = np.log1p(np.array([[10.0, 10.0], [40.0, 40.0]]))
        f = np.log1p(np.array([[10.0, 10.0], [10.0, 10.0]]))
        # All the weight on the second window: 80 measured over 20 forecast.
        assert log_level_factor(y, f, np.array([0.0, 1.0])) == pytest.approx(4.0)
        assert log_level_factor(y, f, np.array([1.0, 0.0])) == pytest.approx(1.0)

    def test_unmeasured_cells_are_left_out(self):
        y = np.log1p(np.array([10.0, np.nan, 30.0]))
        f = np.log1p(np.array([5.0, 1000.0, 15.0]))
        assert log_level_factor(y, f) == pytest.approx(2.0)

    def test_negative_forecasts_count_as_zero(self):
        """What is published is clamped at zero, so that is what is summed."""
        y = np.log1p(np.array([10.0, 10.0]))
        f = np.array([-0.5, np.log1p(10.0)])
        assert log_level_factor(y, f) == pytest.approx(2.0)

    @pytest.mark.parametrize("measured, forecast", [
        (np.zeros(4), np.log1p(np.full(4, 3.0))),        # nothing measured
        (np.log1p(np.full(4, 3.0)), np.zeros(4)),        # nothing forecast
        (np.log1p(np.full(4, 3.0)), np.zeros(5)),        # shapes differ
        (np.array([]), np.array([])),
        (np.full(4, np.nan), np.full(4, np.nan)),
    ])
    def test_no_factor_without_two_positive_totals(self, measured, forecast):
        assert log_level_factor(measured, forecast) == 1.0

    def test_limits(self):
        low, high = LOG_LEVEL_FACTOR_BOUNDS
        y = np.log1p(np.full(10, 1000.0))
        assert log_level_factor(y, np.log1p(np.full(10, 1.0))) == high
        assert log_level_factor(np.log1p(np.full(10, 1.0)), y) == low


class TestLevelInLogSpace:
    def test_factor_of_one_returns_the_input_itself(self):
        """So an experiment the factor does not move is bit-identical."""
        forecast = np.array([0.1, 2.0, -0.3], dtype=np.float32)
        assert level_log_forecast(forecast, 1.0) is forecast
        assert level_log_forecast(None, 1.7) is None

    def test_expm1_of_the_result_is_the_factor_times_the_forecast(self):
        forecast = np.log1p(np.array([0.0, 5.0, 250.0]))
        levelled = level_log_forecast(forecast, 1.6)
        np.testing.assert_allclose(
            np.expm1(levelled), 1.6 * np.array([0.0, 5.0, 250.0]),
            rtol=1e-12, atol=1e-12,
        )

    def test_shape_dtype_and_unmeasured_cells_are_kept(self):
        forecast = np.array([[1.0, np.nan], [np.inf, -2.0]], dtype=np.float32)
        levelled = level_log_forecast(forecast, 2.0)
        assert levelled.shape == forecast.shape and levelled.dtype == np.float32
        assert np.isnan(levelled[0, 1]) and np.isinf(levelled[1, 0])
        # A forecast below zero is published as zero.
        assert levelled[1, 1] == 0.0


# ---------------------------------------------------------------------
# A tabular backend: forecasts of the kind that is published
# ---------------------------------------------------------------------

class _Fraction:
    """Forecasts ``fraction`` of a constant ``level``, in log space, from
    any row. ``calls`` counts the rows it is asked for."""

    is_neural = False

    def __init__(self, level, fraction):
        self._value = float(np.log1p(level * fraction))
        self.calls = 0

    def predict(self, X):
        self.calls += len(X)
        return np.full(len(X), self._value, dtype=np.float32)


class _Damping:
    """One-step rule ``0.5 * previous value`` in log space: exact on a
    series that halves, and decaying once it runs on its own output."""

    is_neural = False

    def __init__(self, lag_col):
        self._lag = lag_col

    def predict(self, X):
        return (0.5 * X[:, self._lag]).astype(np.float32)


def _frame(days=6, level=400.0, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-03-02", periods=days * STEPS_PER_DAY,
                        freq=f"{INTERVAL}min")
    y = level * rng.lognormal(-0.02, 0.2, len(idx))
    return pd.DataFrame({
        "target": np.log1p(y),
        "hour_of_day": idx.hour.astype(float),
        "y_lag_1": np.log1p(pd.Series(y).shift(1).bfill().to_numpy()),
    }, index=idx)


FEATURES = ["hour_of_day", "y_lag_1"]


class TestTabularFactor:
    def test_measured_over_published_style_forecasts(self):
        df = _frame()
        model = _Fraction(level=400.0, fraction=0.5)
        factor = tabular_log_level_factor(
            model, df, FEATURES, np.arange(len(df)), STEPS_PER_DAY, INTERVAL,
        )
        measured_mean = float(np.expm1(df["target"]).mean())
        assert factor == pytest.approx(measured_mean / 200.0, rel=0.03)
        # Whole-horizon forecasts, one model call per step.
        assert model.calls % STEPS_PER_DAY == 0 and model.calls > 0

    def test_read_from_the_recursion_not_from_fitted_values(self):
        """A one-step rule can fit its rows exactly and still publish a
        forecast that sinks as it runs on its own output; the factor has
        to be that of the forecast that is published."""
        idx = pd.date_range("2026-03-02", periods=6 * STEPS_PER_DAY,
                            freq=f"{INTERVAL}min")
        log_y = np.full(len(idx), 6.0)
        df = pd.DataFrame({
            "target": log_y, "hour_of_day": idx.hour.astype(float),
            # The rule is exact one step ahead: 0.5 * 12 = 6.
            "y_lag_1": np.full(len(idx), 12.0),
        }, index=idx)
        fitted = log_level_factor(log_y, _Damping(1).predict(df[FEATURES].to_numpy()))
        assert fitted == pytest.approx(1.0)
        published = tabular_log_level_factor(
            _Damping(1), df, FEATURES, np.arange(len(df)), 12, INTERVAL,
        )
        assert published > 1.5

    def test_no_label_after_the_fitted_rows_is_read(self):
        df = _frame(days=8)
        rows = np.arange(5 * STEPS_PER_DAY)
        model = _Fraction(level=400.0, fraction=0.5)
        args = (FEATURES, rows, STEPS_PER_DAY, INTERVAL)
        factor = tabular_log_level_factor(model, df, *args)
        later = df.copy()
        later.iloc[len(rows):, later.columns.get_loc("target")] = np.log1p(9e6)
        assert tabular_log_level_factor(model, later, *args) == factor

    def test_none_when_the_rows_hold_too_few_whole_horizons(self):
        df = _frame(days=1)
        model = _Fraction(level=400.0, fraction=0.5)
        horizon = len(df) - LOG_LEVEL_MIN_ORIGINS + 1
        assert tabular_log_level_factor(
            model, df, FEATURES, np.arange(len(df)), horizon, INTERVAL,
        ) is None

    def test_none_without_a_time_index(self):
        df = _frame().reset_index(drop=True)
        assert tabular_log_level_factor(
            _Fraction(400.0, 0.5), df, FEATURES, np.arange(len(df)),
            STEPS_PER_DAY, INTERVAL,
        ) is None

    def test_weights_follow_the_issue_times(self):
        """Recency weights: a level that doubled late in the frame counts
        for more than it does unweighted."""
        df = _frame(days=8)
        late = np.arange(len(df)) >= 6 * STEPS_PER_DAY
        df.loc[df.index[late], "target"] = np.log1p(
            2.0 * np.expm1(df.loc[df.index[late], "target"])
        )
        rows = np.arange(len(df))
        model = _Fraction(level=400.0, fraction=1.0)
        plain = tabular_log_level_factor(
            model, df, FEATURES, rows, 12, INTERVAL,
        )
        recent = tabular_log_level_factor(
            model, df, FEATURES, rows, 12, INTERVAL,
            weights=np.where(late, 1.0, 1e-6),
        )
        assert recent > plain * 1.3


# ---------------------------------------------------------------------
# Production: kept with the model, applied to what is published
# ---------------------------------------------------------------------

def _burst_rows(days=42, sd=0.8, seed=11):
    rng = np.random.default_rng(seed)
    idx = _grid(days)
    slot = np.arange(len(idx)) % STEPS_PER_DAY
    mean = 300 + 200 * np.sin(2 * np.pi * (slot - 14) / STEPS_PER_DAY)
    noise = rng.lognormal(-sd ** 2 / 2, sd, len(idx))
    return _reading_rows(pd.Series(mean * noise, index=idx))


def _retrained(tmp_path, monkeypatch, log_transform, backend="hourly_level"):
    models = {"hourly_level": _HourlyLevel, "seasonal_profile": SeasonalProfileModel}
    exp = _experiment(
        models_enabled=[backend], production_model=backend, mode="production",
        days_history=42, log_transform=log_transform,
        future_periods=STEPS_PER_DAY,
    )
    app = _make_app(tmp_path, monkeypatch, exp, _burst_rows(), {backend: models[backend]})
    published = _capture_published(app)
    asyncio.run(app._retrain_and_cache(exp))
    return app, exp, published


class TestProduction:
    def test_factor_is_kept_with_the_model(self, tmp_path, monkeypatch):
        app, exp, _ = _retrained(tmp_path, monkeypatch, True)
        cache = app._cached_models[exp.name]
        # Burst demand with sd 0.8 in log space: about exp(0.32) = 1.38.
        assert 1.15 < cache["log_level_factor"] < 1.7
        meta = _cache_meta(cache)
        assert meta["log_level_factor"] == cache["log_level_factor"]
        restored = _cache_entry_from_meta(meta, cache["model"], exp)
        assert restored["log_level_factor"] == cache["log_level_factor"]

    def test_meta_written_without_a_factor_restores_as_one(self, tmp_path, monkeypatch):
        app, exp, _ = _retrained(tmp_path, monkeypatch, True)
        cache = app._cached_models[exp.name]
        meta = _cache_meta(cache)
        del meta["log_level_factor"]
        assert _cache_entry_from_meta(meta, cache["model"], exp)["log_level_factor"] == 1.0

    def test_published_values_are_the_inverse_times_the_factor(self, tmp_path, monkeypatch):
        app, exp, published = _retrained(tmp_path, monkeypatch, True)
        cache = app._cached_models[exp.name]
        fc = asyncio.run(app._compute_cached_forecast(cache))
        assert fc.status == "ok"
        expected = np.maximum(np.expm1(fc.y_pred_raw.astype(np.float64)), 0.0) * cache["log_level_factor"]
        np.testing.assert_allclose(fc.y_pred, expected, rtol=1e-5)
        np.testing.assert_allclose(published[0], fc.y_pred, rtol=1e-6)

    def test_without_the_transform_nothing_is_multiplied(self, tmp_path, monkeypatch):
        app, exp, _ = _retrained(tmp_path, monkeypatch, False)
        cache = app._cached_models[exp.name]
        assert cache["log_level_factor"] == 1.0
        fc = asyncio.run(app._compute_cached_forecast(cache))
        np.testing.assert_array_equal(
            fc.y_pred, np.maximum(fc.y_pred_raw, 0.0).astype(np.float32),
        )

    def test_helper_is_one_without_the_transform(self):
        exp = _experiment(log_transform=False)
        assert _fitted_log_level_factor(None, exp, None, None) == 1.0

    def test_a_failed_estimate_publishes_as_before(self, caplog):
        """The factor is an addition to the forecast, never a reason to
        lose it."""
        class _Broken:
            is_neural = False

            def predict(self, X):
                raise RuntimeError("no predictions")

        exp = _experiment(log_transform=True)
        with caplog.at_level("WARNING", logger="ml_forecast_lab.main"):
            factor = _fitted_log_level_factor(
                _Broken(), exp, np.zeros((4, 1)), np.zeros(4),
            )
        assert factor == 1.0
        assert "no level factor for the log transform" in caplog.text


# ---------------------------------------------------------------------
# Benchmark: each fold scored with its own model's factor
# ---------------------------------------------------------------------

def _published_bias(app, exp, name):
    asyncio.run(app._run_benchmark(exp))
    result = app.web_app.state.appstate.benchmark_results[exp.name]
    row = next(r for r in result.published_scores if r["name"] == name)
    return float(row["bias_pct"])


def _benchmark_app(tmp_path, monkeypatch):
    exp = _experiment(
        models_enabled=["seasonal_profile"], days_history=42,
        log_transform=True, future_periods=STEPS_PER_DAY, cv_folds=2,
    )
    app = _make_app(
        tmp_path, monkeypatch, exp, _burst_rows(),
        {"seasonal_profile": SeasonalProfileModel},
    )
    return app, exp


class TestBenchmark:
    def test_scored_forecasts_keep_the_level(self, tmp_path, monkeypatch):
        app, exp = _benchmark_app(tmp_path, monkeypatch)
        assert abs(_published_bias(app, exp, "seasonal_profile")) < 10.0

    def test_without_the_factor_the_same_forecasts_are_low(self, tmp_path, monkeypatch):
        """Control: the factor is what moves the level."""
        monkeypatch.setattr(runner_module, "log_level_factor", lambda *a, **k: 1.0)
        monkeypatch.setattr(runner_module, "tabular_log_level_factor", lambda *a, **k: None)
        app, exp = _benchmark_app(tmp_path, monkeypatch)
        assert _published_bias(app, exp, "seasonal_profile") < -15.0
