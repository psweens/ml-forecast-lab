"""Baseline, classical and zero-shot backends read the target history they claim to (v2.59.0).

Defects pinned (all live in v2.59.0):
- ``seasonal_naive`` and ``daily_profile`` look back one interval less than
  the seasonal period, so every forecast is one interval early, and one more
  for each further period of the horizon.
- ``arima``, ``ets`` and ``theta`` ignore ``past_window_size`` and are fitted
  on the zero placeholders in the future block of an extended window.
- The seasonal period is 48 steps at every ``interval_minutes``, so the
  "vs Seasonal Naive" reference is not the same time yesterday. Where the
  input window is shorter than the period, the value is read from the series
  tail stored at fit time, which does not move with the forecast origin.
- ``chronos_bolt`` and ``ttm`` (and ``seasonal_naive`` / ``daily_profile``
  with a period longer than the window) join that stored tail to the live
  window as if the two were contiguous.

Every test drives the code the app runs: ``_run_benchmark`` for the
leaderboard, ``_retrain_and_cache`` then ``_compute_cached_forecast`` for the
live forecast. Only Home Assistant, the clock, the pretrained checkpoints and
(where a compile would take half a minute) the statsforecast library are
stubbed. The targets have a known right answer: a series that repeats every
day, or a straight line whose value says when it was measured.
"""
from __future__ import annotations

import asyncio
import importlib
import importlib.util
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ml_forecast_lab.config import AppConfig, ExperimentCfg
from ml_forecast_lab.covariates import CovariateResolver
from ml_forecast_lab.db import HistoryDB
from ml_forecast_lab.features import create_sliding_windows
from ml_forecast_lab.main import MLForecastLabApp
from ml_forecast_lab.models.registry import ModelRegistry
from ml_forecast_lab.web.app import AppState

NOW = datetime(2026, 10, 25, 6, 0, tzinfo=timezone.utc)
LINE_START = pd.Timestamp("2026-07-01")
LEVEL, AMPLITUDE = 20.0, 5.0
# Mean absolute error of forecasting ``_daily_sine`` by its average.
MEAN_FORECAST_MAE = AMPLITUDE * 2.0 / np.pi

BACKENDS = {
    "seasonal_naive": ("seasonal_naive_backend", "SeasonalNaiveModel"),
    "seasonal_profile": ("seasonal_profile_backend", "SeasonalProfileModel"),
    "daily_profile": ("daily_profile_backend", "DailyProfileModel"),
    "arima": ("statsforecast_backend", "ARIMAModel"),
    "ets": ("statsforecast_backend", "ETSModel"),
    "theta": ("statsforecast_backend", "ThetaModel"),
    "chronos_bolt": ("chronos_bolt_backend", "ChronosBoltModel"),
    "ttm": ("ttm_backend", "TTMModel"),
}

needs_statsforecast = pytest.mark.skipif(
    importlib.util.find_spec("statsforecast") is None,
    reason="statsforecast is not installed")
needs_foundation = pytest.mark.skipif(
    importlib.util.find_spec("chronos") is None
    or importlib.util.find_spec("tsfm_public") is None,
    reason="chronos-forecasting / granite-tsfm are not installed")


# ---- targets with a known right answer ----

def _naive_utc(ts):
    idx = pd.DatetimeIndex(ts)
    return idx.tz_convert(None) if idx.tz is not None else idx


def _hour_of_day(ts):
    """Repeats every day; one interval of shift is an error at every slot."""
    idx = _naive_utc(ts)
    return (idx.hour + idx.minute / 60.0).to_numpy(dtype=float)


def _daily_sine(ts):
    """Repeats every day and changes slowly: a shift of one interval is a
    small error, a shift of hours is a large one. Never below 15."""
    return LEVEL + AMPLITUDE * np.sin(2 * np.pi * _hour_of_day(ts) / 24.0)


def _elapsed_hours(ts):
    """Rises by 1 per hour, so a value says when it was measured and the MAE
    of a look-back forecast is its look-back in hours."""
    return ((_naive_utc(ts) - LINE_START) / pd.Timedelta(hours=1)).to_numpy(dtype=float)


# ---- harness (after test_rolling_std_parity.py / test_covariate_coverage.py) ----

def _recorder_rows(value, interval, days):
    ts = pd.date_range(NOW - timedelta(days=days), NOW + timedelta(days=1),
                       freq=f"{interval}min", tz="UTC")
    return [{"last_changed": t.isoformat(), "state": f"{v:.6f}"}
            for t, v in zip(ts, value(ts))]


class _StubHA:
    def __init__(self, rows_by_entity):
        self.rows_by_entity = rows_by_entity

    async def get_history(self, entity_id, start, end, include_attributes=False):
        s, e = pd.Timestamp(start), pd.Timestamp(end)
        s = s.tz_localize("UTC") if s.tzinfo is None else s
        e = e.tz_localize("UTC") if e.tzinfo is None else e
        return [r for r in self.rows_by_entity.get(entity_id, [])
                if s <= pd.Timestamp(r["last_changed"]) <= e]

    async def get_state(self, entity_id, default=None, attribute=None):
        return default


def _registry(names):
    reg = ModelRegistry()
    for name in dict.fromkeys([*names, "seasonal_naive"]):
        module, cls = BACKENDS[name]
        reg.register(name, getattr(
            importlib.import_module(f"ml_forecast_lab.models.{module}"), cls))
    return reg


def _make_app(tmp_path, monkeypatch, value, *, models, interval=30, days=14,
              horizon=48, **exp_kw):
    """An app whose target is ``value``, reported once per interval up to
    ``NOW``. ``max_age`` is far out so pruning never reaches a fixed date."""
    exp = ExperimentCfg(
        name="exp", target_entity="sensor.load", days_history=days,
        interval_minutes=interval, future_periods=horizon,
        models_enabled=list(models), production_model=models[0],
        outlier_method="off", max_age=36500, **exp_kw,
    )
    app = MLForecastLabApp()
    app.history_db = HistoryDB(str(tmp_path / "h.db"))
    app.history_db.ensure_benchmark_table()
    app.ha_interface = _StubHA(
        {exp.target_entity: _recorder_rows(value, interval, days + 1)})
    app._site_location = (52.0, 0.0)
    app.config = AppConfig(experiments=[exp])
    app.covariate_resolver = CovariateResolver(
        app.ha_interface, history_db=app.history_db,
        retention_provider=app._retention_days_for_table)
    app.model_registry = _registry(models)

    async def _noop(*a, **kw):
        return True

    monkeypatch.setattr(app, "_publish_forecast_sensors", _noop)
    monkeypatch.setattr(app, "_publish_lifecycle_sensor", _noop)
    monkeypatch.setattr(app, "_persist_cached_model", lambda *a, **kw: None)
    orig_fetch = MLForecastLabApp._fetch_and_preprocess

    async def _fetch_at(self, cfg, now=None, **kw):
        return await orig_fetch(self, cfg, now=now or NOW, **kw)

    monkeypatch.setattr(MLForecastLabApp, "_fetch_and_preprocess", _fetch_at)
    return app, exp


def _live_forecast(app, exp, hours_after_retrain=0.0):
    """Retrain at ``NOW``, then forecast later on from the cached model.

    A forecast that was not produced raises RuntimeError, never an
    AssertionError, so it cannot pass for one of the failures pinned here."""
    asyncio.run(app._retrain_and_cache(exp))
    later = NOW + timedelta(hours=hours_after_retrain)
    res = asyncio.run(app._compute_cached_forecast(
        app._cached_models[exp.name], now=later))
    if res.status != "ok" or res.fetch_error or res.last_ts != _naive_utc([later])[0]:
        raise RuntimeError(f"no live forecast: {res}")
    return pd.Series(np.asarray(res.y_pred, dtype=float), index=res.ds_future)


def _live_mae(app, exp, value, **kw):
    forecast = _live_forecast(app, exp, **kw)
    return float(np.abs(forecast.to_numpy() - value(forecast.index)).mean())


def _benchmark(app, exp):
    """Run the benchmark; return the result the Results tab renders."""
    app.web_app = SimpleNamespace(state=SimpleNamespace(appstate=AppState()))
    asyncio.run(app._run_benchmark(exp))
    result = app.web_app.state.appstate.benchmark_results[exp.name]
    if result.status != "completed" or result.did_not_complete:
        raise RuntimeError(f"benchmark did not complete: {result.did_not_complete}")
    return result


def _leaderboard_mae(result):
    return {m.name: m.mae.mean for m in result.models}


# ---- one seasonal period back is exactly one period back ----

class TestLookBackIsOnePeriod:
    """``y[t + h] = y[t + h - period]`` has no error on a series that repeats
    every period. ``seasonal_profile`` reads the time of day instead and is
    the control: the same pipeline, scored on the same timestamps."""

    @pytest.fixture(scope="class")
    def leaderboard(self, tmp_path_factory):
        with pytest.MonkeyPatch.context() as mp:
            # 16 days over three folds: even the first one trains on enough
            # rows for a window of a full day.
            app, exp = _make_app(
                tmp_path_factory.mktemp("periodic"), mp, _hour_of_day,
                models=["seasonal_profile", "daily_profile"], days=16,
                horizon=4, cv_folds=3)
            return _leaderboard_mae(_benchmark(app, exp))

    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "the look-back is one interval short of the seasonal period, so the "
        "forecast repeats yesterday one interval early"))
    @pytest.mark.parametrize("model", ["seasonal_naive", "daily_profile"])
    def test_live_forecast_repeats_yesterday(self, tmp_path, monkeypatch, model):
        app, exp = _make_app(tmp_path, monkeypatch, _hour_of_day,
                             models=[model], horizon=96)
        forecast = _live_forecast(app, exp)
        error = forecast.to_numpy() - _hour_of_day(forecast.index)
        assert np.abs(error).max() < 0.1, (
            f"{model} is off by {error[0]:+.2f} h at the first step and "
            f"{error[50]:+.2f} h on the second day of a series that repeats "
            f"exactly every day")

    def test_control_time_of_day_profile_is_exact(self, tmp_path, monkeypatch):
        app, exp = _make_app(tmp_path, monkeypatch, _hour_of_day,
                             models=["seasonal_profile"], horizon=96)
        forecast = _live_forecast(app, exp)
        error = forecast.to_numpy() - _hour_of_day(forecast.index)
        assert np.abs(error).max() < 0.1

    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "the look-back is one interval short of the seasonal period, so the "
        "benchmark charges the seasonal baselines for a one-interval shift"))
    @pytest.mark.parametrize("model", ["seasonal_naive", "daily_profile"])
    def test_benchmark_error_is_zero(self, leaderboard, model):
        assert leaderboard[model] < 0.1, (
            f"{model} scored MAE {leaderboard[model]:.2f} h on a series that "
            f"repeats exactly every day")

    def test_control_benchmark_error_of_time_of_day_profile(self, leaderboard):
        assert leaderboard["seasonal_profile"] < 0.1


# ---- classical backends are fitted on measured values ----

class _Persistence:
    """Stand-in for a statsforecast model: repeats the last value of the
    history it is given, and records that history."""

    calls: list = []

    def __init__(self, season_length=1, **kwargs):
        self.season_length = season_length

    def forecast(self, y, h, **kwargs):
        type(self).calls.append((np.asarray(y, dtype=float).copy(), h))
        return {"mean": np.full(h, float(y[-1]))}


@needs_statsforecast
class TestClassicalBackendsReadMeasuredHistory:
    """An extended window ends in a block of future rows whose target is a
    zero placeholder. ``_daily_sine`` never goes below 15."""

    @pytest.fixture
    def persistence(self, monkeypatch):
        from ml_forecast_lab.models import statsforecast_backend as backend
        for name in ("AutoARIMA", "AutoETS", "AutoTheta"):
            monkeypatch.setattr(backend, name, _Persistence)
        monkeypatch.setattr(_Persistence, "calls", [])
        return _Persistence

    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "the model is fitted on the zero-filled future block of the window "
        "instead of on history that ends at the last measured value"))
    @pytest.mark.parametrize("model", ["arima", "ets", "theta"])
    def test_live_history_ends_at_the_last_measurement(
        self, tmp_path, monkeypatch, persistence, model,
    ):
        # 24 steps ahead, so the 48-step compile warm-up in fit() is told apart.
        app, exp = _make_app(tmp_path, monkeypatch, _daily_sine,
                             models=[model], horizon=24)
        _live_forecast(app, exp)
        history = [y for y, h in persistence.calls if h == 24][-1]
        recent = pd.date_range(end=NOW, periods=24, freq="30min")
        np.testing.assert_allclose(
            history[-24:], _daily_sine(recent), atol=0.01,
            err_msg=f"{model} was not fitted on the most recent 12 h of data")

    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "every fold fits the model on zero placeholders, so it is ranked on "
        "forecasts that start from zero"))
    def test_benchmark_scores_the_model_on_measured_history(
        self, tmp_path, monkeypatch, persistence,
    ):
        app, exp = _make_app(tmp_path, monkeypatch, _daily_sine,
                             models=["arima", "ets", "theta"], horizon=4,
                             cv_folds=2)
        mae = _leaderboard_mae(_benchmark(app, exp))
        worst = max(mae[m] for m in ("arima", "ets", "theta"))
        assert worst < MEAN_FORECAST_MAE, (
            f"repeating the last measured value scored MAE {worst:.1f}; "
            f"forecasting the average scores {MEAN_FORECAST_MAE:.1f}")

    # AutoTheta takes about 30 s to compile, so the library is not run for it.
    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "the published forecast continues a run of zero placeholders instead "
        "of the measured daily cycle"))
    @pytest.mark.filterwarnings("ignore::UserWarning")
    @pytest.mark.parametrize("model", ["arima", "ets"])
    def test_live_forecast_follows_a_clean_daily_cycle(
        self, tmp_path, monkeypatch, model,
    ):
        app, exp = _make_app(tmp_path, monkeypatch, _daily_sine, models=[model])
        mae = _live_mae(app, exp, _daily_sine)
        assert mae < MEAN_FORECAST_MAE, (
            f"{model}: MAE {mae:.1f} on a noise-free cycle between 15 and 25; "
            f"forecasting the average scores {MEAN_FORECAST_MAE:.1f}")

    @pytest.mark.filterwarnings("ignore::UserWarning")
    @pytest.mark.parametrize("model", ["arima", "ets"])
    def test_control_windows_without_a_future_block(self, model):
        """The same backend and data, on windows that hold only the past."""
        idx = pd.date_range(end=NOW.replace(tzinfo=None), periods=14 * 48, freq="30min")
        df = pd.DataFrame({"target": _daily_sine(idx)}, index=idx)
        X, y, _ = create_sliding_windows(
            df, "target", window_size=48, horizon_steps=list(range(1, 49)))
        m = _registry([model]).create(model)
        m.fit(X.reshape(len(X), -1), y)
        forecast = m.predict_sequence(X[-1:])[0]
        assert np.abs(forecast - y[-1]).mean() < MEAN_FORECAST_MAE


# ---- "vs Seasonal Naive" is the same time yesterday ----

class TestSeasonalNaiveReferenceIsYesterday:
    """On a line rising by 1 per hour the reference MAE is its look-back in
    hours: 24, give or take one interval of alignment."""

    def _reference_mae(self, tmp_path, monkeypatch, **kw):
        app, exp = _make_app(tmp_path, monkeypatch, _elapsed_hours,
                             models=["daily_profile"], **kw)
        result = _benchmark(app, exp)
        assert result.naive_baseline_was_enabled is False
        return result.naive_baseline_mae

    def _assert_one_day(self, mae):
        assert mae == pytest.approx(24.0, abs=1.5), (
            f"the Seasonal Naive reference repeats values {mae:.1f} h old on "
            f"average, not 24 h")

    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "the seasonal period is 48 steps whatever interval_minutes is, so the "
        "reference looks back 12 h at 15 minutes and 48 h at 60 minutes"))
    @pytest.mark.parametrize("interval, days", [(15, 7), (60, 21)])
    def test_reference_at_other_intervals(self, tmp_path, monkeypatch, interval, days):
        self._assert_one_day(self._reference_mae(
            tmp_path, monkeypatch, interval=interval, days=days,
            horizon=4, cv_folds=2))

    def test_control_reference_at_30_minutes(self, tmp_path, monkeypatch):
        self._assert_one_day(self._reference_mae(
            tmp_path, monkeypatch, interval=30, days=14, horizon=4, cv_folds=2))

    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "with a period longer than the input window every row of a fold gets "
        "the same value from the tail stored at fit time"))
    def test_reference_with_the_period_set_to_a_day_at_15_minutes(
        self, tmp_path, monkeypatch,
    ):
        self._assert_one_day(self._reference_mae(
            tmp_path, monkeypatch, interval=15, days=7, horizon=4, cv_folds=2,
            model_params={"seasonal_naive": {"seasonal_period": 96}}))

    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "the first fold of a default 14-day experiment has a window shorter "
        "than a day, so its reference is one stored value for every row"))
    def test_reference_on_a_default_experiment(self, tmp_path, monkeypatch):
        self._assert_one_day(self._reference_mae(tmp_path, monkeypatch))

    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "the seasonal period is 48 steps whatever interval_minutes is, so the "
        "live forecast at 15 minutes repeats the opposite time of day"))
    @pytest.mark.parametrize("model", ["seasonal_naive", "daily_profile"])
    def test_live_forecast_at_15_minutes(self, tmp_path, monkeypatch, model):
        app, exp = _make_app(tmp_path, monkeypatch, _daily_sine, models=[model],
                             interval=15, days=7, horizon=96)
        mae = _live_mae(app, exp, _daily_sine)
        assert mae < 1.0, (
            f"{model}: MAE {mae:.2f} on a cycle of amplitude {AMPLITUDE:.0f} that "
            f"repeats exactly every day; one interval of shift costs 0.2")


# ---- history joined to the live window is contiguous with it ----

class _FakeChronos:
    """Stands in for the pretrained pipeline; keeps the contexts it is sent."""

    def __init__(self, contexts):
        self.contexts = contexts

    def predict_quantiles(self, tensors, prediction_length, quantile_levels):
        import torch
        self.contexts.extend(np.asarray(t, dtype=float) for t in tensors)
        mean = torch.stack([t[-1].repeat(prediction_length) for t in tensors])
        return mean.unsqueeze(-1).repeat(1, 1, len(quantile_levels)), mean


class _FakeTTM:
    """Stands in for the pretrained checkpoint; keeps the contexts it is sent."""

    def __init__(self, contexts):
        self.contexts = contexts

    def __call__(self, past_values):
        self.contexts.extend(np.asarray(past_values[:, :, 0], dtype=float))
        return SimpleNamespace(prediction_outputs=past_values[:, -1:, :].repeat(1, 96, 1))


def _hour_jumps(context, interval_hours):
    """Steps of an ``_elapsed_hours`` context that are not one interval long.
    Leading repeats are padding up to a checkpoint's fixed input length."""
    steps = np.diff(context)
    moved = np.flatnonzero(np.abs(steps) > 1e-6)
    steps = steps[moved[0]:] if len(moved) else steps
    return steps[np.abs(steps - interval_hours) > 1e-3]


class TestStoredTailIsContiguousWithTheWindow:
    """The history a backend conditions on is an unbroken run of the grid that
    ends at the forecast origin, however long ago the model was fitted. On
    ``_elapsed_hours`` at 30 minutes that is a step of 0.5 throughout."""

    @pytest.fixture
    def contexts(self, monkeypatch):
        from ml_forecast_lab.models.chronos_bolt_backend import ChronosBoltModel
        from ml_forecast_lab.models.ttm_backend import TTMModel
        seen: list = []
        monkeypatch.setattr(ChronosBoltModel, "_load_pipeline",
                            classmethod(lambda cls, *a, **k: _FakeChronos(seen)))
        monkeypatch.setattr(TTMModel, "_load_model",
                            classmethod(lambda cls, *a, **k: _FakeTTM(seen)))
        return seen

    def _live_jumps(self, tmp_path, monkeypatch, contexts, model, hours):
        app, exp = _make_app(tmp_path, monkeypatch, _elapsed_hours, models=[model])
        _live_forecast(app, exp, hours_after_retrain=hours)
        issued = _elapsed_hours([NOW + timedelta(hours=hours)])[0]
        if contexts[-1][-1] != pytest.approx(issued):
            raise RuntimeError("the last context does not end at the forecast origin")
        return _hour_jumps(contexts[-1], 0.5)

    @needs_foundation
    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "the tail stored at the last retrain is joined to a live window that "
        "has moved on, leaving a hole in the context"))
    @pytest.mark.parametrize("model", ["chronos_bolt", "ttm"])
    def test_live_context_hours_after_a_retrain(
        self, tmp_path, monkeypatch, contexts, model,
    ):
        jumps = self._live_jumps(tmp_path, monkeypatch, contexts, model, hours=7)
        assert len(jumps) == 0, (
            f"{model}: consecutive context values are {jumps} h apart, not 0.5 h")

    @needs_foundation
    @pytest.mark.parametrize("model", ["chronos_bolt", "ttm"])
    def test_control_live_context_where_the_tail_happens_to_meet_the_window(
        self, tmp_path, monkeypatch, contexts, model,
    ):
        """One interval after a retrain with a 48-step horizon, the stored
        tail ends exactly where the 48-row window begins."""
        jumps = self._live_jumps(tmp_path, monkeypatch, contexts, model, hours=0.5)
        assert len(jumps) == 0

    @needs_foundation
    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "each fold joins the tail of its training rows to every test window, "
        "so the context has a hole that grows through the fold"))
    def test_benchmark_contexts(self, tmp_path, monkeypatch, contexts):
        app, exp = _make_app(tmp_path, monkeypatch, _elapsed_hours,
                             models=["chronos_bolt", "ttm"], horizon=4, cv_folds=2)
        _benchmark(app, exp)
        # The last two days belong to the last test fold and are never trained on.
        recent = _elapsed_hours([NOW - timedelta(days=2)])[0]
        scored = [c for c in contexts if c[-1] > recent]
        if not scored:
            raise RuntimeError("no forecast was issued in the last two days")
        broken = sum(len(_hour_jumps(c, 0.5)) > 0 for c in scored)
        assert broken == 0, (
            f"{broken} of {len(scored)} contexts are not a contiguous run")

    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "with a period longer than the input window the forecast is read from "
        "the tail stored at the last retrain, at the wrong time of day"))
    @pytest.mark.parametrize("model", ["seasonal_naive", "daily_profile"])
    def test_live_look_back_beyond_the_window(self, tmp_path, monkeypatch, model):
        app, exp = _make_app(
            tmp_path, monkeypatch, _daily_sine, models=[model], interval=15,
            days=7, horizon=96, model_params={model: {"seasonal_period": 96}})
        mae = _live_mae(app, exp, _daily_sine, hours_after_retrain=7)
        assert mae < 1.0, (
            f"{model}: MAE {mae:.2f} seven hours after a retrain on a cycle that "
            f"repeats exactly every day; one interval of shift costs 0.2")

    @pytest.mark.parametrize("model", ["seasonal_naive", "daily_profile"])
    def test_control_live_look_back_within_the_window(self, tmp_path, monkeypatch, model):
        app, exp = _make_app(tmp_path, monkeypatch, _daily_sine, models=[model])
        assert _live_mae(app, exp, _daily_sine, hours_after_retrain=7) < 1.0
