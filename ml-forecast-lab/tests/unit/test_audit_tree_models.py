"""Tree backends: independence from the sensor's unit, and honest scoring.

Written against v2.59.0. Each strict xfail below states a property the app
does not yet hold; it starts failing the suite as soon as the property does
hold, and the marker is then removed.

1. **The default loss works at one scale only.** ``loss_fn: huber`` is mapped
   to each library's native Huber objective with its threshold left at about
   one target unit, and the target is not standardised first. Around 1 (kW)
   the objective is close to squared error; for a sensor in watts or degrees
   every residual is far past the threshold, so LightGBM publishes a nearly
   flat line, CatBoost stops far below the level and XGBoost's starting value
   overshoots by orders of magnitude and never moves.
2. **Two regularisers are absolute.** LightGBM's early-stopping margin
   (0.001) and the L1 penalty (0.5, XGBoost too) are in target units, so a
   sensor with small readings (water in m³ per half hour) is published as a
   constant.
3. **Cross-validation forgets the history before each fold.** The daily lags
   and rolling statistics of a test fold are recomputed from the fold's own
   rows, and what cannot be computed there becomes 0.0, although every one of
   those readings had been measured when the forecast would have been issued.
4. **The benchmark reads ahead in ``role: lagged`` covariates.** Such a
   covariate has no forecast: when the app publishes, its last reading is
   held over the horizon. The benchmark feeds tree backends its measured
   value for the very interval being predicted, one step ahead and at every
   step of the horizon.
"""
from __future__ import annotations

import asyncio
import importlib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from ml_forecast_lab.config import AppConfig, CovariateCfg, ExperimentCfg
from ml_forecast_lab.covariates import CovariateResolver
from ml_forecast_lab.db import HistoryDB
from ml_forecast_lab.main import MLForecastLabApp
from ml_forecast_lab.models.base import ForecastModel
from ml_forecast_lab.models.registry import ModelRegistry
from ml_forecast_lab.web.app import AppState

pytest.importorskip("lightgbm")
pytest.importorskip("xgboost")
pytest.importorskip("catboost")

NOW = datetime(2026, 3, 16, 0, 0, tzinfo=timezone.utc)
INTERVAL = 30
STEPS_PER_DAY = 48

_BACKENDS = {
    "lightgbm": ("lightgbm_backend", "LightGBMModel"),
    "xgboost": ("xgboost_backend", "XGBoostModel"),
    "catboost": ("catboost_backend", "CatBoostModel"),
    "seasonal_naive": ("seasonal_naive_backend", "SeasonalNaiveModel"),
}
# CatBoost is the slow one. The properties below hold for any number of
# rounds, so it gets fewer than its default.
_OVERRIDES = {"catboost": {"n_estimators": 60}}


# ---------------------------------------------------------------------
# Harness (from test_missingness_masking.py / test_production_tree_loss.py)
# ---------------------------------------------------------------------

class _StubHA:
    def __init__(self, rows_by_entity):
        self.rows_by_entity = rows_by_entity

    async def get_history(self, entity_id, start, end, include_attributes=False):
        s, e = pd.Timestamp(start), pd.Timestamp(end)
        s = s.tz_localize("UTC") if s.tzinfo is None else s
        e = e.tz_localize("UTC") if e.tzinfo is None else e
        return [
            r for r in self.rows_by_entity.get(entity_id, [])
            if s <= pd.Timestamp(r["last_changed"]) <= e
        ]

    async def get_state(self, entity_id, default=None, attribute=None):
        return default


def _recorder_rows(series: pd.Series):
    # Full precision, so a change of unit changes nothing but the unit.
    return [
        {"last_changed": ts.isoformat(), "state": repr(float(v))}
        for ts, v in series.items()
    ]


def _index(days: int = 15) -> pd.DatetimeIndex:
    return pd.date_range(
        NOW - timedelta(days=days), NOW, freq=f"{INTERVAL}min",
        tz="UTC", inclusive="left",
    )


def _hours(index: pd.DatetimeIndex) -> np.ndarray:
    return np.asarray(index.hour + index.minute / 60.0, dtype=float)


def _registry(**extra) -> ModelRegistry:
    reg = ModelRegistry()
    for name, (module, cls_name) in _BACKENDS.items():
        mod = importlib.import_module(f"ml_forecast_lab.models.{module}")
        reg.register(name, getattr(mod, cls_name))
    for name, cls in extra.items():
        reg.register(name, cls)
    return reg


def _make_app(tmp_path, exp, history, **extra_backends) -> MLForecastLabApp:
    """The real app on synthetic history, with the clock held at ``NOW``."""
    app = MLForecastLabApp()
    app.history_db = HistoryDB(str(tmp_path / "h.db"))
    app.history_db.ensure_benchmark_table()
    app.ha_interface = _StubHA(
        {entity: _recorder_rows(s) for entity, s in history.items()}
    )
    app._site_location = (53.35, -6.26)
    app.config = AppConfig(experiments=[exp], model_overrides=_OVERRIDES)
    app.covariate_resolver = CovariateResolver(app.ha_interface, history_db=None)
    app.model_registry = _registry(**extra_backends)

    async def _noop(*a, **k):
        return True

    app._publish_forecast_sensors = _noop
    app._publish_lifecycle_sensor = _noop
    app._forecast_with_cached = _noop
    app._persist_cached_model = lambda *a, **k: None

    fetch = app._fetch_and_preprocess

    async def _fetch_at_now(exp_cfg, now=None, **kw):
        return await fetch(exp_cfg, now=NOW, **kw)

    app._fetch_and_preprocess = _fetch_at_now
    return app


def _run(coro):
    """``asyncio.run`` with LightGBM and XGBoost held to one thread.

    A frame here is a few hundred rows, so more threads buy nothing, and on
    a busy machine they spend several times longer waiting for each other
    than one thread needs. The OpenMP setting belongs to the thread that
    makes it, hence the initializer for the app's executor.
    """
    def _one_thread():
        threadpool_limits(limits=1, user_api="openmp")

    async def _main(pool):
        asyncio.get_running_loop().set_default_executor(pool)
        return await coro

    with threadpool_limits(limits=1, user_api="openmp"):
        with ThreadPoolExecutor(1, initializer=_one_thread) as pool:
            return asyncio.run(_main(pool))


def _published(tmp_path, backend: str, target: pd.Series, **exp_kw) -> np.ndarray:
    """The day-ahead forecast the app publishes for ``target``: a production
    retrain followed by a forecast tick."""
    exp = ExperimentCfg(
        name="tree_unit_check", target_entity="sensor.target",
        mode="production", interval_minutes=INTERVAL,
        future_periods=STEPS_PER_DAY, days_history=14,
        models_enabled=[backend], production_model=backend,
        max_age=36500, **exp_kw,
    )
    app = _make_app(tmp_path, exp, {"sensor.target": target})
    _run(app._retrain_and_cache(exp))
    result = _run(
        app._compute_cached_forecast(app._cached_models[exp.name], now=NOW)
    )
    # Not an assert: an xfail must never be satisfied by a broken setup.
    if result.status != "ok":
        raise RuntimeError(f"no forecast was published: {result.status}")
    return np.asarray(result.y_pred, dtype=float)


def _benchmark(tmp_path, backends, history, covariates=(), cv_folds=3,
               **extra_backends):
    """Run the app's benchmark and return the result the Results tab shows."""
    exp = ExperimentCfg(
        name="tree_scoring_check", target_entity="sensor.target",
        interval_minutes=INTERVAL, future_periods=12, days_history=14,
        models_enabled=list(backends), covariates=list(covariates),
        cv_folds=cv_folds, max_age=36500,
    )
    app = _make_app(tmp_path, exp, history, **extra_backends)
    app.web_app = SimpleNamespace(state=SimpleNamespace(appstate=AppState()))
    ran = _run(app._run_benchmark(exp))
    result = app.web_app.state.appstate.benchmark_results[exp.name]
    if not ran or result.status != "completed" or result.did_not_complete:
        raise RuntimeError(f"the benchmark did not complete: {result.status}")
    return result


def _one_step_mae(result, name: str) -> float:
    return next(m.mae.mean for m in result.models if m.name == name)


def _horizon_row(result, name: str) -> dict:
    return next(r for r in result.published_scores if r["name"] == name)


# ---------------------------------------------------------------------
# The unit a sensor reports in
# ---------------------------------------------------------------------

def _household_load_kw(seed: int = 0) -> pd.Series:
    """Morning and evening peaks on a small background, mean ~0.42 kW."""
    index = _index()
    h = _hours(index)
    rng = np.random.default_rng(seed)
    profile = (
        0.25 + 0.35 * np.exp(-(((h - 8) / 1.5) ** 2))
        + 0.80 * np.exp(-(((h - 19) / 2.2) ** 2))
    )
    level = np.zeros(len(index))
    for i in range(1, len(index)):
        level[i] = 0.6 * level[i - 1] + rng.normal(0.0, 0.12)
    return pd.Series(profile * np.exp(level), index=index)


def _water_use_litres() -> pd.Series:
    """The same shape as a household's water use, ~2 litres per interval."""
    return _household_load_kw() * 5.0


def _room_temperature_c(seed: int = 1) -> pd.Series:
    index = _index()
    rng = np.random.default_rng(seed)
    wave = 2.0 * np.sin(2 * np.pi * (_hours(index) - 9) / 24)
    return pd.Series(20.0 + wave + rng.normal(0.0, 0.3, len(index)), index=index)


# Largest difference between the forecasts of one series reported in two
# units, as a share of the series' own standard deviation. A forecast that
# has lost its daily shape is about 0.75 away from one that has kept it.
UNIT_TOLERANCE = 0.35


def _unit_gap(tmp_path, backend, series, factor, **exp_kw) -> float:
    """Mean difference between the forecast of ``series`` and the forecast of
    the same readings in a unit ``factor`` times smaller, converted back, in
    standard deviations of ``series``."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    base = _published(tmp_path / "a", backend, series, **exp_kw)
    other = _published(tmp_path / "b", backend, series * factor, **exp_kw)
    return float(np.mean(np.abs(other / factor - base)) / series.std())


class TestDefaultLossAtAnyScale:
    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "The default loss treats an error of about one target unit as an "
        "outlier, so a tree model's forecast of the same load is flat, far "
        "too low or far too high in W but not in kW."
    ))
    @pytest.mark.parametrize("backend", ["lightgbm", "xgboost", "catboost"])
    def test_forecast_is_the_same_in_watts_and_kilowatts(self, tmp_path, backend):
        gap = _unit_gap(tmp_path, backend, _household_load_kw(), 1000.0)
        assert gap < UNIT_TOLERANCE, (
            f"{backend}: the W forecast is {gap:.3g} standard deviations "
            f"away from the kW forecast of the same readings"
        )

    def test_squared_error_agrees_between_watts_and_kilowatts(self, tmp_path):
        """Same check, with the loss whose gradient has no threshold."""
        gap = _unit_gap(
            tmp_path, "lightgbm", _household_load_kw(), 1000.0, loss_fn="mse",
        )
        assert gap < UNIT_TOLERANCE

    @pytest.mark.parametrize("backend", [
        # Two degrees either side of the mean is within what LightGBM's
        # capped steps can cover, and it starts from the training mean.
        "lightgbm",
        *(pytest.param(b, marks=pytest.mark.xfail(
            strict=True, raises=AssertionError, reason=(
                "The default loss makes this backend publish a room "
                "temperature the sensor has never been near."
            ),
        )) for b in ("xgboost", "catboost")),
    ])
    def test_room_temperature_forecast_stays_near_the_readings(self, tmp_path, backend):
        """A sensor that moves between about 17 and 23 °C, on defaults."""
        temp = _room_temperature_c()
        forecast = _published(tmp_path, backend, temp)
        coldest, warmest = float(temp.min()), float(temp.max())
        low, high = float(forecast.min()), float(forecast.max())
        margin = float(temp.std())
        assert coldest - margin <= low and high <= warmest + margin, (
            f"{backend}: forecast {low:.1f} to {high:.1f} for readings of "
            f"{coldest:.1f} to {warmest:.1f}"
        )


class TestRegularisationAtAnyScale:
    """About 2 litres, 0.002 m³, of water per half hour. Squared error is
    configured, so only the regularisers can depend on the unit."""

    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "The L1 penalty, and LightGBM's early-stopping margin, are fixed in "
        "target units, so a sensor with small readings is forecast as a "
        "constant."
    ))
    @pytest.mark.parametrize("backend", ["lightgbm", "xgboost"])
    def test_forecast_is_the_same_in_litres_and_cubic_metres(self, tmp_path, backend):
        gap = _unit_gap(
            tmp_path, backend, _water_use_litres(), 1e-3, loss_fn="mse",
        )
        assert gap < UNIT_TOLERANCE, (
            f"{backend}: the m³ forecast is {gap:.3g} standard deviations "
            f"away from the forecast of the same readings in litres"
        )

    def test_backend_without_absolute_regularisers_agrees(self, tmp_path):
        """CatBoost has neither an L1 penalty nor a stopping margin."""
        gap = _unit_gap(
            tmp_path, "catboost", _water_use_litres(), 1e-3, loss_fn="mse",
        )
        assert gap < UNIT_TOLERANCE


# ---------------------------------------------------------------------
# What a benchmark fold is allowed to know: all of the past...
# ---------------------------------------------------------------------

class _SameTimeYesterday(ForecastModel):
    """Repeats the reading from 24 hours earlier, read from its lag feature.

    Its error is known in advance, whatever it was trained on: the change
    from one day to the next. Keeps the matrices it is asked to predict
    other than the one it was fitted on.
    """

    is_neural = False
    unseen: list = []

    @property
    def name(self) -> str:
        return "same_time_yesterday"

    def fit(self, X_train, y_train, **kwargs):
        self._names = list(kwargs["feature_names"])
        self._X_fit = X_train
        self._is_fitted = True
        return {}

    def predict(self, X):
        if len(X) > 1 and not np.array_equal(X, self._X_fit):
            type(self).unseen.append(pd.DataFrame(X, columns=self._names))
        return np.asarray(
            X[:, self._names.index(f"y_lag_{STEPS_PER_DAY}")], dtype=np.float32,
        )

    def get_params(self):
        return {}

    def set_params(self, **kwargs):
        pass

    def save(self, path):
        pass

    def load(self, path):
        pass


class TestFoldsKeepTheHistoryBeforeThem:
    @pytest.fixture(scope="class")
    def run(self, tmp_path_factory):
        temp = _room_temperature_c()
        _SameTimeYesterday.unseen = []
        result = _benchmark(
            tmp_path_factory.mktemp("folds"), ["same_time_yesterday"],
            {"sensor.target": temp}, same_time_yesterday=_SameTimeYesterday,
        )
        return SimpleNamespace(
            result=result, target=temp, unseen=list(_SameTimeYesterday.unseen),
            day_to_day=float(temp.diff(STEPS_PER_DAY).abs().mean()),
        )

    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "The daily lag is 0.0 for the first day of every test fold, so a "
        "tree backend is scored on inputs it never gets when it publishes."
    ))
    def test_repeating_yesterday_scores_the_day_to_day_change(self, run):
        mae = _one_step_mae(run.result, "same_time_yesterday")
        limit = 1.5 * run.day_to_day
        assert mae < limit, (
            f"repeating the reading 24 h earlier misses by "
            f"{run.day_to_day:.2f} °C on average; the benchmark says {mae:.2f}"
        )

    def test_full_horizon_score_is_the_day_to_day_change(self, run):
        """The same model on the same folds, scored on the forecast issued
        from the whole measured history."""
        mae = _horizon_row(run.result, "same_time_yesterday")["mae"]
        limit = 1.5 * run.day_to_day
        assert mae < limit

    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "Daily lags and rolling statistics that reach back before a test "
        "fold are fed to tree backends as 0.0 instead of the measured value."
    ))
    def test_lags_and_rolling_levels_are_values_the_sensor_had(self, run):
        """A lag is a past reading, and a rolling mean or maximum lies
        between past readings, so neither can leave the sensor's range."""
        lo = float(run.target.min()) - 1e-3
        hi = float(run.target.max()) + 1e-3
        X = pd.concat(run.unseen, ignore_index=True)
        cols = [
            c for c in X.columns
            if c.startswith(("y_lag_", "y_rolling_mean_", "y_rolling_max_"))
        ]
        outside = {
            c: round(float((~X[c].between(lo, hi)).mean()), 2) for c in cols
        }
        outside = {c: share for c, share in outside.items() if share > 0}
        assert not outside, (
            f"share of predicted rows outside the sensor's range of "
            f"{lo:.1f} to {hi:.1f}: {outside}"
        )


# ---------------------------------------------------------------------
# ... and none of the future
# ---------------------------------------------------------------------

def _load_with_unpredictable_device(seed: int = 2):
    """House load dominated by a device whose power is drawn afresh every
    interval: nothing measured before an interval says anything about it."""
    index = _index()
    rng = np.random.default_rng(seed)
    device = pd.Series(rng.uniform(0.0, 2.0, len(index)), index=index)
    return 0.3 + device + rng.normal(0.0, 0.05, len(index)), device


# With nothing to learn, the best forecast is a constant. The margin covers
# sampling error over the scored folds.
BEST_POSSIBLE = 0.8


class TestLaggedCovariatesAreHistoryOnly:
    @staticmethod
    def _run(tmp_path, covariates):
        load, device = _load_with_unpredictable_device()
        result = _benchmark(
            tmp_path, ["lightgbm"],
            {"sensor.target": load, "sensor.device": device},
            covariates=covariates,
        )
        return SimpleNamespace(
            result=result,
            constant_mae=float((load - load.median()).abs().mean()),
        )

    @pytest.fixture(scope="class")
    def lagged(self, tmp_path_factory):
        return self._run(
            tmp_path_factory.mktemp("lagged"),
            [CovariateCfg(entity="sensor.device", role="lagged")],
        )

    @pytest.fixture(scope="class")
    def without(self, tmp_path_factory):
        return self._run(tmp_path_factory.mktemp("without"), [])

    @staticmethod
    def _check_one_step(run):
        mae = _one_step_mae(run.result, "lightgbm")
        floor = BEST_POSSIBLE * run.constant_mae
        assert mae > floor, (
            f"one-step MAE {mae:.3f} on a load no past reading can predict "
            f"(best possible is about {run.constant_mae:.3f})"
        )

    @staticmethod
    def _check_horizon(run):
        crps = _horizon_row(run.result, "lightgbm")["crps"]
        constant = _horizon_row(run.result, "baseline_mean")["crps"]
        floor = BEST_POSSIBLE * constant
        assert crps > floor, (
            f"published-forecast CRPS {crps:.3f} on a load no past reading "
            f"can predict (a constant scores {constant:.3f})"
        )

    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "The one-step score of a tree backend uses a lagged covariate's "
        "reading from the interval being predicted."
    ))
    def test_one_step_score_does_not_use_the_interval_being_predicted(self, lagged):
        self._check_one_step(lagged)

    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "The published-forecast score of a tree backend uses a lagged "
        "covariate's readings from after the forecast was issued."
    ))
    def test_horizon_score_does_not_use_readings_after_the_issue_time(self, lagged):
        self._check_horizon(lagged)

    def test_without_the_covariate_the_load_scores_as_unpredictable(self, without):
        self._check_one_step(without)
        self._check_horizon(without)
