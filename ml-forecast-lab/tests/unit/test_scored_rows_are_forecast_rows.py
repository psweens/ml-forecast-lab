"""What a tabular backend is given when it is scored (v2.62.0).

A row of a test fold stands for a forecast issued one interval before it,
and a row of the published-forecast evaluation for a step of a forecast
issued at its origin. Two defects gave tabular backends inputs that no such
forecast has, in the benchmark, in tuning and in the covariate analysis.

1. **A fold forgot the readings before it.** Rolling statistics, the
   daily lags and ``y_diff_1`` were rebuilt from the fold's own rows, so
   whatever reached back before the fold was undefined and arrived as 0.0:
   the first day of every fold for ``y_lag_48``, two days for ``y_lag_96``.
   Those readings had been measured. The forecast the app publishes is
   computed from them, and the production retrain fits on them: a test
   fold was scored, and a training fold fitted, on inputs production never
   has.
2. **A covariate without a forecast was read from the predicted interval.**
   A covariate of role ``lagged`` (or ``concurrent``) has no future values.
   The published forecast holds it at its last reading for every step,
   rebuilds its hour interactions from that value and carries its
   missingness flag. The one-step score, the published-forecast score, the
   holdout chart and the covariate analysis read its own row instead: the
   reading from the interval being predicted, or from after the issue time.

The contract now: a scored row of a tabular backend is the row the published
forecast feeds the model for that timestamp, and a training fold's lag and
rolling columns are the ones the production retrain fits. A training row
keeps each covariate's same-row reading, as the retrain's does, and a
covariate whose future is known (role ``future`` / ``both``, pvlib solar
columns) keeps its per-step values.
"""
from __future__ import annotations

import asyncio
import dataclasses
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ml_forecast_lab.benchmark.runner import BenchmarkRunner
from ml_forecast_lab.config import AppConfig, CovariateCfg, ExperimentCfg
from ml_forecast_lab.covariates import CovariateResolver
from ml_forecast_lab.db import HistoryDB
from ml_forecast_lab.features import (
    build_features,
    default_lag_windows,
    fold_features_with_history,
    hold_covariates_at_last_reading,
    rebuild_fold_features,
    recursive_tree_forecast,
)
from ml_forecast_lab.main import (
    MLForecastLabApp,
    _fold_feature_builder,
    _held_covariate_columns,
)
from ml_forecast_lab.models.base import ForecastModel
from ml_forecast_lab.models.registry import ModelRegistry
from ml_forecast_lab.web.app import AppState

NOW = datetime(2026, 3, 16, 0, 0, tzinfo=timezone.utc)
INTERVAL = 30
STEPS_PER_DAY = 48
HORIZON = 12
WINDOWS = default_lag_windows(INTERVAL)
# The columns a fold rebuilds; y_lag_1..12 stay the frame's own.
REBUILT = (
    "y_rolling_", f"y_lag_{STEPS_PER_DAY}", f"y_lag_{2 * STEPS_PER_DAY}", "y_diff_1",
)


# ---------------------------------------------------------------------
# Harness (from test_missingness_masking.py / test_audit_tree_models.py)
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
    return [
        {"last_changed": ts.isoformat(), "state": repr(float(v))}
        for ts, v in series.items()
    ]


def _index(days: int = 20) -> pd.DatetimeIndex:
    return pd.date_range(
        NOW - timedelta(days=days), NOW, freq=f"{INTERVAL}min",
        tz="UTC", inclusive="left",
    )


def _make_app(tmp_path, exp, history, clock=NOW, **backends) -> MLForecastLabApp:
    """The real app on synthetic history, with the clock held at ``clock``."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    app = MLForecastLabApp()
    app.history_db = HistoryDB(str(tmp_path / "h.db"))
    app.history_db.ensure_benchmark_table()
    app.ha_interface = _StubHA(
        {entity: _recorder_rows(s) for entity, s in history.items()}
    )
    app._site_location = (53.35, -6.26)
    app.config = AppConfig(experiments=[exp])
    app.covariate_resolver = CovariateResolver(app.ha_interface, history_db=None)
    app.model_registry = ModelRegistry()
    for name, cls in backends.items():
        app.model_registry.register(name, cls)
    app.web_app = SimpleNamespace(state=SimpleNamespace(appstate=AppState()))

    async def _noop(*a, **k):
        return True

    app._publish_forecast_sensors = _noop
    app._publish_lifecycle_sensor = _noop
    app._forecast_with_cached = _noop
    app._persist_cached_model = lambda *a, **k: None
    app.load_config = _noop

    fetch = app._fetch_and_preprocess

    async def _fetch_at_clock(exp_cfg, now=None, **kw):
        return await fetch(exp_cfg, now=clock, **kw)

    app._fetch_and_preprocess = _fetch_at_clock
    return app


def _experiment(**kw) -> ExperimentCfg:
    params = dict(
        name="scored_rows", target_entity="sensor.target",
        interval_minutes=INTERVAL, future_periods=HORIZON, days_history=14,
        cv_folds=3, max_age=36500,
        # The benchmark and the forecast it is compared with read windows
        # of different length; a clip level taken from the window would
        # differ between them.
        outlier_method="off",
    )
    params.update(kw)
    return ExperimentCfg(**params)


class _Tabular(ForecastModel):
    """A tabular backend that keeps what it is asked to predict.

    ``asked`` holds every matrix other than the one it was fitted on, in
    order: a fold's test matrix, then one row per step of each forecast the
    published-forecast evaluation issues inside that fold.
    """

    is_neural = False
    label = "tabular"
    asked: list = []
    fitted: list = []

    @property
    def name(self) -> str:
        return self.label

    def fit(self, X_train, y_train, **kwargs):
        self._names = list(kwargs["feature_names"])
        self._X_fit = np.asarray(X_train)
        type(self).fitted.append(pd.DataFrame(self._X_fit, columns=self._names))
        self._learn(self._X_fit, np.asarray(y_train, dtype=float))
        self._is_fitted = True
        return {}

    def _learn(self, X, y):
        pass

    def _answer(self, X):
        """The last reading: any fixed function of the row would do."""
        return X[:, self._names.index("y_lag_1")]

    def predict(self, X):
        X = np.asarray(X)
        if not np.array_equal(X, self._X_fit):
            type(self).asked.append(pd.DataFrame(X.copy(), columns=self._names))
        return np.asarray(self._answer(X), dtype=np.float32)

    def get_params(self):
        return {}

    def set_params(self, **kwargs):
        pass

    def save(self, path):
        pass

    def load(self, path):
        pass


class _SameTimeYesterday(_Tabular):
    """Repeats the reading from 24 hours earlier, read from its lag feature:
    its error is the change from one day to the next, whatever it is fed at
    fit time."""

    label = "yesterday"
    asked: list = []
    fitted: list = []

    def _answer(self, X):
        return X[:, self._names.index(f"y_lag_{STEPS_PER_DAY}")]


class _ReadsTheDevice(_Tabular):
    """A straight line through the ``device`` covariate, fitted by least
    squares; the training mean where the frame has no such column."""

    label = "reads_device"
    asked: list = []
    fitted: list = []

    def _learn(self, X, y):
        self._mean = float(np.mean(y))
        self._line = None
        if "device" in self._names:
            x = X[:, self._names.index("device")].astype(float)
            self._line = np.polyfit(x, y, 1)

    def _answer(self, X):
        if self._line is None:
            return np.full(len(X), self._mean)
        return np.polyval(self._line, X[:, self._names.index("device")].astype(float))


@pytest.fixture(autouse=True)
def _fresh_records():
    for cls in (_Tabular, _SameTimeYesterday, _ReadsTheDevice):
        cls.asked = []
        cls.fitted = []


def _stamps(rows: pd.DataFrame) -> pd.DatetimeIndex:
    """The timestamp each row was built for, from its calendar columns."""
    return pd.DatetimeIndex([
        pd.Timestamp(NOW.year, int(m), int(d)) + pd.Timedelta(minutes=INTERVAL * int(s))
        for m, d, s in zip(rows["month"], rows["day_of_month"], rows["slot_of_day"])
    ])


def _room_temperature(seed: int = 1) -> pd.Series:
    index = _index()
    rng = np.random.default_rng(seed)
    hours = np.asarray(index.hour + index.minute / 60.0, dtype=float)
    wave = 2.0 * np.sin(2 * np.pi * (hours - 9) / 24)
    return pd.Series(20.0 + wave + rng.normal(0.0, 0.3, len(index)), index=index)


def _load_with_unpredictable_device(seed: int = 2):
    """House load dominated by a device whose power is drawn afresh every
    interval: nothing measured before an interval says anything about it."""
    index = _index()
    rng = np.random.default_rng(seed)
    device = pd.Series(rng.uniform(0.0, 2.0, len(index)), index=index)
    return 0.3 + device + rng.normal(0.0, 0.05, len(index)), device


LAGGED_DEVICE = [CovariateCfg(entity="sensor.device", role="lagged")]

# With nothing to learn the best forecast is a constant; the margin covers
# sampling error. A line through the device's own-interval reading misses by
# the 0.05 kW of noise, a tenth of that.
BEST_POSSIBLE = 0.8


def _constant_mae(load: pd.Series) -> float:
    return float((load - load.median()).abs().mean())


# ---------------------------------------------------------------------
# 1. The readings before a test fold
# ---------------------------------------------------------------------

def _grid_target(n: int = STEPS_PER_DAY * 12, seed: int = 0) -> pd.Series:
    index = pd.date_range("2026-05-01", periods=n, freq=f"{INTERVAL}min")
    rng = np.random.default_rng(seed)
    base = 20 + 10 * np.sin(np.arange(n) / 12.0)
    return pd.Series(base + rng.normal(0, 0.2, n), index=index)


class TestFoldFeaturesWithHistory:
    def test_gap_free_rows_are_the_frames_own_columns(self):
        """Past the warm-up, the rebuilt columns are what build_features
        gave the frame, which is what the production model is fitted on."""
        y = _grid_target()
        own = build_features(pd.DataFrame({"y": y}), "y", INTERVAL)
        rebuilt = fold_features_with_history(y, INTERVAL, WINDOWS, STEPS_PER_DAY)
        assert sorted(rebuilt.columns) == sorted(
            c for c in own.columns if c.startswith(REBUILT)
        )
        warmup = 2 * STEPS_PER_DAY
        pd.testing.assert_frame_equal(
            rebuilt.iloc[warmup:], own[rebuilt.columns].iloc[warmup:],
            check_exact=True,
        )

    @pytest.mark.parametrize("gaps", [
        [], [(0, 30)], [(200, 212)], [(0, 10), (150, 290), (400, 401)],
    ])
    def test_a_row_reads_nothing_at_or_after_its_own_time(self, gaps):
        """What makes one frame safe to slice for every fold: changing the
        target from row t on leaves rows up to t as they were. Row t - 1 or
        earlier is the last a label can be read from."""
        y = _grid_target()
        for a, b in gaps:
            y.iloc[a:b] = np.nan
        base = fold_features_with_history(y, INTERVAL, WINDOWS, STEPS_PER_DAY)
        first = int(np.flatnonzero(y.notna().to_numpy())[0])
        for t in (first + 1, 120, 211, 300, 420, len(y) - 1):
            later = y.copy()
            later.iloc[t:] = later.iloc[t:] * -3.0 + 1000.0
            moved = fold_features_with_history(later, INTERVAL, WINDOWS, STEPS_PER_DAY)
            pd.testing.assert_frame_equal(
                moved.iloc[first + 1:t + 1], base.iloc[first + 1:t + 1],
                check_exact=True,
            )

    def test_daily_lag_is_24_hours_earlier_across_an_outage(self):
        y = _grid_target()
        y.iloc[300:330] = np.nan
        rebuilt = fold_features_with_history(y, INTERVAL, WINDOWS, STEPS_PER_DAY)
        checked = 0
        for pos in range(2 * STEPS_PER_DAY, len(y)):
            prior = y.iloc[pos - STEPS_PER_DAY]
            if np.isnan(prior):
                continue
            checked += 1
            assert rebuilt[f"y_lag_{STEPS_PER_DAY}"].iloc[pos] == prior
        assert checked > 400


class _Cfg(SimpleNamespace):
    """The fields the fold builder reads off an experiment."""


class TestFoldBuilder:
    @staticmethod
    def _frame():
        y = _grid_target()
        feats = build_features(pd.DataFrame({"y": y}), "y", INTERVAL)
        return y, feats.assign(target=y).iloc[2 * STEPS_PER_DAY:]

    @staticmethod
    def _as_before(df_sub):
        out = rebuild_fold_features(
            df_sub.copy(), "target", INTERVAL, [6, 24, 72], STEPS_PER_DAY,
        )
        cols = [c for c in out.columns if c != "target"]
        return np.nan_to_num(out[cols].values.astype(np.float32), nan=0.0)

    def test_training_fold_is_the_matrix_the_retrain_fits(self):
        """The production retrain fits the frame's own columns. A training
        fold carries the same values, for a fold from the start of the
        frame (its lags reach into the warm-up rows the frame was trimmed
        of) and for one that starts inside it (the sliding-window
        strategy)."""
        y, frame = self._frame()
        build = _fold_feature_builder(y, _Cfg(interval_minutes=INTERVAL), "test")
        cols = [c for c in frame.columns if c != "target"]
        for rows in (slice(0, 200), slice(137, 400)):
            fold = frame.iloc[rows]
            got = build(fold, {}, purpose="train")
            np.testing.assert_array_equal(
                got, fold[cols].to_numpy().astype(np.float32),
            )
            # From its own rows the fold's first day had no yesterday.
            before = pd.DataFrame(self._as_before(fold), columns=cols)
            assert (before[f"y_lag_{STEPS_PER_DAY}"].iloc[:STEPS_PER_DAY] == 0.0).all()

    def test_training_fold_reads_nothing_from_later_rows(self):
        """Changing every reading from a row onwards leaves the columns of
        the rows before it as they were."""
        y, frame = self._frame()
        cut = frame.index[250]
        later = y.copy()
        later.loc[cut:] = later.loc[cut:] * 3.0 + 7.0
        cfg = _Cfg(interval_minutes=INTERVAL)
        fold = frame.iloc[:250]
        np.testing.assert_array_equal(
            _fold_feature_builder(y, cfg, "test")(fold, {}, purpose="train"),
            _fold_feature_builder(later, cfg, "test")(fold, {}, purpose="train"),
        )

    def test_test_fold_reads_the_readings_before_it(self):
        y, frame = self._frame()
        build = _fold_feature_builder(y, _Cfg(interval_minutes=INTERVAL), "test")
        fold = frame.iloc[300:400]
        cols = [c for c in frame.columns if c != "target"]
        got = pd.DataFrame(build(fold, {}, purpose="test"), columns=cols)
        np.testing.assert_array_equal(
            got.to_numpy(), fold[cols].to_numpy().astype(np.float32),
        )
        # And the defect itself: from its own rows the fold starts at 0.0.
        before = pd.DataFrame(self._as_before(fold), columns=cols)
        assert (before[f"y_lag_{STEPS_PER_DAY}"].iloc[:STEPS_PER_DAY] == 0.0).all()
        assert (got[f"y_lag_{STEPS_PER_DAY}"] > 5.0).all()

    def test_test_fold_does_not_gain_a_column(self):
        """A frame too short for the two-day lag has no such column, and a
        test fold does not invent one."""
        y = _grid_target(n=STEPS_PER_DAY + 30)
        feats = build_features(pd.DataFrame({"y": y}), "y", INTERVAL)
        frame = feats.assign(target=y).iloc[STEPS_PER_DAY:]
        assert f"y_lag_{2 * STEPS_PER_DAY}" not in frame.columns
        build = _fold_feature_builder(y, _Cfg(interval_minutes=INTERVAL), "test")
        got = build(frame.iloc[10:], {}, purpose="test")
        assert got.shape == (len(frame) - 10, frame.shape[1] - 1)

    def test_without_timestamps_a_fold_is_rebuilt_from_its_own_rows(self):
        y, frame = self._frame()
        build = _fold_feature_builder(y, _Cfg(interval_minutes=INTERVAL), "test")
        fold = frame.iloc[300:400].reset_index(drop=True)
        np.testing.assert_array_equal(
            build(fold, {}, purpose="test"), self._as_before(fold),
        )


# ---------------------------------------------------------------------
# 2. Covariates without a forecast
# ---------------------------------------------------------------------

def _model_ready_frame(n: int = 300, with_flag: bool = True) -> pd.DataFrame:
    """A resolved frame: a covariate ``device`` with its interactions and
    indicator, and a covariate ``outdoor`` whose future is known."""
    y = _grid_target(n)
    rng = np.random.default_rng(5)
    df = pd.DataFrame({
        "y": y,
        "device": rng.uniform(0.0, 2.0, n),
        "outdoor": rng.normal(8.0, 3.0, n),
    }, index=y.index)
    frame = build_features(df, "y", INTERVAL).assign(
        target=df["y"], device=df["device"], outdoor=df["outdoor"],
    ).iloc[2 * STEPS_PER_DAY:].copy()
    if with_flag:
        flag = np.zeros(len(frame), dtype=np.float32)
        flag[40:44] = 1.0
        frame["device_missing"] = flag
    return frame


class TestHoldAtLastReading:
    HELD = {"device": "device_missing"}

    def test_value_flag_and_interactions_come_from_the_row_before(self):
        frame = _model_ready_frame()
        out = hold_covariates_at_last_reading(frame, self.HELD)
        assert list(out.columns) == list(frame.columns)
        assert out.index.equals(frame.index)
        np.testing.assert_array_equal(
            out["device"].to_numpy()[1:], frame["device"].to_numpy()[:-1],
        )
        np.testing.assert_array_equal(
            out["device_missing"].to_numpy()[1:],
            frame["device_missing"].to_numpy()[:-1],
        )
        assert out["device_missing"].dtype == frame["device_missing"].dtype
        # The product the model was fitted on: the held value times the
        # row's own hour term.
        for factor in ("hour_sin", "hour_cos"):
            np.testing.assert_array_equal(
                out[f"device_x_{factor}"].to_numpy(),
                (out["device"] * frame[factor]).to_numpy(),
            )

    def test_everything_else_is_untouched(self):
        frame = _model_ready_frame()
        out = hold_covariates_at_last_reading(frame, self.HELD)
        moved = {"device", "device_missing", "device_x_hour_sin", "device_x_hour_cos"}
        rest = [c for c in frame.columns if c not in moved]
        pd.testing.assert_frame_equal(out[rest], frame[rest], check_exact=True)

    def test_selected_rows_read_the_frame_row_before_each(self):
        """Not the row before in the selection: a fold's first row reads
        the row the frame holds before the fold."""
        frame = _model_ready_frame()
        rows = np.arange(100, 150)
        out = hold_covariates_at_last_reading(frame, self.HELD, rows=rows)
        assert out.index.equals(frame.index[rows])
        np.testing.assert_array_equal(
            out["device"].to_numpy(), frame["device"].to_numpy()[rows - 1],
        )
        np.testing.assert_array_equal(
            out["target"].to_numpy(), frame["target"].to_numpy()[rows],
        )

    def test_first_row_keeps_its_own_reading(self):
        frame = _model_ready_frame()
        out = hold_covariates_at_last_reading(frame, self.HELD)
        assert out["device"].iloc[0] == frame["device"].iloc[0]

    def test_nothing_held_returns_the_rows_unchanged(self):
        frame = _model_ready_frame()
        for held in ({}, None, {"not_a_column": None}):
            out = hold_covariates_at_last_reading(frame, held)
            pd.testing.assert_frame_equal(out, frame, check_exact=True)
        assert out is not frame

    def test_indicator_is_optional(self):
        frame = _model_ready_frame(with_flag=False)
        out = hold_covariates_at_last_reading(frame, {"device": None})
        np.testing.assert_array_equal(
            out["device"].to_numpy()[1:], frame["device"].to_numpy()[:-1],
        )


class TestHeldColumns:
    """Which columns the published forecast holds, decided as its row
    builder decides it: by role, and by what pvlib supplies."""

    @staticmethod
    def _columns(*sources, extra=()):
        cols = ["hour_sin", "hour_cos", "y_lag_1"]
        for c in sources:
            cols += [c, f"{c}_x_hour_sin", f"{c}_x_hour_cos"]
        return cols + list(extra) + ["target"]

    @pytest.mark.parametrize("role,held", [
        ("lagged", True), ("concurrent", True), ("future", False), ("both", False),
    ])
    def test_role_decides(self, role, held):
        exp = _experiment(covariates=[CovariateCfg(entity="sensor.device", role=role)])
        got = _held_covariate_columns(exp, self._columns("device"))
        assert got == ({"device": None} if held else {})

    def test_pvlib_columns_are_known_for_every_step(self):
        exp = _experiment(
            covariates=LAGGED_DEVICE, include_sun_elevation=True,
            include_clear_sky_irradiance=True,
        )
        got = _held_covariate_columns(
            exp, self._columns("device", "sun_elevation", "clear_sky_ghi"),
        )
        assert got == {"device": None}

    def test_a_sensor_named_like_a_solar_column_is_held(self):
        """With the computed column off, ``sun_elevation`` is the user's
        sensor and is carried like any other reading."""
        exp = _experiment(covariates=[
            CovariateCfg(entity="sensor.sun_elevation", role="lagged"),
        ])
        got = _held_covariate_columns(exp, self._columns("sun_elevation"))
        assert got == {"sun_elevation": None}

    def test_indicators_are_paired_with_their_covariate(self):
        exp = _experiment(covariates=[
            CovariateCfg(entity="sensor.device", role="lagged"),
            CovariateCfg(entity="sensor.outdoor", role="future"),
            CovariateCfg(entity="sensor.pump", role="lagged"),
        ])
        columns = self._columns(
            "device", "outdoor", "pump",
            extra=["device_missing", "outdoor_missing", "y_missing"],
        )
        got = _held_covariate_columns(
            exp, columns, ["device_missing", "outdoor_missing", "y_missing"],
        )
        assert got == {"device": "device_missing", "pump": None}

    def test_only_columns_with_an_interaction_pair_are_sources(self):
        """Lags, calendar columns and indicators are never held."""
        exp = _experiment(covariates=LAGGED_DEVICE)
        got = _held_covariate_columns(
            exp, self._columns("device", extra=["y_missing", "is_holiday"]),
            ["y_missing"],
        )
        assert list(got) == ["device"]


class TestRecursiveForecastHolds:
    COLS = [
        "hour_sin", "hour_cos", "y_lag_1", "device", "device_x_hour_sin",
        "device_x_hour_cos", "device_missing", "outdoor", "outdoor_x_hour_sin",
    ]

    def _rows(self, **kw):
        y = _grid_target(400)
        history = y.iloc[:300]
        future = y.index[300:300 + HORIZON]
        exo = pd.DataFrame({
            "device": np.linspace(5.0, 6.0, HORIZON),
            "device_x_hour_sin": 99.0, "device_x_hour_cos": 99.0,
            "device_missing": 0.0,
            "outdoor": np.linspace(1.0, 2.0, HORIZON),
            "outdoor_x_hour_sin": np.linspace(3.0, 4.0, HORIZON),
        }, index=future)
        seen = []

        def predict(X):
            seen.append(X[0].copy())
            return np.array([0.0])

        recursive_tree_forecast(
            predict, self.COLS, history, HORIZON, INTERVAL, exogenous=exo, **kw,
        )
        return pd.DataFrame(np.vstack(seen), columns=self.COLS), exo

    def test_held_column_keeps_one_value_and_its_flag(self):
        rows, _ = self._rows(held={"device": 0.7, "device_missing": 1.0})
        assert (rows["device"] == np.float32(0.7)).all()
        assert (rows["device_missing"] == 1.0).all()

    def test_interactions_follow_the_step_s_own_hour(self):
        rows, _ = self._rows(held={"device": 0.7, "device_missing": 1.0})
        np.testing.assert_allclose(
            rows["device_x_hour_sin"], 0.7 * rows["hour_sin"], rtol=1e-6, atol=1e-7,
        )
        np.testing.assert_allclose(
            rows["device_x_hour_cos"], 0.7 * rows["hour_cos"], rtol=1e-6, atol=1e-7,
        )
        assert rows["device_x_hour_sin"].nunique() > 1

    def test_known_columns_keep_their_per_step_values(self):
        rows, exo = self._rows(held={"device": 0.7, "device_missing": 1.0})
        for c in ("outdoor", "outdoor_x_hour_sin"):
            np.testing.assert_array_equal(
                rows[c].to_numpy(), exo[c].to_numpy().astype(np.float32),
            )

    def test_without_held_the_rows_are_as_before(self):
        rows, exo = self._rows()
        for c in exo.columns:
            np.testing.assert_array_equal(
                rows[c].to_numpy(), exo[c].to_numpy().astype(np.float32),
            )


# ---------------------------------------------------------------------
# The runner: test rows and forecast rows, not training rows
# ---------------------------------------------------------------------

def _runs(asked, horizon=HORIZON):
    """The single rows a backend was asked for, as one frame per forecast."""
    single = [x for x in asked if len(x) == 1]
    if not single or len(single) % horizon:
        raise RuntimeError("forecast rows did not come in whole forecasts")
    return [
        pd.concat(single[i:i + horizon], ignore_index=True)
        for i in range(0, len(single), horizon)
    ]


class TestRunnerScoresAtIssueTime:
    @staticmethod
    def _run(held):
        frame = _model_ready_frame(n=STEPS_PER_DAY * 12)
        cfg = dict(
            name="e", interval_minutes=INTERVAL, future_periods=HORIZON,
            cv_strategy="walk_forward", cv_folds=3, metrics=["mae"],
        )

        def builder(df_sub, config, purpose="train"):
            cols = [c for c in df_sub.columns if c != "target"]
            return df_sub[cols].values.astype(np.float32)

        runner = BenchmarkRunner(cfg, builder, held_covariates=held)
        folds = runner._prepare_train_test_splits(frame)
        runner.run_single_model(frame, _Tabular(), folds)
        tests = [x for x in _Tabular.asked if len(x) > 1]
        if len(tests) != len(folds) or len(_Tabular.fitted) != len(folds):
            raise RuntimeError("expected one test matrix and one fit per fold")
        return frame, folds, tests, _runs(_Tabular.asked)

    def test_test_rows_carry_the_reading_of_the_row_before(self):
        frame, folds, tests, _ = self._run({"device": "device_missing"})
        cols = [c for c in frame.columns if c != "target"]
        for (_, test_idx), X in zip(folds, tests):
            np.testing.assert_array_equal(
                X["device"].to_numpy(),
                frame["device"].to_numpy()[test_idx - 1].astype(np.float32),
            )
            np.testing.assert_array_equal(
                X["device_missing"].to_numpy(),
                frame["device_missing"].to_numpy()[test_idx - 1],
            )
            np.testing.assert_array_equal(
                X["device_x_hour_cos"].to_numpy(),
                (frame["device"].to_numpy()[test_idx - 1]
                 * frame["hour_cos"].to_numpy()[test_idx]).astype(np.float32),
            )
            rest = [c for c in cols if not c.startswith("device")]
            np.testing.assert_array_equal(
                X[rest].to_numpy(),
                frame[rest].to_numpy()[test_idx].astype(np.float32),
            )

    def test_training_rows_keep_the_same_row_reading(self):
        """The production model is fitted on it; scoring a model fitted on
        anything else would score a different model."""
        frame, folds, _, _ = self._run({"device": "device_missing"})
        cols = [c for c in frame.columns if c != "target"]
        for (train_idx, _), X in zip(folds, _Tabular.fitted):
            np.testing.assert_array_equal(
                X.to_numpy(), frame[cols].to_numpy()[train_idx].astype(np.float32),
            )

    def test_forecast_rows_hold_the_reading_before_the_issue_time(self):
        frame, _, _, runs = self._run({"device": "device_missing"})
        for run in runs:
            origin = frame.index.get_loc(_stamps(run)[0])
            last = frame.iloc[origin - 1]
            assert (run["device"] == np.float32(last["device"])).all()
            assert (run["device_missing"] == last["device_missing"]).all()
            np.testing.assert_allclose(
                run["device_x_hour_sin"], last["device"] * run["hour_sin"],
                rtol=1e-6, atol=1e-7,
            )
            # A covariate with a forecast is read step by step.
            np.testing.assert_array_equal(
                run["outdoor"].to_numpy(),
                frame["outdoor"].to_numpy()[origin:origin + HORIZON].astype(np.float32),
            )

    @pytest.mark.parametrize("held", [None, {}])
    def test_nothing_held_scores_every_covariate_from_its_own_row(self, held):
        frame, folds, tests, runs = self._run(held)
        cols = [c for c in frame.columns if c != "target"]
        for (_, test_idx), X in zip(folds, tests):
            np.testing.assert_array_equal(
                X.to_numpy(), frame[cols].to_numpy()[test_idx].astype(np.float32),
            )
        for run in runs:
            origin = frame.index.get_loc(_stamps(run)[0])
            np.testing.assert_array_equal(
                run["device"].to_numpy(),
                frame["device"].to_numpy()[origin:origin + HORIZON].astype(np.float32),
            )


# ---------------------------------------------------------------------
# The contract: a scored row is the row the published forecast is fed
# ---------------------------------------------------------------------

def _published_rows(tmp_path, exp, history, issue: pd.Timestamp) -> pd.DataFrame:
    """The rows the app feeds a tabular backend for the forecast it
    publishes at ``issue``: a production retrain and a forecast tick on the
    history up to then.

    An issue time a whole number of days before ``NOW`` gets a window that
    starts where ``exp``'s does, so a gap is imputed from the same earlier
    readings in both. Without gaps the start of the window does not reach
    the rows compared here.
    """
    back = (pd.Timestamp(NOW) - issue) / pd.Timedelta(days=1)
    days = exp.days_history - int(back) if back == int(back) else exp.days_history
    prod = dataclasses.replace(
        exp, mode="production", models_enabled=["tabular"],
        production_model="tabular", days_history=days,
    )
    app = _make_app(
        tmp_path, prod,
        {entity: s[s.index < issue] for entity, s in history.items()},
        clock=issue.to_pydatetime(), tabular=_Tabular,
    )
    asyncio.run(app._retrain_and_cache(prod))
    cache = app._cached_models[prod.name]
    result = asyncio.run(
        app._compute_cached_forecast(cache, now=issue.to_pydatetime())
    )
    if result.status != "ok" or result.ds_future[0] != issue.tz_localize(None):
        raise RuntimeError(f"no forecast from {issue}: {result.status}")
    return pd.DataFrame(result.diag["X_rows"], columns=cache["feature_cols"])


class TestScoredRowsAreThePublishedRows:
    """The benchmark through ``_run_benchmark`` on 14 days, against the
    forecast the app publishes from the same readings at a time inside a
    test fold. The backend returns its last-reading feature in both, so
    every lag that is fed back is the same number."""

    @pytest.fixture
    def scored(self, tmp_path, monkeypatch):
        def _run(history, covariates):
            exp = _experiment(models_enabled=["tabular"], covariates=covariates)
            app = _make_app(tmp_path / "benchmark", exp, history, tabular=_Tabular)
            calls = []
            run_single_model = BenchmarkRunner.run_single_model

            def _spy(self, df, model, fold_indices, *a, **kw):
                calls.append((df, fold_indices))
                return run_single_model(self, df, model, fold_indices, *a, **kw)

            monkeypatch.setattr(BenchmarkRunner, "run_single_model", _spy)
            ran = asyncio.run(app._run_benchmark(exp))
            result = app.web_app.state.appstate.benchmark_results[exp.name]
            if not ran or result.status != "completed" or len(calls) != 1:
                raise RuntimeError(f"the benchmark did not complete: {result.status}")
            frame, folds = calls[0]
            asked = list(_Tabular.asked)
            _Tabular.asked = []
            return SimpleNamespace(
                exp=exp, frame=frame, folds=folds, history=history,
                matrices=[x for x in asked if len(x) > 1], runs=_runs(asked),
            )
        return _run

    @staticmethod
    def _rows_for(run, ts):
        """Every multi-row matrix's row for ``ts``: a fold's test matrix,
        and the holdout chart's where it covers that time."""
        out = []
        for X in run.matrices:
            hit = np.flatnonzero(_stamps(X) == ts)
            out.extend(X.iloc[i] for i in hit)
        if not out:
            raise RuntimeError(f"no scored row for {ts}")
        return out

    def _check_first_step(self, tmp_path, run, ts):
        published = _published_rows(
            tmp_path / "published", run.exp, run.history, ts.tz_localize("UTC"),
        )
        assert list(published.columns) == [
            c for c in run.frame.columns if c != "target"
        ]
        for row in self._rows_for(run, ts):
            diff = (row - published.iloc[0]).abs()
            assert diff.max() == 0.0, (
                f"the row scored for {ts} is not the row a forecast issued "
                f"then is fed: {diff[diff > 0].round(4).to_dict()}"
            )

    def test_first_row_of_a_test_fold(self, tmp_path, scored):
        """The row where the fold's own readings say least: every daily
        lag and rolling window reaches back before it."""
        load, device = _load_with_unpredictable_device()
        run = scored({"sensor.target": load, "sensor.device": device}, LAGGED_DEVICE)
        _, test_idx = run.folds[-1]
        self._check_first_step(tmp_path, run, run.frame.index[test_idx[0]])

    def test_first_row_of_a_test_fold_without_covariates(self, tmp_path, scored):
        run = scored({"sensor.target": _room_temperature()}, [])
        _, test_idx = run.folds[-1]
        self._check_first_step(tmp_path, run, run.frame.index[test_idx[0]])

    def test_every_step_of_a_forecast_issued_inside_a_fold(self, tmp_path, scored):
        load, device = _load_with_unpredictable_device()
        run = scored({"sensor.target": load, "sensor.device": device}, LAGGED_DEVICE)
        last_fold = run.frame.index[run.folds[-1][1]]
        # Whichever forecast the evaluation issued first in the last fold.
        forecast = next(r for r in run.runs if _stamps(r)[0] in last_fold)
        issue = _stamps(forecast)[0]
        published = _published_rows(
            tmp_path / "published", run.exp, run.history, issue.tz_localize("UTC"),
        )
        diff = (forecast - published).abs().max()
        assert diff.max() == 0.0, (
            f"forecast rows scored from {issue} differ from the published "
            f"ones in {diff[diff > 0].round(4).to_dict()}"
        )
        # And the covariate was held, not read ahead.
        assert forecast["device"].nunique() == 1

    @pytest.mark.parametrize("hours_before,hours_after,flag", [
        # The device stops reporting three hours before the forecast and
        # is back for its first step: the forecast has no reading to hold.
        (3.0, 0.0, 1.0),
        # It stops an hour before the forecast. A reading stands for two
        # intervals, so the row before the first step still has one and
        # the forecast holds it; the first step's own row has none.
        (1.0, 2.0, 0.0),
        # An outage that ended three hours earlier.
        (6.0, -3.0, 0.0),
    ])
    def test_a_covariate_outage_is_carried_as_the_forecast_carries_it(
        self, tmp_path, scored, hours_before, hours_after, flag,
    ):
        """The flag and the imputed value of the row before the forecast,
        not those of the row being predicted."""
        load, device = _load_with_unpredictable_device()
        # Midnight three days before NOW, inside the last fold.
        issue = pd.Timestamp(NOW) - pd.Timedelta(days=3)
        outage = (
            (device.index >= issue - pd.Timedelta(hours=hours_before))
            & (device.index < issue + pd.Timedelta(hours=hours_after))
        )
        history = {"sensor.target": load, "sensor.device": device[~outage]}
        run = scored(history, LAGGED_DEVICE)
        ts = issue.tz_localize(None)
        if ts not in run.frame.index[run.folds[-1][1]]:
            raise RuntimeError("the forecast is not issued inside the last fold")
        if "device_missing" not in run.frame.columns:
            raise RuntimeError("the outage raised no indicator")
        published = _published_rows(tmp_path / "published", run.exp, history, issue)
        # A forecast whose window never saw the outage was fitted without
        # the indicator; one that did carries the last row's.
        if "device_missing" in published.columns:
            assert published["device_missing"].iloc[0] == flag
        cols = ["device", "device_x_hour_sin", "device_x_hour_cos"]
        for row in self._rows_for(run, ts):
            assert row["device_missing"] == flag
            diff = (row[cols] - published[cols].iloc[0]).abs()
            assert diff.max() == 0.0, diff[diff > 0].round(4).to_dict()


# ---------------------------------------------------------------------
# Every place a tabular backend is scored
# ---------------------------------------------------------------------

class TestEveryScoringPath:
    """A load no earlier reading can predict, with the device that causes
    it as a ``lagged`` covariate. A backend that reads the device scores
    almost perfectly only where it is shown the predicted interval."""

    @staticmethod
    def _history():
        load, device = _load_with_unpredictable_device()
        return {"sensor.target": load, "sensor.device": device}, _constant_mae(load)

    def test_benchmark_leaderboard_and_published_forecast(self, tmp_path):
        history, constant = self._history()
        exp = _experiment(models_enabled=["reads_device"], covariates=LAGGED_DEVICE)
        app = _make_app(tmp_path, exp, history, reads_device=_ReadsTheDevice)
        assert asyncio.run(app._run_benchmark(exp))
        result = app.web_app.state.appstate.benchmark_results[exp.name]
        one_step = next(m.mae.mean for m in result.models if m.name == "reads_device")
        assert one_step > BEST_POSSIBLE * constant
        published = next(r for r in result.published_scores if r["name"] == "reads_device")
        assert published["mae"] > BEST_POSSIBLE * constant

    def test_benchmark_holdout_chart(self, tmp_path):
        history, constant = self._history()
        exp = _experiment(models_enabled=["reads_device"], covariates=LAGGED_DEVICE)
        app = _make_app(tmp_path, exp, history, reads_device=_ReadsTheDevice)
        assert asyncio.run(app._run_benchmark(exp))
        chart = app.web_app.state.appstate.lab_forecast_data[exp.name]
        line = chart.model_predictions[0]
        miss = np.mean(np.abs(
            np.asarray(line.actuals, dtype=float)
            - np.asarray(line.predictions, dtype=float)
        ))
        assert miss > BEST_POSSIBLE * constant, (
            f"the holdout line follows the load to within {miss:.3f} kW"
        )

    def test_a_covariate_with_a_forecast_is_still_read_step_by_step(self, tmp_path):
        """Role ``future``: the benchmark takes the measured value as the
        forecast, so the same backend does score almost perfectly."""
        history, constant = self._history()
        exp = _experiment(
            models_enabled=["reads_device"],
            covariates=[CovariateCfg(entity="sensor.device", role="future")],
        )
        app = _make_app(tmp_path, exp, history, reads_device=_ReadsTheDevice)
        assert asyncio.run(app._run_benchmark(exp))
        result = app.web_app.state.appstate.benchmark_results[exp.name]
        one_step = next(m.mae.mean for m in result.models if m.name == "reads_device")
        assert one_step < 0.2 * constant
        published = next(r for r in result.published_scores if r["name"] == "reads_device")
        assert published["mae"] < 0.2 * constant

    def test_tuning_trials(self, tmp_path):
        pytest.importorskip("optuna")
        history, constant = self._history()
        exp = _experiment(models_enabled=["reads_device"], covariates=LAGGED_DEVICE)
        app = _make_app(tmp_path, exp, history, reads_device=_ReadsTheDevice)
        schema = {"rule": {"type": "select", "options": ["a", "b"], "default": "a"}}
        asyncio.run(app._run_tuning(
            exp.name, "reads_device", n_trials=2, strategy="random",
            param_schema=schema,
        ))
        result = app.web_app.state.appstate.tuning_results[exp.name]
        trials = [t for t in result.trials if t.status == "completed"]
        assert len(trials) == 2
        for trial in trials:
            assert trial.mae > BEST_POSSIBLE * constant

    def test_tuning_trials_keep_the_readings_before_the_fold(self, tmp_path):
        """One fold, its test half a week long: from its own rows the first
        day of daily lags is 0.0 against readings near 20."""
        pytest.importorskip("optuna")
        temp = _room_temperature()
        exp = _experiment(models_enabled=["yesterday"])
        app = _make_app(
            tmp_path, exp, {"sensor.target": temp}, yesterday=_SameTimeYesterday,
        )
        schema = {"rule": {"type": "select", "options": ["a", "b"], "default": "a"}}
        asyncio.run(app._run_tuning(
            exp.name, "yesterday", n_trials=2, strategy="random",
            param_schema=schema,
        ))
        result = app.web_app.state.appstate.tuning_results[exp.name]
        trials = [t for t in result.trials if t.status == "completed"]
        assert len(trials) == 2
        day_to_day = float(temp.diff(STEPS_PER_DAY).abs().mean())
        for trial in trials:
            assert trial.mae < 1.5 * day_to_day

    def test_covariate_analysis(self, tmp_path):
        history, constant = self._history()
        exp = _experiment(models_enabled=["reads_device"], covariates=LAGGED_DEVICE)
        app = _make_app(tmp_path, exp, history, reads_device=_ReadsTheDevice)
        asyncio.run(app._run_covariate_analysis(exp, "reads_device"))
        analysis = app.web_app.state.appstate.covariate_analysis_results[exp.name]
        assert analysis.status == "completed"
        with_device = analysis.results["All covariates"]["reads_device"].mae
        without = analysis.results["No covariates"]["reads_device"].mae
        assert with_device > BEST_POSSIBLE * constant, (
            f"with the device the analysis reports {with_device:.3f} kW on a "
            f"load no forecast can predict (a constant: {constant:.3f})"
        )
        # The device cannot help a forecast, and the table now says so.
        assert with_device > without
