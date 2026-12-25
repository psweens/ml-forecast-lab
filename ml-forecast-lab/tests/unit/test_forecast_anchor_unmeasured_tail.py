"""v2.61.0: a forecast whose newest labels are unmeasured starts now, not in the past.

The cached forecast tick and production inference anchored the forecast at
the last supervised row (``last_ts = combined.index[-1]``). A row whose
label is unmeasured is not a supervised row, so when the newest rows of the
fresh grid have no label the forecast started at the last one that had:

- a ``reset_daily`` counter that stopped reporting is masked from local
  midnight (v2.61.0), so every forecast published while it was stuck started
  at that midnight, hours or days in the past, and did not move;
- a ``load_subtract`` sensor that stopped under ``on_missing: drop`` leaves
  every row since unmeasured, with the same effect.

Its steps were logged to the forecast log with negative leads and its bands
sized from the fallback quantile. Both paths now anchor at the end of the
fresh grid (``main._forecast_anchor``): the recursive lag buffer is seeded
across the unmeasured tail (imputed, and flagged through ``y_missing``), the
neural window is built up to the grid end from the window frame, and held
covariate values and their indicators are read at the grid end. The
cached-frame fallback, and every grid that ends at a measured row, are
unchanged: gap-free experiments are bit-identical (pinned for a tree and a
neural backend).
"""

from __future__ import annotations

import asyncio
import io
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from ml_forecast_lab import main as main_mod
from ml_forecast_lab.config import (
    AppConfig, CovariateCfg, ExperimentCfg, SubtractCfg,
)
from ml_forecast_lab.covariates import CovariateResolver
from ml_forecast_lab.db import HistoryDB
from ml_forecast_lab.features import build_features
from ml_forecast_lab.main import (
    TARGET_MISSING_COLUMN,
    MLForecastLabApp,
    _seed_lag_buffer,
    _supervised_frame,
)
from ml_forecast_lab.models.lightgbm_backend import LightGBMModel
from ml_forecast_lab.models.registry import ModelRegistry
from ml_forecast_lab.preprocessing import causal_impute

LONDON = ZoneInfo("Europe/London")
INTERVAL = 30
STEP = pd.Timedelta(minutes=INTERVAL)
NOW = datetime(2026, 7, 15, 13, 0, tzinfo=timezone.utc)   # 14:00 BST
NOW_NAIVE = pd.Timestamp("2026-07-15 13:00")
MIDNIGHT = pd.Timestamp("2026-07-14 23:00")                # 15 Jul 00:00 BST
# The newest grid bin: the forecast's first step is the next one, at now.
GRID_END = NOW_NAIVE - STEP
START = NOW_NAIVE - pd.Timedelta(days=15)
FUTURE = 8

COUNTER = "sensor.house_load_today"
POWER = "sensor.house_power"
EV = "sensor.ev_power"
TEMP = "sensor.outdoor_temp"
STALE = "sensor.porch_temp"
# The subtracted sensor (and the porch covariate) stop six hours before now.
EV_STOP = NOW_NAIVE - pd.Timedelta(hours=6)


def _run(coro):
    return asyncio.run(coro)


# ---------------------------------------------------------------------
# Synthetic sensors (readings as naive UTC)
# ---------------------------------------------------------------------

def _counter_rows(end, rate=0.02):
    """A daily counter reset at local midnight, read every 5 minutes from
    2 past each hour (as test_stuck_daily_counter's ``_punctual``)."""
    local = pd.date_range(
        START.tz_localize("UTC").tz_convert(LONDON).floor("h"),
        pd.Timestamp(end).tz_localize("UTC").tz_convert(LONDON),
        freq="5min",
    ) + pd.Timedelta(minutes=2)
    since = (local - local.normalize()).total_seconds() / 60.0
    ds = local.tz_convert("UTC").tz_localize(None)
    keep = (ds >= START) & (ds <= pd.Timestamp(end))
    return [
        {"last_changed": t.tz_localize("UTC").isoformat(), "state": f"{v:.4f}"}
        for t, v in zip(ds[keep], np.asarray(rate * since)[keep])
    ]


def _rows(end, value, cadence=5, gaps=()):
    ts = pd.date_range(START, end, freq=f"{cadence}min")
    return [
        {"last_changed": t.tz_localize("UTC").isoformat(),
         "state": f"{value(t):.4f}"}
        for t in ts if not any(a <= t < b for a, b in gaps)
    ]


def _hours(t):
    return t.hour + t.minute / 60.0


def _load(t):
    return (1200 + 300 * np.sin(2 * np.pi * _hours(t) / 24)
            + 50 * np.cos(2 * np.pi * t.dayofweek / 7))


def _ev(t):
    return 120 + 30 * np.sin(2 * np.pi * _hours(t) / 24)


def _temp(t):
    """Rises steadily, so each grid bin holds a different reading."""
    return 10 + (t - START).total_seconds() / 3600 * 0.05


# ---------------------------------------------------------------------
# Harness (after test_stuck_daily_counter / test_replay_forecast)
# ---------------------------------------------------------------------

class _StubHA:
    def __init__(self, rows_by_entity, states=None):
        self.rows_by_entity = rows_by_entity
        self.states = states or {}
        self.captured: dict = {}
        self.fail: set = set()

    async def get_history(self, entity_id, start, end, include_attributes=False):
        if entity_id in self.fail:
            raise RuntimeError("HA unavailable")
        s, e = pd.Timestamp(start), pd.Timestamp(end)
        s = s.tz_localize("UTC") if s.tzinfo is None else s
        e = e.tz_localize("UTC") if e.tzinfo is None else e
        return [r for r in self.rows_by_entity.get(entity_id, [])
                if s <= pd.Timestamp(r["last_changed"]) <= e]

    async def get_state(self, entity_id, default=None, attribute=None):
        if attribute is not None:
            return default
        return self.states.get(entity_id, default)

    async def set_state(self, entity_id, state, attributes=None):
        self.captured[entity_id] = (state, attributes or {})
        return True

    async def get_config(self):
        return {}


def _registry():
    from ml_forecast_lab.models.nlinear_backend import NLinearModel
    reg = ModelRegistry()
    reg.register("lightgbm", LightGBMModel)
    reg.register("nlinear", NLinearModel)
    return reg


def _exp(model, **kw) -> ExperimentCfg:
    params = dict(
        name="house", days_history=14, interval_minutes=INTERVAL,
        models_enabled=[model], production_model=model,
        future_periods=FUTURE, mode="production", max_age=36500,
        publish_prefix="mlfl_", publish_name="house",
        model_params={"nlinear": {"epochs": 2, "patience": 1}},
    )
    params.update(kw)
    return ExperimentCfg(**params)


def _stuck_counter(model):
    """Stopped reporting at 22:47 UTC on 14 Jul, live state still holding
    that reading: masked from local midnight."""
    rows = _counter_rows(MIDNIGHT - pd.Timedelta(minutes=10))
    exp = _exp(model, target_entity=COUNTER, source_is_cumulative=True,
               reset_daily=True, units="kWh")
    return exp, {COUNTER: rows}, {COUNTER: rows[-1]["state"]}


def _subtract_drop(model):
    """A healthy house-power target; the subtracted EV sensor (and a porch
    covariate) stopped six hours ago, so every row since is unmeasured."""
    rows = {
        POWER: _rows(NOW_NAIVE - pd.Timedelta(minutes=3), _load),
        EV: _rows(EV_STOP, _ev),
        TEMP: _rows(NOW_NAIVE - pd.Timedelta(minutes=3), _temp, cadence=15),
        # An old 4 h gap, so the model is fitted with its indicator.
        STALE: _rows(EV_STOP, _temp, cadence=15, gaps=[(
            NOW_NAIVE - pd.Timedelta(days=3),
            NOW_NAIVE - pd.Timedelta(days=3, hours=-4),
        )]),
    }
    exp = _exp(
        model, target_entity=POWER, units="W",
        load_subtract=[SubtractCfg(entity_id=EV, source="interval",
                                   on_missing="drop")],
        covariates=[CovariateCfg(entity=TEMP, role="lagged"),
                    CovariateCfg(entity=STALE, role="lagged")],
    )
    return exp, rows, {}


def _gap_free(model, **kw):
    rows = {
        POWER: _rows(NOW_NAIVE - pd.Timedelta(minutes=3), _load),
        TEMP: _rows(NOW_NAIVE - pd.Timedelta(minutes=3), _temp, cadence=15),
    }
    exp = _exp(model, target_entity=POWER, units="W",
               covariates=[CovariateCfg(entity=TEMP, role="lagged")], **kw)
    return exp, rows, {}


def _app(tmp_path, exp, rows, states, retrain=True):
    app = MLForecastLabApp()
    app.history_db = HistoryDB(str(tmp_path / "h.db"))
    app.history_db.ensure_forecast_log_table()
    ha = _StubHA(rows, states)
    app.ha_interface = ha
    app.config = AppConfig(
        experiments=[exp], timezone="Europe/London",
        model_overrides={"lightgbm": {"n_estimators": 30},
                         "nlinear": {"epochs": 2}},
    )
    app.covariate_resolver = CovariateResolver(
        ha, history_db=app.history_db,
        retention_provider=app._retention_days_for_table,
    )
    app.model_registry = _registry()
    app._cached_model_dir = lambda n: tmp_path / "models" / n
    # Every fetch sees the same wall clock, the forecast tick included.
    fetch = app._fetch_and_preprocess

    async def _at_now(exp_cfg, now=None, **kw):
        return await fetch(exp_cfg, now=now or NOW, **kw)
    app._fetch_and_preprocess = _at_now

    app.published = []

    async def _capture(**kwargs):
        app.published.append(kwargs)
        return True
    app._publish_forecast_sensors = _capture

    async def _noop(*a, **k):
        return True
    app._publish_lifecycle_sensor = _noop
    if retrain:
        np.random.seed(0)
        _run(app._retrain_and_cache(exp))
        assert exp.name in app._cached_models, "retrain did not cache a model"
    return app


def _fresh(app, exp):
    """The fresh grid and window frame the forecast tick builds."""
    df = _run(app._fetch_and_preprocess(exp, now=NOW))
    cache = app._cached_models[exp.name]
    features = build_features(df, target_col="y",
                              interval_minutes=exp.interval_minutes,
                              country=exp.country)
    combined, report = _supervised_frame(
        df, features, exp,
        required_indicators=list(cache.get("missing_indicators") or []),
    )
    return df, combined, report["window_frame"]


def _unmeasured_tail(df) -> int:
    """How many of the grid's newest bins have no label."""
    return int(df["y"].iloc[::-1].notna().cumsum().eq(0).sum())


def _forecast(app, exp):
    fc = _run(app._compute_cached_forecast(app._cached_models[exp.name], now=NOW))
    assert fc.status == "ok"
    return fc


def _x_rows(app, exp, fc):
    return pd.DataFrame(fc.diag["X_rows"],
                        columns=app._cached_models[exp.name]["feature_cols"])


def _assert_starts_now(ds_future):
    ds_future = pd.DatetimeIndex(ds_future)
    assert ds_future[0] == NOW_NAIVE, (
        f"forecast starts at {ds_future[0]} (now {NOW_NAIVE}); "
        f"last point {ds_future[-1]}"
    )
    assert (np.diff(ds_future.asi8) == STEP.value).all()


def _legacy_anchor(combined, *args, **kwargs):
    """The pre-v2.61.0 anchor: the last supervised row."""
    return combined.index[-1], combined


@pytest.fixture(scope="module")
def stuck_tree():
    with tempfile.TemporaryDirectory() as d:
        exp, rows, states = _stuck_counter("lightgbm")
        app = _app(Path(d), exp, rows, states)
        df, combined, _ = _fresh(app, exp)
        # Premise: the stuck stretch is unmeasured and the grid reaches now.
        assert df.index[-1] == GRID_END
        assert df["y"][MIDNIGHT:].isna().all() and len(df["y"][MIDNIGHT:]) == 28
        assert combined.index[-1] < MIDNIGHT
        yield app, exp, df


@pytest.fixture(scope="module")
def subtract_tree():
    with tempfile.TemporaryDirectory() as d:
        exp, rows, states = _subtract_drop("lightgbm")
        app = _app(Path(d), exp, rows, states)
        df, combined, win = _fresh(app, exp)
        assert df.index[-1] == GRID_END
        assert df["y"][EV_STOP + STEP:].isna().all()
        assert combined.index[-1] == EV_STOP
        yield app, exp, df, win


# ---------------------------------------------------------------------
# The cached forecast tick, tree backend
# ---------------------------------------------------------------------

class TestCachedTickStuckCounter:
    def test_forecast_starts_at_now_not_at_midnight(self, stuck_tree):
        app, exp, df = stuck_tree
        fc = _forecast(app, exp)
        assert fc.used_fresh_frame
        assert fc.last_ts == GRID_END
        _assert_starts_now(fc.ds_future)

    def test_first_rows_read_the_tail_imputed_and_flagged(self, stuck_tree):
        app, exp, df = stuck_tree
        assert TARGET_MISSING_COLUMN in app._cached_models[exp.name]["feature_cols"]
        X = _x_rows(app, exp, _forecast(app, exp))
        # Every step's lags reach into the invented stretch.
        assert (X[TARGET_MISSING_COLUMN] == 1.0).all()
        seeded, imputed = _seed_lag_buffer(df["y"], None, GRID_END, 97)
        n_tail = _unmeasured_tail(df)
        assert n_tail >= 28
        assert imputed[-n_tail:] == [True] * n_tail
        # One interval ago is the imputed grid end, not zero use and not
        # the last reading before midnight...
        assert X["y_lag_1"].iloc[0] == pytest.approx(seeded[-1], rel=1e-6)
        assert X["y_lag_1"].iloc[0] > 0.0
        # ...and a day ago is the measured bin a day before now.
        day_ago = df["y"][NOW_NAIVE - pd.Timedelta(days=1)]
        assert not np.isnan(day_ago)
        assert X["y_lag_48"].iloc[0] == pytest.approx(day_ago, rel=1e-6)

    def test_forecast_log_leads_start_at_zero(self, stuck_tree):
        app, exp, _ = stuck_tree
        del app._publish_forecast_sensors   # the real one, for this test
        try:
            assert _run(app._forecast_with_cached(exp.name, now=NOW)) == "ok"
        finally:
            async def _capture(**kwargs):
                app.published.append(kwargs)
                return True
            app._publish_forecast_sensors = _capture
        rows = app.history_db.conn.execute(
            "SELECT issued_at, target_dt, lead_minutes FROM forecast_log "
            "WHERE experiment = ? ORDER BY target_dt", (exp.name,),
        ).fetchall()
        assert len(rows) == FUTURE
        assert {r[0] for r in rows} == {"2026-07-15 13:00:00"}
        assert rows[0][1] == "2026-07-15 13:00:00"
        assert [r[2] for r in rows] == [INTERVAL * k for k in range(FUTURE)]

    def test_band_steps_read_their_own_lead(self, stuck_tree, monkeypatch):
        app, exp, _ = stuck_tree
        fc = _forecast(app, exp)
        monkeypatch.setattr(
            app.history_db, "get_conformal_quantiles",
            lambda *a, **k: {"quantiles": {0: 0.5, 30: 1.0, 60: 2.0},
                             "fallback_quantile": 9.0,
                             "total_samples": 100, "versions": 1},
        )
        bands = _run(app._conformal_bands(
            exp, fc.y_pred, fc.ds_future, fc.model_name, issued_at=NOW,
        ))
        assert list(bands.q_vec[:4]) == [0.5, 1.0, 2.0, 9.0]

    def test_the_legacy_anchor_would_start_at_midnight(self, stuck_tree, monkeypatch):
        """Guards the guard: the bit-identity pins below patch the anchor
        back to the last supervised row, which here is before midnight."""
        app, exp, _ = stuck_tree
        monkeypatch.setattr(main_mod, "_forecast_anchor", _legacy_anchor,
                            raising=False)
        fc = _forecast(app, exp)
        assert fc.ds_future[0] <= MIDNIGHT

    def test_cached_frame_fallback_is_unchanged(self, stuck_tree):
        app, exp, _ = stuck_tree
        cache = app._cached_models[exp.name]
        assert cache.get("combined") is not None, "in memory after a retrain"
        app.ha_interface.fail.add(COUNTER)
        try:
            fc = _forecast(app, exp)
        finally:
            app.ha_interface.fail.discard(COUNTER)
        assert not fc.used_fresh_frame
        assert fc.last_ts == cache["combined"].index[-1]
        assert fc.ds_future[0] == cache["combined"].index[-1] + STEP


class TestCachedTickSubtractDrop:
    def test_forecast_starts_at_the_grid_end(self, subtract_tree):
        app, exp, _, _ = subtract_tree
        fc = _forecast(app, exp)
        assert fc.last_ts == GRID_END
        _assert_starts_now(fc.ds_future)

    def test_held_covariates_are_read_at_the_anchor(self, subtract_tree):
        app, exp, df, win = subtract_tree
        feature_cols = app._cached_models[exp.name]["feature_cols"]
        assert "porch_temp_missing" in feature_cols
        X = _x_rows(app, exp, _forecast(app, exp))
        # Measured at the grid end: today's reading, not six hours old.
        assert not np.isnan(df.loc[GRID_END, "outdoor_temp"])
        assert X["outdoor_temp"].iloc[0] == pytest.approx(
            df.loc[GRID_END, "outdoor_temp"], rel=1e-6)
        assert X["outdoor_temp"].iloc[0] != pytest.approx(
            df.loc[EV_STOP, "outdoor_temp"], rel=1e-6)
        # Stale at the grid end: imputed there, and flagged so.
        assert np.isnan(df.loc[GRID_END, "porch_temp"])
        expected = causal_impute(df["porch_temp"])[0].loc[GRID_END]
        assert X["porch_temp"].tolist() == pytest.approx([expected] * FUTURE, rel=1e-6)
        assert (X["porch_temp_missing"] == 1.0).all()
        assert (X[TARGET_MISSING_COLUMN] == 1.0).all()


# ---------------------------------------------------------------------
# The cached forecast tick, neural backend
# ---------------------------------------------------------------------

class TestCachedTickNeural:
    def test_window_runs_to_the_grid_end(self, tmp_path):
        exp, rows, states = _stuck_counter("nlinear")
        app = _app(tmp_path, exp, rows, states)
        cache = app._cached_models[exp.name]
        n_tail = _unmeasured_tail(_fresh(app, exp)[0])
        assert 28 <= n_tail < int(cache["seq_kwargs"]["past_window_size"])
        fc = _forecast(app, exp)
        assert fc.diag["path"] == "neural"
        assert fc.last_ts == GRID_END
        _assert_starts_now(fc.ds_future)

        past = int(cache["seq_kwargs"]["past_window_size"])
        window = np.asarray(fc.diag["window"])[0, :past]
        names = list(fc.diag["channel_names"])
        flag = window[:, names.index(TARGET_MISSING_COLUMN)]
        # The unmeasured bins since midnight end the context, flagged.
        assert list(flag) == [0.0] * (past - n_tail) + [1.0] * n_tail
        target = window[-n_tail:, names.index("target")]
        assert np.allclose(target, target[0]) and target[0] > 0.0


# ---------------------------------------------------------------------
# Production inference
# ---------------------------------------------------------------------

class TestProductionInference:
    @pytest.mark.parametrize("scenario,model", [
        (_subtract_drop, "lightgbm"),
        (_stuck_counter, "lightgbm"),
        (_stuck_counter, "nlinear"),
    ])
    def test_forecast_starts_now(self, tmp_path, scenario, model):
        exp, rows, states = scenario(model)
        app = _app(tmp_path, exp, rows, states, retrain=False)
        _run(app._run_production_inference(exp))
        assert len(app.published) == 1
        _assert_starts_now(app.published[0]["ds_future"])
        assert len(app.published[0]["y_pred"]) == FUTURE


# ---------------------------------------------------------------------
# What stays the same
# ---------------------------------------------------------------------

class TestGridEndingAtAMeasuredRowIsBitIdentical:
    @pytest.mark.parametrize("model,kw", [
        ("lightgbm", {}),
        # A masked interior outage: labels missing, but not at the end.
        ("lightgbm", {"gap_handling": "mask"}),
        ("nlinear", {}),
    ])
    def test_cached_tick(self, tmp_path, monkeypatch, model, kw):
        exp, rows, states = _gap_free(model, **kw)
        if kw:
            rows[POWER] = [
                r for r in rows[POWER]
                if not (pd.Timestamp("2026-07-12 02:00", tz="UTC")
                        <= pd.Timestamp(r["last_changed"])
                        < pd.Timestamp("2026-07-12 06:00", tz="UTC"))
            ]
        app = _app(tmp_path, exp, rows, states)
        df, combined, _ = _fresh(app, exp)
        assert df.index[-1] == combined.index[-1] == GRID_END
        if kw:
            assert df["y"].isna().sum() >= 7

        new = _forecast(app, exp)
        monkeypatch.setattr(main_mod, "_forecast_anchor", _legacy_anchor,
                            raising=False)
        old = _forecast(app, exp)

        assert new.last_ts == old.last_ts == GRID_END
        assert new.ds_future.equals(old.ds_future)
        assert np.array_equal(new.y_pred, old.y_pred)
        assert np.array_equal(new.y_pred_raw, old.y_pred_raw)
        assert new.diag["path"] == old.diag["path"]
        for key in ("X_rows", "window", "steps_tick"):
            if key in old.diag:
                assert np.array_equal(np.asarray(new.diag[key]),
                                      np.asarray(old.diag[key])), key

    def test_production_inference(self, tmp_path, monkeypatch):
        exp, rows, states = _gap_free("lightgbm")
        app = _app(tmp_path, exp, rows, states, retrain=False)
        _run(app._run_production_inference(exp))
        monkeypatch.setattr(main_mod, "_forecast_anchor", _legacy_anchor,
                            raising=False)
        _run(app._run_production_inference(exp))
        new, old = app.published
        assert pd.DatetimeIndex(new["ds_future"])[0] == NOW_NAIVE
        assert pd.DatetimeIndex(new["ds_future"]).equals(
            pd.DatetimeIndex(old["ds_future"]))
        assert np.array_equal(new["y_pred"], old["y_pred"])


class TestReplay:
    def test_unmeasured_tail_forecast_replays_identically(self, tmp_path, monkeypatch):
        """No new I/O on the forecast path: a bundle of a forecast anchored
        across an unmeasured tail replays strictly and bit-identically."""
        from ml_forecast_lab import replay
        monkeypatch.setattr(MLForecastLabApp, "_cached_model_dir",
                            staticmethod(lambda n: tmp_path / "models" / n))
        monkeypatch.setattr(main_mod, "build_model_registry", _registry)
        exp, rows, states = _subtract_drop("lightgbm")
        app = _app(tmp_path, exp, rows, states)
        payload = _run(replay.capture_bundle(app, exp, now=NOW))
        parts = replay._npz_to_parts(zipfile.ZipFile(io.BytesIO(payload))
                                     .read("forecast/expected.npz"))
        assert pd.DatetimeIndex(parts["ds_future"])[0] == NOW_NAIVE
        bundle = tmp_path / "bundle.zip"
        bundle.write_bytes(payload)
        res = _run(replay.replay_bundle(bundle, trust_model=True))
        assert res.matches, res.render()
        assert res.stages["forecast"] == []
        assert res.unused_calls == []


class TestHelpers:
    def test_a_tail_with_no_observation_is_imputed_from_before_it(self):
        """A stall longer than the buffer: nothing inside the tail to
        impute from, so it is imputed from the grid before it — not 0.0."""
        idx = pd.date_range("2026-07-01", periods=400, freq="30min")
        y = pd.Series(np.arange(400, dtype=float) % 48 + 1.0, index=idx)
        y.iloc[-120:] = np.nan
        values, imputed = _seed_lag_buffer(y, None, idx[-1], 97)
        assert len(values) == 97 and all(imputed)
        assert values == [pytest.approx(float(y.iloc[:-120].median()))] * 97

    def test_the_anchor_helper_keeps_a_measured_end(self):
        idx = pd.date_range("2026-07-01", periods=10, freq="30min")
        combined = pd.DataFrame({"target": np.arange(10.0)}, index=idx)
        last_ts, frame = main_mod._forecast_anchor(combined, idx, combined)
        assert last_ts == idx[-1] and frame is combined
        last_ts, frame = main_mod._forecast_anchor(combined, None, None)
        assert last_ts == idx[-1] and frame is combined
        longer = pd.date_range("2026-07-01", periods=14, freq="30min")
        win = pd.DataFrame({"target": np.arange(14.0)}, index=longer)
        last_ts, frame = main_mod._forecast_anchor(combined, longer, win)
        assert last_ts == longer[-1] and frame is win
