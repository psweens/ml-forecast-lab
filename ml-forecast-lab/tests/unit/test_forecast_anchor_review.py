"""v2.63.0: the forecast anchor at the grid end, as fixed after its review.

``_forecast_anchor`` starts a forecast at the end of the fresh grid when its
newest labels are unmeasured (``test_forecast_anchor_unmeasured_tail``).
Review of that cut found three defects on the rows past the last supervised
row, which the anchor now reads:

- A pinned covariate indicator read 0 there while the covariate held from
  the anchor (tree) or fed to the neural window's tail was imputed: the
  window frame carries a covariate's mask only when the covariate was
  imputed on a supervised row, so a covariate that stopped with the target's
  labels, once the gap the model was fitted with had slid into the warm-up,
  was held imputed and flagged measured (v2.62.0 held its last reading).
  ``_flag_imputed_tail_covariates`` now raises the flag on those rows from
  whether the covariate was missing in the fresh grid. Inference only.
- When every measured label of the fresh window lay in its warm-up, the
  empty supervised frame raised an IndexError from a debug line after the
  fresh path had marked itself used, so the cached-frame fallback anchored
  at the fresh grid end on fresh lag and held values. The empty frame now
  falls back explicitly, and the fallback resets what the fresh path set.
- ``_seed_lag_buffer`` imputed a gap inside the 97-slot lag buffer from the
  readings left in the buffer, so a 49-96-bin unmeasured tail was filled
  from one stretch of the day two days back. It now imputes from the whole
  prior grid: the value training imputed each lag column with, and the one
  the neural window frame reads.

Grids ending at a measured row, and tails whose covariates were measured,
are bit-identical (pinned for a tree and a neural backend). The last class
pins what the design note states about ``y_missing`` on the tail.
"""

from __future__ import annotations

import logging
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from ml_forecast_lab import main as main_mod
from ml_forecast_lab.config import CovariateCfg, ExperimentCfg, SubtractCfg
from ml_forecast_lab.features import build_features
from ml_forecast_lab.main import (
    TARGET_MISSING_COLUMN,
    MLForecastLabApp,
    _forecast_anchor,
    _seed_lag_buffer,
    _supervised_frame,
)
from ml_forecast_lab.preprocessing import causal_impute, resolve_missingness
from tests.unit import test_forecast_anchor_unmeasured_tail as T
from tests.unit.test_forecast_anchor_unmeasured_tail import (
    EV,
    GRID_END,
    NOW,
    NOW_NAIVE,
    POWER,
    STALE,
    STEP,
    TEMP,
    _app,
    _ev,
    _exp,
    _forecast,
    _fresh,
    _load,
    _rows,
    _run,
    _temp,
    _unmeasured_tail,
    _x_rows,
)

EV_STOP = T.EV_STOP


class _Clock:
    def __init__(self, now):
        self.now = now


def _app_at(tmp_path, exp, rows, states, clock):
    """``_app`` with no retrain and a fetch clock the test can move."""
    app = _app(tmp_path, exp, rows, states, retrain=False)
    fetch = MLForecastLabApp._fetch_and_preprocess.__get__(app)

    async def _at(exp_cfg, now=None, **kw):
        return await fetch(exp_cfg, now=now or clock.now, **kw)
    app._fetch_and_preprocess = _at
    return app


def _retrain_at(app, exp, clock, when):
    clock.now = when
    np.random.seed(0)
    _run(app._retrain_and_cache(exp))
    assert exp.name in app._cached_models
    return app._cached_models[exp.name]


def _tick(app, exp, clock, when=NOW):
    clock.now = when
    fc = _run(app._compute_cached_forecast(app._cached_models[exp.name], now=when))
    assert fc.status == "ok"
    return fc


def _porch_stops_with_the_labels(model):
    """The subtracted EV sensor and the porch covariate stop six hours
    before now, so every row since is unmeasured and porch is imputed
    there. Porch's only other gap is 12.5 days back: inside the window of
    a retrain a day ago (so the model is fitted with its indicator), in
    the warm-up of the window at now."""
    gap = (NOW_NAIVE - pd.Timedelta(days=12.5),
           NOW_NAIVE - pd.Timedelta(days=12.5, hours=-4))
    rows = {
        POWER: _rows(NOW_NAIVE - pd.Timedelta(minutes=3), _load),
        EV: _rows(EV_STOP, _ev),
        TEMP: _rows(NOW_NAIVE - pd.Timedelta(minutes=3), _temp, cadence=15),
        STALE: _rows(EV_STOP, _temp, cadence=15, gaps=[gap]),
    }
    exp = _exp(
        model, target_entity=POWER, units="W",
        load_subtract=[SubtractCfg(entity_id=EV, source="interval",
                                   on_missing="drop")],
        covariates=[CovariateCfg(entity=TEMP, role="lagged"),
                    CovariateCfg(entity=STALE, role="lagged")],
    )
    return exp, rows, {}


def _fitted_a_day_ago(tmp_path, model):
    clock = _Clock(NOW - timedelta(days=1))
    exp, rows, states = _porch_stops_with_the_labels(model)
    app = _app_at(tmp_path, exp, rows, states, clock)
    cache = _retrain_at(app, exp, clock, NOW - timedelta(days=1))
    assert "porch_temp_missing" in cache["missing_indicators"]
    clock.now = NOW
    df, combined, win = _fresh(app, exp)
    # Premise: at now, porch is imputed only past the last supervised row,
    # so resolve_missingness has no mask for its pinned indicator.
    assert combined.index[-1] == EV_STOP and df.index[-1] == GRID_END
    assert df.loc[combined.index, "porch_temp"].notna().all()
    assert np.isnan(df.loc[GRID_END, "porch_temp"])
    assert (win["porch_temp_missing"] == 0.0).all()
    return app, exp, clock, df, win


# ---------------------------------------------------------------------
# A covariate imputed only on the unlabelled tail is flagged there
# ---------------------------------------------------------------------

class TestTailCovariateIndicators:
    def test_tree_holds_the_imputed_covariate_flagged(self, tmp_path):
        app, exp, clock, df, _ = _fitted_a_day_ago(tmp_path, "lightgbm")
        fc = _tick(app, exp, clock)
        assert fc.last_ts == GRID_END
        X = _x_rows(app, exp, fc)
        expected = causal_impute(df["porch_temp"])[0].loc[GRID_END]
        assert X["porch_temp"].tolist() == pytest.approx([expected] * T.FUTURE, rel=1e-6)
        assert X["porch_temp_missing"].tolist() == [1.0] * T.FUTURE
        # A covariate measured at the grid end keeps its 0.
        assert "outdoor_temp_missing" not in X or (X["outdoor_temp_missing"] == 0.0).all()

    def test_neural_window_flags_the_imputed_tail_cells(self, tmp_path):
        app, exp, clock, df, win = _fitted_a_day_ago(tmp_path, "nlinear")
        cache = app._cached_models[exp.name]
        assert "porch_temp_missing" in cache["seq_kwargs"]["channel_names"]
        fc = _tick(app, exp, clock)
        assert fc.diag["path"] == "neural" and fc.last_ts == GRID_END
        past = int(cache["seq_kwargs"]["past_window_size"])
        window = np.asarray(fc.diag["window"])[0, :past]
        names = list(fc.diag["channel_names"])
        flag = window[:, names.index("porch_temp_missing")]
        porch_nan = df["porch_temp"].loc[:GRID_END].iloc[-past:].isna().to_numpy()
        n_tail = _unmeasured_tail(df)
        assert porch_nan.sum() >= 8 and not porch_nan[:-n_tail].any()
        # Flagged exactly where porch was imputed; rows up to the last
        # supervised row are as resolve_missingness wrote them (0).
        assert flag.tolist() == porch_nan.astype(np.float32).tolist()

    def test_unit_rows_past_the_last_supervised_row_only(self):
        idx = pd.date_range("2026-07-01", periods=200, freq="30min")
        grid = pd.DataFrame({"y": np.arange(200.0),
                             "porch": np.linspace(10, 30, 200)}, index=idx)
        grid.iloc[-6:, 0] = np.nan       # unmeasured labels at the end
        grid.iloc[-4:, 1] = np.nan       # the covariate stopped inside them
        grid.iloc[20:24, 1] = np.nan     # and an old gap, in the warm-up
        frame = grid.rename(columns={"y": "target"})
        combined, rep = resolve_missingness(
            frame, "target", 30, required_indicators=["porch_missing"],
            source_columns=["porch"],
        )
        win = rep["window_frame"]
        before = win.copy()
        assert (win["porch_missing"] == 0.0).all()   # premise
        out = main_mod._flag_imputed_tail_covariates(
            win, combined.index[-1], grid, {"porch_missing": "porch"},
        )
        last_ts, anchor = _forecast_anchor(combined, idx, out)
        assert last_ts == idx[-1]
        assert anchor["porch"].iloc[-1] != grid["porch"].iloc[-5]   # imputed
        assert anchor["porch_missing"].iloc[-1] == 1.0
        assert out["porch_missing"].iloc[-6:].tolist() == [0, 0, 1, 1, 1, 1]
        assert (out["porch_missing"].iloc[:-6] == 0.0).all()
        assert out["porch_missing"].dtype == np.float32
        pd.testing.assert_frame_equal(out.drop(columns="porch_missing"),
                                      before.drop(columns="porch_missing"))
        # The report's frame, which training windows are built from, is
        # not touched.
        pd.testing.assert_frame_equal(win, before)

    def test_unit_returns_the_frame_itself_when_nothing_changes(self):
        idx = pd.date_range("2026-07-01", periods=100, freq="30min")
        win = pd.DataFrame({
            "target": np.arange(100.0), "porch": np.linspace(10, 30, 100),
            "porch_missing": np.zeros(100, dtype=np.float32),
        }, index=idx)
        grid = pd.DataFrame({
            "y": np.arange(100.0), "porch": np.linspace(10, 30, 100),
            "pump": np.ones(100), "pump_missing": np.zeros(100),
        }, index=idx)
        stopped = grid.assign(porch=grid["porch"].where(idx < idx[-3]))
        flag = main_mod._flag_imputed_tail_covariates
        pinned = {"porch_missing": "porch"}
        # No row past the last supervised one: a grid ending at a label.
        assert flag(win, idx[-1], stopped, pinned) is win
        # A tail whose covariate was measured.
        assert flag(win, idx[-5], grid, pinned) is win
        # A tail already flagged.
        flagged = win.assign(porch_missing=np.where(idx >= idx[-3], 1.0, 0.0)
                             .astype(np.float32))
        assert flag(flagged, idx[-5], stopped, pinned) is flagged
        # A pinned name that is a data column of its own keeps its values.
        gone = grid.assign(pump=grid["pump"].where(idx < idx[-3]))
        with_pump = win.assign(pump_missing=np.zeros(100, dtype=np.float32))
        assert flag(with_pump, idx[-5], gone, {"pump_missing": "pump"}) is with_pump
        # Nothing pinned, or no grid (the cached-frame fallback).
        assert flag(win, idx[-5], stopped, {}) is win
        assert flag(win, idx[-5], None, pinned) is win


def _stuck_with_measured_covariate(model):
    """A stuck counter (labels unmeasured since midnight) with a covariate
    measured to now, fitted with its indicator for an old gap."""
    rows = T._counter_rows(T.MIDNIGHT - pd.Timedelta(minutes=10))
    temp = _rows(NOW_NAIVE - pd.Timedelta(minutes=3), _temp, cadence=15,
                 gaps=[(NOW_NAIVE - pd.Timedelta(days=3),
                        NOW_NAIVE - pd.Timedelta(days=3, hours=-4))])
    exp = _exp(model, target_entity=T.COUNTER, source_is_cumulative=True,
               reset_daily=True, units="kWh",
               covariates=[CovariateCfg(entity=TEMP, role="lagged")])
    return exp, {T.COUNTER: rows, TEMP: temp}, {T.COUNTER: rows[-1]["state"]}


class TestTailIndicatorsBitIdentical:
    @pytest.mark.parametrize("scenario", ["gap_free", "covariate_measured_tail"])
    @pytest.mark.parametrize("model", ["lightgbm", "nlinear"])
    def test_cached_tick(self, tmp_path, monkeypatch, model, scenario):
        if scenario == "gap_free":
            exp, rows, states = T._gap_free(model)
        else:
            exp, rows, states = _stuck_with_measured_covariate(model)
        app = _app(tmp_path, exp, rows, states)
        if scenario != "gap_free":
            assert "outdoor_temp_missing" in app._cached_models[exp.name]["missing_indicators"]
            assert _unmeasured_tail(_fresh(app, exp)[0]) >= 28

        real = main_mod._flag_imputed_tail_covariates
        same = []

        def _recording(window_frame, *a, **k):
            out = real(window_frame, *a, **k)
            same.append(out is window_frame)
            return out
        monkeypatch.setattr(main_mod, "_flag_imputed_tail_covariates", _recording)
        new = _forecast(app, exp)
        monkeypatch.setattr(main_mod, "_flag_imputed_tail_covariates",
                            lambda window_frame, *a, **k: window_frame)
        old = _forecast(app, exp)

        assert same == [True]
        assert new.last_ts == old.last_ts == GRID_END
        assert np.array_equal(new.y_pred, old.y_pred)
        for key in ("X_rows", "window", "steps_tick"):
            if key in old.diag:
                assert np.array_equal(np.asarray(new.diag[key]),
                                      np.asarray(old.diag[key])), key


# ---------------------------------------------------------------------
# An empty fresh supervised frame falls back to the cached frame
# ---------------------------------------------------------------------

class TestEmptyFreshFrameFallsBack:
    @pytest.fixture()
    def warmup_only(self, tmp_path, monkeypatch):
        """The subtracted EV sensor has no reading after 12.6 days ago: at
        now, every measured label of the 14-day window is in its warm-up."""
        monkeypatch.setattr(T, "START", NOW_NAIVE - pd.Timedelta(days=30))
        ev_stop = NOW_NAIVE - pd.Timedelta(days=12, hours=14)
        rows = {
            POWER: _rows(NOW_NAIVE - pd.Timedelta(minutes=3), _load),
            EV: _rows(ev_stop, _ev),
        }
        exp = _exp("lightgbm", target_entity=POWER, units="W",
                   load_subtract=[SubtractCfg(entity_id=EV, source="interval",
                                              on_missing="drop")])
        clock = _Clock(NOW - timedelta(days=13))
        app = _app_at(tmp_path, exp, rows, {}, clock)
        cache = _retrain_at(app, exp, clock, NOW - timedelta(days=13))
        clock.now = NOW
        _, combined, _ = _fresh(app, exp)
        assert combined.empty   # premise
        return app, exp, clock, cache

    def test_anchors_on_the_cached_frame(self, warmup_only, caplog):
        app, exp, clock, cache = warmup_only
        with caplog.at_level(logging.WARNING, logger="ml_forecast_lab.main"):
            fc = _tick(app, exp, clock)
        last = cache["combined"].index[-1]
        assert not fc.used_fresh_frame
        assert fc.fetch_error.startswith("ValueError: no supervised rows")
        assert fc.last_ts == last and fc.ds_future[0] == last + STEP
        assert not any("IndexError" in r.getMessage() or "out of bounds" in r.getMessage()
                       for r in caplog.records)

    def test_a_failure_after_the_fresh_path_resets_it(self, tmp_path, monkeypatch):
        """Whatever raises once the fresh frame is built, the fallback must
        not anchor or seed on it."""
        exp, rows, states = T._stuck_counter("lightgbm")
        app = _app(tmp_path, exp, rows, states)
        cache = app._cached_models[exp.name]
        real = main_mod.logger.debug

        def _debug(msg, *a, **k):
            if str(msg).startswith("  Fresh data:"):
                raise RuntimeError("late failure")
            return real(msg, *a, **k)
        monkeypatch.setattr(main_mod.logger, "debug", _debug)
        fc = _forecast(app, exp)
        last = cache["combined"].index[-1]
        assert last < T.MIDNIGHT   # premise: the fresh grid ends past it
        assert not fc.used_fresh_frame
        assert fc.fetch_error == "RuntimeError: late failure"
        assert fc.last_ts == last and fc.ds_future[0] == last + STEP
        X = _x_rows(app, exp, fc)
        # Seeded from the cached frame's labels, not from the fresh grid.
        assert X["y_lag_1"].iloc[0] == pytest.approx(
            float(cache["combined"]["target"].iloc[-1]), rel=1e-6)


# ---------------------------------------------------------------------
# The lag buffer is imputed from the whole prior grid
# ---------------------------------------------------------------------

def _house_load(n_days=14, trend=0.0):
    idx = pd.date_range("2026-07-01", periods=n_days * 48, freq="30min")
    h = idx.hour + idx.minute / 60
    return pd.Series(1200 + 300 * np.sin(2 * np.pi * (h - 12) / 24)
                     + trend * np.arange(len(idx)), index=idx)


class TestLagBufferImputation:
    @pytest.mark.parametrize("n_tail", [60, 80, 96, 97, 120])
    def test_a_tail_is_imputed_the_same_whatever_share_of_the_buffer(self, n_tail):
        y = _house_load()
        y.iloc[-n_tail:] = np.nan
        values, imputed = _seed_lag_buffer(y, None, y.index[-1], 97)
        before = y.iloc[:-n_tail].median()
        k = min(n_tail, 97)
        assert values[-k:] == [pytest.approx(before, rel=1e-9)] * k
        assert imputed[-k:] == [True] * k and not any(imputed[:-k])
        # What the neural window frame reads for the same rows.
        assert values[-1] == pytest.approx(causal_impute(y)[0].iloc[-1], rel=1e-9)

    def test_a_60_bin_tail_reads_like_the_neural_window_frame(self):
        y = _house_load()
        y.iloc[-60:] = np.nan
        values, _ = _seed_lag_buffer(y, None, y.index[-1], 97)
        assert values == pytest.approx(causal_impute(y)[0].iloc[-97:].tolist(), rel=1e-9)
        # The 37 measured readings are returned as read.
        assert values[:37] == y.iloc[-97:-60].tolist()

    def test_a_gap_in_the_buffer_reads_what_training_imputed_its_lags_with(self):
        """An outage inside the history: the buffer seeded at t-1 holds,
        for every lag reaching into it, the value resolve_missingness
        imputed that lag column with at row t."""
        y = _house_load(trend=1.5)
        y.iloc[-50:-30] = np.nan
        df = pd.DataFrame({"y": y})
        exp = ExperimentCfg(name="x", target_entity="sensor.x",
                            interval_minutes=30, days_history=14)
        combined, _ = _supervised_frame(
            df, build_features(df, target_col="y", interval_minutes=30), exp,
        )
        lags = [k for k in list(range(1, 13)) + [48, 96] if f"y_lag_{k}" in combined]
        checked = 0
        for t in combined.index[-150:]:
            pos = y.index.get_loc(t)
            values, imputed = _seed_lag_buffer(y, None, y.index[pos - 1], 97)
            for k in lags:
                if np.isnan(y.iloc[pos - k]):
                    assert imputed[-k]
                    assert values[-k] == pytest.approx(
                        combined.loc[t, f"y_lag_{k}"], rel=0, abs=1e-6), (t, k)
                    checked += 1
        assert checked >= 50

    def test_a_measured_buffer_is_returned_as_read(self):
        y = _house_load()
        y.iloc[100:140] = np.nan    # an old gap, before the buffer
        values, imputed = _seed_lag_buffer(y, None, y.index[-1], 97)
        assert values == y.iloc[-97:].tolist() and not any(imputed)

    def test_the_cached_tick_reads_the_tail_like_the_window_frame(self, tmp_path):
        """A subtracted sensor gone for 30.5 h (60 bins): the tree's lags
        across the tail read what the neural window frame reads there."""
        stop = NOW_NAIVE - pd.Timedelta(hours=30, minutes=30)
        rows = {
            POWER: _rows(NOW_NAIVE - pd.Timedelta(minutes=3), _load),
            EV: _rows(stop, _ev),
        }
        exp = _exp("lightgbm", target_entity=POWER, units="W",
                   load_subtract=[SubtractCfg(entity_id=EV, source="interval",
                                              on_missing="drop")])
        app = _app(tmp_path, exp, rows, {})
        df, combined, win = _fresh(app, exp)
        assert _unmeasured_tail(df) == 60 and combined.index[-1] == stop
        X = _x_rows(app, exp, _forecast(app, exp))
        tail_value = float(win.loc[GRID_END, "target"])
        assert tail_value == pytest.approx(float(df["y"].dropna().median()), rel=1e-6)
        assert X["y_lag_1"].iloc[0] == pytest.approx(tail_value, rel=1e-6)
        assert X["y_lag_12"].iloc[0] == pytest.approx(tail_value, rel=1e-6)
        # A day ago is still inside the tail; two days ago is measured.
        assert X["y_lag_48"].iloc[0] == pytest.approx(tail_value, rel=1e-6)
        assert X["y_lag_96"].iloc[0] == pytest.approx(
            float(df["y"][GRID_END - 95 * STEP]), rel=1e-6)


# ---------------------------------------------------------------------
# What the design note says about y_missing on the tail
# ---------------------------------------------------------------------

class TestTailTargetFlag:
    def test_flagged_only_once_a_retrain_saw_the_stall(self, tmp_path, caplog):
        """Fitted while the counter was healthy: no y_missing, so the tail
        is read unflagged and each tick until the next retrain logs the
        dropped-indicator WARNING. A retrain during the stall pins
        y_missing, constant 0 on every training row (no surviving row's
        lags reach a trailing stall), and the WARNING stops."""
        clock = _Clock(NOW - timedelta(days=1))
        exp, rows, states = T._stuck_counter("lightgbm")
        app = _app_at(tmp_path, exp, rows, states, clock)
        cache = _retrain_at(app, exp, clock, NOW - timedelta(days=1))
        assert TARGET_MISSING_COLUMN not in cache["feature_cols"]

        def _dropped(when):
            caplog.clear()
            with caplog.at_level(logging.WARNING, logger="ml_forecast_lab.preprocessing"):
                fc = _tick(app, exp, clock, when)
            assert fc.last_ts == pd.Timestamp(when).tz_convert(None) - STEP
            return sum("were measured but are not in the trained model's "
                       "feature set" in r.getMessage() for r in caplog.records)

        assert [_dropped(NOW), _dropped(NOW + timedelta(minutes=30))] == [1, 1]
        cache = _retrain_at(app, exp, clock, NOW + timedelta(minutes=30))
        assert TARGET_MISSING_COLUMN in cache["missing_indicators"]
        assert float(cache["combined"][TARGET_MISSING_COLUMN].abs().sum()) == 0.0
        assert _dropped(NOW + timedelta(minutes=60)) == 0
