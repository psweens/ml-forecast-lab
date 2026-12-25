"""Target labels, checked against loads whose true use is known (v2.59.0).

Every scenario feeds the app a sensor that follows a simple rule, so the value
of each grid interval can be worked out by hand and compared with the label
the app trains on, scores against, or feeds to a model.

Defects pinned (all live in v2.59.0; each is an ``xfail`` until it is fixed):

- Home Assistant records a sensor only when its value changes, but a power
  target's interval label is the plain mean of the recorded rows. A load that
  reports often while on and once when it goes off is labelled near its peak,
  and the accuracy figures use the same mean.
- ``gap_handling: interpolate`` fills the first ``gap_max_minutes`` of a gap of
  any length with a ramp to the reading after it. Longer gaps are documented to
  stay unmeasured.
- The interval still in progress is handed to the model as a complete one. For
  a counter that is a partial sum, so forecasts issued early in an interval
  come out low.
- ``outlier_method: mad`` clips an intermittent target just above its
  background level and removes most of its use, although it is documented as
  the gentler choice.
- ``load_subtract`` takes an energy counter's kWh per interval off a power
  target's kW, so only a fraction of the load is removed.

Tests without the marker are controls: the same check with the trigger taken
away.
"""
from __future__ import annotations

import asyncio
import importlib
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

import ml_forecast_lab.db as db_module
from ml_forecast_lab.config import AppConfig, ExperimentCfg, SubtractCfg
from ml_forecast_lab.covariates import CovariateResolver
from ml_forecast_lab.db import HistoryDB
from ml_forecast_lab.main import MLForecastLabApp
from ml_forecast_lab.models.registry import ModelRegistry
from ml_forecast_lab.preprocessing import LoadSubtractError
from tests.synthetic import intermittent_demand

INTERVAL = 30
TARGET = "sensor.target"
# Passed to the pipeline as its wall clock; nothing here reads the real one.
NOW = datetime(2026, 3, 20, 12, 0, tzinfo=timezone.utc)


# ---------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------

def _run(coro):
    return asyncio.run(coro)


class _StubHA:
    """Serves synthetic recorder rows per entity, sliced to the requested
    window, plus each entity's unit and its state at ``now``."""

    def __init__(self, rows_by_entity, units=None):
        self.rows_by_entity = {
            entity: ([pd.Timestamp(r["last_changed"]) for r in rows], rows)
            for entity, rows in rows_by_entity.items()
        }
        self.units = units or {}
        self.now = pd.Timestamp(NOW)

    async def get_history(self, entity_id, start, end, include_attributes=False):
        s, e = pd.Timestamp(start), pd.Timestamp(end)
        s = s.tz_localize("UTC") if s.tzinfo is None else s
        e = e.tz_localize("UTC") if e.tzinfo is None else e
        stamps, rows = self.rows_by_entity.get(entity_id, ([], []))
        return [r for t, r in zip(stamps, rows) if s <= t <= e]

    async def get_state_object(self, entity_id):
        stamps, rows = self.rows_by_entity.get(entity_id, ([], []))
        past = [r for t, r in zip(stamps, rows) if t <= self.now]
        if not past:
            return None
        unit = self.units.get(entity_id)
        return {
            "entity_id": entity_id,
            "state": past[-1]["state"],
            "attributes": {"unit_of_measurement": unit} if unit else {},
        }

    async def get_state(self, entity_id, default=None, attribute=None):
        obj = await self.get_state_object(entity_id)
        if obj is None:
            return default
        if attribute:
            return obj["attributes"].get(attribute, default)
        return obj["state"]


def _rows(stamps, values, on_change=True):
    """History rows as Home Assistant's recorder keeps them: a reading equal
    to the one before it is not stored unless ``on_change`` is off."""
    out, previous = [], None
    for t, v in zip(stamps, values):
        state = v if isinstance(v, str) else f"{v:.4f}"
        if on_change and state == previous:
            continue
        previous = state
        out.append({"last_changed": t.isoformat(), "state": state})
    return out


def _exp(**kw):
    params = dict(
        name="labels", target_entity=TARGET, interval_minutes=INTERVAL,
        days_history=2, models_enabled=["lightgbm"], mode="production",
        # Labels are compared with a known answer, so nothing is clipped; and
        # cache pruning never reaches the fixed ``NOW``.
        outlier_method="off", max_age=36500,
    )
    params.update(kw)
    return ExperimentCfg(**params)


def _make_app(tmp_db, exp_cfg, rows_by_entity, units=None):
    app = MLForecastLabApp()
    app.history_db = HistoryDB(tmp_db)
    app.ha_interface = _StubHA(rows_by_entity, units)
    app.config = AppConfig(experiments=[exp_cfg])
    app.covariate_resolver = CovariateResolver(
        app.ha_interface,
        history_db=app.history_db,
        retention_provider=app._retention_days_for_table,
    )
    return app


def _labels(tmp_db, exp_cfg, rows_by_entity, units=None):
    """The target column every pipeline (benchmark, tuning, retrain, forecast)
    starts from."""
    app = _make_app(tmp_db, exp_cfg, rows_by_entity, units)
    return _run(app._fetch_and_preprocess(exp_cfg, now=NOW))["y"]


# ---------------------------------------------------------------------
# A power label is the average over time, not over recorder rows
# ---------------------------------------------------------------------

SAMPLE_SECONDS = 20


def _switching_load(shape, days=2):
    """A load that switches on and off, as read every ``SAMPLE_SECONDS``:
    ``(timestamps, kW)``. Each half-hour holds at least one change."""
    start = pd.Timestamp(NOW) - pd.Timedelta(days=days)
    n = days * 86400 // SAMPLE_SECONDS
    stamps = start + pd.to_timedelta(np.arange(n) * SAMPLE_SECONDS, unit="s")
    minute = np.arange(n) * SAMPLE_SECONDS / 60.0
    if shape == "noisy_when_on":
        # 2 kW for the first ten minutes, reading 1.995 or 2.005 in turn.
        kw = np.where(minute % 30 < 10, 1.995 + 0.01 * (np.arange(n) % 2), 0.0)
    elif shape == "short_pulse":
        kw = np.where((minute % 30 >= 10) & (minute % 30 < 13), 3.0, 0.0)
    elif shape == "held_across_the_boundary":
        # On from minute 25 of one half-hour to minute 20 of the next.
        kw = np.where((minute % 60 >= 25) & (minute % 60 < 50), 3.0, 0.0)
    else:
        raise ValueError(shape)
    return stamps, kw


def _average_power(kw):
    """Mean kW of each half-hour of an evenly sampled load."""
    return kw.reshape(-1, INTERVAL * 60 // SAMPLE_SECONDS).mean(axis=1)


SHAPES = ["noisy_when_on", "short_pulse", "held_across_the_boundary"]


def _assert_labels_are_average_power(tmp_db, shape, on_change):
    stamps, kw = _switching_load(shape)
    y = _labels(tmp_db, _exp(), {TARGET: _rows(stamps, kw, on_change)})
    truth = pd.Series(
        _average_power(kw),
        index=pd.date_range(stamps[0].tz_localize(None), periods=len(kw) // 90,
                            freq="30min"),
    )
    # The first interval has no reading before it to carry in.
    y, truth = y.reindex(truth.index).iloc[2:-1], truth.iloc[2:-1]
    assert y.notna().all()
    worst = float((y - truth).abs().max())
    assert worst <= 0.10 * kw.max(), (
        f"mean label {y.mean():.3f} kW against a true average of "
        f"{truth.mean():.3f} kW; worst interval off by {worst:.3f} kW"
    )


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "a power label is the plain mean of the recorded changes, not the average "
    "power over the interval"))
@pytest.mark.parametrize("shape", SHAPES)
def test_label_is_average_power_when_only_changes_are_recorded(tmp_db, shape):
    _assert_labels_are_average_power(tmp_db, shape, on_change=True)


@pytest.mark.parametrize("shape", SHAPES)
def test_label_is_average_power_when_every_reading_is_recorded(tmp_db, shape):
    """Control: the same loads with evenly spaced rows."""
    _assert_labels_are_average_power(tmp_db, shape, on_change=False)


def _error_of_a_perfect_power_forecast(tmp_db, monkeypatch, on_change):
    """MAE the Forecast Accuracy tab reports for a forecast that equals the
    load's average power in each interval."""
    class _Frozen(datetime):
        @classmethod
        def utcnow(cls):
            return NOW.replace(tzinfo=None)

        @classmethod
        def now(cls, tz=None):
            return NOW.astimezone(tz) if tz else NOW.replace(tzinfo=None)

    monkeypatch.setattr(db_module, "datetime", _Frozen)
    stamps, kw = _switching_load("noisy_when_on")
    exp = _exp()
    app = _make_app(tmp_db, exp, {TARGET: _rows(stamps, kw, on_change)})
    _run(app._fetch_and_preprocess(exp, now=NOW))  # stores the actuals
    db = app.history_db
    db.ensure_forecast_log_table()
    issued = pd.Timestamp(NOW).tz_localize(None) - pd.Timedelta(days=1)
    targets = pd.date_range(issued + pd.Timedelta(minutes=INTERVAL), periods=12,
                            freq=f"{INTERVAL}min")
    first = int((targets[0] - stamps[0].tz_localize(None)) / pd.Timedelta(minutes=INTERVAL))
    db.log_forecast(
        experiment=exp.name, issued_at=issued.to_pydatetime(),
        targets=list(targets),
        predictions=list(_average_power(kw)[first:first + 12]),
        model_name="perfect",
    )
    curve = db.get_forecast_accuracy(
        exp.name, db.actuals_table_for(exp), max_age_days=30,
        interval_minutes=INTERVAL, evaluation_mode="raw",
    )["lead_time_curve"]
    assert sum(curve["sample_count"]) == 12
    return float(np.mean(curve["mae"]))


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "accuracy compares a power forecast with the plain mean of the recorded "
    "changes, so a forecast of the true average power scores a large error"))
def test_perfect_power_forecast_scores_no_error(tmp_db, monkeypatch):
    mae = _error_of_a_perfect_power_forecast(tmp_db, monkeypatch, on_change=True)
    assert mae <= 0.20, f"a perfect forecast of a 2 kW load scored MAE {mae:.3f} kW"


def test_perfect_power_forecast_scores_no_error_on_even_readings(tmp_db, monkeypatch):
    """Control: the same load with evenly spaced rows."""
    assert _error_of_a_perfect_power_forecast(
        tmp_db, monkeypatch, on_change=False) <= 0.20


# ---------------------------------------------------------------------
# A gap longer than gap_max_minutes stays unmeasured
# ---------------------------------------------------------------------

def _outage_labels(tmp_db, hours, level_after=9.0, interval=INTERVAL):
    """Labels of the intervals wholly inside an outage: the sensor reads 1.0,
    goes unavailable at 06:00 and comes back ``hours`` later."""
    start = pd.Timestamp("2026-03-18 12:00", tz="UTC")
    down = pd.Timestamp("2026-03-19 06:00", tz="UTC")
    up = down + pd.Timedelta(hours=hours)
    stamps = pd.date_range(start, NOW, freq="2min")
    wobble = 0.01 * (np.arange(len(stamps)) % 2)
    values = [
        "unavailable" if down <= t < up
        else (1.0 if t < down else level_after) + w
        for t, w in zip(stamps, wobble)
    ]
    y = _labels(tmp_db, _exp(interval_minutes=interval),
                {TARGET: _rows(stamps, values)})
    inside = (y.index >= down.tz_localize(None)) & (y.index < up.tz_localize(None))
    assert inside.sum() == hours * 60 // interval
    assert y[~inside].notna().all()
    return y[inside]


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "interpolation fills the first gap_max_minutes of a longer gap with values "
    "that were never measured"))
@pytest.mark.parametrize("interval", [30, 5])
def test_long_outage_has_no_labels(tmp_db, interval):
    """``gap_max_minutes`` is 90 by default: "Gaps longer than this are left
    as NaN regardless of method"."""
    labels = _outage_labels(tmp_db, hours=6, interval=interval)
    invented = labels.dropna()
    assert invented.empty, (
        f"{len(invented)} of {len(labels)} intervals of a six-hour outage carry "
        f"a label, from {invented.iloc[0]:.2f} to {invented.iloc[-1]:.2f}"
    )


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "the values filled into a long gap lean towards the reading that ends it, "
    "so a later reading changes earlier labels"))
def test_reading_after_a_long_outage_does_not_change_labels_before_it(tmp_path):
    high = _outage_labels(str(tmp_path / "a.db"), hours=6, level_after=9.0)
    low = _outage_labels(str(tmp_path / "b.db"), hours=6, level_after=3.0)
    assert np.allclose(high, low, equal_nan=True), (
        f"labels hours before the sensor came back: {high.dropna().round(2).tolist()} "
        f"when it returned at 9.0, {low.dropna().round(2).tolist()} at 3.0"
    )


def test_short_outage_is_bridged(tmp_db):
    """Control: a gap within ``gap_max_minutes`` is filled, as documented."""
    labels = _outage_labels(tmp_db, hours=1)
    assert labels.notna().all()
    assert labels.between(1.0, 9.02).all()


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "a load that sits at zero for hours is labelled with a ramp up to its next "
    "session"))
def test_idle_load_is_not_labelled_as_running(tmp_db):
    """A 7 kW car charger, on from 19:00 to 22:00. It records nothing while
    idle, so an idle interval's label is 0 or absent, never power."""
    stamps = pd.date_range(NOW - timedelta(days=5), NOW, freq="1min")
    on = (stamps.hour >= 19) & (stamps.hour < 22)
    kw = np.where(on, 7.0 + 0.01 * (np.arange(len(stamps)) % 2), 0.0)
    y = _labels(tmp_db, _exp(days_history=5), {TARGET: _rows(stamps, kw)})
    idle = y[(y.index.hour < 19) | (y.index.hour >= 22)].dropna()
    running = idle[idle.abs() > 0.05 * 7.0]
    assert running.empty, (
        f"{len(running)} idle intervals are labelled as drawing up to "
        f"{running.max():.1f} kW; the first is {running.index[0]}"
    )


# ---------------------------------------------------------------------
# The interval in progress is not a complete one
# ---------------------------------------------------------------------

BACKENDS = {"lightgbm": "LightGBMModel", "nlinear": "NLinearModel"}
# Issue points: grid boundaries, two hours into a stretch of steady use.
BOUNDARIES = [pd.Timestamp("2026-03-20 14:00", tz="UTC"),
              pd.Timestamp("2026-03-21 14:00", tz="UTC"),
              pd.Timestamp("2026-03-22 14:00", tz="UTC")]
STEP_HOURS = 6


def _steady_use(cumulative, days=12):
    """A sensor whose power holds one level for six hours at a time. Returns
    its rows, one a minute, and the true value of each half-hour: kWh for a
    daily-reset counter, else kW."""
    end = BOUNDARIES[-1] + pd.Timedelta(hours=4)
    start = pd.Timestamp(NOW).floor("D") - pd.Timedelta(days=days)
    n = int((end - start) / pd.Timedelta(minutes=1))
    levels = np.random.default_rng(4).choice(
        [0.6, 1.2, 1.8, 2.4, 3.0], n // (60 * STEP_HOURS) + 1)
    # The levels that hold over the issue points.
    for i, b in enumerate(BOUNDARIES):
        block = int((b - start) / pd.Timedelta(hours=STEP_HOURS))
        levels[block] = [2.4, 1.8, 3.0][i]
    kw = np.repeat(levels, 60 * STEP_HOURS)[:n]
    # Read at half past each minute, so that ``m`` minutes into an interval
    # its rows cover exactly ``m`` minutes of use.
    stamps = start + pd.to_timedelta(np.arange(n) * 60 + 30, unit="s")
    grid = pd.date_range(start.tz_localize(None), periods=n // 30, freq="30min")
    mean_kw = pd.Series(kw[: len(grid) * 30].reshape(-1, 30).mean(axis=1), index=grid)
    if not cumulative:
        wobble = 0.002 * (np.arange(n) % 2)
        return _rows(stamps, kw + wobble), mean_kw
    used = np.cumsum(kw) / 60.0
    day = np.arange(n) // 1440
    at_midnight = np.concatenate([[0.0], used])[day * 1440]
    return _rows(stamps, used - at_midnight), mean_kw * INTERVAL / 60.0


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """``trained(backend, cumulative)``: an app holding a production model
    fitted by the app's own retrain, its cache entry and the true values."""
    done = {}

    def _train(backend, cumulative):
        key = (backend, cumulative)
        if key in done:
            return done[key]
        pytest.importorskip({"lightgbm": "lightgbm", "nlinear": "torch"}[backend])
        module = importlib.import_module(f"ml_forecast_lab.models.{backend}_backend")
        tmp = tmp_path_factory.mktemp(f"{backend}_{cumulative}")
        rows, truth = _steady_use(cumulative)
        exp = _exp(
            days_history=10, future_periods=8, models_enabled=[backend],
            production_model=backend, source_is_cumulative=cumulative,
            reset_daily=cumulative,
        )
        app = _make_app(str(tmp / "h.db"), exp, {TARGET: rows})
        app.config.model_overrides = {
            "lightgbm": {"n_estimators": 150, "learning_rate": 0.1},
            "nlinear": {"epochs": 8},
        }
        app.model_registry = ModelRegistry()
        app.model_registry.register(backend, getattr(module, BACKENDS[backend]))

        async def _noop(*a, **kw):
            return True

        prepare = app._prepare_training_frame
        train_at = (BOUNDARIES[0] - pd.Timedelta(hours=2)).to_pydatetime()

        async def _prepare_at(exp_cfg, now=None, **kw):
            return await prepare(exp_cfg, now=train_at, **kw)

        app._prepare_training_frame = _prepare_at
        app._publish_forecast_sensors = _noop
        app._publish_lifecycle_sensor = _noop
        app._persist_cached_model = lambda *a, **kw: None
        np.random.seed(0)
        if backend == "nlinear":
            importlib.import_module("torch").manual_seed(0)
        _run(app._retrain_and_cache(exp))
        # Each issue time below reads its history from Home Assistant alone,
        # so readings cached by a later one cannot reach an earlier one.
        app.history_db = None
        done[key] = app, app._cached_models[exp.name], truth
        return done[key]

    return _train


def _forecast_level(app, cache, truth, boundary, offset):
    """Forecast issued ``offset`` after a grid boundary for the two hours that
    follow the interval starting there, as a fraction of the true use. Use is
    steady from two hours before the boundary to the end of those two hours."""
    issued = boundary + offset
    app.ha_interface.now = issued
    fc = _run(app._compute_cached_forecast(cache, now=issued.to_pydatetime()))
    assert fc.status == "ok" and fc.used_fresh_frame
    targets = pd.date_range(
        (boundary + pd.Timedelta(minutes=INTERVAL)).tz_localize(None),
        periods=4, freq=f"{INTERVAL}min",
    )
    forecast = pd.Series(fc.y_pred, index=fc.ds_future).reindex(targets)
    assert forecast.notna().all()
    return float(forecast.mean() / truth.reindex(targets).mean())


BEFORE, AFTER = pd.Timedelta(seconds=-10), pd.Timedelta(minutes=2)


def _assert_two_minutes_change_nothing(trained, backend, cumulative):
    app, cache, truth = trained(backend, cumulative)
    before, after = (
        [_forecast_level(app, cache, truth, b, offset) for b in BOUNDARIES]
        for offset in (BEFORE, AFTER)
    )
    moved = max(abs(a - b) for a, b in zip(after, before))
    assert moved <= 0.10, (
        f"use is steady, yet the forecast for the same two hours goes from "
        f"{[round(v, 2) for v in before]} times the true use, issued ten "
        f"seconds before an interval ends, to {[round(v, 2) for v in after]} "
        f"times it two minutes into the next"
    )


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "the interval in progress is fed to the model as a complete one, so a "
    "counter's forecast drops whenever it is issued early in an interval"))
@pytest.mark.parametrize("backend", sorted(BACKENDS))
def test_counter_forecast_does_not_drop_early_in_an_interval(trained, backend):
    _assert_two_minutes_change_nothing(trained, backend, cumulative=True)


def test_power_forecast_does_not_drop_early_in_an_interval(trained):
    """Control: a power interval's label is a mean, which two minutes of
    steady use already give."""
    _assert_two_minutes_change_nothing(trained, "lightgbm", cumulative=False)


def test_counter_forecast_is_right_when_the_newest_interval_is_complete(trained):
    """Control: the model has learned that use holds its level."""
    app, cache, truth = trained("lightgbm", True)
    levels = [_forecast_level(app, cache, truth, b, BEFORE) for b in BOUNDARIES]
    assert all(0.85 <= level <= 1.15 for level in levels), levels


# ---------------------------------------------------------------------
# outlier_method: mad
# ---------------------------------------------------------------------

def _share_removed(tmp_path, rows, method, **kw):
    """Share of the target's total that ``outlier_method`` takes away."""
    exp = _exp(days_history=20, **kw)
    kept = _labels(str(tmp_path / f"{method}.db"),
                   _exp(days_history=20, outlier_method=method, **kw), {TARGET: rows})
    full = _labels(str(tmp_path / "off.db"), exp, {TARGET: rows})
    return 1.0 - float(kept.sum() / full.sum())


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "outlier_method mad clips an intermittent target just above its background "
    "and removes most of its use"))
def test_mad_keeps_the_use_of_an_intermittent_target(tmp_path):
    """A daily counter with a small background and draws in about a fifth of
    slots. ``mad`` is documented as "less aggressive than the quantile clip on
    heavy-tailed but legitimate data"."""
    slots, _ = intermittent_demand.slot_truth("2026-02-28 12:00", 20, seed=0)
    rows = intermittent_demand.recorder_rows(slots)
    kw = dict(source_is_cumulative=True, reset_daily=True)
    mad = _share_removed(tmp_path, rows, "mad", **kw)
    quantile = _share_removed(tmp_path, rows, "quantile", **kw)
    assert mad <= quantile + 0.10, (
        f"mad removed {mad:.0%} of the total use, the quantile clip {quantile:.1%}"
    )


def test_mad_keeps_the_total_of_an_evenly_spread_target(tmp_path):
    """Control: the same check on a target without a heavy tail."""
    stamps = pd.date_range(NOW - timedelta(days=20), NOW, freq="10min")
    rng = np.random.default_rng(0)
    values = 20.0 + 3.0 * np.sin(np.arange(len(stamps)) * 2 * np.pi / 144)
    rows = _rows(stamps, values + rng.normal(0, 0.5, len(stamps)))
    assert abs(_share_removed(tmp_path, rows, "mad")) <= 0.02


# ---------------------------------------------------------------------
# load_subtract with an energy counter under a power target
# ---------------------------------------------------------------------

def _house_without_the_charger(tmp_db, interval, source):
    """Net kW while a 3 kW car charger runs in a house that otherwise uses
    0.5 kW, or None if the app refuses to subtract the sensor from it."""
    stamps = pd.date_range(NOW - timedelta(days=4), NOW, freq="1min")
    n = len(stamps)
    charger = np.where((stamps.hour >= 1) & (stamps.hour < 5), 3.0, 0.0)
    used = np.concatenate([[0.0], np.cumsum(charger)[:-1]]) / 60.0
    minutes = np.asarray((stamps - stamps.floor("D")).total_seconds() // 60, dtype=int)
    at_midnight = used[np.maximum(np.arange(n) - minutes, 0)]
    readings = used - at_midnight if source == "cumulative_daily" else charger
    house = 0.5 + charger + 0.002 * (np.arange(n) % 2)
    exp = _exp(
        days_history=4, interval_minutes=interval,
        load_subtract=[SubtractCfg(entity_id="sensor.charger", source=source)],
    )
    try:
        y = _labels(
            tmp_db, exp,
            {TARGET: _rows(stamps, house),
             "sensor.charger": _rows(stamps, readings, on_change=False)},
            units={TARGET: "kW",
                   "sensor.charger": "kWh" if source == "cumulative_daily" else "kW"},
        )
    except LoadSubtractError:
        return None
    # The middle of the session, clear of the intervals at either end.
    return float(y[(y.index.hour >= 2) & (y.index.hour < 4)].mean())


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "an energy counter's kWh per interval is subtracted from a power target's "
    "kW, leaving most of the load in"))
@pytest.mark.parametrize("interval", [5, 15, 30])
def test_energy_counter_is_fully_removed_from_a_power_target(tmp_db, interval):
    net = _house_without_the_charger(tmp_db, interval, "cumulative_daily")
    assert net is None or net == pytest.approx(0.5, abs=0.15), (
        f"the house uses 0.5 kW besides the charger, but {net:.2f} kW is left "
        f"at {interval} minutes"
    )


@pytest.mark.parametrize("interval", [5, 15, 30])
def test_power_sensor_is_fully_removed_from_a_power_target(tmp_db, interval):
    """Control: the same charger measured in kW."""
    net = _house_without_the_charger(tmp_db, interval, "interval")
    assert net == pytest.approx(0.5, abs=0.15)
