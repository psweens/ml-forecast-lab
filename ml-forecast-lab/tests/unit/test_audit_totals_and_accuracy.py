"""Published totals and accuracy figures, checked with perfect forecasts (v2.59.0).

Every scenario is built so that the right answer is known in advance: the
sensor follows a simple rule, the forecast equals what the sensor then does,
and so a total must equal the day's use and an error must be zero.

Defects pinned (all live in v2.59.0; each is an ``xfail`` until it is fixed):

- ``sensor.mlfl_<name>_cumulative`` adds up power values without the interval
  length, so a constant 2 kW day reads 96 kW at 30 minutes and 192 at 15.
- The end-of-today total of a daily-reset counter leaves out the use between
  the issue time and the next grid bin, and counts slots that are already
  over on top of a reading that includes them.
- The same total ends the day at midnight in the app's own ``timezone``,
  which ships as UTC, although Home Assistant's zone is known.
- Daily running-total accuracy cuts every day in the window with today's UTC
  offset, so the days before a clock change end an hour late or early.
- Daily running-total accuracy starts a forecast from 0 when the counter
  logged nothing in the issue bin, and reads the day's last total from a bin
  average that can straddle the reset.
- The Forecast Comparison takes a per-interval solar energy forecast for a
  running total when days are short, and ranks a perfect one last.
- The Forecast Comparison drops the use a cumulative counter records after a
  quiet bin or in the bin of its reset.
- The Forecast Comparison scores power against the last reading of each bin,
  where the model is trained on the bin's mean.
- The typical level that "% of typical" divides by averages raw readings, so
  it depends on how often the sensor logs.

Tests without the marker are controls: the same check with the trigger taken
away.
"""
from __future__ import annotations

import asyncio
import datetime as datetime_module
import importlib
import logging
import textwrap
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

import ml_forecast_lab.db as db_module
import ml_forecast_lab.main as main_module
from ml_forecast_lab.config import AppConfig, ExperimentCfg
from ml_forecast_lab.covariates import CovariateResolver
from ml_forecast_lab.db import HistoryDB
from ml_forecast_lab.main import MLForecastLabApp
from ml_forecast_lab.models.registry import ModelRegistry

EXP = "demand"
ENTITY = "sensor.demand_today"
INTERVAL = 30


# ---------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------

_REAL_DATETIME = datetime_module.datetime


class _FrozenMeta(type):
    def __instancecheck__(cls, obj):
        return isinstance(obj, _REAL_DATETIME)


class _Clock:
    """A settable wall clock (tz-aware UTC in ``now``)."""

    def __init__(self, now):
        self.now = now

    def install(self, monkeypatch):
        clock = self

        class _Frozen(_REAL_DATETIME, metaclass=_FrozenMeta):
            @classmethod
            def now(cls, tz=None):
                return (clock.now.astimezone(tz) if tz is not None
                        else clock.now.replace(tzinfo=None))

            @classmethod
            def utcnow(cls):
                return clock.now.replace(tzinfo=None)

        # The web routes and one analytics query import ``datetime`` inside
        # the function; the others hold a module-level name.
        monkeypatch.setattr(datetime_module, "datetime", _Frozen)
        monkeypatch.setattr(db_module, "datetime", _Frozen)
        monkeypatch.setattr(main_module, "datetime", _Frozen)
        return self


def _steady_level(zone="UTC", per_hour=1.0):
    """A daily-reset counter fed at a constant rate: its reading at an instant
    is the time since local midnight."""
    tz = ZoneInfo(zone)

    def level(t):
        local = pd.Timestamp(t).tz_convert(tz)
        midnight = pd.Timestamp(local.date(), tz=tz)
        return per_hour * (local - midnight).total_seconds() / 3600.0

    return level


class _StubHA:
    """Home Assistant with one counter logging every five minutes, up to the
    clock's time or ``quiet_from`` if the counter stopped moving before it."""

    def __init__(self, clock, level, time_zone="UTC"):
        self.clock, self.level, self.time_zone = clock, level, time_zone
        self.quiet_from = None
        self.captured: dict = {}

    def _last_reading(self):
        now = pd.Timestamp(self.clock.now)
        return min(now, self.quiet_from) if self.quiet_from is not None else now

    async def get_history(self, entity_id, start, end, include_attributes=False):
        s, e = pd.Timestamp(start), pd.Timestamp(end)
        s = s.tz_localize("UTC") if s.tzinfo is None else s
        e = e.tz_localize("UTC") if e.tzinfo is None else e
        if entity_id != ENTITY:
            return []
        ts = pd.date_range(s.ceil("5min"), min(e, self._last_reading()), freq="5min")
        return [{"last_changed": t.isoformat(), "state": f"{self.level(t):.6f}"}
                for t in ts]

    async def get_state(self, entity_id, default=None, attribute=None):
        if entity_id != ENTITY or attribute is not None:
            return default
        return f"{self.level(self._last_reading()):.6f}"

    async def get_config(self):
        return {"time_zone": self.time_zone}

    async def set_state(self, entity_id, state, attributes=None):
        self.captured[entity_id] = (state, attributes or {})
        return True


def _exp(**kw):
    params = dict(
        name=EXP, target_entity=ENTITY, mode="production",
        interval_minutes=INTERVAL, future_periods=48, days_history=8,
        publish_prefix="mlfl_", publish_name=EXP, units="kWh",
        models_enabled=["lightgbm"], production_model="lightgbm",
        max_age=36500,
    )
    params.update(kw)
    return ExperimentCfg(**params)


def _app(exp, ha, tz=None):
    """An app whose configuration leaves ``timezone`` at its default unless
    ``tz`` is given."""
    app = MLForecastLabApp()
    app.ha_interface = ha
    app.config = AppConfig(
        experiments=[exp], model_overrides={"lightgbm": {"n_estimators": 20}},
        **({"timezone": tz} if tz else {}),
    )
    app.covariate_resolver = CovariateResolver(ha, history_db=None)
    return app


def _cumulative(ha):
    return ha.captured[f"sensor.mlfl_{EXP}_cumulative"]


@pytest.fixture
def db(tmp_db):
    h = HistoryDB(tmp_db)
    h.ensure_forecast_log_table()
    h.ensure_external_forecast_log_table()
    yield h
    h.close()


def _store(db, entity, times, values):
    table = db.safe_table_name(entity)
    db.store_history(table, pd.DataFrame({
        "ds": pd.DatetimeIndex(times), "value": np.asarray(values, dtype=float),
    }))
    return table


def _naive(index):
    return index.tz_convert("UTC").tz_localize(None) if index.tz else index


def _counter_rows(draws, days):
    """Change-only daily-reset counter: a reading of 0 at midnight and one
    after each draw. ``draws`` is ``[("HH:MM", amount), ...]``."""
    times, values = [], []
    for day in days:
        times.append(day)
        values.append(0.0)
        level = 0.0
        for at, amount in draws:
            level += amount
            times.append(day + pd.Timedelta(at + ":00"))
            values.append(level)
    return times, values


def _use_per_bin(draws, grid, interval=INTERVAL):
    """What a perfect forecast says for each grid bin."""
    use = {}
    for at, amount in draws:
        start = pd.Timedelta(at + ":00").floor(f"{interval}min")
        use[start] = use.get(start, 0.0) + amount
    return np.array([use.get(t - t.normalize(), 0.0) for t in grid])


# ---------------------------------------------------------------------
# The published running-total sensor: power targets
# ---------------------------------------------------------------------

# Size of a unit in kW or kWh.
_KILO = {"kW": 1.0, "W": 0.001, "kWh": 1.0, "Wh": 0.001}


def _publish_constant(monkeypatch, value, units, interval):
    """Publish 24 hours of a constant forecast; return state and unit of the
    running-total sensor."""
    now = datetime(2026, 11, 10, 9, 0, tzinfo=timezone.utc)
    clock = _Clock(now).install(monkeypatch)
    n = 1440 // interval
    exp = _exp(units=units, interval_minutes=interval, future_periods=n)
    ha = _StubHA(clock, _steady_level())
    app = _app(exp, ha)
    asyncio.run(app._publish_forecast_sensors(
        exp_cfg=exp, y_pred=np.full(n, value, dtype=np.float32),
        ds_future=pd.date_range(now, periods=n, freq=f"{interval}min").tz_localize(None),
        model_name="lightgbm", last_trained_iso="2026-11-10T00:00:00Z",
    ))
    state, attrs = _cumulative(ha)
    return float(state), attrs["unit_of_measurement"]


class TestRunningTotalOfAPowerForecast:
    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "The running total of a power forecast adds the kW or W values without "
        "the interval length and is published in a power unit."))
    @pytest.mark.parametrize("value,units,interval", [
        (2.0, "kW", 30), (2.0, "kW", 5), (2000.0, "W", 30),
    ])
    def test_total_is_the_energy_of_the_forecast(self, monkeypatch, value, units, interval):
        total, unit = _publish_constant(monkeypatch, value, units, interval)
        assert total * _KILO[unit] == pytest.approx(48.0, rel=0.01), (
            f"2 kW for 24 hours is 48 kWh; the sensor reads {total} {unit}"
        )
        assert unit in ("kWh", "Wh")

    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "The running total of a power forecast changes with the grid interval "
        "although the forecast power does not."))
    def test_total_does_not_depend_on_the_interval(self, monkeypatch):
        half_hourly, _ = _publish_constant(monkeypatch, 2.0, "kW", 30)
        quarter_hourly, _ = _publish_constant(monkeypatch, 2.0, "kW", 15)
        assert quarter_hourly == pytest.approx(half_hourly, rel=0.01)

    def test_energy_per_interval_is_already_an_energy(self, monkeypatch):
        """Control: values that are energy per interval add up as they are."""
        total, unit = _publish_constant(monkeypatch, 1.0, "kWh", 30)
        assert (total, unit) == (pytest.approx(48.0), "kWh")


# ---------------------------------------------------------------------
# The published running-total sensor: end of today
# ---------------------------------------------------------------------

DAY = pd.Timestamp("2026-11-10", tz="UTC")


@pytest.fixture(scope="class")
def steady_production(tmp_path_factory):
    """A production model trained on a counter that rises 1 kWh an hour, so
    its forecast is exact: 0.5 kWh in every half hour of the rest of the day."""
    mp = pytest.MonkeyPatch()
    clock = _Clock(DAY.to_pydatetime()).install(mp)
    models = tmp_path_factory.mktemp("models")
    mp.setattr(MLForecastLabApp, "_cached_model_dir",
               staticmethod(lambda name: models / name))
    exp = _exp(source_is_cumulative=True, reset_daily=True)
    ha = _StubHA(clock, _steady_level())
    app = _app(exp, ha)
    app.model_registry = ModelRegistry()
    app.model_registry.register("lightgbm", importlib.import_module(
        "ml_forecast_lab.models.lightgbm_backend").LightGBMModel)
    np.random.seed(0)
    asyncio.run(app._retrain_and_cache(exp))
    yield app, ha, clock
    mp.undo()


def _end_of_today(steady_production, at, quiet_from=None):
    """Run a production forecast at ``at``; return the published end-of-today
    total, the counter's reading then, and the forecast slots."""
    app, ha, clock = steady_production
    clock.now = (DAY + pd.Timedelta(at)).to_pydatetime()
    ha.quiet_from = DAY + pd.Timedelta(quiet_from) if quiet_from else None
    ha.captured.clear()
    assert asyncio.run(app._forecast_with_cached(EXP, now=clock.now)) == "ok"
    slots = ha.captured[f"sensor.mlfl_{EXP}_forecast"][1]["forecast"]
    # Only whole slots still to come: one that is under way at ``at`` may be
    # published for its remaining part.
    to_come = [p["value"] for p in slots
               if DAY + pd.Timedelta(at) <= pd.Timestamp(p["datetime"])
               < DAY + pd.Timedelta(days=1)]
    assert np.allclose(to_come, 0.5, atol=0.01), "the forecast itself must be exact"
    reading = asyncio.run(ha.get_state(ENTITY))
    return float(_cumulative(ha)[1]["end_of_today_value"]), float(reading)


class TestEndOfTodayAcrossTheIssueBin:
    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "The end-of-today total leaves out the use between the issue time and "
        "the start of the next grid bin."))
    @pytest.mark.parametrize("at", ["12:05:00", "12:15:00"])
    def test_an_exact_forecast_gives_the_days_total(self, steady_production, at):
        total, reading = _end_of_today(steady_production, at)
        assert total == pytest.approx(24.0, abs=0.12), (
            f"the counter reads {reading:.2f} at {at} and gains 1 kWh an hour "
            f"to 24 kWh; the sensor projects {total:.2f}"
        )

    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "Forecast slots that are already over are added to a counter reading "
        "that covers them when the counter has been quiet for under two bins."))
    def test_a_slot_already_over_is_not_added_to_the_reading(self, steady_production):
        # Last reading at 11:20; at 12:05 the forecast starts at 11:30.
        total, reading = _end_of_today(steady_production, "12:05:00", quiet_from="11:20:00")
        still_to_come = 24.0 - (12.0 + 5.0 / 60.0)
        assert total == pytest.approx(reading + still_to_come, abs=0.2)

    def test_issued_at_the_end_of_a_bin(self, steady_production):
        """Control: with no bin left to finish, the total is right."""
        total, _ = _end_of_today(steady_production, "12:29:00")
        assert total == pytest.approx(24.0, abs=0.12)


class TestEndOfTodayInHomeAssistantsZone:
    """The counter resets at midnight in Home Assistant's zone, and the app
    has read that zone at startup."""

    @staticmethod
    def _run(monkeypatch, caplog, zone, app_timezone, issued):
        clock = _Clock(issued).install(monkeypatch)
        ha = _StubHA(clock, _steady_level(zone), time_zone=zone)
        exp = _exp(source_is_cumulative=True, reset_daily=True)
        app = _app(exp, ha, tz=app_timezone)

        async def _served(self, sockets=None):
            return None

        monkeypatch.setattr(main_module.uvicorn.Server, "serve", _served)

        async def _start_and_publish():
            await app.start_web_server()
            # The first slot starts at the issue time, so nothing falls
            # between the reading and the forecast.
            await app._publish_forecast_sensors(
                exp_cfg=exp, y_pred=np.full(48, 0.5, dtype=np.float32),
                ds_future=pd.date_range(issued, periods=48, freq="30min").tz_localize(None),
                model_name="lightgbm", last_trained_iso="2026-11-01T00:00:00Z",
            )

        with caplog.at_level(logging.WARNING, logger="ml_forecast_lab"):
            asyncio.run(_start_and_publish())
        assert app.web_app.state.appstate.ha_time_zone == zone
        warned = any(r.levelno >= logging.WARNING and zone in r.getMessage()
                     for r in caplog.records)
        return float(_cumulative(ha)[1]["end_of_today_value"]), warned

    # 06:00 in Sydney; 20:00 in Los Angeles.
    CASES = [
        ("Australia/Sydney", datetime(2026, 11, 9, 19, 0, tzinfo=timezone.utc)),
        ("America/Los_Angeles", datetime(2026, 11, 11, 4, 0, tzinfo=timezone.utc)),
    ]

    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "With timezone left at its default the end-of-today total runs to UTC "
        "midnight, and nothing says that Home Assistant's zone differs."))
    @pytest.mark.parametrize("zone,issued", CASES)
    def test_default_timezone_ends_the_day_at_local_midnight_or_warns(
            self, monkeypatch, caplog, zone, issued):
        total, warned = self._run(monkeypatch, caplog, zone, None, issued)
        assert warned or total == pytest.approx(24.0, abs=0.6), (
            f"the counter reaches 24 kWh at midnight in {zone}; the sensor "
            f"projects {total:.1f} without a warning"
        )

    @pytest.mark.parametrize("zone,issued", CASES)
    def test_matching_timezone_setting(self, monkeypatch, caplog, zone, issued):
        """Control: the same forecast with the app's timezone set."""
        total, _ = self._run(monkeypatch, caplog, zone, zone, issued)
        assert total == pytest.approx(24.0, abs=0.6)


# ---------------------------------------------------------------------
# Daily running-total accuracy
# ---------------------------------------------------------------------

LONDON_YAML = textwrap.dedent(
    f"""\
    timezone: "Europe/London"
    experiments:
      - name: "{EXP}"
        target_entity: "{ENTITY}"
        mode: "production"
        source_is_cumulative: true
        reset_daily: true
        interval_minutes: {INTERVAL}
        models_enabled: ["lightgbm"]
    """
)


class TestAccuracyAcrossAClockChange:
    """Clocks in London went back on 2026-10-25."""

    CHANGE_DAY = pd.Timestamp("2026-10-25").date()

    def _end_of_day(self, db, tmp_path, monkeypatch, now):
        from fastapi.testclient import TestClient
        from ml_forecast_lab.web.app import ExperimentStatus, create_app

        _Clock(now).install(monkeypatch)
        level = _steady_level("Europe/London")
        end = pd.Timestamp(now)
        rows = pd.date_range(end - pd.Timedelta(days=9), end, freq="5min")
        _store(db, ENTITY, _naive(rows), [level(t) for t in rows])
        # An exact forecast every three hours for the next 24. None is issued
        # on the 25-hour day itself, so only ordinary days are judged.
        for issued in pd.date_range(end - pd.Timedelta(days=8), end, freq="3h"):
            if issued.tz_convert("Europe/London").date() == self.CHANGE_DAY:
                continue
            targets = _naive(pd.date_range(issued, periods=49, freq="30min")[1:])
            db.log_forecast(
                experiment=EXP, issued_at=_naive(pd.DatetimeIndex([issued]))[0],
                targets=list(targets), predictions=[0.5] * len(targets),
                model_name="lightgbm", model_version="v1",
            )

        cfg = tmp_path / "mlfl.yaml"
        cfg.write_text(LONDON_YAML)
        web = create_app(config_path=cfg)
        web.state.appstate.history_db = db
        web.state.appstate.ha_time_zone = "Europe/London"
        web.state.appstate.experiment_statuses[EXP] = ExperimentStatus(
            name=EXP, target_entity=ENTITY, mode="production",
        )
        r = TestClient(web).get(
            f"/experiment/{EXP}/forecast-accuracy",
            params={"mode": "daily_cumulative", "days": 14},
        )
        assert r.status_code == 200
        eod = r.json()["end_of_day"]
        assert eod["sample_count"] >= 40
        return eod

    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "Days before a clock change are cut with the current UTC offset, so "
        "their end-of-day total is read just after the counter has reset."))
    def test_exact_forecast_over_a_window_with_a_clock_change(
            self, db, tmp_path, monkeypatch):
        eod = self._end_of_day(
            db, tmp_path, monkeypatch, datetime(2026, 10, 28, 12, 0, tzinfo=timezone.utc))
        assert eod["mae"] <= 1.2, (
            f"every forecast was exact on a 24 kWh day; the tab reports {eod}"
        )

    def test_exact_forecast_over_a_window_without_one(self, db, tmp_path, monkeypatch):
        """Control: the same window, ending the day before the change."""
        eod = self._end_of_day(
            db, tmp_path, monkeypatch, datetime(2026, 10, 24, 12, 0, tzinfo=timezone.utc))
        assert eod["mae"] <= 1.2


# Six draws a day, two of them in neighbouring bins.
HOT_WATER = [("06:10", 1.2), ("07:40", 1.6), ("08:05", 0.4), ("12:20", 0.8),
             ("18:10", 2.6), ("21:40", 1.4)]
HOT_WATER_DAY = 8.0


class TestDailyRunningTotalAccuracy:
    NOW = datetime(2026, 11, 15, 0, 30, tzinfo=timezone.utc)

    def _score(self, db, table, interval=INTERVAL, offset=0.0):
        return db.get_forecast_accuracy(
            EXP, table, max_age_days=30, interval_minutes=interval,
            evaluation_mode="daily_cumulative", day_offset_hours=offset,
            cumulative_source=True,
        )

    def _score_hot_water(self, db, monkeypatch):
        """Exact forecasts, issued in bins in which nothing is drawn."""
        _Clock(self.NOW).install(monkeypatch)
        days = pd.date_range("2026-11-04", periods=11, freq="D")
        table = _store(db, ENTITY, *_counter_rows(HOT_WATER, days))
        for day in days[1:]:
            for hour in (10, 15, 20):
                issued = day + pd.Timedelta(hours=hour)
                targets = pd.date_range(issued, periods=49, freq="30min")[1:]
                db.log_forecast(
                    experiment=EXP, issued_at=issued, targets=list(targets),
                    predictions=list(_use_per_bin(HOT_WATER, targets)),
                    model_name="lightgbm", model_version="v1",
                )
        return self._score(db, table)

    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "A forecast issued in a bin without a counter reading is scored as if "
        "nothing had been used that day."))
    def test_quiet_counter_scores_an_exact_forecast_at_zero(self, db, monkeypatch):
        curve = self._score_hot_water(db, monkeypatch)["lead_time_curve"]
        assert curve["mae"], "no lead was scored"
        assert max(curve["mae"]) <= 0.02 * HOT_WATER_DAY, (
            f"every forecast was exact; errors by lead: "
            f"{dict(zip(curve['lead_minutes'], curve['mae']))}"
        )

    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "The end-of-day error has no samples when the counter does not move in "
        "the last bin of the day."))
    def test_quiet_counter_has_an_end_of_day_error(self, db, monkeypatch):
        eod = self._score_hot_water(db, monkeypatch)["end_of_day"]
        assert eod["sample_count"] >= 20
        assert eod["mae"] <= 0.02 * HOT_WATER_DAY
        assert eod["mean_actual"] == pytest.approx(HOT_WATER_DAY, abs=0.2)

    def _score_steady(self, db, monkeypatch, zone, interval, offset):
        _Clock(self.NOW).install(monkeypatch)
        level = _steady_level(zone)
        end = pd.Timestamp(self.NOW)
        rows = pd.date_range(end - pd.Timedelta(days=8), end, freq="5min")
        table = _store(db, ENTITY, _naive(rows), [level(t) for t in rows])
        for issued in pd.date_range((end - pd.Timedelta(days=7)).floor("D"), end, freq="3h"):
            targets = _naive(pd.date_range(
                issued, periods=1440 // interval + 1, freq=f"{interval}min")[1:])
            db.log_forecast(
                experiment=EXP, issued_at=_naive(pd.DatetimeIndex([issued]))[0],
                targets=list(targets), predictions=[interval / 60.0] * len(targets),
                model_name="lightgbm", model_version="v1",
            )
        return self._score(db, table, interval, offset)["end_of_day"]

    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "In a half-hour zone the last hourly bin of the day averages readings "
        "from before and after the counter's reset."))
    def test_reset_inside_the_last_bin_of_the_day(self, db, monkeypatch):
        eod = self._score_steady(db, monkeypatch, "Asia/Kolkata", 60, 5.5)
        assert eod["sample_count"] >= 40
        assert eod["mae"] <= 2.4, (
            f"every forecast was exact on a 24 kWh day; the tab reports {eod}"
        )

    def test_dense_counter_with_the_reset_on_a_bin_edge(self, db, monkeypatch):
        """Control: a reading in every bin and no bin across the reset."""
        eod = self._score_steady(db, monkeypatch, "UTC", 30, 0.0)
        assert eod["sample_count"] >= 40
        assert eod["mae"] <= 0.1


# ---------------------------------------------------------------------
# Forecast Comparison
# ---------------------------------------------------------------------

COMPARISON_NOW = datetime(2026, 12, 21, 0, 0, tzinfo=timezone.utc)


def _log_daily(db, grid, values):
    """The app's forecast, issued each midnight for the day ahead."""
    s = pd.Series(np.asarray(values, dtype=float), index=grid)
    for day, part in s.groupby(s.index.normalize()):
        db.log_forecast(
            experiment=EXP, issued_at=day, targets=list(part.index),
            predictions=list(part.values), model_name="lightgbm", model_version="v1",
        )


def _log_external_daily(db, source, grid, values):
    s = pd.Series(np.asarray(values, dtype=float), index=grid)
    for day, part in s.groupby(s.index.normalize()):
        db.log_external_forecast(EXP, source, day, list(part.index), list(part.values))


def _external(entity, **kw):
    spec = {"entity": entity, "source": entity, "table": None, "mode": "attribute",
            "scale": None, "is_cumulative": None, "label": entity, "unit": "kWh",
            "unit_explicit": False}
    spec.update(kw)
    return spec


def _compare(db, table, externals, evaluation_mode, target_unit, analysis_mode="per_interval"):
    return db.get_external_forecast_comparison(
        EXP, table, externals, max_age_days=30, interval_minutes=INTERVAL,
        evaluation_mode=evaluation_mode, analysis_mode=analysis_mode,
        target_unit=target_unit,
    )


class TestComparisonOfASolarForecast:
    """A PV target in kW and an exact external forecast in kWh per half hour,
    against an app forecast that is 30 % low."""

    GRID = pd.date_range("2026-12-01", periods=20 * 48, freq="30min")

    def _pv(self, daylight_hours):
        hour = self.GRID.hour + self.GRID.minute / 60.0 + 0.25
        phase = (hour - 12.0) / daylight_hours + 0.5
        return np.where((phase > 0) & (phase < 1), 3.0 * np.sin(np.pi * phase), 0.0)

    def _run(self, db, monkeypatch, daylight_hours, cumulative=False):
        _Clock(COMPARISON_NOW).install(monkeypatch)
        power = self._pv(daylight_hours)
        table = _store(db, "sensor.pv_power", self.GRID, power)
        _log_daily(db, self.GRID, 0.7 * power)
        energy = pd.Series(power * INTERVAL / 60.0, index=self.GRID)
        if cumulative:
            energy = energy.groupby(energy.index.normalize()).cumsum()
        _log_external_daily(db, "sensor.pv_forecast", self.GRID, energy)
        res = _compare(db, table, [_external("sensor.pv_forecast")], "raw", "kW")
        return res["comparisons"][0], float(power.mean())

    @staticmethod
    def _assert_exact_external_wins(comparison, mean_power):
        h2h = comparison["head_to_head"]
        assert h2h["external"]["mae"] <= 0.02 * mean_power, (
            f"the external forecast is exact; it scores "
            f"{h2h['external']['mae']} against {h2h['app']['mae']} for one that "
            f"is 30 % low (read as a running total: {comparison['auto_cumulative']})"
        )
        assert h2h["winner"] == "external"

    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "A per-interval solar forecast is mostly night zeros on short days and "
        "is taken for a running total, so an exact one is scored as wrong."))
    @pytest.mark.parametrize("daylight_hours", [8, 9])
    def test_exact_forecast_wins_on_short_days(self, db, monkeypatch, daylight_hours):
        self._assert_exact_external_wins(*self._run(db, monkeypatch, daylight_hours))

    def test_exact_forecast_wins_on_long_days(self, db, monkeypatch):
        """Control: the same forecasts with 12 hours of daylight."""
        self._assert_exact_external_wins(*self._run(db, monkeypatch, 12))

    def test_a_running_total_is_still_recognised_on_short_days(self, db, monkeypatch):
        """Control: an energy-today forecast is differenced, as documented."""
        comparison, mean_power = self._run(db, monkeypatch, 8, cumulative=True)
        assert comparison["auto_cumulative"] is True
        self._assert_exact_external_wins(comparison, mean_power)


class TestComparisonOnACumulativeTarget:
    DAYS = pd.date_range("2026-12-08", periods=13, freq="D")
    GRID = pd.date_range("2026-12-08", periods=13 * 48, freq="30min")

    def _run(self, db, monkeypatch, analysis_mode, dense):
        """An exact app forecast, and an external one that adds 0.2 kWh to
        every bin."""
        _Clock(COMPARISON_NOW).install(monkeypatch)
        times, values = _counter_rows(HOT_WATER, self.DAYS)
        if dense:
            # The same counter, logging its level every five minutes too.
            level = pd.Series(values, index=pd.DatetimeIndex(times))
            steps = pd.date_range(self.GRID[0], periods=13 * 288, freq="5min")
            level = level.reindex(level.index.union(steps)).ffill()
            times, values = level.index, level.values
        table = _store(db, ENTITY, times, values)
        use = _use_per_bin(HOT_WATER, self.GRID)
        _log_daily(db, self.GRID, use)
        _log_external_daily(db, "sensor.other_forecast", self.GRID, use + 0.2)
        return _compare(
            db, table, [_external("sensor.other_forecast", is_cumulative=False)],
            "increment", "kWh", analysis_mode,
        )

    def _recorded_use(self, res):
        scored = pd.Series(res["overlay"]["actual_scored"], dtype=float)
        return float(scored.sum()) / len(self.DAYS)

    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "The comparison leaves out the use a counter records after a quiet "
        "bin, so its actuals add up to less than the counter counted."))
    def test_actuals_add_up_to_the_counters_use(self, db, monkeypatch):
        res = self._run(db, monkeypatch, "per_interval", dense=False)
        assert self._recorded_use(res) == pytest.approx(HOT_WATER_DAY, rel=0.02)

    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "In the running-total view an exact forecast is scored as reading high, "
        "because the use after quiet bins is missing from the actuals."))
    def test_exact_forecast_has_no_error_in_the_running_total_view(self, db, monkeypatch):
        app = self._run(db, monkeypatch, "cumulative", dense=False)["app_self"]
        assert app["mae"] <= 0.02 * HOT_WATER_DAY, (
            f"the forecast was exact; the comparison reports {app}"
        )

    @pytest.mark.parametrize("analysis_mode", ["per_interval", "cumulative"])
    def test_counter_with_a_reading_in_every_bin(self, db, monkeypatch, analysis_mode):
        """Control: the same use from a counter that also logs while idle."""
        res = self._run(db, monkeypatch, analysis_mode, dense=True)
        assert res["app_self"]["mae"] <= 0.02 * HOT_WATER_DAY
        if analysis_mode == "per_interval":
            assert self._recorded_use(res) == pytest.approx(HOT_WATER_DAY, rel=0.02)


class TestComparisonOnAPowerTarget:
    """A house load whose heater runs for part of every half hour."""

    GRID = pd.date_range("2026-12-08", periods=13 * 48, freq="30min")

    def _run(self, db, monkeypatch, heater_minutes):
        _Clock(COMPARISON_NOW).install(monkeypatch)
        rows = pd.date_range(self.GRID[0], periods=len(self.GRID) * 30, freq="1min")
        load = np.where(rows.minute % 30 < heater_minutes, 3.0, 0.2)
        # A slow change through the day, so that bins differ.
        load = load + 0.5 * np.sin(2 * np.pi * rows.hour.to_numpy() / 24.0) + 0.5
        table = _store(db, "sensor.house_power", rows, load)
        mean = pd.Series(load, index=rows).resample("30min").mean()
        _log_daily(db, self.GRID, mean.reindex(self.GRID))
        res = _compare(db, table, [_external("sensor.other_forecast")], "raw", "kW")
        accuracy = db.get_forecast_accuracy(
            EXP, table, max_age_days=30, interval_minutes=INTERVAL, evaluation_mode="raw")
        return res["app_self"], accuracy["lead_time_curve"]["mae"], float(mean.mean())

    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "The comparison scores a power forecast against the last reading in "
        "each bin instead of the bin's mean, which the model is trained on."))
    def test_forecast_of_the_bin_mean_has_no_error(self, db, monkeypatch):
        app, accuracy_mae, typical = self._run(db, monkeypatch, heater_minutes=10)
        assert app["mae"] <= 0.02 * typical, (
            f"the forecast equals every bin's mean and the accuracy tab reports "
            f"{max(accuracy_mae)}; the comparison reports {app}"
        )

    def test_the_accuracy_tab_scores_the_same_forecast_at_zero(self, db, monkeypatch):
        """Control: the same forecast and readings in the accuracy tab."""
        _, accuracy_mae, typical = self._run(db, monkeypatch, heater_minutes=10)
        assert max(accuracy_mae) <= 0.02 * typical

    def test_load_that_is_level_within_a_bin(self, db, monkeypatch):
        """Control: with no variation inside a bin, mean and last agree."""
        app, _, typical = self._run(db, monkeypatch, heater_minutes=0)
        assert app["mae"] <= 0.02 * typical


# ---------------------------------------------------------------------
# Accuracy tab: the typical level
# ---------------------------------------------------------------------

class TestTypicalLevel:
    """An appliance at 40 W that draws 2 kW between 18:00 and 19:00."""

    MEAN = (23 * 40.0 + 2000.0) / 24.0
    GRID = pd.date_range("2026-11-05", periods=10 * 48, freq="30min")

    def _typical(self, db, monkeypatch, active_seconds):
        """The typical level when the sensor logs every five minutes while
        idle and every ``active_seconds`` while drawing 2 kW."""
        _Clock(datetime(2026, 11, 15, 0, 0, tzinfo=timezone.utc)).install(monkeypatch)
        rows = pd.date_range(self.GRID[0], periods=10 * 288, freq="5min")
        rows = rows[rows.hour != 18]
        for day in pd.date_range(self.GRID[0], periods=10, freq="D"):
            rows = rows.append(pd.date_range(
                day + pd.Timedelta(hours=18), day + pd.Timedelta(hours=19),
                freq=f"{active_seconds}s", inclusive="left"))
        rows = rows.sort_values()
        table = _store(db, "sensor.appliance", rows,
                       np.where(rows.hour == 18, 2000.0, 40.0))
        _log_daily(db, self.GRID, np.full(len(self.GRID), self.MEAN))
        return db.get_forecast_accuracy(
            EXP, table, max_age_days=30, interval_minutes=INTERVAL,
            evaluation_mode="raw",
        )["typical_interval_demand"]

    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "The typical level averages raw readings, so a sensor that logs more "
        "often while active has its errors divided by too large a number."))
    def test_typical_level_is_the_mean_over_intervals(self, db, monkeypatch):
        typical = self._typical(db, monkeypatch, active_seconds=10)
        assert typical == pytest.approx(self.MEAN, rel=0.05)

    def test_sensor_that_logs_at_an_even_rate(self, db, monkeypatch):
        """Control: the same power, logged every five minutes throughout."""
        typical = self._typical(db, monkeypatch, active_seconds=300)
        assert typical == pytest.approx(self.MEAN, rel=0.05)
