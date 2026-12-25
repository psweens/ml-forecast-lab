"""v2.61.0: ``load_subtract`` sensors' history is cached like the target's.

Each subtracted sensor's whole ``days_history`` window was fetched from Home
Assistant on every run and never kept, while the target and every covariate
are cached in SQLite. An experiment with ``load_subtract`` could therefore
use only as much history as HA's recorder keeps (10 days by default): once
the recorder purged a day, that day's target rows were dropped
(``on_missing: drop``) or trained on with nothing taken off
(``on_missing: zero``), although the target's own cached history reached
back months.

The sensors now go through the covariate cache
(``CovariateResolver.fetch_entity_history``) in the bare entity table the
target uses, so only the rows newer than the cache are fetched, a sensor
that is another experiment's target reads that experiment's history, and
the table is kept for the largest ``max_age`` of any experiment referencing
the entity. When HA fails and only cached rows are served, the series uses
them, but the net-actuals table and today's seed stay as the last complete
fetch left them, as they do for a sensor that failed outright. Replay
bundles record and replay the new reads strictly.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from ml_forecast_lab import replay
from ml_forecast_lab.config import AppConfig, ExperimentCfg, SubtractCfg
from ml_forecast_lab.covariates import CovariateResolver
from ml_forecast_lab.db import HistoryDB
from ml_forecast_lab.main import MLForecastLabApp

INTERVAL = 30
LOAD = "sensor.house_load_today"
EV = "sensor.ev_energy_today"
GROSS_PER_BIN = 1.0
EV_PER_BIN = 0.4
NET_PER_BIN = GROSS_PER_BIN - EV_PER_BIN
NOW = datetime(2026, 10, 20, 14, 0, tzinfo=timezone.utc)
# HA's recorder after a purge: only the last two days.
RECORDER_FLOOR = pd.Timestamp("2026-10-18 14:00:00", tz="UTC")


def _run(coro):
    return asyncio.run(coro)


def _exp(on_missing: str = "zero", **kw) -> ExperimentCfg:
    params = dict(
        name="house_load", target_entity=LOAD, days_history=4,
        interval_minutes=INTERVAL, models_enabled=["lightgbm"],
        source_is_cumulative=True, reset_daily=True,
        future_periods=4, publish_prefix="mlfl_", publish_name="house_load",
        mode="production", units="kWh",
        load_subtract=[SubtractCfg(
            entity_id=EV, source="cumulative_daily", on_missing=on_missing,
        )],
    )
    params.update(kw)
    return ExperimentCfg(**params)


def _ev_exp(**kw) -> ExperimentCfg:
    params = dict(
        name="ev", target_entity=EV, days_history=4,
        interval_minutes=INTERVAL, models_enabled=["lightgbm"],
        source_is_cumulative=True, reset_daily=True,
        future_periods=4, publish_prefix="mlfl_", publish_name="ev",
        mode="production", units="kWh",
    )
    params.update(kw)
    return ExperimentCfg(**params)


def _daily_counter_rows(now: datetime, days: int, per_bin: float, cadence_min: int = 15):
    """A UTC-midnight-reset counter rising ``per_bin`` every 30 minutes,
    read every ``cadence_min`` minutes (as in test_load_subtract_actuals)."""
    ts = pd.date_range(now - timedelta(days=days), now, freq=f"{cadence_min}min", tz="UTC")
    rows = []
    for t in ts:
        since_midnight = (t - t.normalize()).total_seconds() / 60.0
        rows.append({
            "last_changed": t.isoformat(),
            "state": f"{per_bin * since_midnight / INTERVAL:.4f}",
        })
    return rows


def _since_floor(rows):
    return [r for r in rows if pd.Timestamp(r["last_changed"]) >= RECORDER_FLOOR]


class _StubHA:
    """History from recorded rows, with every ``get_history`` call logged;
    ``fail`` makes one entity's history request raise."""

    def __init__(self, rows_by_entity, states=None):
        self.rows_by_entity = rows_by_entity
        self.states = states or {}
        self.calls: list = []
        self.fail: set = set()

    async def get_history(self, entity_id, start, end, include_attributes=False):
        self.calls.append((entity_id, pd.Timestamp(start), pd.Timestamp(end)))
        if entity_id in self.fail:
            raise RuntimeError("HA unavailable")
        s, e = pd.Timestamp(start), pd.Timestamp(end)
        s = s.tz_localize("UTC") if s.tzinfo is None else s
        e = e.tz_localize("UTC") if e.tzinfo is None else e
        return [
            r for r in self.rows_by_entity.get(entity_id, [])
            if s <= pd.Timestamp(r["last_changed"]) <= e
        ]

    async def get_state(self, entity_id, default=None, attribute=None):
        return self.states.get(entity_id, default)

    async def get_config(self):
        return {"latitude": 52.2, "longitude": 0.12}

    def starts_for(self, entity_id):
        return [s for e, s, _ in self.calls if e == entity_id]


def _make_app(tmp_db, experiments, ha, tz="UTC"):
    app = MLForecastLabApp()
    app.history_db = HistoryDB(tmp_db)
    app.ha_interface = ha
    app.config = AppConfig(experiments=list(experiments), timezone=tz)
    app.covariate_resolver = CovariateResolver(
        app.ha_interface,
        history_db=app.history_db,
        retention_provider=app._retention_days_for_table,
    )
    return app


def _full_rows():
    return {
        LOAD: _daily_counter_rows(NOW, days=5, per_bin=GROSS_PER_BIN),
        EV: _daily_counter_rows(NOW, days=5, per_bin=EV_PER_BIN),
    }


def _old(series: pd.Series) -> pd.Series:
    """Bins older than the purged recorder's floor, after the window's
    first local day (whose first reading has no rise)."""
    floor = RECORDER_FLOOR.tz_localize(None)
    return series[(series.index >= pd.Timestamp("2026-10-17 00:00:00"))
                  & (series.index < floor)]


# ---------------------------------------------------------------------

class TestCachedLikeTheTarget:
    def test_first_fetch_caches_the_rows_and_the_next_asks_only_for_new_ones(self, tmp_db):
        exp = _exp()
        ha = _StubHA(_full_rows())
        app = _make_app(tmp_db, [exp], ha)
        _run(app._fetch_and_preprocess(exp, now=NOW))

        table = app.history_db.safe_table_name(EV)
        cached = app.history_db.get_history(table)
        start = pd.Timestamp(NOW - timedelta(days=exp.days_history))
        in_window = [r for r in _full_rows()[EV]
                     if pd.Timestamp(r["last_changed"]) >= start]
        assert len(cached) == len(in_window)
        assert ha.starts_for(EV)[0] == start

        later = NOW + timedelta(minutes=30)
        _run(app._fetch_and_preprocess(exp, now=later))
        delta_start = ha.starts_for(EV)[-1]
        assert delta_start.tz_convert(None) == cached["ds"].max(), (
            "the second fetch should ask HA only for rows after the cache"
        )

    @pytest.mark.parametrize("on_missing", ["drop", "zero"])
    def test_history_older_than_the_recorder_stays_net(self, tmp_db, on_missing):
        exp = _exp(on_missing=on_missing)
        rows = _full_rows()
        first = _make_app(tmp_db, [exp], _StubHA(rows))
        before = _run(first._fetch_and_preprocess(exp, now=NOW))["y"]

        # A restart after HA's recorder purged everything older than two
        # days: the target and the subtracted sensor both come from cache.
        purged = {k: _since_floor(v) for k, v in rows.items()}
        later = _make_app(tmp_db, [exp], _StubHA(purged))
        after = _run(later._fetch_and_preprocess(exp, now=NOW))["y"]

        old = _old(after)
        assert len(old) > 48
        assert old.notna().all(), "older target rows were dropped"
        assert old.median() == pytest.approx(NET_PER_BIN, rel=0.05), (
            "older target rows were trained on with nothing subtracted"
        )
        pd.testing.assert_series_equal(old, _old(before))

    def test_a_sensor_that_is_another_experiments_target_reads_its_history(self, tmp_db):
        house, ev = _exp(on_missing="drop"), _ev_exp()
        rows = _full_rows()
        # The EV experiment has been caching its target for days.
        ev_app = _make_app(tmp_db, [house, ev], _StubHA({EV: rows[EV]}))
        _run(ev_app._fetch_and_preprocess(ev, now=NOW))

        # The house experiment's first run, after the recorder purged.
        app = _make_app(
            tmp_db, [house, ev],
            _StubHA({LOAD: rows[LOAD], EV: _since_floor(rows[EV])}),
        )
        y = _run(app._fetch_and_preprocess(house, now=NOW))["y"]
        old = _old(y)
        assert len(old) > 48 and old.notna().all()
        assert old.median() == pytest.approx(NET_PER_BIN, rel=0.05)

    def test_retention_is_the_largest_max_age_in_any_role(self, tmp_db):
        house = _exp(max_age=30)
        ev = _ev_exp(max_age=90)
        other = _exp(name="other", target_entity="sensor.other", max_age=200,
                     load_subtract=[SubtractCfg(entity_id=EV, source="cumulative_daily")])
        app = _make_app(tmp_db, [house], _StubHA({}))
        table = app.history_db.safe_table_name(EV)
        assert app._retention_days_for_table(table) == 30
        app.config = AppConfig(experiments=[house, ev])
        assert app._retention_days_for_table(table) == 90
        app.config = AppConfig(experiments=[house, ev, other])
        assert app._retention_days_for_table(table) == 200

    def test_without_a_database_the_window_is_fetched_from_ha(self, tmp_db):
        exp = _exp()
        ha = _StubHA(_full_rows())
        app = _make_app(tmp_db, [exp], ha)
        app.history_db = None
        start = NOW - timedelta(days=exp.days_history)
        inputs = _run(app._prepare_load_subtract_inputs(exp, start, NOW, "30min"))
        assert len(inputs) == 1
        assert ha.starts_for(EV) == [pd.Timestamp(start)]


class TestHAErrors:
    def test_warm_cache_is_used_and_the_actuals_are_left_alone(self, tmp_db, caplog):
        exp = _exp()
        ha = _StubHA(_full_rows())
        app = _make_app(tmp_db, [exp], ha)
        _run(app._fetch_and_preprocess(exp, now=NOW))
        net_table = app.history_db.net_actuals_table(exp.name)
        table_before = app.history_db.get_history(net_table)
        seed_before = dict(app._net_today[exp.name])

        ha.fail.add(EV)
        later = NOW + timedelta(hours=1)
        with caplog.at_level(logging.INFO, logger="ml_forecast_lab.main"):
            y = _run(app._fetch_and_preprocess(exp, now=later))["y"]

        # The cached rows are subtracted: earlier bins stay net.
        today = y[(y.index >= pd.Timestamp("2026-10-20 00:30:00"))
                  & (y.index < pd.Timestamp("2026-10-20 13:30:00"))]
        assert today.median() == pytest.approx(NET_PER_BIN, rel=0.05)
        pd.testing.assert_frame_equal(app.history_db.get_history(net_table), table_before)
        assert app._net_today[exp.name] == seed_before
        msgs = " ".join(r.getMessage() for r in caplog.records)
        assert "cached rows only" in msgs
        assert "was not fetched in full" in msgs

    def test_cold_cache_skips_the_sensor_as_before(self, tmp_db, caplog):
        exp = _exp()
        ha = _StubHA(_full_rows())
        ha.fail.add(EV)
        app = _make_app(tmp_db, [exp], ha)
        with caplog.at_level(logging.WARNING, logger="ml_forecast_lab.main"):
            y = _run(app._fetch_and_preprocess(exp, now=NOW))["y"]
        assert any(f"load_subtract[{EV}] fetch failed" in r.getMessage()
                   for r in caplog.records)
        # Nothing subtracted this run, and nothing recorded as net use.
        assert y.median() == pytest.approx(GROSS_PER_BIN, rel=0.05)
        assert app.history_db.get_history(
            app.history_db.net_actuals_table(exp.name)).empty
        assert exp.name not in app._net_today

    def test_covariate_log_lines_are_unchanged(self, tmp_db, caplog):
        """The shared cache keeps saying "Covariate" on the covariate path."""
        app = _make_app(tmp_db, [_exp()], _StubHA(_full_rows()))
        resolver = app.covariate_resolver
        _run(resolver._fetch_raw_history(EV, NOW - timedelta(days=1), NOW, None))
        resolver.iface.fail.add(EV)
        with caplog.at_level(logging.WARNING, logger="ml_forecast_lab.covariates"):
            _run(resolver._fetch_raw_history(EV, NOW - timedelta(days=1), NOW, None))
        assert any(r.getMessage().startswith(f"Covariate history fetch failed for {EV}")
                   for r in caplog.records)


class TestReplay:
    def test_frame_stage_replays_strictly(self, tmp_db, tmp_path):
        exp = _exp(on_missing="drop")
        rows = _full_rows()
        app = _make_app(tmp_db, [exp], _StubHA(rows))
        # Older subtract history only in the cache: replay must serve it
        # from the recorded cache read.
        _run(app._fetch_and_preprocess(exp, now=NOW))
        app.ha_interface = _StubHA({k: _since_floor(v) for k, v in rows.items()})
        app.covariate_resolver = CovariateResolver(
            app.ha_interface, history_db=app.history_db,
            retention_provider=app._retention_days_for_table,
        )
        payload = _run(replay.capture_bundle(app, exp, now=NOW))
        p = tmp_path / "bundle.zip"
        p.write_bytes(payload)
        res = _run(replay.replay_bundle(p, until="frame"))
        assert res.matches, res.render()
        assert res.unused_calls == []
