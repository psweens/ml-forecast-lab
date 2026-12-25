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

Three defects the review of that change found, pinned at the end:

* A target read after a shorter window was cached in its entity table (by
  a ``load_subtract`` sensor, or another experiment on the sensor) kept that
  window: a delta fetch only extends a cache forwards. The target fetch now
  backfills once per process with the covariate cache's bookkeeping, so the
  two roles agree on what was already asked for.
* An empty HA answer with a warm cache counted as complete, so a renamed or
  removed sensor's stale rows set the net actuals and today's seed. HA
  returns the state at the request's start only while its recorder still
  holds a row before it, so a quiet sensor can answer empty too; the live
  state tells them apart.
* With ``on_missing: error``, an HA error with a warm cache aborted the run
  (the rows after the cache raised) instead of skipping the sensor.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import zipfile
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


# --------------------------------------------------------------------- #
# Review of the cache (v2.61.0): the bare entity table is now shared by
# the target and load_subtract, an empty answer with a warm cache, and
# on_missing: error with only cached rows.

class _QuietHA(_StubHA):
    """``empty`` entities' history requests return nothing, as HA's do
    for a sensor that has not changed within the recorder's retention, and
    for one that was renamed, removed or excluded from the recorder."""

    def __init__(self, rows_by_entity, states=None):
        super().__init__(rows_by_entity, states)
        self.empty: set = set()
        self.state_reads: list = []

    async def get_history(self, entity_id, start, end, include_attributes=False):
        if entity_id in self.empty:
            self.calls.append((entity_id, pd.Timestamp(start), pd.Timestamp(end)))
            return []
        return await super().get_history(entity_id, start, end, include_attributes)

    async def get_state(self, entity_id, default=None, attribute=None):
        self.state_reads.append(entity_id)
        return await super().get_state(entity_id, default, attribute)


def _state_at(rows, ts):
    """The counter's recorded state string at ``ts``."""
    return [r for r in rows if pd.Timestamp(r["last_changed"]) <= pd.Timestamp(ts)][-1]["state"]


class TestTargetSharesTheBackfill:
    """cache-0: a delta fetch only extends a cache forwards, so a target
    that read the bare entity table after a shorter window was cached there
    (by a load_subtract sensor, or another experiment on the sensor) kept
    that window although HA's recorder held the rest."""

    def test_target_experiment_created_on_a_subtract_sensor_gets_its_whole_window(self, tmp_db):
        # HA's recorder keeps 10 days; the house experiment (4) subtracts EV.
        rows = {LOAD: _daily_counter_rows(NOW, 10, 1.0), EV: _daily_counter_rows(NOW, 10, 0.4)}
        house = _exp()
        ha = _StubHA(rows)
        app = _make_app(tmp_db, [house], ha)
        _run(app._fetch_and_preprocess(house, now=NOW))

        # The user then adds an experiment forecasting EV itself, 8 days.
        ev = _ev_exp(days_history=8)
        app.config = AppConfig(experiments=[house, ev], timezone="UTC")
        y = _run(app._fetch_and_preprocess(ev, now=NOW))["y"]
        want = pd.Timestamp(NOW - timedelta(days=8))
        assert y.index.min() <= want.tz_localize(None) + pd.Timedelta(hours=1), (
            f"EV target starts {y.index.min()} (the subtract window), not {want}")
        assert ha.starts_for(EV)[-1] == want

        # Once per process: the next cycle asks only for the new rows.
        _run(app._fetch_and_preprocess(ev, now=NOW + timedelta(minutes=30)))
        assert ha.starts_for(EV)[-1] >= pd.Timestamp(NOW - timedelta(minutes=30))

    def test_second_target_experiment_with_a_longer_window_gets_its_whole_window(self, tmp_db):
        rows = {EV: _daily_counter_rows(NOW, 10, 0.4)}
        short, long_ = _ev_exp(name="ev_short"), _ev_exp(name="ev_long", days_history=8)
        ha = _StubHA(rows)
        app = _make_app(tmp_db, [short, long_], ha)
        _run(app._fetch_and_preprocess(short, now=NOW))
        y = _run(app._fetch_and_preprocess(long_, now=NOW))["y"]
        want = pd.Timestamp(NOW - timedelta(days=8))
        assert y.index.min() <= want.tz_localize(None) + pd.Timedelta(hours=1)
        assert ha.starts_for(EV)[-1] == want
        # The shorter experiment's frame is what it was.
        again = _make_app(tmp_db, [short], _StubHA(rows))
        pd.testing.assert_series_equal(
            _run(again._fetch_and_preprocess(short, now=NOW))["y"],
            _run(_make_app(str(tmp_db) + ".fresh", [short], _StubHA(rows))
                 ._fetch_and_preprocess(short, now=NOW))["y"],
        )

    def test_target_honours_the_window_a_subtract_fetch_already_asked_for(self, tmp_db):
        # EV's recorder history is only 3 days old: the subtract sensor's
        # full 8-day fetch already asked HA for everything there is, so the
        # target does not ask again.
        rows = {LOAD: _daily_counter_rows(NOW, 10, 1.0), EV: _daily_counter_rows(NOW, 3, 0.4)}
        house = _exp(days_history=8)
        ha = _StubHA(rows)
        app = _make_app(tmp_db, [house], ha)
        _run(app._fetch_and_preprocess(house, now=NOW))
        n_full = ha.starts_for(EV).count(pd.Timestamp(NOW - timedelta(days=8)))
        ev = _ev_exp(days_history=8)
        app.config = AppConfig(experiments=[house, ev], timezone="UTC")
        _run(app._fetch_and_preprocess(ev, now=NOW))
        assert ha.starts_for(EV).count(pd.Timestamp(NOW - timedelta(days=8))) == n_full
        assert ha.starts_for(EV)[-1].tz_convert(None) == app.history_db.get_history(
            app.history_db.safe_table_name(EV))["ds"].max()

    def test_a_restart_backfill_with_nothing_older_in_ha_leaves_the_frame_identical(self, tmp_db):
        # Gap-free target, 8-day window, recorder holding 4 days: after a
        # restart the cache does not reach the window start, so the first
        # fetch asks for the whole window once. HA has nothing older, so
        # the frame is bit-identical to a delta fetch's.
        ev = _ev_exp(days_history=8)
        later = NOW + timedelta(hours=2)
        rows_later = {EV: [r for r in _daily_counter_rows(later, 6, 0.4)
                           if pd.Timestamp(r["last_changed"]) >= pd.Timestamp(NOW - timedelta(days=4))]}
        live = _StubHA({EV: _daily_counter_rows(NOW, 4, 0.4)})
        first = _make_app(tmp_db, [ev], live)
        _run(first._fetch_and_preprocess(ev, now=NOW))
        live.rows_by_entity = rows_later
        delta = _run(first._fetch_and_preprocess(ev, now=later))
        assert live.starts_for(EV)[-1] >= pd.Timestamp(NOW - timedelta(minutes=30))

        ha = _StubHA(rows_later)
        restarted = _make_app(tmp_db, [ev], ha)
        backfilled = _run(restarted._fetch_and_preprocess(ev, now=later))
        assert ha.starts_for(EV) == [pd.Timestamp(later - timedelta(days=8))]
        pd.testing.assert_frame_equal(backfilled, delta)


class TestEmptyAnswerWithAWarmCache:
    """cache-1: HA's history request asks for the state at its start time,
    but the recorder can only return a row it still holds, and its purge
    keeps no last state per entity. So an empty answer comes from a quiet
    sensor (nothing changed within the recorder's retention) as well as a
    gone one (renamed, removed, excluded from the recorder). The live state
    tells them apart; a gone sensor's cached rows must not count as a
    complete fetch, or the net actuals and today's seed take the gross
    target for the stretch since it vanished."""

    def _warm(self, tmp_db, states=None):
        rows = {LOAD: _daily_counter_rows(NOW, 5, 1.0), EV: _daily_counter_rows(NOW, 5, 0.4)}
        house = _exp()
        ha = _QuietHA(rows, states)
        app = _make_app(tmp_db, [house], ha)
        _run(app._fetch_and_preprocess(house, now=NOW))
        later = NOW + timedelta(hours=6)
        ha.rows_by_entity[LOAD] = _daily_counter_rows(later, 5, 1.0)
        ha.empty = {EV}
        return app, house, ha, rows, later

    @pytest.mark.parametrize("live", [None, "12.0000"], ids=["no_state", "state_moved_on"])
    def test_a_gone_subtract_sensor_is_not_served_as_complete(self, tmp_db, caplog, live):
        app, house, ha, rows, later = self._warm(tmp_db)
        if live is not None:
            ha.states[EV] = live
        net_table = app.history_db.net_actuals_table(house.name)
        table_before = app.history_db.get_history(net_table)
        seed_before = dict(app._net_today[house.name])

        with caplog.at_level(logging.INFO):
            y = _run(app._fetch_and_preprocess(house, now=later))["y"]
        warnings = [r.getMessage() for r in caplog.records
                    if r.levelno == logging.WARNING and EV in r.getMessage()]
        assert len(warnings) == 1 and "returned no rows after" in warnings[0], warnings
        msgs = " ".join(r.getMessage() for r in caplog.records)
        assert f"was not fetched in full ({EV})" in msgs
        pd.testing.assert_frame_equal(app.history_db.get_history(net_table), table_before)
        assert app._net_today[house.name] == seed_before
        # The cached rows are still subtracted where they reach.
        today = y[(y.index >= pd.Timestamp("2026-10-20 00:30:00"))
                  & (y.index < pd.Timestamp("2026-10-20 13:30:00"))]
        assert today.median() == pytest.approx(NET_PER_BIN, rel=0.05)

    def test_a_quiet_subtract_sensor_is_a_complete_fetch(self, tmp_db, caplog):
        # The EV stopped charging at NOW: the counter still shows that
        # reading, and HA has no newer row to return.
        app, house, ha, rows, later = self._warm(tmp_db)
        ha.states[EV] = _state_at(rows[EV], NOW)
        net_table = app.history_db.net_actuals_table(house.name)
        newest_before = app.history_db.get_history(net_table)["ds"].max()
        seed_before = dict(app._net_today[house.name])

        with caplog.at_level(logging.INFO):
            _run(app._fetch_and_preprocess(house, now=later))
        msgs = " ".join(r.getMessage() for r in caplog.records)
        assert "not fetched" not in msgs and "cached rows only" not in msgs
        assert not [r for r in caplog.records
                    if r.levelno >= logging.WARNING and EV in r.getMessage()]
        assert ha.state_reads.count(EV) == 1
        # Actuals and seed move on: nothing subtracted while the EV is idle.
        assert app.history_db.get_history(net_table)["ds"].max() > newest_before
        assert app._net_today[house.name]["value"] == pytest.approx(
            seed_before["value"] + 12 * GROSS_PER_BIN)

    def test_the_covariate_path_does_not_read_the_live_state(self, tmp_db):
        ha = _QuietHA(_full_rows())
        app = _make_app(tmp_db, [_exp()], ha)
        resolver = app.covariate_resolver
        _run(resolver._fetch_raw_history(EV, NOW - timedelta(days=1), NOW, None))
        ha.empty = {EV}
        df = _run(resolver._fetch_raw_history(
            EV, NOW - timedelta(days=1), NOW + timedelta(hours=1), None))
        assert len(df) > 0
        assert ha.state_reads == []

    def test_a_non_empty_answer_does_not_read_the_live_state(self, tmp_db):
        ha = _QuietHA(_full_rows())
        app = _make_app(tmp_db, [_exp()], ha)
        _run(app._fetch_and_preprocess(_exp(), now=NOW))
        _run(app._fetch_and_preprocess(_exp(), now=NOW + timedelta(minutes=30)))
        assert EV not in ha.state_reads


class TestOnMissingError:
    """cache-2: with ``on_missing: error`` the cached rows end before now,
    so the trailing rows raised and the whole run aborted. Before the cache
    the sensor was skipped, as it still is with nothing cached."""

    def _house(self):
        return _exp(load_subtract=[SubtractCfg(
            entity_id=EV, source="cumulative_daily", on_missing="error")])

    def test_ha_error_with_a_warm_cache_skips_the_sensor(self, tmp_db, caplog):
        rows = {LOAD: _daily_counter_rows(NOW, 5, 1.0), EV: _daily_counter_rows(NOW, 5, 0.4)}
        house = self._house()
        ha = _StubHA(rows)
        app = _make_app(tmp_db, [house], ha)
        _run(app._fetch_and_preprocess(house, now=NOW))
        net_table = app.history_db.net_actuals_table(house.name)
        table_before = app.history_db.get_history(net_table)
        seed_before = dict(app._net_today[house.name])

        later = NOW + timedelta(hours=2)
        ha.rows_by_entity = {LOAD: _daily_counter_rows(later, 5, 1.0),
                             EV: _daily_counter_rows(later, 5, 0.4)}
        ha.fail.add(EV)
        with caplog.at_level(logging.WARNING, logger="ml_forecast_lab.main"):
            df = _run(app._fetch_and_preprocess(house, now=later))
        assert df is not None
        assert any(r.getMessage().strip() == f"✗ load_subtract[{EV}] fetch failed: HA unavailable"
                   for r in caplog.records)
        # Nothing subtracted this run, and the actuals are left alone.
        assert df["y"].median() == pytest.approx(GROSS_PER_BIN, rel=0.05)
        pd.testing.assert_frame_equal(app.history_db.get_history(net_table), table_before)
        assert app._net_today[house.name] == seed_before

    def test_a_gone_sensor_with_a_warm_cache_skips_the_sensor(self, tmp_db, caplog):
        rows = {LOAD: _daily_counter_rows(NOW, 5, 1.0), EV: _daily_counter_rows(NOW, 5, 0.4)}
        house = self._house()
        ha = _QuietHA(rows)
        app = _make_app(tmp_db, [house], ha)
        _run(app._fetch_and_preprocess(house, now=NOW))
        later = NOW + timedelta(hours=2)
        ha.rows_by_entity[LOAD] = _daily_counter_rows(later, 5, 1.0)
        ha.empty = {EV}
        with caplog.at_level(logging.WARNING, logger="ml_forecast_lab.main"):
            df = _run(app._fetch_and_preprocess(house, now=later))
        assert df is not None
        assert any(f"✗ load_subtract[{EV}] fetch failed: HA returned no history" in r.getMessage()
                   for r in caplog.records)


class TestReplayOfTheReviewFixes:
    """The live-state read behind an empty answer and the target's backfill
    are recorded and replayed strictly (frame stage)."""

    def _roundtrip(self, app, exp, tmp_path, now):
        payload = _run(replay.capture_bundle(app, exp, now=now))
        p = tmp_path / "bundle.zip"
        p.write_bytes(payload)
        res = _run(replay.replay_bundle(p, until="frame"))
        assert res.matches, res.render()
        assert res.misses == [] and res.unused_calls == []
        return payload

    @pytest.mark.parametrize("quiet", [True, False], ids=["quiet", "gone"])
    def test_empty_answer_replays_strictly(self, tmp_db, tmp_path, quiet):
        rows = {LOAD: _daily_counter_rows(NOW, 5, 1.0), EV: _daily_counter_rows(NOW, 5, 0.4)}
        house = _exp()
        app = _make_app(tmp_db, [house], _StubHA(rows))
        _run(app._fetch_and_preprocess(house, now=NOW))
        later = NOW + timedelta(hours=6)
        ha = _QuietHA({LOAD: _daily_counter_rows(later, 5, 1.0), EV: rows[EV]},
                      states={EV: _state_at(rows[EV], NOW)} if quiet else None)
        ha.empty = {EV}
        app.ha_interface = ha
        payload = self._roundtrip(app, house, tmp_path, later)
        calls = json.loads(zipfile.ZipFile(io.BytesIO(payload)).read("calls.json"))
        assert any(c["key"].startswith('["get_state", "sensor.ev_energy_today"')
                   for c in calls)

    def test_target_backfill_replays_strictly(self, tmp_db, tmp_path):
        # A subtract experiment cached 4 days of EV; the EV experiment's
        # capture asks HA for its whole 8-day window once.
        rows = {LOAD: _daily_counter_rows(NOW, 10, 1.0), EV: _daily_counter_rows(NOW, 10, 0.4)}
        house = _exp()
        app = _make_app(tmp_db, [house], _StubHA(rows))
        _run(app._fetch_and_preprocess(house, now=NOW))
        ev = _ev_exp(days_history=8)
        app.config = AppConfig(experiments=[house, ev], timezone="UTC")
        payload = self._roundtrip(app, ev, tmp_path, NOW)
        calls = json.loads(zipfile.ZipFile(io.BytesIO(payload)).read("calls.json"))
        want = replay._history_key(EV, NOW - timedelta(days=8), NOW)
        assert any(c["key"] == want for c in calls)

    def test_forecast_stage_replays_with_a_backfilled_target_and_a_gone_sensor(
        self, tmp_path, monkeypatch,
    ):
        from ml_forecast_lab import main as main_mod
        from ml_forecast_lab.models.lightgbm_backend import LightGBMModel
        from ml_forecast_lab.models.registry import ModelRegistry

        def _registry():
            reg = ModelRegistry()
            reg.register("lightgbm", LightGBMModel)
            return reg

        monkeypatch.setattr(MLForecastLabApp, "_cached_model_dir",
                            staticmethod(lambda n: tmp_path / "models" / n))
        monkeypatch.setattr(main_mod, "build_model_registry", _registry)
        wall = datetime.now(timezone.utc)
        now = wall.replace(minute=30 if wall.minute >= 30 else 0, second=0, microsecond=0)

        def _interval_rows(days, value):
            ts = pd.date_range(now - timedelta(days=days), now, freq="15min", tz="UTC")
            return [{"last_changed": (t + pd.Timedelta(microseconds=(i * 7919) % 999_983)).isoformat(),
                     "state": f"{value(i):.4f}"} for i, t in enumerate(ts)]

        exp = ExperimentCfg(
            name="sub", target_entity="sensor.load", days_history=6, interval_minutes=30,
            future_periods=12, mode="production", production_model="lightgbm",
            models_enabled=["lightgbm"],
            load_subtract=[SubtractCfg(entity_id="sensor.ev", source="interval",
                                       on_missing="zero")],
        )
        # The target's recorder holds 3 of the 6 days, so every fresh app
        # (each capture and replay stage) backfills it once.
        ha = _QuietHA({"sensor.load": _interval_rows(3, lambda i: i % 37 + 10.0),
                       "sensor.ev": _interval_rows(7, lambda i: (i % 11) * 0.5)})
        app = MLForecastLabApp()
        app.history_db = HistoryDB(str(tmp_path / "h.db"))
        app.history_db.ensure_forecast_log_table()
        app.ha_interface = ha
        app.config = AppConfig(experiments=[exp])
        app.covariate_resolver = CovariateResolver(
            ha, history_db=app.history_db, retention_provider=app._retention_days_for_table)
        app.model_registry = _registry()

        async def _publish(**kw):
            pass
        app._publish_forecast_sensors = _publish
        _run(app._retrain_and_cache(exp))
        assert exp.name in app._cached_models

        ha.empty = {"sensor.ev"}
        payload = _run(replay.capture_bundle(app, exp, now=now))
        p = tmp_path / "b.zip"
        p.write_bytes(payload)
        res = _run(replay.replay_bundle(p, trust_model=True))
        assert res.matches, res.render()
        assert res.stages.get("forecast") == [], res.render()
        assert res.misses == [] and res.unused_calls == []
        forecast_calls = json.loads(zipfile.ZipFile(io.BytesIO(payload)).read("forecast/calls.json"))
        keys = [c["key"] for c in forecast_calls]
        assert replay._history_key("sensor.load", now - timedelta(days=6), now) in keys
        assert any(k.startswith('["get_state", "sensor.ev"') for k in keys)
