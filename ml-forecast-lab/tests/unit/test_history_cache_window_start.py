"""v2.63.0: the shared entity cache and the state at the window start.

HA answers a history request with the state at the request's start time,
stamped at the start, then the rows after it. v2.62.0 and earlier asked HA
for a ``load_subtract`` sensor's whole window on every run, so its series
always opened with that state; the target was cached and asked only for the
rows after the cache. The first cut of v2.63.0's cache missed this in three
ways, pinned here with an HA stub that has those semantics:

* A ``load_subtract`` sensor that last changed before the window start (an
  EV charger or a heat pump that reports only on change) lost its starting
  state from the second fetch of each process on: the delta request leaves
  the start state out, and the cache read kept only rows from the window
  start. Its series then opened with a leading gap, so ``on_missing: drop``
  dropped most of the window, ``error`` aborted the run and ``zero`` kept a
  steady load gross. The newest cached row before the start now goes in at
  the start, as HA's start state does.
* The target's backfill judged its cache on the oldest row inside the
  window, so a target quiet at its window start (a solar counter at night,
  an on-use counter) was fetched whole after every restart, and that first
  frame gained HA's start-state row: it differed from a long-running
  process's and from v2.62.0's. Coverage is now judged on whether the table
  holds a row at or before the start.
* A backfill HA failed raised out of the fetch on every cycle. It now logs
  one WARNING and falls back to the delta fetch, and tries again next time.

Replay bundles keep the newest cached row below their history floor, so a
capture judges coverage and the start state as production does.
"""

from __future__ import annotations

import asyncio
import dataclasses
import io
import json
import logging
import zipfile
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from ml_forecast_lab import replay
from ml_forecast_lab.config import AppConfig, ExperimentCfg, SubtractCfg
from tests.unit.test_load_subtract_history_cache import (
    EV,
    LOAD,
    _daily_counter_rows,
    _exp,
    _make_app,
)

NOW = datetime(2026, 10, 20, 14, 0, tzinfo=timezone.utc)
POWER = "sensor.house_power"
CHARGER = "sensor.ev_charger_power"
HEAT_PUMP = "sensor.heat_pump_power"
PV = "sensor.pv_energy_today"


def _run(coro):
    return asyncio.run(coro)


class _StartStateHA:
    """HA's history semantics: the state at ``start`` (from the newest row
    at or before it) stamped at ``start``, then the rows in (start, end].
    ``max_span`` makes longer requests fail, as HA can time out on a long
    window it answers short."""

    def __init__(self, rows_by_entity, states=None):
        self.rows_by_entity = rows_by_entity
        self.states = states or {}
        self.calls: list = []
        self.max_span = None

    async def get_history(self, entity_id, start, end, include_attributes=False):
        s, e = pd.Timestamp(start), pd.Timestamp(end)
        s = s.tz_localize("UTC") if s.tzinfo is None else s
        e = e.tz_localize("UTC") if e.tzinfo is None else e
        self.calls.append((entity_id, s, e))
        if self.max_span is not None and e - s > self.max_span:
            raise RuntimeError("HA GET /api/history/period failed after 3 attempts: TimeoutError")
        rows = self.rows_by_entity.get(entity_id, [])
        before = [r for r in rows if pd.Timestamp(r["last_changed"]) <= s]
        out = [{"last_changed": s.isoformat(), "state": before[-1]["state"]}] if before else []
        return out + [r for r in rows if s < pd.Timestamp(r["last_changed"]) <= e]

    async def get_state(self, entity_id, default=None, attribute=None):
        return self.states.get(entity_id, default)

    async def get_config(self):
        return {"latitude": 52.2, "longitude": 0.12}

    def starts_for(self, entity_id):
        return [s for ent, s, _ in self.calls if ent == entity_id]


def _jitter(i: int) -> pd.Timedelta:
    # HA's last_changed has microsecond resolution (see the replay codecs).
    return pd.Timedelta(microseconds=(i * 7919) % 999_983)


def _power_rows(now, base, gaps=()):
    """A load read every 5 minutes from 8 Oct, with no readings inside
    ``gaps``. The same history whatever ``now`` is."""
    ts = pd.date_range(pd.Timestamp("2026-10-08", tz="UTC"), now, freq="5min")
    rows = []
    for i, t in enumerate(ts):
        if any(pd.Timestamp(a, tz="UTC") < t < pd.Timestamp(b, tz="UTC") for a, b in gaps):
            continue
        stamp = t + _jitter(i)
        if stamp <= pd.Timestamp(now):
            rows.append({"last_changed": stamp.isoformat(),
                         "state": f"{base + (i % 7) * 0.1:.3f}"})
    return rows


def _changes(now, points):
    """An on-change sensor's rows: ``points`` is ``[(time, state), ...]``."""
    return [{"last_changed": (pd.Timestamp(t, tz="UTC") + pd.Timedelta(microseconds=123)).isoformat(),
             "state": v}
            for t, v in points if pd.Timestamp(t, tz="UTC") <= pd.Timestamp(now)]


def _charger_points():
    # Idle from 15 Oct 04:00 (before every window start below), charging now.
    pts = [("2026-10-15 01:00", "7.0"), ("2026-10-15 04:00", "0.0")]
    pts += [(t, "7.0") for t in pd.date_range("2026-10-20 11:00", "2026-10-20 15:00", freq="5min")]
    return pts


def _house(entity, on_missing, **kw):
    params = dict(
        name="house", target_entity=POWER, days_history=4, interval_minutes=30,
        models_enabled=["lightgbm"], future_periods=4, mode="production", units="kW",
        load_subtract=[SubtractCfg(entity_id=entity, source="interval", on_missing=on_missing)],
    )
    params.update(kw)
    return ExperimentCfg(**params)


def _pv_exp(**kw):
    params = dict(
        name="pv", target_entity=PV, days_history=4, interval_minutes=30,
        models_enabled=["lightgbm"], future_periods=4, mode="production",
        source_is_cumulative=True, reset_daily=True, units="kWh",
    )
    params.update(kw)
    return ExperimentCfg(**params)


def _pv_rows(until):
    """A gap-free solar daily counter: 0 at midnight, rising every 15 minutes
    in daylight, no rows at night."""
    ts = pd.date_range(pd.Timestamp("2026-10-10", tz="UTC"), pd.Timestamp(until), freq="15min")
    out = []
    for i, t in enumerate(ts):
        if t.hour == 0 and t.minute == 0:
            out.append({"last_changed": (t + _jitter(i)).isoformat(), "state": "0.0"})
        elif 6 <= t.hour < 18:
            k = (t.hour - 6) * 4 + t.minute // 15 + 1
            out.append({"last_changed": (t + _jitter(i)).isoformat(), "state": f"{0.25 * k:.2f}"})
    return out


def _lazy_counter_rows(until):
    """A hot-water daily counter that changes only with use: four draws a
    day, none between 18:00 and 07:00."""
    out = []
    for day in pd.date_range(pd.Timestamp("2026-10-10", tz="UTC"), pd.Timestamp(until).normalize(), freq="D"):
        total = 0.0
        out.append({"last_changed": (day + pd.Timedelta(seconds=7)).isoformat(), "state": "0.0"})
        for h, use in ((7, 1.2), (8, 0.6), (13, 0.4), (17, 1.5)):
            total += use
            out.append({"last_changed": (day + pd.Timedelta(hours=h, minutes=10)).isoformat(),
                        "state": f"{total:.2f}"})
    return [r for r in out if pd.Timestamp(r["last_changed"]) <= pd.Timestamp(until)]


def _released_app(db, exps, ha):
    """The fetch v2.62.0 and earlier made (v2.60.0 included): with no
    covariate resolver the target is cache plus delta with no backfill, and
    each load_subtract sensor is fetched whole from HA."""
    app = _make_app(db, exps, ha)
    app.covariate_resolver = None
    return app


# ---------------------------------------------------------------------
# cache-0: a load_subtract sensor quiet since before the window start

SCENARIOS = {
    # EV charger idle at 0 across the window start, charging now.
    "charger": (CHARGER, 9.0, _charger_points),
    # Heat pump steady at 3 kW from before the window until 19 Oct 12:00.
    "heat_pump": (HEAT_PUMP, 5.0,
                  lambda: [("2026-10-15 04:00", "3.0"), ("2026-10-19 12:00", "0.0")]),
}


def _two_cycles(app_factory, db, scenario, on_missing):
    entity, base, points = SCENARIOS[scenario]
    exp = _house(entity, on_missing)
    rows_at = lambda now: {POWER: _power_rows(now, base), entity: _changes(now, points())}
    ha = _StartStateHA(rows_at(NOW))
    app = app_factory(db, [exp], ha)
    _run(app._fetch_and_preprocess(exp, now=NOW))
    later = NOW + timedelta(minutes=30)
    ha.rows_by_entity = rows_at(later)
    return _run(app._fetch_and_preprocess(exp, now=later)), ha, app, later


class TestSubtractSensorQuietAtTheWindowStart:
    @pytest.mark.parametrize("scenario,on_missing", [
        ("charger", "drop"), ("charger", "error"), ("charger", "zero"), ("heat_pump", "zero"),
    ])
    def test_the_second_fetch_matches_a_full_window_fetch(self, tmp_path, scenario, on_missing):
        df, ha, _, later = _two_cycles(_make_app, str(tmp_path / "a.db"), scenario, on_missing)
        entity = SCENARIOS[scenario][0]
        window_start = pd.Timestamp(later - timedelta(days=4))
        assert ha.starts_for(entity)[-1] > window_start, "the second fetch should be a delta"
        old, _, _, _ = _two_cycles(_released_app, str(tmp_path / "b.db"), scenario, on_missing)
        pd.testing.assert_frame_equal(df, old)

    def test_drop_keeps_the_window(self, tmp_path):
        df, *_ = _two_cycles(_make_app, str(tmp_path / "a.db"), "charger", "drop")
        assert len(df) == 192 and df["y"].notna().all()

    def test_zero_keeps_a_steady_load_subtracted(self, tmp_path):
        df, *_ = _two_cycles(_make_app, str(tmp_path / "a.db"), "heat_pump", "zero")
        y = df["y"]
        early = y[y.index < pd.Timestamp("2026-10-19 12:00")]
        assert early.mean() == pytest.approx(2.3, abs=0.05)

    def test_a_gap_free_sensor_matches_a_full_window_fetch(self, tmp_path):
        # Every 5 minutes: the start state is the reading just before the
        # window start, which a full-window answer puts in the first bin.
        exp = _house(CHARGER, "zero")
        rows_at = lambda now: {POWER: _power_rows(now, 9.0), CHARGER: _power_rows(now, 2.0)}
        frames = []
        for factory, name in ((_make_app, "a.db"), (_released_app, "b.db")):
            ha = _StartStateHA(rows_at(NOW))
            app = factory(str(tmp_path / name), [exp], ha)
            _run(app._fetch_and_preprocess(exp, now=NOW))
            later = NOW + timedelta(minutes=30)
            ha.rows_by_entity = rows_at(later)
            frames.append(_run(app._fetch_and_preprocess(exp, now=later)))
        pd.testing.assert_frame_equal(frames[0], frames[1])

    def test_the_start_state_is_not_stored(self, tmp_path):
        _, _, app, later = _two_cycles(_make_app, str(tmp_path / "a.db"), "charger", "drop")
        table = app.history_db.get_history(app.history_db.safe_table_name(CHARGER))
        start = pd.Timestamp(later - timedelta(days=4)).tz_localize(None)
        assert start not in set(table["ds"])

    def test_the_covariate_path_is_unchanged(self, tmp_path):
        # A covariate's series starts at its first cached row in the window,
        # as before: no start state, and the same requests.
        ha = _StartStateHA({CHARGER: _changes(NOW, _charger_points())})
        app = _make_app(str(tmp_path / "a.db"), [_house(CHARGER, "zero")], ha)
        resolver = app.covariate_resolver
        _run(resolver._fetch_raw_history(CHARGER, NOW - timedelta(days=4), NOW, None))
        later = NOW + timedelta(minutes=30)
        ha.rows_by_entity = {CHARGER: _changes(later, _charger_points())}
        df = _run(resolver._fetch_raw_history(CHARGER, later - timedelta(days=4), later, None))
        assert df["ds"].min() == pd.Timestamp("2026-10-20 11:00:00.000123")
        assert ha.starts_for(CHARGER)[-1] == pd.Timestamp("2026-10-20 13:55:00.000123", tz="UTC")


# ---------------------------------------------------------------------
# cache-1 / cross-1: a target quiet at its window start, after a restart

class TestTargetQuietAtTheWindowStart:
    @pytest.mark.parametrize("rows,entity", [(_pv_rows, PV), (_lazy_counter_rows, "sensor.hot_water_today")],
                             ids=["solar_at_night", "on_use_counter"])
    def test_a_restart_makes_no_full_window_request(self, tmp_path, rows, entity):
        exp = _pv_exp(name="t", target_entity=entity)
        t1 = datetime(2026, 10, 21, 3, 0, tzinfo=timezone.utc)
        frames = {}
        for name, factory in (("long", _make_app), ("restart", _make_app), ("released", _released_app)):
            db = str(tmp_path / f"{name}.db")
            ha = _StartStateHA({entity: rows(NOW)})
            app = factory(db, [exp], ha)
            _run(app._fetch_and_preprocess(exp, now=NOW))
            ha.rows_by_entity = {entity: rows(t1)}
            if name != "long":
                ha = _StartStateHA({entity: rows(t1)})
                app = factory(db, [exp], ha)
            frames[name] = _run(app._fetch_and_preprocess(exp, now=t1))
            if name == "restart":
                window_start = pd.Timestamp(t1 - timedelta(days=4))
                assert len(ha.starts_for(entity)) == 1
                assert ha.starts_for(entity)[0] > window_start, (
                    "a cache reaching past the window start was fetched whole")
        assert frames["long"]["y"].isna().sum() == 0
        pd.testing.assert_frame_equal(frames["restart"], frames["long"])
        pd.testing.assert_frame_equal(frames["restart"], frames["released"])

    def test_raising_days_history_still_backfills_both_roles_once(self, tmp_path):
        rows = {LOAD: _daily_counter_rows(NOW, 10, 1.0), EV: _daily_counter_rows(NOW, 10, 0.4)}
        house = _exp()
        ha = _StartStateHA(rows)
        app = _make_app(str(tmp_path / "a.db"), [house], ha)
        _run(app._fetch_and_preprocess(house, now=NOW))
        wider = dataclasses.replace(house, days_history=8)
        app.config = AppConfig(experiments=[wider], timezone="UTC")
        later = NOW + timedelta(minutes=30)
        y = _run(app._fetch_and_preprocess(wider, now=later))["y"]
        want = pd.Timestamp(later - timedelta(days=8))
        assert ha.starts_for(LOAD)[-1] == want and ha.starts_for(EV)[-1] == want
        old = y[(y.index >= pd.Timestamp("2026-10-13 00:30")) & (y.index < pd.Timestamp("2026-10-16 00:00"))]
        assert old.notna().all() and old.median() == pytest.approx(0.6, rel=0.05)
        n = len(ha.calls)
        _run(app._fetch_and_preprocess(wider, now=later + timedelta(minutes=30)))
        assert all(s > pd.Timestamp(later - timedelta(days=1)) for _, s, _ in ha.calls[n:])


# ---------------------------------------------------------------------
# cache-2: a target backfill HA fails

def _shorter_cache_then_wider(tmp_path):
    """A target cached for 4 days whose window is then raised to 8: the
    next fetch backfills. HA answers up to 5 days and times out beyond."""
    exp = _pv_exp(target_entity=EV, name="ev")
    rows = {EV: _daily_counter_rows(NOW, 10, 0.4)}
    ha = _StartStateHA(rows)
    app = _make_app(str(tmp_path / "a.db"), [exp], ha)
    _run(app._fetch_and_preprocess(exp, now=NOW))
    wider = dataclasses.replace(exp, days_history=8)
    app.config = AppConfig(experiments=[wider], timezone="UTC")
    ha.max_span = timedelta(days=5)
    return app, wider, ha


class TestTargetBackfillThatFails:
    def test_falls_back_to_the_delta_fetch(self, tmp_path, caplog):
        app, wider, ha = _shorter_cache_then_wider(tmp_path)
        later = NOW + timedelta(minutes=30)
        ha.rows_by_entity = {EV: _daily_counter_rows(later, 10, 0.4)}
        with caplog.at_level(logging.INFO, logger="ml_forecast_lab.main"):
            df = _run(app._fetch_and_preprocess(wider, now=later))
        warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1 and f"Backfill of {EV} failed" in warnings[0], warnings
        assert ha.starts_for(EV)[-2:] == [pd.Timestamp(later - timedelta(days=8)),
                                          pd.Timestamp(NOW)]
        # The cache and the delta, as before the backfill existed.
        assert df.index.max() == pd.Timestamp(later).tz_localize(None)
        assert df.index.min() <= pd.Timestamp(NOW - timedelta(days=4)).tz_localize(None) + pd.Timedelta(minutes=30)

    def test_the_next_fetch_tries_again_and_then_resumes_deltas(self, tmp_path):
        app, wider, ha = _shorter_cache_then_wider(tmp_path)
        later = NOW + timedelta(minutes=30)
        ha.rows_by_entity = {EV: _daily_counter_rows(later, 10, 0.4)}
        _run(app._fetch_and_preprocess(wider, now=later))
        ha.max_span = None
        again = later + timedelta(minutes=30)
        ha.rows_by_entity = {EV: _daily_counter_rows(again, 10, 0.4)}
        y = _run(app._fetch_and_preprocess(wider, now=again))["y"]
        assert ha.starts_for(EV)[-1] == pd.Timestamp(again - timedelta(days=8))
        assert y.index.min() <= pd.Timestamp(again - timedelta(days=8)).tz_localize(None) + pd.Timedelta(minutes=30)
        last = again + timedelta(minutes=30)
        ha.rows_by_entity = {EV: _daily_counter_rows(last, 10, 0.4)}
        _run(app._fetch_and_preprocess(wider, now=last))
        assert ha.starts_for(EV)[-1] == pd.Timestamp(again)

    def test_a_cold_fetch_that_fails_still_raises(self, tmp_path):
        ha = _StartStateHA({EV: _daily_counter_rows(NOW, 10, 0.4)})
        ha.max_span = timedelta(days=1)
        exp = _pv_exp(target_entity=EV, name="ev")
        app = _make_app(str(tmp_path / "a.db"), [exp], ha)
        with pytest.raises(RuntimeError, match="TimeoutError"):
            _run(app._fetch_and_preprocess(exp, now=NOW))

    def test_a_failed_backfill_replays_strictly(self, tmp_path):
        app, wider, ha = _shorter_cache_then_wider(tmp_path)
        later = NOW + timedelta(minutes=30)
        ha.rows_by_entity = {EV: _daily_counter_rows(later, 10, 0.4)}
        payload = _run(replay.capture_bundle(app, wider, now=later))
        p = tmp_path / "bundle.zip"
        p.write_bytes(payload)
        res = _run(replay.replay_bundle(p, until="frame"))
        assert res.matches, res.render()
        assert res.misses == [] and res.unused_calls == []
        calls = json.loads(zipfile.ZipFile(io.BytesIO(payload)).read("calls.json"))
        full = replay._history_key(EV, later - timedelta(days=8), later)
        assert [c for c in calls if c["key"] == full and c.get("error")]


# ---------------------------------------------------------------------
# A capture judges coverage and the start state as production does

class TestReplayCaptureMatchesProduction:
    """Both sensors were last quiet for longer than the bundle's one day of
    slack below the window start, so their newest rows before the start lie
    below the history floor."""

    def test_the_capture_frame_is_the_production_frame(self, tmp_path):
        later = NOW + timedelta(minutes=30)
        quiet = [("2026-10-14 20:00", "2026-10-17 06:00")]
        pts = [(t, v) for t in pd.date_range("2026-10-10 11:00", "2026-10-20 11:00", freq="D")
               if not pd.Timestamp("2026-10-14") < t < pd.Timestamp("2026-10-17")
               for t, v in ((t, "7.0"), (t + pd.Timedelta(hours=4), "0.0"))]
        rows = {POWER: _power_rows(later, 9.0, gaps=quiet), CHARGER: _changes(later, pts)}
        exp = _house(CHARGER, "drop")
        # A long-running cache: every recorded row up to NOW.
        app = _make_app(str(tmp_path / "h.db"), [exp], _StartStateHA(rows))
        for entity in (POWER, CHARGER):
            upto = [r for r in rows[entity] if pd.Timestamp(r["last_changed"]) <= pd.Timestamp(NOW)]
            table = app.history_db.safe_table_name(entity)
            app.history_db.store_history(table, pd.DataFrame({
                "ds": [pd.Timestamp(r["last_changed"]).tz_localize(None) for r in upto],
                "value": [float(r["state"]) for r in upto],
            }))
        window_start = pd.Timestamp(later - timedelta(days=4))
        floor = pd.Timestamp(later - timedelta(days=5))
        assert pd.Timestamp(rows[CHARGER][0]["last_changed"]) < floor

        # Production after a restart.
        ha = _StartStateHA(rows)
        app = _make_app(str(tmp_path / "h.db"), [exp], ha)
        prod = _run(app._fetch_and_preprocess(exp, now=later))
        assert all(s > window_start for _, s, _ in ha.calls), ha.calls
        # Labelled from the target's first reading in the window (the
        # charger's state at the start is known); only the charger's
        # trailing stretch since 11:00 is dropped, as in v2.62.0.
        assert prod.index[0] == pd.Timestamp("2026-10-17 06:00")
        assert prod["y"].first_valid_index() == prod.index[0]
        assert prod["y"].isna().sum() == 6

        payload = _run(replay.capture_bundle(app, exp, now=later))
        z = zipfile.ZipFile(io.BytesIO(payload))
        calls = json.loads(z.read("calls.json"))
        starts = [json.loads(c["key"])[2] for c in calls if c["key"].startswith('["get_history"')
                  and c["target"] == "ha"]
        assert starts and all(pd.Timestamp(s) > window_start for s in starts), starts
        diffs = replay._compare_frames(
            "grid", replay._npz_to_parts(z.read("expected/grid.npz")), replay._frame_parts(prod))
        assert diffs == []
        p = tmp_path / "bundle.zip"
        p.write_bytes(payload)
        res = _run(replay.replay_bundle(p, until="frame"))
        assert res.matches, res.render()
        assert res.misses == [] and res.unused_calls == []
