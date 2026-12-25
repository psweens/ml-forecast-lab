"""v2.63.0: a daily total that stops updating is not read as zero use.

When a ``source_is_cumulative`` + ``reset_daily`` target's recorder went
quiet, the fetch path carried its live reading forward to now. Carried past
local midnight, a nonzero reading is yesterday's total: every interval after
midnight was labelled zero use, the lag features and the forecast saw a day
of nothing used, and the ``_cumulative`` sensor started today from
yesterday's total. In a real log an inverter's daily load counter stalled
for two days at 17.2 kWh. Recorded history had the same fault after the
sensor recovered, because empty bins of a counter sum to zero.

Refusing every carry across midnight would be wrong too: some healthy
counters report their reset only with the day's first use, hours after
midnight. ``preprocessing.find_stuck_daily_counter`` therefore first judges,
from the counter's own history, whether it changes throughout the day (the
median share of local clock hours holding a change, v2.63.0 review) and
normally soon after midnight. Only then is a midnight it did not change after
(by its usual latency plus one interval) treated as an outage: the bins after
the one holding its last change, up to and including the bin of the reading
that ended it, are masked as unmeasured, a WARNING names an outage that is
still going on, and the cumulative sensor starts from 0 while the live state
still holds the stuck reading. Counters that are not judged, and judged ones
with no missed midnight, are bit-identical to before. The review's own cases
are pinned in ``test_stuck_daily_counter_review.py``.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from ml_forecast_lab import preprocessing
from ml_forecast_lab.config import AppConfig, ExperimentCfg, SubtractCfg
from ml_forecast_lab.covariates import CovariateResolver
from ml_forecast_lab.db import HistoryDB
from ml_forecast_lab.main import MLForecastLabApp
from ml_forecast_lab.preprocessing import (
    StuckCounterReport,
    _local_midnights_utc,
    find_stuck_daily_counter,
    mask_stuck_spans,
)

LONDON = ZoneInfo("Europe/London")
INTERVAL = 30
LOAD = "sensor.house_load_today"
EV = "sensor.ev_energy_today"
RATE = 0.02  # kWh per minute


def _run(coro):
    return asyncio.run(coro)


# ---------------------------------------------------------------------
# Synthetic counters (readings as naive UTC)
# ---------------------------------------------------------------------

def _punctual(start, end, tz=LONDON, cadence_min=5, offset_min=2, rate=RATE,
              drop=None):
    """Resets at local midnight; read every ``cadence_min`` minutes from
    ``offset_min`` past each local hour, so each midnight's first change
    comes ``offset_min`` minutes after it."""
    local = pd.date_range(
        pd.Timestamp(start).tz_localize("UTC").tz_convert(tz).floor("h"),
        pd.Timestamp(end).tz_localize("UTC").tz_convert(tz),
        freq=f"{cadence_min}min",
    ) + pd.Timedelta(minutes=offset_min)
    since = (local - local.normalize()).total_seconds() / 60.0
    ds = local.tz_convert("UTC").tz_localize(None)
    vals = np.asarray(rate * since, dtype=float)
    keep = (ds >= pd.Timestamp(start)) & (ds <= pd.Timestamp(end))
    if drop is not None:
        keep &= ~((ds >= pd.Timestamp(drop[0])) & (ds < pd.Timestamp(drop[1])))
    return pd.DatetimeIndex(ds[keep]), vals[keep]


def _lazy(days, end_date, tz=LONDON):
    """Logs only on change, and its reset arrives with the day's first use,
    between 05:10 and 08:50 local; last use of each day at 21:00."""
    ds, vals = [], []
    first_uses = [(5, 10), (8, 50), (6, 30), (7, 45), (5, 55), (8, 5), (6, 0)]
    for i in range(days):
        day = pd.Timestamp(end_date) - pd.Timedelta(days=days - 1 - i)
        h, m = first_uses[i % len(first_uses)]
        total = 0.0
        for hh, mm, use in ((h, m, 0.6), (12, 0, 1.1), (18, 0, 0.9), (21, 0, 0.4)):
            total += use
            t = pd.Timestamp(day.date()).replace(hour=hh, minute=mm).tz_localize(tz)
            ds.append(t.tz_convert("UTC").tz_localize(None))
            vals.append(round(total, 4))
    return pd.DatetimeIndex(ds), np.asarray(vals)


# ---------------------------------------------------------------------
# The detector
# ---------------------------------------------------------------------

class TestDetector:
    def test_two_day_stall_is_one_span_to_the_recovery(self):
        """v2.63.0 review: the span starts at the counter's last change
        (13 Oct 22:57 UTC), no longer at the first missed midnight."""
        # Last readings 13 Oct ~23:57 local; nothing until 16 Oct 00:02.
        start, now = pd.Timestamp("2026-10-01 00:00"), pd.Timestamp("2026-10-16 12:00")
        ds, vals = _punctual(start, now, drop=("2026-10-13 23:00", "2026-10-15 23:00"))
        r = find_stuck_daily_counter(ds, vals, LONDON, INTERVAL, now)
        assert r.latency == pd.Timedelta(minutes=2)
        assert r.active_hours_share == 1.0
        # 14 and 15 Oct local midnights (23:00 UTC the day before) missed;
        # the recovery reading is 00:02 on the 16th local.
        assert r.spans == [(pd.Timestamp("2026-10-13 22:57"),
                            pd.Timestamp("2026-10-15 23:02"))]
        assert r.open_since is None

    def test_stuck_now_is_an_open_span(self):
        """v2.63.0 review: ``open_since`` is when the counter last changed
        (22:47 UTC); the midnight it missed is ``open_midnight``."""
        start, now = pd.Timestamp("2026-10-01 00:00"), pd.Timestamp("2026-10-16 12:00")
        ds, vals = _punctual(start, pd.Timestamp("2026-10-15 22:50"))
        held = float(vals[-1])
        r = find_stuck_daily_counter(ds, vals, LONDON, INTERVAL, now, live_value=held)
        assert r.spans == [(pd.Timestamp("2026-10-15 22:47"), None)]
        assert r.open_since == pd.Timestamp("2026-10-15 22:47")
        assert r.open_midnight == pd.Timestamp("2026-10-15 23:00")
        assert r.held_value == pytest.approx(held)

    def test_open_span_before_the_deadline_is_not_reported(self):
        ds, vals = _punctual("2026-10-01", "2026-10-15 22:50")
        r = find_stuck_daily_counter(ds, vals, LONDON, INTERVAL,
                                     pd.Timestamp("2026-10-15 23:20"),
                                     live_value=float(vals[-1]))
        assert r.latency is not None and r.spans == []

    def test_a_live_reading_that_moved_is_not_stuck(self):
        ds, vals = _punctual("2026-10-01", "2026-10-15 22:50")
        r = find_stuck_daily_counter(ds, vals, LONDON, INTERVAL,
                                     pd.Timestamp("2026-10-16 12:00"), live_value=0.4)
        assert r.spans == []

    def test_a_counter_held_at_zero_is_not_stuck(self):
        ds, vals = _punctual("2026-10-01", "2026-10-15 22:50")
        vals = vals.copy()
        # Nothing used on the 15th (local): it reads 0 all day.
        day15 = ds >= pd.Timestamp("2026-10-14 23:00")
        vals[day15] = 0.0
        r = find_stuck_daily_counter(ds, vals, LONDON, INTERVAL,
                                     pd.Timestamp("2026-10-16 12:00"), live_value=0.0)
        assert r.spans == []

    def test_lazy_counter_is_not_judged_and_nothing_is_masked(self):
        ds, vals = _lazy(14, "2026-10-15")
        r = find_stuck_daily_counter(ds, vals, LONDON, INTERVAL,
                                     pd.Timestamp("2026-10-16 06:00"),
                                     live_value=float(vals[-1]))
        assert r.latency is None and r.spans == []
        # v2.63.0 final review: quiet from 21:00, so no midnight is judged
        # for punctuality either (the first cut judged 14, none on time).
        assert (r.judged, r.on_time) == (0, 0)
        assert r.active_hours_share < preprocessing.DAILY_RESET_ACTIVE_HOURS_SHARE

    def test_too_few_midnights_judges_nothing(self):
        ds, vals = _punctual("2026-10-13 12:00", "2026-10-15 22:50")
        r = find_stuck_daily_counter(ds, vals, LONDON, INTERVAL,
                                     pd.Timestamp("2026-10-16 12:00"),
                                     live_value=float(vals[-1]))
        assert r.judged == 2 and r.latency is None and r.spans == []

    def test_a_long_outage_does_not_make_the_counter_look_lazy(self):
        """v2.63.0 review: nor inactive. The three outage days hold no
        change and are left out of the activity share (counted in, its
        median would be 0.5); the span starts at the last change, 22:57 UTC.

        v2.63.0 final review: a midnight is judged only when the counter
        changed within the hour before it, so of the outage's midnights only
        the first (last change 3 min before it) is judged, late; the ones it
        was already quiet before are not judged at all. Fourteen days of
        history (the default): 10 on time of 11 judged."""
        ds, vals = _punctual("2026-10-01", "2026-10-15 12:00",
                             drop=("2026-10-10 23:00", "2026-10-13 23:00"))
        r = find_stuck_daily_counter(ds, vals, LONDON, INTERVAL,
                                     pd.Timestamp("2026-10-15 12:00"))
        assert r.latency is not None
        assert (r.judged, r.on_time) == (11, 10)
        assert r.active_days == 10 and r.active_hours_share == 1.0
        assert r.spans == [(pd.Timestamp("2026-10-10 22:57"),
                            pd.Timestamp("2026-10-13 23:02"))]

    def test_a_long_outage_in_a_seven_day_window(self):
        """v2.63.0 final review: in seven days the outage's later midnights
        are not judged, so 4 on time of 5. The first cut's (5, 4) for an
        outage ending at a midnight leaned on the recovery midnight, which
        the counter was quiet before and is no longer judged: that case
        leaves 3 of 4, under 80 %, and the check off (a limit of very short
        windows)."""
        ds, vals = _punctual("2026-10-08", "2026-10-15 12:00",
                             drop=("2026-10-10 23:00", "2026-10-13 12:00"))
        r = find_stuck_daily_counter(ds, vals, LONDON, INTERVAL,
                                     pd.Timestamp("2026-10-15 12:00"))
        assert (r.judged, r.on_time) == (5, 4)
        assert r.spans == [(pd.Timestamp("2026-10-10 22:57"),
                            pd.Timestamp("2026-10-13 12:02"))]
        ds, vals = _punctual("2026-10-08", "2026-10-15 12:00",
                             drop=("2026-10-10 23:00", "2026-10-13 23:00"))
        r = find_stuck_daily_counter(ds, vals, LONDON, INTERVAL,
                                     pd.Timestamp("2026-10-15 12:00"))
        assert (r.judged, r.on_time) == (4, 3) and r.spans == []

    @pytest.mark.parametrize("dates", [("2026-03-20", "2026-04-05"),
                                       ("2026-10-18", "2026-11-03")])
    def test_clock_changes_raise_no_false_spans(self, dates):
        ds, vals = _punctual(dates[0], dates[1])
        r = find_stuck_daily_counter(ds, vals, LONDON, INTERVAL, pd.Timestamp(dates[1]))
        assert r.latency == pd.Timedelta(minutes=2)
        assert r.spans == []

    def test_half_hour_zone_on_an_hourly_grid(self):
        """v2.63.0 review: the span starts at the last change (16:57 UTC,
        22:27 local), so the 18:00 bin straddling the 18:30 UTC midnight is
        masked now; only the 16:00 bin holding the last change is kept."""
        kolkata = ZoneInfo("Asia/Kolkata")
        ds, vals = _punctual("2026-10-01", "2026-10-15 17:00", tz=kolkata)
        now = pd.Timestamp("2026-10-16 06:00")
        r = find_stuck_daily_counter(ds, vals, kolkata, 60, now,
                                     live_value=float(vals[-1]))
        # Local midnight is 18:30 UTC; local clock hours start at :30 UTC.
        assert r.active_hours_share == 1.0
        assert r.open_midnight == pd.Timestamp("2026-10-15 18:30")
        assert r.spans == [(pd.Timestamp("2026-10-15 16:57"), None)]
        grid = pd.Series(1.0, index=pd.date_range("2026-10-15 12:00", now, freq="60min"))
        masked, counts = mask_stuck_spans(grid, r.spans, "60min")
        assert masked[:"2026-10-15 16:00"].notna().all()
        assert masked["2026-10-15 17:00":].isna().all()
        assert counts == [int(masked.isna().sum())]

    def test_duplicate_timestamps(self):
        ds, vals = _punctual("2026-10-01", "2026-10-15 22:50")
        ds2 = ds.append(ds[-5:])
        vals2 = np.concatenate([vals, vals[-5:]])
        r = find_stuck_daily_counter(ds2, vals2, LONDON, INTERVAL,
                                     pd.Timestamp("2026-10-16 12:00"),
                                     live_value=float(vals[-1]))
        # Same-value duplicates are not changes: the run still starts at
        # the last real change.
        assert r.open_since == pd.Timestamp("2026-10-15 22:47")
        assert r.open_midnight == pd.Timestamp("2026-10-15 23:00")

    @pytest.mark.parametrize("n", [0, 1])
    def test_empty_and_single_reading(self, n):
        ds = pd.DatetimeIndex([pd.Timestamp("2026-10-15 12:00")][:n])
        r = find_stuck_daily_counter(ds, np.ones(n), LONDON, INTERVAL,
                                     pd.Timestamp("2026-10-16 12:00"), live_value=1.0)
        assert r == StuckCounterReport()

    def test_a_midnight_that_does_not_exist(self):
        # Chile springs forward at 24:00 on Saturday 5 Sep 2026: 6 Sep has
        # no 00:00, and its first instant is 01:00 local.
        santiago = ZoneInfo("America/Santiago")
        ms = _local_midnights_utc(pd.Timestamp("2026-09-04 12:00"),
                                  pd.Timestamp("2026-09-08 12:00"), santiago)
        local = [m.tz_localize("UTC").tz_convert(santiago) for m in ms]
        assert [t.date().isoformat() for t in local] == [
            "2026-09-05", "2026-09-06", "2026-09-07", "2026-09-08"]
        assert [t.hour for t in local] == [0, 1, 0, 0]

    def test_constants_are_fixed(self):
        assert preprocessing.DAILY_RESET_ON_TIME_MINUTES == 60
        assert preprocessing.DAILY_RESET_MIN_MIDNIGHTS == 3
        assert preprocessing.DAILY_RESET_ON_TIME_SHARE == 0.8
        assert preprocessing.DAILY_RESET_ACTIVE_HOURS_SHARE == 0.9


# ---------------------------------------------------------------------
# Through the fetch path
# ---------------------------------------------------------------------

NOW = datetime(2026, 7, 15, 13, 0, tzinfo=timezone.utc)   # 14:00 BST
MIDNIGHT = pd.Timestamp("2026-07-14 23:00")                # 15 Jul 00:00 BST


def _rows(ds, vals):
    return [{"last_changed": pd.Timestamp(t).tz_localize("UTC").isoformat(),
             "state": f"{v:.4f}"} for t, v in zip(ds, vals)]


class _StubHA:
    def __init__(self, rows_by_entity, states=None):
        self.rows_by_entity = rows_by_entity
        self.states = states or {}
        self.captured: dict = {}
        self.state_reads: list = []

    async def get_history(self, entity_id, start, end, include_attributes=False):
        s, e = pd.Timestamp(start), pd.Timestamp(end)
        s = s.tz_localize("UTC") if s.tzinfo is None else s
        e = e.tz_localize("UTC") if e.tzinfo is None else e
        return [r for r in self.rows_by_entity.get(entity_id, [])
                if s <= pd.Timestamp(r["last_changed"]) <= e]

    async def get_state(self, entity_id, default=None, attribute=None):
        self.state_reads.append(entity_id)
        return self.states.get(entity_id, default)

    async def set_state(self, entity_id, state, attributes=None):
        self.captured[entity_id] = (state, attributes or {})
        return True


def _exp(**kw) -> ExperimentCfg:
    params = dict(
        name="house_load", target_entity=LOAD, days_history=14,
        interval_minutes=INTERVAL, models_enabled=["lightgbm"],
        source_is_cumulative=True, reset_daily=True, future_periods=4,
        publish_prefix="mlfl_", publish_name="house_load", mode="production",
        units="kWh",
    )
    params.update(kw)
    return ExperimentCfg(**params)


def _make_app(tmp_db, exp, ha):
    app = MLForecastLabApp()
    app.history_db = HistoryDB(tmp_db)
    app.ha_interface = ha
    app.config = AppConfig(experiments=[exp], timezone="Europe/London")
    app.covariate_resolver = CovariateResolver(
        ha, history_db=app.history_db,
        retention_provider=app._retention_days_for_table,
    )
    return app


def _fetch(tmp_db, exp, rows_by_entity, states=None, patched=False, monkeypatch=None):
    if patched:
        monkeypatch.setattr(
            preprocessing, "find_stuck_daily_counter",
            lambda *a, **k: StuckCounterReport(),
        )
    app = _make_app(tmp_db, exp, _StubHA(rows_by_entity, states))
    df = _run(app._fetch_and_preprocess(exp, now=NOW))
    if patched:
        monkeypatch.undo()
    return app, df


def _start():
    return pd.Timestamp(NOW.replace(tzinfo=None)) - pd.Timedelta(days=15)


class TestFetchPath:
    def test_stuck_since_midnight_is_unmeasured_not_zero_use(self, tmp_path, caplog, monkeypatch):
        ds, vals = _punctual(_start(), MIDNIGHT - pd.Timedelta(minutes=10))
        rows = {LOAD: _rows(ds, vals)}
        states = {LOAD: f"{vals[-1]:.4f}"}
        _, old = _fetch(tmp_path / "a.db", _exp(), rows, states,
                        patched=True, monkeypatch=monkeypatch)
        with caplog.at_level(logging.WARNING, logger="ml_forecast_lab.main"):
            app, new = _fetch(tmp_path / "b.db", _exp(), rows, states)

        assert old["y"][MIDNIGHT:].eq(0).all(), "premise: carried as zero use"
        assert new.index.equals(old.index)
        assert new["y"][MIDNIGHT:].isna().all()
        pd.testing.assert_series_equal(new["y"][:MIDNIGHT - pd.Timedelta(minutes=1)],
                                       old["y"][:MIDNIGHT - pd.Timedelta(minutes=1)])
        assert any("has probably stopped reporting" in r.getMessage()
                   for r in caplog.records)
        # v2.63.0 review: "since" is the counter's last change (22:47 UTC,
        # whose 22:30 bin is kept), "midnight" the one it missed.
        flag = app._stuck_daily_counter["house_load"]
        assert flag["since"] == pd.Timestamp("2026-07-14 22:47")
        assert flag["midnight"] == MIDNIGHT

    def test_lazy_counter_keeps_its_zero_use_night(self, tmp_path, caplog):
        ds, vals = _lazy(15, "2026-07-14")
        rows = {LOAD: _rows(ds, vals)}
        with caplog.at_level(logging.WARNING, logger="ml_forecast_lab.main"):
            app, df = _fetch(tmp_path / "a.db", _exp(), rows,
                             {LOAD: f"{vals[-1]:.4f}"})
        tail = df["y"][MIDNIGHT:]
        assert len(tail) > 20 and tail.eq(0).all()
        assert not any("since local midnight" in r.getMessage() for r in caplog.records)
        assert "house_load" not in app._stuck_daily_counter

    def test_historical_outage_is_masked_and_other_days_unchanged(self, tmp_path, monkeypatch):
        """v2.63.0 review: the span now runs from the bin after the one
        holding the last change (20:57 UTC, so 21:00) through the bin
        holding the recovery reading (05:02 UTC, so 05:00), 17 bins; before,
        the two hours before midnight stayed zero use and the recovery bin
        stayed a measured label holding hours of use."""
        # Recorder outage 10 Jul 22:00 BST → 11 Jul 06:00 BST; the device
        # reset at midnight and the recovery reading carries its use since.
        out_start, out_end = pd.Timestamp("2026-07-10 21:00"), pd.Timestamp("2026-07-11 05:00")
        ds, vals = _punctual(_start(), NOW.replace(tzinfo=None), drop=(out_start, out_end))
        rows = {LOAD: _rows(ds, vals)}
        _, old = _fetch(tmp_path / "a.db", _exp(), rows, patched=True, monkeypatch=monkeypatch)
        _, new = _fetch(tmp_path / "b.db", _exp(), rows)

        span = ((new.index >= pd.Timestamp("2026-07-10 21:00"))
                & (new.index <= pd.Timestamp("2026-07-11 05:00")))
        assert new["y"][span].isna().all() and span.sum() == 17
        assert old["y"][span].notna().all(), "premise: measured before"
        pd.testing.assert_series_equal(new["y"][~span], old["y"][~span])

    def test_gap_free_counter_is_bit_identical(self, tmp_path, monkeypatch):
        ds, vals = _punctual(_start(), NOW.replace(tzinfo=None))
        rows = {LOAD: _rows(ds, vals)}
        _, old = _fetch(tmp_path / "a.db", _exp(), rows, patched=True, monkeypatch=monkeypatch)
        _, new = _fetch(tmp_path / "b.db", _exp(), rows)
        pd.testing.assert_frame_equal(new, old)

    def test_not_a_daily_counter_is_left_alone(self, tmp_path, monkeypatch):
        ds, vals = _punctual(_start(), MIDNIGHT - pd.Timedelta(minutes=10))
        rows = {LOAD: _rows(ds, vals)}
        exp = _exp(reset_daily=False)
        calls = []
        monkeypatch.setattr(preprocessing, "find_stuck_daily_counter",
                            lambda *a, **k: calls.append(1) or StuckCounterReport())
        _fetch(tmp_path / "a.db", exp, rows, {LOAD: f"{vals[-1]:.4f}"})
        assert calls == []

    def test_stuck_parent_under_load_subtract(self, tmp_path):
        exp = _exp(load_subtract=[SubtractCfg(
            entity_id=EV, source="cumulative_daily", on_missing="zero")])
        ds, vals = _punctual(_start(), MIDNIGHT - pd.Timedelta(minutes=10))
        ev_ds, ev_vals = _punctual(_start(), NOW.replace(tzinfo=None), rate=RATE / 4)
        app, df = _fetch(tmp_path / "a.db", exp,
                         {LOAD: _rows(ds, vals), EV: _rows(ev_ds, ev_vals)},
                         {LOAD: f"{vals[-1]:.4f}"})
        assert df["y"][MIDNIGHT:].isna().all()
        net = app.history_db.get_history(app.history_db.net_actuals_table(exp.name))
        net = net.set_index("ds")["y"]
        written = net[net.index >= MIDNIGHT]
        assert len(written) > 0 and written.isna().all(), (
            "the stuck stretch was recorded as measured net use"
        )
        assert app._net_today[exp.name]["value"] == 0.0


class TestSeed:
    def _publish(self, app, exp):
        start = pd.Timestamp(datetime.utcnow().replace(second=0, microsecond=0))
        ds_future = pd.DatetimeIndex(
            [start + pd.Timedelta(minutes=INTERVAL * (i + 1)) for i in range(4)])
        _run(app._publish_forecast_sensors(
            exp_cfg=exp, y_pred=np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32),
            ds_future=ds_future, model_name="lightgbm",
            last_trained_iso="2026-10-01T00:00:00Z",
        ))
        return app.ha_interface.captured["sensor.mlfl_house_load_cumulative"][1]

    def test_stuck_counter_seeds_from_zero(self, tmp_path, caplog):
        """v2.63.0 review: the seed now reads the live state even with the
        flag set (it did not before), and seeds 0 because it still holds
        the stuck reading; a flag left by a failed fetch must not seed 0
        after the counter has moved (``test_stuck_daily_counter_review``)."""
        exp = _exp()
        app = _make_app(tmp_path / "a.db", exp, _StubHA({}, states={LOAD: "17.2"}))
        app._cached_models = {exp.name: {"model_version": "v1"}}
        app._stuck_daily_counter[exp.name] = {"since": MIDNIGHT, "value": 17.2}
        with caplog.at_level(logging.WARNING, logger="ml_forecast_lab.main"):
            attrs = self._publish(app, exp)
        assert attrs["seeded_with"] == 0.0
        assert LOAD in app.ha_interface.state_reads
        assert any("has not reset since midnight" in r.getMessage()
                   for r in caplog.records)

    def test_otherwise_the_seed_is_the_targets_reading(self, tmp_path):
        exp = _exp()
        app = _make_app(tmp_path / "a.db", exp, _StubHA({}, states={LOAD: "17.2"}))
        app._cached_models = {exp.name: {"model_version": "v1"}}
        assert self._publish(app, exp)["seeded_with"] == pytest.approx(17.2)

    def test_a_later_fetch_clears_the_stuck_state(self, tmp_path):
        ds, vals = _punctual(_start(), NOW.replace(tzinfo=None))
        app = _make_app(tmp_path / "a.db", _exp(), _StubHA({LOAD: _rows(ds, vals)}))
        app._stuck_daily_counter["house_load"] = {"since": MIDNIGHT, "value": 1.0}
        _run(app._fetch_and_preprocess(_exp(), now=NOW))
        assert "house_load" not in app._stuck_daily_counter
