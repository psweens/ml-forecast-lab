"""v2.63.0: the stuck-daily-counter check, as fixed after its final review.

Four defects of the reviewed design are pinned here:

- With ``load_subtract``, today's cumulative seed comes from a second
  subtraction run on the series before masking. That run logged as if it
  were the real one, so every fetch with a stuck stretch in the window
  issued a WARNING naming the stall's day "unmeasured" (the labels and the
  net-actuals table keep it measured) and a below-zero INFO line
  contradicting the real run's audit. ``apply_load_subtract(quiet=True)``
  now logs nothing for that run.
- Every midnight was judged for punctuality, so separate overnight outages
  counted against it: three in a 14-day window (11 of 14 on time) switched
  the check off for the counters that need it most. A midnight is now
  judged only when the counter changed within the on-time limit before it;
  missed-midnight detection still applies to every midnight.
- A midnight was skipped whenever the last reading before it was zero, so a
  counter whose reset is recorded a few minutes before local midnight (a
  device clock running fast) had every midnight skipped and its stalls were
  never recognised. A drop to zero within the limit before midnight is now
  that midnight's reset, judged and on time.
- With no interval masked, the open-span WARNING said Home Assistant had no
  current reading, also when it had not been asked. It is worded neutrally.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

import tests.unit.test_stuck_daily_counter as base
from ml_forecast_lab import preprocessing
from ml_forecast_lab.preprocessing import find_stuck_daily_counter
from tests.unit.test_stuck_daily_counter import (
    EV,
    INTERVAL,
    LOAD,
    MIDNIGHT,
    NOW,
    _exp,
    _fetch,
    _lazy,
    _make_app,
    _punctual,
    _rows,
    _run,
    _start,
    _StubHA,
)
from tests.unit.test_stuck_daily_counter_review import (
    _ev_local_reset,
    _lazy_boost,
    _subtract_exp,
    _utc_reset_daytime,
)

LONDON = ZoneInfo("Europe/London")


def _stuck_warnings(caplog):
    return [r.getMessage() for r in caplog.records
            if r.levelno == logging.WARNING
            and "has probably stopped reporting" in r.getMessage()]


# ---------------------------------------------------------------------
# The seed-only subtraction logs nothing
# ---------------------------------------------------------------------

def _parent_and_ev_evening(start, end, drop, unmetered_day=None):
    """Every 5 min from :02 local. House base load 0.02 kWh/min; the EV
    charges 20:00-24:00 local, 7 kWh a night, and the parent meter counts
    both, except on local date ``unmetered_day``, when the EV's charge does
    not reach it (a real deficit the subtraction reports). ``drop`` is a
    parent outage."""
    local = pd.date_range(
        pd.Timestamp(start).tz_localize("UTC").tz_convert(LONDON).floor("h"),
        pd.Timestamp(end).tz_localize("UTC").tz_convert(LONDON), freq="5min",
    ) + pd.Timedelta(minutes=2)
    mins = (local - local.normalize()).total_seconds() / 60.0
    house = 0.02 * mins
    ev = np.clip(mins - 20 * 60, 0, 240) * (7.0 / 240)
    parent = house + ev
    if unmetered_day is not None:
        parent = np.where(local.normalize().tz_localize(None)
                          == pd.Timestamp(unmetered_day), house, parent)
    ds = local.tz_convert("UTC").tz_localize(None)
    keep = (ds >= pd.Timestamp(start)) & (ds <= pd.Timestamp(end))
    p_keep = keep & ~((ds >= pd.Timestamp(drop[0])) & (ds < pd.Timestamp(drop[1])))
    return (ds[p_keep], parent[p_keep]), (ds[keep], ev[keep])


def _subtract_lines(records):
    return [(r.levelno, r.getMessage()) for r in records
            if r.name == "ml_forecast_lab.preprocessing"
            and r.getMessage().startswith("load_subtract:")]


class _Capture(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.records: list = []

    def emit(self, record):
        self.records.append(record)


class TestSeedOnlySubtractionIsQuiet:
    def test_fetch_logs_exactly_the_real_subtractions_lines(
            self, tmp_path, caplog, monkeypatch):
        # Parent stalls 10 Jul 18:00 BST, back 11 Jul 06:02 BST, while the
        # EV it includes charges 20:00-24:00. On 5 Jul the EV's charge never
        # reached the parent: that day's deficit is real.
        out = (pd.Timestamp("2026-07-10 17:00"), pd.Timestamp("2026-07-11 05:00"))
        (pds, pv), (eds, ev) = _parent_and_ev_evening(
            _start(), NOW.replace(tzinfo=None), out, unmetered_day="2026-07-05")
        exp = _subtract_exp()
        calls = []
        original = preprocessing.apply_load_subtract

        def spy(*a, **k):
            calls.append((a, k))
            return original(*a, **k)

        monkeypatch.setattr(preprocessing, "apply_load_subtract", spy)
        with caplog.at_level(logging.INFO, logger="ml_forecast_lab"):
            app, df = _fetch(tmp_path / "a.db", exp,
                             {LOAD: _rows(pds, pv), EV: _rows(eds, ev)})
        fetched = _subtract_lines(caplog.records)
        assert df["y"]["2026-07-10 17:00":"2026-07-11 05:00"].isna().all(), (
            "premise: a closed stuck span in the window")
        assert len(calls) == 2 and not calls[0][1].get("quiet"), (
            "premise: the labels' subtraction, then the seed's")

        # The lines the real subtraction (the one the labels come from)
        # logs on its own.
        handler = _Capture()
        pre = logging.getLogger("ml_forecast_lab.preprocessing")
        pre.addHandler(handler)
        old_level = pre.level
        pre.setLevel(logging.INFO)
        try:
            original(*calls[0][0], **calls[0][1])
        finally:
            pre.removeHandler(handler)
            pre.setLevel(old_level)
        expected = _subtract_lines(handler.records)
        assert expected and "2.11 left over at day end" in expected[0][1], (
            "premise: the real subtraction reports 5 Jul's deficit")
        assert fetched == expected

        # 10 Jul stays measured in the net-actuals table, so naming it
        # unmeasured was false.
        net = app.history_db.get_history(
            app.history_db.net_actuals_table(exp.name)).set_index("ds")["y"]
        assert net["2026-07-09 23:00":"2026-07-10 22:30"].notna().sum() > 30
        assert not [m for _, m in fetched if "2026-07-10" in m]

    def test_quiet_changes_nothing_but_the_logging(self, caplog):
        # The parent stops counting for the last five hours of 1 Jul while
        # the subtracted sensor keeps reporting: 1 Jul is unmeasured.
        idx = pd.date_range("2026-07-01", periods=96, freq="30min")
        load = pd.Series(0.6, index=idx)
        load.iloc[38:48] = 0.0
        sub = pd.Series(0.0, index=idx)
        sub.iloc[38:48] = 0.9
        days = idx.normalize()
        cfg = {"entity_id": EV, "on_missing": "zero",
               "max_fraction_violation_pct": 50.0}
        with caplog.at_level(logging.INFO, logger="ml_forecast_lab.preprocessing"):
            loud, loud_audit = preprocessing.apply_load_subtract(
                load, [(cfg, sub)], carry_deficit_days=days)
        assert loud_audit["unmeasured_days"] and _subtract_lines(caplog.records)
        caplog.clear()
        with caplog.at_level(logging.DEBUG, logger="ml_forecast_lab.preprocessing"):
            quiet, quiet_audit = preprocessing.apply_load_subtract(
                load, [(cfg, sub)], carry_deficit_days=days, quiet=True)
        assert not caplog.records
        pd.testing.assert_series_equal(quiet, loud)
        assert quiet_audit == loud_audit


# ---------------------------------------------------------------------
# Punctuality is judged only where the counter was active before midnight
# ---------------------------------------------------------------------

def _with_overnight_outages(days):
    """An inverter total read every 5 min, with recorder outages 22:00-06:00
    BST on ``days``, stuck since 18:00 BST on 15 Oct."""
    ds, vals = _punctual(pd.Timestamp("2026-10-01 12:00"),
                         pd.Timestamp("2026-10-15 17:00"))
    keep = np.ones(len(ds), bool)
    for d in days:
        a = pd.Timestamp(d) + pd.Timedelta(hours=21)
        keep &= ~((ds >= a) & (ds < a + pd.Timedelta(hours=8)))
    return ds[keep], vals[keep]


class TestOvernightOutages:
    @pytest.mark.parametrize("days", [
        ("2026-10-03",),
        ("2026-10-03", "2026-10-06"),
        ("2026-10-03", "2026-10-06", "2026-10-09"),
        ("2026-10-03", "2026-10-06", "2026-10-09", "2026-10-12"),
    ])
    def test_past_outages_do_not_switch_the_check_off(self, days):
        # The first cut: 11 of 14 on time with three outages, so no spans
        # at all, the open one included.
        ds, vals = _with_overnight_outages(days)
        r = find_stuck_daily_counter(ds, vals, LONDON, INTERVAL,
                                     pd.Timestamp("2026-10-16 12:00"),
                                     live_value=float(vals[-1]))
        assert r.latency == pd.Timedelta(minutes=2)
        assert r.spans[:-1] == [
            (pd.Timestamp(d) + pd.Timedelta(hours=20, minutes=57),
             pd.Timestamp(d) + pd.Timedelta(hours=29, minutes=2))
            for d in days]
        assert r.spans[-1] == (pd.Timestamp("2026-10-15 16:57"), None)
        assert r.open_since == pd.Timestamp("2026-10-15 16:57")
        # Quiet from 21:57 BST, the outage midnights are not judged.
        assert (r.judged, r.on_time) == (14 - len(days), 14 - len(days))

    @pytest.mark.parametrize("counter", ["lazy", "boost", "ev", "utc_daytime"])
    def test_use_driven_counters_are_still_not_judged(self, counter):
        now = pd.Timestamp("2026-10-15 06:00")
        if counter == "lazy":
            ds, vals = _lazy(14, "2026-10-14")
        elif counter == "boost":
            ds, vals = _lazy_boost(14, "2026-10-14", skip_boost_days=(4, 9))
        elif counter == "ev":
            ds, vals = _ev_local_reset("2026-10-01", 14, short_nights=(13,))
        else:
            ds, vals = _utc_reset_daytime("2026-10-01", "2026-10-14")
            now = pd.Timestamp("2026-10-14 23:45")
        r = find_stuck_daily_counter(ds, vals, LONDON, INTERVAL, now,
                                     live_value=float(vals[-1]))
        assert r.active_hours_share < preprocessing.DAILY_RESET_ACTIVE_HOURS_SHARE
        assert r.latency is None and r.spans == []


# ---------------------------------------------------------------------
# A reset recorded a few minutes before midnight
# ---------------------------------------------------------------------

def _fast_clock(first_day, last, fast_min=3, idle_dates=(), hold_zero=False):
    """An inverter's daily total read every 5 min at :02, :07 ... :57 local
    (``first_day`` and ``last`` are local), on a device whose clock runs
    ``fast_min`` minutes fast: it resets when its own clock says midnight,
    so with 3 minutes the reset (a reading of 0) is recorded at 23:57 and
    nothing more before midnight. No use on the device dates in
    ``idle_dates``: the counter holds 0 all day. ``hold_zero``: no use
    between the device's reset and local midnight either."""
    local = pd.date_range(pd.Timestamp(first_day).tz_localize(LONDON),
                          pd.Timestamp(last).tz_localize(LONDON), freq="5min"
                          ) + pd.Timedelta(minutes=2)
    dev = local + pd.Timedelta(minutes=fast_min)
    vals = 0.02 * ((dev - dev.normalize()) / pd.Timedelta(minutes=1))
    idle = np.isin(dev.normalize().tz_localize(None),
                   pd.DatetimeIndex([pd.Timestamp(d) for d in idle_dates]))
    if hold_zero:
        idle |= np.asarray(dev.normalize() != local.normalize())
    vals = np.where(idle, 0.0, np.round(np.asarray(vals, dtype=float), 4))
    return local.tz_convert("UTC").tz_localize(None), vals


class TestEarlyReset:
    def test_premise_the_reset_is_the_last_reading_before_midnight(self):
        ds, vals = _fast_clock("2026-10-01", "2026-10-03")
        before = ds[ds < pd.Timestamp("2026-10-01 23:00")]
        assert before[-1] == pd.Timestamp("2026-10-01 22:57")
        assert vals[len(before) - 1] == 0.0 and vals[len(before) - 2] > 28

    def test_a_counter_three_minutes_fast_is_judged_and_its_stall_detected(self):
        # Stalls after 18:02 BST on 14 Oct, still stuck at 14:00 BST on the
        # 15th. The first cut skipped every midnight (judged 0).
        ds, vals = _fast_clock("2026-10-01", "2026-10-14 18:00")
        r = find_stuck_daily_counter(ds, vals, LONDON, INTERVAL,
                                     pd.Timestamp("2026-10-15 13:00"),
                                     live_value=float(vals[-1]))
        assert r.active_hours_share == 1.0
        assert (r.judged, r.on_time) == (13, 13)
        assert r.latency == pd.Timedelta(0)
        assert r.spans == [(pd.Timestamp("2026-10-14 17:02"), None)]
        assert r.open_midnight == pd.Timestamp("2026-10-14 23:00")

    def test_its_healthy_history_raises_no_span(self):
        ds, vals = _fast_clock("2026-10-01", "2026-10-15 12:00")
        r = find_stuck_daily_counter(ds, vals, LONDON, INTERVAL,
                                     pd.Timestamp("2026-10-15 12:00"))
        assert r.judged == 14 and r.latency == pd.Timedelta(0)
        assert r.spans == []

    def test_holding_zero_across_midnight_is_still_idle(self):
        # No use on 10 Oct (device date): the reset at 23:57 on the 9th is
        # that midnight's; the counter then holds 0 across the next
        # midnight, which has no drop before it and is skipped.
        ds, vals = _fast_clock("2026-10-01", "2026-10-15 12:00",
                               idle_dates=("2026-10-10",))
        r = find_stuck_daily_counter(ds, vals, LONDON, INTERVAL,
                                     pd.Timestamp("2026-10-15 12:00"))
        assert r.judged == 13 and r.latency == pd.Timedelta(0)
        assert r.spans == []

    def test_a_drop_hours_before_midnight_is_not_its_reset(self):
        # A device clock 90 min fast that then holds 0 until local
        # midnight: the drop is outside the limit, so every midnight is
        # skipped as before and nothing is judged.
        ds, vals = _fast_clock("2026-10-01", "2026-10-14 18:00", fast_min=90,
                               hold_zero=True)
        r = find_stuck_daily_counter(ds, vals, LONDON, INTERVAL,
                                     pd.Timestamp("2026-10-15 13:00"),
                                     live_value=float(vals[-1]))
        assert r.judged == 0 and r.latency is None and r.spans == []

    def test_through_the_fetch_path(self, tmp_path, caplog):
        ds, vals = _fast_clock(_start(), pd.Timestamp("2026-07-14 17:00"))
        with caplog.at_level(logging.WARNING, logger="ml_forecast_lab.main"):
            app, df = _fetch(tmp_path / "a.db", _exp(), {LOAD: _rows(ds, vals)},
                             {LOAD: f"{vals[-1]:.4f}"})
        msgs = _stuck_warnings(caplog)
        assert len(msgs) == 1 and "within a minute of midnight" in msgs[0]
        # The bin holding the last change (16:02 UTC) is kept, the rest
        # masked.
        assert ds[-1] == pd.Timestamp("2026-07-14 16:02")
        assert df["y"][pd.Timestamp("2026-07-14 16:00")] > 0
        assert df["y"]["2026-07-14 16:30":].isna().all()
        assert app._stuck_daily_counter["house_load"]["midnight"] == MIDNIGHT


# ---------------------------------------------------------------------
# The WARNING with no interval masked
# ---------------------------------------------------------------------

def test_warning_does_not_say_ha_has_no_reading_when_not_asked(tmp_path, caplog,
                                                                monkeypatch):
    # 00:45 BST: past the 00:32 deadline, but the last row (23:57 BST) is
    # under two intervals old, so HA's state is not read.
    monkeypatch.setattr(base, "NOW", datetime(2026, 7, 14, 23, 45, tzinfo=timezone.utc))
    ds, vals = _punctual(_start(), MIDNIGHT - pd.Timedelta(minutes=1))
    exp = _exp()
    ha = _StubHA({LOAD: _rows(ds, vals)}, {LOAD: f"{vals[-1]:.4f}"})
    app = _make_app(tmp_path / "a.db", exp, ha)
    with caplog.at_level(logging.WARNING, logger="ml_forecast_lab.main"):
        _run(app._fetch_and_preprocess(exp, now=base.NOW))
    assert ha.state_reads == [], "premise: HA was not asked"
    msgs = _stuck_warnings(caplog)
    assert len(msgs) == 1
    assert "Home Assistant" not in msgs[0]
    assert msgs[0].endswith(
        "so it has probably stopped reporting: no interval since then is in "
        "the data yet.")
