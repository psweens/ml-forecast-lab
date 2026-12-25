"""v2.63.0: the stuck-daily-counter check, as fixed after its review.

The first cut of ``find_stuck_daily_counter`` judged a counter punctual on
any change within the hour after midnight, so healthy counters were masked,
warned about and seeded from 0: a hot-water or EV counter whose first use is
usually a night boost within the hour, a counter that changes only with use
under the shipped default ``timezone: UTC``, and for two nights after the
spring clock change a counter that resets at UTC midnight. A counter now has
to change throughout the day first: the median, over complete local days
holding a change, of the share of local clock hours holding one must be at
least ``DAILY_RESET_ACTIVE_HOURS_SHARE``. A counter that changes only with
use never passes, so it keeps its zero-use nights.

The other defects pinned here: a span started at the missed midnight, so a
stall's hours before midnight stayed zero use; the bin holding the recovery
reading stayed a measured label carrying the whole stall's use; with
``load_subtract`` that recovery bin kept a subtracted sensor's overnight use
as net use, overstating the day's net total and today's cumulative seed; a
stuck flag left by a failed fetch seeded the cumulative sensor from 0 after
the counter had recovered; and the WARNING read "within 0 min" and "0
interval(s)". Scoring still reads the raw counter table (strict xfail at the
end, a limit for any recorder outage on a counter, not new here).
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from ml_forecast_lab import preprocessing
from ml_forecast_lab.config import AppConfig, SubtractCfg
from ml_forecast_lab.covariates import CovariateResolver
from ml_forecast_lab.db import HistoryDB
from ml_forecast_lab.main import MLForecastLabApp
from ml_forecast_lab.preprocessing import (
    _active_hour_shares,
    _local_midnights_utc,
    cumulative_to_interval,
    find_stuck_daily_counter,
    mask_stuck_spans,
    resample_to_grid,
)
from tests.unit.test_stuck_daily_counter import (
    EV,
    INTERVAL,
    LOAD,
    MIDNIGHT,
    NOW,
    _exp,
    _fetch,
    _make_app,
    _punctual,
    _rows,
    _run,
    _start,
    _StubHA,
)
from tests.unit.test_stuck_daily_counter import TestSeed as _Seed  # not collected twice

LONDON = ZoneInfo("Europe/London")


def _stuck_warnings(caplog):
    return [r.getMessage() for r in caplog.records
            if r.levelno == logging.WARNING
            and "has probably stopped reporting" in r.getMessage()]


# ---------------------------------------------------------------------
# Counters that change only with use are never judged
# ---------------------------------------------------------------------

def _lazy_boost(days, end_date, skip_boost_days=(), tz=LONDON, evening_use=False):
    """Hot-water / EV counter on a cheap night tariff: logs only on change,
    and its reset arrives with the day's first use. A boost at 00:30 runs on
    most nights; on ``skip_boost_days`` the first use is the 07:00 shower.
    ``evening_use`` adds a use at 23:30 every day."""
    ds, vals = [], []
    for i in range(days):
        day = pd.Timestamp(end_date) - pd.Timedelta(days=days - 1 - i)
        uses = [(7, 0, 0.8), (12, 0, 0.5), (19, 0, 1.2)]
        if evening_use:
            uses.append((23, 30, 0.3))
        if i not in skip_boost_days:
            uses = [(0, 30, 1.0), (1, 0, 1.0), (1, 30, 0.5)] + uses
        total = 0.0
        for hh, mm, use in uses:
            total += use
            t = pd.Timestamp(day.date()).replace(hour=hh, minute=mm).tz_localize(tz)
            ds.append(t.tz_convert("UTC").tz_localize(None))
            vals.append(round(total, 4))
    return pd.DatetimeIndex(ds), np.asarray(vals)


def _ev_local_reset(start_date, days, short_nights=()):
    """EV charger's energy today: resets to 0 at BST midnight and changes
    only while charging, every 5 min, 00:30-04:30 BST; on ``short_nights``
    only a 20-minute top-up."""
    ds, vals = [], []
    for i in range(days):
        m = (pd.Timestamp(start_date) + pd.Timedelta(days=i)).tz_localize(LONDON)
        ds.append(m.tz_convert("UTC").tz_localize(None))
        vals.append(0.0)
        for k in range(5, (20 if i in short_nights else 240) + 1, 5):
            t = m + pd.Timedelta(minutes=30 + k)
            ds.append(t.tz_convert("UTC").tz_localize(None))
            vals.append(round(7.0 / 240 * k, 4))
    return pd.DatetimeIndex(ds), np.asarray(vals)


def _utc_reset_daytime(start, end):
    """Resets to 0 at 00:00:30 UTC (its device keeps UTC) and changes only
    in use, 08:00-20:00 UTC, every 5 min."""
    ds, vals = [], []
    for day in pd.date_range(start, end, freq="D"):
        ds.append(day + pd.Timedelta(seconds=30))
        vals.append(0.0)
        for k, t in enumerate(pd.date_range(day + pd.Timedelta(hours=8),
                                            day + pd.Timedelta(hours=20), freq="5min")):
            ds.append(t)
            vals.append(round(0.05 * (k + 1), 4))
    return pd.DatetimeIndex(ds), np.asarray(vals)


class TestActivityGate:
    @pytest.mark.parametrize("evening_use, judged, share", [
        # v2.63.0 final review: quiet from 19:00, no midnight is judged.
        (False, (0, 0), 5 / 24),
        # With a 23:30 use every midnight is judged, and 11 of 13 are on
        # time: only the activity gate keeps the boost-less nights.
        (True, (13, 11), 6 / 24),
    ])
    def test_lazy_counter_with_a_usual_night_boost_is_not_masked(
            self, evening_use, judged, share):
        # Boost-less nights 4 and 9: the first cut judged 11 of 13 midnights
        # on time (the boost at 00:30) and masked both nights.
        ds, vals = _lazy_boost(14, "2026-10-14", skip_boost_days=(4, 9),
                               evening_use=evening_use)
        r = find_stuck_daily_counter(ds, vals, LONDON, INTERVAL,
                                     pd.Timestamp("2026-10-15 06:00"),
                                     live_value=float(vals[-1]))
        assert (r.judged, r.on_time) == judged
        assert r.active_hours_share == pytest.approx(share)
        assert r.latency is None and r.spans == []

    def test_lazy_counter_tonight_without_boost_keeps_its_zero_use(self, tmp_path, caplog):
        now = datetime(2026, 7, 15, 5, 0, tzinfo=timezone.utc)   # 06:00 BST
        ds, vals = _lazy_boost(15, "2026-07-15", skip_boost_days=(4, 9, 14))
        keep = ds <= pd.Timestamp(now.replace(tzinfo=None))
        ds, vals = ds[keep], vals[keep]
        exp = _exp()
        app = _make_app(tmp_path / "a.db", exp,
                        _StubHA({LOAD: _rows(ds, vals)}, {LOAD: f"{vals[-1]:.4f}"}))
        with caplog.at_level(logging.WARNING, logger="ml_forecast_lab.main"):
            df = _run(app._fetch_and_preprocess(exp, now=now))
        assert not _stuck_warnings(caplog)
        assert exp.name not in app._stuck_daily_counter
        tonight = df["y"]["2026-07-14 23:00":]
        assert len(tonight) >= 12 and tonight.eq(0).all()

    def test_default_utc_timezone_and_a_counter_used_only_at_night(self, tmp_path, caplog):
        now = datetime(2026, 7, 15, 13, 0, tzinfo=timezone.utc)
        ds, vals = _ev_local_reset("2026-06-30", 16, short_nights=(15,))
        keep = ds <= pd.Timestamp(now.replace(tzinfo=None))
        ds, vals = ds[keep], vals[keep]
        exp = _exp()
        ha = _StubHA({LOAD: _rows(ds, vals)}, {LOAD: f"{vals[-1]:.4f}"})
        app = MLForecastLabApp()
        app.history_db = HistoryDB(tmp_path / "a.db")
        app.ha_interface = ha
        app.config = AppConfig(experiments=[exp])          # timezone left at UTC
        assert app.config.timezone == "UTC"
        app.covariate_resolver = CovariateResolver(
            ha, history_db=app.history_db,
            retention_provider=app._retention_days_for_table)
        with caplog.at_level(logging.WARNING, logger="ml_forecast_lab.main"):
            df = _run(app._fetch_and_preprocess(exp, now=now))
        assert not _stuck_warnings(caplog)
        assert exp.name not in app._stuck_daily_counter
        assert df["y"]["2026-07-15 00:00":].notna().all()

    def test_utc_reset_counter_after_the_spring_clock_change(self):
        # Clocks go forward 29 Mar 2026; from 30 Mar local midnight is
        # 23:00 UTC and this counter's reset comes 60.5 min after it. The
        # first cut masked 29 Mar 23:00 → 30 Mar 00:00:30 and tonight.
        ds, vals = _utc_reset_daytime("2026-03-16", "2026-03-30")
        r = find_stuck_daily_counter(ds, vals, LONDON, INTERVAL,
                                     pd.Timestamp("2026-03-30 23:45"),
                                     live_value=float(vals[-1]))
        assert r.active_hours_share < preprocessing.DAILY_RESET_ACTIVE_HOURS_SHARE
        assert r.spans == []

    def test_october_inverter_stall_across_two_midnights_is_masked(self):
        # An inverter's daily load total, changing every few minutes, stalls
        # at 18:00 BST on 13 Oct (17.2 kWh by then in the real log) and
        # holds across two midnights; still stuck at noon on the 16th.
        ds, vals = _punctual("2026-10-01", "2026-10-13 17:00")
        r = find_stuck_daily_counter(ds, vals, LONDON, INTERVAL,
                                     pd.Timestamp("2026-10-16 12:00"),
                                     live_value=float(vals[-1]))
        assert r.active_hours_share == 1.0 and r.active_days >= 12
        assert r.latency == pd.Timedelta(minutes=2)
        assert r.spans == [(pd.Timestamp("2026-10-13 16:57"), None)]
        assert r.open_midnight == pd.Timestamp("2026-10-13 23:00")

    def test_idle_night_hours_fail_the_gate(self):
        # A house total that resolves only whole steps and does not move
        # 01:00-04:00 local (20 of 24 hours, 0.83) is not judged, so its
        # quiet stretch after a missed midnight is left as zero use.
        ds, vals = _punctual("2026-10-01", "2026-10-15 22:50")
        local_hour = (ds.tz_localize("UTC").tz_convert(LONDON).hour)
        idle = (local_hour >= 1) & (local_hour < 5)
        held = pd.Series(np.where(idle, np.nan, vals)).ffill().to_numpy()
        r = find_stuck_daily_counter(ds, held, LONDON, INTERVAL,
                                     pd.Timestamp("2026-10-16 12:00"),
                                     live_value=float(held[-1]))
        assert r.active_hours_share == pytest.approx(20 / 24)
        assert r.latency is None and r.spans == []

    def test_days_without_a_change_do_not_hide_a_long_outage(self):
        # Stuck for eight of fourteen days: counted in, the median share
        # would be 0 and the outage would hide itself.
        ds, vals = _punctual("2026-10-01", "2026-10-07 22:50")
        r = find_stuck_daily_counter(ds, vals, LONDON, INTERVAL,
                                     pd.Timestamp("2026-10-15 12:00"),
                                     live_value=float(vals[-1]))
        assert r.active_days == 6 and r.active_hours_share == 1.0
        assert r.spans == [(pd.Timestamp("2026-10-07 22:47"), None)]

    @pytest.mark.parametrize("tz, day, hours", [
        (LONDON, "2026-03-29", 23),             # spring forward
        (LONDON, "2026-10-25", 25),             # fall back: 01:00 twice
        (ZoneInfo("Asia/Kolkata"), "2026-10-10", 24),
    ])
    def test_shares_count_real_local_clock_hours(self, tz, day, hours):
        m0 = pd.Timestamp(day).tz_localize(tz).tz_convert("UTC").tz_localize(None)
        m1 = (pd.Timestamp(day) + pd.Timedelta(days=1)).tz_localize(tz) \
            .tz_convert("UTC").tz_localize(None)
        assert (m1 - m0) == pd.Timedelta(hours=hours)
        every_5 = pd.date_range(m0 + pd.Timedelta(minutes=2), m1, freq="5min")
        ms = _local_midnights_utc(m0 - pd.Timedelta(minutes=1), m1, tz)
        assert _active_hour_shares(every_5.to_numpy(), ms, tz) == [1.0]
        # One change in every other real hour.
        odd = every_5[((every_5 - m0) // pd.Timedelta(hours=1)) % 2 == 0]
        share = _active_hour_shares(odd.to_numpy(), ms, tz)[0]
        assert share == pytest.approx(np.ceil(hours / 2) / hours)


# ---------------------------------------------------------------------
# Span edges: from the last change through the recovery reading's bin
# ---------------------------------------------------------------------

def _grid_of(readings, freq="30min"):
    """The fetch path's interval grid from (time, reading) pairs."""
    s = pd.Series([v for _, v in readings],
                  index=pd.DatetimeIndex([pd.Timestamp(t) for t, _ in readings]))
    s = cumulative_to_interval(s, interval_minutes=30, reset_daily=True)
    return resample_to_grid(s, freq=freq, method="sum")


class TestSpanEdges:
    @pytest.mark.parametrize("last, rec, kept_last, masked_first, masked_last, kept_after", [
        # Readings exactly on a boundary are in the bin they start.
        ("10:30:00", "13:00:00", "10:30", "11:00", "13:00", "13:30"),
        ("10:29:59", "12:59:59", "10:00", "10:30", "12:30", "13:00"),
    ])
    def test_kept_and_masked_bins(self, last, rec, kept_last, masked_first,
                                  masked_last, kept_after):
        day = "2026-07-10 "
        readings = [(day + "09:00", 1.0), (day + "09:40", 2.0), (day + "10:05", 3.0),
                    (day + last, 4.0), (day + rec, 9.0), (day + "13:40", 10.0),
                    (day + "14:10", 11.0)]
        grid = _grid_of(readings)
        # The convention mask_stuck_spans relies on: a reading's rise is in
        # the bin holding it.
        assert grid[pd.Timestamp(day + kept_last)] >= 1.0
        assert grid[pd.Timestamp(day + masked_last)] == pytest.approx(5.0)
        masked, counts = mask_stuck_spans(
            grid, [(pd.Timestamp(day + last), pd.Timestamp(day + rec))], "30min")
        b = lambda hm: pd.Timestamp(day + hm)  # noqa: E731
        assert masked[:b(kept_last)].notna().all()
        assert masked[b(masked_first):b(masked_last)].isna().all()
        assert masked[b(kept_after):].notna().all()
        assert counts == [int(masked.isna().sum())]
        pd.testing.assert_series_equal(masked[masked.notna()], grid[masked.notna()])

    def test_open_span_masks_every_bin_after_the_last_change(self):
        grid = pd.Series(0.6, index=pd.date_range("2026-07-14 20:00", "2026-07-15 02:00",
                                                  freq="30min"))
        masked, counts = mask_stuck_spans(grid, [(pd.Timestamp("2026-07-14 22:47"), None)],
                                          "30min")
        assert masked[:"2026-07-14 22:30"].notna().all()
        assert masked["2026-07-14 23:00":].isna().all() and counts == [7]

    def test_stall_hours_before_midnight_are_unmeasured(self, tmp_path):
        # Stalls at 18:00 BST on 10 Jul, recovers 11 Jul 06:00 BST. The first
        # cut kept 17:30-22:30 UTC as eleven measured zero-use bins.
        out = (pd.Timestamp("2026-07-10 17:00"), pd.Timestamp("2026-07-11 05:00"))
        ds, vals = _punctual(_start(), NOW.replace(tzinfo=None), drop=out)
        _, df = _fetch(tmp_path / "a.db", _exp(), {LOAD: _rows(ds, vals)})
        y = df["y"]
        assert y[pd.Timestamp("2026-07-10 16:30")] > 0          # last change 16:57
        assert y["2026-07-10 17:00":"2026-07-11 05:00"].isna().all()
        assert y[pd.Timestamp("2026-07-11 05:30")] > 0

    def test_recovery_bin_is_unmeasured(self, tmp_path):
        # With the clip off, the recovery bin held the stall's 6 h of use
        # (7.74 kWh against a typical 0.6) as one measured label.
        out = (pd.Timestamp("2026-07-10 21:00"), pd.Timestamp("2026-07-11 05:00"))
        ds, vals = _punctual(_start(), NOW.replace(tzinfo=None), drop=out)
        _, df = _fetch(tmp_path / "a.db", _exp(outlier_method="off"),
                       {LOAD: _rows(ds, vals)})
        y = df["y"]
        assert np.isnan(y[pd.Timestamp("2026-07-11 05:00")])
        assert y[pd.Timestamp("2026-07-11 05:30")] == pytest.approx(0.6)
        assert y.max() <= 0.6 + 1e-9


# ---------------------------------------------------------------------
# load_subtract: the masked stretch is never counted as net use
# ---------------------------------------------------------------------

def _parent_and_ev(start, end, drop=None):
    """Every 5 min from :02 local. House base load 0.02 kWh/min all day;
    the EV charges 00:30-04:30 local, 7 kWh a night. The parent meter counts
    both; both reset at local midnight. ``drop`` is a parent outage."""
    local = pd.date_range(
        pd.Timestamp(start).tz_localize("UTC").tz_convert(LONDON).floor("h"),
        pd.Timestamp(end).tz_localize("UTC").tz_convert(LONDON), freq="5min",
    ) + pd.Timedelta(minutes=2)
    mins = (local - local.normalize()).total_seconds() / 60.0
    house = 0.02 * mins
    ev = np.clip(mins - 30, 0, 240) * (7.0 / 240)
    ds = local.tz_convert("UTC").tz_localize(None)
    keep = (ds >= pd.Timestamp(start)) & (ds <= pd.Timestamp(end))
    p_keep = keep.copy()
    if drop is not None:
        p_keep &= ~((ds >= pd.Timestamp(drop[0])) & (ds < pd.Timestamp(drop[1])))
    return (ds[p_keep], (house + ev)[p_keep]), (ds[keep], ev[keep])


def _subtract_exp():
    return _exp(load_subtract=[SubtractCfg(
        entity_id=EV, source="cumulative_daily", on_missing="zero")])


class TestLoadSubtract:
    def test_recovered_parent_does_not_overstate_the_days_net_use(self, tmp_path):
        # Parent stopped 10 Jul 22:00 BST, back 11 Jul 06:02 BST with the
        # day's count so far; the EV kept reporting its 7 kWh. The first cut
        # wrote 35.74 kWh of net use for 11 Jul (true 28.8): the recovery bin
        # kept the EV's charge.
        out = (pd.Timestamp("2026-07-10 21:00"), pd.Timestamp("2026-07-11 05:00"))
        (pds, pv), (eds, ev) = _parent_and_ev(_start(), NOW.replace(tzinfo=None), drop=out)
        exp = _subtract_exp()
        app, _ = _fetch(tmp_path / "a.db", exp, {LOAD: _rows(pds, pv), EV: _rows(eds, ev)})
        net = app.history_db.get_history(app.history_db.net_actuals_table(exp.name))
        net = net.set_index("ds")["y"]
        day = net["2026-07-10 23:00":"2026-07-11 22:30"]
        assert day["2026-07-10 23:00":"2026-07-11 05:00"].isna().all()
        # Only measured bins count: 06:30-24:00 BST of house use, an
        # undercount of the masked hours, never more than the true total.
        assert day.sum() == pytest.approx(0.02 * 30 * 35, abs=0.05)
        assert day.sum() <= 0.02 * 1440 + 1e-6

    def test_recovered_parent_seeds_todays_true_net_use(self, tmp_path):
        # Parent stalled 14 Jul 22:00 BST, back 15 Jul 10:02 BST with the
        # day's count so far; 14:00 BST now. House use so far is 16.8 kWh.
        # Masking first and summing the measured net bins overstated it
        # (23.74: the recovery bin kept the EV's 7 kWh); masking the
        # recovery bin as well then undercounted it (4.2: only 10:30-14:00).
        # The seed is now the day's subtraction before masking, where the
        # deficit carry takes the EV's charge off the recovery reading.
        out = (pd.Timestamp("2026-07-14 21:00"), pd.Timestamp("2026-07-15 09:00"))
        (pds, pv), (eds, ev) = _parent_and_ev(_start(), NOW.replace(tzinfo=None), drop=out)
        exp = _subtract_exp()
        app, _ = _fetch(tmp_path / "a.db", exp, {LOAD: _rows(pds, pv), EV: _rows(eds, ev)})
        seed = app._net_today[exp.name]["value"]
        assert seed == pytest.approx(0.02 * 14 * 60, abs=0.1)
        # The labels and the net-actuals table stay masked over the stretch.
        net = app.history_db.get_history(app.history_db.net_actuals_table(exp.name))
        net = net.set_index("ds")["y"]
        assert net["2026-07-14 21:00":"2026-07-15 09:00"].isna().all()

    def test_open_stretch_seed_is_the_measured_bins(self, tmp_path):
        # Still stuck at 14:00 BST: nothing since the stall is known, and
        # the subtraction before masking gives the same figure (0 today).
        out = (pd.Timestamp("2026-07-14 21:00"), NOW.replace(tzinfo=None))
        (pds, pv), (eds, ev) = _parent_and_ev(_start(), NOW.replace(tzinfo=None), drop=out)
        exp = _subtract_exp()
        app, _ = _fetch(
            tmp_path / "a.db", exp, {LOAD: _rows(pds, pv), EV: _rows(eds, ev)},
        )
        assert app._net_today[exp.name]["value"] == pytest.approx(0.0, abs=1e-9)


# ---------------------------------------------------------------------
# The seed after a failed fetch, and the WARNING
# ---------------------------------------------------------------------

class _FlakyHA(_StubHA):
    fail = False

    async def get_history(self, *a, **k):
        if self.fail:
            raise RuntimeError("HA 504 Gateway Timeout (simulated)")
        return await super().get_history(*a, **k)


class TestSeedAndWarning:
    def _stuck_app(self, tmp_path):
        ds, vals = _punctual(_start(), MIDNIGHT - pd.Timedelta(minutes=10))
        exp = _exp()
        ha = _FlakyHA({LOAD: _rows(ds, vals)}, states={LOAD: f"{vals[-1]:.4f}"})
        app = _make_app(tmp_path / "a.db", exp, ha)
        _run(app._fetch_and_preprocess(exp, now=NOW))
        assert exp.name in app._stuck_daily_counter
        app._cached_models = {exp.name: {"model_version": "v1"}}
        return app, exp, ha, float(vals[-1])

    def test_a_stale_flag_seeds_from_the_live_state_once_it_moved(self, tmp_path, caplog):
        app, exp, ha, _ = self._stuck_app(tmp_path)
        # The counter recovered (3.5 kWh today), but this tick's history
        # request fails, so the flag from the last tick is still set.
        ha.states[LOAD] = "3.5"
        ha.fail = True
        with pytest.raises(RuntimeError):
            _run(app._fetch_and_preprocess(exp, now=NOW))
        assert exp.name in app._stuck_daily_counter
        with caplog.at_level(logging.WARNING, logger="ml_forecast_lab.main"):
            attrs = _Seed()._publish(app, exp)
        assert attrs["seeded_with"] == pytest.approx(3.5)
        assert not any("has not reset since midnight" in r.getMessage()
                       for r in caplog.records)

    def test_a_flag_still_matching_the_live_state_seeds_zero(self, tmp_path):
        app, exp, ha, held = self._stuck_app(tmp_path)
        ha.fail = True
        with pytest.raises(RuntimeError):
            _run(app._fetch_and_preprocess(exp, now=NOW))
        assert _Seed()._publish(app, exp)["seeded_with"] == 0.0

    def test_warning_names_the_last_change_and_the_midnight(self, tmp_path, caplog):
        # Stalled at 18:00 BST yesterday: the warning names that time, not
        # only midnight, and counts the intervals since it.
        ds, vals = _punctual(_start(), pd.Timestamp("2026-07-14 17:00"))
        with caplog.at_level(logging.WARNING, logger="ml_forecast_lab.main"):
            _fetch(tmp_path / "a.db", _exp(), {LOAD: _rows(ds, vals)},
                   {LOAD: f"{vals[-1]:.4f}"})
        msgs = _stuck_warnings(caplog)
        assert len(msgs) == 1
        assert "has not changed since 14 Jul 17:57" in msgs[0]
        assert "after local midnight (15 Jul 00:00)" in msgs[0]
        assert "within 2 min of midnight" in msgs[0]
        assert "the 40 interval(s) since then are treated as unmeasured" in msgs[0]

    def test_no_live_reading_does_not_report_zero_intervals(self, tmp_path, caplog):
        ds, vals = _punctual(_start(), MIDNIGHT - pd.Timedelta(minutes=10))
        with caplog.at_level(logging.WARNING, logger="ml_forecast_lab.main"):
            _, df = _fetch(tmp_path / "a.db", _exp(), {LOAD: _rows(ds, vals)},
                           {LOAD: "unavailable"})
        msgs = _stuck_warnings(caplog)
        assert len(msgs) == 1
        assert " 0 interval(s)" not in msgs[0]
        # v2.63.0 final review: worded neutrally, as for HA not asked.
        assert msgs[0].endswith(
            "probably stopped reporting: no interval since then is in the "
            "data yet.")
        assert df.index[-1] == pd.Timestamp("2026-07-14 22:30")

    def test_latency_under_a_minute_reads_within_a_minute(self, tmp_path, caplog):
        # Read on the hour, so each reset is recorded right at midnight.
        ds, vals = _punctual(_start(), MIDNIGHT - pd.Timedelta(minutes=10), offset_min=0)
        with caplog.at_level(logging.WARNING, logger="ml_forecast_lab.main"):
            _fetch(tmp_path / "a.db", _exp(), {LOAD: _rows(ds, vals)},
                   {LOAD: f"{vals[-1]:.4f}"})
        msgs = _stuck_warnings(caplog)
        assert len(msgs) == 1
        assert "within a minute of midnight" in msgs[0]
        assert "within 0 min" not in msgs[0]


# ---------------------------------------------------------------------
# Left as it was: scoring reads the raw counter table
# ---------------------------------------------------------------------

@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "Accuracy and band calibration of an experiment without load_subtract "
    "read the raw counter table, where a bin with no reading is a zero "
    "increment and the recovery reading's bin holds the outage's use; true "
    "of any recorder outage on a counter since v2.52.4, not only stuck "
    "spans. Remove this marker with the fix."))
def test_scored_actuals_leave_a_stuck_stretch_unmeasured(tmp_path):
    out = (pd.Timestamp("2026-07-10 21:00"), pd.Timestamp("2026-07-11 05:00"))
    ds, vals = _punctual(_start(), NOW.replace(tzinfo=None), drop=out)
    exp = _exp()
    app, df = _fetch(tmp_path / "a.db", exp, {LOAD: _rows(ds, vals)})
    db = app.history_db
    with db._lock:
        cur = db.conn.cursor()
        db._materialise_actuals_increments(
            cur, db.actuals_table_for(exp), exp.interval_minutes * 60, None)
        rows = cur.execute(
            "SELECT grid_dt, value FROM _mlfl_actuals_vals_tmp "
            "WHERE grid_dt >= '2026-07-10 21:00:00' "
            "AND grid_dt <= '2026-07-11 05:00:00'").fetchall()
        db._drop_actuals_grid(cur)
    assert df["y"]["2026-07-10 21:00":"2026-07-11 05:00"].isna().all()
    assert len(rows) == 17
    assert all(v is None for _, v in rows)
