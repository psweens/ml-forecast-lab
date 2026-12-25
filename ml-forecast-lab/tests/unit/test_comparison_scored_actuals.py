"""Forecast Comparison: what is scored, and what counts as a running total
(v2.65.0).

Defects up to v2.64.0, each pinned end to end in
``test_audit_totals_and_accuracy.py``:

- forecasts were scored against the last reading of each interval, which is
  not what a model is trained on: for a power sensor it counted the movement
  inside an interval as forecast error, and differencing it for a counter
  lost the use recorded after a quiet interval and in the interval of the
  reset;
- an external forecast with its running-total option on automatic was read
  as a running total whenever most of its steps were not falls, and a step
  from zero to zero is not a fall: a solar forecast in midwinter, or any
  forecast of a load that is mostly off, was differenced.

This file pins the rules that replaced them:

- the automatic check looks at the changes only, so a per-interval forecast
  of an intermittent load stays per-interval;
- its documented price: a total with fewer than four rises per reset is not
  recognised, and the explicit option still differences it;
- the interval still being filled is drawn on the chart and not scored.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.unit.test_audit_totals_and_accuracy import (  # noqa: F401
    COMPARISON_NOW, INTERVAL, _Clock, _compare, _external, _log_daily,
    _log_external_daily, _store, db,
)

GRID = pd.date_range("2026-12-01", periods=20 * 48, freq="30min")


def _bursts(per_day, seed=0):
    """A 2 kW heater that is on in ``per_day`` half-hours a day, else off."""
    rng = np.random.default_rng(seed)
    power = np.zeros(len(GRID))
    for day in range(len(GRID) // 48):
        power[day * 48 + rng.choice(48, size=per_day, replace=False)] = 2.0
    return power


def _run(db, monkeypatch, external_values, **spec):
    _Clock(COMPARISON_NOW).install(monkeypatch)
    power = _bursts(6)
    table = _store(db, "sensor.heater_power", GRID, power)
    _log_daily(db, GRID, 0.7 * power)
    _log_external_daily(db, "sensor.heater_forecast", GRID, external_values(power))
    res = _compare(
        db, table, [_external("sensor.heater_forecast", **spec)], "raw", "kW",
    )
    return res, power


def _energy(power):
    return pd.Series(power * INTERVAL / 60.0, index=GRID)


def _running_total(power):
    energy = _energy(power)
    return energy.groupby(energy.index.normalize()).cumsum()


class TestRunningTotalCheck:
    def test_intermittent_forecast_is_not_read_as_a_running_total(self, db, monkeypatch):
        """Seven intervals in eight are zero, so most steps are zero to
        zero. The forecast is exact and is scored as such."""
        res, power = _run(db, monkeypatch, _energy)
        comparison = res["comparisons"][0]
        assert comparison["auto_cumulative"] is False
        h2h = comparison["head_to_head"]
        assert h2h["external"]["mae"] <= 0.02 * float(power.mean())
        assert h2h["winner"] == "external"

    def test_running_total_with_several_rises_a_day_is_recognised(self, db, monkeypatch):
        """Control: six rises and one reset a day."""
        res, power = _run(db, monkeypatch, _running_total)
        comparison = res["comparisons"][0]
        assert comparison["auto_cumulative"] is True
        assert comparison["head_to_head"]["external"]["mae"] <= 0.02 * float(power.mean())

    def test_total_with_two_rises_a_day_needs_the_option(self, db, monkeypatch):
        """The documented price of judging on changes alone: two rises and
        one reset a day is two rises in three changes, under the four in
        five the check asks for."""
        _Clock(COMPARISON_NOW).install(monkeypatch)
        power = _bursts(2, seed=1)
        table = _store(db, "sensor.heater_power", GRID, power)
        _log_daily(db, GRID, 0.7 * power)
        _log_external_daily(db, "sensor.heater_forecast", GRID, _running_total(power))
        automatic = _compare(
            db, table, [_external("sensor.heater_forecast")], "raw", "kW",
        )["comparisons"][0]
        assert automatic["auto_cumulative"] is False
        told = _compare(
            db, table, [_external("sensor.heater_forecast", is_cumulative=True)],
            "raw", "kW",
        )["comparisons"][0]
        assert told["head_to_head"]["external"]["mae"] <= 0.02 * float(power.mean())


class TestIntervalInProgress:
    def test_newest_interval_is_drawn_but_not_scored(self, db, monkeypatch):
        """The interval that holds the latest reading is still being
        filled. The chart shows it; the scores leave it out."""
        res, _ = _run(db, monkeypatch, _energy)
        overlay = res["overlay"]
        drawn = [i for i, v in enumerate(overlay["actual"]) if v is not None]
        scored = [i for i, v in enumerate(overlay["actual_scored"]) if v is not None]
        assert max(drawn) == max(scored) + 1
        assert set(scored) <= set(drawn)
        newest = pd.Timestamp(overlay["ds"][max(drawn)]).tz_localize(None)
        assert newest == GRID[-1]
