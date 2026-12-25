"""A counter's interval in progress reaches the model as a whole interval
(v2.65.0).

Defect up to v2.64.0, pinned end to end in ``test_audit_labels.py``
(``test_counter_forecast_does_not_drop_early_in_an_interval``): a counter's
interval holds the use recorded in it, and the forecast read the interval
still in progress as a finished one. Issued two minutes into a half-hour,
the model saw the newest interval's use as a fifteenth of what it would be,
and the next intervals were forecast low.

Pinned here:

- which interval counts as in progress, and for which targets;
- the completed value: the use so far plus the use of the interval before
  it for the share still to come, never below the use recorded, on the
  model's scale with and without ``log_transform``;
- that the forecast feeds the completed value to tree and sequence models
  alike, records what it did, and leaves a power target and an interval
  whose predecessor is unmeasured as they were recorded.
"""
from __future__ import annotations

import inspect
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from ml_forecast_lab import main as main_mod
from ml_forecast_lab.config import ExperimentCfg
from ml_forecast_lab.main import _complete_interval, _interval_in_progress
from tests.unit.test_audit_labels import (  # noqa: F401  (``trained`` is a fixture)
    AFTER, BEFORE, BOUNDARIES, INTERVAL, _run, trained,
)

GRID = pd.date_range("2026-03-20 10:00", periods=5, freq="30min")
LAST = GRID[-1]                                  # 12:00


def _exp(**kw):
    params = dict(
        name="e", target_entity="sensor.energy_today", interval_minutes=30,
        source_is_cumulative=True, reset_daily=True,
    )
    params.update(kw)
    return ExperimentCfg(**params)


def _grid(last=0.2):
    return pd.Series([1.0, 1.1, 0.9, 1.0, last], index=GRID)


def _at(hour, minute, second=0):
    return datetime(2026, 3, 20, hour, minute, second, tzinfo=timezone.utc)


class TestWhichInterval:
    def test_share_of_the_interval_that_has_elapsed(self):
        assert _interval_in_progress(_exp(), _grid(), LAST, _at(12, 6)) == pytest.approx(0.2)
        assert _interval_in_progress(_exp(), _grid(), LAST, _at(12, 0)) == 0.0
        assert _interval_in_progress(
            _exp(), _grid(), LAST, _at(12, 29, 59),
        ) == pytest.approx(1799 / 1800)

    def test_naive_issue_time_is_utc(self):
        assert _interval_in_progress(
            _exp(), _grid(), LAST, datetime(2026, 3, 20, 12, 15),
        ) == pytest.approx(0.5)

    def test_an_interval_that_has_ended_is_whole(self):
        assert _interval_in_progress(_exp(), _grid(), LAST, _at(12, 30)) is None
        assert _interval_in_progress(_exp(), _grid(), LAST, _at(14, 0)) is None

    def test_issue_time_before_the_interval(self):
        assert _interval_in_progress(_exp(), _grid(), LAST, _at(11, 59)) is None

    def test_a_mean_needs_no_completing(self):
        """A power target's interval is the mean so far, which already
        estimates the whole interval."""
        power = _exp(source_is_cumulative=False, reset_daily=False)
        assert _interval_in_progress(power, _grid(), LAST, _at(12, 6)) is None

    def test_anchor_that_is_not_the_grids_last_interval(self):
        assert _interval_in_progress(_exp(), _grid(), GRID[-2], _at(12, 6)) is None

    def test_interval_without_measured_use(self):
        assert _interval_in_progress(_exp(), _grid(np.nan), LAST, _at(12, 6)) is None

    def test_no_fresh_grid(self):
        assert _interval_in_progress(_exp(), None, LAST, _at(12, 6)) is None
        assert _interval_in_progress(_exp(), _grid().iloc[:0], LAST, _at(12, 6)) is None


class TestCompletedValue:
    def test_use_so_far_plus_the_share_to_come(self):
        assert _complete_interval(0.2, 1.0, 0.2, False) == pytest.approx(1.0)
        assert _complete_interval(0.0, 1.0, 0.0, False) == pytest.approx(1.0)
        assert _complete_interval(0.95, 1.0, 0.95, False) == pytest.approx(1.0)

    def test_steady_use_is_recovered_at_any_point(self):
        for elapsed in np.linspace(0.0, 0.99, 12):
            whole = _complete_interval(0.8 * elapsed, 0.8, elapsed, False)
            assert whole == pytest.approx(0.8)

    def test_never_below_the_use_recorded(self):
        assert _complete_interval(1.5, 0.4, 0.5, False) == pytest.approx(1.7)
        assert _complete_interval(1.5, -3.0, 0.5, False) == pytest.approx(1.5)

    def test_log_scale(self):
        whole = _complete_interval(np.log1p(0.2), np.log1p(1.0), 0.2, True)
        assert np.expm1(whole) == pytest.approx(1.0)
        assert _complete_interval(np.log1p(1.5), np.log1p(-0.5), 0.5, True) == pytest.approx(
            np.log1p(1.5)
        )

    @pytest.mark.parametrize("before", [np.nan, np.inf, -np.inf, None])
    def test_interval_before_that_is_not_a_number_changes_nothing(self, before):
        assert _complete_interval(0.3, before, 0.1, False) == pytest.approx(0.3)
        assert _complete_interval(0.3, before, 0.1, True) == pytest.approx(0.3)

    def test_tends_to_the_use_recorded_as_the_interval_ends(self):
        assert _complete_interval(0.7, 5.0, 0.999, False) == pytest.approx(0.705)


def _issue(app, cache, boundary, offset):
    issued = boundary + offset
    app.ha_interface.now = issued
    fc = _run(app._compute_cached_forecast(cache, now=issued.to_pydatetime()))
    assert fc.status == "ok" and fc.used_fresh_frame
    return fc


class TestForecastUsesTheWholeInterval:
    """Through ``_compute_cached_forecast``, on a counter whose use is
    steady around each issue point (the scenario of the pinning test)."""

    @pytest.mark.parametrize("backend", ["lightgbm", "nlinear"])
    def test_two_minutes_in(self, trained, backend):
        app, cache, truth = trained(backend, True)
        boundary = BOUNDARIES[0]
        whole = float(truth.loc[boundary.tz_localize(None)])
        done = _issue(app, cache, boundary, AFTER).diag["interval_in_progress"]
        assert done["elapsed"] == pytest.approx(2 / INTERVAL)
        assert done["so_far"] == pytest.approx(whole * 2 / INTERVAL, rel=0.02)
        assert done["before"] == pytest.approx(whole, rel=0.02)
        assert done["completed"] == pytest.approx(whole, rel=0.02)

    def test_forecast_still_starts_at_the_interval_after(self, trained):
        app, cache, _ = trained("lightgbm", True)
        boundary = BOUNDARIES[1]
        fc = _issue(app, cache, boundary, AFTER)
        first = (boundary + pd.Timedelta(minutes=INTERVAL)).tz_localize(None)
        assert pd.Timestamp(fc.ds_future[0]) == first

    def test_ten_seconds_before_the_end_changes_next_to_nothing(self, trained):
        app, cache, _ = trained("lightgbm", True)
        done = _issue(app, cache, BOUNDARIES[0], BEFORE).diag["interval_in_progress"]
        assert done["elapsed"] == pytest.approx(1 - 10 / (60 * INTERVAL))
        assert done["completed"] == pytest.approx(done["so_far"], rel=0.01)

    def test_power_target_is_left_as_recorded(self, trained):
        app, cache, _ = trained("lightgbm", False)
        fc = _issue(app, cache, BOUNDARIES[0], AFTER)
        assert "interval_in_progress" not in fc.diag


class TestWiring:
    """Source contract: the two places the completed value is fed in."""

    SRC = inspect.getsource(main_mod.MLForecastLabApp._compute_cached_forecast)

    def test_needs_a_measured_interval_before(self):
        assert "_before = float(_grid_y.iloc[-2])" in self.SRC
        assert "if np.isfinite(_before):" in self.SRC

    def test_newest_lag_of_the_tree_path(self):
        assert (
            "if _whole_interval is not None and lag_buffer and not lag_imputed[-1]:"
            in self.SRC
        )
        assert "lag_buffer[-1] = _whole_interval" in self.SRC

    def test_newest_window_value_of_the_sequence_path(self):
        assert "_win_src = _win_src.copy()" in self.SRC
        assert "_win_src.iloc[-1, _win_src.columns.get_loc('target')] = (" in self.SRC

    def test_issue_time_is_the_replayed_instant(self):
        """A replay bundle passes its capture instant as ``now``; the share
        elapsed must come from it, not from the clock."""
        assert (
            "_issued_now = now if now is not None else datetime.now(timezone.utc)"
            in self.SRC
        )
