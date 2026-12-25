"""Interval labels as the time average of the state a sensor held (v2.64.0).

Home Assistant records a sensor when its value changes, and the value holds
until the next record. Up to v2.63.0 the label of a grid interval was the
plain mean of the rows recorded in it, so

- a load that reports every few seconds while running and once when it
  stops was labelled near its running power;
- an interval with no row in it, during which the sensor held one value,
  had no label, and ``gap_handling: interpolate`` then drew a ramp across
  it (``mask`` dropped it);
- ``interpolate`` filled the first ``gap_max_minutes`` of a gap of any
  length with a ramp towards the reading that ended it;
- the Forecast Accuracy figures were scored against the same plain mean.

Since v2.64.0 a ``mean`` label is the time average of the held state
(``preprocessing.held_state_mean``), which is also how Home Assistant's own
statistics define a mean. A silence that leaves more than
``gap_max_minutes`` of whole intervals empty, or an ``unavailable`` record,
is a stretch where the state is not known, and an interval needs the state
known for half of it to have a label. ``interpolate`` fills only the gaps
that fit wholly within the limit. The accuracy grid is built by the same
rule and interpolates nothing.

A sensor that records once per interval, at its start, keeps exactly the
labels it had.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml_forecast_lab.db import NET_ACTUALS_PREFIX, HistoryDB
from ml_forecast_lab.preprocessing import (
    MIN_KNOWN_FRACTION, _bridge_short_gaps, held_state_mean, resample_to_grid,
)

DAY = "2026-03-02"


def _series(rows) -> pd.Series:
    """``[("HH:MM", value), ...]`` on one day; None is an ``unavailable``."""
    return pd.Series(
        [np.nan if v is None else float(v) for _, v in rows],
        index=pd.to_datetime([f"{DAY} {t}" for t, _ in rows]),
    )


def _at(result: pd.Series, clock: str) -> float:
    return float(result.loc[pd.Timestamp(f"{DAY} {clock}")])


# ---------------------------------------------------------------------
# The time average
# ---------------------------------------------------------------------

class TestHeldStateMean:
    def test_each_record_holds_until_the_next(self):
        """0 W for twenty minutes, then 6 W for ten: 2 W, not the 3 W the
        mean of the two rows gives."""
        out = held_state_mean(_series([("00:00", 0), ("00:20", 6), ("00:30", 6)]), "30min")
        assert _at(out, "00:00") == pytest.approx(2.0)

    def test_load_that_reports_often_while_running(self):
        """Running at 2000 W for five minutes with a row every ten seconds,
        then one row at 0: the interval's mean is a sixth of 2000."""
        on = pd.date_range(f"{DAY} 00:00", f"{DAY} 00:04:50", freq="10s")
        s = pd.concat([
            pd.Series(2000.0, index=on),
            pd.Series([0.0, 0.0], index=pd.to_datetime([f"{DAY} 00:05", f"{DAY} 00:30"])),
        ])
        out = held_state_mean(s, "30min")
        assert _at(out, "00:00") == pytest.approx(2000.0 / 6.0)
        assert s[s.index < f"{DAY} 00:30"].mean() > 1900.0   # the old label

    def test_interval_with_no_record_has_the_held_value(self):
        out = held_state_mean(_series([("00:00", 5), ("02:00", 7)]), "30min")
        assert [_at(out, c) for c in ("00:30", "01:00", "01:30")] == [5.0, 5.0, 5.0]
        assert _at(out, "02:00") == 7.0

    def test_single_held_value_is_exact(self):
        """No rounding from the weighted mean: an interval over which one
        value held is that value, bit for bit."""
        value = 0.1 + 0.2
        idx = pd.date_range(f"{DAY} 00:07:13", periods=40, freq="17min")
        out = held_state_mean(pd.Series(value, index=idx), "30min")
        assert (out.dropna() == value).all()

    def test_one_record_per_interval_keeps_its_labels(self):
        """The regular case every release has to leave alone."""
        idx = pd.date_range(DAY, periods=96, freq="30min")
        values = np.random.default_rng(0).normal(400, 90, len(idx))
        s = pd.Series(values, index=idx)
        out = held_state_mean(s, "30min")
        pd.testing.assert_series_equal(out, s.astype("float64"), check_freq=False)
        for gap_handling in ("interpolate", "mask", "ffill"):
            pd.testing.assert_series_equal(
                resample_to_grid(s, "30min", "mean", gap_handling=gap_handling),
                s.astype("float64"), check_freq=False,
            )

    def test_last_record_holds_to_the_end_of_its_interval(self):
        out = held_state_mean(_series([("00:00", 4), ("00:40", 9)]), "30min")
        assert out.index[-1] == pd.Timestamp(f"{DAY} 00:30")
        # 4 for ten minutes, 9 for twenty.
        assert _at(out, "00:30") == pytest.approx((4 * 10 + 9 * 20) / 30)

    def test_duplicate_timestamps_keep_the_last(self):
        s = _series([("00:00", 1), ("00:00", 3), ("00:30", 3)])
        assert _at(held_state_mean(s, "30min"), "00:00") == 3.0

    @pytest.mark.parametrize("rows", [[], [("00:00", None), ("00:10", None)]])
    def test_nothing_recorded_gives_an_empty_grid(self, rows):
        out = held_state_mean(_series(rows), "30min")
        assert out.empty and isinstance(out.index, pd.DatetimeIndex)

    def test_epoch_origin_matches_the_accuracy_bins(self):
        """A step that does not divide a day: the pipeline's grid starts at
        the first record's midnight, the accuracy queries bin on the epoch."""
        s = _series([("05:00", 1), ("23:00", 2)])
        step_ns = pd.Timedelta("7h").value
        epoch = held_state_mean(s, "7h", origin="epoch")
        assert (epoch.index.asi8 % step_ns == 0).all()
        by_day = held_state_mean(s, "7h")
        assert by_day.index[0] == pd.Timestamp(DAY)


class TestUnknownState:
    def test_unavailable_starts_a_stretch_without_a_value(self):
        s = _series([("00:00", 5), ("00:10", None), ("00:40", 8), ("01:00", 8)])
        out = held_state_mean(s, "30min")
        # Known for ten minutes of thirty: not enough for a label.
        assert np.isnan(_at(out, "00:00"))
        # Unknown until 00:40, then 8 for twenty minutes.
        assert _at(out, "00:30") == 8.0

    def test_known_for_half_the_interval_is_enough(self):
        assert MIN_KNOWN_FRACTION == 0.5
        s = _series([("00:00", 5), ("00:15", None), ("01:00", 8)])
        assert _at(held_state_mean(s, "30min"), "00:00") == 5.0
        s = _series([("00:00", 5), ("00:14", None), ("01:00", 8)])
        assert np.isnan(_at(held_state_mean(s, "30min"), "00:00"))
        assert _at(held_state_mean(s, "30min", min_known_fraction=0.0), "00:00") == 5.0

    def test_hold_through_unknown_carries_the_last_value(self):
        """The ``ffill`` gap handling."""
        s = _series([("00:00", 5), ("00:10", None), ("00:40", 8), ("01:00", 8)])
        out = held_state_mean(s, "30min", hold_through_unknown=True)
        assert _at(out, "00:00") == 5.0
        assert _at(out, "00:30") == pytest.approx((5 * 10 + 8 * 20) / 30)

    def test_silence_within_the_limit_is_the_value_holding(self):
        """Three whole intervals without a record, limit three."""
        s = _series([("00:10", 5), ("02:10", 7)])
        out = held_state_mean(s, "30min", max_empty_bins=3)
        assert [_at(out, c) for c in ("00:30", "01:00", "01:30")] == [5.0, 5.0, 5.0]

    def test_longer_silence_is_unknown_from_record_to_record(self):
        """Four whole intervals without a record, limit three: nothing is
        known from the record before the silence to the one after it, so
        the intervals at its two ends are judged on what is left of them."""
        s = _series([("00:00", 5), ("00:20", 5), ("02:40", 7), ("03:00", 7)])
        out = held_state_mean(s, "30min", max_empty_bins=3)
        # Known 00:00-00:20, which is over half.
        assert _at(out, "00:00") == 5.0
        for clock in ("00:30", "01:00", "01:30", "02:00"):
            assert np.isnan(_at(out, clock))
        # Known 02:40-03:00 only: twenty minutes of thirty.
        assert _at(out, "02:30") == 7.0

    def test_a_later_reading_does_not_reach_back_across_a_long_silence(self):
        base = [("00:00", 5), ("00:20", 5)]
        a = held_state_mean(_series(base + [("06:00", 50)]), "30min", max_empty_bins=3)
        b = held_state_mean(_series(base + [("06:00", 900)]), "30min", max_empty_bins=3)
        before = a.index < pd.Timestamp(f"{DAY} 06:00")
        pd.testing.assert_series_equal(a[before], b[before])


# ---------------------------------------------------------------------
# gap_handling
# ---------------------------------------------------------------------

def _gappy(n_missing: int, n: int = 12) -> pd.Series:
    idx = pd.date_range(DAY, periods=n, freq="30min")
    values = np.arange(n, dtype=float) * 10.0
    values[3:3 + n_missing] = np.nan
    return pd.Series(values, index=idx)


class TestBridgeShortGaps:
    def test_gap_within_the_limit_is_a_straight_line(self):
        out = _bridge_short_gaps(_gappy(3), 3)
        np.testing.assert_allclose(out.to_numpy(), np.arange(12) * 10.0)

    def test_longer_gap_is_left_whole(self):
        """Up to v2.63.0 its first three intervals were filled with a ramp."""
        out = _bridge_short_gaps(_gappy(4), 3)
        assert out.iloc[3:7].isna().all()
        assert out.drop(out.index[3:7]).notna().all()

    def test_open_gap_at_the_end_is_held_within_the_limit(self):
        s = _gappy(0)
        s.iloc[-2:] = np.nan
        assert (_bridge_short_gaps(s, 3).iloc[-2:] == s.iloc[-3]).all()
        s.iloc[-5:] = np.nan
        assert _bridge_short_gaps(s, 3).iloc[-5:].isna().all()

    def test_gap_at_the_head_takes_the_first_value_within_the_limit(self):
        s = _gappy(0)
        s.iloc[:2] = np.nan
        assert (_bridge_short_gaps(s, 3).iloc[:2] == s.iloc[2]).all()
        s.iloc[:6] = np.nan
        assert _bridge_short_gaps(s, 3).iloc[:6].isna().all()

    def test_nothing_missing_changes_nothing(self):
        s = _gappy(0)
        pd.testing.assert_series_equal(_bridge_short_gaps(s, 3), s)


class TestGapHandling:
    # A sensor that logs on change: a value at 00:00, quiet for two hours
    # (within a 150-minute limit), unavailable from 03:00, back at 05:00.
    ROWS = [("00:00", 5), ("02:00", 7), ("03:00", None), ("05:00", 9), ("05:30", 9)]

    def _labels(self, gap_handling):
        return resample_to_grid(
            _series(self.ROWS), "30min", "mean",
            gap_handling=gap_handling, gap_max_minutes=150,
        )

    def test_mask_keeps_the_intervals_the_value_held_through(self):
        """Up to v2.63.0 ``mask`` dropped every interval with no row."""
        out = self._labels("mask")
        assert [_at(out, c) for c in ("00:30", "01:00", "01:30")] == [5.0, 5.0, 5.0]
        assert out.loc[f"{DAY} 03:00":f"{DAY} 04:30"].isna().all()

    def test_interpolate_fills_only_the_outage_and_only_if_short(self):
        out = self._labels("interpolate")
        assert _at(out, "01:00") == 5.0                # held, not a ramp to 7
        # Four intervals unavailable, limit five: a line from 7 to 9.
        np.testing.assert_allclose(
            out.loc[f"{DAY} 02:30":f"{DAY} 05:00"].to_numpy(),
            np.linspace(7.0, 9.0, 6),
        )
        short_limit = resample_to_grid(
            _series(self.ROWS), "30min", "mean",
            gap_handling="interpolate", gap_max_minutes=90,
        )
        assert short_limit.loc[f"{DAY} 03:00":f"{DAY} 04:30"].isna().all()

    def test_ffill_holds_through_everything(self):
        out = self._labels("ffill")
        assert out.notna().all()
        assert _at(out, "04:00") == 7.0

    def test_other_aggregations_still_read_the_rows(self):
        """A counter's per-interval use is a sum of rows; nothing holds."""
        s = _series([("00:05", 1), ("00:20", 2), ("01:10", 4)])
        out = resample_to_grid(s, "30min", "sum", gap_handling="mask")
        assert _at(out, "00:00") == 3.0 and _at(out, "01:00") == 4.0
        # A sum over an interval with no row is 0 in pandas, as before.
        assert _at(out, "00:30") == 0.0


# ---------------------------------------------------------------------
# The grid forecasts are scored against
# ---------------------------------------------------------------------

def _stored(tmp_path, rows, table="sensor.heater_power"):
    db = HistoryDB(tmp_path / "history.db")
    name = db.safe_table_name(table)
    s = _series(rows)
    db.store_history(name, pd.DataFrame({"ds": s.index, "value": s.to_numpy()}))
    return db, name


def _grid(db, table, since=None, interval=30) -> pd.Series:
    cur = db.conn.cursor()
    assert db._materialise_actuals_grid(cur, table, interval * 60, since)
    rows = cur.execute(
        "SELECT grid_dt, value FROM _mlfl_actuals_grid_tmp ORDER BY grid_dt"
    ).fetchall()
    return pd.Series(
        [v for _, v in rows], index=pd.to_datetime([g for g, _ in rows]),
        dtype="float64",
    )


class TestAccuracyGrid:
    ROWS = [("00:00", 0), ("00:20", 6), ("00:30", 6), ("02:10", 8),
            ("02:40", 8), ("06:00", 3), ("06:30", 3)]

    def test_bins_are_the_time_average_and_held_bins_are_scored(self, tmp_path):
        db, table = _stored(tmp_path, self.ROWS)
        grid = _grid(db, table)
        assert _at(grid, "00:00") == pytest.approx(2.0)
        # No row at 01:00 or 01:30; the sensor held 6.
        assert _at(grid, "01:00") == 6.0 and _at(grid, "01:30") == 6.0

    def test_long_silence_is_not_scored_and_nothing_is_interpolated(self, tmp_path):
        db, table = _stored(tmp_path, self.ROWS)
        grid = _grid(db, table)
        # 02:40 to 06:00 leaves six whole bins empty; the default limit is
        # 90 minutes, three bins.
        for clock in ("03:00", "04:00", "05:30"):
            assert pd.Timestamp(f"{DAY} {clock}") not in grid.index
        assert _at(grid, "06:00") == 3.0

    def test_limit_is_the_experiments_gap_max_minutes(self, tmp_path):
        db, table = _stored(tmp_path, self.ROWS)
        db.set_actuals_gap_limit(table, 240)
        grid = _grid(db, table)
        assert _at(grid, "04:00") == 8.0
        # Not a limit: ignored, the last one set stands.
        db.set_actuals_gap_limit(table, None)
        db.set_actuals_gap_limit(table, 0)
        assert _at(_grid(db, table), "04:00") == 8.0

    def test_unavailable_rows_are_not_scored(self, tmp_path):
        db, table = _stored(
            tmp_path, [("00:00", 5), ("00:30", None), ("01:30", 7), ("02:00", 7)],
        )
        grid = _grid(db, table)
        assert list(grid.index.strftime("%H:%M")) == ["00:00", "01:30", "02:00"]

    def test_window_opens_with_the_state_before_it(self, tmp_path):
        """The scan starts at the last record before ``since``; without it
        the first bins of the window would have no state to hold."""
        db, table = _stored(tmp_path, self.ROWS)
        grid = _grid(db, table, since=f"{DAY} 01:10:00")
        assert grid.index[0] == pd.Timestamp(f"{DAY} 01:00")
        assert _at(grid, "01:00") == 6.0 and _at(grid, "01:30") == 6.0

    def test_net_actuals_keep_one_row_per_interval(self, tmp_path):
        """A load_subtract experiment's table already holds labels, one per
        interval; an interval missing from it stays missing."""
        db, table = _stored(
            tmp_path, [("00:00", 5), ("00:30", 6), ("02:00", 7)],
            table=NET_ACTUALS_PREFIX + "house",
        )
        grid = _grid(db, table)
        assert list(grid.index.strftime("%H:%M")) == ["00:00", "00:30", "02:00"]


def test_models_cached_on_the_earlier_labels_are_retrained():
    """Labels, tree targets and neural input scales all changed in v2.64.0,
    so a model cached under schema 4 is not restored."""
    from ml_forecast_lab import main as M

    assert M.CACHE_SCHEMA_VERSION >= 5
