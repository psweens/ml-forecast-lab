"""Daily cumulative accuracy built from the use per interval (v2.65.0).

The Daily cumulative view of the Forecast Accuracy tab compares a forecast's
running total of the day with the sensor's. Defects it had up to v2.64.0,
each pinned end to end in ``test_audit_totals_and_accuracy.py``:

- a counter's running total was its raw reading in each interval, so an
  interval without a reading had none: a forecast issued in one was scored
  as if nothing had been used that day, and a quiet last interval left the
  day without an end-of-day figure;
- every day of the window was cut with the UTC offset of the moment the tab
  was opened, so the days before a clock change ended an hour out.

This file pins the rules the rebuilt view follows:

- the day's total is the sum of the use per interval since local midnight,
  whatever the counter itself reads (a lifetime counter has one too), and is
  known only for a day recorded from its first interval;
- a forecast's running total starts from the day's total at the interval
  before its first target, so a first target that is the interval the
  forecast was issued in is not counted twice;
- the interval still being filled is not scored;
- with Home Assistant's zone, the UTC offset is the zone's at each instant,
  and a zone that cannot be read falls back to the single offset.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from ml_forecast_lab.db import HistoryDB

EXP = "demand"
STEP = timedelta(minutes=30)


@pytest.fixture
def db(tmp_path):
    database = HistoryDB(str(tmp_path / "history.db"))
    database.ensure_forecast_log_table()
    return database


def _midnight():
    """UTC midnight two days ago: recent enough for any window, and over."""
    return (datetime.utcnow() - timedelta(days=2)).replace(
        hour=0, minute=0, second=0, microsecond=0,
    )


def _store(db, readings, entity="sensor.demand_today"):
    table = db.safe_table_name(entity)
    db.store_history(table, pd.DataFrame({
        "ds": [t.strftime("%Y-%m-%dT%H:%M:%S") for t, _ in readings],
        "value": [float(v) for _, v in readings],
    }))
    return table


def _log(db, issued, targets, predictions):
    db.log_forecast(
        experiment=EXP, issued_at=issued, targets=targets,
        predictions=predictions, model_name="m1", model_version="v1",
    )


def _accuracy(db, table, **kw):
    return db.get_forecast_accuracy(
        experiment=EXP, actuals_table=table, max_age_days=30,
        interval_minutes=30, evaluation_mode="daily_cumulative", **kw,
    )


def _morning(day, opening=(40.0, 0.0)):
    """A counter that counts 5, 3, 4, 2, 4 in the half-hours from 08:30,
    read part-way through each, after an evening reading and the midnight
    reading in ``opening``. The reading at 11:10 completes the 10:30
    interval."""
    at = lambda h, m: day + timedelta(hours=h, minutes=m)
    start = opening[1]
    return [
        (day - timedelta(minutes=30), opening[0]), (day, opening[1]),
        (at(8, 40), start + 5.0), (at(9, 20), start + 8.0),
        (at(9, 40), start + 12.0), (at(10, 10), start + 14.0),
        (at(10, 40), start + 18.0), (at(11, 10), start + 18.5),
    ]


def _targets(day):
    return [day + timedelta(hours=9) + i * STEP for i in range(4)]


EXACT = [3.0, 4.0, 2.0, 4.0]


class TestRunningTotalOfTheDay:
    def test_first_target_in_the_issue_interval_is_not_counted_twice(self, db):
        """Issued at 09:10 with the 09:00 interval as its first target: the
        forecast starts from the 5 used by 09:00, not from the total at the
        end of the interval it was issued in."""
        day = _midnight()
        table = _store(db, _morning(day))
        _log(db, day + timedelta(hours=9, minutes=10), _targets(day), EXACT)
        result = _accuracy(db, table)
        curve = result["lead_time_curve"]
        assert sum(curve["sample_count"]) == 4
        assert max(curve["mae"]) == pytest.approx(0.0, abs=1e-9)
        assert result["end_of_day"]["mean_actual"] == pytest.approx(18.0)

    def test_lifetime_counter_scores_the_days_use(self, db):
        """A counter that never resets: the day's total is the use since
        midnight, not the meter reading."""
        day = _midnight()
        table = _store(db, _morning(day, opening=(1000.0, 1000.0)))
        _log(db, day + timedelta(hours=8, minutes=50), _targets(day), EXACT)
        result = _accuracy(db, table)
        assert sum(result["lead_time_curve"]["sample_count"]) == 4
        assert max(result["lead_time_curve"]["mae"]) == pytest.approx(0.0, abs=1e-9)
        # 5 before 09:00, then 3 + 4 + 2 + 4.
        assert result["end_of_day"]["mean_actual"] == pytest.approx(18.0)

    def test_a_day_recorded_from_part_way_through_is_not_scored(self, db):
        """Without the evening before, the use before the first reading is
        unknown and so is every total of that day."""
        day = _midnight()
        table = _store(db, _morning(day)[2:])
        _log(db, day + timedelta(hours=8, minutes=50), _targets(day), EXACT)
        result = _accuracy(db, table)
        assert sum(result["lead_time_curve"]["sample_count"]) == 0
        assert result["end_of_day"]["sample_count"] == 0

    def test_interval_in_progress_is_not_scored(self, db):
        """The 10:30 interval holds the newest reading, so its use is not
        final: three targets are scored, not four."""
        day = _midnight()
        table = _store(db, _morning(day)[:-1])
        _log(db, day + timedelta(hours=8, minutes=50), _targets(day), EXACT)
        curve = _accuracy(db, table)["lead_time_curve"]
        assert sum(curve["sample_count"]) == 3
        assert max(curve["mae"]) == pytest.approx(0.0, abs=1e-9)

    def test_forecast_error_accumulates_from_the_seed(self, db):
        """Control: one unit over in every interval reads 1, 2, 3, 4 over."""
        day = _midnight()
        table = _store(db, _morning(day))
        _log(db, day + timedelta(hours=8, minutes=50), _targets(day),
             [v + 1.0 for v in EXACT])
        curve = _accuracy(db, table)["lead_time_curve"]
        assert sorted(curve["me"]) == pytest.approx([1.0, 2.0, 3.0, 4.0])


class TestLocalDays:
    """A sensor one hour east of UTC: its day begins at 23:00 UTC."""

    def _evening(self, db):
        base = _midnight() + timedelta(hours=21)
        grid = [base + i * STEP for i in range(7)]
        readings = [
            (base - timedelta(hours=22, minutes=30), 25.0),
            (base - timedelta(hours=22), 0.0),          # 23:00 UTC: the reset
        ] + list(zip(grid, [30.0, 30.0, 30.0, 30.0, 0.0, 4.0, 4.0]))
        table = _store(db, readings)
        _log(db, grid[0], grid[1:6], [0.0, 0.0, 0.0, 0.0, 4.0])
        return table

    def test_zone_decides_where_the_day_ends(self, db):
        eod = _accuracy(db, self._evening(db), day_zone="Etc/GMT-1")["end_of_day"]
        assert eod["mean_actual"] == pytest.approx(30.0)
        assert eod["mae"] == pytest.approx(0.0, abs=1e-9)

    def test_zone_wins_over_the_single_offset(self, db):
        eod = _accuracy(
            db, self._evening(db), day_zone="Etc/GMT-1", day_offset_hours=0.0,
        )["end_of_day"]
        assert eod["mean_actual"] == pytest.approx(30.0)

    def test_unreadable_zone_falls_back_to_the_single_offset(self, db):
        eod = _accuracy(
            db, self._evening(db), day_zone="Mars/Olympus_Mons",
            day_offset_hours=1.0,
        )["end_of_day"]
        assert eod["mean_actual"] == pytest.approx(30.0)

    def test_without_either_the_day_is_the_utc_day(self, db):
        """Control: the UTC day runs on past the reset and takes in the
        first use after it."""
        eod = _accuracy(db, self._evening(db))["end_of_day"]
        assert eod["mean_actual"] == pytest.approx(34.0)


class TestOffsetAtEachInstant:
    @staticmethod
    def _evaluate(sql, epoch):
        return sqlite3.connect(":memory:").execute(
            f"SELECT {sql.replace('{e}', str(int(epoch)))}"
        ).fetchone()[0]

    def test_clock_change_inside_the_window(self):
        """Europe/London left summer time on 2026-10-25 at 01:00 UTC."""
        sql = HistoryDB._utc_offset_sql(
            "{e}", "Europe/London", datetime(2026, 10, 1), datetime(2026, 11, 5),
        )
        change = pd.Timestamp("2026-10-25 01:00", tz="UTC").timestamp()
        assert self._evaluate(sql, change - 1) == 3600
        assert self._evaluate(sql, change) == 0
        assert self._evaluate(sql, change - 20 * 86400) == 3600
        assert self._evaluate(sql, change + 10 * 86400) == 0

    def test_zone_without_a_change_is_one_number(self):
        sql = HistoryDB._utc_offset_sql(
            "{e}", "Asia/Kolkata", datetime(2026, 10, 1), datetime(2026, 11, 5),
        )
        assert sql == "(19800)"

    def test_unknown_zone(self):
        assert HistoryDB._utc_offset_sql(
            "{e}", "Mars/Olympus_Mons", datetime(2026, 10, 1), datetime(2026, 11, 5),
        ) is None


def test_the_accuracy_tab_passes_home_assistants_zone():
    """Source contract: the endpoint hands the zone to the query, not only
    the offset of the moment the tab was opened."""
    source = (
        Path(__file__).resolve().parents[2] / "ml_forecast_lab" / "web" / "app.py"
    ).read_text()
    call = source[source.index("db.get_forecast_accuracy,"):][:400]
    assert "day_zone," in call
