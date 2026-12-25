"""An energy counter subtracted from a power target (v2.64.0).

``load_subtract`` with ``source: cumulative_daily`` or
``cumulative_monotonic`` turns the counter into use per grid interval, an
amount (kWh). When the target is not a counter itself it is a rate (kW),
and up to v2.63.0 the amount was subtracted from the rate as it was: only
``interval_minutes / 60`` of the load came off, so at 30 minutes half of a
car charger stayed in the "house without the charger", and at 5 minutes
eleven twelfths of it.

Since v2.64.0 the use per interval is divided by the interval's length in
hours before it is subtracted. A ``scale`` the user set is applied alone:
it may already hold that factor, and the log says the conversion was left
to it. A counter under a counter, and a power sensor under a power target,
are untouched.
"""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from ml_forecast_lab.config import SubtractCfg
from tests.unit.test_audit_labels import NOW, TARGET, _exp, _make_app, _rows, _run

CHARGER = "sensor.charger_energy"
HOUSE_KW, CHARGER_KW = 0.5, 3.0


def _readings(days=4):
    """A house at 0.5 kW with a 3 kW charger on from 01:00 to 05:00, the
    charger also as a counter of kWh that resets at midnight."""
    stamps = pd.date_range(NOW - timedelta(days=days), NOW, freq="1min")
    n = len(stamps)
    charger = np.where((stamps.hour >= 1) & (stamps.hour < 5), CHARGER_KW, 0.0)
    used = np.concatenate([[0.0], np.cumsum(charger)[:-1]]) / 60.0
    minutes = np.asarray((stamps - stamps.floor("D")).total_seconds() // 60, dtype=int)
    counter = used - used[np.maximum(np.arange(n) - minutes, 0)]
    house = HOUSE_KW + charger + 0.002 * (np.arange(n) % 2)
    return stamps, house, counter, used


def _net(tmp_db, interval, caplog=None, target_cumulative=False, **sub):
    stamps, house, counter, used = _readings()
    if target_cumulative:
        # The house as a counter too: kWh since the start of the window.
        house = np.cumsum(house) / 60.0
    exp = _exp(
        days_history=4, interval_minutes=interval,
        source_is_cumulative=target_cumulative,
        load_subtract=[SubtractCfg(
            entity_id=CHARGER, source="cumulative_daily", **sub,
        )],
    )
    app = _make_app(
        tmp_db, exp,
        {TARGET: _rows(stamps, house), CHARGER: _rows(stamps, counter, on_change=False)},
        units={TARGET: "kWh" if target_cumulative else "kW", CHARGER: "kWh"},
    )
    y = _run(app._fetch_and_preprocess(exp, now=NOW))["y"]
    # The middle of the session, clear of the intervals at either end.
    return float(y[(y.index.hour >= 2) & (y.index.hour < 4)].mean())


@pytest.mark.parametrize("interval", [5, 15, 30, 60])
def test_counter_is_removed_in_full_at_every_interval(tmp_db, interval):
    assert _net(tmp_db, interval) == pytest.approx(HOUSE_KW, abs=0.05)


def test_log_names_the_conversion(tmp_db, caplog):
    with caplog.at_level("INFO", logger="ml_forecast_lab.main"):
        _net(tmp_db, 30)
    line = next(r.message for r in caplog.records if "load_subtract[" in r.message and "aligned" in r.message)
    assert "use per interval → hourly rate" in line


def test_a_scale_set_by_the_user_stands_in_for_the_conversion(tmp_db, caplog):
    """``scale: 2.0`` at 30 minutes is the conversion written by hand; it
    is not applied twice."""
    with caplog.at_level("INFO", logger="ml_forecast_lab.main"):
        net = _net(tmp_db, 30, scale=2.0)
    assert net == pytest.approx(HOUSE_KW, abs=0.05)
    assert "scale is set so use per interval is not converted" in caplog.text


def test_a_scale_of_one_keeps_the_amounts_as_they_are(tmp_db):
    """What every release up to v2.63.0 did, still available by asking."""
    net = _net(tmp_db, 30, scale=1.0)
    assert net == pytest.approx(HOUSE_KW + CHARGER_KW / 2, abs=0.05)


def test_counter_under_a_counter_is_not_converted(tmp_db, caplog):
    """Both are amounts per interval: 0.25 kWh of house use per half hour
    is left once the charger's 1.5 kWh is taken off."""
    with caplog.at_level("INFO", logger="ml_forecast_lab.main"):
        net = _net(tmp_db, 30, target_cumulative=True)
    assert net == pytest.approx(HOUSE_KW / 2, abs=0.03)
    assert "hourly rate" not in caplog.text
