"""Prediction bands and forecast scores that miss their stated meaning
(v2.59.0).

DOCS.md defines the published band as the range that holds the outcome
``conformal_coverage`` of the time (80% by default), and the Forecast
Accuracy figures as the difference between each forecast and what was
measured in that interval. Each defect below breaks one of the two without
raising an error:

- after a retrain the band is sized only from the errors logged since it,
  which exist only at the short leads that have already elapsed, and applied
  to the whole horizon;
- the asymmetric band (the default for a non-negative target) takes no
  account of lead time, so where the error grows with lead it is too wide at
  the start of the horizon and too narrow at the end;
- the symmetric band takes each step's width from the errors logged for the
  step after it, and the last step's from all leads together;
- the interval still in progress is compared with its forecast as though it
  had finished, which reads as a shortfall on a cumulative target.

The tests publish through ``_publish_forecast_sensors`` with a stubbed Home
Assistant, a real ``HistoryDB`` and a frozen clock, and read the band from
the posted sensors. The logged forecasts come from a generator whose error
spread at each lead is known, so the share of outcomes a published band holds
is calculated, not sampled. Tests marked ``xfail`` state the correct
behaviour; each has a control showing that the same check passes when its
trigger is absent.
"""
from __future__ import annotations

import asyncio
import math
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

import ml_forecast_lab.db as db_module
import ml_forecast_lab.main as main_module
from ml_forecast_lab.config import ExperimentCfg
from ml_forecast_lab.db import HistoryDB
from ml_forecast_lab.main import MLForecastLabApp

EXP = "e"
ENTITY = "sensor.x"
MODEL = "lightgbm"
INTERVAL = 30
STEP = timedelta(minutes=INTERVAL)
PER_DAY = 48
HORIZON = 48
NOMINAL = 0.8
# The bin that holds "now" in every test (UTC); the clock is frozen inside it.
CURRENT_BIN = datetime(2026, 3, 11, 9, 0)

LEVEL = 20.0
STEPS = np.arange(1, HORIZON + 1)
# Error spread at each step ahead, for a target whose own spread is 1.
MEAN_REVERTING = np.sqrt(1.0 - 0.98 ** (2.0 * STEPS))   # levels off within a day
RANDOM_WALK = 0.9 * np.sqrt(STEPS / HORIZON)            # grows with sqrt(lead)
PROPORTIONAL = 0.9 * STEPS / HORIZON                    # grows with lead
SAME_AT_EVERY_LEAD = np.full(HORIZON, 0.5)


class _StubHA:
    def __init__(self):
        self.captured: dict[str, tuple] = {}

    async def set_state(self, entity_id, state, attributes=None):
        self.captured[entity_id] = (state, attributes or {})
        return True

    async def get_state(self, entity_id, default=None, attribute=None):
        return default


def _freeze(monkeypatch, now: datetime) -> None:
    class _Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(*now.timetuple()[:6], tzinfo=tz)

        @classmethod
        def utcnow(cls):
            return cls(*now.timetuple()[:6])

    monkeypatch.setattr(db_module, "datetime", _Clock)
    monkeypatch.setattr(main_module, "datetime", _Clock)


def _exp(**kw) -> ExperimentCfg:
    params = dict(
        name=EXP, target_entity=ENTITY, interval_minutes=INTERVAL,
        future_periods=HORIZON, publish_prefix="mlfl_", publish_name=EXP,
        mode="production", units="kWh",
    )
    params.update(kw)
    return ExperimentCfg(**params)


def _version(retrained_at: datetime) -> str:
    return retrained_at.strftime("%Y-%m-%dT%H:%M:%SZ")


def _future(issued: datetime) -> pd.DatetimeIndex:
    """The timestamps of a forecast issued then: the intervals after the one
    in progress, as the forecast tick builds them."""
    return pd.date_range(
        pd.Timestamp(issued).floor(STEP) + STEP, periods=HORIZON, freq=STEP,
    )


def _publish(db, exp, version: str, y_pred, monkeypatch, now: datetime):
    """One publish cycle at ``now``; the sensors it posted."""
    _freeze(monkeypatch, now)
    app = MLForecastLabApp()
    app.ha_interface = _StubHA()
    app.history_db = db
    app._cached_models = {exp.name: {"model_version": version}}
    asyncio.run(app._publish_forecast_sensors(
        exp_cfg=exp, y_pred=np.asarray(y_pred, dtype=np.float32),
        ds_future=_future(now), model_name=MODEL,
        last_trained_iso=version,
    ))
    return app.ha_interface.captured


def _band(captured) -> tuple[np.ndarray, np.ndarray]:
    _, attrs = captured[f"sensor.mlfl_{EXP}_forecast"]
    if "forecast_upper" not in attrs:
        pytest.fail("no band was published")
    return tuple(
        np.array([p["value"] for p in attrs[key]])
        for key in ("forecast_lower", "forecast_upper")
    )


def _normal_cdf(x: np.ndarray) -> np.ndarray:
    return np.array([0.5 * (1.0 + math.erf(v / math.sqrt(2.0))) for v in x])


def _share_held(band, y_pred, spread) -> np.ndarray:
    """Probability that the outcome falls inside the band at each step, when
    the forecast's error is normal with the given spread."""
    lower, upper = band
    return _normal_cdf((upper - y_pred) / spread) - _normal_cdf((lower - y_pred) / spread)


@pytest.fixture(scope="module")
def logged(tmp_path_factory):
    """``logged(spread, ...)`` → a database holding six days of half-hourly
    forecasts and their outcomes, up to the current interval.

    At step k the forecast's error is normal with spread ``spread[k-1]`` and
    independent of the forecast itself, as it is for a well-specified model.
    ``retrain_age`` is how long ago the current weights were trained, with a
    retrain every 24 h before that (the default); None keeps one set of
    weights throughout. The weights differ in their version tag only: the
    logged numbers are identical whatever ``retrain_age`` is.
    """
    cache: dict = {}

    def build(spread, *, retrain_age: timedelta | None = None, phase: int = 3):
        key = (tuple(spread), retrain_age, phase)
        if key in cache:
            return cache[key]
        now = CURRENT_BIN + timedelta(minutes=phase)
        current = now - (timedelta(days=60) if retrain_age is None else retrain_age)
        rng = np.random.default_rng(0)
        db = HistoryDB(tmp_path_factory.mktemp("intervals") / "history.db")
        db.ensure_forecast_log_table()
        n = 6 * PER_DAY
        bins = pd.date_range(CURRENT_BIN - n * STEP, periods=n + 1 + HORIZON, freq=STEP)
        actual = LEVEL + rng.normal(size=len(bins))
        measured = bins <= CURRENT_BIN
        db.store_history(db.safe_table_name(ENTITY), pd.DataFrame({
            "ds": bins[measured] + pd.Timedelta(minutes=1),
            "value": actual[measured],
        }))
        skill = 1.0 - np.asarray(spread) ** 2
        for i in range(n):
            issued = bins[i].to_pydatetime() + timedelta(minutes=phase)
            trained = current
            while trained > issued:
                trained -= timedelta(days=1)
            outcome = actual[i + 1: i + 1 + HORIZON]
            predicted = (
                LEVEL + skill * (outcome - LEVEL)
                + np.sqrt(skill * (1.0 - skill)) * rng.normal(size=HORIZON)
            )
            db.log_forecast(
                EXP, issued, list(bins[i + 1: i + 1 + HORIZON]),
                predicted.tolist(), MODEL, model_version=_version(trained),
            )
        cache[key] = (db, now, _version(current))
        return cache[key]

    return build


def _published_share(logged_db, spread, exp, monkeypatch) -> np.ndarray:
    db, now, version = logged_db
    y_pred = np.full(HORIZON, LEVEL)
    band = _band(_publish(db, exp, version, y_pred, monkeypatch, now))
    return _share_held(band, y_pred, spread)


BOTH_SHAPES = pytest.mark.parametrize("target", [
    pytest.param({}, id="symmetric"),
    pytest.param({"target_is_nonnegative": True}, id="asymmetric"),
])


class TestBandAfterRetrain:
    """A retrain leaves the errors as they were; only the version tag of the
    logged forecasts moves on. The band should hold the same share of
    outcomes as before it."""

    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "after a retrain the band is sized from the errors at the short leads "
        "elapsed since, and is far too narrow over the rest of the horizon"))
    @pytest.mark.parametrize("hours", [4, 8])
    @BOTH_SHAPES
    def test_the_band_keeps_its_coverage_after_a_retrain(
        self, logged, target, hours, monkeypatch,
    ):
        share = _published_share(
            logged(MEAN_REVERTING, retrain_age=timedelta(hours=hours)),
            MEAN_REVERTING, _exp(**target), monkeypatch,
        )
        assert share.mean() >= NOMINAL - 0.1, (
            f"{hours} h after a retrain the {NOMINAL:.0%} band holds "
            f"{share.mean():.0%} of outcomes over the horizon and "
            f"{share[-1]:.0%} at its end"
        )

    @BOTH_SHAPES
    def test_control_without_a_retrain(self, logged, target, monkeypatch):
        share = _published_share(
            logged(MEAN_REVERTING), MEAN_REVERTING, _exp(**target), monkeypatch,
        )
        assert abs(share.mean() - NOMINAL) <= 0.1


class TestBandAfterRetrainInAQuietPeriod:
    """A daily-reset energy counter with use only in a morning and an evening
    peak. Forecasts are 1 kWh per interval at a peak, with a normal error of
    0.2 kWh, and exactly zero between them."""

    SPREAD = 0.2

    @classmethod
    def _peak(cls, index: pd.DatetimeIndex) -> np.ndarray:
        minute = index.hour * 60 + index.minute
        return ((minute >= 390) & (minute < 510)) | ((minute >= 1020) & (minute < 1260))

    def _night_band(self, tmp_path, monkeypatch, retrained_at: datetime):
        """The band issued at 03:03 on the current day, and the peak mask."""
        rng = np.random.default_rng(1)
        issue_bin = CURRENT_BIN.replace(hour=3)
        now = issue_bin + timedelta(minutes=3)
        db = HistoryDB(tmp_path / "history.db")
        db.ensure_forecast_log_table()
        n = 6 * PER_DAY
        bins = pd.date_range(issue_bin - n * STEP, periods=n + HORIZON + 1, freq=STEP)
        predicted = self._peak(bins).astype(float)
        used = predicted + predicted * rng.normal(0, self.SPREAD, len(bins))
        counter = pd.Series(used, index=bins).groupby(bins.normalize()).cumsum()
        measured = bins <= issue_bin
        db.store_history(db.safe_table_name(ENTITY), pd.DataFrame({
            "ds": bins[measured] + pd.Timedelta(minutes=1),
            "value": counter.to_numpy()[measured],
        }))
        versions = {
            True: _version(retrained_at), False: _version(retrained_at - timedelta(days=30)),
        }
        for i in range(n):
            issued = bins[i].to_pydatetime() + timedelta(minutes=3)
            db.log_forecast(
                EXP, issued, list(bins[i + 1: i + 1 + HORIZON]),
                predicted[i + 1: i + 1 + HORIZON].tolist(), MODEL,
                model_version=versions[issued >= retrained_at],
            )
        y_pred = predicted[n + 1: n + 1 + HORIZON]
        band = _band(_publish(
            db, _exp(source_is_cumulative=True, reset_daily=True),
            versions[True], y_pred, monkeypatch, now,
        ))
        return band, y_pred, self._peak(_future(now))

    def _share_at_peak(self, *args):
        (lower, upper), y_pred, peak = self._night_band(*args)
        return _share_held(
            (lower[peak], upper[peak]), y_pred[peak], np.full(peak.sum(), self.SPREAD),
        ).mean()

    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "a band issued overnight after an evening retrain has no width at the "
        "morning peak, because only quiet intervals have elapsed since"))
    def test_a_quiet_night_does_not_erase_the_band_at_the_peak(
        self, tmp_path, monkeypatch,
    ):
        share = self._share_at_peak(
            tmp_path, monkeypatch, CURRENT_BIN.replace(hour=21) - timedelta(days=1),
        )
        assert share >= NOMINAL - 0.15, (
            f"the {NOMINAL:.0%} band issued at 03:03 after a 21:00 retrain "
            f"holds {share:.0%} of outcomes at the day's peaks"
        )

    def test_control_without_a_retrain(self, tmp_path, monkeypatch):
        share = self._share_at_peak(
            tmp_path, monkeypatch, CURRENT_BIN - timedelta(days=20),
        )
        assert abs(share - NOMINAL) <= 0.15


class TestAsymmetricBandByLead:
    """A non-negative target (interval_method left at ``auto``), one set of
    weights and six days of errors."""

    @staticmethod
    def _by_four_hours(share: np.ndarray) -> np.ndarray:
        return share.reshape(6, -1).mean(axis=1)

    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "the asymmetric band is as wide for the next interval as for the last "
        "one, whatever the errors at each lead were"))
    def test_coverage_holds_from_the_next_step_to_the_last(self, logged, monkeypatch):
        share = self._by_four_hours(_published_share(
            logged(RANDOM_WALK), RANDOM_WALK,
            _exp(target_is_nonnegative=True), monkeypatch,
        ))
        assert np.abs(share - NOMINAL).max() <= 0.1, (
            f"share of outcomes inside the {NOMINAL:.0%} band by four-hour "
            f"block of lead time: {np.round(share, 2)}"
        )

    def test_control_with_the_same_error_at_every_lead(self, logged, monkeypatch):
        share = self._by_four_hours(_published_share(
            logged(SAME_AT_EVERY_LEAD), SAME_AT_EVERY_LEAD,
            _exp(target_is_nonnegative=True), monkeypatch,
        ))
        assert np.abs(share - NOMINAL).max() <= 0.1


class TestSymmetricBandUsesItsOwnStep:
    """A signed target, one set of weights and six days of errors: 240 or
    more at every step. The phase is how far into an interval forecasts are
    issued."""

    PHASES = pytest.mark.parametrize("phase", [3, 27])

    @staticmethod
    def _ends(logged_db, spread, monkeypatch) -> np.ndarray:
        return _published_share(logged_db, spread, _exp(), monkeypatch)[[0, -1]]

    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "each step's width comes from the errors of the step after it, and "
        "the last step's from every lead pooled"))
    @PHASES
    def test_first_and_last_step_keep_the_nominal_coverage(
        self, logged, phase, monkeypatch,
    ):
        first, last = self._ends(
            logged(PROPORTIONAL, phase=phase), PROPORTIONAL, monkeypatch,
        )
        assert max(abs(first - NOMINAL), abs(last - NOMINAL)) <= 0.1, (
            f"the {NOMINAL:.0%} band holds {first:.0%} of outcomes at the next "
            f"step and {last:.0%} at the last"
        )

    @PHASES
    def test_control_with_the_same_error_at_every_lead(self, logged, phase, monkeypatch):
        ends = self._ends(
            logged(SAME_AT_EVERY_LEAD, phase=phase), SAME_AT_EVERY_LEAD, monkeypatch,
        )
        assert np.abs(ends - NOMINAL).max() <= 0.1


class TestIntervalInProgress:
    """A counter that rises by exactly 1 kWh per interval, read every minute,
    and a model that forecasts exactly that. Four hours after the first
    forecast there is nothing to be wrong about."""

    TICKS = 8
    TOLERANCE = 0.05
    # 5 minutes in, a sixth of the current interval's use has been recorded.
    # 29 minutes in, all but one thirtieth has: the control.
    EARLY, LATE = 5, 29

    @pytest.fixture
    def tick(self, tmp_path, monkeypatch):
        def build(phase: int):
            now = CURRENT_BIN + timedelta(minutes=phase)
            db = HistoryDB(tmp_path / "history.db")
            db.ensure_forecast_log_table()
            table = db.safe_table_name(ENTITY)
            start = CURRENT_BIN - (self.TICKS + 4) * STEP
            ds = pd.date_range(start, now, freq="1min")
            db.store_history(table, pd.DataFrame({
                "ds": ds, "value": 100.0 + np.arange(len(ds)) / INTERVAL,
            }))
            perfect = np.ones(HORIZON)
            for k in range(self.TICKS, 0, -1):
                db.log_forecast(
                    EXP, now - k * STEP, list(_future(now - k * STEP)),
                    perfect.tolist(), MODEL, model_version="v1",
                    upper_bounds=(perfect + self.TOLERANCE).tolist(),
                    lower_bounds=(perfect - self.TOLERANCE).tolist(),
                )
            _freeze(monkeypatch, now)
            return db, table, now
        return build

    def _band_error(self, tick, phase, monkeypatch) -> float:
        db, _, now = tick(phase)
        lower, upper = _band(_publish(
            db, _exp(source_is_cumulative=True), "v1", np.ones(HORIZON),
            monkeypatch, now,
        ))
        return max(np.abs(lower - 1.0).max(), np.abs(upper - 1.0).max())

    def _accuracy(self, tick, phase, monkeypatch) -> float:
        db, _, now = tick(phase)
        state, attrs = _publish(
            db, _exp(source_is_cumulative=True), "v1", np.ones(HORIZON),
            monkeypatch, now,
        )[f"sensor.mlfl_{EXP}_forecast_accuracy"]
        if attrs["status"] != "ready":
            pytest.fail(f"accuracy sensor not ready: {attrs['status']}")
        return float(state)

    @staticmethod
    def _coverage(tick, phase) -> float:
        db, table, _ = tick(phase)
        return db.get_forecast_coverage(
            EXP, table, INTERVAL, 30, MODEL, "v1", source_is_cumulative=True,
        )["overall"]["coverage"]

    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "the use still to come in the current interval is counted as forecast "
        "error, which widens the band"))
    def test_a_perfect_forecast_gets_a_band_without_width(self, tick, monkeypatch):
        error = self._band_error(tick, self.EARLY, monkeypatch)
        assert error <= self.TOLERANCE, (
            f"every finished interval matched its forecast, but the band "
            f"reaches {error:.2f} kWh from it"
        )

    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "the use still to come in the current interval is counted as a miss "
        "by the coverage figure"))
    def test_a_perfect_forecast_has_full_coverage(self, tick):
        coverage = self._coverage(tick, self.EARLY)
        assert coverage == 1.0, (
            f"every finished interval was inside its band, but coverage reads "
            f"{coverage:.0%}"
        )

    @pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "the use still to come in the current interval is counted as forecast "
        "error by the accuracy sensor"))
    def test_a_perfect_forecast_has_no_error(self, tick, monkeypatch):
        mae = self._accuracy(tick, self.EARLY, monkeypatch)
        assert mae <= 0.01, (
            f"every finished interval matched its forecast, but the accuracy "
            f"sensor reads {mae:.3f} kWh"
        )

    def test_control_at_the_end_of_the_interval(self, tick, monkeypatch):
        assert self._band_error(tick, self.LATE, monkeypatch) <= self.TOLERANCE
        assert self._coverage(tick, self.LATE) == 1.0
        assert self._accuracy(tick, self.LATE, monkeypatch) <= 0.01
