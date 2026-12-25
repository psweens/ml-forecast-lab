"""
One basis of comparison for every backend in a benchmark (v2.62.0).

Before v2.62.0 a benchmark measured tabular and sequence backends in
different ways and ranked them together:

- a sequence backend's extended test windows need a row for every step of
  the horizon, so the last ``future_periods - 1`` rows of each test fold had
  no window and were scored for tabular backends only;
- each kind of backend thinned its own list of issue times for the
  published-forecast table, and the table, which scores shared issue times
  only, discarded most of them;
- "days scored" was the span from the first scored forecast to the end of
  the last, days without a scored forecast included;
- the distribution scored for a point forecaster had one width for every
  step of the horizon, while the published band widens with lead
  (v2.60.0);
- on a short history the validation purge covered every training window of
  the first fold, and the benchmark scored a network that had never been
  trained.

``test_audit_benchmark_protocol.py`` pins the same defects end to end,
through ``_run_benchmark``; this module pins the parts they are fixed with.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest

from ml_forecast_lab.benchmark import horizon as H
from ml_forecast_lab.benchmark import runner as R
from ml_forecast_lab.features import (
    compute_known_future_features, create_sliding_windows,
)
from ml_forecast_lab.models.base import ForecastModel
from tests.unit.test_audit_benchmark_protocol import (
    INTERVAL, STEPS_PER_DAY, _benchmark, _LastValueSequence,
    _LastValueTabular, _temperature,
)

STEP = pd.Timedelta(minutes=INTERVAL)


def _grid(n, start="2026-03-01"):
    return pd.date_range(start, periods=n, freq=f"{INTERVAL}min")


# ---------------------------------------------------------------------
# Every test row has a window
# ---------------------------------------------------------------------

class TestHorizonTail:
    def test_rows_are_appended_on_the_grid_and_masked(self):
        frame = pd.DataFrame({"target": np.arange(6.0)}, index=_grid(6))
        out, mask = R._with_horizon_tail(frame, np.ones(6, bool), 3, INTERVAL)
        assert list(out.index) == list(_grid(9))
        assert out["target"].iloc[:6].tolist() == list(range(6))
        assert out["target"].iloc[6:].isna().all()
        assert mask.tolist() == [True] * 6 + [False] * 3

    @pytest.mark.parametrize("n_rows", [0, -1])
    def test_nothing_to_add(self, n_rows):
        frame = pd.DataFrame({"target": np.arange(6.0)}, index=_grid(6))
        mask = np.ones(6, bool)
        out, out_mask = R._with_horizon_tail(frame, mask, n_rows, INTERVAL)
        assert out is frame and out_mask is mask

    def test_a_frame_without_timestamps_is_left_alone(self):
        frame = pd.DataFrame({"target": np.arange(6.0)})
        mask = np.ones(6, bool)
        out, out_mask = R._with_horizon_tail(frame, mask, 3, INTERVAL)
        assert out is frame and out_mask is mask

    def test_every_row_after_the_context_gets_a_window(self):
        """With the tail, window i's first target is row ``window + i`` for
        every row of the fold, and the values of the appended rows are
        never part of a window's past block."""
        window, horizon, n = 4, 6, 20
        frame = pd.DataFrame({
            "target": np.arange(n, dtype=float),
            "cov": 100.0 + np.arange(n),
        }, index=_grid(n))
        future = compute_known_future_features(
            frame.index.append(pd.date_range(
                frame.index[-1] + STEP, periods=horizon - 1, freq=STEP)),
            future_covariate_values={"cov": frame["cov"]},
        )
        extended, mask = R._with_horizon_tail(
            frame, np.ones(n, bool), horizon - 1, INTERVAL)
        X, _, channels, kept = create_sliding_windows(
            extended, "target", window_size=window, covariate_cols=["cov"],
            horizon_steps=list(range(1, horizon + 1)),
            future_features_df=future, label_mask=mask, mask_horizons=[1],
        )
        assert len(X) == n - window                 # was n - window - horizon + 1
        assert kept.tolist() == list(range(n - window))
        assert np.isfinite(X).all()
        last = X[-1]
        assert last[:window, channels.index("target")].tolist() == [15, 16, 17, 18]
        # Known-future covariate: its own value where the history has one,
        # then held at the last value past the end of the history.
        assert last[window:, channels.index("cov")].tolist() == [119.0] * horizon
        clock = (last[window:, channels.index("hour_sin")] ** 2
                 + last[window:, channels.index("hour_cos")] ** 2)
        assert clock == pytest.approx(np.ones(horizon), abs=1e-5)


class _RecordingSequence(_LastValueSequence):
    """The last-value sequence backend, keeping the windows it was asked to
    forecast from and the names of their channels."""

    label = "recording_sequence"
    calls: list = []

    def fit(self, X, y, **kw):
        self.channels = list(kw["channel_names"])
        return super().fit(X, y, **kw)

    def predict_sequence(self, X):
        type(self).calls.append((self.channels, np.array(X, copy=True), self.past))
        return super().predict_sequence(X)


class TestBenchmarkWindowsReachPastTheHistory:
    @pytest.fixture(scope="class")
    def shown(self, tmp_path_factory):
        _RecordingSequence.calls = []
        return _benchmark(
            tmp_path_factory.mktemp("shared_basis") / "h.db", _temperature(14),
            {c.label: c for c in (_LastValueTabular, _RecordingSequence)},
        )

    def test_both_kinds_of_backend_are_scored_on_every_test_row(self, shown):
        rows = {
            name: [len(a) for a in shown["results"][name].fold_actuals]
            for name in (_LastValueTabular.label, _RecordingSequence.label)
        }
        assert rows[_RecordingSequence.label] == rows[_LastValueTabular.label]

    def test_every_future_position_carries_the_clock(self, shown):
        """A future-block position without known-future features is all
        zeros, which no clock time encodes: sin² + cos² is 1 at every
        position of every window, the ones after the end of the history
        included."""
        assert _RecordingSequence.calls
        for channels, X, past in _RecordingSequence.calls:
            sin = X[:, past:, channels.index("hour_sin")]
            cos = X[:, past:, channels.index("hour_cos")]
            assert sin ** 2 + cos ** 2 == pytest.approx(1.0, abs=1e-5)


# ---------------------------------------------------------------------
# One list of issue times
# ---------------------------------------------------------------------

class _Constant(ForecastModel):
    is_neural = False

    @property
    def name(self):
        return "constant"

    def fit(self, X, y, **kw):
        self._is_fitted = True
        return {}

    def predict(self, X):
        return np.zeros(len(X), dtype=np.float32)

    def get_params(self):
        return {}

    def set_params(self, **kw):
        pass

    def save(self, path):
        pass

    def load(self, path):
        pass


class TestSharedIssueTimes:
    HORIZON = 24

    def test_whole_horizon_inside_the_history(self):
        pos = R.horizon_origin_positions(np.arange(0, 100), 24, 100)
        assert pos[0] == 1 and (pos + 24 <= 100).all()
        assert np.diff(pos).tolist() == [R.HORIZON_ORIGIN_STRIDE] * (len(pos) - 1)

    def test_thinned_evenly_to_the_cap(self):
        pos = R.horizon_origin_positions(np.arange(1000, 3000), 24, 5000)
        assert len(pos) == R.HORIZON_MAX_ORIGINS_PER_FOLD
        assert pos[0] == 1000 and pos[-1] == 1000 + 7 * ((2000 - 1) // 7)

    def test_no_issue_time_fits(self):
        assert len(R.horizon_origin_positions(np.arange(90, 100), 24, 100)) == 0

    def _runner_and_frame(self, days=20):
        index = _grid(days * STEPS_PER_DAY)
        frame = pd.DataFrame({
            "target": np.sin(np.arange(len(index)) / 7.0),
            "y_lag_1": 0.0,
        }, index=index)
        runner = R.BenchmarkRunner(
            {"future_periods": self.HORIZON, "interval_minutes": INTERVAL},
            feature_builder=None, metric_registry=None,
        )
        return runner, frame

    def test_tabular_and_sequence_backends_issue_at_the_same_times(self):
        runner, frame = self._runner_and_frame()
        test_idx = np.arange(10 * STEPS_PER_DAY, 16 * STEPS_PER_DAY)
        tabular_ts, tabular = runner._fold_horizon_forecasts(
            frame, _Constant(), ["y_lag_1"], test_idx, None, None,
        )
        # A sequence backend has one row per test row; row i's first target
        # is test row i.
        first_ts = frame.index[test_idx]
        full = np.tile(np.arange(len(test_idx), dtype=float)[:, None], (1, self.HORIZON))
        sequence_ts, sequence = runner._fold_horizon_forecasts(
            frame, _LastValueSequence(), ["y_lag_1"], test_idx, full, first_ts,
        )
        assert list(sequence_ts) == list(tabular_ts)
        assert len(tabular_ts) == R.HORIZON_MAX_ORIGINS_PER_FOLD
        assert tabular.shape == sequence.shape == (len(tabular_ts), self.HORIZON)
        # Each issue time took the row of its own window.
        assert sequence[:, 0].tolist() == list(first_ts.get_indexer(sequence_ts))

    def test_a_dropped_window_is_missing_for_that_backend_only(self):
        runner, frame = self._runner_and_frame()
        test_idx = np.arange(10 * STEPS_PER_DAY, 16 * STEPS_PER_DAY)
        shared, _ = runner._fold_horizon_forecasts(
            frame, _Constant(), ["y_lag_1"], test_idx, None, None,
        )
        dropped = shared[3]
        first_ts = frame.index[test_idx].drop(dropped)
        full = np.zeros((len(first_ts), self.HORIZON))
        sequence_ts, _ = runner._fold_horizon_forecasts(
            frame, _LastValueSequence(), ["y_lag_1"], test_idx, full, first_ts,
        )
        assert list(sequence_ts) == [t for t in shared if t != dropped]


# ---------------------------------------------------------------------
# Days scored
# ---------------------------------------------------------------------

class TestDaysScored:
    HORIZON = STEPS_PER_DAY

    def _evaluate(self, origin_days):
        rng = np.random.default_rng(0)
        series = pd.Series(
            10.0 + rng.normal(0.0, 1.0, 40 * STEPS_PER_DAY),
            index=_grid(40 * STEPS_PER_DAY),
        )
        origins = [int(d * STEPS_PER_DAY) for d in origin_days]
        return H.evaluate_forecasters(
            series, [], interval_minutes=INTERVAL, horizon=self.HORIZON,
            first_origin=0, origin_stride=1, refit_every=1,
            origin_positions=origins,
            precomputed={"model": np.full((len(origins), self.HORIZON), 10.0)},
        )

    def test_days_without_a_scored_forecast_are_not_counted(self):
        # The forecast issued on day 5 has no earlier errors to build a
        # distribution from and is not scored. Days 7, 20 and 35 are: three
        # days of target, spread over a span of 29.
        evaluation = self._evaluate([5, 7, 20, 35])
        assert evaluation.scores["model"].n_origins == 3
        assert evaluation.evaluation_days == pytest.approx(3.0)
        assert not evaluation.enough_evidence

    def test_targets_covered_by_two_forecasts_count_once(self):
        evaluation = self._evaluate([5, 7, 7.5, 8])
        assert evaluation.scores["model"].n_origins == 3
        assert evaluation.evaluation_days == pytest.approx(2.0)

    def test_back_to_back_forecasts_count_every_day(self):
        evaluation = self._evaluate(range(5, 25))
        assert evaluation.evaluation_days == pytest.approx(19.0)
        assert evaluation.enough_evidence


# ---------------------------------------------------------------------
# The scored distribution widens with lead
# ---------------------------------------------------------------------

class TestScoredDistributionFollowsLead:
    HORIZON = STEPS_PER_DAY

    def _quantiles(self, growth):
        """Errors whose size is ``1 + growth * lead bucket`` around a
        constant forecast, at 30 daily issue times."""
        rng = np.random.default_rng(1)
        n_orig, horizon, bucket = 30, self.HORIZON, 12
        point = np.full((n_orig, horizon), 10.0)
        size = 1.0 + growth * (np.arange(horizon) // bucket)
        actual = point + rng.normal(0.0, 1.0, (n_orig, horizon)) * size
        origin_pos = 1 + np.arange(n_orig) * horizon
        q = H._residual_quantiles(
            point, actual, np.ones_like(actual, bool), origin_pos, horizon,
            bucket, nonnegative=False, condition="level",
        )
        lo = int(np.argmin(np.abs(H.QUANTILE_LEVELS - 0.1)))
        hi = int(np.argmin(np.abs(H.QUANTILE_LEVELS - 0.9)))
        return (q[-1, :, hi] - q[-1, :, lo]), size

    def test_width_follows_the_size_of_the_errors_at_each_lead(self):
        width, size = self._quantiles(growth=1.0)
        first, last = width[:12].mean(), width[-12:].mean()
        assert last / first == pytest.approx(size[-1] / size[0], rel=0.2)

    def test_errors_of_one_size_give_one_width(self):
        width, _ = self._quantiles(growth=0.0)
        assert width[-12:].mean() / width[:12].mean() == pytest.approx(1.0, rel=0.15)


# ---------------------------------------------------------------------
# A network is never scored untrained
# ---------------------------------------------------------------------

class TestValidationPurgeOnShortHistory:
    def test_the_purge_holds_where_it_leaves_training_windows(self, caplog):
        with caplog.at_level(logging.WARNING, logger="ml_forecast_lab.models.base"):
            train, val = ForecastModel._tail_val_split(1000, 0.2, gap=48)
        assert (int(train.sum()), int(val.sum())) == (752, 200)
        assert not (train & val).any() and not train[752:].any()
        assert not caplog.records

    def test_without_room_for_the_purge_the_earlier_windows_train(self, caplog):
        """16 windows and a 48-step horizon: the first benchmark fold of a
        14-day history. The purge would leave nothing to train on."""
        with caplog.at_level(logging.WARNING, logger="ml_forecast_lab.models.base"):
            train, val = ForecastModel._tail_val_split(16, 0.2, gap=48)
        assert (int(train.sum()), int(val.sum())) == (13, 3)
        assert not (train & val).any()
        assert "without the purge" in caplog.text

    def test_a_single_window_still_trains_nothing(self):
        train, val = ForecastModel._tail_val_split(1, 0.2, gap=48)
        assert (int(train.sum()), int(val.sum())) == (0, 1)
