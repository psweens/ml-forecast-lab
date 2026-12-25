"""
Verdict of the comparison with the production model (v2.62.0).

The Results tab says whether the benchmark's top model beat the promoted
production model "consistently". Up to v2.60.0 that verdict called equally
good models different in an eighth to a half of simulated benchmarks,
against the one in twenty its 95 % interval states, for two reasons:

- issue days were resampled as if independent, although a forecast issued
  today and one issued tomorrow are scored on many of the same hours
  whenever the horizon reaches past midnight (it does with the default
  one-day horizon);
- the top model is the best of every candidate on these very scores, and
  was tested as if it had been named beforehand.

Pins the replacement:

- ``evaluate_forecasters`` records how far its forecasts reach;
- ``independent_issue_days`` keeps whole issue days whose forecasts share
  no target, adapting to how far apart forecasts were actually issued;
- fewer than ``MIN_COMPARISON_BLOCKS`` such days give ``'insufficient'``,
  never a verdict, however regular the difference;
- equally good models are told apart at about the stated rate with a
  one-day horizon, for a challenger named beforehand and for the best of
  twelve, and a clearly better model is still recognised;
- the other candidates raise the bar the top model has to clear;
- the result is the same on every run;
- the fields and the log line that present the verdict say what it rests
  on.

The simulated tables follow ``_EquallyGoodModels`` in
``test_audit_benchmark_protocol.py``, as does the harness that runs
``MLForecastLabApp._run_benchmark``; the hand-built tables follow
``test_production_comparison.py``.
"""
from __future__ import annotations

import asyncio
import inspect
import logging
from dataclasses import replace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from ml_forecast_lab.benchmark import horizon as H
from ml_forecast_lab.config import AppConfig, ExperimentCfg
from ml_forecast_lab.covariates import CovariateResolver
from ml_forecast_lab.db import HistoryDB
from ml_forecast_lab.main import MLForecastLabApp
from ml_forecast_lab.models.base import ForecastModel
from ml_forecast_lab.models.registry import ModelRegistry
from ml_forecast_lab.models.seasonal_naive_backend import SeasonalNaiveModel

INTERVAL = 30
STEPS_PER_DAY = 1440 // INTERVAL


# ---------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------

class _EquallyGoodModels:
    """Simulated published-forecast tables in which no model is better.

    Each model's loss in a slot is a common level plus its own error for
    that day, drawn afresh each day from one distribution for every model.
    An issue time scores the mean loss over the horizon after it, as the
    benchmark does, so forecasts issued on neighbouring days share targets
    whenever the horizon reaches into the next day.
    """

    STRIDE = 7           # steps between issue times, as in the benchmark

    def __init__(self, days, horizon, n_models, tables=120):
        self.horizon, self.n_models, self.tables = horizon, n_models, tables
        self.n_days = days + horizon // STEPS_PER_DAY + 2
        index = pd.date_range(
            "2026-01-05", periods=self.n_days * STEPS_PER_DAY,
            freq=f"{INTERVAL}min",
        )
        self.positions = np.arange(1, days * STEPS_PER_DAY, self.STRIDE)
        # The container the benchmark builds; only the losses are replaced.
        self.evaluation = H.evaluate_forecasters(
            pd.Series(1.0, index=index), [H.ZeroBaseline()],
            interval_minutes=INTERVAL, horizon=horizon, first_origin=0,
            origin_stride=1, refit_every=1, origin_positions=self.positions,
        )
        self.scores = next(iter(self.evaluation.scores.values()))
        assert self.scores.n_origins == len(self.positions)

    def table(self, seed, skill=None):
        rng = np.random.default_rng(seed)
        scores = {}
        for i in range(self.n_models):
            name = f"model_{i}"
            by_slot = np.repeat(
                1.0 + rng.normal(0.0, 0.15, self.n_days), STEPS_PER_DAY,
            )
            if skill and name in skill:
                by_slot = by_slot * (1.0 - skill[name])
            total = np.concatenate([[0.0], np.cumsum(by_slot)])
            loss = (total[self.positions + self.horizon]
                    - total[self.positions]) / self.horizon
            scores[name] = replace(
                self.scores, name=name, crps=float(loss.mean()), origin_crps=loss,
                period_total_rmse=1.0,
            )
        evaluation = replace(self.evaluation, scores=scores)
        winner, rows = H.select_by_crps(evaluation, list(scores))
        return evaluation, rows, winner

    def false_alarm_rate(self, best_of_all):
        """How often a model is called consistently different from the
        production model ``model_1`` — the table's winner when
        ``best_of_all``, otherwise a challenger fixed in advance."""
        alarms = 0
        for seed in range(self.tables):
            evaluation, rows, winner = self.table(seed)
            verdict = H.compare_with_production(
                evaluation, rows, top=winner if best_of_all else "model_0",
                production="model_1",
            )["verdict"]
            alarms += verdict in ("better", "worse")
        return alarms / self.tables


def _times(days, per_day=4, start="2026-11-01"):
    return pd.date_range(start, periods=days * per_day, freq=f"{24 // per_day}h")


def _scores(name, crps, times):
    crps = np.asarray(crps, float)
    return H.HorizonScores(
        name=name, n_origins=len(crps), n_points=len(crps) * 48,
        mae=1.0, rmse=1.0, bias_pct=0.0, crps=float(np.mean(crps)),
        coverage=0.8, interval_width=1.0, amplitude_ratio=1.0,
        period_total_rmse=10.0, origin_crps=crps, origin_times=times,
    )


def _setup(losses, times, horizon_days, references=()):
    """``losses``: name -> per-issue-time loss. Names in ``references`` are
    reference forecasts, not candidates."""
    ev = H.HorizonEvaluation(
        scores={n: _scores(n, v, times) for n, v in losses.items()},
        evaluation_days=float(len(times.normalize().unique())),
        enough_evidence=True, coverage_level=0.8, horizon_days=horizon_days,
    )
    rows = [{"name": n, "crps": sc.crps, "eligible": True,
             "candidate": n not in references}
            for n, sc in ev.scores.items()]
    return ev, rows


# ---------------------------------------------------------------------
# The reach of a forecast is known to the comparison
# ---------------------------------------------------------------------

class TestHorizonIsRecorded:
    @pytest.mark.parametrize("horizon, days", [(48, 1.0), (96, 2.0), (6, 0.125)])
    def test_evaluation_carries_the_reach_of_its_forecasts(self, horizon, days):
        index = pd.date_range("2026-01-05", periods=8 * STEPS_PER_DAY, freq="30min")
        ev = H.evaluate_forecasters(
            pd.Series(1.0, index=index), [H.ZeroBaseline()],
            interval_minutes=INTERVAL, horizon=horizon, first_origin=96,
            origin_stride=7, refit_every=1,
        )
        assert ev.horizon_days == pytest.approx(days)
        # dataclasses.replace, which the benchmark's callers use, keeps it.
        assert replace(ev, scores={}).horizon_days == pytest.approx(days)

    def test_hourly_grid(self):
        index = pd.date_range("2026-01-05", periods=8 * 24, freq="60min")
        ev = H.evaluate_forecasters(
            pd.Series(1.0, index=index), [H.ZeroBaseline()],
            interval_minutes=60, horizon=36, first_origin=48,
            origin_stride=5, refit_every=1,
        )
        assert ev.horizon_days == pytest.approx(1.5)


# ---------------------------------------------------------------------
# Issue days whose forecasts share no target
# ---------------------------------------------------------------------

class TestIndependentIssueDays:
    def _kept_days(self, times, horizon_days):
        block = H.independent_issue_days(times, horizon_days)
        days = times.normalize()
        kept = sorted({(d - days[0]).days for d, b in zip(days, block) if b >= 0})
        # Labels run 0..n-1 in time order, one per kept day.
        assert sorted(set(block[block >= 0])) == list(range(len(kept)))
        for d in set(days):
            assert len(set(block[np.asarray(days == d)])) == 1, "a day was split"
        return kept

    def test_one_day_horizon_keeps_every_second_day(self):
        assert self._kept_days(_times(8), 1.0) == [0, 2, 4, 6]

    def test_two_day_horizon_keeps_every_third_day(self):
        assert self._kept_days(_times(9), 2.0) == [0, 3, 6]

    def test_forecasts_that_end_the_same_day_need_no_gap(self):
        # Issued 00:00, 06:00, 12:00, 18:00; a three-hour forecast ends 21:00.
        assert self._kept_days(_times(5), 0.125) == [0, 1, 2, 3, 4]

    def test_short_forecast_that_crosses_midnight_costs_the_next_day(self):
        times = _times(5, per_day=8)           # last issue of a day at 21:00
        assert self._kept_days(times, 0.25) == [0, 2, 4]

    def test_no_reach_keeps_every_day(self):
        assert self._kept_days(_times(5), 0.0) == [0, 1, 2, 3, 4]

    def test_sparse_issue_times_are_all_kept(self):
        # One forecast every third day never shares a target at one day.
        times = pd.date_range("2026-11-01 09:00", periods=7, freq="3D")
        block = H.independent_issue_days(times, 1.0)
        assert list(block) == list(range(7))

    def test_forecast_ending_exactly_at_midnight_frees_the_next_day(self):
        # 40 half-hours from 04:00; 20/24 is not a binary fraction of a day.
        times = pd.date_range("2026-03-01 04:00", periods=6, freq="1D")
        block = H.independent_issue_days(times, 40 * 30 / 1440.0)
        assert list(block) == list(range(6))

    def test_kept_forecasts_share_no_target(self):
        rng = np.random.default_rng(0)
        for horizon_days in (0.125, 0.5, 1.0, 1.5, 2.0):
            offsets = np.sort(rng.choice(30 * 48, size=130, replace=False))
            times = pd.Timestamp("2026-03-01") + pd.to_timedelta(offsets * 30, "min")
            times = pd.DatetimeIndex(times)
            block = H.independent_issue_days(times, horizon_days)
            reach = pd.Timedelta(days=horizon_days)
            for b in range(block.max()):
                last_target = times[block == b].max() + reach
                first_issue_after = times[block == b + 1].min()
                assert first_issue_after >= last_target

    def test_order_of_issue_times_does_not_matter(self):
        times = _times(8)
        order = np.random.default_rng(1).permutation(len(times))
        shuffled = H.independent_issue_days(times[order], 1.0)
        np.testing.assert_array_equal(
            shuffled, H.independent_issue_days(times, 1.0)[order],
        )


# ---------------------------------------------------------------------
# Too few independent days: no verdict
# ---------------------------------------------------------------------

class TestTooFewBlocks:
    def test_five_blocks_never_give_a_verdict(self):
        """Ten issue days of a one-day forecast are five blocks. Even a
        difference of the same sign and size in every one of them is not
        called."""
        times = _times(10)
        base = 1.0 + np.random.default_rng(3).normal(0.0, 0.05, len(times))
        d = H.paired_difference(base * 0.7, base, times, horizon_days=1.0)
        assert d["n_days"] == 10 and d["n_blocks"] == 5
        assert d["verdict"] == "insufficient"
        assert d["lo"] == float("-inf") and d["hi"] == float("inf")
        assert d["mean"] == pytest.approx(-0.3 * base.mean())

    def test_six_blocks_that_all_agree_are_called(self):
        times = _times(12)
        base = 1.0 + np.random.default_rng(3).normal(0.0, 0.05, len(times))
        d = H.paired_difference(base * 0.7, base, times, horizon_days=1.0)
        assert d["n_blocks"] == H.MIN_COMPARISON_BLOCKS == 6
        assert d["verdict"] == "better" and d["hi"] < 0

    def test_six_blocks_with_one_exception_are_not(self):
        times = _times(12)
        base = np.ones(len(times))
        cand = base * 0.9
        cand[times.normalize() == times.normalize()[0]] = 1.3
        d = H.paired_difference(cand, base, times, horizon_days=1.0)
        assert d["n_blocks"] == 6 and d["verdict"] == "indistinguishable"
        assert d["lo"] < 0 < d["hi"] or d["hi"] == float("inf")

    def test_three_issue_days_through_the_comparison(self):
        times = _times(3)
        rng = np.random.default_rng(2)
        ev, rows = _setup(
            {"top": 0.5 + rng.normal(0, 0.01, 12), "prod": 1.0 + rng.normal(0, 0.01, 12)},
            times, horizon_days=0.0,
        )
        c = H.compare_with_production(ev, rows, "top", "prod")
        assert c["verdict"] == "insufficient"
        assert c["n_blocks"] == 3 and c["min_blocks"] == 6
        assert c["improvement"] == pytest.approx(0.5, abs=0.02)

    def test_nothing_scored_in_common(self):
        times = _times(4)
        nan = np.full(len(times), np.nan)
        d = H.paired_difference(nan, np.ones(len(times)), times, horizon_days=1.0)
        assert d["verdict"] == "insufficient" and d["n_blocks"] == 0
        assert np.isnan(d["mean"])


# ---------------------------------------------------------------------
# Equally good models are told apart at the stated rate
# ---------------------------------------------------------------------

class TestStatedRate:
    """One in twenty is the stated rate; the limit leaves room for the
    number of tables simulated."""

    LIMIT = 0.10

    def test_fixed_challenger_with_the_default_one_day_horizon(self):
        rate = _EquallyGoodModels(
            days=28, horizon=STEPS_PER_DAY, n_models=2,
        ).false_alarm_rate(best_of_all=False)
        assert rate <= self.LIMIT, f"called consistently different in {rate:.0%}"

    def test_best_of_twelve_with_the_default_one_day_horizon(self):
        rate = _EquallyGoodModels(
            days=28, horizon=STEPS_PER_DAY, n_models=12,
        ).false_alarm_rate(best_of_all=True)
        assert rate <= self.LIMIT, f"called consistently better in {rate:.0%}"

    def test_two_months_do_not_bring_the_false_alarms_back(self):
        rate = _EquallyGoodModels(
            days=60, horizon=STEPS_PER_DAY, n_models=2,
        ).false_alarm_rate(best_of_all=False)
        assert rate <= self.LIMIT, f"called consistently different in {rate:.0%}"

    def test_control_a_better_model_is_recognised_in_a_month(self):
        """An interval that never excludes zero would pass the above."""
        models = _EquallyGoodModels(days=28, horizon=STEPS_PER_DAY, n_models=12)
        for seed in range(8):
            evaluation, rows, winner = models.table(seed, skill={"model_0": 0.3})
            assert winner == "model_0"
            c = H.compare_with_production(
                evaluation, rows, top=winner, production="model_1",
            )
            assert c["verdict"] == "better"
            assert c["n_days"] == 28 and c["n_blocks"] == 14
            assert c["n_candidates"] == 12

    def test_control_the_better_model_is_the_worse_one_seen_from_the_other_side(self):
        models = _EquallyGoodModels(days=28, horizon=STEPS_PER_DAY, n_models=2)
        evaluation, rows, _ = models.table(0, skill={"model_1": 0.3})
        c = H.compare_with_production(
            evaluation, rows, top="model_0", production="model_1",
        )
        assert c["verdict"] == "worse" and c["improvement"] < 0


# ---------------------------------------------------------------------
# The other candidates raise the bar
# ---------------------------------------------------------------------

class TestBestOfMany:
    def _losses(self, n_others, seed=0, days=24):
        times = _times(days, per_day=1)
        rng = np.random.default_rng(seed)
        prod = 1.0 + rng.normal(0.0, 0.1, days)
        top = prod - 0.05 + rng.normal(0.0, 0.07, days)
        others = [prod + rng.normal(0.0, 0.07, days) for _ in range(n_others)]
        return times, top, prod, others

    def test_alone_then_among_eleven(self):
        """A difference that stands out for a model named beforehand does
        not for the best of twelve, in most draws of this modest effect."""
        alone = among = 0
        for seed in range(40):
            times, top, prod, others = self._losses(11, seed)
            a = H.paired_difference(top, prod, times)
            b = H.paired_difference(top, prod, times, others=others)
            assert a["n_compared"] == 1 and b["n_compared"] == 12
            assert a["mean"] == b["mean"] and a["n_blocks"] == b["n_blocks"] == 24
            # The interval for one of many is never the narrower.
            assert b["hi"] - b["lo"] >= a["hi"] - a["lo"]
            alone += a["verdict"] == "better"
            among += b["verdict"] == "better"
            assert not (b["verdict"] == "better" and a["verdict"] != "better")
        assert alone >= 30 and among <= alone - 8, (alone, among)

    def test_reference_forecasts_are_not_candidates(self):
        times, top, prod, others = self._losses(3)
        losses = {"top": top, "prod": prod}
        losses.update({f"other_{i}": o for i, o in enumerate(others[:2])})
        losses["baseline_mean"] = others[2]
        ev, rows = _setup(losses, times, 0.0, references=("baseline_mean",))
        c = H.compare_with_production(ev, rows, "top", "prod")
        assert c["n_candidates"] == 4

    def test_production_model_outside_the_candidates(self):
        times, top, prod, others = self._losses(2)
        losses = {"top": top, "prod": prod, "a": others[0], "b": others[1]}
        ev, rows = _setup(losses, times, 0.0, references=("prod",))
        c = H.compare_with_production(ev, rows, "top", "prod")
        assert c["n_candidates"] == 3

    def test_a_candidate_missing_some_issue_times_still_counts(self):
        times, top, prod, others = self._losses(2)
        patchy = others[0].copy()
        patchy[::3] = np.nan
        d = H.paired_difference(top, prod, times, others=[patchy, others[1]])
        assert d["n_compared"] == 3
        assert d["verdict"] in ("better", "indistinguishable")
        assert np.isfinite(d["lo"]) and np.isfinite(d["hi"])

    def test_a_candidate_identical_to_the_production_model(self):
        times, top, prod, _ = self._losses(0)
        d = H.paired_difference(top, prod, times, others=[prod.copy()])
        alone = H.paired_difference(top, prod, times)
        assert d["verdict"] == alone["verdict"]


# ---------------------------------------------------------------------
# Same answer on every run, and an interval that matches the verdict
# ---------------------------------------------------------------------

class TestDeterministicAndCoherent:
    @pytest.mark.parametrize("days", [10, 14, 15, 40])
    def test_repeat_runs_agree(self, days):
        # Fourteen blocks or fewer: every sign arrangement; more: seeded draws.
        times = _times(days, per_day=2)
        rng = np.random.default_rng(days)
        prod = 1.0 + rng.normal(0.0, 0.2, len(times))
        top = prod - 0.04 + rng.normal(0.0, 0.2, len(times))
        others = [prod + rng.normal(0.0, 0.2, len(times)) for _ in range(5)]
        first = H.paired_difference(top, prod, times, others=others)
        assert first == H.paired_difference(top, prod, times, others=others)
        assert first["n_blocks"] == days

    def test_every_arrangement_is_examined_up_to_fourteen_blocks(self):
        signs = H._sign_patterns(6, seed=0)
        assert signs.shape == (32, 6)
        assert (signs[0] == 1).all()
        assert len({tuple(r) for r in signs}) == 32
        assert len(H._sign_patterns(14, seed=0)) == len(H._sign_patterns(15, seed=0))

    def test_verdict_matches_interval(self):
        rng = np.random.default_rng(7)
        times = _times(30, per_day=3)
        seen = set()
        for shift in (-0.2, -0.05, 0.0, 0.05, 0.2):
            for _ in range(20):
                prod = 1.0 + rng.normal(0.0, 0.2, len(times))
                top = prod + shift + rng.normal(0.0, 0.2, len(times))
                d = H.paired_difference(top, prod, times, horizon_days=1.0)
                seen.add(d["verdict"])
                if d["verdict"] == "better":
                    assert d["hi"] < 0 and d["mean"] < 0
                elif d["verdict"] == "worse":
                    assert d["lo"] > 0 and d["mean"] > 0
                else:
                    assert d["verdict"] == "indistinguishable"
        assert seen == {"better", "worse", "indistinguishable"}

    def test_identical_forecasters(self):
        times = _times(20)
        loss = 1.0 + np.random.default_rng(0).normal(0.0, 0.2, len(times))
        d = H.paired_difference(loss, loss, times, horizon_days=1.0)
        assert d["verdict"] == "indistinguishable" and d["mean"] == 0.0


# ---------------------------------------------------------------------
# Through the app's benchmark
# ---------------------------------------------------------------------

class _LastValueTabular(ForecastModel):
    """Forecasts the last measured value for every step ahead: far worse
    than repeating yesterday on a series with a daily cycle."""

    label = "last_value_tabular"
    is_neural = False

    @property
    def name(self):
        return self.label

    def get_params(self):
        return {}

    def set_params(self, **kw):
        pass

    def save(self, path):
        pass

    def load(self, path):
        pass

    def fit(self, X, y, **kw):
        self.column = list(kw["feature_names"]).index("y_lag_1")
        self._is_fitted = True
        return {}

    def predict(self, X):
        return np.asarray(X[:, self.column], dtype=np.float32)


class _StubHA:
    async def get_history(self, entity_id, start, end, include_attributes=False):
        return []

    async def get_state(self, entity_id, default=None, attribute=None):
        return default

    async def get_config(self):
        return {}


def _temperature(days, seed=0):
    """A signed daily cycle, steadier overnight than by day, on the
    complete grid ``_fetch_and_preprocess`` returns."""
    index = pd.date_range(
        "2026-03-01", periods=days * STEPS_PER_DAY, freq=f"{INTERVAL}min",
    )
    hour = index.hour + index.minute / 60
    daylight = np.clip(np.sin((hour - 6) / 12 * np.pi), 0.0, None)
    noise = np.random.default_rng(seed).normal(0.0, 1.0, len(index))
    return pd.DataFrame({"y": 6.0 * daylight - 2.0 + (0.1 + daylight) * noise},
                        index=index)


def _benchmark(db_path, df, backends, **experiment):
    """Run the app's benchmark over ``df`` and return what it hands to the
    Results tab. The history fetch reads the clock, so its output is
    supplied directly; everything after it is the app's own code."""
    exp = ExperimentCfg(
        name="production_verdict", target_entity="sensor.outdoor",
        interval_minutes=INTERVAL, models_enabled=list(backends), **experiment,
    )
    app = MLForecastLabApp()
    app.history_db = HistoryDB(str(db_path))
    app.ha_interface = _StubHA()
    app.config = AppConfig(experiments=[exp])
    app.covariate_resolver = CovariateResolver(
        app.ha_interface, history_db=app.history_db,
        retention_provider=app._retention_days_for_table,
    )
    app.model_registry = ModelRegistry()
    for name, cls in backends.items():
        app.model_registry.register(name, cls)

    async def fetched(exp_cfg, **kw):
        return df.copy()

    shown = {}

    def update_results_tab(exp_cfg, results, rankings, best, status="running", **kw):
        shown.update(kw, results=results, rankings=rankings, status=status)

    app._fetch_and_preprocess = fetched
    app.web_app = MagicMock()
    app._update_web_benchmark = update_results_tab
    assert asyncio.run(app._run_benchmark(exp))
    assert shown["status"] == "completed"
    return shown


class TestThroughTheBenchmark:
    """The production model forecasts the last value; repeating yesterday
    is far better on this series. Whether the benchmark says so depends on
    how many independent days it scored."""

    BACKENDS = {
        _LastValueTabular.label: _LastValueTabular,
        "seasonal_naive": SeasonalNaiveModel,
    }

    def _run(self, tmp_path, caplog, days):
        with caplog.at_level(logging.INFO, logger="ml_forecast_lab.main"):
            shown = _benchmark(
                tmp_path / "h.db", _temperature(days), self.BACKENDS,
                production_model=_LastValueTabular.label,
            )
        lines = [r.getMessage() for r in caplog.records
                 if "vs production model" in r.getMessage()]
        assert len(lines) == 1
        return shown["published"], lines[0]

    def test_a_month_is_enough_for_a_clear_difference(self, tmp_path, caplog):
        published, line = self._run(tmp_path, caplog, days=30)
        assert published["evaluation"].horizon_days == pytest.approx(1.0)
        c = published["production_comparison"]
        assert c["top"] == "seasonal_naive" and c["improvement"] > 0.5
        assert c["verdict"] == "better"
        assert H.MIN_COMPARISON_BLOCKS <= c["n_blocks"] <= c["n_days"]
        assert c["n_candidates"] == 2
        assert line.endswith(
            f"over {c['n_days']} days (better: {c['n_blocks']} issue days "
            "with no shared targets, top of 2 candidates)"
        )

    def test_ten_days_are_not(self, tmp_path, caplog):
        """The same difference over a handful of days gets no verdict, and
        the log says how many independent days there were."""
        published, line = self._run(tmp_path, caplog, days=10)
        c = published["production_comparison"]
        assert c["top"] == "seasonal_naive" and c["improvement"] > 0.5
        assert c["verdict"] == "insufficient"
        assert c["n_blocks"] < H.MIN_COMPARISON_BLOCKS == c["min_blocks"]
        assert line.endswith(
            f"(insufficient: {c['n_blocks']} issue days with no shared "
            "targets, 6 needed)"
        )


# ---------------------------------------------------------------------
# What presents the verdict says what it rests on
# ---------------------------------------------------------------------

class TestPresentation:
    def test_comparison_names_its_basis(self):
        times = _times(20)
        rng = np.random.default_rng(1)
        base = 1.0 + rng.normal(0.0, 0.3, len(times))
        ev, rows = _setup({"top": base * 0.9, "prod": base}, times, 1.0)
        c = H.compare_with_production(ev, rows, "top", "prod")
        assert set(c) == {
            "top", "production", "same", "improvement", "n_days", "n_blocks",
            "min_blocks", "n_candidates", "verdict",
        }
        assert (c["n_days"], c["n_blocks"], c["n_candidates"]) == (20, 10, 2)
        assert c["verdict"] == "better"

    def test_same_model_has_the_same_fields(self):
        times = _times(20)
        ev, rows = _setup({"prod": np.ones(len(times))}, times, 1.0)
        c = H.compare_with_production(ev, rows, "prod", "prod")
        assert c["same"] is True and c["verdict"] is None
        assert c["n_blocks"] is None and c["min_blocks"] == H.MIN_COMPARISON_BLOCKS

    def test_evaluation_without_a_recorded_reach(self):
        times = _times(20)
        rng = np.random.default_rng(1)
        base = 1.0 + rng.normal(0.0, 0.3, len(times))
        ev, rows = _setup({"top": base * 0.9, "prod": base}, times, None)
        c = H.compare_with_production(ev, rows, "top", "prod")
        assert c["n_blocks"] == 20

    def test_benchmark_log_line_names_the_basis(self):
        from ml_forecast_lab import main
        src = inspect.getsource(main.MLForecastLabApp._run_benchmark)
        assert "issue days with no shared targets" in src
        assert "_cmp['min_blocks']" in src and "_cmp['n_candidates']" in src
        assert '_cmp["verdict"] == "insufficient"' in src

    def test_results_tab_wording_follows_the_verdict(self):
        from pathlib import Path
        import ml_forecast_lab.web as web
        html = (Path(web.__file__).parent / "templates" / "experiment.html").read_text()
        assert "_cmp.verdict == 'insufficient'" in html
        assert "_cmp.get('n_blocks') is none" in html
        # "unlikely to make a real difference" claimed more than the
        # comparison can show.
        assert "switching is unlikely to make a real difference" not in html
