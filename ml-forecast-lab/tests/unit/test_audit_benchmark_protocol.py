"""
Benchmark protocol: every backend judged on the same basis (v2.59.0).

A leaderboard, a published-forecast table and a "switch models" note are
comparisons, and a comparison is only valid when both sides were measured
the same way. Pins five places where they were not:

- the one-step leaderboard scores a sequence backend on the head of each
  test fold (rows with a whole horizon still ahead of them) and a tabular
  backend on the whole fold, then ranks the two together;
- the published-forecast table keeps only the issue times both kinds of
  backend happened to pick from their own thinned grids, and still reports
  the whole span as days scored;
- ``mase`` and ``seasonal_mase`` divide by a scale computed from different
  training rows for the two kinds of backend on the same fold;
- the comparison with the production model calls equally good models
  consistently different far more often than its 95 % interval allows, both
  because issue days whose forecasts overlap are resampled as if they were
  independent and because the best of many models is tested as if it had
  been chosen beforehand;
- a fold whose validation purge removes every training window scores a
  network that was never trained.

The benchmark tests run ``MLForecastLabApp._run_benchmark`` itself on small
deterministic backends. ``_LastValueTabular`` and ``_LastValueSequence``
make the same forecast through the two input paths, so any difference
between their scores comes from the protocol and not from the forecasts.
"""
from __future__ import annotations

import asyncio
from copy import deepcopy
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
# Backends
# ---------------------------------------------------------------------

class _LastValue(ForecastModel):
    """Forecasts the last measured value for every step ahead."""

    label = ""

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


class _LastValueTabular(_LastValue):
    label = "last_value_tabular"
    is_neural = False

    def fit(self, X, y, **kw):
        self.column = list(kw["feature_names"]).index("y_lag_1")
        self._is_fitted = True
        return {}

    def predict(self, X):
        return np.asarray(X[:, self.column], dtype=np.float32)


class _LastValueSequence(_LastValue):
    label = "last_value_sequence"
    is_neural = True

    def fit(self, X, y, **kw):
        self.past = int(kw["past_window_size"])
        self.steps = y.shape[1]
        self._is_fitted = True
        return {}

    def predict_sequence(self, X):
        return np.repeat(X[:, self.past - 1, :1], self.steps, axis=1)

    def predict(self, X):
        raise NotImplementedError("scored through predict_sequence only")


def _recording_dlinear():
    """The real DLinear backend, noting after each fit whether training
    moved any weight away from its random initialisation."""
    torch = pytest.importorskip("torch")
    from ml_forecast_lab.models.dlinear_backend import DLinearModel

    class _RecordingDLinear(DLinearModel):
        instances: list = []

        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            self.fits_that_trained: list = []
            type(self).instances.append(self)

        def _build_model(self, *args, **kw):
            net = super()._build_model(*args, **kw)
            self._initial = deepcopy(net.state_dict())
            return net

        def fit(self, *args, **kw):
            out = super().fit(*args, **kw)
            self.fits_that_trained.append(any(
                not torch.equal(value, self._initial[key])
                for key, value in self._model.state_dict().items()
            ))
            return out

    return _RecordingDLinear


# ---------------------------------------------------------------------
# Running the app's benchmark
# ---------------------------------------------------------------------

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
        name="benchmark_protocol", target_entity="sensor.outdoor",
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
    # Registered but not enabled: the app adds it to every benchmark.
    app.model_registry.register("seasonal_naive", SeasonalNaiveModel)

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


TWINS = {c.label: c for c in (_LastValueTabular, _LastValueSequence)}


@pytest.fixture(scope="module")
def two_weeks(tmp_path_factory):
    """The default setup: 14 days, 30-minute grid, 5 folds, 48 steps."""
    dlinear = _recording_dlinear()
    import torch
    threads = torch.get_num_threads()
    torch.set_num_threads(1)      # a network this small only waits on more
    torch.manual_seed(0)
    try:
        shown = _benchmark(
            tmp_path_factory.mktemp("two_weeks") / "h.db", _temperature(14),
            {**TWINS, "dlinear": dlinear},
            model_params={"dlinear": {"epochs": 3}},
        )
    finally:
        torch.set_num_threads(threads)
    # The first instance ran the folds; a later one drew the holdout chart.
    return shown, dlinear.instances[0]


@pytest.fixture(scope="module")
def one_step(tmp_path_factory):
    """The same data with a one-step horizon: every test row has its whole
    horizon ahead of it."""
    return _benchmark(
        tmp_path_factory.mktemp("one_step") / "h.db", _temperature(14),
        TWINS, future_periods=1,
    )


@pytest.fixture(scope="module")
def six_weeks(tmp_path_factory):
    """Folds long enough to be thinned to 24 issue times each. The only
    enabled backend is tabular."""
    return _benchmark(
        tmp_path_factory.mktemp("six_weeks") / "h.db", _temperature(45),
        {_LastValueTabular.label: _LastValueTabular},
        future_periods=24, cv_folds=3,
    )


def _per_fold(shown, name, metric):
    return np.array([m[metric] for m in shown["results"][name].fold_metrics])


# ---------------------------------------------------------------------
# One-step leaderboard: same rows for everyone
# ---------------------------------------------------------------------

class TestSameRows:
    @staticmethod
    def _assert_same_scores(shown):
        """The two last-value backends make the same forecast at every
        timestamp, so on the same rows they have the same error."""
        rows = {n: [len(a) for a in shown["results"][n].fold_actuals] for n in TWINS}
        for metric in ("mae", "rmse"):
            tabular, sequence = (_per_fold(shown, n, metric) for n in TWINS)
            assert sequence == pytest.approx(tabular, rel=1e-3), (
                f"one forecast, two {metric} values per fold; rows scored: {rows}"
            )

    @pytest.mark.xfail(
        strict=True, raises=AssertionError,
        reason="A sequence backend is scored on only the start of each test "
               "fold and a tabular backend on all of it.",
    )
    def test_identical_forecasts_get_identical_fold_scores(self, two_weeks):
        self._assert_same_scores(two_weeks[0])

    def test_control_one_step_horizon(self, one_step):
        self._assert_same_scores(one_step)


# ---------------------------------------------------------------------
# Published forecast: shared issue times
# ---------------------------------------------------------------------

class TestSharedIssueTimes:
    """Without a shared list of issue times the reference backend the app
    adds to every benchmark discards most of a tabular backend's scores."""

    @staticmethod
    def _assert_most_issue_times_are_scored(shown):
        # Origins without earlier errors to build a distribution from are
        # legitimately left out: the first few of the first fold.
        issued = {
            name: sum(len(times) for times, _ in result.horizon_folds)
            for name, result in shown["results"].items()
        }
        scored = {
            row["name"]: row["n_origins"] for row in shown["published"]["rows"]
            if row["name"] in issued
        }
        assert min(scored.values()) >= 0.75 * min(issued.values()), (
            f"forecasts issued {issued}, scored {scored}"
        )

    @staticmethod
    def _assert_days_scored_hold_scored_targets(shown, horizon):
        evaluation = shown["published"]["evaluation"]
        last_known = evaluation.scores[_LastValueTabular.label].origin_times
        slots = {
            t + step * pd.Timedelta(minutes=INTERVAL)
            for t in last_known for step in range(1, horizon + 1)
        }
        reported = shown["published"]["evaluation_days"]
        assert reported <= 1.25 * len(slots) / STEPS_PER_DAY, (
            f"{reported:.1f} days reported as scored; the scored targets "
            f"cover {len(slots) / STEPS_PER_DAY:.1f}"
        )

    @pytest.mark.xfail(
        strict=True, raises=AssertionError,
        reason="Tabular and sequence backends forecast from different issue "
               "times, and only the few they share are scored.",
    )
    def test_issue_times_are_shared_across_backends(self, six_weeks):
        self._assert_most_issue_times_are_scored(six_weeks)

    @pytest.mark.xfail(
        strict=True, raises=AssertionError,
        reason="The days reported as scored are the span from the first to "
               "the last scored forecast, including days without any.",
    )
    def test_days_scored_counts_days_that_were_scored(self, six_weeks):
        self._assert_days_scored_hold_scored_targets(six_weeks, 24)

    def test_control_folds_too_short_to_be_thinned(self, two_weeks):
        shown, _ = two_weeks
        self._assert_most_issue_times_are_scored(shown)
        self._assert_days_scored_hold_scored_targets(shown, 48)


# ---------------------------------------------------------------------
# Scaled errors: one scale per fold
# ---------------------------------------------------------------------

class TestOneScalePerFold:
    @staticmethod
    def _assert_one_scale(shown, names):
        """A scaled error is the fold's MAE over an error of the naive
        forecast on that fold's training data. The training data belongs to
        the fold, so MAE / scaled error is the same for every backend."""
        for metric in ("mase", "seasonal_mase"):
            scale = {
                n: _per_fold(shown, n, "mae") / _per_fold(shown, n, metric)
                for n in names
            }
            first = scale[names[0]]
            for name in names[1:]:
                assert scale[name] == pytest.approx(first, rel=0.01), (
                    f"{metric} divides by {name}: {scale[name].round(3)}, "
                    f"{names[0]}: {first.round(3)}"
                )

    @pytest.mark.xfail(
        strict=True, raises=AssertionError,
        reason="mase and seasonal_mase are scaled by the full training fold "
               "for a tabular backend and by its windows' labels for a "
               "sequence backend.",
    )
    def test_scale_does_not_depend_on_the_backend(self, two_weeks):
        self._assert_one_scale(two_weeks[0], list(TWINS))

    def test_control_backends_of_the_same_kind(self, two_weeks):
        self._assert_one_scale(
            two_weeks[0], [_LastValueSequence.label, "seasonal_naive", "dlinear"],
        )


# ---------------------------------------------------------------------
# Comparison with the production model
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
    TABLES = 60

    def __init__(self, days, horizon, n_models):
        self.horizon, self.n_models = horizon, n_models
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
        for seed in range(self.TABLES):
            evaluation, rows, winner = self.table(seed)
            verdict = H.compare_with_production(
                evaluation, rows, top=winner if best_of_all else "model_0",
                production="model_1",
            )["verdict"]
            alarms += verdict in ("better", "worse")
        return alarms / self.TABLES


class TestProductionComparison:
    """"Consistently" is documented as a 95 % interval that excludes zero,
    so equally good models may be told apart about one time in twenty. The
    limit leaves room for a four-week sample and for simulation noise."""

    LIMIT = 0.15

    @pytest.mark.xfail(
        strict=True, raises=AssertionError,
        reason="Issue days are resampled as independent although their "
               "forecasts cover the same targets, so the interval is too "
               "narrow and equal models are called consistently different.",
    )
    def test_equal_models_with_a_two_day_horizon(self):
        rate = _EquallyGoodModels(
            days=28, horizon=2 * STEPS_PER_DAY, n_models=2,
        ).false_alarm_rate(best_of_all=False)
        assert rate <= self.LIMIT, f"called consistently different in {rate:.0%}"

    @pytest.mark.xfail(
        strict=True, raises=AssertionError,
        reason="The best of many models is compared with the production "
               "model as if it had been picked before seeing the scores.",
    )
    def test_best_of_twelve_equal_models(self):
        rate = _EquallyGoodModels(
            days=28, horizon=6, n_models=12,
        ).false_alarm_rate(best_of_all=True)
        assert rate <= self.LIMIT, f"called consistently better in {rate:.0%}"

    def test_control_fixed_challenger_without_overlap(self):
        rate = _EquallyGoodModels(
            days=28, horizon=6, n_models=2,
        ).false_alarm_rate(best_of_all=False)
        assert rate <= self.LIMIT, f"called consistently different in {rate:.0%}"

    def test_control_a_better_model_is_still_recognised(self):
        """An interval that never excludes zero would pass the above."""
        models = _EquallyGoodModels(
            days=28, horizon=2 * STEPS_PER_DAY, n_models=12,
        )
        for seed in range(5):
            evaluation, rows, winner = models.table(seed, skill={"model_0": 0.3})
            assert winner == "model_0"
            verdict = H.compare_with_production(
                evaluation, rows, top=winner, production="model_1",
            )["verdict"]
            assert verdict == "better"


# ---------------------------------------------------------------------
# Only trained networks are scored
# ---------------------------------------------------------------------

class TestScoredFoldsWereTrained:
    @pytest.mark.xfail(
        strict=True, raises=AssertionError,
        reason="The validation split leaves the first fold no training "
               "windows, and the network is scored with its random initial "
               "weights.",
    )
    def test_every_scored_fold_has_a_trained_network(self, two_weeks):
        shown, network = two_weeks
        folds = shown["results"]["dlinear"].fold_metrics
        scored = sum("mae" in metrics for metrics in folds)
        trained = sum(network.fits_that_trained)
        assert scored <= trained, (
            f"{scored} folds count towards the average but only {trained} "
            f"trained; MAE per fold: {[round(m['mae'], 2) for m in folds]}"
        )

    def test_control_later_folds_train(self, two_weeks):
        _, network = two_weeks
        assert sum(network.fits_that_trained) >= 4
