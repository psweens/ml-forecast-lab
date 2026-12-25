"""v2.62.0: what a tuning run searches on, which trial it applies, and what
its default-versus-tuned comparison is measured on.

Defects pinned (all live up to v2.61.0):

- The trial offered for "Apply Tuned Params" was the one with the best
  average rank on one-step MAE, RMSE and MASE, whatever the search had
  minimised, and the value the search minimised was stored nowhere. A trial
  the published forecast could not be scored for was ranked by a one-step
  error among trials ranked by CRPS.
- Tuning precomputed past-only windows for a sequence backend, so its trials
  and its comparison refits trained a model of another shape than the
  benchmark and the production retrain, and no trial had a full-horizon
  forecast to score.
- The comparison was measured on rows every trial had been scored on and was
  shown as a holdout.

``tests/unit/test_audit_tuning_and_parity.py`` states the three properties;
these tests pin what the fix stores, the rule for a history too short to
hold rows back, and the benchmark runner's shared fold windows.
"""
from __future__ import annotations

import asyncio
import gc
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ml_forecast_lab.benchmark.runner import BenchmarkRunner
from ml_forecast_lab.config import AppConfig, ExperimentCfg
from ml_forecast_lab.covariates import CovariateResolver
from ml_forecast_lab.db import HistoryDB
from ml_forecast_lab.features import compute_known_future_features
from ml_forecast_lab.main import MLForecastLabApp, _tuning_objective_label
from ml_forecast_lab.models.base import ForecastModel
from ml_forecast_lab.models.registry import ModelRegistry
from ml_forecast_lab.web.app import AppState
from tests.synthetic import intermittent_demand as gen

optuna = pytest.importorskip("optuna")

INTERVAL = 30
STEPS_PER_DAY = 48
HORIZON = 24
# A Monday, 00:00 UTC. Every fetch is anchored here, never to the wall clock.
NOW = datetime(2026, 3, 16, tzinfo=timezone.utc)


# ---------------------------------------------------------------------
# Harness (copied from test_audit_tuning_and_parity.py)
# ---------------------------------------------------------------------

class _StubHA:
    """History rows per entity; everything else Home Assistant is absent."""

    def __init__(self, rows_by_entity):
        self.rows_by_entity = rows_by_entity

    async def get_history(self, entity_id, start, end, include_attributes=False):
        s, e = pd.Timestamp(start), pd.Timestamp(end)
        s = s.tz_localize("UTC") if s.tzinfo is None else s
        e = e.tz_localize("UTC") if e.tzinfo is None else e
        return [
            r for r in self.rows_by_entity.get(entity_id, [])
            if s <= pd.Timestamp(r["last_changed"]) <= e
        ]

    async def get_state(self, entity_id, default=None, attribute=None):
        return default

    async def get_config(self):
        return {}


def _grid(days: int) -> pd.DatetimeIndex:
    end = pd.Timestamp(NOW)
    return pd.date_range(
        end - pd.Timedelta(days=days), end, freq=f"{INTERVAL}min",
        inclusive="left",
    )


def _reading_rows(values: pd.Series) -> list:
    """One reading per interval of a sensor that reports a level."""
    return [
        {"last_changed": ts.isoformat(), "state": f"{v:.5f}"}
        for ts, v in values.items()
    ]


def _experiment(**kw) -> ExperimentCfg:
    params = dict(
        name="load", target_entity="sensor.load", interval_minutes=INTERVAL,
        future_periods=HORIZON, days_history=21, target_is_nonnegative=True,
        cv_folds=2,
    )
    params.update(kw)
    return ExperimentCfg(**params)


def _make_app(tmp_path, monkeypatch, exp, rows, models):
    """The app with ``models`` (name -> class) registered, reading ``rows``
    from a stand-in Home Assistant whose clock says ``NOW``."""
    monkeypatch.setattr(
        MLForecastLabApp, "_cached_model_dir",
        staticmethod(lambda name: tmp_path / "models" / name),
    )
    app = MLForecastLabApp()
    app.history_db = HistoryDB(str(tmp_path / "history.db"))
    app.history_db.ensure_forecast_log_table()
    app.history_db.ensure_benchmark_table()
    app.ha_interface = _StubHA({exp.target_entity: rows})
    app.config = AppConfig(experiments=[exp])
    app.covariate_resolver = CovariateResolver(app.ha_interface, history_db=None)
    app.model_registry = ModelRegistry()
    for name, cls in models.items():
        app.model_registry.register(name, cls)
    app.web_app = SimpleNamespace(state=SimpleNamespace(appstate=AppState()))

    fetch = app._fetch_and_preprocess

    async def _fetch_at_now(exp_cfg, now=None, **kw):
        return await fetch(exp_cfg, now=now or NOW, **kw)

    async def _done(*args, **kw):
        return True

    app._fetch_and_preprocess = _fetch_at_now
    app.load_config = _done                 # the config is already loaded
    app._publish_lifecycle_sensor = _done   # posts to Home Assistant
    app._publish_forecast_sensors = _done   # posts to Home Assistant
    return app


def _require(condition, what: str) -> None:
    """A precondition of a check, kept apart from what the check asserts."""
    if not condition:
        raise RuntimeError(f"test set-up: {what}")


class _Rule(ForecastModel):
    """A backend with one tunable setting, ``rule``."""

    rule = None
    fits: list = []

    def get_params(self):
        return {"rule": self.rule}

    def set_params(self, **kw):
        if "rule" in kw:
            self.rule = kw["rule"]

    def save(self, path):
        pass

    def load(self, path):
        pass


class _HourlyLevel(_Rule):
    """Tabular: the ``mean`` or the ``median`` of the target by hour of day.
    ``median_next_step_only`` is the median with no forecast beyond the next
    interval: asked for one row at a time, as a recursive forecast asks, it
    answers NaN. ``broken`` cannot be fitted."""

    rule = "mean"

    @property
    def name(self):
        return "hourly_level"

    def fit(self, X, y, **kw):
        if self.rule == "broken":
            raise ValueError("this setting cannot be fitted")
        type(self).fits.append(dict(kw, y=np.asarray(y)))
        self._hour = list(kw["feature_names"]).index("hour_of_day")
        hours = X[:, self._hour].astype(int)
        stat = np.mean if self.rule == "mean" else np.median
        self._level = np.zeros(24, dtype=np.float32)
        for h in np.unique(hours):
            self._level[h] = stat(y[hours == h])
        self._is_fitted = True
        return {}

    def predict(self, X):
        if self.rule == "median_next_step_only" and len(X) == 1:
            return np.full(1, np.nan, dtype=np.float32)
        return self._level[X[:, self._hour].astype(int)]


class _FromPastDay(_Rule):
    """Sequence: every step repeats the last value (``persist``) or the
    value at the same time a day earlier (``same_time_yesterday``)."""

    rule = "persist"

    @property
    def name(self):
        return "from_past_day"

    @property
    def is_neural(self):
        return True

    def fit(self, X, y, **kw):
        seq = kw.get("sequence_data")
        _require(seq is not None, "a sequence backend got no windows")
        type(self).fits.append(dict(kw, y=np.asarray(y), window=seq.shape[1:]))
        self._past = int(kw.get("past_window_size") or seq.shape[1])
        self._steps = np.asarray(y).shape[1]
        self._is_fitted = True
        return {}

    def predict_sequence(self, X):
        past = X[:, :self._past, 0]
        if self.rule == "persist":
            return np.repeat(past[:, -1:], self._steps, axis=1)
        return past[:, -STEPS_PER_DAY:][:, :self._steps]

    def predict(self, X):
        raise RuntimeError("a sequence backend is asked for windows, not rows")


def _recording(cls):
    """A subclass with its own record of the fits it received."""
    return type(cls.__name__, (cls,), {"fits": []})


def _tune(app, monkeypatch, model, rules, n_trials=2):
    """Run the app's tuning over ``rules``; returns its result as the
    Tuning tab reads it, and the study that was searched. The seeded
    sampler tries both of two settings in its first two trials."""
    studies = []
    create = optuna.create_study

    def _capture(*args, **kw):
        studies.append(create(*args, **kw))
        return studies[-1]

    monkeypatch.setattr(optuna, "create_study", _capture)
    schema = {"rule": {"type": "select", "options": list(rules), "default": rules[0]}}
    exp = app.config.experiments[0]
    # Tuning collects garbage after every trial. Leaving the imported
    # libraries out of those collections halves the time this takes.
    gc.freeze()
    try:
        asyncio.run(app._run_tuning(
            exp.name, model, n_trials=n_trials, strategy="random", param_schema=schema,
        ))
    finally:
        gc.unfreeze()
    result = app.web_app.state.appstate.tuning_results[exp.name]
    _require(result.status == "completed", "tuning did not complete")
    return result, studies[-1]


def _bursty_rows(days: int = 24) -> list:
    """Demand that is a small background most of the time, with events at
    habitual hours: its median and its mean by hour are far apart."""
    y, _ = gen.slot_truth(NOW - timedelta(days=days), days, seed=0)
    return _reading_rows(y)


def _drifting_rows(days: int = 24) -> list:
    """A daily cycle under a slowly wandering level."""
    rng = np.random.default_rng(3)
    idx = _grid(days)
    wander = np.zeros(len(idx))
    for i in range(1, len(idx)):
        wander[i] = 0.97 * wander[i - 1] + rng.normal(0, 0.15)
    cycle = 3.0 * np.sin(2 * np.pi * np.arange(len(idx)) / STEPS_PER_DAY)
    return _reading_rows(pd.Series(np.maximum(8 + cycle + wander, 0), index=idx))


def _searched_calls(monkeypatch) -> list:
    """Every call the tuning run makes to the benchmark runner from here
    on: the frame, the folds and the keyword arguments."""
    calls = []
    run_single_model = BenchmarkRunner.run_single_model

    def _record(self, df, model, fold_indices, *args, **kw):
        calls.append(dict(kw, df=df, folds=fold_indices))
        return run_single_model(self, df, model, fold_indices, *args, **kw)

    monkeypatch.setattr(BenchmarkRunner, "run_single_model", _record)
    return calls


def _tabular_app(tmp_path, monkeypatch, backend=_HourlyLevel, **settings):
    exp = _experiment(models_enabled=["hourly_level"], **settings)
    return _make_app(
        tmp_path, monkeypatch, exp, _bursty_rows(), {"hourly_level": backend},
    )


def _sequence_app(tmp_path, monkeypatch, backend=_FromPastDay, **settings):
    exp = _experiment(models_enabled=["from_past_day"], **settings)
    return _make_app(
        tmp_path, monkeypatch, exp, _drifting_rows(), {"from_past_day": backend},
    )


# ---------------------------------------------------------------------
# The score of the study and the applied trial
# ---------------------------------------------------------------------

class TestSearchScore:
    def test_every_trial_stores_the_value_the_search_minimised(
        self, tmp_path, monkeypatch,
    ):
        app = _tabular_app(tmp_path, monkeypatch)
        result, study = _tune(app, monkeypatch, "hourly_level", ["mean", "median"])
        searched = {t.number: t.value for t in study.trials}
        assert {t.trial_id: t.objective for t in result.trials} == searched
        best = min(searched, key=searched.get)
        assert result.best_trial_id == best
        assert result.best_score == searched[best]
        assert result.best_params == study.trials[best].params

    def test_automatic_metric_is_stored_as_the_published_forecast(
        self, tmp_path, monkeypatch,
    ):
        app = _tabular_app(tmp_path, monkeypatch)
        result, _ = _tune(app, monkeypatch, "hourly_level", ["mean", "median"])
        assert (result.objective_basis, result.objective_metric) == (
            "published_forecast", "crps",
        )
        assert result.objective_label == "CRPS on the published forecast"
        assert result.objective_fallback is False

    def test_configured_metric_is_stored_as_the_one_step_error(
        self, tmp_path, monkeypatch,
    ):
        app = _tabular_app(
            tmp_path, monkeypatch, production_metric="rmse", future_periods=6,
            days_history=14,
        )
        result, _ = _tune(app, monkeypatch, "hourly_level", ["mean", "median"])
        assert (result.objective_basis, result.objective_metric) == (
            "one_step", "rmse",
        )
        assert result.objective_label == "RMSE, one step ahead"
        for t in result.trials:
            assert t.objective == pytest.approx(t.rmse, abs=1e-6)

    def test_default_parameters_are_scored_like_a_trial(self, tmp_path, monkeypatch):
        """The default run and the trial with the default setting fit the
        same rule on the same rows, so they score the same."""
        app = _tabular_app(tmp_path, monkeypatch)
        result, _ = _tune(app, monkeypatch, "hourly_level", ["median", "mean"])
        same = next(t for t in result.trials if t.params["rule"] == "median")
        assert result.default_objective == pytest.approx(same.objective)

    def test_best_score_is_not_replaced_by_the_comparison(self, tmp_path, monkeypatch):
        app = _tabular_app(tmp_path, monkeypatch)
        result, _ = _tune(app, monkeypatch, "hourly_level", ["mean", "median"])
        _require(result.tuned_mae is not None, "no comparison was made")
        applied = next(t for t in result.trials if t.trial_id == result.best_trial_id)
        assert result.best_score == applied.objective
        assert result.best_score != pytest.approx(result.tuned_mae)

    def test_trial_without_a_published_forecast_is_not_ranked_on_another_score(
        self, tmp_path, monkeypatch,
    ):
        """The median has the lower one-step error of the two settings on
        this demand. A median that cannot forecast past the next interval
        has no published forecast to score, so it has no value and the
        mean is applied — it is not put ahead on its one-step error."""
        app = _tabular_app(tmp_path, monkeypatch)
        result, study = _tune(
            app, monkeypatch, "hourly_level", ["mean", "median_next_step_only"],
        )
        by_rule = {t.params["rule"]: t for t in result.trials}
        _require(set(by_rule) == {"mean", "median_next_step_only"},
                 "the search did not try both settings")
        unscored = by_rule["median_next_step_only"]
        _require(unscored.mae < by_rule["mean"].mae,
                 "the median is not better one step ahead")
        assert unscored.objective is None
        assert result.objective_basis == "published_forecast"
        assert result.best_params == {"rule": "mean"}
        assert {t.params["rule"]: t.value for t in study.trials}[
            "median_next_step_only"
        ] == float("inf")

    def test_setting_that_cannot_be_fitted_has_no_value(self, tmp_path, monkeypatch):
        app = _tabular_app(tmp_path, monkeypatch)
        result, _ = _tune(app, monkeypatch, "hourly_level", ["mean", "broken"])
        by_rule = {t.params["rule"]: t for t in result.trials}
        _require(set(by_rule) == {"mean", "broken"},
                 "the search did not try both settings")
        assert by_rule["broken"].objective is None
        assert result.best_params == {"rule": "mean"}

    def test_no_scored_trial_means_nothing_to_apply(self, tmp_path, monkeypatch):
        app = _tabular_app(tmp_path, monkeypatch)
        result, _ = _tune(app, monkeypatch, "hourly_level", ["broken"], n_trials=1)
        assert [t.objective for t in result.trials] == [None]
        assert result.default_objective is None
        assert result.best_params is None and result.best_trial_id is None
        assert result.best_score is None
        assert result.holdout_timestamps is None

    @pytest.mark.parametrize("basis, metric, label", [
        ("published_forecast", "crps", "CRPS on the published forecast"),
        ("one_step", "seasonal_mase", "Seasonal MASE, one step ahead"),
        ("one_step", "peak_weighted_mae", "Peak-weighted MAE, one step ahead"),
        ("one_step", "some_new_metric", "some new metric, one step ahead"),
    ])
    def test_label(self, basis, metric, label):
        assert _tuning_objective_label(basis, metric) == label


# ---------------------------------------------------------------------
# Sequence backends
# ---------------------------------------------------------------------

class TestSequenceBackend:
    def test_search_score_is_the_published_forecast(self, tmp_path, monkeypatch):
        app = _sequence_app(tmp_path, monkeypatch)
        result, study = _tune(
            app, monkeypatch, "from_past_day", ["persist", "same_time_yesterday"],
        )
        assert result.objective_basis == "published_forecast"
        assert all(np.isfinite(t.value) for t in study.trials)

    def test_fold_windows_are_built_once_and_shared_by_every_trial(
        self, tmp_path, monkeypatch,
    ):
        backend = _recording(_FromPastDay)
        app = _sequence_app(tmp_path, monkeypatch, backend=backend)
        calls = _searched_calls(monkeypatch)
        fits_before = []
        run = BenchmarkRunner.run_single_model

        def _mark(self, *args, **kw):
            out = run(self, *args, **kw)
            fits_before.append(len(backend.fits))
            return out

        monkeypatch.setattr(BenchmarkRunner, "run_single_model", _mark)
        _tune(app, monkeypatch, "from_past_day", ["persist", "same_time_yesterday"])
        searched = backend.fits[:fits_before[-1]]
        _require(len(searched) == 3, "a default run and two trials were expected")
        first = searched[0]
        assert first["extended_window"] is True
        assert first["window"][0] == first["past_window_size"] + HORIZON
        for fit in searched[1:]:
            assert fit["sequence_data"] is first["sequence_data"]
            assert fit["extended_window"] is True
            assert fit["past_window_size"] == first["past_window_size"]
            assert fit["channel_names"] == first["channel_names"]
            np.testing.assert_array_equal(
                fit["window_step_index"], first["window_step_index"],
            )
        # One store of fold windows for the whole study.
        stores = {id(c["precomputed_sequences"]) for c in calls}
        assert len(stores) == 1 and calls[0]["precomputed_sequences"]

    def test_comparison_refits_train_on_the_retrain_windows(
        self, tmp_path, monkeypatch,
    ):
        """The two refits behind the comparison are fitted as the
        production retrain fits: same window layout, same known-future
        columns."""
        backend = _recording(_FromPastDay)
        app = _sequence_app(
            tmp_path, monkeypatch, backend=backend, production_model="from_past_day",
        )
        app._forecast_with_cached = app.load_config
        asyncio.run(app._retrain_and_cache(app.config.experiments[0]))
        _require(len(backend.fits) == 1, "the retrain did not fit once")
        production = backend.fits.pop()

        result, _ = _tune(
            app, monkeypatch, "from_past_day", ["persist", "same_time_yesterday"],
        )
        refits = backend.fits[-2:]
        _require(len(backend.fits) == 5, "three searched fits and two refits were expected")
        for fit in refits:
            assert fit["window"] == production["window"]
            assert fit["extended_window"] is True
            assert fit["past_window_size"] == production["past_window_size"]
            assert fit["future_feature_cols"] == production["future_feature_cols"]
            assert fit["channel_names"] == production["channel_names"]
        # Refitted on the rows before the comparison rows, not on all rows.
        assert len(refits[0]["y"]) < len(production["y"])
        assert result.comparison_scope == "held_out"

    def test_comparison_is_one_step_ahead_and_has_no_nan(self, tmp_path, monkeypatch):
        """A test window carries the known-future block, so the last
        ``future_periods - 1`` rows have no one-step prediction. The chart
        continues there with the last window's later steps; the MAE is the
        one-step error on the rows that have one."""
        app = _sequence_app(tmp_path, monkeypatch)
        result, _ = _tune(
            app, monkeypatch, "from_past_day", ["persist", "same_time_yesterday"],
        )
        _require(result.best_params == {"rule": "same_time_yesterday"},
                 "the daily rule was expected to win over the horizon")
        json.dumps(result.model_dump(), allow_nan=False)
        actual = np.array(result.holdout_actuals, dtype=float)
        tuned = np.array(result.holdout_tuned, dtype=float)
        assert len(actual) == len(tuned) == len(result.holdout_timestamps)
        assert np.isfinite(tuned).all()
        one_step_rows = len(actual) - (HORIZON - 1)
        # The applied rule repeats the value a day earlier; one step ahead
        # that is the actual of 48 rows before.
        ts = pd.to_datetime(result.holdout_timestamps, utc=True)
        rows = _drifting_rows()
        history = pd.Series(
            [float(r["state"]) for r in rows],
            index=pd.to_datetime([r["last_changed"] for r in rows], utc=True),
        )
        a_day_before = history.reindex(ts - pd.Timedelta(days=1)).to_numpy()
        _require(np.isfinite(a_day_before).all(), "no reading a day earlier")
        np.testing.assert_allclose(
            tuned[:one_step_rows], a_day_before[:one_step_rows], atol=1e-4,
        )
        expected = float(np.mean(np.abs(
            actual[:one_step_rows] - a_day_before[:one_step_rows]
        )))
        assert result.tuned_mae == pytest.approx(expected, abs=1e-4)


# ---------------------------------------------------------------------
# The rows of the search and of the comparison
# ---------------------------------------------------------------------

class TestComparisonRows:
    def test_search_ends_where_the_comparison_begins(self, tmp_path, monkeypatch):
        app = _sequence_app(tmp_path, monkeypatch)
        calls = _searched_calls(monkeypatch)
        result, _ = _tune(
            app, monkeypatch, "from_past_day", ["persist", "same_time_yesterday"],
        )
        assert result.comparison_scope == "held_out"
        first_compared = pd.Timestamp(min(result.holdout_timestamps))
        search_end = pd.Timestamp(result.search_end)
        assert search_end < first_compared
        _require(len(calls) == 3, "a default run and two trials were expected")
        for call in calls:
            # Neither the supervised rows nor the grid the windows are cut
            # from reaches into the comparison rows.
            assert call["df"].index[-1] == search_end
            assert call["window_frame"].index[-1] <= search_end
            assert call["window_label_mask"].index[-1] <= search_end
        # A fifth of the rows, the most recent ones.
        n_search = len(calls[0]["df"])
        n_held = len(result.holdout_timestamps)
        assert n_search == int((n_search + n_held) * 0.8)

    def test_short_history_is_searched_whole_and_the_comparison_says_in_sample(
        self, tmp_path, monkeypatch,
    ):
        """Five days leave 144 rows after warm-up. Their second half holds
        issue times with enough earlier forecasts to score a 24-step
        forecast; the second half of the first 80 % does not. The search
        keeps its score and gives up the held-back rows."""
        app = _tabular_app(tmp_path, monkeypatch, days_history=5)
        calls = _searched_calls(monkeypatch)
        result, _ = _tune(app, monkeypatch, "hourly_level", ["mean", "median"])
        assert result.objective_basis == "published_forecast"
        assert result.objective_fallback is False
        assert result.comparison_scope == "in_sample"
        searched = set()
        for call in calls[-2:]:  # the two trials
            for train_idx, test_idx in call["folds"]:
                searched.update(call["df"].index[train_idx])
                searched.update(call["df"].index[test_idx])
        compared = {pd.Timestamp(t) for t in result.holdout_timestamps}
        _require(compared, "no comparison was made")
        assert compared <= searched
        assert pd.Timestamp(result.search_end) == max(compared)
        # One default run on the first 80 %, one on all rows, two trials.
        assert [len(c["df"]) for c in calls] == [115, 144, 144, 144]

    def test_history_too_short_either_way_keeps_the_rows_held_back(
        self, tmp_path, monkeypatch,
    ):
        """Four days cannot score a published forecast on all rows either,
        so nothing is gained by searching them all: the rows stay held
        back and the result says the search fell back to the one-step
        metric."""
        app = _tabular_app(tmp_path, monkeypatch, days_history=4)
        calls = _searched_calls(monkeypatch)
        result, _ = _tune(app, monkeypatch, "hourly_level", ["mean", "median"])
        assert result.comparison_scope == "held_out"
        assert result.objective_basis == "one_step"
        assert result.objective_metric == "seasonal_mase"
        assert result.objective_fallback is True
        assert pd.Timestamp(result.search_end) < pd.Timestamp(
            min(result.holdout_timestamps)
        )
        # The trials search the first 80 %.
        assert {len(c["df"]) for c in calls[-2:]} == {len(calls[0]["df"])}

    def test_configured_one_step_metric_never_gives_up_the_held_back_rows(
        self, tmp_path, monkeypatch,
    ):
        app = _tabular_app(
            tmp_path, monkeypatch, days_history=5, production_metric="mae",
        )
        result, _ = _tune(app, monkeypatch, "hourly_level", ["mean", "median"])
        assert result.comparison_scope == "held_out"
        assert result.objective_fallback is False


# ---------------------------------------------------------------------
# The runner's shared fold windows
# ---------------------------------------------------------------------

class _Windows(ForecastModel):
    """A sequence backend that records what ``fit`` received."""

    def __init__(self):
        super().__init__()
        self.fit_kwargs = None
        self.y = None

    @property
    def name(self):
        return "windows"

    @property
    def is_neural(self):
        return True

    def fit(self, X, y, **kw):
        self.fit_kwargs, self.y = kw, np.asarray(y)
        self._steps = self.y.shape[1]
        self._is_fitted = True
        return {}

    def predict_sequence(self, X):
        return np.zeros((len(X), self._steps), dtype=np.float32)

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


class TestSharedFoldWindows:
    """``run_single_model(precomputed_sequences=store)`` builds a fold's
    training windows on the first call and reuses them afterwards; the
    reusing call fits on exactly what the building call fitted on."""

    HORIZON = 12

    def _inputs(self):
        idx = pd.date_range("2026-03-01", periods=400, freq="30min", tz="UTC")
        rng = np.random.default_rng(0)
        window_frame = pd.DataFrame({
            "target": rng.gamma(2.0, 1.0, len(idx)).astype(np.float32),
            "hour_of_day": idx.hour.astype(np.float32),
            "outdoor": rng.normal(10, 2, len(idx)).astype(np.float32),
        }, index=idx)
        # A stretch of unmeasured labels inside the training fold: windows
        # whose horizon reaches into it are dropped, so the per-window
        # recency weights are not simply the tail of the per-row ones.
        label_mask = pd.Series(True, index=idx)
        label_mask.iloc[90:96] = False
        supervised = window_frame[label_mask.to_numpy()]
        future = compute_known_future_features(idx, add_temporal=True)
        cfg = {
            "name": "t", "cv_strategy": "walk_forward", "cv_folds": 1,
            "production_metric": "mae", "metrics": ["mae"],
            "future_periods": self.HORIZON, "interval_minutes": 30,
            "recency_half_life_days": 1.0,
        }

        def feature_builder(df, config, purpose="train"):
            return df.drop(columns=["target"]).to_numpy(dtype=np.float32)

        runner = BenchmarkRunner(cfg, feature_builder)
        folds = runner._prepare_train_test_splits(supervised)
        kwargs = dict(
            future_features_df=future, window_frame=window_frame,
            window_label_mask=label_mask,
        )
        return runner, supervised, folds, kwargs

    def test_reusing_call_fits_on_what_the_building_call_fitted_on(self):
        runner, frame, folds, kwargs = self._inputs()
        store = {}
        built, reused = _Windows(), _Windows()
        first = runner.run_single_model(
            frame, built, folds, precomputed_sequences=store, **kwargs,
        )
        _require(set(store) == {0}, "the fold's windows were not stored")
        second = runner.run_single_model(
            frame, reused, folds, precomputed_sequences=store, **kwargs,
        )
        a, b = built.fit_kwargs, reused.fit_kwargs
        assert b["sequence_data"] is a["sequence_data"]
        assert a["extended_window"] is True and b["extended_window"] is True
        assert b["past_window_size"] == a["past_window_size"]
        assert a["sequence_data"].shape[1] == a["past_window_size"] + self.HORIZON
        assert b["channel_names"] == a["channel_names"]
        np.testing.assert_array_equal(b["window_step_index"], a["window_step_index"])
        np.testing.assert_array_equal(b["sample_weight"], a["sample_weight"])
        np.testing.assert_array_equal(reused.y, built.y)
        _require(len(a["sample_weight"]) == len(built.y), "one weight per window")
        # Windows were dropped at the label gap, so the weights are placed
        # per window, not taken from the tail.
        tail = np.exp(np.log(2) / 48 * np.arange(len(folds[0][0])))
        tail = (tail / tail.sum() * len(tail))[-len(built.y):]
        assert not np.allclose(a["sample_weight"], tail)
        assert second.metrics == first.metrics
        assert len(second.horizon_folds) == len(first.horizon_folds) == 1

        # The benchmark passes no store. It fits on equal windows and
        # scores the same: sharing changes where the windows come from,
        # not what they are.
        plain = _Windows()
        without = runner.run_single_model(frame, plain, folds, **kwargs)
        c = plain.fit_kwargs
        assert c["sequence_data"] is not a["sequence_data"]
        np.testing.assert_array_equal(c["sequence_data"], a["sequence_data"])
        np.testing.assert_array_equal(c["sample_weight"], a["sample_weight"])
        np.testing.assert_array_equal(plain.y, built.y)
        assert set(c) == set(a) == set(b)
        assert without.metrics == first.metrics
