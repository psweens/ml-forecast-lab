"""Hyperparameter tuning, and what the production fit shares with the benchmark (v2.59.0).

Each property below is one the project documents or that holds by
definition. The ones the app does not meet yet are marked ``xfail`` with
``strict=True``: the suite stays green while the behaviour is wrong and
fails as soon as it is right, so the marker is removed with the fix.

Tuning:

- the trial applied is the one with the lowest score of the study — the
  published-forecast score, or the ``production_metric`` the user set
  (docs/RANKING_NOTES.md: "tuning minimises the same score");
- a sequence backend is searched on the input layout the benchmark and the
  production retrain give it, and on the forecast it would publish;
- the default-versus-tuned holdout comparison uses rows the search never saw.

Production against benchmark:

- ``recency_half_life_days`` weights the production fit as it weights the
  benchmark fit;
- a benchmark leaves the forecast log of the model that is publishing alone;
- a channel that was constant over the past window does not distort the
  forecast of a backend with instance normalisation;
- ``log_transform`` leaves the level of the published forecast unchanged.

Except for the instance-normalisation checks, which train ``dlinear`` briefly,
the forecasters are small fixed rules: the outcome follows from the data and
from the pipeline, not from training noise.
"""
from __future__ import annotations

import asyncio
import gc
import importlib
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ml_forecast_lab.benchmark.runner import BenchmarkRunner
from ml_forecast_lab.config import AppConfig, ExperimentCfg
from ml_forecast_lab.covariates import CovariateResolver
from ml_forecast_lab.db import HistoryDB
from ml_forecast_lab.main import MLForecastLabApp
from ml_forecast_lab.models.base import ForecastModel
from ml_forecast_lab.models.registry import ModelRegistry
from ml_forecast_lab.models.seasonal_profile_backend import SeasonalProfileModel
from ml_forecast_lab.web.app import AppState, ExperimentStatus
from tests.synthetic import intermittent_demand as gen

INTERVAL = 30
STEPS_PER_DAY = 48
HORIZON = 24
# A Monday, 00:00 UTC. Every fetch is anchored here, never to the wall clock.
NOW = datetime(2026, 3, 16, tzinfo=timezone.utc)


# ---------------------------------------------------------------------
# Harness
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


def _capture_published(app) -> list:
    """The forecasts ``app`` publishes from here on, in the sensor's unit."""
    published = []

    async def _publish(exp_cfg, y_pred, **kw):
        published.append(np.asarray(y_pred, dtype=float))
        return True

    app._publish_forecast_sensors = _publish
    return published


def _require(condition, what: str) -> None:
    """A precondition of a check. Not an AssertionError, so a broken set-up
    can never be mistaken for the behaviour an ``xfail`` test describes."""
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
    ``high`` is three times the mean — worse than both on every score."""

    rule = "mean"

    @property
    def name(self):
        return "hourly_level"

    def fit(self, X, y, **kw):
        type(self).fits.append(dict(kw, y=np.asarray(y)))
        self._hour = list(kw["feature_names"]).index("hour_of_day")
        hours = X[:, self._hour].astype(int)
        stat = np.median if self.rule == "median" else np.mean
        factor = 3.0 if self.rule == "high" else 1.0
        self._level = np.zeros(24, dtype=np.float32)
        for h in np.unique(hours):
            self._level[h] = factor * stat(y[hours == h])
        self._is_fitted = True
        return {}

    def predict(self, X):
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


def _scored_fits(monkeypatch, backend) -> list:
    """The fits the benchmark runner asks of ``backend`` from here on: one
    per fold and trial, without the holdout refits that follow them."""
    fits = []
    run_single_model = BenchmarkRunner.run_single_model

    def _record(self, *args, **kw):
        before = len(backend.fits)
        out = run_single_model(self, *args, **kw)
        fits.extend(backend.fits[before:])
        return out

    monkeypatch.setattr(BenchmarkRunner, "run_single_model", _record)
    return fits


# ---------------------------------------------------------------------
# Tuning
# ---------------------------------------------------------------------

optuna = pytest.importorskip("optuna")


def _tune(app, monkeypatch, model, rules, n_trials=2):
    """Run the app's tuning over ``rules``; returns its result as the
    Tuning tab reads it, and the study that was searched. The seeded
    sampler tries both settings in its first two trials."""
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
    _require(
        {t.params["rule"] for t in result.trials if t.status == "completed"}
        == set(rules),
        "the search did not try every setting",
    )
    return result, studies[-1]


def _bursty_rows(days: int = 24) -> list:
    """Demand that is a small background most of the time, with events at
    habitual hours: its median and its mean by hour are far apart."""
    y, _ = gen.slot_truth(NOW - timedelta(days=days), days, seed=0)
    return _reading_rows(y)


class TestAppliedTrial:
    """The setting offered for "Apply Tuned Params" is the best the search
    found, by the score the search and the leaderboard use."""

    @staticmethod
    def _run(tmp_path, monkeypatch, **settings):
        exp = _experiment(models_enabled=["hourly_level"], **settings)
        app = _make_app(
            tmp_path, monkeypatch, exp, _bursty_rows(),
            {"hourly_level": _HourlyLevel},
        )
        return _tune(app, monkeypatch, "hourly_level", ["mean", "median"])

    @pytest.mark.xfail(
        strict=True, raises=AssertionError,
        reason="tuning applies the trial with the best average rank on one-step "
               "MAE, RMSE and MASE, not the trial with the lowest "
               "published-forecast score it searched on",
    )
    def test_automatic_metric_applies_the_best_published_forecast(
        self, tmp_path, monkeypatch,
    ):
        result, study = self._run(tmp_path, monkeypatch)
        scores = {t.params["rule"]: t.value for t in study.trials}
        _require(
            scores["mean"] < 0.97 * scores["median"],
            f"the published-forecast scores do not separate the settings: {scores}",
        )
        assert result.best_params["rule"] == "mean", (
            f"applied {result.best_params} with search scores {scores}"
        )

    @pytest.mark.parametrize("metric", [
        "mae",
        pytest.param("rmse", marks=pytest.mark.xfail(
            strict=True, raises=AssertionError,
            reason="tuning applies the trial with the best average rank on "
                   "one-step MAE, RMSE and MASE even when production_metric "
                   "is set to rmse",
        )),
    ])
    def test_configured_metric_decides(self, tmp_path, monkeypatch, metric):
        """``mae`` is the control: MAE and MASE order trials the same way,
        so their average rank happens to agree with it."""
        result, _ = self._run(
            tmp_path, monkeypatch, production_metric=metric, future_periods=6,
            days_history=14,
        )
        done = [t for t in result.trials if t.status == "completed"]
        applied = next(t for t in done if t.trial_id == result.best_trial_id)
        best = min(getattr(t, metric) for t in done)
        assert getattr(applied, metric) == pytest.approx(best), (
            f"production_metric is {metric}; the applied trial has "
            f"{getattr(applied, metric)} and the best has {best}"
        )


def _drifting_rows(days: int = 24) -> list:
    """A daily cycle under a slowly wandering level: the last value is the
    better guess one step ahead, the same time yesterday over a whole day."""
    rng = np.random.default_rng(3)
    idx = _grid(days)
    wander = np.zeros(len(idx))
    for i in range(1, len(idx)):
        wander[i] = 0.97 * wander[i - 1] + rng.normal(0, 0.15)
    cycle = 3.0 * np.sin(2 * np.pi * np.arange(len(idx)) / STEPS_PER_DAY)
    return _reading_rows(pd.Series(np.maximum(8 + cycle + wander, 0), index=idx))


class TestSequenceBackendSearch:
    @pytest.mark.xfail(
        strict=True, raises=AssertionError,
        reason="tuning trains a sequence backend on past-only windows while the "
               "benchmark and the production retrain extend them with the "
               "known future features",
    )
    def test_trials_see_the_windows_production_trains_on(self, tmp_path, monkeypatch):
        backend = _recording(_FromPastDay)
        exp = _experiment(
            models_enabled=["from_past_day"], production_model="from_past_day",
        )
        app = _make_app(
            tmp_path, monkeypatch, exp, _drifting_rows(), {"from_past_day": backend},
        )
        app._forecast_with_cached = app.load_config
        asyncio.run(app._retrain_and_cache(exp))
        _require(len(backend.fits) == 1, "the retrain did not fit once")
        production = backend.fits.pop()

        trials = _scored_fits(monkeypatch, backend)
        _tune(app, monkeypatch, "from_past_day", ["persist", "same_time_yesterday"])
        _require(len(trials) >= 3, "the trials did not fit")
        tuned = {(f["window"], bool(f.get("extended_window"))) for f in trials}
        assert tuned == {
            (production["window"], bool(production.get("extended_window")))
        }, "tuning and production train the backend on different windows"

    @pytest.mark.xfail(
        strict=True, raises=AssertionError,
        reason="tuning a sequence backend never obtains the published-forecast "
               "score and searches on the one-step error instead",
    )
    def test_search_prefers_the_better_published_forecast(self, tmp_path, monkeypatch):
        exp = _experiment(models_enabled=["from_past_day"])
        app = _make_app(
            tmp_path, monkeypatch, exp, _drifting_rows(),
            {"from_past_day": _FromPastDay},
        )
        _, study = _tune(
            app, monkeypatch, "from_past_day", ["persist", "same_time_yesterday"],
        )
        scores = {t.params["rule"]: t.value for t in study.trials}
        assert scores["same_time_yesterday"] < scores["persist"], (
            f"over the {HORIZON} published steps the same time yesterday is the "
            f"better forecast, but the search scored {scores}"
        )


class TestTuningHoldout:
    @pytest.mark.xfail(
        strict=True, raises=AssertionError,
        reason="tuning compares default and tuned parameters on the last 20 % of "
               "the rows, which the search had already scored its trials on",
    )
    def test_holdout_rows_are_new_to_the_search(self, tmp_path, monkeypatch):
        """A setting chosen because it did well on some rows looks better on
        those rows than on any others, so an improvement measured there is
        biased upwards even when the setting has no effect."""
        searched = set()
        run_single_model = BenchmarkRunner.run_single_model

        def _record(self, df, model, fold_indices, *args, **kw):
            for train_idx, test_idx in fold_indices:
                searched.update(df.index[train_idx])
                searched.update(df.index[test_idx])
            return run_single_model(self, df, model, fold_indices, *args, **kw)

        monkeypatch.setattr(BenchmarkRunner, "run_single_model", _record)
        exp = _experiment(
            models_enabled=["hourly_level"], production_metric="mae",
            days_history=14, future_periods=6,
        )
        app = _make_app(
            tmp_path, monkeypatch, exp, _bursty_rows(),
            {"hourly_level": _HourlyLevel},
        )
        result, _ = _tune(app, monkeypatch, "hourly_level", ["mean", "median"])
        holdout = {pd.Timestamp(t) for t in result.holdout_timestamps or []}
        _require(searched and holdout, "nothing was searched or held out")
        reused = holdout & searched
        assert not reused, (
            f"{len(reused)} of {len(holdout)} holdout rows were used by the search"
        )


# ---------------------------------------------------------------------
# Recency weighting
# ---------------------------------------------------------------------

HALF_LIFE_DAYS = 1


def _doubling(fit, days=HALF_LIFE_DAYS) -> float:
    """How much more the newest sample weighs than one ``days`` older."""
    w = fit.get("sample_weight")
    w = np.ones(len(fit["y"])) if w is None else np.asarray(w, dtype=float)
    _require(len(w) == len(fit["y"]), "weights and samples differ in number")
    back = days * STEPS_PER_DAY
    _require(len(w) > back, "too few samples to span a half-life")
    return float(w[-1] / w[-1 - back])


class TestRecencyWeighting:
    """DOCS.md: ``recency_half_life_days`` is "exponential recency weighting
    for training samples", to be set after a change of regime. A sample one
    half-life older than another therefore counts half as much — in the
    model that publishes as in the one the benchmark ranks."""

    BACKENDS = {"hourly_level": _HourlyLevel, "from_past_day": _FromPastDay}

    def _app(self, tmp_path, monkeypatch, name, **kw):
        backend = _recording(self.BACKENDS[name])
        exp = _experiment(
            models_enabled=[name], production_model=name, mode="production",
            days_history=14, future_periods=6, **kw,
        )
        app = _make_app(
            tmp_path, monkeypatch, exp, _drifting_rows(16), {name: backend},
        )
        app._forecast_with_cached = app.load_config
        return app, exp, backend

    @pytest.mark.xfail(
        strict=True, raises=AssertionError,
        reason="recency_half_life_days weights the benchmark's training samples "
               "but the production retrain fits with equal weights",
    )
    @pytest.mark.parametrize("name", sorted(BACKENDS))
    def test_production_fit_is_weighted(self, tmp_path, monkeypatch, name):
        app, exp, backend = self._app(
            tmp_path, monkeypatch, name, recency_half_life_days=HALF_LIFE_DAYS,
        )
        asyncio.run(app._retrain_and_cache(exp))
        _require(len(backend.fits) == 1, "the retrain did not fit once")
        assert _doubling(backend.fits[0]) == pytest.approx(2.0, rel=0.05)

    @pytest.mark.parametrize("name", sorted(BACKENDS))
    def test_benchmark_fit_is_weighted(self, tmp_path, monkeypatch, name):
        """Control: the rule the production fit is held to."""
        app, exp, backend = self._app(
            tmp_path, monkeypatch, name, recency_half_life_days=HALF_LIFE_DAYS,
        )
        folds = _scored_fits(monkeypatch, backend)
        asyncio.run(app._run_benchmark(exp))
        _require(len(folds) == exp.cv_folds, "one fit per fold expected")
        for fit in folds:
            assert _doubling(fit) == pytest.approx(2.0, rel=0.05)

    @pytest.mark.parametrize("name", sorted(BACKENDS))
    def test_no_weighting_by_default(self, tmp_path, monkeypatch, name):
        app, exp, backend = self._app(tmp_path, monkeypatch, name)
        asyncio.run(app._retrain_and_cache(exp))
        assert _doubling(backend.fits[0]) == pytest.approx(1.0)


# ---------------------------------------------------------------------
# A benchmark and the forecast log
# ---------------------------------------------------------------------

class _FixedRule(_HourlyLevel):
    """``_HourlyLevel`` under a name of its own and with a fixed rule."""

    def set_params(self, **kw):
        pass


def _named(label, rule):
    return type(label, (_FixedRule,), {"rule": rule, "name": label, "fits": []})


class TestBenchmarkKeepsTheProductionLog:
    """docs/RANKING_NOTES.md: the user decides which model publishes by
    promoting it, and "a later benchmark only informs that decision". The
    forecasts the promoted model has logged are the residuals behind its
    80 % band and its accuracy figures."""

    @staticmethod
    def _logged_after_benchmark(tmp_path, monkeypatch, rules):
        models = {name: _named(name, rule) for name, rule in rules}
        exp = _experiment(
            models_enabled=list(models), mode="production",
            production_model="promoted", days_history=14, future_periods=6,
        )
        app = _make_app(tmp_path, monkeypatch, exp, _bursty_rows(16), models)
        app.web_app.state.appstate.experiment_statuses[exp.name] = ExperimentStatus(
            name=exp.name, target_entity=exp.target_entity, mode="production",
            best_model="promoted", selected_model="promoted",
        )
        for hours in range(1, 11):
            issued = NOW - timedelta(hours=hours)
            targets = [
                issued + timedelta(minutes=INTERVAL * (k + 1)) for k in range(6)
            ]
            app.history_db.log_forecast(
                exp.name, issued.replace(tzinfo=None),
                [t.replace(tzinfo=None) for t in targets], [1.0] * 6,
                "promoted",
            )

        def _rows():
            cohorts = app.history_db.get_forecast_log_stats(exp.name)["cohorts"]
            return sum(c["rows"] for c in cohorts if c["model_name"] == "promoted")

        before = _rows()
        _require(before == 10 * 6, f"{before} rows logged")
        asyncio.run(app._run_benchmark(exp))
        result = app.web_app.state.appstate.benchmark_results[exp.name]
        _require(result.status == "completed", "the benchmark did not complete")
        _require(
            app._production_model_name(exp) == "promoted",
            "the promoted model no longer publishes",
        )
        return result.best_model_name, before, _rows()

    @pytest.mark.xfail(
        strict=True, raises=AssertionError,
        reason="a benchmark deletes the production model's logged forecasts as "
               "soon as another backend finishes first, even when the "
               "production model wins again",
    )
    def test_kept_when_the_promoted_model_wins_again(self, tmp_path, monkeypatch):
        best, before, after = self._logged_after_benchmark(
            tmp_path, monkeypatch, [("other", "high"), ("promoted", "mean")],
        )
        _require(best == "promoted", f"{best} topped the table")
        assert after == before

    @pytest.mark.xfail(
        strict=True, raises=AssertionError,
        reason="a benchmark that another backend tops deletes the logged "
               "forecasts of the promoted model, which goes on publishing",
    )
    def test_kept_when_another_model_tops_the_table(self, tmp_path, monkeypatch):
        best, before, after = self._logged_after_benchmark(
            tmp_path, monkeypatch, [("promoted", "high"), ("other", "mean")],
        )
        _require(best == "other", f"{best} topped the table")
        assert after == before

    def test_kept_when_the_promoted_model_leads_throughout(self, tmp_path, monkeypatch):
        """Control: evaluated first and never overtaken."""
        best, before, after = self._logged_after_benchmark(
            tmp_path, monkeypatch, [("promoted", "mean"), ("other", "high")],
        )
        _require(best == "promoted", f"{best} topped the table")
        assert after == before


# ---------------------------------------------------------------------
# Instance normalisation
# ---------------------------------------------------------------------

class TestChannelsConstantOverThePastWindow:
    """Backends with instance normalisation divide each input channel by its
    own standard deviation over the past window. A calendar flag, or the
    36-hour maximum of the target, can be constant there and different in the
    known-future block, where it then has almost nothing to be divided by.

    The load is one daily cycle plus noise, with no weekly pattern, and the
    forecast is issued as Sunday turns into Monday. Training is cut to 15
    epochs: the default 100 teach the model to mute the channels on values
    like those it was trained on, so the error then shows on some days and
    not on others."""

    NOISE = 0.1

    def _published_error(self, tmp_path, monkeypatch, unit, **model_params):
        """Mean distance of the published forecast from the noise-free
        cycle, whose amplitude is one, for a load recorded in ``unit``."""
        torch = pytest.importorskip("torch")
        # Small fits: more threads only add contention, and one is repeatable.
        torch.set_num_threads(1)
        dlinear = importlib.import_module("ml_forecast_lab.models.dlinear_backend")
        rng = np.random.default_rng(5)
        idx = _grid(14)
        cycle = 2 + np.sin(2 * np.pi * np.arange(len(idx)) / STEPS_PER_DAY)
        load = unit * (cycle + rng.normal(0, self.NOISE, len(idx)))
        exp = _experiment(
            models_enabled=["dlinear"], production_model="dlinear", mode="production",
            days_history=14, model_params={"dlinear": {"epochs": 15, **model_params}},
        )
        app = _make_app(
            tmp_path, monkeypatch, exp, _reading_rows(pd.Series(load, index=idx)),
            {"dlinear": dlinear.DLinearModel},
        )
        published = _capture_published(app)
        torch.manual_seed(0)
        np.random.seed(0)
        asyncio.run(app._retrain_and_cache(exp))
        _require(
            len(published) == 1 and len(published[0]) == HORIZON,
            "the retrain did not publish one full forecast",
        )
        return float(np.abs(published[0] / unit - cycle[:HORIZON]).mean())

    @pytest.mark.xfail(
        strict=True, raises=AssertionError,
        reason="instance normalisation divides a channel that was constant over "
               "the past window by almost zero, so its future values reach the "
               "model hundreds of standard units out and distort the forecast",
    )
    @pytest.mark.parametrize("unit", [1.0, 1000.0], ids=["kilowatts", "watts"])
    def test_forecast_from_the_end_of_a_weekend(self, tmp_path, monkeypatch, unit):
        error = self._published_error(tmp_path, monkeypatch, unit)
        assert error < 3 * self.NOISE, (
            f"the forecast is {error:.2f} from a cycle of amplitude 1"
        )

    def test_without_instance_normalisation(self, tmp_path, monkeypatch):
        """Control: the same data and training, one scale per channel."""
        error = self._published_error(tmp_path, monkeypatch, 1.0, use_revin=False)
        assert error < 3 * self.NOISE


# ---------------------------------------------------------------------
# Log transform
# ---------------------------------------------------------------------

class TestLogTransformLevel:
    """The published values are summed into the daily total and compared
    with measured ones, so their level has to be the target's mean level
    whether or not the model was fitted in log space."""

    DAYS = 42

    def _expected_and_rows(self):
        """Per-interval means of a daily profile, and readings that scatter
        around them by a constant factor whose mean is one."""
        rng = np.random.default_rng(11)
        idx = _grid(self.DAYS)
        slot = np.arange(len(idx)) % STEPS_PER_DAY
        mean = 300 + 200 * np.sin(2 * np.pi * (slot - 14) / STEPS_PER_DAY)
        sd = 0.8
        noise = rng.lognormal(-sd ** 2 / 2, sd, len(idx))
        return mean[:STEPS_PER_DAY], _reading_rows(pd.Series(mean * noise, index=idx))

    BACKENDS = {"hourly_level": _HourlyLevel, "seasonal_profile": SeasonalProfileModel}

    def _published_level(self, tmp_path, monkeypatch, backend, log_transform):
        expected, rows = self._expected_and_rows()
        exp = _experiment(
            models_enabled=[backend], production_model=backend, mode="production",
            days_history=self.DAYS, log_transform=log_transform,
            future_periods=STEPS_PER_DAY,
        )
        app = _make_app(
            tmp_path, monkeypatch, exp, rows, {backend: self.BACKENDS[backend]},
        )
        published = _capture_published(app)
        asyncio.run(app._retrain_and_cache(exp))
        _require(
            len(published) == 1 and len(published[0]) == STEPS_PER_DAY,
            "the retrain did not publish one full forecast",
        )
        return published[0].sum() / expected.sum()

    @pytest.mark.parametrize("backend", sorted(BACKENDS))
    def test_level_without_the_transform(self, tmp_path, monkeypatch, backend):
        """Control: the same readings, fitted in the sensor's own units."""
        level = self._published_level(tmp_path, monkeypatch, backend, False)
        assert level == pytest.approx(1.0, abs=0.15)

    @pytest.mark.xfail(
        strict=True, raises=AssertionError,
        reason="with log_transform the forecast is the exponential of a mean of "
               "logarithms, so published values and their daily total are low",
    )
    @pytest.mark.parametrize("backend", sorted(BACKENDS))
    def test_level_with_the_transform(self, tmp_path, monkeypatch, backend):
        level = self._published_level(tmp_path, monkeypatch, backend, True)
        assert level == pytest.approx(1.0, abs=0.15), (
            f"the published day totals {level:.0%} of the expected demand"
        )
