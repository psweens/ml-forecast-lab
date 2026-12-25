"""v2.62.0: backends that read the target from before their input window get
it from the live grid, and the seasonal period is one day at any interval.

Defects pinned (all live up to v2.61.0):
- ``seasonal_naive``, ``daily_profile``, ``arima``, ``ets``, ``theta``,
  ``chronos_bolt`` and ``ttm`` joined the series tail stored at fit time to
  each inference window as though the two were contiguous. Hours after a
  retrain, or deep into a benchmark fold, they are not.
- The seasonal period was 48 steps at every ``interval_minutes``.
- ``arima``, ``ets`` and ``theta`` did not record where the past block of an
  extended window ends, and a saved copy could not say so either.

``tests/unit/test_audit_baselines.py`` drives the same fixes through the
benchmark and the live forecast; these tests pin the pieces on their own.
"""
from __future__ import annotations

import pickle
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ml_forecast_lab.features import grid_step_index
from ml_forecast_lab.main import _apply_seasonal_period
from ml_forecast_lab.models.base import (
    history_before_windows,
    predict_sequence_with_context,
)
from ml_forecast_lab.models.daily_profile_backend import DailyProfileModel
from ml_forecast_lab.models.seasonal_naive_backend import SeasonalNaiveModel


def _grid(n=200, freq="30min"):
    idx = pd.date_range("2026-10-01", periods=n, freq=freq)
    return pd.Series(np.arange(n, dtype=np.float32), index=idx)


class TestHistoryBeforeWindows:
    def test_values_directly_before_each_window(self):
        history = _grid()
        # Windows cut from a slice of the grid that starts at row 100.
        steps = grid_step_index(history.index[100:], [0, 5, 40])
        before = history_before_windows(history, steps, 8)
        assert [b.tolist() for b in before] == [
            list(range(92, 100)), list(range(97, 105)), list(range(132, 140)),
        ]

    def test_a_window_near_the_start_gets_what_there_is(self):
        history = _grid()
        before = history_before_windows(history, grid_step_index(history.index, [0, 3]), 8)
        assert before[0].tolist() == [] and before[1].tolist() == [0.0, 1.0, 2.0]

    def test_a_punctured_grid_is_refused(self):
        history = _grid().drop(_grid().index[50])
        steps = grid_step_index(_grid().index, [60])
        assert history_before_windows(history, steps, 8) is None

    @pytest.mark.parametrize("history", [
        None, pd.Series([1.0, 2.0, 3.0]),
    ])
    def test_no_datetime_grid_means_no_history(self, history):
        assert history_before_windows(history, np.array([1]), 8) is None


class _Recorder:
    """A backend that declares how much history it reads and records it."""
    history_before_window = 4

    def predict_sequence(self, X, **kwargs):
        self.kwargs = kwargs
        return np.zeros((len(X), 1), dtype=np.float32)


class TestPredictSequenceWithContext:
    def test_declaring_backend_receives_the_history(self):
        history, model = _grid(), _Recorder()
        X = np.zeros((2, 6, 1), dtype=np.float32)
        predict_sequence_with_context(
            model, X, grid_step_index(history.index, [10, 20]), history=history)
        assert [b.tolist() for b in model.kwargs["history_before"]] == [
            [6.0, 7.0, 8.0, 9.0], [16.0, 17.0, 18.0, 19.0]]

    def test_backend_without_the_declaration_keeps_the_bare_call(self):
        class _Plain:
            def predict_sequence(self, X):
                return np.zeros((len(X), 1), dtype=np.float32)

        history = _grid()
        out = predict_sequence_with_context(
            _Plain(), np.zeros((1, 6, 1), dtype=np.float32),
            grid_step_index(history.index, [10]), history=history)
        assert out.shape == (1, 1)

    def test_without_history_the_backend_is_called_as_before(self):
        model = _Recorder()
        predict_sequence_with_context(model, np.zeros((1, 6, 1), dtype=np.float32))
        assert model.kwargs == {}


@pytest.mark.parametrize("cls", [SeasonalNaiveModel, DailyProfileModel])
class TestLookBackBeyondTheWindow:
    """A period of 16 steps with a window of 8: the value one period back
    lies before the window."""

    PERIOD, WINDOW, HORIZON = 16, 8, 16

    def _fitted(self, cls):
        model = cls(seasonal_period=self.PERIOD)
        # Fitted long ago: its stored tail is a run of 99s.
        model.fit(np.zeros((40, self.WINDOW), dtype=np.float32),
                  np.full((40, self.HORIZON), 99.0, dtype=np.float32))
        return model

    def _series(self):
        return np.tile(np.arange(self.PERIOD, dtype=np.float32) + 1.0, 6)

    def test_reads_the_grid_before_the_window(self, cls):
        series = self._series()
        end = 5 * self.PERIOD
        window = series[end - self.WINDOW:end].reshape(1, self.WINDOW, 1)
        before = [series[:end - self.WINDOW]]
        out = self._fitted(cls).predict_sequence(window, history_before=before)[0]
        np.testing.assert_allclose(out, series[end:end + self.HORIZON], rtol=1e-5)

    def test_without_it_the_stored_tail_is_used(self, cls):
        series = self._series()
        end = 5 * self.PERIOD
        window = series[end - self.WINDOW:end].reshape(1, self.WINDOW, 1)
        out = self._fitted(cls).predict_sequence(window)[0]
        # The first half period comes from the tail stored at fit time.
        assert np.allclose(out[:self.PERIOD - self.WINDOW], 99.0)


class TestSeasonalPeriodIsOneDay:
    @staticmethod
    def _exp(interval, **model_params):
        return SimpleNamespace(interval_minutes=interval, model_params=model_params)

    @pytest.mark.parametrize("interval,steps", [(5, 288), (15, 96), (30, 48), (60, 24), (1440, 1)])
    def test_one_day_in_steps_of_the_interval(self, interval, steps):
        model = SeasonalNaiveModel()
        _apply_seasonal_period(model, self._exp(interval))
        assert model.seasonal_period == steps

    def test_a_period_in_model_params_wins(self):
        model = SeasonalNaiveModel()
        _apply_seasonal_period(
            model, self._exp(60, seasonal_naive={"seasonal_period": 168}))
        assert model.seasonal_period == 168

    def test_a_period_on_the_models_page_wins_and_model_params_over_it(self):
        config = SimpleNamespace(model_overrides={"seasonal_naive": {"seasonal_period": 72}})
        model = SeasonalNaiveModel()
        _apply_seasonal_period(model, self._exp(60), config)
        assert model.seasonal_period == 72
        _apply_seasonal_period(
            model, self._exp(60, seasonal_naive={"seasonal_period": 168}), config)
        assert model.seasonal_period == 168

    @pytest.mark.parametrize("blank", [0, None, ""])
    def test_zero_or_blank_means_one_day(self, blank):
        model = SeasonalNaiveModel()
        _apply_seasonal_period(
            model, self._exp(15, seasonal_naive={"seasonal_period": blank}))
        assert model.seasonal_period == 96

    def test_a_backend_without_a_period_is_left_alone(self):
        model = SimpleNamespace(name="lightgbm")
        _apply_seasonal_period(model, self._exp(15))
        assert not hasattr(model, "seasonal_period")


class TestClassicalBackendsBoundTheFittedSeason:
    """A classical backend refits on every window, and the cost of a
    seasonal fit grows steeply with the season: the automatic day is fitted
    as a season only up to 96 steps."""

    statsforecast_backend = pytest.importorskip(
        "ml_forecast_lab.models.statsforecast_backend")

    @staticmethod
    def _exp(interval, **model_params):
        return SimpleNamespace(interval_minutes=interval, model_params=model_params)

    def _models(self):
        backend = self.statsforecast_backend
        if not backend.STATSFORECAST_AVAILABLE:
            pytest.skip("statsforecast is not installed")
        return [backend.ARIMAModel(), backend.ETSModel(), backend.ThetaModel()]

    @pytest.mark.parametrize("interval,steps", [(15, 96), (30, 48), (60, 24)])
    def test_a_day_of_up_to_96_steps_is_fitted_as_the_season(self, interval, steps):
        for model in self._models():
            _apply_seasonal_period(model, self._exp(interval))
            assert (model.seasonal_period, model.seasonal_fit) == (steps, True)
            assert model._make_model().season_length == steps
            assert model._history_cap == 4 * steps

    @pytest.mark.parametrize("interval,steps", [(10, 144), (5, 288), (1, 1440)])
    def test_a_longer_day_is_kept_as_the_look_back_only(self, interval, steps):
        for model in self._models():
            _apply_seasonal_period(model, self._exp(interval))
            assert (model.seasonal_period, model.seasonal_fit) == (steps, False)
            assert model._make_model().season_length == 1
            assert model._history_cap == 4 * 96
            assert model.history_before_window == 4 * 96

    def test_a_period_set_for_the_model_is_fitted_as_given(self):
        for model in self._models():
            _apply_seasonal_period(
                model, self._exp(5, **{model.name: {"seasonal_period": 288}}))
            assert (model.seasonal_period, model.seasonal_fit) == (288, True)
            assert model._make_model().season_length == 288

    def test_setting_a_period_restores_the_seasonal_fit(self):
        for model in self._models():
            _apply_seasonal_period(model, self._exp(5))
            assert model.seasonal_fit is False
            _apply_seasonal_period(
                model, self._exp(5, **{model.name: {"seasonal_period": 12}}))
            assert (model.seasonal_period, model.seasonal_fit) == (12, True)

    def test_forecasts_without_a_season_do_not_fall_back(self):
        rng = np.random.default_rng(0)
        for model in self._models():
            _apply_seasonal_period(model, self._exp(5))
            history = (1.0 + np.sin(np.arange(384) / 288 * 2 * np.pi)
                       + 0.1 * rng.normal(size=384))
            model._reset_fallback_counters()
            out = model._forecast_single(history, 12)
            assert out.shape == (12,) and np.isfinite(out).all()
            assert model._fallback_count == 0, model._fallback_first_error

    def test_the_setting_survives_a_round_trip(self):
        for model in self._models():
            model.set_params(seasonal_period=288, seasonal_fit=False)
            twin = type(model)()
            twin.set_params(**model.get_params())
            assert (twin.seasonal_period, twin.seasonal_fit) == (288, False)


class TestClassicalBackendPastBlock:
    statsforecast_backend = pytest.importorskip(
        "ml_forecast_lab.models.statsforecast_backend")

    def _model(self, monkeypatch):
        backend = self.statsforecast_backend
        if not backend.STATSFORECAST_AVAILABLE:
            pytest.skip("statsforecast is not installed")
        monkeypatch.setattr(backend._StatsForecastBase, "_warmup_jit", lambda self: None)
        return backend.ETSModel(seasonal_period=4)

    def test_history_stops_at_the_past_block(self, monkeypatch):
        model = self._model(monkeypatch)
        model.fit(np.zeros((20, 8), dtype=np.float32),
                  np.ones((20, 6), dtype=np.float32),
                  extended_window=True, past_window_size=8)
        window = np.concatenate([np.arange(1, 9), np.zeros(6)]).astype(np.float32)
        history = model._history_for(window, before=np.array([], dtype=np.float32))
        assert history.tolist() == list(range(1, 9))

    def test_a_copy_saved_without_the_past_block_is_refused(self, monkeypatch, tmp_path):
        model = self._model(monkeypatch)
        path = tmp_path / "ets.pkl"
        with open(path, "wb") as f:
            pickle.dump({"params": model.get_params(),
                         "train_tail": np.zeros(16, dtype=np.float32),
                         "n_horizons": 6, "model_kind": "ets"}, f)
        with pytest.raises(IOError, match="past_window_size"):
            model.load(str(path))

    def test_round_trip_keeps_the_past_block(self, monkeypatch, tmp_path):
        model = self._model(monkeypatch)
        model.fit(np.zeros((20, 8), dtype=np.float32),
                  np.ones((20, 6), dtype=np.float32),
                  extended_window=True, past_window_size=8)
        path = tmp_path / "ets.pkl"
        model.save(str(path))
        loaded = self.statsforecast_backend.ETSModel(seasonal_period=4)
        loaded.load(str(path))
        assert loaded._past_window_size == 8
