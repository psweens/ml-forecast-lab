"""
A neural model does not depend on the unit its sensor reports in (v2.66.0).

Defect pinned (live up to v2.65.0): the neural backends return their
forecast in the sensor's unit and the default ``loss_fn: huber`` was
``SmoothL1Loss`` on that, which turns from squared to absolute error at 1:
1 W, 1 kW or 1 kWh. In W nearly every residual is past the threshold, so the
network was fitted to the median. The median of a skewed target (a household
load, hot water) lies below its mean, and the forecasts of a sensor in W
were 5-18% low where the same sensor in kWh was at most 2% low.

N-BEATS and N-HiTS have no per-window normalisation to bring their output
back to the sensor's unit. In W they started near zero, had hundreds of
units to climb and published a nearly flat line.

Residuals are now measured in standard deviations of the training target,
the Huber threshold is three of them, and N-BEATS and N-HiTS are fitted on
the standardised target: its departure from the mean of the window's past
block, in standard deviations.
"""
from __future__ import annotations

import importlib
import inspect
import pkgutil

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import ml_forecast_lab.models as models_pkg  # noqa: E402
from ml_forecast_lab.models.base import (  # noqa: E402
    NEURAL_HUBER_THRESHOLD_SD,
    ForecastModel,
    _ScaledPointLoss,
    target_loss_scale,
)
from ml_forecast_lab.models.nbeats_backend import NBeatsModel  # noqa: E402
from ml_forecast_lab.models.nhits_backend import NHiTSModel  # noqa: E402
from ml_forecast_lab.models.nlinear_backend import NLinearModel  # noqa: E402

DAY, HORIZON, TEST = 24, 12, 240
BACKENDS = [NLinearModel, NBeatsModel, NHiTSModel]


def _neural_backends():
    found = []
    for info in pkgutil.iter_modules(models_pkg.__path__):
        if not info.name.endswith("_backend"):
            continue
        module = importlib.import_module(f"ml_forecast_lab.models.{info.name}")
        for _, cls in inspect.getmembers(module, inspect.isclass):
            if (cls.__module__ == module.__name__ and issubclass(cls, ForecastModel)
                    and "_composite_horizon_loss" in inspect.getsource(cls)):
                found.append(cls)
    return sorted(found, key=lambda c: c.__name__)


def _load(unit: float, offset: float = 0.0, seed: int = 0):
    """A right-skewed household load around 400 W, as windows of one past
    day and a 12-step horizon with the time of day known in both. Returns
    training windows and targets, test windows and the noise-free mean the
    test targets are drawn around."""
    rng = np.random.default_rng(seed)
    n = 1400
    phase = 2 * np.pi * np.arange(n) / DAY
    mean = 400.0 + 250.0 * np.sin(phase)
    y = mean * rng.lognormal(-0.5 * 0.7 ** 2, 0.7, n)
    y, mean = (y + offset) * unit, (mean + offset) * unit
    clock = np.stack([np.sin(phase), np.cos(phase)], axis=1)

    X, Y, M = [], [], []
    for t in range(DAY, n - HORIZON):
        target = np.concatenate([y[t - DAY:t], np.zeros(HORIZON)])
        X.append(np.column_stack([target, clock[t - DAY:t + HORIZON]]))
        Y.append(y[t:t + HORIZON])
        M.append(mean[t:t + HORIZON])
    X, Y, M = (np.asarray(a, dtype=np.float32) for a in (X, Y, M))
    cut = len(X) - TEST
    return X[:cut - HORIZON], Y[:cut - HORIZON], X[cut:], M[cut:]


def _fit(cls, X, Y, **params):
    torch.manual_seed(0)
    np.random.seed(0)
    model = cls()
    known = model.get_params()
    wanted = {"epochs": 12, "patience": 12, "learning_rate": 3e-3,
              "loss_fn": "huber", "output_activation": "linear", **params}
    model.set_params(**{k: v for k, v in wanted.items() if k in known})
    model.fit(X.reshape(len(X), -1), Y, sequence_data=X, past_window_size=DAY)
    return model


@pytest.fixture(scope="module")
def forecasts():
    """Each backend's forecast of the same load in W and in kW."""
    out = {}
    for cls in BACKENDS:
        for name, unit in (("W", 1.0), ("kW", 1e-3)):
            X, Y, X_test, mean = _load(unit)
            out[cls, name] = _fit(cls, X, Y).predict_sequence(X_test), mean
    return out


class TestPointLoss:
    def _loss(self, kind, residual, scale=1.0, **kw):
        r = torch.as_tensor(residual, dtype=torch.float64)
        return _ScaledPointLoss(kind, scale, **kw)(r, torch.zeros_like(r)).numpy()

    def test_huber_turns_linear_at_three_standard_deviations(self):
        assert NEURAL_HUBER_THRESHOLD_SD == 3.0
        r = torch.tensor([10.0, 299.0, 301.0, 5000.0], requires_grad=True)
        _ScaledPointLoss("huber", 100.0)(r, torch.zeros(4)).sum().backward()
        slope = r.grad.numpy()
        assert slope[1] / slope[0] == pytest.approx(29.9, rel=1e-4)
        assert slope[2] == pytest.approx(slope[3], rel=1e-6)

    @pytest.mark.parametrize("kind", ["mse", "mae", "l1", "huber"])
    def test_same_value_in_any_unit(self, kind):
        r = np.array([-900.0, -3.0, 0.0, 40.0, 700.0])
        np.testing.assert_allclose(
            self._loss(kind, r, 250.0), self._loss(kind, r * 1e-3, 0.25), rtol=1e-9,
        )

    def test_a_loss_no_network_has_falls_back(self):
        """``tweedie`` is a tree loss: DLinear takes huber for it, the
        others squared error, as before."""
        r = [0.5, 9.0]
        np.testing.assert_array_equal(self._loss("tweedie", r), self._loss("mse", r))
        np.testing.assert_array_equal(
            self._loss("tweedie", r, default="huber"), self._loss("huber", r),
        )


class TestScale:
    def test_spread_of_the_target(self):
        y = np.random.default_rng(0).normal(500, 120, (400, 8))
        assert target_loss_scale(y) == pytest.approx(y.std())
        assert target_loss_scale(y * 1e-3) == pytest.approx(y.std() * 1e-3)

    @pytest.mark.parametrize("y", [
        np.full(50, 1013.25, dtype=np.float32), np.zeros(10), np.array([]),
        np.array([np.nan, np.nan]),
    ], ids=["constant", "zero", "empty", "all missing"])
    def test_no_spread_leaves_residuals_alone(self, y):
        assert target_loss_scale(y) == 1.0

    def test_missing_values_are_skipped(self):
        assert target_loss_scale(np.array([1.0, np.nan, 3.0])) == pytest.approx(1.0)


@pytest.mark.parametrize("cls", _neural_backends(), ids=lambda c: c.__name__)
def test_every_neural_backend_uses_the_shared_loss(cls):
    source = inspect.getsource(cls)
    assert "self._point_loss(y_tr" in source
    assert "SmoothL1Loss" not in source


class TestTheUnitDoesNotMatter:
    @pytest.mark.parametrize("cls", BACKENDS, ids=lambda c: c.__name__)
    def test_same_forecast_in_w_and_kw(self, forecasts, cls):
        watts, mean = forecasts[cls, "W"]
        kilowatts, _ = forecasts[cls, "kW"]
        gap = np.abs(watts - 1000.0 * kilowatts).mean()
        assert gap < 0.02 * mean.mean()     # rounding; 11% to 32% in v2.65.0

    @pytest.mark.parametrize("cls", BACKENDS, ids=lambda c: c.__name__)
    def test_level_of_a_skewed_load_in_w(self, forecasts, cls):
        """The median of this load is 22% below its mean."""
        watts, mean = forecasts[cls, "W"]
        assert watts.mean() == pytest.approx(mean.mean(), rel=0.08)

    @pytest.mark.parametrize("cls", [NBeatsModel, NHiTSModel], ids=lambda c: c.__name__)
    def test_forecast_in_w_follows_the_day(self, forecasts, cls):
        watts, mean = forecasts[cls, "W"]
        assert np.corrcoef(watts.ravel(), mean.ravel())[0, 1] > 0.85
        assert watts.std() > 0.5 * mean.std()


class TestStandardisedTarget:
    """N-BEATS and N-HiTS."""

    CLASSES = [NBeatsModel, NHiTSModel]

    @pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
    def test_forecast_may_be_negative(self, cls):
        """An outdoor temperature, or a grid sensor that exports: only the
        zscore activation floors the forecast at zero."""
        X, Y, X_test, mean = _load(1.0, offset=-400.0)
        predicted = _fit(cls, X, Y).predict_sequence(X_test)
        assert predicted.min() < -50.0
        assert np.corrcoef(predicted.ravel(), mean.ravel())[0, 1] > 0.85

    @pytest.mark.parametrize("activation", ["linear", "softplus", "zscore"])
    @pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
    def test_scaling_is_undone(self, cls, activation):
        X, Y, _, _ = _load(1.0)
        model = cls(output_activation=activation)
        model._past_window_size = DAY
        fitted_on = model._standardise_target(Y, X)
        assert fitted_on.std() == pytest.approx(1.0, abs=0.01)
        np.testing.assert_allclose(model._in_target_units(fitted_on, X), Y, rtol=1e-3)

    @pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
    def test_level_is_that_of_the_windows_past(self, cls):
        """The same departure on a window 1000 W higher is a forecast
        1000 W higher. The future block, zero on the target channel, is
        not part of the level."""
        X, Y, X_test, _ = _load(1.0)
        model = cls(output_activation="linear")
        model._past_window_size = DAY
        model._standardise_target(Y, X)
        departure = np.zeros((TEST, HORIZON), dtype=np.float32)
        before = model._in_target_units(departure, X_test)
        X_test[:, :DAY, 0] += 1000.0
        np.testing.assert_allclose(
            model._in_target_units(departure, X_test) - before, 1000.0, rtol=1e-4,
        )

    @pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
    def test_a_bounded_activation_keeps_its_bound(self, cls):
        """softplus cannot go below zero, in the sensor's unit too: there
        is no centre to add back."""
        X, Y, X_test, mean = _load(1.0)
        model = _fit(cls, X, Y, output_activation="softplus")
        predicted = model.predict_sequence(X_test)
        assert model._y_mean == 0.0
        assert predicted.min() >= 0.0
        assert predicted.std() > 0.5 * mean.std()

    @pytest.mark.parametrize("activation", ["linear", "softplus", "zscore"])
    @pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
    def test_checkpoint_keeps_the_scaling(self, cls, activation, tmp_path):
        X, Y, X_test, _ = _load(1.0)
        model = _fit(cls, X, Y, epochs=1, output_activation=activation)
        model.save(str(tmp_path / "m.bin"))
        restored = cls()
        restored.load(str(tmp_path / "m.bin"))
        np.testing.assert_allclose(
            restored.predict_sequence(X_test[:8]), model.predict_sequence(X_test[:8]),
            rtol=1e-5,
        )

    @pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
    def test_checkpoint_from_before_the_scaling(self, cls, tmp_path):
        """A model cached by v2.65.0 was fitted on the raw target and
        stored a level of 0 and a spread of 1: its forecast is the
        network's output, unchanged."""
        X, Y, X_test, _ = _load(1e-3)
        model = _fit(cls, X, Y, epochs=1)
        path = str(tmp_path / "m.bin")
        model.save(path)
        data = torch.load(path, map_location="cpu", weights_only=False)
        level, spread = data["y_mean"], data["y_std"]
        data["y_mean"], data["y_std"] = 0.0, 1.0
        del data["y_from_window"]
        torch.save(data, path)
        old = cls()
        old.load(path)
        past = X_test[:8, :DAY, 0].mean(axis=1, keepdims=True)
        np.testing.assert_allclose(
            old.predict_sequence(X_test[:8]) * spread + level + past,
            model.predict_sequence(X_test[:8]), rtol=1e-4,
        )

    @pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
    def test_constant_target(self, cls):
        X, Y, X_test, _ = _load(1.0)
        X[:, :DAY, 0] = X_test[:, :DAY, 0] = 21.5
        predicted = _fit(cls, X, np.full_like(Y, 21.5), epochs=2).predict_sequence(X_test)
        assert np.isfinite(predicted).all()
        assert predicted.mean() == pytest.approx(21.5, abs=1.0)
