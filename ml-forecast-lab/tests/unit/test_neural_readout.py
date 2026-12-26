"""
What a neural model's output layer is given of the window (v2.66.0).

Defects pinned (live up to v2.65.0):

* The CNN, LSTM, GRU, PatchTST and Crossformer output layers were given an
  average of the encoded past block. At half-hourly intervals that block is
  one whole day, over which the calendar inputs average to the same value
  whatever time the window ends, so the output layer could hardly tell which
  hour its first step was: the forecast was a nearly flat line. PatchTST
  now reads every past patch, the others the encoder at the last past step.
* FITS transformed the whole window, whose future block holds a zero for the
  target. The mean it removes and adds back was half the recent level, and
  its forecasts were 26-36% low.
* PatchTST read a patch that straddled the past and future blocks, so half
  of what it saw as the newest observations was that placeholder zero.

A checkpoint saved before this release has weights fitted to the old
output layer, and must go on predicting as it did until it is retrained.
"""
from __future__ import annotations

import functools
import importlib

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ml_forecast_lab.models.base import last_past_step  # noqa: E402
from ml_forecast_lab.models.cnn_backend import CNNModel  # noqa: E402
from ml_forecast_lab.models.crossformer_backend import CrossformerModel  # noqa: E402
from ml_forecast_lab.models.fits_backend import FITSModel  # noqa: E402
from ml_forecast_lab.models.gru_backend import GRUModel  # noqa: E402
from ml_forecast_lab.models.lstm_backend import LSTMModel  # noqa: E402
from ml_forecast_lab.models.patchtst_backend import PatchTSTModel  # noqa: E402
from ml_forecast_lab.models.segrnn_backend import SegRNNModel  # noqa: E402

DAY, HORIZON, TEST = 24, 12, 96
READOUT = [CNNModel, LSTMModel, GRUModel, PatchTSTModel, CrossformerModel]
ALL = READOUT + [FITSModel]


def _windows(seed: int = 0, n: int = 400):
    """A load around 400 with a daily cycle and noise, as windows of one past
    day and a 12-step horizon with the time of day known in both. Returns
    training windows and targets, and test windows."""
    rng = np.random.default_rng(seed)
    phase = 2 * np.pi * np.arange(n) / DAY
    y = 400.0 + 250.0 * np.sin(phase) + rng.normal(0.0, 120.0, n)
    clock = np.stack([np.sin(phase), np.cos(phase)], axis=1)
    X, Y = [], []
    for t in range(DAY, n - HORIZON):
        target = np.concatenate([y[t - DAY:t], np.zeros(HORIZON)])
        X.append(np.column_stack([target, clock[t - DAY:t + HORIZON]]))
        Y.append(y[t:t + HORIZON])
    X, Y = (np.asarray(a, dtype=np.float32) for a in (X, Y))
    cut = len(X) - TEST
    return X[:cut], Y[:cut], X[cut:]


def _fit(cls, X, Y, **params):
    torch.manual_seed(0)
    np.random.seed(0)
    model = cls(**{"epochs": 1, "loss_fn": "huber", **params})
    model.fit(np.zeros((len(X), 1), dtype=np.float32), Y,
              sequence_data=X, past_window_size=DAY)
    return model


@pytest.fixture(scope="module")
def data():
    return _windows()


class TestLastPastStep:

    def test_picks_the_last_observed_step(self):
        steps = torch.arange(10.0).reshape(1, 10, 1)
        assert last_past_step(steps, 6).item() == 5.0

    def test_without_a_future_block_it_is_the_last_step(self):
        steps = torch.arange(10.0).reshape(1, 10, 1)
        assert last_past_step(steps, None).item() == 9.0
        assert last_past_step(steps, 40).item() == 9.0


def _pool_the_past(monkeypatch, cls):
    """Have ``cls`` build the network it built before v2.66.0."""
    module = importlib.import_module(cls.__module__)
    name = next(n for n in vars(module) if n.startswith("_") and n.endswith("Net"))
    monkeypatch.setattr(
        module, name, functools.partial(getattr(module, name), readout="pooled"))


@pytest.mark.parametrize("cls", ALL, ids=lambda c: c.__name__)
class TestPastBlockOnly:

    @pytest.mark.parametrize("horizon", [HORIZON, 4])
    def test_the_future_block_is_not_read(self, cls, horizon, data):
        """These six read the past block only, so no value after it, the
        target's placeholder zero included, may reach them."""
        X, Y, X_te = data
        X, Y, X_te = X[:200, :DAY + horizon], Y[:200, :horizon], X_te[:, :DAY + horizon]
        model = _fit(cls, X, Y)
        disturbed = X_te.copy()
        disturbed[:, DAY:] += 1000.0
        np.testing.assert_allclose(
            model.predict_sequence(disturbed), model.predict_sequence(X_te), rtol=1e-5)

    def test_the_last_observation_is(self, cls, data):
        X, Y, X_te = data
        model = _fit(cls, X[:200], Y[:200])
        disturbed = X_te.copy()
        disturbed[:, DAY - 1, 0] += 500.0
        assert not np.allclose(
            model.predict_sequence(disturbed), model.predict_sequence(X_te), rtol=1e-4)


@pytest.mark.parametrize("cls", READOUT, ids=lambda c: c.__name__)
def test_the_output_layer_is_told_the_hour(cls, monkeypatch):
    """Windows of one whole day that end at each hour of it. What the output
    layer is given must differ between them; the average over the day hardly
    did."""
    phase = 2 * np.pi * (np.arange(DAY)[:, None] + np.arange(DAY + HORIZON)) / DAY
    target = 400.0 + 250.0 * np.sin(phase)
    target[:, DAY:] = 0.0
    X = np.stack([target, np.sin(phase), np.cos(phase)], axis=2).astype(np.float32)
    Y = (400.0 + 250.0 * np.sin(phase[:, DAY:])).astype(np.float32)

    def spread():
        net = _fit(cls, X, Y, learning_rate=1e-9)._model
        seen = []
        net.head.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
        with torch.no_grad():
            net(torch.from_numpy(X))
        return float(seen[0].std(dim=0).mean())

    shipped = spread()
    _pool_the_past(monkeypatch, cls)
    assert shipped > 5 * spread()


def test_fits_starts_from_the_recent_level(data):
    """With nothing learnt FITS forecasts the mean it removed. That is the
    level of the past block, not of a window that is one third zeros."""
    X, Y, X_te = data
    model = _fit(FITSModel, X[:200], Y[:200])
    with torch.no_grad():
        for p in model._model.freq_linear.parameters():
            p.zero_()
    level = X_te[:, :DAY, 0].mean(axis=1)
    np.testing.assert_allclose(
        model.predict_sequence(X_te), np.repeat(level[:, None], HORIZON, axis=1), rtol=1e-4)


def test_settings_show_the_learning_rate_in_use():
    """FITS and SegRNN stopped far short of a fit at their old rates. The
    Settings tab has its own copy of the default and saves only what differs
    from it."""
    from fastapi.testclient import TestClient
    from ml_forecast_lab.web.app import create_app

    shown = TestClient(create_app()).get("/api/models/params").json()
    for name, cls, rate in (("fits", FITSModel, 0.01), ("segrnn", SegRNNModel, 0.003)):
        assert cls().learning_rate == rate
        assert shown[name]["defaults"]["learning_rate"] == rate
        assert shown[name]["schema"]["learning_rate"]["max"] > rate


class TestCheckpoints:
    """The update retrains nothing, so a cached model has to load into the
    network its weights were fitted in."""

    @staticmethod
    def _reload(model, path):
        model.save(str(path))
        loaded = type(model)()
        loaded.load(str(path))
        return loaded

    @pytest.mark.parametrize("cls", ALL, ids=lambda c: c.__name__)
    def test_round_trip(self, cls, data, tmp_path):
        X, Y, X_te = data
        model = _fit(cls, X[:200], Y[:200])
        loaded = self._reload(model, tmp_path / "m.pt")
        np.testing.assert_array_equal(
            loaded.predict_sequence(X_te), model.predict_sequence(X_te))

    @pytest.mark.parametrize("cls", ALL, ids=lambda c: c.__name__)
    def test_an_older_checkpoint_predicts_as_it_did(self, cls, data, tmp_path, monkeypatch):
        X, Y, X_te = data
        key = "past_only" if cls is FITSModel else "readout"
        with monkeypatch.context() as m:
            if cls is FITSModel:
                m.setattr(cls, "_build_model", functools.partialmethod(
                    cls._build_model, past_only=False))
            else:
                _pool_the_past(m, cls)
            model = _fit(cls, X[:200], Y[:200])
        old = model.predict_sequence(X_te)
        path = tmp_path / "m.pt"
        model.save(str(path))
        saved = torch.load(path, weights_only=False)
        del saved[key]
        torch.save(saved, path)

        loaded = cls()
        loaded.load(str(path))
        np.testing.assert_array_equal(loaded.predict_sequence(X_te), old)
        # Saving it again must not turn it into a new one.
        np.testing.assert_array_equal(
            self._reload(loaded, tmp_path / "again.pt").predict_sequence(X_te), old)
