"""
Per-window normalisation never divides a channel by almost nothing (v2.64.0).

Defect pinned (found in v2.59.0, live up to v2.63.0): backends with
per-window normalisation divide every input channel by its spread over the
window's past block. A channel that did not change there has none, and was
divided by ``sqrt(eps)``, about 0.003 in the channel's own unit. Its values
in the future block then reached the network hundreds of units out, or
hundreds of thousands for a target-derived channel of a sensor in watts:

- the weekend flag on every Friday, whose past day has no weekend in it;
- a forecast covariate after a day on which it did not change (no rain, a
  clear sky);
- any channel with no known future, which holds a zero placeholder there,
  when its past block was flat (the 36-hour maximum of the target).

Each normalisation layer now carries a per-channel floor, the channel's
spread over the training windows, set at fit time and saved with the
checkpoint. The target channel has none: its scale is the one the
prediction is multiplied back by.

``test_audit_tuning_and_parity.py::TestChannelsConstantOverThePastWindow``
pins the effect on a published forecast.
"""
from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ml_forecast_lab.models.base import (  # noqa: E402
    ForecastModel,
    _RevIN,
    instance_norm_scale_floor,
)

PAST, FUTURE, CHANNELS = 16, 8, 3
SQRT_EPS = float(np.sqrt(1e-5))


def _windows(n: int = 40, seed: int = 0) -> np.ndarray:
    """Channel 0 the target, channel 1 a covariate, channel 2 a 0/1 flag
    that is off for the whole of every past block."""
    rng = np.random.default_rng(seed)
    X = np.zeros((n, PAST + FUTURE, CHANNELS), dtype=np.float32)
    X[:, :, 0] = 5.0 + rng.normal(0, 1.0, (n, PAST + FUTURE))
    X[:, PAST:, 0] = 0.0
    X[:, :, 1] = 20.0 + rng.normal(0, 4.0, (n, PAST + FUTURE))
    X[:, PAST:, 2] = 1.0
    return X


def _layer(floor=None) -> "_RevIN":
    layer = _RevIN(CHANNELS, target_channel=0, affine=False)
    if floor is not None:
        layer.set_scale_floor(floor)
    return layer


class TestFloorFromTheTrainingWindows:
    def test_spread_of_each_channel_over_the_past_blocks(self):
        rng = np.random.default_rng(1)
        X = rng.normal(0, 1, (400, PAST + FUTURE, 2)) * np.array([1.0, 250.0])
        floor = instance_norm_scale_floor(X, PAST)
        assert floor.dtype == np.float32
        np.testing.assert_allclose(floor, [1.0, 250.0], rtol=0.1)

    def test_future_block_is_not_read(self):
        X = _windows()
        loud = X.copy()
        loud[:, PAST:, :] = 1e6
        np.testing.assert_array_equal(
            instance_norm_scale_floor(X, PAST), instance_norm_scale_floor(loud, PAST),
        )

    def test_whole_window_when_there_is_no_future_block(self):
        X = _windows()[:, :PAST, :]
        np.testing.assert_array_equal(
            instance_norm_scale_floor(X, None), instance_norm_scale_floor(X, PAST),
        )

    def test_channel_that_never_varied_gets_one(self):
        X = _windows()
        X[:, :, 1] = 1013.0
        floor = instance_norm_scale_floor(X, PAST)
        assert floor[1] == 1.0
        assert floor[2] == 1.0          # the flag, off in every past block

    def test_follows_the_unit(self):
        X = _windows()
        scaled = X * np.array([1.0, 1000.0, 1.0], dtype=np.float32)
        np.testing.assert_allclose(
            instance_norm_scale_floor(scaled, PAST)[1],
            1000.0 * instance_norm_scale_floor(X, PAST)[1], rtol=1e-5,
        )

    def test_level_far_above_the_spread(self):
        """Barometric pressure: the spread survives the level."""
        rng = np.random.default_rng(2)
        X = (101325.0 + rng.normal(0, 3.0, (600, PAST, 1))).astype(np.float32)
        assert instance_norm_scale_floor(X)[0] == pytest.approx(3.0, rel=0.05)

    def test_every_window_is_read(self):
        """Windows are not assumed to be one step apart: a channel flat in
        the first of them still has the spread of the rest."""
        X = _windows(700)
        X[:300, :, 1] = 20.0
        assert instance_norm_scale_floor(X, PAST)[1] == pytest.approx(
            4.0 * np.sqrt(400 / 700), rel=0.05,
        )

    def test_no_windows(self):
        empty = np.zeros((0, PAST, CHANNELS), dtype=np.float32)
        np.testing.assert_array_equal(instance_norm_scale_floor(empty), np.ones(CHANNELS))

    def test_not_windows(self):
        with pytest.raises(ValueError):
            instance_norm_scale_floor(np.zeros((4, 3)))


class TestNormalisation:
    def test_flag_that_was_off_all_day_arrives_as_one_unit(self):
        x = torch.from_numpy(_windows(4))
        shipped = _layer().normalize(x, past_window_size=PAST)
        assert float(shipped[:, PAST:, 2].min()) == pytest.approx(1.0 / SQRT_EPS, rel=1e-3)

        floored = _layer([1.0, 4.0, 0.45]).normalize(x, past_window_size=PAST)
        np.testing.assert_allclose(floored[:, PAST:, 2].numpy(), 1.0 / 0.45, rtol=1e-5)
        np.testing.assert_allclose(floored[:, :PAST, 2].numpy(), 0.0, atol=1e-7)

    def test_zero_placeholder_of_a_flat_channel_is_its_level_in_usual_spreads(self):
        """A 36-hour maximum of 3000 W that did not move over the past
        block, zero in the future block."""
        x = torch.from_numpy(_windows(4))
        x[:, :PAST, 1] = 3000.0
        x[:, PAST:, 1] = 0.0
        shipped = _layer().normalize(x, past_window_size=PAST)
        assert float(shipped[:, PAST:, 1].abs().min()) > 9e5

        floored = _layer([1.0, 600.0, 1.0]).normalize(x, past_window_size=PAST)
        np.testing.assert_allclose(floored[:, PAST:, 1].numpy(), -5.0, rtol=1e-5)

    def test_no_input_is_further_out_than_in_the_channels_usual_spread(self):
        X = _windows(64, seed=3)
        floor = instance_norm_scale_floor(X, PAST)
        x = torch.from_numpy(X)
        out = _layer(floor).normalize(x, past_window_size=PAST)
        centre = x[:, :PAST, :].mean(dim=1, keepdim=True)
        bound = ((x - centre).abs() / torch.from_numpy(floor)).numpy()
        assert (out[:, :, 1:].abs().numpy() <= bound[:, :, 1:] * (1 + 1e-5) + 1e-6).all()

    def test_window_with_more_spread_than_usual_keeps_its_own_scale(self):
        x = torch.from_numpy(_windows(8))
        floored = _layer([1.0, 0.5, 1.0]).normalize(x, past_window_size=PAST)
        own = x[:, :PAST, 1].std(dim=1, unbiased=False)
        assert (own > 0.5).all()
        expected = (x[:, :, 1] - x[:, :PAST, 1].mean(dim=1, keepdim=True)) / own[:, None]
        np.testing.assert_allclose(floored[:, :, 1].numpy(), expected.numpy(), rtol=1e-5, atol=1e-6)

    def test_same_input_in_any_unit(self):
        X = _windows(8)
        X[:3, :PAST, 1] = 20.0                           # flat past blocks too
        for factor in (1e-3, 1000.0):
            scaled = X * np.array([1.0, factor, 1.0], dtype=np.float32)
            a = _layer(instance_norm_scale_floor(X, PAST)).normalize(
                torch.from_numpy(X), past_window_size=PAST)
            b = _layer(instance_norm_scale_floor(scaled, PAST)).normalize(
                torch.from_numpy(scaled), past_window_size=PAST)
            np.testing.assert_allclose(b[:, :, 1].numpy(), a[:, :, 1].numpy(), rtol=1e-4, atol=1e-5)


class TestTargetChannel:
    def test_target_has_no_floor(self):
        layer = _layer([7.0, 4.0, 1.0])
        np.testing.assert_array_equal(layer.scale_floor.numpy(), [0.0, 4.0, 1.0])

    def test_target_is_normalised_and_restored_as_before(self):
        x = torch.from_numpy(_windows(8))
        shipped, floored = _layer(), _layer([7.0, 4.0, 1.0])
        a = shipped.normalize(x, past_window_size=PAST)
        b = floored.normalize(x, past_window_size=PAST)
        assert torch.equal(a[:, :, 0], b[:, :, 0])
        head = torch.linspace(-1.0, 1.0, 8 * 4).reshape(8, 4)
        assert torch.equal(shipped.denormalize(head), floored.denormalize(head))


class TestCheckpoints:
    def test_zero_floor_is_the_normalisation_from_before(self):
        x = torch.from_numpy(_windows(8))
        out = _layer().normalize(x, past_window_size=PAST)
        src = x[:, :PAST, :]
        expected = (x - src.mean(dim=1, keepdim=True)) / torch.sqrt(
            src.var(dim=1, keepdim=True, unbiased=False) + 1e-5
        )
        assert torch.equal(out, expected)

    def test_floor_is_saved_and_restored(self):
        layer = _layer([1.0, 4.0, 0.45])
        again = _layer()
        again.load_state_dict(layer.state_dict())
        np.testing.assert_allclose(again.scale_floor.numpy(), [0.0, 4.0, 0.45])

    def test_checkpoint_saved_without_a_floor_loads_with_none(self):
        state = {k: v for k, v in _layer([1.0, 4.0, 0.45]).state_dict().items()
                 if k != "scale_floor"}
        fitted = _layer([1.0, 9.0, 9.0])
        fitted.load_state_dict(state)                    # strict
        np.testing.assert_array_equal(fitted.scale_floor.numpy(), [0.0, 0.0, 0.0])

    def test_wrong_number_of_channels_is_refused(self):
        with pytest.raises(ValueError):
            _layer().set_scale_floor([1.0, 2.0])


def _backends_with_window_normalisation() -> list:
    import ml_forecast_lab.models as models
    out = []
    for cls_name in models.WIRED_BACKENDS:
        cls = getattr(models, cls_name, None)
        if cls is None:
            continue
        if "_RevIN(" in Path(inspect.getsourcefile(cls)).read_text():
            out.append(cls)
    return out


class TestEveryBackend:
    def test_there_are_backends_to_check(self):
        assert len(_backends_with_window_normalisation()) > 5

    @pytest.mark.parametrize(
        "cls", _backends_with_window_normalisation(), ids=lambda c: c.__name__,
    )
    def test_fit_sets_the_floor_and_a_reload_keeps_it(self, cls, tmp_path):
        rng = np.random.default_rng(0)
        seq = _windows(64)
        y = (rng.random((64, FUTURE)) * 20).astype(np.float32)
        X_flat = rng.random((64, 10)).astype(np.float32)

        model = cls()
        params = model.get_params()
        wanted = {"epochs": 1, "patience": 1, "cycle_len": 12}
        model.set_params(**{k: v for k, v in wanted.items() if k in params})
        model.fit(X_flat, y, sequence_data=seq, past_window_size=PAST)

        layers = [m for m in model._model.modules() if isinstance(m, _RevIN)]
        assert layers, "the backend no longer normalises per window by default"
        for layer in layers:
            floor = layer.scale_floor.numpy()
            assert floor[layer.target_channel] == 0.0
            others = np.delete(floor, layer.target_channel)
            assert (others > 0).all(), f"no floor on a non-target channel: {floor}"
            assert floor[1] == pytest.approx(4.0, rel=0.25)
            assert floor[2] == 1.0

        before = model.predict_sequence(seq[:4])
        assert np.isfinite(before).all()
        path = str(tmp_path / "model.bin")
        model.save(path)
        restored = cls()
        restored.load(path)
        again = [m for m in restored._model.modules() if isinstance(m, _RevIN)]
        for a, b in zip(layers, again):
            np.testing.assert_array_equal(a.scale_floor.numpy(), b.scale_floor.numpy())
        np.testing.assert_array_equal(restored.predict_sequence(seq[:4]), before)

    def test_every_backend_with_the_layer_sets_its_floor(self):
        """Source contract: a backend that builds the layer and never gives
        it a floor keeps the defect, and nothing else would notice."""
        models_dir = Path(__file__).resolve().parents[2] / "ml_forecast_lab" / "models"
        offenders = [
            p.name for p in sorted(models_dir.glob("*_backend.py"))
            if "_RevIN(" in p.read_text()
            and "self._fit_instance_norm_floor(self._model, X_tr, self._past_window_size)"
            not in p.read_text()
        ]
        assert offenders == []

    def test_network_without_the_layer_is_left_alone(self):
        ForecastModel._fit_instance_norm_floor(torch.nn.Linear(3, 1), _windows(8), PAST)
