"""
Tree backends fit their target in standard deviations (v2.64.0).

Defects pinned (found in v2.59.0, live up to v2.63.0):

- A tree library's Huber threshold, its L1 penalty, its early-stopping
  margin and, for XGBoost, the value boosting starts from are amounts in the
  target's own unit. The same load in W and in kW gave different models:
  LightGBM a nearly flat line in W, XGBoost a constant far outside the
  sensor's range, CatBoost a forecast well below the level. A sensor with
  readings around 0.01 was regularised into a constant.
- XGBoost did not save the Tweedie level correction with the model, so a
  Tweedie model forecast lower after a restart than before it.

The backends now fit ``(y - centre) / scale`` of the training split and
predict ``raw * scale + centre`` (``tree_target_standardisation``,
``tree_prediction_in_target_units``). These tests pin the property that
follows: a model of ``a * y + b`` is ``a * model(y) + b``, for every backend
and every loss that is not Tweedie; what Tweedie keeps; what is saved with
the model; and what a model saved by an earlier version does.

``test_audit_tree_models.py`` pins the same property through the app's
retrain and forecast.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml_forecast_lab.features import build_features
from ml_forecast_lab.models.base import (
    tree_prediction_in_target_units,
    tree_target_standardisation,
)

INTERVAL = 30
STEPS_PER_DAY = 48


def _xy(days: int = 12, seed: int = 0):
    """A household-load-like target, mean about 0.4 with two daily peaks,
    and the app's own lag and calendar features for it."""
    index = pd.date_range("2026-03-02", periods=days * STEPS_PER_DAY, freq="30min")
    h = np.asarray(index.hour + index.minute / 60.0, dtype=float)
    rng = np.random.default_rng(seed)
    y = (
        0.25 + 0.35 * np.exp(-(((h - 8) / 1.5) ** 2))
        + 0.80 * np.exp(-(((h - 19) / 2.2) ** 2))
    ) * np.exp(rng.normal(0.0, 0.2, len(index)))
    df = pd.DataFrame({"y": y}, index=index)
    frame = build_features(df, "y", INTERVAL).assign(target=df["y"]).dropna()
    cols = [c for c in frame.columns if c != "target"]
    return frame[cols].to_numpy(np.float32), frame["target"].to_numpy(float), cols


def _backend(name: str, **params):
    if name == "lightgbm":
        pytest.importorskip("lightgbm")
        from ml_forecast_lab.models.lightgbm_backend import LightGBMModel
        return LightGBMModel(n_estimators=80, verbose=-1, **params)
    if name == "xgboost":
        pytest.importorskip("xgboost")
        from ml_forecast_lab.models.xgboost_backend import XGBoostModel
        return XGBoostModel(n_estimators=80, **params)
    pytest.importorskip("catboost")
    from ml_forecast_lab.models.catboost_backend import CatBoostModel
    return CatBoostModel(n_estimators=40, **params)


def _fit_predict(name, X, y, cols, **params):
    model = _backend(name, **params)
    model.fit(X, y, feature_names=cols)
    return model, np.asarray(model.predict(X), dtype=float)


BACKENDS = ["lightgbm", "xgboost", "catboost"]


class TestHelper:
    def test_centre_and_spread_of_the_target(self):
        centre, scale = tree_target_standardisation([1.0, 2.0, 3.0, 6.0], "huber")
        assert centre == pytest.approx(3.0)
        assert scale == pytest.approx(np.std([1.0, 2.0, 3.0, 6.0]))

    @pytest.mark.parametrize("loss", ["tweedie", "dilate"])
    def test_tweedie_objectives_keep_the_target(self, loss):
        assert tree_target_standardisation([0.0, 2.0, 9.0], loss) == (0.0, 1.0)

    def test_constant_target_is_centred_and_not_divided(self):
        assert tree_target_standardisation([21.5] * 6, "huber") == (21.5, 1.0)

    def test_nothing_finite(self):
        assert tree_target_standardisation([], "mse") == (0.0, 1.0)
        assert tree_target_standardisation([np.nan, np.nan], "mse") == (0.0, 1.0)

    def test_unmeasured_values_are_left_out(self):
        centre, scale = tree_target_standardisation([1.0, np.nan, 3.0], "mae")
        assert (centre, scale) == (pytest.approx(2.0), pytest.approx(1.0))

    def test_prediction_is_brought_back(self):
        meta = {"target_center": 20.0, "target_scale": 2.0}
        out = tree_prediction_in_target_units([-1.0, 0.0, 1.5], meta)
        np.testing.assert_allclose(out, [18.0, 20.0, 23.0])
        assert out.dtype == np.float32

    def test_model_saved_by_an_earlier_version_is_returned_as_predicted(self):
        np.testing.assert_allclose(
            tree_prediction_in_target_units([0.5, 2.0], {"num_features": 3}),
            [0.5, 2.0],
        )

    def test_tweedie_level_correction_still_applies(self):
        np.testing.assert_allclose(
            tree_prediction_in_target_units(
                [1.0, 2.0],
                {"target_center": 0.0, "target_scale": 1.0, "level_scale": 1.2},
            ),
            [1.2, 2.4],
        )


class TestSameModelInAnyUnit:
    """A change of unit, or of zero point, changes nothing but the unit."""

    @pytest.mark.parametrize("backend", BACKENDS)
    @pytest.mark.parametrize("loss", ["huber", "mse", "mae"])
    @pytest.mark.parametrize("factor, offset", [
        (1000.0, 0.0),      # kW to W
        (1e-3, 0.0),        # litres to cubic metres
        (1.0, 273.15),      # degrees Celsius to kelvin
    ])
    def test_forecast_follows_the_unit(self, backend, loss, factor, offset):
        X, y, cols = _xy()
        _, base = _fit_predict(backend, X, y, cols, loss_fn=loss)
        _, other = _fit_predict(backend, X, y * factor + offset, cols, loss_fn=loss)
        gap = np.abs((other - offset) / factor - base).max() / y.std()
        assert gap < 0.02, (
            f"{backend}/{loss}: the forecasts differ by {gap:.3g} standard "
            f"deviations after a change of unit"
        )

    @pytest.mark.parametrize("backend", BACKENDS)
    def test_forecast_has_the_level_and_shape_of_the_readings(self, backend):
        """In W, on defaults: the case that published a flat line, a
        constant in the millions, or half the level."""
        X, y, cols = _xy()
        y_w = y * 1000.0
        _, fitted = _fit_predict(backend, X, y_w, cols)
        assert fitted.mean() == pytest.approx(y_w.mean(), rel=0.15)
        assert fitted.std() > 0.4 * y_w.std()
        assert y_w.min() - y_w.std() <= fitted.min()
        assert fitted.max() <= y_w.max() + y_w.std()

    @pytest.mark.parametrize("backend", BACKENDS)
    def test_reported_loss_is_in_the_target_unit(self, backend):
        """The training-progress loss is the validation RMSE of the
        readings, not of the standardised target."""
        X, y, cols = _xy()
        seen = {}
        for unit in (1.0, 1000.0):
            losses = []
            model = _backend(backend)
            model.fit(
                X, y * unit, feature_names=cols,
                epoch_callback=lambda **kw: losses.append(kw["val_loss"]),
            )
            assert losses, "no progress was reported"
            seen[unit] = losses[-1]
        assert seen[1000.0] == pytest.approx(1000.0 * seen[1.0], rel=0.05)
        assert seen[1.0] < y.std()


class TestTweedieKeepsItsTarget:
    @pytest.mark.parametrize("backend", BACKENDS)
    def test_target_is_not_standardised(self, backend):
        X, y, cols = _xy()
        model, fitted = _fit_predict(backend, X, y, cols, loss_fn="tweedie")
        meta = model.training_metadata
        assert (meta["target_center"], meta["target_scale"]) == (0.0, 1.0)
        assert "level_scale" in meta
        assert (fitted > 0).all()

    @pytest.mark.parametrize("backend", BACKENDS)
    def test_signed_target_falls_back_to_a_standardised_huber_fit(self, backend):
        X, y, cols = _xy()
        signed = y - y.mean()
        model, fitted = _fit_predict(backend, X, signed, cols, loss_fn="tweedie")
        assert model.training_metadata["target_scale"] == pytest.approx(
            float(np.std(signed[: int(len(signed) * 0.8)])), rel=1e-6,
        )
        assert fitted.min() < 0 < fitted.max()


class TestSavedWithTheModel:
    @pytest.mark.parametrize("backend", BACKENDS)
    @pytest.mark.parametrize("loss", ["huber", "tweedie"])
    def test_reloaded_model_forecasts_the_same(self, tmp_path, backend, loss):
        """Tweedie on XGBoost is the case that changed after a restart."""
        X, y, cols = _xy()
        model, before = _fit_predict(backend, X, y * 1000.0, cols, loss_fn=loss)
        path = str(tmp_path / "model.bin")
        model.save(path)
        restored = _backend(backend)
        restored.load(path)
        np.testing.assert_allclose(restored.predict(X), before, rtol=1e-6)
        for key in ("target_center", "target_scale"):
            assert restored.training_metadata[key] == pytest.approx(
                model.training_metadata[key]
            )
        if loss == "tweedie":
            assert restored.training_metadata["level_scale"] == pytest.approx(
                model.training_metadata["level_scale"]
            )

    @pytest.mark.parametrize("backend", BACKENDS)
    def test_metadata_is_plain_numbers(self, backend):
        """It is written to JSON by the cache and by the XGBoost saver."""
        X, y, cols = _xy()
        model, _ = _fit_predict(backend, X, y, cols)
        for key in ("target_center", "target_scale"):
            assert type(model.training_metadata[key]) is float
