"""
The Models page shows the settings a model really has (v2.66.0).

Defect pinned (live up to v2.65.0): the page has its own copy of every
backend's default hyperparameters, and for 12 of them it had drifted from the
constructor (28 values: an LSTM was shown with 64 units in 2 layers and had
32 in 1). The page saves only values that differ from its copy, so choosing
one of the values it showed saved nothing and the model went on using
another. The neural loss had the same fault: ``mse`` was shown as the
default, but the experiment's own loss is what trains the model.

The tuning tab compares its trials with a "default parameters" run and lists
the defaults next to the tuned values, both from the same copy.
"""
from __future__ import annotations

import importlib
import inspect

import pytest
from fastapi.testclient import TestClient

from ml_forecast_lab.main import _OPTIONAL_BACKENDS
from ml_forecast_lab.web.app import create_app

BACKENDS = {
    "lightgbm": ("lightgbm_backend", "LightGBMModel"),
    "xgboost": ("xgboost_backend", "XGBoostModel"),
    "lstm": ("lstm_backend", "LSTMModel"),
    "cnn": ("cnn_backend", "CNNModel"),
    **{name: (module, cls) for name, module, cls in _OPTIONAL_BACKENDS},
}
# Shown on the page as "worked out from the experiment", not as a value.
RESOLVED = {"seasonal_period": 0, "loss_fn": "experiment"}

SHOWN = TestClient(create_app()).get("/api/models/params").json()


def test_every_backend_is_on_the_page():
    assert set(SHOWN) == set(BACKENDS)


@pytest.mark.parametrize("name", sorted(BACKENDS))
def test_shown_defaults_are_the_ones_in_use(name):
    module, cls = BACKENDS[name]
    backend = getattr(importlib.import_module(f"ml_forecast_lab.models.{module}"), cls)
    built_with = inspect.signature(backend.__init__).parameters
    for param, spec in SHOWN[name]["schema"].items():
        assert param in built_with, f"{name} has no parameter {param}"
        in_use = built_with[param].default
        assert spec["default"] == RESOLVED.get(param, in_use), (
            f"{name}.{param}: the Models page shows {spec['default']!r}, the "
            f"backend is built with {in_use!r}"
        )
        if "min" in spec and param not in RESOLVED:
            assert spec["min"] <= in_use <= spec["max"]
