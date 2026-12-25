"""v2.60.0: promoting a model clears the forecast log of the model it replaces.

Defect: the promote handler took the outgoing model to be the last
benchmark's best. In the ordinary sequence (a benchmark names a new winner,
the user promotes it) the model being promoted *is* that best, so the
handler saw no change and kept the outgoing model's logged forecasts. The
benchmark's own prune used to remove them at that point; since v2.60.0 the
benchmark keeps the publishing model's rows, so the promote step is the one
place they are cleared and it must compare with the model that publishes
(``production_model`` in ``mlfl.yaml``).

Reuses the promoted-xgboost fixtures of ``test_production_model_resolution``.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest
import yaml

from tests.smoke.test_production_model_resolution import (  # noqa: F401
    app_promoted,
    client_promoted,
    mlfl_with_promoted_xgboost,
    seeded_with_lightgbm_winner,
)

NAME = "smoke_demand"


def _rows(db, model):
    with db._lock:
        return db.conn.execute(
            "SELECT COUNT(*) FROM forecast_log WHERE experiment = ? AND model_name = ?",
            (NAME, model),
        ).fetchone()[0]


@pytest.fixture
def logged(app_promoted, tmp_path):
    """Both models have logged forecasts: xgboost as the publishing model,
    lightgbm from an earlier spell in production."""
    from ml_forecast_lab.db import HistoryDB

    db = HistoryDB(str(tmp_path / "history.db"))
    db.ensure_forecast_log_table()
    issued = datetime.utcnow() - timedelta(hours=6)
    targets = [issued + timedelta(minutes=30 * (k + 1)) for k in range(4)]
    for model in ("xgboost", "lightgbm"):
        db.log_forecast(NAME, issued, targets, [1.0, 2.0, 3.0, 4.0], model,
                        model_version="v1")
    app_promoted.state.appstate.history_db = db
    assert _rows(db, "xgboost") == 4 and _rows(db, "lightgbm") == 4
    return db


def test_promoting_the_benchmark_winner_clears_the_outgoing_model(
    client_promoted, seeded_with_lightgbm_winner, logged, mlfl_with_promoted_xgboost,
):
    resp = client_promoted.post(f"/experiment/{NAME}/promote/lightgbm")
    assert resp.status_code == 200, resp.text
    assert resp.json()["forecast_log_rows_cleared"] == 4
    assert _rows(logged, "xgboost") == 0
    # The promoted model's own earlier forecasts stay: its band and
    # accuracy figures are built from them.
    assert _rows(logged, "lightgbm") == 4
    saved = yaml.safe_load(mlfl_with_promoted_xgboost.read_text())
    assert saved["experiments"][0]["production_model"] == "lightgbm"


def test_promoting_the_publishing_model_again_clears_nothing(
    client_promoted, seeded_with_lightgbm_winner, logged,
):
    resp = client_promoted.post(f"/experiment/{NAME}/promote/xgboost")
    assert resp.status_code == 200, resp.text
    assert resp.json()["forecast_log_rows_cleared"] == 0
    assert _rows(logged, "xgboost") == 4 and _rows(logged, "lightgbm") == 4
