"""The Tuning tab says which trial is applied and on what basis (v2.62.0).

Up to v2.61.0 the tab showed a "composite" that was, once a run finished, a
one-step MAE of the comparison, listed its trials by one-step MAE, and
called the default-versus-tuned comparison a holdout although the search had
scored every trial on those rows. These render the real page from a stored
tuning result and assert that the score the search minimised is named and
listed per trial, and that an in-sample comparison is shown as one.
"""

import json

from ml_forecast_lab.web.app import (
    BenchmarkResult, MetricValue, ModelResult, TuningResult, TuningTrialResult,
)


def _result(name, **kw):
    trials = [
        TuningTrialResult(trial_id=0, params={"max_depth": 3}, mae=0.90,
                          rmse=2.1, mase=0.80, objective=1.6789, duration_seconds=2),
        TuningTrialResult(trial_id=1, params={"max_depth": 7}, mae=1.10,
                          rmse=2.0, mase=0.95, objective=1.2345, duration_seconds=2),
        TuningTrialResult(trial_id=2, params={"max_depth": 9}, mae=0.70,
                          rmse=2.4, mase=0.60, objective=None, duration_seconds=2),
    ]
    fields = dict(
        experiment_name=name, model_name="lightgbm",
        timestamp="2026-12-25T00:00:00+00:00", status="completed",
        n_trials=3, completed_trials=3, trials=trials,
        best_trial_id=1, best_params={"max_depth": 7}, best_score=1.2345,
        objective_metric="crps", objective_basis="published_forecast",
        objective_label="CRPS on the published forecast",
        default_objective=1.4567,
        comparison_scope="held_out", search_end="2026-12-20T11:30:00+00:00",
        holdout_timestamps=["2026-12-20T12:00:00+00:00", "2026-12-20T12:30:00+00:00"],
        holdout_actuals=[1.0, 2.0], holdout_default=[1.1, None],
        holdout_tuned=[0.9, None], default_mae=0.1, tuned_mae=0.1,
    )
    fields.update(kw)
    return TuningResult(**fields)


def _benchmarked(app, name):
    """The Tuning tab is part of the page only once a benchmark has run."""
    mv = MetricValue(mean=1.0, std=0.1)
    app.state.appstate.benchmark_results[name] = BenchmarkResult(
        experiment_name=name, timestamp="2026-12-24T00:00:00", status="completed",
        best_model_name="lightgbm",
        models=[ModelResult(name="lightgbm", mae=mv, rmse=mv, mase=mv,
                            train_time_seconds=1.0, rank=1, mean_rank=1.0)],
    )


def _page(client, app, name, **kw):
    _benchmarked(app, name)
    app.state.appstate.tuning_results[name] = _result(name, **kw)
    return client.get(f"/experiment/{name}").text


def test_applied_trial_and_its_basis_are_stated(client, seeded_experiment, app):
    html = _page(client, app, seeded_experiment)
    assert "Best — Trial #1, CRPS on the published forecast 1.2345" in html
    basis = html.split('id="tuning-basis"')[1].split("</p>")[0]
    assert "Trial #1 has the lowest" in basis
    assert "CRPS on the published forecast" in basis
    assert "of the 3 trials" in basis
    assert "Default parameters scored 1.4567 on the same data." in basis
    assert "No trial beat the default parameters" not in basis
    assert "composite" not in html.split('id="sec-tuning"')[1].split('id="sec-')[0]


def test_trial_table_lists_the_search_score_best_first(client, seeded_experiment, app):
    html = _page(client, app, seeded_experiment)
    table = html.split("Trial Details (3 trials)")[1].split("</table>")[0]
    assert "Search score" in table
    body = table.split("<tbody>")[1]
    # Default row, then trials by the search score, the unscored one last.
    order = [body.index(v) for v in ("1.4567", "1.2345", "1.6789", "—")]
    assert order == sorted(order)
    first_trial_row = body.split("<tr")[2]
    assert 'class="best-model"' in first_trial_row and "1.2345" in first_trial_row


def test_no_trial_better_than_default_is_pointed_out(client, seeded_experiment, app):
    html = _page(client, app, seeded_experiment, default_objective=1.2)
    assert "No trial beat the default parameters" in html


def test_held_out_comparison_says_the_search_did_not_use_the_rows(
    client, seeded_experiment, app,
):
    html = _page(client, app, seeded_experiment)
    assert "Holdout Comparison: Default vs Tuned" in html
    scope = html.split('id="tuning-comparison-scope"')[1].split("</p>")[0]
    assert "which the search did not use" in scope
    assert "2026-12-20 11:30" in scope
    assert "In-sample" not in scope
    # The search was on CRPS, the comparison is a one-step MAE.
    assert "MAE, one step ahead:" in html
    assert "can point in different directions" in scope


def test_in_sample_comparison_is_not_called_a_holdout(client, seeded_experiment, app):
    html = _page(client, app, seeded_experiment, comparison_scope="in_sample")
    assert "In-sample Comparison: Default vs Tuned" in html
    assert "Holdout Comparison: Default vs Tuned" not in html
    scope = html.split('id="tuning-comparison-scope"')[1].split("</p>")[0]
    assert "In-sample:" in scope
    assert "the trials were also scored on these rows" in scope
    assert "which the search did not use" not in scope


def test_one_step_fallback_is_explained(client, seeded_experiment, app):
    html = _page(
        client, app, seeded_experiment, objective_metric="seasonal_mase",
        objective_basis="one_step", objective_fallback=True,
        objective_label="Seasonal MASE, one step ahead",
    )
    assert "Best — Trial #1, Seasonal MASE, one step ahead 1.2345" in html
    assert "too short to score the published forecast" in html


def test_payload_carries_the_score_and_the_scope(client, seeded_experiment, app):
    app.state.appstate.tuning_results[seeded_experiment] = _result(seeded_experiment)
    resp = client.get(f"/experiment/{seeded_experiment}/tuning")
    assert resp.status_code == 200
    body = resp.json()
    assert body["objective_label"] == "CRPS on the published forecast"
    assert (body["objective_basis"], body["objective_metric"]) == (
        "published_forecast", "crps",
    )
    assert body["best_score"] == 1.2345 and body["default_objective"] == 1.4567
    assert [t["objective"] for t in body["trials"]] == [1.6789, 1.2345, None]
    assert body["comparison_scope"] == "held_out"
    assert body["search_end"] == "2026-12-20T11:30:00+00:00"
    # The sweep table is filled from this payload.
    app.state.appstate.tune_all_results[seeded_experiment] = [
        _result(seeded_experiment, comparison_scope="in_sample"),
    ]
    rows = client.get(f"/experiment/{seeded_experiment}/tuning-all").json()["results"]
    assert rows[0]["comparison_scope"] == "in_sample"
    assert rows[0]["objective_label"] == "CRPS on the published forecast"
    json.dumps(rows, allow_nan=False)


def test_sweep_table_names_the_score_and_marks_in_sample(
    client, seeded_experiment, app,
):
    _benchmarked(app, seeded_experiment)
    html = client.get(f"/experiment/{seeded_experiment}").text
    assert "Best search score" in html and "Best composite" not in html
    assert "r.objective_label" in html
    assert "r.comparison_scope === 'in_sample'" in html
