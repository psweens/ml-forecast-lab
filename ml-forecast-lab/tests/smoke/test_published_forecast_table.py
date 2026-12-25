"""The Results tab's Published forecast table (v2.58.0).

The table was first nested inside the Daily Cumulative Accuracy block, so it
only rendered when at least one model had daily metrics — a benchmark whose
folds spanned under two dates showed nothing, although the published scores
had chosen the winner. These render the real page and assert the table and
the comparison with the production model are present without any daily
metrics.

v2.62.0: the sentence on the production model follows the verdict's four
values, names what the verdict rests on, and no longer repeats a verdict a
result stored by an earlier version carries (reached on forecasts that
shared targets, and wrong for equally good models about one time in three).
"""

from ml_forecast_lab.web.app import BenchmarkResult, MetricValue, ModelResult


def _row(name, crps, candidate=True, eligible=True):
    return dict(name=name, crps=crps, rmse=3.0, mae=1.5, bias_pct=-1.0,
                period_total_rmse=13.0, coverage=0.78, eligible=eligible,
                candidate=candidate, n_origins=100, interval_width=4.0,
                amplitude_ratio=0.6)


def _seed(app, name, comparison):
    mv = MetricValue(mean=1.0, std=0.1)
    app.state.appstate.benchmark_results[name] = BenchmarkResult(
        experiment_name=name, timestamp="2026-11-11T00:00:00", status="completed",
        best_model_name="lightgbm",
        models=[ModelResult(name=n, mae=mv, rmse=mv, mase=mv, train_time_seconds=1.0,
                            rank=r, mean_rank=float(r))
                for r, n in enumerate(["seasonal_profile", "lightgbm"], 1)],
        published_scores=[_row("baseline_profile_mean", 1.62, candidate=False),
                          _row("seasonal_profile", 1.6789), _row("lightgbm", 1.7961)],
        published_evaluation_days=29.4, published_enough_evidence=True,
        selection_metric="crps", production_comparison=comparison,
    )


def test_table_renders_without_daily_metrics(client, seeded_experiment, app):
    _seed(app, seeded_experiment, None)
    html = client.get(f"/experiment/{seeded_experiment}").text
    assert "Published forecast" in html
    assert "1.6789" in html and "1.7961" in html
    assert "Reference: typical day (mean)" in html


def _comparison(verdict, improvement=0.058, n_days=25, n_blocks=12, n_candidates=6):
    return dict(
        top="seasonal_profile", production="lightgbm", same=False,
        improvement=improvement, n_days=n_days, n_blocks=n_blocks,
        min_blocks=6, n_candidates=n_candidates, verdict=verdict,
    )


def test_consistent_improvement_over_production_is_stated(client, seeded_experiment, app):
    _seed(app, seeded_experiment, _comparison("better"))
    html = client.get(f"/experiment/{seeded_experiment}").text
    assert "Seasonal Profile scored 5.8% better than your production model, LightGBM" in html
    assert "promoting it should help" in html
    # What "consistently" rests on is one hover away.
    assert "the judgement uses 12 of the 25 days" in html
    assert "being the best of 6 models" in html


def test_noise_level_difference_is_stated(client, seeded_experiment, app):
    _seed(app, seeded_experiment, _comparison("indistinguishable", improvement=0.003))
    html = client.get(f"/experiment/{seeded_experiment}").text
    assert "0.3% better" in html and "within the day-to-day variation" in html
    assert "does not show that switching would help" in html
    assert "promoting it should help" not in html


def test_consistently_worse_is_stated(client, seeded_experiment, app):
    _seed(app, seeded_experiment, _comparison("worse", improvement=-0.04))
    html = client.get(f"/experiment/{seeded_experiment}").text
    assert "Seasonal Profile scored 4.0% worse than your production model, LightGBM, over 25 days — consistently." in html
    assert "promoting it should help" not in html


def test_too_few_days_for_a_verdict_is_stated(client, seeded_experiment, app):
    """v2.62.0: with fewer independent days than a verdict takes, the page
    says so instead of calling the difference either way."""
    _seed(app, seeded_experiment, _comparison(
        "insufficient", improvement=0.31, n_days=10, n_blocks=5,
    ))
    html = client.get(f"/experiment/{seeded_experiment}").text
    assert "Seasonal Profile scored 31.0% better than your production model, LightGBM, over 10 days" in html
    assert "too few days to tell whether that is a real difference" in html
    assert "5 of them are far enough apart for their forecasts not to overlap, and it takes 6" in html
    assert "promoting it should help" not in html
    assert "within the day-to-day variation" not in html


def test_two_models_are_not_described_as_a_best_of(client, seeded_experiment, app):
    _seed(app, seeded_experiment, _comparison("better", n_candidates=2))
    html = client.get(f"/experiment/{seeded_experiment}").text
    assert "promoting it should help" in html
    assert "being the best of" not in html


def test_verdict_stored_by_an_earlier_version_is_not_repeated(client, seeded_experiment, app):
    """A benchmark result saved before v2.62.0 is shown again after the
    update. Its "better" was reached on forecasts that shared targets."""
    _seed(app, seeded_experiment, dict(
        top="seasonal_profile", production="lightgbm", same=False,
        improvement=0.058, n_days=25, verdict="better",
    ))
    html = client.get(f"/experiment/{seeded_experiment}").text
    assert "Seasonal Profile scored 5.8% better than your production model, LightGBM, over 25 days." in html
    assert "Run the benchmark again to see whether that difference is consistent" in html
    assert "promoting it should help" not in html
    assert "the judgement uses" not in html


def test_production_model_on_top_is_stated(client, seeded_experiment, app):
    _seed(app, seeded_experiment, dict(
        top="lightgbm", production="lightgbm", same=True,
        improvement=0.0, n_days=None, n_blocks=None, min_blocks=6,
        n_candidates=None, verdict=None,
    ))
    html = client.get(f"/experiment/{seeded_experiment}").text
    assert "Your production model, LightGBM, is the best model in this table" in html


def test_leaderboard_crps_column_shows_the_published_score(client, seeded_experiment, app):
    """With CRPS selection the leaderboard's ranking column showed
    'nan ± nan': it read a per-fold 'crps' that does not exist."""
    _seed(app, seeded_experiment, None)
    br = app.state.appstate.benchmark_results[seeded_experiment]
    for m, v in zip(br.models, (0.8198, 0.8459)):
        m.selection_metric = "crps"
        m.selection_value = MetricValue(mean=v, std=0.0)
    html = client.get(f"/experiment/{seeded_experiment}").text
    assert "0.8459" in html and "nan ± nan" not in html
    assert "CRPS of each model's published forecast" in html
