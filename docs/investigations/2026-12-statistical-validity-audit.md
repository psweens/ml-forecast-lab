# Statistical-validity audit (v2.59.0, 2026-12)

**Status:** Closed. All 38 findings are fixed: 1, 2 and 10 to 14 in v2.60.0
([bands and published totals](2026-12-bands-and-published-totals.md)), 5 to
8 and 15 to 24 in v2.62.0
([benchmark and tuning](2026-12-benchmark-and-tuning.md)), 3, 4, 9 and 26
to 31 in v2.64.0
([what the models are trained on](2026-12-model-inputs.md)), and 25 and 32
to 38 in v2.65.0
([accuracy views, the comparison and the interval in progress](2026-12-accuracy-and-comparison.md)).
The fix directions below are as written at the time of the audit; the
linked notes record what was built.

The audit looked for defects that raise no error but make a forecast, band,
accuracy figure or benchmark ranking wrong. It covered leakage, cumulative
versus interval handling, conformal coverage, backtest splits, metrics,
baselines, and parity between benchmark, training and inference.

The pinning tests are `ml-forecast-lab/tests/unit/test_audit_*.py`. Each states
the correct behaviour and was marked `xfail(strict=True, raises=AssertionError)`
while its defect existed, so the suite passed then and failed once the defect
was fixed; each marker was removed in the same change as its fix, and none is
left. The tests now run as ordinary regression tests:

```bash
cd ml-forecast-lab/
python -m pytest tests/unit/test_audit_baselines.py -v
```

Every test was also run against a small trial fix for its own defect, and passes
there with its control tests still passing.

**Reading the figures.** Most were measured on synthetic series through the
app's own code path. Findings 7, 18, 19 and 20 also used public data (the UCI
household power series, ETTm1). None was measured on a live installation, so
the mechanism is established but the size on a given sensor is not.

**Order of work.** Findings 1, 2 and 10 to 14 need no retrain. Findings 5 to 8
and 15 to 24 change rankings, not models. Findings 3, 4, 9 and 26 to 31 change
what models are trained on and should share one `CACHE_SCHEMA_VERSION` bump.
Findings 32 to 38 affect analytics and totals only, and finding 25 is fixed
at inference alone, so it ships with them. Two pairs interact:
18 exposes 20 for the statistical backends, and 4 and 26 together decide what an
idle interval means.

## High severity

### 1. Band after a retrain (high)

**Fixed in v2.60.0.** See [bands and published totals](2026-12-bands-and-published-totals.md).

After each retrain (daily by default) the band is sized only from errors made since that retrain, which exist only for the short lead times that have already passed, and is then used for the whole day ahead. The band is far too narrow for most of every day.

- **Measured:** House-load-like target, identical model before and after a daily 21:00 retrain: the 80% band held 54% of outcomes, against 78% with no retrain. Same comparison: outdoor temperature 55% v 81%, solar 66% v 81%, hot water 64% v 87%.
- **Affects:** Default for every production experiment and every backend, symmetric and asymmetric bands alike (retrain every 24 h, 24 h horizon). Raising retrain_every_hours reduces it.
- **Fix direction:** Size each lead from errors pooled over all recent retrains of the same model (the existing all-versions query must really pool, not pick one retrain per lead), optionally favouring recent ones; band calculation only, no retrain.
- **Tests:** `test_audit_intervals.py::TestBandAfterRetrain::test_the_band_keeps_its_coverage_after_a_retrain`, `test_audit_intervals.py::TestBandAfterRetrainInAQuietPeriod::test_a_quiet_night_does_not_erase_the_band_at_the_peak`

### 2. Cumulative sensor of a power target (high)

**Fixed in v2.60.0.** See [bands and published totals](2026-12-bands-and-published-totals.md).

For sensors measured in kW or W, the published cumulative forecast adds up the power values without multiplying by the interval length, and labels the sum kW or W. It reads 2 times the real energy at 30 minutes, 4 times at 15 and 12 times at 5.

- **Measured:** A clear October PV day of 21.0 kWh was published as 41.9 kW at 30-minute, 84.0 at 15-minute and 252 at 5-minute intervals (exact forecast, real publish path).
- **Affects:** Default. Every power target (kW/W) in production mode whose forecast has no negative values, all backends; the shipped example experiment is a W sensor. Energy-per-interval and running-total sensors are not affected.
- **Fix direction:** Multiply power values by the interval in hours and publish in Wh/kWh; publishing only, no retrain, but the unit change may raise Home Assistant's unit repair for existing users.
- **Tests:** `test_audit_totals_and_accuracy.py::TestRunningTotalOfAPowerForecast::test_total_does_not_depend_on_the_interval`, `test_audit_totals_and_accuracy.py::TestRunningTotalOfAPowerForecast::test_total_is_the_energy_of_the_forecast`

### 3. Default tree loss and the unit of the target (high)

**Fixed in v2.64.0.** See [what the models are trained on](2026-12-model-inputs.md).

The default training loss treats any error above about one unit as an outlier, and the tree models' target is never rescaled. For a sensor in watts or degrees, XGBoost publishes a constant far outside the sensor's range, LightGBM a nearly flat line in watts, and CatBoost a forecast well below the true level.

- **Measured:** Household load in watts, 30 days, default loss, day-ahead forecasts: XGBoost publishes a constant 12,000,000 W (actual 141 to 3,420 W); LightGBM stays between 460 and 478 W; CatBoost is 55 % low. In the app's own benchmark LightGBM's one-step error is 97 W, against 56 W once the threshold is scaled, and both default tree models rank below a constant on the day-ahead score.
- **Affects:** Default on. LightGBM and XGBoost are in the default model list, and the shipped starter configuration is itself a watt sensor with loss_fn: huber and both models enabled. XGBoost and CatBoost also fail on ordinary temperatures (XGBoost a constant 30.7 for an outdoor sensor between 1 and 14 degC); LightGBM is fine there. kW and kWh-per-interval sensors are not blown up. Neural and statistical backends are unaffected.
- **Fix direction:** Express the threshold in standard deviations of the training target and start XGBoost and CatBoost from the target mean (or standardise the target, or default trees to squared error); changes the trained models, so it needs a retrain. A threshold scaled by the spread is stricter than today on small-spread, mostly-zero kWh targets, so check the level there.
- **Tests:** `test_audit_tree_models.py::TestDefaultLossAtAnyScale::test_forecast_is_the_same_in_watts_and_kilowatts`, `test_audit_tree_models.py::TestDefaultLossAtAnyScale::test_room_temperature_forecast_stays_near_the_readings`

### 4. Labels of sensors that log on change (high)

**Fixed in v2.64.0.** See [what the models are trained on](2026-12-model-inputs.md).

For a power sensor, each interval's label is the plain average of the logged changes, not the average over time. A load that cycles on and off is therefore learned, forecast and scored near its running power instead of its true average.

- **Measured:** Mean label over 14 simulated days at 30 min, default settings: fridge 3.0x the true average, heat pump 1.7x, immersion heater 4.8x to 9.1x; whole-house meter, solar and temperature within 1%.
- **Affects:** Default settings, every backend. Any non-cumulative sensor whose logging rate depends on its level: cycling or on/off appliances. Meters that log a new value every few seconds or minutes, solar output and temperature are barely affected; cumulative counters are not. Continuous covariates use the same plain mean.
- **Fix direction:** Average the held state over time in both the label and the accuracy grid, and also fill empty bins from the held state: with the average alone fixed, the immersion heater is still 2.4x too high because up to 90 minutes of idle time is interpolated between runs. Changes what models are fed, so it needs a retrain.
- **Tests:** `test_audit_labels.py::test_label_is_average_power_when_only_changes_are_recorded`, `test_audit_labels.py::test_perfect_power_forecast_scores_no_error`

### 5. Lagged covariates in tree benchmarks (high)

**Fixed in v2.62.0.** See [benchmark and tuning](2026-12-benchmark-and-tuning.md).

For a covariate with no forecast of its own (role: lagged, the default), the benchmark lets tree models see its real reading for the very interval being predicted, and for the whole day ahead. The live forecast only has the last reading, held flat, so the benchmark score is too good and tree models are ranked above models that are not given this information.

- **Measured:** House load with a 2 kW device's meter as covariate, 30 days, app's own benchmark: LightGBM ranks first (CRPS 0.152 and 0.129 over two seeds); scored with the last reading held flat it ranks last (0.228 and 0.210), behind both a constant and yesterday's values. Its 24 h error with the reading held flat is 2.2 to 4.5 times the one measured the benchmark's way.
- **Affects:** LightGBM, XGBoost and CatBoost in the benchmark, tuning and covariate analysis, in any experiment with a lagged covariate; the shipped starter configuration has one. The size depends on how strongly the covariate moves with the target: none for an unrelated outdoor temperature, 1.7 times for electric heating against outdoor temperature, where the winner also flips.
- **Fix direction:** In benchmark, tuning and covariate analysis give tree models a lagged covariate's last reading before the issue time; scoring only, no retrain.
- **Tests:** `test_audit_tree_models.py::TestLaggedCovariatesAreHistoryOnly::test_horizon_score_does_not_use_readings_after_the_issue_time`, `test_audit_tree_models.py::TestLaggedCovariatesAreHistoryOnly::test_one_step_score_does_not_use_the_interval_being_predicted`

### 6. Tuning applies a different trial (high)

**Fixed in v2.62.0.** See [benchmark and tuning](2026-12-benchmark-and-tuning.md).

Tuning searches on one score but then applies a different trial, chosen by average rank on one-step MAE, RMSE and MASE. On burst-type demand the settings it applies are worse than leaving the defaults alone.

- **Measured:** LightGBM, 12 trials, six synthetic burst-demand series, all defaults: the applied trial scored 18-39% worse than the default settings in 6 of 6 runs, and was the worst or among the four worst of its own search every time. On an ordinary household load it was 1.5-17% worse than the best trial found.
- **Affects:** Anyone who runs tuning, on tree and neural backends alike. Worst on non-negative or cumulative sensors with the metric left on automatic, and with production_metric set to rmse, crps or a peak metric. Tuning is started by the user but then runs on default settings.
- **Fix direction:** Apply the trial with the lowest value the search minimised, and store and show that value per trial; this changes tuning only, needs no retrain by itself, but parameters already applied should be tuned again.
- **Tests:** `test_audit_tuning_and_parity.py::TestAppliedTrial::test_automatic_metric_applies_the_best_published_forecast`, `test_audit_tuning_and_parity.py::TestAppliedTrial::test_configured_metric_decides`

### 7. Seasonal Naive reference period (high)

**Fixed in v2.62.0.** See [benchmark and tuning](2026-12-benchmark-and-tuning.md).

The Seasonal Naive reference always looks back 48 steps: 12 hours at 15 minutes, 2 days at hourly. With under about three weeks of history at 30 minutes, the first test fold's reference is one constant value. The 'vs Seasonal Naive' figure therefore flatters every other model.

- **Measured:** Real household data, reference error against a true same-time-yesterday run through the same benchmark: 15 min +27% (house power) and +53% (water heating); hourly +15% and +14%; default 14 days at 30 min +15% and +10%; 30 days at 30 min only +2% (that part is finding 19).
- **Affects:** Default on for the skill figure at any interval other than 30 min, and at 30 min with the default 14 days of history. Opt-in for published forecasts and scores of seasonal_naive, daily_profile, arima, ets and theta. Any sensor.
- **Fix direction:** Set the period to one day in steps of interval_minutes unless the user set it, and take the look-back value from the live grid when the window is too short; no learned model needs a retrain, but saved baseline models keep the old period until refitted and benchmark figures move.
- **Tests:** `test_audit_baselines.py::TestSeasonalNaiveReferenceIsYesterday::test_live_forecast_at_15_minutes`, `test_audit_baselines.py::TestSeasonalNaiveReferenceIsYesterday::test_reference_at_other_intervals`, `test_audit_baselines.py::TestSeasonalNaiveReferenceIsYesterday::test_reference_on_a_default_experiment`, `test_audit_baselines.py::TestSeasonalNaiveReferenceIsYesterday::test_reference_with_the_period_set_to_a_day_at_15_minutes`

### 8. Rows scored by the one-step leaderboard (high)

**Fixed in v2.62.0.** See [benchmark and tuning](2026-12-benchmark-and-tuning.md).

The one-step leaderboard scores sequence models, including the seasonal-naive baseline, on only the start of each test period and tree models on all of it, then ranks them against each other. The MAE, RMSE and rank shown are not like-for-like, and on short history the wrong model can come first.

- **Measured:** With 14 days of simulated solar data and a 48 h horizon, sequence models were scored on 1 of 96 rows in four of five folds: seasonal naive showed zero error there and ranked first (mean rank 1.2 against LightGBM's 1.8). Scored on equal rows, LightGBM led 1.1 to 1.9. At the default 14 days and 24 h (49 of 96 rows), the same tree predictions gave a fold MAE typically 12% different, and the winner changed in 3 of 15 runs; at 30 days 5 to 10% different, and no winner changed in 10 runs.
- **Affects:** On by default in every benchmark that mixes tree and sequence backends, all sensor kinds, because seasonal naive is always added. It picks the winner for sensors not marked non-negative, or when the user sets a metric; for the rest it only affects the displayed errors and the comparison with seasonal naive.
- **Fix direction:** Give each fold's last rows their full future window (masking labels beyond the fold) so every backend is scored on every row; benchmark only, no retrain.
- **Tests:** `test_audit_benchmark_protocol.py::TestSameRows::test_identical_forecasts_get_identical_fold_scores`

### 9. Near-zero scales in per-window normalisation (high)

**Fixed in v2.64.0.** See [what the models are trained on](2026-12-model-inputs.md).

Some neural backends divide each input by its spread over the past day. Inputs that were flat that day, such as the weekend flag or the 36-hour maximum, are divided by almost zero, so their future values arrive hugely inflated and distort the forecast.

- **Measured:** Household load in watts, 35 days, default 100 epochs, daily retrains over 6 days: DLinear's error was 4.1 times that of repeating yesterday, and 0.92 times with the scale floored (NLinear 3.5 and 0.99). For DLinear on the same kind of load in kW the daily-retrain result was no different (0.98 and 0.99).
- **Affects:** Default normalisation, on backends that read the future block directly: DLinear (in the Balanced and Thorough presets), NLinear, TiDE and CycleNet, each 3-14 times worse in watts over the 10 days after training. CNN and LSTM (default backends) and GRU were unchanged; TimeXer and TSMixer showed no benefit from the floor.
- **Fix direction:** Floor the per-window scale of every non-target channel relative to its size, or stop feeding zero placeholders for future rolling statistics; this changes what the networks see, so it needs a retrain and a model-cache schema bump.
- **Tests:** `test_audit_tuning_and_parity.py::TestChannelsConstantOverThePastWindow::test_forecast_from_the_end_of_a_weekend`

## Bands and published totals

### 10. Benchmark deletes the production forecast log (medium)

**Fixed in v2.60.0.** See [bands and published totals](2026-12-bands-and-published-totals.md).

Running a benchmark on an experiment in production deletes the publishing model's logged forecasts as soon as any other backend leads the table, even briefly. That loses its accuracy history for good and leaves its 80% band without calibration for some hours.

- **Measured:** Real benchmark, LightGBM promoted, evaluated first and winner again: 11,520 logged rows fell to 0 because XGBoost led midway. In a simulation the band half an hour later was 0.05 wide instead of 0.17 and covered 12% of the next day instead of 54%; it had recovered by 3 hours.
- **Affects:** Default setting, all backends and sensor kinds: any production experiment on which a benchmark is run, unless the promoted model leads from first to last.
- **Fix direction:** Never prune during a running benchmark and always keep the rows of the model that publishes, leaving pruning to the promote step, which must then compare with that model; record-keeping only, no retrain.
- **Tests:** `test_audit_tuning_and_parity.py::TestBenchmarkKeepsTheProductionLog::test_kept_when_another_model_tops_the_table`, `test_audit_tuning_and_parity.py::TestBenchmarkKeepsTheProductionLog::test_kept_when_the_promoted_model_wins_again`

### 11. Asymmetric band and lead time (medium)

**Fixed in v2.60.0.** See [bands and published totals](2026-12-bands-and-published-totals.md).

For targets marked non-negative or cumulative, the band is as wide for the next interval as for one a day ahead. Where the forecast error grows with lead time, the next-interval band is far too wide and the day-ahead band too narrow.

- **Measured:** A humidity or battery-charge type sensor, nothing retrained: the 80% band held 99% of outcomes at the next step and 63% at 24 h. The symmetric band on the same data held 94% and 68%, and 80-84% in between.
- **Affects:** Default band shape (interval_method auto) for every experiment with target_is_nonnegative or source_is_cumulative, all backends; it matters only where error grows steadily with lead (state of charge, humidity, tank temperature, price). In simulation solar power (86% to 81%), house load (91% to 78%) and intermittent hot water (84% to 82%) were barely affected.
- **Fix direction:** Scale or group the signed errors by lead as well as by forecast size (keeping the size grouping that helps intermittent targets); band calculation only, no retrain. The evaluation's distribution shares this construction, so decide deliberately whether benchmark CRPS should follow.
- **Tests:** `test_audit_intervals.py::TestAsymmetricBandByLead::test_coverage_holds_from_the_next_step_to_the_last`

### 12. Symmetric band read one lead late (medium)

**Fixed in v2.60.0.** See [bands and published totals](2026-12-bands-and-published-totals.md).

Each step of a symmetric band takes its width from the errors of the step after it, so the next-interval band is too wide. The last step finds no errors of its own and gets an all-leads average, which is too narrow.

- **Measured:** Hourly random-walk sensor, issue time varying within the hour: the next-step band was 1.56 times the right width (93% coverage) and the last step 0.68 times (57%). For an outdoor-temperature-like half-hourly sensor: 94% and 66%, with 80-84% between.
- **Affects:** Default for signed targets (temperature, net power) and anything set to interval_method symmetric, all backends. Default non-negative and cumulative targets use it only until about 30 errors have been collected.
- **Fix direction:** Look bands up by the same lead that was logged (measure from the actual issue time, or log the step number); band lookup only, no retrain, though replay bundles' expected bands change.
- **Tests:** `test_audit_intervals.py::TestSymmetricBandUsesItsOwnStep::test_first_and_last_step_keep_the_nominal_coverage`

### 13. Interval in progress scored as complete (medium)

**Fixed in v2.60.0.** See [bands and published totals](2026-12-bands-and-published-totals.md).

For cumulative counters, the interval still running is compared with its full forecast, which looks like a shortfall. In the day after each retrain this lowers the displayed coverage figure and widens the band; the accuracy sensor is hardly affected.

- **Measured:** House-load-like counter with correctly calibrated bands, updates 3 min into each interval: displayed coverage 51% / 66% / 74% / 79% at 3 / 6 / 12 / 23 h after a retrain, against 77% / 79% / 80% / 83% without the running interval. Accuracy sensor after two weeks: 0.0551 against 0.0550 kWh.
- **Affects:** Default for source_is_cumulative, all backends, with or without load_subtract. The coverage figure and band look only at the current model version, so with daily retrains the effect returns every day; it is larger the earlier in an interval the app updates. Negligible for an un-retrained model and for the accuracy sensor once it has a few days of data.
- **Fix direction:** Score an interval only once the stored readings reach past its end (a clock test alone still admits a part-filled interval between its end and the next update); analytics only, no retrain. Ship with or after the after-retrain band fix.
- **Tests:** `test_audit_intervals.py::TestIntervalInProgress::test_a_perfect_forecast_gets_a_band_without_width`, `test_audit_intervals.py::TestIntervalInProgress::test_a_perfect_forecast_has_full_coverage`, `test_audit_intervals.py::TestIntervalInProgress::test_a_perfect_forecast_has_no_error`

### 14. End-of-today total and the current interval (low)

**Fixed in v2.60.0.** See [bands and published totals](2026-12-bands-and-published-totals.md).

For daily-reset counters, the projected end-of-today total leaves out whatever is used between now and the start of the next interval, so it is always slightly low. When the counter has been quiet for one to two intervals it can instead count an interval that is already over.

- **Measured:** With an exact forecast on a 10.1 kWh/day house counter: mean error -0.13 kWh (1.3 %), worst -0.59 kWh in the evening peak at 30 minutes; -0.25 and -1.14 kWh at 60 minutes.
- **Affects:** Default. All running-total targets that reset daily, all backends, with or without load_subtract. The published cumulative sensor only; the forecast itself is unaffected.
- **Fix direction:** Add the unexpired part of the current interval and skip expired slots when building the total; publishing only, no retrain.
- **Tests:** `test_audit_totals_and_accuracy.py::TestEndOfTodayAcrossTheIssueBin::test_a_slot_already_over_is_not_added_to_the_reading`, `test_audit_totals_and_accuracy.py::TestEndOfTodayAcrossTheIssueBin::test_an_exact_forecast_gives_the_days_total`

## Benchmark and tuning

### 15. Issue times shared by tree and sequence backends (medium)

**Fixed in v2.62.0.** See [benchmark and tuning](2026-12-benchmark-and-tuning.md).

The published-forecast table, which picks the winner for non-negative sensors, scores only the forecast times that tree and sequence models happen to share. With longer history most scored forecasts are thrown away, while the table still reports the whole span as days scored.

- **Measured:** For one tabular model on a 24 h horizon, adding the always-included seasonal-naive baseline cut scored forecasts from 117 to 46 at 60 days and from 118 to 42 at 90 days, still shown as 44.9 and 64.9 days with 'enough evidence'. At 30 days it was 115 to 91; at 14 days with a 48 h horizon, 43 to 3.
- **Affects:** On by default for every benchmark with at least one tabular backend, because the sequence-type seasonal-naive baseline is always added. It decides the winner for cumulative or non-negative sensors left on the automatic metric.
- **Fix direction:** Choose one list of issue times per fold for every backend and count days actually scored; benchmark only, no retrain.
- **Tests:** `test_audit_benchmark_protocol.py::TestSharedIssueTimes::test_days_scored_counts_days_that_were_scored`, `test_audit_benchmark_protocol.py::TestSharedIssueTimes::test_issue_times_are_shared_across_backends`

### 16. Neural tuning objective and input layout (medium)

**Fixed in v2.62.0.** See [benchmark and tuning](2026-12-benchmark-and-tuning.md).

Tuning a neural backend never scores the forecast it would publish, and trains it on inputs without the known-future block that the benchmark and production use. It therefore picks settings by next-step error on a differently shaped model.

- **Measured:** NLinear, 10 trials, burst demand: the search's order of the trials ran opposite to their published-forecast scores (rank correlation -0.41) and its best trial scored worst of the ten, 1.66 against 1.36. On an ordinary load the cost was small: 3% for NLinear, 1% for DLinear.
- **Affects:** Every tunable neural backend, whenever the user starts tuning. The missing score matters for non-negative or cumulative targets on the automatic metric (or crps); the input mismatch applies to all targets.
- **Fix direction:** Precompute the same extended windows once for training and test and score the full-horizon forecast; tuning only, no production retrain needed.
- **Tests:** `test_audit_tuning_and_parity.py::TestSequenceBackendSearch::test_search_prefers_the_better_published_forecast`, `test_audit_tuning_and_parity.py::TestSequenceBackendSearch::test_trials_see_the_windows_production_trains_on`

### 17. "Consistently better" verdict (medium)

**Fixed in v2.62.0.** See [benchmark and tuning](2026-12-benchmark-and-tuning.md).

When a benchmark compares its top model with your production model, it says 'consistently better, so promoting it should help' far too often. With equally good models it does this about one time in three instead of rarely, because overlapping forecasts are counted as independent evidence and the best of many models is tested as if chosen in advance.

- **Measured:** In a simulation of equally good models over 23 scored days (about 30 days of history), a 24 h horizon and 200 runs per case: a fixed challenger was called different in 21% of runs, and the best of 6 was called 'better' in 32%, against a nominal 5%. With errors that vary within the day the figures were 15% and 20%. With a 3 h horizon the fixed pair fell to 8.5%.
- **Affects:** Any experiment with a promoted production model whose benchmark produces the published-forecast table; all backends and sensor kinds. It only advises: nothing is switched automatically.
- **Fix direction:** Resample runs of days long enough to cover the horizon, with an interval widened for few blocks and for the number of models compared; analytics only, no retrain. A trial change along these lines still recognised a genuinely better model.
- **Tests:** `test_audit_benchmark_protocol.py::TestProductionComparison::test_best_of_twelve_equal_models`, `test_audit_benchmark_protocol.py::TestProductionComparison::test_equal_models_with_a_two_day_horizon`

### 18. ARIMA, ETS and Theta fitted on placeholders (medium)

**Fixed in v2.62.0.** See [benchmark and tuning](2026-12-benchmark-and-tuning.md).

AutoARIMA, AutoETS and AutoTheta are fitted on one real day followed by a day of placeholder zeros, so they forecast near or below zero. They rank far too low in every benchmark, and publish wrong forecasts if one is in production.

- **Measured:** 15 live 24 h forecasts of real household power (average 1.17 kW): shipped forecasts average 0.00, -1.10 and -0.24 kW for ARIMA, ETS and Theta, with errors 1.17, 2.27 and 1.41; reading only measured rows gives 0.95, 0.90 and 0.94 (same time yesterday: 0.80).
- **Affects:** Opt-in: arima, ets or theta in models_enabled (not in the default list; the model guide recommends them as reference baselines). Any sensor; no setting avoids it, because windows always carry the future block.
- **Fix direction:** Cut each window at past_window_size before fitting and save that value with the model; inference/benchmark only, but saved copies lack the value and need a refit. The fix exposes finding 20 for these models (the short window is then joined to the stored tail), so ship both together.
- **Tests:** `test_audit_baselines.py::TestClassicalBackendsReadMeasuredHistory::test_benchmark_scores_the_model_on_measured_history`, `test_audit_baselines.py::TestClassicalBackendsReadMeasuredHistory::test_live_forecast_follows_a_clean_daily_cycle`, `test_audit_baselines.py::TestClassicalBackendsReadMeasuredHistory::test_live_history_ends_at_the_last_measurement`

### 19. Seasonal look-back one step short (medium)

**Fixed in v2.62.0.** See [benchmark and tuning](2026-12-benchmark-and-tuning.md).

Seasonal Naive and Daily Profile repeat the value from 47 half-hour steps ago instead of 48, so each forecast is one interval early, and two intervals early on the second day. The 'vs Seasonal Naive' reference error is slightly off in every benchmark, and either model, if in production, publishes events one interval early.

- **Measured:** On four years of real household power at 30 min the wrong look-back raises the reference error by 2.5% (0.710 vs 0.693 kW) and 1.3% on the water-heating circuit; 6% on a smooth regional load, 8-18% at hourly sampling, -0.6% on a temperature.
- **Affects:** Default: Seasonal Naive is added to every benchmark for the skill figure. Published forecasts only where seasonal_naive or daily_profile is the production model. Any sensor, any interval.
- **Fix direction:** Look back exactly one period (h - period) in both models and update the existing test that pins the shift (tests/unit/test_seasonal_naive_extended_window.py); inference/benchmark only, no retrain, but benchmark figures move.
- **Tests:** `test_audit_baselines.py::TestLookBackIsOnePeriod::test_benchmark_error_is_zero`, `test_audit_baselines.py::TestLookBackIsOnePeriod::test_live_forecast_repeats_yesterday`

### 20. Stored training tail joined to the live window (medium)

**Fixed in v2.62.0.** See [benchmark and tuning](2026-12-benchmark-and-tuning.md).

Chronos-Bolt and Granite TTM need about 10 days of history but get the last day plus a tail saved at the previous retrain, joined as if there were no gap. Up to a day is missing at the join, so 90% of the history they see is at the wrong time of day; Seasonal Naive and Daily Profile do the same when the period is longer than 48 steps.

- **Measured:** 15-min real household power, period set to a full day, 7 h after a retrain: Seasonal Naive 24 h error 0.95 kW against 0.82 with a contiguous history (+16%). For a simple time-of-day forecaster given the exact Chronos input 6 h after a retrain: 0.83 against 0.55 (+49%).
- **Affects:** Opt-in: chronos_bolt and ttm always (benchmark and live); seasonal_naive and daily_profile only when the period exceeds the input window; arima, ets and theta as soon as finding 18 is fixed. Any sensor.
- **Fix direction:** Take the extra history from the live grid directly before each window instead of from the tail saved at fit time (or shorten the context); inference/benchmark only, no retrain.
- **Tests:** `test_audit_baselines.py::TestStoredTailIsContiguousWithTheWindow::test_benchmark_contexts`, `test_audit_baselines.py::TestStoredTailIsContiguousWithTheWindow::test_live_context_hours_after_a_retrain`, `test_audit_baselines.py::TestStoredTailIsContiguousWithTheWindow::test_live_look_back_beyond_the_window`

### 21. Fold features rebuilt from the test fold (medium)

**Fixed in v2.62.0.** See [benchmark and tuning](2026-12-benchmark-and-tuning.md).

When a tree model is scored one step ahead, the previous days' readings and rolling averages that reach back before the test period are replaced by zeros, although they had been measured. This distorts the one-step leaderboard for tree models, mostly to their disadvantage and mostly with short history.

- **Measured:** LightGBM one-step error as scored against the true inputs, same fitted model, 5 folds, 6 series each: at the default 14 days +15 % for temperature, +7 % for kW solar, +1 % for hot-water kWh and -2 % for spiky house load; at 30 days +1 % to +2 % for the first three.
- **Affects:** Default on for LightGBM, XGBoost and CatBoost in the one-step benchmark metrics and in tuning. It can change the winner where the one-step rank selects, that is for targets not declared non-negative or with a metric set by the user. Published forecasts are unaffected. Neural models get the real preceding rows.
- **Fix direction:** Score folds with the frame's own lag and rolling columns, or rebuild them with the preceding rows included, in both benchmark and tuning; benchmark only, no retrain of the published model, but rankings move.
- **Tests:** `test_audit_tree_models.py::TestFoldsKeepTheHistoryBeforeThem::test_lags_and_rolling_levels_are_values_the_sensor_had`, `test_audit_tree_models.py::TestFoldsKeepTheHistoryBeforeThem::test_repeating_yesterday_scores_the_day_to_day_change`

### 22. Scaled-error denominators (medium)

**Fixed in v2.62.0.** See [benchmark and tuning](2026-12-benchmark-and-tuning.md).

The scaled-error columns (MASE and seasonal MASE) divide by a different yardstick for tree models and for sequence models in the same test fold. Equal errors therefore show different scaled scores, mostly in the first fold of a short history.

- **Measured:** At the default 14 days, the first-fold seasonal yardstick for sequence models was 0.34 to 0.59 times the tree models' (16 training labels against 94), so an equal error averages a 12% to 32% higher seasonal MASE over the five folds. At 30 days with a 24 h horizon the average effect was between about 0% and 13%, and at 60 days under 2%.
- **Affects:** On by default in every benchmark that mixes tree and sequence backends, all sensor kinds. It can move the winner only where the one-step ranking selects: targets not marked non-negative, or a metric set by the user.
- **Fix direction:** Compute the scale once per fold from the fold's own training values for every backend; analytics and ranking only, no retrain.
- **Tests:** `test_audit_benchmark_protocol.py::TestOneScalePerFold::test_scale_does_not_depend_on_the_backend`

### 23. Tuning holdout reuses searched rows (low)

**Fixed in v2.62.0.** See [benchmark and tuning](2026-12-benchmark-and-tuning.md).

The 'Holdout Comparison: Default vs Tuned' figure is measured on rows the search had already scored its trials on, so the improvement it shows is not an out-of-sample result.

- **Measured:** All holdout rows had been used by the search. The bias was small: over 12 LightGBM runs of 12 trials the shown improvement exceeded that of the same fits on 15 unseen later days by only about 0.3 percentage points on average (single runs -4 to +4).
- **Affects:** Every tuning run, all backends. It affects the comparison shown on the Tuning tab, not the parameters chosen or any published value.
- **Fix direction:** Reserve the last 20% before the search starts, or label the figure as in-sample; analytics only, no retrain.
- **Tests:** `test_audit_tuning_and_parity.py::TestTuningHoldout::test_holdout_rows_are_new_to_the_search`

### 24. Untrained network in an early fold (low)

**Fixed in v2.62.0.** See [benchmark and tuning](2026-12-benchmark-and-tuning.md).

On short history the first test fold can leave a neural network nothing to train on. The app then scores a network with random weights and averages that score into the leaderboard.

- **Measured:** At the default 14 days and 24 h horizon, fold 1 had 16 training windows and trained on 0 (also 0 of 79 at 30 days with a 48 h horizon). For the default networks, LSTM and CNN, letting that fold train moved its error by 5% or less, about 1% of the average. DLinear's first-fold error fell from 597 to 127 on a temperature-like sensor, still far worse than seasonal naive's 3.4.
- **Affects:** All neural-network backends, any sensor kind, at the default 14 days of history or with a 48 h horizon on 30 days. Not reached at 30 days with a 24 h horizon. Production training is unaffected at these history lengths.
- **Fix direction:** Relax the purge when it would leave no training windows, or drop that fold for every model; it changes how a network trains only on very short history, so ordinary production models need no retrain.
- **Tests:** `test_audit_benchmark_protocol.py::TestScoredFoldsWereTrained::test_every_scored_fold_has_a_trained_network`

## What the models are trained on

### 25. Interval in progress as a model input (medium)

**Fixed in v2.65.0.** See [accuracy views, the comparison and the interval in progress](2026-12-accuracy-and-comparison.md).

For energy counters, a forecast issued part-way through an interval treats the use so far as that interval's full use. The value forecast for the next interval comes out too low; the rest of the day is barely affected.

- **Measured:** Simulated house counter, 30 min, 240 issue times spread evenly over the interval: next-interval forecast biased by -31% of mean use (LightGBM) and -16% (NLinear), -58% and -60% when issued in the first 5 minutes. In a separate 60-issue-time run, 24-hour error changed by at most 1.2%.
- **Affects:** Default for every cumulative target and every backend that uses recent values. Size depends on when in the interval the app happens to run, which is fixed by its start time. Power targets are hardly affected. If the counter has logged nothing yet in the new interval, the partial interval is not used at all.
- **Fix direction:** Inference only, no retrain. Do not simply drop the partial interval: that removed the bias but raised next-interval error by 21% (LightGBM) and 8% (NLinear); forecast the current interval from the last complete one and combine it with the use already measured.
- **Tests:** `test_audit_labels.py::test_counter_forecast_does_not_drop_early_in_an_interval`

### 26. Long gaps partly interpolated (medium)

**Fixed in v2.64.0.** See [what the models are trained on](2026-12-model-inputs.md).

A gap longer than the 90-minute limit is meant to stay empty, but its first 90 minutes are filled with a ramp towards the next reading. That invents labels nobody measured and lets a later reading alter earlier ones.

- **Measured:** Daily 7 kW car charger, 30 min, idle time declared as 0: mean label 56% above the true average, 14% with only this fixed; 3 idle half-hours a day labelled as drawing power.
- **Affects:** Default gap handling, every backend, non-cumulative targets only. Matters for appliances that sit idle for hours and for outages; a whole-house meter, solar and temperature moved by under 1% in the same test. Cumulative counters are not affected.
- **Fix direction:** Interpolate only gaps that fit wholly inside the limit; best done together with the time-average fix, which decides what an idle stretch means. Changes labels and lags, so it needs a retrain.
- **Tests:** `test_audit_labels.py::test_idle_load_is_not_labelled_as_running`, `test_audit_labels.py::test_long_outage_has_no_labels`, `test_audit_labels.py::test_reading_after_a_long_outage_does_not_change_labels_before_it`

### 27. Regularisation fixed in target units (medium)

**Fixed in v2.64.0.** See [what the models are trained on](2026-12-model-inputs.md).

Two of the tree models' brakes on over-fitting (LightGBM's early-stopping margin and the L1 penalty, which XGBoost shares) are fixed amounts in the sensor's own unit. A sensor whose readings vary by about 0.01 or less per interval is forecast with little daily shape, or as a constant.

- **Measured:** Same household load, default settings, only the unit changed: LightGBM 24 h error 0.52 sd at a spread of 1 unit, 0.60 at 0.03, 0.65 at 0.01 (daily swing down from 41 % to 13 % of the real one) and 0.74, a flat line, at 0.003. XGBoost: 0.59, 0.51, 0.66 and 0.80.
- **Affects:** LightGBM (margin and penalty) and XGBoost (penalty only), under every loss except Tweedie. Needs a small-unit sensor: water in m3, or a single small circuit in kWh per half hour. CatBoost has neither term. Whole-house kWh, kW, W and temperature sensors are not affected by this.
- **Fix direction:** Scale both constants by the training target's standard deviation, or standardise the target before a tree fit (which also cures the default-loss defect); changes the trained models, so it needs a retrain.
- **Tests:** `test_audit_tree_models.py::TestRegularisationAtAnyScale::test_forecast_is_the_same_in_litres_and_cubic_metres`

### 28. Log transform level (medium)

**Fixed in v2.64.0.** See [what the models are trained on](2026-12-model-inputs.md).

With the log transform on, the published forecast is the exponential of an average of logarithms, which lies below the true average. Values and daily totals come out low, most of all on the burst-type sensors the app recommends the option for.

- **Measured:** Ten daily retrain-and-publish runs, total forecast against measured. Seasonal profile on burst demand: 0.94-0.98 without the transform, 0.54-0.57 with it. LightGBM on a load in watts: 1.00-1.01 against 0.86-0.90. On a load in kWh per half hour the loss was only 1-5%.
- **Affects:** Opt-in (off by default), all backends. Size depends on the unit and the skew: large for watts or bursts, slight for small kWh values.
- **Fix direction:** Multiply the back-transformed forecast by a level factor estimated from measured against fitted totals, in the benchmark as well as in publishing; inference only, though the factor must be computed and stored with the model.
- **Tests:** `test_audit_tuning_and_parity.py::TestLogTransformLevel::test_level_with_the_transform`

### 29. Recency weighting missing in production (medium)

**Fixed in v2.64.0.** See [what the models are trained on](2026-12-model-inputs.md).

The recency half-life setting weights recent data only in the benchmark. The model that publishes is trained with equal weights, so the setting never changes the forecast and the ranked model is not the deployed one.

- **Measured:** The published forecast was identical bit for bit with the half-life at 0 and at 3 days, for LightGBM and NLinear. Had the weighting been applied 6 days after a change of pattern, NLinear's error would have been 9-70% lower (6 of 6 synthetic series); LightGBM's would not have improved (0.29-0.31 against 0.28).
- **Affects:** Opt-in (off by default); all backends that accept sample weights, trees and neural.
- **Fix direction:** Build the weights with one shared rule and pass them to every production and holdout fit; this changes training only for experiments that set the option, which then need a retrain.
- **Tests:** `test_audit_tuning_and_parity.py::TestRecencyWeighting::test_production_fit_is_weighted`

### 30. MAD outlier clip (medium)

**Fixed in v2.64.0.** See [what the models are trained on](2026-12-model-inputs.md).

The 'MAD (robust)' outlier setting, described as gentler on heavy-tailed data, cuts most real peaks from any target that mostly sits at a low background level. Training data, scores and forecasts all shrink, so the benchmark looks good.

- **Measured:** Share of 30-day total removed at 30 min: intermittent hot water 78% (default method 0.4%), house load 31% (0.0%), house load with overnight car charging 63% (0.0%).
- **Affects:** Opt-in: outlier_method set to mad (offered in Settings). All backends. Hits targets with a small non-zero background plus events, cumulative or not. Solar, temperature, on/off heat pumps and data that is mostly exact zeros are untouched.
- **Fix direction:** Never clip tighter than the default quantile method, or withdraw the option; correct the documentation. Changes labels for experiments using this setting only, which then need a retrain.
- **Tests:** `test_audit_labels.py::test_mad_keeps_the_use_of_an_intermittent_target`

### 31. load_subtract energy counter under a power target (medium)

**Fixed in v2.64.0.** See [what the models are trained on](2026-12-model-inputs.md).

When a daily energy counter is subtracted from a power target, the app takes energy per interval away from average power. Only part of the load is removed, so the forecast still contains most of what the user asked to exclude.

- **Measured:** House in kW with a 7 kW overnight car charger subtracted through its kWh counter: only 50% of the charger removed at 30 min and 8% at 5 min, leaving the net load 1.9x and 2.6x the true value.
- **Affects:** Opt-in: load_subtract with a cumulative source under a non-cumulative target. All backends. Counter under counter is correct.
- **Fix direction:** Convert the subtracted energy to average power when the target is not cumulative, or refuse the mix; leave alone anyone already compensating with scale. Changes labels for affected experiments only, which need a retrain.
- **Tests:** `test_audit_labels.py::test_energy_counter_is_fully_removed_from_a_power_target`

## Accuracy tab, day boundary and Forecast Comparison

### 32. Timezone of the end-of-today total (medium)

**Fixed in v2.65.0.** See [accuracy views, the comparison and the interval in progress](2026-12-accuracy-and-comparison.md).

The end-of-today total ends the day at midnight in the app's own timezone setting, which ships as UTC. If the user never set it, the day is cut at the wrong hour, although the app has read Home Assistant's timezone and could use it or warn.

- **Measured:** Exact forecast, true total 10.1 kWh, setting left at UTC: Sydney shows 3.6 before 11:00 and 13.6 after; Los Angeles 5.0 until late afternoon, then 15.0; Berlin and summer London 10.3, but 0.2 in the first hour after midnight. With the zone set: 10.0-10.1 throughout.
- **Affects:** Daily-reset running-total targets where the timezone setting was left at the shipped UTC and home is not on UTC, all backends. Large in the Americas, Asia and Australia; about 2 % in western Europe apart from the hour or two after midnight.
- **Fix direction:** Fall back to Home Assistant's timezone when the setting is unset, or warn on a mismatch; the total alone needs no retrain, but the same setting feeds calendar features, so changing the default for everything does.
- **Tests:** `test_audit_totals_and_accuracy.py::TestEndOfTodayInHomeAssistantsZone::test_default_timezone_ends_the_day_at_local_midnight_or_warns`

### 33. Clock changes in daily cumulative accuracy (medium)

**Fixed in v2.65.0.** See [accuracy views, the comparison and the interval in progress](2026-12-accuracy-and-comparison.md).

The Daily cumulative accuracy view cuts every past day with today's clock offset. After the clocks go back, each earlier day's final reading is taken just after the counter has reset, so a good forecast looks badly wrong for up to a month.

- **Measured:** Exact hourly forecasts on a 10 kWh/day London counter, 30-day window: end-of-day error 0.06 kWh before the October change, 8.57 kWh three days after, 4.88 at 14 days, 0.21 at 28 days. In spring: 0.43 kWh three days after.
- **Affects:** Opt-in view (one click) of the Forecast Accuracy tab, for daily-reset running-total targets without load_subtract in any zone with clock changes, all backends. The default per-interval view and the published accuracy sensor are not affected.
- **Fix direction:** Use the timezone's offset at each timestamp instead of one offset for the window; analytics only, no retrain.
- **Tests:** `test_audit_totals_and_accuracy.py::TestAccuracyAcrossAClockChange::test_exact_forecast_over_a_window_with_a_clock_change`

### 34. Quiet counters in daily cumulative accuracy (medium)

**Fixed in v2.65.0.** See [accuracy views, the comparison and the interval in progress](2026-12-accuracy-and-comparison.md).

The Daily cumulative accuracy view assumes nothing has been used today when the counter logged no reading in the interval the forecast was issued in, and it skips quiet target intervals. Counters that move rarely therefore show large errors for a good forecast, or no end-of-day figure at all.

- **Measured:** Exact forecasts on a 10.2 kWh/day hot-water counter with 78 % quiet intervals: error 3.19 kWh one hour ahead and zero end-of-day samples. A house counter in 0.5 kWh steps: end-of-day error 2.94 kWh; in 0.1 kWh steps: 0.05 kWh.
- **Affects:** Opt-in view of the Forecast Accuracy tab, for running-total targets without load_subtract whose counter is intermittent or coarse for its interval; also 60-minute intervals in half-hour zones (6.3 of 10 kWh in India). Dense counters are fine. All backends.
- **Fix direction:** Build the day's running total from the per-interval increments the default view already uses; analytics only, no retrain.
- **Tests:** `test_audit_totals_and_accuracy.py::TestDailyRunningTotalAccuracy::test_quiet_counter_has_an_end_of_day_error`, `test_audit_totals_and_accuracy.py::TestDailyRunningTotalAccuracy::test_quiet_counter_scores_an_exact_forecast_at_zero`, `test_audit_totals_and_accuracy.py::TestDailyRunningTotalAccuracy::test_reset_inside_the_last_bin_of_the_day`

### 35. Winter solar forecast taken for a running total (medium)

**Fixed in v2.65.0.** See [accuracy views, the comparison and the interval in progress](2026-12-accuracy-and-comparison.md).

In midwinter the Forecast Comparison mistakes a solar forecast given in kWh per interval for a running total, because most intervals are night zeros. It then differences the values, so a perfect external forecast scores worse than a poor app forecast.

- **Measured:** Simulated cloudy London PV, 30-day window ending 21 December: a perfect external forecast scored 0.069 kW against 0.024 for an app forecast 25 % low, and the app was named winner. Wrong for every window ending from about mid-November to mid-February; correct otherwise.
- **Affects:** Opt-in: external forecasts on power targets, with the external's unit an energy unit or unknown and its running-total option left on automatic. Mainly solar above about 50 degrees latitude in winter. Independent of the model backend.
- **Fix direction:** Require evidence of a real running total, such as long non-zero rises ending in a reset, or ignore zero-to-zero steps; analytics only, no retrain.
- **Tests:** `test_audit_totals_and_accuracy.py::TestComparisonOfASolarForecast::test_exact_forecast_wins_on_short_days`

### 36. Comparison actuals for counters (medium)

**Fixed in v2.65.0.** See [accuracy views, the comparison and the interval in progress](2026-12-accuracy-and-comparison.md).

For running-total sensors, the Forecast Comparison drops the use recorded after a quiet interval and in the reset interval. Its actuals are too low, so an exact forecast appears to read high in the running-total view.

- **Measured:** Exact forecasts: a 9.7 kWh/day hot-water counter showed only 7.1 kWh/day of actual use and a +1.24 kWh running-total error; a house counter in 0.5 kWh steps 3.1 of 10.1 kWh/day and +3.73; in 0.1 kWh steps 9.9 of 10.1 and +0.15.
- **Affects:** Opt-in: external forecasts on running-total targets without load_subtract. Severe for intermittent or coarse counters, about 1.5 % for dense ones. Independent of the model backend.
- **Fix direction:** Use the per-interval increments the accuracy tab already uses; analytics only, no retrain.
- **Tests:** `test_audit_totals_and_accuracy.py::TestComparisonOnACumulativeTarget::test_actuals_add_up_to_the_counters_use`, `test_audit_totals_and_accuracy.py::TestComparisonOnACumulativeTarget::test_exact_forecast_has_no_error_in_the_running_total_view`

### 37. Comparison actuals for power (medium)

**Fixed in v2.65.0.** See [accuracy views, the comparison and the interval in progress](2026-12-accuracy-and-comparison.md).

The Forecast Comparison checks power forecasts against the last reading in each interval, while the models are trained on, and the accuracy tab uses, the interval average. Variation inside the interval is counted as forecast error for every forecaster.

- **Measured:** A perfect forecast of a household power sensor (mean 0.43 kW, 1-minute readings, 30-minute grid) scored an error of 0.23 kW, against 0.00 on the accuracy tab. Two forecasts whose true errors are 0.083 and 0.171 kW were reported as 0.25 and 0.30.
- **Affects:** Opt-in: external forecasts on power and other non-cumulative targets, any backend. Worse for spiky loads than for solar (0.24 of 1.26 kW with cloudy PV read every 5 minutes).
- **Fix direction:** Average the readings in each interval for non-cumulative sensors and keep the last reading only for counters; analytics only, no retrain.
- **Tests:** `test_audit_totals_and_accuracy.py::TestComparisonOnAPowerTarget::test_forecast_of_the_bin_mean_has_no_error`

### 38. Typical demand baseline (medium)

**Fixed in v2.65.0.** See [accuracy views, the comparison and the interval in progress](2026-12-accuracy-and-comparison.md).

On the accuracy tab, the 'typical demand' that errors are divided by averages the sensor's raw log entries, not its intervals. Sensors that log more often when active get too high a typical value, so '% of typical' and the Good/Fair/Poor rating look better than they are.

- **Measured:** House power logged on changes of 10 W or more, else every 5 minutes: typical shown as 1241 W against 510 W over the scored intervals, so the same error reads 20 % (Fair) instead of 48 % (Poor). Evenly logged (60 s): 302 against 302.
- **Affects:** Default view of the Forecast Accuracy tab, for non-cumulative sensors that report on a change threshold (typical smart plugs and meters), all backends. The error itself, rankings and the published accuracy sensor are not affected.
- **Fix direction:** Average the absolute value over the same interval actuals the errors use; analytics only, no retrain.
- **Tests:** `test_audit_totals_and_accuracy.py::TestTypicalLevel::test_typical_level_is_the_mean_over_intervals`

## Seen, not pinned by a test

Found while checking the entries above and looked at once.

- `load_subtract` with a power sensor (`main.py:2636`, default in
  `preprocessing.py:451`): gaps are filled forward without limit, so a sensor
  that logs nothing while idle has its last running value subtracted all day.
  12.5 times the true energy was subtracted for a 0.1 kW load; larger loads
  exceed the violation limit and stop the run instead.
- Daily cumulative accuracy (`db.py:1655`, `db.py:1660`) compares a day's use
  with the raw meter level when `source_is_cumulative` is set and `reset_daily`
  is not: 6,203 kWh of error 12 hours ahead for an exact forecast. Fixed in
  v2.65.0 with finding 34: the day's total is summed from the use per
  interval, whatever the meter reads.
- Forecast Comparison's running-total view (`db.py:4228`) starts each day at UTC
  midnight whatever the local offset.
- The headline coverage figure (`db.py:2515`, pinned to the current model version
  by `web/app.py:3060`) counts only leads elapsed since the last retrain. It
  showed 76% while the published band held 62% over the whole horizon, so it hides
  finding 1.
- The all-versions band query (`db.py:2263`) keeps one retrain per lead rather
  than pooling them. Widening to it as it stands reached 74% coverage on a
  temperature-like target, against 81% with retrains pooled. Fixed in v2.60.0
  with finding 1.
- Bands use the plain sample quantile (`db.py:2293`, `benchmark/horizon.py:365`).
  By calculation an 80% band covers about 75% at the minimum of 10 errors per
  lead.
- Tree models are trained on a lagged covariate's reading from the interval being
  predicted (`main.py:907`). Fixing the scoring in finding 5 leaves this: with a
  lagged outdoor temperature the live-style 24 h error was 1.12 to 1.47 times that
  of the same model without the covariate.
- Gaps within `gap_max_minutes` are interpolated even for sensors that log only
  changes (`preprocessing.py:495`), where an empty interval means the value was held.
- A fold too short for any sequence window falls back to the flat feature table
  (`benchmark/runner.py:672`, `benchmark/runner.py:905`), a layout the backend never
  gets in production, and the fold still counts.
- By reading only: the provisional leader of a running benchmark is saved
  (`main.py:4497`) and restored after a restart without checking its status
  (`main.py:1918`), so an experiment in production with no pinned model could
  publish it.

Low severity, one check each:

- The pairwise table's p-value uses a normal approximation for a paired t statistic on 5 or fewer folds, so its p<0.05 star has a true false-positive rate of 12-30% (`main.py:4440-4462`).
- 'Interval coverage' in the published-forecast table cannot represent levels above 90%, so a well calibrated model looks under-covering at 95% or 99% (`benchmark/horizon.py:567-568`).
- Daily-total table sums partial days, and sequence backends lose the end of every fold, so the same forecast ranks above its tabular twin (`benchmark/runner.py:1027-1061`).
- Tuning's default and tuned MAE and their chart are in log(1+y) units when log_transform is on (by reading only) (`main.py:9853-9857`).
- Benchmark future-known features are indexed on supervised rows only, so calendar inputs are zero at label gaps in CV evaluation windows but not in training or production (`main.py:4908-4918`).
- On grids coarser than 60 minutes production seeds the recursion with fewer values than the longest rolling window, so served rolling features differ from trained ones and from the benchmark's (`main.py:8950-8952`).
- Production trains neural models with a different loss from the one benchmarked: tweedie becomes plain MSE, and quantiles are dropped for DLinear (`main.py:1175-1188`).
- Future values of step-shaped covariates (tariffs, schedules) are linearly interpolated, while their training history holds each value until it changes (`covariates.py:691-705`).
- With clear-sky irradiance enabled on a target that is not zero at night, the recursive forecast's lag and rolling inputs differ from training (`main.py:9155-9183`).
- The calendar timezone is not stored with the cached model, so changing it shifts the time-of-day features under a model trained on the old one until the next retrain (`main.py:3301`).
- output_activation: zscore clips forecasts at zero for signed targets when RevIN is not active (`main.py:61-125`).
- The benchmark's holdout refit ignores the experiment's tuned model_params, so the holdout chart can show a different model from the one ranked and deployed (by reading only) (`main.py:5288`).
- chronos_bolt's 'mean' point forecast is the median, so on mostly-zero targets it under-forecasts the level while the code documents it as the mean (by reading only) (`models/chronos_bolt_backend.py`).
- The 'typical day' and 'average' reference rows are refitted at every issue time while the backends stay frozen at the fold's training end, giving the references fresher data (`benchmark/runner.py:1296-1305`).
- A covariate's `aggregation` setting is accepted, validated and shown but never applied: every continuous covariate is averaged (`covariates.py:145`).

## Checked and found sound

- Lags, rolling statistics, periodic lags and `y_diff_1` use earlier rows only.
- Training ends before each test fold, `cv_embargo_periods` is honoured, and
  sequence training windows are cut inside the training slice.
- Scalers, early stopping, the Tweedie level correction and missing-value fills
  see training rows (or strictly earlier observations) only.
- The target's future block is blank in every window, and past-only statistics are
  used for per-window normalisation.
- The fixes for cumulative bands, the accuracy sensor (v2.52.4) and net actuals
  under `load_subtract` (v2.55.0) are in place on every reader they list. Forecast
  Comparison was not one of those readers (finding 36).
- MAE, RMSE, MASE, pinball and CRPS are computed correctly for the rows and scales
  they are given.
- `ds` means the start of the interval in labels, forecast log, actuals and the
  published sensors.
- Daily resets are labelled correctly across clock changes in London, New York,
  Sydney and Kolkata, within 0.5% of the counter's total.
- Not covered: forecast accuracy of `chronos_bolt` and `ttm` (pretrained weights
  unavailable), armv7, and live Home Assistant data.
