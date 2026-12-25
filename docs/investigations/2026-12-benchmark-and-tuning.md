# One basis of comparison in the benchmark and in tuning (v2.62.0)

**Status:** Shipped in v2.62.0. The mechanisms, the design choices and the
limits that remain, behind that release's CHANGELOG entries. It closes
findings 5 to 8 and 15 to 24 of the
[statistical-validity audit](2026-12-statistical-validity-audit.md).

A benchmark is a comparison, and so are a tuning search, the "vs Seasonal
Naive" figure and the note that compares the table's winner with the model
in production. Each of these compared things that had not been measured the
same way. This release puts both sides of each comparison on one basis.

Nothing a trained model is fed in production changes, so cached models are
kept (no `CACHE_SCHEMA_VERSION` bump). The exceptions are the backends that
are not trained: `arima`, `ets` and `theta` refuse a copy saved before
v2.62.0 and are refitted once, and `seasonal_naive`, `daily_profile`,
`chronos_bolt` and `ttm` forecast differently from the next tick. What moves
for everyone is the benchmark: scores, ranks, the published-forecast table,
tuning results and the comparison with the production model.

The pinning tests:

- `ml-forecast-lab/tests/unit/test_audit_baselines.py` and
  `tests/unit/test_history_before_window.py`: the reference, classical and
  pretrained backends;
- `tests/unit/test_audit_benchmark_protocol.py` and
  `tests/unit/test_benchmark_shared_basis.py`: rows, scales, issue times,
  days scored, the comparison with the production model, untrained folds;
- `tests/unit/test_audit_tree_models.py` (classes
  `TestFoldsKeepTheHistoryBeforeThem` and
  `TestLaggedCovariatesAreHistoryOnly`) and
  `tests/unit/test_scored_rows_are_forecast_rows.py`: what a tree backend
  is fed when it is scored and fitted in a fold;
- `tests/unit/test_production_verdict_blocks.py` and
  `tests/smoke/test_published_forecast_table.py`: the comparison with the
  production model;
- `tests/unit/test_audit_tuning_and_parity.py` (the tuning classes),
  `tests/unit/test_tuning_search_and_comparison.py` and
  `tests/smoke/test_tuning_result_display.py`: which trial is applied,
  what a neural trial is trained on and searched on, and the rows the
  comparison is measured on.

```bash
cd ml-forecast-lab/
python -m pytest tests/unit/test_audit_baselines.py tests/unit/test_audit_benchmark_protocol.py -v
```

---

## TL;DR

| Defect (live up to v2.61.0) | Observed | Fix |
| --- | --- | --- |
| The seasonal period was 48 steps at every interval | The "vs Seasonal Naive" reference looked back 12 h at 15 min and 2 days at hourly; its error was 14–53% above a true same-time-yesterday | One day in steps of `interval_minutes` unless a period is set for the model |
| `seasonal_naive` and `daily_profile` looked back one step less than the period | Every forecast one interval early, two on the second day | The look-back is exactly one period |
| History before the input window came from a tail saved at fit time | 90% of the context `chronos_bolt` saw was at the wrong time of day six hours after a retrain | Backends declare how much earlier history they read and get it from the grid directly before each window |
| `arima`, `ets` and `theta` were refitted on the future block's zero placeholders | Forecasts of a 1.17 kW load averaged 0.00, −1.10 and −0.24 kW | Each window is cut at `past_window_size` |
| A sequence backend was scored on the head of each test fold, a tabular one on all of it | 49 of 96 rows at 14 days and a 24 h horizon; 1 of 96 at a 48 h horizon | Each fold is given its horizon tail, so every row has a window |
| `mase` and `seasonal_mase` used a different scale per kind of backend | 16 training labels against 94 in the first fold; an equal error scored 12–32% higher | The scale is the fold's own training labels for every backend |
| Tabular and sequence backends thinned their own issue times | 117 scored forecasts fell to 46 once the reference backend was added | One list of issue times per fold |
| "Days scored" was a span | 44.9 days reported for 46 forecasts of one day each | The days of target a scored forecast covers, each counted once |
| The scored distribution of a point forecast had one width along the horizon | The published band widens with lead since v2.60.0 | Errors are scaled by lead in the evaluation too |
| A network was scored untrained on short history | 0 of 16 windows left to train on in the first fold | Without room for the validation purge, the windows before the validation tail train |
| A lagged covariate entered a tree backend's score with readings from after the issue time | See [Lagged covariates](#lagged-covariates-in-a-tree-backends-score) | Held at its last reading before the issue time, as the published forecast does |
| A fold's features were rebuilt from the fold alone | Daily lags and rolling statistics were 0.0 for the first day of every test fold and every training fold | Fold features keep the history before the fold |
| Tuning applied a different trial from the one its search preferred | See [Tuning](#tuning) | The trial with the best searched value is applied, and that value is stored |
| A neural trial was trained on past-only windows and searched on the one-step error | Search order ran opposite to the published-forecast score (rank correlation −0.41) | Trials use production's extended windows and the full-horizon score |
| The tuning holdout had been scored by the search | Every holdout row | Reserved before the search |
| "Consistently better" was said of equal models | 21% for a fixed challenger, 32% for the best of six, against 5% | Judged on issue days whose forecasts share no target, against the best of every candidate; see [The comparison with the production model](#the-comparison-with-the-production-model) |

## Reference, classical and pretrained backends

### The seasonal period is one day

`seasonal_naive`, `daily_profile`, `arima`, `ets` and `theta` take a
`seasonal_period` in steps, and its default was the literal 48 in each
backend, in the Models-page schema and nowhere tied to `interval_minutes`.
At 30 minutes 48 steps is a day. At 15 minutes it is 12 hours, so the
"same time yesterday" reference repeated the afternoon into the night; at
hourly it is two days.

`_apply_seasonal_period` (main.py) now sets the period after the overrides
on every path that creates or restores a model: the benchmark, the holdout
refit, the retrain, both cache-restore paths and the covariate analysis. A
period set for the model, on the Models page (`model_overrides`) or in the
experiment's `model_params`, is used as given; 0 or blank means one day, and
the Models-page default is now 0. Applying it on restore means a saved
`seasonal_naive` or `daily_profile` takes the new period at the next
forecast without a refit; they hold no fitted state the period would
invalidate.

One day is the only period the app can justify without looking at the data.
A weekly period would be a better reference for some sensors, but it needs
more history than the default 14 days hold, and the reference that the
skill figure is named after is yesterday.

### The look-back is exactly one period

Both baselines computed the look-back of step `h` (0-based) as
`h + 1 − period` positions from the end of the past block: one position
short. A forecast for 08:00 repeated the reading of 08:30 the day before,
and the recursion past the first period carried the shift forward, two
intervals on the second day. It is `h − period`. The test that pinned the
shift (`test_seasonal_naive_extended_window.py`) now pins a whole period.

### History from before the window

The input window is one day (`window_size` is capped at 48 steps). Seven
backends read further back: the two baselines when the period is longer
than the window, the classical ones for a refit over four seasons, and the
pretrained ones for their context (`context_length`, about ten days for
`chronos_bolt`). Each kept the last stretch of the training target at fit
time and put it in front of every window it was later given.

That stretch ends where training ended. A window cut hours later does not
start there, so the join skipped the readings in between and every earlier
value sat at the wrong time of day; in a benchmark fold the windows are
spread over days and the same stored tail was put in front of all of them.
For `chronos_bolt` six hours after a retrain, 90% of the context was
displaced.

A backend now declares how many earlier values it reads
(`history_before_window`) and `predict_sequence_with_context` supplies them
from the target on the complete grid the windows were cut from
(`history_before_windows`, models/base.py), one slice per window, ending
directly before the window's first row. The benchmark passes the window
frame's target, the retrain and the live forecast the frame they build
their windows from. The slice of a test window lies wholly before the
window, so it holds no label the window is scored on. Where a caller has no
grid (a frame without timestamps), the tail stored at fit time is used as
before.

### Classical backends read measured history only

Since v2.41.0 every sequence window is extended: a past block followed by
`future_periods` positions that carry known-future features, with zero in
the target channel. `seasonal_naive` was taught where the past block ends
in v2.38.6. The classical backends were not, and refitted AutoARIMA,
AutoETS and AutoTheta on a day of readings followed by a day of zeros. The
fitted trend ran to zero or below.

They now cut each window at `past_window_size`, which is saved with the
model. A copy saved without it cannot be read correctly and is refused on
load, so a classical production model is refitted once after the update
(the same mechanism as `seasonal_naive` copies from before v2.38.6).

### The fitted season is bounded

A classical backend refits on every window it forecasts. With a daily
season the cost of one refit, on four seasons of history, was measured as:

| Season (steps) | AutoARIMA | AutoETS | AutoTheta |
| --- | --- | --- | --- |
| 48 | 0.5–2 s | 0.07 s | 0.05 s |
| 96 | 0.9 s | 0.28 s | 0.14 s |
| 144 | 3 s | 0.49 s | 0.25 s |
| 288 | more than 90 s | | |
| none, 384 values | 0.1 s | 0.01 s | 0.14 s |

At a 5-minute interval a one-day season would make a benchmark of a few
hundred refits take hours. The automatic period is therefore fitted as a
season only up to 96 steps (`longest_automatic_season`). Past that the
period is kept as the look-back of the fallback forecast and the library
models are fitted without a seasonal term (`seasonal_fit=False`; ETS model
`ZZN`) on the last 384 values. They are then non-seasonal references, which
is stated in the model guide. A period set explicitly is fitted as given.
Before this release the same experiments fitted a 48-step season, four
hours at 5 minutes, which is not a season of anything.

## The benchmark

### Every backend is scored on the same rows

The one-step leaderboard scores each test row once: the forecast for that
row from everything before it. A tabular backend has a feature row for
every test row. A sequence backend needs a window, and an extended window
needs `future_periods` rows after its past block, so the fold's last
`future_periods − 1` rows had none. The scores were then head-trimmed to
the rows that had a window: 49 of 96 at 14 days of history and a 24-hour
horizon, 1 of 96 at 48 hours. The two kinds of backend were ranked on
different rows, and the always-added reference is a sequence backend, so
this was every benchmark.

The future block of a window reads only known-future features, by
timestamp, from the frame the caller built for the whole history. The fold
is therefore given the `future_periods − 1` grid rows after its last row
(`_with_horizon_tail`, runner.py) with their labels masked. Those rows are
never a window's past block and never its first label, so their values are
not read; they only make the positions exist. For the last fold the rows
lie after the end of the history, and `_run_benchmark` builds the
known-future frame that far: calendar and solar features are exact there,
and a covariate with known future values is held at its last value, as the
reindex in `compute_known_future_features` does for any gap.

The alternative was to trim every backend to the rows a sequence backend
could score. That throws away half of each fold on a short history, the
most recent half, to protect an equality that the tail gives for free.

The legacy path of the runner, for a frame without timestamps, still
head-trims; the app never takes it.

### One scale per fold

`mase` and `seasonal_mase` divide the fold's MAE by the error of a naive
forecast over the fold's training labels. The runner passed `y_train`,
which for a sequence backend had been replaced by its windows' labels: they
start `window_size` rows into the fold and stop `future_periods` rows
short. In the first fold of a 14-day history that was 16 labels against 94.
The fold's measured training labels are now kept before the replacement
and used for every backend.

### One list of issue times

The published-forecast table scores full-horizon forecasts from issue times
spread through each fold: every seventh row, at most 24 per fold. A tabular
backend took every seventh of the fold's rows whose horizon fits in the
history. A sequence backend took every seventh of its windows, which ended
`future_periods − 1` rows earlier, and was capped separately, so the even
thinning to 24 landed on different rows. The evaluation scores a cell only
where every forecaster has a distribution, so the times the two lists did
not share were dropped for everyone: 117 scored forecasts became 46 at 60
days of history.

`horizon_origin_positions` now produces the list once per fold for every
backend. A sequence backend, which after the change above has a window for
every row of the fold, returns the rows of its output at those times. A
window dropped for an unmeasured first label is missing for that backend
only, and that issue time is then left out for everyone, as before.

### Days scored

`evaluation_days` was the span from the first scored issue time to the end
of the last horizon. With 24 issue times per fold on a long history the
forecasts do not touch, and the span counted the days between them; it
could pass the 14-day evidence mark with three days of scored target. It is
now the number of distinct target times with a scored cell, in days. The
"fewer than 14 days" caution therefore shows more often, including on some
histories where it did not before.

### The scored distribution follows lead

CRPS needs a distribution, and a point forecaster's is its forecast plus
the quantiles of its earlier out-of-sample errors, grouped by the size of
the forecast (`level_conditioned_offsets`). Since v2.60.0 the published
band also divides each error by the usual error size at its lead and
multiplies it back at the new step's lead, because one width along the
horizon is too wide for the next step and too narrow for the last. The
evaluation now passes leads too, so the distribution that is scored is
built like the one that is published.

It groups leads in `lead_bucket` steps (six hours), where the published
band uses each step's own lead. The published forecast log holds a forecast
per tick, hundreds of errors per lead in 14 days. A benchmark has a few
issue times per fold, and the scale of a single step would rest on a few
tens of errors.

### A network is never scored untrained

Neural backends hold out the last 20% of their training windows for early
stopping and purge the `future_periods` windows before them, whose labels
overlap the validation inputs. In the first fold of a 14-day history there
are 16 windows: 3 for validation, and a purge of 48 that covers all the
rest. Training ran on no batch, the network kept its random initial
weights, and its score went into the leaderboard average.

When the purge would leave no training window, `_tail_val_split` now trains
on every window before the validation tail and logs that it did. Validation
is then not independent of training and early stopping is weaker; the
alternative for that fold is a network that was not fitted at all. The
split is unchanged wherever the purge leaves at least one window, so
production training on an ordinary history is unaffected.

Dropping the fold for every backend was considered. Whether a fold can
train a network depends on that network's validation split and horizon,
which the fold layout does not know, and the first fold is the one that
tells a short-history user the most.

## What a tree backend is fed when it is scored

A tabular backend is scored from rows of the model-ready frame. Two things
in those rows were not what a forecast has. The tests are
`tests/unit/test_scored_rows_are_forecast_rows.py` and the two classes of
`tests/unit/test_audit_tree_models.py` named in the audit note.

### Lagged covariates in a tree backend's score

A covariate of role `lagged` (the default) or `concurrent` has no forecast
of its own. When the app publishes, the recursive forecast holds such a
covariate at its last reading for every step, rebuilds its hour
interactions from that value and the step's own hour, and carries its
missingness flag along. The benchmark read the covariate's own row
instead: the reading from the interval being predicted for the one-step
score, and the readings from after the issue time for the published
forecast. A neural backend is not given those values, so a tree backend
was ranked on information nothing else had, and nothing has when it
publishes.

`_held_covariate_columns` (main.py) lists the columns concerned: the
fitted covariate columns that are neither computed from the clock or the
sun nor of role `future` or `both`, each with its indicator column where
it has one. The runner holds them (`hold_covariates_at_last_reading`,
features.py) in every test row of the one-step score, and
`recursive_tree_forecast` takes the same map for the published-forecast
score. The benchmark's holdout chart, the tuning folds and comparison
rows and the covariate analysis use the same rows. The benchmark logs the
held columns once.

Training rows keep the covariate's own reading, as the production retrain
fits them. The score therefore includes the cost of that difference
between training and forecasting, which is the cost the published
forecast pays.

| Series, 14 days, LightGBM | One-step MAE before | after | Published CRPS before | after |
| --- | --- | --- | --- | --- |
| Load with an unpredictable device's meter as covariate | 0.069 | 0.662 | 0.054 | 0.381 |
| Electric heating with outdoor temperature as covariate | 0.111 | 0.152 | 0.105 | 0.405 |

In the second case the winner of the table changes. A covariate that does
not move with the target within the interval costs nothing.

### Fold features keep the history before the fold

The runner builds each fold's matrix through a callback, which recomputed
the rolling statistics, the daily lags and `y_diff_1` from the fold's own
rows. Whatever reached back before the fold's first row was undefined and
reached the model as 0.0: the first day of the fold for the one-day lag,
two days for the two-day lag. Those readings had been measured.

- For a **test fold** the published forecast is computed from them, so the
  fold was scored on inputs no forecast has. LightGBM's one-step MAE over
  five folds of 14 days moved from 0.359 to 0.284 for a room temperature
  and from 0.067 to 0.061 for a household load once the fold kept its
  history.
- For a **training fold** the production retrain fits the frame's own
  columns, which were built on the complete grid and reach into the
  warm-up rows the frame is trimmed of. The fold was fitted on two days of
  zeros the production model never sees. With the history kept, LightGBM's
  published CRPS moved from 0.262 to 0.216 (temperature) and from 0.077 to
  0.057 (load) over three folds, and from 0.241 to 0.212 and 0.059 to
  0.057 over five.

`fold_features_with_history` (features.py) builds those columns once over
the target on the complete grid, with gaps causally imputed for feature
construction only, and `_fold_feature_builder` (main.py) gives every fold
its rows of that frame. A value depends only on readings before its row,
so a training fold reads nothing from its test fold: changing every
reading from a row onwards leaves the columns before it unchanged, which
the test pins. Without timestamps a fold is rebuilt from its own rows as
before.

## Tuning

The tests are the tuning classes of
`tests/unit/test_audit_tuning_and_parity.py`,
`tests/unit/test_tuning_search_and_comparison.py` and
`tests/smoke/test_tuning_result_display.py`.

### The applied trial is the one the search found

A study minimised one score and then applied another trial: the one with
the best average rank on one-step MAE, RMSE and MASE. Wherever the study
minimised anything else (CRPS on the published forecast, which is the
automatic choice for a non-negative or cumulative sensor, or a production
metric such as `rmse`) the two disagreed. On burst-type demand the applied
trial scored 18–39% worse than the default parameters in six of six runs.
The value the study minimised was stored nowhere, and `best_score` was
overwritten by a holdout MAE.

The score is now fixed once per study, by the first parameter set that is
fitted: CRPS on the published forecast where the leaderboard selects on it
and it can be scored, otherwise the production metric one step ahead. It
is stored for every trial (`objective`), named in the result
(`objective_label`), and the applied trial is its minimum. A trial that
cannot be scored on the study's score has no value and is never applied;
it is not ranked by another score among trials ranked by this one. The
default parameters are evaluated on the same fold and score before the
first trial (`default_objective`), and the Tuning tab says so when no
trial beat them.

### A neural trial is the model production trains

Tuning built its own windows for a sequence backend: the past block only.
The benchmark and the production retrain extend every window with the
known-future block. A trial was therefore a model with another input
shape, and without the future block its test windows gave no full-horizon
forecast, so the published-forecast score was never available and the
study fell back to the one-step error. For NLinear on burst demand the
study's order of ten trials ran opposite to their published-forecast
scores (rank correlation −0.41).

Tuning no longer builds windows. The runner builds each fold's extended
windows on the first fit of a study and keeps them for the later trials
(`precomputed_sequences`, now filled by the runner itself), from the
known-future features the retrain uses
(`_known_future_training_features`). The comparison refits train on
`_build_training_windows`, the retrain's own builder.

### Rows held back for the comparison

The "Default vs Tuned" comparison refits both parameter sets on the first
80% of the rows and compares them on the last 20%. The study's single
fold had scored every trial on those same rows, so the improvement shown
was measured where the parameters were chosen.

The study now runs on the first 80% only (`TUNING_SEARCH_FRACTION`) and
the comparison rows are new to it. When 80% of the history is too short
to be searched the way the experiment is ranked (no training window for a
sequence backend, or no published forecast to score) and the whole
history is long enough, the study takes every row: the parameters applied
matter more than the figure beside them. The result then carries
`comparison_scope: in_sample` and the tab titles the chart "In-sample
Comparison" and says the improvement is optimistic.

The comparison stays one step ahead, on MAE. Where the study minimised
another score the tab says that the two can point in different
directions: parameters chosen for the whole published forecast need not
have the lower error on the next interval.

## The comparison with the production model

Under the published-forecast table the Results tab says whether the top
model beat the promoted model "consistently". The verdict came from a
bootstrap over issue days of the paired per-forecast CRPS difference. It
was wrong for equally good models far more often than the one in twenty
its 95% interval states, for two reasons.

- **Issue days are not independent.** A forecast issued today and one
  issued tomorrow are scored on many of the same hours whenever the
  horizon reaches past midnight, which the default one-day horizon does.
  Resampling days as if independent gives an interval that is too narrow.
- **The top model is chosen on the same scores.** The best of several
  equally good models beats any fixed model by more than one named
  beforehand does.

The tests are the `TestProductionComparison` class of
`tests/unit/test_audit_benchmark_protocol.py`,
`tests/unit/test_production_verdict_blocks.py` and
`tests/smoke/test_published_forecast_table.py`.

### Blocks that share no target

`independent_issue_days` (horizon.py) keeps whole issue days whose
forecasts share no target: a day is kept when it starts at or after the
end of the last forecast of the day kept before it. With a one-day
horizon and forecasts issued through the day that is every second day;
with two days, every third; where the last forecast of a day ends by
midnight, every day. Whole days are kept so the kept forecasts are issued
at every time of day the full set is. `HorizonEvaluation.horizon_days`
carries the reach of a forecast from the evaluation to the comparison.

The verdict is a sign-flip randomisation test on the mean difference of
each kept day. Between equally good forecasters a block mean is as likely
to fall on either side of zero whatever the other blocks do, so the
observed studentised mean is set against the values the same block means
give under every assignment of signs (all of them up to 14 blocks, 8,192
seeded draws beyond). No variance is estimated from a handful of blocks,
and the result is the same on every run.

Six blocks are the least that can reach one in twenty (`2^5 = 32`
arrangements up to an overall sign), so with fewer the verdict is
`insufficient` and the tab says how many days it has and how many it
needs. At the default 14 days of history a benchmark gives about five
such days: the tab no longer calls a difference either way there.

### The best of several

Every other candidate on the table goes into the test with the top model.
Under each assignment of signs the largest studentised difference shown
by any of them is recorded, and the top model's own has to exceed what
that maximum reaches 19 times in 20 (the max-T method). Reference
forecasts are not candidates and are left out. `better` and `worse` also
require the sign of the difference over every shared issue time to agree,
so the sentence never contradicts the percentage beside it.

A result stored by an earlier version has no `n_blocks`; the tab repeats
its percentage but not its verdict, and suggests running the benchmark
again.

### Measured

Equally good models called "consistently" different, in simulated tables
with day-level and slot-level noise (2,000 tables per cell after, 120–300
before):

| Horizon | Models | History | Before | After |
| --- | --- | --- | --- | --- |
| 1 day | fixed challenger | 30–60 days | 12–17% | 4.1–5.0% |
| 1 day | best of 12 | 30–60 days | 27–39% | 1.2–1.9% |
| 2 days | fixed challenger | 30–60 days | 20–30% | 4.3–5.0% |
| 2 days | best of 12 | 30–60 days | 36–51% | 1.2–1.7% |
| either | either | 14 days | 21–57% | no verdict |

Through the benchmark itself, with two stub models of equal skill: 5.5%
at 30 days, 6.3% at 60 days and 7.7% at 45 days with a two-day horizon
(300–400 benchmarks each).

What the stricter rule costs, as the share of simulated tables with a
one-day horizon in which a model that is really better is called so:

| Its loss is lower by | Models | 30 days | 60 days |
| --- | --- | --- | --- |
| 30% | alone or best of 12 | 100% | 100% |
| 10% | alone | 61% | 90% |
| 10% | best of 12 | 22% | 64% |
| 5% | alone | 18% | 36% |

## What it costs

- **Benchmark.** Sequence backends are scored on every test row, 96
  instead of 49 per fold at 14 days and a 24-hour horizon, so their
  per-fold prediction roughly doubles; training is unchanged. Fold
  features are built once per run (about 50 ms) and holding the covariates
  takes under 2 ms per fold.
- **Classical backends.** Bounded as described above; at a 5-minute
  interval they are faster than before.
- **The verdict.** Milliseconds.
- **Tuning.** Unchanged. Six trials on 30 days at 30 minutes took 21 s
  for NLinear (26 s before) and 8 s for LightGBM (8 s before) on four x86
  cores: a neural trial now trains the full-horizon model, and the runner
  builds the fold's windows once per study.

## Limits that remain

- A covariate of role `future` or `both` is still scored with its
  measured values standing in for the forecast it will be given. The
  benchmark has no archive of past forecasts to score with.
- A sensor's readings and a held covariate are taken from the grid; where
  the target has gaps the rebuilt lags of a fold differ slightly from the
  recursive forecast's own lag buffer.
- The verdict's blocks are independent in the targets they are scored on.
  A difference between two models that persists from day to day for
  another reason (one model is better in a weather regime that lasts a
  week) is not independent across blocks. With a day-to-day correlation
  of 0.3 in the simulated difference the false-alarm rate was 10% for a
  fixed challenger and 5–6% for the best of 12; with 0.6, about 20%.
  Leaving one more day between blocks brings the first to 6% and costs a
  third of the power at 30 days.
- All blocks of one fold share a fitted model. The benchmark-level rates
  above (5.5–7.7%) include that.
- Tuning trains each neural trial for at most 30 epochs, so the search
  favours settings that train quickly; the comparison and the retrain use
  the full budget.
- The tuning comparison is one step ahead on MAE whatever the study
  minimised.
- Every size in this note was measured on synthetic series.
