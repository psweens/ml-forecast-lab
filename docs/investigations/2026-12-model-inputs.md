# What the models are trained on (v2.64.0)

**Status:** Shipped in v2.64.0. The mechanisms, the design choices and the
limits that remain, behind that release's CHANGELOG entries. It closes
findings 3, 4, 9 and 26 to 31 of the
[statistical-validity audit](2026-12-statistical-validity-audit.md).
Finding 25 (the interval in progress as a model input) is not in this
release; it shipped in v2.65.0, see [Not in this release](#not-in-this-release).

v2.60.0 and v2.62.0 corrected what is done with a forecast: its band, its
totals, how it is scored and compared. This release corrects what goes in:
the label of each interval, the scale a model sees it at, and the level a
transformed forecast comes back at.

Every cached model is retrained once (`CACHE_SCHEMA_VERSION` 4 → 5): labels,
tree targets, neural input scaling and sample weights all change what a
model is fitted on. For a sensor recorded once per interval the feature
matrix, the row count and the sliding windows are unchanged, so the
gap-free invariant holds for the data; what a tree or a per-window
normalised network makes of the same data still moves.

The pinning tests:

- `ml-forecast-lab/tests/unit/test_audit_labels.py` and
  `tests/unit/test_held_state_labels.py`: labels, gaps and the grid a
  forecast is scored against;
- `tests/unit/test_audit_tree_models.py` (classes
  `TestDefaultLossAtAnyScale` and `TestRegularisationAtAnyScale`) and
  `tests/unit/test_tree_target_standardisation.py`: tree backends in any
  unit;
- `tests/unit/test_audit_tuning_and_parity.py` (classes
  `TestChannelsConstantOverThePastWindow`, `TestLogTransformLevel` and
  `TestRecencyWeighting`), `tests/unit/test_instance_norm_scale_floor.py`,
  `tests/unit/test_log_transform_level.py` and
  `tests/unit/test_production_recency_weights.py`;
- `tests/unit/test_outlier_mad_clip.py` and
  `tests/unit/test_load_subtract_energy_under_power.py`.

```bash
cd ml-forecast-lab/
python -m pytest tests/unit/test_audit_labels.py tests/unit/test_held_state_labels.py -v
```

---

## TL;DR

| Defect (live up to v2.63.0) | Observed | Fix |
| --- | --- | --- |
| An interval's label was the plain mean of the recorder's rows | Switching loads labelled at 1.2 to 5 times their average power | The time average of the state the sensor held, in the label and in the grid forecasts are scored against |
| The first `gap_max_minutes` of a long gap were filled with a ramp | A car charger idle all day labelled 56% above its average | A gap is filled only when all of it fits within the limit |
| Tree backends fitted the target in its own unit | A load in W: XGBoost a constant 12 MW, LightGBM a flat line, CatBoost 96% low | Fitted on the standardised target; the same model in W, kW and kWh |
| Per-window normalisation divided a flat input by almost zero | DLinear, NLinear, TiDE and CycleNet at 3 to 4 times the error of repeating yesterday | Each non-target channel's divisor is floored at its spread over the training windows |
| `expm1` of a forecast made in log space was published as it was | Published forecasts up to 36% low | One level factor per fitted model, from in-sample forecasts of the published kind |
| `recency_half_life_days` reached the benchmark only | The published forecast was bit-identical at a half-life of 0 and of 3 days | One rule for the weights, passed to every fit |
| The MAD clip used 3.5 MADs without the 0.6745 and had no floor | 31% to 78% of a month's total clipped away | The modified z-score, and never inside the quantile bounds |
| A counter's use per interval was subtracted from average power | Half of a subtracted load removed at 30 minutes, a twelfth at 5 | Converted to a rate unless `scale` is set |

## Labels

### The time average of the held state

Home Assistant's recorder stores a sensor when its value changes. The value
then holds until the next record. `resample_to_grid(method='mean')` took
the mean of the rows that fell in each interval, which is the interval's
mean only for a sensor that records at an even rate. A load that reports
every few seconds while it runs and once when it stops contributes many
rows near its running power and one at zero.

`preprocessing.held_state_mean` integrates the step function instead: each
record's value weighted by the time until the next record or the end of the
interval, with the state carried in from before the interval. This is the
definition Home Assistant's own statistics use for `mean`. Three switching
loads read every 20 seconds and stored on change, 30-minute intervals
(`test_audit_labels.py`, mean label over true mean):

| Load | v2.63.0 | v2.64.0 |
| --- | --- | --- |
| 2 kW for 10 minutes in 30, noisy while on | 2.90 | 1.000 |
| 3 kW for 3 minutes in 30 | 5.00 | 1.000 |
| 3 kW for 25 minutes in 60, across the interval boundary | 1.22 | 1.000 |

The audit's simulated appliances were 3.0 times (fridge), 1.7 times (heat
pump) and 4.8 to 9.1 times (immersion heater) too high; a whole-house
meter, solar and temperature were within 1% then and are now.

An interval over which one value held is that value exactly (the weighted
mean is clipped to the range of the values it is taken over, so rounding
cannot move it), and a sensor recorded once per interval at its start
gets the labels it had. The method applies wherever the pipeline averages
recorded states: the target, a non-cumulative `load_subtract` sensor, and
the data-quality report's shape diagnostics. Cumulative targets are summed
from differences and are not touched.

### What counts as a gap

With rows averaged, an interval with no row in it was a gap. With the state
held it is not: the sensor had a value throughout. Two things still make an
interval unmeasured:

- the sensor was `unavailable` or `unknown`. Those records are kept as
  "no value from here to the next record"; before, they were dropped and
  the interval took whatever rows remained;
- the sensor recorded nothing for so long that more than `gap_max_minutes`
  of whole intervals are empty. The whole stretch, from the record before
  it to the record after it, is then unknown.

An interval needs the state known for at least half of its length
(`MIN_KNOWN_FRACTION`): the mean of the few seconds before a sensor went
quiet is not the mean of the half-hour.

The second rule is a choice, and it has a cost. Home Assistant's model says
a silent sensor is holding its value, and for a charger idle at 0 W
overnight that is true. But a recorder outage, a restart or an integration
that died without writing `unavailable` is also silence, and holding
through it invents hours of flat labels. `gap_max_minutes` already meant
"how long a gap may be before it is not trusted", so the same number now
bounds how long a silence is taken as a hold. The cost: a sensor that
legitimately says nothing for hours has no labels there, and its model
never sees it idle. That was already so before this release (those
intervals had no rows), and the remedy is the one that existed: **Idle
value** with **Non-negative target** on, which declares every unmeasured
interval idle. `gap_handling: ffill` holds through everything, as it always
did.

### Long gaps are left whole

`interpolate` ran `Series.interpolate(limit=max_steps,
limit_direction='forward')`, which fills the first `max_steps` intervals of
a gap of any length with a ramp towards the reading that ends it. Those are
values nobody measured, and a later reading changed earlier labels.
`_bridge_short_gaps` fills a gap between two measured intervals only when
the whole of it is within the limit. A gap still open at the end of the
series is held at the last value while it is within the limit (the live
edge: the newest interval is usually still without a record), and the head
takes the first measured value under the same condition.

### The grid forecasts are scored against

The Forecast Accuracy and Forecast Comparison tabs, the accuracy sensor and
the band's residual pool join the forecast log to a per-interval grid built
in SQL from the stored states, with `AVG(value)`. Left alone, a model
trained on time averages would have been scored against row means.
`db._materialise_held_state_grid` builds that grid with `held_state_mean`
under the same rule, including the experiment's `gap_max_minutes`
(`set_actuals_gap_limit`, set at every history fetch). Nothing is
interpolated there: a forecast is scored against what was measured.
Net-of-subtraction tables already hold one row per interval and keep
`AVG`.

## Tree backends fit the standardised target

LightGBM, XGBoost and CatBoost were given the target in the sensor's unit.
Four of their settings are amounts in that unit: the Huber threshold (the
default loss), the L1 penalty on leaf values, LightGBM's early-stopping
margin, and the value XGBoost starts boosting from (0.5). In W every
residual is far past a threshold of 1, so the gradient is a constant ±1 and
the fit crawls; a target with readings around 0.01 is penalised into a
constant.

`models.base.tree_target_standardisation` returns the training target's
mean and standard deviation, each tree backend fits on
`(y − mean) / sd` and `tree_prediction_in_target_units` undoes it. Every
unit-bound setting is then a number of standard deviations, and the fit
does not depend on the unit or on an offset. Sample weights, validation
targets and early stopping all see the standardised values. The Tweedie
objectives are left alone: they need the non-negative target itself, and
their level is handled by `log_link_level_scale`. The centre and scale are
saved in the model's training metadata; a model without them predicts as
it did.

Standardising was chosen over scaling the three constants because it also
fixes the start value, covers settings a user passes through
`model_params`, and is one rule for three libraries.

Day-ahead forecasts in the app's benchmark, household load, 3 folds; CRPS
in standard deviations of the target and bias of the forecast total:

| Series | Backend | CRPS v2.63.0 | CRPS v2.64.0 | Bias v2.63.0 | Bias v2.64.0 |
| --- | --- | --- | --- | --- | --- |
| Load, W | LightGBM | 0.458 | 0.230 | −8% | −3% |
| Load, W | XGBoost | 319 | 0.205 | (constant) | −5% |
| Load, W | CatBoost | 0.588 | 0.232 | −96% | −6% |
| Load, kW | LightGBM | 0.238 | 0.230 | −3% | −3% |
| Load, kW | XGBoost | 0.201 | 0.205 | −5% | −5% |
| Load, kW | CatBoost | 0.338 | 0.232 | −32% | −6% |
| Room temperature, °C | XGBoost | 21.5 | 0.152 | (constant) | 0% |
| Room temperature, °C | CatBoost | 1.04 | 0.186 | −52% | 0% |

The v2.64.0 column is the same to three figures in W, kW and kWh per half
hour, which is the property the tests pin. CatBoost was low in every unit.
Under the Huber loss it starts boosting from zero and not from the target
mean, and on the standardised target zero is the mean; whether that is the
whole cause was not isolated.

The threshold now sits at one standard deviation, which on a target that
is zero most of the time is a different regime from one unit. Five draws
each of a solar series and an intermittent hot-water load, mean ratio of
v2.64.0 to v2.63.0:

| Series | Backend | CRPS | MAE | RMSE | Bias before → after |
| --- | --- | --- | --- | --- | --- |
| Solar, kW | LightGBM | 1.00 | 1.00 | 1.01 | −2% → −3% |
| Solar, kW | XGBoost | 0.99 | 0.99 | 1.00 | −19% → −18% |
| Solar, kW | CatBoost | 0.97 | 1.01 | 0.87 | −44% → −18% |
| Hot water | LightGBM | 1.01 | 0.98 | 0.98 | −32% → −27% |
| Hot water | XGBoost | 1.00 | 1.19 | 0.96 | −56% → −16% |
| Hot water | CatBoost | 1.01 | 1.21 | 0.94 | −72% → −26% |

On the intermittent load XGBoost and CatBoost move from a near-median fit
towards the mean: the total is much closer, RMSE falls, CRPS is unchanged
and MAE rises by a fifth. An experiment ranked on MAE can therefore rank
them lower than it did. Single draws of the solar series moved between 7%
better and 14% worse (LightGBM's CRPS on one draw: 0.246 → 0.281); the mean
over five draws did not move, so a difference seen on one benchmark of one
sensor is not evidence either way.

## Per-window normalisation: a floor on the scale

Backends with reversible instance normalisation subtract each channel's
mean over the past block and divide by its standard deviation there,
`sqrt(var + eps)`. A channel that is flat over the past block and not over
the future one (the weekend flag on a Friday, a 36-hour maximum, a rain
forecast after a dry day) is divided by `sqrt(eps)`, and so is a channel
with no known future, which holds a zero placeholder there. Those positions
reached the network hundreds or thousands of units out. Backends that read
the future block through a linear map (DLinear, NLinear, TiDE, CycleNet)
passed that straight to the output.

`_RevIN` now carries a per-channel `scale_floor` buffer, set at fit from
the spread of each channel over the training windows' past blocks
(`instance_norm_scale_floor`). The divisor of a non-target channel is
`max(window sd, floor)`, so no input is further from zero than its distance
from the window mean in units of its usual spread. The target channel keeps
the window's own scale, because the prediction is multiplied back by it. A
channel that never varied in training gets a floor of 1.0. The buffer is
saved with the checkpoint; a checkpoint without it loads zeros and behaves
as before, though the schema bump means none is loaded in practice.

The alternative was to stop feeding placeholders for channels with no known
future. That changes the window layout for every backend and still leaves
the weekend flag, so the floor came first.

The app's benchmark, household load, default epochs; CRPS in standard
deviations (repeating yesterday scores 0.287):

| Backend | W, v2.63.0 | W, v2.64.0 | kW, v2.63.0 | kW, v2.64.0 |
| --- | --- | --- | --- | --- |
| DLinear | 1.19 | 0.277 | 0.655 | 0.275 |
| NLinear | 0.887 | 0.249 | 0.275 | 0.254 |
| TiDE | 1.14 | 0.282 | 0.762 | 0.284 |
| CycleNet | 1.08 | 0.275 | 0.668 | 0.276 |
| CNN | 0.505 | 0.484 | 0.490 | 0.480 |
| LSTM | 0.518 | 0.521 | 0.506 | 0.516 |

## Log transform: the level of the forecast

A model fitted to `log1p(y)` forecasts the mean of the logarithm. `expm1`
of that is the geometric mean, which is below the arithmetic mean by a
factor of `exp(σ²/2)` for log-normal scatter. Every published value and
every total summed from them was low.

The correction is one multiplicative level factor per fitted model:
`Σ measured / Σ max(expm1(forecast), 0)` over forecasts the model makes for
rows it was fitted on (`preprocessing.log_level_factor`), clipped to 0.5
to 4. It is a ratio estimator in the manner of Duan's smearing: it assumes
nothing about the residual distribution and leaves the forecast's shape
alone.

Which in-sample forecasts matters. For a tabular backend the obvious choice
is the one-step fitted values, and it under-corrects: the published
forecast is recursive, its later steps regress towards the conditional mean
of the log, and their scatter is that of a many-step forecast, not of a
one-step one. `benchmark.runner.tabular_log_level_factor` therefore makes
whole-horizon recursive forecasts at up to 24 issue times inside the fitted
rows and levels those. Published-forecast bias in the app's benchmark,
LightGBM, 48 steps, 42 days, mean of 4 seeds:

| Series (log scatter, autocorrelation) | No factor | One-step factor | Published-style factor |
| --- | --- | --- | --- |
| sd 0.8, none | −30% | −2% | +1% |
| sd 0.6, 0.6 | −21% | −8% | +1% |
| sd 0.8, 0.9 | −29% | −22% | 0% |

A sequence backend's dense multi-horizon output on its training windows is
already of the published kind, so its factor comes from that (all horizons;
an evenly spaced subsample of up to 512 windows in production, 48 for the
classical and pretrained backends whose predictions are costly). The same
three series, two seeds each, mean bias and its range over the six runs:

| Backend | No factor | With the factor |
| --- | --- | --- |
| NLinear | −10% (−20% to +2%) | +3% (+1% to +6%) |
| CNN | −31% (−36% to −24%) | −4% (−9% to −1%) |
| Seasonal profile | −20% (−25% to −13%) | 0% (−6% to +4%) |

NLinear was already level on the most persistent series (+2% without the
factor) and came out at +6% with it: the factor is estimated in sample and
carries that error.

The factor is computed once per fit and travels with the model: in the
cache entry and its saved metadata (`log_level_factor`, 1.0 for anything
saved without it), in the forecast dump, and in the benchmark, where each
fold's factor is applied to its in-sample predictions, its test predictions
and its horizon forecasts through `level_log_forecast` so that scores stay
in the space they were computed in. The published forecast is multiplied
after `expm1` and the clamp at zero, and the recursion itself stays on the
model's own output. With `log_transform` off nothing runs and nothing
moves.

What it does not do:

- One factor for the whole horizon. Where the scatter grows with lead the
  first steps are over-corrected and the last under-corrected; the total
  over the horizon is right.
- It is estimated in sample, from at most 24 issue times for a tabular
  backend. With 14 days of history one series in the tests came out 8%
  high.
- A forecast at the level of the mean has a higher MAE than one at the
  median: 5% to 9% in the runs above, with CRPS within 1%.
- A factor at either limit is logged as a warning with advice to turn the
  transform off: a log standard deviation above about 1.7 is not a sensor
  the transform suits.

## Recency weights reach every fit

`recency_half_life_days` built exponential weights inside the benchmark's
fold loop. `_retrain_and_cache`, production inference and the holdout chart
fitted without them, so the benchmark ranked a model that was never
deployed. `features.recency_weights` is now the one rule (mean one, a row
one half-life older counts half) and `window_recency_weights` maps it onto
sequence windows, each kept window taking the weight of the row its labels
occupy. Covariate-analysis fits remain unweighted.

## The MAD outlier clip

Two defects. The Iglewicz-Hoaglin rule is on the modified z-score,
`0.6745 · |x − median| / MAD`; the code compared `|x − median| / MAD` with
3.5, a band of 2.4 standard deviations that cuts 2% of a normal sample. And
on a target that sits at a background level most of the time the MAD
measures the background alone, so `median + k · MAD` lies just above it and
every real draw was clipped to that.

The bound is now `3.5 / 0.6745` MADs and never inside the bounds the
`quantile` method would use, so `mad` can only clip less than `quantile`
does. Share of a 30-day total removed before: intermittent hot water 78%,
house load 31%, house load with overnight charging 63%; now at most what
`quantile` removes (0.4%, 0.0%, 0.0%). An honest reading of the result:
the option is close to redundant. It stays because experiments already
select it.

## An energy counter under a power target

`load_subtract` differences a cumulative source to use per interval (kWh)
and subtracted that from a target that is an average rate (kW). The
fraction removed was `interval_minutes / 60`. The use is now multiplied by
`60 / interval_minutes` first when the target is not cumulative and the
entry has no `scale`. An entry with `scale` is applied as it was, since
the user's factor may already contain the conversion; the log line says
which was done. Counter under counter, and rate under rate, were right and
are unchanged.

## XGBoost's Tweedie level after a restart

Not an audit finding; found while adding the standardisation to the saved
metadata. The Tweedie level correction of v2.58.0 (`level_scale`) is kept
in a tree backend's training metadata, and `XGBoostModel.save` wrote only
three named keys of it. A reloaded model predicted without the correction
until its next retrain. The save now writes `target_center`,
`target_scale` and `level_scale`; LightGBM and CatBoost already kept their
metadata whole. `test_tree_target_standardisation.py` saves and reloads
each tree backend and compares forecasts.

## What it costs

- **A retrain with `log_transform` on** forecasts some of its training
  data again: up to 24 recursive whole-horizon forecasts for a tabular
  backend, up to 512 windows for a network, 48 for a classical or
  pretrained backend, where each window costs what a forecast does.
  Nothing runs with the transform off.
- **The accuracy grid** is built in Python from the stored states instead
  of by an SQL aggregate: about 1.5 times as long (0.45 s against 0.28 s
  for 14 days of a sensor recorded every 5 seconds, 2.2 s against 1.4 s at
  one record a second, on the development machine).
- **Standardising and the scale floor** cost one pass over the training
  target and the training windows per fit.

## After the update

- **Retrain.** Every experiment retrains on its first run. Until it has,
  no forecast is published from the old model.
- **Past forecasts are scored against the new grid.** For a sensor whose
  labels moved, forecasts made before the update were at the old level and
  now show a large error on the Forecast Accuracy tab until they age out.
- **Bands.** The band is sized from 14 days of the same model's forecasts
  (v2.60.0). For up to that long the pool holds forecasts made before the
  update, whose errors against the new grid are large where the forecast
  moved (on-change sensors, tree models on a W sensor, `log_transform`).
  The band is then wider than it needs to be, never narrower. Restricting
  the pool to forecasts made since the update was considered and rejected:
  for the first day it would size most of the horizon from the short leads
  alone, which is the defect v2.60.0 removed.
- **Replay bundles** captured before v2.64.0 replay to a different
  training frame for a sensor that is not recorded once per interval. That
  is the change, not a regression.

## Not in this release

- **Finding 25, the interval in progress.** A forecast issued part-way
  through an interval treats a counter's use so far as the whole
  interval's. The fix is at inference only and needs no retrain, so it
  shipped separately, in v2.65.0: the interval is completed with the use
  of the interval before it for the share still to come. Completing it
  from the model's own forecast, the plan when this note was written,
  measured no better and costs a second pass through the model
  ([the measurement](2026-12-accuracy-and-comparison.md#which-completion)).
- **CNN and LSTM forecast 17% to 20% low on a load in W and not in kW**
  (bias −17%, −19% against −1%, −1% above; this release moves neither). It
  is not one of the audit's findings. The cause is the threshold of the
  neural Huber loss, which was 1 in the sensor's unit; the early-stopping
  margin is relative and plays no part. Fixed in v2.66.0 for every neural
  backend ([the note](2026-12-neural-loss-units.md)).

## Limits that remain

- The target channel's `eps` in per-window normalisation is still an
  amount in the sensor's unit.
- A channel with no known future still holds a placeholder in the future
  block. With the floor it is bounded (minus the window's level in units of
  the usual spread), not removed.
- Continuous covariates are still the plain mean of their rows per
  interval; only the target and subtracted sensors are time averages.
- A sensor silent for longer than `gap_max_minutes` has no labels there
  unless an idle value is declared ([What counts as a gap](#what-counts-as-a-gap)).
- Labels at the live edge rely on the last state being carried to the
  current time.
- The level factor is a single in-sample number per model
  ([Log transform](#log-transform-the-level-of-the-forecast)).
