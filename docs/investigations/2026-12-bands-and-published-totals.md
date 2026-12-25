# Prediction bands and published totals (v2.60.0)

**Status:** Shipped in v2.60.0. The mechanisms, the design choices and the
limits that remain, behind that release's CHANGELOG entries. It closes
findings 1, 2 and 10 to 14 of the
[statistical-validity audit](2026-12-statistical-validity-audit.md).

Nothing a model is fed changes, so cached models are kept (no
`CACHE_SCHEMA_VERSION` bump) and benchmark rankings do not move. What moves
is the width of the published band, the `_cumulative` sensor, and which
logged forecasts the accuracy figures read.

The pinning tests:

- `ml-forecast-lab/tests/unit/test_audit_intervals.py`: coverage of the
  published band after a retrain, by lead, and with an interval in progress;
- `tests/unit/test_asymmetric_interval.py::TestOffsetsByLead`: the lead
  scaling on its own;
- `tests/unit/test_audit_totals_and_accuracy.py::TestRunningTotalOfAPowerForecast`
  and `::TestEndOfTodayAcrossTheIssueBin`: the two totals;
- `tests/unit/test_audit_tuning_and_parity.py::TestBenchmarkKeepsTheProductionLog`
  and `tests/smoke/test_promote_clears_outgoing_model.py`: the forecast log.

```bash
cd ml-forecast-lab/
python -m pytest tests/unit/test_audit_intervals.py tests/unit/test_asymmetric_interval.py -v
```

---

## TL;DR

| Defect (live up to v2.59.0) | Observed | Fix |
| --- | --- | --- |
| The band was sized from the current retrain's errors only (since v2.24.0) | With a daily retrain an 80% band held 54–66% of outcomes | Errors of every retrain of the publishing model inside the 14-day window are pooled, per lead |
| The asymmetric band ignored lead time (since v2.58.0) | 99% coverage at the next step, 63% at 24 h, where error grows with lead | Errors are divided by the usual error size at their lead and the offsets multiplied by it at the new lead |
| The symmetric band read each step's width one lead late | Next step 1.56 times too wide; last step 0.68 times, from the all-leads fallback | The lookup uses the lead `log_forecast` stores, from the same issue instant |
| The interval in progress was scored as finished | Displayed coverage 51% three hours after a retrain against 77% without it | An interval is scored once a reading at or after its end is stored |
| A benchmark deleted the publishing model's forecast log | 11,520 rows fell to 0 while another backend led midway | A running benchmark prunes nothing; a finished one keeps the publishing model's rows; promote compares with the model that publishes |
| `_cumulative` of a power target summed kW without the interval | 21.0 kWh published as 41.9 kW (30 min), 84.0 (15 min), 252 (5 min) | Each value times the interval in hours, published in the matching energy unit |
| The end-of-today total ignored where "now" falls in the grid | Always low by the rest of the current interval; a slot already over could be counted twice | Each slot counts for the part still to come, plus the rest of the interval in progress |

## The band

### One calibration set per model, not per retrain

The band is split conformal with a rolling buffer: for each step, the
`level` quantile of `|forecast − actual|` among logged forecasts at the same
lead, over the last 14 days. From v2.24.0 that buffer was restricted to the
current `model_version`, on the argument that a retrain is a new model whose
errors should not be mixed with the old one's.

That restriction selects on lead. A retrain that is `h` hours old has errors
only at leads up to `h`: the forecast issued just after it has been scored
for its first `h` hours and nothing further. Every longer lead had fewer than
the 10 errors it needs and took the fallback, the quantile over all the
leads that did have errors, which are the short ones. The width of the first
few hours was then applied to the whole horizon. With `retrain_every_hours:
24` and a 24-hour horizon this is the state the band is in for most of every
day; it only catches up in the last hours before the next retrain. The
all-versions fallback had a related flaw: it kept one retrain per lead rather
than pooling them.

The fix pools every retrain of the same model inside the window. The
alternatives considered:

- *Keep the current retrain where it has enough errors, pool elsewhere.*
  The first hours after a retrain would mix leads calibrated on tens of
  errors with leads calibrated on hundreds, and the band would step at the
  boundary. It also keeps a time-of-day bias: at lead `k` the current
  retrain's errors all come from the same few hours of the day.
- *Weight recent retrains more.* A daily retrain on a 14-day history changes
  one fourteenth of the training data. The audit measured the model before
  and after a retrain as the same model to within noise, while the error at
  24 h is several times the error at 30 min. Lead is the dominant term, and
  weighting adds a parameter with nothing to tune it against.

A retrain that does change accuracy (a new covariate, different settings)
moves the band over the following 14 days as its errors replace the old
ones.

`get_conformal_quantiles` therefore no longer selects a cohort; it reports
`versions`, the number of retrains that contributed, which the publish log
line carries.

### Lead time in the asymmetric band

The asymmetric band (v2.58.0, the default for a non-negative or cumulative
target) groups past signed errors by the size of the forecast that made
them, so a forecast near zero gets an interval that reaches further up than
down. It pooled all leads. Where the error grows with lead (state of charge,
humidity, tank temperature) the next-interval band was far too wide and the
day-ahead band too narrow.

Grouping by lead as well as by size would split a few hundred errors over
48 leads times the size groups. Instead the two are separated: each past
error is divided by the mean absolute error at its lead, the size grouping
runs on the scaled errors, and the offsets for a new step are multiplied by
the mean absolute error at that step's lead. A lead with fewer than 30
errors uses the mean over all leads. If any scale is zero the errors are
used unscaled. Where the error does not depend on lead (an intermittent
target whose misses are about timing) the scales are equal and the band is
what it was.

This assumes the error distribution at each lead has the same shape, given
the forecast's size, up to scale.

### The lead a step is looked up by

`log_forecast` stores a row's lead as whole minutes from the issue instant
to the start of the target interval, and the query groups rows by that lead
truncated to the interval. A forecast issued inside an interval therefore
logs its first step under bucket 0, its second under `interval`, and so on.
The lookup measured from the start of the interval before the first step,
which gives `interval` for the first step: step `k` read the errors of step
`k + 1` and the last step found none and took the all-leads fallback. The
unit tests always issued exactly on a grid boundary, the one case where the
two agree.

Both sides now use `HistoryDB.lead_minutes`, from the same issue instant
(`_publish_forecast_sensors` passes it to `_conformal_bands`; replay passes
the capture instant).

### Scoring only finished intervals

The actuals a forecast is scored against are the stored readings resampled
to the grid. The newest bin is the one being filled. For a cumulative target
its increment so far is less than the interval's forecast, which reads as a
shortfall: a perfect forecast got a band with width and less than full
coverage. With the per-retrain buffer the effect returned every day; pooled
over 14 days it is diluted but still wrong.

The bin that holds the latest stored reading is now left out
(`_materialise_actuals_grid(complete_only=True)`) by the per-interval
accuracy, the trajectory, the band and the coverage readers. The rule is on
the data, not the clock: between an interval's end and the app's next
update, the clock says the interval is over while the stored readings still
stop inside it.

### Measured

Coverage of a nominal 80% band over a 24-hour horizon, calculated from the
known error spread of a synthetic forecaster (the harness in
`test_audit_intervals.py`: half-hourly, six days of logged forecasts, a
retrain every 24 h that changes the version tag and nothing else). Columns
are the time since the last retrain, "none" being one set of weights
throughout.

| Error by lead | Band | v2.59.0: none / 4 h / 8 h | v2.60.0: none / 4 h / 8 h |
| --- | --- | --- | --- |
| Levels off within a day | symmetric | 82 / 64 / 65 | 81 / 81 / 81 |
| | asymmetric | 85 / 44 / 61 | 83 / 83 / 83 |
| Grows with √lead | symmetric | 82 / 54 / 59 | 81 / 81 / 81 |
| | asymmetric | 85 / 39 / 59 | 83 / 83 / 83 |
| Grows with lead | symmetric | 83 / 30 / 42 | 81 / 81 / 81 |
| | asymmetric | 85 / 22 / 43 | 82 / 82 / 82 |
| Same at every lead | symmetric | 81 / 96 / 85 | 81 / 81 / 81 |
| | asymmetric | 82 / 69 / 83 | 81 / 81 / 81 |

First and last step with no retrain, for the three profiles whose error
depends on lead, v2.59.0 against v2.60.0: symmetric 91–98% and 51–70% become
79–82% and 81%; asymmetric 100% and 58–76% become 82–83% and 83–84%. In
v2.60.0 coverage in four-hour blocks along the horizon is within 79–85% in
every row of the table.

These are synthetic. Nothing was measured on a live installation.

## The totals

### `_cumulative` of a power target

Without `source_is_cumulative` and `reset_daily`, `_cumulative` is the
running sum of the forecast over the window. For a target in W or kW each
value is the mean power over its interval, so the sum of `n` values is `n`
times the mean power: it doubles when the interval halves and is not a
quantity in kW. The total is now `Σ value × interval hours`, published in
the energy unit that matches (mW→mWh, W→Wh, kW→kWh, MW→MWh, GW→GWh,
TW→TWh). Other units are summed as before. With signed predictions the
sensor still posts `unknown`, in the energy unit, so the unit does not flip
when the forecast next stays above zero.

The sensor has `state_class: measurement`, so Home Assistant keeps
long-term statistics for it and raises its unit repair once when kW becomes
kWh. The stored kW values are not energies and cannot be converted; the
changelog advises deleting them.

### End-of-today total of a daily-reset counter

The total is today's reading plus the forecast slots that fall in today.
The reading covers the day up to the publish instant; the first slot starts
at the next grid boundary after the latest stored reading. Two cases were
wrong:

- The usual one: the rest of the interval in progress belongs to no slot and
  was left out, so the total was low by up to one interval's use (mean
  −0.13 kWh on a 10.1 kWh/day counter, worst −0.59 kWh in the evening peak).
- After a quiet spell the slots start at an interval already under way or
  over, and were added whole to a reading that includes them.

Each slot now counts for the fraction of it after the publish instant, and
the time between the instant and the first slot is valued at the first
slot's rate. Both terms vanish when a forecast is issued exactly as its
first slot starts.

## The forecast log

`clear_forecast_log_on_retrain` exists so that a newly promoted model's
figures are not mixed with its predecessor's. The prune ran in the wrong
place: every time the benchmark's provisional leader changed. A benchmark on
an experiment in production deleted the publishing model's rows as soon as
another backend led the table, even when the promoted model won in the end,
and with them its accuracy history and the band's calibration set.

- A benchmark that is still running prunes nothing and does not overwrite a
  stored best model.
- A finished benchmark that changes the best model keeps the rows of the
  model that publishes (`production_model`, else the best).
- Promote compares with the model that publishes. It compared with the last
  benchmark's best, which is usually the model being promoted, so it found
  no change and cleared nothing; re-promoting the publishing model cleared
  the other model's rows.

## Compatibility

- **Replay bundles.** A bundle from v2.59.0 or earlier recorded the band
  query for one retrain. The current tree asks for all retrains, a different
  key: the band of such a bundle stops at `UnrecordedCall` (exit 2), or,
  where the old all-versions fallback was also recorded, replays with a
  different band (exit 1). The frame, window and point-forecast stages are
  unaffected. See [replay bundles](2026-09-replay-bundles.md).
- **Signed-residual payload.** `signed_residuals` rows gained a third
  column, the lead bucket. Two-column rows (an old bundle) give the band
  without lead scaling.
- **Accuracy figures.** The newest interval appears one interval later than
  before on the Forecast Accuracy tab and in the accuracy sensor.

## Limits that remain

- **After promoting a different model** the buffer starts empty. Over the
  first day the leads further ahead than the model has been forecasting
  have no errors and take the width of the leads that do, which is too
  narrow. The benchmark holds per-lead errors for every backend that could
  seed it; that is not done.
- **Plain sample quantile.** No finite-sample correction: by calculation an
  80% band covers about 75% at the minimum of 10 errors per lead.
- **Benchmark evaluation.** The `'level'` distribution behind the Published
  forecast table's CRPS and interval coverage does not use the lead scaling
  yet, so that column describes a slightly different band from the one
  published. Changing it moves rankings and belongs with the benchmark
  fixes.
- **Displayed coverage** on the Forecast Accuracy tab is still scoped to the
  current retrain by default, so it samples only the leads elapsed since
  it.
- **Rate units other than watts** (L/min, m³/h) are still summed without
  the interval.
- **A sensor that logs only on change** has its last finished interval held
  back until the next reading arrives.
