# Accuracy views, the comparison and the interval in progress (v2.65.0)

**Status:** Shipped in v2.65.0. The mechanisms, the design choices and the
limits that remain, behind that release's CHANGELOG entries. It closes
findings 25 and 32 to 38 of the
[statistical-validity audit](2026-12-statistical-validity-audit.md), which
were the last ones open.

v2.60.0 to v2.64.0 corrected the band, the published totals, the benchmark
and what a model is trained on. This release corrects the two tabs a
forecast is judged on, so that both measure it against the per-interval
values the model is trained on, and one input of the forecast itself: a
counter's interval that is still filling.

Nothing retrains (`CACHE_SCHEMA_VERSION` stays at 5). Seven of the eight
fixes are analytics; the eighth changes one input at inference and no
training frame.

The pinning tests:

- `ml-forecast-lab/tests/unit/test_audit_totals_and_accuracy.py`: findings
  32 to 38, each on a sensor whose true use is known;
- `tests/unit/test_daily_total_accuracy.py`,
  `tests/unit/test_comparison_scored_actuals.py` and
  `tests/unit/test_end_of_today_zone.py`: the rules the fixes introduce;
- `tests/unit/test_audit_labels.py`
  (`test_counter_forecast_does_not_drop_early_in_an_interval`) and
  `tests/unit/test_interval_in_progress.py`: the interval in progress.

```bash
cd ml-forecast-lab/
python -m pytest tests/unit/test_audit_totals_and_accuracy.py tests/unit/test_interval_in_progress.py -v
```

---

## TL;DR

Figures are from the pinning scenarios, an exact forecast unless stated,
before and after the change.

| # | Defect (live up to v2.64.0) | Before | After |
| --- | --- | --- | --- |
| 25 | A counter's interval in progress reached the model as a whole interval | Steady use, two minutes into a half-hour: the next two hours forecast at 0.43 to 0.50 of the true use by LightGBM, against 0.99 to 1.01 ten seconds before the interval ended | 0.99 to 1.01 at both issue times |
| 32 | The end-of-today total ended at UTC midnight while `timezone` was unset | 11.0 kWh in Sydney and 40.0 in Los Angeles against a true 24 | Within 0.6 of 24 |
| 33 | Daily cumulative accuracy cut every day with the offset of the moment the tab was opened | End-of-day MAE 15.4 kWh three days after the clocks went back | 0.00 |
| 34 | Daily cumulative accuracy read the counter's raw value per bin | Hot water: MAE up to 6.6 kWh and no end-of-day figure; hourly bins in India 11.8 kWh | 0.0, with 27 end-of-day samples; 0.08 |
| 35 | An external forecast with mostly zero steps was taken for a running total | Exact winter solar forecast 0.383 kW against the app's 0.137; the app named winner | 0.000 against 0.19 |
| 36 | The comparison's counter actuals lost the use after a quiet bin and in the reset bin | 0.4 of 8.0 kWh a day; running-total MAE 3.17 kWh | 7.89 of 8.0; 0.00 |
| 37 | The comparison scored power against the last reading of each bin | MAE 0.93 kW for a forecast equal to every bin's mean | 0.00 |
| 38 | "Typical" on the accuracy tab averaged the recorder's rows | 1149 W for a sensor that averages 122 W over its intervals | 121.8 W |

## One set of actuals

The audit's findings 33, 34, 36, 37 and 38 are one defect seen from five
places: three readers of the same sensor each built their own per-bin
actual. The default accuracy view used the training label's rule (a
counter's use per bin, a power sensor's time average, since v2.64.0). The
Daily cumulative view, the comparison and the "typical" figure did not.

They now all read `_materialise_actuals_grid`:

| Reader | Counter | Other sensors |
| --- | --- | --- |
| Per-interval accuracy (unchanged) | use per bin | held-state mean |
| Daily cumulative accuracy | running sum of use per bin | running sum of means × bin length |
| Comparison, scored and drawn | use per bin | held-state mean |
| Typical level | (unchanged) | mean of the absolute scored bins |

The bin that holds the newest reading is still filling. `complete_only`
drops it from the grid for the Daily cumulative view; the comparison keeps
it for the chart and leaves it out of every score.

## Daily cumulative accuracy

Both sides of this view are running totals of a local day. The forecast
side is a seed plus the forecast's own per-interval values. Three things
changed.

**The actual total is summed, not read.** For a counter it was the raw
reading of each bin. A bin without a reading had no total, so a target in a
quiet bin was not scored (no end-of-day figure for a counter that is still
at midnight), a forecast issued in a quiet bin was seeded with 0, and a bin
holding the reset averaged readings from both sides of it. The total is now
the cumulative sum of the per-bin use since local midnight. A quiet bin is
a zero increment, and a reset inside a bin keeps the use recorded before
it. The same sum serves a lifetime counter (`reset_daily` off), which the
old view compared with the raw meter level.

**The seed is the total where the forecast's own bins begin.** It was the
total of the bin the forecast was issued in. That is the same bin only when
the first target is the next one. After a quiet spell the forecast starts
earlier (v2.63.0 anchors on the last usable interval), and the bins in
between were counted on both sides. The seed is now the actual total at
the end of the bin before the forecast's first target of that day, 0 when
that bin belongs to the day before, and the row is unscored when the total
is unknown there.

**Days are cut by the zone, not by one offset.** The tab passed the UTC
offset of the moment it was opened, and the query applied it to the whole
window. After the clocks go back, each earlier day's last bin was read an
hour late, after the reset. The view now takes Home Assistant's zone and
resolves the offset at each instant. SQLite has no zone database, so the
offset is compiled into the query: `_utc_offset_sql` samples the zone every
15 minutes over the window and emits a constant, or a `CASE` over the
instants where it changes (two a year at most in practice).

### A day must be recorded from its start

A counter's total is known only while every bin since local midnight has a
measured use: one unmeasured bin and the sum is short by an unknown amount.
Such a day is left unscored. A day whose history starts after midnight (the
first day of an experiment, or the oldest day in the window) is unscored
for the same reason.

The rule is not applied to instantaneous sensors. Their total is the sum
of the measured bins times the bin length. A power sensor that is silent
overnight has no labels there (v2.64.0, unless **Idle value** is set), and
a completeness rule would empty the view for exactly those sensors. The
price is that their daily total is a lower bound on days with unmeasured
bins.

"Typical" for this view is the mean end-of-day total, leaving out the
window's first day, which is rarely whole.

## Forecast Comparison

**Counters.** The comparison differenced the last reading of consecutive
bins that had one. After a quiet bin the difference spanned several bins
and was discarded, and the bin with the midnight reset was dropped. On an
intermittent meter most of the use sits exactly there. The actuals are now
the grid's per-bin use.

**Other sensors.** The actual was the last reading of each bin, which is a
sample of the bin, while every model is trained on its time average.
Variation inside a bin was charged to every forecaster alike, which
compresses the difference between a good and a poor one. The actual is now
the held-state mean.

**Scored and drawn are two series.** The grid's last bin is in progress.
It is drawn, so the chart reaches the present, and it is not scored. The
chart's tail beyond the grid (bins after the newest reading) is carried
forward: 0 per bin for a counter, the last reading for anything else.

### Recognising a running total

With **Is cumulative?** on automatic, an external forecast in an energy
unit, or of unknown unit, is differenced if it looks like a running total.
The test was that at least 80% of its steps do not fall. A solar forecast
in kWh per interval is zero all night, and a zero step does not fall, so
in midwinter above about 50° most steps passed. Zero steps are now set
aside and 80% of the rest must rise.

The price: a running total that rises fewer than four times between
resets is no longer recognised (three rises and one reset is 75%). It was
recognised before only because of its flat stretches. The option's **Yes**
covers it, and DOCS says so.

## The end-of-today total and `timezone`

`timezone` ships as `UTC`. The end-of-today total of a daily counter ends
at local midnight in that setting, so an install outside UTC that never
set it had its day cut at the wrong hour.

While the setting is `UTC` and Home Assistant's zone is not UTC all year,
the total now uses Home Assistant's zone, and the log says so once per
start. Two limits are deliberate:

- **Only this total follows the fallback.** The same setting cuts the
  days of the stuck-counter check and of `load_subtract`'s daily totals,
  and feeds hour-of-day, day-of-week and holiday features. Moving those
  changes what a model is trained on and would need a retrain and a
  schema bump; the audit's entry says as much. They still follow the
  setting, and the log line names them so that the user sets it.
- **Not with `load_subtract`.** That total is seeded from the app's own
  daily carry, which is cut at the setting's midnight. Ending the day at
  another midnight would add a seed and a forecast that cover different
  days.

A user who set `timezone: UTC` on purpose while Home Assistant is in
another zone cannot be told apart from one who never set it. The published
total is a local-day figure in Home Assistant, so Home Assistant's zone is
the better reading of both.

## The interval in progress

A counter's label is the use recorded in the interval. The forecast is
anchored on the newest interval, and until that interval ends its label is
a partial sum. A model reads it as the newest lag: two minutes into a
half-hour it sees the use collapse to a fifteenth, and forecasts the
following intervals low. A power target has no such effect, since a mean
over part of an interval already estimates the whole.

At inference the interval is now completed before the model sees it:

```
completed = use so far + (1 − share elapsed) × use of the interval before
```

in the target's own units (through `expm1`/`log1p` with `log_transform`),
never below the use so far. It replaces the newest value of the recursive
lag buffer for tabular backends and the newest target value of the window
for sequence backends. The anchor, the first forecast interval and the
published horizon do not move. It is not applied when the forecast falls
back to the cached frame, when the newest lag was imputed, or when the
interval before has no measured use. The values are recorded in the
forecast's diagnostics (`interval_in_progress`).

### Which completion

Four variants were measured on two simulated counters, with models trained
by the app's own retrain, at 240 issue times spread over the half-hour:
the use so far taken as the whole (the old behaviour), the interval
dropped so that the forecast starts from it, completion from the model's
own one-step forecast of the interval, and completion from the interval
before. Bias and MAE of the next interval, as a share of mean use:

| Counter, backend | As recorded | Dropped | Model's forecast | Interval before |
| --- | --- | --- | --- | --- |
| House, LightGBM | −32% / 46% | −5% / 47% | −9% / 44% | −13% / 43% |
| House, NLinear | −37% / 63% | −22% / 59% | −21% / 58% | −19% / 57% |
| Hot water, LightGBM | +14% / 111% | +17% / 111% | +16% / 111% | +15% / 111% |
| Hot water, NLinear | −2% / 128% | −4% / 126% | −5% / 128% | −4% / 128% |

In the first five minutes of an interval the house meter's next interval
went from −47% to −24% (LightGBM) and from −66% to −40% (NLinear).

- **The two completions cannot be told apart.** Paired difference in
  next-interval MAE, interval before minus model's forecast: −0.2 points
  (95% interval −1.6 to +1.1) for LightGBM and −0.8 (−2.4 to +0.7) for
  NLinear.
- **The interval before was chosen** because it is a few lines with no
  second pass through the model, and because it does not inherit the
  model's own one-step bias. With a weakly trained NLinear the model's
  forecast of the interval was a third low and the pinning scenario still
  moved by 0.18 of the true use; with the interval before it moves by 0.04
  (0.65, 1.50 and 0.56 of the true use ten seconds before the interval
  ends, 0.66, 1.54 and 0.60 two minutes into the next, where it read
  0.37, 1.28 and 0.30).
- **Dropping the interval** has the least bias for a tree model, and the
  highest error on the smooth counter: it throws away the use already
  recorded and lengthens every lead by one interval.
- **The effect is confined to the first hour or two.** Over two hours the
  MAE moved by about one point either way (+1.3 for LightGBM, −1.1 for
  NLinear); over 24 hours nothing moved. The remaining low bias on the
  house meter is close to those models' bias at every horizon (−15% and
  −13% over a day).
- **An intermittent counter is indifferent** to all four: no difference
  beyond one point. The concern that a burst in the interval before would
  be carried into the one in progress does not show in the error.

The shipped code was checked against the measured variant: 48 issue times
per backend, forecasts identical to the last digit.

## What it costs

Timed on the development machine (four x86 cores) on a month of
half-hourly forecasts 24 hours ahead (71,000 logged values), for a counter
read every 30 seconds and a power sensor read every 10. Nothing was timed
on a Raspberry Pi.

| Query | Counter | Power sensor |
| --- | --- | --- |
| Daily cumulative accuracy | 1.6 s, was 0.6 | 1.5 s, was 0.9 |
| Forecast Comparison, no external forecast | 0.5 s, was 0.3 | 1.3 s, was 0.6 |
| Default accuracy view, for scale (unchanged) | 0.4 s | 0.7 s |

- **Daily cumulative accuracy.** Nearly all of the time (1.3 of 1.5 s) is
  the forecast side: the local day of every logged value, now resolved
  through the zone, and the seed looked up per forecast and day. The grid
  and the running-sum table are 0.2 s.
- **The comparison** builds the per-bin grid, in Python for a power
  sensor (the held-state mean), where it read the last row of each bin.
- **The interval in progress** adds no model pass: one copy of the window
  frame for a sequence backend, one assignment for a tabular one.

## After the update

- **Figures move on both tabs** without any forecast changing: Daily
  cumulative errors fall for quiet and coarse counters, comparison errors
  fall for every forecaster on a power target, and "% of typical" rises for
  a power sensor that reports on change.
- **The winner of a comparison can change** where it rested on a winter
  solar forecast read as a running total, or on a counter's missing use.
- **Bands.** Forecasts of a counter made early in an interval were low and
  are in the 14-day pool the band is sized from. The band is slightly wider
  than it needs to be until they age out, never narrower.
- **Replay bundles** captured before v2.65.0 from a counter replay to a
  different forecast when the capture fell inside an interval. That is the
  change, not a regression. The share elapsed is taken from the capture
  instant the bundle records, so a bundle from v2.65.0 on replays exactly.

## Limits that remain

- Only the end-of-today total falls back to Home Assistant's zone
  ([above](#the-end-of-today-total-and-timezone)).
- An instantaneous sensor's daily total sums the measured bins only.
- A day not recorded from local midnight has no Daily cumulative figure
  for a counter.
- A sparse running total needs **Is cumulative?** set to **Yes**.
- The use so far is what the sensor has reported. A counter that reports
  in steps lags its true use, and its completed interval is then short of
  the whole by up to one step. It is never over for steady use.
- The interval before is a poor guide to the rest of this one where use
  switches within the interval. The measurement above bounds what that
  costs on two kinds of load; it is not a guarantee for a third.
- Training is unchanged: the newest row of a training frame can still be
  an interval in progress. It is one label among thousands, and the next
  retrain sees it whole.
- The legacy production-inference path that nothing schedules
  (`_run_production_inference`) is not changed.
