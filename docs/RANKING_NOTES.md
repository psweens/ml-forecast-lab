# Ranking Notes — what the leaderboard does and does not claim

## TL;DR

The leaderboard reports the **composite mean rank** of each backend across CV
folds, averaged across MAE / RMSE / MASE. It uses the *averaging step* from
Demšar (2006), but **not** the Friedman + Nemenyi tests that the full Demšar
procedure prescribes — those tests assume the per-dataset measurements are
independent, and our N is "CV folds of one series" rather than "independent
datasets". Bootstrap CIs over fold resamples are reported alongside each rank
so you can spot when the leaderboard is genuinely "tied" rather than crowning
a single winner that's within noise of #2.

If you want one rule of thumb: **trust the rank only when the bootstrap CIs
of #1 and the next-best model don't overlap.** When they do overlap, the
leaderboard's "winner" is roughly a coin flip with the runner-up.

## What's computed, step by step

For each CV fold:

1. For each ranking metric (`mae`, `rmse`, `mase`, `seasonal_mase` —
   anything not in the higher-is-better set):
   1. Sort models by that metric on this fold; assign integer ranks 1..K.
2. Average a model's ranks across metrics → this model's *composite fold rank*.

Then, across folds:

3. Take the mean of each model's composite fold ranks → `mean_rank` (lower
   is better, 1.0 = first place on every fold and every metric).
4. Sort by `mean_rank` → integer leaderboard rank.

Bootstrap CIs are computed by:

5. Resampling fold IDs with replacement (B = 1000 resamples by default),
   recomputing step 3 on each resample, taking the 2.5 / 97.5 percentile of
   the resulting mean-rank distribution per model.

Every backend is scored on the same rows of a fold and its scaled errors
use the same scale (v2.62.0). A sequence backend's extended windows need a
row for every step of the horizon; each fold is given the
`future_periods − 1` grid rows after it for that purpose (as future-block
positions only, never as inputs or labels), so the fold's last rows have a
window too. Before, a sequence backend was scored on the head of each fold
and a tabular backend on all of it. `mase` and `seasonal_mase` divide by the
naive error over the fold's own training labels for every backend; a
sequence backend used to supply its windows' labels instead, which start
`window_size` rows in and stop `future_periods` rows short.

A model is only ranked if it completed **every** fold. Models that errored
on one or more folds appear under "Did not complete" rather than being
silently ranked last — last-place phantoms would otherwise inflate the
apparent gap between the survivors.

## Why this is *not* the Demšar procedure

Demšar (2006) — "Statistical Comparisons of Classifiers over Multiple Data
Sets" — describes:

1. A **Friedman test** to reject the null "all algorithms are equivalent" across
   K algorithms and N datasets.
2. **Post-hoc tests** (Nemenyi for all-vs-all, Bonferroni-Holm for one-vs-rest)
   with critical-difference (CD) diagrams that show which pairwise gaps are
   significant.

The Friedman statistic's null distribution assumes the N rank vectors are
**statistically independent**. In Demšar's setting, N = number of datasets;
in ours, N = number of CV folds of *one* time series. Walk-forward and
sliding-window CV folds share most of their training data, identical feature
pipelines, and identical generative process — they're emphatically not
independent.

A second issue is scale: at typical settings (K = 28 backends, N = 5 folds),
the Nemenyi critical difference is

$$\mathrm{CD} = q_{0.05} \cdot \sqrt{\frac{K(K+1)}{6N}} \approx 3.50 \cdot \sqrt{\frac{28 \cdot 29}{30}} \approx 18.2$$

— wider than the entire rank scale. Even at K = 5, N = 5 the CD is ~2.7 rank
units. So even if the independence assumption *did* hold, the test would
report "indistinguishable" for almost every pair. Reporting a CD bar at this
sample size would be reassurance theatre.

## Why we still report a rank

A rank is a sensible aggregate UI ordering — it normalises across metrics of
incompatible scale and gives a one-glance leaderboard. It just isn't a
*test*, so it shouldn't be presented as one. Bootstrap CIs are the honest
way to express how much the order is shaped by fold-to-fold noise. With
N = 5 folds the CIs are typically wide; that's the signal, not a bug.

## When the Demšar test *would* apply

If the leaderboard were aggregated across **independent experiments**
(different `target_entity` values — e.g. one rank vector per sensor across
PV, hot water, heating, EV, occupancy), the per-experiment rank vectors
would be much closer to Demšar's "independent datasets" assumption. A
cross-experiment Friedman + Nemenyi would then be defensible. That's a
future enhancement, not what the current per-experiment leaderboard does.

## Practical reading guide for the UI

| Display | Meaning |
|---|---|
| `mean_rank = 1.4 [1.0–2.8]` | Mean rank 1.4 across folds; 95% bootstrap CI says the rank could plausibly be anywhere in 1.0–2.8 given fold noise. |
| Badge **#1** | Lowest mean rank — and the leader's CI does not overlap any other model's. Treat as the winner. |
| Badge **T#1** | This model's CI overlaps the leader's. Treat as tied — the data doesn't support picking between them. |
| **Did not complete: …** | These models failed at least one fold and are excluded from the rank to keep the comparison like-for-like. |

## References

- Demšar, J. (2006). [Statistical Comparisons of Classifiers over Multiple
  Data Sets](https://www.jmlr.org/papers/v7/demsar06a.html). *Journal of
  Machine Learning Research*, 7, 1–30.
- Benavoli, A., Corani, G., Demšar, J., & Zaffalon, M. (2017). [Time for a
  Change: a Tutorial for Comparing Multiple Classifiers Through Bayesian
  Analysis](https://www.jmlr.org/papers/v18/16-305.html). *JMLR*, 18, 1–36.
  (Argues for Bayesian alternatives — equally inapplicable here without
  independent datasets, but useful background on why CD-bar plots are
  often misleading.)

## Selection on the published forecast (v2.58.0)

The composite mean rank above scores every backend one step ahead with
measured lags. Two things follow from that. A tabular backend publishes a
recursive forecast in which every lag beyond the first step is its own
output, so the leaderboard measures a forecast nobody receives. And two of
the three rank metrics are an absolute error up to a constant, which the
median minimises; on a non-negative target that sits near zero most of the
time the median is the background level, and a near-constant forecast there
outranks a correctly-levelled one.

`BenchmarkRunner.score_published_forecasts` scores the published forecast
instead: inside each test fold the fold's trained model issues a
`future_periods`-step forecast from up to 24 issue times, seven steps apart
(recursive for a tabular backend; the multi-horizon head's own output for a
sequence backend). In the recursive forecast a covariate with a forecast
of its own takes the frame's measured values as that forecast, and a
covariate without one is held at its last reading before the issue time,
with its indicator (v2.62.0); before, it was read from the rows being
forecast. The issue times are one list per fold for every backend
(`runner.horizon_origin_positions`, v2.62.0): the fold's rows whose whole
horizon lies inside the history. Before, each kind of backend thinned its
own rows, the two lists shared few times, and the evaluation, which scores
shared times only, dropped most forecasts (117 to 46 at 60 days of history
for one tabular backend next to the always-added reference).
`benchmark.horizon` scores the forecasts with CRPS, RMSE, level bias and
the remaining-in-day total error, alongside five reference forecasts. A
point forecast's distribution is the forecast plus its own earlier
out-of-sample signed errors grouped by forecast size and scaled by the
usual error size at their lead, in six-hour lead groups (v2.62.0) — the
construction of the published asymmetric interval, which scales by each
step's own lead because the forecast log is dense enough for it.

**When it selects.** `selects_on_published_forecast` is true when
`production_metric` is `crps`, or when it is left unset on a non-negative
target (`source_is_cumulative` or `target_is_nonnegative`). An unset
metric is automatic: `ExperimentCfg` resolves it to `seasonal_mase` for
every consumer and records `production_metric_explicit = False`. A metric
the user configured is honoured, including `mae`, `mase` or
`seasonal_mase` on a non-negative target; the log then says that the
metric favours near-constant forecasts there. A first cut overrode those
three whenever the target was non-negative, which silently replaced a
deliberate choice. When it selects, the winner is the lowest CRPS among
backends passing the guardrail, the leaderboard follows that order, and
tuning minimises the same score. Otherwise the composite rank selects and
the table is informational. If any ranked backend could not be scored (no
forecasts collected, or a fold too short for one horizon), the composite
rank selects.

**The guardrail.** Slot-level CRPS on such a target barely separates
forecasts by level: a seasonal-mean and a seasonal-median profile share
their quantiles and score identically while their totals differ by 40 %.
A backend whose remaining-in-day total RMSE exceeds 1.25 × that of a
constant at the history mean is not eligible. The tolerance is a fixed
constant. If every backend fails, the lowest CRPS still wins and is
marked. The remaining-in-day total is the sum of the forecast from the
issue time to local midnight, for any target, not only one that resets
daily: for a rate (W, W/m²) the sum is proportional to the energy still to
come, and for a level-type target (a signed one under `production_metric:
crps`) it is a check on the forecast's level over the rest of the day. An
issue time is scored only when every slot to midnight is inside the
horizon and measured.

**Evidence.** Scores over fewer than 14 days are flagged. The days are
those of target that a scored forecast covers, each counted once
(v2.62.0); the span from the first scored forecast to the last, which was
reported before, also counted the days between sparse issue times and
could pass the 14-day mark on three days of scored target. Model
differences on this class of target are a few percent of the score and
daily totals vary by a third from day to day, so a different model topping
the table is not by itself a reason to switch.

**Comparison with the production model.** The user decides which model
publishes forecasts by promoting it, which pins `production_model`; a
later benchmark only informs that decision. When a production model is
set and was scored, `horizon.compare_with_production` compares the
table's winner with it on the issue times both were scored on, using
`horizon.paired_difference` on the per-origin CRPS difference. Since
v2.62.0 the verdict rests on issue days whose forecasts share no target
(`independent_issue_days`: every second day at a one-day horizon), by a
sign-flip randomisation test on the mean difference of each such day, and
every other candidate on the table enters the test with the winner
(max-T), because the winner was picked on these same scores. Fewer than
six such days give no verdict. The day-block bootstrap used before
resampled overlapping days as independent and tested the winner as if
named beforehand; it called equally good models different in 12–51 % of
simulated benchmarks. The Results tab states the difference and whether
it is consistent (beyond what equally good models show 19 times in 20),
too thinly supported to say, or within the day-to-day
variation. It is never acted on. A first cut used the same comparison as
a promotion gate that kept the previous winner as "Best" unless beaten by
at least 1 %; with promotion in the user's hands that only made the
"Best" label disagree with the table being chosen from, so it was
replaced by this note.
