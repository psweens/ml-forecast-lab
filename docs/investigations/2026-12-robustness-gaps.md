# Three robustness gaps from the October log review (v2.61.0)

**Status:** Shipped in v2.61.0. All three were found reading a four-day
production log of v2.52.3 (an experiment forecasting house load with two
sensors subtracted, a hot-water demand experiment and a solar experiment),
and all three were still present in v2.59.0.

Pinning tests (unit suite unless noted):

```bash
cd ml-forecast-lab/
python -m pytest tests/unit/test_load_subtract_history_cache.py \
                 tests/unit/test_stuck_daily_counter.py \
                 tests/unit/test_stop_training_all_jobs.py -v
python -m pytest tests/smoke/test_benchmark_dispatch.py -v   # web stack only
```

---

## 1. `load_subtract` sensors were never cached

### Defect

`_prepare_load_subtract_inputs` fetched each subtracted sensor's whole
`days_history` window from HA on every call and kept nothing, while the target
(`_fetch_and_preprocess`) and covariates (`CovariateResolver._fetch_raw_history`)
are cached in SQLite with delta fetches. The usable window of an experiment
with `load_subtract` was therefore capped at HA's recorder retention (10 days
by default). Target rows older than a subtracted sensor's recorder history
fell into `apply_load_subtract`'s leading-gap handling: dropped with
`on_missing: drop`, kept gross (nothing subtracted) with `on_missing: zero`.
In the log, the house-load experiment's measured rows fell from 1470 to 1031
at HA's nightly purge while seven months of the target's own history sat in
the cache. `_record_net_actuals` already refused to write net actuals before
every subtracted sensor's history started, so scoring was not affected;
training was.

### Fix

- `CovariateResolver.fetch_entity_history(entity_id, start, end, *, table,
  freq, label)` exposes the covariate cache for other roles. It is
  `_fetch_raw_history` with three keyword-only additions: a table override,
  an `outcome` dict that receives `complete=False` when HA failed and only
  cached rows were served, and a log label. The covariate path passes none of
  them and is unchanged, log text included. Everything the covariate cache
  learned carries over: delta fetch from the newest cached row, the one-time
  full-window backfill when `days_history` is widened (`_backfill_horizon`),
  retention through the shared provider, DB calls in a worker thread, and
  serving the cache on an HA error (raising with a cold cache).
- Table: the bare entity table (`safe_table_name(entity_id)`), the namespace
  the target and state-mode external forecasts already use for an entity's
  raw state history. `cov_` tables exist so an attribute-keyed covariate never
  shares a table with the entity's state; a subtracted sensor reads the state,
  so it can share. The practical gain: a subtracted sensor that is another
  experiment's target (a hot-water or EV meter forecast on its own) gets that
  experiment's months of history on the first run. Both paths store raw
  normalised rows with `INSERT OR IGNORE`, so the writers agree.
- `_retention_tables_for_experiment` lists each `load_subtract` entity's bare
  table, so `_retention_days_for_table` keeps it for the largest `max_age` of
  any experiment referencing the entity in any role.
- HA error with cached rows: the series uses them (the stretch HA did not
  return falls under the sensor's `on_missing`, as any trailing gap does), but
  the entity is reported in a per-call `incomplete` set that
  `_fetch_and_preprocess` passes to `_record_net_actuals`, which then leaves
  the net-actuals table and `_net_today` as the last complete fetch left them,
  exactly as for a sensor that failed outright. Before, a failed sensor was
  dropped from the subtraction for the whole window that run, so the forecast
  and any retrain in that run saw gross labels.
- Replay: the new calls are `HistoryDB.get_history/store_history/cleanup` and
  `HA.get_history`, which the recorders already handle, and replay's shadow
  app wires a `CovariateResolver` to the recording DB. Pinned by a strict
  frame-stage round trip with subtract history only in the cache.

No model-cache schema bump: feature construction is unchanged; only more
history becomes available. History the recorder has already purged cannot be
recovered, so an existing experiment's window grows back by a day per day.

---

## 2. A stuck daily counter was carried past midnight as zero use

### Defect

When the target's newest recorder row is more than two intervals old, the
carry-forward guard in `_fetch_and_preprocess` reads the live state and
synthesises rows carrying it up to `now` (not persisted). HA writes a state
only when it changes, so for a quiet sensor that is right. For a
`source_is_cumulative` + `reset_daily` counter, a nonzero reading carried past
local midnight is yesterday's total: `cumulative_to_interval` sees no change,
so every interval after midnight was labelled zero use. In the log an
inverter's load-energy-today counter stopped recording for two days with its
live state at 17.2 kWh. The guard synthesised 17.2 across both midnights, so
retrains and the forecast's lag features saw two days of zero use, and the
`_cumulative` sensor (seeded from the target's live state) started each day
from 17.2. The recorded history had the same fault after the sensor
recovered: the cumulative path's sum-resample turns a counter's empty bins
into 0, so the outage stayed in the training window as zero use.

### Why the rule is gated on the counter's own history

The October review called a daily counter holding yesterday's total after
midnight "stale by definition". It is not: some healthy integrations report
the reset only with the first reading after midnight, which for a hot-water
or boiler counter is the day's first use, hours later. Until then the live
state legitimately shows yesterday's total and the zero-use labels are right.
Refusing every carry across midnight would mask those counters' nights every
day and, because the forecast is anchored at the last labelled row, freeze
their overnight forecasts. So a midnight only counts as missed for a counter
whose history shows it normally changes soon after midnight.

### Rule (`preprocessing.find_stuck_daily_counter`)

On the recorder rows (cache + delta, before the synthetics), in the
configured `timezone`:

- For each local midnight M after the first reading (DST-safe: a midnight
  that does not exist is the first instant of that date, an ambiguous one the
  earlier), v0 is the last reading before M. A counter at zero (|v0| ≤ 1e-9)
  is skipped: holding 0 across midnight is the idle case the guard was
  written for.
- change(M) is the first reading at or after M that differs from v0. A reset
  or a rise both show the counter is alive, which also makes the rule
  indifferent to which midnight the device actually resets at.
- A midnight with a change is judged, and on time when the change came within
  `DAILY_RESET_ON_TIME_MINUTES` (60) or one grid interval, if longer. Late
  midnights that end at the same change are one outage and count once:
  otherwise a three-day outage in a seven-day window would make a punctual
  counter look lazy and hide itself. A lazy counter's late midnights each end
  at a different change (that day's first use), so they all count.
- The counter is punctual when at least `DAILY_RESET_MIN_MIDNIGHTS` (3) are
  judged and `DAILY_RESET_ON_TIME_SHARE` (80%) of them are on time. Then
  `latency` is the latest on-time delay; otherwise nothing is masked.
- A midnight is missed when there is no change by M + latency + one interval.
  Its span runs to the change, or stays open when there is none yet, `now` is
  past that deadline and the live state (when read) still equals v0. A live
  state that differs means the counter moved and the recorder has not caught
  up, so the current stretch is not reported. Overlapping spans are merged.

`mask_stuck_spans` then sets each grid bin b with b ≥ start and b before the
bin holding the change to NaN, after resampling and before `load_subtract`.
A bin that straddles a midnight off the grid (Asia/Kolkata on an hourly grid)
keeps its value, and so does the bin holding the change. The carry-forward
itself is unchanged, so the grid still reaches `now`. NaN is an ordinary
unmeasured label from there: `resolve_missingness` excludes it from
supervision and never imputes it, `_carry_deficit` passes it through, and
`_record_net_actuals` writes it as NULL. An open span also logs a WARNING and
sets `_stuck_daily_counter[name]` (cleared at the start of each fetch), which
makes `_publish_forecast_sensors` seed the cumulative sensor from 0 instead of
the stale live state. With `load_subtract` the seed is already the sum of
today's measured net bins.

Experiments whose counter is not punctual, and punctual ones with no missed
midnight, produce bit-identical frames (pinned). The detector is O(rows) with
run-length bookkeeping; no model-cache schema bump, since features are built
the same way.

### Limits

- The forecast is anchored at the last labelled row, so while a punctual
  counter is stuck the forecast is published from that midnight and does not
  move: the same behaviour as any unmeasured tail (it is what `on_missing:
  drop` on a sparse subtracted sensor produced in the same log). Before, it
  moved, but on invented zero use.
- The Forecast Accuracy tab of an experiment without `load_subtract` reads
  the raw counter table, not the training frame, so it is unchanged.
- With the shipped default `timezone: UTC` and a counter that resets at local
  midnight elsewhere, midnight is judged at UTC midnight. The counter is
  usually still rising then, so it is judged alive and nothing is masked
  until a real outage, which is then measured from the wrong midnight.
- A counter whose day's first use is nearly always within the hour (a heater
  on an early-morning tariff) is judged punctual, so a day with no early use
  is masked until its first use. That data is ambiguous; masking it is the
  safer reading.

---

## 3. Stop Training stopped the wrong job

### Defect

Two jobs can be live for one experiment: a scheduled retrain from
`_retrain_queue_consumer` (registered in `_running_tasks`, run while the
consumer holds `_training_lock`; a lab experiment's retrain is a benchmark)
and a UI benchmark from the training queue (in `appstate._pipeline_tasks`,
waiting on that lock in `_benchmark_trigger`). `_stop_training_trigger`
cancelled one task, the scheduled one first. The lock was released to the
benchmark the user had just stopped, which then ran. Reachable for production
experiments (their scheduled retrain does not set the running flag, so Run
Pipeline accepts) and, since v2.55.1, for lab experiments during Run All
(`2026-10-run-all-benchmarks-never-ran.md`, "Left on the same path").

A second path to the same symptom was in `POST
/experiment/{name}/stop-training`: it removed a queue entry and returned
`{"success": true, "was_queued": true}` before stopping anything. An
experiment is running and queued at once when it was queued while idle and a
scheduled lab benchmark of it then set the running flag. The card shows
**Stop Training** (the template checks running before queued), so the click
only dropped the queue entry while the toast said "Training stopped".

### Fix

- `MLForecastLabApp._stop_training` replaces the closure (registered as
  `stop_training_callback`, so it is testable without the web server). It
  sets the cooperative cancel event first (audit F10: the executor thread
  only stops at its next check), collects every live task of the experiment
  from both registries, dedupes, calls `cancel()` on all of them before
  awaiting any, then clears the running flag and publishes one `pipeline_end`.
  Cancelling first matters: awaiting the scheduled run first would release
  the lock, and the waiting benchmark could take it before being cancelled.
- The route dequeues and stops when the experiment is running, and still only
  dequeues when it is just queued (the card then shows **Queued (#n)**, and
  that click means "take it out of the queue"). It dequeues before awaiting
  the callback, so the queue processor cannot start the entry meanwhile.
- `_benchmark_trigger`'s `finally` pops `_running_tasks[name]`. It cannot
  remove another job's entry: the consumer registers its task only while
  holding the lock, and the trigger holds the lock through its `finally`. It
  is a no-op and was left alone.

### Left as it was

- A scheduled retrain that has not started (`_retrain_queue`) is not
  cancelled: the user cannot see it from the card, and dropping it would skip
  a whole retrain period.
- Tuning, Tune all and covariate analysis are not in either registry, so Stop
  Training does not reach them; this predates the change.
