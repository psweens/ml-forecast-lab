# Three robustness gaps from the October log review (v2.63.0)

**Status:** Shipped in v2.63.0. All three were found reading a four-day
production log of v2.52.3 (an experiment forecasting house load with two
sensors subtracted, a hot-water demand experiment and a solar experiment),
and all three were still present in v2.62.0. An independent review of the
first cut found 19 problems, several of them real defects in the first cut
itself (a forecast published from midnight while a counter was stuck,
healthy counters judged stuck, a cancelled retrain leaving no model). A
second review of the fixed tree found more, mostly in code the first round added; the
fixes for both are folded into the sections below. Section 4 records the one
change the reviews led to outside the three gaps.

Pinning tests (unit suite unless noted):

```bash
cd ml-forecast-lab/
python -m pytest tests/unit/test_load_subtract_history_cache.py \
                 tests/unit/test_history_cache_window_start.py \
                 tests/unit/test_stuck_daily_counter.py \
                 tests/unit/test_stuck_daily_counter_review.py \
                 tests/unit/test_stuck_daily_counter_final_review.py \
                 tests/unit/test_forecast_anchor_unmeasured_tail.py \
                 tests/unit/test_forecast_anchor_review.py \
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
  freq, label)` exposes the covariate cache for other roles and returns
  `(frame, shortfall)`: `shortfall` is None for a complete fetch, otherwise
  the reason only cached rows were served. It is `_fetch_raw_history` with
  three keyword-only additions: a table override, an `outcome` dict
  (`complete`, `reason`), and a log label. The covariate path passes none of
  them and is unchanged, log text included. Everything the covariate cache
  learned carries over: delta fetch from the newest cached row, the one-time
  full-window backfill when `days_history` is widened, retention through the
  shared provider, DB calls in a worker thread, and serving the cache on an
  HA error (raising with a cold cache).
- Table: the bare entity table (`safe_table_name(entity_id)`), the namespace
  the target and state-mode external forecasts already use for an entity's
  raw state history. `cov_` tables exist so an attribute-keyed covariate never
  shares a table with the entity's state; a subtracted sensor reads the state,
  so it can share. The gain: a subtracted sensor that is another experiment's
  target (a hot-water or EV meter forecast on its own) gets that experiment's
  months of history on the first run. Both paths store raw normalised rows
  with `INSERT OR IGNORE`, so the writers agree.
- Sharing the table exposed a pre-existing gap in the target path: it had no
  backfill, so a target experiment created on a sensor the app already cached
  for a shorter window (as a subtracted sensor, or as another experiment's
  target with a smaller `days_history`) kept the shorter history and grew it
  a day per day, while rows the recorder purged meanwhile were never fetched.
  The target path now asks `CovariateResolver.window_needs_backfill(table,
  cached, start, freq)` and, when the cache starts inside the window and no
  full-window fetch of that table has happened in this process, fetches the
  whole window once (INFO "Cache for … starts inside the requested window —
  fetching the full window once to backfill") and records it with
  `note_window_fetched`. Both roles share the per-table `_backfill_horizon`,
  so they agree. When HA has nothing older the frame is bit-identical to a
  delta fetch (pinned). Coverage is judged on the whole cached table, rows
  before the window start included: the table covers the window when its
  oldest row is at or before the start, with one interval of slack. Judged on
  the oldest in-window row instead, a target that reports only on change and
  was quiet at its window start (a solar counter at night) was fetched whole
  after every restart, and that frame gained HA's start-state row (187
  against 181 rows in the review's case). Cost: one full-window request per
  target table per process start while its cache is shorter than its window.
- An HA error on that backfill (not on a cold fetch) logs one WARNING
  ("Backfill of … failed (…); using the N cached records and fetching only
  newer ones. The full window is tried again on the next fetch.") and falls
  back to the delta from the newest cached row; a failure of that delta
  raises, as any target fetch failure does. The horizon is not recorded, so
  the next fetch retries. The next fetch was chosen over the next restart
  because rows the recorder purges meanwhile are lost for good.
- Window-start state (outcome path only). HA stamps a sensor's state at the
  request start, and the app's request omits `skip_initial_state`, so a
  full-window fetch opens with the state the sensor held then. A delta fetch
  serves the window from cache, which has no such row: a subtracted sensor
  that last changed before the window start (an idle EV charger, a steady heat
  pump) opened every delta fetch with a leading gap (7 of 192 rows dropped
  with `drop`, the run aborted with `error`, a steady 3 kW load left gross
  with `zero`). When the cached in-window rows start after the window start,
  `fetch_entity_history` now places the newest cached row before the start at
  the start (not stored). A delta fetch then gives the series a full-window
  fetch gives, bit-identical to v2.62.0's full-window subtract fetch, first
  bin included. The same row makes the table count as reaching the start in
  the backfill check. The covariate path is unchanged (pinned).
- `_retention_tables_for_experiment` lists each `load_subtract` entity's bare
  table, so `_retention_days_for_table` keeps it for the largest `max_age` of
  any experiment referencing the entity in any role.
- HA error with cached rows: the series uses them (the stretch HA did not
  return falls under the sensor's `on_missing`, as any trailing gap does), the
  entity goes into a per-call `incomplete` set, and `_record_net_actuals`
  leaves the net-actuals table and `_net_today` as the last complete fetch
  left them, exactly as for a sensor that failed outright. With `on_missing:
  error` the sensor is instead skipped for that run with the cold-cache line
  (`✗ load_subtract[…] fetch failed: …`), as before the cache: the cached rows
  end before now, so `apply_load_subtract` would otherwise raise and abort the
  run.
- An empty HA answer with a warm cache. The app's history request omits
  `skip_initial_state`, so HA includes the state at the start time, but only
  from a row the recorder still holds before the start, and purge deletes
  every state older than `purge_keep_days` with no exemption for an entity's
  last state (`homeassistant/components/history/__init__.py`,
  `recorder/history/`, `recorder/purge.py`). So a sensor unchanged for longer
  than the recorder keeps returns nothing, exactly as a renamed or removed
  one does. On the outcome path only, an empty answer now reads the live
  state (`get_state`, which replay already records): equal to the last
  cached value means quiet and the fetch is complete; no state, or a state
  that has moved on, means gone or not recorded, which logs one WARNING and
  counts as incomplete. The covariate path makes no state read.
- Replay: the new calls are `HistoryDB.get_history/store_history/cleanup`,
  `HA.get_history` and `HA.get_state`, which the recorders already handle, and
  replay's shadow app wires a `CovariateResolver` to the recording DB. The
  capture's `RecordingHistoryDB` keeps the newest row below its one-day
  history floor, so a capture judges coverage and the start state as
  production does (older bundles: see the replay note's table). Pinned by
  strict frame- and forecast-stage round trips.

No model-cache schema bump: feature construction is unchanged; only more
history becomes available. History the recorder has already purged cannot be
recovered, so an existing experiment's window grows back by a day per day.

### Left as it was

- `on_missing: error` still raises, and aborts the run, for a subtracted
  sensor that has been quiet for more than one interval while HA is healthy:
  the rows after its last reading are missing whatever the fetch did.
- An entity removed or excluded only recently, while the recorder still
  holds its rows, is not caught by the live-state check until those rows are
  purged.
- While HA keeps failing the long backfill request, every target fetch pays
  for it (up to 3 attempts of 180 s) before falling back. The covariate path
  has always behaved this way, and a `load_subtract` sensor in v2.62.0 made a
  full-window request on every fetch; a cool-down would bound it.
- With `max_age` equal to `days_history`, each fetch's prune deletes the rows
  before the window start, so the window-start row is gone: a subtracted
  sensor quiet since before the window opens with a leading gap on delta
  fetches, and a target quiet at its window start backfills once per process
  start. DOCS.md now asks for `max_age` larger than `days_history`.
- Coverage ignores a cache hole spanning the window start (the app was
  offline). A subtracted sensor's series then carries its last state before
  the hole across it, as the resample's forward fill already does for a hole
  inside the window.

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

### Which counters can be judged

The October review called a daily counter holding yesterday's total after
midnight "stale by definition". It is not: some healthy integrations report
the reset only with the first reading after midnight, which for a hot-water,
boiler or EV counter is the day's first use, hours later. Until then the live
state legitimately shows yesterday's total and the zero-use labels are right.

The first cut gated on punctuality alone (a change within the hour after
midnight on 80% of recent midnights). Review showed that is not enough: a
change within the hour can be use rather than a reset. A hot-water counter
with a 00:30 tariff boost on 12 of 14 nights looked punctual, so the two
nights without a boost were masked and warned about; the same happened under
the shipped default `timezone: UTC` to an EV counter charging across UTC
midnight, and after the spring clock change to a counter resetting at UTC
midnight under Europe/London. Judging on a drop to near zero does not help:
a lazy counter's reset reading is the first use, which is also small.

What does separate them is activity. For a counter that normally changes
every hour of the day (an inverter's or whole-house meter's total), no change
after midnight cannot be explained by no use, whichever way it reports its
reset and whichever midnight it resets at. A counter that changes only with
use never passes that test and keeps the old behaviour.

### Rule (`preprocessing.find_stuck_daily_counter`)

On the recorder rows (cache + delta, before the synthetics), in the
configured `timezone`. A change is a reading that differs from the one before
(same-value rewrites, such as after an HA restart, are not changes).

1. **Activity** (`DAILY_RESET_ACTIVE_HOURS_SHARE` = 0.9). For each complete
   local day holding at least one change, the share of its local clock hours
   (23, 24 or 25) holding a change; the median over those days must be at
   least 0.9, over at least `DAILY_RESET_MIN_MIDNIGHTS` (3) days. Days with no
   change at all are left out, so a multi-day outage cannot hide itself (a
   counter stuck for 8 of 14 days would otherwise have a median of 0).
   Measured: an every-5-minute house or inverter total 1.0; a lazy hot-water
   counter 0.17; the night-boost counter 0.21; EV charging 00:30–04:30 about
   0.2; a counter that changes only in daylight about 0.58; a total that does
   not move 01:00–05:00 0.83 (not judged).
2. **Punctuality.** For each local midnight M after the first reading
   (DST-safe: a midnight that does not exist is the first instant of that
   date, an ambiguous one the earlier), v0 is the last reading before M and
   change(M) the first reading at or after M that differs from v0. Let L be
   `DAILY_RESET_ON_TIME_MINUTES` (60) or one grid interval, if longer. M is
   judged only when the counter changed within L before M: a counter already
   quiet then was in an outage or idle, which says nothing about how it
   reports its reset (judged on every midnight, three overnight outages in 14
   days switched the check off for a counter that was stuck right then). A
   judged M is on time when change(M) came within L. A v0 of about zero
   (|v0| ≤ 1e-9) is skipped, since holding 0 is the idle case the guard was
   written for, unless the counter dropped to it within L before M: that is
   M's reset recorded early (a device clock a few minutes fast), counted as
   judged and on time with a delay of 0. The counter is punctual when at
   least 3 midnights are judged and `DAILY_RESET_ON_TIME_SHARE` (80%) of them
   are on time; `latency` is the latest on-time delay.
3. A midnight is **missed** (any midnight with a nonzero v0, judged or not)
   when there is no change by M + latency + one interval. Its span starts at the first reading of the run holding v0 (the
   counter's last change, often hours before midnight) and runs to the
   change, or stays open when there is none yet, `now` is past the deadline
   and the live state (when read) still equals v0. A live state that differs
   means the counter moved and the recorder has not caught up. Overlapping
   spans are merged.

`mask_stuck_spans` then works on grid positions (left-closed bins, a reading
exactly on a boundary in the bin it starts, matching `cumulative_to_interval`
plus the sum resample): it keeps the bin holding the last change, sets every
bin after it to NaN up to and including the bin holding the recovery reading
(that reading carries the whole stretch's use, so it is no single interval's
label), and keeps the bin after that. This runs after resampling and before
`load_subtract`. The carry-forward is unchanged, so the grid still reaches
`now`. NaN is an ordinary unmeasured label from there: `resolve_missingness`
excludes it from supervision and never imputes it, `_carry_deficit` passes it
through, and `_record_net_actuals` writes it as NULL.

An open span logs one WARNING ("the daily total has not changed since … and
still read … after local midnight (…), although it normally changes within …
of midnight, so it has probably stopped reporting: …") and sets
`_stuck_daily_counter[name]`; closed spans in the history log one INFO line.
The flag is replaced only when a fetch reaches the check, so it survives a
failed history fetch; the seed in `_publish_forecast_sensors` therefore reads
the live state and seeds the `_cumulative` sensor from 0 only while the flag
is set and the live state still equals the held reading, otherwise from the
live reading.

With `load_subtract`, the seed is today's net use. Summing today's masked net
bins would leave out everything the target counted while it was not
reporting (4.2 kWh against a true 16.8 in the pinning test, after a parent
that recovered at 10:00), and summing them with the recovery bin kept
overstated it (23.7: the recovery reading still held the subtracted EV's 7
kWh). The seed is therefore the same subtraction run on the series before
masking, where the deficit carry nets the subtracted use out of the recovery
reading; while the span is still open both give the same figure. Labels and
the net-actuals table keep the masked series. The seed-only subtraction runs
with `quiet=True`, so the fetch logs only the real subtraction's lines.

Experiments whose counter fails either condition, and those with no missed
midnight, produce bit-identical frames (pinned). The detector is O(rows)
(about 0.1 s for 150k rows); no new HA or DB calls, and no model-cache schema
bump, since features are built the same way.

### Limits

- A stall is recognised only once a midnight passes (deadline M + latency +
  one interval). Until then the carry-forward counts it as zero use; after
  that it is masked back to the last change.
- The kept bin holding the last change may hold less than its full use when
  the stall began mid-bin, and the recovery bin's own interval of use is lost.
- With `load_subtract`, the net-actuals table and each day's net total are
  the measured bins only, so the Forecast Accuracy tab undercounts a day with
  a masked stretch (never overcounts it).
- The timezone setting decides only which midnight's deadline recognises a
  stall, not where its span starts.
- A use-driven total that changes in nearly every hour but reports its reset
  with the day's first use (grid import with a home battery, some heat pumps)
  passes both gates, so each idle stretch across midnight is masked and warned
  about, up to the activity limit (about 6 such nights in 14 days). In the
  review's battery case, fetched at 01:30 after a sunny day, 64 of 672 labels
  are NaN (the open stretch and one earlier one), and the `_cumulative` seed of
  0 happens to be right. Judging punctuality only on active midnights widened
  this: before, 3 or more such nights switched the check off. A candidate
  gate, not built: count a late midnight as evidence of a lazy reset when its
  recovery reading is a fresh reset of about one increment.
- In a window of about 7 days, an outage that begins in the hour before one
  midnight and ends in the hour after a later one leaves 3 of 4 judged
  midnights on time, so the check is off (pinned in
  `test_a_long_outage_in_a_seven_day_window`).
- The `load_subtract` seed from the unmasked series is right only when the
  recovery reading carries the day's count so far. If the parent's device
  restarts from a small value while a subtracted sensor kept reporting, the
  subtracted use during the stall becomes a deficit that eats the use recorded
  after the recovery: seed 0.000 against a true 16.8 in the pinning scenario
  (v2.62.0 also gives 0.0). A fix, if wanted: seed with the larger of the
  unmasked figure and today's measured net bins.
- Scoring is not covered (follow-up). Experiments without `load_subtract`
  score accuracy, the conformal bands and the comparison against the raw
  counter table, where `HistoryDB._materialise_actuals_increments` scores a
  bin with no reading as a 0.0 increment and puts the recovery reading's rise
  in its bin. That is true for any recorder outage on any counter since
  v2.52.4 (a 21:00–05:00 outage scores 15 bins of 0.0 and then 7.74 kWh,
  before and after this change). Pinned as a strict xfail
  (`test_scored_actuals_leave_a_stuck_stretch_unmeasured`). Direction:
  persist each target's closed stuck spans, or more generally recorder gaps
  on a counter, in a small per-entity table and have the materialiser return
  NULL for bins inside them and for the recovery bin; or keep a masked
  net-actuals-style table for every cumulative target and score against it,
  as `load_subtract` experiments already do.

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

Review of the first cut found three more ways to the same end:

- The mirror order: X's scheduled retrain taken off `_retrain_queue` and
  waiting on the lock behind X's UI benchmark. It has no task until it gets
  the lock, so Stop could not see it and it started right after Stop (for a
  lab experiment, another full benchmark).
- Jobs started from routes through `appstate.spawn` were in neither registry:
  Retrain and the routes that retrain (promote, apply tuning, apply covariate
  best, toggle mode, replace target), tuning, Tune all (all models of one
  experiment) and covariate analysis. Worse, Stop set the experiment's
  cooperative cancel event, which such a retrain had created for itself: a
  neural retrain died at its next epoch, logged as a failure, while a tree
  retrain carried on holding the lock.
- Cancelling a replacement retrain (production model changed) after it had
  cleared the previous model skipped the v2.52.7 restore, which ran only
  under `except Exception` (`CancelledError` is a `BaseException`), leaving
  the experiment with no model and its forecasts stopped until the next
  scheduled retrain.

### Fix

- `MLForecastLabApp._stop_training` replaces the closure (registered as
  `stop_training_callback`, so it is testable without the web server). It
  stops every training job of the experiment: the scheduled retrain
  (`_running_tasks`), the UI benchmark (`appstate._pipeline_tasks`), the
  route-started jobs (`_ui_jobs`, registered by `_track_ui_job` first thing in
  each spawned callback, so a job still waiting on the config or the lock is
  reached; a done-callback removes only its own task), and the scheduled
  retrain the consumer holds while it waits (`_retrain_waiting`, recorded
  with no await after `get()`; Stop marks it and the consumer skips it with
  an INFO line once it has the lock; a mark never reaches a later retrain).
  It dedupes, cancels every task before awaiting any (awaiting the holder
  first would release the lock to a waiter before it was cancelled), clears
  the running flag, publishes one `pipeline_end` and names every job in its
  log line.
- Cooperative cancel events are paired with the task of the run that made
  them (`_new_cancel_event`), and Stop sets only the events of the tasks it
  cancels, before cancelling them (audit F10: the executor thread stops only
  at its next check). A job Stop leaves alone, such as another experiment's,
  is never half-aborted.
- `_retrain_single` restores the cleared model on cancellation as on failure.
  A tuning or covariate-analysis result left "running" by a cancelled run is
  marked failed (`_mark_stopped_result`), so the next run is not refused and
  the tab leaves its progress view; a result from an earlier run is left
  alone.
- The route dequeues and stops when the experiment is running, and still only
  dequeues when it is just queued (the card then shows **Queued (#n)**, and
  that click means "take it out of the queue"). It dequeues before awaiting
  the callback, so the queue processor cannot start the entry meanwhile.
- Stop also removes the experiment's entries still on `_retrain_queue`, for
  every mode (`_drop_queued_retrains`). The helper is synchronous and runs
  before the first await, so the consumer cannot take an entry once the
  cancels release the lock; the other entries keep their order and each
  removed one gets one `task_done`. `_next_retrain_per_exp` is not reset, so
  that retrain period is skipped, as for a cancelled running retrain; the log
  line names it "queued scheduled retrain". Found by the second review: for a
  lab experiment the queued entry was a whole benchmark of the experiment just
  stopped, which set the running flag and showed **Stop Training** again.
- Tuning's baseline fit has run in the executor since v2.62.0, and the run's
  cancel event is created before it, so Stop is answered during the baseline
  and stops its thread at the next epoch or fold check (pinned in
  `TestExecutorThread`).
- `_benchmark_trigger`'s `finally` pops `_running_tasks[name]`. It cannot
  remove another job's entry: the consumer registers its task only while
  holding the lock, and the trigger holds the lock through its `finally`. It
  is a no-op and was left alone.

### Left as it was

- The card shows **Stop Training** only while the experiment is in
  `appstate.running_benchmarks`: a Run Benchmark, Run All or Run Pipeline
  entry taken off the training queue (set before it waits for the lock), or
  any benchmark once it runs, a lab experiment's scheduled retrain included.
  A lone tuning run, Tune all, covariate analysis, Retrain (and the routes
  that retrain) or a production experiment's scheduled retrain have no stop
  control; `POST /experiment/{name}/stop-training` does stop them, but nothing
  in the UI sends it without the button. The work in `_run_tuning` before the
  baseline fit (fetch, preprocessing, frame and window construction) still
  runs on the event-loop thread (about 0.12 s in the 480-row stub test, not
  measured on a Pi).
- The scheduler can still queue X's scheduled lab benchmark behind X's UI
  benchmark; without a Stop, it runs afterwards as before.

---

## 4. Forecasts started at the last labelled row

Found by the review of section 2, but not specific to it. `_compute_cached_forecast`
and `_run_production_inference` anchored the forecast at
`combined.index[-1]`, the last supervised row. When the newest grid rows have
no label (a stuck counter masked from its last change, or a `load_subtract`
experiment with `on_missing: drop` whose subtracted sensor has stopped), the
published forecast started hours or days in the past and did not move, its
forecast-log rows got negative leads (−840 min in the pinning test), and every
band step fell back to the pooled quantile. With the masking of section 2 this
would have replaced the old fault (zero use) with a worse one.

`main._forecast_anchor(combined, grid_index, window_frame)` returns the end of
the fresh grid whenever the fresh frame was used and the grid runs past the
last supervised row, and otherwise `combined.index[-1]` unchanged (a grid
that ends at a labelled row, so gap-free experiments are bit-identical, and
the cached-frame fallback after a failed fetch). Across the unlabelled tail
the tree lag buffer is seeded with `_seed_lag_buffer`, the neural window is
built from the fresh window frame up to the same anchor, and held covariate
values and indicators are read from the window frame's row at the grid end.

- **Lag buffer.** Any gap in the buffer (97 slots at 30 minutes) is imputed
  from the whole prior grid, the expanding median of strictly prior measured
  labels; a fully measured buffer is returned as read. A trailing tail is
  therefore one constant, whatever its length, and the neural window frame
  reads the same value. The first cut imputed within the buffer only (1085.2,
  962.0 and 1239.2 for 60-, 80- and 96-bin tails on a house-load sine with
  grid median 1200, then 1200 from 97). In-history gaps inside the buffer now
  equal what training imputed the lag columns with (80 of 80 cells against 0
  of 80), so inputs move toward training and no schema bump is needed;
  gap-free runs and outages older than the buffer are unchanged. Not exact
  with the solar clear-sky gate (training lags are 0 at night), but closer.
- **Covariate indicators on the tail.** `resolve_missingness` writes a window
  frame mask only for indicators whose covariate had an imputed cell on a
  supervised row, so a covariate that stopped with the labels was held at its
  imputed value with flag 0. `main._flag_imputed_tail_covariates` sets each
  pinned indicator to 1 on the rows after the last supervised row where its
  covariate was NaN in the fresh grid (tree held value 19.556 now flagged on
  all 8 steps; neural window 9 of 9 imputed cells flagged, was 0). It is
  inference only and bit-identical when the grid ends at a labelled row or the
  tail's covariates were measured.
- **Empty fresh frame.** When every measured label of the fresh window lies in
  its warm-up (a subtracted sensor gone for most of the window under `drop`),
  the tick raises `ValueError('no supervised rows in the fresh window …')`
  before anything the fresh path sets, and falls back to the cached frame
  (WARNING "Fresh data fetch failed, using cached data: …"), anchored on its
  last supervised row. The first cut raised an IndexError after marking the
  fresh frame used, so it anchored at the fresh grid end on fresh lags. After
  a restart, with no frame in memory, the tick skips with `no_frame`.
- **`y_missing` on the tail.** The tail is flagged only when the model was
  fitted with `y_missing`. The usual order, a model fitted while the sensor
  was healthy and then a stall, has no `y_missing`, so both backends read the
  tail unflagged and each tick logs "Missingness indicators ['y_missing'] were
  measured but are not in the trained model's feature set …" until the next
  retrain (up to about 48 lines with the defaults). A retrain during a trailing
  stall pins `y_missing` and the warning stops, but its training has the
  column constant 0 (no surviving row's lags reach a trailing stall; every
  neural window whose past holds the tail is dropped), so the flag has no
  learned effect. The warning predates this release for `drop` experiments.

Forecast-log leads now start at 0 and each band step uses its
own lead bucket. No new I/O, so replay stays strict; inference-only, so no
model-cache schema bump.

Limits: when the unlabelled stretch is longer than a neural model's past
window, its whole target context is estimated (and unflagged if the model was
trained with no label gaps); a binary target's lags are hold-forward imputed
in training but median-imputed by the lag buffer and the window frame (as
before this release); in the empty-fresh-frame fallback the forecast starts at
the cached frame's last row, possibly days in the past; when HA's live state cannot be read, the
carry-forward guard does not run, the grid ends at the recorder's last row,
and the forecast starts there, as before.
