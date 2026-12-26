# ML Forecast Lab — Documentation

This is the full reference for users running the app. For a quick install and a first forecast, see [README.md](README.md). For picking which of the 33 backends to enable, see [`docs/MODEL_GUIDE.md`](https://github.com/psweens/ml-forecast-lab/blob/main/docs/MODEL_GUIDE.md) in the repository.

## Contents

1. [Where things live](#where-things-live)
2. [Configuration reference](#configuration-reference)
3. [Published Home Assistant sensors](#published-home-assistant-sensors)
4. [Web UI tour](#web-ui-tour)
5. [Operations](#operations)
6. [Troubleshooting](#troubleshooting)
7. [Upgrading and version compatibility](#upgrading-and-version-compatibility)

---

## Where things live

| Path on the HA host | Contents | Edit? |
|---|---|---|
| `/addon_configs/ml_forecast_lab/mlfl.yaml` | **Your experiment configuration.** Canonical path. | Yes — this is the one file you edit. |
| `/config/mlfl.yaml` | Legacy fallback path; still loaded if the canonical path is missing. | Yes, but prefer the canonical path. |
| `/share/ml_forecast_lab/` *(or `/data/ml_forecast_lab/` inside the container)* | Model cache, SQLite history, forecast log, retrain rollbacks. Managed by the app. | No. |

The app searches these in order: explicit `--config-path` (development only) → `/addon_configs/ml_forecast_lab/mlfl.yaml` → `/config/mlfl.yaml` → the bundled example. If nothing is found a stub config is created.

---

## Configuration reference

`mlfl.yaml` has two levels: **global** settings at the top and a list of **experiments** underneath. Every field has a default; the only required keys per experiment are `name` and `target_entity`.

### Global settings

| Key | Type | Default | What it does |
|---|---|---|---|
| `timezone` | string | `UTC` | IANA timezone for temporal features (hour, day-of-week, holiday) and for where a day begins. Set it to your home's timezone. While it is left at `UTC` and Home Assistant is in another time zone, the end-of-today total of a `reset_daily` running total ends its day at Home Assistant's midnight (not with `load_subtract`), and the log reminds you at start to set it, because everything else still uses UTC days. |
| `forecast_every_minutes` | int | `30` | How often the production cycle runs inference and publishes sensor updates. |
| `retrain_every_hours` | float | `24.0` | How often the production model retrains from scratch on fresh history. |
| `update_every_minutes` | int | `5` | Legacy alias for `forecast_every_minutes`. Kept for backwards compatibility. |
| `cpu_cores` | int | `0` (= all) | Caps `OMP_NUM_THREADS` / `MKL_NUM_THREADS` / `torch.set_num_threads` so training doesn't saturate every core. |
| `nice_priority` | int 0–19 | `10` | Process `nice` value for training. Higher numbers = lower priority, so the Pi stays responsive during a benchmark. |
| `model_overrides` | mapping | `{}` | Global per-model hyperparameter overrides; keys are model registry names (e.g. `lightgbm`, `lstm`). |
| `external_forecast_retention_days` | int (days) | `60` | How long captured third-party forecast trajectories (Forecast Comparison tab) are kept before pruning — its own window, separate from the app's 120-day forecast log. Editable in the System tab. |
| `experiments` | list | required | One entry per sensor you want to forecast. |

### Experiment essentials

| Key | Type | Default | What it does |
|---|---|---|---|
| `name` | string | **required** | Unique identifier. Must match `[a-z][a-z0-9_]{0,63}`. Used in entity names and on disk. |
| `target_entity` | string | **required** | HA sensor entity to forecast. |
| `mode` | `lab` \| `production` | `lab` | `lab` benchmarks every enabled model and shows results in the UI. `production` trains only the promoted model and publishes sensors. |
| `interval_minutes` | int | `30` | Resampling grid. Must match what your sensor can reasonably support after gap-filling. |
| `days_history` | int | `14` | Days of HA recorder history to fetch for training. Raising it fetches the extra days once, as far back as the recorder still has them. |
| `future_periods` | int | `48` | Number of future steps to forecast (e.g. 48 × 30 min = 24 h horizon). |
| `forecast_every_minutes` | int | inherits global | Per-experiment override of the inference cadence. |
| `retrain_every_hours` | float | inherits global | Per-experiment override of the retrain cadence. |
| `country` | ISO code | unset | Two-letter country code for holiday features (`GB`, `US`, `DE`, …). Unset = no holiday feature. |
| `target_is_nonnegative` | bool | `false` | Set `true` for targets that can't go below zero (solar power, irradiance, demand). Forecasts are clamped at zero, so `_cumulative` always has a value, and solar experiments are trained with every night-time reading set to zero (or `idle_value`), measured or not, which can shift their forecasts. Takes effect at the next retrain. Cumulative sources get the clamp automatically. |
| `units` | string | `""` | Target units (`W`, `kWh`, `%`, …). Shown in the UI and on published sensors. If left blank, the unit is auto-inherited from the target sensor's own `unit_of_measurement` in Home Assistant — so for most experiments you don't need to set this at all. The inherited unit is remembered across restarts, so a target Home Assistant hasn't re-created yet after a reboot doesn't strip the unit from the forecast sensors. |
| `max_age` | int (days) | `365` | Cap on rows kept in the SQLite cache for this experiment's target, covariates, `load_subtract` sensors and state-mode external forecasts. The cache is always-on (v2.33.1+); older rows are pruned each cycle. Cache tables are keyed by entity, so when several experiments reference the same entity the table is pruned at the **largest** `max_age` among them (v2.50.0+) — a short-`max_age` experiment can no longer delete history a longer-lived one still trains on. Set this larger than `days_history`, or the cache is pruned back to the window you train on and the app has to fetch more from Home Assistant. |
| `publish_prefix` | string | `mlfl_` | Prefix for every companion sensor. Change only if you have a naming clash. |
| `publish_name` | string | inherits `name` | Override the experiment's name when constructing companion sensor IDs. |

### Cumulative-source handling

Many HA sensors report running totals (`*_today` energy, daily heat). Configure these explicitly so the app can extract per-interval increments correctly.

| Key | Type | Default | What it does |
|---|---|---|---|
| `source_is_cumulative` | bool | `false` | `true` if the target sensor reports a running total. |
| `reset_daily` | bool | `false` | `true` if the cumulative sensor resets at local midnight. |
| `max_increment` | float | unset (= auto) | Caps the rise between two consecutive readings of a cumulative sensor. Useful to bound abnormal jumps (e.g. EV plug-ins). If unset, the cap grows with the time since the previous reading — twice the sensor's typical peak rate of rise times that time — so a sensor that updates slowly or irregularly isn't cut short, while a counter glitch still is. |

A running total that falls back and climbs again counts as restarting only when it drops to below 90% of its last reading. A smaller dip isn't use, and counting resumes once the sensor passes its previous high. A drop that lands between half and 90% of the last reading, stays there, and is back at or above that reading within the hour is a sensor briefly reporting an old value after a dropout, so it isn't counted as a restart either.

Home Assistant records a sensor only when its value changes, so a running total that logs nothing for a while is normally just idle, and the app counts that time as no use. A `reset_daily` total that normally changes every hour of the day, as most inverter and whole-house meter totals do, is different: if it still shows the same figure after midnight, it has probably stopped reporting. The app checks this against the sensor's own history: on a typical day it must change in at least 90% of the hours, and on at least three recent midnights that it was updating in the hour before, 80% of them, it must have updated within an hour after. For such a sensor, the time from its last change until it updates again is treated as unmeasured, so it is left out of training. While it is still stuck, the log warns about it, the forecast still starts from now, and `sensor.mlfl_<name>_cumulative` starts today from 0 rather than from yesterday's total. A sensor that changes only when something is in use, such as a hot-water, boiler or EV charger meter, isn't judged this way, and its quiet nights still count as no use. A total that changes nearly every hour but shows its reset only with the day's first use, such as grid import with a home battery, can pass this check; its quiet nights are then left out of training too, and the log names each one. The app's `timezone:` setting decides where midnight falls, so set it to your own.

### Covariates

External signals that improve the forecast. Add as many as you want.

```yaml
covariates:
  - entity: sensor.outside_temperature
    role: lagged
    aggregation: mean

  # Legacy weather integrations (Met.no Norwegian provider) still
  # expose forecasts as a state attribute — picked up directly.
  - entity: weather.home
    role: future
    future_attribute: forecast
    future_value_key: temperature
    aggregation: mean

  # HA 2023.9+ weather integrations (Met Office DataHub,
  # OpenWeatherMap, AccuWeather, met.no-via-newer-HA) moved the
  # forecast OUT of state attributes and behind a service call.
  # Use ``future_attribute: hourly`` / ``daily`` / ``twice_daily``
  # to fetch via ``weather.get_forecasts``. The app picks the
  # right path automatically based on the entity's domain.
  - entity: weather.met_office_balsham
    role: future
    future_attribute: hourly     # one of: hourly, daily, twice_daily
    future_value_key: cloud_coverage

  # Solcast / Forecast.Solar still expose forecasts via a state
  # attribute (``detailedForecast``) — auto-detected by the UI's
  # dropdown when role is Future.
  - entity: sensor.solcast_pv_forecast_forecast_today
    role: future
    future_attribute: detailedForecast
    future_value_key: pv_estimate
```

| Key | Type | Default | What it does |
|---|---|---|---|
| `entity` | string | **required** | HA sensor or weather entity. |
| `role` | `lagged` \| `future` \| `both` | `lagged` | `lagged` = historical only (used as a lag feature); a forecast, and a benchmark's score, uses its last reading before the forecast is made. `future` = the entity exposes a known-future forecast, available at every horizon step. `both` = lagged for training, future at inference. |
| `future_attribute` | string | `forecast` | For `role: future` / `both`: where the future-known series comes from. For **classic attribute-exposing entities** (Met.no `weather.*` on older HA, Solcast, Forecast.Solar), this is the attribute name (`forecast`, `detailedForecast`). For **modern `weather.*` entities** (HA 2023.9+: Met Office DataHub, OpenWeatherMap, AccuWeather, etc.), set this to `hourly`, `daily`, or `twice_daily` — the app detects the weather domain and routes through the `weather.get_forecasts` service call instead of reading attributes. v2.37.7+ Add-Covariate UI auto-populates this dropdown based on the entity's actual capabilities. |
| `future_value_key` | string | unset | For `role: future` / `both`: the key inside each forecast entry that contains the value (`temperature`, `pv_estimate`, `cloud_coverage`, …). If unset, common keys are tried in order. The Add-Covariate UI offers the entity's actual keys as a dropdown. |
| `future_extra_entities` | list of entities | `[]` | For `role: future` / `both`, when one forecast is published across several sensors (one per day, say): the other sensors, read with the same `future_attribute` and `future_value_key` and joined to this one's entries, so the forecast covers the whole horizon. Where two sensors cover the same time, the main `entity`'s value is used. Without it, a forecast that ends before the horizon does holds its last value for the rest. Not used with `hourly` / `daily` / `twice_daily`, which already return the whole forecast. |
| `history_source` | `sensor` \| `stored_forecast` | `sensor` | For `role: future` / `both`: what the model trains on. `sensor` is what the entity recorded. `stored_forecast` is the forecast as it was issued — see *Learning from stored forecasts* below. |
| `scale` | float | unset | Multiplicative pre-scaling (e.g. percent → fraction: `0.01`). |
| `transform` | `log` \| `sqrt` \| `box_cox` | unset | Per-covariate transform before model input, applied to the covariate's history and to its forecast values alike. `log` adds an offset when the history reaches zero or below; `box_cox` always adds one (larger when the history goes below zero). The offset is fixed when the model is trained, so a change to `transform` takes effect at the next retrain. A future-role covariate with `log` or `box_cox` and no numeric history has no offset to fix, so its forecast values are not used. |
| `aggregation` | `mean` \| `sum` \| `max` \| `min` \| `last` | `mean` | Resampling method when aligning to `interval_minutes`. |
| `is_binary` | bool | `false` | Marks 0/1 indicators (holiday flag, occupancy). Disables the rolling-statistic features for that signal. |

**Covariate history and coverage.** Covariate history is cached in SQLite
and extended incrementally each cycle, exactly as the target's is, so a
covariate accumulates history beyond whatever window your HA recorder
keeps. A covariate's value is carried forward onto the target grid, but
only for as long as it is authoritative — the entity's own update cadence,
taken from the 90th percentile of its observation gaps. Past that, and
before its history begins, the grid point is **masked**: the covariate gap
never deletes a training row, but the model is told which rows were
measured rather than being handed a value invented by an unbounded fill
(v2.51.0+). The covariate manifest reports the two separately: `obs=`
counts grid points the entity actually reported on, `masked=` counts the
rest, and the two numbers come off the very series the model is given, so
the diagnostic and the training frame cannot disagree.

Masked cells are filled with an expanding median over the covariate's own
strictly prior observations — leak-free by construction, and the same
value no matter how the CV folds are drawn — and the column gains a
companion `<name>_missing` indicator, `1` where the value was imputed and
`0` where it was measured. The indicator appears only for covariates that
actually have gaps, so a complete experiment gains no columns at all.
Every backend receives the same matrix, so trees can split on the flag and
neural and classical backends get it as a clean channel.

**Learning from stored forecasts.** A `future` covariate normally trains on
what its sensor recorded and then forecasts from what its forecast says. When
the two differ — a forecast that is only ever a forecast, or a sensor whose
state is something else entirely — the model learns a relationship it never
sees again. With `history_source: stored_forecast` the app stores the forecast
this covariate reads at every forecast cycle, and each training interval's
value is taken from the latest stored forecast issued before that interval
began, so training sees what forecasting will see. Forecasts the Forecast
Comparison tab already stored for the same entity, `future_attribute` and
`future_value_key` count from the start, and stored forecasts are kept for the
longest `days_history` among the experiments using them. Until enough is
stored, the earlier part of the training window is masked for this covariate,
like any covariate whose history starts part-way in; only the stored part
teaches the model what the forecast means. Forecasts are stored while an
experiment using the covariate is in production.

A binary covariate is a step function under HA's delta-storage recorder,
where "no row" means "did not move" rather than "unknown", so its in-span
holds count as observed; a binary that only appears part-way into the
window is still reported at its true coverage.

**Target gaps.** A gap in the *target* is treated differently, because it
is a different kind of problem. A row with no measured label cannot be a
supervised sample, so it is excluded from training and scoring — and its
label is never imputed. Imputing a label would teach the model something
false and then score it against that fabrication; imputed values are also
smooth and therefore unusually easy to predict, so every backend would be
flattered and the leaderboard would start rewarding whichever model best
reproduces the imputation. Conformal bands would calibrate on fabricated
residuals for the same reason. Target gaps get their own `WARNING` naming
the outage and the supervised rows lost.

*Features* derived from a target gap are a separate matter: a row 24 hours
after an outage has a `y_lag_48` that reaches into it. That is a feature,
so it is masked, imputed and flagged via a single aggregate `y_missing`
column, and the row survives.

Sequence backends follow the same rule in their own shape. Their sliding
windows are built over the complete time grid — never over the row-selected
frame, where a window could silently span a label gap — with the target
causally imputed across gaps and a per-row `y_missing` channel marking the
invented inputs. A window is a training sample only when every horizon
label it is fitted against was measured; a window whose labels land in a
gap is dropped, never trained on an invented value.

> **Note on `weather.*` entities and `role: lagged`** — a weather entity's
> *state* is a categorical string (`partlycloudy`, `sunny`, `rainy`),
> not numeric. Using a weather entity with `role: lagged` produces
> non-numeric historical values that the resolver drops. To get
> **numeric historical** temperature / cloud / wind data, use the
> per-metric `sensor.*` entities the integration exposes alongside the
> `weather.*` entity (e.g. `sensor.met_office_balsham_temperature`),
> not the `weather.*` entity itself.

### Load subtract

Subtract one or more sensors from the target before training. Use when you want to model the *baseline* signal without contributions from a known disturbance (e.g. household load excluding EV charging and solar-divert dumps).

```yaml
load_subtract:
  - entity_id: sensor.ev_energy_today
    source: cumulative_daily
    on_missing: zero
    scale: 1.0
    max_fraction_of_load: 0.8
```

| Key | Type | Default | What it does |
|---|---|---|---|
| `entity_id` | string | **required** | HA sensor to subtract. |
| `source` | `cumulative_daily` \| `cumulative_monotonic` \| `interval` \| `auto` | `auto` | Cumulative semantics of the subtract sensor. Be explicit when the subtract sensor's semantics differ from the target. |
| `on_missing` | `zero` \| `drop` \| `error` | `zero` | What to do with gap / `unavailable` rows. `zero` is common for EVs (missing usually means "wasn't on"). `drop` is safer if missing might mean "we don't know". `error` makes data-pipeline bugs loud. |
| `scale` | float | unset | Multiplier — use to fix unit mismatches (e.g. Wh → kWh: `0.001`). When a running-total sensor (kWh) is subtracted from a target that is not a running total (kW), the app converts its use per interval to average power by itself (v2.64.0+). Setting `scale` turns that conversion off and applies your multiplier alone, so include the factor in it: `60 / interval_minutes`, times any unit factor. |
| `max_fraction_of_load` | float | `1.0` | Per-row ceiling on `subtract / load`. Rows exceeding it count as violations. |
| `max_fraction_violation_pct` | float | `5.0` | Maximum percentage of rows allowed to violate `max_fraction_of_load` before the load-subtract step raises. Acts as a fail-fast guard for unit bugs. |

The app keeps these sensors' history in its own database, as it does the target's, so the training window isn't limited to what Home Assistant's recorder still holds. A sensor that another experiment forecasts shares that experiment's saved history. If Home Assistant can't return a sensor's latest readings, or no longer knows the sensor, the app uses its saved history for that run, says so in the log, and leaves the Forecast Accuracy figures as they were; with `on_missing: error` it leaves that sensor out for the run instead. With `on_missing: drop`, a sensor that stops reporting leaves the latest intervals unmeasured; the forecast still starts from now.

With `load_subtract` the experiment forecasts the target with these sensors taken out, and everything that checks the forecast uses the same figure: the Forecast Accuracy and Forecast Comparison tabs, `sensor.mlfl_<name>_forecast_accuracy`, the upper and lower bands, and the starting point of `sensor.mlfl_<name>_cumulative` (today's use so far with the subtracted sensors taken out, not the target sensor's own reading).

When the target is a running total (`source_is_cumulative: true`), an interval where the subtracted sensors recorded more than the target — one sensor reporting a little after the other, or the target pausing and then catching up — is set to zero and the excess is taken off the following intervals of the same day. Each day's total is then the target's use minus the subtracted sensors' use. Any excess still left at midnight is dropped, and the log reports how much was carried and how much was left. If what is left at midnight is more than 10% of both the subtracted sensors' use and the target's own use that day, the target was almost certainly not reporting while the subtracted sensors carried on, so the whole day is treated as unmeasured: it is left out of training and of the accuracy figures, and the log names it. The current day is never treated this way, since the target may still catch up. Other targets set such an interval to zero.

**Note:** the older `subtract: [entity_id]` field is a deprecated stub — it loads without error but does not affect training. Migrate any existing config to `load_subtract`.

### Solar-physics features

Two zero-cost deterministic covariates for solar PV (or any sun-driven target). Latitude / longitude are pulled from your HA installation's config — you don't need to set them.

| Key | Type | Default | What it does |
|---|---|---|---|
| `include_sun_elevation` | bool | `false` | Adds the sun's angle above the horizon (degrees, negative at night) as a covariate. Strong physical signal for diurnal patterns. |
| `include_clear_sky_irradiance` | bool | `false` | Adds the theoretical clear-sky GHI (W/m²) from `pvlib`'s Ineichen model. Zero at night. Turns "predict solar generation" into "predict cloud-cover attenuation". |

When `include_clear_sky_irradiance` is on, the app also gates production forecasts to zero at night based on past `clear_sky_ghi` — preventing the "small positive forecast at 3 a.m." pattern.

### External forecast comparison

Compare this app's forecast against up to **five third-party forecasts of the same target** — ones *not* produced by this app (Solcast, a utility day-ahead curve, another model). Each experiment has a **Forecast Comparison** tab that scores this app head-to-head against each, all against the actuals (verdict + accuracy-ranking table + overlay chart + per-lead-time curve). Add and remove the sensors directly on that tab, or edit the `external_forecasts` list in YAML. Each entry:

| Key | Type | Default | What it does |
|---|---|---|---|
| `entity_id` | string | **required** | HA entity holding the external forecast. |
| `mode` | `state` \| `attribute` | `state` | `state`: the entity's recorded value at each time is its estimate for that moment (cached each cycle like the actuals; newly added sensors are backfilled from recorder history so the comparison shows immediately). `attribute`: read a forecast trajectory from an attribute and log it per cycle (tagged by source) for a per-horizon comparison. |
| `attribute` | string | `forecast` | `attribute` mode only — which attribute (or weather `hourly`/`daily`/`twice_daily` service type) holds the trajectory. |
| `value_key` | string | `null` | `attribute` mode only — the value key inside each trajectory entry (e.g. `pv_estimate`). `null` auto-detects. |
| `scale` | float | `null` | Optional multiplier override. Usually unnecessary — base units (W/kW/MW, Wh/kWh/MWh) are reconciled automatically from each forecast's unit. |
| `unit` | `W` \| `kW` \| `MW` \| `Wh` \| `kWh` \| `MWh` | `null` | The unit of the forecast's values. `null` uses the sensor's HA unit. Set it in `attribute` mode when the forecast entries are in a different unit from the sensor's state — a sensor whose state is today's total in kWh while each entry is average power in kW needs `unit: kW`. |
| `is_cumulative` | bool | `null` | Override for whether the sensor is a running total. `null` decides from the forecast's own values (and differences a running total before comparison): a running total rises between resets and hardly ever falls, and intervals where it does not change are ignored. A total that rises fewer than four times between resets is not recognised, so set `true` for it. |
| `label` | string | `null` | Friendly name in the tab's chart/legend. |

The comparison is **unit-aware**: it takes each forecast's `unit` (or, when unset, its sensor's HA `unit_of_measurement`) and converts everything into a common space, so a cumulative **kWh** energy sensor lines up correctly against an instantaneous **kW** power target with no manual setup (cumulative shape is differenced; power↔energy is reconciled via the interval length and base units). When a unit isn't a recognised power/energy unit, the series is left raw and a scale-mismatch guard warns rather than guessing.

A sensor's HA unit describes its state, which for a forecast attribute need not be the unit of the entries. Read in the wrong one, a power forecast taken as energy per interval comes out scaled by 1 ÷ the interval in hours (double at 30 minutes), and energy taken as power the other way round. So when an `attribute`-mode forecast has no `unit`, isn't cumulative, the interval isn't one hour, and its values come out nearer that factor than 1 against the actuals, the tab says which unit it looks to be in, leaves it out of the ranking, and offers a button to set that unit. Setting the unit keeps the forecast's captured history and rescores it; removing and re-adding the forecast would discard it. A forecast with `unit` set is always scored as it stands, so one that really runs high shows as a bad forecast rather than being flagged. The tab has a **per-interval ↔ cumulative** toggle: per-interval shows per-bin demand in the target's native unit; cumulative shows the running daily total in kWh (integrating power forecasts to energy), which is what makes a daily-total energy sensor directly comparable.

The tab presents an **accuracy leaderboard** that ranks this app inline against every external (with #1/#2/#3 badges like the Results tab). A **Rank by** selector chooses the basis — *Overall* (a composite mean rank across MAE, RMSE and Daily MAE; the default) or a single metric (MAE, RMSE, Bias, % of typical, Daily MAE, Daily bias) — and the ranking, column highlighting, the "vs MLFL" gap and the verdict all follow it. Each source is held **provisional until it has 7 days of overlapping data** (shown as an `n/7 ⏳` badge with a "results are provisional" banner) so a winner isn't declared off a handful of samples. Alongside the overlay there's an **error-by-time-of-day** chart and, for trajectory externals, a per-horizon error curve; a comparison-basis line reports each forecaster's median lead so the head-to-head is read at the right horizon. External forecast lead times reflect the source's own freshness (its HA `last_updated`), not the app's capture cadence.

```yaml
external_forecasts:
  - entity_id: sensor.solcast_pv_forecast
    mode: attribute
    attribute: detailedForecast
    value_key: pv_estimate
    unit: kW          # the entries are kW; the sensor's own unit is kWh
    label: Solcast
  - entity_id: sensor.neighbour_model
    mode: state
```

Each captured trajectory covers only the times the source itself forecast: where a source ends before the experiment's horizon does, the rest is neither stored nor scored (v2.57.0). Only collects data while the experiment is in **production** (that's when this app logs its own forecasts), and data accrues from when you add each external — apart from state-mode sensors, which are back-filled once from recorder history so they show immediately. Storage is bounded: the captured trajectory log is pruned on its own window — `external_forecast_retention_days` (default 60, editable in the System tab) — and state-mode caches to the experiment's `max_age`. Legacy single-sensor configs using the flat `external_forecast_*` keys are auto-migrated into this list on load.

### Cross-validation

| Key | Type | Default | What it does |
|---|---|---|---|
| `cv_strategy` | `walk_forward` \| `sliding_window` | `walk_forward` | Walk-forward expands the training window each fold (closer to real-world retraining). Sliding-window keeps the training window fixed. |
| `cv_folds` | int 2–20 | `5` | Number of folds. With short histories, raising this leaves too few rows per test slice. |
| `cv_embargo_periods` | int | `2` | Gap (in periods) between train and test in each fold. Prevents rolling-window features from leaking across the boundary. |

### Models and training

| Key | Type | Default | What it does |
|---|---|---|---|
| `models_enabled` | list | `[lightgbm, xgboost, lstm, cnn]` | Backends to train. Names match the registry slugs in `docs/MODEL_GUIDE.md` (`seasonal_naive`, `seasonal_profile`, `daily_profile`, `lightgbm`, `xgboost`, `catboost`, `lstm`, `gru`, `segrnn`, `cnn`, `dlinear`, `nlinear`, `tsmixer`, `timemixer`, `tide`, `sparsetsf`, `xpatch`, `cyclenet`, `fits`, `nbeats`, `nhits`, `patchtst`, `itransformer`, `crossformer`, `timesnet`, `tft`, `timexer`, `moderntcn`, `arima`, `ets`, `theta`, `chronos_bolt`, `ttm`). The zero-shot foundation backends (`chronos_bolt`, `ttm`) download pretrained weights from the Hugging Face Hub on first use (cached afterwards) and are unavailable on `armv7`. |
| `model_params` | mapping | `{}` | Per-experiment hyperparameter overrides; keys are model names. Takes precedence over global `model_overrides`. Easier path: tune in the UI and use **Apply Tuned Params, Promote & Retrain**. |
| `loss_fn` | `mse` \| `mae` \| `huber` \| `tweedie` \| `dilate` | `huber` | Training loss for neural models. `huber` is quadratic near zero and linear in the tails, which is right for the spiky near-zero HA signals most users forecast. Neural models switch at three standard deviations of the sensor's own readings, so W, kW and kWh give the same forecast (v2.66.0+; earlier the switch was at 1 in the sensor's unit, and a sensor in W was forecast low). `mae` aims at the middle value rather than the average, so totals come out low on a spiky load. `tweedie` is honoured only by tree backends (LightGBM / XGBoost / CatBoost). | `dilate` is a shape+timing loss (soft-DTW) for spiky targets: a peak predicted slightly early costs its timing error only, where a point loss charges twice — a false alarm at the predicted step and a miss at the true one — which is exactly what teaches a model to flatten spikes. It costs roughly **2.5x the training time** (measured against a full LSTM training step at a 96-step horizon), so trial it on one experiment before rolling it out. Neural backends only; tree backends fall back to `tweedie`, the peak-appropriate tree objective.
| `optimiser` | `adam` \| `adamw` | `adamw` | Neural optimiser. `adamw` (decoupled weight decay) matches every published time-series transformer paper; `adam` is the classic. Ignored by tree models. |
| `output_activation` | `auto` \| `linear` \| `softplus` \| `relu` \| `exp` \| `sigmoid` \| `zscore` | `auto` | Output-head activation for PyTorch neural backends. `auto` picks `softplus` for cumulative sources and `linear` otherwise (and `zscore` for LSTM). Override for niche cases — `sigmoid` for hard-bounded quantities (battery SOC, humidity %), `linear` for signed targets (temperature delta). Tree models ignore this. |
| `use_revin` | bool | `true` | Reversible Instance Normalisation. Per-window normalisation at the network's input + reversal at the output. Matches the published transformer / MLP-mixer reference implementations. Tree models, N-BEATS, and N-HiTS ignore this; N-BEATS and N-HiTS always forecast relative to the sensor's recent level (v2.66.0+). |
| `recency_half_life_days` | float | `0.0` | Exponential recency weighting for training samples. `0` = uniform (default; the right choice for stable household sensors). Set to e.g. `7` if your series recently entered a new regime (heat pump install, schedule change). Benchmarks, the production model and the holdout chart all use the same weights (v2.64.0+; earlier the production model ignored the setting). |
| `quantiles` | list[float] | `[]` | Multi-quantile training. Empty = point forecast wrapped in a conformal band (recommended). Non-empty (e.g. `[0.1, 0.5, 0.9]`) routes the DLinear backend through a pinball-loss head; other backends still use the point + conformal path. |

### Pre-processing pipeline

| Key | Type | Default | What it does |
|---|---|---|---|
| `gap_handling` | `interpolate` \| `ffill` \| `mask` | `interpolate` | What to do with gaps after resampling. `interpolate` linear-fills the gaps that fit wholly within `gap_max_minutes` and leaves a longer gap empty from end to end (v2.64.0+; earlier the first `gap_max_minutes` of a long gap were filled with a ramp). `ffill` propagates the last value (legacy). `mask` leaves every gap as NaN. For a target that is not a running total, each interval is the average over time of the value the sensor held, so an interval with no reading in it is not a gap by itself: a gap is where the sensor was unavailable, or reported nothing for longer than `gap_max_minutes`. A gap that survives as NaN removes the row from training only when it is in the **target**; a gap in a covariate or a lag feature is masked, flagged and imputed instead (v2.51.0+). Features are built before any row is removed, so a gap never shifts what a lag means. |
| `gap_max_minutes` | int | `90` | Maximum gap that `interpolate` will bridge. Longer gaps fall through to NaN. Also how long a sensor that reports only when its value changes is taken to hold its last value. If yours reports nothing for longer while it is idle, set **Idle value** in Settings (`idle_value`, with `target_is_nonnegative: true`), or those hours are left out of training. |
| `outlier_method` | `quantile` \| `mad` \| `off` | `quantile` | Outlier-clipping strategy. `quantile` clips the upper tail; `mad` clips where the Iglewicz-Hoaglin robust z-score (from the median and the MAD) exceeds 3.5, and never more than `quantile` would, so it only ever clips less (v2.64.0+; earlier it cut most real peaks from a sensor that sits at a low background level); `off` disables clipping. |
| `outlier_quantile` | float | `0.999` | Upper-tail quantile for `outlier_method: quantile`, and the tightest bound `mad` will use. Lower this if your target has a clean upper bound. |
| `outlier_lower` | `auto` \| `zero` \| `symmetric` \| `off` | `auto` | Lower-bound rule. `auto` clips at zero for cumulative sources, symmetric quantile otherwise. `zero` for non-negative quantities, `symmetric` for two-sided signals. |
| `log_transform` | bool | `false` | Apply log to the target before modelling. Useful when the target spans orders of magnitude. A model trained this way forecasts a typical reading, which is below the average, so the app scales the forecast to total what was measured over the model's training data (v2.64.0+); the factor is logged at each retrain. A factor at its limit of 4 means the readings scatter too widely for the transform: turn it off. |

### Metrics and model ranking

| Key | Type | Default | What it does |
|---|---|---|---|
| `metrics` | list | `[mae, rmse, mase, seasonal_mase]` | Metrics to compute during benchmarking. Available: `mae`, `rmse`, `mape`, `smape`, `mase`, `seasonal_mase`, `r2`, `pinball`, `coverage`. |
| `production_metric` | string | unset (automatic) | Metric used to auto-select the best model when `production_model` is unset. Left unset, it is automatic: `crps` when `source_is_cumulative` or `target_is_nonnegative` is set, `seasonal_mase` otherwise. `seasonal_mase` (scaled by the same-time-yesterday baseline) is the right comparison for daily-seasonal HA sensors. `crps` chooses from the **Published forecast** table instead: each model is scored on the whole forecast window as it would be published, and the lowest CRPS wins unless its rest-of-day totals are more than 25% worse than a plain average. A metric you set is always used as set; on a sensor that is mostly near zero, `mae`, `mase` and `seasonal_mase` favour a forecast of "almost nothing, always", and the log says so. |
| `production_model` | string | unset | Pin a specific model name. Unset = auto-pick by `production_metric`. |
| `selected_model` | string | unset | Which model the Results-tab UI highlights by default. The `/select-model` click in the UI persists here. |

### Conformal prediction and stability

| Key | Type | Default | What it does |
|---|---|---|---|
| `conformal_coverage` | float in (0, 1) | `0.8` | Nominal coverage of the prediction interval. Default 0.8 publishes `_upper_80` / `_lower_80` companion sensors. Raise to 0.9 if downstream automations need wider safety margins; lower to 0.5 for diagnostic plots. |
| `interval_method` | `auto` / `symmetric` / `asymmetric` | `auto` | Shape of the prediction interval. `symmetric` publishes the forecast ± one width. `asymmetric` publishes separate lower and upper edges, for values that cannot go below zero and occasionally spike. `auto` uses `asymmetric` when `source_is_cumulative` or `target_is_nonnegative` is set, `symmetric` otherwise. |
| `clear_forecast_log_on_retrain` | bool | `true` | Whether other models' logged forecasts are cleared when you promote a model, or when a finished benchmark changes the best model. The log of the model that publishes (the promoted model, else the benchmark's best) is always kept: its band and accuracy figures are built from it. Set `false` only if you want to keep every model's history for offline analysis. |

#### How the conformal bands are calibrated

The published `_upper_<pct>` / `_lower_<pct>` sensors use **split
conformal prediction with a rolling residual buffer** — not ACI
(Gibbs-Candès 2021) or any other adaptive variant. The implementation
trades the formal coverage guarantee for zero retraining cost:

- **Calibration set.** Per-lead absolute residuals from the deployed
  `(forecast, actual)` pairs in `forecast_log`, capped at the most
  recent 14 days, from every retrain of the publishing model in that
  time. An interval is used once it has finished, that is once a
  reading at or after its end has been stored; the interval still in
  progress is not compared with its forecast.
- **Cumulative sources.** When `source_is_cumulative` is true the
  forecast is a per-interval increment, so each residual compares it
  with that interval's increment, built the way training builds its
  labels: the sum of the counter's rises from each reading to the next,
  counting the reading itself after a reset (a drop to below 90% of the
  previous reading). A smaller drop is a measurement dip, which the
  recovery cancels. An interval with no readings counts as zero use, so
  a counter that only logs changes is scored on its quiet intervals
  too, and the rise after a quiet spell or a recorder outage counts in
  the interval where it was recorded. The band, its coverage, and every
  per-interval figure on the Forecast Accuracy tab, as well as the
  `_forecast_accuracy` sensor, use this scale.
- **Per-lead-bucket quantile.** For the requested `conformal_coverage`
  level (default 0.8), we take the `level`-th quantile (= 80th
  percentile for 80% bands) of `|residual|` per lead bucket — for an
  absolute-residual band, coverage equals the quantile level directly.
  (Before v2.41.0 the `(1 − α/2)` signed-residual rule was applied to
  `|residual|`, so nominal-80% bands realised ~90% coverage and were
  ~1.5× wider than calibrated.) A step's lead is the time from the
  moment the forecast is issued to the start of that step's interval,
  and each step takes the quantile of the errors logged at the same
  lead.
- **Asymmetric band.** With `interval_method: asymmetric` (the `auto`
  choice for non-negative targets) the band is not centred on the
  forecast. Past errors are kept with their sign and grouped by how large
  the forecast was when they were made; each new forecast takes its lower
  and upper edge from the group it falls in. A low forecast gets a narrow
  band that sits just above zero, and a high forecast gets a wide one that
  reaches further up than down. The lower edge is held at zero only where
  it would otherwise be negative. Until about 30 errors have been
  collected the symmetric band is published. Lead time is allowed for
  as well: each past error is divided by the usual size of an error at
  its lead, and the edges for a new step are multiplied by the usual
  size at that step's lead, so the band widens along the forecast where
  the errors do.
- **Retrains are pooled.** The errors of every retrain of the same
  model inside the 14 days count alike. An error's size depends far
  more on how far ahead the forecast was than on which retrain made it,
  and a retrain that is a few hours old has no errors at all for the
  steps further ahead than that. (From v2.24.0 to v2.59.0 only the
  current retrain's errors were used, so with a daily retrain most of
  the forecast took one width from the shortest leads, and a nominal
  80% band held roughly 55–65% of readings.)

**Behaviour across retrains:**

- **Same champion, new weights** (e.g. the 24h auto-retrain). Nothing
  restarts: the new weights' forecasts join the same 14-day window. If
  a retrain changes how accurate the model is (new covariates, changed
  settings), the band follows over the next 14 days.
- **Champion change.** `forecast_log` rows from the previous champion
  are deleted when you promote another model
  (`clear_forecast_log_on_retrain` controls this, default on).
  Calibration restarts from scratch. The cold-start chip in the
  Forecast Accuracy tab shows "Calibrating · N of M residuals" until
  the new champion has enough samples. Over the first day, the steps
  further ahead than the new model has been forecasting have no errors
  of their own yet and take the width of the steps that do, which is
  usually too narrow. Running a benchmark does not clear the promoted
  model's log.

**When the bands lie.** Split CP assumes the calibration residuals
are exchangeable with the test residuals. Household sensors routinely
violate that — trend, weekly seasonality, regime shifts — so realised
coverage on any specific bucket (weekday evening, Sunday morning,
24h-ahead) can diverge from the nominal level even when the headline
coverage looks fine. The Forecast Accuracy tab surfaces the worst-
mis-covered bucket alongside the headline coverage chip; the offline
diagnostic at `scripts/conformal_coverage_check.py` prints the full
hour-of-day / weekday-weekend / per-lead breakdown for ad-hoc
analysis (add `--cumulative` for an experiment with
`source_is_cumulative: true`, or it reports coverage against the raw
counter). If buckets ≥5pp off nominal persist across multiple days,
the bands need an adaptive method — see the script's output for
options.

---

## Published Home Assistant sensors

When an experiment is in `mode: production`, the app publishes the following sensors. The placeholder `<name>` is the experiment's `publish_name` (or `name` if unset) prefixed by `publish_prefix`.

| Entity | Value | Notes |
|---|---|---|
| `sensor.mlfl_<name>_forecast` | The next interval's forecast value. | Attributes include the full future curve as a list of `{datetime, value}` pairs. |
| `sensor.mlfl_<name>_interval` | The next interval's value, expressed as a per-interval increment. | Published only when `source_is_cumulative` is true (otherwise identical to `_forecast`). |
| `sensor.mlfl_<name>_cumulative` | The integrated forecast curve. Resets at local midnight when `source_is_cumulative` and `reset_daily` are both true, starting from today's use so far (after `load_subtract`, when set) and adding what is forecast from now on; otherwise a running total over the forecast window, starting at zero. For a target in W, kW or MW that total is the energy of the forecast, in Wh, kWh or MWh. | Useful for daily-budget automations (EV planning, hot-water tank pre-heat). Shows `unknown` with `status: signed_predictions` when the forecast dips below zero, because a running total of signed values drifts; for targets that can't be negative (solar power, demand) set `target_is_nonnegative: true`. |
| `sensor.mlfl_<name>_upper_<pct>` | Upper conformal band at the `<pct>` coverage level (default `80`). | Renamed to match `conformal_coverage` — e.g. `_upper_90` if you set `0.9`. Shows `unknown` with `status: no_conformal_bands` until enough residuals have been calibrated; cold-start may take ~10 forecast cycles. |
| `sensor.mlfl_<name>_lower_<pct>` | Lower conformal band. | As above. |
| `sensor.mlfl_<name>_forecast_accuracy` | Mean absolute error of the next-interval forecast over the last 30 days. Per interval when `source_is_cumulative` is true. | Recomputed on every forecast publish. Attributes carry the full lead-time curve (`lead_hours`, `mae`, `rmse`, `sample_count`) and the first-versus-latest revision MAE. `status` reads `accumulating` until a next-interval forecast has been scored. |
| `sensor.mlfl_<name>_last_benchmark` | ISO timestamp of the most recent benchmark completion. | `device_class: timestamp`. Updated by every benchmark, including one started from the Training tab. Home Assistant drops it when it restarts; it comes back at the next benchmark rather than being re-created, so automations on it don't fire for a benchmark that didn't happen. Attributes include outcome, duration, winner, and a truncated error string when the cycle failed — convenient triggers for HA automations. |
| `sensor.mlfl_<name>_last_retrain` | ISO timestamp of the most recent retrain. | Same shape as `_last_benchmark`; after a Home Assistant restart it comes back at the next retrain. |
| `sensor.mlfl_last_run` | ISO timestamp of the app's most recent successful forecast or retrain, across all experiments. | A heartbeat, updated within a minute: if it stops advancing, the app has stopped forecasting. |

Home Assistant does not keep these sensors across its own restart. The app checks every minute and puts the forecast sensors and `sensor.mlfl_last_run` back with the last forecast's values, then refreshes them at the next forecast. After the app itself starts, each experiment with a trained model forecasts within two minutes; an experiment still training appears when its retrain finishes.

Forecast sensors exist only while their experiment is in production. When you switch an experiment to lab or delete it, the app removes its forecast sensors within about two minutes. When you change its `publish_name`, `publish_prefix` or `conformal_coverage`, forecasts keep the old names until the next retrain, and the old sensors are removed once the new ones appear. The `_last_retrain` and `_last_benchmark` sensors stay while the experiment exists. Removed sensors keep their recorded history in Home Assistant; removal needs Supervisor 2026.02 or later, and on older versions the app leaves them in place.

---

## Web UI tour

Open the UI via the app's **Open Web UI** button (HA ingress).

- **Dashboard.** One card per experiment. Click into a card to drill in. The grid refreshes via HTMX without losing scroll position or expanded panels. **Run All Benchmarks** queues a benchmark for every experiment that is not already running or queued; they run one at a time. A waiting card shows **Queued (#n)**, which you can click to take it out of the queue, and **Stop Training**, shown while a benchmark of the experiment is running, stops all of that experiment's training at once: the benchmark, any retrain (scheduled or from a button), tuning, covariate analysis, and a scheduled retrain still waiting in the queue, which then runs at its next scheduled time. A retrain stopped this way keeps the previous model. Tuning, covariate analysis or a retrain running on its own has no stop button.
- **Experiment page tabs.**
  - **Settings.** All knobs above as a form. Editing here writes back to `mlfl.yaml` atomically. Includes a pre-flight **Data sanity check** that reports rows fetched vs expected, biggest gap, recorder freshness, missing-value rate, and (for cumulative sensors) max-increment hits — run this before a benchmark to catch a 14-day flatline before you spend an hour training. The **Target** section's **Replace…** control swaps the experiment's `target_entity` for a different sensor in place (keeping its name, covariates and other settings); since everything trained or measured against the old sensor is now stale, this clears the cached model, logged forecasts and benchmark scores after a confirmation prompt.
  - **Models.** Per-model toggle, default vs tuned MAE, **Promote to Production** button. Quick-preset chips (Fast / Balanced / Thorough) flip groups of toggles to match the starter sets in `docs/MODEL_GUIDE.md`.
  - **Tuning.** Bayesian optimisation (Optuna TPE) per model. The search minimises the score the experiment picks its best model by (CRPS on the published forecast, or the Production metric one step ahead), names it, and offers the trial with the lowest value. The default vs tuned comparison uses the most recent 20% of the history, which the search does not see; with too little history it is labelled in-sample. **Tune All Enabled** sweeps every enabled backend sequentially.
  - **Results.** Composite mean rank across MAE / RMSE / MASE (Demšar-style averaging of per-fold ranks — see [`docs/RANKING_NOTES.md`](docs/RANKING_NOTES.md) for what the rank does and does not claim) with 95% bootstrap CIs over fold resamples so the leaderboard can flag genuine ties ("T#1") rather than promoting a single winner that's within noise of second place. Models that errored on at least one fold are listed separately under **Did not complete** rather than ranked last — keeps the comparison like-for-like. Under the published-forecast table, a line compares the top model with your production model and says whether the difference is consistent; that takes at least six days whose forecasts do not overlap, about a month of history at a one-day horizon. Plus the always-on "vs Seasonal Naive" skill chip, a pairwise model-comparison matrix (paired-t test on per-fold MAE), the training-window vs test-window drift verdict (PSI), and a "Compare with previous run" strip — the last five benchmarks are retained and diff-able.
  - **Forecast Accuracy.** Three-layer diagnostic: verdict chip, per-horizon error chart, retrain-history chips (filter the chart to a specific `(model_name, model_version)` cohort). Conformal-band calibration countdown surfaces "Calibrating · N of 10 residuals" rather than a silent blank.
  - **Forecast Comparison.** Add up to five third-party forecast sensors (Solcast, a utility curve, another model) right on the tab, and it scores this app's published forecast head-to-head against each — all against the actuals — as an **accuracy leaderboard** (rank by a composite or a single metric, with #1/#2/#3 badges), plus an overlay chart, an error-by-time-of-day chart, and (for trajectory sensors) a per-horizon error curve. Unit-aware, with a per-interval ↔ cumulative toggle; sources stay provisional until they have 7 days of overlap. Scoring runs once the experiment is in production. See *Configuration reference → External forecast comparison*.
  - **Predictions** and **Covariate Analysis.** Forecast-trace overlay and an automatic search across covariate combinations to identify which signals genuinely improve forecasts.
- **System page.** CPU-core / nice-priority controls (actually applied).

---

## Operations

### Logs

The app log is visible from the HA app page or via the Web UI's **Logs** tab. Every line carries a short phase tag in square brackets — useful for `grep`-ing:

| Tag | Subsystem |
|---|---|
| `[APP]` | Top-level lifecycle. |
| `[CFG]` | Config loading and atomic writes. |
| `[HA]` | Home Assistant REST / WebSocket. |
| `[DB]` | SQLite cache and forecast log. |
| `[PREP]` | Pre-processing pipeline (cumulative → interval, gap fill, outlier clip). |
| `[FEAT]` | Feature engineering (lags, temporal encodings, rolling stats). |
| `[COV]` | Covariate resolution (history fetch, future-attribute parsing). |
| `[SOLAR]` | Sun-elevation and clear-sky physics. |
| `[MODEL]` | Per-backend training and prediction. |
| `[BENCH]` | Benchmark orchestration. |
| `[TRAIN]` | Production retrain cycles. |
| `[PUB]` | Sensor publication back to HA. |
| `[WEB]` | FastAPI request handling. |

**Persistent log files** (v2.37+) live in `/data/ml_forecast_lab/logs/` inside the container:

* `mlfl.log` — size-rotated, 10 MB × 5 backups (≈50 MB total). Always tails the most recent activity. Open it with the **File editor** app or via Samba.
* `mlfl-daily.log` + `mlfl-daily.log.YYYY-MM-DD` — one file per UTC day, kept for 14 days. Easier to grep against a specific date when investigating an issue.
* Both files use the same `[PHASE] level [module] message` format as the console log, so they're directly greppable.
* Suppress the daily archive by setting `MLFL_DAILY_LOG_KEEP=0` in the app environment (the size-rotated log keeps working).
* Disk footprint is bounded — ~50 MB live + (typical INFO-level daily volume × 14 days).

### Sending a replay bundle with a bug report

When forecasts look wrong, flat or zero, the most useful thing to attach to a bug report is a **replay bundle**. On the experiment's **Settings** tab, under **Replay Bundle**, click **Download replay bundle**. The app runs the same data fetch a retrain would, then the forecast your production model would publish, and saves a zip that lets the maintainer re-run both on the current code and see exactly where the result differs from yours. It holds:

* the sensor and covariate history the app fetched from Home Assistant, and the cached history it read from its database;
* the future values the forecast read — Solcast or other forecast attributes, and weather forecasts from `weather.get_forecasts`;
* the forecast-accuracy history the confidence band is calibrated from;
* your experiment settings and the time the bundle was made;
* the trained production model;
* what the app produced: the resampled data, the training table, a fingerprint of the training windows (neural models), and the forecast with its band.

Making a bundle trains nothing, publishes nothing and does not change your data or models. It takes a few seconds longer than a data sanity check. The bundle also records whether the saved model gives the same forecast as the running one, and whether it matches the copy the app would load after a restart — both are common causes of "the forecast changed after I restarted".

**Privacy:** the bundle contains this experiment's sensor history, the forecasts it read, the trained model (for some model types this includes recent sensor values) and your Home Assistant latitude and longitude, which the solar features need. Check you are happy to share these before attaching it to a public issue.

### Backing up trained models

`/share/ml_forecast_lab/` contains the model cache, SQLite database, and forecast log. The HA **Backups** app already picks this up if you have backups configured for app data. To export by hand: download the directory through the Samba / SSH app.

### Rolling back a bad retrain

Every retrain archives the previous champion under `<model_dir>/previous/` before overwriting. From the production experiment header, click **Roll back** — the current model and the previous model swap atomically and the live cache rehydrates. Single-generation cap (one rollback deep) keeps SD-card writes bounded.

### Resetting an experiment

To wipe accuracy history and start fresh:

1. From the experiment header, click **Delete experiment**, or delete the entry from `mlfl.yaml`.
2. Restart the app. The next benchmark starts from zero.

The SQLite database survives the experiment deletion — only the per-experiment cached model and forecast-log rows are removed.

### Updating the app

Updates are delivered via the HA app store like any other app. Read the [CHANGELOG](CHANGELOG.md) before upgrading — the changelog calls out behaviour changes that require config edits.

### Developer mode — running a branch (maintainers only)

> **For app development only.** This runs unreleased code and is a remote-code-execution surface. Leave `developer_mode` **off** for normal use. It is off by default, and while off the feature is completely hidden — no card, no endpoints, no hint it exists.

If you're developing the app and want to try a branch without rebuilding the image:

1. Set `developer_mode: true` in the app **Configuration** tab and restart the app.
2. A **Developer** card appears at the bottom of the **System** tab. Pick a branch of `psweens/ml-forecast-lab` from the dropdown (it's populated live from GitHub; the ↻ button refreshes it, and the running branch is marked) and click **Fetch & run branch**. If the list can't load — e.g. a GitHub API rate limit — expand **…or enter a branch name manually** and type it (e.g. `claude/my-feature`).
3. The app downloads that branch from GitHub, stages it as an overlay under `/data`, installs any new dependencies the branch adds (**live progress streams into the card**), and restarts. On the next boot it runs the branch's code instead of the bundled release. A persistent **Developer build** banner and the annotated version string (`2.43.0 (dev: my-feature@1a2b3c4)`) confirm you're off-release.
4. Click **Revert to bundled** (or just set `developer_mode: false`) to return to the shipped version on the next restart.

Notes and limits:

- Only branches of this repository can be run — you supply a branch name, never a URL.
- The bundled image is never modified; the overlay lives in `/data` and is removed on revert.
- First fetch needs internet access on the Pi.
- **New dependencies:** if a branch adds Python packages (e.g. the foundation-model backends' `chronos-forecasting` / `granite-tsfm`), only the genuinely-new ones are installed into the running environment before the restart — existing packages are left as the image built them. This step can take a few minutes and is **skipped on 32-bit ARM** (`armv7l`), which has no wheels for the compiled stack; those backends stay unavailable there. Dependencies installed this way persist across restarts but are wiped by an app update/rebuild — re-fetch the branch to reinstall. (For a permanent install, the dependency belongs in `requirements.txt` and a normal release.)
- Requires the Supervisor API (`hassio_api`), used solely to restart the app after install/revert.

---

## Troubleshooting

### "Not enough data" when starting a benchmark

The app needs roughly `cv_folds × interval_minutes × test_size` worth of history per fold. With defaults (5 folds, 30-min interval), aim for **at least 30 days** in HA's recorder. If your recorder retention is the HA default of 10 days, either raise `recorder.purge_keep_days` in `configuration.yaml` or wait — the app will pick up once enough history has accumulated.

### Companion sensors don't appear after promotion

Check the app log for `[HA]` errors. The most common causes:

- `homeassistant_api: true` got disabled in `config.yaml` (it shouldn't have been; the app declares it). Restart the app to refresh the token.
- The experiment is still in `mode: lab`. Promotion in the UI also flips the mode; if you changed YAML by hand, make sure `mode: production` is set.
- A sensor name collision. The first publish logs `Publishing forecast for <name>: base=sensor.mlfl_<name>` — check the actual entity ID and search HA's developer tools.

### Forecast sensors unavailable after a restart

Since v2.52.7 they should be back within a couple of minutes of Home Assistant or the app starting. If one stays unavailable, look in the app log for:

- `Retrying the retrain for <name>` — Home Assistant wasn't answering; `Retrying the forecast for <name>` — the forecast's data couldn't be fetched or its sensors couldn't be posted. The app retries after 2, 5 and 15 minutes, then hourly or on the normal schedule if that is sooner.
- `Retrain failed for <name>` without a retry line — training itself failed; the experiment's card shows the error.
- `Timers for <name>: … retrain IMMEDIATELY (no cached model)` — there was no saved model, so the sensors appear once that retrain finishes.

### Conformal bands show "unknown"

`_upper_<pct>` / `_lower_<pct>` show `unknown` until enough residuals have been calibrated (default 10 deployed predictions whose actuals have arrived). Until then the Forecast Accuracy tab shows a countdown ("Calibrating · 4 of 10 residuals · ~3 h to bands"). After ~3 forecast cycles in production the bands should appear.

If they vanished after a retrain: v2.24.0 had a regression where the conformal query filtered too strictly to the fresh model version. Upgrade to v2.27 or later, which falls back to pooled residuals during cold-start.

### Repairs shows "The unit has changed" for an `mlfl_` sensor

Home Assistant raises this repair when a sensor's unit no longer matches the unit its long-term statistics were recorded in. Before v2.52.6 a restart could publish the forecast sensors without a unit for up to a day. Update the app and choose **Close**: the repair clears itself at Home Assistant's next hourly statistics check once the sensor carries its unit again.

Don't use **Fix issue** for this case. "Update the unit…" rewrites the stored unit to the empty one, so the same repair returns in reverse once the unit is back. "Delete all old statistic data" discards the sensor's statistics. If you changed the target sensor's unit on purpose, the repair is genuine. To pin the unit whatever the target reports, set `units:` on the experiment in `mlfl.yaml`.

### Solar forecasts go positive at night

You're not opted into the physics gate. Set:

```yaml
include_sun_elevation: true
include_clear_sky_irradiance: true
```

on the solar experiment. The gate zeros production forecasts whenever past `clear_sky_ghi` indicates night — and the new covariates also improve daytime accuracy substantially.

### "Database not available" on the Forecast Accuracy tab

The SQLite forecast log is empty — either a fresh install, or you have just promoted a different model and `clear_forecast_log_on_retrain` cleared the previous one's forecasts. Wait one or two production cycles.

### Forecasts collapse to a flat line

Four usual causes:

1. The target has a long stretch of identical values that the model is overfitting to. The Settings-tab Data sanity check surfaces zero-run length and missing-value rate.
2. The covariates with `role: future` are returning `unavailable`. The `[COV]` log lines show how each covariate resolved per cycle. A weather entity that briefly stops exposing `forecast` will starve future covariates of values and the model defaults to a flat extrapolation.
3. A covariate is mostly imputed rather than data, or returned nothing this cycle. If Home Assistant can't return a covariate's history, the app uses its saved history; with none saved, tree models get the covariate's typical training value, and the log says `covariate(s) [...] the model was trained on are missing from this cycle's data`. Its `<name>_missing` flag is raised only if the model was trained with gaps in that covariate, and the log says which; a model trained before v2.54.0 gets 0 instead until its next retrain. A `role: future` covariate whose forecast is still available keeps getting it for the forecast steps. All other models (neural, foundation, classical and baseline) skip the forecast instead (`Channel-name mismatch`). The per-cycle **covariate manifest** in the `[APP]` log block reports each covariate's true coverage as `obs=<observed>/<grid points>`, read off the same series the model is handed. Below 90% it is marked ⚠; below 50% it is marked ⛔ and repeated as its own `WARNING` line. A mostly-masked covariate carries almost no signal; its `<name>_missing` indicator tells the model so, but the honest fix is to seed the cache or drop the covariate. If the covariate is absent for whole CV folds, a `WARNING` names those folds — those folds benchmark a covariate-free model, so the leaderboard is averaging across two different problems.
4. `recency_half_life_days` is too small for your data. Try setting it back to `0` (uniform weighting) on stable targets.

### Out-of-memory on the Pi

Disable the heaviest backends (`tft`, `crossformer`, `timesnet`, `patchtst`) and rerun the benchmark. The Quick-preset **Fast** chip on the Models tab does this in one click. If OOMs persist, lower `cpu_cores` to `2` — concurrent backend training is more memory-hungry than CPU-bound.

### App takes 10+ minutes to start the first time

Expected. LightGBM, XGBoost, and PyTorch all compile native extensions for `aarch64` on first install. Subsequent updates use the cached image and start in seconds.

For anything else, the `[BENCH]`, `[MODEL]`, `[WEB]`, `[HA]`, `[PREP]`, `[FEAT]`, `[COV]`, `[CFG]`, `[DB]` tags should let you narrow the failure to a subsystem in a few `grep`s.

---

## Upgrading and version compatibility

- **Backwards compatibility.** `mlfl.yaml` is auto-migrated where possible: deprecated fields (`horizons_minutes`, `database`, and the v2.41.0-removed `output_units`, `custom_metrics`, `stability_focus`, `future_covariate_features`, `daily_loss_weight`, `loss_balance`) are silently stripped and the file is rewritten, and the legacy `subtract: [entity_id]` list is loaded but ignored with a deprecation warning in the log. Migrate to `load_subtract` with explicit `source` / `on_missing` per sensor.
- **Default changes between versions.** Several knobs have changed their defaults in recent releases — most notably `production_metric` (`mae` → `seasonal_mase` → automatic), `outlier_quantile` (`0.995` → `0.999`), and `recency_half_life_days` (`7` → `0`). The CHANGELOG calls these out per version.
- **2.30.0 ingress-only.** Direct port 5052 exposure was removed. The web UI is now reached exclusively through HA's authenticated ingress proxy. If you were proxying directly to the port, switch to ingress.

See [CHANGELOG.md](CHANGELOG.md) for the full release history.
