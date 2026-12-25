# Model Guide — Picking Backends to Benchmark

ML Forecast Lab ships with 32 model backends. You don't need all of them — that's a lot of compute for a Pi, and many overlap in behaviour. This guide is a practical "which should I enable?" pre-flight that takes about 5 minutes to read.

The short version: **start with `lightgbm`, `xgboost`, `lstm`, and `cnn`.** Add more once you've seen how those do on your data. If you have almost no history yet, add `chronos_bolt` — it forecasts zero-shot from pretrained weights and needs no training data at all.

## The 32 backends at a glance

| Family | Backend | Strength | Weakness | Speed |
|---|---|---|---|---|
| Tree | `lightgbm` | All-rounder, handles tabular features beautifully | Can over-rely on calendar features if covariates weak | Fast |
| Tree | `xgboost` | Like LightGBM but slightly different bias | Same | Fast |
| Tree | `catboost` | Robust to default hyperparams, handles categorical natively | Slow on Pi | Slow |
| Recurrent | `lstm` | Captures long temporal dependencies, well-understood | Can be unstable on small data, slow vs newer linear baselines | Medium |
| Recurrent | `gru` | Lighter than LSTM, often comparable | Same caveats as LSTM | Medium |
| Recurrent | `segrnn` | Segment-wise GRU with parallel multi-step decoding (Lin et al. 2023) — long-horizon accuracy at a fraction of LSTM/GRU recurrence steps | Newer — less battle-tested | Fast |
| Convolutional | `cnn` | WaveNet-style dilated causal convs, strong on cyclical patterns | Less interpretable than trees | Medium |
| Convolutional | `timesnet` | 2D-vision backbone for time series, captures multi-period seasonality | Heavy, ~2-3× slower than CNN | Slow |
| Convolutional | `moderntcn` | Modernised large-kernel TCN (Luo & Wang 2024, ICLR) — transformer-class accuracy at convolution cost | Newer — less battle-tested | Fast |
| Linear / MLP | `dlinear` | Decomposition-Linear (Zeng 2023): simple, surprisingly competitive | Limited capacity | Very fast |
| Linear / MLP | `nlinear` | Variant of DLinear, sometimes wins on stationary series | Same limited capacity | Very fast |
| Linear / MLP | `tsmixer` | All-MLP mixer, strong on multivariate | Newer — less battle-tested | Fast |
| Linear / MLP | `timemixer` | Multi-scale TSMixer variant | Same | Fast |
| Linear / MLP | `tide` | Time-series Dense Encoder (Das 2023), strong on covariate-heavy targets | Tuning-sensitive | Fast |
| Linear / MLP | `sparsetsf` | Sparse TS Forecasting, parameter-efficient | Newer paper | Very fast |
| Linear / MLP | `xpatch` | EMA seasonal-trend decomposition, dual CNN + MLP streams (Stitsyuk & Choi, AAAI 2025) — tracks level shifts faster than DLinear's moving average | Newer — less battle-tested | Fast |
| Linear / MLP | `cyclenet` | Learns the daily/weekly cycle explicitly as a trainable buffer and forecasts only the residual (Lin et al. 2024, NeurIPS Spotlight) — built for strongly periodic sensors | Needs a stable cycle (`cycle_len` = steps per cycle); aperiodic targets gain nothing | Very fast |
| Frequency-domain | `fits` | ~10k params, frequency-domain interpolation | Niche — wins on highly seasonal targets | Very fast |
| N-BEATS | `nbeats` | Neural basis expansion — strong empirical record | Heavy, slow training | Slow |
| N-BEATS | `nhits` | Neural hierarchical interpolation, often beats N-BEATS | Same | Slow |
| Transformer | `patchtst` | Patch-based transformer, often top of academic benchmarks | Slow, needs more data | Slow |
| Transformer | `itransformer` | Variable-as-token inversion, competitive on multivariate | Same | Slow |
| Transformer | `crossformer` | Cross-variable attention, multivariate-focused | Heavy | Slow |
| Transformer | `tft` | Temporal Fusion Transformer, interpretable variable selection | Heaviest in the catalogue, very slow | Very slow |
| Transformer | `timexer` | Built for exogenous variables (Wang et al. 2024, NeurIPS): patch tokens + cross-attention to covariate tokens | Needs meaningful covariates to earn its keep | Medium |
| Foundation | `chronos_bolt` | Amazon's pretrained zero-shot forecaster — works with no training history, strong out of the box | Univariate (ignores covariates); first use downloads ~30 MB of weights | Fast |
| Foundation | `ttm` | IBM Granite Tiny Time Mixer — zero-shot at 1-5M params, lightest foundation model published | Univariate; fixed context/horizon geometry; first use downloads weights | Fast |
| Classical | `arima` (statsforecast) | Strong baseline on stationary univariate series | Univariate only — ignores covariates | Medium |
| Classical | `ets` (statsforecast) | Exponential smoothing, good seasonal decomposition | Univariate only | Medium |
| Classical | `theta` (statsforecast) | M3 competition winner, low-complexity | Univariate only | Fast |
| Baseline | `seasonal_naive` | "Tomorrow looks like today": repeats the reading from the same time one day earlier — sanity check | Trivial — but if it wins, your sophisticated models are wasted | Trivial |
| Baseline | `seasonal_profile` | The mean at each time of day, weekdays and weekends separately — the model to beat on intermittent targets | No lags or covariates: it cannot react to what just happened | Trivial |
| Baseline | `daily_profile` | Hierarchical: the recent day's shape scaled toward a projected daily total — nails day-level amplitude | Within-day timing is still seasonal-naive's; no covariates yet | Trivial |

## Decision flow

**Always include `seasonal_naive`.** It costs nothing and tells you whether the problem is even worth modelling. If your fancy transformer can't beat naive, the issue isn't the model — it's the data, the covariates, or the target framing.

**Then pick by data shape:**

- **<2 weeks of history** → trees (`lightgbm`, `xgboost`), `seasonal_naive`, and the zero-shot foundation models (`chronos_bolt`, `ttm`). Supervised neural models will overfit; the foundation models don't train on your data at all, so they're immune — this is the cold-start niche they were added for.
- **2 weeks – 2 months** → add `lstm`, `cnn`, `dlinear`, `nlinear`, `moderntcn`, `segrnn`, `xpatch`, `cyclenet`. Skip the heavy transformers.
- **2 months – 6 months** → add `nhits`, `patchtst`, `tide`, `tsmixer`, `timexer`. This is the sweet spot for the modern architectures.
- **>6 months** → also try `tft`, `crossformer`, `timemixer` if you want to invest the compute.

**Then pick by target characteristics:**

- **Strong daily / weekly seasonality** (e.g. household load, water demand): trees + `nhits` + `fits` are usually winners; `cyclenet` is built for exactly this shape (set `cycle_len` to your steps-per-day, e.g. 48 at 30-min sampling).
- **Noisy, sparse, low SNR** (e.g. EV charging, intermittent appliances): trees + `seasonal_naive`. Neural models often struggle here — the noise overwhelms the signal. To train the neural backends to keep their peaks instead of flattening them, set `loss_fn: dilate` (or the Guided **"catching the peaks"** answer) — it scores shape and timing separately so a slightly-mistimed spike isn't double-penalised (costs more training time).
- **Mostly near zero, with events at habitual times of day** (drawn-off or dispensed quantities, appliance cycles): add `seasonal_profile`. Whether an event lands in a given interval is close to unpredictable; how often and how large events are at that time of day is not, and that table is this model. With a few weeks of history the learned backends typically reproduce it with a shallower shape and a lower level — see `docs/investigations/2026-11-intermittent-demand-flat-forecast.md`.
- **Daily total matters more than within-day timing** (e.g. hot-water / heat energy, daily demand): add `daily_profile` — it forecasts the recent day's shape scaled toward a projected daily total, so it tracks big-vs-small days where a flat seasonal-naive can't.
- **Covariate-driven** (e.g. heating ~ outside temp, solar ~ irradiance): `tide`, `tft`, `tsmixer`, `timexer` shine when the target is mostly explained by external features — `timexer` is the only transformer in the catalogue designed *specifically* around exogenous variables.
- **Univariate, no good covariates**: `arima` and `ets` (statsforecast) are surprisingly hard to beat, and `chronos_bolt` / `ttm` bring modern zero-shot accuracy to exactly this setting. Don't underestimate classical baselines.
- **Solar generation specifically**: tree models with the built-in solar-physics covariates (`include_clear_sky_irradiance`, `include_sun_elevation`) typically win. Pure neural backends without those covariates struggle to learn the day/night structure.

## Speed tradeoffs on a Pi 5

A typical 60-day, 30-min experiment with default hyperparameters takes roughly:

| Tier | Backends | Per-fold time |
|---|---|---|
| Fast | `seasonal_naive`, `dlinear`, `nlinear`, `theta`, `fits`, `sparsetsf`, `cyclenet`, `chronos_bolt`*, `ttm`* | < 5s |
| Medium | `lightgbm`, `xgboost`, `cnn`, `gru`, `segrnn`, `xpatch`, `tsmixer`, `timemixer`, `moderntcn`, `timexer` | 5–30s |
| Slow | `lstm`, `nbeats`, `nhits`, `patchtst`, `itransformer`, `tide`, `arima`, `ets`, `catboost`, `timesnet` | 30s–2min |
| Very slow | `tft`, `crossformer` | 2–10min |

\* Zero-shot — no training happens at all; "fit" is a weight load (first ever use also downloads the pretrained weights from the Hugging Face Hub, ~5–30 MB, cached afterwards). Inference per window is a single CPU forward pass.

`arima`, `ets`, `theta`, `chronos_bolt` and `ttm` do their work at forecast time, once per scored row. Since v2.62.0 every row of a test fold is scored for every backend (before, a sequence backend skipped the last `future_periods − 1` rows of each fold), so on a short history their benchmark time grew: with 14 days at 30 minutes and a 24-hour horizon, from 49 to 96 forecasts per fold.

With 5 CV folds, multiply each by 5. A "throw everything at it" benchmark with all 32 backends enabled takes 1-2 hours on a Pi 5. A more reasonable setup with 6-8 selected backends finishes in 10-20 minutes.

## The seasonal period, and the history a reference model reads

`seasonal_naive`, `daily_profile`, `arima`, `ets` and `theta` have a
`seasonal_period`, in steps. Left at 0 (the default on the Models page, and
what an unset `model_params` entry means) it is one day in steps of the
experiment's `interval_minutes`: 96 at 15 minutes, 48 at 30, 24 at hourly.
Until v2.62.0 it was 48 steps at every interval, so the "vs Seasonal Naive"
reference looked back 12 hours at 15 minutes and two days at hourly. A
period set for a model is used as given, for example 168 for a weekly
pattern on hourly data.

The three classical backends refit on every window they forecast, and a
seasonal fit gets expensive quickly: AutoARIMA takes about 0.5 s per refit
at a 48-step season, 0.9 s at 96, 3 s at 144 and more than 90 s at 288. The
automatic one-day period is therefore fitted as a season only up to 96
steps. At intervals shorter than 15 minutes these backends fit no seasonal
term (on the last 384 readings, about 0.1 s per refit) and are plain
ARIMA / exponential smoothing / Theta references there; set a
`seasonal_period` for the model to force a seasonal fit and accept the
cost.

These five backends and the two pretrained ones (`chronos_bolt`, `ttm`)
read more target history than the one-day input window holds: a day back
for the seasonal repeat, four seasons for a classical refit, the model's
context length (about ten days) for a pretrained one. They are given the
readings directly before each window, from the same grid the window was cut
from. Until v2.62.0 they joined the window to a stretch saved at the last
retrain, with whatever lay between the two missing.

## Pragmatic starter sets

**The "minimum viable" set** (good for any sensor, fast enough for a Pi):
```yaml
models_enabled:
  - seasonal_naive   # baseline sanity check
  - lightgbm         # tree all-rounder
  - xgboost          # second tree opinion
  - lstm             # neural reference
  - dlinear          # linear baseline — often surprisingly good
```

**The "I have decent data and want a real benchmark" set:**
```yaml
models_enabled:
  - seasonal_naive
  - lightgbm
  - xgboost
  - lstm
  - cnn
  - nhits            # often the best modern neural for covariate-rich targets
  - patchtst         # transformer reference
  - tide             # if you have strong covariates
```

**The "univariate target, classical baselines" set:**
```yaml
models_enabled:
  - seasonal_naive
  - arima
  - ets
  - theta
  - chronos_bolt     # zero-shot foundation model — modern univariate reference
  - lightgbm         # tree comparison even on univariate
  - dlinear          # linear comparison
```

**The "brand-new sensor, no history yet" set** (zero-shot — produces sensible
forecasts from day one, before any supervised model has enough data to train):
```yaml
models_enabled:
  - seasonal_naive
  - chronos_bolt     # Amazon Chronos-Bolt, pretrained
  - ttm              # IBM Granite TTM, pretrained
  - lightgbm         # will overtake the zero-shot models as history accrues
```
Re-benchmark after a few weeks: once there is enough history, the trained
backends usually overtake the zero-shot ones because they can exploit your
covariates and sensor-specific quirks. Note the foundation backends need
internet access on first use (pretrained weight download, cached afterwards)
and are not available on `armv7` builds.

## After the benchmark

Open the **Models** tab — the composite mean rank averages per-fold ranks across MAE / RMSE / MASE simultaneously (the Demšar-style averaging step; not the full Demšar (2006) Friedman/Nemenyi test, which doesn't apply to CV folds of one series — see [`RANKING_NOTES.md`](RANKING_NOTES.md)). The winner is the model whose rank is most consistent across folds and metrics, not just the lowest single-metric error.

Each rank now ships with a 95% bootstrap CI over fold resamples (e.g. `mean_rank 1.4 [1.0–2.8]`) so you can spot when two models are tied within fold noise. If a model is flagged **T#1** instead of **#1**, its CI overlaps the leader's — the data doesn't really support picking between them and the simpler/faster choice is fine.

If two models tie within rank 1.0–1.4, prefer the simpler / faster one. The trees (`lightgbm`, `xgboost`) usually edge out the heavy transformers on consumer-grade data unless you have months of high-resolution history.

If `seasonal_naive` wins or comes close, that's actionable information: your problem is mostly periodic, and the "fancy" models aren't earning their compute. Stick with naive or trees.

## Tuning

Once you've identified a winner, the **Tuning** tab runs Bayesian optimisation (Optuna TPE) on its hyperparameters. Default tuning budget is 40 trials per model — enough to rank hyperparameter configurations without wasting Pi compute. The search minimises the score the experiment selects its best model on (CRPS on the published forecast where the leaderboard selects on it, otherwise the production metric one step ahead) and offers the trial with the lowest value; the tab names the score and lists it per trial beside the value for the default parameters. Every trial is fitted and scored on the first 80% of the history, and the default-versus-tuned comparison is measured on the last 20% (marked in-sample when the history is too short to hold rows back). A neural trial trains the same extended windows as the benchmark and the retrain, under a 30-epoch cap. The "Apply Tuned Params, Promote & Retrain" button does what it says: writes the tuned params back to `mlfl.yaml`, promotes the model to production, and kicks off an immediate retrain so the new sensors start publishing within minutes.
