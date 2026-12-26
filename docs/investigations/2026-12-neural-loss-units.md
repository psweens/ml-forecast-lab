# The neural loss in the sensor's unit (v2.66.0)

**Status:** Shipped in v2.66.0. It explains and fixes a bias left open in
the [v2.64.0 note](2026-12-model-inputs.md#not-in-this-release): CNN and
LSTM forecast a household load 17% to 20% low in W and not in kW.

The pinning tests are in `tests/unit/test_neural_loss_units.py`:

```bash
cd ml-forecast-lab/
python -m pytest tests/unit/test_neural_loss_units.py -v
```

---

## TL;DR

| Defect (live up to v2.65.0) | Observed | Fix |
| --- | --- | --- |
| The default Huber loss turned from squared to absolute error at 1 in the sensor's unit | Every neural backend lower in W than in kW; 5% to 18% low on real households, hot water 46% to 91% low | Residuals in standard deviations of the training target, threshold at 3 |
| N-BEATS and N-HiTS were fitted on the target in the sensor's unit | In W a nearly flat line at a fraction of the level | Fitted on the standardised target |

MAE rises by 5% to 9% for a sensor in W. It is the price of the right
level: the median, which the old loss found, is what minimises MAE.

## Cause

`loss_fn: huber`, the default, was `nn.SmoothL1Loss` with its threshold of
1. Every backend with per-window normalisation returns to the sensor's unit
inside the network (`_RevIN.denormalize`), before the loss, so the threshold
was 1 W, 1 kW or 1 kWh. In W almost every residual is past it and the loss
is absolute error, whose minimiser is the conditional median. A load is
right-skewed, so its median lies below its mean. v2.64.0 fixed the same
defect in the tree backends, and the
[note on intermittent demand](2026-11-intermittent-demand-flat-forecast.md)
describes the mechanism there.

Evidence, from the app's own benchmark:

- Three simulated loads over 30 days, mean day-ahead bias in W and in kW:
  CNN −26% and −6%, LSTM −27% and −6%, DLinear −18% and −4%. With
  `loss_fn: mse` in W: −2%, −2% and 0%.
- `mae` and `huber` give the same bias in W to within one point (one seed).
- In W the actual value falls below the forecast 51% to 53% of the time,
  which is what a median does.
- With the residual divided by the target's standard deviation, W and kW
  give the same bias to 0.003 points. Neither the clipping of gradients nor
  the `eps` of the per-window normalisation adds anything measurable at
  these magnitudes.
- The published path (`_retrain_and_cache`, then
  `_compute_cached_forecast`), five simulated loads against the day that
  followed: LSTM −16% in W and 0% in kW, CNN −18% and 0%.

**Early stopping is not involved.** The v2.64.0 note suspected its margin;
`_step_early_stop` takes `min_delta` as a share of the best loss.

## The threshold

`_ScaledPointLoss` divides the residual by the standard deviation of the
training target (`target_loss_scale`) and `NEURAL_HUBER_THRESHOLD_SD` is 3.
MSE and MAE are divided by the same scale. That moves neither minimiser, and
it stops the gradient that reaches the fixed clipping norm from depending on
the unit. DLinear's pinball loss (`quantiles`) is divided by it as well.

Twelve London households (Low Carbon London, January and February 2013, 28
days each), mean bias of the day-ahead forecast. "v2.65.0" is the old loss
in the unit named; the other rows are the same in every unit:

| Loss | DLinear | NLinear | LSTM | CNN |
| --- | --- | --- | --- | --- |
| v2.65.0, W | −10% | −5% | −18% | −15% |
| v2.65.0, kW | −2% | −3% | −6% | −4% |
| v2.65.0, kWh | −1% | −1% | −2% | 0% |
| 1 sd | −5% | −4% | −9% | −8% |
| 2 sd | −1% | −1% | −4% | −2% |
| **3 sd** | −1% | −1% | −2% | 0% |
| Squared error | 0% | 0% | −1% | +1% |

Simulated hot water, zero in 88% of the half-hours, three draws:

| Loss | DLinear | NLinear | CNN |
| --- | --- | --- | --- |
| v2.65.0, W | −84% | −46% | −91% |
| v2.65.0, kW | −28% | −20% | −37% |
| v2.65.0, kWh | −12% | −3% | −10% |
| 1 sd | −49% | −31% | −56% |
| 2 sd | −19% | −15% | −29% |
| **3 sd** | −12% | −4% | −13% |
| Squared error | −7% | −2% | −5% |

- **3 sd is what a load in kWh per half hour already had.** One kWh is
  about that far out, so those sensors keep their forecasts (MAE, CRPS and
  RMSE within 1%) and the others join them.
- **1 sd, the value of the tree backends, was rejected.** It would have cut
  the hot-water forecast of a kWh sensor by a third to a half.
- **Squared error was not made the default.** It is a little closer on hot
  water, but gives up the protection against single spikes, and anyone with
  `huber` saved in their settings would have kept the bias.

Cost of 3 sd for a sensor in W, against v2.65.0 on the households: MAE +5%
to +9%, CRPS +1% to +4%, RMSE −2% to +4%.

## N-BEATS and N-HiTS

The other neural backends normalise each window and return their output to
the sensor's unit with the window's own level and spread. These two do not:
their inputs are standardised over the training set and their head predicted
the target as it is. A head that starts near zero had hundreds of units to
climb in W, and did not get there within the training budget. Scaling the
loss alone does not repair that (CRPS 0.52 on a simulated load, against 0.46
in kW).

`ForecastModel._standardise_target` now gives them a standardised target and
`_in_target_units` undoes it. Three ways of centring were compared, each
divided by the standard deviation and fitted with the threshold at 3. Means
over ten of the London households (six for v2.65.0 in W); MAE and CRPS in
standard deviations of the target:

| Target | N-BEATS bias | MAE | CRPS | N-HiTS bias | MAE | CRPS |
| --- | --- | --- | --- | --- | --- | --- |
| v2.65.0, W | −46% | 0.743 | 0.500 | −56% | 0.819 | 0.531 |
| v2.65.0, kWh | +4% | 0.612 | 0.431 | +4% | 0.603 | 0.427 |
| Not centred | +2% | 0.601 | 0.435 | +3% | 0.614 | 0.440 |
| Training mean | +11% | 0.615 | 0.425 | +11% | 0.621 | 0.424 |
| **Mean of the window's past block** (as shipped) | 0% | 0.592 | 0.433 | 0% | 0.606 | 0.442 |

| Series | Target | N-BEATS bias | CRPS | N-HiTS bias | CRPS |
| --- | --- | --- | --- | --- | --- |
| Room temperature, °C, three draws | v2.65.0 | −3% | 0.909 | −3% | 0.903 |
| | Training mean | 0% | 0.428 | 0% | 0.409 |
| | **Window's past** | 0% | 0.357 | 0% | 0.349 |
| Hot water, three draws | v2.65.0, W | −100% | 0.306 | −100% | 0.308 |
| | v2.65.0, kWh | −12% | 0.320 | −10% | 0.318 |
| | Training mean | −15% | 0.316 | −14% | 0.316 |
| | **Window's past** | −12% | 0.319 | −7% | 0.322 |

- **The training mean was rejected for its level.** A forecast was pulled to
  the level of the training weeks. One household used about 40% less after
  its first week, and its forecast came out 45% (N-BEATS) and 52% (N-HiTS)
  high. Its CRPS is the best of the three on the households, by 2% to 4%.
- **No centre was rejected** because a target far from zero compared with its
  spread, such as a room temperature or an air pressure, would then be as
  far out of reach as a load in W was (not run).
- **The window's past block** follows a level that moves and has the lowest
  bias. Unlike per-window normalisation it does not divide by the window's
  own spread, which is close to zero on a quiet day.
- The windowed centre applies to the linear head, which `auto` selects.
  `zscore` keeps its mean and spread per horizon and its floor at zero. The
  bounded activations (`softplus`, `relu`, `exp`, `sigmoid`) get a scale and
  no centre, because their range is the target's only while zero stays zero.

The published path for N-BEATS, five simulated loads against the day that
followed: +3% in W and in kW. CNN and LSTM are at +2% in both, from −18% and
−16% in W.

## Cached models

No model is retrained by the update and `CACHE_SCHEMA_VERSION` stays at 5: a
cached model is fed the same inputs as before, and predicts as it did. The
new loss applies from the next scheduled retrain. N-BEATS and N-HiTS
checkpoints have always stored a level and a spread for the target, 0 and 1
when it was not standardised, so those saved by v2.65.0 load unchanged.

Training and validation losses on the training chart are now in standard
deviations and cannot be compared with those of earlier runs.

## Limits that remain

- **`loss_fn: dilate` still depends on the unit.** Its shape term is in the
  unit squared and its timing term has none, so the balance between them
  differs between W and kW. Not measured.
- **`use_revin: false`** leaves the backends that offer it fitting the raw
  target, as N-BEATS did, except with `output_activation: zscore`. In W
  they can be expected to be flat.
- **FITS** was 23% low in kW as well on the one simulated load it was run
  on. Not investigated.
- **The trees' threshold of 1 sd** may be too low on intermittent loads: the
  v2.64.0 note records −16% to −27% on hot water.
- **CNN, LSTM and GRU are nearly flat in every unit.** See below.

### Why CNN, LSTM and GRU are nearly flat

On six of the households their day-ahead forecast swings by 21%, 12% and 12%
of the real daily range and barely follows it (correlation 0.19, 0.07 and
0.05). The loss has no part in it: these figures are with the new one.

All three run an encoder over the window and hand the head one weighted
average of it over the past block. The CNN's weights start equal and stay
within 15% of that after training. The past block is 48 steps, one whole day
at half-hourly intervals, and an average over a whole day is nearly the same
whatever time the window ended, so the head can hardly tell which hour its
first step is. Shorter intervals, where 48 steps are part of a day, were not
measured.

A prototype whose head reads the encoder at the last past step instead,
means over the six households in W with the new loss:

| Backend | CRPS | CRPS, last step | MAE | MAE, last step | Correlation | Correlation, last step |
| --- | --- | --- | --- | --- | --- | --- |
| CNN | 0.488 | 0.461 | 0.683 | 0.640 | 0.19 | 0.30 |
| LSTM | 0.498 | 0.458 | 0.709 | 0.621 | 0.07 | 0.33 |
| GRU | 0.499 | 0.454 | 0.717 | 0.621 | 0.05 | 0.34 |

CRPS falls in all 18 pairs of household and backend, by 2% to 16%. For
comparison, on the same households repeating the day before scores 0.465 and
LightGBM 0.421: the three backends go from behind the first to about level
with it or just ahead. On two draws each of simulated series the mean CRPS
of the three goes from 0.412 to 0.288 for solar, from 0.514 to 0.481 for a
household load and from 0.328 to 0.324 for hot water, lower in every pair.
CNN and LSTM come out up to four points lower in level on hot water. A decoder
that reads the encoder at every future step does as well (0.461, 0.461 and
0.466) but only with a learning rate five times higher. Neither is in this
release: the change alters the network, so cached models would have to
retrain.

## Reproducing

The measurements run `_run_benchmark` with `_fetch_and_preprocess` replaced
by the series. The household data is public: "SmartMeter Energy Consumption
Data in London Households", UK Power Networks, half-hourly kWh.
