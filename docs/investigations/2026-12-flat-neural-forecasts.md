# Flat and low neural forecasts in every unit (v2.66.0)

**Status:** Shipped in v2.66.0, with the
[loss in standard deviations](2026-12-neural-loss-units.md). That fix gives a
sensor the same forecast in W and kWh; this one is about models whose
forecast was flat or low in both.

The pinning tests are in `tests/unit/test_neural_readout.py`:

```bash
cd ml-forecast-lab/
python -m pytest tests/unit/test_neural_readout.py -v
```

---

## TL;DR

| Backend | Defect (live up to v2.65.0) | Fix |
| --- | --- | --- |
| CNN, LSTM, GRU, Crossformer | The output layer got an average over the past block and could not tell the time of day: a nearly flat line | It reads the encoder at the last past step (Crossformer: segment) |
| PatchTST | The same, and the newest patch was half placeholder zeros | It reads every patch that lies wholly in the past |
| FITS | The level it starts from averaged the past with the empty future block: 26% to 36% low | It transforms the past block alone; learning rate 0.01, was 0.0005 |
| SegRNN | Learning rate too low: a shallow daily swing | Learning rate 0.003, was 0.0003 |

The other neural backends follow the day on the three households and the
solar series they were run on.

## Averaging the past hides the time

Five backends run an encoder over the window and hand the head one average
of it over the past block: learnt position weights (CNN), attention (LSTM,
GRU) or a plain mean over patches (PatchTST) or segments (Crossformer). The
CNN's weights start equal and stay within 15% of that after training.

The past block is 48 steps, one whole day at half-hourly intervals. The
calendar channels go through one full cycle in it, so their average is the
same whatever time the window ends, and the head can hardly tell which hour
its first step is. For 24 windows that end at each hour of a day, what an
untrained head is given varies 11 to 18 times as much with the hour when it
reads the last past step (CNN, LSTM, GRU, Crossformer). At shorter intervals
48 steps are part of a day; those were not measured.

`base.last_past_step` picks that step. The CNN is causal and the recurrent
networks run forwards, so the state there has seen the whole past block and
none of the future one.

Alternatives that were run:

- **A decoder that reads the encoder at every future step** does as well for
  CNN, LSTM and GRU (CRPS 0.461, 0.461 and 0.466 on six households) but only
  with a learning rate five times higher.
- **PatchTST at its last past patch** has a CRPS of 0.458 on six households
  and 0.270 on two solar draws, against 0.453 and 0.253 for all past patches,
  and trains for about twice as long. It is lower in three of nine series,
  among them the one hot-water draw (0.352 against 0.363). All patches,
  flattened, is also the published design.

PatchTST's old rule counted a patch as past while its centre was. At the
default lengths the newest one covered steps 44 to 51 of a 48-step past, so
half of the newest observations it read were the zeros that stand in for the
target in the future block.

## FITS started from half the level

FITS removes the mean of its input, maps the low frequencies and adds the
mean back. The input was the whole window. Its future block is zero for the
target, so with as many future steps as past ones the mean was about half
the recent level and the linear layer had to learn the other half. It did
not get there: 26% low on households, 32% on solar and 36% on hot water, in
every unit.

It now transforms the past block alone, as published, and forecasts the
recent level when nothing has been learnt. Its learning rate was too low
either way: with the past block alone at 0.0005 the level is right but the
daily cycle is not learnt (solar CRPS 0.41). Raising the rate without the
past block leaves it 2% to 16% low.

Means over ten households (London, 28 days each), two solar draws and three
hot-water draws; CRPS in standard deviations of the target:

| FITS | Households: bias | CRPS | Solar: bias | CRPS | Hot water: bias | CRPS |
| --- | --- | --- | --- | --- | --- | --- |
| v2.65.0 network, 0.0005 | −26% | 0.466 | −32% | 0.295 | −36% | 0.314 |
| Past block, 0.005 | +1% | 0.441 | −1% | 0.232 | +1% | 0.313 |
| **Past block, 0.01** | +1% | 0.441 | −1% | 0.228 | +1% | 0.313 |
| Past block, 0.02 | +1% | 0.443 | −1% | 0.216 | +1% | 0.314 |

0.01 was chosen: the three rates cannot be told apart on households and hot
water, and higher is better on solar.

## SegRNN

SegRNN keeps the time of day, but at a learning rate of 0.0003 its daily
swing was shallow. A higher rate deepens it. Means over eight households,
two solar draws and three hot-water draws:

| SegRNN | Households: CRPS | Correlation | Solar: CRPS | Correlation | Hot water: CRPS | Correlation |
| --- | --- | --- | --- | --- | --- | --- |
| 0.0003 | 0.468 | 0.28 | 0.330 | 0.74 | 0.343 | 0.05 |
| 0.001 | 0.457 | 0.32 | 0.253 | 0.83 | 0.351 | 0.20 |
| **0.003** | 0.444 | 0.37 | 0.251 | 0.84 | 0.344 | 0.25 |

At 0.003 CRPS is lower than before in 12 of the 14 series, a simulated load
included. The two others are hot water, higher by 0.002 and 0.003.

## Results

The shipped code against v2.66.0 without these changes, in W. CRPS is in
standard deviations of the target. Households 7 to 10 had no part in
choosing the design:

| Backend | Households 1 to 6 | Their correlation | Households 7 to 10 | Solar, two draws | Hot water |
| --- | --- | --- | --- | --- | --- |
| CNN | 0.488 → 0.461 | 0.19 → 0.30 | 0.464 → 0.443 | 0.353 → 0.295 | 0.337 → 0.342 |
| LSTM | 0.498 → 0.458 | 0.07 → 0.32 | 0.476 → 0.440 | 0.446 → 0.317 | 0.338 → 0.342 |
| GRU | 0.499 → 0.456 | 0.05 → 0.33 | 0.475 → 0.439 | 0.432 → 0.304 | 0.338 → 0.341 |
| PatchTST | 0.484 → 0.453 | 0.20 → 0.35 | | 0.355 → 0.253 | 0.344 → 0.352 |
| Crossformer | 0.490 → 0.455 | 0.16 → 0.33 | | 0.364 → 0.259 | 0.352 → 0.357 |

- **CRPS falls in all 52 pairs on households and solar.** The mean level
  stays within 6% of the actual one on both.
- **It rises in all 12 pairs on hot water**, by 0.4% to 3.4%, on three draws
  (PatchTST two, Crossformer one). RMSE falls there by up to 2% and the
  correlation goes from about 0 to between 0.11 and 0.25. The level there
  is 5% to 16% low, as it was without these changes (5% to 17%). A model
  that forecasts a nearly constant use loses little on a load that is off
  88% of the time.
- **On households the five are now just ahead of repeating the day before**
  (0.465 on the first six, 0.48 to 0.50 for the flat models). LightGBM is
  still ahead of them at 0.421.
- **Against v2.65.0 in W, over the ten households,** MAE changes by +1% for
  CNN and −7% for LSTM, so most or all of what the new loss costs in MAE is
  won back.

With 14 days of history instead of 28, CRPS on the first four households
falls for CNN (0.538 to 0.534), LSTM (0.541 to 0.531) and PatchTST (0.534 to
0.514), in three of four each. On the first eight it falls for FITS (0.523 to
0.506, six of eight) and SegRNN (0.519 to 0.503, all eight, one by less than
0.001).

## Cached models

No model is retrained by the update and `CACHE_SCHEMA_VERSION` stays at 5.
A checkpoint says how it was built: `readout` for the five averaging
backends, `past_only` for FITS. One without the key is from v2.65.0 or
earlier and loads into the old network (`'pooled'`, `False`), so it predicts
as it did until the next scheduled retrain. Checkpoints written by v2.65.0
were loaded into this release for these six, SegRNN, N-BEATS and N-HiTS, and
their forecasts are identical.

A schema bump would have retrained every backend on every install for a
change to six. It would also not have covered a rollback to the previous
model, which does not check the version. The old branches can go with the
next bump.

## Limits that remain

- **Weather forecasts and other future covariates do not reach these
  models.** CNN, LSTM, GRU, PatchTST, Crossformer, TFT and FITS forecast
  from the past block alone, as before.
- **A learning rate saved in the settings or by tuning is kept.** For FITS a
  low one now costs more: the level is right but the day is flat.
- **Window and interval other than 48 steps of 30 minutes** were not
  measured.

The measurements are run as described in the
[loss note](2026-12-neural-loss-units.md#reproducing).
