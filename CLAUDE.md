# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

ML Forecast Lab is a Home Assistant app (add-on) that forecasts any HA sensor: it benchmarks
a fleet of time-series model backends on the sensor's history, promotes a winner, retrains it
on schedule, and publishes calibrated forecasts (with 80% conformal bands) back to HA as
sensors. Never write a literal backend count in code or docs: `models.WIRED_BACKENDS` is the
single source of truth and `tests/unit/test_backend_count.py` fails any README/DOCS claim (or
pinned docstring) that drifts from it — update the prose in the same change that adds or
removes a backend.
Target hardware is a Raspberry Pi 5 (8 GB, no GPU, ARM64), which drives most performance
decisions. The intended user mindset is "benchmark once, run forever".

This is an add-on *repository* (root `repository.yaml` makes it installable in HA); the entire
application lives under `ml-forecast-lab/`. The root holds only store metadata and the
top-level README.

## Running Tests

Run everything from `ml-forecast-lab/` — there is no pytest config file, so the rootdir and
test imports resolve from the working directory.

```bash
cd ml-forecast-lab
pip install -r requirements.txt -r tests/requirements-dev.txt   # full deps (torch is large)

python -m pytest tests/unit/ -v --tb=short          # unit suite (what CI runs; ~3 min)
python -m pytest tests/smoke/ -v --tb=short         # FastAPI UI/API gate (~10 s, web deps only)
python -m pytest tests/integration/ -v --tb=short   # real train→predict→publish path (~3–4 min)

# single test / class
python -m pytest tests/unit/test_missingness_masking.py::TestOrdering -v

# fast all-backends config/shape check without paying training cost
python tests/dryrun_pipeline.py
```

The integration suite is slow — save its output to a file and grep that, rather than piping to
grep and re-running when the pattern was wrong. CI (`.github/workflows/tests.yml`) runs the
three suites as separate jobs; the smoke job installs only the web stack, so smoke tests must
not import ML backends. `pandas` is pinned `<3.0` and `numpy` `<2.0` — match those locally or
pandas-3 behaviour differences will bite. There is no linter or formatter configured; match the
surrounding style. `tests/synthetic/` holds research harness scripts (`run_phase*.py`), not
pytest suites — they produced the reports in `docs/investigations/`.

### Training dumps

When an experiment sets `debug_save_training_dumps: true`, each retrain writes a bundle to
`<config_dir>/debug/<experiment>/<UTC-iso>/`: `meta.json` (hyperparams, channel order, flags),
`training.parquet` (the exact combined frame that fed `fit()`), `sliding_window.npz` (neural
tensors), and `forecast.parquet` (the immediate post-retrain forecast). This is the production
training surface captured offline — built for the "synthetic tests pass but production fails"
regression signature. It is captured *after* preprocessing, features and missingness resolution,
so it cannot be replayed; use a replay bundle for that.

### Replay bundles

The Settings-tab **Download replay bundle** button (`POST /experiment/{name}/replay-bundle`)
captures two stages on separate shadow apps, each recording every HA and history-database
response it receives (writes are suppressed), plus the configs and the capture instant:
the **training frame** (`_prepare_training_frame` → `_build_training_windows`) and the
**forecast** (`_compute_cached_forecast` → `_conformal_bands`, using the production model
saved from memory into the bundle). Replay it against the current tree:

```bash
cd ml-forecast-lab
python -m ml_forecast_lab.replay bundle.zip --trust-model      # grid → frame → windows → forecast
python -m ml_forecast_lab.replay bundle.zip --until frame -v    # stop early, show pipeline logs
```

It reports per stage which columns / window channels / forecast inputs moved and from where.
Exit 0 = identical, 1 = differs, 2 = could not run. Things to know:
- The forecast stage loads the bundled model with the backend's own loader (pickle for
  several backends), so it only runs with `--trust-model` — for a bundle from a public issue
  that means running a stranger's code; do it in a throwaway container or VM.
- Same host fingerprint (machine, Python, library versions) → everything must be
  bit-identical. Across hosts, tree/profile backends stay exact, torch backends get a
  1e-4-relative tolerance and statsforecast differences are informational.
- `forecast/report.json` → `model_roundtrip` and `manifest.json` → `forecast.disk` say
  whether the saved model reproduces the live one and whether disk matched memory — check
  them first for "changed after restart" reports.
- Replay is strict: a request the bundle never recorded raises `UnrecordedCall`. Every miss
  is logged even where the pipeline swallows the exception, and exits 2. Adding I/O to the
  fetch or forecast path therefore needs the recorders in `replay.py` extended in the same
  change (`api_call` is allow-listed to `weather.get_forecasts` only). Design, comparison
  policy and the traps (lossless codecs, swallowed misses): `docs/investigations/2026-09-replay-bundles.md`.

### Debugging journal

`docs/investigations/*.md` records what past investigations found (neural-PV root causes,
prototype fixes, phase observations). Read the relevant one before debugging a "forecasts are
wrong/flat/zero" report, and add a new file when an investigation learns something a future
session would want. Deep design rationale lives there too — see the CHANGELOG rules below.

## Release mechanics

The version lives in **two places that must agree**: `ml-forecast-lab/config.yaml` (`version:`)
and `ml_forecast_lab/__init__.py` (`__version__`). `release.yml` refuses a tag whose name
(`v<version>`) doesn't match `config.yaml`, and the **tag annotation body becomes the GitHub
release notes** — write it at tag time: `git tag -a v<version> <merge commit>
--cleanup=verbatim -F <file>`, where the file holds that version's CHANGELOG section. A
lightweight tag publishes the commit message instead, and without `verbatim` git strips the
`###` headings.

HA Supervisor reads `config.yaml` off `main` to offer users the update, and updating the add-on
restarts it; the model-cache `schema_version` gate in `_restore_cached_models` then decides
whether cached models survive or retrain. Bump that schema version whenever a change alters what
a cached model would be fed at inference relative to what it was trained on (a training-side
feature or window change). Two kinds of change need no bump:

- An inference-only fix that brings the inputs back in line with training — a retrain would
  rebuild the same model (v2.54.0).
- A new network inside a backend, if the checkpoint records which network it holds and one
  without that key still loads the old network (`readout`, `past_only`; v2.66.0).

Release commits follow `v<version>: lowercase one-line summary`.

### Version assignment (what a PR bumps)

Because Supervisor offers updates straight off `main`, merging a version bump
*is* releasing it — so the bump belongs in the same PR as the change it ships,
in both files, with its CHANGELOG entry.

- **Patch (2.y.Z)** — fixes and diagnostics that do not change what any model
  is fed or how rankings are computed: UI, logging, analytics queries,
  manifest wording.
- **Minor (2.Y.0)** — anything a user's results can move on: changed feature
  construction or preprocessing, benchmark/ranking behaviour, new config
  fields or covariate roles, adding/removing a backend, anything that bumps
  the model-cache `schema_version`. Corrective releases that shift benchmark
  results ship as their own minor so the shift is attributable to one update.
- **Major** — has stayed at 2 for the whole public history; treat it as a
  maintainer decision, never assign it yourself.
- **No bump** — repo-internal changes users never receive: tests, CLAUDE.md,
  `docs/` (the maintainer shelf), CI.

### PR, comment, and commit hygiene

Do not append "Generated with Claude Code" footers, session links
(`claude.ai/code/session_...`), or any other AI-attribution boilerplate to PR
bodies, PR/issue comments, or commit messages in this repository — maintainer
preference. A `Co-Authored-By:` trailer on commits is fine.

### Documentation ships with the change

A PR that changes behaviour updates every shelf it touches in that same PR —
CHANGELOG entry, `README.md`/`DOCS.md` where user-visible, `docs/` where the
design changed — never as a follow-up. Two tests enforce part of this rule:
`test_backend_count.py` (backend counts in prose) and
`test_model_param_defaults.py` (defaults on the Models page). The rest is
convention, so check before pushing: does any prose still describe the old
behaviour?

## CHANGELOG conventions (read before writing an entry)

The CHANGELOG is **user-facing release notes for HA users, not a design record**. HA's Update
dialog renders every section between the installed and the latest version, often on a phone,
to people who use the app but don't read its code. Write for that reader. House style:

- Sections `### Added` / `### Fixed` / `### Changed` only, in that order.
- Each item is a **bold one-sentence summary of what is better for the user**, then a short
  bullet list, one plain sentence per bullet: what they may have noticed, who is affected (when
  not everyone), what is different now, and anything they should do. 2–5 bullets; aim for under
  ~80 words per item.
- Use the words people see in HA and the app's UI: sensor names, the Repairs page, tab names,
  `mlfl.yaml` keys they set. No function names, code paths, HTTP codes, attribute values or
  internal terms ("publish", "resolve", "cache", "target"). Name a cause only when it tells the
  user whether they're affected, and then in their terms ("a sensor from another app").
- Don't name other projects, apps, integrations or vendors; describe them generically.
  Specifics belong in the linked investigation note.
- Call it an **app**, never an add-on: Home Assistant renamed add-ons to apps.
- Give any action the user must take its own bullet ("If HA shows this repair, choose **Close**").
- Causes, mechanisms, measurements, design choices and review findings go in
  `docs/investigations/*.md`, linked as the item's last bullet, `[Technical details](<absolute
  GitHub URL>)`, never inlined.
- Factual, past tense for what was wrong, no marketing.
- The duplicate `## 2.49.2` heading is a known pre-existing quirk — leave it.

Example:

```markdown
**Forecast sensors keep their unit after a restart.**

- After rebooting, Home Assistant could show a "The unit has changed" repair for the app's
  forecast sensors, and their statistics had a gap.
- This mostly affected experiments that forecast a sensor from another app.
- The app now remembers each sensor's unit across restarts.
- If Home Assistant shows this repair, choose **Close** rather than **Fix issue**; it clears
  itself within a couple of hours.
- [Technical details](https://github.com/psweens/ml-forecast-lab/blob/main/docs/investigations/2026-10-unit-repairs-after-restart.md)
```

## Architecture

### Core modules (`ml_forecast_lab/`)

| Module | Role |
|--------|------|
| `main.py` | `MLForecastLabApp` — all orchestration: fetch, benchmark, retrain, forecast ticks, publishing (~9k lines; grep it, don't read it) |
| `preprocessing.py` | Resampling to the grid, cumulative→interval, outlier clip, load-subtract, **`resolve_missingness`** (the single row-selection point) |
| `features.py` | `build_features` (lags/rolling/temporal), sliding-window builders, warm-up arithmetic, neural channel selection |
| `covariates.py` | `CovariateResolver` — covariate history fetch/cache and future-forecast resolution |
| `benchmark/runner.py` | `BenchmarkRunner` — CV folds (positional indices), per-fold training/eval for all backends |
| `models/` | Registry of backends behind one interface (`WIRED_BACKENDS` is the count of record); `is_neural` splits tabular vs sequence handling; optional deps degrade gracefully (chronos/ttm absent on armv7) |
| `db.py` | `HistoryDB` (SQLite): history cache, forecast log, accuracy/coverage analytics. Tables are keyed by **entity**, so experiments sharing a sensor share a table; retention is the max across them |
| `web/app.py` | FastAPI UI + API (what the smoke tests boot) |
| `ha_interface.py` | HA REST history/state access, `normalise_history` |
| `solar_physics.py` | Deterministic sun-elevation / clear-sky-GHI features via pvlib |
| `config.py` | `ExperimentCfg` / `CovariateCfg` dataclasses and YAML load/validation |
| `debug_dump.py` | The per-retrain training/forecast bundle dumper described above |
| `replay.py` | Replay bundles: record the pipeline's HA/cache inputs, re-run them offline and compare per stage |
| `dev_branch.py` | Maintainer-only overlay for running a git branch inside the add-on — not a user feature |

### The data pipeline (order is load-bearing)

1. `_fetch_and_preprocess` — HA history + SQLite cache → resample to a **complete time grid
   with NaN preserved**. It must never drop rows: lags and rolling windows are positional
   (`target.shift(k)`), so a punctured index silently redefines every lag.
2. `build_features` over that unbroken grid.
3. `_supervised_frame` → `preprocessing.resolve_missingness` — the single row-selection point.
   The role rule: a missing **label** excludes the row and is **never imputed**; a missing
   **feature** is masked, causally imputed (expanding median over strictly prior observations;
   hold-forward for binary), and flagged with a `<name>_missing` indicator. Target-derived
   features share one aggregate `y_missing`. It also returns a **window frame** (imputed
   complete grid + per-row label mask) that all sequence-model sliding windows are built from.
4. Six consumers of that frame: benchmark, production inference, retrain-and-cache, the cached
   forecast tick, hyperparameter tuning, and covariate analysis. Tree backends get engineered
   features + a recursive multi-step forecast; neural backends get sliding windows with dense
   multi-horizon heads ("extended window" = past block + future-known-features block).

### Invariants that tests pin (don't relax them; update tests deliberately if a spec changes)

- **Gap-free experiments are bit-identical across releases**: same feature matrix, row count,
  and sliding windows. Anything data-dependent (indicator columns, window drops) must be a
  no-op when the data has no gaps. (Gap-free here means a sensor recorded once per interval;
  v2.64.0 changed the labels of sensors recorded on change, by design.)
- A non-cumulative target's label is the **time average of the state the sensor held**
  (`preprocessing.held_state_mean`), and the grid forecasts are scored against
  (`db._materialise_held_state_grid`) is built by the same rule with the same
  `gap_max_minutes`. Change one and the other must follow, or accuracy figures and bands are
  measured against a different quantity from the one the model was trained on.
- Every reader of per-interval actuals (both Forecast Accuracy views, the Forecast Comparison,
  the "typical" figure) takes them from `db._materialise_actuals_grid`; none builds its own
  from raw readings. The interval still filling is drawn where a chart needs it and never
  scored (v2.65.0).
- A counter's interval in progress is completed at inference only (`_interval_in_progress`,
  `_complete_interval`): it never changes a training frame, the forecast's anchor or its first
  target, and it takes its issue time from `now` so a replay bundle reproduces it.
- Labels are never imputed anywhere — training, scoring, conformal calibration, or window
  targets (windows whose horizon labels are unmeasured are dropped, not filled).
- The inference-time indicator set is **pinned from the model cache** (`missing_indicators`),
  never re-derived from the `_missing` name suffix — a real sensor can legitimately be called
  `*_missing`.
- `np.nan_to_num` at feature-matrix boundaries goes through `_nan_to_num_guarded` only; a bare
  call is a silent bug-absorber (that's how the v2.27.10 regression survived a release).
- A neural forecast does not depend on the sensor's unit. Point losses go through
  `ForecastModel._point_loss`, which measures residuals in standard deviations of the training
  target. A bare `SmoothL1Loss` has its threshold in the sensor's unit, so a load in W is fitted
  to its median and forecast low (v2.66.0). `loss_fn: dilate` is the known exception.
- The output layer of CNN, LSTM, GRU and Crossformer reads the encoder at the last past step
  (`base.last_past_step`), and PatchTST's reads every past patch. Neither may get an average over
  the past block: over a whole day the calendar channels average out and the forecast goes flat.
  The future block holds no observed target, so no level may be taken over it (v2.66.0).
- `MODEL_PARAM_SCHEMA` (`web/app.py`) is a copy of the backends' constructor defaults. The Models
  page saves only what differs from it and tuning takes its default run from it, so a changed
  constructor default changes there too.
- Coverage/diagnostic thresholds are fixed constants, not config knobs.

## Testing conventions

- New behaviour gets a dedicated `tests/unit/test_<feature>.py` whose module docstring names the
  version and the defect it pins.
- The house harness for pipeline tests (`_StubHA` / `_make_app` / `_recorder_rows`) lives in
  `tests/unit/test_covariate_coverage.py` and `test_missingness_masking.py` — copy it, don't
  reinvent. Log assertions use `caplog.at_level(..., logger="ml_forecast_lab.main")`.
- Source-contract tests (asserting a code snippet exists in `main.py`) are used deliberately to
  pin wiring that unit tests can't reach; expect to update them when refactoring those lines.
- Comments in this codebase record constraints and version markers (`v2.xx.x:` / audit refs),
  not narration — keep that idiom.

## Documentation audiences

`ml-forecast-lab/README.md` and `DOCS.md` render inside HA's app UI (Info/Documentation tabs) —
write them for HA users, and call it an app, not an add-on. `docs/` (MODEL_GUIDE, RANKING_NOTES, investigations/) is the
maintainer/design layer. Match depth to shelf.
