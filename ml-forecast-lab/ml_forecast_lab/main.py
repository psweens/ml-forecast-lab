"""
Main application entry point and event loop for ML Forecast Lab.

Orchestrates the loading of configuration, initialisation of components,
and management of the main forecast/benchmark loop with FastAPI web server.
"""

import asyncio
import dataclasses
import logging
import os
import signal
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd
import uvicorn

from ml_forecast_lab.training_events import TrainingEvent, TrainingEventBus

logger = logging.getLogger(__name__)

# Age-based forecast_log retention (audit F5). Must stay above the UI's
# largest analytics window (90 days) so pruning never truncates a view
# the user can select. Pruned per-experiment on the retrain cadence.
FORECAST_LOG_RETENTION_DAYS = 120

# v2.52.7: retry delays (minutes) after a retrain or forecast failed because
# HA was unreachable — Core restarting, or the app starting first. Indexed
# by consecutive failures, the last repeating; never later than the normal
# cadence.
HA_RETRY_MINUTES = (2, 5, 15, 60)
# v2.52.7: settle time before the first forecast after the app starts, so
# integrations still loading after an HA start can provide covariates.
STARTUP_FORECAST_DELAY_SECONDS = 120
# v2.52.7: how often the app checks that HA still holds its sensors. HA
# does not restore REST-posted states, so after a Core restart they are
# missing until posted again.
HA_STATES_CHECK_SECONDS = 60
HEARTBEAT_ENTITY = "sensor.mlfl_last_run"


def _ha_unavailable(exc: Optional[BaseException]) -> bool:
    """True when *exc*, or an exception it was raised from, is
    ``HAUnavailableError``."""
    from ml_forecast_lab.ha_interface import HAUnavailableError
    seen = set()
    while exc is not None and id(exc) not in seen:
        if isinstance(exc, HAUnavailableError):
            return True
        seen.add(id(exc))
        exc = exc.__cause__ or exc.__context__
    return False


def _resolve_output_activation(exp_cfg, model_name: str = '') -> str:
    """
    Resolve ``ExperimentCfg.output_activation`` to a concrete activation.

    The ``'auto'`` alias picks a sensible default based on the model backend
    and target's physical nature:

    - LSTM                                            → ``'zscore'`` (target
      z-score normalisation with linear head, denormalised at inference;
      conditions gradients across widely-varying target scales and is the
      best general default for recurrent backends)
    - Other neural                                    → ``'linear'``
      (unbounded output; non-negativity for cumulative / non-negative
      targets is enforced by the publish-time clamp instead — see the
      ``target_is_nonnegative`` clip in ``_forecast_with_cached`` /
      ``_run_production_inference``)

    History: v2.37 PF8 originally picked ``'relu'`` for non-negative
    targets, which produced the user-reported flat-zero forecast via
    dying-ReLU; v2.37.1 switched to ``'softplus'`` on the theory that
    its non-zero gradient everywhere immunises against the collapse.
    Empirically it does not: with the (since-removed) cumulative-loss
    term inactive — which is every real deployment, since
    ``daily_loss_weight`` defaulted to 0 — the zero-valued half of a
    PV/demand target keeps pushing the pre-activation down until
    float32 softplus saturates to exactly 0 with a vanishing gradient,
    and the daytime signal can no longer recover. The integration suite
    (``tests/integration/test_pv_forecast_pipeline.py``) pins this:
    softplus collapses flat, a linear head trains cleanly. v2.41.0
    therefore resolves 'auto' to 'linear' and moves the non-negativity
    guarantee to the publish boundary, where a clamp costs nothing and
    cannot interfere with optimisation. Users can still pin
    ``output_activation: softplus`` explicitly.
    """
    act = getattr(exp_cfg, 'output_activation', 'auto')
    if act == 'auto':
        # LSTM's encoder state is highly sensitive to target scale; z-scoring
        # the target keeps loss-landscape curvature bounded regardless of the
        # raw target magnitude. Makes the LSTM work well out-of-the-box on
        # targets ranging from small fractions to large cumulative values.
        if model_name == 'lstm':
            return 'zscore'
        return 'linear'
    return act


def _apply_output_activation(model, exp_cfg) -> None:
    """
    Apply the experiment's ``output_activation`` to a freshly-created model.

    Silently no-ops for tree backends (lightgbm/xgboost) that don't expose
    the parameter — ``set_params`` raises ``ValueError`` for unknown kwargs
    and we treat that as "not a neural model, skip".
    """
    if not getattr(model, 'is_neural', False):
        return
    try:
        model.set_params(output_activation=_resolve_output_activation(
            exp_cfg, getattr(model, 'name', '')
        ))
    except (ValueError, TypeError):
        # Backend doesn't support output_activation (older checkpoint being
        # loaded pre-v2.11.0, or a neural backend not yet migrated).
        pass


def _apply_idle_value_fill(result: 'pd.DataFrame', exp_cfg) -> int:
    """
    Fill NaN slots in ``result['y']`` with an idle value before the
    final ``dropna``. Returns the number of rows filled.

    Two paths, both gated on ``target_is_nonnegative=True``:

    1. **Solar / irradiance** (``clear_sky_ghi`` or ``sun_elevation``
       in result columns): use solar physics to identify night-time
       slots and force ALL of them to ``exp_cfg.idle_value`` (default
       0.0) — not just the NaN ones. PV output is physically ~zero
       when the sun is below the horizon, so a non-zero night row is
       always a gap-fill artefact (see the note on interpolation
       below), never real data. Daytime NaN is preserved — a
       clear_sky_ghi > 0 row with a NaN target is a real sensor
       outage worth surfacing via the dropna step rather than
       silently masking.

    2. **Non-solar non-negative** (no physics features present, but
       ``idle_value`` explicitly set): fill ALL remaining NaN slots
       with ``idle_value``. Covers EV chargers / batteries / pumps
       that report ``unavailable`` when idle. The user asserts
       "this sensor is at <idle_value> when it's not reporting"; if
       a daytime outage shows up it'll be masked the same way. This
       path is opt-in only — when ``idle_value`` is None (default)
       the original drop-on-NaN behaviour is preserved.

    Background: HA's recorder is delta-storage based — when a sensor
    sits at a constant value (or goes ``unavailable``) for hours, it
    records one transition and then nothing. The default
    ``gap_handling='interpolate'`` only fills gaps up to
    ``gap_max_minutes`` (90), so 10-14h overnight gaps stay NaN and
    ``result.dropna()`` deletes every idle row. The model then trains
    on an active-only window and has no signal for the idle state —
    at inference it produces non-zero predictions during the idle
    period and the daily shape is distorted.

    ``log_transform=True`` is fine for ``idle_value=0`` (log(1+0)=0).
    For non-zero ``idle_value`` with log_transform, the caller is
    expected to have already log-transformed the target series; the
    written value is taken as-is (no auto log-transform here — the
    user knows their data better than we do).
    """
    if not getattr(exp_cfg, "target_is_nonnegative", False):
        return 0
    if "y" not in result.columns:
        return 0

    idle_value = getattr(exp_cfg, "idle_value", None)
    has_physics = (
        "clear_sky_ghi" in result.columns
        or "sun_elevation" in result.columns
    )

    # NOTE: there is deliberately no "return early if no NaN" guard here.
    # The solar path below also has to correct non-NaN night rows that
    # gap-fill interpolation planted with spurious generation, so a frame
    # with zero NaNs can still have work to do.

    if has_physics:
        # Solar path: use physics to gate the fill so daytime outages
        # remain visible to dropna. idle_value overrides the default 0.0
        # for users with a measurable inverter standby.
        fill_value = idle_value if idle_value is not None else 0.0
        if "clear_sky_ghi" in result.columns:
            night_mask = result["clear_sky_ghi"].fillna(0) <= 0
        else:
            # -0.833° is the standard astronomical horizon (accounts
            # for atmospheric refraction). Anything below is night.
            night_mask = result["sun_elevation"].fillna(-90) < -0.833
        # Force EVERY night row to the idle value, not just the NaN ones.
        # PV generation is physically ~zero whenever the sun is at or
        # below the horizon, so a non-zero night row is never real data —
        # it is a gap-fill artefact. With the default
        # ``gap_handling='interpolate'`` the resample step linearly
        # interpolates the first slots after dusk toward the next
        # morning's value and back-fills the rest of the overnight gap
        # with a neighbouring daytime reading, so the night ends up
        # non-NaN AND non-zero. The old ``isna() & night_mask`` mask
        # skipped those rows and the model trained on a non-zero night,
        # predicting phantom 23:00 generation. Overwriting the whole
        # night removes the artefact. Daytime NaN is still preserved
        # (``night_mask`` is False there) so a genuine daylight outage
        # surfaces via the dropna step.
        y = result["y"]
        fill_mask = night_mask & (y.isna() | (y != fill_value))
    else:
        # Non-solar path: ALL NaN → idle_value, but only when the
        # user has explicitly declared what idle means. No physics
        # to distinguish "natural idle" from "real outage" — that's
        # the trade-off the idle_value field surfaces.
        if idle_value is None:
            return 0
        fill_value = idle_value
        fill_mask = result["y"].isna()

    n_filled = int(fill_mask.sum())
    if n_filled > 0:
        result.loc[fill_mask, "y"] = fill_value
    return n_filled


# Backwards-compatibility shim — v2.37.3 introduced
# _apply_solar_night_fill as the public helper; v2.37.4 generalised
# it. Keep the old name as an alias so external imports / pinned
# tests don't break.
_apply_solar_night_fill = _apply_idle_value_fill


# Blow-up cap for a log-inversion divergence. The canonical implementation
# lives in preprocessing so the benchmark runner shares the exact same rule
# without a circular import (see preprocessing.clamp_forecast_blowup for the
# rationale). Re-exported here under the original names so the existing call
# sites and the regression test — which import from main — are unchanged.
from ml_forecast_lab.preprocessing import (  # noqa: E402
    FORECAST_BLOWUP_CAP_FACTOR,
    clamp_forecast_blowup as _clamp_forecast_blowup,
)
from ml_forecast_lab.features import (  # noqa: E402
    MISSING_SUFFIX,
    TARGET_MISSING_COLUMN,
    calendar_index,
    calendar_row,
    calendar_timestamp,
    is_holiday,
    set_calendar_timezone,
    neural_covariate_columns,
    default_lag_windows,
    fold_features_with_history,
    hold_covariates_at_last_reading,
    rebuild_fold_features,
    recency_weights,
    window_recency_weights,
)


def _cov_column_name(cov_cfg, all_covs: Optional[list] = None) -> str:
    """Canonical column name for a covariate's series in the
    ``combined`` dataframe.

    Default: the last component of the entity_id (e.g.
    ``sensor.solcast_pv_forecast_forecast_today`` → ``solcast_pv_forecast_forecast_today``).

    When the same entity is configured multiple times in the same
    experiment (v2.38.2+ — supports e.g. consuming both
    ``cloud_coverage`` and ``temperature`` from
    ``weather.met_office_balsham``), the column name gets a
    ``__<value_key>`` suffix so the per-covariate columns don't
    collide in the dataframe. ``all_covs`` is the full list of
    covariate configs for the experiment; if omitted, suffix logic
    falls back to "single instance" semantics (backwards-compatible
    with existing experiments).

    v2.39.3: when two same-entity configs both lack a distinguishing
    ``future_value_key`` AND share the default ``future_attribute``,
    the previous code returned the bare base for both — silent
    DataFrame column collision (second assignment overwrote first).
    The fallback now appends a positional ``__N`` suffix so each
    row resolves to a distinct column and emits a warning so the
    user can disambiguate explicitly.
    """
    base = cov_cfg.entity.split('.')[-1]
    if all_covs is None:
        return base
    # Count how many configs share this entity. One occurrence → bare
    # base name (preserves cache-meta channel parity for existing
    # experiments). More than one → disambiguate with value_key.
    same_entity = [c for c in all_covs if c.entity == cov_cfg.entity]
    if len(same_entity) <= 1:
        return base
    value_key = getattr(cov_cfg, 'future_value_key', None)
    if value_key:
        return f"{base}__{value_key}"
    # Fallback: no value_key set. Use future_attribute if it's
    # distinctive (e.g. ``hourly`` / ``daily``); otherwise we'd
    # collide on bare base, so disambiguate by position within the
    # same-entity group and warn so the user knows to set
    # future_value_key explicitly.
    attr = getattr(cov_cfg, 'future_attribute', 'forecast') or 'forecast'
    if attr != 'forecast':
        return f"{base}__{attr}"
    try:
        position = same_entity.index(cov_cfg)
    except ValueError:
        position = 0
    if position == 0:
        return base
    logger.warning(
        "Covariate %r is configured multiple times with no distinguishing "
        "future_value_key / future_attribute — assigning positional column "
        "name %r to avoid a silent DataFrame collision. Set "
        "future_value_key on each row to disambiguate explicitly.",
        cov_cfg.entity, f"{base}__{position + 1}",
    )
    return f"{base}__{position + 1}"


# --- Covariate coverage ------------------------------------------------
# Traffic-light thresholds for the covariate manifest, as fixed percentages
# of the training window. Deliberately constants rather than settings: they
# exist to make a badly-covered covariate impossible to miss, and a tunable
# threshold is just a tunable way to silence the warning.
COV_COVERAGE_WARN_PCT = 90.0
COV_COVERAGE_ALERT_PCT = 50.0

# Mirrors ExperimentCfg.max_age. Used when no experiment in the live config
# claims a given cache table.
_DEFAULT_CACHE_MAX_AGE_DAYS = 365


def _covariate_reach(obs, interval_minutes: int):
    """How long one observation of a covariate stays authoritative.

    ``max(interval_minutes, 2 x the 90th-percentile observation gap)``, which
    self-calibrates to whatever cadence the entity actually has.

    The 90th percentile rather than the median because an entity's cadence is
    not always constant: a covariate cached across an integration or
    ``scan_interval`` change holds both cadences in one series, and the gap
    distribution is then bimodal with nothing in between. A median lands on
    whichever mode happens to hold more gaps, so seven days of 30-minute data
    appended to eighty-three days of six-hourly data flips a fully-reporting
    entity from 100% to 31%. The reach expresses how long one observation
    stays authoritative, and when an entity has two normal cadences the
    honest answer is the slower one. A high quantile rather than the maximum
    so that genuine outages — the thing being measured — do not set the reach
    themselves: a sensor missing 43% of the window in scattered six-hour
    outages still reads 62%.

    Returns a ``pd.Timedelta``.
    """
    try:
        step_min = max(1, int(interval_minutes))
    except (TypeError, ValueError):
        step_min = 30

    if obs is not None and len(obs) >= 2:
        gaps = obs.index.to_series().diff().dropna()
        gap_min = float(gaps.dt.total_seconds().quantile(0.90)) / 60.0
    else:
        gap_min = float(step_min)
    if not np.isfinite(gap_min):
        gap_min = float(step_min)
    return pd.Timedelta(minutes=max(float(step_min), 2.0 * gap_min))


def _normalise_covariate_obs(cov_series, grid):
    """Put a covariate's observations on the grid's own index convention.

    Both are tz-naive UTC in the pipeline today, but a mismatch would make
    ``reindex`` raise and the covariate would read 0% — an alert about a
    covariate that is in fact perfectly healthy, or worse, a column masked
    out of training entirely. Duplicate and unsorted labels get the same
    treatment: ``reindex`` refuses to work on an axis with duplicates.

    Returns the observed-only series, or None when there is nothing to use.
    """
    if cov_series is None or len(cov_series) == 0:
        return None
    obs = cov_series.dropna()
    if obs.empty:
        return None

    grid_tz = getattr(grid, "tz", None)
    obs_tz = getattr(obs.index, "tz", None)
    if obs_tz is not None and grid_tz is None:
        obs = obs.copy()
        obs.index = obs.index.tz_convert(None)
    elif obs_tz is None and grid_tz is not None:
        obs = obs.copy()
        obs.index = obs.index.tz_localize("UTC").tz_convert(grid_tz)
    if not obs.index.is_unique:
        obs = obs[~obs.index.duplicated(keep="last")]
    if not obs.index.is_monotonic_increasing:
        obs = obs.sort_index()
    return obs


def _align_covariate_to_grid(cov_series, grid, interval_minutes: int):
    """Put a covariate onto the target grid, holding each value only as long
    as it is authoritative.

    A covariate is carried forward from its last observation, but only within
    :func:`_covariate_reach` of it; past that the grid point is NaN, meaning
    "not measured here". Downstream that NaN is masked, flagged and causally
    imputed rather than filled with an invented value.

    This replaces an unbounded ``ffill().bfill()``. That fill propagated the
    oldest available value backwards across the whole window, so a covariate
    with ten days of history against a two-year target trained as a constant
    for ~99% of rows — and a constant column is not a weak feature, it is a
    false one, because the model has no way to tell it apart from a real
    signal that happens not to move.

    The reach is what stops that from over-firing on healthy data: a
    perfectly normal hourly weather entity on a 30-minute grid, or a
    three-hourly forecast entity, is fully observed here, because the reach
    is measured from the entity's own cadence rather than from the grid's.

    ``method="ffill"`` cannot reach backwards, so a covariate that only
    starts part-way into the window is NaN for the leading stretch —
    precisely the case this exists to catch.
    """
    obs = _normalise_covariate_obs(cov_series, grid)
    if obs is None:
        return pd.Series(np.nan, index=grid, dtype="float64")
    try:
        return obs.reindex(
            grid, method="ffill",
            tolerance=_covariate_reach(obs, interval_minutes),
        )
    except Exception as e:
        # Nothing left that should fail, but if the alignment cannot be
        # taken, fall back to the legacy unbounded fill rather than mask a
        # covariate out of training on the strength of a bug in here.
        logger.warning(
            f"Covariate alignment failed ({e}); falling back to unbounded "
            f"forward/back fill for this covariate."
        )
        return cov_series.reindex(grid, method="ffill").ffill().bfill()


def _covariate_grid_coverage(
    cov_series, grid, interval_minutes: int,
) -> tuple:
    """Count how many training rows a covariate actually observed.

    Returns ``(observed_count, filled_count)``, which always sum to
    ``len(grid)``. Pure — it never mutates ``cov_series`` and never
    touches the training frame.

    This exists because the number the manifest used to print was
    measured *after* ``_fetch_and_preprocess`` forward- and back-filled the
    covariate onto the target grid, so counting non-NaN afterwards reported
    100% coverage for a covariate that was almost entirely fabricated — ten
    days of history against a two-year window read as full coverage on ~1.4%
    real data.

    It is deliberately the same measurement that
    :func:`_align_covariate_to_grid` acts on: the manifest's ``observed``
    count is exactly the set of grid points the model is shown as measured,
    so the diagnostic and the training frame can never disagree.

    A grid point counts as *observed* when the covariate's own resampled
    series has a value at or before it, within the covariate's own
    observation cadence. Two reasons that beats a bare
    ``cov_series.reindex(grid)``:

    * **Cadence.** ``CovariateResolver._resample_covariate`` aggregates
      with ``mean()``, which yields NaN for every grid bin holding no raw
      row. A perfectly healthy hourly weather entity on a 30-minute grid
      would score ~50% and a healthy three-hourly forecast entity ~17% —
      permanent alerts on correct setups, which is how a diagnostic
      teaches people to ignore it.
    * **Phase.** Target and covariate are resampled independently, each
      anchored to midnight of its own first day. ``interval_minutes`` is
      validated only as ``>= 1``, so values that do not divide a day (7,
      50) are reachable, and then the two grids share no label at all: a
      dense, healthy covariate scores exactly 0.

    Binary covariates are resampled upstream with ``last().ffill()``, so
    their in-span holds are already values by the time this sees them:
    for a binary, ``observed_count`` measures *span*, and an interior
    outage is invisible. That is the right reading for a step function
    under HA's delta-storage recorder ("no row" means "did not move", not
    "unknown"), and a binary that only appears part-way in is still
    caught.
    """
    n = len(grid)
    if n == 0:
        return 0, 0
    if _normalise_covariate_obs(cov_series, grid) is None:
        return 0, n

    aligned = _align_covariate_to_grid(cov_series, grid, interval_minutes)
    observed = int(aligned.notna().sum())
    return observed, n - observed


def _nan_to_num_guarded(X, where: str, columns=None, expected: bool = False):
    """``np.nan_to_num`` that says something when it actually does work.

    With missingness resolved upstream, no NaN should reach a feature-matrix
    boundary at all. The calls stay as a backstop — a NaN reaching a backend
    is worse than a zero — but silently absorbing one is how the v2.27.10
    covariate regression survived: the symptom was a model that ignored a
    covariate, and the cause was a whole column quietly landing at 0.0.

    ``expected=True`` marks the two per-fold feature-builder closures, which
    recompute periodic lags and rolling statistics inside a CV fold and so
    produce warm-up NaN by construction, once per fold per model. A warning
    there is noise, not a signal.
    """
    arr = np.asarray(X)
    if arr.size:
        nan_mask = np.isnan(arr)
        n_nan = int(nan_mask.sum())
        if n_nan:
            detail = ""
            if columns is not None and arr.ndim == 2 and len(columns) == arr.shape[1]:
                per_col = nan_mask.sum(axis=0)
                worst = sorted(
                    ((int(c), columns[i]) for i, c in enumerate(per_col) if c),
                    reverse=True,
                )[:5]
                detail = " — " + ", ".join(f"{name}:{cnt}" for cnt, name in worst)
            logger.log(
                logging.DEBUG if expected else logging.WARNING,
                f"  nan_to_num backstop fired at {where}: {n_nan} NaN cell(s) "
                f"of {arr.size} replaced with 0.0{detail}. Missingness should "
                f"have been resolved upstream; a zero is physically "
                f"meaningful for most sensors, so this is a real signal loss.",
            )
    return np.nan_to_num(X, nan=0.0)


def _inference_indicator_map(feature_cols) -> dict:
    """``{indicator column: the covariate column it describes}``.

    Polarity, in one place because it is otherwise derivable only from the
    line that writes it: **1 means the value was imputed, 0 means it was
    measured.** A forecast row that carries a real future value for a
    covariate therefore sets 0, and one falling back to the last observed
    reading sets 1 — the carried value is a fabrication for that timestamp,
    and saying so is the whole point of the column.

    Excludes the aggregate target flag, which is driven by the lag buffer
    rather than by a covariate.
    """
    out = {}
    for c in feature_cols:
        if c == TARGET_MISSING_COLUMN or not c.endswith(MISSING_SUFFIX):
            continue
        out[c] = c[: -len(MISSING_SUFFIX)]
    return out


def _seed_lag_buffer(grid_y, fallback, last_ts, n_values: int):
    """Seed the recursive forecaster's lag buffer from the *complete* grid.

    Returns ``(values, imputed_flags)``.

    ``buf[-k]`` is only "k intervals ago" if the buffer holds consecutive
    grid slots. Seeding it from the supervised frame breaks that the moment
    the target has a recent outage: those rows are absent, so a 97-slot
    buffer spans more than 97 slots of wall-clock and every periodic lag
    silently points at the wrong time of day. Fixing lag construction at
    training time and leaving this alone would fix the model and keep
    feeding it the wrong inputs.

    The gap values are causally imputed — a forecast *input*, never a label,
    so this fabricates nothing that is scored — and flagged, so the row's
    ``y_missing`` indicator can say the history behind it is partly invented.
    """
    from ml_forecast_lab.preprocessing import causal_impute

    n_values = max(1, int(n_values))
    if grid_y is None:
        values = [float(v) for v in np.asarray(fallback)[-n_values:]]
        return values, [False] * len(values)

    prior = grid_y.loc[:last_ts]
    tail = prior.iloc[-n_values:]
    if not tail.isna().any():
        # A measured buffer is returned as read, so a gap-free grid (and
        # one whose gaps all lie before the buffer) is bit-identical.
        return [float(v) for v in tail.to_numpy()], [False] * len(tail)
    # v2.63.0: imputed over the whole prior grid, not the buffer alone,
    # which filled a 49-96-bin unmeasured tail from the few readings left
    # in it (one stretch of the day, two days back) and a buffer opening
    # in a gap from a later reading. The whole-grid causal median is what
    # training imputed each lag column with (y_lag_k at row t is the
    # median of y before t-k) and what the neural window frame reads,
    # whatever share of the buffer a gap covers.
    filled, imputed = causal_impute(prior)
    filled, imputed = filled.iloc[-n_values:], imputed.iloc[-n_values:]
    return (
        [float(v) for v in filled.to_numpy()],
        [bool(v) for v in imputed.to_numpy()],
    )


def _forecast_anchor(combined, grid_index, window_frame):
    """Where a forecast starts, and the frame its held values are read from.

    Returns ``(last_ts, anchor_frame)``: the forecast's first step is
    ``last_ts + interval``, and the "last observed" covariate values and
    covariate indicators carried across the horizon are
    ``anchor_frame[c].iloc[-1]``.

    v2.63.0: the end of the fresh grid when it runs past the last
    supervised row. Rows whose label is unmeasured leave the supervised
    frame, so when the newest rows have none — a stuck daily counter
    masked since midnight, a subtracted sensor that stopped under
    ``on_missing: drop`` — anchoring on ``combined.index[-1]`` published a
    forecast that started hours or days in the past and did not move. The
    tail is missing labels, not missing time: the lag buffer
    (``_seed_lag_buffer``) and the neural window are built across it,
    imputed as for an outage inside the history (flagged through
    ``y_missing`` only when the model was fitted with it), and the held
    values come from the window frame's row at the grid end (imputed
    complete grid, same columns as ``combined``; its covariate indicators
    on the tail from ``_flag_imputed_tail_covariates``).

    ``grid_index`` / ``window_frame`` are None on the cached-frame
    fallback, which keeps its last supervised row. A grid that ends at a
    labelled row returns ``(combined.index[-1], combined)`` unchanged, so
    a gap-free experiment is bit-identical.
    """
    last_ts = combined.index[-1]
    if grid_index is None or window_frame is None or len(grid_index) == 0:
        return last_ts, combined
    end = grid_index[-1]
    if end <= last_ts or len(window_frame) == 0 or window_frame.index[-1] != end:
        return last_ts, combined
    return end, window_frame


def _interval_in_progress(exp_cfg, grid_y, last_ts, now) -> Optional[float]:
    """The share of a counter's newest interval that has elapsed at ``now``
    when that interval is still in progress, else None.

    v2.65.0: a counter's interval holds the use recorded in it. Until the
    interval ends that is a part of its use, and the forecast read it as
    the whole: issued two minutes into a half-hour, the model saw the last
    interval's use as a fifteenth of what it would be, and the forecast of
    the next intervals dropped. ``last_ts`` is the forecast's anchor and
    ``grid_y`` the fresh grid's target. None when the target is not
    cumulative (a mean over part of an interval already estimates the
    whole), when the anchor is not the grid's last row, when that row has
    no measured use, and when the interval has ended.
    """
    if grid_y is None or not getattr(exp_cfg, "source_is_cumulative", False):
        return None
    if len(grid_y) == 0 or grid_y.index[-1] != last_ts:
        return None
    try:
        if not np.isfinite(float(grid_y.iloc[-1])):
            return None
        now_ts = pd.Timestamp(now)
        if now_ts.tzinfo is not None:
            now_ts = now_ts.tz_convert("UTC").tz_localize(None)
        elapsed = (now_ts - pd.Timestamp(last_ts)) / pd.Timedelta(
            minutes=exp_cfg.interval_minutes
        )
    except Exception:
        return None
    if not 0.0 <= elapsed < 1.0:
        return None
    return float(elapsed)


def _complete_interval(so_far, before, elapsed, log_space) -> float:
    """A counter's interval in progress as a whole interval: the use
    recorded so far, plus the use of the interval before it for the share
    still to come, ``so_far + (1 - elapsed) * before``.

    ``so_far``, ``before`` and the result are on the model's scale, log1p
    of the use when ``log_space``; the sum is taken in the target's own
    units. Steady use is recovered exactly at any point of the interval, the
    result tends to the recorded use as the interval ends, and it is never
    below it. A ``before`` that is not finite leaves ``so_far`` as it is.

    The rest of the interval is valued at the interval before it rather
    than at the model's own forecast of the interval: measured on simulated
    counters the two give the same error, and this one needs no second
    pass through the model and does not depend on how good the model is
    one step ahead (docs/investigations/2026-12-accuracy-and-comparison.md).
    """
    so_far = float(so_far)
    try:
        before = float(before)
    except (TypeError, ValueError):
        return so_far
    if not np.isfinite(before):
        return so_far
    share_left = 1.0 - float(elapsed)
    if log_space:
        measured = max(float(np.expm1(so_far)), 0.0)
        rest = max(float(np.expm1(before)), 0.0)
        return float(np.log1p(measured + share_left * rest))
    return so_far + share_left * max(before, 0.0)


def _flag_imputed_tail_covariates(window_frame, last_supervised, grid, indicators):
    """The window frame, its pinned covariate indicators raised on the rows
    after the last supervised row wherever the covariate was missing there.

    ``grid`` is the fresh grid before imputation (``_fetch_and_preprocess``'s
    frame) and ``indicators`` maps each pinned indicator to its covariate
    (``_pinned_indicator_map``).

    v2.63.0: resolve_missingness gives an indicator a window-frame column
    from its covariate's mask only when the covariate was imputed on a
    supervised row; any other pinned indicator is zero on every row. Once
    the forecast is anchored past the last supervised row
    (``_forecast_anchor``), the held covariate values and the neural
    window's tail are read from rows that are not supervised, so a
    covariate imputed only there (it stopped with the target's labels,
    and the gap the model was fitted with has slid into the warm-up) was
    held imputed and flagged measured. On those rows the indicator is now
    1 where the covariate was missing, or where the window frame already
    said 1. Inference only: training windows are built from the frame
    resolve_missingness returned, never from this one, and rows up to the
    last supervised row are left alone. Returns ``window_frame`` itself
    when nothing changes (a grid ending at a labelled row, or a tail whose
    covariates were all measured), so those forecasts are bit-identical.
    """
    if (window_frame is None or grid is None or not indicators
            or len(window_frame) == 0):
        return window_frame
    tail = np.asarray(window_frame.index > last_supervised)
    if not tail.any():
        return window_frame
    tail_index = window_frame.index[tail]
    out = None
    for name, base in indicators.items():
        # A pinned name that is a data column of its own keeps its values,
        # as resolve_missingness leaves it.
        if (name not in window_frame.columns or name in grid.columns
                or base not in grid.columns):
            continue
        was_missing = grid[base].reindex(tail_index).isna().to_numpy()
        flags = window_frame[name].to_numpy(dtype=np.float32, copy=True)
        raise_ = was_missing & (flags[tail] < 1.0)
        if not raise_.any():
            continue
        flags[np.flatnonzero(tail)[raise_]] = 1.0
        if out is None:
            out = window_frame.copy()
        out[name] = flags
    return window_frame if out is None else out


def _computed_source_columns(exp_cfg) -> frozenset:
    """Solar columns ``exp_cfg`` gets from pvlib rather than from a sensor:
    never filled or reinstated, and recomputed for every future step when
    present in the fresh frame.

    v2.54.0: decided from the config, not the name — a covariate on an
    entity named ``sun_elevation`` is fetched like any other, so it is
    filled when HA returns nothing for it and held like any lagged
    covariate across the horizon. It counts as the user's only while
    ``include_sun_elevation`` is off (when on, the computed column
    overwrites it in ``_fetch_and_preprocess``). ``clear_sky_ghi`` is
    computed whatever its origin: build_features' night gate keys on the
    name, so an all-NaN column would zero every lag.

    Evaluated at retrain and stored with the model (``computed_sources``):
    after a restart the cache entry carries the live config, which may
    have changed since.
    """
    out = {"clear_sky_ghi"}
    # The entity's bare name, not _cov_column_name, which warns on
    # duplicate configs. Suffixed duplicates (``sun_elevation__a``) claim
    # the bare name too; with the flag off no pvlib column of that name
    # exists, so nothing a model is fed changes.
    fetched = {
        c.entity.split(".")[-1]
        for c in (getattr(exp_cfg, "covariates", None) or [])
    }
    if ("sun_elevation" not in fetched
            or getattr(exp_cfg, "include_sun_elevation", False)):
        out.add("sun_elevation")
    return frozenset(out)


def _fitted_source_columns(feature_cols) -> list:
    """Covariate / physics columns of a fitted schema, in fitted order:
    build_features gives every source column an ``_x_hour_sin`` pair."""
    fitted = set(feature_cols)
    return [c for c in feature_cols if f"{c}_x_hour_sin" in fitted]


def _pinned_indicator_map(pinned, feature_cols) -> dict:
    """``{indicator: covariate}`` for the cache's pinned indicator set,
    mirroring how resolve_missingness named them (``_missing``, or
    ``_missing_flag`` when ``<col>_missing`` is itself a column).

    v2.54.0: replaces ``_inference_indicator_map`` (polarity documented
    there) at inference — the pinned set, not the name suffix, is the
    record of which flags the model was fitted with.
    """
    pinned = set(pinned)
    sources = _fitted_source_columns(feature_cols)
    source_set = set(sources)
    out = {}
    for c in sources:
        name = f"{c}{MISSING_SUFFIX}"
        if name in source_set:
            name = f"{name}_flag"
        if name in pinned:
            out[name] = c
    return out


def _held_covariate_columns(exp_cfg, columns, indicator_cols=()) -> dict:
    """Covariates of a model-ready frame that the published forecast has
    no future value for: ``{column: its indicator column, or None}``.

    The tree forecast rows (``_compute_cached_forecast``) give a source
    column its pvlib value when it is a computed solar column, its fetched
    forecast when a covariate of that name has role ``future`` / ``both``,
    and otherwise its reading at the last row before the forecast, for
    every step. This returns that last group, read off the frame the way
    the forecast reads it off the fitted schema.

    v2.62.0: benchmark, tuning and covariate analysis scored tabular
    backends with these columns' own-row readings, which a forecast for
    that row does not have. Scoring only: training rows keep the same-row
    reading, as the production model is fitted on it. A forecast that
    fails to arrive is held too; scoring cannot know that and treats every
    ``future`` / ``both`` covariate as forecast.
    """
    feature_cols = [c for c in columns if c != "target"]
    computed = _computed_source_columns(exp_cfg)
    covs = getattr(exp_cfg, "covariates", None) or []
    forecast = {
        _cov_column_name(c, all_covs=covs)
        for c in covs if c.role in ("future", "both")
    }
    flag_of = {
        base: flag for flag, base in
        _pinned_indicator_map(indicator_cols or [], feature_cols).items()
    }
    return {
        c: flag_of.get(c)
        for c in _fitted_source_columns(feature_cols)
        if c not in computed and c not in forecast
    }


def _fold_feature_builder(grid_y, exp_cfg, where: str):
    """The ``feature_builder`` callback ``BenchmarkRunner`` calls per fold:
    ``(fold rows, config, purpose) -> float32 matrix``.

    Rolling statistics, periodic lags and ``y_diff_1`` are recomputed on
    time rather than read positionally (``rebuild_fold_features``), with
    the shift before the roll so row t reads target[t-w..t-1] only.
    Windows scale with ``interval_minutes`` as build_features' do.

    v2.62.0: a fold takes those columns from the complete grid
    (``grid_y``, the target before row selection), so they include the
    readings from before the fold's first row: the test fold's from the
    training rows, the training fold's from the warm-up rows the frame
    was trimmed of. Built from the fold's rows alone they were 0.0
    wherever they reached back past its first row: inputs a backend is
    never scored on when it publishes, and never trained on by the
    production retrain, whose matrix carries the frame's own columns.
    Every value still depends only on readings before its row. Without
    ``grid_y`` or timestamps a fold is rebuilt from its own rows.
    """
    interval = exp_cfg.interval_minutes
    rolling_windows = default_lag_windows(interval)
    steps_per_day = max(1, 1440 // interval)
    with_history = None
    if grid_y is not None and isinstance(grid_y.index, pd.DatetimeIndex):
        with_history = fold_features_with_history(
            grid_y, interval, rolling_windows, steps_per_day,
        )

    def feature_builder(df_sub, config, purpose="train"):
        if (
            with_history is not None
            and isinstance(df_sub.index, pd.DatetimeIndex)
        ):
            df_out = df_sub.copy()
            for c in with_history.columns:
                # Only what the frame already has: build_features decides
                # which periodic lags exist.
                if c in df_out.columns:
                    df_out[c] = with_history[c].reindex(df_out.index)
        else:
            df_out = rebuild_fold_features(
                df_sub.copy(), "target", interval,
                rolling_windows, steps_per_day,
            )
        cols = [c for c in df_out.columns if c != "target"]
        X = df_out[cols].values.astype(np.float32)
        # expected=True: a frame that starts on the grid's first rows has
        # no readings behind them, so this fires by construction on every
        # fold of every model. Nothing to learn from it here.
        return _nan_to_num_guarded(X, where, cols, expected=True)

    return feature_builder


def _covariate_transform_record(series, transform) -> dict:
    """The transform one covariate's history went through, as stored with
    the model (``covariate_transforms``).

    v2.54.0: ``{"transform": None}`` records an untransformed covariate, so a
    stored map is authoritative for every covariate it lists: a transform
    added to the YAML after training is not applied to a model fitted on raw
    values. A log record without a finite shift (an all-NaN window) is
    incomplete, is re-derived per window, and never puts NaN in
    ``cache_meta.json``.
    """
    if transform is None:
        return {"transform": None}
    t = series.attrs.get("transform", transform)
    if t == "sqrt":
        return {"transform": t}
    shift = series.attrs.get("transform_shift")
    low = series.attrs.get("transform_min")
    if shift is None or low is None or not (np.isfinite(shift) and np.isfinite(low)):
        return {"transform": t}
    return {"transform": t, "shift": float(shift), "min": float(low)}


def _transform_display(t) -> str:
    """The name a user sets in ``mlfl.yaml``: ``shifted_log`` is recorded
    for ``box_cox``."""
    return "box_cox" if t == "shifted_log" else (t or "none")


def _describe_transform(series) -> str:
    """``log (shift 1)`` for the covariate manifest line; '' untransformed."""
    t = series.attrs.get("transform")
    if t is None:
        return ""
    shift = series.attrs.get("transform_shift")
    if shift is None or not np.isfinite(shift):
        return f"{_transform_display(t)} (offset unknown: no numeric history)"
    return f"{_transform_display(t)} (shift {shift:g})"


def _transform_label(t):
    """``box_cox`` is recorded as ``shifted_log``, the name apply_transform
    gives it."""
    return "shifted_log" if t == "box_cox" else t


def _transform_record_complete(rec) -> bool:
    t = rec.get("transform")
    return t is None or t == "sqrt" or rec.get("shift") is not None


def _apply_covariate_transform(series, rec: dict):
    if rec.get("transform") is None:
        return series
    from ml_forecast_lab.preprocessing import apply_transform
    return apply_transform(
        series, rec["transform"], shift=rec.get("shift"), lower=rec.get("min"),
    )


def _within_points_span(series, points):
    """``series`` (a forecast resolved onto a grid) restricted to the span
    ``points`` (the source's own points, naive UTC) covers. Empty when there
    are no points. v2.57.0."""
    if points is None or len(points) == 0 or series is None or series.empty:
        return series.iloc[0:0] if series is not None else pd.Series(dtype="float64")
    idx = pd.DatetimeIndex(series.index)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    keep = (idx >= points.index.min()) & (idx <= points.index.max())
    return series[keep]


def _cov_future_dict(cov_cfg, cov_name: str) -> dict:
    """The resolver spec for a covariate's forecast: entity, attribute and
    value key, plus (v2.57.0) the further entities that continue it and where
    its history comes from, so the forecast it reads is stored when that
    history is stored forecasts."""
    from ml_forecast_lab.config import stored_forecast_source
    attr = getattr(cov_cfg, "future_attribute", "forecast")
    key = getattr(cov_cfg, "future_value_key", None)
    return {
        "entity_id": cov_cfg.entity,
        "name": cov_name,
        "future_attribute": attr,
        "future_value_key": key,
        "future_extra_entities": list(getattr(cov_cfg, "future_extra_entities", None) or []),
        "history_source": getattr(cov_cfg, "history_source", "sensor"),
        "stored_source": stored_forecast_source(cov_cfg.entity, attr, key),
    }


def _future_covariate_on_model_scale(series, cov_cfg, cov_name, transforms):
    """A covariate's fetched forecast on the scale its history was fed at:
    ``scale``, then the transform recorded for this cycle's history (the
    YAML one when nothing was recorded).

    v2.54.0: the four future-value paths applied ``scale`` only, so a
    covariate with ``transform`` reached the model raw at every horizon step
    while it trained on transformed values. Returns None when a log shift
    cannot be reproduced (no numeric history to fix it from). The covariate
    is then not fed its forecast: tree callers carry its last value forward,
    and neural callers leave its future positions at 0, as for any missing
    forecast. Either way that matches training, where the all-NaN column was
    imputed as 0.
    """
    if cov_cfg.scale is not None:
        series = series * cov_cfg.scale
    rec = (transforms or {}).get(cov_name) or {"transform": cov_cfg.transform}
    if rec.get("transform") is None:
        return series
    if not _transform_record_complete(rec):
        logger.warning(
            f"  Covariate '{cov_name}': forecast values not used — its "
            f"{_transform_display(rec.get('transform'))} offset could not be "
            f"fixed, as its history has no numeric readings."
        )
        return None
    return _apply_covariate_transform(series, rec)


def _covariate_fill_values(df, feature_cols, computed) -> dict:
    """Per fitted covariate, what ``causal_impute`` would fill a gap with at
    the end of the training window: the median of its observations, or the
    last one for a binary channel. Stored with the model for a covariate
    that later arrives with no observation at all."""
    from ml_forecast_lab.preprocessing import is_binary_column
    fitted = set(feature_cols)
    out = {}
    for c in feature_cols:
        if (f"{c}_x_hour_sin" not in fitted or c not in df.columns
                or c in computed):
            continue
        obs = df[c].dropna()
        if obs.empty:
            continue
        out[c] = float(obs.iloc[-1] if is_binary_column(df[c]) else obs.median())
    return out


def _reinstate_trained_covariates(df, feature_cols, computed):
    """Give back, as all-NaN columns, covariates the model was fitted on but
    the fresh fetch left out. Returns ``(frame, reinstated)``.

    v2.54.0: ``fetch_history`` returns an empty series on any HA error and
    ``_fetch_and_preprocess`` then adds no column (a lagged-only column with
    0% coverage is dropped outright). Absent, the column bypassed
    ``resolve_missingness``: the tree row builder supplied 0.0, the pinned
    indicator was zero-filled ("measured"), and the backstop never fired.
    As an all-NaN column it is masked and imputed like any gap, and flagged
    where the model pinned its indicator.

    Source columns are read off the fitted schema — build_features gives
    every one an ``_x_hour_sin`` pair — never off a name suffix. Columns in
    ``computed`` (``_computed_source_columns``) are left out. Placed in
    fitted order (cosmetic on the tree path; never called on the sequence
    path). A frame missing nothing is returned as the same object.
    """
    sources = _fitted_source_columns(feature_cols)
    absent = [
        c for c in sources
        if c not in df.columns and c not in computed
    ]
    if not absent:
        return df, []
    out = df.copy()
    for c in absent:
        out[c] = np.nan
    head = ["y"] + [c for c in sources if c in out.columns]
    placed = set(head)
    return out[head + [c for c in out.columns if c not in placed]], absent


def _log_reinstated_covariates(name, reinstated, forecasted, fill, pinned, feature_cols):
    """WARNING for covariates ``_reinstate_trained_covariates`` put back.

    v2.54.0: one with a forecast this cycle uses it across the horizon; the
    rest are held at their training fill, flagged only where the model was
    fitted with that covariate's indicator (one trained gap-free has none).
    A cache from before v2.54.0 has no fill: 0.0.
    """
    pinned_src = set(_pinned_indicator_map(pinned, feature_cols).values())
    held = [c for c in reinstated if c not in forecasted]
    notes = []
    if held:
        notes.append(
            f"forecasting with {held} held at "
            f"{ {c: fill.get(c, 0.0) for c in held} }"
        )
        flagged = [c for c in held if c in pinned_src]
        unflagged = [c for c in held if c not in pinned_src]
        if flagged:
            notes.append(f"flagged as imputed: {flagged}")
        if unflagged:
            notes.append(
                f"not flagged, as the model was trained with no gaps in "
                f"them: {unflagged}"
            )
    forecast_only = [c for c in reinstated if c in forecasted]
    if forecast_only:
        notes.append(f"{forecast_only} use their forecast across the horizon")
    logger.warning(
        f"  {name}: covariate(s) {list(reinstated)} the model was trained on "
        f"are missing from this cycle's data (no history returned, or "
        f"removed from the config) — {'; '.join(notes)}. This lasts until "
        f"the covariate returns or the next retrain."
    )


def _supervised_frame(
    df,
    features_df,
    exp_cfg,
    covariate_cols=None,
    required_indicators=None,
    label: str = "",
    empty_fill=None,
):
    """Assemble the model-ready frame from a complete grid.

    ``df`` is the full resampled grid from ``_fetch_and_preprocess`` — gaps
    included — and ``features_df`` is ``build_features`` run over it, so
    every lag and rolling window is a true time offset. This joins them,
    then resolves missingness by role: a row with no measured label cannot
    be a supervised sample and is dropped, while a missing *feature* is
    masked, flagged and causally imputed so its row survives.

    Replaces the ``combined = features_df.copy(); ...; combined.dropna()``
    block that used to be repeated at six call sites. It was the second
    ``dropna`` in the pipeline and, with the first one gone, leaving any
    copy of it in place would re-puncture the index and undo the fix.

    Parameters
    ----------
    covariate_cols : list of str, optional
        Restrict the covariate columns carried over. Defaults to every
        non-target column of ``df``.
    required_indicators : sequence of str, optional
        Force exactly this indicator set — see
        ``preprocessing.resolve_missingness``. Inference passes the set the
        cached model was trained on.

    Returns
    -------
    (pd.DataFrame, dict)
        The supervised frame and the missingness report.
    """
    from ml_forecast_lab.features import feature_warmup_rows
    from ml_forecast_lab.preprocessing import resolve_missingness

    combined = features_df.copy()
    combined["target"] = df["y"]
    if covariate_cols is None:
        covariate_cols = [c for c in df.columns if c != "y"]
    for col in covariate_cols:
        combined[col] = df[col]

    warmup = feature_warmup_rows(
        len(df),
        exp_cfg.interval_minutes,
        # build_features applies the clear-sky gate exactly when this
        # column is present, and the gate writes 0.0 over what would
        # otherwise be warm-up NaN in every lag column.
        ghi_gated="clear_sky_ghi" in df.columns,
    )
    combined, report = resolve_missingness(
        combined, "target", warmup,
        required_indicators=required_indicators,
        source_columns=covariate_cols,
        empty_fill=empty_fill,
    )

    tag = f"[{label}] " if label else ""
    if report["indicator_cols"] or report["label_gap_rows"]:
        logger.info(
            f"  {tag}Missingness: {report['supervised_rows']} supervised rows "
            f"({report['grid_rows']} grid − {report['warmup_rows']} warm-up "
            f"− {report['label_gap_rows']} unmeasured label); "
            f"indicators={report['indicator_cols'] or 'none'}"
        )
    _zero_filled = [
        c for c in report["empty_cols"] if c not in report.get("filled_cols", {})
    ]
    if _zero_filled:
        # v2.54.0: an indicator exists only where the model was fitted with
        # one (pinned at inference), so say which columns are flagged.
        _ind = set(report.get("indicator_cols") or [])
        _flagged = [
            c for c in _zero_filled
            if f"{c}{MISSING_SUFFIX}" in _ind or f"{c}{MISSING_SUFFIX}_flag" in _ind
        ]
        _unflagged = [c for c in _zero_filled if c not in _flagged]
        _how = []
        if _flagged:
            _how.append(f"indicator raised for every row: {_flagged}")
        if _unflagged:
            _how.append(
                f"no indicator, as the model was trained with no gaps in "
                f"them: {_unflagged}"
            )
        logger.warning(
            f"  {tag}Covariate(s) {_zero_filled} had no observations "
            f"in the window — imputed at 0.0; {'; '.join(_how)}. They carry "
            f"no signal this cycle."
        )
    return combined, report


def _assess_model_instability(
    fold_metrics_list: list,
    primary_metrics: list,
) -> tuple:
    """Flag a model whose per-fold error spread hides a blow-up fold.

    The composite mean rank is outlier-robust: a single catastrophic
    fold costs only one last-place finish, so a model that is strong on
    most folds but catastrophic on one can out-rank a consistently
    mediocre model (see docs/RANKING_NOTES.md). This inspects the
    per-fold values of the first available metric in ``primary_metrics``
    (production metric first, then mase / mae fallbacks) and flags two
    regimes:

      - catastrophic fold: the worst fold is >= 10x the median fold —
        the "great on 4 folds, blew up on 1" pattern the mean rank hides;
      - high dispersion: std >= mean (coefficient of variation >= 1.0),
        i.e. fold-to-fold spread is at least as large as the mean.

    Returns ``(unstable: bool, reason: Optional[str])``. ``reason`` is
    ``None`` when stable or when there are fewer than 2 finite folds to
    judge from (a flag off a single fold would be meaningless).
    """
    for metric in primary_metrics:
        if not metric:
            continue
        vals = []
        for fm in fold_metrics_list:
            if not fm:
                continue
            v = fm.get(metric)
            if v is None:
                continue
            if isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
                continue
            vals.append(float(v))
        if len(vals) < 2:
            continue  # not enough data for THIS metric — try the next
        arr = np.asarray(vals, dtype=float)
        mean = float(arr.mean())
        if mean <= 0:
            return False, None  # degenerate / all-zero error — nothing to flag
        std = float(arr.std())
        median = float(np.median(arr))
        worst = float(arr.max())
        blowup = worst / median if median > 0 else float("inf")
        if blowup >= 10.0:
            return True, (
                f"worst fold ({worst:.3g}) is {blowup:.0f}x its median fold "
                f"({median:.3g}) on {metric} — one fold blew up; mean rank "
                f"hides this"
            )
        cv = std / mean
        if cv >= 1.0:
            return True, (
                f"{metric} swings ±{cv * 100:.0f}% across folds "
                f"(mean {mean:.3g} +/- {std:.3g}) — unstable fold-to-fold"
            )
        return False, None  # assessed on the primary metric; it's stable
    return False, None


def _collect_train_future_covariates(
    combined: 'pd.DataFrame', exp_cfg
) -> Dict[str, 'pd.Series']:
    """Build the ``future_covariate_values`` dict for training-side
    callers of ``compute_known_future_features``. Pulls in-sample
    historical values from ``combined`` for every covariate declared
    with ``role`` in ``{future, both}``. Returns an empty dict when
    no such covariates are configured.

    Centralised so the production cache path, benchmark holdout
    path, and legacy production-inference path all agree on which
    columns reach the neural head's future positions. Without this,
    benchmark scores were measured on a different feature surface
    from production training and the "best model" pick was unfair
    to backends that benefit from horizon-anchored covariate signal.
    """
    out: Dict[str, 'pd.Series'] = {}
    covs = getattr(exp_cfg, 'covariates', None)
    if not covs:
        return out
    for cov_cfg in covs:
        if getattr(cov_cfg, 'role', None) not in ('future', 'both'):
            continue
        cov_name = _cov_column_name(cov_cfg, all_covs=covs)
        if cov_name in combined.columns:
            out[cov_name] = combined[cov_name]
    return out


def _holdout_display_from_windows(y_p: 'np.ndarray', target_len: int) -> 'np.ndarray':
    """Build a full-length per-point holdout display series from a windowed
    multi-horizon prediction array.

    Neural backends predict the holdout via sliding windows: ``y_p`` is
    ``(n_windows, H)``, and the ``h=1`` column gives a 1-step prediction for
    the first ``n_windows`` holdout points. The trailing ``H-1`` points have
    no ``h=1`` window (the window would need future rows past the end of the
    slice), so a naive ``y_p[:, 0]`` stops ``max_horizon-1`` points short —
    very visible when ``future_periods`` is large (e.g. 96 ⇒ ~16 h gap),
    where tree models that ``predict()`` per point cover the whole holdout.

    Those tail points *were* predicted: the LAST formed window's
    ``h=2..H`` outputs land exactly on them (and at the shortest horizon
    available for each). Filling from there lets neural models span the full
    holdout — essential for the daily-cumulative view whose per-day sum needs
    every point. Display-only (does not affect leaderboard metrics, which
    come from the CV folds).
    """
    out = np.full(target_len, np.nan, dtype=np.float32)
    y_p = np.asarray(y_p)
    if y_p.ndim == 1:
        n = min(y_p.shape[0], target_len)
        out[:n] = y_p[:n]
        return out
    n = min(y_p.shape[0], target_len)
    out[:n] = y_p[:n, 0]
    tail_len = target_len - n
    if tail_len > 0 and y_p.shape[0] >= 1 and y_p.shape[1] > 1:
        last = y_p[-1]  # the last window's full h=1..H forecast
        avail = min(tail_len, last.shape[0] - 1)
        if avail > 0:
            out[n:n + avail] = last[1:1 + avail]
    return out


def _holdout_display_from_kept_windows(
    y_p: 'np.ndarray',
    kept: 'np.ndarray',
    slice_index,
    window_size: int,
    holdout_index,
) -> 'np.ndarray':
    """Timestamp-aware variant of :func:`_holdout_display_from_windows`.

    Windows are now built over the complete-grid window frame with a label
    mask, so (a) some windows may have been dropped where the holdout's
    label was unmeasured, and (b) window position no longer equals holdout
    row position when the holdout contains a gap. Each surviving window's
    h=1 prediction is therefore placed at the holdout row whose timestamp
    its label actually carries; the trailing rows no h=1 window can reach
    are filled from the last window's h=2..H outputs, matched the same way.

    On gap-free data every label matches positionally and this reduces to
    exactly the legacy helper's output — pinned by a unit test.
    """
    out = np.full(len(holdout_index), np.nan, dtype=np.float32)
    y_p = np.asarray(y_p)
    kept = np.asarray(kept, dtype=int)
    if len(kept) == 0:
        return out

    h1 = y_p if y_p.ndim == 1 else y_p[:, 0]
    label_ts = slice_index[kept + window_size]
    pos = holdout_index.get_indexer(label_ts)
    hit = pos >= 0
    out[pos[hit]] = h1[: len(label_ts)][hit].astype(np.float32)

    # Tail fill: the LAST window's dense outputs land on the steps after
    # its own h=1 label. Place h=1+k at the holdout row k grid steps
    # later, where that row exists.
    if y_p.ndim == 2 and y_p.shape[1] > 1:
        last = y_p[-1]
        last_ts = label_ts[-1]
        step = slice_index[1] - slice_index[0] if len(slice_index) > 1 else None
        if step is not None:
            tail_ts = pd.DatetimeIndex(
                [last_ts + step * k for k in range(1, last.shape[0])]
            )
            tail_pos = holdout_index.get_indexer(tail_ts)
            for k, p_ in enumerate(tail_pos):
                if p_ >= 0 and np.isnan(out[p_]):
                    out[p_] = np.float32(last[1 + k])
    return out


# v2.62.0: the share of the rows a tuning search may train and score on;
# the rest, the most recent rows, is held back for the default-versus-tuned
# comparison. A fixed constant, like the holdout share of the benchmark's
# prediction chart.
TUNING_SEARCH_FRACTION = 0.8

_ONE_STEP_METRIC_LABELS = {
    'mae': 'MAE',
    'rmse': 'RMSE',
    'mase': 'MASE',
    'seasonal_mase': 'Seasonal MASE',
    'peak_weighted_mae': 'Peak-weighted MAE',
    'pinball_q90': 'Pinball q90',
}


def _tuning_objective_label(basis: str, metric: str) -> str:
    """The name shown for the score a tuning study minimised, in the words
    of the Settings tab's "Production metric" list."""
    if basis == 'published_forecast':
        return 'CRPS on the published forecast'
    name = _ONE_STEP_METRIC_LABELS.get(
        metric, str(metric).replace('_', ' '),
    )
    return f'{name}, one step ahead'


def _apply_patience(model, exp_cfg, overrides=None) -> None:
    """v2.40.12: apply the per-experiment ``patience`` Setting to a model.

    Honours every backend that exposes ``self.patience`` (every neural
    backend, plus LightGBM / XGBoost / CatBoost after the v2.40.12 fix).
    Skipped when the user already pinned ``patience`` via per-model
    ``overrides`` / ``model_params``, and skipped when the experiment
    setting is ``None`` (which means "use the backend's constructor
    default" — 20 for neural, 50 for tree).
    """
    if overrides and 'patience' in overrides:
        return
    p = getattr(exp_cfg, 'patience', None)
    if p is None:
        return
    if not hasattr(model, 'patience'):
        return
    model.patience = int(p)


def _apply_seasonal_period(model, exp_cfg, app_config=None) -> None:
    """v2.62.0: give a backend with a ``seasonal_period`` one day in steps
    of the experiment's interval.

    The backends' own default is 48 steps, a day only at 30 minutes: at 15
    minutes the "same time yesterday" reference looked back 12 hours, at 60
    minutes two days. A period set for the model wins, on the Models page
    (``model_overrides``) or in the experiment's ``model_params``; 0 or
    blank there means one day. The classical backends fit that day as a
    season only up to 96 steps (see ``longest_automatic_season``); a period
    set explicitly is fitted as given. Call it after the overrides are
    applied, on
    every path that creates or restores a model, so the benchmark, the
    holdout chart and the published forecast use one period.
    """
    if not hasattr(model, 'seasonal_period'):
        return
    name = getattr(model, 'name', None)
    period = 0
    for source in (
        (getattr(app_config, 'model_overrides', None) or {}).get(name),
        (getattr(exp_cfg, 'model_params', None) or {}).get(name),
    ):
        try:
            explicit = int((source or {}).get('seasonal_period') or 0)
        except (TypeError, ValueError):
            explicit = 0
        if explicit > 0:
            period = explicit
    params = {}
    if period <= 0:
        interval = max(1, int(getattr(exp_cfg, 'interval_minutes', 30) or 30))
        period = max(1, int(round(1440 / interval)))
        # A backend that refits per window bounds the day it will fit as a
        # season by itself (the classical ones: 96 steps); past that the
        # day stays its look-back and no season is fitted.
        longest = getattr(model, 'longest_automatic_season', None)
        if longest is not None:
            params['seasonal_fit'] = period <= int(longest)
    elif hasattr(model, 'seasonal_fit'):
        params['seasonal_fit'] = True
    try:
        model.set_params(seasonal_period=period, **params)
    except (ValueError, TypeError):
        pass


def _interval_is_asymmetric(exp_cfg) -> bool:
    """Whether the published interval uses separate lower/upper offsets.

    ``interval_method: auto`` resolves to asymmetric for a non-negative
    target, where errors above and below the forecast differ in size.
    """
    method = getattr(exp_cfg, "interval_method", "auto") or "auto"
    if method == "asymmetric":
        return True
    if method == "symmetric":
        return False
    return bool(
        getattr(exp_cfg, "source_is_cumulative", False)
        or getattr(exp_cfg, "target_is_nonnegative", False)
    )


def _apply_experiment_loss(model, exp_cfg, overrides=None) -> None:
    """Give a freshly-created backend the experiment's ``loss_fn``.

    Applies to every backend that has a ``loss_fn`` — tree backends map it
    onto a native objective — unless ``overrides`` already sets one. The
    holdout refit, production inference and production retrain used to
    apply it to neural backends only, so an experiment set to a non-default
    loss was benchmarked and tuned with one tree objective and retrained
    for production with the backend's default: the model publishing
    forecasts was not the one the leaderboard ranked.
    """
    if not hasattr(model, 'loss_fn') or 'loss_fn' in (overrides or {}):
        return
    model.set_params(loss_fn=exp_cfg.loss_fn)


def _apply_experiment_neural_params(model, exp_cfg, overrides=None) -> None:
    """
    Propagate experiment-level neural training settings to a model.

    Currently propagates ``loss_fn`` and ``optimiser`` from ``exp_cfg``
    so every code path that instantiates a
    neural model (benchmark CV, production training, Tuning trials,
    holdout refits, Covariate Analysis) honours the user's Settings
    selection — not just the main CV loop. Without this helper, secondary
    paths would silently train with the backend's default ``loss_fn='mse'``
    / ``optimiser='adamw'`` regardless of what the user picked in
    Settings.

    Silently no-ops for tree backends (``hasattr`` guard).
    Skips any param already present in ``overrides`` so user-provided
    ``model_overrides`` and Optuna-swept params take priority.

    Parameters
    ----------
    model : ForecastModel
        Freshly-created model instance.
    exp_cfg : ExperimentCfg
        Experiment configuration to read settings from.
    overrides : dict, optional
        Dict of param names already applied (e.g. Optuna trial params or
        ``model_overrides``). Entries here are NOT overwritten, preserving
        the caller's intent.
    """
    # Gated per attribute, NOT with a blanket is_neural early return.
    #
    # `loss_fn` is honoured by the tree backends too — LightGBM, XGBoost and
    # CatBoost each map it onto a native objective. The blanket return meant
    # only the benchmark CV loop (which sets it separately in runner.py) ever
    # gave a tree its experiment loss. Holdout, production training, retrain,
    # tuning and covariate analysis all came through here and silently trained
    # the trees with their default objective instead.
    #
    # The consequence was the one thing this add-on must not do: LightGBM was
    # BENCHMARKED under one objective and TRAINED FOR PRODUCTION under another,
    # so the model publishing forecasts to HA was not the model the leaderboard
    # ranked. `optimiser` genuinely is neural-only and stays gated.
    is_neural = bool(getattr(model, 'is_neural', False))
    overrides = overrides or {}
    for attr in ('loss_fn', 'optimiser'):
        if attr in overrides:
            continue
        if attr == 'optimiser' and not is_neural:
            continue
        value = getattr(exp_cfg, attr, None)
        if value is None:
            continue
        if not hasattr(model, attr):
            continue
        if attr == 'loss_fn' and is_neural and value == 'tweedie':
            # Tweedie has no native torch loss. The CV loop already demotes it
            # to huber; doing it here too makes this helper the single source
            # of truth, so every path agrees on what a neural model trains
            # with. Without it the backend silently falls back to its own
            # default for an unrecognised name — no error, and a different
            # objective from the one the benchmark ranked.
            value = 'huber'
        try:
            model.set_params(**{attr: value})
        except (ValueError, TypeError):
            # Backend doesn't support this kwarg (old checkpoint, or not yet
            # migrated) — silently skip rather than break the whole run.
            pass

    _apply_patience(model, exp_cfg, overrides)


# ---------------------------------------------------------------------------
# Production model cache: backend registry, persisted meta, restored entries
# ---------------------------------------------------------------------------

# schema_version bumped to 2 in v2.37 to force a re-train after the neural-PV
# root-cause fixes (PF1-PF9), and to 3 in v2.51.0: sequence models now train
# on complete-grid windows (causally-imputed y inputs, y_missing channel,
# measured-labels-only) and the inference window is built the same way, so a
# model trained on the old punctured windows would be served inputs from a
# different distribution than it was fitted on. Old caches are silently
# ignored on load and a fresh training cycle is scheduled — see
# docs/investigations/2026-05-neural-pv.md for the v2.37 precedent.
# Bumped to 4 in v2.58.0: calendar features are read in the configured
# timezone and sub-hourly experiments gain a slot_of_day column, so a model
# cached earlier was fitted on a UTC calendar and a different column set.
# Bumped to 5 in v2.64.0: a non-cumulative target's labels are the time
# average of the held state (and its lags and window inputs with them),
# tree backends fit the standardised target, sequence backends divide each
# covariate channel by no less than its training spread, an energy counter
# under a power target is subtracted as a rate, and a log_transform model
# carries the level factor its forecasts are published with. A model
# cached earlier was fitted on other labels and scales than it would now
# be fed.
CACHE_SCHEMA_VERSION = 5

# v2.55.0: version of the rule that turns a cumulative sensor into interval
# labels (restart detection, the default increment cap) and of the
# load_subtract deficit carry. A cached model is fed lag features built by
# the current rule, so one trained under an older rule is served inputs on a
# different scale. Unlike CACHE_SCHEMA_VERSION this only applies to the
# experiments the rule touches — a cumulative target or a load_subtract —
# so every other experiment keeps its cached model.
LABEL_RULE_VERSION = 2


def _label_rule_current(exp_cfg, meta: dict) -> bool:
    """Whether a cached model's labels match the current rule for this
    experiment. Caches written before v2.55.0 carry no ``label_rule``."""
    if not (exp_cfg.source_is_cumulative or exp_cfg.load_subtract):
        return True
    return meta.get("label_rule", 1) == LABEL_RULE_VERSION

# v2.64.0: training windows a sequence backend forecasts again after a
# production fit, to level a log_transform experiment. Evenly spaced over
# the training period. A backend that refits or runs a large pretrained
# network per window (classical, foundation) gets the smaller number: each
# window costs it what a whole forecast does.
LOG_LEVEL_MAX_WINDOWS = 512
LOG_LEVEL_MAX_WINDOWS_COSTLY = 48


def _fitted_log_level_factor(
    model, exp_cfg, X, y, weights=None, seq_kwargs=None, seq_y=None,
    history=None, frame=None, feature_cols=None, held_covariates=None,
    label=None,
) -> float:
    """Level factor of a ``log_transform`` experiment's production model:
    measured total over forecast total, in the sensor's units, across the
    rows the model was just fitted on (``preprocessing.log_level_factor``).

    The forecasts are of the kind that is published. A sequence backend
    forecasts a spread of its training windows again and every horizon
    counts. A tabular backend issues whole-horizon recursive forecasts
    from inside ``frame`` (the model-ready training frame), as the
    benchmark does for each fold (``tabular_log_level_factor``); with too
    short a frame for that it is read on its fitted values. 1.0 without
    the transform, and when the forecasts cannot be made (logged): the
    experiment then publishes as it did before v2.64.0.
    """
    if not getattr(exp_cfg, 'log_transform', False):
        return 1.0
    from ml_forecast_lab.models.base import predict_sequence_with_context
    from ml_forecast_lab.preprocessing import (
        LOG_LEVEL_FACTOR_BOUNDS, log_level_factor,
    )
    who = f"{exp_cfg.name}/{label}" if label else exp_cfg.name
    try:
        seq_kwargs = seq_kwargs or {}
        seq_X = seq_kwargs.get('sequence_data')
        if getattr(model, 'is_neural', False) and seq_X is not None and seq_y is not None:
            n = len(seq_X)
            cap = (
                LOG_LEVEL_MAX_WINDOWS
                if getattr(model, 'model_family', 'neural') == 'neural'
                else LOG_LEVEL_MAX_WINDOWS_COSTLY
            )
            pick = np.unique(
                np.linspace(0, n - 1, min(n, cap)).round().astype(int)
            )
            steps = seq_kwargs.get('window_step_index')
            fitted = np.asarray(predict_sequence_with_context(
                model, seq_X[pick],
                None if steps is None else np.asarray(steps)[pick],
                history=history,
            ))
            measured = np.asarray(seq_y)[pick]
            w = seq_kwargs.get('sample_weight')
            w = None if w is None else np.asarray(w)[pick]
            if fitted.shape != measured.shape:
                fitted = fitted.reshape(len(fitted), -1)[:, 0]
                measured = measured.reshape(len(measured), -1)[:, 0]
            factor = log_level_factor(measured, fitted, w)
        else:
            factor = None
            if frame is not None and feature_cols is not None:
                from ml_forecast_lab.benchmark.runner import (
                    tabular_log_level_factor,
                )
                factor = tabular_log_level_factor(
                    model, frame, list(feature_cols), np.arange(len(frame)),
                    getattr(exp_cfg, 'future_periods', 48),
                    exp_cfg.interval_minutes,
                    country=getattr(exp_cfg, 'country', None) or None,
                    held_covariates=held_covariates, weights=weights,
                )
            if factor is None:
                factor = log_level_factor(y, model.predict(X), weights)
    except Exception as e:
        logger.warning(
            f"  {who}: no level factor for the log transform "
            f"({e}); forecasts are published as the model returns them"
        )
        return 1.0
    at_limit = factor in LOG_LEVEL_FACTOR_BOUNDS
    (logger.warning if at_limit else logger.info)(
        f"  {who}: log transform level factor {factor:.3f}"
        + (
            " (at its limit: the readings scatter too widely for the log "
            "transform to keep their level; consider turning it off)"
            if at_limit else ""
        )
    )
    return factor


# (config name, module under ml_forecast_lab.models, class) for every backend
# beyond the four core ones. Registration skips any whose optional
# dependencies are missing.
_OPTIONAL_BACKENDS = [
    ("catboost", "catboost_backend", "CatBoostModel"),
    ("gru", "gru_backend", "GRUModel"),
    ("segrnn", "segrnn_backend", "SegRNNModel"),
    ("dlinear", "dlinear_backend", "DLinearModel"),
    ("nlinear", "nlinear_backend", "NLinearModel"),
    ("fits", "fits_backend", "FITSModel"),
    ("nbeats", "nbeats_backend", "NBeatsModel"),
    ("nhits", "nhits_backend", "NHiTSModel"),
    ("tide", "tide_backend", "TiDEModel"),
    ("tsmixer", "tsmixer_backend", "TSMixerModel"),
    ("timemixer", "timemixer_backend", "TimeMixerModel"),
    ("sparsetsf", "sparsetsf_backend", "SparseTSFModel"),
    ("xpatch", "xpatch_backend", "XPatchModel"),
    ("cyclenet", "cyclenet_backend", "CycleNetModel"),
    ("patchtst", "patchtst_backend", "PatchTSTModel"),
    ("itransformer", "itransformer_backend", "iTransformerModel"),
    ("crossformer", "crossformer_backend", "CrossformerModel"),
    ("timesnet", "timesnet_backend", "TimesNetModel"),
    ("tft", "tft_backend", "TFTModel"),
    ("timexer", "timexer_backend", "TimeXerModel"),
    ("moderntcn", "moderntcn_backend", "ModernTCNModel"),
    ("seasonal_naive", "seasonal_naive_backend", "SeasonalNaiveModel"),
    ("seasonal_profile", "seasonal_profile_backend", "SeasonalProfileModel"),
    ("daily_profile", "daily_profile_backend", "DailyProfileModel"),
    ("arima", "statsforecast_backend", "ARIMAModel"),
    ("ets", "statsforecast_backend", "ETSModel"),
    ("theta", "statsforecast_backend", "ThetaModel"),
    # Zero-shot foundation models. Optional heavy deps
    # (chronos-forecasting / granite-tsfm) — skipped cleanly
    # here when the packages aren't installed, e.g. on armv7
    # where the transformers stack has no wheels.
    ("chronos_bolt", "chronos_bolt_backend", "ChronosBoltModel"),
    ("ttm", "ttm_backend", "TTMModel"),
]


def build_model_registry():
    """A ``ModelRegistry`` with every backend this install can load.

    v2.52.2: module-level so the replay tool can load a bundled model
    without the add-on's HA / database start-up.
    """
    from ml_forecast_lab.models.registry import ModelRegistry
    from ml_forecast_lab.models.lightgbm_backend import LightGBMModel
    from ml_forecast_lab.models.xgboost_backend import XGBoostModel
    from ml_forecast_lab.models.lstm_backend import LSTMModel
    from ml_forecast_lab.models.cnn_backend import CNNModel

    registry = ModelRegistry()
    registry.register("lightgbm", LightGBMModel)
    registry.register("xgboost", XGBoostModel)
    registry.register("lstm", LSTMModel)
    registry.register("cnn", CNNModel)

    for _name, _module, _cls_name in _OPTIONAL_BACKENDS:
        try:
            _mod = __import__(f"ml_forecast_lab.models.{_module}", fromlist=[_cls_name])
            registry.register(_name, getattr(_mod, _cls_name))
        except Exception as e:
            logger.debug(f"{_name} not available: {e}")
    return registry


def _cache_meta(cache: dict) -> dict:
    """The ``cache_meta.json`` record for an in-memory cache entry.

    v2.52.2: shared by ``_persist_cached_model`` and replay-bundle capture,
    so a bundle carries exactly the meta a restart would read.
    """
    from ml_forecast_lab import __version__

    # window_size is only meaningful for neural backends that
    # trained through the sliding-window path — derive it from
    # the live seq_kwargs.sequence_data shape so we don't store
    # redundant state. channel_names is persisted so the
    # forecast-cycle parity guard survives a restart (without
    # it, the first post-restart forecast would skip the guard).
    # extended_window + past_window_size + future_feature_cols
    # let the post-restart inference path reproduce the same
    # past/future split and recompute future-known features
    # without consulting the live training tensor.
    is_neural = cache.get("is_neural", False)
    seq_kwargs = cache.get("seq_kwargs", {})
    window_size = None
    channel_names = None
    extended_window = bool(seq_kwargs.get("extended_window", False))
    past_window_size = seq_kwargs.get("past_window_size")
    future_feature_cols = seq_kwargs.get("future_feature_cols")
    if is_neural and "sequence_data" in seq_kwargs:
        window_size = int(seq_kwargs["sequence_data"].shape[1])
    if is_neural and seq_kwargs.get("channel_names") is not None:
        channel_names = list(seq_kwargs["channel_names"])

    return {
        "schema_version": CACHE_SCHEMA_VERSION,
        "label_rule": LABEL_RULE_VERSION,
        "addon_version": __version__,
        "model_name": cache["model_name"],
        "feature_cols": list(cache["feature_cols"]),
        "missing_indicators": list(
            cache.get("missing_indicators") or []
        ),
        "covariate_fill": dict(cache.get("covariate_fill") or {}),
        "covariate_transforms": dict(cache.get("covariate_transforms") or {}),
        "computed_sources": cache.get("computed_sources"),
        # v2.64.0: multiplies the forecast of a log_transform experiment
        # once it is back in the sensor's units (1.0 without the transform).
        "log_level_factor": float(cache.get("log_level_factor", 1.0)),
        "trained_at": cache["trained_at"].isoformat(),
        "model_version": cache["model_version"],
        "is_neural": is_neural,
        "window_size": window_size,
        "channel_names": channel_names,
        "extended_window": extended_window,
        "past_window_size": (
            int(past_window_size) if past_window_size is not None else None
        ),
        "future_feature_cols": (
            list(future_feature_cols) if future_feature_cols is not None else None
        ),
        # Subset of future_feature_cols that came from user
        # covariates and require a HA history / forecast fetch
        # at inference. Deterministic columns (temporal /
        # solar physics) are recomputed from the future_index.
        "future_covariate_names": (
            list(seq_kwargs.get("future_covariate_names") or [])
        ),
    }


def _cache_entry_from_meta(meta: dict, model, exp_cfg) -> dict:
    """Rebuild a ``_cached_models`` entry from persisted meta and a model
    already loaded from its ``model.bin``.

    v2.52.2: one copy shared by start-up restore, rollback and replay.
    """
    trained_at = datetime.fromisoformat(meta["trained_at"])
    is_neural = meta.get("is_neural", False)
    window_size = meta.get("window_size")

    # Rebuild a minimal seq_kwargs so _forecast_with_cached
    # can still read window_size from sequence_data.shape[1]
    # without us having to persist the full training array.
    # channel_names from the persisted meta drives the
    # post-restart parity guard against silent column-order
    # drift between train and inference.
    # extended_window / past_window_size / future_feature_cols
    # carry the new (post-v2.35.x) split-window information
    # forward so a freshly-restarted addon publishes the same
    # forecasts as the live process did before the restart.
    # Old metas missing these keys fall back to the legacy
    # past-only path — those caches will be retrained on the
    # next schedule tick anyway.
    seq_kwargs: Dict = {}
    if is_neural and window_size:
        seq_kwargs["sequence_data"] = np.zeros(
            (1, window_size, 1), dtype=np.float32
        )
        cached_ch = meta.get("channel_names")
        if cached_ch:
            seq_kwargs["channel_names"] = list(cached_ch)
        if meta.get("extended_window"):
            seq_kwargs["extended_window"] = True
            past_ws = meta.get("past_window_size")
            if past_ws is not None:
                seq_kwargs["past_window_size"] = int(past_ws)
            ffc = meta.get("future_feature_cols")
            if ffc is not None:
                seq_kwargs["future_feature_cols"] = list(ffc)
            fcn = meta.get("future_covariate_names")
            if fcn:
                seq_kwargs["future_covariate_names"] = list(fcn)

    return {
        "model": model,
        "model_name": meta["model_name"],
        "feature_cols": meta["feature_cols"],
        # Absent on caches written before v2.51.0; those
        # models have no indicator columns at all, so an
        # empty list is the correct pin for them.
        "missing_indicators": list(
            meta.get("missing_indicators") or []
        ),
        "covariate_fill": dict(meta.get("covariate_fill") or {}),
        # Absent before v2.54.0: each forecast then re-derives the shift
        # from its own window, as those releases did, until the next retrain.
        "covariate_transforms": dict(meta.get("covariate_transforms") or {}),
        # Absent before v2.54.0: forecasts then decide from the live config.
        "computed_sources": meta.get("computed_sources"),
        "log_level_factor": float(meta.get("log_level_factor", 1.0)),
        "combined": None,  # re-fetched on first forecast
        "exp_cfg": exp_cfg,
        "trained_at": trained_at,
        "model_version": meta["model_version"],
        "is_neural": is_neural,
        "seq_kwargs": seq_kwargs,
    }


@dataclasses.dataclass
class CachedForecast:
    """One cached-model forecast, before publishing (v2.52.2).

    ``status`` is ``"ok"`` or why nothing would be published:
    ``insufficient_data``, ``no_frame`` (fresh fetch failed and the entry
    holds no training frame, as after a restore) or ``channel_mismatch``.
    ``diag`` carries the model's inputs and raw output for the replay tool:
    ``path`` (``neural``/``tree``), ``model_output``, ``future_covariates``,
    and ``window``/``steps_tick``/``channel_names`` (neural) or ``X_rows``
    (tree, one feature row per recursive step). ``last_ts`` is the anchor:
    ``ds_future`` starts one interval after it. v2.63.0: the end of the
    fresh grid, measured or not (``_forecast_anchor``); the last row of the
    cached training frame when the fresh fetch failed.
    """

    status: str
    exp_cfg: object
    model_name: str
    model_version: Optional[str] = None
    last_trained: Optional[datetime] = None
    used_fresh_frame: bool = False
    fetch_error: Optional[str] = None
    last_ts: Optional[pd.Timestamp] = None
    ds_future: Optional[pd.DatetimeIndex] = None
    y_pred: Optional[np.ndarray] = None
    y_pred_raw: Optional[np.ndarray] = None
    diag: dict = dataclasses.field(default_factory=dict)


# v2.60.0: the energy unit a running total of a power forecast is published
# in. Spelling matters where it changes the unit (mW, MW).
_ENERGY_UNIT_FOR_POWER = {
    "mW": "mWh", "W": "Wh", "kW": "kWh", "MW": "MWh", "GW": "GWh", "TW": "TWh",
}


def _energy_unit_for_power(units) -> Optional[str]:
    """``"kW"`` → ``"kWh"``; ``None`` when ``units`` is not a power unit."""
    unit = str(units or "").strip()
    if unit in _ENERGY_UNIT_FOR_POWER:
        return _ENERGY_UNIT_FOR_POWER[unit]
    # "kw" or "KW" can only mean kilowatts.
    return {"kw": "kWh", "gw": "GWh", "tw": "TWh"}.get(unit.lower())


@dataclasses.dataclass
class ConformalBands:
    """Split-conformal band around a point forecast (v2.52.2)."""

    level: float
    q_vec: np.ndarray
    upper: np.ndarray
    lower: np.ndarray
    total_samples: int
    pooled_versions: bool



def _jsonable_result(result):
    """A dict with non-finite floats as None, for the web result model and
    its JSON persistence."""
    if not result:
        return None

    def _clean(v):
        if isinstance(v, dict):
            return {k: _clean(x) for k, x in v.items()}
        if isinstance(v, (float, np.floating)):
            return float(v) if np.isfinite(v) else None
        if isinstance(v, np.integer):
            return int(v)
        return v

    return _clean(result)

class MLForecastLabApp:
    """
    Main application controller for ML Forecast Lab.

    Manages the lifecycle of the forecasting engine, including configuration
    loading, component initialisation, web server management, and the main
    update loop that drives forecasting and benchmarking.
    """

    def __init__(self):
        """Initialise the application."""
        self.config = None
        self.ha_interface = None
        self.history_db = None
        self.covariate_resolver = None
        self.model_registry = None
        self.web_app = None
        self.server = None
        self.running = False
        self._update_running = False
        # Per-experiment forecast lock. Using a global flag meant two
        # experiments scheduled in the same main_loop tick could both pass
        # the `not running` check (create_task doesn't execute eagerly),
        # and later the one that finishes first would flip the flag False
        # while the other was still running — breaking the guarantee.
        self._forecast_running: Dict[str, bool] = {}
        # Per-experiment schedule; main_loop fills it. Created here so the
        # retry paths can reschedule before main_loop has run.
        self._next_forecast_per_exp: Dict[str, datetime] = {}
        self._next_retrain_per_exp: Dict[str, datetime] = {}
        # v2.52.7: consecutive failures per experiment, indexing
        # HA_RETRY_MINUTES; reset on success.
        self._retrain_ha_failures: Dict[str, int] = {}
        self._forecast_failures: Dict[str, int] = {}
        # v2.52.7: last payloads posted per experiment, re-posted as-is when
        # HA loses the app's states.
        self._last_payloads: Dict[str, list] = {}
        # v2.52.7: time of the last successful forecast or retrain, and the
        # value HEARTBEAT_ENTITY was last posted with. Only _check_ha_states
        # posts the heartbeat, so nothing else can re-create it after an HA
        # restart and hide the loss.
        self._last_success_at: Optional[datetime] = None
        self._heartbeat_posted_at: Optional[datetime] = None
        # v2.52.7: whether HA was last seen holding HEARTBEAT_ENTITY; None
        # until the first check.
        self._ha_states_seen: Optional[bool] = None
        self._next_states_check: Optional[datetime] = None
        self._states_check_running = False
        # v2.52.7: every entity id the app has posted, with its experiment,
        # mirrored to _published_entities_path (set by run(); None in tests)
        # so sensors of renamed, removed or lab experiments can be removed.
        self._published_entities: Dict[str, str] = {}
        # v2.55.0: per experiment with load_subtract, the target's use so far
        # today after subtraction, as {"date": local date, "value": float},
        # from the latest fetch. Seeds the cumulative sensor, which the raw
        # target's reading would seed with the subtracted loads included.
        self._net_today: Dict[str, dict] = {}
        # v2.63.0: per experiment whose daily-reset target is stuck now (it
        # has held a nonzero reading past local midnight although it
        # normally changes soon after midnight), since when and the reading
        # it holds. Set by _fetch_and_preprocess, read by the cumulative
        # sensor's seed, which must not start today from yesterday's total.
        self._stuck_daily_counter: Dict[str, dict] = {}
        # v2.55.0: per experiment, the newest bin written to its net-actuals
        # table this run. The first write of a run covers the whole fetched
        # window; later ones rewrite from two days before this bin, so a
        # stretch without writes is filled in once they resume.
        self._net_actuals_written: Dict[str, pd.Timestamp] = {}
        self._published_entities_path: Optional[Path] = None
        self._orphan_candidates: set = set()
        self._orphan_cleanup_disabled = False
        # v2.52.7: True while self.config is the stub used when no config
        # file was found — never a basis for removing sensors.
        self._config_is_stub = False
        self.last_update = None
        self.benchmarks_to_run = set()
        # Cached trained models for fast forecast cycles
        # Key: experiment name → dict with model, feature_cols, combined, etc.
        self._cached_models = {}
        # Track running asyncio tasks for stop-training support
        self._running_tasks: Dict[str, asyncio.Task] = {}
        # Cooperative cancel flags for executor-thread training (audit
        # F10): task.cancel() can't interrupt a thread, so stop-training
        # also sets this event, which the epoch callbacks check.
        # v2.63.0: one flag per run, paired with the task the run is in
        # (_new_cancel_event), and Stop sets only the flags of the tasks
        # it cancels. Keyed by experiment alone, Stop set the flag of
        # whichever run had last created one, also one it left running.
        self._cancel_events: Dict[str, list] = {}
        # v2.63.0: the experiment's jobs started from the web UI (Retrain
        # and the routes that retrain, tuning, Tune all, covariate
        # analysis), task -> label, so Stop Training reaches them.
        self._ui_jobs: Dict[str, Dict[asyncio.Task, str]] = {}
        # Sequential retrain queue — prevents parallel training
        self._retrain_queue: asyncio.Queue = asyncio.Queue()
        self._retrain_consumer_running = False
        # v2.63.0: the entry _retrain_queue_consumer has taken off the
        # queue and holds while it waits on _training_lock, as
        # {"name", "stopped"}; Stop Training marks it stopped. A fresh
        # dict per entry, so a mark never reaches a later retrain.
        self._retrain_waiting: Optional[dict] = None
        # Global training lock — ensures only one training operation
        # (benchmark, retrain, tuning, or covariate analysis) runs at a
        # time across all code paths. v2.41.0 closed the gap where
        # tuning and covariate analysis trained outside it (audit F7).
        self._training_lock: asyncio.Lock = asyncio.Lock()
        # Track config file mtime so we only log on real changes (the timer
        # loop reloads config every 30s; we don't want a log line each time).
        self._last_config_path: Optional[Path] = None
        self._last_config_mtime: Optional[float] = None
        # Debug bundle dumper (created lazily on first retrain that has
        # debug_save_training_dumps=True). Rooted at <config_dir>/debug/
        # so the bundles sit next to mlfl.yaml and are visible via HA's
        # Samba / File Editor add-ons without an extra path mapping.
        self._debug_dumper = None
        # Cached site location (lat, lon) from HA's /api/config — used for
        # deterministic solar physics covariates. Fetched lazily on first use.
        self._site_location: Optional[tuple[float, float]] = None
        # Per-target-entity cache of the source sensor's HA
        # ``unit_of_measurement``, used to auto-inherit the forecast
        # unit when the experiment leaves ``units`` blank. Fetched lazily
        # on first publish for an entity and reused until the next
        # retrain re-resolves it. Keyed by target_entity so multiple
        # experiments on the same sensor share one lookup. Only a
        # conclusive lookup is cached (see ``_resolve_units``).
        self._source_unit_cache: Dict[str, str] = {}
        # Last *successfully* resolved non-empty source unit per target
        # entity. Unlike ``_source_unit_cache`` this is NEVER invalidated on
        # retrain — it's the fallback that stops an inconclusive lookup (HA
        # unreachable, the source absent or ``unavailable``) from
        # republishing an empty unit and making HA raise a "unit has
        # changed" repair. v2.52.5: mirrored to ``_source_units_path`` so
        # the fallback survives an add-on restart.
        self._source_unit_last_good: Dict[str, str] = {}
        # v2.52.5: on-disk copy of ``_source_unit_last_good``, set by run().
        # None disables persistence, so tests and replay shadow apps never
        # touch /data.
        self._source_units_path: Optional[Path] = None
        # Resolved runtime-resource limits actually applied to this process
        # (CPU thread cap, nice value). Surfaced on the System page so the
        # user can verify their settings took effect.
        self._applied_cpu_threads: Optional[int] = None
        self._applied_nice: Optional[int] = None
        # Strong refs for fire-and-forget tasks scheduled from main_loop and
        # start_web_server. Same rationale as AppState._background_tasks:
        # asyncio holds only weak refs to running tasks, so without this set
        # a coroutine scheduled via create_task can be GC'd before its
        # exception is logged.
        self._background_tasks: set = set()

    def _spawn(self, coro) -> asyncio.Task:
        """Schedule *coro* and retain a strong reference until completion.

        Exceptions raised inside *coro* surface via the logger rather than
        vanishing into a GC'd task. Callers should not await the returned
        task unless they need cancellation semantics.
        """
        task = asyncio.create_task(coro)
        self._background_tasks.add(task)

        def _on_done(t: asyncio.Task) -> None:
            self._background_tasks.discard(t)
            if t.cancelled():
                return
            exc = t.exception()
            if exc is not None:
                logger.error("Background task failed: %s", exc, exc_info=exc)

        task.add_done_callback(_on_done)
        return task

    async def load_config(self, config_path: Optional[Path] = None):
        """
        Load configuration from YAML file.

        Searches multiple paths in order:
        1. Explicit config_path (if provided)
        2. /addon_configs/ml_forecast_lab/mlfl.yaml
        3. /config/mlfl.yaml
        4. Bundled mlfl.yaml (for development)
        5. Falls back to stub config
        """
        import glob

        search_paths = []
        if config_path is not None:
            search_paths.append(Path(config_path))
        search_paths.extend([
            Path("/addon_configs/ml_forecast_lab/mlfl.yaml"),
            Path("/config/mlfl.yaml"),
            Path(__file__).parent.parent / "mlfl.yaml",
        ])

        # Also check HA's hashed slug paths (e.g. /addon_configs/47b4bbf0_ml_forecast_lab/).
        # The glob is anchored to HA's 8-hex-character prefix so a community
        # fork with a slug like `psweens_ml_forecast_lab` can't hijack the
        # lookup and route reads/writes to the wrong directory.
        for match in glob.glob(
            "/addon_configs/[0-9a-f][0-9a-f][0-9a-f][0-9a-f]"
            "[0-9a-f][0-9a-f][0-9a-f][0-9a-f]_ml_forecast_lab/mlfl.yaml"
        ):
            search_paths.insert(0, Path(match))

        found_path = None
        for p in search_paths:
            if p.exists():
                found_path = p
                break

        if found_path is None:
            logger.warning(
                f"Configuration file not found in any of: "
                f"{[str(p) for p in search_paths]}"
            )
            logger.info("Creating stub configuration...")
            self.config = self._create_stub_config()
            self._config_is_stub = True
        else:
            try:
                from ml_forecast_lab.config import load_config

                new_config = load_config(found_path)
                # Only log at INFO when the config actually changes (first load
                # or mtime change). The timer loop calls load_config() every
                # 30 seconds to pick up UI edits — logging every reload would
                # spam the log file. Steady-state reloads stay at DEBUG.
                try:
                    current_mtime = found_path.stat().st_mtime
                except OSError:
                    current_mtime = None

                first_load = self._last_config_path is None
                changed = (
                    self._last_config_path != found_path
                    or self._last_config_mtime != current_mtime
                )
                if first_load:
                    logger.info(f"Configuration loaded from {found_path}")
                elif changed:
                    logger.info(f"Configuration reloaded from {found_path}")
                else:
                    logger.debug(f"Configuration reloaded (no changes) from {found_path}")

                self._last_config_path = found_path
                self._last_config_mtime = current_mtime
                self.config = new_config
                self._config_is_stub = False
            except Exception as e:
                if self.config is not None:
                    # Periodic reload failed — keep the existing good config
                    # instead of replacing with stub (which would make all
                    # experiments disappear). This can happen if the YAML is
                    # briefly unreadable during a concurrent write.
                    logger.warning(
                        f"Failed to reload configuration (keeping current): {e}"
                    )
                else:
                    # First load — no config to fall back to
                    logger.error(f"Failed to load configuration: {e}", exc_info=True)
                    self.config = self._create_stub_config()
                    self._config_is_stub = True

    def _create_stub_config(self):
        """Create a minimal stub configuration for testing."""
        from ml_forecast_lab.config import AppConfig, ExperimentCfg

        return AppConfig(
            update_every_minutes=5,
            timezone="UTC",
            experiments=[
                ExperimentCfg(
                    name="test_experiment",
                    target_entity="sensor.test_value",
                    days_history=7,
                    interval_minutes=30,
                    models_enabled=["lightgbm"],
                    cv_folds=3,
                )
            ],
        )

    async def initialise_components(self):
        """
        Initialise all application components.

        Includes HAInterface, HistoryDB, CovariateResolver, and ModelRegistry.
        """
        logger.info("Initialising application components...")

        try:
            # Initialise HAInterface
            from ml_forecast_lab.ha_interface import HAInterface

            self.ha_interface = HAInterface()
            logger.info("HAInterface initialised")

            # Initialise HistoryDB
            from ml_forecast_lab.db import HistoryDB

            db_path = Path("/data/ml_forecast_lab/history.db")
            self.history_db = HistoryDB(db_path)
            self.history_db.ensure_forecast_log_table()
            self.history_db.ensure_external_forecast_log_table()
            self.history_db.ensure_benchmark_table()
            logger.info(f"HistoryDB initialised at {db_path}")

            # Initialise CovariateResolver
            from ml_forecast_lab.covariates import CovariateResolver

            # A bound method, not a value: it reads the live config at
            # prune time, so a Settings edit takes effect on the next
            # cycle instead of at restart.
            self.covariate_resolver = CovariateResolver(
                self.ha_interface,
                history_db=self.history_db,
                retention_provider=self._retention_days_for_table,
            )
            logger.info("CovariateResolver initialised (covariate history cached)")

            # Initialise ModelRegistry with all available backends
            self.model_registry = build_model_registry()

            logger.info(f"ModelRegistry initialised with {len(self.model_registry.list_available())} backends")

        except Exception as e:
            logger.error(f"Failed to initialise components: {e}", exc_info=True)
            logger.info("Continuing with partial initialisation...")

    async def start_web_server(self, host: str = "0.0.0.0", port: int = 5052):
        """
        Start the FastAPI web server in background.

        Parameters
        ----------
        host : str
            Host to listen on (default: 0.0.0.0)
        port : int
            Port to listen on (default: 5052)
        """
        logger.info(f"Starting web server on {host}:{port}...")

        try:
            from ml_forecast_lab.web.app import create_app

            self.web_app = create_app()

            # Initialise experiment statuses in web app state
            for exp_cfg in self.config.experiments:
                from ml_forecast_lab.web.app import ExperimentStatus

                _pub_name = exp_cfg.publish_name or exp_cfg.name
                # Restore the user's UI selection from YAML so
                # `/select-model` clicks survive add-on restarts. Before
                # this field existed, selected_model was re-initialised to
                # None on every boot and the next benchmark auto-picked
                # its top-ranked model — which users experienced as "the
                # Results tab forgets which model I picked". Fall back
                # to production_model when selected_model is unset so
                # legacy configs still get a sensible default.
                _selected = (
                    getattr(exp_cfg, "selected_model", None)
                    or getattr(exp_cfg, "production_model", None)
                )
                status = ExperimentStatus(
                    name=exp_cfg.name,
                    target_entity=exp_cfg.target_entity,
                    mode=exp_cfg.mode,
                    selected_model=_selected,
                    last_benchmark_status="pending",
                    next_forecast_in_seconds=self.config.forecast_every_minutes * 60,
                    next_retrain_in_seconds=int(self.config.retrain_every_hours * 3600),
                    next_update_in_seconds=self.config.forecast_every_minutes * 60,
                    publish_entity=f"sensor.{exp_cfg.publish_prefix}{_pub_name}_forecast",
                )
                self.web_app.state.appstate.experiment_statuses[exp_cfg.name] = (
                    status
                )

            # Restore benchmark results from SQLite
            if self.history_db:
                from ml_forecast_lab.web.app import BenchmarkResult as WebBenchmarkResult
                saved = self.history_db.load_all_benchmark_results()
                # Build lookup of current model config per experiment
                _exp_models = {
                    c.name: set(c.models_enabled)
                    for c in self.config.experiments
                }
                for exp_name, json_str in saved.items():
                    try:
                        br = WebBenchmarkResult.model_validate_json(json_str)
                        current_models = _exp_models.get(exp_name, set())

                        # Filter out models that are no longer enabled
                        valid_models = [
                            m for m in br.models
                            if m.name in current_models
                        ]
                        if valid_models and len(valid_models) < len(br.models):
                            br.models = valid_models
                            # Recalculate best from remaining models
                            br.best_model_name = min(
                                valid_models, key=lambda m: m.rank
                            ).name
                            logger.info(
                                f"  Filtered stale models from saved benchmark "
                                f"for {exp_name} — kept {[m.name for m in valid_models]}"
                            )
                        elif not valid_models and br.models:
                            # None of the saved models are still enabled — discard
                            logger.info(
                                f"  Discarding stale benchmark for {exp_name} — "
                                f"none of the saved models are still enabled"
                            )
                            self.history_db.delete_benchmark_result(exp_name)
                            continue

                        self.web_app.state.appstate.benchmark_results[exp_name] = br
                        # Restore best_model / selected_model in status
                        st = self.web_app.state.appstate.experiment_statuses.get(exp_name)
                        if st and br.best_model_name:
                            st.best_model = br.best_model_name
                            if not st.selected_model:
                                st.selected_model = br.best_model_name
                            st.last_benchmark_status = br.status
                            st.last_benchmark_timestamp = br.timestamp
                        logger.info(f"  Restored benchmark results for {exp_name}")
                    except Exception as e:
                        logger.warning(f"  Failed to restore benchmark for {exp_name}: {e}")

            config = uvicorn.Config(
                app=self.web_app,
                host=host,
                port=port,
                log_level="warning",
            )
            self.server = uvicorn.Server(config)

            # Register benchmark callback (triggered from Training tab)
            async def _benchmark_trigger(experiment_name: str):
                # Acquire global training lock so benchmarks and scheduled
                # retrains never overlap.
                async with self._training_lock:
                    # Reload config so UI-edited overrides are picked up
                    await self.load_config()
                    exp_cfg = None
                    for cfg in self.config.experiments:
                        if cfg.name == experiment_name:
                            exp_cfg = cfg
                            break
                    if exp_cfg:
                        started_at = datetime.now(timezone.utc)
                        try:
                            self.web_app.state.appstate.start_benchmark(experiment_name)
                            ran = await self._run_benchmark(exp_cfg)
                        except Exception as e:
                            logger.error(f"Benchmark failed: {e}", exc_info=True)
                            # v2.52.7: the Training-tab benchmark never posted
                            # _last_benchmark; only the lab-mode cycle did.
                            await self._publish_lifecycle_sensor(
                                exp_cfg, "benchmark", "failed",
                                {"error": str(e)[:200]},
                            )
                        else:
                            await self._publish_benchmark_outcome(
                                exp_cfg, started_at, ran,
                            )
                        finally:
                            self.web_app.state.appstate.end_benchmark(experiment_name)
                            self._running_tasks.pop(experiment_name, None)
                    else:
                        # v2.55.1: a card can outlive its mlfl.yaml entry (statuses
                        # are built at startup), so a queued run would otherwise
                        # vanish without a trace.
                        logger.warning(
                            f"Benchmark trigger: experiment '{experiment_name}' not found in config"
                        )

            self.web_app.state.appstate.benchmark_callback = _benchmark_trigger

            # Register covariate analysis callback
            async def _covariate_analysis_trigger(experiment_name: str, selected_model: str = "all"):
                # v2.63.0: one of the experiment's jobs for Stop Training.
                # Run Pipeline awaits this inside its own task, which Stop
                # already reaches; registering that task again is harmless.
                self._track_ui_job(experiment_name, "covariate analysis")
                exp_cfg = None
                for cfg in self.config.experiments:
                    if cfg.name == experiment_name:
                        exp_cfg = cfg
                        break
                if exp_cfg:
                    # Covariate analysis trains models × covariate
                    # combinations — a full training workload. Take the
                    # global training lock so it can't overlap a
                    # scheduled retrain or benchmark (audit F7).
                    async with self._training_lock:
                        results = self.web_app.state.appstate.covariate_analysis_results
                        before = results.get(experiment_name)
                        try:
                            await self._run_covariate_analysis(exp_cfg, selected_model=selected_model)
                        except asyncio.CancelledError:
                            self._mark_stopped_result(results, experiment_name, before)
                            raise
                        except Exception as e:
                            logger.error(f"Covariate analysis failed: {e}", exc_info=True)

            self.web_app.state.appstate.covariate_analysis_callback = _covariate_analysis_trigger

            # Register tuning callback
            async def _tuning_trigger(experiment_name: str, model_name: str,
                                      n_trials: int = 30, strategy: str = "tpe",
                                      param_schema: dict = None):
                # v2.63.0: one of the experiment's jobs for Stop Training.
                self._track_ui_job(experiment_name, "tuning")
                try:
                    # Tuning runs n_trials × CV fits — a full training
                    # workload. Serialise behind the global training
                    # lock (audit F7: the lock's "all code paths" claim
                    # previously excluded tuning + covariate analysis).
                    async with self._training_lock:
                        results = self.web_app.state.appstate.tuning_results
                        before = results.get(experiment_name)
                        try:
                            await self._run_tuning(
                                experiment_name, model_name, n_trials, strategy, param_schema
                            )
                        except asyncio.CancelledError:
                            self._mark_stopped_result(results, experiment_name, before)
                            raise
                except Exception as e:
                    logger.error(f"Tuning failed: {e}", exc_info=True)
                    tr = self.web_app.state.appstate.tuning_results.get(experiment_name)
                    if tr:
                        tr.status = "failed"
                        tr.error_message = str(e)

            self.web_app.state.appstate.tuning_callback = _tuning_trigger

            # 'Tune all enabled' sweep — loops _run_tuning over every
            # model in models_enabled. Each iteration overwrites the
            # single-model tuning_results slot (so the live progress
            # UI continues to work) and copies the final result into
            # tune_all_results[experiment] for the summary table.
            async def _tune_all_trigger(experiment_name: str,
                                        n_trials: int = 30,
                                        strategy: str = "tpe"):
                # v2.63.0: one of the experiment's jobs for Stop Training:
                # the sweep tunes this experiment's models only.
                self._track_ui_job(experiment_name, "Tune all")
                await self.load_config()
                exp_cfg = next(
                    (c for c in self.config.experiments if c.name == experiment_name),
                    None,
                )
                if exp_cfg is None:
                    logger.warning("tune-all: '%s' not in config", experiment_name)
                    return
                models = list(exp_cfg.models_enabled or [])
                if not models:
                    logger.warning("tune-all: no models enabled for '%s'", experiment_name)
                    return
                # Reset the sweep slot at the start of the run.
                self.web_app.state.appstate.tune_all_results[experiment_name] = []
                logger.info(
                    "tune-all: %s — running %d model(s): %s",
                    experiment_name, len(models), models,
                )
                for m_name in models:
                    try:
                        # Per-model lock acquisition (not one hold for
                        # the whole sweep) so a scheduled retrain can
                        # interleave between models rather than waiting
                        # hours for the full tune-all to finish.
                        async with self._training_lock:
                            results = self.web_app.state.appstate.tuning_results
                            before = results.get(experiment_name)
                            try:
                                await self._run_tuning(
                                    experiment_name, m_name, n_trials, strategy, None,
                                )
                            except asyncio.CancelledError:
                                # The sweep ends here: the models already
                                # tuned stay in tune_all_results.
                                self._mark_stopped_result(results, experiment_name, before)
                                raise
                    except Exception as e:
                        logger.error("tune-all: %s/%s failed: %s",
                                     experiment_name, m_name, e, exc_info=True)
                        continue
                    tr = self.web_app.state.appstate.tuning_results.get(experiment_name)
                    if tr is not None:
                        try:
                            self.web_app.state.appstate.tune_all_results[
                                experiment_name
                            ].append(tr.model_copy(deep=True))
                        except Exception:
                            # model_copy might not exist on older Pydantic
                            # versions; fall back to a shallow snapshot.
                            self.web_app.state.appstate.tune_all_results[
                                experiment_name
                            ].append(tr)
                logger.info(
                    "tune-all: %s complete — %d result(s) captured",
                    experiment_name,
                    len(self.web_app.state.appstate.tune_all_results.get(
                        experiment_name, [],
                    )),
                )

            self.web_app.state.appstate.tune_all_callback = _tune_all_trigger

            # Register retrain callback. All user-initiated retrains
            # (dashboard button, apply-tuning, apply-covariate-best,
            # toggle-mode→production) want to retrain the chosen/production
            # model only, never to kick off a full benchmark — so we go
            # straight to _retrain_and_cache rather than _retrain_single
            # (which also has a lab-mode branch that runs a benchmark).
            async def _retrain_trigger(experiment_name: str):
                # v2.63.0: one of the experiment's jobs for Stop Training.
                # Cancelling it leaves the cached model as it was: this
                # path never clears it (replace-target drops the stale
                # one itself before it starts the retrain).
                self._track_ui_job(experiment_name, "retrain")
                # Re-read config so any YAML edits applied just before this
                # call are picked up before the retrain runs.
                await self.load_config()
                exp_cfg = next(
                    (c for c in self.config.experiments if c.name == experiment_name),
                    None,
                )
                if exp_cfg is None:
                    logger.warning(
                        f"Retrain trigger: experiment '{experiment_name}' not found in config"
                    )
                    return
                async with self._training_lock:
                    try:
                        await self._retrain_and_cache(exp_cfg)
                        self._note_success()
                    except Exception as e:
                        logger.error(
                            f"Retrain trigger failed for {experiment_name}: {e}",
                            exc_info=True,
                        )

            self.web_app.state.appstate.retrain_callback = _retrain_trigger

            # Register stop-training callback (v2.63.0: a method, so it can
            # be tested without starting the web server).
            self.web_app.state.appstate.stop_training_callback = self._stop_training
            self.web_app.state.appstate.history_db = self.history_db

            # Rollback callback for the "Roll back to previous" button on
            # the experiment header. Synchronous swap so the UI's response
            # reflects the new champion immediately.
            def _rollback_trigger(experiment_name: str) -> tuple[bool, Optional[str]]:
                return self._rollback_cached_model(experiment_name)
            self.web_app.state.appstate.rollback_callback = _rollback_trigger

            # Reset callback — drops the cached model when an experiment's
            # target sensor is replaced so a stale model can't forecast the
            # new signal. Synchronous; the web route awaits nothing here.
            self.web_app.state.appstate.reset_model_callback = (
                self._reset_cached_model
            )

            # Pre-flight data sanity report callback for the Settings tab.
            async def _data_report_trigger(experiment_name: str) -> dict:
                exp_cfg = next(
                    (e for e in self.config.experiments if e.name == experiment_name),
                    None,
                )
                if exp_cfg is None:
                    return {"verdict": "alert", "warnings": ["Experiment not found"], "ok": False}
                return await self.compute_data_report(exp_cfg)
            self.web_app.state.appstate.data_report_callback = _data_report_trigger

            # Replay bundle export (v2.52.2) — records the training-frame
            # pipeline's inputs for offline reproduction; see replay.py.
            async def _replay_bundle_trigger(experiment_name: str) -> Optional[bytes]:
                exp_cfg = next(
                    (e for e in self.config.experiments if e.name == experiment_name),
                    None,
                )
                if exp_cfg is None:
                    return None
                from ml_forecast_lab.replay import capture_bundle
                return await capture_bundle(self, exp_cfg)
            self.web_app.state.appstate.replay_bundle_callback = _replay_bundle_trigger

            # Cached-model directory accessor — lets the web layer check
            # whether a "previous" version exists for the rollback button
            # without duplicating the slugify logic.
            self.web_app.state.appstate.cached_model_dir = self._cached_model_dir
            # Expose the runtime-resource values actually applied so the
            # System page can show "Applied: N threads, nice X" and the
            # user can verify their cpu_cores / nice_priority took effect.
            self.web_app.state.appstate.applied_cpu_threads = self._applied_cpu_threads
            self.web_app.state.appstate.applied_nice = self._applied_nice

            # Pull HA's configured time zone so the Forecast Accuracy tab
            # can render charts in the TZ where events physically happen,
            # not the viewer's browser TZ. Needed when the user is
            # remote (e.g. on holiday, or living in a different country
            # from the HA instance). Best-effort — if the fetch fails
            # the frontend falls back to browser local.
            try:
                ha_cfg = await self.ha_interface.get_config()
                tz_name = ha_cfg.get("time_zone") if isinstance(ha_cfg, dict) else None
                if tz_name:
                    self.web_app.state.appstate.ha_time_zone = tz_name
                    logger.info(f"HA time zone: {tz_name}")
                    if self._ha_zone_for_unset_timezone():
                        # v2.65.0: said once per start. The end-of-today
                        # total follows Home Assistant's zone by itself;
                        # everything else that depends on the local day
                        # needs the setting.
                        logger.warning(
                            f"timezone in mlfl.yaml is UTC, its default, but "
                            f"Home Assistant is in {tz_name}. The end-of-today "
                            f"total of a daily-reset sensor ends its day at "
                            f"midnight in {tz_name} (in UTC with "
                            f"load_subtract). Hour-of-day, day-of-week and "
                            f"holiday features, the check for a stuck daily "
                            f"counter and load_subtract's daily totals still "
                            f"use UTC days. Set timezone: {tz_name} so that "
                            f"they follow your local day too."
                        )
            except Exception as e:
                logger.warning(f"Could not read HA time_zone from /api/config: {e}")

            # Run in a background task — held via _spawn so a failure here
            # is logged rather than silently swallowed by GC.
            self._spawn(self.server.serve())
            logger.info(f"Web server started successfully on {host}:{port}")

        except Exception as e:
            logger.error(f"Failed to start web server: {e}", exc_info=True)

    def _new_cancel_event(self, experiment_name: str) -> threading.Event:
        """A fresh cooperative cancel flag for one training run (audit F10).

        v2.63.0: paired with the task the run is in, so Stop Training sets
        it only when it cancels that task. A job Stop leaves alone (another
        experiment's, or a run in a task Stop does not track) is never
        aborted at its next epoch while its coroutine carries on. A task
        keeps the flag of its newest run; finished tasks' pairs are dropped
        here.
        """
        ev = threading.Event()
        task = asyncio.current_task()
        pairs = [
            (t, e) for t, e in self._cancel_events.get(experiment_name, [])
            if t is not None and t is not task and not t.done()
        ]
        pairs.append((task, ev))
        self._cancel_events[experiment_name] = pairs
        return ev

    def _track_ui_job(self, experiment_name: str, label: str) -> None:
        """Register the running task as one of *experiment_name*'s jobs
        started from the web UI, so Stop Training cancels it (v2.63.0).

        Called first thing in the callbacks the routes spawn, so a job
        still waiting on ``load_config`` or ``_training_lock`` is reached
        too. The done-callback removes this task's entry only.
        """
        task = asyncio.current_task()
        if task is None:
            return
        jobs = self._ui_jobs.setdefault(experiment_name, {})
        if task in jobs:
            return
        jobs[task] = label

        def _drop(t, name=experiment_name):
            mine = self._ui_jobs.get(name)
            if mine is not None:
                mine.pop(t, None)
                if not mine:
                    self._ui_jobs.pop(name, None)

        task.add_done_callback(_drop)

    @staticmethod
    def _mark_stopped_result(results: dict, experiment_name: str, before) -> None:
        """v2.63.0: mark the tuning or covariate-analysis result a cancelled
        run created as failed. Left "running", its route refused every
        later run (409) and the tab kept its progress view until a
        restart. *before* is the result held when the run started; a run
        cancelled before it made its own leaves that one alone.
        """
        cur = results.get(experiment_name)
        if cur is None or cur is before or cur.status != "running":
            return
        cur.status = "failed"
        if hasattr(cur, "error_message"):
            cur.error_message = "Stopped with Stop Training"

    @staticmethod
    def _job_list(labels) -> str:
        """``a``, ``a and b``, ``a, b and c``; a repeated job as ``retrain (2)``."""
        counts: dict = {}
        for label in labels:
            counts[label] = counts.get(label, 0) + 1
        names = [lb if n == 1 else f"{lb} ({n})" for lb, n in counts.items()]
        if len(names) == 1:
            return names[0]
        return ", ".join(names[:-1]) + " and " + names[-1]

    def _drop_queued_retrains(self, experiment_name: str) -> int:
        """Remove *experiment_name*'s scheduled retrains still on
        ``_retrain_queue`` (not yet taken by the consumer); return how
        many (v2.63.0, Stop Training).

        Synchronous, so the consumer cannot take an entry between the read
        and the refill. The other entries keep their order; each removed
        entry gets the ``task_done`` the consumer would have given it.
        ``_next_retrain_per_exp`` is left alone: the period is skipped.
        """
        entries = self._retrain_queue._queue
        kept = [cfg for cfg in entries if cfg.name != experiment_name]
        removed = len(entries) - len(kept)
        if removed:
            entries.clear()
            entries.extend(kept)
            for _ in range(removed):
                self._retrain_queue.task_done()
        return removed

    async def _stop_training(self, experiment_name: str) -> bool:
        """Stop every training job of one experiment (Stop Training).

        The experiment's jobs, whatever started them:

        - a scheduled retrain in ``_running_tasks`` (for a lab experiment,
          a benchmark), run while ``_retrain_queue_consumer`` holds
          ``_training_lock``;
        - a scheduled retrain the consumer has taken off the queue and
          holds while it waits on that lock (``_retrain_waiting``). It has
          no task yet, so it is marked stopped, and the consumer skips it
          once it gets the lock;
        - a scheduled retrain still on ``_retrain_queue``, not yet taken
          by the consumer: removed (``_drop_queued_retrains``). Left there,
          it started once the lock was free, for a lab experiment a whole
          benchmark of the experiment just stopped. The scheduler's timer
          is not reset, so that retrain period is skipped, as for a
          cancelled running retrain;
        - a UI benchmark pipeline in ``appstate._pipeline_tasks``;
        - the jobs started from the web UI (``_ui_jobs``): Retrain and the
          routes that retrain (promote, apply tuning, apply covariate best,
          toggle mode, replace target), tuning, Tune all and covariate
          analysis.

        Any of them can hold the lock while others wait on it, in either
        order: X's scheduled retrain running with X's UI benchmark
        waiting, or X's UI benchmark running with X's scheduled retrain
        waiting. v2.63.0: only one task was cancelled, the scheduled one
        first, so the lock passed to the benchmark the user had just
        stopped and it ran; in the other order the waiting scheduled run
        was not visible at all and started right after Stop. Every task is
        now cancelled before any is awaited, so a task waiting on the lock
        gets its CancelledError before the lock is released and never
        starts.

        Only the cooperative cancel flags of the runs in the tasks being
        cancelled are set; a job Stop leaves alone (another experiment's,
        or a run in a task none of these registries holds) carries on
        unharmed.

        Returns True when anything was cancelled, marked stopped or
        removed from the queue.
        """
        appstate = self.web_app.state.appstate if self.web_app is not None else None
        candidates = [("scheduled retrain", self._running_tasks.get(experiment_name))]
        if appstate is not None:
            candidates.append((
                "benchmark pipeline",
                getattr(appstate, "_pipeline_tasks", {}).get(experiment_name),
            ))
        candidates.extend(
            (label, task)
            for task, label in list(self._ui_jobs.get(experiment_name, {}).items())
        )
        live: list = []
        for label, task in candidates:
            if task is None or task.done():
                continue
            if any(task is t for _, t in live):
                continue
            live.append((label, task))
        labels = [label for label, _ in live]
        # v2.63.0: the consumer's in-hand entry. No await between this and
        # the cancels below, so the consumer cannot start it meanwhile.
        waiting = self._retrain_waiting
        if (waiting is not None and waiting["name"] == experiment_name
                and not waiting["stopped"]):
            waiting["stopped"] = True
            labels.append("waiting scheduled retrain")
        # v2.63.0: and its entries still on the queue, before the first
        # await below: once the cancels release the lock the consumer
        # would take them.
        labels.extend(
            ["queued scheduled retrain"] * self._drop_queued_retrains(experiment_name)
        )
        if not labels:
            return False
        # Set the cooperative cancel flags FIRST: cancelling the asyncio
        # task only abandons the coroutine — the executor thread running
        # model.fit keeps the CPU saturated until it checks its flag
        # (audit F10). v2.63.0: only the flags of the tasks cancelled here.
        for task, ev in self._cancel_events.get(experiment_name, []):
            if any(task is t for _, t in live):
                ev.set()
        for _, task in live:
            task.cancel()
        for _, task in live:
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass
        if appstate is not None:
            appstate.end_benchmark(experiment_name)
        # Emit pipeline_end so the Training tab's SSE stream closes.
        try:
            TrainingEventBus.get_instance().publish(TrainingEvent(
                event_type="pipeline_end",
                experiment_name=experiment_name,
                message="Training cancelled by user",
            ))
        except Exception:
            pass
        logger.info(
            f"Cancelled training for {experiment_name}: {self._job_list(labels)}"
        )
        return True

    async def update_experiment(self, experiment_name: str, is_lab_mode: bool):
        """
        Run update for a single experiment.

        Parameters
        ----------
        experiment_name : str
            Name of the experiment to update
        is_lab_mode : bool
            If True, run full benchmark. If False, run production inference only.
        """
        logger.info(f"Updating experiment: {experiment_name} (mode={'lab' if is_lab_mode else 'production'})")

        try:
            # Find experiment config
            exp_cfg = None
            for cfg in self.config.experiments:
                if cfg.name == experiment_name:
                    exp_cfg = cfg
                    break

            if not exp_cfg:
                logger.error(f"Experiment config not found: {experiment_name}")
                return

            _started_at = datetime.now(timezone.utc)
            ran = None
            if is_lab_mode:
                ran = await self._run_benchmark(exp_cfg)
            else:
                await self._run_production_inference(exp_cfg)

            # Update web app state
            if self.web_app:
                status = self.web_app.state.appstate.experiment_statuses.get(
                    experiment_name
                )
                if status:
                    status.last_benchmark_timestamp = datetime.now(timezone.utc).isoformat()
                    status.last_benchmark_status = "completed"
                    status.last_error = None  # Clear any previous error
                    self.web_app.state.appstate.end_benchmark(experiment_name)

            # Publish lifecycle sensor for HA automations
            if is_lab_mode:
                await self._publish_benchmark_outcome(exp_cfg, _started_at, ran)

        except Exception as e:
            logger.error(
                f"Error updating experiment {experiment_name}: {e}",
                exc_info=True,
            )
            if self.web_app:
                status = self.web_app.state.appstate.experiment_statuses.get(
                    experiment_name
                )
                if status:
                    status.last_benchmark_status = "failed"
                    status.last_error = str(e)
                    self.web_app.state.appstate.end_benchmark(experiment_name)
            try:
                await self._publish_lifecycle_sensor(
                    exp_cfg, "benchmark", "failed", {"error": str(e)[:200]},
                )
            except Exception:
                pass

    async def _get_site_location(self) -> Optional[tuple[float, float]]:
        """
        Return cached (latitude, longitude) from HA's /api/config.

        Fetched once on first call and cached for the lifetime of the app.
        Returns None if the HA interface is unavailable or the config doesn't
        expose coordinates.
        """
        if self._site_location is not None:
            return self._site_location
        if self.ha_interface is None:
            return None
        try:
            ha_cfg = await self.ha_interface.get_config()
        except Exception as e:
            logger.warning(f"Could not fetch HA config for site location: {e}")
            return None
        lat = ha_cfg.get("latitude")
        lon = ha_cfg.get("longitude")
        if lat is None or lon is None:
            logger.warning("HA config does not expose latitude/longitude")
            return None
        try:
            self._site_location = (float(lat), float(lon))
            logger.info(
                f"Site location: lat={self._site_location[0]:.4f}, "
                f"lon={self._site_location[1]:.4f}"
            )
        except (TypeError, ValueError):
            return None
        return self._site_location

    async def _future_solar_frame(self, future_index, cov_cols, computed):
        """pvlib ``sun_elevation`` / ``clear_sky_ghi`` for the forecast grid.

        Computed for whichever of the two is in ``cov_cols`` — the columns
        the tree was trained on — so the recursive loops never carry the
        ``last_ts`` value across the horizon. v2.54.0: and in ``computed``
        (``_computed_source_columns``), so a sensor the tree was trained on
        under that name is not swapped for pvlib values. None when neither
        is present, the site location is unknown, or pvlib fails.
        """
        solar_cols = [
            c for c in ("sun_elevation", "clear_sky_ghi")
            if c in cov_cols and c in computed
        ]
        if not solar_cols:
            return None
        loc = await self._get_site_location()
        if loc is None:
            return None
        lat, lon = loc
        try:
            from ml_forecast_lab.solar_physics import compute_solar_features
            return compute_solar_features(
                future_index,
                latitude=lat,
                longitude=lon,
                include_elevation="sun_elevation" in solar_cols,
                include_clear_sky="clear_sky_ghi" in solar_cols,
            )
        except Exception as e:
            logger.debug(f"Future solar pre-compute failed: {e}")
            return None

    async def _resolve_units(self, exp_cfg) -> str:
        """Resolve the unit to publish on this experiment's HA sensors.

        Precedence:
          1. ``exp_cfg.units`` if the user set it explicitly (YAML wins).
          2. Otherwise auto-inherit the ``unit_of_measurement`` of the
             target sensor from HA — the forecast is a prediction of that
             same sensor, so its unit is the right default (W stays W,
             kWh stays kWh, °C stays °C). This is what makes units "just
             work" for experiments created through the web UI, which has
             no units field.
          3. The last successfully-resolved unit when the lookup is
             inconclusive: HA unreachable, or the source absent (404) or
             ``unavailable`` / ``unknown`` without a unit. A REST-published
             source (e.g. Predbat's ``predbat.pv_power``) is not in HA's
             entity registry, so an HA restart removes it until its
             publisher's next cycle. v2.52.5: the fallback is persisted, so
             it also covers the first publish after an add-on restart.
          4. Empty string when the source is present and available but has
             no unit (cached; any remembered unit is forgotten), or when the
             lookup is inconclusive and no unit was ever resolved (returned
             for this publish only and retried on the next). Never raises.

        Publishing "" over a unit HA has already recorded statistics for
        makes HA raise a "unit has changed" repair and stop compiling
        long-term statistics until the unit returns — hence an inconclusive
        lookup never replaces a known unit, and is never cached as "".

        A conclusive result is cached per target entity until the next
        retrain, so steady state costs no HA call per publish cycle.
        """
        if exp_cfg.units:
            return exp_cfg.units

        entity = exp_cfg.target_entity
        cached = self._source_unit_cache.get(entity)
        if cached is not None:
            return cached

        unit = None
        # True only when HA answered with a usable state for the source, so
        # an empty unit means "genuinely unitless", not "not there yet".
        conclusive = False
        if self.ha_interface:
            try:
                # v2.52.6: unit and state from ONE response. Two get_state
                # calls classified a failed unit read followed by a good
                # state read as "unitless", erasing a known unit.
                state_obj = await self.ha_interface.get_state_object(entity)
                if isinstance(state_obj, dict):
                    attrs = state_obj.get("attributes") or {}
                    fetched = attrs.get("unit_of_measurement")
                    if isinstance(fetched, str) and fetched.strip():
                        unit = fetched.strip()
                    else:
                        conclusive = state_obj.get("state") not in (
                            None, "", "unknown", "unavailable",
                        )
            except Exception as e:
                logger.debug(
                    f"  Could not auto-resolve unit from {entity}: {e}"
                )

        if unit:
            # Successful resolve — remember it as the authoritative fallback.
            prev_good = self._source_unit_last_good.get(entity)
            if unit != prev_good:
                logger.info(
                    f"  Auto-inherited unit '{unit}' from {entity} "
                    f"for {exp_cfg.name} (no units set in config)"
                )
                self._source_unit_last_good[entity] = unit
                self._persist_source_units()
            self._source_unit_cache[entity] = unit
            return unit

        if conclusive:
            # Present and available with no unit: the source is genuinely
            # unitless now. Forget any remembered unit so a restart can't
            # resurrect it.
            if self._source_unit_last_good.pop(entity, None):
                logger.info(
                    f"  {entity} no longer reports a unit; publishing "
                    f"{exp_cfg.name} without one"
                )
                self._persist_source_units()
            self._source_unit_cache[entity] = ""
            return ""

        # Inconclusive lookup: keep the last known good unit rather than
        # republish "" over it.
        last_good = self._source_unit_last_good.get(entity)
        if last_good:
            logger.debug(
                f"  Unit lookup for {entity} was inconclusive; keeping "
                f"last-known unit '{last_good}' for {exp_cfg.name}"
            )
            self._source_unit_cache[entity] = last_good
            return last_good

        # No unit known yet: unitless for this publish only. Not cached, so
        # the next publish retries rather than pinning "" until the retrain.
        logger.info(
            f"  Could not resolve a unit from {entity} (absent or "
            f"unavailable in HA); publishing {exp_cfg.name} without one "
            f"and retrying next cycle"
        )
        return ""

    def _restore_source_units(self) -> None:
        """v2.52.5: reload the last resolved source units a previous run
        saved, so the first publish after a restart can fall back to them
        while a target sensor is still absent from HA.

        A missing or unreadable file leaves the fallback empty.
        """
        import json
        path = self._source_units_path
        if path is None or not path.exists():
            return
        try:
            data = json.loads(path.read_text())
        except Exception as e:
            logger.warning(f"  Could not read saved source units from {path}: {e}")
            return
        if not isinstance(data, dict):
            return
        for entity, unit in data.items():
            if isinstance(entity, str) and isinstance(unit, str) and unit.strip():
                self._source_unit_last_good[entity] = unit.strip()
        if self._source_unit_last_good:
            logger.info(
                f"Restored last-known units for "
                f"{len(self._source_unit_last_good)} source sensor(s)"
            )

    def _persist_source_units(self) -> None:
        """Write ``_source_unit_last_good`` to ``_source_units_path``.

        Swallows errors: a failed write only costs the restart fallback,
        never the publish.
        """
        import json
        path = self._source_units_path
        if path is None:
            return
        try:
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(
                self._source_unit_last_good, indent=2, sort_keys=True,
            ))
            tmp.replace(path)
        except Exception as e:
            logger.warning(f"  Could not save source units to {path}: {e}")

    async def _prepare_load_subtract_inputs(
        self,
        exp_cfg,
        start: datetime,
        now: datetime,
        freq: str,
        incomplete: Optional[set] = None,
    ) -> list:
        """Fetch and preprocess ``load_subtract`` sensors for one experiment.

        Returns a list of ``(cfg_dict, series)`` pairs suitable for passing
        directly to ``apply_load_subtract``. Each series is on the same
        grid (``freq``) as the target load.

        v2.63.0: each sensor's raw history is cached in SQLite like the
        target's, in the bare entity table (``safe_table_name``), and only
        the rows newer than the cache are fetched from HA. It used to be
        fetched whole from HA on every call and never kept, so the usable
        window was capped at HA's recorder retention: older target rows were
        dropped (``on_missing: drop``) or kept with nothing subtracted
        (``zero``). The cache is the covariate one
        (``CovariateResolver.fetch_entity_history``); sharing the target's
        namespace means a sensor that is another experiment's target reads
        that experiment's history. When only cached rows are served — HA
        failed, or returned nothing while the sensor's live state says it is
        gone — the sensor's ``entity_id`` is added to ``incomplete`` (when
        given), so the caller keeps the net-actuals table and today's seed as
        the last complete fetch left them; with ``on_missing: error`` the
        sensor is skipped instead, since the rows after the cache would
        raise.

        Normalisation mirrors the target-load path in ``_fetch_and_preprocess``
        (tz-naive UTC), but runs the cumulative→interval step based on each
        entry's explicit
        ``source`` field. ``source='auto'`` defers to the target's
        ``source_is_cumulative``/``reset_daily`` — correct only when the
        subtract sensor has the same semantics as the parent.

        A fetch failure for one sensor does NOT abort the experiment; the
        sensor is skipped and logged. The fail-fast guards live in
        ``apply_load_subtract`` itself, where they can see the aligned
        signal and produce a ratio-based diagnostic.
        """
        import dataclasses as _dc

        from ml_forecast_lab.ha_interface import normalise_history
        from ml_forecast_lab.preprocessing import (
            cumulative_to_interval,
            resample_to_grid,
        )

        inputs: list = []
        resolver = getattr(self, "covariate_resolver", None)
        for sub_cfg in exp_cfg.load_subtract:
            entity_id = sub_cfg.entity_id
            try:
                shortfall = None
                if self.history_db is not None and resolver is not None:
                    sub_df, shortfall = await resolver.fetch_entity_history(
                        entity_id, start, now,
                        table=self.history_db.safe_table_name(entity_id),
                        freq=freq, label="load_subtract",
                    )
                else:
                    raw_records = await self.ha_interface.get_history(
                        entity_id, start, now,
                    )
                    sub_df = normalise_history(raw_records)
                complete = shortfall is None
                if not complete and sub_cfg.on_missing == "error":
                    # v2.63.0: the cached rows stop before `now`, and
                    # `on_missing: error` would raise on the rows after them
                    # and abort the run. Skip the sensor, as a failed fetch
                    # with nothing cached is skipped.
                    logger.warning(
                        f"    ✗ load_subtract[{entity_id}] fetch failed: "
                        f"{shortfall}"
                    )
                    continue
                if not complete and incomplete is not None:
                    incomplete.add(entity_id)
                if sub_df.empty:
                    logger.warning(
                        f"    ⊘ load_subtract[{entity_id}]: no history returned "
                        f"from HA — skipping"
                    )
                    continue

                # Normalise tz-naive to match target-load conventions. Done up
                # front so apply_load_subtract sees matching index tz-awareness.
                if (
                    hasattr(sub_df["ds"].dtype, "tz")
                    and sub_df["ds"].dt.tz is not None
                ):
                    sub_df["ds"] = sub_df["ds"].dt.tz_localize(None)

                sub_df = sub_df.set_index("ds").sort_index()
                sub_series = sub_df["value"]

                # Apply cumulative semantics explicitly. source='auto' inherits
                # from the parent target — convenience, not correctness: only
                # safe when subtract sensor matches the parent's cumulative type.
                source = sub_cfg.source
                if source == "auto":
                    if exp_cfg.source_is_cumulative:
                        source = (
                            "cumulative_daily" if exp_cfg.reset_daily
                            else "cumulative_monotonic"
                        )
                    else:
                        source = "interval"

                if source == "cumulative_daily":
                    sub_series = cumulative_to_interval(
                        sub_series,
                        interval_minutes=exp_cfg.interval_minutes,
                        reset_daily=True,
                    )
                elif source == "cumulative_monotonic":
                    sub_series = cumulative_to_interval(
                        sub_series,
                        interval_minutes=exp_cfg.interval_minutes,
                        reset_daily=False,
                    )
                # source == "interval": no transformation needed

                # Resample to target grid. Use 'sum' for converted-from-cumulative
                # signals (interval energy should aggregate), 'mean' otherwise.
                sub_method = (
                    "sum" if source.startswith("cumulative") else "mean"
                )
                sub_series = resample_to_grid(
                    sub_series, freq=freq, method=sub_method,
                )

                # v2.64.0: a counter under a target that is not one. The
                # counter's rise over an interval is an amount (kWh) and
                # the target a rate (kW), so the amount is divided by the
                # interval's length in hours first. Without it only
                # interval/60 of the load was removed. A ``scale`` set by
                # the user stands in for the conversion and is applied
                # alone: it may already hold this factor.
                rate_note = ""
                if sub_method == "sum" and not exp_cfg.source_is_cumulative:
                    if sub_cfg.scale is None:
                        sub_series = sub_series * (
                            60.0 / float(exp_cfg.interval_minutes)
                        )
                        rate_note = ", use per interval → hourly rate"
                    else:
                        rate_note = (
                            ", scale is set so use per interval is not "
                            "converted to an hourly rate"
                        )

                # Pass the full SubtractCfg (as dict) so apply_load_subtract
                # sees all robustness-relevant fields (scale, on_missing,
                # max_fraction_*). asdict is cheap and avoids coupling the
                # preprocessing module to the dataclass.
                inputs.append((_dc.asdict(sub_cfg), sub_series))

                logger.info(
                    f"    ↓ load_subtract[{entity_id}]: "
                    f"{len(sub_df)} raw → {len(sub_series)} aligned "
                    f"(source={source}, on_missing={sub_cfg.on_missing}"
                    + ("" if complete else ", cached rows only")
                    + f"{rate_note})"
                )
            except Exception as e:
                # Non-fatal per-sensor: log and skip. apply_load_subtract will
                # still run on whichever sensors succeeded.
                logger.warning(
                    f"    ✗ load_subtract[{entity_id}] fetch failed: {e}"
                )

        return inputs

    def _log_stuck_daily_counter(self, exp_cfg, stuck, masked: list) -> None:
        """Report the stretches a stuck daily counter was masked over.

        v2.63.0: a WARNING while the counter is stuck now (its open span),
        one INFO line for the stretches in the recorded history. A span
        starts when the counter last changed, which can be hours before the
        midnight it missed, so both are named. A latency under a minute
        reads "within a minute", not "within 0 min"; an open span with no
        interval masked says so instead of "0 interval(s)". v2.63.0 final
        review: in neutral words, since that happens both when HA has no
        current reading and when it was not asked (the recorder's last row
        is under two intervals old, so nothing was carried past it).
        """
        tz = self._local_tz()

        def _local(ts) -> str:
            return (
                pd.Timestamp(ts).tz_localize("UTC").tz_convert(tz)
                .strftime("%d %b %H:%M")
            )

        secs = stuck.latency.total_seconds()
        within = (
            "a minute" if secs < 60 else f"{int(np.ceil(secs / 60))} min"
        )
        closed = []
        for (start, end), n in zip(stuck.spans, masked):
            if end is None:
                midnight = stuck.open_midnight or start
                tail = (
                    f"the {n} interval(s) since then are treated as "
                    f"unmeasured, not as zero use."
                    if n else
                    "no interval since then is in the data yet."
                )
                logger.warning(
                    f"  ⚠ {exp_cfg.target_entity}: the daily total has not "
                    f"changed since {_local(start)} and still read "
                    f"{stuck.held_value:g} after local midnight "
                    f"({_local(midnight)}), although it normally changes "
                    f"within {within} of midnight, so it has probably "
                    f"stopped reporting: {tail}"
                )
            else:
                closed.append((start, end, n))
        if closed:
            detail = "; ".join(
                f"{_local(a)}→{_local(b)} ({n} intervals)"
                for a, b, n in closed[:3]
            )
            logger.info(
                f"  {exp_cfg.target_entity}: {len(closed)} stretch(es) in "
                f"the history when the daily total stopped reporting across "
                f"midnight are treated as unmeasured, not as zero use: "
                f"{detail}"
            )

    def _log_load_subtract_audit(self, exp_cfg, audit: dict) -> None:
        """Emit a human-readable summary of load_subtract audit stats.

        Format matches the boxed / ✓ marker style used elsewhere in the
        runner. Keeps the log readable when several sensors are subtracted.
        """
        load_total = audit.get("load_total_kwh", 0.0)
        sub_total = audit.get("subtract_total_kwh", 0.0)
        n_clipped = audit.get("n_clipped_rows", 0)
        clipped_pct = audit.get("clipped_pct", 0.0)
        share_pct = (100.0 * sub_total / load_total) if load_total > 0 else 0.0

        logger.info(
            f"  ✓ load_subtract applied: "
            f"load={load_total:.2f} kWh, "
            f"subtracted={sub_total:.2f} kWh ({share_pct:.1f}% of load), "
            f"clipped={n_clipped} rows ({clipped_pct:.2f}%)"
            + (
                f", deficit carried={audit['deficit_carried_kwh']:.2f} kWh, "
                f"left at day end={audit['deficit_dropped_kwh']:.2f} kWh"
                if audit.get("deficit_carried_kwh") or audit.get("deficit_dropped_kwh")
                else ""
            )
            + (
                f", unmeasured days={len(audit['unmeasured_days'])}"
                if audit.get("unmeasured_days") else ""
            )
        )
        for sensor in audit.get("per_sensor", []):
            gap = ""
            if sensor.get("gap_start"):
                gap = (
                    f", gap={sensor['gap_start'][:10]}→"
                    f"{sensor['gap_end'][:10]}"
                )
            dropped = ""
            if sensor.get("rows_dropped", 0) > 0:
                dropped = f", dropped={sensor['rows_dropped']}"
            logger.info(
                f"      · {sensor['entity_id']}: "
                f"sum={sensor['sum_kwh']:.2f} kWh, "
                f"missing={sensor['rows_missing']}"
                f"{dropped}"
                f", max_frac={sensor['max_fraction']:.2f}, "
                f"violations={sensor['violation_rows']} "
                f"({sensor['violation_pct']:.2f}%)"
                f"{gap}"
            )

    # v2.55.0: after a run has written an experiment's whole fetched window
    # to its net-actuals table, each later fetch rewrites only this much of
    # the tail before the newest bin it wrote — the current bin and any bin
    # a late reading or a carried deficit changed. A restart rewrites the
    # window once more.
    _NET_ACTUALS_REWRITE_DAYS = 2

    def _ha_zone_for_unset_timezone(self) -> Optional[str]:
        """Home Assistant's zone when the ``timezone`` setting is UTC, its
        default, and Home Assistant is in a zone that is not UTC all year;
        None otherwise, and before the zone has been read.

        v2.65.0: a daily-reset counter resets at Home Assistant's midnight
        whatever this setting says, so with the setting left alone the
        end-of-today total ran to UTC midnight: hours short or long of the
        day anywhere far from Greenwich. A setting of UTC cannot be told
        from one never made (the Settings tab writes the default back), so
        both count as unset.
        """
        configured = str(getattr(self.config, "timezone", None) or "UTC")
        if configured.upper() not in ("UTC", "ETC/UTC", "Z"):
            return None
        ha_zone = getattr(
            getattr(getattr(self.web_app, "state", None), "appstate", None),
            "ha_time_zone", None,
        )
        if not ha_zone:
            return None
        try:
            from zoneinfo import ZoneInfo
            zone = ZoneInfo(str(ha_zone))
            year = datetime.now(timezone.utc).year
            offsets = {
                datetime(year, month, 1, 12, tzinfo=timezone.utc)
                .astimezone(zone).utcoffset()
                for month in (1, 7)
            }
        except Exception:
            return None
        if offsets == {timedelta(0)}:
            return None
        return str(ha_zone)

    def _local_tz(self):
        """The configured timezone, for local-day boundaries; UTC if unset."""
        try:
            from zoneinfo import ZoneInfo
            return ZoneInfo(
                (self.config.timezone if self.config else None) or "UTC"
            )
        except Exception:
            return timezone.utc

    def _local_dates(self, index: pd.DatetimeIndex) -> np.ndarray:
        """The configured timezone's calendar date of each grid timestamp
        (naive timestamps are UTC, as everywhere in the pipeline)."""
        idx_utc = (
            index.tz_localize("UTC") if index.tz is None
            else index.tz_convert("UTC")
        )
        return np.asarray(idx_utc.tz_convert(self._local_tz()).date)

    async def _record_net_actuals(
        self, exp_cfg, net: pd.Series, now: datetime, audit: dict,
        incomplete: Optional[set] = None,
        today_net: Optional[pd.Series] = None,
    ) -> None:
        """Keep an experiment's target after ``load_subtract``.

        ``net`` is the target on the grid after subtraction, before outlier
        clipping and any log transform: what the model is trained to
        forecast, as measured. v2.55.0: it was used only for training, while
        the cumulative seed, accuracy, conformal bands and the comparison
        read the raw target, so they measured the subtracted loads as well
        as the forecast's error.

        Each bin's value — its use, for a cumulative target — is written to
        ``HistoryDB.net_actuals_table``; a cumulative target's unmeasured bin
        is written as NULL so it is scored as unknown, not as zero use, and
        its use so far today is recorded for the seed. Writes go through
        ``upsert_history`` because the current bin, and any bin a late
        reading or a carried deficit reaches, change between fetches.

        Only bins this fetch measured in full are written, so a rewrite
        never replaces a good row with a worse one: nothing when a
        subtracted sensor's fetch failed (``audit`` lists fewer sensors than
        are configured) or, v2.63.0, served only its cached rows
        (``incomplete``: HA failed, or returned nothing for a sensor that
        looks gone), whose rows stop where the cache does; nothing before
        every subtracted sensor's history starts — target history older
        than a subtracted sensor's cache holds (v2.63.0: they are cached
        like the target, so these are days from before the sensor was first
        fetched that HA's recorder had already purged), where the cached
        target would be written with nothing taken off; and, for a
        cumulative target, nothing before the first local midnight after
        that, since the first reading has no rise and the deficit carried
        from earlier that day is missing.
        """
        net = pd.to_numeric(net, errors="coerce").astype(float)
        if net.empty or not isinstance(net.index, pd.DatetimeIndex):
            return
        tz = self._local_tz()
        local_dates = self._local_dates(net.index)
        bins = (
            net.index if net.index.tz is None
            else net.index.tz_convert("UTC").tz_localize(None)
        )
        cumulative = bool(getattr(exp_cfg, "source_is_cumulative", False))

        # A sensor that failed to fetch was not subtracted: keep the seed and
        # the table as the last complete fetch left them. v2.63.0: so is one
        # served from its cache after HA failed or returned nothing for a
        # sensor that looks gone (``incomplete``), whose rows stop where the
        # cache does.
        per_sensor = audit.get("per_sensor", [])
        if len(per_sensor) < len(exp_cfg.load_subtract or []) or incomplete:
            logger.info(
                f"  {exp_cfg.name}: a load_subtract sensor was not fetched"
                + (f" in full ({', '.join(sorted(incomplete))})" if incomplete else "")
                + "; actuals after subtraction are left as they were"
            )
            return
        if cumulative:
            now_utc = now if now.tzinfo else now.replace(tzinfo=timezone.utc)
            today = now_utc.astimezone(tz).date()
            # v2.63.0: ``today_net`` is the same subtraction on the series
            # before a stuck stretch was masked (see _fetch_and_preprocess).
            src = net
            if today_net is not None:
                src = pd.to_numeric(today_net, errors="coerce").astype(float)
            src_dates = local_dates if src is net else self._local_dates(src.index)
            self._net_today[exp_cfg.name] = {
                "date": today,
                "value": float(src[src_dates == today].sum()),
            }

        if not self.history_db:
            return
        step = pd.Timedelta(minutes=int(exp_cfg.interval_minutes))
        first_full = bins.min()
        for sensor in per_sensor:
            # gap_start is only set for a gap at the start of the window.
            if sensor.get("gap_start") is None:
                continue
            gap_end = pd.Timestamp(sensor["gap_end"])
            if gap_end.tzinfo is not None:
                gap_end = gap_end.tz_convert("UTC").tz_localize(None)
            first_full = max(first_full, gap_end + step)
        keep = np.asarray(bins >= first_full)
        if cumulative and keep.any():
            keep &= local_dates > local_dates[int(np.argmax(keep))]

        table = self.history_db.net_actuals_table(exp_cfg.name)
        frame = pd.DataFrame({"ds": bins, "value": net.to_numpy()})[keep]
        if not cumulative:
            frame = frame.dropna(subset=["value"])
        newest = self._net_actuals_written.get(exp_cfg.name)
        if newest is not None:
            tail_start = min(bins.max(), newest) - pd.Timedelta(
                days=self._NET_ACTUALS_REWRITE_DAYS,
            )
            frame = frame[frame["ds"] >= tail_start]
        if not frame.empty:
            await asyncio.to_thread(
                self.history_db.upsert_history, table, frame,
            )
            self._net_actuals_written[exp_cfg.name] = frame["ds"].max()
        oldest = now - timedelta(days=self._retention_days_for_table(table))
        await asyncio.to_thread(self.history_db.cleanup, table, oldest)

    async def _analyse_entity_history(
        self,
        entity_id: str,
        start,
        now,
        interval_minutes: int,
        max_increment=None,
        source_is_cumulative: bool = False,
        big_gap_multiplier: int = 4,
    ) -> dict:
        """Per-entity history fetch + summary.

        Returns the same per-entity stats the target analysis used to
        compute inline; factored out so the data-report endpoint can
        run identical checks against the target and each covariate
        ("does this sensor look healthy enough to feed the model?").

        Cache + delta-fetch strategy mirrors `_fetch_and_preprocess`.
        Threshold defaults match the historical target checks:
          - recorder stale if > 4× interval
          - coverage warning < 70 %
          - big gap = > big_gap_multiplier × interval
          - NaN warning > 5 %

        Returns dict — never raises; on HA failure / empty data the
        caller decides what verdict to attach.
        """
        from ml_forecast_lab.ha_interface import normalise_history

        table_name = (
            self.history_db.safe_table_name(entity_id)
            if self.history_db else None
        )

        df = pd.DataFrame(columns=["ds", "value"])
        cache_rows = 0
        if self.history_db and table_name:
            try:
                cached = self.history_db.get_history(table_name)
                if not cached.empty:
                    cached = cached.rename(columns={"y": "value"})
                    start_naive = start.replace(tzinfo=None)
                    cached = cached[cached["ds"] >= start_naive]
                    cache_rows = int(len(cached))
                    if cache_rows > 0:
                        df = cached
            except Exception as e:
                logger.debug("data-report cache read failed for %s: %s", entity_id, e)

        fetch_start = df["ds"].max() if len(df) > 0 else start
        try:
            if hasattr(fetch_start, "tzinfo") and fetch_start.tzinfo is None:
                fetch_start = fetch_start.tz_localize("UTC")
        except (AttributeError, TypeError):
            pass

        ha_rows = 0
        fetch_error = None
        try:
            raw = await self.ha_interface.get_history(entity_id, fetch_start, now)
            new_df = normalise_history(raw)
            if not new_df.empty:
                if hasattr(new_df["ds"].dtype, "tz") and new_df["ds"].dt.tz is not None:
                    new_df["ds"] = new_df["ds"].dt.tz_localize(None)
                ha_rows = int(len(new_df))
                if len(df) > 0:
                    df = pd.concat([df, new_df], ignore_index=True)
                    df = df.drop_duplicates(subset=["ds"], keep="last")
                else:
                    df = new_df
        except Exception as e:
            fetch_error = str(e)
            logger.warning("data-report HA fetch failed for %s: %s", entity_id, e)

        if df.empty:
            return {
                "entity_id": entity_id,
                "verdict": "no-data",
                "rows_total": 0,
                "rows_cache": cache_rows,
                "rows_fetched": ha_rows,
                "warnings": (
                    ["HA fetch error: " + fetch_error] if fetch_error
                    else ["No history rows found for this entity"]
                ),
            }

        df = df.sort_values("ds").reset_index(drop=True)
        df["ds"] = pd.to_datetime(df["ds"])

        last_ts = pd.Timestamp(df["ds"].max())
        if last_ts.tzinfo is not None:
            last_ts = last_ts.tz_convert(None)
        now_naive = pd.Timestamp(now.replace(tzinfo=None))
        recorder_age_min = float((now_naive - last_ts).total_seconds()) / 60.0

        expected_step = pd.Timedelta(minutes=interval_minutes)
        expected_rows = int(
            max(1, (now_naive - df["ds"].min()).total_seconds() / expected_step.total_seconds())
        )
        coverage_pct = round(min(100.0, 100.0 * len(df) / expected_rows), 1) if expected_rows else None

        gaps_min = (df["ds"].diff().dt.total_seconds() / 60.0).dropna()
        biggest_gap_min = float(gaps_min.max()) if len(gaps_min) else 0.0
        big_gap_threshold_min = interval_minutes * big_gap_multiplier
        big_gap_count = int((gaps_min > big_gap_threshold_min).sum())

        series = pd.to_numeric(df["value"], errors="coerce")
        non_null = series.dropna()
        nan_pct = round(100.0 * (1.0 - len(non_null) / max(1, len(series))), 1)

        if len(non_null):
            v_min = float(non_null.min())
            v_max = float(non_null.max())
            v_median = float(non_null.median())
            v_std = float(non_null.std())
        else:
            v_min = v_max = v_median = v_std = None

        zero_run = 0
        max_zero_run = 0
        for v in non_null.values:
            if v == 0:
                zero_run += 1
                if zero_run > max_zero_run:
                    max_zero_run = zero_run
            else:
                zero_run = 0

        max_inc_hits = None
        if source_is_cumulative and max_increment:
            diffs = series.diff().dropna()
            max_inc_hits = int((diffs > max_increment).sum())

        # --- data-shape diagnostics -------------------------------------
        # Two numbers the rest of this report cannot give: how strong the
        # daily rhythm is, and how spiky the load is. Both need the series on
        # its regular interval grid rather than the raw recorder rows — an
        # uneven sample rate biases a peak-to-mean ratio, and a positional
        # daily lag is only 24 hours on a gapless grid.
        #
        # They answer two questions a user otherwise guesses at: whether
        # seasonal_mase and calendar features are worth anything, and whether
        # to reach for the peak-aware loss and metric.
        shape_spikiness = None
        shape_daily_autocorr = None
        try:
            from ml_forecast_lab.preprocessing import (
                cumulative_to_interval,
                daily_autocorrelation,
                resample_to_grid,
                spikiness as _spikiness,
            )
            shaped = df.set_index("ds")["value"]
            shaped = pd.to_numeric(shaped, errors="coerce")
            if source_is_cumulative:
                shaped = cumulative_to_interval(
                    shaped,
                    interval_minutes=interval_minutes,
                    max_increment=max_increment,
                )
            on_grid = resample_to_grid(
                shaped,
                freq=f"{interval_minutes}min",
                method="sum" if source_is_cumulative else "mean",
            )
            shape_spikiness = _spikiness(on_grid)
            shape_daily_autocorr = daily_autocorrelation(on_grid, interval_minutes)
        except Exception as e:  # diagnostics must never break the report
            logger.debug("shape diagnostics failed for %s: %s", entity_id, e)

        warnings = []
        verdict = "ok"
        if recorder_age_min > interval_minutes * 4:
            warnings.append(
                f"Recorder is {recorder_age_min:.0f} min behind wall-clock "
                f"(expected ≤ {interval_minutes * 2} min)"
            )
            verdict = "warning"
        if coverage_pct is not None and coverage_pct < 70:
            warnings.append(
                f"Only {coverage_pct:.0f}% of the expected rows are present "
                f"({len(df)} / ~{expected_rows})"
            )
            verdict = "warning"
        if big_gap_count > 0:
            warnings.append(
                f"{big_gap_count} gap(s) of >{big_gap_threshold_min:.0f} min — "
                f"biggest is {biggest_gap_min / 60:.1f} h"
            )
            if biggest_gap_min > interval_minutes * 24:
                verdict = "alert"
        if nan_pct > 5:
            warnings.append(f"{nan_pct:.1f}% of rows have non-numeric values")
            verdict = "warning" if verdict == "ok" else verdict
        if max_zero_run > interval_minutes / 5 and max_zero_run > 10:
            warnings.append(
                f"Longest zero-value run is {max_zero_run} consecutive samples "
                f"(may be legitimate for solar / off-state sensors)"
            )

        return {
            "entity_id": entity_id,
            "verdict": verdict,
            "rows_total": int(len(df)),
            "rows_cache": cache_rows,
            "rows_fetched": ha_rows,
            "rows_expected": expected_rows,
            "coverage_pct": coverage_pct,
            "recorder_age_minutes": round(recorder_age_min, 1),
            "first_ts": df["ds"].min().isoformat(),
            "last_ts": last_ts.isoformat(),
            "biggest_gap_minutes": round(biggest_gap_min, 1),
            "big_gap_count": big_gap_count,
            "big_gap_threshold_minutes": big_gap_threshold_min,
            "nan_pct": nan_pct,
            "value_min": v_min,
            "value_max": v_max,
            "value_median": v_median,
            "value_std": v_std,
            "max_zero_run_samples": int(max_zero_run),
            # None when undeterminable (too short, or a constant series) —
            # the UI renders a dash rather than inventing a number.
            "spikiness": shape_spikiness,
            "daily_autocorr": shape_daily_autocorr,
            "max_increment_hits": max_inc_hits,
            "max_increment_config": max_increment,
            "warnings": warnings,
        }

    async def compute_data_report(self, exp_cfg) -> dict:
        """Pre-flight data sanity report for an experiment.

        Fetches the raw target history the same way the benchmark would
        (SQLite cache + HA delta fetch) and summarises it without
        running the full pipeline — so the user can spot recorder
        gaps, flatlines, max-increment hits, and missing-value rates
        BEFORE spending an hour on a benchmark.

        v2.35.0: also runs the same checks over every configured
        covariate entity so a broken covariate (gaps, wrong units,
        dead sensor) doesn't waste a benchmark either. The covariate
        verdicts are returned in a separate ``covariates`` list and
        rolled into the top-level verdict (a covariate alert escalates
        the experiment's verdict to "warning" — covariate failures are
        non-fatal because the benchmark can train without them, but
        worth flagging).
        """
        now = datetime.now(timezone.utc)
        start = now - timedelta(days=exp_cfg.days_history)

        # Target — same checks as before, just running through the helper.
        target = await self._analyse_entity_history(
            exp_cfg.target_entity, start, now,
            interval_minutes=exp_cfg.interval_minutes,
            max_increment=exp_cfg.max_increment,
            source_is_cumulative=exp_cfg.source_is_cumulative,
        )

        # Covariates — same helper, no max-increment / cumulative
        # semantics (those only apply to the target). Empty list when
        # the experiment has no covariates configured.
        covariate_reports = []
        for cov in (exp_cfg.covariates or []):
            try:
                entity_id = cov.entity
            except AttributeError:
                entity_id = cov.get("entity") if isinstance(cov, dict) else None
            if not entity_id:
                continue
            cov_report = await self._analyse_entity_history(
                entity_id, start, now,
                interval_minutes=exp_cfg.interval_minutes,
            )
            cov_report["role"] = getattr(cov, "role", None) or (
                cov.get("role") if isinstance(cov, dict) else None
            )
            covariate_reports.append(cov_report)

        # Roll covariate verdicts into the experiment-level verdict.
        # Target verdict still drives the headline; covariate issues
        # bump us to at least "warning" because the benchmark can
        # technically train without them, but a sensible user wants
        # to know.
        target_verdict = target.get("verdict", "no-data")
        rolled = target_verdict
        for cov in covariate_reports:
            cv = cov.get("verdict", "ok")
            if cv in ("alert", "no-data") and rolled == "ok":
                rolled = "warning"
            elif cv == "warning" and rolled == "ok":
                rolled = "warning"

        # Preserve the v2.34.x response shape: target fields are
        # promoted to the top level so the existing frontend renderer
        # keeps working unchanged. Per-entity fields live under
        # ``covariates`` and a top-level ``target`` mirror.
        if target_verdict == "no-data":
            return {
                "experiment": exp_cfg.name,
                "target_entity": exp_cfg.target_entity,
                "verdict": rolled if rolled != "ok" else "no-data",
                "ok": False,
                "rows_total": 0,
                "rows_cache": target.get("rows_cache", 0),
                "rows_fetched": target.get("rows_fetched", 0),
                "warnings": target.get("warnings", []),
                "covariates": covariate_reports,
                "target": target,
                "checked_at": now.isoformat(),
            }

        return {
            "experiment": exp_cfg.name,
            "target_entity": exp_cfg.target_entity,
            "verdict": rolled,
            "ok": rolled != "alert",
            "rows_total": target["rows_total"],
            "rows_cache": target["rows_cache"],
            "rows_fetched": target["rows_fetched"],
            "rows_expected": target["rows_expected"],
            "coverage_pct": target["coverage_pct"],
            "recorder_age_minutes": target["recorder_age_minutes"],
            "first_ts": target["first_ts"],
            "last_ts": target["last_ts"],
            "biggest_gap_minutes": target["biggest_gap_minutes"],
            "big_gap_count": target["big_gap_count"],
            "big_gap_threshold_minutes": target["big_gap_threshold_minutes"],
            "nan_pct": target["nan_pct"],
            "target_min": target["value_min"],
            "target_max": target["value_max"],
            "target_median": target["value_median"],
            "target_std": target["value_std"],
            "max_zero_run_samples": target["max_zero_run_samples"],
            # Shape diagnostics. This dict is an explicit allow-list, not a
            # spread of `target`, so anything added to _analyse_entity_history
            # has to be surfaced here as well or the UI never sees it — which
            # is exactly how these two shipped computed-but-invisible.
            "spikiness": target.get("spikiness"),
            "daily_autocorr": target.get("daily_autocorr"),
            "max_increment_hits": target["max_increment_hits"],
            "max_increment_config": target["max_increment_config"],
            "interval_minutes": exp_cfg.interval_minutes,
            "warnings": target["warnings"],
            "covariates": covariate_reports,
            "target": target,
            "checked_at": now.isoformat(),
        }

    def _retention_tables_for_experiment(self, exp) -> List[str]:
        """Every entity-keyed cache table this experiment reads or writes.

        Three roles, three namespaces — and note the field asymmetry the
        covariate loop already works around: ``CovariateCfg`` names its
        entity ``.entity`` while ``ExternalForecastCfg`` uses
        ``.entity_id``. Attribute-mode external forecasts are excluded:
        they log into ``external_forecast_log``, not an entity-keyed
        table, so they have no retention stake here.
        """
        from ml_forecast_lab.covariates import cov_cache_raw_key

        out: List[str] = []
        if not self.history_db:
            return out

        def _add(raw_key) -> None:
            try:
                out.append(self.history_db.safe_table_name(raw_key))
            except (ValueError, TypeError):
                # Unsanitisable name — it was never cached under that
                # name either, so it cannot be pruned and needs no entry.
                pass

        target = getattr(exp, "target_entity", None)
        if target:
            _add(target)

        for spec in (getattr(exp, "external_forecasts", None) or []):
            if (getattr(spec, "mode", "state") or "state") != "state":
                continue
            ent = getattr(spec, "entity_id", None)
            if ent:
                _add(ent)

        for cov in (getattr(exp, "covariates", None) or []):
            ent = getattr(cov, "entity", None)
            if ent:
                _add(cov_cache_raw_key(
                    ent, getattr(cov, "future_value_key", None),
                ))

        # v2.63.0: each load_subtract sensor's history, cached in the bare
        # entity table like a target's.
        for sub in (getattr(exp, "load_subtract", None) or []):
            ent = getattr(sub, "entity_id", None)
            if ent:
                _add(ent)

        # v2.55.0: the experiment's own net-actuals table.
        if getattr(exp, "load_subtract", None) and getattr(exp, "name", None):
            try:
                out.append(self.history_db.net_actuals_table(exp.name))
            except (ValueError, TypeError):
                pass

        return out

    def _retention_days_for_table(self, table: Optional[str]) -> int:
        """Days of history to keep in ``table``, across ALL experiments.

        SQLite cache tables are keyed by entity, not by experiment, so two
        experiments on the same sensor share one table. Pruning it at one
        experiment's ``max_age`` deletes rows the other is still training
        on — and because Home Assistant's recorder has its own, usually
        far shorter, purge window, those rows are unrecoverable. Retention
        is therefore the LARGEST ``max_age`` among every experiment
        referencing the entity behind ``table``, in any role: target,
        state-mode external forecast, covariate, or (v2.63.0)
        ``load_subtract`` sensor.

        Rebuilt from the live config on each call rather than cached:
        ``load_config`` rebinds a new ``AppConfig`` on a timer and on
        every Settings edit, so a map captured at construction would go
        stale the moment a user adds an experiment. The scan is a few
        dozen string operations.

        Table names are computed forwards, per reference, and folded with
        ``max`` — never parsed back into an entity. ``safe_table_name`` is
        not injective (``sensor.foo__bar`` with no value key and
        ``sensor.foo`` with value key ``bar`` both sanitise to
        ``cov_sensor_foo__bar``), so inverting a table name would be
        unsound; folding forwards means colliding references simply take
        the larger retention, which is the safe direction.

        ``max_age`` is unvalidated in ``config.py``, so a hand-edited 0 or
        negative value is reachable and would put the cut-off in the
        future and delete the entire table; clamp to >= 1.
        """
        if not table or not self.history_db:
            return _DEFAULT_CACHE_MAX_AGE_DAYS

        best: Optional[int] = None
        for exp in (getattr(self.config, "experiments", None) or []):
            try:
                age = int(
                    getattr(exp, "max_age", None) or _DEFAULT_CACHE_MAX_AGE_DAYS
                )
            except (TypeError, ValueError):
                age = _DEFAULT_CACHE_MAX_AGE_DAYS
            age = max(1, age)
            if table in self._retention_tables_for_experiment(exp):
                best = age if best is None else max(best, age)

        return best if best is not None else _DEFAULT_CACHE_MAX_AGE_DAYS

    async def _fetch_and_preprocess(
        self, exp_cfg, now: Optional[datetime] = None,
        covariate_transforms: Optional[dict] = None,
    ) -> Optional[pd.DataFrame]:
        """
        Fetch history and preprocess for an experiment.

        Returns DataFrame with DatetimeIndex and 'y' column containing the
        preprocessed target values, ready for feature engineering.

        ``now`` pins the wall clock the history window is anchored to.
        v2.52.2: replay bundles pass the captured instant so a replay asks
        for exactly the window the capture did; production leaves it unset.
        """
        from ml_forecast_lab.ha_interface import normalise_history
        from ml_forecast_lab.preprocessing import (
            cumulative_to_interval,
            resample_to_grid,
            clip_outliers,
            apply_log_transform,
            apply_load_subtract,
            LoadSubtractError,
            _describe_gap_spans,
        )

        # v2.58.0: every pipeline — benchmark, tuning, retrain, forecast —
        # starts here, so setting the calendar zone here puts the frames it
        # builds and the forecast rows that follow on the same calendar.
        set_calendar_timezone(getattr(self.config, "timezone", None))

        if now is None:
            now = datetime.now(timezone.utc)
        start = now - timedelta(days=exp_cfg.days_history)
        freq = f"{exp_cfg.interval_minutes}min"
        table_name = self.history_db.safe_table_name(exp_cfg.target_entity) if self.history_db else None

        # Initialise empty so the cache miss + full-fetch path is well-
        # defined. Without this `df` is only bound inside the cache-hit
        # branch below, and the `if len(df) > 0` check further down
        # raises UnboundLocalError when the cache is empty or all
        # cached rows fall outside `days_history` (e.g. on a first
        # benchmark, or when the user widens history). Regression from
        # the v2.33.1 database-flag removal cleanup.
        df = pd.DataFrame(columns=["ds", "value"])

        # --- Try SQLite cache first ---
        # v2.33.1: actuals caching is unconditional. The previous
        # `exp_cfg.database` gate was removed — the field was a footgun
        # (off → entire Forecast Accuracy view silently broken) and the
        # cost is negligible (~72 KB / experiment for a 30-day window,
        # bounded by the cleanup call below).
        # v2.63.0: the whole table, rows before the window included, for the
        # backfill check below.
        table_rows = df
        if self.history_db and table_name:
            # Offloaded: the DB lock may be held by a long analytics
            # read in a worker thread; waiting for it inline would
            # block the whole event loop (audit F9).
            cached_df = await asyncio.to_thread(
                self.history_db.get_history, table_name,
            )
            if not cached_df.empty:
                # Rename 'y' back to 'value' for consistency
                cached_df = cached_df.rename(columns={"y": "value"})
                table_rows = cached_df
                # Ensure tz-naive for comparison (SQLite stores naive, start is tz-aware)
                start_naive = start.replace(tzinfo=None)
                cached_df = cached_df[cached_df["ds"] >= start_naive]
                if len(cached_df) > 0:
                    df = cached_df
                    logger.info(
                        f"  Loaded {len(df)} cached records for {exp_cfg.target_entity}"
                    )

        # --- Fetch delta from HA API ---
        # v2.63.0: a cache that starts inside the window is backfilled once
        # per process, with the covariate cache's per-table bookkeeping. The
        # table is the entity's: other experiments on the sensor and
        # load_subtract sensors write it too, and a delta fetch only extends
        # it forwards, so a target read after either cached a shorter window
        # kept that window and only grew it by a day each day.
        # v2.63.0: coverage is judged on the whole table, rows before the
        # window start included. On the in-window rows alone, a target quiet
        # at its window start (a solar counter at night) was fetched whole
        # after every restart, and that frame gained HA's start-state row.
        resolver = getattr(self, "covariate_resolver", None)
        window_start = pd.Timestamp(start.replace(tzinfo=None))
        backfill = (
            len(df) > 0 and resolver is not None and table_name is not None
            and resolver.window_needs_backfill(
                table_name, table_rows, window_start, freq,
            )
        )
        full_window = len(df) == 0 or backfill

        def _delta_start():
            # Only fetch records newer than our latest cached record
            last_cached = df["ds"].max()
            # Ensure tz-aware for HA API
            if hasattr(last_cached, 'tzinfo') and last_cached.tzinfo is None:
                last_cached = last_cached.tz_localize("UTC")
            return last_cached

        if not full_window:
            fetch_start = _delta_start()
        else:
            fetch_start = start
            if backfill:
                logger.info(
                    f"  Cache for {exp_cfg.target_entity} starts inside the "
                    f"requested window — fetching the full window once to "
                    f"backfill, then resuming delta fetches."
                )

        try:
            raw_records = await self.ha_interface.get_history(
                exp_cfg.target_entity, fetch_start, now
            )
        except Exception as e:
            if not backfill:
                raise
            # v2.63.0: HA can fail a long request it would answer short.
            # Serve the cache plus the delta, as the covariate path serves
            # its cache; the horizon stays unrecorded, so the next fetch
            # tries the backfill again (rows HA's recorder purges meanwhile
            # would be lost for good if it waited for a restart).
            logger.warning(
                f"  Backfill of {exp_cfg.target_entity} failed ({e}); using "
                f"the {len(df)} cached records and fetching only newer ones. "
                f"The full window is tried again on the next fetch."
            )
            full_window = False
            fetch_start = _delta_start()
            raw_records = await self.ha_interface.get_history(
                exp_cfg.target_entity, fetch_start, now
            )
        # Recorded only once HA has answered, as on the covariate path.
        if full_window and resolver is not None and table_name is not None:
            resolver.note_window_fetched(table_name, window_start)
        new_df = normalise_history(raw_records)

        # Normalise all timestamps to tz-naive UTC for consistency
        if not new_df.empty and hasattr(new_df["ds"].dtype, "tz") and new_df["ds"].dt.tz is not None:
            new_df["ds"] = new_df["ds"].dt.tz_localize(None)

        if not new_df.empty:
            if len(df) > 0:
                # Merge: append new records, deduplicate by timestamp
                df = pd.concat([df, new_df], ignore_index=True)
                df = df.drop_duplicates(subset=["ds"], keep="last").sort_values("ds").reset_index(drop=True)
                logger.info(
                    f"  Fetched {len(new_df)} new records from HA API "
                    f"(total: {len(df)})"
                )
            else:
                df = new_df
                logger.info(
                    f"  Fetched {len(df)} records for {exp_cfg.target_entity} "
                    f"({exp_cfg.days_history} days, {start.strftime('%d %b')} to {now.strftime('%d %b %H:%M')})"
                )

        if df.empty:
            raise ValueError(
                f"No history data for {exp_cfg.target_entity}"
            )

        # --- Store in SQLite cache ---
        # v2.33.1: unconditional — the `exp_cfg.database` gate was
        # removed (see the matching comment on the cache-read above).
        if self.history_db and table_name:
            inserted = await asyncio.to_thread(
                self.history_db.store_history, table_name, df,
            )
            if inserted > 0:
                logger.info(f"  Cached {inserted} new records in SQLite")

            # Cleanup old records beyond the retention this table needs.
            # NOT `exp_cfg.max_age`: the table is keyed by the target
            # entity, so a second experiment on the same sensor with a
            # longer max_age would silently have its history deleted here.
            oldest = now - timedelta(
                days=self._retention_days_for_table(table_name),
            )
            await asyncio.to_thread(
                self.history_db.cleanup, table_name, oldest,
            )

        # --- Carry-forward when recorder has gone quiet -------------------
        # HA's recorder dedups identical state writes, so a sensor whose
        # value doesn't change for hours leaves no new history rows even
        # though the entity is alive and reporting. Without this guard,
        # `last_ts = df["ds"].max()` falls hours behind wall-clock and the
        # downstream forecast horizon (`ds_future = last_ts + i*interval`)
        # publishes timestamps in the past — the holiday/empty-tank case
        # for a `cumulative` + `reset_daily` daily counter is the canonical
        # trigger. Synthesise samples from `last_ts + interval` up to
        # `now`, all carrying the live state, so the grid reaches `now`.
        # v2.63.0: the forecast is anchored at the grid's end, not at the
        # last measured label (`_forecast_anchor`), so it starts at `now`
        # even when those intervals are masked as unmeasured below; its
        # lag features then read them imputed and flagged.
        # Synthetics are NOT persisted — they're regenerated from the
        # live state each cycle so a real source resumption immediately
        # supersedes them. v2.63.0: carried past local midnight, a
        # reset_daily counter's nonzero reading is yesterday's total; when
        # the counter changes throughout the day and soon after midnight,
        # the intervals from its last change are masked further down.
        # v2.63.0: the recorder's own rows, before any carry-forward
        # synthetics, for the stuck-daily-counter check below.
        recorder_rows = df
        guard_live_val: Optional[float] = None
        recorder_last_ts = pd.Timestamp(df["ds"].max())
        if recorder_last_ts.tzinfo is not None:
            recorder_last_ts = recorder_last_ts.tz_convert(None)
        now_naive = pd.Timestamp(
            now.replace(tzinfo=None) if now.tzinfo is not None else now
        )
        state_age = now_naive - recorder_last_ts
        stale_threshold = pd.Timedelta(minutes=exp_cfg.interval_minutes * 2)
        if state_age > stale_threshold:
            try:
                live_raw = await self.ha_interface.get_state(
                    exp_cfg.target_entity, default=None,
                )
            except Exception as e:
                live_raw = None
                logger.debug(
                    f"  Carry-forward: get_state failed for "
                    f"{exp_cfg.target_entity}: {e}"
                )
            live_val: Optional[float] = None
            if live_raw not in (None, "", "unknown", "unavailable"):
                try:
                    live_val = float(live_raw)
                except (TypeError, ValueError):
                    live_val = None

            guard_live_val = live_val
            if live_val is not None:
                synth_start = recorder_last_ts + pd.Timedelta(
                    minutes=exp_cfg.interval_minutes
                )
                synth_index = pd.date_range(
                    start=synth_start,
                    end=now_naive,
                    freq=f"{exp_cfg.interval_minutes}min",
                )
                if len(synth_index) > 0:
                    synth_df = pd.DataFrame({
                        "ds": synth_index,
                        "value": float(live_val),
                    })
                    df = pd.concat([df, synth_df], ignore_index=True)
                    age_secs = state_age.total_seconds()
                    age_str = (
                        f"{age_secs / 60:.0f}m"
                        if age_secs < 7200
                        else f"{age_secs / 3600:.1f}h"
                    )
                    logger.warning(
                        f"  ⚠ {exp_cfg.target_entity} recorder gap "
                        f"{age_str} (last={recorder_last_ts}, now="
                        f"{now_naive.strftime('%H:%M')}) — carried forward "
                        f"live value {live_val} for {len(synth_index)} "
                        f"synthetic ticks (not persisted to cache)"
                    )

        # --- Stuck daily counter (v2.63.0) --------------------------------
        # A reset_daily counter that changes throughout the day and normally
        # soon after local midnight, and has held a nonzero reading past
        # one, has stopped reporting: the carried (or recorded-gap)
        # intervals from its last change are not zero use. They are masked
        # as unmeasured after resampling, the recovery reading's bin with
        # them. Counters that change only with use are not judged and are
        # left as they were. The flag is replaced only by a fetch that gets
        # this far; a failed one leaves it, and the seed re-checks it
        # against the live state.
        self._stuck_daily_counter.pop(exp_cfg.name, None)
        stuck = None
        if exp_cfg.source_is_cumulative and exp_cfg.reset_daily:
            from ml_forecast_lab.preprocessing import find_stuck_daily_counter
            try:
                stuck = find_stuck_daily_counter(
                    recorder_rows["ds"], recorder_rows["value"],
                    self._local_tz(), exp_cfg.interval_minutes, now_naive,
                    live_value=guard_live_val,
                )
            except Exception as e:
                logger.debug(
                    f"  Stuck daily counter check skipped for "
                    f"{exp_cfg.target_entity}: {e}"
                )
                stuck = None

        # --- Set DatetimeIndex ---
        df = df.set_index("ds").sort_index()
        series = df["value"]

        # --- Cumulative to interval ---
        if exp_cfg.source_is_cumulative:
            series = cumulative_to_interval(
                series,
                interval_minutes=exp_cfg.interval_minutes,
                reset_daily=exp_cfg.reset_daily,
                max_increment=exp_cfg.max_increment,
            )

        # --- Resample to regular grid ---
        resample_method = "sum" if exp_cfg.source_is_cumulative else "mean"
        # v2.64.0: the accuracy grid of this sensor applies the same limit
        # to a silence as the label built here.
        if self.history_db and table_name:
            self.history_db.set_actuals_gap_limit(
                table_name, exp_cfg.gap_max_minutes,
            )
        series = resample_to_grid(
            series, freq=freq, method=resample_method,
            gap_handling=exp_cfg.gap_handling,
            gap_max_minutes=exp_cfg.gap_max_minutes,
        )

        # v2.63.0: today's use so far, for the cumulative seed under
        # load_subtract, comes from the series before masking (see below).
        unmasked_series = None
        if stuck is not None and stuck.spans:
            from ml_forecast_lab.preprocessing import mask_stuck_spans
            unmasked_series = series
            series, masked = mask_stuck_spans(series, stuck.spans, freq)
            if stuck.open_since is not None:
                self._stuck_daily_counter[exp_cfg.name] = {
                    "since": stuck.open_since,
                    "value": stuck.held_value,
                    "midnight": stuck.open_midnight,
                }
            self._log_stuck_daily_counter(exp_cfg, stuck, masked)

        # --- Load subtract (optional) ---
        #
        # Runs BEFORE clip_outliers so that outlier bounds are computed on the
        # adjusted (baseline) signal rather than on the raw signal which may
        # contain subtractable spikes (EV charging, solar-divert dumps). If
        # clipping ran first, those spikes would elevate the 99.5-percentile
        # bound and mute real baseline peaks after subtraction.
        if getattr(exp_cfg, "load_subtract", None):
            subtract_incomplete: set = set()
            try:
                subtract_inputs = await self._prepare_load_subtract_inputs(
                    exp_cfg, start, now, freq, incomplete=subtract_incomplete,
                )
            except Exception as e:
                logger.error(
                    f"  ✗ load_subtract fetch failed for {exp_cfg.name}: {e}"
                )
                subtract_inputs = []

            if subtract_inputs:
                try:
                    grid_index = series.index
                    series, sub_audit = apply_load_subtract(
                        series, subtract_inputs,
                        carry_deficit_days=(
                            self._local_dates(grid_index)
                            if exp_cfg.source_is_cumulative else None
                        ),
                    )
                    # `on_missing: drop` deletes rows outright. Put them
                    # back as NaN so the grid stays unbroken: a hole here
                    # reaches build_features and makes `target.shift(48)`
                    # mean "48 surviving rows back" again — and, because a
                    # deleted row carries no NaN, nothing downstream could
                    # even tell that it happened. As NaN it is an ordinary
                    # unmeasured label: warned about, excluded from
                    # supervision, never imputed.
                    if len(series) < len(grid_index):
                        dropped = len(grid_index) - len(series)
                        series = series.reindex(grid_index)
                        logger.info(
                            f"  load_subtract dropped {dropped} row(s); "
                            f"restored as unmeasured so the grid stays "
                            f"contiguous for feature construction."
                        )
                    self._log_load_subtract_audit(exp_cfg, sub_audit)
                    # v2.63.0: with a stuck stretch masked, the recovery bin
                    # is masked too, so summing today's masked net bins
                    # leaves out everything the target counted while it was
                    # not reporting (4.2 kWh against a true 16.8 in the
                    # pinning test). Subtracting from the unmasked series
                    # instead lets the deficit carry net the subtracted use
                    # out of the recovery reading, which carries the day's
                    # count so far: the day's total is right even though no
                    # single bin of the stretch is. While the stretch is
                    # still open, both give the same figure (nothing since
                    # the stall), so the seed is unchanged then. Labels and
                    # the net-actuals table keep the masked series.
                    # v2.63.0 final review: quiet, because its below-zero and
                    # unmeasured-day lines describe the unmasked series: on
                    # every fetch it named a stall's day "unmeasured" that
                    # the labels and the net-actuals table keep measured.
                    today_net = None
                    if unmasked_series is not None and exp_cfg.source_is_cumulative:
                        try:
                            today_net, _ = apply_load_subtract(
                                unmasked_series, subtract_inputs,
                                carry_deficit_days=self._local_dates(
                                    unmasked_series.index
                                ),
                                quiet=True,
                            )
                        except Exception as e:
                            logger.debug(
                                f"  {exp_cfg.name}: today's net use from the "
                                f"unmasked series failed ({e}); seeding from "
                                f"the measured bins only"
                            )
                            today_net = None
                    # v2.55.0: scoring, bands and the cumulative seed use
                    # this series too. Non-fatal: a failed write leaves the
                    # previous actuals in place and the forecast unaffected.
                    try:
                        await self._record_net_actuals(
                            exp_cfg, series, now, sub_audit,
                            incomplete=subtract_incomplete,
                            today_net=today_net,
                        )
                    except Exception as e:
                        logger.warning(
                            f"  Could not record actuals after load_subtract "
                            f"for {exp_cfg.name}: {e}"
                        )
                except LoadSubtractError as e:
                    # Fail-fast guard fired — do NOT silently proceed with a
                    # broken subtract. Surface the error to the caller so the
                    # experiment run aborts and the user sees the diagnostic.
                    logger.error(
                        f"  ✗ load_subtract robustness check failed for "
                        f"{exp_cfg.name}: {e}"
                    )
                    raise

        # --- Clip outliers ---
        series = clip_outliers(
            series,
            quantile=exp_cfg.outlier_quantile,
            positive_only=exp_cfg.source_is_cumulative,
            method=exp_cfg.outlier_method,
            lower_bound=exp_cfg.outlier_lower,
        )

        # --- Optional log transform ---
        if exp_cfg.log_transform:
            # Pin the transform to log1p (shift=1). apply_log_transform
            # derives shift=|min|+1 for signed series, but every
            # inversion site in the pipeline is a hard-coded
            # np.expm1 (shift=1) — a signed target would be inverted
            # with the wrong shift and publish systematically-offset
            # values (audit F6). log_transform is meant for
            # non-negative magnitudes; clip and warn rather than
            # silently publish garbage.
            _n_neg = int((series.dropna() < 0).sum())
            if _n_neg > 0:
                logger.warning(
                    f"  {exp_cfg.name}: log_transform=true but the "
                    f"target has {_n_neg} negative value(s). "
                    f"log_transform assumes a non-negative magnitude "
                    f"(energy, power, demand); negatives are clipped "
                    f"to 0 before the transform. For signed targets "
                    f"(net grid flow, temperature deltas) disable "
                    f"log_transform."
                )
                series = series.clip(lower=0.0)
            series = apply_log_transform(series, shift=1.0)

        # --- Build DataFrame ---
        result = pd.DataFrame({"y": series}, index=series.index)

        # --- Fetch covariates ---
        # `cov_stats` accumulates one row per covariate so the end-of-fetch
        # manifest log can report role, coverage, staleness, and target
        # correlation together instead of scattered across per-covariate
        # INFO lines. Keeps the `[SOLAR]` physics features and fetch
        # failures in the same manifest so "why did my forecast skip this
        # cycle?" is answerable from one block.
        cov_stats: list[dict] = []
        if exp_cfg.covariates and self.covariate_resolver:
            logger.info(f"  Fetching {len(exp_cfg.covariates)} covariate(s)...")
            for cov_cfg in exp_cfg.covariates:
                try:
                    # Per-entity-per-key column naming: same entity
                    # configured multiple times (e.g. cloud_coverage +
                    # temperature from one weather entity) gets disambiguated
                    # via the value_key suffix in _cov_column_name.
                    canonical_name = _cov_column_name(
                        cov_cfg, all_covs=exp_cfg.covariates,
                    )
                    # Build dict for CovariateResolver (expects entity_id, not entity)
                    # ``future_value_key`` plumbed through so the
                    # attribute-history path (v2.38.4) can fire for
                    # weather.* entities: their .state is categorical
                    # but the per-metric numeric values live in
                    # .attributes, and value_key tells the resolver
                    # which attribute to extract.
                    cov_dict = {
                        "entity_id": cov_cfg.entity,
                        "name": canonical_name,
                        "binary": cov_cfg.is_binary,
                        "future_value_key": getattr(
                            cov_cfg, "future_value_key", None,
                        ),
                    }
                    # v2.57.0: history from the forecast as issued.
                    if getattr(cov_cfg, "history_source", "sensor") == "stored_forecast":
                        cov_dict.update(_cov_future_dict(cov_cfg, canonical_name))

                    cov_series = await self.covariate_resolver.fetch_history(
                        cov_dict, start, now, freq
                    )

                    if cov_series.empty:
                        logger.warning(f"    No data for covariate {cov_cfg.entity}, skipping")
                        # Record it. No column is added to `result` —
                        # that behaviour is unchanged — but the manifest
                        # has to be able to report 0%, or the very worst
                        # coverage case is the one case it cannot show.
                        cov_stats.append({
                            "entity": cov_cfg.entity,
                            "name": canonical_name,
                            "role": cov_cfg.role,
                            "raw_count": 0,
                            "aligned_count": 0,
                            "observed_count": 0,
                            "filled_count": len(result.index),
                            "grid_points": len(result.index),
                            "last_ts": None,
                            "no_history": True,
                            "ok": True,
                        })
                        continue

                    # Apply scaling factor if configured
                    if cov_cfg.scale is not None:
                        cov_series = cov_series * cov_cfg.scale

                    # Apply transform if configured. v2.54.0: a complete
                    # record in ``covariate_transforms`` (pinned from the
                    # model cache) is applied as recorded, whatever the YAML
                    # now says; otherwise the transform is derived from this
                    # window and its record written back for the caller.
                    _rec = (covariate_transforms or {}).get(canonical_name)
                    if _rec is not None and _transform_record_complete(_rec):
                        cov_series = _apply_covariate_transform(cov_series, _rec)
                        if _transform_label(_rec.get("transform")) != _transform_label(cov_cfg.transform):
                            logger.info(
                                f"    {cov_cfg.entity}: forecasting with the "
                                f"transform the model was trained with "
                                f"({_transform_display(_rec.get('transform'))}); "
                                f"the configured transform "
                                f"({_transform_display(cov_cfg.transform)}) "
                                f"takes effect at the next retrain."
                            )
                    else:
                        _t = _rec["transform"] if _rec is not None else cov_cfg.transform
                        if _t is not None:
                            from ml_forecast_lab.preprocessing import apply_transform
                            cov_series = apply_transform(cov_series, _t)
                        if covariate_transforms is not None:
                            covariate_transforms[canonical_name] = (
                                _covariate_transform_record(cov_series, _t)
                            )
                    _tx_desc = _describe_transform(cov_series)

                    # Align to target index and merge.
                    #
                    # The alignment holds each observation only for as long
                    # as it is authoritative (the entity's own cadence) and
                    # leaves the rest NaN. A covariate gap still never
                    # deletes a training row — the NaN is masked, flagged
                    # and causally imputed downstream — but the model is now
                    # told which rows were measured instead of being handed
                    # a value invented by an unbounded ffill/bfill.
                    #
                    # `observed_count` is read off the same aligned series,
                    # so the manifest's coverage number and the mask the
                    # model actually sees can never disagree.
                    cov_name = cov_dict["name"]
                    grid_points = len(result.index)
                    cov_aligned = _align_covariate_to_grid(
                        cov_series, result.index, exp_cfg.interval_minutes,
                    )
                    observed_count = int(cov_aligned.notna().sum())
                    filled_count = grid_points - observed_count
                    result[cov_name] = cov_aligned

                    valid_count = observed_count
                    cov_pct = (
                        100.0 * observed_count / grid_points
                        if grid_points else 0.0
                    )
                    logger.info(
                        f"    ✓ {cov_cfg.entity} → '{cov_name}': "
                        f"{len(cov_series)} resampled → "
                        f"{observed_count}/{grid_points} observed "
                        f"({cov_pct:.1f}%), {filled_count} masked"
                        f"{f', scaled ×{cov_cfg.scale}' if cov_cfg.scale else ''}"
                        f"{f', {_tx_desc}' if _tx_desc else ''}"
                    )
                    cov_stats.append({
                        "entity": cov_cfg.entity,
                        "name": cov_name,
                        "role": cov_cfg.role,
                        "raw_count": len(cov_series),
                        "aligned_count": int(valid_count),
                        "observed_count": int(observed_count),
                        "filled_count": int(filled_count),
                        "grid_points": int(grid_points),
                        "last_ts": (
                            cov_series.index[-1]
                            if len(cov_series) else None
                        ),
                        "ok": True,
                    })

                except Exception as e:
                    logger.warning(f"    ✗ Failed to fetch {cov_cfg.entity}: {e}")
                    cov_stats.append({
                        "entity": cov_cfg.entity,
                        "name": _cov_column_name(cov_cfg, all_covs=exp_cfg.covariates),
                        "role": cov_cfg.role,
                        "ok": False,
                        "error": str(e),
                    })

        # --- Compute deterministic solar physics features ---
        if (
            getattr(exp_cfg, "include_sun_elevation", False)
            or getattr(exp_cfg, "include_clear_sky_irradiance", False)
        ):
            loc = await self._get_site_location()
            if loc is not None:
                lat, lon = loc
                try:
                    from ml_forecast_lab.solar_physics import compute_solar_features
                    solar_df = compute_solar_features(
                        result.index,
                        latitude=lat,
                        longitude=lon,
                        include_elevation=exp_cfg.include_sun_elevation,
                        include_clear_sky=exp_cfg.include_clear_sky_irradiance,
                    )
                    for col in solar_df.columns:
                        result[col] = solar_df[col].values
                        cov_stats.append({
                            "entity": col,
                            "name": col,
                            "role": "physics",
                            "raw_count": len(solar_df),
                            "aligned_count": int(result[col].notna().sum()),
                            # Computed from the grid itself, so every
                            # point is observed by construction.
                            "observed_count": len(result.index),
                            "filled_count": 0,
                            "grid_points": len(result.index),
                            "last_ts": None,
                            "ok": True,
                        })
                    if len(solar_df.columns) > 0:
                        logger.info(
                            f"  ✓ Added solar physics features: {list(solar_df.columns)}"
                        )
                except Exception as e:
                    logger.warning(f"  ✗ Solar physics computation failed: {e}")
            else:
                logger.warning(
                    "  Solar physics requested but site location unavailable"
                )

        # --- Idle-value fill (solar night / declared idle) --------------
        # See _apply_idle_value_fill docstring for the full rationale.
        # Short version: HA's delta-storage recorder + the default
        # 90-min ``gap_handling='interpolate'`` cap drops every
        # idle / overnight row from training data for any sensor that
        # goes constant-or-unavailable for >90 min. The fill restores
        # those rows with the physically correct value (0 for solar
        # night by default; user-declared idle_value for non-solar
        # non-negative targets like EV chargers).
        y_nan_before = int(result["y"].isna().sum()) if "y" in result.columns else 0
        n_filled = _apply_idle_value_fill(result, exp_cfg)
        if n_filled > 0:
            remaining_nan = y_nan_before - n_filled
            idle_value = getattr(exp_cfg, "idle_value", None)
            has_physics = (
                "clear_sky_ghi" in result.columns
                or "sun_elevation" in result.columns
            )
            if has_physics:
                fv = idle_value if idle_value is not None else 0.0
                label = f"sun below horizon → {fv}"
            else:
                label = f"all idle NaN → {idle_value}"
            logger.info(
                f"  Idle fill: {n_filled} NaN rows "
                f"({label}) for {exp_cfg.name} "
                f"[{remaining_nan} non-idle NaN remain for dropna]"
            )

        # --- Empty-column guard (v2.38.3) --------------------------------
        # A covariate whose entire column is NaN (every aligned value
        # parsed as non-numeric) would, on the next line, drag every
        # single row into the dropna and leave 0 samples for training
        # ("⚠ No samples remaining after preprocessing — Skipping this
        # cycle"). Most common cause: a `weather.*` entity configured
        # as `role: future` whose state is a categorical string
        # ("partlycloudy") — fetch_history returns no numeric values.
        # Drop these columns before dropna so one bad covariate can't
        # kill the experiment; the future-block at inference will still
        # receive forecast values via the service API path so the model
        # still gets the signal where it matters most.
        if exp_cfg.covariates and self.covariate_resolver:
            # Track every role assigned to each canonical column name —
            # two covariates of the same entity may share a column name
            # (one role=lagged, one role=future). The drop-vs-zero-fill
            # decision must consider all of them: drop only when every
            # role for that column would discard it, otherwise zero-fill
            # so the future-side channel still gets values at inference.
            cov_roles_by_name: Dict[str, set] = {}
            cov_tx_by_name: Dict[str, Optional[str]] = {}
            for c in exp_cfg.covariates:
                col_name = _cov_column_name(c, all_covs=exp_cfg.covariates)
                cov_roles_by_name.setdefault(col_name, set()).add(
                    getattr(c, 'role', 'lagged')
                )
                cov_tx_by_name[col_name] = c.transform
            empty_cols = [
                c for c in result.columns
                if c != 'y' and result[c].notna().sum() == 0
            ]
            # cov_stats is already built at this point, so an entry can
            # name a column that is about to be dropped or zero-filled.
            # Stamp the outcome so the manifest reports the column's
            # actual fate rather than describing one that no longer exists.
            stats_by_name = {
                cs.get("name"): cs for cs in cov_stats if cs.get("ok")
            }
            for col in empty_cols:
                roles = cov_roles_by_name.get(col, {'lagged'})
                has_future = bool(roles & {'future', 'both'})
                role_label = '|'.join(sorted(roles))
                if has_future:
                    # Future-role columns will receive real values at
                    # inference via the forecast/service path, so the column
                    # has to survive even with no history behind it. Left
                    # masked rather than zero-filled: the missingness step
                    # settles it on 0.0 all the same, but raises the
                    # column's indicator for every row, so the model is told
                    # the past channel is fabricated instead of reading a
                    # physically meaningful zero as a measurement.
                    if col in stats_by_name:
                        stats_by_name[col]["fate"] = "masked (no history)"
                    # v2.54.0: a log/box_cox offset is fixed from history;
                    # with none, the forecast values cannot be put on the
                    # model's scale and are not used.
                    _rec = (covariate_transforms or {}).get(col) or {
                        "transform": cov_tx_by_name.get(col),
                    }
                    if _transform_record_complete(_rec):
                        _future_note = (
                            "Future values still come from the forecast "
                            "attribute / service API at inference."
                        )
                    else:
                        _future_note = (
                            f"Its forecast values are not used either: its "
                            f"{_transform_display(_rec.get('transform'))} "
                            f"offset needs numeric history to be fixed. Set "
                            f"future_value_key if the state is not numeric."
                        )
                    logger.warning(
                        "  Covariate '%s' (role=%s) had 0%% "
                        "historical coverage — filling past with 0 so "
                        "the experiment isn't killed. %s For richer past "
                        "signal on weather.* entities, add the per-"
                        "metric sensor.* sibling entity as a separate "
                        "role:lagged covariate.", col, role_label, _future_note,
                    )
                else:
                    # Lagged-only column with 0% coverage adds nothing.
                    # Drop it entirely so the dropna doesn't eat rows.
                    result = result.drop(columns=[col])
                    if col in stats_by_name:
                        stats_by_name[col]["fate"] = "dropped"
                    logger.warning(
                        "  Covariate '%s' (role=%s) had 0%% "
                        "historical coverage — dropping the column "
                        "entirely. Likely cause: entity reports a "
                        "non-numeric state, or the recorder has no "
                        "matching rows in the requested window.",
                        col, role_label,
                    )

        # --- Covariate manifest -------------------------------------------
        # Summarise every covariate's contribution BEFORE dropna so the
        # user can see, in one log block per retrain/forecast cycle:
        #   role, coverage %, staleness, target correlation, and the
        #   dropna culprit (which column's NaNs deleted the most rows).
        # The "future path routed to <model>" confirmation lives in the
        # backends themselves — this block only covers the covariate
        # assembly that happens here in `_fetch_and_preprocess`.
        grid_rows = len(result)
        masked_counts = {
            col: int(result[col].isna().sum())
            for col in result.columns if col != "y"
        }

        # No dropna here. The frame is handed on as a complete grid, gaps
        # and all, so that `build_features` sees an unbroken index and
        # `target.shift(k)` is a true time offset rather than "k surviving
        # rows back". Deleting rows first is what let a six-hour outage
        # silently redefine y_lag_48 from "24 hours ago" to "24 hours plus
        # the gap ago" — for every experiment, whether or not it had a
        # covariate. Row selection now happens once, downstream, in
        # `_supervised_frame`.
        label_missing = result["y"].isna()
        supervised_rows = int((~label_missing).sum())

        self._log_covariate_manifest(
            exp_cfg=exp_cfg,
            cov_stats=cov_stats,
            result=result,
            now=now,
            grid_rows=grid_rows,
            supervised_rows=supervised_rows,
            masked_counts=masked_counts,
        )

        # A holed target is a broken experiment, whereas a holed covariate
        # is merely a weak one — so this is a WARNING naming the outage,
        # while covariate gaps are a manifest row.
        if supervised_rows < grid_rows:
            spans = _describe_gap_spans(result.index, label_missing.to_numpy())
            detail = "; ".join(
                f"{s.strftime('%d %b %H:%M')}→{e.strftime('%d %b %H:%M')} "
                f"({n} rows)"
                for s, e, n in spans
            )
            logger.warning(
                f"  ⚠ {exp_cfg.name}: target has "
                f"{grid_rows - supervised_rows} unmeasured row(s) of "
                f"{grid_rows} — those rows cannot be supervised samples and "
                f"their labels are never imputed. Longest gap(s): {detail}"
            )

        if supervised_rows == 0:
            logger.warning(
                f"  ⚠ No measured target rows for {exp_cfg.name} — the "
                f"sensor reported nothing usable in the requested window "
                f"(need ≥{exp_cfg.days_history} day(s)). Skipping this cycle."
            )
            return None

        # Rich data summary
        y = result["y"]
        logger.info(
            f"  Preprocessed: {supervised_rows} measured target rows "
            f"across {grid_rows} grid points at {freq} intervals"
        )
        logger.info(
            f"  Data range: {result.index[0].strftime('%d %b %H:%M')} → "
            f"{result.index[-1].strftime('%d %b %H:%M')}"
        )
        logger.info(
            f"  Target stats: mean={y.mean():.3f}, std={y.std():.3f}, "
            f"min={y.min():.3f}, max={y.max():.3f}, "
            f"zeros={int((y == 0).sum())}/{supervised_rows}"
        )
        if exp_cfg.source_is_cumulative:
            logger.info(
                f"  Cumulative→interval conversion: reset_daily={exp_cfg.reset_daily}, "
                f"max_increment={exp_cfg.max_increment}"
            )

        return result

    def _log_covariate_manifest(
        self,
        exp_cfg,
        cov_stats: list[dict],
        result: pd.DataFrame,
        now: datetime,
        grid_rows: int,
        supervised_rows: int,
        masked_counts: dict,
    ) -> None:
        """Emit a single log block summarising every covariate's state.

        One row per covariate: traffic-light status, role, coverage %,
        staleness, and Pearson correlation with the target. A final
        `supervised` line reports how many grid rows carry a measured
        label — the rows that can be training samples at all — and names
        the covariate holding the most masked cells, which is the single
        most useful field when a covariate is contributing less than it
        appears to.

        Covariate gaps no longer delete rows; they are masked, flagged and
        imputed. So the two numbers answer different questions now: rows
        are lost only to the target, and a covariate's masked count tells
        you how much of that column the model was told to discount.

        Staleness threshold is `interval_minutes × 4` (four missed ticks),
        matching the "sensor stopped updating" heuristic used elsewhere.
        Correlation magnitude cutoffs: |r|<0.05 noise, |r|<0.10 weak.
        """
        if not cov_stats and grid_rows == supervised_rows:
            return

        stale_threshold = pd.Timedelta(minutes=exp_cfg.interval_minutes * 4)
        now_naive = (
            now.replace(tzinfo=None) if now.tzinfo is not None else now
        )

        configured = len(exp_cfg.covariates or [])
        # Count physics rows rather than inferring them by subtraction:
        # failed covariates also occupy a cov_stats row, so the old
        # `len(cov_stats) - configured` reported them as physics features.
        n_physics = sum(1 for cs in cov_stats if cs.get("role") == "physics")
        header = (
            f"Covariate manifest for {exp_cfg.name} "
            f"({configured} configured"
            f"{f', +{n_physics} physics' if n_physics else ''}):"
        )
        lines = [header]

        for cs in cov_stats:
            if not cs.get("ok", False):
                lines.append(
                    f"  ✗ {cs['entity']} [{cs['role']}] — fetch failed: "
                    f"{cs.get('error', '?')}"
                )
                continue

            name = cs["name"]
            role = cs["role"]
            flags = []

            # Coverage: real observations vs grid points over the training
            # window, measured BEFORE the ffill/bfill in
            # `_fetch_and_preprocess`. The old reading counted non-NaN
            # AFTER that fill, against the rows that survived dropna —
            # rows that are non-NaN by construction — so it read ~100% for
            # everything, including a covariate with ten days of history
            # against a two-year window (~1.4% real).
            grid_points = int(cs.get("grid_points") or 0)
            observed = cs.get("observed_count")
            filled = cs.get("filled_count")

            if observed is not None and grid_points > 0:
                coverage_pct = 100.0 * int(observed) / grid_points
                cov_str = (
                    f"obs={int(observed)}/{grid_points} "
                    f"({coverage_pct:.1f}%)"
                )
                if filled:
                    cov_str += f"  masked={int(filled)}"
            else:
                # Entry without the coverage keys — keep a line rather
                # than crash.
                aligned = cs.get("aligned_count", 0)
                coverage_pct = (
                    100.0 * aligned / grid_rows
                    if grid_rows else 0.0
                )
                cov_str = f"cov~{coverage_pct:.1f}% (aligned)"

            if cs.get("no_history"):
                flags.append("no history returned")
            fate = cs.get("fate")
            if fate:
                flags.append(f"column {fate}")

            if coverage_pct < COV_COVERAGE_ALERT_PCT:
                level = "alert"
                flags.append(
                    f"coverage {coverage_pct:.1f}% "
                    f"< {COV_COVERAGE_ALERT_PCT:.0f}% — the rest is "
                    f"masked and imputed, not measured"
                )
            elif coverage_pct < COV_COVERAGE_WARN_PCT:
                level = "warn"
                flags.append(
                    f"coverage {coverage_pct:.1f}% "
                    f"< {COV_COVERAGE_WARN_PCT:.0f}%"
                )
            else:
                level = "ok"

            # Staleness: age of the most recent raw value.
            stale_str = ""
            last_ts = cs.get("last_ts")
            if last_ts is not None:
                last_ts_naive = (
                    last_ts.tz_convert(None)
                    if getattr(last_ts, "tzinfo", None) is not None
                    else last_ts
                )
                age = now_naive - pd.Timestamp(last_ts_naive)
                if age.total_seconds() > 0:
                    age_min = age.total_seconds() / 60
                    if age_min < 120:
                        stale_str = f"stale={int(age_min)}m"
                    else:
                        stale_str = f"stale={age_min/60:.1f}h"
                    if age > stale_threshold:
                        flags.append("stale>interval×4")

            # Correlation with the target, over the rows where both are
            # actually measured. `Series.corr` drops pairwise-NaN, and the
            # frame now carries NaN wherever a covariate was not observed,
            # so this is a correlation on data rather than on data plus its
            # own forward-fill — which is what made a barely-reporting
            # covariate look correlated with whatever its held value
            # happened to sit beside.
            corr_str = ""
            if name in result.columns and supervised_rows > 1:
                col = result[name]
                if col.std() > 1e-12 and result["y"].std() > 1e-12:
                    r = float(col.corr(result["y"]))
                    corr_str = f"corr={r:+.2f}"
                    if abs(r) < 0.05:
                        flags.append("|corr|<0.05 noise")
                else:
                    corr_str = "corr=const"

            parts = [cov_str]
            if stale_str:
                parts.append(stale_str)
            if corr_str:
                parts.append(corr_str)
            flag_str = f"  ← {', '.join(flags)}" if flags else ""
            if level == "alert":
                marker = "⛔"
            elif flags:
                marker = "⚠"
            else:
                marker = "✓"
            lines.append(
                f"  {marker} {cs['entity']} [{role}]  "
                f"{'  '.join(parts)}{flag_str}"
            )

        # Supervised rows, and the most-masked covariate. Rows are lost
        # only to the target: a row with no measured label cannot be a
        # training sample and its label is never invented. A covariate's
        # masked count is reported alongside because it is the same
        # question one step down — how much of this column is real —
        # and when a column is mostly masked it is doing nothing for the
        # model except carrying its own indicator.
        rows_lost = grid_rows - supervised_rows
        if masked_counts:
            culprit_col, culprit_nans = max(
                masked_counts.items(), key=lambda kv: kv[1]
            )
        else:
            culprit_col, culprit_nans = None, 0

        dropna_line = (
            f"  supervised: {supervised_rows} of {grid_rows} grid rows"
        )
        if rows_lost > 0:
            dropna_line += f" ({rows_lost} unmeasured target"
            if culprit_col and culprit_nans > 0:
                dropna_line += (
                    f"; most-masked covariate: {culprit_col} "
                    f"{culprit_nans} cells"
                )
            dropna_line += ")"
        lines.append(dropna_line)

        logger.info("\n".join(lines))

        # The manifest is a single INFO record, so under the Logs tab's
        # level filter none of it survives at WARNING. Emit the alert-level
        # covariates as their own WARNING record so a column that is more
        # than half invented is visible without reading the INFO stream.
        # Deliberately no literal "ERROR"/"WARNING" token inside the
        # manifest lines themselves — the Logs view colourises by naive
        # substring and would re-tint the whole INFO block.
        alerting = []
        for cs in cov_stats:
            if not cs.get("ok", False):
                continue
            gp = int(cs.get("grid_points") or 0)
            if gp <= 0 or cs.get("observed_count") is None:
                continue
            pct = 100.0 * int(cs["observed_count"]) / gp
            if pct < COV_COVERAGE_ALERT_PCT:
                alerting.append(f"{cs['entity']} ({pct:.1f}%)")
        if alerting:
            logger.warning(
                f"  ⛔ {exp_cfg.name}: covariate coverage below "
                f"{COV_COVERAGE_ALERT_PCT:.0f}% of the training window for "
                f"{len(alerting)} covariate(s): {', '.join(alerting)}. "
                f"Values outside the observed span are masked and imputed, "
                f"not data — the model is told so via the column's "
                f"indicator, but a mostly-imputed covariate carries almost "
                f"no signal. Seed the cache, drop the covariate, or wait "
                f"for the cache to accumulate."
            )

    def _update_web_benchmark(
        self, exp_cfg, model_results, rankings, best_model_name,
        status="running", daily_rankings=None,
        naive_was_enabled: Optional[bool] = None,
        drift: Optional[dict] = None,
        did_not_complete: Optional[List[str]] = None,
        did_not_complete_daily: Optional[List[str]] = None,
        published: Optional[dict] = None,
        selection_metric: Optional[str] = None,
    ):
        """
        Update web app state with current benchmark progress.

        Called after each model completes so the UI updates progressively.

        Parameters
        ----------
        daily_rankings : dict[str, int], optional
            Per-model daily-cumulative integer rank (composite mean rank
            over daily metrics, Demšar-style averaging step only — the
            full Demšar (2006) test does not apply to CV folds, see
            ``docs/RANKING_NOTES.md``). When omitted (e.g. progressive
            intermediate updates) the daily rank columns simply show "—"
            until the final update arrives.
        did_not_complete : list[str], optional
            Model names that failed at least one fold during the
            benchmark. Surfaced separately in the UI so they don't
            appear at the bottom of the leaderboard with a fake
            last-place rank.
        """
        from ml_forecast_lab.web.app import (
            BenchmarkResult as WebBenchmarkResult,
            ModelResult as WebModelResult,
            MetricValue,
        )

        daily_rankings = daily_rankings or {}

        web_models = []
        for model_name, runner_model_result in sorted(
            model_results.items(),
            key=lambda x: rankings.get(x[0], 999),
        ):
            rank = rankings.get(model_name, 0)
            fold_metrics_list = runner_model_result.fold_metrics
            daily_fold_list = getattr(runner_model_result, 'daily_fold_metrics', [])

            metric_means = {}
            metric_stds = {}
            # Aggregate the metric that actually decides the ranking as well as
            # the display list. `exp_cfg.metrics` has no UI control, so it is
            # always the factory default — which means the selection metric
            # (peak_weighted_mae, pinball_q90, and even the DEFAULT
            # seasonal_mase) was computed per fold, used to rank, and then
            # never aggregated or shown. The leaderboard reordered with every
            # visible column contradicting it.
            _agg_metrics = list(dict.fromkeys(
                list(exp_cfg.metrics)
                + ([] if exp_cfg.production_metric == "crps"
                   else [exp_cfg.production_metric])
            ))
            for metric_name in _agg_metrics:
                values = [
                    fm.get(metric_name, np.nan)
                    for fm in fold_metrics_list
                    if fm
                ]
                metric_means[metric_name] = float(np.nanmean(values)) if values else 0.0
                metric_stds[metric_name] = float(np.nanstd(values)) if len(values) > 1 else 0.0

            # Daily-cumulative metric means/stds (parallel computation)
            daily_means: Dict[str, float] = {}
            daily_stds: Dict[str, float] = {}
            for metric_name in exp_cfg.metrics:
                vals = [
                    fm.get(metric_name, np.nan)
                    for fm in daily_fold_list
                    if fm
                ]
                vals = [v for v in vals if not (isinstance(v, float) and np.isnan(v))]
                if vals:
                    daily_means[metric_name] = float(np.nanmean(vals))
                    daily_stds[metric_name] = float(np.nanstd(vals)) if len(vals) > 1 else 0.0

            # Train metric means/stds for overfitting table
            train_metric_means = {}
            train_metric_stds = {}
            if runner_model_result.fold_train_metrics:
                for mn in ["mae", "rmse"]:
                    vals = [
                        fm.get(mn, np.nan)
                        for fm in runner_model_result.fold_train_metrics if fm
                    ]
                    if vals:
                        train_metric_means[mn] = float(np.nanmean(vals))
                        train_metric_stds[mn] = float(np.nanstd(vals)) if len(vals) > 1 else 0.0

            daily_mean_rank = runner_model_result.metrics.get("mean_rank_daily")
            if daily_mean_rank is not None and (
                isinstance(daily_mean_rank, float) and np.isinf(daily_mean_rank)
            ):
                daily_mean_rank = None

            mean_rank_low = runner_model_result.metrics.get("mean_rank_low")
            mean_rank_high = runner_model_result.metrics.get("mean_rank_high")
            daily_mean_rank_low = runner_model_result.metrics.get("mean_rank_daily_low")
            daily_mean_rank_high = runner_model_result.metrics.get("mean_rank_daily_high")

            # Stability check — surface a model whose mean-rank standing
            # is propped up by being good on most folds while hiding a
            # catastrophic fold (the mean rank is outlier-robust and
            # won't show it). Assessed on the production metric.
            unstable, instability_reason = _assess_model_instability(
                [fm for fm in fold_metrics_list if fm],
                [exp_cfg.production_metric, "mase", "mae"],
            )

            web_models.append(WebModelResult(
                name=model_name,
                mae=MetricValue(
                    mean=metric_means.get("mae", 0.0),
                    std=metric_stds.get("mae", 0.0),
                ),
                rmse=MetricValue(
                    mean=metric_means.get("rmse", 0.0),
                    std=metric_stds.get("rmse", 0.0),
                ),
                mase=MetricValue(
                    mean=metric_means.get("mase", 0.0),
                    std=metric_stds.get("mase", 0.0),
                ),
                # v2.58.0: when the published forecast chose the winner the
                # column shows each model's CRPS from it, not a fold metric.
                selection_metric=(
                    "crps" if selection_metric == "crps"
                    else exp_cfg.production_metric
                ),
                selection_value=(
                    MetricValue(
                        mean=float(runner_model_result.metrics.get("crps", np.nan)),
                        std=0.0,
                    ) if selection_metric == "crps" and np.isfinite(
                        runner_model_result.metrics.get("crps", np.nan)
                    ) else None if selection_metric == "crps"
                    else MetricValue(
                        mean=metric_means.get(exp_cfg.production_metric, 0.0),
                        std=metric_stds.get(exp_cfg.production_metric, 0.0),
                    )
                ),
                train_time_seconds=runner_model_result.mean_train_time,
                rank=rank,
                mean_rank=runner_model_result.metrics.get("mean_rank", 0.0),
                mean_rank_low=mean_rank_low,
                mean_rank_high=mean_rank_high,
                is_production=(model_name == best_model_name),
                fold_results=[fm for fm in fold_metrics_list if fm],
                train_mae=MetricValue(
                    mean=train_metric_means["mae"], std=train_metric_stds["mae"],
                ) if "mae" in train_metric_means else None,
                train_rmse=MetricValue(
                    mean=train_metric_means["rmse"], std=train_metric_stds["rmse"],
                ) if "rmse" in train_metric_means else None,
                training_history=runner_model_result.training_history,
                daily_mae=MetricValue(
                    mean=daily_means["mae"], std=daily_stds["mae"],
                ) if "mae" in daily_means else None,
                daily_rmse=MetricValue(
                    mean=daily_means["rmse"], std=daily_stds["rmse"],
                ) if "rmse" in daily_means else None,
                daily_mase=MetricValue(
                    mean=daily_means["mase"], std=daily_stds["mase"],
                ) if "mase" in daily_means else None,
                daily_rank=daily_rankings.get(model_name),
                daily_mean_rank=daily_mean_rank,
                daily_mean_rank_low=daily_mean_rank_low,
                daily_mean_rank_high=daily_mean_rank_high,
                unstable=unstable,
                instability_reason=instability_reason,
            ))

        # Pairwise comparison: paired difference of per-fold MAE values
        # per model pair. With small fold counts the formal DM test is
        # weak, so we report a paired t-statistic + p-value alongside the
        # mean MAE difference — the UI frames this as "is the difference
        # inside fold noise?" rather than a hypothesis test.
        pairwise_dm: Optional[List[Dict[str, Any]]] = None
        try:
            from itertools import combinations as _combinations

            fold_mae_by_model: Dict[str, list] = {}
            for _mn, _mr in model_results.items():
                _vals = [
                    fm.get("mae", float("nan"))
                    for fm in (_mr.fold_metrics or [])
                ]
                if _vals:
                    fold_mae_by_model[_mn] = _vals

            if len(fold_mae_by_model) >= 2:
                rows = []
                for ma, mb in _combinations(sorted(fold_mae_by_model.keys()), 2):
                    a = np.asarray(fold_mae_by_model[ma], dtype=float)
                    b = np.asarray(fold_mae_by_model[mb], dtype=float)
                    n = int(min(len(a), len(b)))
                    if n < 2:
                        continue
                    d = a[:n] - b[:n]
                    d_clean = d[~np.isnan(d)]
                    n = int(len(d_clean))
                    if n < 2:
                        continue
                    mean_diff = float(np.mean(d_clean))
                    std_diff = float(np.std(d_clean, ddof=1))
                    if std_diff > 0:
                        t_stat = mean_diff / (std_diff / np.sqrt(n))
                        # Two-tailed normal-approx p-value (n typically 5;
                        # full t-distribution not justified given the
                        # already-approximate input)
                        from math import erf as _erf, sqrt as _sqrt
                        p_value = 2.0 * (1.0 - 0.5 * (1.0 + _erf(abs(t_stat) / _sqrt(2.0))))
                    else:
                        t_stat = 0.0
                        p_value = 1.0
                    rows.append({
                        "model_a": ma,
                        "model_b": mb,
                        "mean_diff": round(mean_diff, 6),
                        "t_stat": round(t_stat, 3),
                        "p_value": round(p_value, 4),
                        "n_folds": n,
                        "significant": bool(p_value < 0.05),
                    })
                pairwise_dm = rows or None
        except Exception as _e:
            logger.debug("Pairwise comparison build failed: %s", _e)

        # Capture the Seasonal Naive baseline MAE for the "vs Seasonal
        # Naive" skill chip. Seasonal Naive is force-run by the runner as
        # the reference baseline even when the user didn't enable it: it
        # stays visible in the results tables (it's the yardstick the other
        # models are measured against) and is part of the rank pool, so the
        # leaderboard ranks stay contiguous. It is only excluded from the
        # auto-promote decision below (so the user's mlfl.yaml is never
        # silently switched to a baseline they didn't choose) — never from
        # the displayed results.
        naive_baseline_mae: Optional[float] = None
        for _wm in web_models:
            if _wm.name == "seasonal_naive":
                naive_baseline_mae = float(_wm.mae.mean) if _wm.mae else None
                break

        web_result = WebBenchmarkResult(
            experiment_name=exp_cfg.name,
            timestamp=datetime.now(timezone.utc).isoformat(),
            status=status,
            models=web_models,
            best_model_name=best_model_name,
            pairwise_dm=pairwise_dm,
            naive_baseline_mae=naive_baseline_mae,
            naive_baseline_was_enabled=naive_was_enabled,
            drift=drift,
            did_not_complete=list(did_not_complete or []),
            did_not_complete_daily=list(did_not_complete_daily or []),
            published_scores=[
                {k: (None if isinstance(v, float) and not np.isfinite(v) else v)
                 for k, v in row.items()}
                for row in (published or {}).get("rows", [])
            ],
            published_evaluation_days=float(
                (published or {}).get("evaluation_days", 0.0)
            ),
            published_enough_evidence=bool(
                (published or {}).get("enough_evidence", False)
            ),
            selection_metric=selection_metric,
            production_comparison=_jsonable_result(
                (published or {}).get("production_comparison")
            ),
        )

        self.web_app.state.appstate.benchmark_results[exp_cfg.name] = web_result

        # Persist to SQLite so results survive restarts
        if self.history_db:
            try:
                self.history_db.save_benchmark_result(
                    exp_cfg.name, web_result.model_dump_json()
                )
            except Exception as e:
                logger.warning(f"Failed to persist benchmark result: {e}")

        # Update experiment status with best model; default selected_model
        # to rank-1 if the user hasn't manually chosen one yet.
        # v2.60.0: this runs after every model of a benchmark, and the
        # leader while it is still running is provisional. It fills an
        # empty status but does not replace the model already there, so
        # the comparison below is made once, against the model that led
        # before the benchmark started.
        exp_status = self.web_app.state.appstate.experiment_statuses.get(exp_cfg.name)
        provisional = status == "running"
        champion_changed = False
        if exp_status and best_model_name and not (
            provisional and exp_status.best_model
        ):
            champion_changed = (exp_status.best_model != best_model_name)
            exp_status.best_model = best_model_name
            if not exp_status.selected_model:
                exp_status.selected_model = best_model_name

        # Clear forecast_log rows of other models when a finished benchmark
        # changes the best one, so the stability metric doesn't pool
        # residuals across two models. Gated on
        # ExperimentCfg.clear_forecast_log_on_retrain (default True).
        #
        # v2.60.0: the rows kept are those of the model that publishes: the
        # promoted model, which goes on publishing whatever a later
        # benchmark finds, else the new best. They are the residuals behind
        # its band and its accuracy figures. Keeping the benchmark's best
        # instead, and pruning on every provisional change of leader,
        # deleted a promoted model's whole log whenever another backend led
        # the table, even briefly.
        if (
            champion_changed
            and not provisional
            and self.history_db
            and getattr(exp_cfg, "clear_forecast_log_on_retrain", True)
        ):
            keep_model = self._production_model_name(exp_cfg)
            try:
                deleted = self.history_db.cleanup_forecast_log(
                    exp_cfg.name, datetime.utcnow(),
                    exclude_model_name=keep_model,
                )
                if deleted:
                    logger.info(
                        f"Best model for {exp_cfg.name} is now "
                        f"{best_model_name}: cleared {deleted} "
                        f"forecast_log rows of other models "
                        f"(kept those of {keep_model})"
                    )
            except Exception as e:
                logger.warning(
                    f"forecast_log cleanup after champion change failed: {e}"
                )

    async def _run_benchmark(self, exp_cfg):
        """
        Run full benchmark across all enabled models using cross-validation.
        """
        from ml_forecast_lab.features import build_features
        from ml_forecast_lab.benchmark.runner import BenchmarkRunner
        from ml_forecast_lab.benchmark.metrics import get_metric_registry
        from ml_forecast_lab.models.base import TrainingCancelled
        from ml_forecast_lab.web.app import (
            BenchmarkResult as WebBenchmarkResult,
            ModelResult as WebModelResult,
            MetricValue,
        )

        logger.info(f"")
        logger.info(f"{'=' * 60}")
        logger.info(f"  BENCHMARK: {exp_cfg.name}")
        logger.info(f"  Target: {exp_cfg.target_entity}")
        logger.info(f"  Models: {', '.join(exp_cfg.models_enabled)}")
        logger.info(f"  Covariates: {len(exp_cfg.covariates)}" + (
            f" ({', '.join(c.entity.split('.')[-1] for c in exp_cfg.covariates)})" if exp_cfg.covariates else ""
        ))
        _metric_label = (
            exp_cfg.production_metric if exp_cfg.production_metric_explicit
            else "automatic"
        )
        logger.info(f"  CV: {exp_cfg.cv_strategy}, {exp_cfg.cv_folds} folds, metric={_metric_label}")
        logger.info(f"{'=' * 60}")

        if self.web_app:
            self.web_app.state.appstate.start_benchmark(exp_cfg.name)

        # 1. Fetch and preprocess data
        df = await self._fetch_and_preprocess(exp_cfg)
        if df is None:
            # v2.52.7: reported so _last_benchmark isn't posted "completed"
            # for a benchmark that never ran.
            return False

        # Count measured labels, not grid slots. `_fetch_and_preprocess`
        # now returns the complete grid, so `len(df)` includes rows that can
        # never be supervised samples — a target measured for 9% of its
        # window would sail past a guard that was written when this frame
        # arrived already row-selected.
        _measured = int(df["y"].notna().sum())
        if _measured < exp_cfg.cv_folds * 10:
            raise ValueError(
                f"Insufficient data for benchmark: {_measured} measured "
                f"sample(s) of {len(df)} grid rows "
                f"(need at least {exp_cfg.cv_folds * 10})"
            )

        # 2. Build temporal + lag features from target
        features_df = build_features(
            df,
            target_col="y",
            interval_minutes=exp_cfg.interval_minutes,
            country=exp_cfg.country,
        )

        # 3. Combine features + covariates + target, then resolve missingness:
        #    drop the lag warm-up and any row without a measured label, and
        #    mask / flag / impute every remaining gap.
        covariate_cols = [c for c in df.columns if c != "y"]
        combined, missing_report = _supervised_frame(
            df, features_df, exp_cfg,
            covariate_cols=covariate_cols, label="benchmark",
        )

        if len(combined) < exp_cfg.cv_folds * 10:
            raise ValueError(
                f"Insufficient data for benchmark after row selection: "
                f"{len(combined)} supervised sample(s) "
                f"(need at least {exp_cfg.cv_folds * 10}). "
                f"{missing_report['warmup_rows']} row(s) went to lag "
                f"warm-up and {missing_report['label_gap_rows']} had no "
                f"measured target."
            )

        feature_cols = [c for c in combined.columns if c != "target"]
        n_cov = len(covariate_cols)
        logger.info(
            f"  Feature matrix: {len(combined)} samples, "
            f"{len(feature_cols)} features ({len(feature_cols) - n_cov} temporal + {n_cov} covariates)"
        )

        # 4. Create feature_builder callback for BenchmarkRunner, and name
        # the covariates a forecast holds at their last reading (v2.62.0).
        feature_builder = _fold_feature_builder(
            df["y"], exp_cfg, "benchmark fold matrix",
        )
        held_covariates = _held_covariate_columns(
            exp_cfg, combined.columns, missing_report["indicator_cols"],
        )
        if held_covariates:
            logger.info(
                f"  Covariates without a forecast, scored at their last "
                f"reading before each forecast: {list(held_covariates)}"
            )

        # 5. Refresh models_enabled from config (picks up UI toggle changes)
        try:
            import yaml as _yaml
            import glob as _glob
            _cfg_path = None
            for _p in [Path("/addon_configs/ml_forecast_lab/mlfl.yaml"), Path("/config/mlfl.yaml"),
                        Path(__file__).parent.parent / "mlfl.yaml"]:
                if _p.exists():
                    _cfg_path = _p
                    break
            for _m in _glob.glob(
                "/addon_configs/[0-9a-f][0-9a-f][0-9a-f][0-9a-f]"
                "[0-9a-f][0-9a-f][0-9a-f][0-9a-f]_ml_forecast_lab/mlfl.yaml"
            ):
                _cfg_path = Path(_m)
                break
            if _cfg_path and _cfg_path.exists():
                with open(_cfg_path, "r", encoding="utf-8") as _f:
                    _yaml_data = _yaml.safe_load(_f)
                for _exp in _yaml_data.get("experiments", []):
                    if _exp.get("name") == exp_cfg.name:
                        exp_cfg.models_enabled = _exp.get("models_enabled", exp_cfg.models_enabled)
                        logger.debug(f"Refreshed models_enabled for {exp_cfg.name}: {exp_cfg.models_enabled}")
                        break
        except Exception as _e:
            logger.debug(f"Config refresh skipped: {_e}")

        # Always include a Seasonal Naive baseline so the UI can render a
        # "vs Seasonal Naive" skill chip even if the user hasn't enabled
        # it. If it was force-added we'll hide it from the rank table
        # below (otherwise it appears as a normal model). Seasonal Naive
        # has no training cost so the overhead is negligible.
        _naive_was_enabled = "seasonal_naive" in (exp_cfg.models_enabled or [])
        _models_to_run = list(exp_cfg.models_enabled or [])
        if (
            not _naive_was_enabled
            and self.model_registry is not None
            and "seasonal_naive" in self.model_registry.list_available()
        ):
            _models_to_run.append("seasonal_naive")

        # Instantiate models — pass loss_fn to neural models
        models = {}
        for model_name in _models_to_run:
            try:
                m = self.model_registry.create(model_name)
                # Apply hyperparameter overrides:
                # 1. Global model_overrides (from Models page)
                # 2. Per-experiment model_params (from Tuning / config)
                # Per-experiment takes precedence over global.
                overrides = dict(self.config.model_overrides.get(model_name, {}))
                exp_params = getattr(exp_cfg, 'model_params', {}).get(model_name, {})
                if exp_params:
                    overrides.update(exp_params)
                # Apply experiment-level loss_fn first, then overrides. Neural
                # backends accept mse/mae/huber; tree backends additionally
                # accept tweedie and map huber/mae to their native objectives.
                if hasattr(m, 'loss_fn') and 'loss_fn' not in overrides:
                    user_loss = exp_cfg.loss_fn
                    if m.is_neural and user_loss == 'tweedie':
                        # Tweedie has no native torch loss; fall back to huber
                        # for neural backends so the choice still degrades
                        # gracefully on a mixed-backend benchmark.
                        user_loss = 'huber'
                    m.set_params(loss_fn=user_loss)
                _apply_patience(m, exp_cfg, overrides)
                if (m.is_neural and hasattr(m, 'optimiser')
                        and 'optimiser' not in overrides):
                    m.set_params(optimiser=exp_cfg.optimiser)
                # Quantile-aware backends (currently DLinear) pick up the
                # experiment-level quantiles list when one is configured.
                # Backends without the attribute silently ignore it.
                if (m.is_neural and hasattr(m, 'quantiles')
                        and 'quantiles' not in overrides
                        and exp_cfg.quantiles):
                    m.set_params(quantiles=list(exp_cfg.quantiles))
                if overrides:
                    m.set_params(**overrides)
                    logger.info(f"Applied {len(overrides)} override(s) for {model_name}"
                                + (" (inc. experiment-level)" if exp_params else ""))
                # Output activation (applied last so experiment-level setting
                # wins over any stray override — activation is a model-
                # architecture choice tied to the target, not a hyperparam).
                if 'output_activation' not in overrides:
                    _apply_output_activation(m, exp_cfg)
                _apply_seasonal_period(m, exp_cfg, self.config)
                models[model_name] = m
            except Exception as e:
                logger.warning(
                    f"Skipping model {model_name}: {e}"
                )

        if not models:
            raise ValueError("No models could be created for benchmark")

        # 6. Run benchmark model-by-model, updating web UI after each
        exp_cfg_dict = dataclasses.asdict(exp_cfg)
        metric_registry = get_metric_registry()
        runner = BenchmarkRunner(
            exp_cfg_dict, feature_builder, metric_registry,
            held_covariates=held_covariates,
        )
        fold_indices = runner._prepare_train_test_splits(combined)

        # Covariate regime mixing across folds.
        #
        # A covariate that only starts reporting part-way through the window
        # is entirely masked for the early folds, so those folds benchmark a
        # covariate-free model. The composite mean rank then averages across
        # two different problems and "best model" is chosen partly on folds
        # where the covariate did not exist. There is no honest way to
        # correct for that here — the folds genuinely differ — so it is
        # surfaced rather than silently absorbed.
        try:
            _regime_mixed = []
            for _flag in missing_report.get("indicator_cols", []):
                if _flag == TARGET_MISSING_COLUMN:
                    continue
                _mask = combined[_flag].to_numpy()
                _blind = [
                    i for i, (_tr, _te) in enumerate(fold_indices)
                    if _mask[_tr].all() and _mask[_te].all()
                ]
                if _blind:
                    _regime_mixed.append(
                        f"{_flag[: -len(MISSING_SUFFIX)]} "
                        f"(fold{'s' if len(_blind) > 1 else ''} "
                        f"{', '.join(str(i + 1) for i in _blind)})"
                    )
            if _regime_mixed:
                logger.warning(
                    f"  ⚠ {exp_cfg.name}: covariate absent for entire CV "
                    f"fold(s) — {'; '.join(_regime_mixed)}. Those folds "
                    f"benchmark a covariate-free model, so the composite "
                    f"ranking averages across two different problems. Treat "
                    f"the leaderboard as provisional until the covariate "
                    f"covers the whole window."
                )
        except Exception as e:  # pragma: no cover - diagnostic only
            logger.debug(f"  Regime-mixing check failed: {e}")

        # Training-window vs test-window drift on the target column.
        # Surfaces "your recent data has shifted from what the model
        # trained on" as a UI verdict so users can distinguish "the
        # model is bad" from "the test window happens to be a regime
        # the model has never seen". Uses the earliest fold's training
        # rows vs the latest fold's test rows for the largest gap.
        drift_stats: Optional[dict] = None
        try:
            if fold_indices and "target" in combined.columns:
                train_idx_first, _ = fold_indices[0]
                _, test_idx_last = fold_indices[-1]
                train_y = combined["target"].iloc[train_idx_first].dropna().values
                test_y = combined["target"].iloc[test_idx_last].dropna().values
                if len(train_y) >= 20 and len(test_y) >= 5:
                    train_mean = float(np.mean(train_y))
                    test_mean = float(np.mean(test_y))
                    train_std = float(np.std(train_y))
                    test_std = float(np.std(test_y))
                    # PSI on deciles of the training window. Bins with
                    # zero population on either side get a small floor
                    # to keep the log finite.
                    edges = np.quantile(train_y, np.linspace(0, 1, 11))
                    edges = np.unique(edges)
                    if len(edges) >= 3:
                        train_hist, _ = np.histogram(train_y, bins=edges)
                        test_hist, _ = np.histogram(test_y, bins=edges)
                        train_pct = train_hist / max(1, train_hist.sum())
                        test_pct = test_hist / max(1, test_hist.sum())
                        floor = 1e-4
                        train_pct = np.where(train_pct < floor, floor, train_pct)
                        test_pct = np.where(test_pct < floor, floor, test_pct)
                        psi = float(np.sum((test_pct - train_pct) * np.log(test_pct / train_pct)))
                    else:
                        psi = 0.0
                    if psi < 0.1:
                        verdict, severity = "stable", "ok"
                    elif psi < 0.2:
                        verdict, severity = "moderate shift", "warning"
                    else:
                        verdict, severity = "significant shift", "alert"
                    drift_stats = {
                        "psi": round(psi, 4),
                        "verdict": verdict,
                        "severity": severity,
                        "train": {
                            "n": int(len(train_y)),
                            "mean": round(train_mean, 4),
                            "std": round(train_std, 4),
                            "p10": round(float(np.quantile(train_y, 0.10)), 4),
                            "p90": round(float(np.quantile(train_y, 0.90)), 4),
                        },
                        "test": {
                            "n": int(len(test_y)),
                            "mean": round(test_mean, 4),
                            "std": round(test_std, 4),
                            "p10": round(float(np.quantile(test_y, 0.10)), 4),
                            "p90": round(float(np.quantile(test_y, 0.90)), 4),
                        },
                    }
        except Exception as _e:
            logger.debug("Drift computation skipped: %s", _e)

        completed_models = {}
        rankings = {}

        # Fresh cooperative-cancel flag for this run (audit F10), tied to
        # this task so only a Stop that cancels it sets it (v2.63.0).
        cancel_ev = self._new_cancel_event(exp_cfg.name)

        # v2.41.0 (audit F8): build the SAME future-known feature frame
        # production training uses (_retrain_and_cache) and pass it into
        # every CV fold, so the leaderboard ranks the extended-window
        # architecture that actually ships. Deterministic columns
        # (temporal, solar) are exact; user future-covariates use
        # in-sample observed values — identical to the production
        # training side, and equally optimistic for every backend, so
        # relative ranking is preserved. (Inference-side production uses
        # HA forecasts for those channels; CV cannot, short of storing
        # historical forecast snapshots.)
        bench_future_features_df = None
        try:
            from ml_forecast_lab.features import compute_known_future_features
            _raw_cov_bench = neural_covariate_columns(combined.columns)
            _loc = await self._get_site_location()
            _future_cov_bench = _collect_train_future_covariates(
                combined, exp_cfg,
            )
            # v2.62.0: through future_periods - 1 steps after the last
            # row. The windows of the last fold's final test rows reach
            # that far, and without features there those rows were scored
            # for tabular backends only. A covariate with known future
            # values is held at its last value past the end of the
            # history (the reindex in compute_known_future_features).
            _bench_step = pd.Timedelta(minutes=int(exp_cfg.interval_minutes))
            bench_future_features_df = compute_known_future_features(
                combined.index.append(pd.date_range(
                    combined.index[-1] + _bench_step,
                    periods=max(0, int(exp_cfg.future_periods) - 1),
                    freq=_bench_step,
                )),
                add_temporal=True,
                country=getattr(exp_cfg, 'country', None),
                solar_lat_lon=_loc if _loc is not None else None,
                include_sun_elevation='sun_elevation' in _raw_cov_bench,
                include_clear_sky_ghi='clear_sky_ghi' in _raw_cov_bench,
                future_covariate_values=_future_cov_bench or None,
            )
        except Exception as _e:
            logger.warning(
                f"  Benchmark future-feature build failed — CV falls "
                f"back to past-only windows: {_e}"
            )

        # Set up live training event bus
        event_bus = TrainingEventBus.get_instance()
        event_bus.clear_history(exp_cfg.name)
        event_bus.publish(TrainingEvent(
            event_type="pipeline_start",
            experiment_name=exp_cfg.name,
            message=f"Starting benchmark with {len(models)} model(s)",
        ))

        for model_idx, (model_name, model) in enumerate(models.items(), 1):
            if cancel_ev.is_set():
                logger.info(f"  Benchmark for {exp_cfg.name} cancelled — "
                            f"stopping before {model_name}")
                break
            logger.info(f"")
            logger.info(f"  [{model_idx}/{len(models)}] Benchmarking: {model_name}")

            event_bus.publish(TrainingEvent(
                event_type="model_start",
                experiment_name=exp_cfg.name,
                model_name=model_name,
                message=f"Model {model_idx}/{len(models)}",
            ))

            # Create epoch callback for live streaming
            def _make_epoch_cb(exp_name, m_name):
                _start = time.time()
                def _cb(**data):
                    event_bus.publish(TrainingEvent(
                        event_type="epoch",
                        experiment_name=exp_name,
                        model_name=m_name,
                        fold=data.get("fold", 0),
                        total_folds=data.get("total_folds", 0),
                        epoch=data.get("epoch", 0),
                        total_epochs=data.get("total_epochs", 0),
                        train_loss=data.get("train_loss", 0.0),
                        val_loss=data.get("val_loss", 0.0),
                        learning_rate=data.get("lr", 0.0),
                        patience_counter=data.get("patience_counter", 0),
                        patience_limit=data.get("patience_limit", 0),
                        best_val_loss=data.get("best_val_loss", 0.0),
                        elapsed_seconds=time.time() - _start,
                    ))
                return _cb
            epoch_cb = _make_epoch_cb(exp_cfg.name, model_name)

            loop = asyncio.get_running_loop()
            try:
                model_result = await loop.run_in_executor(
                    None, lambda: runner.run_single_model(
                        combined, model, fold_indices, epoch_callback=epoch_cb,
                        cancel_event=cancel_ev,
                        future_features_df=bench_future_features_df,
                        window_frame=missing_report["window_frame"],
                        window_label_mask=missing_report["window_label_mask"],
                    )
                )
            except TrainingCancelled:
                logger.info(
                    f"  Benchmark for {exp_cfg.name} cancelled during "
                    f"{model_name} — stopping"
                )
                break
            completed_models[model_name] = model_result
            # Release the trained model — its metrics/predictions are
            # captured in model_result, and the holdout chart re-fits
            # fresh instances. Keeping every trained backend referenced
            # until the run ends made peak RSS the SUM of all trained
            # models on a 20+-model benchmark (audit F13).
            models[model_name] = None

            event_bus.publish(TrainingEvent(
                event_type="model_end",
                experiment_name=exp_cfg.name,
                model_name=model_name,
            ))

            # Log model result summary
            mae_val = model_result.metrics.get("mae", np.nan)
            rmse_val = model_result.metrics.get("rmse", np.nan)
            logger.info(
                f"  ✓ {model_name}: MAE={mae_val:.4f}, RMSE={rmse_val:.4f}, "
                f"time={model_result.mean_train_time:.1f}s/fold"
            )

            # Rank completed models so far
            metric_values = {
                n: mr.metrics.get(runner.production_metric, np.inf)
                for n, mr in completed_models.items()
            }
            sorted_models = sorted(metric_values.items(), key=lambda x: x[1])
            rankings = {n: rank + 1 for rank, (n, _) in enumerate(sorted_models)}

            # Update web UI progressively
            if self.web_app:
                self._update_web_benchmark(
                    exp_cfg, completed_models, rankings,
                    sorted_models[0][0] if sorted_models else None,
                    status="running",
                    naive_was_enabled=_naive_was_enabled,
                    drift=drift_stats,
                )

        # Final composite mean-rank via the runner's shared helper
        # (Demšar-style averaging across folds; see
        # docs/RANKING_NOTES.md for the caveat — the full Demšar test
        # is not applicable to CV folds of one series). Computed twice:
        # once on per-interval (h=1) metrics for the primary
        # leaderboard, once on daily-cumulative metrics for the
        # secondary leaderboard. Bootstrap CIs over fold resamples are
        # carried into model_result.metrics so the UI can surface ties
        # honestly. The interval rank still drives Promote / Tuning /
        # sensor publishing; daily_rankings is informational only.
        (
            interval_mean_ranks, rankings,
            interval_rank_cis, dnc_interval,
        ) = runner._compute_composite_ranks(
            completed_models, metric_source='fold_metrics',
        )
        (
            daily_mean_ranks, daily_rankings,
            daily_rank_cis, dnc_daily,
        ) = runner._compute_composite_ranks(
            completed_models, metric_source='daily_fold_metrics',
        )
        # Daily-only DNCs (models ranked in the per-interval table but
        # excluded from the daily ranking — e.g. fold span <2 distinct
        # dates) are surfaced under the Daily table specifically, NOT
        # the main 'Did not complete' section, so a per-interval-ranked
        # model isn't confusingly listed as not having completed.
        # Pre-v2.39.3 _dnc_daily was discarded entirely.
        dnc_daily_only = sorted(set(dnc_daily) - set(dnc_interval))
        for name in completed_models:
            completed_models[name].metrics['mean_rank'] = (
                interval_mean_ranks.get(name, float('inf'))
            )
            completed_models[name].metrics['mean_rank_daily'] = (
                daily_mean_ranks.get(name, float('inf'))
            )
            ci = interval_rank_cis.get(name)
            if ci is not None:
                completed_models[name].metrics['mean_rank_low'] = ci[0]
                completed_models[name].metrics['mean_rank_high'] = ci[1]
            ci_d = daily_rank_cis.get(name)
            if ci_d is not None:
                completed_models[name].metrics['mean_rank_daily_low'] = ci_d[0]
                completed_models[name].metrics['mean_rank_daily_high'] = ci_d[1]
        mean_ranks = interval_mean_ranks  # for downstream logging

        # If Seasonal Naive was force-included for the skill chip (not
        # user-enabled), exclude it from the auto-promote decision — we
        # don't want the user's mlfl.yaml silently switched to a baseline
        # they never asked to deploy.
        _rank_pool = interval_mean_ranks
        if not _naive_was_enabled:
            _rank_pool = {
                k: v for k, v in interval_mean_ranks.items() if k != "seasonal_naive"
            }
        sorted_by_mean_rank = sorted(_rank_pool.items(), key=lambda x: x[1])
        best_model_name = sorted_by_mean_rank[0][0] if sorted_by_mean_rank else None
        best_metric_value = completed_models[best_model_name].metrics.get(
            runner.production_metric, np.nan
        ) if best_model_name else np.nan

        # v2.58.0: score the forecast each backend would publish — the
        # full horizon from many issue times — against the reference
        # forecasts. Where the runner selects on it (see
        # BenchmarkRunner.selects_on_published_forecast) the lowest CRPS
        # among backends passing the period-total guardrail wins and the
        # leaderboard follows that order; otherwise it is shown only.
        published = None
        selection_metric = runner.production_metric
        try:
            _ranked = {k: v for k, v in completed_models.items() if k in rankings}
            published = await asyncio.get_running_loop().run_in_executor(
                None, lambda: runner.score_published_forecasts(
                    combined, _ranked,
                    tz=getattr(self.config, "timezone", None) or None,
                    exclude=[] if _naive_was_enabled else ["seasonal_naive"],
                ),
            )
        except Exception as e:
            logger.warning(f"  Published-forecast evaluation failed: {e}")
        if published and runner.selects_on_published_forecast():
            _new_ranks = runner.rank_by_published_scores(published, rankings)
            if _new_ranks:
                # A backend left out of selection keeps a place after the
                # ranked ones so it still has a row on the leaderboard.
                for _n in sorted(rankings, key=rankings.get):
                    _new_ranks.setdefault(_n, len(_new_ranks) + 1)
                rankings = _new_ranks
                best_model_name = published["winner"]
                selection_metric = "crps"
                best_metric_value = completed_models[best_model_name].metrics.get(
                    "crps", np.nan,
                )
        if published:
            # v2.58.0: how the top of the table compares with the model the
            # user promoted — shown to inform the next Promote, never acted on.
            try:
                from ml_forecast_lab.benchmark import horizon as _H
                published["production_comparison"] = _H.compare_with_production(
                    published["evaluation"], published["rows"],
                    top=published.get("winner"),
                    production=exp_cfg.production_model or None,
                )
            except Exception as e:
                logger.warning(f"  Comparison with the production model failed: {e}")
            logger.info("")
            logger.info(
                f"  Published forecast, {published['evaluation_days']:.1f} days "
                f"scored (CRPS; * = fails the period-total guardrail):"
            )
            for _r in published["rows"]:
                if not np.isfinite(_r["crps"]):
                    continue
                logger.info(
                    f"    {_r['name']}{'' if _r['eligible'] else ' *'}: "
                    f"crps={_r['crps']:.4f}, rmse={_r['rmse']:.4f}, "
                    f"level={_r['bias_pct']:+.0f}%, "
                    f"period_total_rmse={_r['period_total_rmse']:.3f}"
                )
            if selection_metric == "crps":
                logger.info(
                    f"  Selected on the published forecast: {best_model_name}"
                    + ("" if published["enough_evidence"] else
                       " (fewer than 14 days scored — close models are "
                       "not reliably separated)")
                )
            _cmp = published.get("production_comparison")
            if _cmp and not _cmp["same"] and np.isfinite(_cmp["improvement"]):
                _imp = _cmp["improvement"]
                # v2.62.0: the verdict is reached on the issue days whose
                # forecasts share no target, against the best of every
                # candidate; the line names both so it can be checked.
                _basis = (
                    f"{_cmp['n_blocks']} issue days with no shared targets, "
                    + (
                        f"{_cmp['min_blocks']} needed"
                        if _cmp["verdict"] == "insufficient" else
                        f"top of {_cmp['n_candidates']} candidates"
                    )
                )
                logger.info(
                    f"  vs production model {_cmp['production']}: "
                    f"{_cmp['top']} CRPS {abs(_imp):.1%} "
                    f"{'lower' if _imp > 0 else 'higher'} over "
                    f"{_cmp['n_days']} days ({_cmp['verdict']}: {_basis})"
                )
            if selection_metric != "crps" and runner.median_seeking_override():
                logger.info(
                    f"  production_metric is set to {runner.production_metric}, "
                    "which favours near-constant forecasts on a target that "
                    "cannot go below zero; leave it unset (automatic) or set "
                    "crps to choose on the published forecast."
                )

        # Log final rankings — composite mean rank (Demšar-style
        # averaging across folds; not a Friedman/Nemenyi test). CI
        # printed in [low, high] form so a reader can spot ties.
        logger.info("")
        logger.info("  Final rankings (composite mean rank, 95%% bootstrap CI):")
        for name, _ in sorted_by_mean_rank:
            mr = completed_models[name]
            daily_str = (
                f", daily=#{daily_rankings[name]}"
                if daily_rankings.get(name) else ""
            )
            ci_low = mr.metrics.get('mean_rank_low')
            ci_high = mr.metrics.get('mean_rank_high')
            ci_str = (
                f" [{ci_low:.2f}-{ci_high:.2f}]"
                if ci_low is not None and ci_high is not None
                else ""
            )
            logger.info(
                f"    #{rankings[name]} {name}: "
                f"{runner.production_metric}={mr.metrics.get(runner.production_metric, np.nan):.4f}, "
                f"mean_rank={mean_ranks[name]:.2f}{ci_str}{daily_str}"
            )
        if dnc_interval or dnc_daily_only:
            parts = []
            if dnc_interval:
                parts.append(f"interval: {', '.join(sorted(dnc_interval))}")
            if dnc_daily_only:
                parts.append(f"daily-only: {', '.join(dnc_daily_only)}")
            logger.info(
                "  Did not complete (excluded from corresponding "
                "rankings): " + "; ".join(parts)
            )

        # Update web UI with final mean-rank-based rankings
        if self.web_app:
            self._update_web_benchmark(
                exp_cfg, completed_models, rankings,
                best_model_name,
                status="completed",
                daily_rankings=daily_rankings,
                naive_was_enabled=_naive_was_enabled,
                drift=drift_stats,
                did_not_complete=dnc_interval,
                did_not_complete_daily=dnc_daily_only,
                published=published,
                selection_metric=selection_metric,
            )

        # Build a BenchmarkResult-compatible object for downstream use
        from ml_forecast_lab.benchmark.runner import BenchmarkResult as RunnerBenchmarkResult
        bench_result = RunnerBenchmarkResult(
            experiment_name=exp_cfg.name,
            model_results=completed_models,
            rankings=rankings,
            best_model=best_model_name or "",
            best_metric_value=best_metric_value,
            metric_used=selection_metric,
            cv_strategy=runner.cv_strategy,
            n_folds=runner.cv_folds,
            did_not_complete=dnc_interval,
            did_not_complete_daily=dnc_daily_only,
            published_scores=(published or {}).get("rows", []),
            published_evaluation_days=(published or {}).get("evaluation_days", 0.0),
            published_enough_evidence=(published or {}).get("enough_evidence", False),
        )

        # 7. Generate holdout predictions from each model for visualisation
        #    Use last 20% of data as holdout, train on first 80%
        from ml_forecast_lab.web.app import (
            ModelPrediction,
            LabForecastData,
            FeatureImportanceData,
        )

        holdout_frac = 0.2
        split_idx = int(len(combined) * (1 - holdout_frac))
        train_part = combined.iloc[:split_idx]
        holdout_part = combined.iloc[split_idx:]

        X_train_hold = train_part[feature_cols].values.astype(np.float32)
        X_train_hold = _nan_to_num_guarded(
            X_train_hold, "holdout train matrix", feature_cols,
        )
        y_train_hold = train_part["target"].values.astype(np.float32)

        # v2.62.0: the chart's one-step rows for a tabular backend, with
        # the covariates a forecast holds at their last reading.
        X_holdout = hold_covariates_at_last_reading(
            combined, held_covariates, rows=np.arange(split_idx, len(combined)),
        )[feature_cols].values.astype(np.float32)
        X_holdout = _nan_to_num_guarded(
            X_holdout, "holdout evaluation matrix", feature_cols,
        )
        y_holdout = holdout_part["target"].values
        holdout_timestamps = [
            ts.isoformat() for ts in holdout_part.index
        ]

        # Trace colours are auto-assigned by the frontend (Plotly colorway).
        # No per-model mapping kept here so adding a new model doesn't require
        # touching this file or staying in sync with a JS palette.

        # Pre-fetch site location once on the event loop so the
        # thread-pool _generate_holdout_predictions can pass it through
        # to compute_known_future_features without needing async
        # access. Same for site_location used downstream by every
        # neural-extended-window build inside the closure.
        _holdout_site_location = await self._get_site_location()

        def _generate_holdout_predictions():
            """Run holdout predictions in thread pool to avoid blocking."""
            _model_predictions = []
            _feature_importance_list = []

            # Compute horizon steps from config for neural multi-output
            future_periods_bench = getattr(exp_cfg, 'future_periods', 48)
            horizon_steps = list(range(1, future_periods_bench + 1))

            for m_name in exp_cfg.models_enabled:
                try:
                    m = self.model_registry.create(m_name)
                    overrides = self.config.model_overrides.get(m_name, {})
                    _apply_experiment_loss(m, exp_cfg, overrides)
                    _apply_patience(m, exp_cfg, overrides)
                    if (m.is_neural and hasattr(m, 'optimiser')
                            and 'optimiser' not in overrides):
                        m.set_params(optimiser=exp_cfg.optimiser)
                    if overrides:
                        m.set_params(**overrides)
                    if 'output_activation' not in overrides:
                        _apply_output_activation(m, exp_cfg)
                    _apply_seasonal_period(m, exp_cfg, self.config)

                    # Neural models need sliding window data
                    hold_seq_kwargs = {}
                    _y_train_h = y_train_hold
                    _X_train_h = X_train_hold
                    # v2.64.0: the chart's model is fitted as the ranked
                    # and the published ones are (None when the setting
                    # is 0).
                    _w_train_h = recency_weights(
                        len(y_train_hold),
                        getattr(exp_cfg, 'recency_half_life_days', 0.0),
                        exp_cfg.interval_minutes,
                    )
                    _y_holdout = y_holdout
                    _holdout_ts = holdout_timestamps

                    neural_ok = False
                    hold_future_features_df = None
                    if m.is_neural:
                        try:
                            from ml_forecast_lab.features import (
                                create_sliding_windows, compute_known_future_features,
                                grid_step_index,
                            )
                            target_col = 'target'
                            cov_cols = neural_covariate_columns(train_part.columns)

                            window_size = min(48, len(train_part) // 3)
                            # Window source: the complete-grid frame, so a
                            # label gap inside the training span cannot
                            # time-warp a window. Sliced to the train
                            # part's own wall-clock range; identical to
                            # train_part when the data has no gaps.
                            win_train_h = missing_report["window_frame"].loc[
                                : train_part.index[-1]
                            ]
                            lm_train_h = missing_report["window_label_mask"].loc[
                                : train_part.index[-1]
                            ].to_numpy()
                            if window_size >= 12:
                                # Match the production-cache path: build
                                # an extended window with future-known
                                # features at horizon positions so the
                                # benchmark trains the same architecture
                                # production uses. Without this, the
                                # holdout-side model was past-window only
                                # while production was extended-window —
                                # the benchmark winner could be a model
                                # that did well past-only but loses to a
                                # rival that benefits from horizon-anchored
                                # signal (TiDE in particular).
                                solar_lat_lon = _holdout_site_location
                                include_sun_elevation = 'sun_elevation' in cov_cols
                                include_clear_sky_ghi = 'clear_sky_ghi' in cov_cols
                                future_cov_train = _collect_train_future_covariates(
                                    win_train_h, exp_cfg,
                                )
                                hold_future_features_df = compute_known_future_features(
                                    win_train_h.index,
                                    add_temporal=True,
                                    country=getattr(exp_cfg, 'country', None),
                                    solar_lat_lon=solar_lat_lon,
                                    include_sun_elevation=include_sun_elevation,
                                    include_clear_sky_ghi=include_clear_sky_ghi,
                                    future_covariate_values=future_cov_train or None,
                                )
                                seq_X, seq_y, channel_names, _kept_h = (
                                    create_sliding_windows(
                                        win_train_h, target_col,
                                        window_size=window_size,
                                        covariate_cols=cov_cols if cov_cols else None,
                                        add_temporal=True,
                                        horizon_steps=horizon_steps,
                                        future_features_df=hold_future_features_df,
                                        label_mask=lm_train_h,
                                    )
                                )
                                hold_seq_kwargs['sequence_data'] = seq_X
                                hold_seq_kwargs['channel_names'] = channel_names
                                # Mark extended_window in seq_kwargs so the
                                # backend's fit/predict know to handle the
                                # past+future split. past_window_size is
                                # the original window_size (before the
                                # future-block extension).
                                hold_seq_kwargs['extended_window'] = True
                                hold_seq_kwargs['past_window_size'] = window_size
                                # Absolute grid position of each window's
                                # first row, for phase-aware backends
                                # (cyclenet).
                                _steps_h = grid_step_index(
                                    win_train_h.index, _kept_h,
                                )
                                if _steps_h is not None:
                                    hold_seq_kwargs['window_step_index'] = _steps_h
                                hold_seq_kwargs['future_feature_cols'] = list(
                                    hold_future_features_df.columns
                                )
                                _y_train_h = seq_y
                                _X_train_h = X_train_hold[-len(seq_y):]
                                # v2.64.0: one weight per window.
                                _w_train_h = window_recency_weights(
                                    _w_train_h, len(seq_y), kept=_kept_h,
                                    n_all=len(win_train_h) - window_size
                                    - max(horizon_steps) + 1,
                                )
                                neural_ok = True
                                if future_cov_train:
                                    logger.info(
                                        f"  Holdout future covariates "
                                        f"(horizon-aware): "
                                        f"{list(future_cov_train)}"
                                    )
                        except Exception as e:
                            logger.warning(f'Holdout sliding windows failed for {m_name}: {e}', exc_info=True)

                    if m.is_neural and neural_ok:
                        logger.info(
                            f"  Holdout {m_name}: sliding windows "
                            f"{hold_seq_kwargs['sequence_data'].shape[1]} steps × "
                            f"{hold_seq_kwargs['sequence_data'].shape[2]} channels, "
                            f"horizons={horizon_steps}"
                        )
                    elif m.is_neural:
                        logger.warning(f"  Holdout {m_name}: falling back to flat features (no sliding windows)")

                    m.fit(
                        _X_train_h, _y_train_h, feature_names=feature_cols,
                        sample_weight=_w_train_h, **hold_seq_kwargs,
                    )
                    # v2.64.0: the chart shows the values this model would
                    # publish, so a log_transform line carries its level
                    # factor (1.0 without the transform).
                    _seq_fit_h = bool(m.is_neural and neural_ok)
                    _wf_level_h = missing_report.get("window_frame")
                    _level_h = _fitted_log_level_factor(
                        m, exp_cfg, X_train_hold, y_train_hold,
                        None if _seq_fit_h else _w_train_h,
                        seq_kwargs=(
                            {**hold_seq_kwargs, 'sample_weight': _w_train_h}
                            if _seq_fit_h else None
                        ),
                        seq_y=_y_train_h if _seq_fit_h else None,
                        history=(
                            _wf_level_h['target']
                            if _wf_level_h is not None else None
                        ),
                        frame=train_part, feature_cols=feature_cols,
                        held_covariates=held_covariates, label=m_name,
                    )

                    if m.is_neural and neural_ok:
                        # Bridge fold boundary: prepend train tail for holdout context
                        from ml_forecast_lab.features import (
                            create_sliding_windows, compute_known_future_features,
                            grid_step_index,
                        )
                        from ml_forecast_lab.models.base import (
                            predict_sequence_with_context,
                        )
                        # The bridge is the window_size grid rows before
                        # the holdout, taken on the window frame's own
                        # contiguous index — the old concat of supervised
                        # tails could itself span a label gap.
                        _wf = missing_report["window_frame"]
                        _lm = missing_report["window_label_mask"]
                        _ho_pos = _wf.index.get_loc(holdout_part.index[0])
                        combined_holdout = _wf.iloc[
                            max(0, _ho_pos - window_size):
                        ]
                        lm_holdout = _lm.iloc[
                            max(0, _ho_pos - window_size):
                        ].to_numpy()
                        # Mirror the training-side extended-window build so
                        # the inference seq_X matches the trained
                        # architecture (and future covariate values land
                        # in the same channel slots the model learned to
                        # read at horizon positions).
                        solar_lat_lon = _holdout_site_location
                        include_sun_elevation = 'sun_elevation' in cov_cols
                        include_clear_sky_ghi = 'clear_sky_ghi' in cov_cols
                        future_cov_ho = _collect_train_future_covariates(
                            combined_holdout, exp_cfg,
                        )
                        ho_future_features_df = compute_known_future_features(
                            combined_holdout.index,
                            add_temporal=True,
                            country=getattr(exp_cfg, 'country', None),
                            solar_lat_lon=solar_lat_lon,
                            include_sun_elevation=include_sun_elevation,
                            include_clear_sky_ghi=include_clear_sky_ghi,
                            future_covariate_values=future_cov_ho or None,
                        )
                        # Must use the SAME horizon_steps as the
                        # fit-side call above. ``create_sliding_windows``
                        # extends each window by ``max(horizon_steps)``
                        # future positions when ``future_features_df``
                        # is provided, so a shorter horizon list at
                        # predict-time would produce a window with
                        # fewer future positions — and the trained
                        # neural head (built around the fit-time flat
                        # size) can't accept it. v2.38.5: was [1] here,
                        # which broke NLinear / TiDE / any backend
                        # whose Linear head is sized off the fit-time
                        # window length. The trade-off is losing
                        # ``max_horizon - 1`` rows from the holdout
                        # tail (no window can be formed for them),
                        # acceptable given the alternative is a
                        # ``mat1 and mat2 shapes cannot be multiplied``
                        # crash on the entire holdout slice. We still
                        # take the h=1 column from the dense output
                        # for the display series.
                        seq_X_ho, _, _, _kept_ho = create_sliding_windows(
                            combined_holdout, target_col, window_size=window_size,
                            covariate_cols=cov_cols if cov_cols else None,
                            add_temporal=True,
                            horizon_steps=horizon_steps,
                            future_features_df=ho_future_features_df,
                            label_mask=lm_holdout,
                            # Display series scores/plots the h=1 column;
                            # requiring every horizon measured would blank
                            # the chart near any gap.
                            mask_horizons=[1],
                        )
                        y_p = predict_sequence_with_context(
                            m, seq_X_ho,
                            grid_step_index(combined_holdout.index, _kept_ho),
                            history=_wf['target'],
                        )
                        _y_holdout_display = holdout_part[target_col].values.astype(np.float32)
                        # Assemble a full-length display series: h=1 column
                        # placed at the holdout row each window actually
                        # predicts (matched by label timestamp, so a gap
                        # cannot shift the whole line), plus the last
                        # window's h=2..H outputs for the trailing points no
                        # h=1 window can reach (so neural lines span the
                        # whole holdout instead of stopping ~future_periods
                        # points short). Display-only; leaderboard metrics
                        # come from CV folds.
                        y_p_display = _holdout_display_from_kept_windows(
                            y_p, _kept_ho, combined_holdout.index,
                            window_size, holdout_part.index,
                        )
                        _holdout_ts = holdout_timestamps
                    else:
                        y_p = m.predict(X_holdout)
                        # For chart display: use first horizon (shortest-term)
                        if y_p.ndim == 2:
                            y_p_display = y_p[:, 0]
                            _y_holdout_display = _y_holdout[:, 0] if _y_holdout.ndim == 2 else _y_holdout
                        else:
                            y_p_display = y_p
                            _y_holdout_display = _y_holdout

                        if y_p_display.ndim > 1:
                            y_p_display = y_p_display.ravel()

                    # Post-hoc clip for cumulative (non-negative) targets.
                    # Covers any neural backend whose output head can emit
                    # tiny negatives (LSTM + zscore, linear activation, etc.);
                    # for tree models this is a no-op in practice but safe.
                    # Gate on source_is_cumulative so signed targets are
                    # untouched. Applied before the log-transform invert so
                    # the branch below still owns its own expm1 clamp.
                    if getattr(exp_cfg, 'source_is_cumulative', False):
                        y_p_display = np.maximum(y_p_display, 0.0).astype(np.float32)

                    # Invert log-transform for display — both actuals and
                    # predictions live in log(y+1) space while training.
                    if exp_cfg.log_transform:
                        _y_holdout_display = np.maximum(
                            np.expm1(_y_holdout_display), 0.0,
                        )
                        y_p_display = np.maximum(np.expm1(y_p_display), 0.0)
                        y_p_display = y_p_display * float(_level_h)
                        # Cap a diverged prediction so one blown-up point
                        # doesn't wreck the holdout chart / metrics. Reference
                        # is the holdout actuals' max (already display space).
                        try:
                            _ref = float(np.nanmax(_y_holdout_display))
                        except Exception:
                            _ref = None
                        y_p_display, _nb, _ = _clamp_forecast_blowup(y_p_display, _ref)
                        if _nb:
                            logger.warning(
                                "  %s/%s: clamped %d holdout prediction(s) "
                                "exceeding %.0f× the actual max (log-space "
                                "divergence).",
                                exp_cfg.name, m_name, _nb, FORECAST_BLOWUP_CAP_FACTOR,
                            )

                    _model_predictions.append(ModelPrediction(
                        model_name=m_name,
                        timestamps=_holdout_ts,
                        actuals=[float(v) if not np.isnan(v) else None for v in _y_holdout_display],
                        # NaN-pad the trailing positions the holdout-neural
                        # path can't form windows for (v2.39.3); maps to
                        # JSON null so the chart renders a visible gap at
                        # the right edge rather than silently truncating.
                        predictions=[float(v) if not np.isnan(v) else None for v in y_p_display],
                    ))

                    if hasattr(m, 'training_metadata') and m.training_metadata:
                        importances = m.training_metadata.get("feature_importances", {})
                        if importances:
                            sorted_feats = sorted(
                                importances.items(), key=lambda x: x[1], reverse=True
                            )[:20]
                            _feature_importance_list.append(FeatureImportanceData(
                                model_name=m_name,
                                features=[
                                    {"name": name, "importance": float(imp)}
                                    for name, imp in sorted_feats
                                ],
                            ))

                    logger.info(f"Generated holdout predictions for {m_name}")

                except Exception as e:
                    logger.warning(f"Failed holdout predictions for {m_name}: {e}")

            return _model_predictions, _feature_importance_list

        model_predictions, feature_importance_list = await asyncio.get_running_loop().run_in_executor(
            None, _generate_holdout_predictions
        )

        # Store lab forecast data
        if model_predictions and self.web_app:
            lab_forecast = LabForecastData(
                experiment_name=exp_cfg.name,
                holdout_start=holdout_timestamps[0] if holdout_timestamps else "",
                holdout_end=holdout_timestamps[-1] if holdout_timestamps else "",
                model_predictions=model_predictions,
            )
            self.web_app.state.appstate.lab_forecast_data[exp_cfg.name] = lab_forecast
            logger.info(
                f"Stored lab predictions: {len(model_predictions)} models, "
                f"{len(holdout_timestamps)} holdout points"
            )

        if feature_importance_list and self.web_app:
            self.web_app.state.appstate.feature_importances[exp_cfg.name] = feature_importance_list

        # 8. Final web state update (mark as completed). Pass daily_rankings
        # explicitly — without this the final overwrite wipes the daily-rank
        # column in the UI (the earlier "completed" call at the top of this
        # function did include it; this one was missing the kwarg, so the
        # last-write-wins overwrite landed with daily_rank=None for every
        # model).
        # v2.58.0: and every other field of the first "completed" update —
        # without them this last write replaced the published-forecast table,
        # the selection metric and the did-not-complete lists with defaults.
        if self.web_app:
            self._update_web_benchmark(
                exp_cfg, completed_models, rankings,
                best_model_name,
                status="completed",
                daily_rankings=daily_rankings,
                naive_was_enabled=_naive_was_enabled,
                drift=drift_stats,
                did_not_complete=dnc_interval,
                did_not_complete_daily=dnc_daily_only,
                published=published,
                selection_metric=selection_metric,
            )

        # Final results summary table
        logger.info(f"")
        logger.info(f"  {'─' * 56}")
        logger.info(f"  {'Model':<12} {'MAE':>8} {'RMSE':>8} {'MAPE':>8} {'Time':>8} {'Rank':>6}")
        logger.info(f"  {'─' * 56}")
        for m_name in sorted(completed_models.keys(), key=lambda x: rankings.get(x, 99)):
            mr = completed_models[m_name]
            rank = rankings.get(m_name, 0)
            marker = " ★" if m_name == best_model_name else ""
            logger.info(
                f"  {m_name:<12} "
                f"{mr.metrics.get('mae', np.nan):>8.4f} "
                f"{mr.metrics.get('rmse', np.nan):>8.4f} "
                f"{mr.metrics.get('mase', np.nan):>8.3f} "
                f"{mr.mean_train_time:>7.1f}s "
                f"{'#' + str(rank):>5}{marker}"
            )
        logger.info(f"  {'─' * 56}")
        logger.info(f"  Best model: {best_model_name} ({selection_metric}={best_metric_value:.4f})")
        logger.info(f"{'=' * 60}")
        logger.info(f"")

        event_bus.publish(TrainingEvent(
            event_type="pipeline_end",
            experiment_name=exp_cfg.name,
            message=f"Benchmark complete — best model: {best_model_name}",
        ))
        return True

    @staticmethod
    def _build_window_channels(df_slice, cov_cols, target_col='target'):
        """Build (window_size, n_channels) array matching create_sliding_windows channel layout."""
        work = df_slice[[target_col]].copy()
        for c in cov_cols:
            if c in df_slice.columns:
                work[c] = df_slice[c]
        idx = df_slice.index
        if isinstance(idx, pd.DatetimeIndex):
            _cal = calendar_index(idx)
            hour_rad = 2 * np.pi * _cal.hour / 24
            dow_rad = 2 * np.pi * _cal.dayofweek / 7
            work['hour_sin'] = np.sin(hour_rad)
            work['hour_cos'] = np.cos(hour_rad)
            work['dow_sin'] = np.sin(dow_rad)
            work['dow_cos'] = np.cos(dow_rad)
            work['is_weekend'] = (_cal.dayofweek >= 5).astype(np.float32)
        return work.values.astype(np.float32)

    async def _run_production_inference(self, exp_cfg):
        """
        Run production mode: train best model on full data, generate a full
        forecast curve, and publish results as HA sensor entities.
        """
        from ml_forecast_lab.features import build_features

        logger.info(f"")
        logger.info(f"{'=' * 60}")
        logger.info(f"  PRODUCTION: {exp_cfg.name}")
        logger.info(f"  Target: {exp_cfg.target_entity}")
        logger.info(f"{'=' * 60}")

        # 1. Fetch and preprocess
        prod_cov_transforms: dict = {}
        df = await self._fetch_and_preprocess(
            exp_cfg, covariate_transforms=prod_cov_transforms,
        )
        if df is None:
            return

        # 2. Build features + covariates
        features_df = build_features(
            df,
            target_col="y",
            interval_minutes=exp_cfg.interval_minutes,
            country=exp_cfg.country,
        )
        covariate_cols = [c for c in df.columns if c != "y"]
        combined, missing_report = _supervised_frame(
            df, features_df, exp_cfg,
            covariate_cols=covariate_cols, label="production",
        )

        feature_cols = [c for c in combined.columns if c != "target"]

        X = combined[feature_cols].values.astype(np.float32)
        X = _nan_to_num_guarded(X, "production training matrix", feature_cols)
        y = combined["target"].values.astype(np.float32)

        # 3. Determine production model
        prod_model_name = exp_cfg.production_model
        if not prod_model_name:
            if self.web_app:
                bench = self.web_app.state.appstate.benchmark_results.get(
                    exp_cfg.name
                )
                if bench and bench.best_model_name:
                    prod_model_name = bench.best_model_name

        if not prod_model_name:
            prod_model_name = exp_cfg.models_enabled[0]
            logger.info(
                f"No production model set, defaulting to {prod_model_name}"
            )

        # 4. Train model on full data
        model = self.model_registry.create(prod_model_name)
        overrides = self.config.model_overrides.get(prod_model_name, {})
        _apply_experiment_loss(model, exp_cfg, overrides)
        _apply_patience(model, exp_cfg, overrides)
        if (model.is_neural and hasattr(model, 'optimiser')
                and 'optimiser' not in overrides):
            model.set_params(optimiser=exp_cfg.optimiser)
        if overrides:
            model.set_params(**overrides)
            logger.info(f"Applied {len(overrides)} override(s) for {prod_model_name}")
        if 'output_activation' not in overrides:
            _apply_output_activation(model, exp_cfg)
        _apply_seasonal_period(model, exp_cfg, self.config)
        is_neural = model.is_neural
        logger.info(f"Training {prod_model_name} on {len(X)} samples...")
        train_start = time.time()

        # Neural models need sliding window training with multi-horizon targets.
        # Use dense horizons (1..future_periods) so the multi-head output
        # covers every forecast step directly — no interpolation needed.
        seq_kwargs = {}
        # v2.64.0: the benchmark's recency weights (None when off).
        _row_weights_prod = recency_weights(
            len(y), getattr(exp_cfg, 'recency_half_life_days', 0.0),
            exp_cfg.interval_minutes,
        )
        raw_cov_cols_prod = []
        window_size_prod = None
        future_periods_pre = getattr(exp_cfg, 'future_periods', 48)
        horizon_steps_prod = list(range(1, future_periods_pre + 1))
        prod_future_features_df = None
        if is_neural:
            from ml_forecast_lab.features import (
                create_sliding_windows, compute_known_future_features,
                grid_step_index,
            )
            raw_cov_cols_prod = neural_covariate_columns(combined.columns)
            window_size_prod = min(48, len(combined) // 3)
            if window_size_prod >= 12:
                # Match _retrain_and_cache: extended-window training with
                # future-known features at horizon positions, including
                # user-configured future covariates. Required so the
                # legacy non-cached production inference path produces
                # the same model architecture as the cached path.
                loc = await self._get_site_location()
                solar_lat_lon = loc if loc is not None else None
                include_sun_elevation = 'sun_elevation' in raw_cov_cols_prod
                include_clear_sky_ghi = 'clear_sky_ghi' in raw_cov_cols_prod
                # Windows over the complete-grid frame with a label
                # mask: inputs are unbroken time spans (invented y cells
                # flagged via the y_missing channel), and a window is a
                # training sample only when every horizon label was
                # actually measured.
                _win_prod = missing_report["window_frame"]
                _lm_prod = missing_report["window_label_mask"].to_numpy()
                future_cov_prod = _collect_train_future_covariates(
                    _win_prod, exp_cfg,
                )
                prod_future_features_df = compute_known_future_features(
                    _win_prod.index,
                    add_temporal=True,
                    country=getattr(exp_cfg, 'country', None),
                    solar_lat_lon=solar_lat_lon,
                    include_sun_elevation=include_sun_elevation,
                    include_clear_sky_ghi=include_clear_sky_ghi,
                    future_covariate_values=future_cov_prod or None,
                )
                seq_X, seq_y, channel_names, _kept_prod = create_sliding_windows(
                    _win_prod, 'target', window_size=window_size_prod,
                    covariate_cols=raw_cov_cols_prod if raw_cov_cols_prod else None,
                    add_temporal=True,
                    horizon_steps=horizon_steps_prod,
                    future_features_df=prod_future_features_df,
                    label_mask=_lm_prod,
                )
                seq_kwargs['sequence_data'] = seq_X
                seq_kwargs['channel_names'] = channel_names
                seq_kwargs['extended_window'] = True
                seq_kwargs['past_window_size'] = window_size_prod
                # Absolute grid position of each window's first row, for
                # phase-aware backends (cyclenet).
                _steps_prod = grid_step_index(_win_prod.index, _kept_prod)
                if _steps_prod is not None:
                    seq_kwargs['window_step_index'] = _steps_prod
                seq_kwargs['future_feature_cols'] = list(prod_future_features_df.columns)
                if future_cov_prod:
                    seq_kwargs['future_covariate_names'] = list(future_cov_prod)
                # v2.64.0: recency weights, as in _build_training_windows.
                _window_weights_prod = window_recency_weights(
                    _row_weights_prod, len(seq_y), kept=_kept_prod,
                    n_all=len(_win_prod) - window_size_prod
                    - max(horizon_steps_prod) + 1,
                )
                if _window_weights_prod is not None:
                    seq_kwargs['sample_weight'] = _window_weights_prod
                y_train_seq = seq_y
                X_train_seq = X[-len(seq_y):]
                logger.info(
                    f"  Sliding windows: {seq_X.shape[1]} steps × {seq_X.shape[2]} channels, "
                    f"horizons={horizon_steps_prod}"
                )

                def _train_neural():
                    model.fit(X_train_seq, y_train_seq, **seq_kwargs)
                await asyncio.get_running_loop().run_in_executor(None, _train_neural)
            else:
                is_neural = False
                await asyncio.get_running_loop().run_in_executor(
                    None, lambda: model.fit(
                        X, y, feature_names=feature_cols,
                        sample_weight=_row_weights_prod,
                    ),
                )
        else:
            await asyncio.get_running_loop().run_in_executor(
                None, lambda: model.fit(
                    X, y, feature_names=feature_cols,
                    sample_weight=_row_weights_prod,
                ),
            )

        train_time = time.time() - train_start
        logger.info(f"Training completed in {train_time:.1f}s")
        # v2.64.0: the level factor of a log_transform forecast, as in
        # _retrain_and_cache.
        log_level_prod = 1.0
        if exp_cfg.log_transform:
            _wf_level = missing_report.get("window_frame")
            log_level_prod = await asyncio.get_running_loop().run_in_executor(
                None, lambda: _fitted_log_level_factor(
                    model, exp_cfg, X, y, _row_weights_prod,
                    seq_kwargs=seq_kwargs if is_neural else None,
                    seq_y=y_train_seq if is_neural else None,
                    history=(
                        _wf_level["target"] if _wf_level is not None else None
                    ),
                    frame=combined, feature_cols=feature_cols,
                    held_covariates=_held_covariate_columns(
                        exp_cfg, combined.columns,
                        missing_report.get("indicator_cols") or [],
                    ),
                ),
            )

        # 5. Generate full forecast curve at regular intervals
        n_lags = 12
        # v2.63.0: at the end of the grid, not the last supervised row,
        # when the newest labels are unmeasured (_forecast_anchor). The
        # tail's covariate indicators as in _compute_cached_forecast (a
        # no-op here: nothing is pinned, so each emitted indicator's column
        # is already its covariate's own mask), on a copy: the training
        # windows above read the report's frame.
        _win_inf_prod = _flag_imputed_tail_covariates(
            missing_report["window_frame"], combined.index[-1], df,
            _pinned_indicator_map(
                missing_report.get("indicator_cols") or [], feature_cols,
            ),
        )
        last_ts, _anchor_frame = _forecast_anchor(
            combined, df.index, _win_inf_prod,
        )
        lag_values = y[-n_lags:]
        future_periods = getattr(exp_cfg, 'future_periods', 48)

        if is_neural and 'sequence_data' in seq_kwargs:
            # ----- Dense multi-head prediction for neural models -----
            # Model was trained with horizons [1, 2, ..., future_periods] so
            # predict_sequence returns all steps directly — no interpolation.
            # Uses build_inference_window (not create_sliding_windows) so
            # the window's last timestep IS last_ts (the grid end, v2.63.0),
            # not last_ts - 1 interval. See features.build_inference_window
            # docstring for the rationale.
            from ml_forecast_lab.features import (
                build_inference_window, compute_known_future_features,
                grid_step_index,
            )
            from ml_forecast_lab.models.base import (
                predict_sequence_with_context,
            )

            # window_size here is the EFFECTIVE seq_X width (past + future
            # if extended). past_window_size is what build_inference_window
            # needs for the past block; the future block is rebuilt from
            # future_features_df. Falls back to whole tensor width for
            # legacy non-extended caches.
            extended_window_prod = seq_kwargs.get('extended_window', False)
            past_window_size_prod = seq_kwargs.get(
                'past_window_size',
                seq_kwargs['sequence_data'].shape[1],
            )
            inference_future_features_df = None
            if extended_window_prod:
                # Real-future inference: fetch the HA forecast attribute
                # for each user future covariate (matches the cached
                # production path in _forecast_with_cached).
                future_index_prod = pd.date_range(
                    start=last_ts + pd.Timedelta(minutes=exp_cfg.interval_minutes),
                    periods=future_periods,
                    freq=f'{exp_cfg.interval_minutes}min',
                )
                future_feature_cols_prod = set(
                    seq_kwargs.get('future_feature_cols') or []
                )
                loc_prod = await self._get_site_location()
                solar_lat_lon_prod = loc_prod if loc_prod is not None else None
                future_cov_inf: dict[str, pd.Series] = {}
                neural_future_cov_names_prod = list(
                    seq_kwargs.get('future_covariate_names') or []
                )
                if (
                    neural_future_cov_names_prod
                    and exp_cfg.covariates
                    and self.covariate_resolver
                ):
                    # Reverse-index covariates by their canonical
                    # (per-experiment, value_key-suffixed) column name
                    # so we can find the right config when the same
                    # entity appears multiple times.
                    cov_by_name = {
                        _cov_column_name(c, all_covs=exp_cfg.covariates): c
                        for c in exp_cfg.covariates
                    }
                    for cov_name in neural_future_cov_names_prod:
                        cov_cfg = cov_by_name.get(cov_name)
                        if cov_cfg is None:
                            continue
                        try:
                            cov_dict = _cov_future_dict(cov_cfg, cov_name)
                            future_series = await self.covariate_resolver.fetch_future(
                                cov_dict, future_index_prod,
                            )
                            if future_series is None or future_series.empty:
                                continue
                            future_series = _future_covariate_on_model_scale(
                                future_series, cov_cfg, cov_name, prod_cov_transforms,
                            )
                            if future_series is None:
                                continue
                            aligned = future_series.reindex(future_index_prod).ffill().bfill()
                            if aligned.notna().any():
                                future_cov_inf[cov_name] = aligned
                        except Exception as e:
                            logger.debug(
                                f"  Future cov fetch failed for {cov_name}: {e}"
                            )
                inference_future_features_df = compute_known_future_features(
                    future_index_prod,
                    add_temporal=True,
                    country=getattr(exp_cfg, 'country', None),
                    solar_lat_lon=solar_lat_lon_prod,
                    include_sun_elevation='sun_elevation' in future_feature_cols_prod,
                    include_clear_sky_ghi='clear_sky_ghi' in future_feature_cols_prod,
                    future_covariate_values=future_cov_inf or None,
                )

            # The window frame's tail up to last_ts: contiguous grid
            # rows, so the model's 24 h of context is 24 h of wall clock
            # even when the target has a recent outage (imputed there,
            # and flagged via the y_missing channel). v2.63.0: up to the
            # grid end when the newest labels are unmeasured.
            _frame_tail_prod = _win_inf_prod.loc[:last_ts]
            last_window, _ = build_inference_window(
                _frame_tail_prod,
                'target', window_size=past_window_size_prod,
                covariate_cols=raw_cov_cols_prod if raw_cov_cols_prod else None,
                add_temporal=True,
                future_features_df=inference_future_features_df,
            )
            # The single inference window's first row sits window_size
            # rows before the frame tail's end — its absolute grid
            # position feeds phase-aware backends (cyclenet).
            _steps_inf = grid_step_index(
                _frame_tail_prod.index,
                [len(_frame_tail_prod) - past_window_size_prod],
            )

            def _predict_multihead():
                return predict_sequence_with_context(
                    model, last_window, _steps_inf,
                    history=_frame_tail_prod['target'],
                )

            multi_pred = await asyncio.get_running_loop().run_in_executor(
                None, _predict_multihead
            )
            multi_pred = multi_pred.ravel()

            if len(multi_pred) >= future_periods:
                y_pred = multi_pred[:future_periods].astype(np.float32)
                logger.info(f"  Dense multi-head: {len(y_pred)} direct predictions")
            elif len(multi_pred) == 1:
                y_pred = np.full(future_periods, float(multi_pred[0]), dtype=np.float32)
            else:
                # Legacy fallback — interpolate between sparse horizons
                horizon_x = np.linspace(1, future_periods, len(multi_pred), dtype=np.float32)
                all_x = np.arange(1, future_periods + 1, dtype=np.float32)
                y_pred = np.interp(all_x, horizon_x, multi_pred.astype(np.float32)).astype(np.float32)
                logger.info(f"  Sparse multi-head: {len(multi_pred)} → {len(y_pred)} interpolated")

            # Post-hoc clip for cumulative (non-negative) targets. The
            # activation (softplus/relu/sigmoid) should already handle this,
            # but linear-head paths (LSTM + zscore, or any neural backend
            # with an unconstrained output head) can emit tiny negatives
            # that Plotly renders as visually-misleading dips. Gate on
            # source_is_cumulative so signed targets (temperature deltas,
            # net flows) stay untouched.
            if getattr(exp_cfg, 'source_is_cumulative', False):
                y_pred = np.maximum(y_pred, 0.0).astype(np.float32)
        else:
            # ----- Tree models: RECURSIVE multi-step forecast -----
            # Build a fresh feature row at each step using the rolling
            # lag buffer (which grows with each new prediction), then
            # predict, append, and repeat.
            raw_cov_cols = [c for c in covariate_cols if c != 'target']
            steps_per_day = max(1, 1440 // exp_cfg.interval_minutes)
            _steps_per_hour = max(1, 60 // max(exp_cfg.interval_minutes, 1))
            rolling_windows = [
                max(2, 3 * _steps_per_hour),
                max(3, 12 * _steps_per_hour),
                max(4, 36 * _steps_per_hour),
            ]

            # Try to fetch future covariate values where available
            future_index = pd.date_range(
                start=last_ts + pd.Timedelta(minutes=exp_cfg.interval_minutes),
                periods=future_periods,
                freq=f'{exp_cfg.interval_minutes}min',
            )
            future_cov_values = {}
            if exp_cfg.covariates and self.covariate_resolver:
                for cov_cfg in exp_cfg.covariates:
                    cov_name = _cov_column_name(
                        cov_cfg, all_covs=exp_cfg.covariates,
                    )
                    if cov_name in covariate_cols and cov_cfg.role in ('future', 'both'):
                        try:
                            cov_dict = _cov_future_dict(cov_cfg, cov_name)
                            future_series = await self.covariate_resolver.fetch_future(
                                cov_dict, future_index,
                            )
                            if future_series is not None and not future_series.empty:
                                future_series = _future_covariate_on_model_scale(
                                    future_series, cov_cfg, cov_name,
                                    prod_cov_transforms,
                                )
                            if future_series is not None and not future_series.empty:
                                aligned = future_series.reindex(
                                    future_index
                                ).ffill().bfill()
                                # Skip all-NaN future series (fetch_future
                                # stub fallback); let carry-forward handle
                                # those covariates instead of zero-ing
                                # them via nan_to_num.
                                if aligned.notna().any():
                                    future_cov_values[cov_name] = aligned
                        except Exception as e:
                            logger.debug(f"Future fetch failed for {cov_name}: {e}")

            # v2.63.0: read at the anchor row (_forecast_anchor).
            last_cov_vals = {
                c: float(_anchor_frame[c].iloc[-1]) if c in _anchor_frame.columns else 0.0
                for c in raw_cov_cols
            }

            # Deterministic future solar values (mirrors
            # _forecast_with_cached): they feed each step's sun_elevation /
            # clear_sky_ghi and their interactions, which must not be
            # carried flat from last_ts; clear_sky_ghi also zeroes
            # the lag buffer at night steps, keeping the recursive feature
            # vectors in the distribution the tree saw during training.
            prod_future_solar = await self._future_solar_frame(
                future_index, raw_cov_cols, _computed_source_columns(exp_cfg),
            )

            # Lag buffer: chronological, grows with each prediction.
            # Seeded from the complete grid so buf[-k] really is k intervals
            # ago even when the target has a recent outage.
            cov_indicators = _pinned_indicator_map(
                missing_report.get("indicator_cols") or [], feature_cols,
            )
            last_flag_vals = {
                c: float(_anchor_frame[c].iloc[-1])
                for c in cov_indicators if c in _anchor_frame.columns
            }
            _lag_reach = max(
                n_lags, steps_per_day * 2, max(rolling_windows or [1]),
            )
            lag_buffer, lag_imputed = _seed_lag_buffer(
                df["y"], y, last_ts, max(n_lags, steps_per_day * 2 + 1),
            )

            def _build_feature_row(ts, buf, step_idx):
                row = {}
                # Temporal
                # v2.58.0: one shared construction, in the calendar zone.
                row.update(calendar_row(ts, exp_cfg.interval_minutes))
                if 'is_holiday' in feature_cols:
                    row['is_holiday'] = float(is_holiday(calendar_timestamp(ts), exp_cfg.country))
                # Lag features
                for lag in range(1, n_lags + 1):
                    row[f'y_lag_{lag}'] = float(buf[-lag]) if lag <= len(buf) else 0.0
                # Periodic lags
                for d in [1, 2]:
                    lag_steps = steps_per_day * d
                    row[f'y_lag_{lag_steps}'] = float(buf[-lag_steps]) if lag_steps <= len(buf) else 0.0
                for w in rolling_windows:
                    window = buf[-w:] if len(buf) >= w else buf
                    if window:
                        row[f'y_rolling_mean_{w}'] = float(np.mean(window))
                        # v2.54.0: ddof=1, as pandas' rolling std in
                        # build_features; np.std defaults to ddof=0.
                        row[f'y_rolling_std_{w}'] = (
                            float(np.std(window, ddof=1)) if len(window) > 1 else 0.0
                        )
                        row[f'y_rolling_max_{w}'] = float(np.max(window))
                    else:
                        row[f'y_rolling_mean_{w}'] = 0.0
                        row[f'y_rolling_std_{w}'] = 0.0
                        row[f'y_rolling_max_{w}'] = 0.0
                row['y_diff_1'] = float(buf[-1] - buf[-2]) if len(buf) >= 2 else 0.0
                # Aggregate target indicator: was any of the history this
                # row's lag / rolling features read invented? Predictions
                # appended to the buffer are not — only the seeded tail can
                # be. Mirrors the training-side y_missing, which is the OR
                # over every target-derived feature on the row.
                row[TARGET_MISSING_COLUMN] = (
                    1.0 if any(lag_imputed[-_lag_reach:]) else 0.0
                )
                # Covariates: pvlib solar values first, then future
                # values if available, else last-known.
                fresh = {}
                for c in raw_cov_cols:
                    row[c] = last_cov_vals.get(c, 0.0)
                    fresh[c] = False
                    if (
                        prod_future_solar is not None
                        and c in prod_future_solar.columns
                        and ts in prod_future_solar.index
                    ):
                        row[c] = float(prod_future_solar.loc[ts, c])
                        fresh[c] = True
                    elif c in future_cov_values:
                        try:
                            row[c] = float(future_cov_values[c].iloc[step_idx])
                            fresh[c] = True
                        except Exception:
                            pass
                # Interaction features
                for c in raw_cov_cols:
                    row[f'{c}_x_hour_sin'] = row[c] * row['hour_sin']
                    row[f'{c}_x_hour_cos'] = row[c] * row['hour_cos']
                # Covariate indicators. At training a cell is flagged 1
                # when no observation fell within the entity's own cadence
                # of that grid point. A forecast row has no observation for
                # any covariate, so the only faithful answer is the one the
                # frame's last row gave: a covariate healthy at `last_ts`
                # keeps its 0, a stale one keeps its 1. Forcing 1 whenever
                # no future series exists asks a different question —
                # "does this covariate have a forecast source?" — and
                # answers it for every horizon step, including the first,
                # 30 minutes after a real reading the model would have seen
                # flagged 0. That is a value the model met on a few percent
                # of its training rows, and it moves the forecast.
                for flag_col, base in cov_indicators.items():
                    row[flag_col] = (
                        0.0 if fresh.get(base)
                        else last_flag_vals.get(flag_col, 0.0)
                    )
                return row

            def _run_recursive_forecast():
                preds = []
                for step in range(future_periods):
                    ts = last_ts + pd.Timedelta(minutes=exp_cfg.interval_minutes * (step + 1))
                    row_dict = _build_feature_row(ts, lag_buffer, step)
                    row_vals = [row_dict.get(c, np.nan) for c in feature_cols]
                    X_row = np.array([row_vals], dtype=np.float32)
                    X_row = _nan_to_num_guarded(
                        X_row, "production recursive forecast row", feature_cols,
                    )
                    pred = model.predict(X_row)
                    val = float(pred.ravel()[0] if hasattr(pred, 'ravel') else pred[0])
                    preds.append(val)
                    lag_imputed.append(False)
                    # Physics-gated lag buffer — same invariant as
                    # build_features and _forecast_with_cached: night
                    # steps push 0 into the buffer so downstream lag
                    # features stay in-distribution even when the
                    # model's raw prediction at a previous night step
                    # was slightly positive. v2.52.3: keyed on the column,
                    # like build_features, not on prod_future_solar alone.
                    ghi_now = None
                    if (
                        prod_future_solar is not None
                        and 'clear_sky_ghi' in prod_future_solar.columns
                        and ts in prod_future_solar.index
                    ):
                        ghi_now = float(prod_future_solar.loc[ts, 'clear_sky_ghi'])
                    if ghi_now is not None and ghi_now <= 0:
                        lag_buffer.append(0.0)
                    else:
                        lag_buffer.append(val)
                return np.array(preds, dtype=np.float32)

            y_pred = await asyncio.get_running_loop().run_in_executor(
                None, _run_recursive_forecast,
            )

        if y_pred.ndim > 1:
            y_pred = y_pred.ravel()

        # Invert log-transform if active. Training ran on log(y+1) space,
        # so predictions come back there too; lag buffers / recursion state
        # stay in log space (the model expects it) — only the final array
        # is converted back to original units before publishing.
        if exp_cfg.log_transform:
            y_pred = np.expm1(y_pred).astype(np.float32)
            y_pred = np.maximum(y_pred, 0.0)
            # v2.64.0: at the level of the measured values.
            y_pred = (y_pred * float(log_level_prod)).astype(np.float32)
            # Upper clamp: stop a log-space divergence (expm1 → ~1e30) from
            # being published to HA / logged. Reference is the training max.
            try:
                _ref = float(np.expm1(np.nanmax(combined["target"].values)))
            except Exception:
                _ref = None
            y_pred, _nblow, _cap = _clamp_forecast_blowup(y_pred, _ref)
            if _nblow:
                logger.warning(
                    "  %s: clamped %d forecast point(s) to %.4g (%.0f× the "
                    "training max) — the model diverged in log space; "
                    "published the cap rather than a blown-up value.",
                    exp_cfg.name, _nblow, _cap, FORECAST_BLOWUP_CAP_FACTOR,
                )

        # Publish-boundary non-negativity clamp — same rationale as in
        # _forecast_with_cached (v2.41.0 linear-head change).
        if (
            getattr(exp_cfg, 'target_is_nonnegative', False)
            or getattr(exp_cfg, 'source_is_cumulative', False)
        ):
            y_pred = np.maximum(y_pred, 0.0).astype(np.float32)

        logger.info(
            f"Forecast curve: {len(y_pred)} points over "
            f"{future_periods * exp_cfg.interval_minutes / 60:.0f}h, "
            f"range [{y_pred.min():.3f}, {y_pred.max():.3f}]"
        )

        ds_future = pd.DatetimeIndex([
            last_ts + pd.Timedelta(minutes=exp_cfg.interval_minutes * (i + 1))
            for i in range(len(y_pred))
        ])

        # 7. Publish forecast sensors via shared helper
        # Recent actuals for context (last 24h). The combined index is naive
        # UTC (the SQLite cache strips tz); localize before isoformat so the
        # serialized strings carry "+00:00" and JS parses them correctly.
        recent_n = min(int(24 * 60 / exp_cfg.interval_minutes), len(combined))
        recent_idx = combined.index[-recent_n:]
        if recent_idx.tz is None:
            recent_idx = recent_idx.tz_localize("UTC")
        # Recent actuals live in log(y+1) space when log_transform is on
        # (combined["target"] was fed through apply_log_transform upstream).
        # Invert for display so the dashboard shows original units.
        recent_actuals_y = combined["target"].values[-recent_n:]
        if exp_cfg.log_transform:
            recent_actuals_y = np.maximum(np.expm1(recent_actuals_y), 0.0)
        recent_actuals = [
            {"datetime": ts.isoformat(), "value": round(float(val), 4)}
            for ts, val in zip(recent_idx, recent_actuals_y)
        ]

        await self._publish_forecast_sensors(
            exp_cfg=exp_cfg,
            y_pred=y_pred,
            ds_future=ds_future,
            model_name=prod_model_name,
            last_trained_iso=datetime.now(timezone.utc).isoformat(),
            extra_main_attrs={
                "train_time_seconds": round(train_time, 1),
                "recent_actuals": recent_actuals,
            },
        )

        # Update web app status
        if self.web_app:
            status = self.web_app.state.appstate.experiment_statuses.get(
                exp_cfg.name
            )
            if status:
                status.best_model = prod_model_name
                status.mode = "production"

        logger.info(f"")
        logger.info(f"  {'─' * 50}")
        logger.info(f"  Production inference complete")
        logger.info(f"  Model: {prod_model_name}, trained in {train_time:.1f}s")
        logger.info(f"  Forecast: {len(y_pred)} points, {future_periods * exp_cfg.interval_minutes / 60:.0f}h ahead")
        logger.info(f"  Next interval: {round(float(y_pred[0]), 4)} {exp_cfg.units or ''}")
        logger.info(f"  {'─' * 50}")
        logger.info(f"{'=' * 60}")
        logger.info(f"")

    async def _run_update_cycle(self, next_update: datetime):
        """
        Run a full update cycle in the background.

        This runs as an asyncio task so the web server remains responsive
        during model training.
        """
        self._update_running = True
        try:
            logger.info("=== Starting scheduled update cycle ===")

            # Reload config
            await self.load_config()

            # Run updates for each experiment
            for exp_cfg in self.config.experiments:
                is_lab = exp_cfg.mode == "lab"
                await self.update_experiment(exp_cfg.name, is_lab)

            self._note_success()

            logger.info(
                f"Update cycle completed. Next update at {next_update.isoformat()}"
            )

            # Update web app state with next update time
            if self.web_app:
                now = datetime.now(timezone.utc)
                for exp_cfg in self.config.experiments:
                    status = self.web_app.state.appstate.experiment_statuses.get(
                        exp_cfg.name
                    )
                    if status:
                        status.next_update_in_seconds = int(
                            (next_update - now).total_seconds()
                        )

        except Exception as e:
            logger.error(f"Error in update cycle: {e}", exc_info=True)
        finally:
            self._update_running = False

    async def _retrain_single(self, exp_cfg):
        """Retrain a single experiment (per-experiment timer)."""
        self._update_running = True
        cleared_entry = None

        def _keep_previous():
            if cleared_entry is not None and exp_cfg.name not in self._cached_models:
                self._cached_models[exp_cfg.name] = cleared_entry
                logger.warning(
                    f"  Keeping the previous {cleared_entry.get('model_name')} "
                    f"for {exp_cfg.name} until a retrain succeeds"
                )

        try:
            # Invalidate stale cache when the production model changes.
            # Without this, intermediate forecast cycles between config
            # reload and the next retrain would use the old model's cache
            # (with its old exp_cfg, feature_cols, seq_kwargs), which can
            # silently produce wrong predictions or crash.
            cached = self._cached_models.get(exp_cfg.name)
            if cached and exp_cfg.mode == "production":
                cached_model = cached.get("model_name", "")
                wanted_model = exp_cfg.production_model or ""
                if wanted_model and cached_model != wanted_model:
                    logger.info(
                        f"  Production model changed ({cached_model} → {wanted_model})"
                        f" — clearing stale cache for {exp_cfg.name}"
                    )
                    cleared_entry = self._cached_models.pop(exp_cfg.name)

            if exp_cfg.mode == "lab":
                await self.update_experiment(exp_cfg.name, is_lab_mode=True)
            else:
                await self._retrain_and_cache(exp_cfg)
            self._retrain_ha_failures.pop(exp_cfg.name, None)
            self._note_success()

            # Age-based forecast_log retention (audit F5). Before
            # v2.41.0 the log was only pruned on champion change, so a
            # stable production experiment grew it without bound
            # (~69k rows / 16.5 MB per experiment-month at 30-min
            # cadence × 48 horizons) and every analytics query slowed
            # with it. 120 days keeps the UI's largest window (90 days)
            # fully served with margin. Runs on the retrain cadence
            # (~daily) so the delete is small and cheap.
            if self.history_db:
                try:
                    pruned = await asyncio.to_thread(
                        self.history_db.cleanup_forecast_log,
                        exp_cfg.name,
                        datetime.now(timezone.utc).replace(tzinfo=None)
                        - timedelta(days=FORECAST_LOG_RETENTION_DAYS),
                    )
                    if pruned:
                        logger.info(
                            f"  forecast_log retention: pruned {pruned} "
                            f"rows older than "
                            f"{FORECAST_LOG_RETENTION_DAYS}d for "
                            f"{exp_cfg.name}"
                        )
                except Exception as e:
                    logger.warning(
                        f"  forecast_log retention prune failed for "
                        f"{exp_cfg.name}: {e}"
                    )
                # Age-based retention for the external forecast log
                # (attribute-mode third-party trajectories), on its OWN
                # configurable window (default 60d, System tab) — separate
                # from forecast_log's 120d because external data is
                # higher-volume. State-mode external caches are pruned at
                # capture time alongside actuals (to the experiment's
                # max_age); this bounds the trajectory log.
                ext_retention = int(getattr(
                    self.config, "external_forecast_retention_days", 60,
                ))
                try:
                    ext_pruned = await asyncio.to_thread(
                        self.history_db.cleanup_external_forecast_log,
                        exp_cfg.name,
                        datetime.now(timezone.utc).replace(tzinfo=None)
                        - timedelta(days=ext_retention),
                    )
                    if ext_pruned:
                        logger.info(
                            f"  external_forecast_log retention: pruned "
                            f"{ext_pruned} rows older than "
                            f"{ext_retention}d for {exp_cfg.name}"
                        )
                except Exception as e:
                    logger.warning(
                        f"  external_forecast_log retention prune failed for "
                        f"{exp_cfg.name}: {e}"
                    )
                # v2.57.0: stored forecasts used as covariate history are
                # training data, so they are kept for the longest
                # days_history among the experiments using them rather than
                # the comparison's window, and the comparison's own copies
                # of the same forecast are backfilled in before they age out.
                await self._maintain_stored_forecasts(exp_cfg)
        except Exception as e:
            logger.error(f"Retrain failed for {exp_cfg.name}: {e}", exc_info=True)
            # v2.52.7: a failed replacement must not leave the experiment
            # with no model to forecast with until the next retrain.
            _keep_previous()
            # v2.52.7: HA unreachable (Core restarting, or the app started
            # first) — retry within minutes, not after retrain_every_hours.
            if _ha_unavailable(e):
                rt_hrs = (
                    exp_cfg.retrain_every_hours
                    or (self.config.retrain_every_hours if self.config else 24.0)
                )
                self._schedule_retry(
                    exp_cfg.name, "retrain", self._next_retrain_per_exp,
                    self._retrain_ha_failures, timedelta(hours=rt_hrs),
                )
            # Surface the error in the web UI so the user doesn't have to
            # dig through log files to find out what went wrong.
            if self.web_app:
                status = self.web_app.state.appstate.experiment_statuses.get(
                    exp_cfg.name
                )
                if status:
                    status.last_benchmark_status = "failed"
                    status.last_error = str(e)
        except asyncio.CancelledError:
            # v2.63.0: nor a cancelled one. Stop Training cancels this task,
            # and CancelledError is not an Exception, so the guard above
            # missed it: forecasts stopped until the next scheduled retrain.
            _keep_previous()
            raise
        finally:
            self._update_running = False

    async def _retrain_queue_consumer(self):
        """Drain the retrain queue one experiment at a time."""
        if self._retrain_consumer_running:
            return
        self._retrain_consumer_running = True
        try:
            while not self._retrain_queue.empty():
                exp_cfg = await self._retrain_queue.get()
                # Skip if experiment was deleted or already running
                if exp_cfg.name in self._running_tasks:
                    self._retrain_queue.task_done()
                    continue
                # v2.63.0: this entry is off the queue and has no task until
                # the lock is ours, so Stop Training could not see it and it
                # started right after a Stop of the job it waited behind.
                # Recorded with no await since get(), so Stop can mark it.
                waiting = {"name": exp_cfg.name, "stopped": False}
                self._retrain_waiting = waiting
                try:
                    # Acquire global lock so retrains and benchmarks never overlap
                    async with self._training_lock:
                        if self._retrain_waiting is waiting:
                            self._retrain_waiting = None
                        if waiting["stopped"]:
                            logger.info(
                                f"Scheduled retrain for {exp_cfg.name} skipped: "
                                f"Stop Training was used while it waited for "
                                f"the training lock"
                            )
                        else:
                            task = asyncio.create_task(self._retrain_single(exp_cfg))
                            self._running_tasks[exp_cfg.name] = task
                            task.add_done_callback(
                                lambda t, n=exp_cfg.name: self._running_tasks.pop(n, None)
                            )
                            try:
                                await task
                            except asyncio.CancelledError:
                                logger.info(f"Retrain for {exp_cfg.name} was cancelled")
                            except Exception:
                                pass
                finally:
                    if self._retrain_waiting is waiting:
                        self._retrain_waiting = None
                self._retrain_queue.task_done()
        finally:
            self._retrain_consumer_running = False

    async def _forecast_single(self, exp_cfg):
        """Run forecast for a single experiment (per-experiment timer).

        The scheduler reserves `_forecast_running[name] = True` synchronously
        before spawning this task, so the `finally` MUST run on every exit
        path — including the early returns below. Otherwise the flag stays
        True forever and the scheduler's `not running` guard skips this
        experiment on every subsequent tick, silently freezing all of its
        sensors while other experiments keep updating.
        """
        try:
            if exp_cfg.mode != "production":
                return
            if exp_cfg.name not in self._cached_models:
                logger.debug(f"  No cached model for {exp_cfg.name} — waiting for retrain")
                return
            outcome = await self._forecast_with_cached(exp_cfg.name)
            if outcome == "ok":
                self._forecast_failures.pop(exp_cfg.name, None)
                self._note_success()
            elif outcome in ("no_frame", "publish_failed"):
                # v2.52.7: HA unreachable for the fetch or the posts.
                self._schedule_forecast_retry(exp_cfg)
        except Exception as e:
            logger.error(f"Forecast failed for {exp_cfg.name}: {e}", exc_info=True)
            if _ha_unavailable(e):
                self._schedule_forecast_retry(exp_cfg)
            if self.web_app:
                status = self.web_app.state.appstate.experiment_statuses.get(
                    exp_cfg.name
                )
                if status:
                    status.last_benchmark_status = "failed"
                    status.last_error = f"Forecast: {e}"
        finally:
            self._forecast_running[exp_cfg.name] = False

    def _schedule_retry(
        self, name: str, what: str, schedule: dict, failures: dict,
        cadence: timedelta,
    ) -> None:
        """v2.52.7: bring *name*'s next *what* forward after a failure.

        The delay follows ``HA_RETRY_MINUTES`` by consecutive failures and
        never exceeds *cadence*, so a lasting fault settles back onto the
        normal schedule. An earlier scheduled run is left alone.
        """
        n = failures.get(name, 0) + 1
        failures[name] = n
        minutes = HA_RETRY_MINUTES[min(n, len(HA_RETRY_MINUTES)) - 1]
        delay = min(timedelta(minutes=minutes), cadence)
        retry_at = datetime.now(timezone.utc) + delay
        current = schedule.get(name)
        if current is None or retry_at < current:
            schedule[name] = retry_at
            logger.info(
                f"  Retrying the {what} for {name} in "
                f"{delay.total_seconds() / 60:.0f} min"
            )

    def _schedule_forecast_retry(self, exp_cfg) -> None:
        fc_mins = (
            exp_cfg.forecast_every_minutes
            or (self.config.forecast_every_minutes if self.config else 30)
        )
        self._schedule_retry(
            exp_cfg.name, "forecast", self._next_forecast_per_exp,
            self._forecast_failures, timedelta(minutes=fc_mins),
        )

    @staticmethod
    def _forecast_entities(exp_cfg) -> set:
        """The forecast-family ids posted under *exp_cfg* (bands at its
        ``conformal_coverage`` level, ``_interval`` for cumulative sources)."""
        publish_name = exp_cfg.publish_name or exp_cfg.name
        base = f"sensor.{exp_cfg.publish_prefix}{publish_name}"
        pct = int(round(float(getattr(exp_cfg, "conformal_coverage", 0.8)) * 100))
        ids = {
            f"{base}_forecast", f"{base}_cumulative", f"{base}_upper_{pct}",
            f"{base}_lower_{pct}", f"{base}_forecast_accuracy",
        }
        if exp_cfg.source_is_cumulative:
            ids.add(f"{base}_interval")
        return ids

    @staticmethod
    def _lifecycle_entities(exp_cfg) -> set:
        life = f"sensor.{exp_cfg.publish_prefix or 'mlfl_'}{exp_cfg.publish_name or exp_cfg.name}"
        return {f"{life}_last_retrain", f"{life}_last_benchmark"}

    def _live_forecast_entities(self, exp_cfg) -> set:
        """Forecast ids a production experiment may post now: forecasts
        publish with the ``exp_cfg`` cached at the last retrain, so a
        renamed ``publish_name`` or changed ``conformal_coverage`` only
        moves to the new ids at the next retrain."""
        ids = self._forecast_entities(exp_cfg)
        cached_cfg = (self._cached_models.get(exp_cfg.name) or {}).get("exp_cfg")
        if cached_cfg is not None:
            ids |= self._forecast_entities(cached_cfg)
        return ids

    def _record_published(self, exp_name: str, entity_ids: list) -> None:
        """Remember which experiment posted each id; persisted on change."""
        changed = False
        for eid in entity_ids:
            if self._published_entities.get(eid) != exp_name:
                self._published_entities[eid] = exp_name
                changed = True
        if changed:
            self._persist_published_entities()

    def _persist_published_entities(self) -> None:
        import json
        path = self._published_entities_path
        if path is None:
            return
        try:
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(
                self._published_entities, indent=2, sort_keys=True,
            ))
            tmp.replace(path)
        except Exception as e:
            logger.warning(f"  Could not save published sensor list to {path}: {e}")

    def _restore_published_entities(self) -> None:
        """v2.52.7: reload the ids a previous run posted."""
        import json
        path = self._published_entities_path
        if path is None or not path.exists():
            return
        try:
            data = json.loads(path.read_text())
        except Exception as e:
            logger.warning(f"  Could not read published sensor list from {path}: {e}")
            return
        if isinstance(data, dict):
            self._published_entities.update({
                k: v for k, v in data.items()
                if isinstance(k, str) and isinstance(v, str)
            })

    async def _retire_orphaned_sensors(self) -> None:
        """v2.52.7: remove sensors the app posted but no longer produces.

        An experiment switched to lab or removed (its forecast ids), or one
        whose ``publish_name``/``publish_prefix``/``conformal_coverage``
        changed (its old ids, once the next retrain moves its forecasts to
        the new ones): the old ids used to keep their last value until HA
        restarted. The ``_last_<event>`` ids stay while the experiment
        exists, whatever its mode. An id
        is removed once it has been unexpected in two consecutive checks,
        so a config reload caught mid-write can't remove live sensors; never
        while the config is the no-file stub or lists no experiments. Only
        ids this app recorded posting are touched.
        """
        if (self._orphan_cleanup_disabled or self._config_is_stub
                or not self._published_entities
                or not self.config or not self.config.experiments):
            return
        from ml_forecast_lab.ha_interface import HAResponseError
        expected = set()
        for e in self.config.experiments:
            expected |= self._lifecycle_entities(e)
            if e.mode == "production":
                expected |= self._live_forecast_entities(e)
        candidates = {eid for eid in self._published_entities if eid not in expected}
        due = candidates & self._orphan_candidates
        self._orphan_candidates = candidates - due
        removed = []
        for eid in sorted(due):
            try:
                result = await self.ha_interface.delete_state(eid)
            except HAResponseError as e:
                logger.warning(
                    f"Home Assistant refused to remove {eid} ({e}); "
                    f"leaving sensors the app no longer posts in place"
                )
                self._orphan_cleanup_disabled = True
                return
            if result is None:
                self._orphan_candidates.add(eid)  # unreachable: next check
                continue
            self._published_entities.pop(eid, None)
            if result:
                removed.append(eid)
        if due:
            self._persist_published_entities()
        if removed:
            logger.info(
                f"Removed {len(removed)} sensor(s) the app no longer posts: "
                f"{', '.join(removed)}"
            )

    async def _check_ha_states(self) -> None:
        """v2.52.7: re-post the app's sensors when HA has lost them.

        HA does not restore states POSTed over its REST API, so a Core
        restart removes every ``sensor.mlfl_*`` until it is posted again —
        up to a full forecast cadence. Only this check posts
        ``HEARTBEAT_ENTITY`` (stamped with the last successful forecast or
        retrain), so nothing else can re-create it first: once seen, its
        absence means HA dropped the app's states, and the last payloads of
        current production experiments are re-posted at once. The
        ``_last_<event>`` sensors are left to their next real event —
        re-creating one fires state-triggered automations for an event
        that didn't happen.
        """
        try:
            if not self.ha_interface:
                return
            exists = await self.ha_interface.entity_exists(HEARTBEAT_ENTITY)
            if exists is None:
                return
            await self._retire_orphaned_sensors()
            if not exists and self._ha_states_seen:
                await self._repost_last_payloads()
                self._heartbeat_posted_at = None
            stamp = self._last_success_at
            if stamp is not None and (
                not exists or self._heartbeat_posted_at != stamp
            ):
                if await self._post_heartbeat(stamp):
                    self._heartbeat_posted_at = stamp
                    self._ha_states_seen = True
            elif exists:
                self._ha_states_seen = True
        except Exception as e:
            logger.warning(f"Checking Home Assistant for the app's sensors failed: {e}")
        finally:
            self._states_check_running = False

    async def _repost_last_payloads(self) -> None:
        """Re-post each current production experiment's last forecast
        payloads, limited to the ids it still produces. Skips experiments
        whose forecast is running, which posts fresher values itself. One
        attempt: a failure is restored by that experiment's next forecast.
        """
        experiments = [
            e for e in (self.config.experiments if self.config else [])
            if e.mode == "production"
            and not self._forecast_running.get(e.name, False)
        ]
        payloads = []
        n_exps = 0
        for e in experiments:
            expected = self._live_forecast_entities(e)
            mine = [p for p in self._last_payloads.get(e.name, []) if p[0] in expected]
            if mine:
                n_exps += 1
                payloads += mine
        if not payloads:
            return
        results = await asyncio.gather(*[
            self.ha_interface.set_state(eid, state, attrs)
            for eid, state, attrs in payloads
        ], return_exceptions=True)
        ok = sum(1 for r in results if r is True)
        logger.info(
            f"Home Assistant no longer had the app's sensors (it restarted); "
            f"re-posted {ok}/{len(payloads)} from the last forecasts of "
            f"{n_exps} experiment(s)"
        )

    async def _run_retrain_cycle(self):
        """[Legacy] Bulk retrain for all experiments (kept for backward compat)."""
        self._update_running = True
        try:
            logger.info("=== Starting retrain cycle ===")
            await self.load_config()

            for exp_cfg in self.config.experiments:
                if exp_cfg.mode == "lab":
                    await self.update_experiment(exp_cfg.name, is_lab_mode=True)
                else:
                    try:
                        await self._retrain_and_cache(exp_cfg)
                    except Exception as e:
                        logger.error(f"Retrain failed for {exp_cfg.name}: {e}", exc_info=True)

            self._note_success()
            logger.info("=== Retrain cycle completed ===")
        except Exception as e:
            logger.error(f"Error in retrain cycle: {e}", exc_info=True)
        finally:
            self._update_running = False

    def _production_model_name(self, exp_cfg) -> str:
        """The backend a retrain trains: the pinned production model, else
        the benchmark winner, else the first enabled backend."""
        prod_model_name = exp_cfg.production_model
        if not prod_model_name and self.web_app:
            bench = self.web_app.state.appstate.benchmark_results.get(exp_cfg.name)
            if bench and bench.best_model_name:
                prod_model_name = bench.best_model_name
        if not prod_model_name:
            prod_model_name = exp_cfg.models_enabled[0] if exp_cfg.models_enabled else "lightgbm"
        return prod_model_name

    async def _prepare_training_frame(
        self, exp_cfg, now: Optional[datetime] = None,
        covariate_transforms: Optional[dict] = None,
    ):
        """Fetch, build features and resolve missingness for a retrain.

        Returns ``(grid_df, combined, missing_report)`` or ``None`` when the
        fetch produced nothing. v2.52.2: shared by ``_retrain_and_cache`` and
        the replay tool (``ml_forecast_lab.replay``), so a replay exercises
        the production frame construction rather than a copy of it.
        """
        from ml_forecast_lab.features import build_features

        df = await self._fetch_and_preprocess(
            exp_cfg, now=now, covariate_transforms=covariate_transforms,
        )
        if df is None:
            return None
        features_df = build_features(
            df, target_col="y",
            interval_minutes=exp_cfg.interval_minutes,
            country=exp_cfg.country,
        )
        combined, missing_report = _supervised_frame(
            df, features_df, exp_cfg, label="retrain",
        )
        return df, combined, missing_report

    async def _known_future_training_features(
        self, exp_cfg, window_frame, raw_cov_cols,
    ):
        """The known-future feature frame training windows are extended with.

        Calendar and solar-physics columns are computed for the frame's own
        timestamps; a covariate with role ``future`` or ``both`` contributes
        its in-sample values, which at training time stand in for the
        forecast the model will be given. Returns ``(future_features_df,
        future_covariate_names)``. v2.62.0: shared by the production retrain
        (``_build_training_windows``) and hyperparameter tuning, so a tuning
        trial extends its windows with exactly what the retrain will.
        """
        from ml_forecast_lab.features import compute_known_future_features

        loc = await self._get_site_location()
        future_cov = _collect_train_future_covariates(window_frame, exp_cfg)
        future_features_df = compute_known_future_features(
            window_frame.index,
            add_temporal=True,
            country=getattr(exp_cfg, 'country', None),
            solar_lat_lon=loc if loc is not None else None,
            include_sun_elevation='sun_elevation' in raw_cov_cols,
            include_clear_sky_ghi='clear_sky_ghi' in raw_cov_cols,
            future_covariate_values=future_cov or None,
        )
        return future_features_df, list(future_cov)

    async def _build_training_windows(self, exp_cfg, combined, missing_report):
        """Build the extended (past + future-known) neural training windows.

        Returns ``(seq_X, seq_y, channel_names, seq_kwargs)``, or ``None``
        when the frame is too short for a 12-step past window (the caller
        then trains on the tabular matrix). v2.52.2: extracted from
        ``_retrain_and_cache`` unchanged so the replay tool builds windows
        through the same code.
        """
        from ml_forecast_lab.features import create_sliding_windows

        raw_cov_cols = neural_covariate_columns(combined.columns)
        window_size = min(48, len(combined) // 3)
        # Train with dense horizons (1, 2, ..., future_periods) so the
        # multi-head output covers every forecast step directly — no
        # interpolation or autoregression needed at inference time.
        future_periods = getattr(exp_cfg, 'future_periods', 48)
        horizon_steps = list(range(1, future_periods + 1))
        if window_size < 12:
            return None
        seq_kwargs: dict = {}
        # Extend each training window with future-known features at
        # horizon positions. Without this, a multi-horizon neural
        # head has only the past window to project from, and a
        # single linear layer (NLinear / SparseTSF) cannot
        # disambiguate "horizon h" from "absolute hour at h" because
        # h corresponds to different absolute hours across windows
        # ending at different times — the weights are forced into a
        # phase-smeared compromise. LSTM/CNN hit the same wall via
        # their pooled-context → linear head and tend to collapse
        # to the unconditional mean. Tree models avoid the issue
        # because their recursive inference path already passes
        # future temporal/solar features per horizon row; this
        # change brings the neural path to parity.
        #
        # User-configured future-role covariates (e.g. Solcast PV
        # forecast, met.no weather). The tree (recursive) inference
        # path always saw these at horizon positions via
        # ``future_cov_values``; the neural extended-window path
        # historically did not, so neural backends were
        # information-starved relative to tree backends in
        # benchmarks. At training time the "future" positions are
        # actually past timestamps we have ground-truth observations
        # for — use the in-sample historical values from ``combined``.
        # The matching inference-side call in _forecast_with_cached
        # fetches the HA forecast attribute for real-future
        # timestamps.
        _win_rt = missing_report["window_frame"]
        _lm_rt = missing_report["window_label_mask"].to_numpy()
        future_features_df, neural_future_cov_names = (
            await self._known_future_training_features(
                exp_cfg, _win_rt, raw_cov_cols,
            )
        )
        if neural_future_cov_names:
            logger.info(
                f"  Neural future covariates (horizon-aware): "
                f"{neural_future_cov_names}"
            )
        # Windows over the complete-grid frame with a label mask:
        # inputs are unbroken time spans (invented y cells flagged
        # via the y_missing channel), and a window is a training
        # sample only when every horizon label was measured.
        seq_X, seq_y, channel_names, _kept_rt = create_sliding_windows(
            _win_rt, 'target', window_size=window_size,
            covariate_cols=raw_cov_cols if raw_cov_cols else None,
            add_temporal=True, horizon_steps=horizon_steps,
            future_features_df=future_features_df,
            label_mask=_lm_rt,
        )
        seq_kwargs['sequence_data'] = seq_X
        # Cache the per-channel meaning so the forecast cycle can
        # verify it's feeding the model channels in the SAME order
        # they were trained on. Without this, a covariate fetch
        # that silently re-orders (e.g. a transient empty cov_series
        # at one tick, or a future build_features rearrangement)
        # would make NLinear/DLinear/etc. predict from mis-labelled
        # channels and produce nonsense (e.g. spurious early-morning
        # peaks) with no error raised. Backend fit() methods accept
        # **kwargs and silently ignore unknown keys, so passing
        # channel_names through is harmless during training; it's
        # only consumed by _forecast_with_cached. Matches what the
        # benchmark-holdout path has done for two minor releases.
        seq_kwargs['channel_names'] = channel_names
        # Mark this cache as carrying an extended (past + future)
        # window so _forecast_with_cached knows to rebuild the
        # inference tensor the same way. Old caches that pre-date
        # this flag take the legacy path (past window only). The
        # split index lets inference know where the past window
        # ends — it's the size we asked create_sliding_windows to
        # use, before the future-position extension.
        seq_kwargs['extended_window'] = True
        seq_kwargs['past_window_size'] = window_size
        # Absolute grid position of each window's first row, for
        # phase-aware backends (cyclenet).
        from ml_forecast_lab.features import grid_step_index
        _steps_rt = grid_step_index(_win_rt.index, _kept_rt)
        if _steps_rt is not None:
            seq_kwargs['window_step_index'] = _steps_rt
        seq_kwargs['future_feature_cols'] = list(future_features_df.columns)
        # Sub-list — just the columns that came from user
        # covariates with role in (future, both). The
        # deterministic columns (temporal, solar physics) can
        # be recomputed at inference from the future_index
        # alone; these need a HA history / forecast fetch.
        if neural_future_cov_names:
            seq_kwargs['future_covariate_names'] = list(
                neural_future_cov_names
            )
        # v2.64.0: recency weights, placed as the benchmark places them
        # in a fold. fit() receives them with the other window settings.
        _window_weights = window_recency_weights(
            recency_weights(
                len(combined),
                getattr(exp_cfg, 'recency_half_life_days', 0.0),
                exp_cfg.interval_minutes,
            ),
            len(seq_y), kept=_kept_rt,
            n_all=len(_win_rt) - window_size - max(horizon_steps) + 1,
        )
        if _window_weights is not None:
            seq_kwargs['sample_weight'] = _window_weights
        logger.info(
            f"  Extended training windows: "
            f"{window_size} past + {len(horizon_steps)} future "
            f"= {seq_X.shape[1]} steps × {seq_X.shape[2]} channels, "
            f"future cols={list(future_features_df.columns)}"
        )
        return seq_X, seq_y, channel_names, seq_kwargs

    async def _retrain_and_cache(self, exp_cfg):
        """Train a production model and cache it for fast forecast cycles."""
        from ml_forecast_lab.models.base import TrainingCancelled

        logger.info(f"  Retraining {exp_cfg.name}...")

        # Re-resolve the auto-inherited unit on each retrain (~daily) so a
        # source sensor whose unit was changed in HA, or that gained or lost
        # one, gets picked up. The immediate post-retrain forecast then
        # publishes with it.
        self._source_unit_cache.pop(exp_cfg.target_entity, None)

        # Cooperative cancel flag (audit F10) — checked by the epoch
        # callback below so stop-training can halt the executor thread
        # at the next epoch boundary, not just abandon it. v2.63.0: tied to
        # this task, so only a Stop that cancels it sets it.
        _cancel_ev = self._new_cancel_event(exp_cfg.name)

        def _cancel_cb(**_kw):
            if _cancel_ev.is_set():
                raise TrainingCancelled(
                    f"{exp_cfg.name}: retrain cancelled via stop-training"
                )

        # Fetch and prepare data
        cov_transforms: dict = {}
        prepared = await self._prepare_training_frame(
            exp_cfg, covariate_transforms=cov_transforms,
        )
        if prepared is None:
            return
        df, combined, missing_report = prepared

        feature_cols = [c for c in combined.columns if c != "target"]
        X = combined[feature_cols].values.astype(np.float32)
        X = _nan_to_num_guarded(X, "retrain training matrix", feature_cols)
        y = combined["target"].values.astype(np.float32)

        # Determine production model
        prod_model_name = self._production_model_name(exp_cfg)

        # Create and configure model
        model = self.model_registry.create(prod_model_name)
        overrides = dict(self.config.model_overrides.get(prod_model_name, {}))
        exp_params = getattr(exp_cfg, 'model_params', {}).get(prod_model_name, {})
        if exp_params:
            overrides.update(exp_params)
        _apply_experiment_loss(model, exp_cfg, overrides)
        _apply_patience(model, exp_cfg, overrides)
        if (model.is_neural and hasattr(model, 'optimiser')
                and 'optimiser' not in overrides):
            model.set_params(optimiser=exp_cfg.optimiser)
        if overrides:
            model.set_params(**overrides)
        if 'output_activation' not in overrides:
            _apply_output_activation(model, exp_cfg)
        _apply_seasonal_period(model, exp_cfg, self.config)

        # Train
        # v2.64.0: recency_half_life_days weights this fit as it weights
        # the benchmark's (None when the setting is 0).
        _row_weights = recency_weights(
            len(y), getattr(exp_cfg, 'recency_half_life_days', 0.0),
            exp_cfg.interval_minutes,
        )
        is_neural = model.is_neural
        seq_kwargs = {}
        if is_neural:
            windows = await self._build_training_windows(
                exp_cfg, combined, missing_report,
            )
            if windows is not None:
                seq_X, seq_y, _channel_names, seq_kwargs = windows
                # v2.37 PF1-PF9 diagnostic — surfaces the exact knobs the
                # neural backend will receive in fit(). When a user reports
                # "the LSTM forecast is still flat after the v2.37 upgrade"
                # this log line is the first place to look: it confirms
                # whether the past_window_size / extended_window /
                # output_activation values are what
                # the PF1-PF9 fixes expect.
                logger.info(
                    f"  PF1-PF10 diagnostics for {prod_model_name}: "
                    f"past_window_size={seq_kwargs.get('past_window_size')}, "
                    f"extended_window={seq_kwargs.get('extended_window')}, "
                    f"output_activation={getattr(model, 'output_activation', '<n/a>')}, "
                    f"use_revin={getattr(model, 'use_revin', '<n/a>')}, "
                    f"learning_rate={getattr(model, 'learning_rate', getattr(model, 'lr', '<n/a>'))}, "
                    f"optimiser={getattr(exp_cfg, 'optimiser', '<n/a>')}, "
                    f"log_transform={getattr(exp_cfg, 'log_transform', False)}, "
                    f"source_is_cumulative={getattr(exp_cfg, 'source_is_cumulative', False)}, "
                    f"target_is_nonnegative={getattr(exp_cfg, 'target_is_nonnegative', False)}"
                )
                y_train_seq = seq_y
                X_train_seq = X[-len(seq_y):]

                loop = asyncio.get_running_loop()
                await loop.run_in_executor(
                    None, lambda: model.fit(
                        X_train_seq, y_train_seq,
                        epoch_callback=_cancel_cb, **seq_kwargs,
                    )
                )
            else:
                is_neural = False
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(
                    None,
                    lambda: model.fit(
                        X, y, epoch_callback=_cancel_cb,
                        feature_names=feature_cols,
                        sample_weight=_row_weights,
                    ),
                )
        else:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(
                # v2.58.0: tabular backends get the column names, as the
                # benchmark gives them — a backend that reads a column by
                # name (seasonal_profile) could not be retrained without
                # them, and stored feature importances were unlabelled.
                None, lambda: model.fit(
                    X, y, epoch_callback=_cancel_cb,
                    feature_names=feature_cols,
                    sample_weight=_row_weights,
                ),
            )

        # Debug bundle: capture training inputs for offline analysis. Gated
        # per-experiment so disk usage stays bounded and ordinary users
        # don't accumulate noise. The matched dump_forecast call is in
        # _forecast_with_cached.
        if getattr(exp_cfg, "debug_save_training_dumps", False):
            try:
                from ml_forecast_lab.debug_dump import DebugDumper
                if self._debug_dumper is None and self._last_config_path is not None:
                    self._debug_dumper = DebugDumper.from_config_path(self._last_config_path)
                if self._debug_dumper is not None:
                    target_stats = {
                        "mean": float(np.mean(y)) if len(y) else None,
                        "std": float(np.std(y)) if len(y) else None,
                        "min": float(np.min(y)) if len(y) else None,
                        "max": float(np.max(y)) if len(y) else None,
                        "zeros": int(np.sum(y == 0)) if len(y) else 0,
                        "n_samples": int(len(y)),
                    }
                    model_params = {
                        k: getattr(model, k, None) for k in (
                            "learning_rate", "lr", "output_activation",
                            "daily_loss_weight", "use_revin", "loss_fn",
                            "optimiser", "epochs", "batch_size", "hidden_size",
                            "num_layers", "dropout",
                        )
                        if hasattr(model, k)
                    }
                    self._debug_dumper.dump_training(
                        exp_name=exp_cfg.name,
                        model_name=prod_model_name,
                        exp_cfg=exp_cfg,
                        combined=combined,
                        feature_cols=feature_cols,
                        target_stats=target_stats,
                        seq_X=seq_kwargs.get("sequence_data") if is_neural else None,
                        seq_y=y_train_seq if is_neural else None,
                        channel_names=seq_kwargs.get("channel_names") if is_neural else None,
                        seq_kwargs=seq_kwargs if is_neural else None,
                        model_params=model_params,
                    )
            except Exception as e:
                logger.debug(f"debug_dump training hook failed: {e}")

        logger.info(f"  {prod_model_name} trained on {len(X)} samples")
        # v2.64.0: a log_transform forecast is multiplied by this once it
        # is back in the sensor's units, so that it keeps the level of the
        # measured values. Read off the fit while its inputs are at hand
        # and kept with the model.
        log_level = 1.0
        if exp_cfg.log_transform:
            _wf_level = missing_report.get("window_frame")
            log_level = await asyncio.get_running_loop().run_in_executor(
                None, lambda: _fitted_log_level_factor(
                    model, exp_cfg, X, y, _row_weights,
                    seq_kwargs=seq_kwargs if is_neural else None,
                    seq_y=y_train_seq if is_neural else None,
                    history=(
                        _wf_level["target"] if _wf_level is not None else None
                    ),
                    frame=combined, feature_cols=feature_cols,
                    held_covariates=_held_covariate_columns(
                        exp_cfg, combined.columns,
                        missing_report.get("indicator_cols") or [],
                    ),
                ),
            )
        # Surface the feature set the model was actually trained with, so a
        # user who enabled a covariate or solar toggle and then retrained can
        # verify that the new column actually made it into the trained model.
        solar_in_features = [
            c for c in feature_cols if c in ("sun_elevation", "clear_sky_ghi")
        ]
        cov_in_features = [
            c for c in feature_cols
            if c not in ("target",)
            and not c.startswith("y_")
            and not c.endswith("_x_hour_sin")
            and not c.endswith("_x_hour_cos")
            and c not in (
                "hour_of_day", "day_of_week", "is_weekend", "month",
                "day_of_month", "hour_sin", "hour_cos", "dow_sin",
                "dow_cos", "is_holiday",
            )
        ]
        logger.info(
            f"  {exp_cfg.name} feature set: {len(feature_cols)} cols, "
            f"{len(cov_in_features)} raw covariates {cov_in_features}, "
            f"solar={solar_in_features or 'none'}"
        )

        # Cache the trained model. trained_at doubles as the model_version
        # tag on subsequent forecast_log writes — analytics queries filter
        # on it by default so predictions from this retrain don't pool
        # with previous-weights predictions under the same model_name.
        trained_at = datetime.now(timezone.utc)
        model_version = trained_at.strftime("%Y-%m-%dT%H:%M:%SZ")
        self._cached_models[exp_cfg.name] = {
            "model": model,
            "model_name": prod_model_name,
            "feature_cols": feature_cols,
            # The exact indicator columns this model was fitted on. Stored
            # rather than re-derived from a name suffix at forecast time: a
            # covariate can legitimately be called `<something>_missing`,
            # and re-deriving would then zero a real channel on every
            # forecast while the model trained on its values.
            "missing_indicators": list(
                missing_report.get("indicator_cols", [])
            ),
            "covariate_fill": _covariate_fill_values(
                df, feature_cols, _computed_source_columns(exp_cfg),
            ),
            # The transform each covariate's history went through, shift
            # included: forecasts apply it as recorded rather than re-derive
            # it from a window that has slid since.
            "covariate_transforms": cov_transforms,
            "computed_sources": sorted(_computed_source_columns(exp_cfg)),
            "log_level_factor": log_level,
            "combined": combined,
            "exp_cfg": exp_cfg,
            "trained_at": trained_at,
            "model_version": model_version,
            "is_neural": is_neural,
            "seq_kwargs": seq_kwargs,
        }

        # Update web status — advance model_version BEFORE the post-retrain
        # forecast so its log_forecast call carries the new tag.
        if self.web_app:
            status = self.web_app.state.appstate.experiment_statuses.get(exp_cfg.name)
            if status:
                status.best_model = prod_model_name
                status.model_version = model_version
                status.last_benchmark_timestamp = trained_at.isoformat()
                status.last_benchmark_status = "completed"
                status.last_error = None  # Clear any previous error

        # Persist to disk so a restart can skip the immediate retrain for
        # this experiment and start publishing from the same weights.
        self._persist_cached_model(exp_cfg.name)

        # Publish HA lifecycle sensor so automations can fire on retrain.
        # Reuses the trained_at timestamp computed above so this sensor's
        # state, model_version, and the forecast_log model_version tag
        # all match.
        try:
            await self._publish_lifecycle_sensor(
                exp_cfg, "retrain", "completed",
                {
                    "model": prod_model_name,
                    "model_version": model_version,
                },
            )
        except Exception:
            pass

        # Also run a forecast immediately after retrain. Reserve the
        # per-experiment forecast slot first — without it a
        # concurrently-scheduled _forecast_single could publish in
        # parallel with this call, double-writing sensors and
        # forecast_log rows for the same minute (audit F15). If a
        # scheduled forecast is already mid-flight, skip ours — the
        # running one re-reads the cache entry we just stored.
        if not self._forecast_running.get(exp_cfg.name, False):
            self._forecast_running[exp_cfg.name] = True
            try:
                await self._forecast_with_cached(exp_cfg.name)
            finally:
                self._forecast_running[exp_cfg.name] = False
        else:
            logger.info(
                f"  Skipping post-retrain forecast for {exp_cfg.name} — "
                f"a scheduled forecast is already running"
            )

    @staticmethod
    def _cached_model_dir(exp_name: str) -> Path:
        """Return the per-experiment cache directory, slugifying the name
        so odd characters in experiment IDs can't escape the base path."""
        import re
        safe = re.sub(r"[^A-Za-z0-9_-]", "_", exp_name)
        return Path("/data/ml_forecast_lab/models") / safe

    def _persist_cached_model(self, exp_name: str) -> None:
        """Serialise the in-memory cached production model to disk.

        Called at the tail of _retrain_and_cache. Writes two files to
        /data/ml_forecast_lab/models/<exp>/:
            model.bin       — backend-defined binary (pickle / torch.save)
            cache_meta.json — feature_cols, trained_at, model_version,
                              is_neural, window_size, addon_version

        Before overwriting, the previous champion (if any) is moved into
        a ``previous/`` sub-directory so a regressive retrain can be
        rolled back via the API / Roll back button. Only one generation
        of previous weights is kept to bound disk usage on an SD card.

        Swallows and logs all errors: a failed persist must never break
        the retrain path. The live _cached_models dict is the source of
        truth at runtime; disk is only read on startup.
        """
        import json
        import shutil
        cache = self._cached_models.get(exp_name)
        if not cache:
            return
        try:
            model_dir = self._cached_model_dir(exp_name)
            model_dir.mkdir(parents=True, exist_ok=True)

            model_bin = model_dir / "model.bin"
            meta_file = model_dir / "cache_meta.json"

            # Archive the current champion into previous/ before we
            # overwrite it. Single-generation cap keeps SD-card writes
            # bounded — older snapshots are silently dropped.
            try:
                if model_bin.exists() and meta_file.exists():
                    prev_dir = model_dir / "previous"
                    prev_dir.mkdir(parents=True, exist_ok=True)
                    for fname in ("model.bin", "cache_meta.json"):
                        src = model_dir / fname
                        dst = prev_dir / fname
                        if src.exists():
                            if dst.exists():
                                dst.unlink()
                            shutil.copy2(src, dst)
                    logger.debug(
                        f"  Archived previous {exp_name} cache → {prev_dir}"
                    )
            except Exception as _e:
                logger.debug(
                    f"  Could not archive previous {exp_name} cache: {_e}"
                )

            # Write-then-rename so a crash mid-save can't leave a torn
            # model.bin paired with the previous (matching-schema) meta
            # — the restore path would load it silently (audit F16).
            # The meta JSON below already uses the same pattern.
            model_bin_tmp = model_dir / "model.bin.tmp"
            cache["model"].save(str(model_bin_tmp))
            model_bin_tmp.replace(model_bin)

            meta = _cache_meta(cache)
            tmp = meta_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(meta, indent=2))
            tmp.replace(meta_file)
            logger.info(
                f"  Persisted cached {cache['model_name']} for {exp_name} "
                f"→ {model_dir}"
            )
        except Exception as e:
            logger.warning(
                f"  Failed to persist cached model for {exp_name}: {e}",
                exc_info=True,
            )

    def _restore_cached_models(self) -> None:
        """On startup, reload any production models a previous run left
        on disk so the first forecast cycle after restart can use them
        immediately instead of waiting for a fresh retrain to finish.

        Silently ignores missing / corrupt / schema-mismatched entries;
        main_loop's cache-freshness check will schedule a cold-start
        retrain for any experiment that didn't restore.
        """
        import json
        if not self.config or not self.config.experiments:
            return

        # Derived from _cached_model_dir so the two can't disagree on where
        # the cache lives.
        base_dir = self._cached_model_dir("_").parent
        if not base_dir.exists():
            return

        restored = 0
        for exp_cfg in self.config.experiments:
            if exp_cfg.mode != "production":
                continue
            model_dir = self._cached_model_dir(exp_cfg.name)
            meta_file = model_dir / "cache_meta.json"
            model_bin = model_dir / "model.bin"
            if not meta_file.exists() or not model_bin.exists():
                continue
            try:
                meta = json.loads(meta_file.read_text())
                # v2.37: cache schema bumped to 2 after the PF1-PF9 neural
                # fixes (see docs/investigations/2026-05-neural-pv.md). Old
                # schema=1 caches were trained against the biased RevIN /
                # degenerate anchors / collapsed backcasts, so loading them
                # would just re-publish the broken forecasts that PF1-PF9
                # were designed to fix. Force re-train by ignoring them.
                if meta.get("schema_version") != CACHE_SCHEMA_VERSION:
                    logger.info(
                        f"  Cached model for {exp_cfg.name} has schema "
                        f"v{meta.get('schema_version')}, ignoring (this "
                        f"version requires schema_version="
                        f"{CACHE_SCHEMA_VERSION} — a fresh "
                        f"benchmark + retrain will be scheduled)"
                    )
                    continue
                if not _label_rule_current(exp_cfg, meta):
                    logger.info(
                        f"  Cached model for {exp_cfg.name} was trained on "
                        f"labels from an earlier cumulative-conversion rule "
                        f"(v{meta.get('label_rule', 1)}, now "
                        f"v{LABEL_RULE_VERSION}); ignoring it so a retrain "
                        f"builds one on the current labels"
                    )
                    continue

                model_name = meta["model_name"]
                model = self.model_registry.create(model_name)
                model.load(str(model_bin))
                # A copy saved before v2.62.0 carries the 48-step default.
                _apply_seasonal_period(model, exp_cfg, self.config)

                # v2.52.3: disk holds whatever generation last persisted
                # successfully, which is not necessarily the configured
                # champion — a rollback to a different backend is one
                # legitimate cause, a retrain whose save failed is another.
                # Still served (rejecting would undo a rollback on every
                # restart), but never silently.
                configured = getattr(exp_cfg, "production_model", None)
                if configured and configured != model_name:
                    logger.warning(
                        f"  Restored cached model for {exp_cfg.name} is "
                        f"{model_name}, but production_model is {configured} "
                        f"— serving {model_name} until the next scheduled "
                        f"retrain trains {configured} (expected after a "
                        f"rollback; otherwise the last retrain's save failed "
                        f"— check earlier 'Failed to persist' warnings)"
                    )

                entry = _cache_entry_from_meta(meta, model, exp_cfg)
                trained_at = entry["trained_at"]
                self._cached_models[exp_cfg.name] = entry
                # The dashboard is updated by _sync_restored_models_to_ui
                # once the web app exists (it doesn't yet at this point).
                age_m = (datetime.now(timezone.utc) - trained_at).total_seconds() / 60
                logger.info(
                    f"  Restored cached {model_name} for {exp_cfg.name} "
                    f"(trained {age_m:.0f}m ago, addon "
                    f"v{meta.get('addon_version', '?')})"
                )
                restored += 1
            except Exception as e:
                logger.warning(
                    f"  Failed to restore cached model for {exp_cfg.name}: {e}",
                    exc_info=True,
                )

        if restored:
            logger.info(
                f"Restored {restored} cached production model(s) from disk — "
                f"skipping immediate retrain for these experiments"
            )

    def _sync_restored_models_to_ui(self) -> None:
        """v2.52.7: show restored production models on the dashboard.

        ``_restore_cached_models`` runs before the web app exists, so its
        old status mirror never ran: an experiment with a restored model
        but no saved benchmark result showed "Pending" and no model while
        it forecast normally. Fills only what the saved benchmark left
        unset; ``model_version`` is set only when ``best_model`` is the
        deployed model.
        """
        if not self.web_app:
            return
        statuses = self.web_app.state.appstate.experiment_statuses
        for name, entry in self._cached_models.items():
            st = statuses.get(name)
            if st is None:
                continue
            # model_version is the default analytics filter when the
            # selected model is best_model, so it must belong to that model.
            if not st.best_model:
                st.best_model = entry.get("model_name")
            if entry.get("model_version") and st.best_model == entry.get("model_name"):
                st.model_version = entry["model_version"]
            if st.last_benchmark_status == "pending":
                st.last_benchmark_status = "completed"
                trained_at = entry.get("trained_at")
                if trained_at is not None and not st.last_benchmark_timestamp:
                    st.last_benchmark_timestamp = trained_at.isoformat()

    def _rollback_cached_model(self, exp_name: str) -> tuple[bool, Optional[str]]:
        """Roll a regressive retrain back to the previous champion.

        Looks for ``previous/`` in the per-experiment cache dir. If
        present, swaps current ↔ previous on disk and re-loads the
        in-memory cache. Returns ``(success, message)``.
        """
        import json
        import shutil
        if not self.model_registry:
            return False, "Model registry not initialised"
        if not self.config:
            return False, "Config not loaded"
        exp_cfg = next(
            (e for e in self.config.experiments if e.name == exp_name), None,
        )
        if exp_cfg is None:
            return False, "Experiment not found"

        model_dir = self._cached_model_dir(exp_name)
        prev_dir = model_dir / "previous"
        prev_bin = prev_dir / "model.bin"
        prev_meta = prev_dir / "cache_meta.json"
        if not prev_bin.exists() or not prev_meta.exists():
            return False, "No previous version on disk to roll back to"
        # v2.55.0: the generation a retrain displaced may predate the label
        # rule; restore would reject it at the next restart anyway, and until
        # then it would be fed lags on a different scale.
        try:
            prev_meta_data = json.loads(prev_meta.read_text())
        except Exception as e:
            return False, f"Previous version's metadata is unreadable: {e}"
        if not _label_rule_current(exp_cfg, prev_meta_data):
            return False, (
                "The previous version was trained on labels from an earlier "
                "release and can't be restored"
            )

        try:
            # Swap: current → previous_tmp, previous → current, previous_tmp → previous.
            # Keeps the rollback symmetric so it can be performed again
            # (toggling between two generations).
            tmp_dir = model_dir / "_swap_tmp"
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)
            tmp_dir.mkdir(parents=True, exist_ok=True)
            for fname in ("model.bin", "cache_meta.json"):
                src = model_dir / fname
                if src.exists():
                    shutil.move(str(src), str(tmp_dir / fname))
            for fname in ("model.bin", "cache_meta.json"):
                src = prev_dir / fname
                if src.exists():
                    shutil.move(str(src), str(model_dir / fname))
            for fname in ("model.bin", "cache_meta.json"):
                src = tmp_dir / fname
                if src.exists():
                    shutil.move(str(src), str(prev_dir / fname))
            shutil.rmtree(tmp_dir, ignore_errors=True)
        except Exception as e:
            return False, f"Swap failed: {e}"

        # Re-load into the live cache.
        try:
            meta = json.loads((model_dir / "cache_meta.json").read_text())
            model_name = meta["model_name"]
            model = self.model_registry.create(model_name)
            model.load(str(model_dir / "model.bin"))
            _apply_seasonal_period(model, exp_cfg, self.config)
            self._cached_models[exp_name] = _cache_entry_from_meta(
                meta, model, exp_cfg,
            )
            if self.web_app:
                status = self.web_app.state.appstate.experiment_statuses.get(exp_name)
                if status:
                    status.best_model = model_name
                    status.model_version = meta["model_version"]
                    status.last_benchmark_timestamp = meta["trained_at"]
                    status.last_error = None
            logger.info(
                "Rolled back %s to previous champion %s (trained %s)",
                exp_name, model_name, meta["trained_at"],
            )
            return True, f"Rolled back to {model_name} trained {meta['trained_at']}"
        except Exception as e:
            return False, f"Rollback restore failed: {e}"

    def _reset_cached_model(self, exp_name: str) -> None:
        """Drop the trained model for *exp_name* from memory and disk.

        Used when an experiment's target sensor is replaced: the cached model
        (keyed by experiment name, not by target) was trained on the old
        signal, so leaving it in place would let a forecast cycle publish
        predictions for the new sensor from the wrong weights. Removing both
        the live ``_cached_models`` entry and the persisted weights — including
        the ``previous/`` rollback generation, which is equally stale — forces
        a clean retrain. Best-effort: a failed disk delete is logged, never
        raised, so it can't break the target-replace request.
        """
        import shutil
        self._cached_models.pop(exp_name, None)
        try:
            model_dir = self._cached_model_dir(exp_name)
            if model_dir.exists():
                shutil.rmtree(model_dir, ignore_errors=True)
                logger.info(f"Cleared cached model for '{exp_name}' at {model_dir}")
        except Exception as e:
            logger.warning(f"Could not remove cached model dir for {exp_name}: {e}")

    async def _run_forecast_cycle(self):
        """
        Forecast cycle: use cached models for fast inference + publish sensors.
        If no cached model exists, skip (retrain cycle will create one).
        """
        try:
            await self.load_config()
            for exp_cfg in self.config.experiments:
                if exp_cfg.mode != "production":
                    continue
                if exp_cfg.name not in self._cached_models:
                    logger.debug(f"  No cached model for {exp_cfg.name} — waiting for retrain")
                    continue
                self._forecast_running[exp_cfg.name] = True
                try:
                    await self._forecast_with_cached(exp_cfg.name)
                except Exception as e:
                    logger.error(f"Forecast failed for {exp_cfg.name}: {e}", exc_info=True)
                finally:
                    self._forecast_running[exp_cfg.name] = False
        except Exception as e:
            logger.error(f"Error in forecast cycle: {e}", exc_info=True)

    async def _maintain_stored_forecasts(self, exp_cfg) -> None:
        """v2.57.0: backfill and prune the stored forecasts behind each of
        ``exp_cfg``'s ``history_source: stored_forecast`` covariates
        (``HistoryDB.maintain_stored_forecasts``). They are kept for the
        longest ``days_history`` among every experiment whose covariates read
        the same forecast, plus a day, since the store is shared."""
        if not self.history_db:
            return
        from ml_forecast_lab.config import stored_forecast_source

        def _sources(exp):
            out = set()
            for c in (getattr(exp, "covariates", None) or []):
                if getattr(c, "history_source", "sensor") == "stored_forecast":
                    out.add(stored_forecast_source(
                        c.entity, getattr(c, "future_attribute", "forecast"),
                        getattr(c, "future_value_key", None),
                    ))
            return out

        mine = _sources(exp_cfg)
        if not mine:
            return
        experiments = list(getattr(self.config, "experiments", None) or [exp_cfg])
        for source in sorted(mine):
            keep = max(
                int(getattr(e, "days_history", 0) or 0)
                for e in experiments + [exp_cfg] if source in _sources(e)
            ) + 1
            try:
                res = await asyncio.to_thread(
                    self.history_db.maintain_stored_forecasts, source, keep,
                )
                if res.get("copied") or res.get("pruned"):
                    logger.info(
                        f"  stored forecasts for {source}: copied "
                        f"{res.get('copied', 0)} from the Forecast Comparison, "
                        f"pruned {res.get('pruned', 0)} older than {keep}d"
                    )
            except Exception as e:
                logger.warning(f"  stored-forecast maintenance failed for {source}: {e}")

    async def _capture_external_forecast(
        self, exp_cfg, issued_at: datetime, ds_future: pd.DatetimeIndex,
    ) -> None:
        """Snapshot each configured third-party forecast for head-to-head
        scoring on the experiment's "External Comparison" tab.

        For every entry in ``exp_cfg.external_forecasts``:

        - ``state`` mode: read the external entity's current state and append
          a single grid point to its cached-history table (``store_history``),
          then prune that table to ``max_age`` days. Accumulated over cycles
          this builds the external series the same way actuals are cached —
          independent of HA recorder retention.
        - ``attribute`` mode: resolve the trajectory onto this cycle's forecast
          grid (reusing the covariate ``fetch_future`` resolver, which handles
          list-of-dict / date-dict attributes and the ``weather.get_forecasts``
          service shape) and log it to ``external_forecast_log`` under the
          entity as ``source`` so a per-lead-time comparison is possible.
          Note: ``fetch_future`` interpolates / edge-fills onto the grid, so
          targets beyond the external source's own horizon are forward-filled;
          the comparison surfaces per-lead sample counts so that fill is
          visible.
        """
        externals = getattr(exp_cfg, "external_forecasts", None) or []
        if not externals or not self.ha_interface or not self.history_db:
            return

        issued_naive = (
            issued_at.replace(tzinfo=None)
            if issued_at.tzinfo is not None else issued_at
        )

        for spec in externals:
            entity = getattr(spec, "entity_id", None)
            if not entity:
                continue
            mode = getattr(spec, "mode", "state") or "state"
            try:
                if mode == "attribute":
                    attr_name = getattr(spec, "attribute", "forecast") or "forecast"
                    value_key = getattr(spec, "value_key", None)
                    from ml_forecast_lab.covariates import CovariateResolver

                    resolver = getattr(self, "covariate_resolver", None)
                    if resolver is None:
                        resolver = CovariateResolver(
                            self.ha_interface, history_db=self.history_db,
                        )
                    cov_cfg = {
                        "entity_id": entity,
                        "future_attribute": attr_name,
                        "future_value_key": value_key,
                    }
                    # v2.57.0: only targets inside the source's own span.
                    # Resolving onto the grid holds the last point across the
                    # rest of the horizon (and the first back to its start);
                    # those are values the source never forecast, and logging
                    # them scored it at leads it does not cover — and they
                    # would reach a covariate's stored-forecast history.
                    from ml_forecast_lab.covariates import align_future_points
                    points = await resolver.fetch_future_points(cov_cfg)
                    if points is None or points.empty:
                        continue
                    series = align_future_points(points, ds_future).dropna()
                    series = _within_points_span(series, points)
                    if series.empty:
                        continue
                    targets = [
                        pd.Timestamp(t).to_pydatetime() for t in series.index
                    ]
                    targets = [
                        t.replace(tzinfo=None) if t.tzinfo is not None else t
                        for t in targets
                    ]
                    values = [float(v) for v in series.values]

                    # Determine the forecast's TRUE issue time by content, not
                    # by HA ``last_updated`` (which on many integrations — e.g.
                    # Solcast recomputing "now" every few minutes — bumps far
                    # more often than the forecast refreshes, making the lead
                    # look short). A forecast is a *new issuance* only when its
                    # values for the targets it shares with the last logged
                    # trajectory have changed; otherwise it's the same forecast
                    # and we keep its original issued_at (skip re-logging). So
                    # issued_at = this capture time only when the content is new
                    # — accurate to within the capture cadence.
                    new_traj = {
                        t.strftime("%Y-%m-%d %H:%M:%S"): round(v, 4)
                        for t, v in zip(targets, values)
                    }
                    last_traj = await asyncio.to_thread(
                        self.history_db.get_last_external_trajectory,
                        exp_cfg.name, spec.source_key,
                    )
                    if last_traj:
                        overlap = [k for k in new_traj if k in last_traj]
                        unchanged = bool(overlap) and all(
                            abs(new_traj[k] - round(float(last_traj[k]), 4))
                            <= max(1e-4, 0.005 * abs(new_traj[k]))
                            for k in overlap
                        )
                        if unchanged:
                            logger.debug(
                                "  External forecast (attr) for %s: %s content "
                                "unchanged — same issuance, skipping re-log.",
                                exp_cfg.name, entity,
                            )
                            continue

                    n = await asyncio.to_thread(
                        self.history_db.log_external_forecast,
                        experiment=exp_cfg.name,
                        source=spec.source_key,
                        issued_at=issued_naive,
                        targets=targets,
                        values=values,
                    )
                    if n:
                        logger.info(
                            f"  Logged {n} external_forecast_log rows for "
                            f"{exp_cfg.name} ({entity}.{attr_name}); "
                            f"new issuance at {issued_naive}"
                        )
                else:  # state mode
                    from ml_forecast_lab.ha_interface import state_to_float

                    raw = await self.ha_interface.get_state(entity, default=None)
                    val = state_to_float(raw)
                    if val is None:
                        logger.debug(
                            f"  External forecast (state) for {exp_cfg.name}: "
                            f"{entity} state {raw!r} not numeric"
                        )
                        continue
                    table = self.history_db.safe_table_name(entity)
                    df = pd.DataFrame({"ds": [issued_naive], "value": [float(val)]})
                    await asyncio.to_thread(self.history_db.store_history, table, df)
                    # Retention: keep the external cache bounded like
                    # actuals — and at the largest max_age among every
                    # experiment sharing this entity, since state-mode
                    # externals live in the same `safe_table_name`
                    # namespace as targets.
                    oldest = datetime.now(timezone.utc).replace(tzinfo=None) \
                        - timedelta(
                            days=self._retention_days_for_table(table),
                        )
                    await asyncio.to_thread(
                        self.history_db.cleanup, table, oldest,
                    )
            except Exception as e:
                logger.warning(
                    f"  External forecast capture failed for "
                    f"{exp_cfg.name} / {entity}: {e}"
                )

    async def _conformal_bands(
        self,
        exp_cfg,
        y_pred: np.ndarray,
        ds_future: pd.DatetimeIndex,
        model_name: str,
        issued_at: Optional[datetime] = None,
        level: Optional[float] = None,
    ) -> Optional[ConformalBands]:
        """The split-conformal band for a forecast, or None during cold start.

        v2.52.2: extracted unchanged from ``_publish_forecast_sensors`` so
        the replay tool computes bands through the same code. The caller
        owns the production-mode / history-DB gate and the error handling.

        v2.60.0: each step is sized from the errors every retrain of
        ``model_name`` made at that step's lead, inside the lookback window.
        From v2.24.0 the errors were those of the current retrain alone,
        which exist only at the leads that have elapsed since it: with a
        daily retrain most of the horizon took one width from the short
        leads, and the band held far fewer outcomes than its level.
        ``issued_at`` is the instant ``log_forecast`` will measure this
        forecast's leads from; without it the forecast is taken as issued
        during the interval before its first step.
        """
        # v2.55.0: with load_subtract, residuals against the target after
        # subtraction — the raw target's sized the band from the subtracted
        # loads.
        actuals_table = self.history_db.actuals_table_for(exp_cfg)
        target_level = (
            level
            if level is not None
            else float(getattr(exp_cfg, 'conformal_coverage', 0.8))
        )
        # v2.52.4: a cumulative target logs per-interval deltas, so its
        # residuals are taken against the actuals deltas, not the raw
        # counter — the bands were sized from the running daily total.
        source_is_cumulative = bool(
            getattr(exp_cfg, "source_is_cumulative", False)
        )
        asymmetric = _interval_is_asymmetric(exp_cfg)
        # ``signed`` is passed only when set, so a symmetric experiment's
        # query — and its replay-bundle key — is unchanged.
        _cq_extra = {"signed": True} if asymmetric else {}
        # Offloaded: this query joins forecast_log against the
        # actuals grid and scales with both; running it inline
        # froze the event loop (web UI + scheduler) for the
        # duration of every publish cycle (audit F3).
        cq = await asyncio.to_thread(
            self.history_db.get_conformal_quantiles,
            exp_cfg.name,
            actuals_table,
            level=target_level,
            model_name=model_name,
            interval_minutes=exp_cfg.interval_minutes,
            source_is_cumulative=source_is_cumulative,
            **_cq_extra,
        )
        quantiles = cq.get("quantiles") or {}
        fallback = cq.get("fallback_quantile")
        if fallback is None:
            return None
        bucket_min = max(1, int(exp_cfg.interval_minutes))
        # v2.60.0: each step's lead as log_forecast stores it, in the
        # buckets the query groups by (SQLite's integer division truncates
        # towards zero, hence np.fix). Measured from the start of the
        # interval before the first step, as it was, step k read the
        # errors logged for step k+1, and the last step found none.
        if issued_at is None:
            lead_min_arr = np.arange(len(ds_future), dtype=int) * bucket_min
        else:
            from ml_forecast_lab.db import HistoryDB
            issued_ref = pd.Timestamp(issued_at)
            if ds_future.tz is None and issued_ref.tzinfo is not None:
                issued_ref = issued_ref.tz_convert("UTC").tz_localize(None)
            elif ds_future.tz is not None and issued_ref.tzinfo is None:
                issued_ref = issued_ref.tz_localize("UTC")
            lead_min_arr = np.array([
                HistoryDB.lead_minutes(issued_ref, ts) for ts in ds_future
            ], dtype=int)
        lead_buckets = np.fix(lead_min_arr / bucket_min).astype(int) * bucket_min
        q_vec = np.array([
            quantiles.get(int(b), fallback)
            for b in lead_buckets
        ], dtype=float)
        y_pred_upper = (y_pred + q_vec).astype(np.float32)
        y_pred_lower = (y_pred - q_vec).astype(np.float32)
        shape = "symmetric"
        if asymmetric:
            # v2.58.0: lower and upper offsets from past signed errors made
            # when the forecast was of similar size. Falls back to the
            # symmetric band above until enough pairs are calibrated.
            # v2.60.0: and scaled by the usual size of an error at each
            # step's lead, where the pairs carry their lead.
            from ml_forecast_lab.benchmark.horizon import (
                level_conditioned_offsets,
            )
            signed = cq.get("signed_residuals") or []
            pairs = np.asarray(signed, dtype=float).reshape(
                -1, len(signed[0]) if signed else 3,
            )
            by_lead = (
                {"lead": pairs[:, 2], "new_lead": lead_buckets}
                if pairs.shape[1] >= 3 else {}
            )
            offsets = level_conditioned_offsets(
                pairs[:, 0], pairs[:, 1], np.asarray(y_pred, dtype=float),
                [(1.0 - target_level) / 2.0, (1.0 + target_level) / 2.0],
                **by_lead,
            )
            if offsets is not None:
                y_pred_lower = (y_pred + offsets[:, 0]).astype(np.float32)
                y_pred_upper = (y_pred + offsets[:, 1]).astype(np.float32)
                # The band always contains the point forecast.
                y_pred_lower = np.minimum(y_pred_lower, y_pred).astype(np.float32)
                y_pred_upper = np.maximum(y_pred_upper, y_pred).astype(np.float32)
                q_vec = ((y_pred_upper - y_pred_lower) / 2.0).astype(float)
                shape = "asymmetric"
        if (
            getattr(exp_cfg, "source_is_cumulative", False)
            or (asymmetric and getattr(exp_cfg, "target_is_nonnegative", False))
        ):
            # Only where the band would go negative; the clip does not
            # construct the band.
            y_pred_lower = np.maximum(y_pred_lower, 0.0)
        versions = int(cq.get("versions") or 0)
        logger.info(
            f"  Conformal {int(target_level*100)}% band ({shape}): "
            f"n={cq.get('total_samples', 0)} residuals from "
            f"{versions} retrain(s), "
            f"median width={float(np.median(y_pred_upper - y_pred_lower)):.3f}"
        )
        return ConformalBands(
            level=target_level,
            q_vec=q_vec,
            upper=y_pred_upper,
            lower=y_pred_lower,
            total_samples=int(cq.get("total_samples", 0)),
            pooled_versions=versions > 1,
        )

    async def _publish_forecast_sensors(
        self,
        exp_cfg,
        y_pred: np.ndarray,
        ds_future: pd.DatetimeIndex,
        model_name: str,
        last_trained_iso: str,
        extra_main_attrs: Optional[dict] = None,
        y_pred_upper: Optional[np.ndarray] = None,
        y_pred_lower: Optional[np.ndarray] = None,
        interval_level: Optional[float] = None,
        issued_at: Optional[datetime] = None,
    ) -> bool:
        """Publish forecast sensors to Home Assistant.

        Always publishes:

        - ``_forecast``: per-interval forecast curve (main sensor)
        - ``_cumulative``: integrated forecast. Semantics derived from the
          experiment config — if ``source_is_cumulative`` and ``reset_daily``
          are both set, resets at local midnight and is seeded with the
          current target value so the curve stays continuous with actuals.
          Otherwise a running ``cumsum`` from zero across the horizon.
        - ``_upper_{pct}`` / ``_lower_{pct}``: conformal interval bounds
          (pct = level*100).

        v2.52.7: a sensor with no value this cycle — ``_cumulative`` for
        signed predictions, the bands before calibration — is posted as
        ``unknown`` with a ``status`` attribute instead of being left out,
        so it survives an HA restart and a dashboard can show why.

        Conditionally publishes ``_interval``: per-interval increments (only
        when ``source_is_cumulative`` — otherwise duplicates ``_forecast``).

        ``issued_at`` is the instant the forecast counts as issued: the
        clock when omitted, as in production. A forecast computed for an
        explicit instant is published as issued then, so its leads are
        those a replay of it measures (v2.60.0).

        Returns True when every sensor post succeeded.
        """
        if not self.ha_interface:
            logger.warning(
                f"  Skipping sensor publish for {exp_cfg.name}: no HA interface"
            )
            return False
        if len(y_pred) == 0:
            logger.warning(
                f"  Skipping sensor publish for {exp_cfg.name}: "
                f"forecast array is empty"
            )
            return False

        # The post-hoc "clear_sky_ghi = 0 → y_pred = 0" hard clamp from
        # v2.27.8 used to live here. It was removed in v2.27.9 after
        # the train-/inference-side fix in features.build_features and
        # _run_recursive_forecast: the model now sees physics-gated lag
        # features during both training and recursive inference, so its
        # own learned response produces near-zero at night — no
        # post-processing needed. Leaving the clamp in would mask real
        # model errors at dusk/dawn and create a visible cliff.

        # One timestamp shared across log_forecast, every sensor's attrs,
        # and the cumulative sensor's "today" partition — so within a single
        # publish cycle every downstream consumer sees the same issuance
        # instant. Without this the forecast_log's issued_at, the cumulative
        # reset-daily boundary, and each sensor's HA last_updated all drift
        # apart by the time the sequential awaits complete.
        if issued_at is None:
            issued_at = datetime.now(timezone.utc)
        elif issued_at.tzinfo is None:
            issued_at = issued_at.replace(tzinfo=timezone.utc)
        issued_at_iso = issued_at.isoformat()

        units = await self._resolve_units(exp_cfg)
        publish_name = exp_cfg.publish_name or exp_cfg.name
        prefix = exp_cfg.publish_prefix
        base_entity = f"sensor.{prefix}{publish_name}"
        future_periods = len(y_pred)
        extra_main_attrs = extra_main_attrs or {}

        # Ensure ds_future is tz-aware UTC. The upstream pipeline strips
        # timezones to keep the SQLite cache and pandas operations naive,
        # but `isoformat()` on a naive Timestamp produces a string with no
        # timezone marker (e.g. "2026-04-09T20:00:00"). JavaScript's
        # `new Date(...)` then interprets such strings as LOCAL time, which
        # introduces a UTC-offset shift in dashboard charts (e.g. ~1h in BST,
        # 5h in EST). Localizing to UTC here makes `isoformat()` emit
        # "...+00:00" so JS converts it back to local time correctly.
        if ds_future.tz is None:
            ds_future_aware = ds_future.tz_localize("UTC")
        else:
            ds_future_aware = ds_future.tz_convert("UTC")

        # Per-interval forecast list (used by main + interval sensors)
        forecast_list = [
            {"datetime": ts.isoformat(), "value": round(float(val), 4)}
            for ts, val in zip(ds_future_aware, y_pred)
        ]
        next_val = round(float(y_pred[0]), 4)

        unit_str = f" {units}" if units else ""
        horizon_min = future_periods * exp_cfg.interval_minutes
        horizon_hours = horizon_min / 60.0
        logger.info(
            f"Publishing forecast for {exp_cfg.name}: "
            f"base={base_entity}, model={model_name}, "
            f"horizon={future_periods}×{exp_cfg.interval_minutes}min "
            f"({horizon_hours:.1f}h), next={next_val}{unit_str}"
        )

        # Auto-compute conformal 80% interval bands when bounds aren't
        # provided explicitly and we have a residual history.
        #
        # NOTE on method: this is split conformal prediction with a
        # rolling residual buffer (capped at `max_age_days=14`), NOT
        # ACI / Gibbs-Candès (2021) or any other adaptive variant —
        # there is no α_t update step, no γ-step, no exponential
        # reweighting. Quantiles come from deployed forecast / actual
        # pairs in forecast_log so no extra model fit is required. The
        # cost is that residuals aren't strictly exchangeable (trend,
        # weekly seasonality, regime shifts) so finite-sample coverage
        # is approximate; the realised-coverage diagnostic on the
        # Forecast Accuracy tab is the user-visible signal that the
        # bands need recalibrating. Cold-start returns no quantiles →
        # bands are posted as unknown (v2.52.7) until the residual buffer
        # fills, which surfaces as "point-only forecast" in the UI.
        # See DOCS.md "Conformal band calibration" for how the buffer
        # behaves across retrains.
        if (
            y_pred_upper is None
            and y_pred_lower is None
            and self.history_db
            and exp_cfg.mode == "production"
        ):
            try:
                bands = await self._conformal_bands(
                    exp_cfg, y_pred, ds_future, model_name,
                    issued_at=issued_at, level=interval_level,
                )
                if bands is not None:
                    y_pred_upper, y_pred_lower = bands.upper, bands.lower
                    interval_level = bands.level
            except Exception as e:
                logger.warning(f"  Conformal band computation failed: {e}", exc_info=True)

        # Optional conformal interval lists. Both arrays must be present
        # and sized to y_pred to be considered valid.
        have_intervals = (
            y_pred_upper is not None
            and y_pred_lower is not None
            and len(y_pred_upper) == len(y_pred)
            and len(y_pred_lower) == len(y_pred)
        )
        upper_list: list = []
        lower_list: list = []
        if have_intervals:
            upper_list = [
                {"datetime": ts.isoformat(), "value": round(float(val), 4)}
                for ts, val in zip(ds_future_aware, y_pred_upper)
            ]
            lower_list = [
                {"datetime": ts.isoformat(), "value": round(float(val), 4)}
                for ts, val in zip(ds_future_aware, y_pred_lower)
            ]

        if forecast_list:
            vals = [p["value"] for p in forecast_list]
            logger.debug(
                f"  Forecast attribute: {len(forecast_list)} points, "
                f"dt[0]={forecast_list[0]['datetime']}, "
                f"dt[-1]={forecast_list[-1]['datetime']}, "
                f"val range=[{min(vals):.4f}, {max(vals):.4f}]"
            )

        # --- Log forecast evolution (non-blocking) ---------------------------
        if self.history_db and exp_cfg.mode == "production":
            try:
                forecast_type = (
                    "retrain" if extra_main_attrs.get("train_time_seconds")
                    else "cached"
                )
                # Tag each row with the training timestamp of the cached
                # model so analytics queries segregate pre- and post-
                # retrain cycles under the same model_name.
                cached = self._cached_models.get(exp_cfg.name) or {}
                model_version = cached.get("model_version")
                n_logged = await asyncio.to_thread(
                    self.history_db.log_forecast,
                    experiment=exp_cfg.name,
                    issued_at=issued_at,
                    targets=ds_future_aware.tolist(),
                    predictions=y_pred.tolist(),
                    model_name=model_name,
                    forecast_type=forecast_type,
                    upper_bounds=(
                        y_pred_upper.tolist() if have_intervals else None
                    ),
                    lower_bounds=(
                        y_pred_lower.tolist() if have_intervals else None
                    ),
                    model_version=model_version,
                )
                # One INFO line per cycle so the operator can see
                # forecast_log actually accumulating — without this,
                # "why is my Forecast Accuracy chart empty?" had no
                # observable signal in the add-on logs. Keep it concise;
                # runs 48x/day/experiment at 30-min cadence.
                if n_logged:
                    extras = [f"model={model_name}", forecast_type]
                    if model_version:
                        extras.append(f"v={model_version}")
                    if have_intervals:
                        extras.append("bands")
                    logger.info(
                        f"  Logged {n_logged} forecast_log rows "
                        f"for {exp_cfg.name} ({', '.join(extras)})"
                    )
            except Exception as e:
                logger.warning(f"Failed to log forecast evolution: {e}")

        # --- Capture the external (third-party) forecast ---------------------
        # Logged at the SAME issuance instant as the app's own forecast so the
        # External Comparison tab scores like-for-like cycles. Production-only
        # and best-effort — a flaky external sensor never blocks publishing.
        if (
            self.history_db
            and exp_cfg.mode == "production"
            and getattr(exp_cfg, "external_forecasts", None)
        ):
            try:
                await self._capture_external_forecast(
                    exp_cfg, issued_at, ds_future_aware,
                )
            except Exception as e:
                logger.warning(
                    f"Failed to capture external forecast for "
                    f"{exp_cfg.name}: {e}"
                )

        # Common attrs applied to every sensor in this cycle. Sharing
        # last_trained + issued_at lets the dashboard correlate bounds,
        # cumulative, and accuracy back to the same forecast issuance
        # even though HA assigns each entity its own last_updated.
        common_attrs = {
            "model": model_name,
            "last_trained": last_trained_iso,
            "issued_at": issued_at_iso,
        }

        # Build (entity_id, state, attrs) payloads synchronously; the
        # actual HTTP POSTs are fired together at the end so every sensor
        # lands at effectively the same HA last_updated.
        #
        # `skipped_sensors` captures conditionally-omitted entities with a
        # reason code so the end-of-cycle manifest log explains why an
        # entity's HA `last_updated` is stale ("no _upper_80 in the
        # payload this cycle → bands unavailable"), rather than leaving
        # the operator to guess between "failed" and "never attempted".
        payloads: list[tuple[str, str, dict]] = []
        skipped_sensors: list[tuple[str, str]] = []
        # v2.52.7: sensors posted as unknown this cycle, with the reason.
        unknown_sensors: list[tuple[str, str]] = []

        # --- 1. Main forecast sensor (always published) ----------------------
        main_attrs = {
            "friendly_name": f"{publish_name} Forecast",
            "unit_of_measurement": units,
            "icon": "mdi:chart-timeline-variant-shimmer",
            "state_class": "measurement",
            "forecast_periods": future_periods,
            "interval_minutes": exp_cfg.interval_minutes,
            "forecast": forecast_list,
            **common_attrs,
        }
        if have_intervals:
            main_attrs["forecast_upper"] = upper_list
            main_attrs["forecast_lower"] = lower_list
            if interval_level is not None:
                main_attrs["interval_level"] = interval_level
        main_attrs.update(extra_main_attrs)
        payloads.append((f"{base_entity}_forecast", str(next_val), main_attrs))

        # --- 2. Interval sensor (only when source is cumulative) ------------
        # When the source is already per-interval, _interval duplicates the
        # main _forecast sensor. Only meaningful when the forecast values
        # are interval deltas reconstructed from a cumulative source.
        if exp_cfg.source_is_cumulative:
            interval_attrs = {
                "friendly_name": f"{publish_name} Interval Forecast",
                "unit_of_measurement": units,
                "icon": "mdi:chart-bar",
                "state_class": "measurement",
                "interval_minutes": exp_cfg.interval_minutes,
                "forecast": forecast_list,
                **common_attrs,
            }
            payloads.append(
                (f"{base_entity}_interval", str(next_val), interval_attrs)
            )
        else:
            skipped_sensors.append(("_interval", "source_not_cumulative"))

        # --- 3. Cumulative sensor (always published) ------------------------
        # Behaviour is derived from source semantics rather than a separate
        # flag:
        #   source_is_cumulative + reset_daily → resets at local midnight
        #     and is seeded with the current target value so the forecast
        #     meets actuals at the join point, mirroring today-style HA
        #     energy sensors.
        #   otherwise → plain cumsum across the horizon anchored at zero
        #     (end-of-horizon projection, not a monotonic counter).
        if exp_cfg.source_is_cumulative and exp_cfg.reset_daily:
            try:
                from zoneinfo import ZoneInfo
                tz_name = (self.config.timezone if self.config else None) or "UTC"
                # v2.65.0: the day ends when the counter resets, at Home
                # Assistant's midnight, when the setting was left at UTC.
                # Not with load_subtract: today's use after subtraction is
                # kept by the configured zone's day (``_local_dates``), and
                # the seed below has to be of the same day.
                if not getattr(exp_cfg, "load_subtract", None):
                    tz_name = self._ha_zone_for_unset_timezone() or tz_name
                local_tz = ZoneInfo(tz_name)
            except Exception:
                local_tz = timezone.utc

            now_local_date = issued_at.astimezone(local_tz).date()
            today_seed = 0.0
            if getattr(exp_cfg, "load_subtract", None):
                # v2.55.0: the forecast is of the target after
                # load_subtract, so the curve starts from today's use after
                # subtraction. The target's own reading includes the
                # subtracted loads, which put the whole curve that far
                # above the forecast.
                net_today = self._net_today.get(exp_cfg.name)
                if net_today and net_today.get("date") == now_local_date:
                    today_seed = float(net_today["value"])
                else:
                    logger.warning(
                        f"  {exp_cfg.name}: no use after load_subtract "
                        f"recorded for today; the cumulative forecast "
                        f"starts from 0."
                    )
            elif exp_cfg.target_entity:
                live_seed: Optional[float] = None
                try:
                    raw = await self.ha_interface.get_state(
                        exp_cfg.target_entity, default=None,
                    )
                    if raw not in (None, "", "unknown", "unavailable"):
                        live_seed = float(raw)
                except Exception:
                    live_seed = None
                # v2.63.0: while the counter is stuck, its reading is
                # yesterday's total. The flag can be older than this tick
                # (a failed fetch leaves it), so it only applies while the
                # live state still holds the stuck reading.
                stuck_now = self._stuck_daily_counter.get(exp_cfg.name)
                if (stuck_now and live_seed is not None
                        and stuck_now.get("value") is not None):
                    from ml_forecast_lab.preprocessing import _same_reading
                    if _same_reading(live_seed, float(stuck_now["value"])):
                        live_seed = None
                        logger.warning(
                            f"  {exp_cfg.name}: {exp_cfg.target_entity} has "
                            f"not reset since midnight; the cumulative "
                            f"forecast starts from 0, not from its stale "
                            f"reading."
                        )
                if live_seed is not None:
                    today_seed = live_seed

            # v2.60.0: the reading covers the day up to issued_at, and the
            # slots need not start there. Each slot counts for the part of
            # it still to come: all of it, or less when the target has been
            # quiet and the slots start at an interval that is under way
            # or already over. When the first slot starts after issued_at,
            # the rest of the interval in progress has no slot of its own
            # and is valued at the first slot's rate. Before, every slot
            # was added whole and that remainder was left out.
            step = pd.Timedelta(minutes=exp_cfg.interval_minutes)
            issued_ts = pd.Timestamp(issued_at)
            to_come = [
                float(val) * min(max(
                    (ts + step - max(ts, issued_ts)) / step, 0.0), 1.0)
                for ts, val in zip(ds_future_aware, y_pred)
            ]
            in_progress = float(y_pred[0]) * min(max(
                (ds_future_aware[0] - issued_ts) / step, 0.0), 1.0)
            running_by_day: dict = {now_local_date: today_seed + in_progress}
            cum_list = []
            # Headline state = the projected end-of-today total (last forecast
            # point still within today's local date). Keeps the sensor's state
            # directly comparable to sensor.<target>_today at midnight rather
            # than landing mid-way through day-after-tomorrow.
            end_of_today_value = today_seed + in_progress
            for ts, val in zip(ds_future_aware, to_come):
                local_ts = ts.tz_convert(local_tz)
                day_key = local_ts.date()
                if day_key not in running_by_day:
                    running_by_day[day_key] = 0.0
                running_by_day[day_key] += float(val)
                cum_value = round(running_by_day[day_key], 4)
                if day_key == now_local_date:
                    end_of_today_value = cum_value
                cum_list.append({
                    "datetime": ts.isoformat(),
                    "value": cum_value,
                })

            cum_state = round(end_of_today_value, 4)
            cum_attrs = {
                "friendly_name": f"{publish_name} Cumulative Forecast",
                "unit_of_measurement": units,
                "icon": "mdi:chart-timeline-variant",
                # measurement (not total_increasing) — the state is a
                # per-cycle projection of today's end total, which fluctuates
                # as the seed grows and the remaining-forecast shrinks. It is
                # NOT a monotonic counter and should not be processed by HA's
                # long-term statistics engine as one.
                "state_class": "measurement",
                "forecast": cum_list,
                "resets_daily": True,
                "seeded_with": round(today_seed, 4),
                "end_of_today_value": cum_state,
                "end_of_horizon_value": (
                    round(cum_list[-1]["value"], 4) if cum_list else cum_state
                ),
                **common_attrs,
            }
        elif np.any(np.asarray(y_pred) < 0):
            cum_units = _energy_unit_for_power(units) or units
            # Signed predictions (e.g. net battery flow with PV export):
            # cumsum can drift unboundedly negative or positive and the
            # published "_cumulative" sensor stops matching the user's
            # mental model of the target. v2.52.7: posted as unknown with
            # the reason rather than omitted, which left the entity
            # missing after an HA restart.
            logger.debug(
                "No cumulative value for %s: signed predictions "
                "(min=%.3f) would produce unbounded drift in HA.",
                publish_name, float(np.min(y_pred)),
            )
            cum_state = "unknown"
            cum_attrs = {
                "friendly_name": f"{publish_name} Cumulative Forecast",
                # The unit the total has when there is one (see below).
                "unit_of_measurement": cum_units,
                "icon": "mdi:chart-line-stacked",
                "state_class": "measurement",
                "status": "signed_predictions",
                "resets_daily": False,
                **common_attrs,
            }
            unknown_sensors.append(("_cumulative", "signed_predictions"))
        else:
            # v2.60.0: a power value is the average rate over its interval,
            # so the running total of a power forecast is an energy: each
            # value times the interval length, in the matching energy unit.
            # The plain sum was published in the power unit and doubled
            # when the interval halved.
            cum_units = _energy_unit_for_power(units)
            hours = exp_cfg.interval_minutes / 60.0 if cum_units else 1.0
            cum_units = cum_units or units
            cum_vals = np.cumsum(np.asarray(y_pred, dtype=float)) * hours
            cum_list = [
                {"datetime": ts.isoformat(), "value": round(float(v), 4)}
                for ts, v in zip(ds_future_aware, cum_vals)
            ]
            cum_state = round(float(cum_vals[-1]), 4)
            cum_attrs = {
                "friendly_name": f"{publish_name} Cumulative Forecast",
                "unit_of_measurement": cum_units,
                "icon": "mdi:chart-line-stacked",
                # measurement (not total) — the state is a per-cycle snapshot
                # of the predicted end-of-horizon cumulative, not a monotonic
                # counter. Using total_* would make HA accumulate it in
                # long-term statistics and suggest it for the Energy dashboard.
                "state_class": "measurement",
                "forecast": cum_list,
                "resets_daily": False,
                **common_attrs,
            }
        if cum_attrs is not None:
            payloads.append(
                (f"{base_entity}_cumulative", str(cum_state), cum_attrs)
            )

        # --- 4. Conformal interval sensors ----------------------------------
        # Separate upper/lower entities let the user graph the band in HA
        # directly (ApexCharts area-between-series, etc) without having
        # to unpack the `forecast_upper` / `forecast_lower` attrs on the
        # main sensor. Name the level in the entity slug so dashboards
        # don't silently rescale if we ever switch to e.g. 95%.
        if have_intervals:
            lvl_pct = (
                int(round(interval_level * 100))
                if interval_level is not None else 80
            )
            upper_state = round(float(y_pred_upper[0]), 4)
            lower_state = round(float(y_pred_lower[0]), 4)
            upper_attrs = {
                "friendly_name": f"{publish_name} Forecast Upper {lvl_pct}%",
                "unit_of_measurement": units,
                "icon": "mdi:arrow-expand-up",
                "state_class": "measurement",
                "interval_level": interval_level,
                "forecast": upper_list,
                **common_attrs,
            }
            lower_attrs = {
                "friendly_name": f"{publish_name} Forecast Lower {lvl_pct}%",
                "unit_of_measurement": units,
                "icon": "mdi:arrow-expand-down",
                "state_class": "measurement",
                "interval_level": interval_level,
                "forecast": lower_list,
                **common_attrs,
            }
            payloads.append(
                (f"{base_entity}_upper_{lvl_pct}",
                 str(upper_state), upper_attrs)
            )
            payloads.append(
                (f"{base_entity}_lower_{lvl_pct}",
                 str(lower_state), lower_attrs)
            )
        else:
            # Band sensors share the cold-start reason: either no
            # conformal quantiles are calibrated yet, or the residual
            # query errored earlier in this cycle. v2.52.7: posted as
            # unknown under the configured level's ids, so the entities
            # exist (and survive an HA restart) before the bands do.
            level = float(getattr(exp_cfg, "conformal_coverage", 0.8))
            lvl_pct = int(round(level * 100))
            for side, icon in (("upper", "mdi:arrow-expand-up"),
                               ("lower", "mdi:arrow-expand-down")):
                payloads.append((
                    f"{base_entity}_{side}_{lvl_pct}", "unknown",
                    {
                        "friendly_name": (
                            f"{publish_name} Forecast {side.title()} {lvl_pct}%"
                        ),
                        "unit_of_measurement": units,
                        "icon": icon,
                        "state_class": "measurement",
                        "interval_level": level,
                        "status": "no_conformal_bands",
                        **common_attrs,
                    },
                ))
                unknown_sensors.append((f"_{side}_{lvl_pct}", "no_conformal_bands"))

        # --- 5. Forecast accuracy sensor (always published) -----------------
        # Publishes from day one so the HA entity exists in the registry
        # immediately and dashboards can bind to it without conditional
        # glue. On cold start (no forecast_log rows yet, lab mode, DB
        # unavailable, or query failure) the state is 0 with empty
        # arrays and a `status` attribute naming the reason; state
        # transitions to "ready" once `lead_time_curve` has a sample at
        # a non-negative lead.
        acc_state: Union[int, float] = 0
        acc_attrs = {
            "friendly_name": f"{publish_name} Forecast Accuracy",
            "unit_of_measurement": units,
            "icon": "mdi:chart-scatter-plot",
            "state_class": "measurement",
            "lead_hours": [],
            "mae": [],
            "rmse": [],
            "sample_count": [],
            "total_logged": 0,
            "status": "accumulating",
            **common_attrs,
        }
        if not self.history_db:
            acc_attrs["status"] = "no_history_db"
        elif exp_cfg.mode != "production":
            acc_attrs["status"] = "lab_mode"
        else:
            try:
                # v2.55.0: the target after load_subtract, when configured.
                actuals_table = self.history_db.actuals_table_for(exp_cfg)
                # Offload the scan-heavy query — three CTE passes over
                # the actuals table per call, multiplied by N experiments
                # per publish cycle. Running inline would freeze the
                # event loop for the full cycle duration, starving the
                # web UI and the HA set_state HTTPX pool.
                # v2.52.4: increment mode for a cumulative target, as the
                # web Accuracy tab already does — raw mode scored the
                # per-interval forecast against the running counter.
                accuracy = await asyncio.to_thread(
                    self.history_db.get_forecast_accuracy,
                    exp_cfg.name, actuals_table, 30,
                    exp_cfg.interval_minutes,
                    evaluation_mode=(
                        "increment"
                        if getattr(exp_cfg, "source_is_cumulative", False)
                        else "raw"
                    ),
                )
                ltc = accuracy.get("lead_time_curve", {})
                rev = accuracy.get("revision_improvement", {})
                acc_attrs["total_logged"] = accuracy.get("total_logged", 0)
                if ltc.get("lead_minutes"):
                    acc_attrs["lead_hours"] = [
                        round(m / 60, 2) for m in ltc["lead_minutes"]
                    ]
                    acc_attrs["mae"] = ltc["mae"]
                    acc_attrs["rmse"] = ltc["rmse"]
                    acc_attrs["sample_count"] = ltc["sample_count"]
                    # v2.52.4: the state is the first non-negative lead
                    # bucket, not index 0. A tick that falls back to a
                    # stale frame logs hindcast rows (leads of minus
                    # several hours); index 0 then pinned the state to
                    # that bucket's handful of samples for the 30-day
                    # window. Bucket 0 holds leads in (-interval, interval).
                    i0 = next(
                        (i for i, m in enumerate(ltc["lead_minutes"]) if m >= 0),
                        None,
                    )
                    if i0 is not None:
                        acc_attrs["status"] = "ready"
                        acc_state = round(ltc["mae"][i0], 4)
                if rev:
                    acc_attrs["revision_first_mae"] = rev.get(
                        "first_forecast_mae"
                    )
                    acc_attrs["revision_latest_mae"] = rev.get(
                        "latest_forecast_mae"
                    )
                    acc_attrs["revision_improvement_pct"] = rev.get(
                        "improvement_pct"
                    )
            except Exception as e:
                acc_attrs["status"] = "error"
                logger.warning(
                    f"  Forecast accuracy prep failed for {exp_cfg.name}: {e}",
                    exc_info=True,
                )
        payloads.append((
            f"{base_entity}_forecast_accuracy",
            str(acc_state),
            acc_attrs,
        ))

        # --- Parallel publish ------------------------------------------------
        # Fire every set_state concurrently so all sensors for this
        # experiment land at effectively the same HA last_updated. Sequential
        # awaits otherwise spread them across ~300ms–1s — enough for a
        # dashboard to render "updated X seconds ago" inconsistently across
        # sensors that ought to share a cycle.
        #
        # Each publish is wrapped so one failure doesn't cancel the rest
        # (gather with return_exceptions=False would abort the sibling
        # tasks on the first raise). We also check set_state's bool return
        # value — it silently swallows HA errors and returns False instead
        # of raising, so the outer try/except alone would log success when
        # the POST actually failed.
        async def _publish_one(entity_id: str, state: str, attrs: dict):
            try:
                ok = await self.ha_interface.set_state(entity_id, state, attrs)
                return entity_id, bool(ok), None
            except Exception as err:
                return entity_id, False, err

        results = await asyncio.gather(*[
            _publish_one(eid, s, a) for eid, s, a in payloads
        ])
        # v2.52.7: kept for _check_ha_states to re-post after an HA restart.
        self._last_payloads[exp_cfg.name] = payloads
        self._record_published(exp_cfg.name, [eid for eid, _, _ in payloads])

        succeeded = [eid for eid, ok, _ in results if ok]
        failed = [(eid, err) for eid, ok, err in results if not ok]

        # Publish manifest — one line per cycle summarising every
        # expected sensor's outcome (published, skipped with reason,
        # failed with reason). Makes "sensor.X last_updated = 3h ago"
        # directly explainable from the log: either the entity was
        # skipped each cycle (reason visible), or it failed (reason
        # visible), or it published and HA dropped it internally.
        total_expected = len(payloads) + len(skipped_sensors)
        published_items = [
            f"{eid.split('.')[-1]}={s}"
            for eid, s, _ in payloads
            if eid in succeeded
        ]
        failed_items = [
            f"{eid.split('.')[-1]}({repr(err) if err else 'set_state=False'})"
            for eid, err in failed
        ]
        skipped_items = [f"{suffix}({reason})" for suffix, reason in skipped_sensors]

        manifest_parts = [
            f"published={len(succeeded)}/{total_expected}"
        ]
        if skipped_items:
            manifest_parts.append(f"skipped={len(skipped_items)}")
        if failed_items:
            manifest_parts.append(f"failed={len(failed_items)}")

        logger.info(
            f"  Publish manifest for {exp_cfg.name} "
            f"({', '.join(manifest_parts)}): "
            f"[{', '.join(published_items)}]"
        )
        if skipped_items:
            logger.info(f"    skipped: {', '.join(skipped_items)}")
        if unknown_sensors:
            logger.info(
                "    unknown: "
                + ", ".join(f"{suffix}({reason})" for suffix, reason in unknown_sensors)
            )
        for eid, err in failed:
            reason = repr(err) if err else "set_state returned False"
            logger.warning(
                f"    failed: {eid.split('.')[-1]} — {reason}",
                exc_info=err if err else False,
            )

        if failed and self.web_app:
            status = self.web_app.state.appstate.experiment_statuses.get(
                exp_cfg.name
            )
            if status:
                status.last_error = (
                    f"Publish: {len(failed)}/{total_expected} sensors failed "
                    f"({', '.join(e.split('.')[-1] for e, _ in failed)})"
                )
        return not failed

    async def _compute_cached_forecast(
        self, cache: dict, now: Optional[datetime] = None,
    ) -> "CachedForecast":
        """Run inference with a cached model entry, without publishing.

        Fetches fresh recent data so that lag features and timestamps are
        current, even though the model itself is cached from the last
        retrain cycle. Returns every value ``_forecast_with_cached``
        publishes, plus the model's raw output and its inputs for the
        replay tool. ``now`` pins the history window (replay only).

        v2.52.2: split out of ``_forecast_with_cached`` unchanged, so the
        replay tool reproduces a forecast through the production code.
        """
        from ml_forecast_lab.features import build_features

        model = cache["model"]
        exp_cfg = cache["exp_cfg"]
        feature_cols = cache["feature_cols"]
        is_neural = cache.get("is_neural", False)
        seq_kwargs = cache.get("seq_kwargs", {})
        prod_model_name = cache.get("model_name", "unknown")

        # Fetch FRESH data so lag features and last_ts are current.
        # `_grid_y` is the complete-grid target — including the rows whose
        # label is missing — kept separately from `combined` so the
        # recursive lag buffer can be seeded on true time offsets, and
        # `_fresh_window_frame` is the fully-imputed grid frame the neural
        # inference window is built over. Both stay None on the
        # cached-frame fallback, where no grid is available.
        _grid_y = None
        _fresh_window_frame = None
        used_fresh_frame = False
        fetch_error = None
        diag: dict = {}
        cov_transforms = dict(cache.get("covariate_transforms") or {})
        # Which solar columns pvlib supplies: decided at retrain and stored,
        # since a restored entry carries the live config.
        _computed = (
            frozenset(cache["computed_sources"])
            if cache.get("computed_sources") is not None
            else _computed_source_columns(exp_cfg)
        )
        _reinstated: list = []
        _fill = cache.get("covariate_fill") or {}
        # v2.65.0: read before the fetch, so no reading it returns is later.
        _issued_now = now if now is not None else datetime.now(timezone.utc)
        try:
            df_fresh = await self._fetch_and_preprocess(
                exp_cfg, now=now, covariate_transforms=cov_transforms,
            )
            if df_fresh is None:
                logger.warning(f"  Skipping forecast cycle for {exp_cfg.name} — insufficient data")
                return CachedForecast(
                    status="insufficient_data", exp_cfg=exp_cfg,
                    model_name=prod_model_name,
                )
            # Tree path only: a sequence model's past window would be
            # wholly invented, and the channel-parity guard already
            # refuses that forecast rather than publish it. Logged once the
            # tree path knows which of them have a forecast.
            if not (is_neural and 'sequence_data' in seq_kwargs):
                df_fresh, _reinstated = _reinstate_trained_covariates(
                    df_fresh, feature_cols, _computed,
                )
            if _reinstated:
                diag["reinstated_covariates"] = list(_reinstated)
            features_fresh = build_features(
                df_fresh, target_col="y",
                interval_minutes=exp_cfg.interval_minutes,
                country=exp_cfg.country,
            )
            # Pin the indicator set to the one the cached model was fitted
            # on. Which columns have gaps is a property of the *window*, and
            # this window has slid since the retrain: an outage can drop off
            # the back of it, or a fresh one can appear. Letting the data
            # decide here would change the feature matrix's shape out from
            # under a cached model — for tree backends a silently different
            # column list, and for sequence backends a channel-name mismatch
            # that refuses the forecast outright.
            #
            # Read from the cache, never re-derived from the `_missing`
            # suffix: an entity called `binary_sensor.pump_missing` yields a
            # perfectly ordinary covariate column named `pump_missing`, and
            # a suffix rule would pin it as an indicator and overwrite the
            # live channel with zeros on every cycle.
            required_indicators = list(cache.get("missing_indicators") or [])
            combined, _fresh_missing_report = _supervised_frame(
                df_fresh, features_fresh, exp_cfg,
                required_indicators=required_indicators,
                label="forecast",
                empty_fill={c: _fill[c] for c in _reinstated if c in _fill} or None,
            )
            if combined.empty:
                # v2.63.0: every measured label of the fresh window lies in
                # its warm-up (a subtracted sensor gone for most of it under
                # on_missing: drop). Nothing to anchor on: the cached frame
                # below, as for a failed fetch.
                raise ValueError(
                    f"no supervised rows in the fresh window "
                    f"({_fresh_missing_report['grid_rows']} grid rows, "
                    f"{_fresh_missing_report['warmup_rows']} of them warm-up "
                    f"or before the first measured label)"
                )
            # v2.63.0: pinned covariate indicators on the rows past the last
            # supervised one, which the anchor reads when it moves there.
            _fresh_window_frame = _flag_imputed_tail_covariates(
                _fresh_missing_report["window_frame"], combined.index[-1],
                df_fresh,
                _pinned_indicator_map(required_indicators, feature_cols),
            )
            _grid_y = df_fresh["y"]
            used_fresh_frame = True
            logger.debug(f"  Fresh data: {len(combined)} samples, last={combined.index[-1]}")
        except Exception as e:
            logger.warning(f"  Fresh data fetch failed, using cached data: {e}")
            fetch_error = f"{type(e).__name__}: {e}"
            # v2.63.0: nothing the fresh path set reaches the fallback, which
            # anchors on the cached frame's last row (_forecast_anchor).
            _grid_y = None
            _fresh_window_frame = None
            used_fresh_frame = False
            _reinstated = []
            diag.pop("reinstated_covariates", None)
            # The cached frame went through the training-time transforms.
            cov_transforms = dict(cache.get("covariate_transforms") or {})
            combined = cache.get("combined")
            if combined is None:
                # _restore_cached_models deliberately doesn't persist the
                # training frame — so after a restart, fresh data is the
                # only source. If that also failed, skip this cycle and
                # wait for the next forecast tick rather than crash.
                logger.warning(
                    f"  No cached data frame for {exp_cfg.name} after a "
                    f"restore — skipping this forecast cycle"
                )
                return CachedForecast(
                    status="no_frame", exp_cfg=exp_cfg,
                    model_name=prod_model_name, fetch_error=fetch_error,
                )

        n_lags = 12
        # v2.63.0: at the end of the fresh grid, not the last supervised
        # row, when the newest labels are unmeasured (_forecast_anchor).
        # The cached-frame fallback keeps its last row.
        last_ts, _anchor_frame = _forecast_anchor(
            combined,
            _grid_y.index if used_fresh_frame else None,
            _fresh_window_frame if used_fresh_frame else None,
        )
        y = combined["target"].values.astype(np.float32)
        # Provide enough lag values for periodic lags (same-time-yesterday etc.)
        steps_per_day = max(1, 1440 // exp_cfg.interval_minutes)
        n_lag_values = max(n_lags, steps_per_day * 2 + 1)
        lag_values = y[-n_lag_values:]
        future_periods = getattr(exp_cfg, 'future_periods', 48)
        # v2.65.0: a counter's newest interval, when it is still in
        # progress, reaches the model as a whole interval
        # (_interval_in_progress, _complete_interval): in the lag buffer of
        # the tree path and in the window of the sequence path. The
        # forecast still starts at the interval after it. Inference only:
        # no model is refitted. Left as recorded when the interval before
        # it has no measured use.
        _whole_interval = None
        _elapsed = _interval_in_progress(
            exp_cfg, _grid_y if used_fresh_frame else None, last_ts,
            _issued_now,
        )
        if _elapsed is not None and len(_grid_y) >= 2:
            _so_far = float(_grid_y.iloc[-1])
            _before = float(_grid_y.iloc[-2])
            if np.isfinite(_before):
                _whole_interval = _complete_interval(
                    _so_far, _before, _elapsed, bool(exp_cfg.log_transform),
                )
                diag["interval_in_progress"] = {
                    "elapsed": _elapsed, "so_far": _so_far,
                    "before": _before, "completed": _whole_interval,
                }

        # Prediction: neural uses dense multi-head output, tree uses recursive
        if is_neural and 'sequence_data' in seq_kwargs:
            from ml_forecast_lab.features import (
                build_inference_window, compute_known_future_features,
                grid_step_index,
            )
            from ml_forecast_lab.models.base import (
                predict_sequence_with_context,
            )
            cached_seq_len = seq_kwargs['sequence_data'].shape[1]
            # Caches written before extended-window support set neither flag
            # nor split index; they're past-only, so seq_len IS the past
            # window size. New caches stamp `extended_window: True` plus an
            # explicit `past_window_size` so we don't have to back-derive
            # it from future_periods (which could disagree with the cached
            # tensor if exp_cfg.future_periods has been changed since).
            extended_window = seq_kwargs.get('extended_window', False)
            if extended_window:
                window_size = int(
                    seq_kwargs.get('past_window_size', cached_seq_len - future_periods)
                )
            else:
                window_size = cached_seq_len

            raw_cov_cols = neural_covariate_columns(combined.columns)

            # Build the single inference window whose last timestep IS
            # last_ts (the grid end, v2.63.0). The previous implementation
            # called create_sliding_windows with horizon_steps=[1] on a
            # (window_size + 1)-row tail, which reserves the final row
            # as an unused y-label and so produces a window ending at
            # combined.iloc[-2]. That half-hour misalignment shifted
            # every published prediction one interval later than the
            # model intended, surfacing as visible time-of-day skew in
            # the forecast — most pronounced on dense 96-horizon
            # backends like NLinear / SparseTSF where the user can
            # eyeball where the peak sits relative to the labelled
            # timestamps. build_inference_window has the same
            # channel-construction logic as create_sliding_windows so
            # ch_names_now is directly comparable to the cached
            # training channel_names below.
            future_features_df = None
            if extended_window:
                # Mirror what _retrain_and_cache did: compute the
                # deterministically-known feature values for every horizon
                # timestamp and append them as future positions on the
                # inference window. The channel-parity guard below catches
                # any mismatch between the cached and current channel sets
                # (covariate added/removed/reordered since last retrain),
                # so the future positions are guaranteed to land on the
                # same channel slots the model trained against.
                future_index = pd.date_range(
                    start=last_ts + pd.Timedelta(minutes=exp_cfg.interval_minutes),
                    periods=future_periods,
                    freq=f'{exp_cfg.interval_minutes}min',
                )
                future_feature_cols = set(seq_kwargs.get('future_feature_cols') or [])
                loc = await self._get_site_location()
                solar_lat_lon = loc if loc is not None else None

                # Fetch user-configured future covariates (Solcast,
                # met.no, etc.) from HA's forecast attribute and align
                # them to the inference horizon. Closes the asymmetry
                # where tree backends saw these at each recursive step
                # via ``future_cov_values`` but the neural extended-
                # window path historically only saw past-window lags.
                # See _retrain_and_cache for the matching training-side
                # call that uses in-sample observed values for the
                # same channels.
                neural_future_cov_names = list(
                    seq_kwargs.get('future_covariate_names') or []
                )
                future_cov_for_inference: dict[str, pd.Series] = {}
                if neural_future_cov_names and exp_cfg.covariates and self.covariate_resolver:
                    cov_by_name = {
                        _cov_column_name(c, all_covs=exp_cfg.covariates): c
                        for c in exp_cfg.covariates
                    }
                    for cov_name in neural_future_cov_names:
                        cov_cfg = cov_by_name.get(cov_name)
                        if cov_cfg is None:
                            # Configured at train time, removed in YAML
                            # since — drop with a debug log; channel
                            # parity guard further down will surface
                            # the mismatch as a warning.
                            logger.debug(
                                f"  Future cov {cov_name} cached at "
                                f"train but not in current YAML — "
                                f"channel will be zero at inference"
                            )
                            continue
                        try:
                            cov_dict = _cov_future_dict(cov_cfg, cov_name)
                            future_series = await self.covariate_resolver.fetch_future(
                                cov_dict, future_index,
                            )
                            if future_series is None or future_series.empty:
                                continue
                            future_series = _future_covariate_on_model_scale(
                                future_series, cov_cfg, cov_name, cov_transforms,
                            )
                            if future_series is None:
                                continue
                            aligned = future_series.reindex(future_index).ffill().bfill()
                            # All-NaN aligned series → leave the
                            # channel at zero (build_inference_window's
                            # NaN-safe path handles this) rather than
                            # injecting a sentinel.
                            if aligned.notna().any():
                                future_cov_for_inference[cov_name] = aligned
                        except Exception as e:
                            logger.debug(
                                f"  Future cov fetch failed for "
                                f"{cov_name}: {e}"
                            )
                if future_cov_for_inference:
                    logger.info(
                        f"  Future covariates wired to neural horizon "
                        f"positions: {list(future_cov_for_inference)}"
                    )
                diag["future_covariates"] = list(future_cov_for_inference)

                future_features_df = compute_known_future_features(
                    future_index,
                    add_temporal=True,
                    country=getattr(exp_cfg, 'country', None),
                    solar_lat_lon=solar_lat_lon,
                    include_sun_elevation='sun_elevation' in future_feature_cols,
                    include_clear_sky_ghi='clear_sky_ghi' in future_feature_cols,
                    future_covariate_values=future_cov_for_inference or None,
                )
            # The window's context comes from the complete-grid window
            # frame when the fresh fetch produced one: contiguous rows up
            # to last_ts, target causally imputed across any recent
            # outage, invented cells flagged via the y_missing channel.
            # v2.63.0: up to the grid end when the newest labels are
            # unmeasured, the tail imputed and flagged the same way.
            # The cached-frame fallback has no grid to rebuild from and
            # keeps the legacy supervised tail.
            _win_src = combined
            if _fresh_window_frame is not None:
                _win_src = _fresh_window_frame.loc[:last_ts]
            if (
                _whole_interval is not None
                and _fresh_window_frame is not None
                and len(_win_src) > 0
                and _win_src.index[-1] == last_ts
            ):
                # v2.65.0: the window's newest target value, completed. On
                # a copy: the window frame is the fresh grid's own.
                _win_src = _win_src.copy()
                _win_src.iloc[-1, _win_src.columns.get_loc('target')] = (
                    _whole_interval
                )
            seq_X_prod, ch_names_now = build_inference_window(
                _win_src, 'target', window_size=window_size,
                covariate_cols=raw_cov_cols if raw_cov_cols else None,
                add_temporal=True,
                future_features_df=future_features_df,
            )
            # Channel-parity guard.
            #
            # The model was trained with a specific (target + covariates +
            # temporal) channel ordering. At inference we rebuild the
            # window from a freshly-fetched dataframe; if anything has
            # shifted the column order — a transient empty covariate fetch
            # leaving a hole that subsequent ticks filled, a covariate
            # added/removed in Settings since the last retrain, a
            # build_features change in a future version — the model would
            # silently predict from mis-labelled channels and the
            # published forecast would look wrong in oddly time-specific
            # ways (a spike at the wrong hour, a constant offset, peaks
            # at midnight) with NO error logged.
            #
            # The cached channel_names from the retrain that produced this
            # model is the ground truth. If they disagree, log a clear
            # warning and skip publishing — better a stale sensor for one
            # tick than a confidently-published wrong forecast. The retrain
            # cycle will rebuild the cache.
            cached_ch_names = seq_kwargs.get('channel_names')
            if cached_ch_names is not None and list(ch_names_now) != list(cached_ch_names):
                logger.error(
                    f"  Channel-name mismatch for {exp_cfg.name}: cached "
                    f"({len(cached_ch_names)} channels) vs current "
                    f"({len(ch_names_now)} channels). "
                    f"Cached={list(cached_ch_names)}, "
                    f"Current={list(ch_names_now)}. "
                    f"Skipping forecast publish — wait for next retrain "
                    f"cycle to rebuild the cached channel order."
                )
                return CachedForecast(
                    status="channel_mismatch", exp_cfg=exp_cfg,
                    model_name=prod_model_name,
                    used_fresh_frame=used_fresh_frame, fetch_error=fetch_error,
                    diag={"channel_names": list(ch_names_now),
                          "cached_channel_names": list(cached_ch_names)},
                )
            # build_inference_window already returns shape (1, window, ch).
            last_window = seq_X_prod
            # The single inference window's first row sits window_size
            # rows before the source tail's end — its absolute grid
            # position feeds phase-aware backends (cyclenet).
            _steps_tick = grid_step_index(
                _win_src.index, [len(_win_src) - window_size],
            )

            loop = asyncio.get_running_loop()
            multi_pred = await loop.run_in_executor(
                None,
                # v2.62.0: history before the window from the live grid,
                # not from the tail the model stored at its last retrain.
                lambda: predict_sequence_with_context(
                    model, last_window, _steps_tick,
                    history=_win_src['target'],
                ),
            )
            multi_pred = multi_pred.ravel()
            diag.update(
                path="neural",
                window=np.asarray(last_window),
                steps_tick=_steps_tick,
                channel_names=list(ch_names_now),
                model_output=np.asarray(multi_pred).copy(),
            )

            # Neural models trained with dense horizons output all
            # future_periods predictions directly.
            if len(multi_pred) >= future_periods:
                y_pred = multi_pred[:future_periods].astype(np.float32)
            elif len(multi_pred) == 1:
                y_pred = np.full(future_periods, float(multi_pred[0]), dtype=np.float32)
            else:
                # Legacy cached model with fewer outputs — pad by repeating last
                y_pred = np.concatenate([
                    multi_pred.astype(np.float32),
                    np.full(future_periods - len(multi_pred),
                            float(multi_pred[-1]), dtype=np.float32),
                ])
            # Post-hoc clip for cumulative (non-negative) targets — see
            # _run_production_inference for rationale.
            if getattr(exp_cfg, 'source_is_cumulative', False):
                y_pred = np.maximum(y_pred, 0.0).astype(np.float32)
        else:
            # Tree models: RECURSIVE multi-step forecast.
            # At each step, we build a single feature row using the most recent
            # lag values (which include previous predictions), predict, then
            # roll the lag buffer forward with the new prediction.
            # Read off the fitted schema, not off name shapes: a covariate
            # called `y_*` or `*_missing` used to fall out of this list and
            # reach the model as 0.0 (itself or its interactions).
            raw_cov_cols = [
                c for c in _fitted_source_columns(feature_cols)
                if c in combined.columns
            ]
            cov_indicators = _pinned_indicator_map(
                cache.get("missing_indicators") or [], feature_cols,
            )
            # v2.63.0: held from the anchor row, which is the grid end's
            # window-frame row when the newest labels are unmeasured.
            last_flag_vals = {
                c: float(_anchor_frame[c].iloc[-1])
                for c in cov_indicators if c in _anchor_frame.columns
            }

            steps_per_day = max(1, 1440 // exp_cfg.interval_minutes)
            _steps_per_hour = max(1, 60 // max(exp_cfg.interval_minutes, 1))
            rolling_windows = [
                max(2, 3 * _steps_per_hour),
                max(3, 12 * _steps_per_hour),
                max(4, 36 * _steps_per_hour),
            ]

            # Rolling lag buffer — starts with the last observed values,
            # grows as we append predictions. Seeded from the complete grid
            # so buf[-k] really is k intervals ago even when the target has
            # a recent outage.
            _lag_reach = max(
                n_lags, steps_per_day * 2, max(rolling_windows or [1]),
            )
            lag_buffer, lag_imputed = _seed_lag_buffer(
                _grid_y, y, last_ts, max(n_lags, steps_per_day * 2 + 1),
            )
            if _whole_interval is not None and lag_buffer and not lag_imputed[-1]:
                # v2.65.0: the newest lag, completed.
                lag_buffer[-1] = _whole_interval

            # Last known covariate values — used as the fallback when a
            # covariate has no role=future entry (lagged-only signals)
            # or its future fetch fails. The full tree feature row
            # prefers future_cov_values[c] below when available.
            # v2.63.0: read at the anchor, like the flags above.
            last_cov_vals = {
                c: float(_anchor_frame[c].iloc[-1]) if c in _anchor_frame.columns else 0.0
                for c in raw_cov_cols
            }

            # Future covariate values for role='future' / role='both'
            # entries — ported from _run_production_inference so the
            # cached forecast cycle stops pinning Solcast-style forecast
            # sensors to their last observed reading for all 48 horizon
            # steps. Without this, training saw a time-varying Solcast
            # column but inference saw one constant, which regresses
            # peak predictions toward the mean. fetch_future knows how
            # to handle each covariate type (Solcast forecast series,
            # tariff schedules, weather-forecast sensors); its result
            # is reindexed/ffill-bfill'd onto the forecast grid.
            future_index = pd.date_range(
                start=last_ts + pd.Timedelta(minutes=exp_cfg.interval_minutes),
                periods=future_periods,
                freq=f'{exp_cfg.interval_minutes}min',
            )
            future_cov_values: Dict = {}
            if exp_cfg.covariates and self.covariate_resolver:
                for cov_cfg in exp_cfg.covariates:
                    cov_name = _cov_column_name(
                        cov_cfg, all_covs=exp_cfg.covariates,
                    )
                    if cov_name in raw_cov_cols and cov_cfg.role in ('future', 'both'):
                        try:
                            cov_dict = _cov_future_dict(cov_cfg, cov_name)
                            future_series = await self.covariate_resolver.fetch_future(
                                cov_dict, future_index,
                            )
                            if future_series is not None and not future_series.empty:
                                future_series = _future_covariate_on_model_scale(
                                    future_series, cov_cfg, cov_name, cov_transforms,
                                )
                            if future_series is not None and not future_series.empty:
                                aligned = future_series.reindex(
                                    future_index
                                ).ffill().bfill()
                                # fetch_future returns an all-NaN series
                                # for entity types it can't resolve
                                # (which is most of them until the
                                # forecast-attribute parser lands).
                                # Accepting NaN here would land the
                                # covariate at 0 after nan_to_num and
                                # starve the tree of its training-time
                                # signal (see v2.27.10 regression).
                                # Only keep the fetched series when it
                                # actually contains real values;
                                # otherwise fall back to last-observed
                                # carry-forward below.
                                if aligned.notna().any():
                                    future_cov_values[cov_name] = aligned
                        except Exception as e:
                            logger.debug(
                                f"  Future fetch failed for {cov_name}: {e}"
                            )
            diag["future_covariates"] = list(future_cov_values)
            if _reinstated and used_fresh_frame:
                _log_reinstated_covariates(
                    exp_cfg.name, _reinstated, future_cov_values, _fill,
                    cache.get("missing_indicators") or [], feature_cols,
                )
            if future_cov_values:
                logger.info(
                    f"  Fetched future covariate series for "
                    f"{len(future_cov_values)}/"
                    f"{sum(1 for cc in (exp_cfg.covariates or []) if cc.role in ('future', 'both'))} "
                    f"future-role covariates: "
                    f"{list(future_cov_values.keys())}"
                )

            # Pre-compute deterministic solar features for future timestamps.
            # Unlike other covariates, sun elevation and clear-sky irradiance
            # are exactly known for any future time given (lat, lon), so we
            # should NOT carry forward the last value — that would leave the
            # recursive forecast stuck in a single point of the day.
            future_solar = await self._future_solar_frame(
                future_index, raw_cov_cols, _computed,
            )

            def _build_feature_row(ts: pd.Timestamp, buf: list, step_idx: int) -> dict:
                """Construct a single feature row matching the training schema."""
                row = {}
                # Temporal
                # v2.58.0: one shared construction, in the calendar zone.
                row.update(calendar_row(ts, exp_cfg.interval_minutes))
                if 'is_holiday' in feature_cols:
                    row['is_holiday'] = float(is_holiday(calendar_timestamp(ts), exp_cfg.country))
                # Lag features (buf is chronological: oldest..newest,
                # y_lag_i = i-th most recent past value)
                for lag in range(1, n_lags + 1):
                    row[f'y_lag_{lag}'] = float(buf[-lag]) if lag <= len(buf) else 0.0
                # Periodic lags
                for d in [1, 2]:
                    lag_steps = steps_per_day * d
                    row[f'y_lag_{lag_steps}'] = float(buf[-lag_steps]) if lag_steps <= len(buf) else 0.0
                for w in rolling_windows:
                    window = buf[-w:] if len(buf) >= w else buf
                    if window:
                        row[f'y_rolling_mean_{w}'] = float(np.mean(window))
                        # v2.54.0: ddof=1, as pandas' rolling std in
                        # build_features; np.std defaults to ddof=0.
                        row[f'y_rolling_std_{w}'] = (
                            float(np.std(window, ddof=1)) if len(window) > 1 else 0.0
                        )
                        row[f'y_rolling_max_{w}'] = float(np.max(window))
                    else:
                        row[f'y_rolling_mean_{w}'] = 0.0
                        row[f'y_rolling_std_{w}'] = 0.0
                        row[f'y_rolling_max_{w}'] = 0.0
                # Rate of change
                row['y_diff_1'] = float(buf[-1] - buf[-2]) if len(buf) >= 2 else 0.0
                # Aggregate target indicator — see the matching block in
                # _run_production_inference.
                row[TARGET_MISSING_COLUMN] = (
                    1.0 if any(lag_imputed[-_lag_reach:]) else 0.0
                )
                # Covariates: preference order per value:
                #   1. pvlib-computed future_solar for sun_elevation /
                #      clear_sky_ghi (deterministic, always correct).
                #   2. future_cov_values for user-configured
                #      role=future / role=both entries (Solcast, tariff,
                #      weather forecasts). This matches what the tree
                #      saw at training time, where each row had the
                #      current Solcast reading — not a single carried
                #      value across all horizon steps.
                #   3. last_cov_vals carry-forward fallback for
                #      lagged-only covariates with no future source.
                fresh = {}
                for c, v in last_cov_vals.items():
                    if (
                        future_solar is not None
                        and c in future_solar.columns
                        and ts in future_solar.index
                    ):
                        row[c] = float(future_solar.loc[ts, c])
                        fresh[c] = True
                    elif c in future_cov_values:
                        try:
                            row[c] = float(future_cov_values[c].iloc[step_idx])
                            fresh[c] = True
                        except Exception:
                            row[c] = v
                            fresh[c] = False
                    else:
                        row[c] = v
                        fresh[c] = False
                # Interaction features — use row[c] so solar / future
                # covariate interactions reflect the true future value,
                # not the carried one.
                for c in raw_cov_cols:
                    row[f'{c}_x_hour_sin'] = row.get(c, 0.0) * row['hour_sin']
                    row[f'{c}_x_hour_cos'] = row.get(c, 0.0) * row['hour_cos']
                # Covariate indicators. At training a cell is flagged 1
                # when no observation fell within the entity's own cadence
                # of that grid point. A forecast row has no observation for
                # any covariate, so the only faithful answer is the one the
                # frame's last row gave: a covariate healthy at `last_ts`
                # keeps its 0, a stale one keeps its 1. Forcing 1 whenever
                # no future series exists asks a different question —
                # "does this covariate have a forecast source?" — and
                # answers it for every horizon step, including the first,
                # 30 minutes after a real reading the model would have seen
                # flagged 0. That is a value the model met on a few percent
                # of its training rows, and it moves the forecast.
                for flag_col, base in cov_indicators.items():
                    row[flag_col] = (
                        0.0 if fresh.get(base)
                        else last_flag_vals.get(flag_col, 0.0)
                    )
                return row

            x_rows: list = []

            def _run_recursive_forecast():
                preds = []
                for step in range(future_periods):
                    ts = last_ts + pd.Timedelta(minutes=exp_cfg.interval_minutes * (step + 1))
                    row_dict = _build_feature_row(ts, lag_buffer, step)
                    # Align to training feature order
                    row_vals = [row_dict.get(c, np.nan) for c in feature_cols]
                    X_row = np.array([row_vals], dtype=np.float32)
                    X_row = _nan_to_num_guarded(
                        X_row, "cached recursive forecast row", feature_cols,
                    )
                    x_rows.append(X_row[0].copy())
                    y = model.predict(X_row)
                    val = float(y.ravel()[0] if hasattr(y, 'ravel') else y[0])
                    preds.append(val)
                    lag_imputed.append(False)
                    # Physics-gated lag buffer: mirror the train-side
                    # gate in build_features so every future feature
                    # vector stays in-distribution. When the current
                    # step is at night (clear_sky_ghi = 0), push 0
                    # into the buffer instead of the raw prediction;
                    # training's y_lag_k at rows following a night
                    # step was 0 by construction, so feeding 0 forward
                    # keeps the recursive model inputs matching what
                    # the tree actually saw at fit time. Leaves preds[]
                    # untouched so the model's own learned response —
                    # on in-distribution inputs — drives what gets
                    # published.
                    #
                    # v2.52.3: gated only when clear_sky_ghi was computed.
                    # An elevation-only experiment has future_solar with
                    # sun_elevation alone; build_features trained its lags
                    # ungated, so the buffer must stay ungated too.
                    ghi_now = None
                    if (
                        future_solar is not None
                        and 'clear_sky_ghi' in future_solar.columns
                        and ts in future_solar.index
                    ):
                        ghi_now = float(future_solar.loc[ts, 'clear_sky_ghi'])
                    if ghi_now is not None and ghi_now <= 0:
                        lag_buffer.append(0.0)
                    else:
                        lag_buffer.append(val)
                return np.array(preds, dtype=np.float32)

            loop = asyncio.get_running_loop()
            y_pred = await loop.run_in_executor(None, _run_recursive_forecast)
            diag.update(
                path="tree",
                X_rows=np.asarray(x_rows, dtype=np.float32),
                model_output=np.asarray(y_pred).copy(),
            )

        if y_pred.ndim > 1:
            y_pred = y_pred.ravel()

        # Snapshot raw model output before any unit conversion so the
        # debug bundle can show what the head actually emitted (in
        # log space when log_transform is on, in physical space when
        # it's off). Cheap copy of ≤96 float32s; only the next branch
        # mutates y_pred in place.
        y_pred_raw_snapshot = np.asarray(y_pred, dtype=np.float32).copy()

        # Invert log-transform if active (see _run_production_inference).
        if exp_cfg.log_transform:
            y_pred = np.expm1(y_pred).astype(np.float32)
            y_pred = np.maximum(y_pred, 0.0)
            # v2.64.0: the level factor kept with the model at its fit.
            # Applied to the published values only; the recursion above ran
            # on the model's own output.
            y_pred = (
                y_pred * float(cache.get("log_level_factor", 1.0))
            ).astype(np.float32)
            # Upper clamp against a log-space divergence (expm1 → ~1e30) so a
            # blown-up value is never published to HA / logged. The training
            # target (combined["target"]) is in log space here.
            try:
                _ref = float(np.expm1(np.nanmax(combined["target"].values)))
            except Exception:
                _ref = None
            y_pred, _nblow, _cap = _clamp_forecast_blowup(y_pred, _ref)
            if _nblow:
                logger.warning(
                    "  %s: clamped %d forecast point(s) to %.4g (%.0f× the "
                    "training max) — the model diverged in log space; "
                    "published the cap rather than a blown-up value.",
                    exp_cfg.name, _nblow, _cap, FORECAST_BLOWUP_CAP_FACTOR,
                )

        # Publish-boundary non-negativity clamp (v2.41.0). With 'auto'
        # output_activation now resolving to a linear head, physically
        # non-negative targets can emit small negative dips; clamping
        # here keeps the published sensors physical without putting a
        # saturating activation back into the optimisation path.
        if (
            getattr(exp_cfg, 'target_is_nonnegative', False)
            or getattr(exp_cfg, 'source_is_cumulative', False)
        ):
            y_pred = np.maximum(y_pred, 0.0).astype(np.float32)

        logger.info(
            f"  Forecast {exp_cfg.name}: {len(y_pred)} points, "
            f"range [{y_pred.min():.3f}, {y_pred.max():.3f}]"
        )

        # Build the future timestamp index and publish via shared helper
        ds_future = pd.DatetimeIndex([
            last_ts + pd.Timedelta(minutes=exp_cfg.interval_minutes * (i + 1))
            for i in range(len(y_pred))
        ])
        last_trained = cache.get("trained_at", datetime.now(timezone.utc))
        if not isinstance(last_trained, datetime):
            last_trained = datetime.now(timezone.utc)

        return CachedForecast(
            status="ok",
            exp_cfg=exp_cfg,
            model_name=prod_model_name,
            model_version=cache.get("model_version"),
            last_trained=last_trained,
            used_fresh_frame=used_fresh_frame,
            fetch_error=fetch_error,
            last_ts=last_ts,
            ds_future=ds_future,
            y_pred=y_pred,
            y_pred_raw=y_pred_raw_snapshot,
            diag=diag,
        )

    async def _forecast_with_cached(
        self, experiment_name: str, now: Optional[datetime] = None,
    ) -> str:
        """Run inference with a cached model and publish sensors.

        Fetches fresh recent data on each call so that lag features and
        timestamps are current, even though the model itself is cached
        from the last retrain cycle.

        v2.52.7: returns the outcome — ``"ok"``, ``"publish_failed"`` (a
        sensor post failed), ``"no_model"`` or the ``CachedForecast``
        status that stopped it (``"no_frame"`` etc.).
        """
        cache = self._cached_models.get(experiment_name)
        if not cache:
            return "no_model"
        fc = await self._compute_cached_forecast(cache, now=now)
        if fc.status != "ok":
            return fc.status
        exp_cfg = fc.exp_cfg

        # Debug bundle: pair this forecast with the most recent training
        # dump for the same experiment. Only fires when dump_training
        # left a pending dir behind (i.e. this is the immediate
        # post-retrain forecast). Later 30-min cycles no-op so the
        # bundle stays small.
        if (
            getattr(exp_cfg, "debug_save_training_dumps", False)
            and self._debug_dumper is not None
        ):
            try:
                self._debug_dumper.dump_forecast(
                    exp_name=exp_cfg.name,
                    y_pred_raw=fc.y_pred_raw,
                    y_pred_physical=fc.y_pred,
                    ds_future=fc.ds_future,
                    model_version=cache.get("model_version"),
                    log_transform_applied=bool(exp_cfg.log_transform),
                    log_level_factor=float(
                        cache.get("log_level_factor", 1.0)
                    ),
                )
            except Exception as e:
                logger.debug(f"debug_dump forecast hook failed: {e}")

        published = await self._publish_forecast_sensors(
            exp_cfg=exp_cfg,
            y_pred=fc.y_pred,
            ds_future=fc.ds_future,
            model_name=fc.model_name,
            last_trained_iso=fc.last_trained.isoformat(),
            issued_at=now,
        )
        return "ok" if published else "publish_failed"

    async def _run_tuning(self, experiment_name: str, model_name: str,
                          n_trials: int = 30, strategy: str = "tpe",
                          param_schema: dict = None):
        """
        Run Optuna-based hyperparameter tuning for a single model.

        Uses TPE (Tree-structured Parzen Estimator) or random search with
        2-fold cross-validation for fast evaluation on constrained hardware.
        """
        import optuna
        import time as _time
        from ml_forecast_lab.features import build_features
        from ml_forecast_lab.benchmark.runner import BenchmarkRunner
        from ml_forecast_lab.benchmark.metrics import get_metric_registry
        from ml_forecast_lab.web.app import TuningTrialResult, TuningResult

        optuna.logging.set_verbosity(optuna.logging.WARNING)

        # Find experiment config
        await self.load_config()
        exp_cfg = None
        for cfg in self.config.experiments:
            if cfg.name == experiment_name:
                exp_cfg = cfg
                break
        if not exp_cfg:
            raise ValueError(f"Experiment {experiment_name} not found")

        if not param_schema:
            param_schema = {}

        logger.info(f"")
        logger.info(f"{'=' * 60}")
        logger.info(f"  TUNING: {exp_cfg.name} / {model_name}")
        logger.info(f"  Strategy: {strategy}, Trials: {n_trials}")
        logger.info(f"  Params: {len(param_schema)} tuneable parameters")
        logger.info(f"{'=' * 60}")

        # Initialise result in AppState
        tuning_state = TuningResult(
            experiment_name=experiment_name,
            model_name=model_name,
            timestamp=datetime.now(timezone.utc).isoformat(),
            status="running",
            search_strategy=strategy,
            n_trials=n_trials,
        )
        if self.web_app:
            self.web_app.state.appstate.tuning_results[experiment_name] = tuning_state

        # Prepare data (same as _run_benchmark)
        df = await self._fetch_and_preprocess(exp_cfg)
        if df is None:
            return

        features_df = build_features(
            df, target_col="y",
            interval_minutes=exp_cfg.interval_minutes,
            country=exp_cfg.country,
        )

        combined, _tuning_missing_report = _supervised_frame(
            df, features_df, exp_cfg, label="tuning",
        )

        # Feature builder and held covariates, as in _run_benchmark, so a
        # trial is scored on the inputs the benchmark scores (v2.62.0).
        feature_builder = _fold_feature_builder(
            df["y"], exp_cfg, "tuning fold matrix",
        )
        held_covariates = _held_covariate_columns(
            exp_cfg, combined.columns,
            _tuning_missing_report["indicator_cols"],
        )

        # Create runner with 1-fold CV for tuning speed. Walk-forward or
        # sliding-window is overkill when we're just looking for the
        # relative ranking between hyperparameter sets — Optuna is robust
        # to noisy objectives, and one well-sized train/test fold is
        # enough to pick winners. (Production retraining after "Apply"
        # uses the full CV schedule again so nothing is lost.)
        exp_cfg_dict = dataclasses.asdict(exp_cfg)
        exp_cfg_dict["cv_folds"] = 1
        metric_registry = get_metric_registry()
        runner = BenchmarkRunner(
            exp_cfg_dict, feature_builder, metric_registry,
            held_covariates=held_covariates,
        )

        _is_neural_model = False
        try:
            _probe = self.model_registry.create(model_name)
            _is_neural_model = getattr(_probe, 'is_neural', False)
            del _probe
        except Exception:
            pass

        # v2.62.0: a sequence backend is searched on the windows the
        # benchmark ranks it on and the production retrain trains it on —
        # the past block followed by the known-future block. The runner
        # builds them, from the known-future features the retrain uses
        # (_known_future_training_features); nothing here builds windows.
        # Tuning used to precompute past-only windows at this point: every
        # trial trained a differently shaped model, and without the
        # known-future block its test windows gave no full-horizon
        # forecast, so the published-forecast score was never available
        # and the search ran on the one-step error.
        _win_tune = _tuning_missing_report["window_frame"]
        _lm_tune = _tuning_missing_report["window_label_mask"]
        tuning_future_features_df = None
        if _is_neural_model:
            try:
                tuning_future_features_df, _ = (
                    await self._known_future_training_features(
                        exp_cfg, _win_tune,
                        neural_covariate_columns(combined.columns),
                    )
                )
            except Exception as _e:
                logger.warning(
                    f"  Tuning future-feature build failed — trials fall "
                    f"back to past-only windows: {_e}"
                )

        def _search_over(frame):
            """The fold and the window inputs of a search over ``frame``."""
            _last = frame.index[-1]
            return {
                "frame": frame,
                "folds": runner._prepare_train_test_splits(frame),
                # Nothing after the frame's last row is offered to a fold.
                "window_frame": _win_tune.loc[:_last],
                "window_label_mask": _lm_tune.loc[:_last],
                # Fold index -> training windows. The fold split is fixed
                # across all trials (1-fold CV), so the runner builds the
                # windows on the first fit and every later trial reuses
                # them: creating sliding windows on every trial wastes
                # both CPU and memory — on an RPi5, the redundant
                # allocations compound across 30 trials and can trigger
                # the OOM killer.
                "windows": {} if _is_neural_model else None,
            }

        # v2.62.0: the last 20 % of the rows is held back for the
        # default-versus-tuned comparison — no trial is trained or scored
        # on it. The comparison used to be measured on rows every trial
        # had already been scored on, so the improvement it showed was not
        # an out-of-sample result. When rows cannot be held back the search
        # takes every row and comparison_scope says the comparison is
        # in-sample (decided here and after the default-parameter run).
        n_rows = len(combined)
        split_80 = int(n_rows * TUNING_SEARCH_FRACTION)
        search = None
        if 0 < split_80 < n_rows:
            try:
                search = _search_over(combined.iloc[:split_80])
            except ValueError:
                search = None
        rows_held_back = search is not None
        if search is None:
            search = _search_over(combined)

        # Parameters that benefit from log-scale search
        LOG_PARAMS = {"learning_rate", "reg_alpha", "reg_lambda"}

        # Tuning-time overrides for neural backends. The schema no longer
        # exposes `epochs` / `patience` so Optuna cannot burn trials
        # tuning the training budget itself — we set both here to a
        # small-but-sufficient value that trains each trial fast while
        # still letting early stopping converge on the winning config.
        # Production retraining (after "Apply") uses the model's own
        # defaults so the final deployed model gets the full epoch budget.
        TUNING_NEURAL_EPOCHS = 30
        TUNING_NEURAL_PATIENCE = 6
        TUNING_NEURAL_BATCH_SIZE = 16  # Halved from default 64 to reduce peak memory

        def _apply_tuning_overrides(m):
            """Cap neural training budget and shrink batch size during tuning."""
            try:
                if getattr(m, 'is_neural', False):
                    m.set_params(
                        epochs=TUNING_NEURAL_EPOCHS,
                        patience=TUNING_NEURAL_PATIENCE,
                        batch_size=TUNING_NEURAL_BATCH_SIZE,
                    )
            except Exception:
                pass  # Backends without epochs/patience params just skip
            # Tuning inherits the experiment's output_activation — the target's
            # physical range doesn't change with hyperparameter search, so the
            # activation must stay consistent to get comparable metrics.
            _apply_output_activation(m, exp_cfg)
            return m

        # Memory monitoring — abort tuning before OOM SIGKILL.
        # The addon runs inside a Docker container with cgroup memory
        # limits.  /proc/meminfo shows the HOST's free RAM, which is
        # misleading — the OOM killer enforces the cgroup ceiling.
        def _get_rss_mb():
            """Return current process RSS in MB via /proc/self/status."""
            try:
                with open('/proc/self/status', 'r') as f:
                    for line in f:
                        if line.startswith('VmRSS:'):
                            return int(line.split()[1]) / 1024  # KB → MB
            except Exception:
                pass
            try:
                import resource, platform
                rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                return rss / 1024 if platform.system() == 'Linux' else rss / (1024 * 1024)
            except Exception:
                return 0

        def _get_cgroup_memory():
            """Return (usage_mb, limit_mb) from cgroup v2 or v1."""
            usage, limit = None, None
            # cgroup v2
            try:
                with open('/sys/fs/cgroup/memory.current', 'r') as f:
                    usage = int(f.read().strip()) / (1024 * 1024)
                with open('/sys/fs/cgroup/memory.max', 'r') as f:
                    val = f.read().strip()
                    limit = float('inf') if val == 'max' else int(val) / (1024 * 1024)
                return usage, limit
            except Exception:
                pass
            # cgroup v1
            try:
                with open('/sys/fs/cgroup/memory/memory.usage_in_bytes', 'r') as f:
                    usage = int(f.read().strip()) / (1024 * 1024)
                with open('/sys/fs/cgroup/memory/memory.limit_in_bytes', 'r') as f:
                    val = int(f.read().strip())
                    # Kernel uses a huge value for "no limit"
                    limit = float('inf') if val > 2**60 else val / (1024 * 1024)
                return usage, limit
            except Exception:
                pass
            return None, None

        def _get_available_mb():
            """Return available memory in MB (cgroup-aware)."""
            usage, limit = _get_cgroup_memory()
            if usage is not None and limit is not None and limit != float('inf'):
                return limit - usage
            # Fallback: host-level /proc/meminfo
            try:
                with open('/proc/meminfo', 'r') as f:
                    for line in f:
                        if line.startswith('MemAvailable:'):
                            return int(line.split()[1]) / 1024  # KB → MB
            except Exception:
                pass
            return float('inf')  # Can't read → don't gate on it

        # Log detailed memory picture
        cg_usage, cg_limit = _get_cgroup_memory()
        rss = _get_rss_mb()
        logger.info(
            f"  Tuning budget: {n_trials} trials × 1 CV fold × "
            f"max {TUNING_NEURAL_EPOCHS} epochs (neural) / early-stopping (trees)"
        )
        if cg_limit is not None and cg_limit != float('inf'):
            logger.info(
                f"  Container memory: {cg_usage:.0f} / {cg_limit:.0f} MB "
                f"({cg_limit - cg_usage:.0f} MB free) | Process RSS: {rss:.0f} MB"
            )
        else:
            logger.info(
                f"  Memory: {_get_available_mb():.0f} MB available (host) | "
                f"Process RSS: {rss:.0f} MB | No cgroup limit detected"
            )

        # --- Default-parameter run ---
        # One evaluation with the DEFAULT values of the parameters being
        # tuned, on the fold and the score of every trial. It builds the
        # fold's training windows, fixes the score the study minimises and
        # gives the value a trial has to beat. v2.62.0: only the tunable
        # parameters are set, as in a trial — passing the schema's
        # non-tunable defaults too (loss_fn) gave this run a different loss
        # from the trials it is compared with.
        baseline_params = {
            pname: spec.get("default")
            for pname, spec in param_schema.items()
            if spec.get("tunable", True) is not False
            and spec.get("default") is not None
        }

        # v2.62.0: one score per study, fixed by the first parameter set
        # that is fitted: CRPS on the published forecast where the
        # leaderboard selects on it (and it can be scored), otherwise the
        # production metric one step ahead. The applied trial is the
        # minimum of exactly this score, and it is stored per trial.
        searched_on = {"basis": None, "metric": None}
        _tz = getattr(self.config, "timezone", None) or None

        # v2.63.0: cooperative cancel flag for the study's executor thread
        # (audit F10). Stop Training sets it when it cancels this task; the
        # thread then stops at the next fold or epoch and starts no further
        # trial, rather than tuning on outside the training lock until
        # n_trials or the study timeout. A stopped trial is not recorded;
        # the baseline fit reads it too.
        from ml_forecast_lab.models.base import TrainingCancelled
        cancel_ev = self._new_cancel_event(experiment_name)

        def _evaluate(params, search_):
            """Fit one parameter set on the search fold. Returns its
            one-step metrics (empty when the fit failed in the fold) and,
            where selection is made on the published forecast, its score
            there (None when that could not be computed)."""
            import gc as _gc
            model = None
            result = None
            try:
                model = self.model_registry.create(model_name, **params)
                _apply_tuning_overrides(model)
                _apply_experiment_neural_params(model, exp_cfg, overrides=params)
                result = runner.run_single_model(
                    search_["frame"], model, search_["folds"],
                    precomputed_sequences=search_["windows"],
                    future_features_df=tuning_future_features_df,
                    window_frame=search_["window_frame"],
                    window_label_mask=search_["window_label_mask"],
                    cancel_event=cancel_ev,
                )
                metrics = dict(result.metrics)
                published = None
                # v2.58.0: where selection is made on the published
                # forecast, tuning searches on it too, so the tuned model
                # is tuned for what the leaderboard will rank.
                if (
                    metrics and searched_on["basis"] != "one_step"
                    and runner.selects_on_published_forecast()
                ):
                    try:
                        published = runner.published_objective(
                            search_["frame"], result, tz=_tz,
                        )
                    except Exception as e:
                        logger.warning(
                            f"  Published-forecast score failed: {e}"
                        )
                return {"metrics": metrics, "published": published}
            finally:
                del model
                del result
                _gc.collect(0); _gc.collect(1); _gc.collect(2)

        def _searched_value(run):
            """The value the study minimises for one evaluated parameter
            set, or None when it has none. Every trial is compared on one
            scale: once the study is on the published forecast, a trial
            whose forecast cannot be scored there is unscored, never ranked
            by a one-step error among trials ranked by CRPS."""
            metrics = run["metrics"]
            if not metrics:
                return None
            if searched_on["basis"] is None:
                if run["published"] is not None:
                    searched_on.update(basis="published_forecast", metric="crps")
                else:
                    # Falls back to MAE if production_metric is missing
                    # from the result (crps is scored on the published
                    # forecast only).
                    _pm = exp_cfg.production_metric
                    searched_on.update(
                        basis="one_step",
                        metric=_pm if _pm in metrics else "mae",
                    )
                tuning_state.objective_basis = searched_on["basis"]
                tuning_state.objective_metric = searched_on["metric"]
                tuning_state.objective_label = _tuning_objective_label(
                    searched_on["basis"], searched_on["metric"],
                )
                tuning_state.objective_fallback = bool(
                    searched_on["basis"] == "one_step"
                    and runner.selects_on_published_forecast()
                )
                logger.info(
                    f"  Search score: {tuning_state.objective_label}"
                    + (
                        " (the history is too short to score the "
                        "published forecast)"
                        if tuning_state.objective_fallback else ""
                    )
                )
            value = (
                run["published"]
                if searched_on["basis"] == "published_forecast"
                else metrics.get(searched_on["metric"])
            )
            if value is None or not np.isfinite(value):
                return None
            return float(value)

        loop = asyncio.get_running_loop()

        async def _default_run(search_):
            try:
                return await loop.run_in_executor(
                    None, lambda: _evaluate(baseline_params, search_),
                )
            except Exception as e:
                logger.warning(f"  Default-parameter run failed ({e})")
                return None

        def _falls_short(run, search_):
            """Whether ``search_``'s rows are too few for the search this
            experiment calls for: a sequence backend got no training
            windows, or selection is made on the published forecast and
            none could be scored."""
            if _is_neural_model and not search_["windows"]:
                return True
            return bool(
                runner.selects_on_published_forecast()
                and run["published"] is None
            )

        default_run = await _default_run(search)
        if (
            rows_held_back and default_run is not None
            and default_run["metrics"] and _falls_short(default_run, search)
        ):
            # v2.62.0: with a fifth of the rows held back, the rest is too
            # short to be searched the way this experiment is ranked. The
            # parameters applied matter more than the comparison shown
            # beside them: if every row together is long enough, the
            # search takes every row and the comparison is in-sample.
            _all_rows = _search_over(combined)
            _all_run = await _default_run(_all_rows)
            if (
                _all_run is not None and _all_run["metrics"]
                and not _falls_short(_all_run, _all_rows)
            ):
                search, default_run, rows_held_back = _all_rows, _all_run, False
        default_value = (
            _searched_value(default_run) if default_run is not None else None
        )
        tuning_state.default_objective = default_value
        tuning_state.comparison_scope = (
            "held_out" if rows_held_back else "in_sample"
        )
        tuning_state.search_end = search["frame"].index[-1].isoformat()
        if rows_held_back:
            logger.info(
                f"  Search rows: {len(search['frame'])} of {n_rows}; the "
                f"last {n_rows - split_80} are held back for the "
                f"default-versus-tuned comparison"
            )
        else:
            logger.info(
                f"  Search rows: all {n_rows} — the history is too short "
                f"to hold rows back, so the default-versus-tuned "
                f"comparison is in-sample"
            )
        if default_value is not None:
            logger.info(
                f"  Default parameters: "
                f"{tuning_state.objective_label}={default_value:.4f}"
            )
        logger.info(
            f"  Memory after default run: {_get_available_mb():.0f} MB free "
            f"| RSS: {_get_rss_mb():.0f} MB"
        )

        # Memory threshold: abort tuning if available RAM drops below this.
        # Leaves headroom for the OS, HA core, and other addon processes.
        MEM_FLOOR_MB = 256


        def objective(trial):
            t_start = _time.time()

            if cancel_ev.is_set():
                trial.study.stop()
                return float("inf")

            # --- Memory pressure check BEFORE starting a new trial ---
            avail = _get_available_mb()
            if avail < MEM_FLOOR_MB:
                logger.warning(
                    f"  Trial {trial.number}: only {avail:.0f} MB free "
                    f"(floor={MEM_FLOOR_MB} MB) — aborting tuning early"
                )
                trial.study.stop()
                return float("inf")

            params = {}
            for pname, spec in param_schema.items():
                if spec.get("tunable", True) is False:
                    continue
                ptype = spec.get("type", "float")
                if ptype == "int":
                    params[pname] = trial.suggest_int(pname, spec["min"], spec["max"])
                elif ptype == "float":
                    log = pname in LOG_PARAMS and spec.get("min", 0) > 0
                    params[pname] = trial.suggest_float(
                        pname, spec["min"], spec["max"], log=log
                    )
                elif ptype == "select":
                    params[pname] = trial.suggest_categorical(pname, spec["options"])
                elif ptype == "bool":
                    params[pname] = trial.suggest_categorical(pname, [True, False])

            # Emit a trial-start log line so the user can see an
            # in-flight trial rather than waiting in silence for the
            # completion line. The previous trial's score is already
            # logged on completion, so between that and this line the
            # transition from one trial to the next is always visible.
            logger.info(
                f"  [{tuning_state.completed_trials}/{n_trials}] "
                f"Trial {trial.number} starting: params={params}"
            )

            value = None
            try:
                run = _evaluate(params, search)
                mae = run["metrics"].get("mae", float("inf"))
                rmse = run["metrics"].get("rmse", float("inf"))
                mase = run["metrics"].get("mase", float("inf"))
                value = _searched_value(run)
                status = "completed"
            except TrainingCancelled:
                trial.study.stop()
                return float("inf")
            except Exception as e:
                logger.warning(f"  Trial {trial.number} failed: {e}", exc_info=True)
                mae = float("inf")
                rmse = float("inf")
                mase = float("inf")
                status = "failed"

            # v2.63.0: a fit that finished after Stop (no epoch check
            # left to reach) is not recorded either.
            if cancel_ev.is_set():
                trial.study.stop()
                return float("inf")

            # Optuna minimises the study's score directly so tuning, model
            # selection, and the leaderboard agree on what "better" means.
            # An unscored trial is +inf to the sampler and has no value in
            # the result.
            score = value if value is not None else float("inf")

            duration = _time.time() - t_start

            trial_result = TuningTrialResult(
                trial_id=trial.number, params=params,
                mae=round(mae, 6), rmse=round(rmse, 6), mase=round(mase, 4),
                objective=value,
                duration_seconds=round(duration, 1), status=status,
            )
            tuning_state.trials.append(trial_result)
            tuning_state.completed_trials = len(tuning_state.trials)

            # Best so far, on the score the study minimises
            if value is not None and (
                tuning_state.best_score is None
                or value < tuning_state.best_score
            ):
                tuning_state.best_score = value
                tuning_state.best_params = params
                tuning_state.best_trial_id = trial.number

            _avail_after = _get_available_mb()
            _rss_after = _get_rss_mb()
            logger.info(
                f"  [{tuning_state.completed_trials}/{n_trials}] "
                f"Trial {trial.number}: "
                f"{tuning_state.objective_label or 'score'}={score:.4f} "
                f"(MAE={mae:.4f}, RMSE={rmse:.4f}, MASE={mase:.3f}) "
                f"{'best ' if trial.number == tuning_state.best_trial_id else ''}"
                f"{duration:.1f}s | avail={_avail_after:.0f} MB, RSS={_rss_after:.0f} MB"
            )

            return score

        # Create and run Optuna study.
        # Cap total wall-clock time to 30 minutes for every backend.
        # Optuna stops cleanly after the current trial finishes, so the
        # best-so-far result is always available. Applies to trees as
        # well: CatBoost with a small learning rate + large n_estimators
        # can sit for many minutes inside a single trial before early
        # stopping fires, which is indistinguishable from a stall.
        if strategy == "tpe":
            sampler = optuna.samplers.TPESampler(seed=42)
        else:
            sampler = optuna.samplers.RandomSampler(seed=42)

        study = optuna.create_study(direction="minimize", sampler=sampler)
        study_timeout = 30 * 60

        await loop.run_in_executor(
            None,
            lambda: study.optimize(
                objective, n_trials=n_trials, timeout=study_timeout,
            ),
        )

        # Update completed count in case the timeout or memory pressure stopped early
        actual_trials = len(tuning_state.trials)
        if actual_trials < n_trials:
            reason = "memory pressure" if _get_available_mb() < MEM_FLOOR_MB * 2 else f"timeout={study_timeout}s"
            logger.info(
                f"  Tuning stopped after {actual_trials}/{n_trials} trials "
                f"({reason})"
            )
            tuning_state.completed_trials = actual_trials
            tuning_state.n_trials = actual_trials  # Update so UI shows correct count

        # v2.62.0: the applied trial is the one with the lowest value of
        # the score the study minimised (the first of them on a tie). It
        # used to be the trial with the best average rank on one-step MAE,
        # RMSE and MASE: a different trial from the one the search found
        # whenever the study minimised anything else — the published
        # forecast, or a production_metric such as rmse — and on burst-type
        # demand one that scored worse than the default parameters.
        valid_trials = [
            t for t in tuning_state.trials
            if t.status == "completed" and t.objective is not None
        ]
        if valid_trials:
            best_trial = min(valid_trials, key=lambda t: t.objective)
            tuning_state.best_trial_id = best_trial.trial_id
            tuning_state.best_params = best_trial.params
            tuning_state.best_score = best_trial.objective

            logger.info(f"")
            logger.info(
                f"  Tuning Complete — Best trial #{best_trial.trial_id}: "
                f"{tuning_state.objective_label}={best_trial.objective:.4f}"
                + (
                    f" (default parameters: {default_value:.4f})"
                    if default_value is not None else ""
                )
                + f" | MAE={best_trial.mae:.4f}, RMSE={best_trial.rmse:.4f}, "
                  f"MASE={best_trial.mase:.3f}"
            )
            logger.info(f"  Best params: {best_trial.params}")
        else:
            tuning_state.best_trial_id = None
            tuning_state.best_params = None
            tuning_state.best_score = None
            logger.warning(f"  Tuning Complete — no valid trials")

        # Default-versus-tuned comparison, one step ahead, on the last 20 %
        # of the rows; both parameter sets are refitted on the rows before
        # them. v2.62.0: those rows were held back from the search unless
        # comparison_scope is in_sample, and a sequence backend is refitted
        # on the windows the production retrain builds
        # (_build_training_windows) instead of on past-only windows.
        if tuning_state.best_params is not None and 0 < split_80 < n_rows:
            try:
                logger.info(f"  Running holdout comparison...")
                feature_cols = [c for c in combined.columns if c != "target"]
                X_all = combined[feature_cols].values.astype(np.float32)
                X_all = _nan_to_num_guarded(
                    X_all, "tuning holdout matrix", feature_cols,
                )
                y_all = combined["target"].values.astype(np.float32)
                X_tr_h = X_all[:split_80]
                # v2.62.0: the comparison rows of a tabular backend carry
                # the covariates a forecast holds at their last reading,
                # as the search's test rows and the benchmark's holdout
                # chart do.
                X_te_h = _nan_to_num_guarded(
                    hold_covariates_at_last_reading(
                        combined, held_covariates,
                        rows=np.arange(split_80, n_rows),
                    )[feature_cols].values.astype(np.float32),
                    "tuning comparison matrix", feature_cols,
                )
                y_tr_h, y_te_h = y_all[:split_80], y_all[split_80:]
                holdout_index = combined.index[split_80:]

                # For neural models, build proper sliding-window inputs.
                # The flat-feature path (m.fit(X, y) + m.predict(X)) produces
                # garbage for CNNs/LSTMs because _reshape_to_sequences() can't
                # reconstruct the temporal structure the model needs.
                _ho_seq = None
                if _is_neural_model:
                    from ml_forecast_lab.features import (
                        create_sliding_windows, grid_step_index,
                    )
                    from ml_forecast_lab.models.base import (
                        predict_sequence_with_context,
                    )
                    # Same complete-grid treatment as everywhere else:
                    # train windows may not read an unmeasured label, and
                    # test windows are placed by the timestamp of the
                    # label they predict.
                    _split_ts = combined.index[split_80 - 1]
                    _ho_windows = await self._build_training_windows(
                        exp_cfg, combined.iloc[:split_80],
                        {
                            "window_frame": _win_tune.loc[:_split_ts],
                            "window_label_mask": _lm_tune.loc[:_split_ts],
                        },
                    )
                    if _ho_windows is None or tuning_future_features_df is None:
                        raise ValueError(
                            "the rows before the comparison rows give no "
                            "training windows"
                        )
                    _, _ho_seq_y, _, _ho_fit_kwargs = _ho_windows
                    _ho_window_size = _ho_fit_kwargs['past_window_size']
                    _ho_cov_cols = neural_covariate_columns(combined.columns)
                    # Test windows: bridge across the train/test boundary
                    # for context — window_size grid rows on the frame's
                    # own contiguous index — and carry the known-future
                    # block the model was fitted with, so each needs every
                    # step of the horizon inside the frame: the last
                    # future_periods − 1 comparison rows get no one-step
                    # prediction.
                    _te_from = max(
                        0,
                        _win_tune.index.get_loc(holdout_index[0])
                        - _ho_window_size,
                    )
                    df_test_ho = _win_tune.iloc[_te_from:]
                    _ho_test_X, _, _, _kept_te = create_sliding_windows(
                        df_test_ho, 'target', window_size=_ho_window_size,
                        covariate_cols=_ho_cov_cols if _ho_cov_cols else None,
                        add_temporal=True,
                        horizon_steps=list(range(
                            1, int(getattr(exp_cfg, 'future_periods', 48)) + 1,
                        )),
                        future_features_df=tuning_future_features_df,
                        label_mask=_lm_tune.iloc[_te_from:].to_numpy(),
                        mask_horizons=[1],
                    )
                    _ho_seq = {
                        'seq_y': _ho_seq_y,
                        'fit_kwargs': _ho_fit_kwargs,
                        'test_X': _ho_test_X,
                        'kept': _kept_te,
                        # Absolute grid positions for phase-aware
                        # backends (cyclenet).
                        'test_steps': grid_step_index(
                            df_test_ho.index, _kept_te,
                        ),
                        'test_index': df_test_ho.index,
                    }
                    logger.info(
                        f"  Holdout sliding windows: "
                        f"train={_ho_fit_kwargs['sequence_data'].shape}, "
                        f"test={_ho_test_X.shape}"
                    )

                def _run_holdout(params):
                    """One parameter set refitted on the rows before the
                    comparison rows. Returns its one-step prediction per
                    comparison row (NaN where there is none) and the
                    series the chart shows."""
                    import gc as _gc
                    m = self.model_registry.create(model_name, **params)
                    _apply_output_activation(m, exp_cfg)
                    _apply_experiment_neural_params(m, exp_cfg, overrides=params)
                    if _ho_seq is not None:
                        # Neural path: the production retrain's windows
                        m.fit(
                            X_tr_h[-len(_ho_seq['seq_y']):],
                            _ho_seq['seq_y'],
                            **_ho_seq['fit_kwargs'],
                        )
                        p = predict_sequence_with_context(
                            m, _ho_seq['test_X'], _ho_seq['test_steps'],
                            history=_win_tune['target'],
                        )
                        # Align to test actuals by the timestamp each
                        # window's label carries — exact under gaps.
                        one_step = _holdout_display_from_kept_windows(
                            p[:, :1] if p.ndim == 2 else p,
                            _ho_seq['kept'], _ho_seq['test_index'],
                            _ho_window_size, holdout_index,
                        )
                        # The chart continues over the trailing rows with
                        # the last window's later steps, as the benchmark's
                        # holdout chart does; the MAE does not use them.
                        shown = _holdout_display_from_kept_windows(
                            p, _ho_seq['kept'], _ho_seq['test_index'],
                            _ho_window_size, holdout_index,
                        )
                    else:
                        # Tree path: flat features
                        m.fit(
                            X_tr_h, y_tr_h, feature_names=feature_cols,
                            sample_weight=recency_weights(
                                len(y_tr_h),
                                getattr(exp_cfg, 'recency_half_life_days', 0.0),
                                exp_cfg.interval_minutes,
                            ),
                        )
                        p = m.predict(X_te_h)
                        one_step = shown = np.asarray(
                            p.ravel() if p.ndim > 1 else p, dtype=np.float64,
                        )
                    del m
                    _gc.collect()
                    return (
                        np.asarray(one_step, dtype=np.float64),
                        np.asarray(shown, dtype=np.float64),
                    )

                # Default params holdout
                default_overrides = dict(self.config.model_overrides.get(model_name, {}))
                pred_default, shown_default = await loop.run_in_executor(
                    None, lambda: _run_holdout(default_overrides),
                )

                # Tuned params holdout
                best_params = tuning_state.best_params
                pred_tuned, shown_tuned = await loop.run_in_executor(
                    None, lambda: _run_holdout(best_params),
                )

                # Both on the rows where each has a one-step prediction
                # and the label was measured.
                _scored = (
                    np.isfinite(pred_default) & np.isfinite(pred_tuned)
                    & np.isfinite(y_te_h)
                )
                if not _scored.any():
                    raise ValueError(
                        "no comparison row has a one-step prediction"
                    )
                default_mae = float(np.mean(np.abs(y_te_h - pred_default)[_scored]))
                tuned_mae = float(np.mean(np.abs(y_te_h - pred_tuned)[_scored]))

                def _points(values):
                    return [
                        float(v) if np.isfinite(v) else None for v in values
                    ]

                tuning_state.holdout_timestamps = [
                    t.isoformat() for t in holdout_index
                ]
                tuning_state.holdout_actuals = _points(y_te_h)
                tuning_state.holdout_default = _points(shown_default)
                tuning_state.holdout_tuned = _points(shown_tuned)
                tuning_state.default_mae = round(default_mae, 6)
                tuning_state.tuned_mae = round(tuned_mae, 6)

                logger.info(
                    f"  {'Holdout' if rows_held_back else 'In-sample'} "
                    f"comparison ({int(_scored.sum())} rows, one step "
                    f"ahead): default MAE={default_mae:.4f}, "
                    f"tuned MAE={tuned_mae:.4f}"
                )
            except Exception as e:
                logger.warning(f"  Holdout comparison failed: {e}", exc_info=True)

        tuning_state.status = "completed"
        logger.info(f"{'=' * 60}")

    async def _run_covariate_analysis(self, exp_cfg, selected_model: str = "all"):
        """
        Run deep covariate analysis: selected model(s) × all covariate combinations.

        Tests each model with:
        1. All covariates (baseline)
        2. No covariates (control)
        3. Each covariate dropped one at a time

        Generates recommendations based on MAE impact.

        Parameters
        ----------
        selected_model : str
            Model name to analyse, or 'all' for all enabled models.
        """
        from ml_forecast_lab.features import build_features
        from ml_forecast_lab.benchmark.metrics import get_metric_registry
        from ml_forecast_lab.web.app import (
            CovariateAnalysisResult,
            CovariateAnalysisCellResult,
        )

        # Determine which models to run
        if selected_model == "all":
            models_to_run = exp_cfg.models_enabled
        else:
            models_to_run = [selected_model] if selected_model in exp_cfg.models_enabled else exp_cfg.models_enabled

        logger.info("")
        logger.info(f"{'=' * 60}")
        logger.info(f"  DEEP ANALYSIS: {exp_cfg.name}")
        logger.info(f"  Models: {', '.join(models_to_run)}")
        logger.info(f"  Covariates: {len(exp_cfg.covariates)}")
        logger.info(f"{'=' * 60}")

        # Update status
        if self.web_app:
            # Build labels from the SAME canonical column names that the
            # configs loop below (line ~6530) uses for the results dict
            # keys — otherwise the Jinja `results.get(label, {})` lookup
            # misses for any same-entity-multi-config covariate
            # (template renders duplicate blank rows).
            cov_names = [
                _cov_column_name(c, all_covs=exp_cfg.covariates)
                for c in exp_cfg.covariates
            ]
            covariate_labels = ["All covariates", "No covariates"] + [
                f"Without {name}" for name in cov_names
            ]
            total_runs = len(models_to_run) * len(covariate_labels)

            self.web_app.state.appstate.covariate_analysis_results[exp_cfg.name] = CovariateAnalysisResult(
                experiment_name=exp_cfg.name,
                timestamp=datetime.now(timezone.utc).isoformat(),
                status="running",
                baseline_label="All covariates",
                covariate_labels=covariate_labels,
                model_names=models_to_run,
                results={},
                recommendations=[],
                total_runs=total_runs,
                completed_runs=0,
            )

        # Fetch and preprocess with all covariates
        df_full = await self._fetch_and_preprocess(exp_cfg)
        if df_full is None:
            return
        covariate_cols = [c for c in df_full.columns if c != "y"]

        # Build base features
        features_base = build_features(
            df_full, target_col="y",
            interval_minutes=exp_cfg.interval_minutes,
            country=exp_cfg.country,
        )

        # Define covariate configurations to test
        configs = []

        # 1. All covariates
        configs.append(("All covariates", covariate_cols[:]))

        # 2. No covariates
        configs.append(("No covariates", []))

        # 3. Drop one at a time
        for cov_col in covariate_cols:
            remaining = [c for c in covariate_cols if c != cov_col]
            configs.append((f"Without {cov_col}", remaining))

        results = {}
        completed = 0

        # v2.63.0: cooperative cancel flag (audit F10). Stop Training sets it
        # when it cancels this task, so a cell's fit in the executor stops
        # at its next epoch or boosting round instead of finishing outside
        # the training lock. The callbacks only report progress otherwise.
        from ml_forecast_lab.models.base import TrainingCancelled
        cancel_ev = self._new_cancel_event(exp_cfg.name)

        def _cancel_cb(**_kw):
            if cancel_ev.is_set():
                raise TrainingCancelled(
                    f"{exp_cfg.name}: covariate analysis cancelled via stop-training"
                )

        # Engineered feature columns to exclude when picking covariates for
        # the neural sequence builder (these go in as separate channels via
        # add_temporal=True or as derived features inside the network).
        _engineered = {
            'hour_of_day', 'day_of_week', 'is_weekend', 'month', 'day_of_month',
            'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos', 'is_holiday',
        }
        future_periods = int(getattr(exp_cfg, 'future_periods', 48))
        dense_horizons = list(range(1, future_periods + 1))

        for config_label, cov_cols_to_use in configs:
            results[config_label] = {}

            for model_name in models_to_run:
                try:
                    # Build combined feature matrix.
                    #
                    # Drop the interaction terms belonging to the covariates
                    # this arm excludes as well as the covariates
                    # themselves. `features_base` is built once over the
                    # full frame, so `<excluded>_x_hour_sin` would otherwise
                    # survive into a "Without <excluded>" run and the arm
                    # would not actually be without it.
                    dropped = [c for c in covariate_cols if c not in cov_cols_to_use]
                    features_arm = features_base.drop(
                        columns=[
                            f"{c}_x_{f}"
                            for c in dropped
                            for f in ("hour_sin", "hour_cos")
                            if f"{c}_x_{f}" in features_base.columns
                        ],
                        errors="ignore",
                    )
                    combined, _arm_missing_report = _supervised_frame(
                        df_full, features_arm, exp_cfg,
                        covariate_cols=cov_cols_to_use,
                        label=f"covariate-analysis/{config_label}",
                    )

                    if len(combined) < 100:
                        # Not enough data for a meaningful split
                        results[config_label][model_name] = CovariateAnalysisCellResult(
                            mae=float('nan'), rmse=float('nan'), mase=float('nan'),
                        )
                        completed += 1
                        continue

                    feature_cols = [c for c in combined.columns if c != "target"]
                    held_arm = _held_covariate_columns(
                        exp_cfg, combined.columns,
                        _arm_missing_report["indicator_cols"],
                    )

                    # Split point used by both branches (80/20)
                    split = int(len(combined) * 0.8)

                    # Train and evaluate
                    model = self.model_registry.create(model_name)
                    overrides = self.config.model_overrides.get(model_name, {})
                    if overrides:
                        model.set_params(**overrides)
                    if 'output_activation' not in overrides:
                        _apply_output_activation(model, exp_cfg)
                    _apply_seasonal_period(model, exp_cfg, self.config)
                    # Honour Settings-level neural params (loss_fn,
                    # optimiser) so covariate analysis
                    # minimises the SAME objective as the main benchmark.
                    _apply_experiment_neural_params(model, exp_cfg, overrides=overrides)

                    def _train_and_eval():
                        if model.is_neural:
                            # Use the SAME sliding-window + dense-horizon
                            # pipeline as the CV runner, holdout chart, and
                            # production training. Without this, neural
                            # models in covariate analysis are crippled (flat
                            # features only, no residual prediction) and
                            # the covariate comparison becomes meaningless.
                            from ml_forecast_lab.features import (
                                create_sliding_windows, grid_step_index,
                            )
                            from ml_forecast_lab.models.base import (
                                predict_sequence_with_context,
                            )

                            target_col = 'target'
                            engineered = set(_engineered)
                            engineered.update(
                                c for c in combined.columns if c.startswith('y_lag_')
                            )
                            seq_cov_cols = [
                                c for c in combined.columns
                                if c not in engineered and c != target_col
                            ]

                            df_train_part = combined.iloc[:split]
                            df_test_part = combined.iloc[split:]

                            window_size = min(48, len(df_train_part) // 3)
                            if window_size < 12:
                                return float('nan'), float('nan'), float('nan')

                            # Complete-grid frame for this arm, so the arms
                            # are compared on windows that are true time
                            # spans; a window trains only when every
                            # horizon label was measured.
                            _win_arm = _arm_missing_report["window_frame"]
                            _lm_arm = _arm_missing_report["window_label_mask"]
                            _split_ts = df_train_part.index[-1]

                            # Train: dense horizons so the model learns to
                            # predict h=1..future_periods (matches production)
                            seq_X_tr, seq_y_tr, channel_names, _kept_arm = create_sliding_windows(
                                _win_arm.loc[:_split_ts], target_col,
                                window_size=window_size,
                                covariate_cols=seq_cov_cols if seq_cov_cols else None,
                                add_temporal=True,
                                horizon_steps=dense_horizons,
                                label_mask=_lm_arm.loc[:_split_ts].to_numpy(),
                            )
                            if len(seq_y_tr) == 0:
                                return float('nan'), float('nan'), float('nan')

                            # Flat X is required by fit() signature but is
                            # ignored when sequence_data is provided.
                            X_tr_flat = df_train_part[feature_cols].values.astype(np.float32)
                            X_tr_flat = _nan_to_num_guarded(
                                X_tr_flat, "covariate-analysis neural flat matrix",
                                feature_cols,
                            )
                            X_tr_flat = X_tr_flat[-len(seq_y_tr):]

                            model.fit(
                                X_tr_flat, seq_y_tr,
                                feature_names=feature_cols,
                                sequence_data=seq_X_tr,
                                channel_names=channel_names,
                                # Absolute grid positions for phase-aware
                                # backends (cyclenet).
                                window_step_index=grid_step_index(
                                    _win_arm.loc[:_split_ts].index, _kept_arm,
                                ),
                                epoch_callback=_cancel_cb,
                            )

                            # Test: bridge is window_size grid rows before
                            # the test span, on the frame's own contiguous
                            # index; predictions land on the test row whose
                            # timestamp their label carries.
                            _te_pos = _win_arm.index.get_loc(
                                df_test_part.index[0]
                            )
                            bridge = _win_arm.iloc[
                                max(0, _te_pos - window_size):
                            ]
                            seq_X_te, _, _, _kept_te = create_sliding_windows(
                                bridge, target_col,
                                window_size=window_size,
                                covariate_cols=seq_cov_cols if seq_cov_cols else None,
                                add_temporal=True,
                                horizon_steps=[1],
                                label_mask=_lm_arm.iloc[
                                    max(0, _te_pos - window_size):
                                ].to_numpy(),
                            )
                            y_pred_full = predict_sequence_with_context(
                                model, seq_X_te,
                                grid_step_index(bridge.index, _kept_te),
                                history=_win_arm[target_col],
                            )
                            if y_pred_full.ndim == 2:
                                _h1 = y_pred_full[:, 0].astype(np.float32)
                            else:
                                _h1 = y_pred_full.astype(np.float32)
                            _label_ts = bridge.index[
                                np.asarray(_kept_te) + window_size
                            ]
                            _pos = df_test_part.index.get_indexer(_label_ts)
                            _hit = _pos >= 0
                            y_pred_flat = np.full(
                                len(df_test_part), np.nan, dtype=np.float32,
                            )
                            y_pred_flat[_pos[_hit]] = _h1[: len(_label_ts)][_hit]

                            y_te = df_test_part[target_col].values.astype(np.float32)
                            y_tr_for_naive = df_train_part[target_col].values.astype(np.float32)
                        else:
                            # Tree models keep the existing flat-features path
                            X = combined[feature_cols].values.astype(np.float32)
                            X = _nan_to_num_guarded(
                                X, "covariate-analysis tree matrix", feature_cols,
                            )
                            y_all = combined["target"].values.astype(np.float32)
                            X_tr, X_te = X[:split], X[split:]
                            y_tr_for_naive, y_te = y_all[:split], y_all[split:]
                            # v2.62.0: evaluation rows carry a covariate
                            # without a forecast at its last reading, so
                            # an arm shows what that covariate is worth to
                            # a forecast, not what its reading from the
                            # predicted interval would be worth.
                            if held_arm:
                                X_te = _nan_to_num_guarded(
                                    hold_covariates_at_last_reading(
                                        combined, held_arm,
                                        rows=np.arange(split, len(combined)),
                                    )[feature_cols].values.astype(np.float32),
                                    "covariate-analysis tree matrix",
                                    feature_cols,
                                )

                            model.fit(
                                X_tr, y_tr_for_naive, feature_names=feature_cols,
                                epoch_callback=_cancel_cb,
                            )
                            y_pred = model.predict(X_te)
                            y_pred_flat = y_pred.ravel() if y_pred.ndim > 1 else y_pred

                        # Defensive length alignment (e.g. neural bridge can
                        # leave a row off the end if max_horizon clips it)
                        if len(y_pred_flat) != len(y_te):
                            n = min(len(y_pred_flat), len(y_te))
                            y_pred_flat = y_pred_flat[-n:]
                            y_te = y_te[-n:]

                        if len(y_te) == 0:
                            return float('nan'), float('nan'), float('nan')

                        mae_val = float(np.nanmean(np.abs(y_te - y_pred_flat)))
                        rmse_val = float(np.sqrt(np.nanmean((y_te - y_pred_flat) ** 2)))
                        # MASE: scale by naive 1-step forecast error from train
                        naive_err = float(np.mean(np.abs(np.diff(y_tr_for_naive))))
                        mase_val = (
                            float(np.nanmean(np.abs(y_te - y_pred_flat)) / naive_err)
                            if naive_err > 0 else float('nan')
                        )
                        return mae_val, rmse_val, mase_val

                    mae_val, rmse_val, mase_val = await asyncio.get_running_loop().run_in_executor(
                        None, _train_and_eval
                    )

                    results[config_label][model_name] = CovariateAnalysisCellResult(
                        mae=round(mae_val, 4),
                        rmse=round(rmse_val, 4),
                        mase=round(mase_val, 3) if np.isfinite(mase_val) else float('nan'),
                    )

                    completed += 1
                    logger.info(
                        f"  [{completed}/{len(configs) * len(exp_cfg.models_enabled)}] "
                        f"{config_label} × {model_name}: MAE={mae_val:.4f}"
                    )

                    # Update progress
                    if self.web_app:
                        da = self.web_app.state.appstate.covariate_analysis_results[exp_cfg.name]
                        da.completed_runs = completed
                        da.results = results

                except Exception as e:
                    logger.warning(f"  Covariate analysis failed for {config_label} × {model_name}: {e}")
                    results[config_label][model_name] = CovariateAnalysisCellResult(mae=np.nan, rmse=np.nan, mase=float('nan'))
                    completed += 1

        # Compute % change vs baseline for all three metrics
        _nan_cell = CovariateAnalysisCellResult(mae=np.nan, rmse=np.nan, mase=float('nan'))
        baseline = results.get("All covariates", {})
        for config_label in results:
            for model_name in results[config_label]:
                cell = results[config_label][model_name]
                base = baseline.get(model_name, _nan_cell)
                if base.mae > 0 and np.isfinite(cell.mae) and np.isfinite(base.mae):
                    cell.change_pct = round((cell.mae - base.mae) / base.mae * 100, 1)
                if base.rmse > 0 and np.isfinite(cell.rmse) and np.isfinite(base.rmse):
                    cell.rmse_change_pct = round((cell.rmse - base.rmse) / base.rmse * 100, 1)
                if base.mase > 0 and np.isfinite(cell.mase) and np.isfinite(base.mase):
                    cell.mase_change_pct = round((cell.mase - base.mase) / base.mase * 100, 1)

        # Generate recommendations. All percentages use baseline (All
        # covariates) as denominator, matching the change_pct shown in
        # the table. Two passes:
        #   1. Per-model overall — does the model want covariates at all?
        #   2. Per-covariate consensus — across models that DO want
        #      covariates, is there agreement on a specific one to keep
        #      or drop?
        # The `variant` field is a semantic name (good / warning / bad /
        # info); the colour mapping lives in the template so the palette
        # can evolve without touching the backend (LOW-5).
        recommendations = []
        no_cov = results.get("No covariates", {})

        # Pass 1: per-model overall covariate value.
        # Track which models would do better with no covariates so we
        # can suppress contradictory per-covariate "Keep X" recs for
        # those models in pass 2 (HIGH-5: avoid contradictory recs).
        models_better_without_covs: set = set()
        for model_name in models_to_run:
            base_mae = baseline.get(model_name, _nan_cell).mae
            no_cov_mae = no_cov.get(model_name, _nan_cell).mae
            if not np.isnan(base_mae) and not np.isnan(no_cov_mae) and base_mae > 0:
                # Positive = removing covariates increases error (covariates help)
                # Negative = removing covariates decreases error (covariates hurt)
                change_pct = (no_cov_mae - base_mae) / base_mae * 100
                if change_pct > 5:
                    recommendations.append({
                        "icon": "✓",
                        "text": (
                            f"Covariates help {model_name} — without them, typical "
                            f"forecast error is {change_pct:.1f}% larger."
                        ),
                        "variant": "good",
                    })
                elif change_pct < -3:
                    models_better_without_covs.add(model_name)
                    recommendations.append({
                        "icon": "⚠",
                        "text": (
                            f"{model_name} forecasts better without covariates — "
                            f"removing them all reduces typical error by {abs(change_pct):.1f}%."
                        ),
                        "variant": "warning",
                    })

        # Pass 2: per-covariate cross-model consensus.
        # Exclude models from pass 1 that already prefer no covariates,
        # so the "Keep X" voice doesn't contradict their own overall
        # recommendation. If excluding leaves us with <2 models, skip
        # the rec rather than emit a single-model claim.
        for cov_col in covariate_cols:
            label = f"Without {cov_col}"
            dropped = results.get(label, {})

            impacts = {}
            for m in models_to_run:
                if m in models_better_without_covs:
                    continue
                d_mae = dropped.get(m, _nan_cell).mae
                b_mae = baseline.get(m, _nan_cell).mae
                if np.isfinite(d_mae) and np.isfinite(b_mae) and b_mae > 0:
                    impacts[m] = (d_mae - b_mae) / b_mae * 100

            if len(impacts) < 2:
                continue

            avg_impact = np.mean(list(impacts.values()))
            # MED-7: symmetric ±2% threshold matching the row-level
            # Remove button gate in the template.
            n_helps = sum(1 for v in impacts.values() if v > 2)
            n_hurts = sum(1 for v in impacts.values() if v < -2)
            n_models = len(impacts)
            suppressed = len(models_better_without_covs)
            qual = (
                f" (excluding {suppressed} model(s) that prefer no covariates)"
                if suppressed else ""
            )

            if n_helps == n_models and avg_impact > 3:
                recommendations.append({
                    "icon": "✓",
                    "text": (
                        f"Keep {cov_col} — dropping it grows typical error by "
                        f"{avg_impact:.1f}% across all {n_models} tested models{qual}."
                    ),
                    "variant": "good",
                })
            elif n_hurts == n_models and avg_impact < -2:
                recommendations.append({
                    "icon": "✗",
                    "text": (
                        f"Consider removing {cov_col} — dropping it reduces typical "
                        f"error by {abs(avg_impact):.1f}% across all {n_models} "
                        f"tested models{qual}."
                    ),
                    "variant": "bad",
                })
            elif n_helps > n_models / 2 and avg_impact > 3:
                recommendations.append({
                    "icon": "✓",
                    "text": (
                        f"Keep {cov_col} — {n_helps}/{n_models} models forecast "
                        f"worse without it (+{avg_impact:.1f}% typical error){qual}."
                    ),
                    "variant": "good",
                })
            elif n_hurts > n_models / 2 and avg_impact < -2:
                recommendations.append({
                    "icon": "✗",
                    "text": (
                        f"Consider removing {cov_col} — {n_hurts}/{n_models} models "
                        f"forecast better without it ({avg_impact:.1f}% typical error){qual}."
                    ),
                    "variant": "bad",
                })

        # MED-5: never leave the panel silent on a completed run. If no
        # rule fired, tell the user the analysis ran but found no strong
        # signal — that's a useful conclusion in its own right and
        # reassures them the run wasn't a failure.
        if not recommendations and results:
            recommendations.append({
                "icon": "ℹ",
                "text": (
                    "No covariate had a strong effect (>3% change in typical error) "
                    "on any tested model. Your current configuration looks well-balanced."
                ),
                "variant": "info",
            })

        # Single-fold caveat. Always emitted alongside any populated
        # rec block so the user reads the rankings with appropriate
        # confidence (HIGH-5).
        if recommendations:
            recommendations.append({
                "icon": "ⓘ",
                "text": (
                    "Rankings are based on one 80/20 split — rerun the analysis "
                    "to confirm borderline results before applying."
                ),
                "variant": "info",
            })

        # Store final results
        if self.web_app:
            da = self.web_app.state.appstate.covariate_analysis_results[exp_cfg.name]
            da.status = "completed"
            da.results = results
            da.recommendations = recommendations
            da.completed_runs = completed

        logger.info("")
        logger.info(f"  Covariate Analysis Complete")
        logger.info(f"  {'─' * 50}")
        for rec in recommendations:
            logger.info(f"  {rec['icon']} {rec['text']}")
        logger.info(f"  {'─' * 50}")
        logger.info(f"{'=' * 60}")

    def _note_success(self) -> None:
        """Record a successful forecast or retrain for the heartbeat.

        v2.52.7: ``_check_ha_states`` posts ``sensor.mlfl_last_run`` with
        this time within a minute. Posting it here instead would let any
        experiment re-create it right after an HA restart and hide the loss
        from the check.
        """
        self._last_success_at = datetime.now(timezone.utc)

    async def _post_heartbeat(self, stamp: datetime) -> bool:
        """Post ``sensor.mlfl_last_run`` with *stamp*; True on success."""
        try:
            if not self.ha_interface:
                return False
            logger.debug(f"Publishing heartbeat: {stamp.isoformat()}")
            return bool(await self.ha_interface.set_state(
                HEARTBEAT_ENTITY,
                stamp.isoformat(),
                attributes={
                    "friendly_name": "ML Forecast Lab Last Run",
                    "icon": "mdi:clock-check",
                    "experiments": len(self.config.experiments) if self.config else 0,
                },
            ))
        except Exception as e:
            logger.error(f"Failed to publish heartbeat: {e}", exc_info=True)
            return False

    async def main_loop(self):
        """
        Main application event loop.

        Runs continuously, performing updates at configured intervals for each experiment.
        """
        logger.info("Starting main event loop...")
        self.running = True

        # Register signal handlers for graceful shutdown
        def signal_handler(sig, frame):
            logger.info(f"Received signal {sig}, initiating graceful shutdown...")
            self.running = False

        signal.signal(signal.SIGTERM, signal_handler)
        signal.signal(signal.SIGINT, signal_handler)

        self._init_timers(datetime.now(timezone.utc))

        while self.running:
            try:
                now = datetime.now(timezone.utc)

                # Reload config so schedule changes from UI take effect
                # (only reload occasionally to avoid disk thrashing)
                if int(now.timestamp()) % 30 == 0:
                    try:
                        await self.load_config()
                    except Exception:
                        pass

                # v2.52.7: re-post the app's sensors if HA lost them.
                if (self._next_states_check is None
                        or now >= self._next_states_check):
                    self._next_states_check = now + timedelta(
                        seconds=HA_STATES_CHECK_SECONDS
                    )
                    if not self._states_check_running:
                        self._states_check_running = True
                        self._spawn(self._check_ha_states())

                # Check each experiment's schedule
                for exp_cfg in self.config.experiments:
                    fc_mins = exp_cfg.forecast_every_minutes or self.config.forecast_every_minutes
                    rt_hrs = exp_cfg.retrain_every_hours or self.config.retrain_every_hours

                    # Initialise new experiments that didn't exist before
                    if exp_cfg.name not in self._next_forecast_per_exp:
                        self._next_retrain_per_exp[exp_cfg.name] = now
                        self._next_forecast_per_exp[exp_cfg.name] = now + timedelta(seconds=fc_mins * 60)

                    # Retrain this experiment (queued sequentially)
                    if (now >= self._next_retrain_per_exp[exp_cfg.name]
                            and exp_cfg.name not in self._running_tasks):
                        # Check not already queued
                        already_queued = any(
                            q.name == exp_cfg.name
                            for q in self._retrain_queue._queue
                        )
                        if not already_queued:
                            self._next_retrain_per_exp[exp_cfg.name] = now + timedelta(seconds=rt_hrs * 3600)
                            await self._retrain_queue.put(exp_cfg)
                            self._spawn(self._retrain_queue_consumer())

                    # Forecast this experiment
                    if (now >= self._next_forecast_per_exp[exp_cfg.name]
                            and not self._forecast_running.get(exp_cfg.name, False)):
                        self._next_forecast_per_exp[exp_cfg.name] = now + timedelta(seconds=fc_mins * 60)
                        # Reserve the slot synchronously so a second scheduler
                        # tick can't double-fire this experiment before the
                        # task body runs and sets the flag itself.
                        self._forecast_running[exp_cfg.name] = True
                        self._spawn(self._forecast_single(exp_cfg))

                # Update UI countdowns
                if self.web_app:
                    for exp_cfg in self.config.experiments:
                        status = self.web_app.state.appstate.experiment_statuses.get(
                            exp_cfg.name
                        )
                        if status and exp_cfg.name in self._next_forecast_per_exp:
                            status.next_forecast_in_seconds = max(
                                0, int((self._next_forecast_per_exp[exp_cfg.name] - now).total_seconds())
                            )
                            status.next_retrain_in_seconds = max(
                                0, int((self._next_retrain_per_exp[exp_cfg.name] - now).total_seconds())
                            )
                            status.next_update_in_seconds = status.next_forecast_in_seconds

                await asyncio.sleep(1)

            except Exception as e:
                logger.error(f"Error in main loop: {e}", exc_info=True)
                await asyncio.sleep(5)

        logger.info("Main event loop terminated")

    def _init_timers(self, now: datetime) -> None:
        """Set each experiment's first forecast and retrain times.

        Per-experiment timers: each experiment has its own forecast/retrain
        schedule, falling back to global config if not set.
        """
        self._next_forecast_per_exp = {}
        self._next_retrain_per_exp = {}

        for exp_cfg in self.config.experiments:
            fc_mins = exp_cfg.forecast_every_minutes or self.config.forecast_every_minutes
            rt_hrs = exp_cfg.retrain_every_hours or self.config.retrain_every_hours
            if exp_cfg.mode == "production":
                # Production experiments retrain immediately on startup so
                # cached models exist and forecast sensors get published
                # right away — unless _restore_cached_models already
                # populated a fresh cache from disk, in which case defer
                # to when the schedule would have fired next. Avoids
                # thrashing through N sequential retrains on every restart.
                cached = self._cached_models.get(exp_cfg.name)
                cached_ts = cached.get("trained_at") if cached else None
                if cached_ts is not None and (now - cached_ts).total_seconds() < rt_hrs * 3600:
                    age_m = (now - cached_ts).total_seconds() / 60
                    self._next_retrain_per_exp[exp_cfg.name] = cached_ts + timedelta(seconds=rt_hrs * 3600)
                    logger.info(
                        f"Timers for {exp_cfg.name}: forecast every {fc_mins}m, "
                        f"retrain in {((self._next_retrain_per_exp[exp_cfg.name] - now).total_seconds() / 3600):.1f}h "
                        f"(restored cache is {age_m:.0f}m old)"
                    )
                else:
                    self._next_retrain_per_exp[exp_cfg.name] = now
                    stale_reason = (
                        f"cache {((now - cached_ts).total_seconds() / 3600):.1f}h old, stale"
                        if cached_ts is not None
                        else "no cached model"
                    )
                    logger.info(
                        f"Timers for {exp_cfg.name}: forecast every {fc_mins}m, "
                        f"retrain IMMEDIATELY ({stale_reason})"
                    )
            else:
                self._next_retrain_per_exp[exp_cfg.name] = now + timedelta(
                    seconds=rt_hrs * 3600
                )
                logger.info(
                    f"Timers for {exp_cfg.name}: forecast every {fc_mins}m, "
                    f"retrain in {rt_hrs}h"
                )
            # v2.52.7: a restored model forecasts shortly after start, not
            # a full cadence later — HA does not restore the app's sensors
            # across its own restart. Experiments retraining now publish
            # when the retrain finishes.
            if exp_cfg.mode == "production" and cached:
                self._next_forecast_per_exp[exp_cfg.name] = now + min(
                    timedelta(seconds=STARTUP_FORECAST_DELAY_SECONDS),
                    timedelta(minutes=fc_mins),
                )
            else:
                self._next_forecast_per_exp[exp_cfg.name] = now + timedelta(seconds=fc_mins * 60)

    async def shutdown(self):
        """Gracefully shutdown the application."""
        logger.info("Shutting down ML Forecast Lab...")

        self.running = False

        if self.server:
            logger.info("Shutting down web server...")
            self.server.should_exit = True
            await asyncio.sleep(1)

        if self.history_db:
            logger.info("Closing database connection...")
            try:
                self.history_db.close()
            except Exception as e:
                logger.warning(f"Error closing database: {e}")

        logger.info("Shutdown complete")

    async def run(self):
        """
        Main entry point for the application.

        Initialises all components and starts the main event loop with web server.
        """
        try:
            from ml_forecast_lab import __version__
            logger.info("")
            logger.info("╔══════════════════════════════════════════════╗")
            logger.info(f"║  ML Forecast Lab v{__version__:<27}║")
            logger.info("║  Multi-model ML forecasting for HA          ║")
            logger.info("╚══════════════════════════════════════════════╝")
            logger.info("")

            # Setup directories
            self._setup_directories()

            # Load configuration
            await self.load_config()

            # Apply runtime resource limits (CPU threads, nice value) from
            # AppConfig BEFORE component init pulls in the heavy ML stacks
            # (torch, lightgbm, xgboost) so their thread pools spawn with
            # the right ceiling. Previously these settings were stored in
            # mlfl.yaml and shown on the System page but never applied.
            self._apply_runtime_resources()

            # Initialise components
            await self.initialise_components()

            # Restore any production models persisted by a previous run
            # before main_loop decides whether to queue immediate retrains.
            self._restore_cached_models()

            # v2.52.5: and the last resolved source units, so the first
            # publish keeps its unit while a target is still absent from HA.
            self._source_units_path = Path(
                "/data/ml_forecast_lab/source_units.json"
            )
            self._restore_source_units()
            # v2.52.7: and which sensors it posted, so ones it no longer
            # produces can be removed.
            self._published_entities_path = Path(
                "/data/ml_forecast_lab/published_entities.json"
            )
            self._restore_published_entities()

            # Start web server
            await self.start_web_server()
            self._sync_restored_models_to_ui()

            # Run main event loop
            await self.main_loop()

        except KeyboardInterrupt:
            logger.info("Received keyboard interrupt")
        finally:
            await self.shutdown()

    async def _publish_benchmark_outcome(
        self, exp_cfg, started_at: datetime, ran: Optional[bool],
    ) -> None:
        """Post ``_last_benchmark`` after a benchmark that raised nothing:
        ``failed`` when it found no measured target data (*ran* False),
        else ``completed`` with its duration and this run's winner."""
        if ran is False:
            await self._publish_lifecycle_sensor(
                exp_cfg, "benchmark", "failed",
                {"error": "no measured target data in the history window"},
            )
            return
        duration = (datetime.now(timezone.utc) - started_at).total_seconds()
        attrs = {"duration_seconds": round(duration, 1)}
        br = (self.web_app.state.appstate.benchmark_results.get(exp_cfg.name)
              if self.web_app else None)
        if br and getattr(br, "best_model_name", None):
            attrs["winner"] = br.best_model_name
        await self._publish_lifecycle_sensor(exp_cfg, "benchmark", "completed", attrs)

    async def _publish_lifecycle_sensor(
        self,
        exp_cfg,
        event: str,
        outcome: str,
        attrs: Optional[dict] = None,
    ) -> None:
        """Publish a `last_<event>` companion sensor for HA automations.

        ``event`` is one of ``"benchmark"`` / ``"retrain"``. ``outcome``
        is ``"completed"`` / ``"failed"`` / ``"started"`` — captured as the
        ``outcome`` attribute, while the sensor state is the ISO timestamp
        of the event (typed as device_class=timestamp so HA picks it up
        without further config).

        Entity ID follows the same prefix / name convention as the
        forecast sensors: ``sensor.{publish_prefix}{publish_name}_last_<event>``.
        Best-effort: failures are logged but don't propagate, so a stale HA
        REST token won't break the user-visible benchmark or retrain cycle.

        v2.52.7: the id is recorded so it can be removed once the
        experiment no longer produces it.
        """
        if not self.ha_interface:
            return
        try:
            publish_name = exp_cfg.publish_name or exp_cfg.name
            prefix = exp_cfg.publish_prefix or "mlfl_"
            entity_id = f"sensor.{prefix}{publish_name}_last_{event}"
            now_iso = datetime.now(timezone.utc).isoformat()
            payload_attrs = {
                "outcome": outcome,
                "experiment": exp_cfg.name,
                "event": event,
                "device_class": "timestamp",
                "friendly_name": f"{exp_cfg.name} last {event}",
                "icon": "mdi:flask" if event == "benchmark" else "mdi:autorenew",
            }
            if attrs:
                payload_attrs.update(attrs)
            self._record_published(exp_cfg.name, [entity_id])
            await self.ha_interface.set_state(entity_id, now_iso, payload_attrs)
        except Exception as e:
            # Lifecycle publish is best-effort. A failure here must not
            # abort the calling benchmark / retrain code path.
            logger.debug(
                "Lifecycle sensor publish for %s/%s failed: %s",
                getattr(exp_cfg, "name", "?"), event, e,
            )

    def _apply_runtime_resources(self) -> None:
        """Apply ``cpu_cores`` and ``nice_priority`` from AppConfig.

        Previously these knobs were persisted to mlfl.yaml and surfaced on
        the System page but nothing in the codebase read them — training
        saturated every core regardless of the user's choice. We now cap
        the BLAS / OMP / torch thread pools and set the process nice value
        once at startup, before any model backend imports. Per-thread
        env-vars also affect numpy's downstream BLAS calls in workers that
        spawn after this point.
        """
        if not self.config:
            return

        cpu_cores = int(getattr(self.config, "cpu_cores", 0) or 0)
        system_cores = os.cpu_count() or 1
        threads = cpu_cores if 1 <= cpu_cores <= system_cores else system_cores

        # Set the env vars BLAS libraries pick up at import time. Workers
        # forked after this point inherit them; libraries already imported
        # (numpy is loaded at the top of this module) won't change their
        # current pool size from the env var alone, which is why we also
        # call torch.set_num_threads below.
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            os.environ[var] = str(threads)

        try:
            import torch
            torch.set_num_threads(threads)
            try:
                torch.set_num_interop_threads(threads)
            except RuntimeError:
                # set_num_interop_threads can only be called before any
                # parallel work begins; subsequent calls raise. Safe to
                # ignore — the value persists from the first call.
                pass
        except ImportError:
            pass

        self._applied_cpu_threads = threads

        nice_priority = int(getattr(self.config, "nice_priority", 10) or 0)
        try:
            # PRIO_PROCESS=0 sets an absolute nice value (preferred over
            # os.nice which is relative). Linux kernel silently clamps to
            # [-20, 19]; raising priority (negative values) requires
            # CAP_SYS_NICE which an unprivileged add-on container does not
            # have, so values below 0 will fail with PermissionError —
            # treat as "stay at current priority" rather than crash.
            os.setpriority(os.PRIO_PROCESS, 0, nice_priority)
            self._applied_nice = nice_priority
        except (PermissionError, OSError) as e:
            logger.warning(
                "Could not set nice priority to %d (need CAP_SYS_NICE for "
                "values below 0): %s. Process will run at default priority.",
                nice_priority, e,
            )
            try:
                self._applied_nice = os.getpriority(os.PRIO_PROCESS, 0)
            except OSError:
                self._applied_nice = None

        warn_floor = max(1, (system_cores + 1) // 2)
        if threads < warn_floor:
            logger.warning(
                "Training thread cap of %d is below half the available cores "
                "(%d) — benchmarks will be noticeably slower. Raise "
                "'Training CPU cores' on the System page if this is not "
                "intentional.",
                threads, system_cores,
            )

        logger.info(
            "Runtime resources applied: %d CPU thread(s), nice=%s "
            "(system has %d core(s))",
            threads,
            self._applied_nice if self._applied_nice is not None else "unchanged",
            system_cores,
        )

    @staticmethod
    def _setup_directories():
        """Create necessary directories for application operation."""
        directories = [
            Path("/data/ml_forecast_lab"),
            Path("/data/ml_forecast_lab/models"),
            Path("/data/ml_forecast_lab/logs"),
            Path("/config/ml_forecast_lab"),
        ]

        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
            logger.debug(f"Directory ready: {directory}")


async def main():
    """
    Async entry point for ML Forecast Lab.

    Creates and runs the main application instance.
    """
    app = MLForecastLabApp()
    await app.run()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Application terminated by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
        sys.exit(1)
