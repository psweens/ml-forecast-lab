"""
Benchmarking orchestrator for ML Forecast Lab.

Manages cross-validated model training and evaluation, computing metrics
across multiple folds and ranking models by performance.
"""

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ml_forecast_lab.models.base import (
    ForecastModel, TrainingCancelled, predict_sequence_with_context,
)
from ml_forecast_lab.features import recency_weights, window_recency_weights
from ml_forecast_lab.preprocessing import (
    clamp_forecast_blowup, level_log_forecast, log_level_factor,
)

from .metrics import MetricRegistry, get_metric_registry

logger = logging.getLogger(__name__)

# Issue times per test fold for the published-forecast evaluation. The
# stride is not a divisor of a day at any common interval, so issue times
# walk through the day; the cap bounds a tabular backend's recursion cost
# (one predict call per step per origin) on small hardware.
HORIZON_ORIGIN_STRIDE = 7
HORIZON_MAX_ORIGINS_PER_FOLD = 24


def _with_horizon_tail(frame, label_mask, n_rows, interval_minutes):
    """``frame`` with ``n_rows`` further grid rows after its last one, all
    NaN, and ``label_mask`` extended with False for them.

    v2.62.0: gives the last test rows of a fold the future-block positions
    their extended windows need. Returns the inputs unchanged when there is
    nothing to add or the frame has no DatetimeIndex.
    """
    if n_rows <= 0 or not isinstance(frame.index, pd.DatetimeIndex) or len(frame) == 0:
        return frame, label_mask
    step = pd.Timedelta(minutes=max(1, int(interval_minutes)))
    tail = pd.date_range(frame.index[-1] + step, periods=n_rows, freq=step)
    extended = frame.reindex(frame.index.append(tail))
    mask = np.concatenate([
        np.asarray(label_mask, dtype=bool), np.zeros(n_rows, dtype=bool),
    ])
    return extended, mask


def horizon_origin_positions(test_positions, horizon, n_grid):
    """Grid positions the published-forecast evaluation issues forecasts
    from in one test fold: the fold's rows whose whole horizon lies inside
    the history, every ``HORIZON_ORIGIN_STRIDE``-th, thinned evenly to at
    most ``HORIZON_MAX_ORIGINS_PER_FOLD``.

    v2.62.0: one list for every backend. Tabular and sequence backends used
    to thin their own row lists (the fold's rows, and the windows that fit
    inside the fold), so the two lists had few positions in common and the
    evaluation, which scores only shared issue times, discarded most of
    the forecasts.
    """
    pos = np.asarray(test_positions, dtype=int)
    pos = pos[(pos >= 1) & (pos + int(horizon) <= int(n_grid))]
    pos = pos[::HORIZON_ORIGIN_STRIDE]
    if len(pos) > HORIZON_MAX_ORIGINS_PER_FOLD:
        pos = pos[np.linspace(
            0, len(pos) - 1, HORIZON_MAX_ORIGINS_PER_FOLD,
        ).round().astype(int)]
    return pos


def grid_target(df, interval_minutes):
    """``df['target']`` on the complete regular grid its index spans (NaN
    where a row was excluded), or None when the frame cannot be placed."""
    if not isinstance(df.index, pd.DatetimeIndex) or len(df) < 2:
        return None
    if 'target' not in df.columns:
        return None
    interval = max(1, int(interval_minutes))
    grid = pd.date_range(df.index[0], df.index[-1], freq=f'{interval}min')
    return df['target'].reindex(grid)


def tabular_horizon_forecasts(
    model, df, feat_names, target, pos, horizon, interval_minutes,
    country=None, held_covariates=None,
):
    """A tabular backend's forecasts for the ``horizon`` steps after each
    grid position in ``pos``, made the way production makes them:
    recursively, each step fed the model's own earlier output.

    ``target`` is ``grid_target(df, ...)``. A covariate with a forecast
    takes the frame's measured values as that forecast (the "perfect
    covariate" basis); one in ``held_covariates`` has none and is held at
    its last reading before each issue time, with its indicator (v2.62.0).
    Returns an array of shape ``(len(pos), horizon)`` in the frame's own
    space.
    """
    from ml_forecast_lab.features import (
        ENGINEERED_TEMPORAL_COLUMNS, recursive_tree_forecast,
    )
    from ml_forecast_lab.preprocessing import is_target_derived_feature

    exo_cols = [
        c for c in feat_names
        if c not in ENGINEERED_TEMPORAL_COLUMNS
        and not is_target_derived_feature(c)
    ]
    exogenous = (
        df[exo_cols].reindex(target.index).ffill().fillna(0.0)
        if exo_cols else None
    )
    # v2.62.0: columns the published forecast cannot know past the
    # issue time. Row p - 1 is the last row of the history handed to
    # the forecast below; the ffill above makes it the last supervised
    # row when that grid slot has no label.
    carried = []
    if exogenous is not None:
        for c, flag in (held_covariates or {}).items():
            if c in exogenous.columns:
                carried.append(c)
                if flag is not None and flag in exogenous.columns:
                    carried.append(flag)
    carried_values = (
        exogenous[carried].to_numpy(dtype=float) if carried else None
    )
    out = np.empty((len(pos), int(horizon)))
    for i, p in enumerate(pos):
        fc = recursive_tree_forecast(
            model.predict, feat_names, target.iloc[:p], int(horizon),
            int(interval_minutes),
            country=country or None,
            exogenous=exogenous,
            held=(
                dict(zip(carried, carried_values[p - 1]))
                if carried else None
            ),
        )
        out[i] = fc.to_numpy()
    return out


# v2.64.0: fewest in-sample forecasts a tabular backend's level factor is
# read from; with fewer its fitted values are used instead.
LOG_LEVEL_MIN_ORIGINS = 4


def tabular_log_level_factor(
    model, df, feat_names, rows, horizon, interval_minutes,
    country=None, held_covariates=None, weights=None,
) -> Optional[float]:
    """Level factor of a tabular backend under ``log_transform``, read
    from forecasts made the way they are published (v2.64.0).

    A tree backend's published forecast is recursive: past its first step
    it runs on its own output, and is smoother than the one-step values
    the model was fitted to. The smoother a forecast in log space, the
    further ``expm1`` of it lies below the mean, so fitted values
    understate the factor the published forecast needs. This issues
    whole-horizon forecasts from up to ``HORIZON_MAX_ORIGINS_PER_FOLD``
    issue times spread through ``rows`` (the rows the model was fitted on,
    positions in ``df``) and returns measured total over forecast total
    (``preprocessing.log_level_factor``). Only forecasts whose whole
    horizon lies inside ``rows`` count, so no label after the fitted rows
    is read. ``weights`` are the fit's per-row sample weights; a forecast
    takes the weight of the row it is issued from.

    Returns None when fewer than ``LOG_LEVEL_MIN_ORIGINS`` such forecasts
    exist or the frame has no regular grid.
    """
    target = grid_target(df, interval_minutes)
    if target is None or getattr(model, 'is_neural', False):
        return None
    rows = np.asarray(rows, dtype=int)
    if len(rows) == 0:
        return None
    horizon = int(horizon)
    row_pos = target.index.get_indexer(df.index[rows])
    end = int(row_pos.max()) + 1
    pos = horizon_origin_positions(row_pos, horizon, end)
    if len(pos) < LOG_LEVEL_MIN_ORIGINS:
        return None
    forecasts = tabular_horizon_forecasts(
        model, df, feat_names, target, pos, horizon, interval_minutes,
        country=country, held_covariates=held_covariates,
    )
    values = target.to_numpy(dtype=float)
    measured = np.stack([values[p:p + horizon] for p in pos])
    w = None
    if weights is not None and len(weights) == len(rows):
        by_pos = np.full(len(values), np.nan)
        by_pos[row_pos] = np.asarray(weights, dtype=float)
        w = pd.Series(by_pos).ffill().bfill().to_numpy()[pos]
    return log_level_factor(measured, forecasts, w)


@dataclass
class ModelResult:
    """
    Results for a single model across all cross-validation folds.

    Attributes
    ----------
    model_name : str
        Model identifier.
    metrics : dict[str, float]
        Aggregated metrics (mean across folds).
    fold_metrics : list[dict[str, float]]
        Per-fold metrics.
    train_times : list[float]
        Training time in seconds for each fold.
    inference_times : list[float]
        Inference time in seconds for each fold.
    """

    model_name: str
    metrics: Dict[str, float] = field(default_factory=dict)
    fold_metrics: List[Dict[str, float]] = field(default_factory=list)
    train_times: List[float] = field(default_factory=list)
    inference_times: List[float] = field(default_factory=list)
    fold_predictions: List[np.ndarray] = field(default_factory=list)
    fold_actuals: List[np.ndarray] = field(default_factory=list)
    fold_train_targets: List[np.ndarray] = field(default_factory=list)
    fold_train_metrics: List[Dict[str, float]] = field(default_factory=list)
    train_metrics: Dict[str, float] = field(default_factory=dict)
    training_history: Optional[Dict[str, List[float]]] = field(default=None)
    # Daily-cumulative metrics: same MAE/RMSE/MASE but computed on per-day
    # totals (each day's predictions summed, each day's actuals summed,
    # then compared). Better for use cases where the daily total matters
    # more than per-interval precision (e.g. daily energy / hot-water demand).
    daily_fold_metrics: List[Dict[str, float]] = field(default_factory=list)
    daily_metrics: Dict[str, float] = field(default_factory=dict)
    # Full-horizon forecasts issued from inside each test fold, as
    # (issue timestamps, point forecasts of shape (n, future_periods)) in
    # the sensor's own units. The forecast a backend publishes — recursive
    # for tabular backends, the multi-horizon head for sequence backends —
    # scored by ``BenchmarkRunner.score_published_forecasts``.
    horizon_folds: List[Tuple[pd.DatetimeIndex, np.ndarray]] = field(default_factory=list)

    @property
    def mean_train_time(self) -> float:
        """Average training time across folds."""
        if not self.train_times:
            return np.nan
        return float(np.mean(self.train_times))

    @property
    def std_train_time(self) -> float:
        """Standard deviation of training time across folds."""
        if len(self.train_times) < 2:
            return np.nan
        return float(np.std(self.train_times))

    @property
    def mean_inference_time(self) -> float:
        """Average inference time across folds."""
        if not self.inference_times:
            return np.nan
        return float(np.mean(self.inference_times))

    @property
    def std_inference_time(self) -> float:
        """Standard deviation of inference time across folds."""
        if len(self.inference_times) < 2:
            return np.nan
        return float(np.std(self.inference_times))


@dataclass
class BenchmarkResult:
    """
    Complete benchmarking results for all models.

    Attributes
    ----------
    experiment_name : str
        Name of the experiment.
    model_results : dict[str, ModelResult]
        Results for each model.
    rankings : dict[str, int]
        Ranking of models (1 = best, based on production_metric).
    best_model : str
        Name of the best-performing model.
    best_metric_value : float
        Metric value of the best model.
    metric_used : str
        Name of the metric used for ranking.
    timestamp : datetime
        When the benchmark was run.
    cv_strategy : str
        Cross-validation strategy used ('walk_forward' or 'sliding_window').
    n_folds : int
        Number of cross-validation folds.
    """

    experiment_name: str
    model_results: Dict[str, ModelResult] = field(default_factory=dict)
    rankings: Dict[str, int] = field(default_factory=dict)
    # Parallel ranking computed from daily-cumulative metrics. The primary
    # `rankings` (per-interval, h=1) still drives Promote / Tuning / sensor
    # publishing; `daily_rankings` is informational so users can see which
    # model wins on each criterion.
    daily_rankings: Dict[str, int] = field(default_factory=dict)
    best_model: str = ''
    best_metric_value: float = np.nan
    metric_used: str = ''
    timestamp: datetime = field(default_factory=datetime.now)
    cv_strategy: str = 'walk_forward'
    n_folds: int = 5
    # Models that failed at least one fold are excluded from the ranked
    # pool so they don't artificially take last-place "wins" off other
    # models. They still appear in ``model_results`` for diagnostic
    # surfaces; the UI shows them in a "did not complete" list rather
    # than at the bottom of the leaderboard.
    did_not_complete: List[str] = field(default_factory=list)
    # Published-forecast evaluation (``score_published_forecasts``): one
    # row per backend and reference forecast, best CRPS first, plus how
    # many days the scored forecasts span. Empty when it could not run.
    published_scores: List[Dict[str, Any]] = field(default_factory=list)
    published_evaluation_days: float = 0.0
    published_enough_evidence: bool = False
    # Models excluded from the daily-cumulative ranking specifically
    # (ranked in the per-interval leaderboard, but a fold's daily totals
    # weren't computable). Surfaced under the Daily table, not the main
    # leaderboard's DNC section.
    did_not_complete_daily: List[str] = field(default_factory=list)

    def to_dataframe(self) -> pd.DataFrame:
        """
        Convert results to a summary DataFrame.

        Returns
        -------
        pd.DataFrame
            Summary with columns: model, rank, metric_name, metric_mean,
            metric_std, train_time_mean, inference_time_mean.
        """
        rows = []
        for model_name, result in self.model_results.items():
            rank = self.rankings.get(model_name, -1)

            # Get mean and std for production metric
            metric_key = self.metric_used
            metric_values = [
                fm.get(metric_key, np.nan)
                for fm in result.fold_metrics
            ]
            metric_mean = float(np.nanmean(metric_values))
            metric_std = float(np.nanstd(metric_values)) if len(metric_values) > 1 else np.nan

            rows.append({
                'model': model_name,
                'rank': rank,
                'mean_rank': result.metrics.get('mean_rank', np.nan),
                'metric_name': self.metric_used,
                'metric_mean': metric_mean,
                'metric_std': metric_std,
                'train_time_mean': result.mean_train_time,
                'inference_time_mean': result.mean_inference_time,
            })

        return pd.DataFrame(rows).sort_values('rank')


class BenchmarkRunner:
    """
    Orchestrates cross-validated benchmarking of multiple forecast models.

    Manages train/test splits, feature building, model training, metric
    computation, and model ranking.
    """

    def __init__(
        self,
        experiment_cfg: Dict[str, Any],
        feature_builder: Callable,
        metric_registry: Optional[MetricRegistry] = None,
        held_covariates: Optional[Dict[str, Optional[str]]] = None,
    ) -> None:
        """
        Initialise the benchmark runner.

        Parameters
        ----------
        experiment_cfg : dict[str, Any]
            Configuration dictionary with:
            - 'name': experiment name
            - 'cv_strategy': 'walk_forward' or 'sliding_window'
            - 'cv_folds': number of folds
            - 'production_metric': metric to use for ranking
            - (other fields used by feature_builder)
        feature_builder : Callable
            Function(df, config, purpose) that builds features from data.
            Purpose is 'train' or 'test'.
        metric_registry : MetricRegistry, optional
            Registry of evaluation metrics. If None, uses global registry.
        held_covariates : dict, optional
            ``{covariate column: its indicator column, or None}`` for the
            covariates the published forecast has no future value for.
            v2.62.0: a tabular backend is scored with these as that
            forecast carries them — the last reading before the issue
            time, at every step — instead of their reading from the
            interval being predicted. Training rows are not changed.
            Empty or None scores every covariate from its own row.

        Raises
        ------
        ValueError
            If cv_strategy is invalid.
        """
        valid_strategies = {'walk_forward', 'sliding_window'}
        if experiment_cfg.get('cv_strategy', 'walk_forward') not in valid_strategies:
            raise ValueError(
                f'cv_strategy must be one of {valid_strategies}'
            )

        self.experiment_cfg = experiment_cfg
        self.feature_builder = feature_builder
        self.metric_registry = metric_registry or get_metric_registry()
        self.held_covariates = dict(held_covariates or {})

        self.cv_strategy = experiment_cfg.get('cv_strategy', 'walk_forward')
        self.cv_folds = experiment_cfg.get('cv_folds', 5)
        self.production_metric = experiment_cfg.get('production_metric') or 'mae'
        # v2.58.0: whether the metric was configured or left automatic (see
        # selects_on_published_forecast). A bare dict without the key is
        # treated as automatic.
        self.production_metric_explicit = bool(
            experiment_cfg.get('production_metric_explicit', False)
        )
        self.metrics = experiment_cfg.get('metrics', ['mae', 'rmse', 'mase'])

        logger.info(
            f'BenchmarkRunner initialised: '
            f'strategy={self.cv_strategy}, folds={self.cv_folds}, '
            f'metric={self.production_metric}'
        )

    def _prepare_train_test_splits(
        self, df: pd.DataFrame
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Prepare train/test fold indices based on CV strategy.

        Parameters
        ----------
        df : pd.DataFrame
            Input data.

        Returns
        -------
        list[tuple[np.ndarray, np.ndarray]]
            List of (train_indices, test_indices) tuples.

        Notes
        -----
        Walk-forward: train set grows; test set size = n // (n_folds + 1).
        Sliding window: fixed train and test sizes that slide forward; the
        stride is sized so the final fold's test window aligns with the end
        of the data (so the most recent rows are always evaluated).

        Both strategies honour ``cv_embargo_periods`` from the experiment
        config: that many rows immediately preceding each test window are
        excluded from training to prevent target leakage through lag /
        rolling features whose forecast horizon overlaps the test inputs.
        """
        n_samples = len(df)
        embargo = max(0, int(self.experiment_cfg.get('cv_embargo_periods', 0)))

        if self.cv_strategy == 'walk_forward':
            # Expanding train window, fixed test size. The final fold's test
            # window ends at n_samples so the leaderboard always reflects
            # the most-recent slice of the series.
            test_size = max(1, n_samples // (self.cv_folds + 1))
            splits: List[Tuple[np.ndarray, np.ndarray]] = []
            for fold in range(self.cv_folds):
                test_start = n_samples - test_size * (self.cv_folds - fold)
                test_end = min(test_start + test_size, n_samples)
                train_end = max(0, test_start - embargo)

                if test_start >= n_samples or train_end <= 0:
                    continue

                train_idx = np.arange(0, train_end)
                test_idx = np.arange(test_start, test_end)
                if len(train_idx) > 0 and len(test_idx) > 0:
                    splits.append((train_idx, test_idx))

        else:  # sliding_window
            # Fixed-size train and test windows that slide forward. The
            # previous implementation set train_size = test_size * cv_folds
            # with a stride of one test_size — that needs roughly
            # 2 * cv_folds * test_size rows to fit, so every fold past
            # the first produced out-of-range test indices on realistic
            # n_samples / cv_folds combinations. The new layout sizes the
            # train window to roughly half of what remains after a single
            # test slot, then distributes the leftover space as the stride
            # across the remaining folds, snapping the last fold's test to
            # the end of the data.
            test_size = max(1, n_samples // (self.cv_folds + 1))
            train_size = max(test_size, (n_samples - test_size - embargo) // 2)
            first_test_start = train_size + embargo
            last_test_start = max(first_test_start, n_samples - test_size)

            splits = []
            for fold in range(self.cv_folds):
                if self.cv_folds == 1:
                    test_start = first_test_start
                else:
                    # Linear interpolation of test_start across folds so the
                    # last fold's test window ends exactly at n_samples.
                    test_start = first_test_start + int(round(
                        fold * (last_test_start - first_test_start)
                        / (self.cv_folds - 1)
                    ))
                test_end = min(test_start + test_size, n_samples)
                train_end = max(0, test_start - embargo)
                train_start = max(0, train_end - train_size)

                if train_end <= train_start or test_end <= test_start:
                    continue
                if test_start >= n_samples:
                    continue

                train_idx = np.arange(train_start, train_end)
                test_idx = np.arange(test_start, test_end)
                splits.append((train_idx, test_idx))

        if not splits:
            raise ValueError(
                f'Could not create any CV splits for n={n_samples}, '
                f'folds={self.cv_folds}, embargo={embargo}, '
                f'strategy={self.cv_strategy}'
            )

        logger.info(
            f'Prepared {len(splits)} CV folds using {self.cv_strategy} '
            f'(embargo={embargo})'
        )
        return splits

    def run_single_model(
        self,
        df: pd.DataFrame,
        model: ForecastModel,
        fold_indices: List[Tuple[np.ndarray, np.ndarray]],
        epoch_callback: Any = None,
        precomputed_sequences: dict = None,
        cancel_event: Any = None,
        future_features_df: Optional[pd.DataFrame] = None,
        window_frame: Optional[pd.DataFrame] = None,
        window_label_mask: Optional[pd.Series] = None,
    ) -> ModelResult:
        """
        Run a single model across all CV folds.

        Parameters
        ----------
        df : pd.DataFrame
            Full time series data (the supervised frame — measured labels
            only).
        window_frame : pd.DataFrame, optional
            The complete-grid frame from ``resolve_missingness`` for
            sequence backends: contiguous in time, target causally
            imputed, missingness flagged per row. Sliding windows are
            positional, so building them over ``df`` silently time-warps
            every window that spans a label gap; folds slice this frame
            by timestamp instead. When absent (legacy callers, test
            fixtures with a RangeIndex) windows fall back to ``df``.
        window_label_mask : pd.Series, optional
            True where the window frame's label was measured. Training
            windows require every horizon label measured; evaluation
            windows only the h=1 label they are scored on.
        precomputed_sequences : dict, optional
            Fold index -> that fold's training windows, shared between
            calls that use the same frame, folds and window inputs (the
            trials of one tuning study). v2.62.0: a fold the dict does not
            hold is built here, exactly as without the dict, and stored in
            it, so every later call trains on the windows the first one
            built. The caller starts with an empty dict and never builds
            windows itself: a second builder is how tuning came to train
            past-only windows while this method trained extended ones.
        model : ForecastModel
            Model instance with fit and predict methods.
        fold_indices : list[tuple[np.ndarray, np.ndarray]]
            List of (train_indices, test_indices) tuples.

        Returns
        -------
        ModelResult
            Aggregated results across folds.
        """
        model_result = ModelResult(model_name=model.name)
        n_folds = len(fold_indices)

        # Wrap the caller's epoch callback so a set cancel_event raises
        # TrainingCancelled from inside the backend's epoch loop —
        # _emit_epoch re-raises it and fit() unwinds at the next epoch
        # boundary. This is the only way to stop an executor thread
        # that asyncio.Task.cancel() cannot reach (audit F10).
        if cancel_event is not None:
            _user_cb = epoch_callback

            def epoch_callback(**cb_data):  # noqa: F811 — deliberate shadow
                if cancel_event.is_set():
                    raise TrainingCancelled(
                        f'{model.name}: cancelled via stop-training'
                    )
                if _user_cb is not None:
                    _user_cb(**cb_data)

        # v2.62.0: the target on the grid the windows are cut from, for
        # backends that read history from before their window
        # (``history_before_window``). The values come from before each
        # window's first row, so a test window never sees its own labels.
        grid_history = None
        if window_frame is not None and 'target' in window_frame.columns:
            grid_history = window_frame['target']
        elif isinstance(df.index, pd.DatetimeIndex) and 'target' in df.columns:
            grid_history = df['target']

        for fold_idx, (train_idx, test_idx) in enumerate(fold_indices):
            if cancel_event is not None and cancel_event.is_set():
                raise TrainingCancelled(
                    f'{model.name}: cancelled before fold {fold_idx + 1}'
                )
            fold_start_time = time.time()
            logger.info(
                f'  [fold {fold_idx + 1}/{n_folds}] {model.name}: '
                f'train={len(train_idx)} test={len(test_idx)}'
            )

            # Capture DatetimeIndex BEFORE the reset so we can group test
            # predictions by date for daily-cumulative metrics. Falls back to
            # an empty DatetimeIndex when df has no DatetimeIndex (e.g. test
            # fixtures with RangeIndex).
            if isinstance(df.index, pd.DatetimeIndex):
                test_timestamps = df.index[test_idx]
                train_timestamps = df.index[train_idx]
            else:
                test_timestamps = pd.DatetimeIndex([])
                train_timestamps = pd.DatetimeIndex([])

            # Split data. The DatetimeIndex is kept: the feature builder
            # rebuilds rolling statistics and periodic lags per fold, and
            # without timestamps those shifts are positional — "48 rows
            # back" rather than "24 hours back" — which is wrong on any
            # frame whose rows are the supervised subset of a gappy grid.
            # Nothing downstream of here reads the index positionally.
            df_train = df.iloc[train_idx]
            df_test = df.iloc[test_idx]

            # Build features
            try:
                X_train = self.feature_builder(
                    df_train, self.experiment_cfg, purpose='train'
                )
                # v2.62.0: a test row is what a forecast issued one step
                # before it is fed. A covariate with no forecast is then
                # known up to the previous row only; the model was fitted
                # on its same-row reading, which training keeps.
                df_test_issue = df_test
                if self.held_covariates:
                    from ml_forecast_lab.features import (
                        hold_covariates_at_last_reading,
                    )
                    df_test_issue = hold_covariates_at_last_reading(
                        df, self.held_covariates, rows=test_idx,
                    )
                X_test = self.feature_builder(
                    df_test_issue, self.experiment_cfg, purpose='test'
                )
            except Exception as e:
                logger.error(
                    f'Feature building failed for model={model.name} fold={fold_idx + 1}/{len(fold_indices)}: {e}',
                    exc_info=True,
                )
                model_result.fold_metrics.append({})
                model_result.train_times.append(np.nan)
                model_result.inference_times.append(np.nan)
                continue

            # Extract targets (assume last column or 'target' column)
            if 'target' in df_train.columns:
                y_train = df_train['target'].values
                y_test = df_test['target'].values
            else:
                y_train = df_train.iloc[:, -1].values
                y_test = df_test.iloc[:, -1].values

            # Get feature names from dataframe columns
            feat_names = [c for c in df_train.columns if c != 'target']

            # v2.62.0: the fold's measured training labels, kept before a
            # sequence backend replaces y_train with its windows' labels.
            # mase and seasonal_mase divide by the naive error over these,
            # so the scale belongs to the fold and not to the input path
            # (a sequence backend's windows start window_size rows in and
            # stop future_periods rows short).
            y_train_fold = np.asarray(y_train, dtype=float)

            # Generate time-decay sample weights (exponential recency weighting)
            n_train_samples = len(y_train)
            # Fallback matches the ExperimentCfg default (0.0 = disabled);
            # a 7.0 fallback here silently enabled recency weighting for
            # any caller building a partial cfg dict (audit F18).
            # v2.64.0: the rule the production retrain uses too.
            sample_weights = recency_weights(
                n_train_samples,
                self.experiment_cfg.get('recency_half_life_days', 0.0),
                self.experiment_cfg.get('interval_minutes', 30),
            )  # None = equal weighting when disabled

            # Generate sliding window sequence data for neural models.
            # When `precomputed_sequences` is provided (tuning, where the
            # fold split is identical across all trials), the fold's
            # windows are built once, by the first call, and reused: every
            # later call skips the expensive create_sliding_windows call.
            sequence_kwargs = {}
            horizon_steps = None
            window_size = None
            neural_cov_cols = None
            if model.is_neural:
                pc = precomputed_sequences or {}
                pc_fold = pc.get(fold_idx)
                if pc_fold:
                    # Reuse the windows an earlier call built for this
                    # fold. v2.62.0: fit() gets what that call's fit() got,
                    # the extended-window flags and the per-window recency
                    # weights included.
                    sequence_kwargs['sequence_data'] = pc_fold['seq_X']
                    sequence_kwargs['channel_names'] = pc_fold.get('channel_names', [])
                    if pc_fold.get('extended_window'):
                        sequence_kwargs['extended_window'] = True
                        sequence_kwargs['past_window_size'] = pc_fold.get('window_size')
                    if pc_fold.get('window_step_index') is not None:
                        sequence_kwargs['window_step_index'] = pc_fold['window_step_index']
                    y_train = pc_fold['seq_y']
                    X_train = X_train[-len(y_train):]
                    sample_weights = window_recency_weights(
                        sample_weights, len(y_train),
                        kept=pc_fold.get('kept'), n_all=pc_fold.get('n_windows'),
                    )
                    window_size = pc_fold.get('window_size')
                    neural_cov_cols = pc_fold.get('neural_cov_cols', [])
                    horizon_steps = pc_fold.get('horizon_steps')
                    logger.debug(
                        f'Using precomputed sliding windows for {model.name}: '
                        f'{pc_fold["seq_X"].shape}'
                    )
                else:
                    try:
                        from ml_forecast_lab.features import create_sliding_windows
                        from ml_forecast_lab.features import (
                            neural_covariate_columns,
                        )
                        target_col = 'target'
                        neural_cov_cols = neural_covariate_columns(
                            df_train.columns,
                        )

                        # Use DENSE horizons matching the production training and
                        # holdout-chart paths so the leaderboard, holdout chart,
                        # and live forecasts all evaluate the SAME model
                        # architecture.
                        future_periods = int(self.experiment_cfg.get('future_periods', 48))
                        horizon_steps = list(range(1, future_periods + 1))

                        if target_col in df_train.columns:
                            # The fold's window source. With a window frame,
                            # slice it by the fold's own time span — it is a
                            # superset of the supervised rows, so the slice
                            # covers exactly the fold's wall-clock range and
                            # every window inside it is a true time span.
                            # The embargo is honoured by construction: the
                            # slice ends at the fold's last supervised row,
                            # so no window can read a label beyond it.
                            df_train_raw = df.iloc[train_idx]
                            train_label_mask = None
                            if (
                                window_frame is not None
                                and window_label_mask is not None
                                and isinstance(df.index, pd.DatetimeIndex)
                                and len(df_train_raw) > 0
                            ):
                                _t0 = df_train_raw.index[0]
                                _t1 = df_train_raw.index[-1]
                                df_train_raw = window_frame.loc[_t0:_t1]
                                train_label_mask = (
                                    window_label_mask.loc[_t0:_t1].to_numpy()
                                )
                            # Match holdout/production path: cap window at 48
                            # (24h at 30-min). Larger windows hurt small-fold CV
                            # by reducing effective sample size. Sized from the
                            # supervised row count so a gap cannot inflate the
                            # window relative to the data that trains it.
                            window_size = min(48, len(df.iloc[train_idx]) // 3)
                            if window_size >= 12:
                                # v2.41.0 (audit F8): pass the same
                                # future-known features production
                                # training uses, so the leaderboard
                                # ranks the architecture that actually
                                # gets deployed. Before this, CV
                                # trained past-only windows while
                                # _retrain_and_cache trained extended
                                # ones — model selection was made on a
                                # different input pipeline than the
                                # champion runs in production.
                                if train_label_mask is not None:
                                    seq_X, seq_y, channel_names, _kept = (
                                        create_sliding_windows(
                                            df_train_raw, target_col,
                                            window_size=window_size,
                                            covariate_cols=neural_cov_cols if neural_cov_cols else None,
                                            add_temporal=True,
                                            horizon_steps=horizon_steps,
                                            future_features_df=future_features_df,
                                            label_mask=train_label_mask,
                                        )
                                    )
                                else:
                                    seq_X, seq_y, channel_names = create_sliding_windows(
                                        df_train_raw, target_col, window_size=window_size,
                                        covariate_cols=neural_cov_cols if neural_cov_cols else None,
                                        add_temporal=True,
                                        horizon_steps=horizon_steps,
                                        future_features_df=future_features_df,
                                    )
                                    _kept = None
                                sequence_kwargs['sequence_data'] = seq_X
                                sequence_kwargs['channel_names'] = channel_names
                                # The windows built above are EXTENDED — past
                                # observations followed by a zero-filled future
                                # block carrying only known-future features. A
                                # backend that reads the target channel has to
                                # be told where that split is, or it reads the
                                # zero-filled tail as real history.
                                #
                                # The holdout and production paths already set
                                # these (main.py); CV did not. Backends that
                                # ignore the flags are unaffected, but
                                # daily_profile predicted all zeros in every
                                # fold without them — scoring exactly mean|y|,
                                # ranking last, and never being promotable.
                                sequence_kwargs['extended_window'] = True
                                sequence_kwargs['past_window_size'] = window_size
                                # Absolute grid position of each window's
                                # first row, for phase-aware backends
                                # (cyclenet). Epoch-anchored, so the fold
                                # slice's offset cannot shift it.
                                from ml_forecast_lab.features import grid_step_index
                                _steps = grid_step_index(
                                    df_train_raw.index,
                                    _kept if _kept is not None
                                    else np.arange(len(seq_X)),
                                )
                                if _steps is not None:
                                    sequence_kwargs['window_step_index'] = _steps
                                y_train = seq_y
                                X_train = X_train[-len(seq_y):]
                                # Recency weight per window, at the
                                # position its labels occupy in the fold:
                                # with drops, each window keeps the weight
                                # of its own position instead of
                                # inheriting a neighbour's.
                                sample_weights = window_recency_weights(
                                    sample_weights, len(seq_y), kept=_kept,
                                    n_all=len(df_train_raw) - window_size - (
                                        max(horizon_steps) if horizon_steps else 0
                                    ) + (1 if horizon_steps else 0),
                                )
                                if precomputed_sequences is not None:
                                    # v2.62.0: keep what was built for the
                                    # later calls of the same study (see
                                    # the reuse branch above). ``kept`` and
                                    # ``n_windows`` place each window's
                                    # recency weight as the lines above do.
                                    precomputed_sequences[fold_idx] = {
                                        'seq_X': seq_X, 'seq_y': seq_y,
                                        'channel_names': channel_names,
                                        'window_size': window_size,
                                        'neural_cov_cols': neural_cov_cols,
                                        'horizon_steps': horizon_steps,
                                        'extended_window': True,
                                        'window_step_index': _steps,
                                        'kept': _kept,
                                        'n_windows': len(df_train_raw) - window_size - (
                                            max(horizon_steps) if horizon_steps else 0
                                        ) + (1 if horizon_steps else 0),
                                    }
                                logger.debug(
                                    f'Sliding windows for {model.name}: '
                                    f'{seq_X.shape[1]} steps × {seq_X.shape[2]} channels, '
                                    f'dense horizons 1..{future_periods}: {channel_names}'
                                )
                    except Exception as e:
                        logger.debug(f'Sliding window creation failed: {e}')

            # Train model
            train_start = time.time()
            try:
                # Create fold-specific epoch callback
                fold_cb = None
                if epoch_callback is not None:
                    _fold_idx = fold_idx
                    _n_folds = len(fold_indices)
                    def fold_cb(**cb_data):
                        epoch_callback(fold=_fold_idx + 1, total_folds=_n_folds, **cb_data)
                model.fit(X_train, y_train, feature_names=feat_names,
                          sample_weight=sample_weights,
                          epoch_callback=fold_cb,
                          **sequence_kwargs)
            except TrainingCancelled:
                # Not a model failure — propagate so the orchestrator
                # stops the whole run instead of moving to the next fold.
                raise
            except Exception as e:
                logger.error(
                    f'Model training failed for model={model.name} fold={fold_idx + 1}/{len(fold_indices)}: {e}',
                    exc_info=True,
                )
                model_result.fold_metrics.append({})
                model_result.train_times.append(np.nan)
                model_result.inference_times.append(np.nan)
                continue

            train_time = time.time() - train_start

            # --- Train predictions for overfitting diagnostics ---
            # Reduce 2D neural outputs to h=1 to match the test path so train
            # and test metrics are computed on the same horizon.
            y_pred_train = None
            y_train_metric = y_train  # 1D for tree, will be reduced to h=1 for neural
            # v2.64.0: under log_transform, the factor that brings this
            # fold's forecasts to the level of the measured values, taken
            # from the model's forecasts for the rows it was fitted on
            # (every horizon of a sequence backend's output). Production
            # multiplies what it publishes by the same factor, so every
            # forecast this fold scores carries it.
            fold_level = 1.0
            _levelled = bool(self.experiment_cfg.get('log_transform'))
            try:
                if 'sequence_data' in sequence_kwargs and model.is_neural and window_size:
                    yp = predict_sequence_with_context(
                        model, sequence_kwargs['sequence_data'],
                        sequence_kwargs.get('window_step_index'),
                        history=grid_history,
                    )
                    if _levelled:
                        _y_fit = np.asarray(y_train)
                        _yp_fit = np.asarray(yp)
                        if _yp_fit.shape != _y_fit.shape:
                            _y_fit = _y_fit.reshape(len(_y_fit), -1)[:, 0]
                            _yp_fit = _yp_fit.reshape(len(_yp_fit), -1)[:, 0]
                        fold_level = log_level_factor(
                            _y_fit, _yp_fit, sample_weights,
                        )
                    if yp.ndim == 2:
                        y_pred_train = yp[:, 0]
                    else:
                        y_pred_train = yp
                    if y_train.ndim == 2:
                        y_train_metric = y_train[:, 0]
                else:
                    y_pred_train = model.predict(X_train)
                    if _levelled:
                        # From forecasts made as they are published; from
                        # the fitted values when the fold is too short to
                        # hold enough of them.
                        _level = tabular_log_level_factor(
                            model, df, feat_names, train_idx,
                            self.experiment_cfg.get('future_periods', 48),
                            self.experiment_cfg.get('interval_minutes', 30),
                            country=self.experiment_cfg.get('country') or None,
                            held_covariates=self.held_covariates,
                            weights=sample_weights,
                        )
                        fold_level = (
                            _level if _level is not None
                            else log_level_factor(
                                y_train, y_pred_train, sample_weights,
                            )
                        )
                y_pred_train = level_log_forecast(y_pred_train, fold_level)
            except Exception as e:
                # Never break benchmark for diagnostics
                if _levelled:
                    logger.warning(
                        f'{model.name} fold {fold_idx + 1}: no level factor '
                        f'for the log transform ({e}); forecasts are scored '
                        f'as the model returned them'
                    )

            # Full-horizon output of a sequence backend and the timestamp
            # of each row's first target, kept for the published-forecast
            # evaluation; the leaderboard metrics below use h=1 only.
            _hz_full = None
            _hz_first_ts = None

            # Predict — use predict_sequence for neural models
            inference_start = time.time()
            try:
                if 'sequence_data' in sequence_kwargs and model.is_neural and window_size:
                    try:
                        from ml_forecast_lab.features import create_sliding_windows
                        # Bridge fold boundary: prepend the rows
                        # IMMEDIATELY preceding the test fold for
                        # context. Using train_idx's tail here (as
                        # pre-v2.41.0) skipped the embargo rows, so
                        # every bridged window spanned a
                        # cv_embargo_periods-sized time discontinuity
                        # (audit F14). The embargo only has to keep
                        # those rows out of TRAINING; test-input
                        # context may legitimately include them.
                        test_start = int(test_idx[0])
                        test_label_mask = None
                        if (
                            window_frame is not None
                            and window_label_mask is not None
                            and isinstance(df.index, pd.DatetimeIndex)
                        ):
                            # Window frame path: the bridge is simply the
                            # window_size grid rows before the fold, taken
                            # by position on the frame's own contiguous
                            # index — so a bridge can no longer span a
                            # label gap and silently hand the model a
                            # time-warped context.
                            _fold_t0 = df.index[test_idx[0]]
                            _fold_t1 = df.index[test_idx[-1]]
                            _wf_pos = window_frame.index.get_loc(_fold_t0)
                            _start_pos = max(0, _wf_pos - window_size)
                            _end_pos = window_frame.index.get_loc(_fold_t1)
                            df_combined_test = window_frame.iloc[
                                _start_pos:_end_pos + 1
                            ]
                            test_label_mask = window_label_mask.iloc[
                                _start_pos:_end_pos + 1
                            ].to_numpy()
                            if future_features_df is not None and horizon_steps:
                                # v2.62.0: an extended window needs a row
                                # for every step of its horizon, so without
                                # the grid rows after the fold its last
                                # future_periods - 1 test rows had no
                                # window: a sequence backend was scored on
                                # the head of each fold and a tabular
                                # backend on all of it, and the two were
                                # ranked together. The rows appended here
                                # occupy future-block positions only (their
                                # known-future features come from
                                # future_features_df by timestamp); they
                                # are never a window's past block nor its
                                # h=1 label, so their values are not read.
                                df_combined_test, test_label_mask = (
                                    _with_horizon_tail(
                                        df_combined_test, test_label_mask,
                                        max(horizon_steps) - 1,
                                        int(self.experiment_cfg.get(
                                            'interval_minutes', 30)),
                                    )
                                )
                        else:
                            n_bridge = min(window_size, test_start)
                            bridge_idx = np.concatenate([
                                np.arange(test_start - n_bridge, test_start),
                                test_idx,
                            ])
                            df_combined_test = df.iloc[bridge_idx]

                        def _align_to_measured_labels(y_pred, kept):
                            """Pair each surviving window's h=1 prediction
                            with the measured test row it predicts, by
                            timestamp. Exact in every gap scenario, and the
                            identity when nothing was dropped."""
                            nonlocal y_test, test_timestamps
                            label_ts = df_combined_test.index[
                                np.asarray(kept) + window_size
                            ]
                            scoreable = np.isin(
                                label_ts.values, test_timestamps.values,
                            )
                            y_pred = y_pred[scoreable]
                            wanted = np.isin(
                                test_timestamps.values,
                                label_ts.values[scoreable],
                            )
                            y_test = y_test[wanted]
                            test_timestamps = test_timestamps[wanted]
                            return y_pred

                        if future_features_df is not None and horizon_steps:
                            # Extended-window parity (audit F8): the
                            # model was trained on windows of
                            # window_size + future_periods steps, so
                            # test windows must have the same shape.
                            # On the window-frame path the fold was
                            # given its horizon tail above and window i's
                            # h=1 label is test row i for every row. On
                            # the legacy path (no window frame) dense
                            # horizons still shrink coverage by
                            # (future_periods − 1) rows at the fold tail
                            # and y_test / timestamps are head-trimmed —
                            # a tail trim would shift every pair by
                            # future_periods − 1.
                            if test_label_mask is not None:
                                seq_X_test, _, _, _kept_t = (
                                    create_sliding_windows(
                                        df_combined_test, 'target',
                                        window_size=window_size,
                                        covariate_cols=neural_cov_cols if neural_cov_cols else None,
                                        add_temporal=True,
                                        horizon_steps=horizon_steps,
                                        future_features_df=future_features_df,
                                        label_mask=test_label_mask,
                                        # Scored at h=1 only — requiring all
                                        # 48 measured would discard
                                        # scoreable predictions near a gap.
                                        mask_horizons=[1],
                                    )
                                )
                            else:
                                seq_X_test, _, _ = create_sliding_windows(
                                    df_combined_test, 'target', window_size=window_size,
                                    covariate_cols=neural_cov_cols if neural_cov_cols else None,
                                    add_temporal=True,
                                    horizon_steps=horizon_steps,
                                    future_features_df=future_features_df,
                                )
                                _kept_t = None
                            from ml_forecast_lab.features import grid_step_index
                            y_pred_full = predict_sequence_with_context(
                                model, seq_X_test,
                                grid_step_index(
                                    df_combined_test.index,
                                    _kept_t if _kept_t is not None
                                    else np.arange(len(seq_X_test)),
                                ),
                                history=grid_history,
                            )
                            if y_pred_full.ndim == 2:
                                y_pred = y_pred_full[:, 0]
                                _hz_full = y_pred_full
                                _hz_first_ts = df_combined_test.index[
                                    (np.asarray(_kept_t) if _kept_t is not None
                                     else np.arange(len(y_pred_full))) + window_size
                                ]
                            else:
                                y_pred = y_pred_full
                            if _kept_t is not None:
                                y_pred = _align_to_measured_labels(
                                    y_pred, _kept_t,
                                )
                            elif len(y_pred) < len(y_test):
                                y_test = y_test[:len(y_pred)]
                                test_timestamps = test_timestamps[:len(y_pred)]
                        else:
                            # Use horizon_steps=[1] for the test windows so we get
                            # ONE window per test row (full coverage). The model
                            # was trained with dense horizons so y_pred still has
                            # shape (n, future_periods); we take the h=1 column
                            # for ranking. This matches the holdout-chart path.
                            if test_label_mask is not None:
                                seq_X_test, _, _, _kept_t = (
                                    create_sliding_windows(
                                        df_combined_test, 'target',
                                        window_size=window_size,
                                        covariate_cols=neural_cov_cols if neural_cov_cols else None,
                                        add_temporal=True,
                                        horizon_steps=[1],
                                        label_mask=test_label_mask,
                                    )
                                )
                            else:
                                seq_X_test, _, _ = create_sliding_windows(
                                    df_combined_test, 'target', window_size=window_size,
                                    covariate_cols=neural_cov_cols if neural_cov_cols else None,
                                    add_temporal=True,
                                    horizon_steps=[1],
                                )
                                _kept_t = None
                            from ml_forecast_lab.features import grid_step_index
                            y_pred_full = predict_sequence_with_context(
                                model, seq_X_test,
                                grid_step_index(
                                    df_combined_test.index,
                                    _kept_t if _kept_t is not None
                                    else np.arange(len(seq_X_test)),
                                ),
                                history=grid_history,
                            )
                            # Reduce to h=1 (1D) so the metric path treats this
                            # like every other model — same shape as tree models.
                            if y_pred_full.ndim == 2:
                                y_pred = y_pred_full[:, 0]
                            else:
                                y_pred = y_pred_full
                            if _kept_t is not None:
                                y_pred = _align_to_measured_labels(
                                    y_pred, _kept_t,
                                )
                            # y_test stays as the original 1D test fold values.
                            # Make sure shapes match (drop any leading rows the
                            # window builder couldn't fit, which shouldn't happen
                            # with horizon_steps=[1] but be defensive).
                            elif len(y_pred) != len(y_test):
                                y_test = y_test[-len(y_pred):]
                    except Exception:
                        y_pred = model.predict(X_test)
                else:
                    y_pred = model.predict(X_test)
            except Exception as e:
                logger.error(
                    f'Model prediction failed for model={model.name} fold={fold_idx + 1}/{len(fold_indices)}: {e}',
                    exc_info=True,
                )
                model_result.fold_metrics.append({})
                model_result.train_times.append(train_time)
                model_result.inference_times.append(np.nan)
                continue

            inference_time = time.time() - inference_start
            y_pred = level_log_forecast(y_pred, fold_level)

            # Published-forecast evaluation inputs. Never breaks a fold.
            try:
                _hz = self._fold_horizon_forecasts(
                    df, model, feat_names, test_idx, _hz_full, _hz_first_ts,
                )
                if _hz is not None:
                    # v2.64.0: levelled after the recursion, which runs on
                    # the model's own output as it does in production.
                    _hz = (_hz[0], level_log_forecast(_hz[1], fold_level))
                    model_result.horizon_folds.append(_hz)
            except Exception as e:
                logger.debug(
                    f'Published-forecast evaluation skipped for '
                    f'{model.name} fold {fold_idx + 1}: {e}'
                )

            # Compute metrics on h=1 (next-step) predictions only.
            # For tree models, y_pred / y_test are already 1D.
            # For neural models, the test path above reduced y_pred to its
            # h=1 column, and we use the original 1D y_test from the fold.
            # This guarantees tree and neural models are scored on the
            # SAME prediction horizon, with the SAME number of samples.
            metrics_to_compute = self._fold_metric_names()
            # Defensively flatten any leftover singleton 2D arrays
            yt_metric = y_test.ravel() if y_test.ndim == 2 and y_test.shape[1] == 1 else y_test
            yp_metric = y_pred.ravel() if y_pred.ndim == 2 and y_pred.shape[1] == 1 else y_pred
            yt_train_metric = y_train_fold

            # Invert log-transform before scoring so leaderboard numbers are
            # in the sensor's own units, not log(y+1). The model continues to
            # train in log space (that's what the data here is in); only the
            # comparison y_test vs y_pred is moved back to the user's space.
            if self.experiment_cfg.get('log_transform'):
                yt_metric = np.expm1(yt_metric)
                yp_metric = np.expm1(yp_metric)
                yt_train_metric = np.expm1(yt_train_metric)
                # A diverged fold's prediction explodes under expm1 (~1e30) and
                # would dominate MAE/RMSE — polluting the leaderboard RANKING,
                # not just one chart. Cap predictions to a generous multiple of
                # the fold's observed actual scale (same rule as the publish
                # boundary). Actuals are real observations and never blow up.
                try:
                    _cands = [float(np.nanmax(yt_metric)),
                              float(np.nanmax(yt_train_metric))]
                    _cands = [c for c in _cands if np.isfinite(c)]
                    _ref = max(_cands) if _cands else None
                except (ValueError, TypeError):
                    _ref = None
                yp_metric, _n_blow, _ = clamp_forecast_blowup(yp_metric, _ref)
                if _n_blow:
                    logger.warning(
                        "Clamped %d blown-up CV prediction(s) before scoring "
                        "(log-transform divergence) so the leaderboard isn't "
                        "polluted by a ~1e30 value.", _n_blow,
                    )

            interval_minutes = int(self.experiment_cfg.get('interval_minutes', 30))
            season = max(1, 1440 // max(interval_minutes, 1))

            fold_metrics = self.metric_registry.compute_all(
                metrics_to_compute, yt_metric, yp_metric,
                y_train=yt_train_metric, season=season,
            )

            # --- Train metrics for overfitting table ---
            # Computed on h=1 only, matching the test path (y_pred_train and
            # y_train_metric were already reduced to h=1 above for neural models).
            fold_train_m = {}
            if y_pred_train is not None:
                try:
                    if self.experiment_cfg.get('log_transform'):
                        y_train_for_metric = np.expm1(y_train_metric)
                        y_pred_train_for_metric = np.expm1(y_pred_train)
                        # Same blow-up guard for the overfitting-table metrics.
                        try:
                            _reft = float(np.nanmax(y_train_for_metric))
                            _reft = _reft if np.isfinite(_reft) else None
                        except (ValueError, TypeError):
                            _reft = None
                        y_pred_train_for_metric, _, _ = clamp_forecast_blowup(
                            y_pred_train_for_metric, _reft,
                        )
                    else:
                        y_train_for_metric = y_train_metric
                        y_pred_train_for_metric = y_pred_train
                    fold_train_m = self.metric_registry.compute_all(
                        metrics_to_compute,
                        y_train_for_metric, y_pred_train_for_metric,
                        y_train=y_train_for_metric, season=season,
                    )
                except Exception:
                    pass

            # --- Daily-cumulative metrics ---
            # Group test predictions and actuals by date, sum each day, then
            # compute MAE/RMSE/MASE on the daily totals. Rewards models that
            # capture daily totals well even when their per-interval
            # predictions are noisy (zero-mean noise cancels out in the sum).
            # Use case: hot-water / energy demand where the daily total is
            # what matters more than 30-minute precision.
            daily_fold_m: dict = {}
            try:
                if len(test_timestamps) > 0 and len(train_timestamps) > 0:
                    # Align timestamp slices to the metric arrays. The neural
                    # bridge can leave yt_metric / yt_train_metric slightly
                    # shorter than the raw fold (window_size rows are bridge
                    # context, not part of the test fold itself).
                    test_dt = pd.DatetimeIndex(test_timestamps[-len(yt_metric):])
                    train_dt = pd.DatetimeIndex(train_timestamps[-len(yt_train_metric):])

                    daily_test = pd.DataFrame(
                        {'y_test': yt_metric, 'y_pred': yp_metric},
                        index=test_dt,
                    ).groupby(lambda ts: ts.date()).sum()

                    daily_train = pd.DataFrame(
                        {'y_train': yt_train_metric},
                        index=train_dt,
                    ).groupby(lambda ts: ts.date()).sum()

                    if len(daily_test) >= 2 and len(daily_train) >= 2:
                        # Daily totals have season=1 (compared day-over-day,
                        # not interval-over-interval).
                        daily_fold_m = self.metric_registry.compute_all(
                            metrics_to_compute,
                            daily_test['y_test'].values,
                            daily_test['y_pred'].values,
                            y_train=daily_train['y_train'].values,
                            season=1,
                        )
                    else:
                        # Fold legitimately too short to compute daily totals
                        # (e.g. test span covers <2 distinct dates on a small
                        # walk-forward step). Mark with a sentinel so the
                        # ranking layer can distinguish 'errored on this fold'
                        # (empty {}) from 'metric not computable here' — the
                        # model still ranked normally on every fold where
                        # daily totals were computable.
                        daily_fold_m = {'__skipped__': True}
            except Exception as e:
                logger.debug(
                    f'Daily metric computation failed for fold {fold_idx}: {e}'
                )

            model_result.fold_metrics.append(fold_metrics)
            model_result.fold_train_metrics.append(fold_train_m)
            model_result.daily_fold_metrics.append(daily_fold_m)
            model_result.train_times.append(train_time)
            model_result.inference_times.append(inference_time)
            model_result.fold_predictions.append(np.asarray(y_pred).copy())
            model_result.fold_actuals.append(np.asarray(y_test).copy())
            model_result.fold_train_targets.append(np.asarray(y_train_metric).copy())

            # Capture loss curves (last fold overwrites previous)
            if hasattr(model, '_training_history') and model._training_history:
                hist = model._training_history
                tl = hist.get('train_loss', [])
                vl = hist.get('val_loss', [])
                if tl and vl and tl != vl:
                    model_result.training_history = {
                        'train_loss': [float(v) for v in tl],
                        'val_loss': [float(v) for v in vl],
                    }

            fold_metric_val = fold_metrics.get(self._fold_log_metric(), np.nan)
            logger.info(
                f'  [fold {fold_idx + 1}/{n_folds}] {model.name} done: '
                f'{self._fold_log_metric()}={fold_metric_val:.4f} '
                f'(train={train_time:.1f}s, infer={inference_time:.2f}s, '
                f'total={time.time() - fold_start_time:.1f}s)'
            )

        # Aggregate across folds — compute mean for all metrics
        if model_result.fold_metrics:
            metrics_to_compute = self._fold_metric_names()
            for metric_name in metrics_to_compute:
                values = [
                    fm.get(metric_name, np.nan)
                    for fm in model_result.fold_metrics
                    if fm
                ]
                if values:
                    model_result.metrics[metric_name] = float(np.nanmean(values))

        # Aggregate daily-cumulative metrics across folds
        if model_result.daily_fold_metrics:
            metrics_to_compute = self._fold_metric_names()
            for metric_name in metrics_to_compute:
                values = [
                    fm.get(metric_name, np.nan)
                    for fm in model_result.daily_fold_metrics
                    if fm
                ]
                values = [v for v in values if not np.isnan(v)]
                if values:
                    model_result.daily_metrics[metric_name] = float(np.nanmean(values))

        # Aggregate train metrics across folds
        if model_result.fold_train_metrics:
            for metric_name in self._fold_metric_names():
                values = [
                    fm.get(metric_name, np.nan)
                    for fm in model_result.fold_train_metrics
                    if fm
                ]
                if values:
                    model_result.train_metrics[metric_name] = float(np.nanmean(values))

        logger.info(
            f'Model {model.name} completed: '
            f'{self._fold_log_metric()}='
            f'{model_result.metrics.get(self._fold_log_metric(), np.nan):.4f}, '
            f'train_time={model_result.mean_train_time:.2f}s'
        )

        return model_result

    # ------------------------------------------------------------------
    # Published-forecast evaluation
    # ------------------------------------------------------------------

    def _grid_target(self, df: pd.DataFrame) -> Optional[pd.Series]:
        """The frame's target on a complete time grid, NaN where the
        supervised frame has no row. None without a DatetimeIndex."""
        return grid_target(df, self.experiment_cfg.get('interval_minutes', 30))

    def _fold_horizon_forecasts(
        self, df, model, feat_names, test_idx, seq_full, seq_first_ts,
    ) -> Optional[Tuple[pd.DatetimeIndex, np.ndarray]]:
        """Full-horizon forecasts issued from inside one test fold.

        A sequence backend already produced them: each row of its output
        is the forecast for the ``future_periods`` steps from that row's
        first target. A tabular backend is run the way production runs it,
        recursively, from issue times spread through the fold. A covariate
        with a forecast takes the frame's measured values as that forecast
        (the "perfect covariate" basis); one in ``held_covariates`` has
        none and is held at its last reading before each issue time, with
        its indicator (v2.62.0).

        Returns ``(first target timestamps, forecasts)`` in the frame's
        own space (log space under ``log_transform``), or None.
        """
        target = self._grid_target(df)
        if target is None:
            return None
        horizon = int(self.experiment_cfg.get('future_periods', 48))
        interval = max(1, int(self.experiment_cfg.get('interval_minutes', 30)))
        n = len(target)

        # v2.62.0: the fold's issue times, the same for every backend.
        pos = horizon_origin_positions(
            target.index.get_indexer(df.index[test_idx]), horizon, n,
        )
        if len(pos) == 0:
            return None

        if seq_full is not None and seq_first_ts is not None:
            full = np.asarray(seq_full, dtype=float)
            if full.ndim != 2 or full.shape[1] < horizon:
                return None
            # A window dropped for an unmeasured h=1 label has no row; that
            # issue time is then missing for this backend only.
            row = pd.DatetimeIndex(seq_first_ts).get_indexer(target.index[pos])
            pos, row = pos[row >= 0], row[row >= 0]
            if len(pos) == 0:
                return None
            return target.index[pos], full[row, :horizon]

        if getattr(model, 'is_neural', False):
            return None

        out = tabular_horizon_forecasts(
            model, df, feat_names, target, pos, horizon, interval,
            country=self.experiment_cfg.get('country') or None,
            held_covariates=self.held_covariates,
        )
        return target.index[pos], out

    def score_published_forecasts(
        self,
        df: pd.DataFrame,
        model_results: Dict[str, ModelResult],
        tz: Optional[str] = None,
        exclude: Optional[List[str]] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Score every backend's published forecast against the reference
        forecasts and pick a winner by CRPS.

        Uses the forecasts collected in ``ModelResult.horizon_folds``.
        Returns None — leaving the caller on the one-step ranking — when
        the frame has no DatetimeIndex or no backend produced a forecast.
        Otherwise returns ``rows`` (every forecaster, best CRPS first),
        ``winner`` (lowest CRPS among backends passing the period-total
        guardrail, None unless every backend in ``model_results`` minus
        ``exclude`` was scored), ``evaluation_days`` and
        ``enough_evidence``, and writes ``crps``, ``published_rmse``,
        ``published_mae``, ``published_bias_pct``, ``period_total_rmse``
        and ``interval_coverage`` onto each scored ModelResult's metrics.
        """
        from . import horizon as H

        target = self._grid_target(df)
        if target is None:
            return None
        horizon = int(self.experiment_cfg.get('future_periods', 48))
        interval = max(1, int(self.experiment_cfg.get('interval_minutes', 30)))
        log_space = bool(self.experiment_cfg.get('log_transform'))
        nonneg = bool(
            self.experiment_cfg.get('source_is_cumulative')
            or self.experiment_cfg.get('target_is_nonnegative')
            or log_space
        )

        per_model: Dict[str, Dict[int, np.ndarray]] = {}
        for name, mr in model_results.items():
            cells: Dict[int, np.ndarray] = {}
            for ts, mat in mr.horizon_folds:
                pos = target.index.get_indexer(pd.DatetimeIndex(ts))
                for p, row in zip(pos, np.asarray(mat, dtype=float)):
                    if p >= 1 and p + horizon <= len(target):
                        cells[int(p)] = row
            if cells:
                per_model[name] = cells
        if not per_model:
            return None

        origins = sorted(set().union(*[set(c) for c in per_model.values()]))
        series = target
        precomputed = {}
        for name, cells in per_model.items():
            mat = np.full((len(origins), horizon), np.nan)
            for i, p in enumerate(origins):
                if p in cells:
                    mat[i] = cells[p]
            if log_space:
                mat = np.expm1(mat)
            precomputed[name] = mat
        if log_space:
            series = np.expm1(target)

        evaluation = H.evaluate_forecasters(
            series, H.default_baselines(interval, tz),
            interval_minutes=interval, horizon=horizon,
            first_origin=0, origin_stride=1, refit_every=1,
            tz=tz, nonnegative=nonneg,
            coverage_level=float(self.experiment_cfg.get('conformal_coverage', 0.8)),
            origin_positions=origins, precomputed=precomputed,
        )
        exclude = set(exclude or [])
        candidates = [n for n in precomputed if n not in exclude]
        winner, rows = H.select_by_crps(evaluation, candidates)
        for row in rows:
            mr = model_results.get(row['name'])
            if mr is None or not np.isfinite(row['crps']):
                continue
            mr.metrics['crps'] = row['crps']
            mr.metrics['published_rmse'] = row['rmse']
            mr.metrics['published_mae'] = row['mae']
            mr.metrics['published_bias_pct'] = row['bias_pct']
            mr.metrics['period_total_rmse'] = row['period_total_rmse']
            mr.metrics['interval_coverage'] = row['coverage']
        expected = [n for n in model_results if n not in exclude]
        unscored = [
            n for n in expected
            if n not in precomputed
            or not np.isfinite(evaluation.scores[n].crps)
        ]
        if unscored:
            logger.info(
                'Published-forecast scores unavailable for %s; model '
                'selection stays on the one-step ranking.',
                ', '.join(sorted(unscored)),
            )
            winner = None
        return {
            'rows': rows,
            'winner': winner,
            'unscored': sorted(unscored),
            'evaluation_days': evaluation.evaluation_days,
            'enough_evidence': evaluation.enough_evidence,
            'evaluation': evaluation,
        }

    # One-step metrics that are an absolute error up to a constant. Each is
    # minimised by the median, so on a non-negative target that sits near
    # zero most of the time they rank a near-constant forecast at the
    # background level above a correctly-levelled one.
    MEDIAN_SEEKING_METRICS = frozenset({'mae', 'mase', 'seasonal_mase'})

    # Metrics scored on the published forecast rather than per fold; a
    # production_metric of this kind is not computed one step ahead.
    PUBLISHED_ONLY_METRICS = frozenset({'crps'})

    def _fold_metric_names(self) -> list:
        """The one-step metrics computed per fold: the display list plus the
        production metric, unless that is scored only on the published
        forecast (v2.58.0 — computing ``crps`` per fold logged a "not
        registered" warning for every model and fold and left NaN)."""
        extra = (
            [] if self.production_metric in self.PUBLISHED_ONLY_METRICS
            else [self.production_metric]
        )
        return list(dict.fromkeys(list(self.metrics) + extra))

    def _fold_log_metric(self) -> str:
        """The metric named in per-fold log lines."""
        return (
            'mae' if self.production_metric in self.PUBLISHED_ONLY_METRICS
            else self.production_metric
        )

    def _nonnegative_target(self) -> bool:
        return bool(
            self.experiment_cfg.get('source_is_cumulative')
            or self.experiment_cfg.get('target_is_nonnegative')
        )

    def selects_on_published_forecast(self) -> bool:
        """Whether the winner is chosen by CRPS on the published forecast.

        True when ``production_metric`` is ``crps``, and when it was left
        unset on a non-negative target (``source_is_cumulative`` or
        ``target_is_nonnegative``). A metric the user set is honoured: the
        one-step composite rank selects, as before, and the
        published-forecast scores are shown for information.
        """
        if self.production_metric == 'crps':
            return True
        return self._nonnegative_target() and not self.production_metric_explicit

    def median_seeking_override(self) -> bool:
        """Whether a configured metric is likely to favour a near-constant
        forecast: one of ``MEDIAN_SEEKING_METRICS`` set explicitly on a
        non-negative target. Selection still honours it; this drives a
        hint in the log and on the Results tab."""
        return (
            self.production_metric_explicit
            and self._nonnegative_target()
            and self.production_metric in self.MEDIAN_SEEKING_METRICS
        )

    def published_objective(
        self, df: pd.DataFrame, model_result: ModelResult,
        tz: Optional[str] = None,
    ) -> Optional[float]:
        """One backend's tuning objective on its published forecast.

        Its CRPS, inflated by how far its period-total error exceeds the
        guardrail when it fails it — so a search cannot buy a lower CRPS
        with a forecast that gets the day's total badly wrong. None when
        the forecast could not be scored.
        """
        from . import horizon as H

        published = self.score_published_forecasts(
            df, {model_result.model_name: model_result}, tz=tz,
        )
        if not published:
            return None
        rows = {r['name']: r for r in published['rows']}
        row = rows.get(model_result.model_name)
        if row is None or not np.isfinite(row['crps']):
            return None
        value = float(row['crps'])
        ref = rows.get(H.GUARDRAIL_REFERENCE)
        if (
            not row['eligible'] and ref is not None
            and np.isfinite(ref['period_total_rmse'])
            and ref['period_total_rmse'] > 0
        ):
            limit = H.PERIOD_TOTAL_TOLERANCE * ref['period_total_rmse']
            value *= float(row['period_total_rmse']) / limit
        return value

    @staticmethod
    def rank_by_published_scores(
        published: Optional[Dict[str, Any]], fallback_rankings: Dict[str, int],
    ) -> Optional[Dict[str, int]]:
        """Leaderboard order from the published-forecast scores.

        Backends that pass the period-total guardrail come first, each
        group by ascending CRPS. Returns None — keep ``fallback_rankings``
        — when there is no winner, i.e. when not every backend was scored.
        """
        if not published or not published.get('winner'):
            return None
        rows = [
            r for r in published['rows']
            if r['candidate'] and r['name'] in fallback_rankings
            and np.isfinite(r['crps'])
        ]
        rows.sort(key=lambda r: (not r['eligible'], r['crps']))
        return {r['name']: i + 1 for i, r in enumerate(rows)}

    def run_benchmark(
        self,
        df: pd.DataFrame,
        models: Dict[str, ForecastModel],
    ) -> BenchmarkResult:
        """
        Run benchmark for all models using cross-validation.

        Parameters
        ----------
        df : pd.DataFrame
            Input time series data.
        models : dict[str, ForecastModel]
            Dictionary of {model_name: model_instance}.

        Returns
        -------
        BenchmarkResult
            Complete benchmarking results with rankings.
        """
        logger.info(
            f'Starting benchmark: experiment={self.experiment_cfg.get("name")}, '
            f'models={list(models.keys())}'
        )

        # Prepare CV splits
        fold_indices = self._prepare_train_test_splits(df)

        # Run each model
        result = BenchmarkResult(
            experiment_name=self.experiment_cfg.get('name', 'unnamed'),
            cv_strategy=self.cv_strategy,
            n_folds=self.cv_folds,
            metric_used=self.production_metric,
        )

        n_models = len(models)
        for model_idx, (model_name, model) in enumerate(models.items(), start=1):
            logger.info(f'[model {model_idx}/{n_models}] Running {model_name}')
            model_start = time.time()
            try:
                model_result = self.run_single_model(df, model, fold_indices)
                result.model_results[model_name] = model_result
                logger.info(
                    f'[model {model_idx}/{n_models}] {model_name} finished '
                    f'in {time.time() - model_start:.1f}s'
                )
            except Exception as e:
                logger.error(f'Benchmark failed for model {model_name}: {e}', exc_info=True)
                result.model_results[model_name] = ModelResult(model_name=model_name)

        # Composite mean-rank across folds (Demšar-style averaging step;
        # see docs/RANKING_NOTES.md for why the full Demšar test does
        # not apply to CV folds of one series). Computed twice: once on
        # per-interval (h=1) metrics for the primary leaderboard, once
        # on daily-cumulative metrics for the secondary leaderboard.
        # Bootstrap CIs over fold resamples express the within-experiment
        # uncertainty.
        (
            interval_mean_ranks, interval_ranks,
            interval_rank_cis, dnc_interval,
        ) = self._compute_composite_ranks(
            result.model_results, metric_source='fold_metrics',
        )
        (
            daily_mean_ranks, daily_ranks,
            daily_rank_cis, dnc_daily,
        ) = self._compute_composite_ranks(
            result.model_results, metric_source='daily_fold_metrics',
        )

        # Store both mean ranks (and CIs) on ModelResult.metrics for UI
        # access. DNC models get inf so legacy callers that read
        # metrics['mean_rank'] still see them as unranked.
        for name in result.model_results:
            result.model_results[name].metrics['mean_rank'] = (
                interval_mean_ranks.get(name, float('inf'))
            )
            result.model_results[name].metrics['mean_rank_daily'] = (
                daily_mean_ranks.get(name, float('inf'))
            )
            ci = interval_rank_cis.get(name)
            if ci is not None:
                result.model_results[name].metrics['mean_rank_low'] = ci[0]
                result.model_results[name].metrics['mean_rank_high'] = ci[1]
            ci_d = daily_rank_cis.get(name)
            if ci_d is not None:
                result.model_results[name].metrics['mean_rank_daily_low'] = ci_d[0]
                result.model_results[name].metrics['mean_rank_daily_high'] = ci_d[1]

        # Primary ranking still drives Promote / Tuning / sensor publishing.
        # Interval DNCs go in did_not_complete (main leaderboard); daily-only
        # DNCs go in did_not_complete_daily (surfaced under the Daily table)
        # so a per-interval-ranked model isn't shown as not-completed.
        # Pre-v2.39.3 the daily list was discarded entirely.
        result.rankings = interval_ranks
        result.daily_rankings = daily_ranks
        result.did_not_complete = dnc_interval
        result.did_not_complete_daily = sorted(set(dnc_daily) - set(dnc_interval))
        sorted_models = sorted(interval_mean_ranks.items(), key=lambda x: x[1])
        mean_ranks = interval_mean_ranks  # for downstream logging

        if sorted_models:
            result.best_model = sorted_models[0][0]
            result.best_metric_value = result.model_results[sorted_models[0][0]].metrics.get(
                self.production_metric, np.nan
            )

        # Selection on the forecast that is published: lowest CRPS among
        # backends passing the period-total guardrail. The one-step
        # composite rank above stands when a backend could not be scored
        # this way (no DatetimeIndex, or a fold too short for one horizon).
        published = None
        try:
            ranked = {
                k: v for k, v in result.model_results.items()
                if k in interval_ranks
            }
            published = self.score_published_forecasts(
                df, ranked, tz=self.experiment_cfg.get('timezone') or None,
            )
        except Exception as e:
            logger.warning(f'Published-forecast evaluation failed: {e}')
        if published:
            result.published_scores = published['rows']
            result.published_evaluation_days = published['evaluation_days']
            result.published_enough_evidence = published['enough_evidence']
            new_ranks = (
                self.rank_by_published_scores(published, interval_ranks)
                if self.selects_on_published_forecast() else None
            )
            if new_ranks:
                result.rankings = new_ranks
                result.best_model = published['winner']
                result.metric_used = 'crps'
                result.best_metric_value = result.model_results[
                    result.best_model
                ].metrics.get('crps', np.nan)
                logger.info(
                    f'Benchmark complete. Best model on the published '
                    f'forecast: {result.best_model} '
                    f'(crps={result.best_metric_value:.4f}, '
                    f'{published["evaluation_days"]:.1f} days scored'
                    f'{"" if published["enough_evidence"] else " — too few to separate close models"})'
                )
                return result

        logger.info(
            f'Benchmark complete. Best model: {result.best_model} '
            f'({self.production_metric}={result.best_metric_value:.4f}, '
            f'mean_rank={mean_ranks.get(result.best_model, 0):.1f})'
        )
        for name in sorted_models:
            model_name = name[0]
            mr = result.model_results[model_name]
            daily_rank_str = (
                f', daily_rank=#{daily_ranks[model_name]}'
                if daily_ranks.get(model_name) else ''
            )
            logger.info(
                f'  #{result.rankings[model_name]} {model_name}: '
                f'{self.production_metric}={mr.metrics.get(self.production_metric, np.nan):.4f}, '
                f'mean_rank={mean_ranks[model_name]:.2f}'
                f'{daily_rank_str}'
            )

        return result

    def _compute_composite_ranks(
        self,
        model_results: Dict[str, ModelResult],
        metric_source: str,
        bootstrap_ci: bool = True,
        bootstrap_iters: int = 1000,
        bootstrap_seed: int = 0,
    ) -> Tuple[Dict[str, float], Dict[str, int], Dict[str, Tuple[float, float]], List[str]]:
        """
        Compute a Demšar-style composite mean rank across CV folds, plus
        bootstrap uncertainty bands and a list of models excluded for
        incomplete folds.

        Note on the "Demšar" attribution: Demšar (2006) describes a full
        Friedman + post-hoc procedure intended for ranking K algorithms
        across N **independent** datasets. Here we apply only the
        mean-rank averaging step across CV folds of one series — folds
        are not independent, so the Friedman / Nemenyi test does not
        apply. We surface bootstrap CIs over fold resamples to express
        the within-experiment uncertainty honestly. See
        ``docs/RANKING_NOTES.md`` for the full caveat.

        Within each fold, models are ranked independently by each
        ranking metric (typically MAE, RMSE, MASE). Per-metric ranks are
        averaged to give a composite fold rank, then averaged across
        folds to give the model's mean composite rank.

        Models that did not complete every fold (a fold raised inside
        feature build / fit / predict, or the model errored at the outer
        level) are returned in the ``did_not_complete`` list and
        excluded from the ranked pool, so they don't artificially take
        last-place "wins" off the models that did complete.

        Parameters
        ----------
        model_results : dict[str, ModelResult]
            All model results to rank.
        metric_source : str
            Attribute name on `ModelResult` to read per-fold metrics
            from. Use ``'fold_metrics'`` for per-interval ranking and
            ``'daily_fold_metrics'`` for daily-cumulative ranking.
        bootstrap_ci : bool
            Whether to compute bootstrap CIs on mean ranks. Skipped when
            there are fewer than 2 folds (a CI off a single fold is
            meaningless).
        bootstrap_iters : int
            Number of bootstrap resamples. Default 1000.
        bootstrap_seed : int
            RNG seed for reproducibility.

        Returns
        -------
        mean_ranks : dict[str, float]
            Model name → mean composite rank (lower = better). Only
            includes rankable models (those that completed every fold).
        integer_ranks : dict[str, int]
            Model name → 1-indexed final rank derived from
            ``mean_ranks``.
        rank_cis : dict[str, tuple[float, float]]
            Model name → (low, high) 95% bootstrap CI on mean rank.
            Empty for any model when ``bootstrap_ci`` is False or there
            are <2 valid folds.
        did_not_complete : list[str]
            Names of models excluded from the rankable pool because
            they failed at least one fold (or all folds).
        """
        _higher_better = {'r_squared', 'coverage'}
        ranking_metrics = [m for m in self.metrics if m not in _higher_better]
        # Always let the configured selection metric steer the composite, even
        # if the user's `metrics` list omits it — otherwise a peak-aware
        # `production_metric` (e.g. peak_weighted_mae) would be computed but
        # never influence which model wins. It is also weighted below.
        prod_metric = self.production_metric
        if (prod_metric and prod_metric not in _higher_better
                and prod_metric not in ranking_metrics):
            ranking_metrics.append(prod_metric)
        if not ranking_metrics:
            ranking_metrics = [self.production_metric]

        # The selection metric carries a heavier vote in the composite so a
        # deliberately-chosen metric is decisive rather than diluted 1-of-N
        # (the default list has three L1-family metrics — mae/mase/seasonal_mase
        # — that co-rank, which would otherwise drown out a single peak-aware
        # metric). Weight ~1.5x(other metrics) gives the selection metric a
        # clear majority once there are >=3 ranking metrics (the common case),
        # and collapses to a no-op for 1-2 metrics so the equal-weight
        # behaviour — and the existing rank tests — are preserved.
        _prod_weight = max(1, (len(ranking_metrics) - 1) * 3 // 2)
        _metric_weight = {
            m: (_prod_weight if m == prod_metric else 1)
            for m in ranking_metrics
        }

        model_names = list(model_results.keys())
        if not model_names:
            return {}, {}, {}, []

        n_folds = max(
            len(getattr(mr, metric_source, [])) for mr in model_results.values()
        )

        # Identify did-not-complete models up front so they're excluded
        # from BOTH the ranking and from the per-fold rank sort below.
        # A model is rankable for this metric_source if every fold's
        # entry is either non-empty (real metrics) or the ``__skipped__``
        # sentinel emitted by run_single_model when the metric isn't
        # computable on that fold (e.g. daily totals on a fold spanning
        # <2 distinct dates) — that's a metric-level skip, not a model
        # failure. Truly empty ``{}`` means the fold's fit/predict
        # raised and counts as DNC.
        def _is_failure(fm: dict) -> bool:
            return not fm  # empty dict counts as failure

        rankable_names: List[str] = []
        did_not_complete: List[str] = []
        for name in model_names:
            fm_list = getattr(model_results[name], metric_source, [])
            complete = (
                len(fm_list) == n_folds
                and not any(_is_failure(fm) for fm in fm_list)
            )
            if complete:
                rankable_names.append(name)
            else:
                did_not_complete.append(name)

        if not rankable_names:
            return {}, {}, {}, did_not_complete

        # Compute per-fold composite ranks restricted to rankable models.
        # This is the array we both average (for mean_rank) and bootstrap
        # (for the CI). Shape: {model: [composite_rank_fold_0, ...]}.
        # We track per-fold rank vectors aligned by index so the bootstrap
        # below can do a PAIRED resample — drawing a fold-id matrix once
        # per iteration and applying the SAME ids to every model. Without
        # pairing, fold-to-fold correlation (hard folds hurt everyone) is
        # destroyed and the CIs overstate ties.
        fold_ranks: Dict[str, List[float]] = {name: [] for name in rankable_names}
        # Maps fold_idx → set of model names that had a rank computed for
        # that fold. Used to keep the paired bootstrap matrix aligned.
        ranked_fold_ids: List[int] = []
        for fold_idx in range(n_folds):
            # Skip folds where EVERY rankable model is on the sentinel
            # (metric not computable for any) — they contribute no rank.
            all_skipped = all(
                getattr(model_results[name], metric_source, [])[fold_idx].get(
                    '__skipped__'
                )
                for name in rankable_names
            )
            if all_skipped:
                continue
            per_metric_ranks: Dict[str, Dict[str, int]] = {
                name: {} for name in rankable_names
            }
            for metric_name in ranking_metrics:
                higher_is_better = metric_name in _higher_better
                fold_values: Dict[str, float] = {}
                for name in rankable_names:
                    fm_list = getattr(model_results[name], metric_source, [])
                    fm = fm_list[fold_idx]
                    if fm.get('__skipped__'):
                        # This model legitimately has no metric here;
                        # exclude from this metric's rank-sort rather
                        # than punishing it with last place.
                        continue
                    worst = -np.inf if higher_is_better else np.inf
                    val = fm.get(metric_name, worst)
                    # A metric that computed to NaN (e.g. seasonal_mase on a
                    # fold whose window is entirely flat) is unrankable: every
                    # comparison against NaN is False, so `sorted` below would
                    # silently leave dict insertion order intact and hand out
                    # ranks that encode registry order rather than accuracy.
                    # Map it to the same worst-case sentinel a missing metric
                    # gets, so the all-sentinel guard can drop the metric for
                    # this fold. Latent while every metric was one equal vote
                    # of N; not latent now the selection metric carries the
                    # majority (see the weighting above).
                    if val is None or val != val:
                        val = worst
                    fold_values[name] = val

                if not fold_values or all(
                    np.isinf(v) for v in fold_values.values()
                ):
                    continue

                sorted_fold = sorted(
                    fold_values.items(),
                    key=lambda x: x[1],
                    reverse=higher_is_better,
                )
                for r, (name, _) in enumerate(sorted_fold):
                    per_metric_ranks[name][metric_name] = r + 1

            fold_recorded = False
            for name in rankable_names:
                rd = per_metric_ranks[name]
                if rd:
                    # Weighted mean of this fold's per-metric ranks, giving the
                    # selection metric the heavier vote defined above.
                    num = sum(rank * _metric_weight[m] for m, rank in rd.items())
                    den = sum(_metric_weight[m] for m in rd)
                    fold_ranks[name].append(float(num) / float(den))
                    fold_recorded = True
                else:
                    # Pad with NaN so the per-fold arrays stay aligned
                    # across models for the paired bootstrap. The mean
                    # / bootstrap layer will skip NaN entries per model.
                    fold_ranks[name].append(float('nan'))
            if fold_recorded:
                ranked_fold_ids.append(fold_idx)

        # Mean composite rank per model across the folds with valid data.
        # A model that passed the completeness check but ended up with NO
        # ranked folds (every fold was '__skipped__' for it, or every
        # fold's metrics were all-inf) gets demoted to DNC for this
        # metric_source — emitting integer ranks for inf-mean models
        # would just be dict-insertion-order noise.
        mean_ranks: Dict[str, float] = {}
        for name in list(rankable_names):
            ranks = np.asarray(fold_ranks[name], dtype=float)
            valid = ranks[~np.isnan(ranks)]
            if not valid.size:
                rankable_names.remove(name)
                did_not_complete.append(name)
                continue
            mean_ranks[name] = float(np.mean(valid))

        # Paired bootstrap CI: resample fold IDs with replacement ONCE
        # per iteration, then apply the SAME ids to every model. Joint
        # resampling preserves the across-model fold structure
        # (model A's rank in fold k IS comparable to model B's in fold
        # k), which is what the leaderboard's 'tied with #1' chip wants
        # to compare. Pre-v2.39.3 each model drew its own ids in
        # sequence — independent draws inflated marginal CIs and the
        # tie-detection over-reported ties.
        rank_cis: Dict[str, Tuple[float, float]] = {}
        # Number of folds where any model produced a rank (the bootstrap
        # operates on this aligned matrix).
        n_ranked_folds = len(ranked_fold_ids)
        if bootstrap_ci and n_ranked_folds >= 2:
            rng = np.random.default_rng(bootstrap_seed)
            # Single (bootstrap_iters, n_ranked_folds) index matrix —
            # the same fold-id columns reused across every model.
            idx_matrix = rng.integers(
                0, n_ranked_folds,
                size=(bootstrap_iters, n_ranked_folds),
            )
            for name in rankable_names:
                ranks_arr = np.asarray(fold_ranks[name], dtype=float)
                if ranks_arr.size < 2:
                    continue
                resampled = ranks_arr[idx_matrix]  # shape (iters, n_folds)
                # nanmean tolerates per-model NaN entries (skipped folds)
                with np.errstate(invalid='ignore'):
                    resampled_means = np.nanmean(resampled, axis=1)
                resampled_means = resampled_means[~np.isnan(resampled_means)]
                if resampled_means.size == 0:
                    continue
                low = float(np.quantile(resampled_means, 0.025))
                high = float(np.quantile(resampled_means, 0.975))
                rank_cis[name] = (low, high)

        # Final integer ranking over the rankable pool only
        sorted_models = sorted(mean_ranks.items(), key=lambda x: x[1])
        integer_ranks = {name: idx + 1 for idx, (name, _) in enumerate(sorted_models)}
        return mean_ranks, integer_ranks, rank_cis, did_not_complete

    def get_best_model(self, result: BenchmarkResult) -> str:
        """
        Get the name of the best-performing model.

        Parameters
        ----------
        result : BenchmarkResult
            Benchmark results.

        Returns
        -------
        str
            Name of the best model.

        Raises
        ------
        ValueError
            If no models in result.
        """
        if not result.model_results:
            raise ValueError('No models in benchmark result')

        return result.best_model
