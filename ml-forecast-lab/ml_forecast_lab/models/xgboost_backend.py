"""
XGBoost forecasting model backend for ML Forecast Lab.

Implements extreme gradient boosting for time series forecasting
with support for multi-step recursive prediction and native serialisation.
"""

import json
import logging
import warnings
from copy import deepcopy
from typing import Any, Dict, Optional

import numpy as np

from .base import ForecastModel, resolve_tree_loss_for_target
from .base import (
    log_link_level_scale, tree_prediction_in_target_units,
    tree_target_standardisation,
)

logger = logging.getLogger(__name__)

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    warnings.warn(
        "XGBoost is not installed. XGBoostModel will not be functional. "
        "Install it with: pip install xgboost",
        ImportWarning
    )

# Booster attribute that carries XGBoostModel's own metadata inside the
# saved model file (see XGBoostModel.save).
_METADATA_ATTR = "mlfl_metadata"


class XGBoostModel(ForecastModel):
    """
    XGBoost-based forecasting model for time series prediction.

    Supports efficient gradient boosting training with early stopping and
    multi-step recursive forecasting for extended time horizons.
    """

    @property
    def name(self) -> str:
        """Return the model identifier string."""
        return "xgboost"

    def __init__(
        self,
        n_estimators: int = 500,
        max_depth: int = 5,
        learning_rate: float = 0.03,
        subsample: float = 0.7,
        colsample_bytree: float = 0.8,
        reg_alpha: float = 0.5,
        reg_lambda: float = 1.0,
        tree_method: str = "hist",
        verbose: int = 0,
        loss_fn: str = 'huber',
        tweedie_variance_power: float = 1.5,
        patience: int = 50,
    ):
        """
        Initialise XGBoost forecasting model.

        Parameters
        ----------
        n_estimators : int
            Number of boosting rounds (default 500).
        max_depth : int
            Maximum tree depth (default 6).
        learning_rate : float
            Boosting learning rate (default 0.05).
        subsample : float
            Fraction of samples for training each iteration (default 0.8).
        colsample_bytree : float
            Fraction of features for training each iteration (default 0.8).
        reg_alpha : float
            L1 regularisation coefficient (default 0.1).
        reg_lambda : float
            L2 regularisation coefficient (default 1.0).
        tree_method : str
            Tree building method, 'hist' or 'exact' (default 'hist').
        verbose : int
            Logging level (default 0 for silent).
        """
        super().__init__()

        if not XGBOOST_AVAILABLE:
            raise RuntimeError(
                "XGBoost is not installed. Install with: pip install xgboost"
            )

        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.tree_method = tree_method
        self.verbose = verbose
        self.loss_fn = loss_fn
        self.tweedie_variance_power = tweedie_variance_power
        # v2.40.12: previously hardcoded at the training site.
        self.patience = patience

        self.model: Optional[xgb.XGBRegressor] = None
        self.feature_names_: Optional[list] = None
        self.training_metadata: Dict[str, Any] = {}

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Train the XGBoost model with optional early stopping.

        Uses the last 20% of training data for validation if eval_set
        is not provided in kwargs.

        Parameters
        ----------
        X_train : np.ndarray
            Training features of shape (n_samples, n_features).
        y_train : np.ndarray
            Training targets of shape (n_samples,).
        **kwargs : Any
            Optional parameters:
            - eval_set: Tuple of (X_val, y_val) for early stopping
            - feature_names: List of feature names (default: numeric indices)

        Returns
        -------
        dict[str, Any]
            Training metadata including best_iteration and feature_importances.

        Raises
        ------
        RuntimeError
            If XGBoost is not available.
        ValueError
            If input data is invalid.
        """
        if not XGBOOST_AVAILABLE:
            raise RuntimeError("XGBoost is not available")

        # Validate inputs
        self._validate_X(X_train)
        y_train = self._validate_y(y_train)

        if len(X_train) != len(y_train):
            raise ValueError("X and y must have the same number of samples")

        # Store feature names
        feature_names = kwargs.get("feature_names")
        if feature_names is None:
            self.feature_names_ = [f"feature_{i}" for i in range(X_train.shape[1])]
        else:
            self.feature_names_ = list(feature_names)

        # Create validation set if not provided
        # Extract sample weights if provided
        sample_weight = kwargs.get("sample_weight")

        eval_set = kwargs.get("eval_set")
        if eval_set is None:
            split_idx = int(len(X_train) * 0.8)
            X_train_split, X_val = X_train[:split_idx], X_train[split_idx:]
            y_train_split, y_val = y_train[:split_idx], y_train[split_idx:]
            w_train = sample_weight[:split_idx] if sample_weight is not None else None
        else:
            X_train_split, y_train_split = X_train, y_train
            X_val, y_val = eval_set
            w_train = sample_weight

        # Build per-round callback for live training progress
        # v2.40.12: patience_limit reads self.patience (was hardcoded
        # 50 here); min_delta margin prevents micro-improvements from
        # resetting patience.
        epoch_callback = kwargs.get("epoch_callback")
        best_val_loss = float('inf')
        patience_counter = 0
        patience_limit = int(self.patience)
        min_delta = float(getattr(self, 'min_delta', 1e-3))

        xgb_callbacks = []
        _outer = self  # capture for inner class

        if epoch_callback is not None:
            class _EpochCB(xgb.callback.TrainingCallback):
                """Emit per-round metrics to the training event bus."""
                def after_iteration(self_cb, model, epoch, evals_log):
                    nonlocal best_val_loss, patience_counter
                    # evals_log: {"validation_0": {"rmse": [v1, v2, ...]}}
                    val_loss = None
                    for ds_name, metrics_dict in evals_log.items():
                        for metric_name, vals in metrics_dict.items():
                            val_loss = vals[-1] if vals else None
                            break
                        break
                    if val_loss is not None:
                        # Reported in the target's unit.
                        val_loss = val_loss * y_scale
                        # v2.40.12: min_delta margin.
                        if val_loss < best_val_loss * (1.0 - min_delta):
                            best_val_loss = val_loss
                            patience_counter = 0
                        else:
                            patience_counter += 1
                        # v2.40.13: cap the displayed counter at
                        # patience_limit so the UI never shows
                        # patience > limit if the library and the
                        # callback ever drift on the improvement
                        # check.
                        _outer._emit_epoch(epoch_callback,
                            model_name=_outer.name,
                            epoch=epoch + 1,
                            total_epochs=_outer.n_estimators,
                            train_loss=val_loss,
                            val_loss=val_loss,
                            lr=_outer.learning_rate,
                            patience_counter=min(patience_counter, patience_limit),
                            patience_limit=patience_limit,
                            best_val_loss=best_val_loss)
                    return False  # Don't stop training
            xgb_callbacks.append(_EpochCB())

        # Map user-facing loss_fn to XGBoost native objective.
        objective_map = {
            "mse": "reg:squarederror",
            "mae": "reg:absoluteerror",
            "huber": "reg:pseudohubererror",
            "tweedie": "reg:tweedie",
            # 'dilate' (neural shape+time loss) has no tree analogue → use the
            # peak-appropriate Tweedie objective for spiky targets.
            "dilate": "reg:tweedie",
        }
        # Tweedie rejects negative labels; demote on a signed target.
        _loss = resolve_tree_loss_for_target(self.loss_fn, y_train, self.name)
        objective = objective_map.get(_loss, "reg:pseudohubererror")
        regressor_kwargs = dict(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            reg_alpha=self.reg_alpha,
            reg_lambda=self.reg_lambda,
            tree_method=self.tree_method,
            verbosity=self.verbose,
            random_state=42,
            # v2.40.13: was hardcoded 50 — only the Python progress
            # callback's patience_limit was fixed in v2.40.12. The
            # LIBRARY's early-stop param wasn't, so XGBoost trained
            # past the v2.40.12 patience and the Python counter went
            # past patience_limit in the UI (it kept incrementing on
            # no-improvement rounds the library was still running).
            # Now reads self.patience uniformly.
            early_stopping_rounds=patience_limit,
            objective=objective,
            callbacks=xgb_callbacks if xgb_callbacks else None,
        )
        if objective == "reg:tweedie":
            regressor_kwargs["tweedie_variance_power"] = float(self.tweedie_variance_power)
        elif objective == "reg:pseudohubererror":
            # v2.64.0: boosting starts at the training mean, which is 0 on
            # the standardised target. The library's own start for this
            # objective is 0.5 whatever the target, and the bounded
            # pseudo-Huber gradient could not cover the distance from
            # there to a level of hundreds or thousands.
            regressor_kwargs["base_score"] = 0.0
        self.model = xgb.XGBRegressor(**regressor_kwargs)

        # v2.64.0: fitted in standard deviations of the training target, so
        # the pseudo-Huber slope and reg_alpha do not depend on the
        # sensor's unit. See tree_target_standardisation.
        y_centre, y_scale = tree_target_standardisation(y_train_split, _loss)

        # Train with early stopping
        self.model.fit(
            X_train_split,
            (np.asarray(y_train_split, dtype=float) - y_centre) / y_scale,
            sample_weight=w_train,
            eval_set=[(
                X_val, (np.asarray(y_val, dtype=float) - y_centre) / y_scale,
            )],
            verbose=False,
        )

        # Extract training metadata
        best_iteration = self.model.best_iteration
        feature_importances = dict(
            zip(
                self.feature_names_,
                self.model.feature_importances_
            )
        )

        # Normalise feature importances to sum to 1. Cast to plain float
        # either way: xgboost reports np.float32, which json.dump rejects —
        # v2.52.3: an all-zero set (every tree a single leaf) skipped the
        # division and made save() raise, aborting the cache persist.
        total_importance = float(sum(feature_importances.values()))
        if total_importance > 0:
            feature_importances = {
                k: float(v) / total_importance
                for k, v in feature_importances.items()
            }
        else:
            feature_importances = {
                k: float(v) for k, v in feature_importances.items()
            }

        self.training_metadata = {
            "best_iteration": best_iteration,
            "feature_importances": feature_importances,
            "num_features": len(self.feature_names_),
            "target_center": y_centre,
            "target_scale": y_scale,
        }
        if objective == "reg:tweedie":
            # v2.58.0: see log_link_level_scale.
            self.training_metadata["level_scale"] = log_link_level_scale(
                y_train_split, self.model.predict(X_train_split), weights=w_train,
            )

        self._is_fitted = True
        logger.info(
            f"XGBoost model trained successfully. "
            f"Best iteration: {best_iteration}, "
            f"Number of features: {len(self.feature_names_)}"
        )

        return {
            "time_seconds": 0.0,  # Placeholder; actual timing should be added
            **self.training_metadata
        }

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make single-step predictions.

        Parameters
        ----------
        X : np.ndarray
            Feature matrix of shape (n_samples, n_features).

        Returns
        -------
        np.ndarray
            Predictions of shape (n_samples,).

        Raises
        ------
        RuntimeError
            If model is not fitted.
        ValueError
            If input shape is invalid.
        """
        self._validate_fitted()
        self._validate_X(X)

        if self.model is None:
            raise RuntimeError("Model is not fitted")

        if X.shape[1] != len(self.feature_names_):
            raise ValueError(
                f"Expected {len(self.feature_names_)} features, "
                f"but got {X.shape[1]}"
            )

        return tree_prediction_in_target_units(
            self.model.predict(X), self.training_metadata,
        )


    def get_params(self) -> Dict[str, Any]:
        """
        Return all hyperparameters as a dictionary.

        Returns
        -------
        dict[str, Any]
            Hyperparameter names mapped to their current values.
        """
        return deepcopy({
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "reg_alpha": self.reg_alpha,
            "reg_lambda": self.reg_lambda,
            "tree_method": self.tree_method,
            "verbose": self.verbose,
            "loss_fn": self.loss_fn,
            "tweedie_variance_power": self.tweedie_variance_power,
        })

    def set_params(self, **kwargs: Any) -> None:
        """
        Update hyperparameters.

        Parameters
        ----------
        **kwargs : Any
            Hyperparameters to update.

        Raises
        ------
        ValueError
            If an unknown hyperparameter is provided.
        """
        valid_params = {
            "n_estimators", "max_depth", "learning_rate", "subsample",
            "colsample_bytree", "reg_alpha", "reg_lambda", "tree_method", "verbose",
            "loss_fn", "tweedie_variance_power",
        }

        for key, value in kwargs.items():
            if key not in valid_params:
                raise ValueError(f"Unknown parameter: {key}")
            setattr(self, key, value)

        if self.is_fitted:
            logger.warning(
                "Hyperparameters updated on a fitted model. "
                "Call fit() again to use new hyperparameters."
            )

    def save(self, path: str) -> None:
        """
        Save the trained model to disk using XGBoost native format.

        Everything ``load`` needs is written into the single file at
        *path*: the metadata (feature names, training metadata,
        hyperparameters) rides inside the model as a booster attribute.
        v2.52.3: it used to go to a ``path + ".metadata.json"`` sidecar,
        which the cache persist's write-then-rename never carried along —
        the restored champion then had no feature names and every
        forecast tick raised until the next retrain.

        Parameters
        ----------
        path : str
            Path where the model should be saved.

        Raises
        ------
        IOError
            If write fails.
        RuntimeError
            If model is not fitted.
        """
        if not self.is_fitted or self.model is None:
            raise RuntimeError("Cannot save unfitted model")

        try:
            metadata = {
                "feature_names": self.feature_names_,
                "training_metadata": {
                    "best_iteration": self.training_metadata.get("best_iteration"),
                    "feature_importances": self.training_metadata.get(
                        "feature_importances", {}
                    ),
                    "num_features": self.training_metadata.get("num_features"),
                    # v2.64.0: what predict() needs to return the target's
                    # unit. level_scale (v2.58.0) was not saved here, so a
                    # Tweedie model forecast lower after a restart than
                    # before it.
                    **{
                        k: float(self.training_metadata[k])
                        for k in ("target_center", "target_scale", "level_scale")
                        if k in self.training_metadata
                    },
                },
                "hyperparameters": self.get_params(),
            }
            booster = self.model.get_booster()
            booster.set_attr(**{_METADATA_ATTR: json.dumps(metadata)})
            try:
                # Explicit UBJSON rather than save_model(path): the format
                # save_model picks follows the file extension, and the
                # cache persist writes to "model.bin.tmp".
                raw = booster.save_raw(raw_format="ubj")
            finally:
                booster.set_attr(**{_METADATA_ATTR: None})
            with open(path, "wb") as f:
                f.write(raw)

            logger.info(f"Model saved successfully to {path}")

        except Exception as e:
            logger.error(f"Failed to save model to {path}: {e}", exc_info=True)
            raise IOError(f"Failed to save model to {path}: {e}")

    def load(self, path: str) -> None:
        """
        Load a trained model from disk using XGBoost native format.

        Reads the metadata embedded by ``save``; files written before
        v2.52.3 fall back to the old ``path + ".metadata.json"`` sidecar.

        Parameters
        ----------
        path : str
            Path to the saved model file.

        Raises
        ------
        IOError
            If read fails or file format is invalid.
        """
        try:
            with open(path, "rb") as f:
                raw = bytearray(f.read())
            self.model = xgb.XGBRegressor()
            self.model.load_model(raw)
            booster = self.model.get_booster()

            metadata = None
            embedded = booster.attr(_METADATA_ATTR)
            if embedded is not None:
                metadata = json.loads(embedded)
                booster.set_attr(**{_METADATA_ATTR: None})
            else:
                metadata_path = path + ".metadata.json"
                try:
                    with open(metadata_path, "r") as f:
                        metadata = json.load(f)
                except FileNotFoundError:
                    pass

            if metadata is not None:
                self.feature_names_ = metadata.get("feature_names")
                self.training_metadata = metadata.get("training_metadata", {})

                # Restore hyperparameters
                hyperparams = metadata.get("hyperparameters", {})
                self.set_params(**hyperparams)
            else:
                # A cache persisted before v2.52.3 lost its sidecar in the
                # write-then-rename; the booster itself is intact. predict
                # needs only the column count, which the booster records —
                # the names are fit()'s own defaults for unnamed input.
                n_features = booster.num_features()
                self.feature_names_ = [f"feature_{i}" for i in range(n_features)]
                self.training_metadata = {"num_features": n_features}
                logger.warning(
                    f"No metadata in {path} or beside it — recovered "
                    f"{n_features} feature(s) from the booster"
                )

            self._is_fitted = True
            logger.info(f"Model loaded successfully from {path}")

        except Exception as e:
            logger.error(f"Failed to load model from {path}: {e}", exc_info=True)
            raise IOError(f"Failed to load model from {path}: {e}")
