"""
Covariate resolution and resampling for ML Forecast Lab.

Handles fetching historical and future covariate data from Home Assistant,
with intelligent binary detection and adaptive resampling strategies.
"""

import asyncio
import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

from .config import stored_forecast_source
from .ha_interface import HAInterface, normalise_history, state_to_float

logger = logging.getLogger(__name__)


CacheRetentionProvider = Callable[[str], int]
"""``table_name -> days`` — how long a covariate cache table must be kept."""


def cov_cache_raw_key(
    entity_id: str, attribute_key: Optional[str] = None,
) -> str:
    """Unsanitised SQLite cache key for a covariate's raw observations.

    Namespaced under ``cov_`` so a covariate never shares a table with the
    same entity cached as a *target*, and suffixed with the attribute key
    so two covariates reading different attributes of one weather entity
    (``temperature`` vs ``cloud_coverage``) cache independently.

    Module-level rather than a method because ``main`` needs the same key
    to work out how long each table must be retained, and two copies of
    this convention would drift. Sanitisation stays with the caller —
    it needs a ``HistoryDB``.
    """
    raw_key = f"cov_{entity_id}"
    if attribute_key:
        raw_key = f"{raw_key}__{attribute_key}"
    return raw_key


def _covariate_window_is_covered(
    cached: pd.DataFrame, start_naive: pd.Timestamp, freq: str,
) -> bool:
    """Does ``cached`` reach back to ``start_naive``?

    One resample interval of slack: the oldest cached observation almost
    never lands exactly on the window edge, and treating a few minutes'
    shortfall as "not covered" would trigger a backfill on every widen-by-
    nothing. An empty cache is never "covered" — but the caller already
    does a full-window fetch in that case, so it costs nothing.
    """
    if cached is None or len(cached) == 0:
        return False
    try:
        slack = pd.Timedelta(freq)
    except (ValueError, TypeError):  # pragma: no cover - defensive
        slack = pd.Timedelta(minutes=30)
    oldest_cached = pd.Timestamp(cached["ds"].min())
    if oldest_cached.tzinfo is not None:
        oldest_cached = oldest_cached.tz_convert(None)
    return oldest_cached <= pd.Timestamp(start_naive) + slack


class CovariateResolver:
    """Fetch and resample covariates from Home Assistant."""

    def __init__(
        self,
        iface: HAInterface,
        covariate_configs: Optional[list[dict]] = None,
        history_db: Optional[Any] = None,
        cache_max_age_days: int = 365,
        retention_provider: Optional[CacheRetentionProvider] = None,
    ):
        """
        Initialise covariate resolver.

        Args:
            iface: HAInterface instance
            covariate_configs: List of covariate configuration dicts:
                - entity_id: HA entity ID
                - name: Covariate name (optional, defaults to entity_id)
                - binary: Explicit binary flag (optional, overrides auto-detection)
                - constant_value: Value to use for future (optional, for non-forecasted covariates)
            history_db: Optional ``HistoryDB``. When supplied, covariate
                history is cached in SQLite and only the delta since the
                last cached observation is fetched from HA on each call —
                mirroring the incremental caching the target series
                already uses. Every forecast cycle re-fetches the full
                ``days_history`` window per covariate otherwise; on a
                covariate-heavy experiment that is the dominant per-cycle
                HA recorder + network cost. When ``None`` (e.g. unit
                tests), behaviour is the original full-window fetch.
            cache_max_age_days: Rolling-window bound for the per-covariate
                cache tables, pruned after each fetch. Used only when no
                ``retention_provider`` is supplied.
            retention_provider: Optional ``table_name -> days`` callable
                resolving how long a given cache table must be kept.
                Cache tables are keyed by ENTITY, not by experiment, so
                two experiments on one sensor share a table and the
                retention has to be the LARGEST ``max_age`` among them —
                otherwise the shorter-lived experiment deletes history
                the longer-lived one still trains on, and because HA's
                recorder has its own purge window those rows are gone for
                good. Consulted at prune time rather than at
                construction, because the add-on rebinds a new
                ``AppConfig`` on every config reload; a value frozen here
                would ignore Settings edits until restart.
        """
        self.iface = iface
        self.covariate_configs = covariate_configs or []
        self.history_db = history_db
        self.cache_max_age_days = cache_max_age_days
        self.retention_provider = retention_provider
        # Per table, the oldest window start already requested from HA in
        # this process. See the backfill note in `_fetch_raw_history`.
        # v2.63.0: the target fetch keeps its bare entity table here too
        # (`window_needs_backfill` / `note_window_fetched`).
        self._backfill_horizon: dict = {}
        logger.info(f"CovariateResolver initialised with {len(self.covariate_configs)} covariates")

    def _detect_binary(self, series: pd.Series) -> bool:
        """
        Auto-detect if series is binary (0/1 or True/False).

        Args:
            series: Pandas Series of numeric values

        Returns:
            True if series contains mostly 0, 1, or NaN
        """
        valid = series.dropna()
        if len(valid) < 2:
            return False

        unique_vals = valid.unique()
        # Binary if at most 2 unique non-NaN values in {0, 1}
        return len(unique_vals) <= 2 and set(unique_vals).issubset({0.0, 1.0})

    def _resample_covariate(
        self,
        series: pd.Series,
        freq: str,
        is_binary: Optional[bool] = None,
    ) -> pd.Series:
        """
        Resample covariate to desired frequency.

        Binary covariates use forward fill (step function).
        Continuous covariates use mean aggregation.

        Args:
            series: Indexed by datetime, values are numeric
            freq: Pandas frequency string (e.g. '1H', '1D')
            is_binary: Explicit binary flag; if None, auto-detect

        Returns:
            Resampled Series with freq index
        """
        if series.empty:
            return series

        # Auto-detect binary if not specified
        if is_binary is None:
            is_binary = self._detect_binary(series)

        resampler = series.resample(freq)

        if is_binary:
            # Forward fill for binary (step function). pandas 2.x removed the
            # ``method=`` kwarg from Series.fillna in favour of the explicit
            # ``ffill`` method.
            resampled = resampler.last().ffill()
        else:
            # Mean for continuous
            resampled = resampler.mean()

        return resampled

    async def fetch_history(
        self,
        cov_cfg: dict,
        start: datetime,
        end: datetime,
        freq: str,
    ) -> pd.Series:
        """
        Fetch and resample historical covariate data.

        Args:
            cov_cfg: Covariate config dict (entity_id, name, binary, etc.)
            start: Start datetime
            end: End datetime
            freq: Resample frequency (e.g. '1H')

        Returns:
            Resampled Series indexed by datetime, with name from config
        """
        entity_id = cov_cfg.get("entity_id")
        if not entity_id:
            raise ValueError("cov_cfg missing 'entity_id'")

        name = cov_cfg.get("name", entity_id)
        binary_flag = cov_cfg.get("binary")

        # v2.57.0: history from stored forecasts — the forecast as issued
        # before each bin, not what the sensor later measured.
        if cov_cfg.get("history_source") == "stored_forecast":
            return await self._stored_forecast_history(cov_cfg, start, end, freq)

        # Attribute-history path (v2.38.4+): when ``future_value_key``
        # is set, pull historical numerics from
        # ``record.attributes[future_value_key]`` instead of the
        # entity's ``.state``. Originally weather-only; v2.39.3
        # generalises so two configs of the same non-weather entity
        # with distinct ``future_value_key`` values resolve to
        # different signals (otherwise both fall back to ``.state``
        # and the model trains on two columns of identical data).
        attribute_key = None
        value_key_for_history = cov_cfg.get("future_value_key")
        if value_key_for_history:
            attribute_key = value_key_for_history

        logger.info(
            f"Fetching covariate history: {entity_id}"
            + (f" (attribute={attribute_key})" if attribute_key else "")
        )

        try:
            df = await self._fetch_raw_history(
                entity_id, start, end, attribute_key, freq,
            )

            if df.empty:
                logger.warning(f"No history for {entity_id}")
                return pd.Series(dtype=float, name=name)

            # Normalise to tz-naive for consistent resampling
            if hasattr(df["ds"].dtype, "tz") and df["ds"].dt.tz is not None:
                df["ds"] = df["ds"].dt.tz_localize(None)

            # Set datetime index
            df.set_index("ds", inplace=True)

            # Resample
            resampled = self._resample_covariate(
                df["value"], freq, is_binary=binary_flag
            )
            resampled.name = name

            logger.debug(
                f"Resampled {entity_id}: {len(df)} raw -> {len(resampled)} points"
            )
            return resampled

        except Exception as e:
            logger.error(f"Error fetching covariate {entity_id}: {e}", exc_info=True)
            return pd.Series(dtype=float, name=name)

    async def _stored_forecast_history(
        self, cov_cfg: dict, start: datetime, end: datetime, freq: str,
    ) -> pd.Series:
        """v2.57.0: ``history_source: stored_forecast``. The covariate's
        values on the ``freq`` grid from the forecasts stored for it
        (``HistoryDB.get_stored_forecast_history``), with NaN-free bins only,
        so bins no stored forecast covered stay unmeasured. Empty without a
        history DB — there is nothing to read the forecasts from."""
        name = cov_cfg.get("name", cov_cfg.get("entity_id"))
        source = cov_cfg.get("stored_source") or stored_forecast_source(
            cov_cfg.get("entity_id"), cov_cfg.get("future_attribute"),
            cov_cfg.get("future_value_key"),
        )
        if self.history_db is None:
            logger.warning(
                f"Covariate {cov_cfg.get('entity_id')}: history from stored "
                f"forecasts needs the history database; no history."
            )
            return pd.Series(dtype=float, name=name)
        logger.info(
            f"Fetching covariate history: {cov_cfg.get('entity_id')} "
            f"(stored forecasts, {source})"
        )
        try:
            df = await asyncio.to_thread(
                self.history_db.get_stored_forecast_history,
                source, start, end, freq,
            )
        except Exception as e:
            logger.error(
                f"Error reading stored forecasts for {source}: {e}", exc_info=True,
            )
            return pd.Series(dtype=float, name=name)
        if df is None or df.empty:
            logger.warning(f"No stored forecasts yet for {source}")
            return pd.Series(dtype=float, name=name)
        s = pd.Series(
            pd.to_numeric(df["y"], errors="coerce").values,
            index=pd.DatetimeIndex(pd.to_datetime(df["ds"])), name=name,
        ).dropna()
        return s

    async def _store_live_forecast(self, cov_cfg: dict, parsed: pd.Series) -> None:
        """v2.57.0: store the trajectory just read for a covariate whose
        history comes from stored forecasts, so its history grows from every
        forecast cycle. Only the source's own points are stored — never the
        interpolated or edge-filled horizon — from two hours before now
        onwards (an earlier point only serves to interpolate the first bins).
        Best effort: a failure never affects the forecast."""
        if (cov_cfg.get("history_source") != "stored_forecast"
                or self.history_db is None or parsed is None or parsed.empty):
            return
        try:
            idx = pd.DatetimeIndex(parsed.index)
            if idx.tz is not None:
                idx = idx.tz_convert("UTC").tz_localize(None)
            s = pd.Series(parsed.values, index=idx).dropna()
            s = s[~s.index.duplicated(keep="first")].sort_index()
            now = datetime.utcnow()
            s = s[s.index >= pd.Timestamp(now) - pd.Timedelta(hours=2)]
            if s.empty:
                return
            source = cov_cfg.get("stored_source") or stored_forecast_source(
                cov_cfg.get("entity_id"), cov_cfg.get("future_attribute"),
                cov_cfg.get("future_value_key"),
            )
            n = await asyncio.to_thread(
                self.history_db.store_covariate_forecast,
                source, now.replace(microsecond=0),
                [t.to_pydatetime() for t in s.index], [float(v) for v in s.values],
            )
            if n:
                logger.debug(f"Stored {n} forecast points for {source}")
        except Exception as e:
            logger.warning(
                f"Storing the forecast for {cov_cfg.get('entity_id')} failed: {e}"
            )

    def _cov_cache_table(
        self, entity_id: str, attribute_key: Optional[str],
    ) -> str:
        """SQLite cache-table name for a covariate's raw observations.

        Namespaced under ``cov_`` so it never collides with a target
        series cached under ``safe_table_name(entity_id)``, and keyed by
        ``attribute_key`` so two covariates on the same entity reading
        different attributes (e.g. ``temperature`` vs ``cloud_coverage``)
        cache independently. The unsanitised key comes from the
        module-level ``cov_cache_raw_key`` so ``main`` can compute the
        same table name when it resolves retention.
        """
        return self.history_db.safe_table_name(
            cov_cache_raw_key(entity_id, attribute_key)
        )

    def _retention_days(self, table: str) -> int:
        """Days of raw covariate history to keep in ``table``.

        Delegates to ``retention_provider`` when one is configured so the
        prune honours the largest ``max_age`` among every experiment
        sharing this entity. A provider error falls back to the
        constructor default rather than skipping the prune, and the
        result is clamped to >= 1: ``max_age`` is unvalidated in
        ``config.py``, and a hand-edited 0 or negative value would put the
        cut-off in the future and delete the whole table.
        """
        fallback = max(1, int(self.cache_max_age_days))
        if self.retention_provider is None:
            return fallback
        try:
            return max(1, int(self.retention_provider(table)))
        except Exception as e:  # pragma: no cover - defensive
            logger.debug(
                f"Covariate retention provider failed for {table}: {e}"
            )
            return fallback

    def window_needs_backfill(
        self, table: Optional[str], cached: pd.DataFrame,
        start_naive: pd.Timestamp, freq: str,
    ) -> bool:
        """Should a fetch of ``table`` ask HA for the whole window?

        True when the ``cached`` rows do not reach back to ``start_naive``
        (one ``freq`` of slack) and this process has not already asked HA
        for a window reaching that far. See the backfill note in
        ``_fetch_raw_history``.

        v2.63.0: public so the target fetch in
        ``main._fetch_and_preprocess`` shares this per-table bookkeeping.
        The bare entity table is written by the target and by
        ``load_subtract``, and a role that reads it after another role
        cached a shorter window must backfill once, not inherit the
        shorter window. A covariate passes its in-window rows, as before.
        The target and ``load_subtract`` pass rows that include what the
        table holds before ``start_naive`` (the target its whole table,
        ``load_subtract`` its newest earlier row placed at the start), so
        a sensor that was quiet at the window start, whose cache reaches
        far past it, is not fetched whole after every restart.
        """
        if table is None:
            return False
        horizon = self._backfill_horizon.get(table)
        if horizon is not None and horizon <= start_naive:
            return False
        return not _covariate_window_is_covered(cached, start_naive, freq)

    def note_window_fetched(
        self, table: str, start_naive: pd.Timestamp,
    ) -> None:
        """Record that HA answered a full-window fetch of ``table`` from
        ``start_naive``. Call only once the fetch has returned: an HA
        timeout must not burn the one backfill (see ``_fetch_raw_history``).
        """
        horizon = self._backfill_horizon.get(table)
        self._backfill_horizon[table] = (
            start_naive if horizon is None else min(horizon, start_naive)
        )

    async def fetch_entity_history(
        self,
        entity_id: str,
        start: datetime,
        end: datetime,
        *,
        table: str,
        freq: str = "30min",
        label: str = "Entity",
    ) -> tuple[pd.DataFrame, Optional[str]]:
        """Raw ``[ds, value]`` state history of ``entity_id`` in
        ``[start, end]``, cached in ``table``.

        v2.63.0: the covariate cache (cache-then-delta fetch, one-time
        backfill of a widened window, shared retention, worker-thread DB
        calls) for callers that cache an entity under a table of their
        own — ``load_subtract`` sensors, in the bare entity table the
        target uses, so their history outlives HA's recorder like the
        target's does.

        Returns ``(frame, shortfall)``: ``ds`` is tz-naive UTC, as
        ``_fetch_raw_history`` returns it; ``shortfall`` is None when the
        fetch was complete, otherwise why only the cached rows were served,
        so the frame may stop before ``end``: HA's error text, or why an
        empty answer was not taken as a quiet sensor. With no cached rows an
        HA error raises. Without a ``history_db`` this is a plain
        full-window fetch and ``table`` is unused. ``label`` names the
        entity's role in the log lines.
        """
        outcome: dict = {}
        df = await self._fetch_raw_history(
            entity_id, start, end, None, freq,
            table=table, outcome=outcome, label=label,
        )
        if (
            not df.empty
            and hasattr(df["ds"].dtype, "tz")
            and df["ds"].dt.tz is not None
        ):
            df["ds"] = df["ds"].dt.tz_localize(None)
        if outcome.get("complete", True):
            return df, None
        return df, outcome.get("reason") or "only cached rows were served"

    async def _empty_answer_shortfall(
        self, entity_id: str, cached: pd.DataFrame, label: str,
    ) -> Optional[str]:
        """Why HA's empty answer for a cached entity is not a quiet sensor,
        or None when it is.

        v2.63.0: the history request asks for the state at its start time
        (no ``skip_initial_state``), but HA's recorder can only return a
        row it still holds, and its purge keeps no last state per entity.
        So an empty answer comes from a sensor that has not changed within
        the recorder's retention (nothing new to fetch) as well as from one
        that was renamed, removed or excluded from the recorder. The live
        state tells them apart: a quiet sensor still shows the last
        recorded value. A missing state, or one that has moved on, means
        the history is not coming. ``get_state`` is recorded by replay
        bundles, so this stays replayable.
        """
        last = cached.sort_values("ds").iloc[-1]
        last_ts = last["ds"]
        recorded = None if pd.isna(last["value"]) else float(last["value"])
        try:
            live_raw = await self.iface.get_state(entity_id, default=None)
        except Exception as e:
            logger.debug(f"{label} live state read failed for {entity_id}: {e}")
            live_raw = None
        if live_raw is not None and state_to_float(live_raw) == recorded:
            logger.debug(
                f"{label} history for {entity_id}: no rows after {last_ts}; "
                f"its state is still the last cached value."
            )
            return None
        what = (
            "HA has no state for it" if live_raw is None
            else f"its state is now {live_raw!r}, not the last recorded {recorded}"
        )
        logger.warning(
            f"{label} history for {entity_id}: HA returned no rows after "
            f"{last_ts} and {what} — renamed, removed or not recorded? "
            f"Using {len(cached)} cached observations up to {last_ts}."
        )
        return f"HA returned no history after {last_ts} and {what}"

    async def _fetch_raw_history(
        self,
        entity_id: str,
        start: datetime,
        end: datetime,
        attribute_key: Optional[str],
        freq: str = "30min",
        *,
        table: Optional[str] = None,
        outcome: Optional[dict] = None,
        label: str = "Covariate",
    ) -> pd.DataFrame:
        """Return raw ``[ds, value]`` observations in ``[start, end]``.

        When a ``history_db`` is configured this reads the cached rows,
        fetches only the delta newer than the latest cached observation
        from HA, persists the new rows, and returns the merged frame —
        the same incremental pattern the target series uses in
        ``main._fetch_and_preprocess``. Resampling happens in the caller
        on the merged raw rows, so the result is identical to a
        full-window fetch (modulo recorder restatements, which match the
        target's ``INSERT OR IGNORE`` semantics). Any cache error
        degrades to a full-window fetch so caching can never break a
        forecast cycle.

        Two details beyond the plain cache-then-delta shape:

        * **Widened windows are backfilled once.** A delta fetch anchored
          on the newest cached row can only ever extend the cache
          forwards. If the user raises ``days_history`` — from 14 days to
          two years, say — the cached rows still stop where they always
          did, and every later cycle asks HA only for the delta, so the
          covariate is permanently capped at the *old* window even when
          the recorder still holds the older rows. The first time a table
          is seen with a ``start`` the cache does not reach, fetch the
          full window instead; the table is then marked so this costs one
          fetch per table per process, not one per cycle (a genuinely
          young entity would otherwise re-fetch its whole window forever).
        * **Retention is shared.** The prune boundary comes from
          ``_retention_days`` rather than a per-experiment ``max_age``,
          because the table is keyed by entity and several experiments
          may be reading it.

        The three SQLite calls run in a worker thread. ``HistoryDB``
        serialises on a shared lock that a long analytics query may be
        holding, and ``get_history`` is an unbounded ``SELECT`` — inline,
        that would block the event loop once per covariate per cycle
        (the same audit F9 reasoning the target path carries).

        v2.63.0, for ``fetch_entity_history``: ``table`` replaces the
        ``cov_`` cache table; ``outcome``, when given, gets ``complete`` —
        False when only the cached rows were served, because HA failed or
        because HA returned nothing and the live state says the entity is
        gone (``_empty_answer_shortfall``) — and ``reason``; and ``label``
        replaces "Covariate" in the log lines. With the defaults the
        covariate path is unchanged. With ``outcome``, the newest cached row
        before ``start`` goes in at ``start`` when the in-window rows start
        later, as HA's start-time state does in a full-window answer, so a
        delta fetch gives the series a full-window fetch gives.
        """
        include_attrs = attribute_key is not None

        # No DB → original full-window behaviour.
        if self.history_db is None:
            raw = await self.iface.get_history(
                entity_id, start, end, include_attributes=include_attrs,
            )
            return normalise_history(raw, attribute_key=attribute_key)

        start_naive = pd.Timestamp(start)
        if start_naive.tzinfo is not None:
            start_naive = start_naive.tz_localize(None)

        # --- Read cache (rows within the requested window) ---
        cached = pd.DataFrame(columns=["ds", "value"])
        table_override, table = table, None
        try:
            table = (
                table_override if table_override is not None
                else self._cov_cache_table(entity_id, attribute_key)
            )
            c = await asyncio.to_thread(
                self.history_db.get_history, table,
            )  # columns [ds, y]
            if not c.empty:
                c = c.rename(columns={"y": "value"})
                before = c[c["ds"] < start_naive]
                c = c[c["ds"] >= start_naive]
                if len(c) > 0:
                    cached = c[["ds", "value"]]
                # v2.63.0, outcome path only: HA's full-window answer opens
                # with the state at `start`, stamped at `start`; a delta
                # answer does not. The newest cached row before `start` is
                # that state, so it goes in at `start` (not persisted): a
                # sensor quiet since before the window keeps its value from
                # the start instead of a leading gap, and its cache counts
                # as reaching `start` in the backfill check below. With no
                # in-window rows the full-window fetch asks HA, as before.
                if (
                    outcome is not None and len(cached) > 0 and len(before) > 0
                    and cached["ds"].min() > start_naive
                ):
                    state = pd.DataFrame({
                        "ds": [start_naive],
                        "value": [before.loc[before["ds"].idxmax(), "value"]],
                    })
                    cached = pd.concat([state, cached], ignore_index=True)
        except Exception as e:  # pragma: no cover - defensive
            logger.debug(f"{label} cache read failed for {entity_id}: {e}")
            cached = pd.DataFrame(columns=["ds", "value"])

        # --- Determine the delta fetch start ---
        # Fetch the full window when the cache does not reach back to
        # `start` AND this process has not already asked HA for a window
        # reaching that far — otherwise a widened `days_history` would be
        # capped at the old window forever. Tracking the horizon rather
        # than a plain "done" flag matters twice over: a cold-cache fetch
        # must not count as having covered a window it was never asked
        # for, and a covariate whose history genuinely starts inside the
        # window (a young entity, or one the recorder has purged) must not
        # re-fetch its whole window every single cycle.
        # `_covariate_window_is_covered` allows one resample interval of
        # slack, since the oldest cached row rarely lands exactly on
        # `start`. v2.63.0: the check and the bookkeeping are
        # `window_needs_backfill` / `note_window_fetched`, shared with the
        # target fetch.
        needs_backfill = self.window_needs_backfill(
            table, cached, start_naive, freq,
        )
        full_window_fetch = len(cached) == 0 or needs_backfill
        if full_window_fetch:
            fetch_start = start
            if needs_backfill and len(cached) > 0:
                logger.info(
                    f"{label} cache for {entity_id} starts inside the "
                    f"requested window — fetching the full window once to "
                    f"backfill, then resuming delta fetches."
                )
        else:
            last_cached = cached["ds"].max()
            fetch_start = pd.Timestamp(last_cached)
            if fetch_start.tzinfo is None:
                fetch_start = fetch_start.tz_localize("UTC")
            fetch_start = fetch_start.to_pydatetime()
        try:
            raw = await self.iface.get_history(
                entity_id, fetch_start, end, include_attributes=include_attrs,
            )
        except Exception as e:
            if len(cached) == 0:
                raise
            # v2.54.0: an HA error used to discard the cached rows along with
            # the delta (fetch_history returns an empty series on any
            # exception), so the covariate vanished from the frame and the
            # model was fed 0.0 for it. Serve the cache instead: the stretch
            # HA did not return is masked, imputed and flagged downstream
            # like any other gap. The backfill horizon is not recorded.
            logger.warning(
                f"{label} history fetch failed for {entity_id} ({e}); "
                f"using {len(cached)} cached observations up to "
                f"{cached['ds'].max()}."
            )
            if outcome is not None:
                outcome["complete"] = False
                outcome["reason"] = str(e)
            return cached.sort_values("ds").reset_index(drop=True)
        # Record the horizon only once the fetch has actually returned. HA
        # can time out on a two-year window, and marking the attempt up
        # front would burn the one retry: the flag is monotone (`start`
        # moves forward every cycle), so a single 504 would cap the
        # covariate at its old window permanently.
        if table is not None and full_window_fetch:
            self.note_window_fetched(table, start_naive)
        new_df = normalise_history(raw, attribute_key=attribute_key)
        if (
            not new_df.empty
            and hasattr(new_df["ds"].dtype, "tz")
            and new_df["ds"].dt.tz is not None
        ):
            new_df["ds"] = new_df["ds"].dt.tz_localize(None)
        # v2.63.0: with a warm cache an empty answer is either a quiet
        # sensor or a gone one; only the outcome path tells them apart, so
        # a covariate's requests are unchanged.
        if outcome is not None and len(cached) > 0 and new_df.empty:
            shortfall = await self._empty_answer_shortfall(
                entity_id, cached, label,
            )
            if shortfall is not None:
                outcome["complete"] = False
                outcome["reason"] = shortfall

        # --- Persist new rows + prune the rolling window ---
        if table is not None:
            try:
                if not new_df.empty:
                    await asyncio.to_thread(
                        self.history_db.store_history, table, new_df,
                    )
                oldest = datetime.now(timezone.utc) - timedelta(
                    days=self._retention_days(table),
                )
                await asyncio.to_thread(
                    self.history_db.cleanup, table, oldest,
                )
            except Exception as e:  # pragma: no cover - defensive
                logger.debug(f"{label} cache write failed for {entity_id}: {e}")

        # --- Merge cached + delta ---
        if len(cached) > 0 and not new_df.empty:
            merged = pd.concat(
                [cached, new_df[["ds", "value"]]], ignore_index=True,
            )
            merged = (
                merged.drop_duplicates(subset=["ds"], keep="last")
                .sort_values("ds")
                .reset_index(drop=True)
            )
            return merged
        if len(cached) > 0:
            return cached.sort_values("ds").reset_index(drop=True)
        return new_df

    async def fetch_future(
        self,
        cov_cfg: dict,
        future_index: pd.DatetimeIndex,
    ) -> pd.Series:
        """
        Fetch or generate future covariate values from an HA entity attribute.

        Resolution order:
        1. ``constant_value`` in config — broadcast across the horizon.
        2. The HA attribute named by ``future_attribute`` (default ``forecast``),
           read by ``fetch_future_points``. Two shapes are accepted:
           - list of dicts with a datetime-like key and a value key. The
             datetime key is auto-detected among {datetime, period_start,
             period_end, time, dt}; the value key is taken from
             ``future_value_key`` if set, otherwise auto-detected among
             {value, pv_estimate, state, temperature, cloud_coverage,
             wind_speed, precipitation}.
           - flat dict mapping iso-datetime → value.
        3. NaN fallback when neither path produces aligned data.

        The resulting series is reindexed to ``future_index`` with linear
        interpolation between known points and forward+backward fill at
        the edges so the model never sees NaN inside the supplied horizon.

        v2.57.0: for ``history_source: stored_forecast`` the points read are
        also stored as the covariate's history (``_store_live_forecast``).
        """
        entity_id = cov_cfg.get("entity_id")
        name = cov_cfg.get("name", entity_id)

        if "constant_value" in cov_cfg:
            return pd.Series(
                cov_cfg["constant_value"], index=future_index, name=name,
            )

        parsed = await self.fetch_future_points(cov_cfg)
        if parsed is None or parsed.empty:
            return pd.Series(np.nan, index=future_index, name=name)
        await self._store_live_forecast(cov_cfg, parsed)
        return align_future_points(parsed, future_index, name)

    async def fetch_future_points(self, cov_cfg: dict) -> Optional[pd.Series]:
        """The forecast's own points, as published: indexed by naive UTC,
        sorted, one value per time, with no interpolation or edge fill.
        ``None`` when nothing parseable was read.

        v2.57.0: entries from ``future_extra_entities`` (the same
        ``future_attribute`` on further sensors, e.g. one per day) are merged
        in; the main entity's value wins where both cover a time. Weather
        service types return the whole horizon and take no extra entities.
        """
        entity_id = cov_cfg.get("entity_id")
        attr_name = cov_cfg.get("future_attribute", "forecast")
        value_key = cov_cfg.get("future_value_key")

        # HA 2023.9+ weather entities (Met Office DataHub, OpenWeatherMap,
        # AccuWeather, met.no, etc.) moved the forecast OUT of state
        # attributes and into a separate ``weather.get_forecasts``
        # service call. When the user picks ``future_attribute`` =
        # ``hourly`` / ``daily`` / ``twice_daily`` (the three forecast
        # types the service supports) and the entity is in the weather
        # domain, fetch via the service API instead of the state
        # attribute. Falls through to the legacy attribute path for
        # any other future_attribute (so Solcast's ``detailedForecast``,
        # Forecast.Solar, custom integrations still work unchanged).
        WEATHER_SERVICE_TYPES = {"hourly", "daily", "twice_daily"}
        is_weather_service = (
            isinstance(entity_id, str)
            and entity_id.startswith("weather.")
            and attr_name in WEATHER_SERVICE_TYPES
        )
        if is_weather_service:
            try:
                resp = await self.iface.api_call(
                    "POST",
                    "/api/services/weather/get_forecasts?return_response",
                    json_data={"entity_id": entity_id, "type": attr_name},
                )
            except Exception as e:
                logger.warning(
                    "fetch_future: %s weather.get_forecasts(type=%s) failed: %s",
                    entity_id, attr_name, e,
                )
                return None

            # HA returns ``{service_response: {entity_id: {forecast: [...]}},
            # context: ...}`` — the per-entity forecast array sits two
            # levels deep. Defensive lookup so a schema tweak doesn't
            # crash the resolver.
            service_resp = (resp or {}).get("service_response") or {}
            entity_block = service_resp.get(entity_id) or {}
            forecast_list = entity_block.get("forecast")
            if not forecast_list:
                logger.debug(
                    "fetch_future: %s weather.get_forecasts(type=%s) "
                    "returned no forecast array; returning NaN",
                    entity_id, attr_name,
                )
                return None
            # Same parser as the attribute path — the forecast array
            # is a list[dict] with ``datetime`` + numeric keys, exactly
            # the legacy attribute schema.
            return _points_utc(_parse_forecast_attribute(
                forecast_list, value_key=value_key,
            ))

        parts = []
        for ent in [entity_id] + list(cov_cfg.get("future_extra_entities") or []):
            try:
                attr = await self.iface.get_state(ent, attribute=attr_name)
            except Exception as e:
                logger.warning(
                    "fetch_future: %s attribute fetch failed: %s", ent, e,
                )
                continue
            pts = _points_utc(_parse_forecast_attribute(attr, value_key=value_key))
            if pts is None:
                logger.debug(
                    "fetch_future: %s attribute %r empty / unparseable",
                    ent, attr_name,
                )
                continue
            parts.append(pts)
        if not parts:
            return None
        merged = parts[0]
        for extra in parts[1:]:
            merged = merged.combine_first(extra)
        return merged.sort_index()


def align_future_points(points: pd.Series, future_index: pd.DatetimeIndex,
                        name: Optional[str] = None) -> pd.Series:
    """A forecast's own points (naive UTC, from ``fetch_future_points``)
    resolved onto ``future_index``: linear in time between points, the edge
    values held beyond them, so the model never sees NaN inside the horizon.
    """
    parsed = points.copy()
    # Align timezone of the points to the requested future_index so reindex
    # doesn't drop everything.
    if future_index.tz is not None:
        parsed.index = parsed.index.tz_localize('UTC').tz_convert(future_index.tz)

    # Interpolate to the request grid: union, interpolate, then reindex.
    union = parsed.index.union(future_index).sort_values()
    on_union = parsed.reindex(union).interpolate(method='time', limit_direction='both')
    aligned = on_union.reindex(future_index).ffill().bfill()
    aligned.name = name
    return aligned


def _points_utc(parsed: Optional[pd.Series]) -> Optional[pd.Series]:
    """A parsed forecast on a naive-UTC index (naive input is taken as UTC),
    sorted, NaN dropped, the first value kept for a repeated time. ``None``
    when nothing is left."""
    if parsed is None or parsed.empty:
        return None
    idx = pd.DatetimeIndex(parsed.index)
    if idx.tz is not None:
        idx = idx.tz_convert('UTC').tz_localize(None)
    s = pd.Series(pd.to_numeric(parsed.values, errors='coerce'), index=idx,
                  dtype='float64').dropna()
    s = s[~s.index.duplicated(keep='first')].sort_index()
    return s if not s.empty else None


def _parse_forecast_attribute(
    attr: Any, value_key: Optional[str] = None,
) -> Optional[pd.Series]:
    """Best-effort parse of a Home Assistant 'forecast'-style attribute.

    Returns a datetime-indexed Series of floats, or None if the shape is
    not understood. Two layouts are supported:

    - ``list[dict]`` with a datetime-ish key and at least one numeric value
      key (Met.no weather forecast, Solcast detailedForecast, ...).
    - ``dict[str, float]`` mapping ISO datetimes to floats
      (Forecast.Solar's detailedForecast).
    """
    DT_KEYS = ('datetime', 'period_start', 'period_end', 'time', 'dt', 'start')
    VAL_KEYS = (
        'value', 'pv_estimate', 'state',
        'temperature', 'cloud_coverage', 'cloud_cover',
        'wind_speed', 'precipitation', 'humidity',
    )

    if isinstance(attr, dict):
        rows = []
        for k, v in attr.items():
            try:
                ts = pd.to_datetime(k)
                val = float(v)
            except (TypeError, ValueError):
                continue
            rows.append((ts, val))
        if not rows:
            return None
        rows.sort(key=lambda r: r[0])
        idx = pd.DatetimeIndex([r[0] for r in rows])
        return pd.Series([r[1] for r in rows], index=idx, dtype='float64')

    if isinstance(attr, list) and attr and isinstance(attr[0], dict):
        sample = attr[0]
        dt_key = next((k for k in DT_KEYS if k in sample), None)
        if dt_key is None:
            return None
        if value_key is not None and value_key in sample:
            vkey = value_key
        else:
            vkey = next((k for k in VAL_KEYS if k in sample), None)
        if vkey is None:
            return None
        rows = []
        for entry in attr:
            try:
                ts = pd.to_datetime(entry[dt_key])
                val = float(entry[vkey])
            except (KeyError, TypeError, ValueError):
                continue
            rows.append((ts, val))
        if not rows:
            return None
        rows.sort(key=lambda r: r[0])
        idx = pd.DatetimeIndex([r[0] for r in rows])
        return pd.Series([r[1] for r in rows], index=idx, dtype='float64')

    return None
