"""
Unified preprocessing pipeline for ML Forecast Lab.

Consolidates cumulative-to-interval conversion, resampling, outlier handling,
and transformations into a single coherent set of functions.
"""

import logging
from dataclasses import dataclass, field
from typing import Any, List, Literal, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class LoadSubtractError(ValueError):
    """Raised when load-subtract fails a fail-fast robustness check.

    The message includes the offending entity_id, the observed violation
    rate, and the threshold that was exceeded — enough to diagnose a unit
    mismatch or a double-counted signal without re-running training.
    """


# A reading below this fraction of the previous one is a counter restart
# (daily reset, meter swap, device reboot); a smaller drop is a measurement
# dip. Same threshold as HA's total_increasing reset detection and as
# HistoryDB._COUNTER_RESTART_RATIO, which the analytics' increments use.
COUNTER_RESTART_RATIO = 0.9

# v2.55.0: the default increment cap is a rate, not a size. The cap on a
# reading is RATE_CAP_MULTIPLE × the RATE_CAP_QUANTILE of the counter's
# observed rates (rise ÷ time since the previous reading) × that reading's
# own time since the previous reading — never below the median rise, so a
# counter's resolution step always passes. A glitch recovery runs at
# hundreds or thousands of times the normal rate and is still caught, as
# long as glitches are kept out of the rate estimate (see cumulative_to_interval).
RATE_CAP_QUANTILE = 0.99
RATE_CAP_MULTIPLE = 2.0
# Fewer measured rates than this and the counter's typical rate is unknown;
# the cap falls back to the 95th percentile of rises (the pre-v2.55.0 rule).
RATE_CAP_MIN_SAMPLES = 20

# v2.55.0: a drop below COUNTER_RESTART_RATIO that lands no lower than
# GLITCH_MIN_RATIO of the previous reading, stays within GLITCH_HOLD_FRACTION
# of the drop above where it landed, and is followed by a reading back at or
# above the previous one within GLITCH_RECOVERY_MINUTES is a glitch (a sensor
# reporting a stale value after a dropout), not a restart. Genuine restarts —
# daily resets, device reboots, meter swaps — go to or near zero.
GLITCH_MIN_RATIO = 0.5
GLITCH_HOLD_FRACTION = 0.25
GLITCH_RECOVERY_MINUTES = 60


def _hold_glitches(series: pd.Series) -> Tuple[pd.Series, int]:
    """Replace the readings of each glitch with the reading before it.

    v2.55.0: a daily energy counter whose integration dropped out came back
    three times in 20 minutes at a stale value 12-30 % below its last
    reading, then jumped straight back. Each drop passed for a restart, so the stale value was
    scored as use and the climb back to the real reading was counted a second
    time — 12 kWh too much that day. Holding the previous reading through the
    glitch scores it as no use, and the reading that comes back is measured
    from where the counter was. Returns (series, number of glitches held).
    """
    values = series.to_numpy(dtype="float64", copy=True)
    times = series.index.asi8
    window = int(pd.Timedelta(minutes=GLITCH_RECOVERY_MINUTES).value)
    n = len(values)
    held = 0
    # Only drops into the glitch band are candidates, so the per-reading
    # work is vectorised and the scan below visits a handful of rows. A held
    # span ends at a reading back at or above the one before the drop, which
    # is never itself a candidate, so later candidates see unchanged values.
    with np.errstate(invalid="ignore"):
        candidates = np.flatnonzero(
            (values[1:] >= GLITCH_MIN_RATIO * values[:-1])
            & (values[1:] < COUNTER_RESTART_RATIO * values[:-1])
        ) + 1
    resume = 0
    for i in candidates:
        if i < resume:
            continue
        prev, low = values[i - 1], values[i]
        ceiling = low + GLITCH_HOLD_FRACTION * (prev - low)
        j = i + 1
        while (j < n and times[j] - times[i] <= window
               and values[j] < prev and values[j] <= ceiling):
            j += 1
        if j < n and times[j] - times[i] <= window and values[j] >= prev:
            values[i:j] = prev
            held += 1
            resume = j
    if not held:
        return series, 0
    return pd.Series(values, index=series.index, name=series.name), held


def _rate_based_cap(
    rises: pd.Series, elapsed_hours: pd.Series, eligible: pd.Series,
    interval_hours: float,
) -> Tuple[pd.Series, float]:
    """Per-reading increment cap from the counter's own rate of use.

    v2.55.0: the default cap was the 95th percentile of rises, a fixed size.
    By construction it cut the largest 5% of real rises — wherever a slow or
    irregular update cadence let a large genuine rise build up between two
    readings, and on change-only counters whose use comes in bursts — so
    labels undercounted the busiest periods. A rate scales with the time a
    rise took, so a long gap between readings admits a proportionally
    larger rise.

    Returns (cap per reading, the most the counter can plausibly rise over
    one grid interval). The second bounds how far a dip may fall before it
    is a re-baseline rather than measurement noise.
    """
    ok = eligible & (rises > 0) & (elapsed_hours > 0)
    if int(ok.sum()) < RATE_CAP_MIN_SAMPLES:
        positive = rises[rises > 0]
        size = float(positive.quantile(0.95)) if len(positive) else 1.0
        if not len(positive):
            logger.warning(
                'No positive differences found; using default max_increment=1.0'
            )
        return pd.Series(size, index=rises.index), size
    rates = rises[ok] / elapsed_hours[ok]
    rate_cap = RATE_CAP_MULTIPLE * float(rates.quantile(RATE_CAP_QUANTILE))
    floor = float(rises[ok].median())
    logger.debug(
        f'Increment cap: {rate_cap:.3g} per hour × elapsed time, '
        f'floor {floor:.3g}'
    )
    cap = (elapsed_hours.fillna(0.0) * rate_cap).clip(lower=floor)
    return cap, max(rate_cap * interval_hours, floor)


def _undone_drops(series: pd.Series) -> np.ndarray:
    """Readings of a drop that the counter undoes at its next rise.

    v2.55.0: a lifetime counter that briefly reads 0 or a stale low value
    (a device reboot, a template sensor whose source is unavailable) and
    then returns to its old level did not restart: a counter that restarts
    never climbs back to near its old total in one reading. The readings
    from the drop up to that return are marked; the first rise after the
    drop must reach COUNTER_RESTART_RATIO of the reading before it. A
    return to exactly the reading before the drop is marked too: it carries
    no use, and keeping its later timestamp would make the next rise look
    faster than it was.
    """
    values = series.to_numpy(dtype='float64')
    n = len(values)
    mask = np.zeros(n, dtype=bool)
    drops = np.flatnonzero(values[1:] < COUNTER_RESTART_RATIO * values[:-1]) + 1
    for r in drops:
        if mask[r]:
            continue
        j = r + 1
        while j < n and values[j] <= values[r]:
            j += 1
        if j < n and values[j] >= COUNTER_RESTART_RATIO * values[r - 1]:
            mask[r:j] = True
            mask[j] = values[j] == values[r - 1]
    return mask


def _score_from_accepted_level(
    values: Sequence[float],
    restarts: Sequence[bool],
    exempt: Sequence[bool],
    cap: Sequence[float],
    dip_limit: float,
) -> list:
    """Per-reading use, measuring each rise from the level already scored.

    v2.55.0: a rise scores its excess over the highest reading since the
    restart, so a dip and its recovery net to nothing. A capped reading,
    though, left its raw value as that high: after a spike that came back
    down, or a small permanent step down, every later reading scored 0
    until the counter passed the old high — days or weeks of zero labels on
    a lifetime counter. Here the high a dip is measured against is the
    level scored so far (the raw high less the capped-off excess), and a
    dip deeper than ``dip_limit`` re-baselines the counter instead of
    absorbing its later use. A re-baseline is provisional: a later rise
    that jumps back by about the dip's depth (a stale reading, then the
    real one) scores only what it rose beyond that depth, so a gap row's
    exemption from the cap can't let the dip's depth through as use.
    Without capped readings or deep dips this is exactly the running-high
    rule.
    """
    out = [0.0] * len(values)
    high = values[0]
    excess = 0.0
    rebased = 0.0   # depth of the deep dips not yet known to be permanent
    for i in range(1, len(values)):
        v = values[i]
        if restarts[i]:
            out[i] = v if exempt[i] else min(v, cap[i])
            high, excess, rebased = v, 0.0, 0.0
        elif v > high:
            rise = v - high
            if rebased and rise >= rebased - dip_limit:
                rise, rebased = max(rise - rebased, 0.0), 0.0
            scored = rise if exempt[i] or rise <= cap[i] else cap[i]
            out[i] = scored
            excess += rise - scored
            high = v
        elif v < high:
            accepted = high - excess
            if v >= accepted:
                high = v
            elif accepted - v > dip_limit:
                rebased += accepted - v
                high = v
            else:
                high = accepted
            excess = 0.0
    return out


def cumulative_to_interval(
    series: pd.Series,
    interval_minutes: int,
    reset_daily: bool = False,
    max_increment: Optional[float] = None,
    method: str = 'diff',
) -> pd.Series:
    """
    Convert cumulative sensor readings to interval values.

    Handles both daily-reset and non-daily cumulative sensors with intelligent
    gap filling, negative difference handling, and spike capping.

    Parameters
    ----------
    series : pd.Series
        Cumulative sensor values with DatetimeIndex.
    interval_minutes : int
        Expected sampling interval in minutes.
    reset_daily : bool, default False
        If True, sensor resets daily (e.g. 'today' energy meters).
    max_increment : float, optional
        Maximum allowed increment per reading; larger values indicate
        anomalies or resets. If None (v2.55.0), the cap is a rate: twice the
        99th percentile of the counter's rate of rise, times the reading's
        time since the previous reading, never below the median rise
        (``_rate_based_cap``).
    method : str, default 'diff'
        Conversion method; currently only 'diff' is supported.

    Returns
    -------
    pd.Series
        Interval values (non-negative) with same index as input.

    Notes
    -----
    The function:
    1. Holds glitches — a stale reading after a dropout that comes straight
       back — at the reading before them (``_hold_glitches``)
    2. Ignores a lifetime counter's drop that the next rise undoes (a
       glitch), then detects restarts (a drop below
       ``COUNTER_RESTART_RATIO`` of the previous reading, or with
       ``reset_daily`` any drop across UTC midnight); a smaller dip is not
       use, and use resumes once the counter passes the level already
       scored, unless the dip is deeper than an interval's plausible use
       (a re-baseline)
    3. Keeps the full rise across a multi-interval gap
    4. Caps spikes exceeding the increment cap (gap rows exempt)
    5. Preserves timezone information if present

    Examples
    --------
    >>> import pandas as pd
    >>> idx = pd.date_range('2024-01-01', periods=10, freq='30min')
    >>> cumul = pd.Series([100, 102, 105, 108, 110, 112, 115, 118, 120, 122],
    ...                    index=idx)
    >>> result = cumulative_to_interval(cumul, interval_minutes=30)
    """
    if not isinstance(series, pd.Series):
        raise TypeError('series must be a pandas Series')
    if not isinstance(series.index, pd.DatetimeIndex):
        raise TypeError('series must have DatetimeIndex')
    if interval_minutes < 1:
        raise ValueError(f'interval_minutes must be >= 1, got {interval_minutes}')

    series = series.copy()
    series = series.dropna()

    if len(series) < 2:
        logger.warning('Series has fewer than 2 values; returning zeros')
        return pd.Series(
            np.zeros(len(series)), index=series.index, dtype='float64'
        )

    # v2.55.0: a stale reading part-way below the last one that comes
    # straight back is held at the reading before it, on any counter. Drops
    # to near zero are never held, so daily resets are untouched.
    series, n_glitches = _hold_glitches(series)
    if n_glitches:
        logger.info(
            'cumulative_to_interval: %d brief drop(s) that came straight back '
            'treated as glitches, not restarts', n_glitches,
        )

    # v2.55.0: a lifetime counter's momentary drop that it then undoes is a
    # glitch, not a restart. Its readings are dropped, so the return scores
    # only the use since the last good reading instead of the whole counter
    # (which also kept the glitch's rate out of the default cap's estimate).
    # Daily counters are left as they are: one reading after the midnight
    # reset can genuinely carry most of a day's use.
    if not reset_daily:
        glitch = _undone_drops(series)
        if glitch.any():
            logger.debug(
                f'Ignoring {int(glitch.sum())} reading(s) of a drop the '
                f'counter undid'
            )
            # Positional, so repeated timestamps can't misalign the result.
            out = np.zeros(len(series), dtype='float64')
            out[~glitch] = cumulative_to_interval(
                series[~glitch], interval_minutes, reset_daily=reset_daily,
                max_increment=max_increment, method=method,
            ).to_numpy()
            return pd.Series(out, index=series.index)

    # Calculate raw differences
    diffs = series.diff()

    # Detect restarts. v2.55.0: a restart is a drop below
    # COUNTER_RESTART_RATIO of the previous reading (daily reset, meter swap,
    # device reboot), the rule the analytics' increment actuals and HA's
    # total_increasing use. Every drop used to count as a restart, so a
    # counter dipping 12.3 → 12.2 scored its whole reading as one
    # interval's use, cut back only by the spike cap.
    resets = series < COUNTER_RESTART_RATIO * series.shift(1)
    if reset_daily:
        # A daily counter that read little the day before can restart without
        # dropping below COUNTER_RESTART_RATIO, so any drop across midnight
        # is a restart too. v2.55.0: only a drop. A small rise across UTC
        # midnight also used to count, but a counter that resets at local
        # midnight has already restarted by then whenever local time is
        # ahead of UTC (summer time in Europe), so each day the use between
        # local and UTC midnight was scored twice.
        current_dates = series.index.normalize()
        previous_dates = pd.Series(current_dates, index=series.index).shift(1)
        midnight_crosses = current_dates != previous_dates
        resets = resets | (midnight_crosses & (diffs < 0))

    # v2.55.0: between restarts, a reading's use is its rise above the
    # highest reading since the restart. A dip and its recovery then net to
    # nothing, instead of the dip scoring zero and the recovery scoring the
    # rise again. On a counter that never dips this equals the plain
    # difference.
    segment = resets.cumsum()
    previous_high = series.groupby(segment).cummax().groupby(segment).shift(1)
    diffs_adj = (series - previous_high).clip(lower=0.0)
    diffs_adj[resets] = series[resets]

    # Identify rows where the time gap exceeds one interval. These hold the
    # cumulative delta over multiple intervals — the per-row spike cap and
    # the gap-scale division below would silently distort them. Multi-
    # interval gaps are dropped to NaN downstream so resample_to_grid sees
    # them as missing rather than as either a fake spike or an under-
    # reported single bucket.
    time_diffs = series.index.to_series().diff().dt.total_seconds() / 60.0
    gap_scale = time_diffs / interval_minutes
    multi_interval_gap = gap_scale > 1.5

    # Cap spikes — but skip gap rows so a legitimate 4 h outage carrying
    # several intervals' worth of energy isn't clamped to max_increment.
    if max_increment is not None:
        cap = pd.Series(float(max_increment), index=series.index)
        dip_limit = float(max_increment)
    else:
        # v2.55.0: the rate estimate leaves out the first rise after a
        # restart and any rise the next reading takes back — a glitch's
        # recovery or spike. With them in, a few glitches on a sparse
        # counter set the 99th percentile themselves and were let through.
        rises = (diffs_adj > 0) & ~resets
        first_rise = rises & (segment > 0) & (rises.groupby(segment).cumsum() == 1)
        taken_back = series.shift(-1) < series
        cap, dip_limit = _rate_based_cap(
            diffs_adj, time_diffs / 60.0,
            ~resets & ~multi_interval_gap & ~first_rise & ~taken_back,
            interval_minutes / 60.0,
        )
    spike_mask = (diffs_adj > cap) & ~multi_interval_gap
    if spike_mask.any():
        logger.debug(f'Found {spike_mask.sum()} spike(s) exceeding the increment cap')
    # v2.55.0: a dip after a capped reading, or one deeper than a grid
    # interval's plausible use, is measured from the level scored so far
    # (_score_from_accepted_level); otherwise the running-high rule above
    # already holds and the vectorised result stands.
    dips = (series < previous_high) & ~resets
    deep_dips = dips & ((previous_high - series) > dip_limit)
    if dips.any() and (spike_mask.any() or deep_dips.any()):
        diffs_adj = pd.Series(
            _score_from_accepted_level(
                series.tolist(), resets.tolist(),
                multi_interval_gap.tolist(), cap.tolist(), dip_limit,
            ),
            index=series.index,
        )
    elif spike_mask.any():
        diffs_adj[spike_mask] = cap[spike_mask]

    # Restarts score the reading itself, which is never negative for an
    # energy or demand counter; guard anyway.
    diffs_adj[diffs_adj < 0] = 0

    # Multi-interval gaps — for a CUMULATIVE source, the value rising across
    # a gap is REAL demand that accumulated while the recorder logged no
    # rows. HA's recorder uses minimal_response (stores only state CHANGES),
    # so quiet periods — overnight, between hot-water draw-offs — leave gaps
    # with no rows; the draw-off that ends a quiet period then spans >1.5
    # intervals. The previous behaviour DROPPED that delta to NaN, and the
    # downstream sum-resample counts NaN as 0 — silently discarding the
    # demand and undercounting the daily total. For a daily-reset counter
    # like ``sensor.x_demand_today`` the post-quiet draw (e.g. the morning
    # shower after the overnight reset) carries much of the day, so dropping
    # it roughly halved the total.
    #
    # We now KEEP the full delta, attributed to the row where the change was
    # recorded — i.e. when the draw actually happened. That preserves the
    # daily total exactly, and is a better attribution than spreading it
    # across the quiet period, when no demand occurred. A genuine multi-hour
    # recorder OUTAGE puts the whole gap's demand in one bucket; the
    # downstream outlier clip handles any pathological spike. The
    # ``multi_interval_gap`` mask is still used above to EXEMPT these rows
    # from the per-row spike cap so a legitimate large draw isn't clamped to
    # ``max_increment``.
    if multi_interval_gap.any():
        logger.info(
            'cumulative_to_interval: %d row(s) span >1.5 intervals; '
            'keeping the accumulated delta (real demand recorded after a '
            'quiet period) so the daily total is preserved.',
            int(multi_interval_gap.sum()),
        )

    # Ensure no NaNs at start (no diff for the first observation)
    diffs_adj.iloc[0] = 0

    return diffs_adj.astype('float64')


# v2.63.0: a daily counter (source_is_cumulative + reset_daily) that has
# held a nonzero reading past local midnight is stuck, not quiet, but only if
# its own history shows that no change after midnight cannot be explained by
# no use. Two conditions, both on the recorder's own rows:
# - Activity: the counter changes throughout the day. Over the complete local
#   days in the window that hold at least one change, the share of local
#   clock hours holding a change (a reading that differs from the one before;
#   same-value rewrites are not changes) has a median of at least
#   DAILY_RESET_ACTIVE_HOURS_SHARE, over at least DAILY_RESET_MIN_MIDNIGHTS
#   such days. A counter that changes only with use (hot water, EV, boiler)
#   never passes, whichever way it reports its reset and whichever midnight
#   it resets at, so it keeps the carried zero use. A day with no change at
#   all is left out: it is an outage or a day of no use, and says nothing
#   about how the counter reports when it is alive (counted in, a long
#   outage would hide itself).
# - Punctuality: a midnight is "on time" when the counter changed (reset or
#   rose) within DAILY_RESET_ON_TIME_MINUTES of it (or one grid interval, if
#   longer); at least DAILY_RESET_MIN_MIDNIGHTS midnights are judged and
#   DAILY_RESET_ON_TIME_SHARE of them are on time. v2.63.0 final review: a
#   midnight is judged only when the counter also changed within that limit
#   before it, so an outage or idle stretch that began earlier is no
#   evidence either way (a long outage does not hide itself by making the
#   counter look lazy, and repeated overnight outages do not switch the
#   check off), and a reset to about zero within the limit before it (a
#   device clock running fast) is that midnight's reset, on time. Late
#   midnights that end at the same change are counted once.
# Fixed constants, not config knobs.
DAILY_RESET_ON_TIME_MINUTES = 60
DAILY_RESET_MIN_MIDNIGHTS = 3
DAILY_RESET_ON_TIME_SHARE = 0.8
DAILY_RESET_ACTIVE_HOURS_SHARE = 0.9
# A reading this close to zero needs no reset, so holding it is fine.
_STUCK_ZERO_TOL = 1e-9


@dataclass
class StuckCounterReport:
    """What ``find_stuck_daily_counter`` found.

    ``active_hours_share`` is the median, over ``active_days`` complete local
    days holding at least one change, of the share of the day's local clock
    hours holding a change (None with no such day). ``latency`` is how soon
    after local midnight the counter normally changes, or None when it is
    not shown to change throughout the day and promptly after midnight (too
    few days or midnights, too few active hours, or too many late
    midnights); then ``spans`` is empty. ``spans`` are ``(start, end)`` in
    naive UTC, merged: ``start`` is the reading at which the counter last
    changed before the stall, ``end`` the reading that ended it (None: still
    stuck at ``now``). ``open_since`` / ``held_value`` / ``open_midnight``
    describe that open span, if any: when the counter last changed, the
    reading it holds, and the first local midnight it missed.
    """

    latency: Optional[pd.Timedelta] = None
    spans: List[Tuple[pd.Timestamp, Optional[pd.Timestamp]]] = field(default_factory=list)
    judged: int = 0
    on_time: int = 0
    open_since: Optional[pd.Timestamp] = None
    held_value: Optional[float] = None
    open_midnight: Optional[pd.Timestamp] = None
    active_hours_share: Optional[float] = None
    active_days: int = 0


def _same_reading(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-9 * max(1.0, abs(b))


def _local_midnights_utc(first: pd.Timestamp, last: pd.Timestamp, tz) -> pd.DatetimeIndex:
    """The first instant of every local calendar day in ``(first, last]``,
    as naive UTC. A midnight that does not exist (clocks go forward at
    00:00) is the first instant of that date; an ambiguous one is the
    earlier of the two."""
    lo = first.tz_localize("UTC").tz_convert(tz).date()
    hi = last.tz_localize("UTC").tz_convert(tz).date()
    days = pd.date_range(lo, hi, freq="D")
    out = []
    for d in days:
        m = pd.Timestamp(d).tz_localize(
            tz, nonexistent="shift_forward", ambiguous=True,
        ).tz_convert("UTC").tz_localize(None)
        if first < m <= last:
            out.append(m)
    return pd.DatetimeIndex(out)


def _active_hour_shares(change_times: np.ndarray, midnights: pd.DatetimeIndex,
                        tz) -> List[float]:
    """Per complete local day (between consecutive ``midnights``) holding at
    least one change, the share of its local clock hours holding a change.

    v2.63.0. Hours are real local clock hours: a change's hour is the UTC
    instant its local wall-clock hour started, so the repeated hour of an
    autumn clock change counts twice and a day has 23, 24 or 25 of them.
    """
    if len(change_times) == 0 or len(midnights) < 2:
        return []
    utc = pd.DatetimeIndex(change_times)
    wall = utc.tz_localize("UTC").tz_convert(tz).tz_localize(None)
    offset = wall - utc
    hours = np.unique((wall.floor("h") - offset).to_numpy())
    m = midnights.to_numpy()
    lo = np.searchsorted(hours, m[:-1], side="left")
    hi = np.searchsorted(hours, m[1:], side="left")
    n_hours = np.maximum(
        np.rint((m[1:] - m[:-1]) / np.timedelta64(1, "h")), 1.0)
    counts = hi - lo
    keep = counts > 0
    return [float(x) for x in np.minimum(counts[keep] / n_hours[keep], 1.0)]


def find_stuck_daily_counter(
    ds,
    values,
    tz,
    interval_minutes: int,
    now,
    live_value: Optional[float] = None,
) -> StuckCounterReport:
    """Spans in which a daily-reset counter was stuck rather than quiet.

    v2.63.0. HA records a state only when it changes, so a counter that logs
    nothing for hours is normally just idle, and the fetch path carries its
    last reading forward. A ``reset_daily`` counter holding a nonzero
    reading past local midnight is different when the counter changes
    throughout the day and normally soon after midnight: then no change
    cannot be explained by no use, so it has stopped reporting, and the
    readings it held are not zero use. A counter that changes only with use
    (hot-water, EV and boiler meters, however they report their reset) fails
    the activity condition, so nothing is returned for it.

    ``ds`` are the recorder's reading times as naive UTC (the carry-forward
    synthetics must not be included), ``values`` the readings, ``tz`` the
    local zone whose midnight is judged, ``now`` naive UTC. ``live_value``
    is HA's current state when the caller read it: if it differs from the
    held reading, the counter has moved and the recorder has not caught up,
    so the current stretch is not reported as stuck.

    Activity: see ``DAILY_RESET_ACTIVE_HOURS_SHARE``. Punctuality: for each
    local midnight M after the first reading, with v0 the last reading
    before M and L the on-time limit, its change is the first reading at or
    after M that differs from v0. M is judged only when the counter changed
    within L before M (v2.63.0 final review), and is then on time when its
    change came within L after M; late midnights sharing one change count
    as one. A counter at zero (|v0| <= 1e-9) is skipped, unless it dropped
    to zero within L before M: that is M's reset recorded early, judged on
    time with a delay of 0. Given an active, punctual counter, with
    ``latency`` the latest on-time delay, every M with a nonzero v0 (judged
    or not) is missed when there is no change by M + latency + one
    interval. Its span runs from the first reading of the run holding v0
    (when the counter last changed, so the stall's hours before midnight
    are in it) to the change, or is open when there is none yet (and
    ``now`` is past that deadline).
    """
    report = StuckCounterReport()
    ts = pd.to_datetime(pd.Series(ds)).reset_index(drop=True)
    if getattr(ts.dt, "tz", None) is not None:
        ts = ts.dt.tz_convert("UTC").dt.tz_localize(None)
    vals = pd.to_numeric(pd.Series(values), errors="coerce").reset_index(drop=True)
    keep = ts.notna() & vals.notna()
    order = np.argsort(ts[keep].to_numpy(), kind="stable")
    t = ts[keep].to_numpy()[order]
    v = vals[keep].to_numpy(dtype="float64")[order]
    if len(t) < 2:
        return report
    now_ts = pd.Timestamp(now)
    if now_ts.tzinfo is not None:
        now_ts = now_ts.tz_convert("UTC").tz_localize(None)
    step = pd.Timedelta(minutes=int(interval_minutes))

    # Run-length bookkeeping: change_at holds every index whose reading
    # differs from the one before it, so the first change after row i is
    # change_at[searchsorted(change_at, i, 'right')] and the run holding
    # row i starts at the change before that one (or at row 0).
    diff = np.abs(np.diff(v)) > 1e-9 * np.maximum(1.0, np.abs(v[:-1]))
    change_at = np.flatnonzero(diff) + 1

    midnights = _local_midnights_utc(pd.Timestamp(t[0]), now_ts, tz)
    shares = _active_hour_shares(t[change_at], midnights, tz)
    report.active_days = len(shares)
    if shares:
        report.active_hours_share = float(np.median(shares))

    limit = max(pd.Timedelta(minutes=DAILY_RESET_ON_TIME_MINUTES), step)
    # (M, v0, start of the run holding v0, change time or None, judged):
    # every midnight with a nonzero v0 is checked for a miss; ``judged``
    # says whether it also counts for punctuality.
    rows = []
    early = 0  # midnights whose reset came within the limit before them
    for m in midnights:
        k = int(np.searchsorted(t, m.to_datetime64(), side="left"))
        if k == 0:
            continue
        v0 = float(v[k - 1])
        c = int(np.searchsorted(change_at, k - 1, side="right"))
        # v2.63.0 final review: judged only when the counter changed within
        # the on-time limit before M. A counter already quiet then was in an
        # outage or idle, which says nothing about how it reports its reset;
        # counted, three overnight outages in a 14-day window switched the
        # check off.
        last_change = t[change_at[c - 1]] if c > 0 else None
        active = last_change is not None and (
            m - pd.Timestamp(last_change) <= limit)
        if abs(v0) <= _STUCK_ZERO_TOL:
            # v2.63.0 final review: a drop to about zero within the limit
            # before M is that midnight's reset recorded early (a device
            # clock running fast), judged and on time; skipping it skipped
            # every midnight of such a counter. Holding 0 across M with no
            # such drop is the idle case and is still skipped.
            if active and float(v[change_at[c - 1] - 1]) > _STUCK_ZERO_TOL:
                early += 1
            continue
        change = pd.Timestamp(t[change_at[c]]) if c < len(change_at) else None
        run_start = pd.Timestamp(last_change if c > 0 else t[0])
        rows.append((m, v0, run_start, change, active))

    on_time = [ch - m for m, _, _, ch, j in rows
               if j and ch is not None and ch - m <= limit]
    on_time += [pd.Timedelta(0)] * early
    late = {ch for m, _, _, ch, j in rows if j and ch is not None and ch - m > limit}
    judged = len(on_time) + len(late)
    report.judged, report.on_time = judged, len(on_time)
    if (report.active_days < DAILY_RESET_MIN_MIDNIGHTS
            or report.active_hours_share < DAILY_RESET_ACTIVE_HOURS_SHARE):
        return report
    if (judged < DAILY_RESET_MIN_MIDNIGHTS
            or len(on_time) < DAILY_RESET_ON_TIME_SHARE * judged):
        return report
    report.latency = max(on_time)

    spans = []
    for m, v0, run_start, change, _ in rows:
        deadline = m + report.latency + step
        if change is not None:
            if change > deadline:
                spans.append((run_start, change, v0, m))
        elif now_ts > deadline and (
                live_value is None or _same_reading(float(live_value), v0)):
            spans.append((run_start, None, v0, m))

    merged: list = []
    for start, end, v0, m in sorted(spans, key=lambda x: (x[0], x[3])):
        if merged:
            p_start, p_end, p_v0, p_m = merged[-1]
            if p_end is None or start < p_end:
                new_end = None if (p_end is None or end is None) else max(p_end, end)
                merged[-1] = (p_start, new_end, p_v0, p_m)
                continue
        merged.append((start, end, v0, m))
    report.spans = [(s0, e0) for s0, e0, _, _ in merged]
    for s0, e0, v0, m in merged:
        if e0 is None:
            report.open_since, report.held_value = s0, v0
            report.open_midnight = m
    return report


def mask_stuck_spans(
    series: pd.Series,
    spans: Sequence[Tuple[pd.Timestamp, Optional[pd.Timestamp]]],
    freq: str,
) -> Tuple[pd.Series, List[int]]:
    """Set the grid bins inside each stuck span to NaN (unmeasured).

    v2.63.0. ``series`` is the resampled grid of interval use, each bin
    ``[b, b + freq)`` holding the readings recorded in it (left-closed, as
    ``resample_to_grid``; a reading exactly on a boundary is in the bin it
    starts). For a span ``(start, end)`` the bin holding ``start`` (the
    counter's last change before the stall) keeps its value, and every bin
    after it is masked up to and including the bin holding ``end``: that
    recovery reading carries the stall's use as one interval's, so it is not
    a measured label either. The bin after it is kept. An open span masks
    every bin after the one holding ``start``. Returns the series and the
    bins masked per span.
    """
    if not spans or series.empty:
        return series, [0 for _ in spans]
    out = series.copy()
    idx = out.index
    pos = np.arange(len(idx))
    counts = []
    for start, end in spans:
        # Position of the bin holding a reading: the last bin start <= it.
        first = int(idx.searchsorted(pd.Timestamp(start), side="right")) - 1
        mask = pos > first
        if end is not None:
            last = int(idx.searchsorted(pd.Timestamp(end), side="right")) - 1
            mask &= pos <= last
        counts.append(int(mask.sum()))
        out[mask] = np.nan
    return out, counts


# v2.64.0: an interval has a value when the sensor's state is known for at
# least this share of it. Below that the interval is a gap: the mean of a
# few seconds before a sensor went quiet is not the mean of the half-hour.
MIN_KNOWN_FRACTION = 0.5


def held_state_mean(
    series: pd.Series,
    freq: str,
    max_empty_bins: Optional[int] = None,
    hold_through_unknown: bool = False,
    min_known_fraction: float = MIN_KNOWN_FRACTION,
    origin: str = 'start_day',
) -> pd.Series:
    """
    Time average of a sensor's state over each grid interval (v2.64.0).

    Home Assistant records a sensor when its value changes, and the value
    holds until the next record. The mean of an interval is therefore the
    average of that step function over time, which is also how Home
    Assistant's own statistics define it. The plain mean of the recorded
    rows is that only for a sensor that records at an even rate: a load
    that reports every few seconds while running and once when it stops
    was labelled near its running power, and an interval with no record
    in it, during which the sensor held one value, had no mean at all.

    Parameters
    ----------
    series : pd.Series
        Recorded states on a DatetimeIndex. A NaN row is a record of the
        sensor having no value (``unavailable``, ``unknown``): the state
        is unknown from that row to the next.
    max_empty_bins : int, optional
        A silence that leaves more than this many whole intervals without
        a record is not taken as the value holding: from the record before
        it to the record after it the state is unknown. ``None`` trusts
        every silence.
    hold_through_unknown : bool
        Carry the last numeric value through ``unavailable`` rows too (the
        ``ffill`` gap handling).
    min_known_fraction : float
        Share of an interval the state must be known for. Intervals below
        it are NaN.
    origin : str
        Passed to ``resample``. ``'start_day'`` is the grid the pipeline
        has always used; ``'epoch'`` is the one the accuracy queries bin
        forecast targets on.

    Returns
    -------
    pd.Series
        One value per interval from the first record's interval to the
        last record's, NaN where the state was not known for long enough.
        An interval over which one value held is that value exactly.
    """
    s = series[~series.index.duplicated(keep='last')].sort_index()
    if len(s) == 0 or not s.notna().any():
        return pd.Series([], dtype='float64', index=pd.DatetimeIndex([]))
    grid = s.resample(freq, origin=origin).size().index
    step_ns = int(pd.Timedelta(freq).value)
    edges = np.append(grid.asi8, grid.asi8[-1] + step_ns)
    t = s.index.asi8
    v = s.to_numpy(dtype='float64')
    if hold_through_unknown:
        v = pd.Series(v).ffill().to_numpy()
    known = np.isfinite(v)
    if max_empty_bins is not None:
        row_bin = np.searchsorted(edges, t, side='right') - 1
        # The last record holds to the end of its own interval.
        next_bin = np.append(row_bin[1:], row_bin[-1])
        known &= (next_bin - row_bin - 1) <= int(max_empty_bins)

    # Every stretch between two neighbouring cuts lies in one interval and
    # under one record.
    cuts = np.union1d(t, edges)
    cuts = cuts[(cuts >= edges[0]) & (cuts <= edges[-1])]
    seg_start = cuts[:-1]
    seconds = (cuts[1:] - seg_start) / 1e9
    state = np.searchsorted(t, seg_start, side='right') - 1
    seg_bin = np.searchsorted(edges, seg_start, side='right') - 1
    has_state = state >= 0
    held = has_state & known[np.where(has_state, state, 0)]
    value = np.where(held, v[np.where(has_state, state, 0)], 0.0)
    weight = np.where(held, seconds, 0.0)

    n_bins = len(grid)
    known_seconds = np.bincount(seg_bin, weights=weight, minlength=n_bins)
    total = np.bincount(seg_bin, weights=weight * value, minlength=n_bins)
    low = np.full(n_bins, np.inf)
    high = np.full(n_bins, -np.inf)
    np.minimum.at(low, seg_bin[held], value[held])
    np.maximum.at(high, seg_bin[held], value[held])

    with np.errstate(invalid='ignore', divide='ignore'):
        mean = total / known_seconds
    # A weighted mean lies between the values it is taken over; rounding
    # must not move it outside, nor off the value when there is only one.
    mean = np.clip(mean, low, high)
    enough = known_seconds >= float(min_known_fraction) * (step_ns / 1e9)
    mean = np.where(enough & (known_seconds > 0), mean, np.nan)
    return pd.Series(mean, index=grid, dtype='float64')


def _bridge_short_gaps(resampled: pd.Series, max_steps: int) -> pd.Series:
    """Fill the gaps that fit wholly within ``max_steps`` intervals.

    v2.64.0: a gap between two measured intervals is filled, by a straight
    line between them, only when the whole of it is within the limit.
    Before, the first ``max_steps`` intervals of a gap of any length were
    filled with a ramp towards the reading that ended it: values nobody
    measured, which a later reading could change. A gap still open at the
    end of the series is held at the last value while it is within the
    limit, and one at the head takes the first measured value under the
    same condition.
    """
    resampled = resampled.astype('float64')
    isna = resampled.isna().to_numpy()
    if not isna.any() or isna.all():
        return resampled
    measured = np.flatnonzero(~isna)
    first, last = int(measured[0]), int(measured[-1])
    position = np.arange(len(resampled))
    # Length of the run of equal flags each interval belongs to.
    starts = np.flatnonzero(np.diff(np.concatenate([[~isna[0]], isna])) != 0)
    run_length = np.diff(np.append(starts, len(isna)))
    length = np.repeat(run_length, run_length)
    short = isna & (position > first) & (position < last) & (length <= max_steps)
    out = resampled.to_numpy(copy=True)
    if short.any():
        line = resampled.interpolate(method='linear', limit_area='inside').to_numpy()
        out[short] = line[short]
    if 0 < len(out) - 1 - last <= max_steps:
        out[last + 1:] = out[last]
    if 0 < first <= max_steps:
        out[:first] = out[first]
    return pd.Series(out, index=resampled.index, dtype='float64')


def resample_to_grid(
    series: pd.Series,
    freq: str,
    method: Literal['mean', 'sum', 'max', 'min', 'last', 'forward_fill'] = 'mean',
    gap_handling: str = 'ffill',
    gap_max_minutes: int = 90,
) -> pd.Series:
    """
    Resample time series to a regular frequency grid with controlled gap fill.

    Parameters
    ----------
    method : str
        ``mean`` is the time average of the held state (see
        ``held_state_mean``): each record holds until the next, so an
        interval with no record in it has the value the sensor held. The
        other methods aggregate the records that fall in each interval.
    gap_handling : {'ffill', 'interpolate', 'mask'}, default 'ffill'
        What to do where the value is not known. For ``mean`` that is where
        the sensor was unavailable, or recorded nothing for more than
        ``gap_max_minutes`` of whole intervals; for the other methods, an
        interval with no record. ``ffill`` is the legacy behaviour
        (propagate the last observed value across any gap). ``interpolate``
        fills the gaps that fit wholly within ``gap_max_minutes`` and
        leaves longer ones as NaN. ``mask`` leaves every gap as NaN so
        downstream dropna removes the rows entirely.
    gap_max_minutes : int, default 90
        Longest gap ``interpolate`` fills, and for ``mean`` the longest
        silence taken as the value holding (``interpolate`` and ``mask``).
    """
    if not isinstance(series, pd.Series):
        raise TypeError('series must be a pandas Series')
    if not isinstance(series.index, pd.DatetimeIndex):
        raise TypeError('series must have DatetimeIndex')

    if series.notna().sum() == 0:
        logger.warning('Empty series after dropna')
        return pd.Series([], dtype='float64')

    try:
        inferred = pd.Timedelta(freq)
        interval_min = max(1, int(inferred.total_seconds() // 60))
    except Exception:
        interval_min = 30
    max_steps = max(1, int(gap_max_minutes // interval_min))
    legacy_fill = gap_handling not in ('mask', 'interpolate')

    if method == 'mean':
        # NaN rows stay in: they are where the sensor stopped having a
        # value, which is what separates an outage from a value that held.
        resampled = held_state_mean(
            series, freq,
            max_empty_bins=None if legacy_fill else max_steps,
            hold_through_unknown=legacy_fill,
            min_known_fraction=0.0 if legacy_fill else MIN_KNOWN_FRACTION,
        )
    else:
        series = series.copy().dropna()
        if method == 'forward_fill':
            resampled = series.resample(freq).last()
        else:
            resampled = getattr(series.resample(freq), method)()

    if gap_handling == 'mask':
        return resampled.astype('float64')

    if gap_handling == 'interpolate':
        # v2.64.0: only the gaps that fit wholly within gap_max_minutes,
        # at the head of the series too. A blanket ``bfill()`` would reach
        # backwards across every longer gap and plant the following
        # morning's value into an overnight PV gap (lookahead leakage).
        return _bridge_short_gaps(resampled, max_steps)

    # Default / legacy: forward-fill, then back-fill leading NaNs.
    resampled = resampled.ffill()
    resampled = resampled.bfill()
    return resampled.astype('float64')


def clip_outliers(
    series: pd.Series,
    quantile: float = 0.999,
    positive_only: bool = False,
    method: str = 'quantile',
    lower_bound: str = 'auto',
) -> pd.Series:
    """
    Clip extreme outliers.

    Parameters
    ----------
    series : pd.Series
        Input series to process.
    quantile : float, default 0.999
        Upper-tail quantile when ``method='quantile'``.
    positive_only : bool, default False
        Legacy alias for ``lower_bound='zero'`` when ``lower_bound='auto'``.
    method : {'quantile', 'mad', 'off'}, default 'quantile'
        ``mad`` clips where the Iglewicz-Hoaglin modified z-score,
        0.6745 · |x − median| / MAD, exceeds 3.5, and never inside the
        bounds ``quantile`` would use. ``off`` returns the series unchanged.
    lower_bound : {'auto', 'zero', 'symmetric', 'off'}, default 'auto'
        Lower-bound policy for ``method='quantile'``. ``auto`` uses zero
        when ``positive_only`` is True else the symmetric (1-q) quantile.
    """
    if method == 'off':
        return series.copy()
    if method not in ('quantile', 'mad'):
        raise ValueError(
            f"method must be 'quantile', 'mad', or 'off', got {method!r}"
        )
    if method == 'quantile' and not 0 < quantile < 1:
        raise ValueError(f'quantile must be in (0, 1), got {quantile}')

    series = series.copy()
    non_null = series.dropna()
    if len(non_null) < 2:
        logger.warning('Insufficient data for outlier clipping')
        return series

    upper = non_null.quantile(quantile) if 0 < quantile < 1 else non_null.max()
    if lower_bound == 'off':
        lower = float(non_null.min())
    elif lower_bound == 'zero':
        lower = 0.0
    elif lower_bound == 'symmetric':
        lower = non_null.quantile(1 - quantile) if 0 < quantile < 1 else non_null.min()
    else:  # 'auto'
        lower = 0.0 if positive_only else (
            non_null.quantile(1 - quantile) if 0 < quantile < 1 else non_null.min()
        )

    if method == 'mad':
        median = float(non_null.median())
        mad = float((non_null - median).abs().median())
        if mad == 0:
            return series
        # v2.64.0: the modified z-score carries the 0.6745 that makes the
        # MAD a standard deviation for normal data; without it the band
        # was 2.4 standard deviations wide and cut 2% of a normal sample.
        k = 3.5 / 0.6745
        # And never inside the quantile bounds. On a target that sits at a
        # background level most of the time the MAD measures the
        # background alone, and median + k · MAD lies just above it: every
        # draw of an intermittent load was clipped to that.
        lower = min(median - k * mad, float(lower))
        upper = max(median + k * mad, float(upper))
        if positive_only:
            lower = max(lower, 0.0)

    clipped = series.clip(lower, upper)
    n_clipped = (clipped != series).sum()
    if n_clipped > 0:
        logger.debug(f'Clipped {n_clipped} outlier values')
    return clipped


def apply_log_transform(
    series: pd.Series, shift: Optional[float] = None
) -> pd.Series:
    """
    Apply ``log(x + shift)`` to a series.

    When ``shift`` is None the shift is derived from the data:
    ``max(1.0, abs(min(series)) + 1.0)`` so the transform is well-defined
    even on signed targets, while remaining identical to the legacy
    ``shift=1.0`` path for the non-negative HA targets the rest of the
    pipeline produces. The chosen shift is stored on ``series.attrs`` so
    ``invert_log_transform`` can read it back without the caller having
    to thread it through.
    """
    series = series.copy()
    if shift is None:
        try:
            min_val = float(series.min())
        except (TypeError, ValueError):
            min_val = 0.0
        shift = 1.0 if min_val >= 0 else abs(min_val) + 1.0
    if shift < 0:
        raise ValueError(f'shift must be >= 0, got {shift}')

    transformed = np.log(series + shift)
    transformed.attrs['log_shift'] = shift
    return transformed


def invert_log_transform(
    series: pd.Series,
    shift: Optional[float] = None,
) -> pd.Series:
    """
    Invert log transformation.

    Parameters
    ----------
    series : pd.Series
        Log-transformed series.
    shift : float, optional
        Shift value used during transformation.
        If None, attempts to read from series.attrs['log_shift'].

    Returns
    -------
    pd.Series
        Original-scale series.
    """
    if shift is None:
        shift = series.attrs.get('log_shift', 1.0)

    series = series.copy()
    inverted = np.exp(series) - shift

    return inverted


# v2.64.0: limits on the level factor of a log_transform experiment. The
# factor is exp(variance / 2) for log-normal scatter, so 4 covers a
# standard deviation of about 1.7 in log space; past that the transform is
# the wrong tool for the sensor and the factor is capped, not trusted.
LOG_LEVEL_FACTOR_BOUNDS = (0.5, 4.0)


def log_level_factor(measured_log, forecast_log, weights=None) -> float:
    """Factor that brings forecasts made in ``log1p`` space to the level
    of the measured values once both are back in the sensor's units.

    A model fitted to ``log1p(y)`` forecasts the mean of the logarithm.
    ``expm1`` of that is the typical value, which lies below the mean
    whenever the values scatter, by more the wider the scatter: published
    as it is, every value and every total summed from them is low. The
    factor is ``sum(measured) / sum(expm1(forecast))`` over forecasts the
    model made for values it was fitted on, so that those forecasts total
    what was measured; the forecast's shape is untouched.

    ``measured_log`` and ``forecast_log`` are in ``log1p`` space and of one
    shape; cells where either is not finite are left out. ``weights``
    (one per row, or of the same shape) are the fit's sample weights, so a
    recency-weighted fit is levelled against the same weighted total.

    Returns 1.0 when either total is not positive and finite, and clips to
    ``LOG_LEVEL_FACTOR_BOUNDS``.
    """
    try:
        y = np.asarray(measured_log, dtype=float)
        f = np.asarray(forecast_log, dtype=float)
        if y.shape != f.shape or y.size == 0:
            return 1.0
        w = np.ones_like(y)
        if weights is not None:
            w_in = np.asarray(weights, dtype=float)
            if w_in.shape != y.shape and w_in.ndim == 1 and len(w_in) == len(y):
                w_in = w_in.reshape((-1,) + (1,) * (y.ndim - 1))
            w_in = np.broadcast_to(w_in, y.shape)
            if np.all(np.isfinite(w_in)) and w_in.sum() > 0:
                w = w_in
        with np.errstate(over='ignore', invalid='ignore'):
            y_units = np.expm1(y)
            f_units = np.maximum(np.expm1(f), 0.0)
        ok = np.isfinite(y_units) & np.isfinite(f_units)
        measured = float(np.sum(w[ok] * y_units[ok]))
        forecast = float(np.sum(w[ok] * f_units[ok]))
    except Exception:
        return 1.0
    if not (np.isfinite(measured) and np.isfinite(forecast)):
        return 1.0
    if measured <= 0 or forecast <= 0:
        return 1.0
    return float(np.clip(measured / forecast, *LOG_LEVEL_FACTOR_BOUNDS))


def level_log_forecast(forecast_log, factor: float):
    """``forecast_log`` with its ``expm1`` multiplied by ``factor``, still
    in ``log1p`` space: ``log1p(factor * max(expm1(forecast), 0))``.

    For callers that keep forecasts in log space and invert them later
    (the benchmark's scoring). A factor of exactly 1.0 returns the input
    untouched, so an experiment the factor does not move is bit-identical.
    """
    if forecast_log is None or float(factor) == 1.0:
        return forecast_log
    arr = np.asarray(forecast_log)
    with np.errstate(over='ignore', invalid='ignore'):
        levelled = np.log1p(
            float(factor) * np.maximum(np.expm1(arr.astype(float)), 0.0)
        )
    return levelled.astype(arr.dtype if arr.dtype.kind == 'f' else float)


def subtract_series(
    base: pd.Series,
    subtract: pd.Series,
    fill_method: str = 'ffill',
) -> pd.Series:
    """
    Vectorised subtraction of two time series with reindexing.

    Parameters
    ----------
    base : pd.Series
        Primary series.
    subtract : pd.Series
        Series to subtract from base.
    fill_method : str, default 'ffill'
        How to fill misaligned indices: 'ffill' (forward-fill), 'bfill', or 'interpolate'.

    Returns
    -------
    pd.Series
        Result of base - subtract, aligned to base's index.

    Notes
    -----
    Automatically reindexes subtract to match base, filling gaps as specified.
    """
    if not isinstance(base, pd.Series) or not isinstance(subtract, pd.Series):
        raise TypeError('Both arguments must be pandas Series')

    result = base.copy()

    # Reindex subtract to base
    subtract_aligned = subtract.reindex(base.index)

    # Fill missing values
    if fill_method == 'ffill':
        subtract_aligned = subtract_aligned.ffill()
    elif fill_method == 'bfill':
        subtract_aligned = subtract_aligned.bfill()
    elif fill_method == 'interpolate':
        subtract_aligned = subtract_aligned.interpolate(method='linear')
    else:
        raise ValueError(
            f"fill_method must be 'ffill', 'bfill', or 'interpolate', got {fill_method!r}"
        )

    result = result - subtract_aligned

    return result.ffill()


# v2.55.0: a completed day whose deficit left after its last row exceeds this
# fraction of both the subtracted sensors' total and the parent's total for
# the day is unmeasured: the parent stopped reporting while the subtracted
# sensors kept counting. Replaying 28 days of one install, the left-over was
# exactly zero on every day the parent reported throughout, and 25-100 % of
# the subtracted total on the six days it did not.
UNMEASURED_DEFICIT_FRACTION = 0.1


def _carry_deficit(
    values: pd.Series, day_keys: Sequence,
) -> Tuple[pd.Series, float, dict]:
    """Carry each below-zero row's deficit into the following rows of its day.

    v2.55.0: when the subtracted sensors and the parent meter record the same
    energy in different rows — one reports a few minutes after the other, or
    the parent meter stalls and later catches up in one step — the row where
    the subtracted energy lands goes negative. Clipping that row at zero
    threw the deficit away, so the energy was never subtracted and the net
    series overstated use. Carrying it forward instead takes it off the next
    rows with use until it is absorbed, so each day's net total equals the
    day's parent total minus the subtracted totals whenever that is
    non-negative. A deficit still left at the end of the day (the subtracted
    sensors recorded more than the parent did) is not carried further.

    NaN rows (unmeasured labels) pass through unchanged and keep the deficit
    for the next measured row. Returns (adjusted, carried, left), where
    ``left`` maps each day label with a deficit still outstanding after its
    last row to that amount.
    """
    keys = np.asarray(day_keys)
    if len(keys) != len(values):
        raise ValueError(
            f"carry_deficit_days has {len(keys)} entries for {len(values)} rows"
        )
    vals = values.to_numpy(dtype="float64", copy=True)
    carry = 0.0
    created = 0.0
    left: dict = {}
    current = None
    for i in range(len(vals)):
        if current is None or keys[i] != current:
            if carry < 0:
                left[current] = left.get(current, 0.0) - carry
            carry = 0.0
            current = keys[i]
        v = vals[i]
        if np.isnan(v):
            continue
        if v < 0:
            created += -v
        v = v + carry
        if v < 0:
            carry = v
            vals[i] = 0.0
        else:
            carry = 0.0
            vals[i] = v
    if carry < 0:
        left[current] = left.get(current, 0.0) - carry
    carried = created - sum(left.values())
    return pd.Series(vals, index=values.index), float(carried), left


def apply_load_subtract(
    load: pd.Series,
    subtracts: Sequence[Tuple[Mapping[str, Any], pd.Series]],
    carry_deficit_days: Optional[Sequence] = None,
    *,
    quiet: bool = False,
) -> Tuple[pd.Series, dict]:
    """Subtract one or more sensor signals from a load series, robustly.

    Each ``subtracts`` entry is ``(cfg, series)`` where ``cfg`` is a mapping
    exposing ``SubtractCfg`` fields (``entity_id``, ``on_missing``, ``scale``,
    ``max_fraction_of_load``, ``max_fraction_violation_pct``) and ``series``
    is an already-preprocessed pandas ``Series`` on the same grid as
    ``load`` (i.e. ``cumulative_to_interval`` / ``resample_to_grid`` already
    applied by the caller, which owns cumulative semantics via
    ``cfg.source``).

    This function is ONLY responsible for subtracting — the fetch / cumulative
    interpretation happens upstream. That separation keeps ``preprocessing.py``
    independent of the HA client and lets tests pass synthetic frames.

    Robustness checklist (each item returns audit data rather than silent
    behaviour):

    - **on_missing**: ``zero`` fills gap rows with 0.0; ``drop`` drops the
      parent-load row for that timestamp; ``error`` raises
      ``LoadSubtractError``. Never silently coerce NaN to 0 unless you ask.
    - **scale**: applied before subtraction to fix unit mismatches (Wh→kWh).
    - **history coverage gap**: if the subtract series is shorter than the
      load, the *leading* gap window is recorded in ``audit['per_sensor']``
      under ``gap_start``/``gap_end``, and the *trailing* gap window (sensor
      stopped reporting before the load did) is recorded under
      ``trailing_gap_start``/``trailing_gap_end``. Interior gaps roll up
      into ``rows_missing`` without per-window detail.
    - **negative clip**: after subtraction, the result is ``clip(lower=0)``
      and the number of clipped rows is counted. > 5 % → warning. With
      ``carry_deficit_days`` (v2.55.0) a row's deficit is instead carried
      into the following rows of the same day (``_carry_deficit``), so the
      day's net total is preserved; the audit records how much was carried
      and how much was left over at day end. A completed day whose left-over
      exceeds ``UNMEASURED_DEFICIT_FRACTION`` of both its subtracted and its
      parent total is returned as NaN (unmeasured): the parent stopped
      reporting while the subtracted sensors kept counting. The last day
      label is taken to be still in progress and is never masked.
    - **fraction guard**: per-row ``(sum_subtract / load)`` is checked against
      ``max_fraction_of_load``. If the violation rate exceeds
      ``max_fraction_violation_pct`` for ANY sensor, raises
      ``LoadSubtractError`` with a diagnostic message. This is the unit-bug
      canary.
    - **timezone**: load and subtract series must have matching index
      tz-awareness (both naive or both aware). Mismatch raises before
      anything else runs.

    Parameters
    ----------
    load : pd.Series
        Target load, already on the experiment's interval grid. Must have a
        ``DatetimeIndex``.
    subtracts : sequence of (cfg_mapping, pd.Series)
        One entry per subtract sensor.
    carry_deficit_days : sequence, optional
        One day label per ``load`` row (e.g. the row's local date). When
        given, a below-zero row's deficit is carried into later rows with
        the same label rather than clipped away, and days the parent missed
        are returned as NaN (see the negative-clip item above). Meaningful
        for per-interval energy, so callers pass it for cumulative sources.
        None (default) clips each row at zero.
    quiet : bool, default False
        v2.63.0: log nothing. For a run whose result is not the series the
        caller keeps (today's net use from the series before stuck-span
        masking): its below-zero and unmeasured-day lines would describe
        days the kept series treats otherwise. The result and the audit are
        unchanged.

    Returns
    -------
    (adjusted_load, audit) : (pd.Series, dict)
        ``adjusted_load`` is ``load - Σ subtracts`` clipped to [0, ∞), reindexed
        by ``load.index`` (minus any rows dropped via ``on_missing='drop'``),
        NaN on any day judged unmeasured.

        ``audit`` has shape::

            {
                "n_rows": int,                 # rows after any drops
                "n_clipped_rows": int,         # rows where raw result < 0
                "clipped_pct": float,          # 100 * n_clipped_rows / n_rows
                "load_total_kwh": float,       # Σ load on the kept index
                "subtract_total_kwh": float,   # Σ (Σ subtracts) on the kept index
                "per_sensor": [
                    {
                        "entity_id": str,
                        "rows_present": int,       # non-NaN after reindex
                        "rows_missing": int,       # NaN after reindex
                        "rows_dropped": int,       # how many load rows removed
                        "mean_kwh": float,         # mean of post-scale values
                        "sum_kwh": float,
                        "max_fraction": float,     # max (this_sensor / load)
                        "violation_rows": int,     # rows > max_fraction_of_load
                        "violation_pct": float,
                        "gap_start": str | None,   # ISO ts of leading-gap start
                        "gap_end": str | None,     # ISO ts of leading-gap end
                        "trailing_gap_start": str | None,  # ISO ts of trailing-gap start
                        "trailing_gap_end": str | None,    # ISO ts of trailing-gap end
                    },
                    ...
                ],
            }

    Raises
    ------
    TypeError
        If ``load`` is not a ``pd.Series`` with a ``DatetimeIndex``.
    ValueError
        If a subtract series has mismatched tz-awareness, or a sensor is
        missing but ``on_missing='error'``.
    LoadSubtractError
        If any sensor exceeds its ``max_fraction_violation_pct`` threshold.
    """
    if not isinstance(load, pd.Series):
        raise TypeError("load must be a pandas Series")
    if not isinstance(load.index, pd.DatetimeIndex):
        raise TypeError("load must have a DatetimeIndex")

    if not subtracts:
        # Nothing to do. Return a copy so callers can't accidentally alias.
        return load.copy(), {
            "n_rows": len(load),
            "n_clipped_rows": 0,
            "clipped_pct": 0.0,
            "deficit_carried_kwh": 0.0,
            "deficit_dropped_kwh": 0.0,
            "deficit_pending_kwh": 0.0,
            "unmeasured_days": [],
            "unmeasured_rows": 0,
            "load_total_kwh": float(load.sum()) if len(load) else 0.0,
            "subtract_total_kwh": 0.0,
            "per_sensor": [],
        }

    load_tz_aware = load.index.tz is not None

    # --- Stage 1: align each subtract series, apply scale + on_missing. -----
    #
    # We build two parallel structures:
    #   - scaled_series[i]: the per-sensor series reindexed to load.index
    #     with scale applied and NaN handled per on_missing.
    #   - per_sensor_audit[i]: the diagnostic record we'll return.
    #
    # We also accumulate a boolean mask of rows to DROP (only used when any
    # sensor has on_missing='drop'). This mask is applied once at the end
    # so multiple 'drop' sensors compose correctly.
    scaled_series: list[pd.Series] = []
    per_sensor_audit: list[dict] = []
    drop_mask = pd.Series(False, index=load.index)

    for cfg, raw in subtracts:
        if not isinstance(raw, pd.Series):
            raise TypeError(
                f"subtract series for {cfg.get('entity_id', '?')} is not "
                f"a pandas Series"
            )
        if not isinstance(raw.index, pd.DatetimeIndex):
            raise TypeError(
                f"subtract series for {cfg.get('entity_id', '?')} must "
                f"have a DatetimeIndex"
            )
        raw_tz_aware = raw.index.tz is not None
        if raw_tz_aware != load_tz_aware:
            raise ValueError(
                f"subtract series for {cfg.get('entity_id', '?')} has "
                f"tz-{'aware' if raw_tz_aware else 'naive'} index but load "
                f"is tz-{'aware' if load_tz_aware else 'naive'}; normalise "
                f"upstream"
            )

        entity_id = cfg.get("entity_id", "?")
        on_missing = cfg.get("on_missing", "zero")
        scale = cfg.get("scale")

        # Reindex onto the load grid. Anything outside the raw series'
        # covered range is NaN — that's the signal we act on next.
        aligned = raw.reindex(load.index)
        if scale is not None:
            aligned = aligned * scale

        missing_mask = aligned.isna()
        rows_missing = int(missing_mask.sum())
        rows_present = len(aligned) - rows_missing

        # Detect history-coverage gap windows. We report the FIRST
        # contiguous leading gap (sensor didn't exist before install date)
        # and the LAST contiguous trailing gap (sensor stopped reporting),
        # because those are the two cases that benefit from per-window
        # diagnostics. Interior gaps roll up into rows_missing without
        # per-window detail.
        gap_start: Optional[str] = None
        gap_end: Optional[str] = None
        trailing_gap_start: Optional[str] = None
        trailing_gap_end: Optional[str] = None
        if rows_missing > 0:
            not_missing = (~missing_mask).values
            if not not_missing.any():
                # All missing. Whole window is a gap — only record it as the
                # leading gap to avoid double-counting via trailing fields.
                gap_start = load.index[0].isoformat()
                gap_end = load.index[-1].isoformat()
            else:
                first_present = int(not_missing.argmax())
                # Leading gap: zero or more rows of NaN before the first
                # non-missing row.
                if missing_mask.iloc[0]:
                    gap_start = load.index[0].isoformat()
                    gap_end = load.index[first_present - 1].isoformat()
                # Trailing gap: zero or more rows of NaN after the last
                # non-missing row. argmax on the reversed array finds the
                # last True (since argmax returns the first True index).
                if missing_mask.iloc[-1]:
                    last_present = len(missing_mask) - 1 - int(not_missing[::-1].argmax())
                    trailing_gap_start = load.index[last_present + 1].isoformat()
                    trailing_gap_end = load.index[-1].isoformat()

        # Apply on_missing policy.
        rows_dropped = 0
        if rows_missing > 0:
            if on_missing == "zero":
                aligned = aligned.fillna(0.0)
            elif on_missing == "drop":
                # Mark these rows for removal at the end.
                drop_mask = drop_mask | missing_mask
                rows_dropped = rows_missing
                aligned = aligned.fillna(0.0)  # placeholder; row will be dropped
            elif on_missing == "error":
                first_missing_ts = load.index[missing_mask.values.argmax()]
                raise ValueError(
                    f"load_subtract[{entity_id}]: {rows_missing} missing row(s) "
                    f"with on_missing='error' (first at {first_missing_ts})"
                )
            else:
                raise ValueError(
                    f"load_subtract[{entity_id}]: unknown on_missing "
                    f"{on_missing!r}"
                )

        scaled_series.append(aligned)
        per_sensor_audit.append({
            "entity_id": entity_id,
            "rows_present": rows_present,
            "rows_missing": rows_missing,
            "rows_dropped": rows_dropped,
            "mean_kwh": float(aligned.mean()) if len(aligned) else 0.0,
            "sum_kwh": float(aligned.sum()) if len(aligned) else 0.0,
            "max_fraction": 0.0,      # filled in below
            "violation_rows": 0,       # filled in below
            "violation_pct": 0.0,      # filled in below
            "gap_start": gap_start,
            "gap_end": gap_end,
            "trailing_gap_start": trailing_gap_start,
            "trailing_gap_end": trailing_gap_end,
        })

    # --- Stage 2: per-sensor fraction-of-load guard (pre-drop). -------------
    #
    # Evaluate each sensor's ratio to load on rows where load > 0. Division by
    # zero/near-zero is the common noise case (e.g. sleeping household), not a
    # unit bug, so we exclude near-zero load rows from the guard rather than
    # letting them dominate the violation rate.
    #
    # We check BEFORE applying the drop mask so the guard sees the full signal
    # — dropping rows then checking would hide the bug we're trying to catch.
    NEAR_ZERO_LOAD = 1e-9
    valid_load_mask = load.abs() > NEAR_ZERO_LOAD
    n_valid = int(valid_load_mask.sum())

    for cfg, aligned, audit in zip(
        (c for c, _ in subtracts), scaled_series, per_sensor_audit
    ):
        max_fraction = cfg.get("max_fraction_of_load", 1.0)
        max_violation_pct = cfg.get("max_fraction_violation_pct", 5.0)

        if n_valid == 0:
            continue  # can't evaluate a ratio; let downstream handle it

        ratio = (aligned[valid_load_mask].abs()
                 / load[valid_load_mask].abs())
        # NaN means load was non-zero but aligned was NaN; treat conservatively
        # as zero ratio (after on_missing handling, NaN shouldn't appear for
        # 'zero'/'drop'; 'error' would have already raised).
        ratio = ratio.fillna(0.0)
        audit["max_fraction"] = float(ratio.max()) if len(ratio) else 0.0

        violations = ratio > max_fraction
        n_violations = int(violations.sum())
        violation_pct = 100.0 * n_violations / n_valid
        audit["violation_rows"] = n_violations
        audit["violation_pct"] = violation_pct

        if violation_pct > max_violation_pct:
            # Find the worst offender for the diagnostic message.
            worst_idx = ratio.idxmax()
            worst_ratio = float(ratio.max())
            worst_load = float(load.loc[worst_idx])
            worst_sub = float(aligned.loc[worst_idx])
            raise LoadSubtractError(
                f"load_subtract[{audit['entity_id']}]: subtract exceeded "
                f"{max_fraction:.2f}× load on "
                f"{violation_pct:.2f}% of rows (threshold "
                f"{max_violation_pct:.2f}%). "
                f"Worst: {worst_idx} subtract={worst_sub:.3f} "
                f"load={worst_load:.3f} ratio={worst_ratio:.2f}. "
                f"Likely a unit mismatch (Wh vs kWh?) or the subtract sensor "
                f"measures a superset of the parent load."
            )

    # --- Stage 3: sum subtracts, subtract from load, clip, apply drops. -----
    total_subtract = sum(scaled_series, start=pd.Series(0.0, index=load.index))
    raw_adjusted = load - total_subtract

    # Negative-clip audit: rows where subtracts exceed load (usually small
    # measurement-noise band, but the count is a useful health metric).
    clipped_mask = raw_adjusted < 0
    n_clipped = int(clipped_mask.sum())
    deficit_carried = 0.0
    deficit_dropped = 0.0
    deficit_pending = 0.0
    unmeasured_days: list = []
    if carry_deficit_days is not None:
        # v2.55.0: rows about to be dropped neither create nor absorb a
        # deficit — their subtract value is a placeholder.
        adjusted, deficit_carried, left = _carry_deficit(
            raw_adjusted.where(~drop_mask), carry_deficit_days,
        )
        day_keys = np.asarray(carry_deficit_days)
        open_day = day_keys[-1] if len(day_keys) else None
        kept = ~drop_mask.to_numpy()
        for day, amount in left.items():
            if day == open_day:
                # Still in progress: the parent may yet catch up today.
                deficit_pending += amount
                continue
            deficit_dropped += amount
            in_day = (day_keys == day) & kept
            day_subtract = float(np.nansum(total_subtract.to_numpy()[in_day]))
            day_load = float(np.nansum(load.to_numpy()[in_day]))
            if (amount > UNMEASURED_DEFICIT_FRACTION * day_subtract
                    and amount > UNMEASURED_DEFICIT_FRACTION * day_load):
                unmeasured_days.append(day)
        if unmeasured_days:
            # v2.55.0: the parent stopped reporting while the subtracted
            # sensors kept counting, so the day's net use is unknown — not
            # the near-zero that subtraction leaves. Unmeasured labels are
            # excluded from supervision and scoring, never imputed.
            masked = set(unmeasured_days)
            adjusted[np.array([k in masked for k in day_keys])] = np.nan
    else:
        adjusted = raw_adjusted.clip(lower=0.0)

    # Apply any 'drop' masks last so clip/fraction-guard see the full signal.
    if drop_mask.any():
        adjusted = adjusted[~drop_mask]
        kept_load = load[~drop_mask]
        kept_subtract = total_subtract[~drop_mask]
    else:
        kept_load = load
        kept_subtract = total_subtract

    n_rows = len(adjusted)
    clipped_pct = (100.0 * n_clipped / n_rows) if n_rows else 0.0

    if n_clipped > 0 and not quiet:
        # Noise band is usually < 1%. 5% is the warn threshold — any higher
        # almost certainly means a miscalibrated subtract rather than jitter.
        log = logger.warning if clipped_pct > 5.0 else logger.info
        if carry_deficit_days is not None:
            log(
                f"load_subtract: {n_clipped}/{n_rows} rows ({clipped_pct:.2f}%) "
                f"went below zero after subtraction; "
                f"{deficit_carried:.2f} carried into later rows of the same "
                f"day, {deficit_dropped:.2f} left over at day end"
                + (f", {deficit_pending:.2f} still to absorb today"
                   if deficit_pending else "")
            )
        else:
            log(
                f"load_subtract: clipped {n_clipped}/{n_rows} rows ({clipped_pct:.2f}%) "
                f"to zero after subtraction"
            )

    unmeasured_rows = int(
        adjusted.isna().sum() - kept_load.isna().sum()
    ) if unmeasured_days else 0
    if unmeasured_days and not quiet:
        logger.warning(
            "load_subtract: %d day(s) treated as unmeasured because the "
            "subtracted sensors recorded clearly more than the parent "
            "(the parent was probably not reporting): %s",
            len(unmeasured_days), ", ".join(str(d) for d in unmeasured_days),
        )

    audit = {
        "n_rows": n_rows,
        "n_clipped_rows": n_clipped,
        "clipped_pct": clipped_pct,
        "deficit_carried_kwh": deficit_carried,
        "deficit_dropped_kwh": deficit_dropped,
        "deficit_pending_kwh": deficit_pending,
        "unmeasured_days": [str(d) for d in unmeasured_days],
        "unmeasured_rows": unmeasured_rows,
        "load_total_kwh": float(kept_load.sum()) if len(kept_load) else 0.0,
        "subtract_total_kwh": (
            float(kept_subtract.sum()) if len(kept_subtract) else 0.0
        ),
        "per_sensor": per_sensor_audit,
    }

    return adjusted.astype("float64"), audit


def power_to_energy(
    series: pd.Series,
    interval_minutes: int,
    units: str = 'W',
) -> pd.Series:
    """
    Convert power (W/kW) to energy (Wh/kWh) over interval.

    Parameters
    ----------
    series : pd.Series
        Power values (in watts or kilowatts).
    interval_minutes : int
        Sampling interval in minutes.
    units : str, default 'W'
        Input units: 'W' (watts) or 'kW' (kilowatts).

    Returns
    -------
    pd.Series
        Energy in Wh (if W input) or kWh (if kW input).

    Notes
    -----
    Energy = Power * Time. Assumes constant power over interval.

    Examples
    --------
    >>> idx = pd.date_range('2024-01-01', periods=48, freq='30min')
    >>> power_w = pd.Series(np.full(48, 1000.0), index=idx)
    >>> energy_wh = power_to_energy(power_w, 30, units='W')
    >>> assert (energy_wh == 500.0).all()  # 1000 W * 0.5 hours
    """
    if units not in {'W', 'kW'}:
        raise ValueError(f"units must be 'W' or 'kW', got {units!r}")
    if interval_minutes < 1:
        raise ValueError(f'interval_minutes must be >= 1, got {interval_minutes}')

    series = series.copy()
    hours = interval_minutes / 60.0

    energy = series * hours

    return energy.astype('float64')


def apply_transform(
    series: pd.Series,
    transform: Optional[str],
    shift: Optional[float] = None,
    lower: Optional[float] = None,
) -> pd.Series:
    """
    Apply optional transformation to series.

    Parameters
    ----------
    series : pd.Series
        Input series.
    transform : str, optional
        Transformation type: 'log', 'sqrt', 'box_cox', or None.

    Returns
    -------
    pd.Series
        Transformed series (or original if transform is None).

    Notes
    -----
    Stores transformation metadata in series.attrs for later inversion.

    v2.54.0: ``shift`` / ``lower`` pin the log shift and the series minimum
    recorded when a model was trained (``series.attrs['transform_min']``), so
    a later window and a forecast horizon go through the same map instead of
    one re-derived from their own minimum. Pinned, ``x + shift`` is floored
    at ``min(1, lower + shift)``: the log stays finite below the trained
    range, and no value a window-derived shift of 1 or more would accept is
    moved.
    """
    if transform is None:
        return series.copy()

    series = series.copy()

    if transform in ('log', 'shifted_log', 'box_cox') and shift is not None:
        floor = 1.0 if lower is None else min(1.0, float(lower) + float(shift))
        out = np.log(np.maximum(series + float(shift), floor))
        out.attrs['transform'] = 'log' if transform == 'log' else 'shifted_log'
        out.attrs['transform_shift'] = float(shift)
        if lower is not None:
            out.attrs['transform_min'] = float(lower)
        return out

    if transform == 'log':
        # Shift before log if necessary. log(0) = -inf, so any data with
        # exact zeros (night-time PV, off-state load, midnight cumulative
        # resets) needs a small positive shift even when min_val == 0.
        min_val = series.min()
        if min_val > 0:
            shift = 0.0
        elif min_val == 0:
            shift = 1.0
        else:
            shift = abs(min_val) + 1.0
        series = np.log(series + shift)
        series.attrs['transform'] = 'log'
        series.attrs['transform_shift'] = shift
        series.attrs['transform_min'] = float(min_val)

    elif transform == 'sqrt':
        # Clip negative values
        series = series.clip(lower=0)
        series = np.sqrt(series)
        series.attrs['transform'] = 'sqrt'

    elif transform in ('shifted_log', 'box_cox'):
        # Shifted log: shift to positive and use log
        # ('box_cox' kept as alias for backward compatibility)
        min_val = series.min()
        shift = 1.0 if min_val >= 0 else abs(min_val) + 1.0
        series = np.log(series + shift)
        series.attrs['transform'] = 'shifted_log'
        series.attrs['transform_shift'] = shift
        series.attrs['transform_min'] = float(min_val)

    else:
        raise ValueError(
            f"transform must be 'log', 'sqrt', 'shifted_log', or None, got {transform!r}"
        )

    return series


def invert_transform(
    series: pd.Series,
    transform: Optional[str],
) -> pd.Series:
    """
    Invert a transformation applied to series.

    Parameters
    ----------
    series : pd.Series
        Transformed series (should have transform metadata if auto-inverting).
    transform : str, optional
        Transformation type. If None, attempts to read from series.attrs.

    Returns
    -------
    pd.Series
        Original-scale series.
    """
    if transform is None:
        transform = series.attrs.get('transform')

    if transform is None:
        return series.copy()

    series = series.copy()

    if transform == 'log':
        shift = series.attrs.get('transform_shift', 0.0)
        series = np.exp(series) - shift

    elif transform == 'sqrt':
        series = series ** 2

    elif transform in ('shifted_log', 'box_cox'):
        shift = series.attrs.get('transform_shift', 1.0)
        series = np.exp(series) - shift

    else:
        raise ValueError(
            f"transform must be 'log', 'sqrt', 'shifted_log', or None, got {transform!r}"
        )

    return series


# A diverged model can emit a large value in log space; np.expm1 then explodes
# it (expm1(70) ≈ 2.5e30, and it overflows float32 to inf beyond ~89). Real
# demand / PV is physically bounded, so a forecast beyond a generous multiple
# of the largest value ever observed is a divergence, not a forecast — cap it.
# The cap is intentionally loose (10× the historical max) so it never touches a
# plausible forecast, only a blow-up.
#
# This lives here (not in main.py) so BOTH the production publish path AND the
# benchmark runner — which can't import main without a circular import — share
# the exact same rule. That keeps every analysis surface (leaderboard CV
# metrics, holdout chart, published sensors) clamping a log-inversion blow-up
# identically, instead of only the publish boundary being guarded.
FORECAST_BLOWUP_CAP_FACTOR = 10.0


def clamp_forecast_blowup(
    values: "np.ndarray",
    ref_max_display: Optional[float],
    factor: float = FORECAST_BLOWUP_CAP_FACTOR,
) -> Tuple["np.ndarray", int, Optional[float]]:
    """Cap a display-space forecast to ``factor`` × the largest observed value.

    A ``log_transform`` inversion (``np.expm1``) of a diverged log-space
    prediction explodes to ~1e30 (or ``inf``). Such a value is not a forecast —
    it would dominate any MAE/RMSE it enters and flatten any chart. This caps it
    to a generous multiple of the reference scale so a blow-up can never reach a
    metric, a chart, or a published sensor, while a plausible forecast is never
    touched.

    Parameters
    ----------
    values : array-like
        Forecast values in display (un-transformed) units.
    ref_max_display : float or None
        Largest observed magnitude in display units (e.g. the fold's / training
        actuals' max). ``None`` / non-finite / ``<= 0`` disables the cap.
    factor : float, default ``FORECAST_BLOWUP_CAP_FACTOR``
        Multiplier applied to ``ref_max_display`` to form the cap.

    Returns
    -------
    (clamped, n_clamped, cap) : (np.ndarray float32, int, float | None)
        ``cap`` is ``None`` when no reference was usable.
    """
    y = np.asarray(values, dtype=np.float32)
    if ref_max_display is None:
        return y, 0, None
    try:
        ref = float(ref_max_display)
    except (TypeError, ValueError):
        return y, 0, None
    if not np.isfinite(ref) or ref <= 0:
        return y, 0, None
    cap = float(factor) * ref
    over = np.isfinite(y) & (y > cap)
    n = int(np.count_nonzero(over))
    if n:
        y = np.minimum(y, np.float32(cap))
    return y.astype(np.float32), n, cap


def align_series(
    series_list: list[pd.Series],
    method: str = 'inner',
) -> list[pd.Series]:
    """
    Align multiple series to a common index.

    Parameters
    ----------
    series_list : list of pd.Series
        Series to align.
    method : str, default 'inner'
        Join method:
        - ``'inner'``: intersection of all indices (no NaNs introduced).
        - ``'outer'``: union of all indices (NaNs where a series doesn't cover a
          timestamp).
        - ``'left'``: anchor on the first series' index; other series are
          reindexed (and may pick up NaNs at unmatched timestamps).
        - ``'right'``: anchor on the last series' index; other series are
          reindexed.

    Returns
    -------
    list of pd.Series
        Aligned series, in the same order as ``series_list``.

    Notes
    -----
    Useful for combining target and covariates with potentially different
    timestamps. ``'left'`` and ``'right'`` are implemented via
    ``Series.reindex`` rather than ``pd.concat`` because ``pd.concat`` only
    supports ``'inner'``/``'outer'`` joins.
    """
    if not series_list:
        return []

    if len(series_list) == 1:
        return [series_list[0].copy()]

    if method in ('inner', 'outer'):
        combined = pd.concat(series_list, axis=1, join=method)
        return [combined.iloc[:, i] for i in range(len(series_list))]

    if method == 'left':
        anchor = series_list[0].index
        return [series_list[0].copy()] + [s.reindex(anchor) for s in series_list[1:]]

    if method == 'right':
        anchor = series_list[-1].index
        return [s.reindex(anchor) for s in series_list[:-1]] + [series_list[-1].copy()]

    raise ValueError(
        f"method must be 'inner', 'outer', 'left', or 'right', got {method!r}"
    )


# --------------------------------------------------------------------------- #
# Data-shape diagnostics
# --------------------------------------------------------------------------- #
# Two descriptive statistics for the Data Sanity Check. Everything else that
# panel reports (min / median / max / std, zero runs, coverage, gaps) can be
# read off the raw recorder rows; these two need the series on its regular
# interval grid, and neither is derivable from the others.
#
# They exist to answer two questions a user otherwise has to guess at:
# "does my sensor have a daily rhythm?" (which decides whether seasonal_mase
# and calendar features are worth anything) and "is this a spiky load?" (which
# decides whether to reach for peak_weighted_mae or the DILATE loss).

def spikiness(series: "pd.Series") -> Optional[float]:
    """Peak-to-mean ratio: ``p99 / mean(|y|)``.

    How concentrated the mass is. A mostly-off spike train (hot water, EV) has
    a small mean and a large p99, so it scores high; a smooth daytime bump
    spreads its mass and scores low — even though both spend about half the
    day near zero. Standard deviation does not separate those cases, which is
    why this is not derivable from what the panel already reports.

    **What the number means.** For a non-negative load that rests near zero,
    this is the reciprocal of the duty cycle — verified against synthetic loads
    from 2% to 75% on-time, where ``spikiness × duty`` stays within 0.79-1.05,
    and it is invariant to amplitude, units and interval. So a reading of 8
    means "on about an eighth of the time", i.e. roughly three hours a day.
    That is what makes the reported bands transferable rather than tuned to one
    person's sensors.

    **Where it stops meaning that.** It measures mass concentrated *relative to
    zero*, not variability, so a standing baseline dilutes it. The same 3 kW
    load at an 8.3% duty reads 11.3 on no baseline, 5.99 on 0.3 kW, 3.17 on
    1 kW and 1.84 on 3 kW. A signal that never approaches zero — a tank
    temperature, a charge percentage — reads 1.2-2.0 however much it moves, so
    the number is uninformative there rather than wrong. A small standby draw
    is harmless: a CT clamp reading 0.5 W against 3 kW peaks is 0.017% of the
    peak and does not move the ratio.

    Returns ``None`` when there is nothing to measure.
    """
    y = pd.to_numeric(pd.Series(series), errors="coerce").dropna().to_numpy(dtype=float)
    if y.size < 2:
        return None
    abs_y = np.abs(y)
    mean_abs = float(np.mean(abs_y))
    # Guard a near-zero mean without letting the guard dominate the ratio.
    scale = float(np.median(abs_y[abs_y > 0])) if np.any(abs_y > 0) else 0.0
    eps = max(1e-9, 1e-3 * scale)
    if mean_abs + eps <= 0:
        return None
    val = float(np.quantile(y, 0.99)) / (mean_abs + eps)
    return val if np.isfinite(val) else None


def daily_autocorrelation(
    on_grid: "pd.Series", interval_minutes: int
) -> Optional[float]:
    """Correlation between the series and itself one day earlier (-1..1).

    Takes the series **with its gaps** — on the regular interval grid, not
    compacted. Dropping NaN first shifts every sample after a hole, so a
    positional lag stops being 24 hours the moment the recorder misses a
    reading, and the error compounds with each subsequent gap. Measured on a
    synthetic tank with a genuine 0.99 daily rhythm, a 5% hole rate reads 0.06
    and 10% goes negative.

    ``Series.corr`` uses pairwise-complete observations, so gaps cost only the
    pairs they touch and the lag stays a true 24 hours.

    Returns ``None`` when it cannot be determined — fewer than two full days,
    or either side constant.
    """
    lag = max(1, int(round(24 * 60 / max(1, int(interval_minutes)))))
    s = pd.to_numeric(pd.Series(on_grid), errors="coerce")
    if lag < 1 or s.size <= 2 * lag:
        return None

    # Remove everything slower than a day before correlating.
    #
    # A raw lag-24h correlation cannot tell a daily rhythm from a trend: any
    # slowly-varying signal correlates with itself at every lag. Measured on
    # the raw form — a pure linear ramp with no cycle at all read 1.000, a
    # random walk 0.968, and a purely WEEKLY rhythm 0.627, all of which would
    # be reported as a daily pattern and push the user toward seasonal metrics
    # and calendar features that cannot help them.
    #
    # Subtracting a one-day centred rolling mean is a high-pass filter at
    # exactly the scale of interest: a full daily cycle averages to ~0 over a
    # day so it survives intact, while a trend, a random walk or a weekly
    # component is tracked by the rolling mean and cancels. `min_periods` lets
    # the filter tolerate the recorder gaps this function exists to survive.
    baseline = s.rolling(lag, center=True, min_periods=max(2, lag // 2)).mean()
    resid = s - baseline

    # A signal with no within-day structure leaves a residual that is pure
    # numerical dust; correlating that yields a meaningless number. Compare
    # against the original scale rather than an absolute floor, so this holds
    # for a sensor in watts and the same sensor in kilowatts.
    ref = float(s.std(skipna=True))
    if not np.isfinite(ref) or ref <= 0:
        return None
    if float(resid.std(skipna=True) or 0.0) < 1e-6 * ref:
        return 0.0

    paired = pd.concat([resid, resid.shift(lag)], axis=1).dropna()
    if len(paired) < 2:
        return None
    a, b = paired.iloc[:, 0], paired.iloc[:, 1]
    if a.std() < 1e-12 or b.std() < 1e-12:
        return None
    r = a.corr(b)
    return None if pd.isna(r) else float(r)


# --- Missingness resolution ------------------------------------------------
#
# Everything below decides what a model is shown where data is absent. Two
# rules, and the split between them is the whole design:
#
#   * A missing **label** means the row cannot be a supervised sample. It is
#     excluded, never imputed. Imputing a label teaches the model something
#     false and then scores it against that fabrication — and because imputed
#     values are smooth, they are unusually easy to predict, so every backend
#     is flattered and the composite ranking starts rewarding whichever model
#     best reproduces the imputation scheme. Conformal bands would calibrate
#     on fabricated residuals for the same reason.
#   * A missing **feature** is masked, flagged and imputed. Imputing a feature
#     adds noise the model can learn to discount, which is what the flag is
#     for.


# Suffix for the companion indicator column. Mirrors
# ``features.MISSING_SUFFIX``; both are pinned equal by a unit test.
MISSING_SUFFIX = '_missing'

# Feature columns ``build_features`` derives from the target itself. Their
# gaps all trace back to one cause — a hole in ``y`` — so they share a single
# indicator instead of each carrying its own. One target gap otherwise emits
# roughly two dozen companions, most of them a handful of non-zero cells in
# tens of thousands of rows, and the *set* of them changes every cycle as the
# history window slides over the gap. A feature matrix whose column list is
# unstable between a retrain and the next forecast is worse than a coarse
# flag: the cached channel order stops matching and the forecast is refused.
TARGET_FEATURE_PREFIXES = ('y_lag_', 'y_rolling_')
TARGET_FEATURE_NAMES = ('y_diff_1',)
TARGET_MISSING_COLUMN = 'y' + MISSING_SUFFIX


def is_target_derived_feature(column: str, target_col: str = 'target') -> bool:
    """Whether ``column`` is a feature computed from the target's own history."""
    if column == target_col:
        return False
    return (
        column.startswith(TARGET_FEATURE_PREFIXES)
        or column in TARGET_FEATURE_NAMES
    )



def is_binary_column(series: pd.Series) -> bool:
    """Whether every observed value of ``series`` is 0 or 1.

    A binary covariate is a step function: upstream it is resampled with
    ``last().ffill()`` under a recorder where "no row" means "did not move".
    An expanding median over such a column returns 0.5 whenever an even
    number of prior observations splits evenly — a value the model never
    sees in any observed row of that channel, and meaningless for a state
    that is either on or off.
    """
    obs = series.dropna()
    if obs.empty:
        return False
    return bool(np.isin(obs.to_numpy(), (0.0, 1.0)).all())


def causal_impute(
    series: pd.Series,
    method: str = 'median',
) -> Tuple[pd.Series, pd.Series]:
    """
    Fill a feature column's gaps using only observations that precede them.

    ``method='hold'`` carries the last prior observation forward instead of
    taking an expanding median — equally leak-free, and the only in-domain
    answer for a binary channel.

    Returns ``(filled, imputed_mask)`` where ``imputed_mask`` is True exactly
    where a value was invented.

    Imputing with a statistic computed over the whole window would leak
    test-fold information into training, because the CV harness splits
    *after* preprocessing: a median taken over all of 2026 is partly a
    summary of the fold being scored. An expanding median over strictly
    prior observations is leak-free by construction and, unlike a per-fold
    statistic, gives the same answer no matter how the folds are drawn.

    Leading gaps have no prior observation, so they take the first observed
    value — a single scalar drawn from the boundary. That is a small, real
    leak and it is accepted deliberately: the flag is 1 across the whole
    leading region, so the model has an explicit signal to discount the
    column there. It is recorded here so it is not mistaken for an oversight.

    A column with no observations at all cannot be imputed from itself; it
    is filled with 0.0 and flagged everywhere, which is what the caller
    wants for a covariate that returned no usable history.
    """
    missing = series.isna()
    if not missing.any():
        return series, missing

    observed = series.dropna()
    if observed.empty:
        # Nothing to impute from. 0.0 with the flag raised for every row is
        # honest: the column carries no information and says so.
        return series.fillna(0.0), missing

    # ``expanding().median()`` at row t includes row t; the shift makes it
    # strictly prior. NaNs are skipped, so the statistic is over observed
    # values only.
    #
    # Only the prefix up to the last gap is ever read, and the expanding
    # median is the expensive part of the whole missingness step — on a
    # two-year half-hourly window it is most of the cost, and it runs on
    # every forecast tick. A gap early in a long window then costs a
    # fraction of the full pass instead of all of it.
    last_gap = int(np.flatnonzero(missing.to_numpy())[-1])
    head = series.iloc[: last_gap + 1]
    if method == 'hold':
        prior = head.ffill().shift(1)
    else:
        prior = head.expanding().median().shift(1)
    filled = series.copy()
    filled.iloc[: last_gap + 1] = head.fillna(prior)
    # Leading region — no prior observation existed.
    filled = filled.fillna(float(observed.iloc[0]))
    return filled, missing


def _interaction_base(
    column: str, frame_columns, exclude=(),
) -> Optional[Tuple[str, str]]:
    """Split ``<base>_x_hour_sin`` into ``(base, 'hour_sin')`` when both exist.

    ``build_features`` emits one interaction pair per covariate. Their NaNs
    are exactly the base column's NaNs, so a separate indicator for each
    would triple the column cost of a gappy covariate and say nothing new —
    and the honest imputed value for the interaction is the imputed base
    times the (always known) time term, not a median of the product.
    """
    if column in exclude:
        # A covariate of the source frame, not something build_features
        # produced. Rebuilding it as base x factor would overwrite every
        # one of its real measurements, not just its gaps.
        return None
    for factor in ('hour_sin', 'hour_cos'):
        suffix = f'_x_{factor}'
        if column.endswith(suffix) and factor in frame_columns:
            base = column[: -len(suffix)]
            if base in frame_columns:
                return base, factor
    return None


def resolve_missingness(
    frame: pd.DataFrame,
    target_col: str,
    warmup_rows: int,
    missing_suffix: str = MISSING_SUFFIX,
    required_indicators: Optional[Sequence[str]] = None,
    source_columns: Optional[Sequence[str]] = None,
    empty_fill: Optional[dict] = None,
) -> Tuple[pd.DataFrame, dict]:
    """
    Turn a feature frame built on a complete grid into supervised rows.

    Expects ``frame`` to span an unbroken time grid — features built before
    any row was deleted, so ``shift(k)`` is a true time offset. Performs, in
    order:

    1. **Impute features** over the whole grid, causally (see
       :func:`causal_impute`), recording which cells were invented.
    2. **Drop warm-up rows** — the leading rows whose features are
       structurally undefined for want of history, not missing from the
       data. See :func:`ml_forecast_lab.features.feature_warmup_rows`.
    3. **Drop label gaps** — rows whose target is NaN. These can never be
       supervised samples and their labels are never invented.
    4. **Emit indicators** — a ``<name>_missing`` companion column, 1 where
       the cell was imputed and 0 elsewhere, for each covariate that still
       has an imputed cell among the surviving rows, plus a single
       ``y_missing`` covering every target-derived feature. A covariate with
       no gaps gains no companion, so a complete experiment gains no columns
       at all and its matrix is unchanged.

    Parameters
    ----------
    frame : pd.DataFrame
        Features plus ``target_col`` plus covariates, on a complete grid.
    target_col : str
        The label column. Never imputed, never flagged.
    warmup_rows : int
        Leading rows to drop before anything else is judged.
    missing_suffix : str, default '_missing'
        Suffix for the companion indicator columns.
    required_indicators : sequence of str, optional
        Emit exactly these indicator columns, in this order, instead of the
        ones the data happens to call for — zero-filled where nothing was
        imputed. Inference passes the set the trained model was fitted on,
        because which columns have gaps is a property of the *window*: a
        history window that slides past an outage between a retrain and the
        next forecast would otherwise change the feature matrix's shape out
        from under a cached model. Anything measured but not required is
        still imputed, just not reported to the model, and is named in the
        report's ``dropped_indicators``.
    source_columns : sequence of str, optional
        Columns that came from the data rather than from
        ``build_features`` — the covariates. Named so that a covariate
        called e.g. ``foo_x_hour_sin`` is not mistaken for the interaction
        term of a covariate called ``foo`` and overwritten with the
        product of the two.

    Returns
    -------
    (pd.DataFrame, dict)
        The supervised frame, and a report with ``grid_rows``,
        ``warmup_rows``, ``label_gap_rows``, ``supervised_rows``,
        ``imputed_cells`` (per column, counted over surviving rows),
        ``indicator_cols``, ``dropped_indicators``, ``empty_cols``,
        ``label_gap_spans``, and — for the sequence-model path —
        ``window_frame`` and ``window_label_mask``. The window frame is
        the complete grid from the warm-up anchor onward, fully imputed
        (target included, causally), so windows built over it are true
        time spans; its label mask is True exactly where the label was
        measured. Its ``y_missing`` column, when emitted, is per-row —
        "the y at this row is invented" — where the supervised frame's is
        the aggregate over target-derived features, because each frame's
        consumer reads the target differently.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError('frame must be a pandas DataFrame')
    if target_col not in frame.columns:
        raise ValueError(f'target_col {target_col!r} not in frame.columns')

    n_rows = len(frame)
    warmup_rows = int(max(0, min(int(warmup_rows), n_rows)))

    report: dict = {
        'grid_rows': n_rows,
        'warmup_rows': warmup_rows,
        'label_gap_rows': 0,
        'supervised_rows': 0,
        'imputed_cells': {},
        'indicator_cols': [],
        'dropped_indicators': [],
        'empty_cols': [],
        'filled_cols': {},
        'label_gap_spans': [],
    }
    if n_rows == 0:
        empty = frame.copy()
        report['window_frame'] = empty
        report['window_label_mask'] = pd.Series(dtype=bool)
        return empty, report

    out = frame.copy()
    columns = list(out.columns)
    frame_columns = set(columns)
    source_columns = set(source_columns or ())

    # --- 1. Impute features causally, over the whole grid ------------------
    #
    # Over the whole grid, not over the surviving rows: a row that cannot be
    # a supervised sample (its label is missing) still holds perfectly good
    # *feature* observations, and dropping it first would hide them from the
    # expanding statistic. Strictly-prior is preserved either way.
    masks: dict = {}
    deferred_interactions: list = []
    for col in columns:
        if col == target_col:
            continue
        series = out[col]
        if not series.isna().any():
            continue
        interaction = _interaction_base(col, frame_columns, source_columns)
        if interaction is not None:
            # Handled after the base column is imputed.
            deferred_interactions.append((col, interaction))
            continue
        if series.notna().sum() == 0:
            report['empty_cols'].append(col)
            if empty_fill and col in empty_fill:
                # No observation in this window, but the model's own training
                # window had some: their causal statistic is still strictly
                # prior, so it is the honest fill. Flagged everywhere.
                out[col] = series.fillna(float(empty_fill[col]))
                masks[col] = series.isna()
                report['filled_cols'][col] = float(empty_fill[col])
                continue
        filled, mask = causal_impute(
            series, method='hold' if is_binary_column(series) else 'median',
        )
        out[col] = filled
        masks[col] = mask

    for col, (base, factor) in deferred_interactions:
        # Rebuild from the imputed base rather than imputing the product, so
        # the interaction stays exactly base x factor at every row — the same
        # identity build_features guarantees.
        out[col] = out[base] * out[factor]
        if out[col].isna().any():
            filled, mask = causal_impute(out[col])
            out[col] = filled
            masks[col] = mask

    # --- 2 & 3. Select supervised rows ------------------------------------
    #
    # Warm-up is counted from the first *measured* label, not from row 0.
    # A window that opens with a target outage has no history behind it
    # either, so the rows just after that outage are warm-up in exactly the
    # sense this drops for — and treating them as a gap instead would send
    # every target-derived feature down `causal_impute`'s leading branch,
    # which fills from the first observed value. For `y_lag_k` that value
    # IS a later label, so the first supervised row would be handed its own
    # answer as a feature.
    label_missing = out[target_col].isna().to_numpy()
    keep = np.ones(n_rows, dtype=bool)
    measured = np.flatnonzero(~label_missing)
    first_measured = int(measured[0]) if measured.size else n_rows
    if warmup_rows or first_measured:
        keep[: min(n_rows, first_measured + warmup_rows)] = False
    report['warmup_rows'] = int(min(n_rows, first_measured + warmup_rows))

    report['label_gap_rows'] = int((label_missing & keep).sum())
    report['label_gap_spans'] = _describe_gap_spans(
        out.index, label_missing & keep,
    )
    keep &= ~label_missing

    # The pre-selection frame, kept for the window frame below. `.loc[keep]`
    # allocates a new object, so this is a reference, not a copy.
    grid_imputed = out
    anchor = report['warmup_rows']

    # Explicit copy: with `grid_imputed` still holding the parent, a bare
    # .loc[keep] would be a pandas child view and every indicator write
    # below would raise SettingWithCopyWarning.
    out = out.loc[keep].copy()
    report['supervised_rows'] = len(out)

    # --- 4. Emit indicators for surviving gaps ----------------------------
    #
    # Decided after the row selection, not before: a column whose only NaNs
    # sat in the warm-up region has nothing left to flag, and a constant-zero
    # indicator is pure noise. This is also what keeps a gap-free experiment
    # bit-identical — no surviving imputed cell, no new column.
    n_keep = int(keep.sum())
    candidates: dict = {}
    grid_candidates: dict = {}
    target_flag = np.zeros(n_keep, dtype=bool)
    for col in columns:
        mask = masks.get(col)
        if mask is None:
            continue
        grid_mask = mask.to_numpy()
        surviving = grid_mask[keep]
        n_imputed = int(surviving.sum())
        if n_imputed == 0:
            continue
        report['imputed_cells'][col] = n_imputed
        if is_target_derived_feature(col, target_col):
            # Folded into the one aggregate flag — see TARGET_FEATURE_PREFIXES.
            target_flag |= surviving
            continue
        name = f'{col}{missing_suffix}'
        if name in frame_columns:
            # A real covariate already owns that name. Never silently
            # overwrite it — the collision is astronomically unlikely but
            # a clobbered covariate would be invisible.
            name = f'{col}{missing_suffix}_flag'
            logger.warning(
                "Indicator column for %r collided with an existing column; "
                "using %r instead.", col, name,
            )
        candidates[name] = surviving
        grid_candidates[name] = grid_mask

    # The window frame's target flag is per-row — "the y at THIS row is
    # invented" — because a sequence model consumes raw y directly, not
    # the lag columns the supervised frame's aggregate flag describes. A
    # label gap that survives into the window span therefore also forces
    # the indicator into existence, even when (as with a trailing outage)
    # no surviving row carries a flagged lag.
    if target_flag.any() or bool((label_missing[anchor:]).any()):
        candidates[TARGET_MISSING_COLUMN] = target_flag
        grid_candidates[TARGET_MISSING_COLUMN] = label_missing

    if required_indicators is None:
        emit = list(candidates)
    else:
        emit = list(required_indicators)
        report['dropped_indicators'] = [
            name for name in candidates if name not in set(emit)
        ]
        if report['dropped_indicators']:
            logger.warning(
                "Missingness indicators %s were measured but are not in the "
                "trained model's feature set; their gaps are imputed but "
                "unflagged for this cycle.", report['dropped_indicators'],
            )

    zeros = np.zeros(n_keep, dtype=np.float32)
    for name in emit:
        values = candidates.get(name)
        if values is None and name in frame_columns:
            # A pinned name that this frame did not measure a gap for AND
            # that is a real column of the input. Zero-filling it would
            # overwrite live measurements with a constant the model never
            # trained on — the exact train/serve skew the pin exists to
            # prevent. The column is already present and correct, so leave
            # it alone.
            logger.warning(
                "Indicator %r is also a data column in this frame; leaving "
                "its measured values in place rather than zero-filling it.",
                name,
            )
            report['indicator_cols'].append(name)
            continue
        out[name] = zeros if values is None else values.astype(np.float32)
        report['indicator_cols'].append(name)

    # --- 5. Window frame for sequence backends ----------------------------
    #
    # Sequence models window over consecutive rows of raw y, so handing
    # them the supervised frame silently time-warps every window that
    # spans a label gap: 48 rows of "24 hours" quietly become 24 hours
    # plus the outage. They get the complete grid instead — warm-up
    # trimmed, every feature imputed, and the target causally imputed the
    # same way the recursive lag buffer is seeded — with a per-row label
    # mask so the window builder can refuse to read an invented value as
    # a *label*. Window contents are features and may be imputed; the
    # horizon values a window is scored against are labels and never are.
    #
    # On a gap-free frame this is row-for-row identical to the supervised
    # frame, which is what keeps windows bit-identical there.
    win = grid_imputed.iloc[anchor:].copy()
    if label_missing.any():
        y_input, _ = causal_impute(frame[target_col])
        win[target_col] = y_input.iloc[anchor:]
    win_zeros = np.zeros(len(win), dtype=np.float32)
    for name in report['indicator_cols']:
        grid_vals = grid_candidates.get(name)
        if grid_vals is None:
            if name in frame_columns:
                # Same rule as above: a real data column keeps its values.
                continue
            win[name] = win_zeros
        else:
            win[name] = grid_vals[anchor:].astype(np.float32)
    report['window_frame'] = win
    report['window_label_mask'] = pd.Series(
        ~label_missing[anchor:], index=win.index,
    )

    return out, report


def _describe_gap_spans(index, mask, limit: int = 3) -> list:
    """Summarise a boolean mask as contiguous runs, longest first.

    Returns at most ``limit`` entries of ``(start, end, n_rows)``. Used to
    make the target-gap warning name the actual outage rather than just
    counting rows.
    """
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return []
    spans = []
    start = None
    for i, flag in enumerate(mask):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            spans.append((start, i - 1))
            start = None
    if start is not None:
        spans.append((start, len(mask) - 1))
    spans.sort(key=lambda s: s[1] - s[0], reverse=True)
    out = []
    for lo, hi in spans[:limit]:
        try:
            out.append((index[lo], index[hi], hi - lo + 1))
        except Exception:  # pragma: no cover - non-indexable index
            out.append((lo, hi, hi - lo + 1))
    return out
