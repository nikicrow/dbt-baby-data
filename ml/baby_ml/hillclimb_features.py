"""Strictly-causal engineered features for the hill-climb activity task.

Every feature is computed ONLY from events with ``start_time <= prediction_time``,
and for completed durations / ends ONLY from events with ``end_time <= prediction_time``.
The current in-progress session's ``end_time`` is never used: completed-event
arrays are filtered by ``end_time <= t`` (and ``end_time > start_time``), so an
ongoing session simply has not entered those arrays yet.

Performance: per baby, prediction rows are processed in ascending time order.
Simple recency / count features use ``np.searchsorted`` on pre-sorted numpy
arrays. The rolling medians use sliding sorted lists (``bisect.insort``
/ removal) with entry/exit pointers, so each gap/duration enters and leaves
the window exactly once -- exact, and fast for all 86,990 rows.

The rolling personal baselines are window-parameterised via
``baseline_window_days`` (default ``14``, preserving the original column
names ``*_14d`` / ``recent_14d_*``). An ``int`` uses the strictly causal
window ``[t - window_days, t]``; ``None`` uses the expanding window
``[first_event, t]``. ``compute_causal_baselines_for_window`` exposes the
same computation under generic, window-agnostic column names.
"""

import bisect

import numpy as np
import pandas as pd

from baby_ml.activity import FEATURES

_NS_PER_MIN = 60e9
_NS_PER_DAY = 86400e9
_NS_PER_14D = 14 * _NS_PER_DAY
_NS_PER_24H = 24 * 3600e9
_I_NAT = np.iinfo(np.int64).min

NEW_FEATURES: tuple[str, ...] = (
    # 1. True recency & last completed sessions
    "minutes_since_sleep_end",
    "last_sleep_duration_min",
    "last_sleep_was_night",
    "minutes_since_breastfeed_end",
    "last_breastfeed_duration_min",
    "minutes_since_any_event",
    # 2. Circadian & today-so-far
    "sin_hour",
    "cos_hour",
    "minutes_since_morning_wake",
    "naps_today_so_far",
    "nap_minutes_today_so_far",
    "breastfeeds_today_so_far",
    "nappies_today_so_far",
    "sleep_minutes_24h",
    "breastfeed_count_24h",
    "nappy_count_24h",
    # 3. Causal rolling 14-day personal routine baselines & ratios
    "typical_wake_window_14d",
    "wake_window_ratio",
    "typical_feed_interval_14d",
    "feed_interval_ratio",
    "typical_nappy_interval_14d",
    "nappy_interval_ratio",
    "typical_nap_duration_14d",
    "typical_breastfeed_duration_14d",
    "elapsed_vs_typical_session_ratio",
    # 4. Recent daily event rates
    "recent_14d_naps_per_day",
    "recent_14d_feeds_per_day",
    "recent_14d_nappies_per_day",
    # 5. Recent sequence features
    "last_event_code",
    "prev_event_code",
)

ENGINEERED_FEATURES: tuple[str, ...] = tuple(FEATURES) + NEW_FEATURES

_EVENT_CODES = {"nap": 0, "night_sleep": 0, "nappy_change": 1, "breastfeed": 2, "other_feed": 3}


def _median_sorted(values: list[float]) -> float:
    n = len(values)
    if n == 0:
        return float("nan")
    mid = n // 2
    if n % 2:
        return float(values[mid])
    return float((values[mid - 1] + values[mid]) / 2.0)


def _remove_one(sorted_values: list[float], value: float) -> None:
    i = bisect.bisect_left(sorted_values, value)
    if i < len(sorted_values) and sorted_values[i] == value:
        sorted_values.pop(i)


def _cumsum_or_empty(values: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(values)]) if len(values) else np.array([0.0])


def _range_sum(cumsum: np.ndarray, left: int, right: int) -> float:
    """Sum of values[left:right] given a leading-zero cumsum array."""
    return float(cumsum[right] - cumsum[left]) if right > left else 0.0


def _resolve_window_ns(baseline_window_days, window_days_alias=None):
    """Return the window length in ns, or ``None`` for an expanding window."""
    if window_days_alias is not None:
        baseline_window_days = window_days_alias
    if baseline_window_days is None:
        return None
    if isinstance(baseline_window_days, bool) or not isinstance(baseline_window_days, (int, np.integer)):
        raise ValueError(f"baseline_window_days must be a positive int or None, got {baseline_window_days!r}")
    if int(baseline_window_days) <= 0:
        raise ValueError(f"baseline_window_days must be a positive int or None, got {baseline_window_days!r}")
    return int(baseline_window_days) * _NS_PER_DAY


def add_engineered_features(
    df: pd.DataFrame, events: pd.DataFrame,
    baseline_window_days: int | None = 14, **kwargs,
) -> pd.DataFrame:
    """Add strictly-causal engineered features to a hill-climb dataset frame.

    ``baseline_window_days`` parameterises the rolling personal baselines
    (``typical_*_14d``, ``*_ratio``, ``recent_14d_*_per_day`` -- names kept
    for backwards compatibility, values computed over the requested window):
    an ``int`` uses events in ``[t - window_days, t]``; ``None`` uses the
    expanding window ``[first_event, t]``. The ``window_days`` keyword is
    accepted as an alias. Default ``14`` reproduces the original behaviour.
    """
    if "window_days" in kwargs:
        baseline_window_days = kwargs.pop("window_days")
    if kwargs:
        raise TypeError(f"unexpected keyword arguments: {sorted(kwargs)}")
    window_ns = _resolve_window_ns(baseline_window_days)
    out = df.copy()
    for col in NEW_FEATURES:
        if col in ("last_event_code", "prev_event_code"):
            out[col] = -1
        else:
            out[col] = np.nan
    if df.empty or events.empty:
        return out

    events = events.copy()
    events["start_time"] = pd.to_datetime(events["start_time"])
    events["end_time"] = pd.to_datetime(events["end_time"])
    events = events.sort_values(["baby_id", "start_time", "event_id"], kind="mergesort")

    for baby_id, group in df.groupby("baby_id", sort=False):
        baby_events = events.loc[events["baby_id"] == baby_id]
        if baby_events.empty:
            continue
        # Rows for this baby, ascending in time; assign back by original index.
        order = np.argsort(pd.DatetimeIndex(group["prediction_time"]).as_unit("ns").asi8, kind="stable")
        idx_labels = group.index[order]
        t_ns = pd.DatetimeIndex(group["prediction_time"]).as_unit("ns").asi8[order].astype(np.int64)
        states = group["state"].to_numpy()[order]
        elapsed = group["elapsed_minutes"].to_numpy(dtype=float)[order] if "elapsed_minutes" in group else np.full(len(group), np.nan)
        if "local_hour" in group:
            local_hour = group["local_hour"].to_numpy(dtype=float)[order]
        else:
            local_hour = ((t_ns % _NS_PER_DAY) // 3600e9) + ((t_ns % 3600e9) / 3600e9)

        starts = pd.DatetimeIndex(baby_events["start_time"]).as_unit("ns").asi8.astype(np.int64)
        ends = pd.DatetimeIndex(baby_events["end_time"]).as_unit("ns").asi8.astype(np.int64)
        types = baby_events["event_type"].to_numpy()
        start_hours = (starts % _NS_PER_DAY) // 3600e9
        is_sleep = np.isin(types, ["nap", "night_sleep"])
        is_breastfeed = types == "breastfeed"
        is_nappy = types == "nappy_change"
        completed = (ends > starts) & (ends != _I_NAT)
        durations_min = np.where(completed, (ends - starts) / _NS_PER_MIN, np.nan)

        # --- sorted-by-end completed arrays ---------------------------------
        def _by_end(mask: np.ndarray):
            sel = np.flatnonzero(mask)
            sel = sel[np.argsort(ends[sel], kind="stable")]
            return ends[sel], starts[sel], start_hours[sel], durations_min[sel]

        sleep_ends, sleep_starts, sleep_hours, sleep_durs = _by_end(is_sleep & completed)
        sleep_cum = _cumsum_or_empty(sleep_durs)
        bf_ends, bf_starts, _bf_hours, bf_durs = _by_end(is_breastfeed & completed)
        night_mask = (is_sleep & completed) & ((start_hours < 7) | (start_hours >= 18))
        night_ends = ends[np.flatnonzero(night_mask)[np.argsort(ends[np.flatnonzero(night_mask)], kind="stable")]] if night_mask.any() else np.array([], dtype=np.int64)
        daytime_mask = (is_sleep & completed) & (start_hours >= 7) & (start_hours < 18)
        day_ends, _day_starts, _day_hours, day_durs = _by_end(daytime_mask)
        day_cum = _cumsum_or_empty(day_durs)

        # --- sorted-by-start arrays -----------------------------------------
        daytime_sleep_starts = starts[is_sleep & (start_hours >= 7) & (start_hours < 18)]
        bf_starts_arr = starts[is_breastfeed]
        nappy_starts = starts[is_nappy]
        first_start = int(starts[0]) if len(starts) else None
        first_day_start = (first_start // _NS_PER_DAY) * _NS_PER_DAY if first_start is not None else None

        # --- 14-day rolling structures (entry key, exit key, values) --------
        def _gaps(mask: np.ndarray, lo: float, hi: float):
            # Wake windows between consecutive *completed* sleeps. A gap only
            # enters the window once the next sleep has actually ended
            # (end <= t), so no future end_time is ever used. Entry/exit are
            # both keyed on the next sleep's end, sorted ascending.
            sel = np.flatnonzero(mask)  # already start-sorted
            if len(sel) < 2:
                return np.array([], dtype=np.int64), np.array([], dtype=np.int64), np.array([], dtype=float)
            rows = []
            for a, b in zip(sel[:-1], sel[1:]):
                gap = (starts[b] - ends[a]) / _NS_PER_MIN if ends[a] != _I_NAT else np.nan
                if np.isfinite(gap) and lo <= gap <= hi:
                    rows.append((int(ends[b]), float(gap)))
            if not rows:
                return np.array([], dtype=np.int64), np.array([], dtype=np.int64), np.array([], dtype=float)
            rows.sort(key=lambda r: r[0])
            keys = np.array([r[0] for r in rows], dtype=np.int64)
            return keys, keys, np.array([r[1] for r in rows], dtype=float)

        def _start_gaps(mask: np.ndarray, lo: float, hi: float):
            sel = np.flatnonzero(mask)
            if len(sel) < 2:
                return np.array([], dtype=np.int64), np.array([], dtype=np.int64), np.array([], dtype=float)
            next_starts, prev_starts, gaps = [], [], []
            for a, b in zip(sel[:-1], sel[1:]):
                gap = (starts[b] - starts[a]) / _NS_PER_MIN
                if lo <= gap <= hi:
                    next_starts.append(starts[b]); prev_starts.append(starts[a]); gaps.append(float(gap))
            return np.array(next_starts, dtype=np.int64), np.array(prev_starts, dtype=np.int64), np.array(gaps, dtype=float)

        wake_next, wake_prev, wake_gaps = _gaps(is_sleep & completed, 10.0, 720.0)
        feed_next, feed_prev, feed_gaps = _start_gaps(is_breastfeed, 15.0, 720.0)
        nappy_next, nappy_prev, nappy_gaps = _start_gaps(is_nappy, 10.0, 720.0)
        nap_dur_ends, nap_dur_vals = day_ends, day_durs
        bf_dur_ends, bf_dur_vals = bf_ends, bf_durs

        wake_list: list[float] = []; feed_list: list[float] = []
        nappy_list: list[float] = []; nap_list: list[float] = []; bf_list: list[float] = []
        pointers = dict(wake_e=0, wake_x=0, feed_e=0, feed_x=0, nappy_e=0, nappy_x=0,
                        nap_e=0, nap_x=0, bf_e=0, bf_x=0)

        cols: dict[str, list] = {col: [] for col in NEW_FEATURES}
        for t, state, el, lh in zip(t_ns, states, elapsed, local_hour):
            t = int(t)
            # Exit cutoff: exit key < t - window (None => expanding, never exit).
            cutoff = t - window_ns if window_ns is not None else None
            day_start = (t // _NS_PER_DAY) * _NS_PER_DAY

            # Rolling windows: enter by entry key <= t, exit by exit key < cutoff.
            while pointers["wake_e"] < len(wake_next) and wake_next[pointers["wake_e"]] <= t:
                bisect.insort(wake_list, float(wake_gaps[pointers["wake_e"]])); pointers["wake_e"] += 1
            while pointers["wake_x"] < pointers["wake_e"] and cutoff is not None and wake_prev[pointers["wake_x"]] < cutoff:
                _remove_one(wake_list, float(wake_gaps[pointers["wake_x"]])); pointers["wake_x"] += 1
            while pointers["feed_e"] < len(feed_next) and feed_next[pointers["feed_e"]] <= t:
                bisect.insort(feed_list, float(feed_gaps[pointers["feed_e"]])); pointers["feed_e"] += 1
            while pointers["feed_x"] < pointers["feed_e"] and cutoff is not None and feed_prev[pointers["feed_x"]] < cutoff:
                _remove_one(feed_list, float(feed_gaps[pointers["feed_x"]])); pointers["feed_x"] += 1
            while pointers["nappy_e"] < len(nappy_next) and nappy_next[pointers["nappy_e"]] <= t:
                bisect.insort(nappy_list, float(nappy_gaps[pointers["nappy_e"]])); pointers["nappy_e"] += 1
            while pointers["nappy_x"] < pointers["nappy_e"] and cutoff is not None and nappy_prev[pointers["nappy_x"]] < cutoff:
                _remove_one(nappy_list, float(nappy_gaps[pointers["nappy_x"]])); pointers["nappy_x"] += 1
            while pointers["nap_e"] < len(nap_dur_ends) and nap_dur_ends[pointers["nap_e"]] <= t:
                bisect.insort(nap_list, float(nap_dur_vals[pointers["nap_e"]])); pointers["nap_e"] += 1
            while pointers["nap_x"] < pointers["nap_e"] and cutoff is not None and nap_dur_ends[pointers["nap_x"]] < cutoff:
                _remove_one(nap_list, float(nap_dur_vals[pointers["nap_x"]])); pointers["nap_x"] += 1
            while pointers["bf_e"] < len(bf_dur_ends) and bf_dur_ends[pointers["bf_e"]] <= t:
                bisect.insort(bf_list, float(bf_dur_vals[pointers["bf_e"]])); pointers["bf_e"] += 1
            while pointers["bf_x"] < pointers["bf_e"] and cutoff is not None and bf_dur_ends[pointers["bf_x"]] < cutoff:
                _remove_one(bf_list, float(bf_dur_vals[pointers["bf_x"]])); pointers["bf_x"] += 1

            typ_wake = _median_sorted(wake_list)
            typ_feed = _median_sorted(feed_list)
            typ_nappy = _median_sorted(nappy_list)
            typ_nap = _median_sorted(nap_list)
            typ_bf = _median_sorted(bf_list)

            # Last completed sleep / breastfeed (end <= t).
            si = int(np.searchsorted(sleep_ends, t, side="right")) - 1
            if state == "sleep":
                min_since_sleep_end = 0.0
            elif si >= 0:
                min_since_sleep_end = (t - int(sleep_ends[si])) / _NS_PER_MIN
            else:
                min_since_sleep_end = np.nan
            last_sleep_dur = float(sleep_durs[si]) if si >= 0 else np.nan
            last_sleep_night = float(1.0 if (int(sleep_hours[si]) < 7 or int(sleep_hours[si]) >= 18) else 0.0) if si >= 0 else np.nan

            bi = int(np.searchsorted(bf_ends, t, side="right")) - 1
            if state == "breastfeed":
                min_since_bf_end = 0.0
            elif bi >= 0:
                min_since_bf_end = (t - int(bf_ends[bi])) / _NS_PER_MIN
            else:
                min_since_bf_end = np.nan
            last_bf_dur = float(bf_durs[bi]) if bi >= 0 else np.nan

            ai = int(np.searchsorted(starts, t, side="right")) - 1
            min_since_any = (t - int(starts[ai])) / _NS_PER_MIN if ai >= 0 else np.nan

            # Morning wake: latest night sleep ending in [t-24h, t].
            ni = int(np.searchsorted(night_ends, t, side="right")) - 1
            min_since_morning = (t - int(night_ends[ni])) / _NS_PER_MIN if ni >= 0 and int(night_ends[ni]) >= t - _NS_PER_24H else np.nan

            # Today-so-far counts (starts in [day_start, t]).
            def _today(arr: np.ndarray) -> int:
                return int(np.searchsorted(arr, t, side="right") - np.searchsorted(arr, day_start, side="left"))

            naps_today = _today(daytime_sleep_starts)
            if state == "sleep" and ai >= 0 and is_sleep[ai] and 7 <= int(start_hours[ai]) < 18 and int(starts[ai]) >= day_start:
                naps_today -= 1
            feeds_today = _today(bf_starts_arr)
            if state == "breastfeed" and ai >= 0 and is_breastfeed[ai] and int(starts[ai]) >= day_start:
                feeds_today -= 1
            nappies_today = _today(nappy_starts)

            nap_min_today = _range_sum(day_cum, int(np.searchsorted(day_ends, day_start, side="left")),
                                       int(np.searchsorted(day_ends, t, side="right")))
            sleep_24h = _range_sum(sleep_cum, int(np.searchsorted(sleep_ends, t - _NS_PER_24H, side="right")),
                                   int(np.searchsorted(sleep_ends, t, side="right")))
            bf_24h = int(np.searchsorted(bf_starts_arr, t, side="right") - np.searchsorted(bf_starts_arr, t - _NS_PER_24H, side="right"))
            nappy_24h = int(np.searchsorted(nappy_starts, t, side="right") - np.searchsorted(nappy_starts, t - _NS_PER_24H, side="right"))

            # Start-based recency for ratios (same definition as baseline columns).
            bfi = int(np.searchsorted(bf_starts_arr, t, side="right")) - 1
            min_since_bf_start = (t - int(bf_starts_arr[bfi])) / _NS_PER_MIN if bfi >= 0 else np.nan
            npi = int(np.searchsorted(nappy_starts, t, side="right")) - 1
            min_since_nappy_start = (t - int(nappy_starts[npi])) / _NS_PER_MIN if npi >= 0 else np.nan

            if state == "sleep" and np.isfinite(el) and np.isfinite(typ_nap):
                elapsed_ratio = float(el / typ_nap)
            elif state == "breastfeed" and np.isfinite(el) and np.isfinite(typ_bf):
                elapsed_ratio = float(el / typ_bf)
            else:
                elapsed_ratio = np.nan

            # Daily rates over (t-window, t]; expanding when window is None.
            def _rate(arr: np.ndarray) -> float:
                if first_day_start is None:
                    return np.nan
                elapsed_days = max(1, int((day_start - first_day_start) // _NS_PER_DAY))
                if window_ns is None:
                    denom = elapsed_days
                    count = int(np.searchsorted(arr, t, side="right"))
                else:
                    denom = min(int(baseline_window_days), elapsed_days)
                    count = int(np.searchsorted(arr, t, side="right") - np.searchsorted(arr, t - window_ns, side="right"))
                return float(count / denom)

            # Last / prev event codes, excluding the active session itself.
            last_idx, prev_idx = ai, ai - 1
            if state != "between_events" and ai >= 0 and int(starts[ai]) <= t and (int(ends[ai]) == _I_NAT or int(ends[ai]) > t):
                last_idx, prev_idx = ai - 1, ai - 2
            last_code = _EVENT_CODES.get(str(types[last_idx]), -1) if last_idx >= 0 else -1
            prev_code = _EVENT_CODES.get(str(types[prev_idx]), -1) if prev_idx >= 0 else -1

            cols["minutes_since_sleep_end"].append(min_since_sleep_end)
            cols["last_sleep_duration_min"].append(last_sleep_dur)
            cols["last_sleep_was_night"].append(last_sleep_night)
            cols["minutes_since_breastfeed_end"].append(min_since_bf_end)
            cols["last_breastfeed_duration_min"].append(last_bf_dur)
            cols["minutes_since_any_event"].append(min_since_any)
            cols["sin_hour"].append(float(np.sin(2 * np.pi * lh / 24.0)))
            cols["cos_hour"].append(float(np.cos(2 * np.pi * lh / 24.0)))
            cols["minutes_since_morning_wake"].append(min_since_morning)
            cols["naps_today_so_far"].append(float(naps_today))
            cols["nap_minutes_today_so_far"].append(float(nap_min_today))
            cols["breastfeeds_today_so_far"].append(float(feeds_today))
            cols["nappies_today_so_far"].append(float(nappies_today))
            cols["sleep_minutes_24h"].append(float(sleep_24h))
            cols["breastfeed_count_24h"].append(float(bf_24h))
            cols["nappy_count_24h"].append(float(nappy_24h))
            cols["typical_wake_window_14d"].append(typ_wake)
            cols["wake_window_ratio"].append(float(min_since_sleep_end / typ_wake) if np.isfinite(min_since_sleep_end) and np.isfinite(typ_wake) and typ_wake else np.nan)
            cols["typical_feed_interval_14d"].append(typ_feed)
            cols["feed_interval_ratio"].append(float(min_since_bf_start / typ_feed) if np.isfinite(min_since_bf_start) and np.isfinite(typ_feed) and typ_feed else np.nan)
            cols["typical_nappy_interval_14d"].append(typ_nappy)
            cols["nappy_interval_ratio"].append(float(min_since_nappy_start / typ_nappy) if np.isfinite(min_since_nappy_start) and np.isfinite(typ_nappy) and typ_nappy else np.nan)
            cols["typical_nap_duration_14d"].append(typ_nap)
            cols["typical_breastfeed_duration_14d"].append(typ_bf)
            cols["elapsed_vs_typical_session_ratio"].append(elapsed_ratio)
            cols["recent_14d_naps_per_day"].append(_rate(daytime_sleep_starts))
            cols["recent_14d_feeds_per_day"].append(_rate(bf_starts_arr))
            cols["recent_14d_nappies_per_day"].append(_rate(nappy_starts))
            cols["last_event_code"].append(int(last_code))
            cols["prev_event_code"].append(int(prev_code))

        for col in NEW_FEATURES:
            out.loc[idx_labels, col] = np.array(cols[col], dtype=float if col not in ("last_event_code", "prev_event_code") else np.int64)
    return out


# Generic (window-agnostic) names for the rolling baselines, mapped from the
# canonical ``*_14d`` / ``recent_14d_*`` columns computed above.
_BASELINE_GENERIC: dict[str, str] = {
    "typical_wake_window": "typical_wake_window_14d",
    "typical_feed_interval": "typical_feed_interval_14d",
    "typical_nappy_interval": "typical_nappy_interval_14d",
    "typical_nap_duration": "typical_nap_duration_14d",
    "typical_breastfeed_duration": "typical_breastfeed_duration_14d",
    "recent_naps_per_day": "recent_14d_naps_per_day",
    "recent_feeds_per_day": "recent_14d_feeds_per_day",
    "recent_nappies_per_day": "recent_14d_nappies_per_day",
}
_BASELINE_RATIOS: tuple[str, ...] = (
    "wake_window_ratio", "feed_interval_ratio", "nappy_interval_ratio",
    "elapsed_vs_typical_session_ratio",
)


def compute_causal_baselines_for_window(
    df: pd.DataFrame, events: pd.DataFrame, window_days: int | None,
) -> pd.DataFrame:
    """Strictly causal rolling personal baselines for one lookback window.

    ``window_days`` is an ``int`` (e.g. ``7``, ``14``, ``60``) for the window
    ``[t - window_days, t]``, or ``None`` for the expanding window
    ``[first_event, t]``. Returns a DataFrame aligned to ``df``'s index with
    generic columns (``typical_wake_window``, ``typical_feed_interval``,
    ``typical_nappy_interval``, ``typical_nap_duration``,
    ``typical_breastfeed_duration``, the ``*_ratio`` columns and
    ``recent_*_per_day``) plus the canonical ``*_14d`` / ``recent_14d_*``
    aliases holding the same values. Only events with ``start_time <= t``
    (and, for durations/gaps, ``end_time <= t``) are ever used.
    """
    enriched = add_engineered_features(df, events, baseline_window_days=window_days)
    out = pd.DataFrame(index=enriched.index)
    for generic, canonical in _BASELINE_GENERIC.items():
        out[generic] = enriched[canonical]
    for col in _BASELINE_RATIOS:
        out[col] = enriched[col]
    for canonical in list(_BASELINE_GENERIC.values()) + list(_BASELINE_RATIOS):
        out[canonical] = enriched[canonical]
    return out


def attach_recent_event_text(panel_df: pd.DataFrame, events: pd.DataFrame, k: int = 4) -> pd.Series:
    """Chronological text of the last ``k`` events with ``start_time <= prediction_time``.

    Sleep is anonymised to ``"sleep"`` (nap/night is not leaked). A duration is
    shown only when ``end_time <= prediction_time``; otherwise the event is
    marked ``"in progress"``. Nappy changes are point events (no duration).
    """
    if panel_df.empty:
        return pd.Series([], index=panel_df.index, name="recent_events_text", dtype=object)
    events = events.copy()
    events["start_time"] = pd.to_datetime(events["start_time"])
    events["end_time"] = pd.to_datetime(events["end_time"])
    values: list[str] = []
    for baby_id, group in panel_df.groupby("baby_id", sort=False):
        timeline = events.loc[events["baby_id"] == baby_id].sort_values(["start_time", "event_id"])
        starts = pd.DatetimeIndex(timeline["start_time"])
        ends = pd.DatetimeIndex(timeline["end_time"])
        types = timeline["event_type"].to_numpy()
        for tick in group["prediction_time"]:
            stop = int(starts.searchsorted(pd.Timestamp(tick), side="right"))
            parts = []
            for i in range(max(0, stop - k), stop):
                label = "sleep" if types[i] in ("nap", "night_sleep") else str(types[i])
                start_str = starts[i].strftime("%H:%M")
                if types[i] == "nappy_change":
                    parts.append(f"{label} {start_str}")
                elif not pd.isna(ends[i]) and ends[i] <= pd.Timestamp(tick) and ends[i] > starts[i]:
                    dur = int(round((ends[i] - starts[i]).total_seconds() / 60))
                    parts.append(f"{label} {start_str}-{ends[i].strftime('%H:%M')} ({dur} min)")
                else:
                    parts.append(f"{label} {start_str} (in progress)")
            values.append("; ".join(parts) if parts else "none recorded")
    # groupby preserves within-group order but not global order; rebuild by index.
    # Recompute in panel order using a per-row lookup is unnecessary: groupby
    # with sort=False iterates groups in first-appearance order, and rows
    # within a group in panel order, so values align with the concatenated
    # groups. To be safe, rebuild explicitly:
    result = pd.Series(index=panel_df.index, dtype=object)
    pos = 0
    for _baby, group in panel_df.groupby("baby_id", sort=False):
        for idx in group.index:
            result.at[idx] = values[pos]
            pos += 1
    return result.rename("recent_events_text")


def verify_no_future_leakage(events: pd.DataFrame, n_checks: int = 20) -> bool:
    """Assert engineered features are unchanged when future events are hidden.

    Builds the full dataset, samples ``n_checks`` rows, truncates ``events``
    to ``start_time <= t`` (clearing ``end_time > t`` to ``NaT``), recomputes
    features for that single row, and asserts equality with the full-table
    features. Raises ``AssertionError`` on any mismatch.
    """
    from baby_ml.hillclimb import build_hillclimb_dataset

    full = add_engineered_features(build_hillclimb_dataset(events), events)
    rng = np.random.default_rng(42)
    positions = rng.choice(len(full), size=min(n_checks, len(full)), replace=False)
    for pos in positions:
        row = full.iloc[int(pos)]
        t = pd.Timestamp(row["prediction_time"])
        truncated = events.loc[pd.to_datetime(events["start_time"]) <= t].copy()
        truncated.loc[pd.to_datetime(truncated["end_time"]) > t, "end_time"] = pd.NaT
        single = add_engineered_features(full.iloc[[int(pos)]].copy(), truncated)
        for col in NEW_FEATURES:
            a, b = row[col], single.iloc[0][col]
            if pd.isna(a) and pd.isna(b):
                continue
            if pd.isna(a) or pd.isna(b) or abs(float(a) - float(b)) > 1e-9 + 1e-9 * abs(float(a)):
                raise AssertionError(f"leakage at {t} ({row['baby_id']}): {col} full={a!r} truncated={b!r}")
    return True
