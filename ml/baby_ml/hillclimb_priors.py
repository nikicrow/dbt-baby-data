"""Strictly-causal survival & transition priors + KNN recent few-shot examples.

Iteration 5. All priors for a row at time ``t`` use only information that is
strictly finished before the relevant cutoff:

* session survival: completed sessions with ``end_time < t - 60m`` (and
  ``end_time >= t - prior_window_days``);
* ``next_activity`` / ``time_to_next`` transition priors: labelled rows with
  ``prediction_time < t - 90m`` (and ``>= t - prior_window_days``), so the
  60-minute outcome window of a source row has closed strictly before ``t``.

Cutoffs are exclusive (``<``) so that :func:`verify_prior_causality`, which
truncates events / source rows at ``>=`` the cutoff, reproduces the full
computation exactly.
"""

from __future__ import annotations

from math import isfinite
from typing import Any

import numpy as np
import pandas as pd

from baby_ml.hillclimb_states import state_focused_narrative

PRIOR_FEATURES: tuple[str, ...] = (
    "cond_surv_remaining_median",
    "cond_surv_p_0_to_5",
    "cond_surv_p_5_to_15",
    "cond_surv_p_15_to_30",
    "cond_surv_p_over_30",
    "prior_p_nap",
    "prior_p_nappy_change",
    "prior_p_breastfeed",
    "prior_p_play",
    "prior_t_0_to_15",
    "prior_t_15_to_30",
    "prior_t_30_to_60",
    "prior_t_over_60",
)

_NEXT_CLASSES: tuple[str, ...] = ("nap", "nappy_change", "breastfeed", "play")
_TIME_CLASSES: tuple[str, ...] = ("0_to_15", "15_to_30", "30_to_60", "over_60")
_PRIOR_P_COLS: tuple[str, ...] = tuple(f"prior_p_{c}" for c in _NEXT_CLASSES)
_PRIOR_T_COLS: tuple[str, ...] = tuple(f"prior_t_{c}" for c in _TIME_CLASSES)
_SURV_COLS: tuple[str, ...] = (
    "cond_surv_remaining_median",
    "cond_surv_p_0_to_5",
    "cond_surv_p_5_to_15",
    "cond_surv_p_15_to_30",
    "cond_surv_p_over_30",
)

_NS_PER_MIN = 60e9
_NS_PER_DAY = 86400e9
_I_NAT = np.iinfo(np.int64).min

_KNN_FEATURES: tuple[str, ...] = (
    "sin_hour",
    "cos_hour",
    "wake_window_ratio",
    "feed_interval_ratio",
    "nappy_interval_ratio",
    "elapsed_minutes",
    "minutes_since_sleep_end",
    "minutes_since_nappy_change",
)


def _hour_bin(hour: float) -> int:
    """6 buckets: 0-6, 6-9, 9-12, 12-15, 15-18, 18-24."""
    if hour < 6:
        return 0
    if hour < 9:
        return 1
    if hour < 12:
        return 2
    if hour < 15:
        return 3
    if hour < 18:
        return 4
    return 5


def _ns(index: pd.DatetimeIndex) -> np.ndarray:
    return pd.DatetimeIndex(index).as_unit("ns").asi8.astype(np.int64)


def _survival_features(
    df: pd.DataFrame, events: pd.DataFrame, prior_window_days: int,
) -> pd.DataFrame:
    """Conditional session survival for ``sleep`` / ``breastfeed`` rows."""
    out = pd.DataFrame(np.nan, index=df.index, columns=list(_SURV_COLS), dtype=float)
    if df.empty or events.empty:
        return out
    window_ns = int(prior_window_days) * _NS_PER_DAY
    cutoff_ns = 60 * _NS_PER_MIN  # end_time < t - 60m

    ev = events.copy()
    ev["start_time"] = pd.to_datetime(ev["start_time"])
    ev["end_time"] = pd.to_datetime(ev["end_time"])
    ev = ev.sort_values(["baby_id", "start_time", "event_id"], kind="mergesort")

    for baby_id, group in df.groupby("baby_id", sort=False):
        baby_events = ev.loc[ev["baby_id"] == baby_id]
        if baby_events.empty:
            continue
        starts = _ns(pd.DatetimeIndex(baby_events["start_time"]))
        ends = _ns(pd.DatetimeIndex(baby_events["end_time"]))
        types = baby_events["event_type"].to_numpy()
        start_hours = (starts % int(_NS_PER_DAY)) // 3600_000_000_000
        completed = (ends > starts) & (ends != _I_NAT)
        durations = np.where(completed, (ends - starts) / _NS_PER_MIN, np.nan)

        # Per-type completed-session arrays sorted by end_time.
        def _by_end(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            sel = np.flatnonzero(mask)
            sel = sel[np.argsort(ends[sel], kind="stable")]
            return ends[sel], durations[sel]

        daytime_sleep = completed & np.isin(types, ["nap", "night_sleep"]) & (start_hours >= 7) & (start_hours < 18)
        sleep_ends, sleep_durs = _by_end(daytime_sleep)
        bf_ends, bf_durs = _by_end(completed & (types == "breastfeed"))

        order = np.argsort(_ns(pd.DatetimeIndex(group["prediction_time"])), kind="stable")
        idx_labels = group.index[order]
        t_ns = _ns(pd.DatetimeIndex(group["prediction_time"]))[order]
        states = group["state"].to_numpy()[order]
        elapsed = (
            group["elapsed_minutes"].to_numpy(dtype=float)[order]
            if "elapsed_minutes" in group else np.full(len(group), np.nan)
        )
        for pos, (idx, t, state, el) in enumerate(zip(idx_labels, t_ns, states, elapsed)):
            if state not in ("sleep", "breastfeed") or not np.isfinite(el):
                continue
            ends_arr, durs_arr = (sleep_ends, sleep_durs) if state == "sleep" else (bf_ends, bf_durs)
            if len(ends_arr) == 0:
                continue
            lo = int(np.searchsorted(ends_arr, t - window_ns, side="left"))
            hi = int(np.searchsorted(ends_arr, t - cutoff_ns, side="left"))  # end_time < t-60m
            if hi <= lo:
                continue
            window_durs = durs_arr[lo:hi]
            survived = window_durs[window_durs > el]
            if len(survived) < 5:
                survived = window_durs
            if len(survived) == 0:
                continue
            remaining = survived - float(el)
            out.at[idx, "cond_surv_remaining_median"] = float(np.median(remaining))
            out.at[idx, "cond_surv_p_0_to_5"] = float(np.mean(remaining <= 5))
            out.at[idx, "cond_surv_p_5_to_15"] = float(np.mean((remaining > 5) & (remaining <= 15)))
            out.at[idx, "cond_surv_p_15_to_30"] = float(np.mean((remaining > 15) & (remaining <= 30)))
            out.at[idx, "cond_surv_p_over_30"] = float(np.mean(remaining > 30))
    return out


def _transition_priors(
    df: pd.DataFrame, prior_window_days: int, target: str, classes: tuple[str, ...],
    out_cols: tuple[str, ...],
) -> pd.DataFrame:
    """Smoothed causal empirical priors for one target, per (baby, state[, hour_bin])."""
    out = pd.DataFrame(np.nan, index=df.index, columns=list(out_cols), dtype=float)
    if df.empty or target not in df.columns:
        return out
    window_ns = int(prior_window_days) * _NS_PER_DAY
    cutoff_ns = 90 * _NS_PER_MIN  # source prediction_time < t - 90m
    class_index = {cls: j for j, cls in enumerate(classes)}

    # Source rows: labelled, sorted by time per (baby, state).
    labelled = df[df[target].notna()].copy()
    if labelled.empty:
        return out
    labelled["_t_ns"] = _ns(pd.DatetimeIndex(labelled["prediction_time"]))
    labelled["_hour_bin"] = [
        _hour_bin(int(h)) for h in (pd.DatetimeIndex(labelled["prediction_time"]).hour)
    ]
    labelled["_cls"] = labelled[target].astype(str).map(class_index)

    # Prefix-sum structures per (baby, state) and per (baby, state, hour_bin).
    def _build_grouped(group_cols: list[str]) -> dict:
        structs: dict = {}
        for key, grp in labelled.groupby(group_cols, sort=False):
            grp = grp.sort_values("_t_ns", kind="mergesort")
            times = grp["_t_ns"].to_numpy(dtype=np.int64)
            onehot = np.zeros((len(grp), len(classes)), dtype=float)
            codes = grp["_cls"].to_numpy(dtype=float)
            valid = np.isfinite(codes)
            rows = np.flatnonzero(valid)
            onehot[rows, codes[valid].astype(int)] = 1.0
            structs[key if isinstance(key, tuple) else (key,)] = (times, np.vstack([np.zeros(len(classes)), np.cumsum(onehot, axis=0)]))
        return structs

    state_structs = _build_grouped(["baby_id", "state"])
    hour_structs = _build_grouped(["baby_id", "state", "_hour_bin"])

    def _counts(struct, t: int) -> np.ndarray:
        times, cum = struct
        lo = int(np.searchsorted(times, t - window_ns, side="left"))
        hi = int(np.searchsorted(times, t - cutoff_ns, side="left"))  # < t-90m
        return cum[hi] - cum[lo] if hi > lo else np.zeros(len(classes))

    # Vectorised per query group: searchsorted on the whole query-time array.
    def _counts_vec(struct, t_arr: np.ndarray) -> np.ndarray:
        times, cum = struct
        lo = np.searchsorted(times, t_arr - window_ns, side="left")
        hi = np.searchsorted(times, t_arr - cutoff_ns, side="left")
        return cum[hi] - cum[lo]

    query = df.copy()
    query["_t_ns"] = _ns(pd.DatetimeIndex(query["prediction_time"]))
    query["_hour_bin"] = [_hour_bin(int(h)) for h in pd.DatetimeIndex(query["prediction_time"]).hour]
    for (baby_id, state, hb), grp in query.groupby(["baby_id", "state", "_hour_bin"], sort=False):
        t_arr = grp["_t_ns"].to_numpy(dtype=np.int64)
        hour_struct = hour_structs.get((baby_id, state, hb))
        state_struct = state_structs.get((baby_id, state))
        if hour_struct is None and state_struct is None:
            continue
        hour_counts = _counts_vec(hour_struct, t_arr) if hour_struct is not None else np.zeros((len(grp), len(classes)))
        state_counts = _counts_vec(state_struct, t_arr) if state_struct is not None else np.zeros((len(grp), len(classes)))
        state_totals = state_counts.sum(axis=1, keepdims=True)
        p_state = np.where(state_totals > 0, state_counts / np.where(state_totals > 0, state_totals, 1.0), 0.25)
        # Smooth hour-bin counts toward the (baby, state) prior (alpha=20)
        # and toward uniform 0.25 (alpha=4).
        smoothed = (hour_counts + 20.0 * p_state + 4.0 * 0.25) / (hour_counts.sum(axis=1, keepdims=True) + 24.0)
        for j, col in enumerate(out_cols):
            out.loc[grp.index, col] = smoothed[:, j]
    return out


def add_causal_prior_features(
    df: pd.DataFrame, events: pd.DataFrame, prior_window_days: int = 30,
) -> pd.DataFrame:
    """Add strictly-causal survival & transition prior features to ``df``."""
    out = df.copy()
    for col in PRIOR_FEATURES:
        out[col] = np.nan
    if df.empty:
        return out
    surv = _survival_features(df, events, prior_window_days)
    out.loc[surv.index, list(_SURV_COLS)] = surv.to_numpy(dtype=float)
    for target, classes, cols in (
        ("next_activity", _NEXT_CLASSES, _PRIOR_P_COLS),
        ("time_to_next", _TIME_CLASSES, _PRIOR_T_COLS),
    ):
        priors = _transition_priors(df, prior_window_days, target, classes, cols)
        out.loc[priors.index, list(cols)] = priors.to_numpy(dtype=float)
    return out


def verify_prior_causality(df: pd.DataFrame, events: pd.DataFrame, n_checks: int = 20) -> bool:
    """Assert priors are unchanged when future events / source rows are hidden.

    For each sampled row at time ``t``: drop events with ``end_time >= t-60m``
    and drop source rows with ``prediction_time >= t-90m`` (keeping the query
    row itself), recompute priors on the truncated inputs, and assert every
    ``PRIOR_FEATURES`` value matches the full computation.
    """
    full = add_causal_prior_features(df, events)
    rng = np.random.default_rng(42)
    positions = rng.choice(len(full), size=min(n_checks, len(full)), replace=False)
    ev = events.copy()
    ev["start_time"] = pd.to_datetime(ev["start_time"])
    ev["end_time"] = pd.to_datetime(ev["end_time"])
    for pos in positions:
        row = full.iloc[int(pos)]
        t = pd.Timestamp(row["prediction_time"])
        truncated_events = ev.loc[ev["end_time"] < t - pd.Timedelta(minutes=60)].copy()
        truncated_df = df.loc[
            (pd.to_datetime(df["prediction_time"]) < t - pd.Timedelta(minutes=90))
            | (df.index == row.name)
        ].copy()
        single = add_causal_prior_features(truncated_df, truncated_events)
        got = single.loc[row.name]
        for col in PRIOR_FEATURES:
            a, b = row[col], got[col]
            if pd.isna(a) and pd.isna(b):
                continue
            if pd.isna(a) or pd.isna(b) or abs(float(a) - float(b)) > 1e-9 + 1e-9 * abs(float(a)):
                raise AssertionError(
                    f"prior leakage at {t} ({row['baby_id']}): {col} full={a!r} truncated={b!r}"
                )
    return True


# --- KNN recent few-shot examples --------------------------------------------


def _num(value) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if isfinite(v) else None


def _fmt_min(value) -> str:
    v = _num(value)
    return f"{v:g} min" if v is not None else "unknown"


def _fmt_ratio(value) -> str:
    v = _num(value)
    return f"{v:.2f}" if v is not None else "unknown"


def _clock_of(ts) -> str:
    return pd.Timestamp(ts).strftime("%H:%M")


def _format_neighbor(row: pd.Series) -> str:
    state = str(row.get("state", "between_events"))
    clock = _clock_of(row["prediction_time"])
    parts = [f"{clock} {state}"]
    if state in ("sleep", "breastfeed"):
        parts.append(f"elapsed={_fmt_min(row.get('elapsed_minutes'))}")
    parts.append(f"wake_r={_fmt_ratio(row.get('wake_window_ratio'))}")
    parts.append(f"feed_r={_fmt_ratio(row.get('feed_interval_ratio'))}")
    parts.append(f"nappy_r={_fmt_ratio(row.get('nappy_interval_ratio'))}")
    nxt = row.get("next_activity")
    nxt_label = "no_care_event_within_30m" if nxt == "play" else str(nxt)
    parts.append(f"-> next={nxt_label}")
    if pd.notna(row.get("time_to_next")):
        parts.append(f"time_to_next={row['time_to_next']}")
    if state != "between_events" and pd.notna(row.get("ending")):
        parts.append(f"ending={row['ending']}")
    return " ".join(parts)


def retrieve_knn_examples(
    query_df: pd.DataFrame, train_df: pd.DataFrame, k: int = 6, recent_days: int = 45,
) -> dict[Any, list[str]]:
    """Recent, same-baby / same-state KNN examples from ``train_df`` only."""
    if "split" in train_df.columns and train_df["split"].isin(["val", "test"]).any():
        raise ValueError("Refusing to retrieve KNN examples from val/test rows.")
    if query_df.empty or train_df.empty:
        return {idx: [] for idx in query_df.index}

    # Most recent `recent_days` days of train_df, per baby, labelled only.
    recent = train_df[train_df["next_activity"].notna()].copy()
    if recent.empty:
        return {idx: [] for idx in query_df.index}
    max_time = recent.groupby("baby_id")["prediction_time"].max()
    recent = recent.loc[
        recent["prediction_time"] >= recent["baby_id"].map(max_time - pd.Timedelta(days=recent_days))
    ].copy()
    if recent.empty:
        return {idx: [] for idx in query_df.index}

    # Standardisation stats from train_df ONLY (mean/std, median for imputation).
    stats: dict[str, tuple[float, float, float]] = {}
    for col in _KNN_FEATURES:
        values = pd.to_numeric(train_df[col], errors="coerce") if col in train_df else pd.Series(dtype=float)
        median = float(values.median()) if len(values) and values.notna().any() else 0.0
        mean = float(values.mean()) if len(values) and values.notna().any() else median
        std = float(values.std()) if len(values) and values.notna().any() else 0.0
        stats[col] = (mean, std if std > 0 else 1.0, median)

    def _standardise(frame: pd.DataFrame) -> np.ndarray:
        cols = []
        for col in _KNN_FEATURES:
            mean, std, median = stats[col]
            values = pd.to_numeric(frame[col], errors="coerce").fillna(median).to_numpy(dtype=float) if col in frame else np.full(len(frame), median)
            cols.append((values - mean) / std)
        return np.column_stack(cols) if cols else np.zeros((len(frame), 0))

    cand_X = _standardise(recent)
    cand_times = _ns(pd.DatetimeIndex(recent["prediction_time"]))
    max_cand_time = int(cand_times.max()) if len(cand_times) else None

    result: dict[Any, list[str]] = {}
    for idx, qrow in query_df.iterrows():
        q_time = int(pd.Timestamp(qrow["prediction_time"]).value)
        mask = (recent["baby_id"].to_numpy() == qrow["baby_id"]) & (recent["state"].to_numpy() == qrow["state"])
        if max_cand_time is not None and q_time <= max_cand_time:
            mask &= cand_times <= q_time - 2 * 60 * _NS_PER_MIN
        cand_idx = np.flatnonzero(mask)
        if len(cand_idx) == 0:
            result[idx] = []
            continue
        q_vec = _standardise(pd.DataFrame([qrow]))[0]
        dists = np.sqrt(((cand_X[cand_idx] - q_vec) ** 2).sum(axis=1))
        order = cand_idx[np.argsort(dists, kind="stable")]
        chosen: list[int] = []
        for cand_pos in order:
            if len(chosen) >= k:
                break
            if all(abs(int(cand_times[cand_pos]) - int(cand_times[c])) >= 60 * _NS_PER_MIN for c in chosen):
                chosen.append(int(cand_pos))
        result[idx] = [_format_neighbor(recent.iloc[c]) for c in chosen]
    return result


# --- Narratives ---------------------------------------------------------------


def state_priors_narrative(row: pd.Series) -> dict:
    """Focused narrative + causal 30-day routine rates + session survival."""
    out = state_focused_narrative(row, include_baselines=True, window_label="14-day")
    state = str(row.get("state", "between_events"))

    p_vals = [_num(row.get(col)) for col in _PRIOR_P_COLS]
    if any(v is not None for v in p_vals):
        parts = ", ".join(
            f"{cls} {v:.0%}" if v is not None else f"{cls} unknown"
            for cls, v in zip(_NEXT_CLASSES, p_vals)
        )
        out["recent_30d_routine_rates"] = (
            f"Last 30 days (causal, up to 90 min ago), from similar {state} moments, "
            f"the next activity was: {parts}."
        )

    if state in ("sleep", "breastfeed"):
        median = _num(row.get("cond_surv_remaining_median"))
        buckets = [_num(row.get(col)) for col in _SURV_COLS[1:]]
        if median is not None or any(v is not None for v in buckets):
            text = "Similar past sessions at this elapsed time"
            if median is not None:
                text += f": median remaining {_fmt_min(median)}"
            if any(v is not None for v in buckets):
                text += "; P(ends 0-5m) " + (
                    f"{buckets[0]:.0%}" if buckets[0] is not None else "unknown"
                ) + ", 5-15m " + (
                    f"{buckets[1]:.0%}" if buckets[1] is not None else "unknown"
                ) + ", 15-30m " + (
                    f"{buckets[2]:.0%}" if buckets[2] is not None else "unknown"
                ) + ", >30m " + (
                    f"{buckets[3]:.0%}" if buckets[3] is not None else "unknown"
                )
            out["session_survival_history"] = text + "."
    return out


def state_priors_knn_narrative(row: pd.Series, knn_map: dict[Any, list[str]]) -> dict:
    """Priors narrative plus recent similar moments from ``knn_map``."""
    out = state_priors_narrative(row)
    out["similar_recent_moments"] = list(knn_map.get(row.name, []))
    return out
