"""Iteration 6A: clean KNN-10 in-context learning + decomposed Choice/Noul.

One Jev call per row asks both the original ``Choice`` questions and a set of
parallel binary ``Noul`` questions.  All three zero-shot views (``choice``,
``noul``, ``blend_50_50``) are then scored from the *same* cached answers, so
the comparison costs no extra API calls.

The KNN retrieval is deliberately cleaner than Iteration 5's
``retrieve_knn_examples``: weighted distances, a 60-day recency window,
strict 2-hour look-back enforcement, and a summary tally alongside the
individual neighbour lines.  The narrative drops the noisy
``recent_30d_routine_rates`` text that hurt ``nap`` recall in Iter 5b.
"""

from __future__ import annotations

import json
from math import isfinite
from typing import Any, Mapping

import numpy as np
import pandas as pd
from typesafe_sdk import Choice, Noul

from baby_ml.hillclimb import CACHE_DIR, TARGETS
from baby_ml.hillclimb_priors import _format_neighbor, _ns
from baby_ml.hillclimb_states import (
    engineered_postprocess,
    engineered_questions,
    state_focused_narrative,
)

_NS_PER_MIN = 60e9

# (feature, weight) in the order specified for Iteration 6A.  The two
# elapsed-based weights are conditional on the (shared) state: they apply
# only for ongoing sessions, never for ``between_events``.
_KNN_FEATURE_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("sin_hour", 1.5),
    ("cos_hour", 1.5),
    ("wake_window_ratio", 2.0),
    ("feed_interval_ratio", 1.5),
    ("nappy_interval_ratio", 1.5),
    ("elapsed_minutes", 2.0),  # ongoing only
    ("elapsed_vs_typical_session_ratio", 2.0),  # ongoing only
    ("minutes_since_sleep_end", 1.0),
    ("minutes_since_nappy_change", 1.0),
    ("minutes_since_breastfeed_end", 1.0),
)
_ONGOING_ONLY = {"elapsed_minutes", "elapsed_vs_typical_session_ratio"}

_NEXT_CLASSES = ("nap", "nappy_change", "breastfeed", "play")
_TIME_CLASSES = ("0_to_15", "15_to_30", "30_to_60", "over_60")
_ENDING_CLASSES = ("0_to_5", "5_to_15", "15_to_30", "over_30")
_SURV_COLS = (
    "cond_surv_remaining_median",
    "cond_surv_p_0_to_5",
    "cond_surv_p_5_to_15",
    "cond_surv_p_15_to_30",
    "cond_surv_p_over_30",
)

_EPS = 1e-4


def _num(value) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if isfinite(v) else None


def _fmt_min(value) -> str:
    v = _num(value)
    return f"{v:g} min" if v is not None else "unknown"


# --- KNN-10 weighted retrieval -------------------------------------------------


def _knn_summary(neighbors: pd.DataFrame) -> str:
    """Tally the selected neighbours' outcomes for the narrative summary."""
    n = len(neighbors)
    next_counts = {"nap": 0, "nappy_change": 0, "breastfeed": 0, "no_care_event_within_30m": 0}
    for value in neighbors["next_activity"].dropna():
        key = "no_care_event_within_30m" if value == "play" else str(value)
        if key in next_counts:
            next_counts[key] += 1
    time_counts = {cls: 0 for cls in _TIME_CLASSES}
    for value in neighbors["time_to_next"].dropna():
        if str(value) in time_counts:
            time_counts[str(value)] += 1
    summary = (
        f"Out of {n} most similar recent moments: next_activity = "
        f"nap: {next_counts['nap']}, nappy_change: {next_counts['nappy_change']}, "
        f"breastfeed: {next_counts['breastfeed']}, "
        f"no_care_event_within_30m: {next_counts['no_care_event_within_30m']}; "
        f"timing = 0_to_15: {time_counts['0_to_15']}, 15_to_30: {time_counts['15_to_30']}, "
        f"30_to_60: {time_counts['30_to_60']}, over_60: {time_counts['over_60']}"
    )
    if n and str(neighbors["state"].iloc[0]) != "between_events":
        end_counts = {cls: 0 for cls in _ENDING_CLASSES}
        for value in neighbors["ending"].dropna():
            if str(value) in end_counts:
                end_counts[str(value)] += 1
        summary += (
            f"; ending = 0_to_5: {end_counts['0_to_5']}, 5_to_15: {end_counts['5_to_15']}, "
            f"15_to_30: {end_counts['15_to_30']}, over_30: {end_counts['over_30']}"
        )
    return summary + "."


def retrieve_knn_weighted(
    query_df: pd.DataFrame, train_df: pd.DataFrame, k: int = 10, recent_days: int = 60,
) -> dict[Any, dict]:
    """Weighted, leakage-free KNN-10 retrieval from ``train_df`` only.

    Returns ``{query_index: {"lines": [...], "summary": "..."}}``.
    """
    if "split" in train_df.columns and train_df["split"].isin(["val", "test"]).any():
        raise ValueError("Refusing to retrieve KNN examples from val/test rows.")
    if query_df.empty or train_df.empty:
        return {idx: {"lines": [], "summary": ""} for idx in query_df.index}

    # Most recent `recent_days` days of train_df per baby, labelled only.
    max_time = train_df.groupby("baby_id")["prediction_time"].max()
    recent = train_df.loc[
        train_df["prediction_time"] >= train_df["baby_id"].map(max_time - pd.Timedelta(days=recent_days))
    ]
    recent = recent[recent["next_activity"].notna()].copy()
    if recent.empty:
        return {idx: {"lines": [], "summary": ""} for idx in query_df.index}

    # Standardisation stats from train_df ONLY (mean/std, median for imputation).
    stats: dict[str, tuple[float, float, float]] = {}
    for col, _weight in _KNN_FEATURE_WEIGHTS:
        values = pd.to_numeric(train_df[col], errors="coerce") if col in train_df else pd.Series(dtype=float)
        median = float(values.median()) if len(values) and values.notna().any() else 0.0
        mean = float(values.mean()) if len(values) and values.notna().any() else median
        std = float(values.std()) if len(values) and values.notna().any() else 0.0
        stats[col] = (mean, std if std > 0 else 1.0, median)

    def _standardise(frame: pd.DataFrame) -> np.ndarray:
        cols = []
        for col, _weight in _KNN_FEATURE_WEIGHTS:
            mean, std, median = stats[col]
            if col in frame:
                values = pd.to_numeric(frame[col], errors="coerce").fillna(median).to_numpy(dtype=float)
            else:
                values = np.full(len(frame), median)
            cols.append((values - mean) / std)
        return np.column_stack(cols)

    cand_X = _standardise(recent)
    cand_times = _ns(pd.DatetimeIndex(recent["prediction_time"]))
    max_cand_time = int(cand_times.max()) if len(cand_times) else None
    cand_baby = recent["baby_id"].to_numpy()
    cand_state = recent["state"].to_numpy()

    result: dict[Any, dict] = {}
    for idx, qrow in query_df.iterrows():
        q_time = int(pd.Timestamp(qrow["prediction_time"]).value)
        state = str(qrow.get("state", "between_events"))
        mask = (cand_baby == qrow["baby_id"]) & (cand_state == state)
        if max_cand_time is not None and q_time <= max_cand_time:
            # Strictly enforce the 2-hour look-back: zero self/future leakage.
            mask &= cand_times <= q_time - 2 * 60 * _NS_PER_MIN
        cand_idx = np.flatnonzero(mask)
        if len(cand_idx) == 0:
            result[idx] = {"lines": [], "summary": ""}
            continue
        weights = np.array([
            0.0 if (col in _ONGOING_ONLY and state == "between_events") else weight
            for col, weight in _KNN_FEATURE_WEIGHTS
        ])
        q_vec = _standardise(pd.DataFrame([qrow]))[0]
        dists = np.sqrt((weights * (cand_X[cand_idx] - q_vec) ** 2).sum(axis=1))
        order = cand_idx[np.argsort(dists, kind="stable")]
        chosen: list[int] = []
        for cand_pos in order:
            if len(chosen) >= k:
                break
            if all(abs(int(cand_times[cand_pos]) - int(cand_times[c])) >= 60 * _NS_PER_MIN for c in chosen):
                chosen.append(int(cand_pos))
        neighbors = recent.iloc[chosen]
        result[idx] = {
            "lines": [_format_neighbor(row) for _, row in neighbors.iterrows()],
            "summary": _knn_summary(neighbors) if len(neighbors) else "",
        }
    return result


# --- Clean narrative ------------------------------------------------------------


def state_knn10_clean(row: pd.Series, knn_map: dict) -> dict:
    """``state_focused_narrative`` + survival history + KNN-10 summary/lines.

    Deliberately excludes the noisy ``recent_30d_routine_rates`` text.
    """
    out = state_focused_narrative(row, include_baselines=True, window_label="14-day")
    state = str(row.get("state", "between_events"))

    if state != "between_events":
        median = _num(row.get("cond_surv_remaining_median"))
        if median is not None:
            buckets = [_num(row.get(col)) for col in _SURV_COLS[1:]]
            text = f"Similar past sessions at this elapsed time: median remaining {_fmt_min(median)}"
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

    entry = knn_map.get(row.name, {}) if isinstance(knn_map, Mapping) else {}
    if isinstance(entry, Mapping):
        out["similar_recent_moments_summary"] = entry.get("summary", "")
        out["similar_recent_moments"] = list(entry.get("lines", []))
    else:  # tolerate the Iter-5 list-only shape
        out["similar_recent_moments_summary"] = ""
        out["similar_recent_moments"] = list(entry or [])
    return out


# --- Decomposed questions --------------------------------------------------------


def _anchor_for(row: pd.Series) -> str:
    state = str(row.get("state", "between_events"))
    if state == "sleep":
        return "after the current nap ends"
    if state == "breastfeed":
        return "after the current breastfeed ends"
    return "from now"


def _noul(instructions: str, true: str, false: str) -> Noul:
    return Noul(instructions=instructions, criteria={"true": true, "false": false})


def decomposed_questions(row: pd.Series, horizon_minutes: int = 30) -> dict[str, Choice | Noul]:
    """The 3 ``Choice`` questions plus parallel binary ``Noul`` decompositions."""
    questions: dict[str, Choice | Noul] = dict(engineered_questions(row))
    state = str(row.get("state", "between_events"))
    anchor = _anchor_for(row)
    h = int(horizon_minutes)

    questions["noul_next_nap"] = _noul(
        f"Will a daytime nap be the first logged care event within {h} minutes {anchor}? "
        "(Note: false if currently napping.)",
        f"A daytime nap begins first, within {h} minutes {anchor}.",
        f"No daytime nap begins first within {h} minutes {anchor}.",
    )
    questions["noul_next_nappy_change"] = _noul(
        f"Will a nappy change be the first logged care event within {h} minutes {anchor}?",
        f"A nappy change occurs first, within {h} minutes {anchor}.",
        f"No nappy change occurs first within {h} minutes {anchor}.",
    )
    questions["noul_next_breastfeed"] = _noul(
        f"Will a breastfeed be the first logged care event within {h} minutes {anchor}? "
        "(Note: false if currently breastfeeding.)",
        f"Breastfeeding begins first, within {h} minutes {anchor}.",
        f"No breastfeed begins first within {h} minutes {anchor}.",
    )
    questions["noul_next_play"] = _noul(
        f"Will NO nap, nappy change, or breastfeed occur within {h} minutes {anchor}?",
        f"No nap, nappy change, or breastfeed begins within {h} minutes {anchor}.",
        f"At least one of nap, nappy change, or breastfeed begins within {h} minutes {anchor}.",
    )

    for key, minutes in (("noul_time_le_15", 15), ("noul_time_le_30", 30), ("noul_time_le_60", 60)):
        questions[key] = _noul(
            f"Will the first logged care event begin within {minutes} minutes {anchor}?",
            f"The first logged care event begins within {minutes} minutes {anchor}.",
            f"The first logged care event begins after {minutes} minutes {anchor}.",
        )

    if state != "between_events":
        for key, minutes in (("noul_end_le_5", 5), ("noul_end_le_15", 15), ("noul_end_le_30", 30)):
            questions[key] = _noul(
                f"Will the current activity end within {minutes} minutes?",
                f"The current activity ends within {minutes} minutes.",
                f"The current activity ends after {minutes} minutes.",
            )
    return questions


# --- Probability extractors --------------------------------------------------------


def _answer_field(answer, name: str):
    if isinstance(answer, Mapping):
        return answer.get(name)
    return getattr(answer, name, None)


def _noul_value(answers, key: str) -> float | None:
    if key not in answers:
        return None
    value = _answer_field(answers[key], "noul")
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if isfinite(value) else None


def _normalise(values: dict[str, float]) -> dict[str, float]:
    total = sum(values.values())
    return {cls: v / total for cls, v in values.items()} if total > 0 else {}


def _clip_normalise(values: list[float]) -> np.ndarray:
    arr = np.clip(np.asarray(values, dtype=float), _EPS, 1.0 - _EPS)
    return arr / arr.sum()


def _bucket_probs(cumulative: list[float]) -> dict[str, float]:
    """Monotone cumulative -> bucket probs, clipped at ``_EPS`` and normalised."""
    cum = np.clip(np.asarray(cumulative, dtype=float), 0.0, 1.0)
    cum = np.maximum.accumulate(cum)
    buckets = np.diff(np.concatenate([[0.0], cum, [1.0]]))
    buckets = np.clip(buckets, _EPS, None)
    buckets = buckets / buckets.sum()
    return buckets


def extract_choice_probs(answers, row: pd.Series) -> dict[str, dict[str, float]]:
    """Same as ``engineered_postprocess``."""
    return engineered_postprocess(answers, row)


def extract_noul_probs(answers, row: pd.Series) -> dict[str, dict[str, float]]:
    """Rebuild the 3 targets from the parallel ``Noul`` answers."""
    out: dict[str, dict[str, float]] = {}

    if "next_activity" in row.index and pd.notna(row["next_activity"]):
        keys = ("noul_next_nap", "noul_next_nappy_change", "noul_next_breastfeed", "noul_next_play")
        vals = [_noul_value(answers, key) for key in keys]
        if all(v is not None for v in vals):
            out["next_activity"] = dict(zip(_NEXT_CLASSES, _clip_normalise(vals)))

    if "time_to_next" in row.index and pd.notna(row["time_to_next"]):
        vals = [_noul_value(answers, key) for key in ("noul_time_le_15", "noul_time_le_30", "noul_time_le_60")]
        if all(v is not None for v in vals):
            out["time_to_next"] = dict(zip(_TIME_CLASSES, _bucket_probs(vals)))

    if str(row.get("state", "between_events")) != "between_events" and "ending" in row.index and pd.notna(row["ending"]):
        vals = [_noul_value(answers, key) for key in ("noul_end_le_5", "noul_end_le_15", "noul_end_le_30")]
        if all(v is not None for v in vals):
            out["ending"] = dict(zip(_ENDING_CLASSES, _bucket_probs(vals)))
    return out


def extract_blend_probs(answers, row: pd.Series, alpha: float = 0.5) -> dict[str, dict[str, float]]:
    """Linear blend ``alpha * choice + (1 - alpha) * noul``, re-normalised."""
    choice = extract_choice_probs(answers, row)
    noul = extract_noul_probs(answers, row)
    out: dict[str, dict[str, float]] = {}
    for target in TARGETS:
        if target in choice and target in noul:
            blended = {
                cls: alpha * choice[target].get(cls, 0.0) + (1.0 - alpha) * noul[target].get(cls, 0.0)
                for cls in TARGETS[target]
            }
            out[target] = _normalise(blended)
        elif target in choice:
            out[target] = choice[target]
        elif target in noul:
            out[target] = noul[target]
    return out


def extract_jev_feature_row(answers, row: pd.Series) -> dict[str, float]:
    """Flat numeric features: ALL raw Choice probs + ALL raw Noul probs.

    For Iter 6B's pure-Jev calibration head.  Choice keys keep their raw
    vocabulary (e.g. ``no_care_event_within_30m``); Noul keys are the raw
    ``noul`` floats.
    """
    features: dict[str, float] = {}
    for key, answer in answers.items():
        probs = _answer_field(answer, "probabilities")
        if isinstance(probs, Mapping):
            for cls, value in probs.items():
                v = _num(value)
                if v is not None:
                    features[f"choice__{key}__{cls}"] = v
        noul = _answer_field(answer, "noul")
        v = _num(noul)
        if v is not None:
            features[f"noul__{key}"] = v
    return features


# --- Re-extracting views from a cached run ----------------------------------------


def probs_from_cache(
    cache_name: str, eval_df: pd.DataFrame, extractor,
) -> dict[str, pd.DataFrame]:
    """Apply ``extractor`` to every cached answer for ``eval_df`` rows."""
    path = CACHE_DIR / f"{cache_name}.parquet"
    if not path.exists():
        return {}
    cache = pd.read_parquet(path)
    by_id = {}
    for _, rec in cache.iterrows():
        raw = rec["answers"]
        by_id[rec["example_id"]] = json.loads(raw) if isinstance(raw, str) else raw
    collected: dict[str, dict[Any, dict[str, float]]] = {target: {} for target in TARGETS}
    for idx, row in eval_df.iterrows():
        answers = by_id.get(idx)
        if answers is None:
            continue
        for target, values in extractor(answers, row).items():
            if target in collected and values:
                collected[target][idx] = values
    probs_by_target = {
        target: pd.DataFrame.from_dict(values, orient="index", columns=list(classes)).reindex(columns=list(classes))
        for target, (values, classes) in zip(TARGETS, [(collected[t], TARGETS[t]) for t in TARGETS], strict=True)
        if values
    }
    for target, frame in probs_by_target.items():
        totals = frame.sum(axis=1)
        probs_by_target[target] = frame.div(totals.where(totals > 0, 1.0), axis=0)
    return probs_by_target
