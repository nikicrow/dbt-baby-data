"""Iteration 7A View 3: rich causal KNN-15 + concise narrative + Score probes."""
from __future__ import annotations
from math import isfinite
from typing import Any, Mapping
import numpy as np, pandas as pd
from typesafe_sdk import Score
from baby_ml.hillclimb_decomposed import (
    _ENDING_CLASSES, _SURV_COLS, _TIME_CLASSES, _num, _fmt_min,
    decomposed_questions, extract_jev_feature_row,
)
from baby_ml.hillclimb_priors import _format_neighbor, _ns
from baby_ml.hillclimb_states import state_concise_narrative

_NS_PER_MIN = 60e9
_EPS = 1e-4
_RICH_WEIGHTS = (
    ("sin_hour", 1.5), ("cos_hour", 1.5), ("wake_window_ratio", 2.0),
    ("feed_interval_ratio", 1.5), ("nappy_interval_ratio", 1.5),
    ("minutes_since_sleep_end", 1.2), ("minutes_since_nappy_change", 1.2),
    ("minutes_since_breastfeed_end", 1.2), ("naps_today_so_far", 1.0),
    ("minutes_since_morning_wake", 1.0), ("breastfeeds_today_so_far", 0.8),
    ("nappies_today_so_far", 0.8), ("last_sleep_duration_min", 0.8),
    ("elapsed_minutes", 2.0), ("elapsed_vs_typical_session_ratio", 2.0),
)
_ONGOING_ONLY = {"elapsed_minutes", "elapsed_vs_typical_session_ratio"}
_NEXT_LABELS = ("nap", "nappy_change", "breastfeed", "no_care_event_within_30m")
_TIME_LABELS = ("0-15m", "15-30m", "30-60m", ">60m")
_END_LABELS = ("0-5m", "5-15m", "15-30m", ">30m")

def _pct_str(weights, labels):
    total = sum(weights)
    if total <= 0: return ", ".join(f"{l} 0%" for l in labels)
    raw = [w/total*100 for w in weights]; ints = [int(np.floor(x)) for x in raw]
    for i in np.argsort([raw[j]-ints[j] for j in range(len(raw))])[::-1][:100-int(sum(ints))]:
        ints[int(i)] += 1
    return ", ".join(f"{l} {v}%" for l, v in zip(labels, ints))

def retrieve_knn_rich_causal(query_df, train_df, k=15, window_days=75):
    if "split" in train_df.columns and train_df["split"].isin(["val", "test"]).any():
        raise ValueError("Refusing to retrieve KNN examples from val/test rows.")
    empty = {idx: {"lines": [], "weighted_summary": ""} for idx in query_df.index}
    if query_df.empty or train_df.empty: return empty
    labelled = train_df[train_df["next_activity"].notna()].copy()
    if labelled.empty: return empty
    max_time = labelled.groupby("baby_id")["prediction_time"].max()
    stats = {}
    for col, _w in _RICH_WEIGHTS:
        v = pd.to_numeric(labelled[col], errors="coerce") if col in labelled else pd.Series(dtype=float)
        med = float(v.median()) if len(v) and v.notna().any() else 0.0
        stats[col] = (float(v.mean()) if len(v) and v.notna().any() else med,
                      float(v.std()) if len(v) and v.notna().any() and v.std() > 0 else 1.0, med)
    def standardise(frame):
        return np.column_stack([
            (pd.to_numeric(frame[col], errors="coerce").fillna(stats[col][2]).to_numpy(dtype=float) - stats[col][0]) / stats[col][1]
            if col in frame else np.full(len(frame), stats[col][2]) for col, _w in _RICH_WEIGHTS])
    cand_X, cand_times = standardise(labelled), _ns(pd.DatetimeIndex(labelled["prediction_time"]))
    cand_baby, cand_state = labelled["baby_id"].to_numpy(), labelled["state"].to_numpy()
    result = {}
    for idx, qrow in query_df.iterrows():
        q_time = int(pd.Timestamp(qrow["prediction_time"]).value)
        state = str(qrow.get("state", "between_events")); baby_max = max_time.get(qrow["baby_id"])
        if baby_max is not None and q_time <= pd.Timestamp(baby_max).value:
            lo, hi = q_time - int(window_days*24*60*_NS_PER_MIN), q_time - 2*60*_NS_PER_MIN
            mask = (cand_baby == qrow["baby_id"]) & (cand_state == state) & (cand_times >= lo) & (cand_times <= hi)
            assert not mask.any() or (cand_times[mask] <= q_time - 2*60*_NS_PER_MIN).all(), "future/self leakage"
        elif baby_max is not None:
            hi = int(pd.Timestamp(baby_max).value)
            mask = (cand_baby == qrow["baby_id"]) & (cand_state == state) & (cand_times >= hi - int(window_days*24*60*_NS_PER_MIN)) & (cand_times <= hi)
        else:
            result[idx] = {"lines": [], "weighted_summary": ""}; continue
        cand_idx = np.flatnonzero(mask)
        if len(cand_idx) == 0:
            result[idx] = {"lines": [], "weighted_summary": ""}; continue
        weights = np.array([0.0 if (col in _ONGOING_ONLY and state == "between_events") else w for col, w in _RICH_WEIGHTS])
        dists = np.sqrt((weights * (cand_X[cand_idx] - standardise(pd.DataFrame([qrow]))[0]) ** 2).sum(axis=1))
        chosen = []
        for pos in cand_idx[np.argsort(dists, kind="stable")]:
            if len(chosen) >= k: break
            if all(abs(int(cand_times[pos]) - int(cand_times[c])) >= 60*_NS_PER_MIN for c in chosen):
                chosen.append(int(pos))
        if not chosen:
            result[idx] = {"lines": [], "weighted_summary": ""}; continue
        chosen_dists = dists[[list(cand_idx).index(c) for c in chosen]]
        wts = 1.0 / (chosen_dists + 0.5)
        neigh = labelled.iloc[chosen]
        def wdist(col, mapping):
            out = np.zeros(len(mapping))
            for wi, val in zip(wts, neigh[col]):
                if pd.notna(val) and str(val) in mapping: out[mapping[str(val)]] += wi
            return out
        next_w = wdist("next_activity", {"nap":0, "nappy_change":1, "breastfeed":2, "play":3})
        time_w = wdist("time_to_next", {c:i for i,c in enumerate(_TIME_CLASSES)})
        summary = (f"Distance-weighted outcomes across {len(chosen)} closest recent moments: "
                   f"next_activity = {_pct_str(next_w, _NEXT_LABELS)}; timing = {_pct_str(time_w, _TIME_LABELS)}.")
        if state != "between_events":
            end_w = wdist("ending", {c:i for i,c in enumerate(_ENDING_CLASSES)})
            summary += f" Ending = {_pct_str(end_w, _END_LABELS)}."
        result[idx] = {"lines": [_format_neighbor(r) for _, r in neigh.iloc[:8].iterrows()],
                       "weighted_summary": summary}
    return result

def state_view3_rich(row, knn_rich_map) -> dict:
    out = state_concise_narrative(row)
    state = str(row.get("state", "between_events"))
    p_vals = [_num(row.get(f"prior_p_{c}")) for c in ("nap", "nappy_change", "breastfeed", "play")]
    t_vals = [_num(row.get(f"prior_t_{c}")) for c in _TIME_CLASSES]
    if any(v is not None for v in p_vals) or any(v is not None for v in t_vals):
        p_txt = ", ".join(f"{l} {v:.0%}" if v is not None else f"{l} unknown"
                          for l, v in zip(_NEXT_LABELS, p_vals))
        t_txt = ", ".join(f"{l} {v:.0%}" if v is not None else f"{l} unknown"
                          for l, v in zip(_TIME_LABELS, t_vals))
        out["recent_30d_routine_rates"] = (
            f"Last 30 days (causal), from similar {state} moments: next_activity = {p_txt}; timing = {t_txt}.")
    if state != "between_events":
        median = _num(row.get("cond_surv_remaining_median"))
        if median is not None:
            buckets = [_num(row.get(c)) for c in _SURV_COLS[1:]]
            text = f"Similar past sessions at this elapsed time: median remaining {_fmt_min(median)}"
            if any(v is not None for v in buckets):
                text += "; P(ends 0-5m) " + (f"{buckets[0]:.0%}" if buckets[0] is not None else "unknown") + \
                        ", 5-15m " + (f"{buckets[1]:.0%}" if buckets[1] is not None else "unknown") + \
                        ", 15-30m " + (f"{buckets[2]:.0%}" if buckets[2] is not None else "unknown") + \
                        ", >30m " + (f"{buckets[3]:.0%}" if buckets[3] is not None else "unknown")
            out["session_survival_history"] = text + "."
    entry = knn_rich_map.get(row.name, {}) if isinstance(knn_rich_map, Mapping) else {}
    out["knn15_weighted_outcomes"] = entry.get("weighted_summary", "") if isinstance(entry, Mapping) else ""
    out["closest_8_recent_moments"] = list(entry.get("lines", [])) if isinstance(entry, Mapping) else []
    return out

def view3_questions(row) -> dict:
    questions = dict(decomposed_questions(row))
    state = str(row.get("state", "between_events"))
    anchor = "after the current activity ends" if state != "between_events" else "from now"
    questions["score_sleep_pressure"] = Score(
        instructions=f"Rate how likely a daytime nap starts first within 30 minutes {anchor}.",
        criteria=["Very unlikely to nap", "Uncertain / moderate sleep pressure", "Highly likely to start a nap"])
    questions["score_hunger_urgency"] = Score(
        instructions=f"Rate how likely a breastfeed starts first within 30 minutes {anchor}.",
        criteria=["Not due for a breastfeed", "Moderately likely to breastfeed", "Highly likely to breastfeed soon"])
    questions["score_nappy_urgency"] = Score(
        instructions=f"Rate how likely a nappy change happens first within 30 minutes {anchor}.",
        criteria=["Unlikely to need a nappy change first", "Moderately likely", "Highly likely to need a nappy change first"])
    questions["score_quiet_play_stretch"] = Score(
        instructions=f"Rate how likely NO care event happens within 30 minutes {anchor}.",
        criteria=["Care event very likely soon", "Uncertain", "Quiet stretch >30m very likely"])
    questions["score_imminent_care"] = Score(
        instructions=f"Rate how soon ANY care event starts {anchor}.",
        criteria=["More than 60 minutes away", "15 to 60 minutes away", "Within 15 minutes"])
    if state != "between_events":
        questions["score_session_near_end"] = Score(
            instructions="Rate how soon the current session will end.",
            criteria=["More than 30 minutes remaining", "5 to 30 minutes remaining", "Ending within 5 minutes"])
    return questions

def extract_view3_feature_row(answers, row) -> dict[str, float]:
    features = extract_jev_feature_row(answers, row)
    for key, answer in answers.items():
        if not str(key).startswith("score_"): continue
        s = _num(answer.get("score") if isinstance(answer, Mapping) else getattr(answer, "score", None))
        if s is None: continue
        s = min(max(s, 0.0), 1.0)
        features[f"score__{key}"] = s
        c = min(max(s, _EPS), 1 - _EPS)
        features[f"score__{key}__logit"] = float(np.log(c / (1 - c)))
    return features
