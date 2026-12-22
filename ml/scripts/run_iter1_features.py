"""Iteration 1: engineered causal features, XGBoost vs Jev on ``val`` only.

Never touches ``test``. Verifies no future leakage first, then runs
``iter1_xgb_engineered`` (ENGINEERED_FEATURES) and ``iter1_jev_engineered``
(engineered state/questions with the renamed ``no_care_event_within_30m``
fallback), saves gain-based feature rankings from train only, prints the
full Iteration 0 vs Iteration 1 comparison, and appends to the ledger.
"""

import json
import sys
from math import isfinite
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from typesafe_sdk import Choice
from xgboost import XGBClassifier

from baby_ml.activity import FEATURES, load_activity_events
from baby_ml.hillclimb import (
    LEDGER_PATH,
    SNAPSHOT_DIR,
    TARGETS,
    build_hillclimb_dataset,
    compute_metrics,
    load_ledger,
    per_class_metrics,
    record_experiment,
    run_jev,
    run_xgboost,
    select_eval_panel,
)
from baby_ml.hillclimb_features import (
    ENGINEERED_FEATURES,
    add_engineered_features,
    attach_recent_event_text,
    verify_no_future_leakage,
)

METRIC_COLS = ["precision", "recall", "f1", "auroc", "auprc", "brier", "log_loss", "mae_minutes"]
RANKINGS_PATH = SNAPSHOT_DIR / "hillclimb_feature_rankings.json"
HORIZON = 30


def _num(value) -> int | float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return round(v, 1) if isfinite(v) else None


def _part_of_day(hour: float) -> str:
    if hour < 5:
        return "night"
    if hour < 12:
        return "morning"
    if hour < 17:
        return "afternoon"
    if hour < 21:
        return "evening"
    return "night"


def _fmt(value, suffix=" min") -> str:
    return f"{_num(value):g}{suffix}" if _num(value) is not None else "unknown"


def engineered_state(row: pd.Series) -> dict:
    """Plain-English anchor plus engineered personal-routine facts for Jev."""
    state = row["state"]
    hour = float(row["local_hour"]) if pd.notna(row.get("local_hour")) else 0.0
    if state == "sleep":
        description = (
            f"The baby is currently napping (started {_fmt(row.get('elapsed_minutes'))} ago; "
            f"typical nap is {_fmt(row.get('typical_nap_duration_14d'))}, "
            f"elapsed/typical ratio {_fmt(row.get('elapsed_vs_typical_session_ratio'), '')}). "
            "The next_activity and time_to_next questions ask what happens AFTER this nap ends "
            "— a second nap does not immediately follow a nap."
        )
    elif state == "breastfeed":
        description = (
            f"The baby is currently breastfeeding (started {_fmt(row.get('elapsed_minutes'))} ago; "
            f"typical feed is {_fmt(row.get('typical_breastfeed_duration_14d'))}, "
            f"elapsed/typical ratio {_fmt(row.get('elapsed_vs_typical_session_ratio'), '')}). "
            "Predict what happens AFTER this feed ends — another breastfeed does not immediately follow."
        )
    else:
        description = (
            "The baby is currently awake and between logged care events. "
            "Predict what happens starting from NOW."
        )
    return {
        "state_description": description,
        "current_activity": state,
        "age_days": _num(row.get("age_days")),
        "age_months": _num(float(row["age_days"]) / 30.44) if pd.notna(row.get("age_days")) else None,
        "local_hour_decimal": _num(hour),
        "part_of_day": _part_of_day(hour),
        "elapsed_minutes": _num(row.get("elapsed_minutes")),
        "wake_window": {
            "minutes_since_sleep_end": _num(row.get("minutes_since_sleep_end")),
            "typical_wake_window_14d": _num(row.get("typical_wake_window_14d")),
            "wake_window_ratio": _num(row.get("wake_window_ratio")),
            "last_sleep_duration_min": _num(row.get("last_sleep_duration_min")),
            "last_sleep_was_night": _num(row.get("last_sleep_was_night")),
            "minutes_since_morning_wake": _num(row.get("minutes_since_morning_wake")),
        },
        "breastfeeding": {
            "minutes_since_breastfeed_end": _num(row.get("minutes_since_breastfeed_end")),
            "minutes_since_breastfeed_start": _num(row.get("minutes_since_breastfeed")),
            "typical_feed_interval_14d": _num(row.get("typical_feed_interval_14d")),
            "feed_interval_ratio": _num(row.get("feed_interval_ratio")),
            "last_breastfeed_duration_min": _num(row.get("last_breastfeed_duration_min")),
            "typical_breastfeed_duration_14d": _num(row.get("typical_breastfeed_duration_14d")),
        },
        "nappy": {
            "minutes_since_nappy_change": _num(row.get("minutes_since_nappy_change")),
            "typical_nappy_interval_14d": _num(row.get("typical_nappy_interval_14d")),
            "nappy_interval_ratio": _num(row.get("nappy_interval_ratio")),
        },
        "today_so_far": {
            "naps": _num(row.get("naps_today_so_far")),
            "nap_minutes": _num(row.get("nap_minutes_today_so_far")),
            "breastfeeds": _num(row.get("breastfeeds_today_so_far")),
            "nappies": _num(row.get("nappies_today_so_far")),
        },
        "last_24h": {
            "sleep_minutes": _num(row.get("sleep_minutes_24h")),
            "breastfeed_count": _num(row.get("breastfeed_count_24h")),
            "nappy_count": _num(row.get("nappy_count_24h")),
        },
        "recent_14d_per_day": {
            "naps": _num(row.get("recent_14d_naps_per_day")),
            "feeds": _num(row.get("recent_14d_feeds_per_day")),
            "nappies": _num(row.get("recent_14d_nappies_per_day")),
        },
        "recent_events_oldest_first": row.get("recent_events_text") or "none recorded",
        "last_event_code": _num(row.get("last_event_code")),
        "prev_event_code": _num(row.get("prev_event_code")),
    }


def engineered_questions(row: pd.Series) -> dict[str, Choice]:
    """Engineered Choice questions with an unambiguous anchor and fallback."""
    state = row["state"]
    if state == "sleep":
        anchor = "after the current nap ends"
        anchor_note = (
            "The anchor is the end of the current nap. next_activity and time_to_next ask what "
            "happens AFTER this nap ends — a second nap does not immediately follow a nap."
        )
    elif state == "breastfeed":
        anchor = "after the current breastfeed ends"
        anchor_note = (
            "The anchor is the end of the current breastfeed. next_activity and time_to_next ask "
            "what happens AFTER this feed ends — another breastfeed does not immediately follow."
        )
    else:
        anchor = "from now"
        anchor_note = (
            "The baby is awake and between logged care events. The anchor is NOW; predict what "
            "happens starting from now."
        )
    questions: dict[str, Choice] = {
        "next_activity": Choice(
            instructions=(
                f"{anchor_note} Forecast the first logged care event within {HORIZON} minutes {anchor}, "
                "based on the current state and the baby's personal routine facts. "
                f"Use no_care_event_within_{HORIZON}m if no nap, nappy change, or breastfeed begins in the window."
            ),
            criteria={
                "nap": "A daytime sleep (nap) begins first, after the anchor.",
                "nappy_change": "A nappy change occurs first, after the anchor.",
                "breastfeed": "Breastfeeding begins first, after the anchor.",
                f"no_care_event_within_{HORIZON}m": (
                    f"No nap, nappy change, or breastfeed begins within {HORIZON} minutes {anchor}."
                ),
            },
        ),
        "time_to_next": Choice(
            instructions=(
                f"{anchor_note} Forecast how long after the anchor ({anchor}) the first logged care "
                "event begins, based on the current state and the baby's personal routine facts."
            ),
            criteria={
                "0_to_15": "The first care event begins within 15 minutes after the anchor.",
                "15_to_30": "The first care event begins after 15 and within 30 minutes after the anchor.",
                "30_to_60": "The first care event begins after 30 and within 60 minutes after the anchor.",
                "over_60": "The first care event begins after more than 60 minutes after the anchor.",
            },
        ),
    }
    if state != "between_events":
        questions["ending"] = Choice(
            instructions=(
                "Forecast how much time remains in the activity currently in progress, "
                "using its elapsed time versus the baby's typical duration for this kind of session."
            ),
            criteria={
                "0_to_5": "The current activity ends within 5 minutes.",
                "5_to_15": "The current activity ends after 5 and within 15 minutes.",
                "15_to_30": "The current activity ends after 15 and within 30 minutes.",
                "over_30": "The current activity ends after more than 30 minutes.",
            },
        )
    return questions


def engineered_postprocess(answers, row: pd.Series) -> dict[str, dict[str, float]]:
    """Extract probabilities, mapping the renamed fallback back to ``play``."""
    out: dict[str, dict[str, float]] = {}
    for target, classes in TARGETS.items():
        if target not in answers or target not in row.index or pd.isna(row[target]):
            continue
        answer = answers[target]
        probs = answer.get("probabilities") if isinstance(answer, dict) else getattr(answer, "probabilities", None)
        if not probs:
            continue
        values = {cls: float(probs.get(cls, 0.0)) for cls in classes}
        if target == "next_activity":
            fallback = probs.get(f"no_care_event_within_{HORIZON}m", 0.0)
            values["play"] = float(probs.get("play", 0.0)) + float(fallback)
        total = sum(values.values())
        if total > 0:
            out[target] = {cls: value / total for cls, value in values.items()}
    return out


def _feature_rankings(train: pd.DataFrame, target: str, classes) -> list[dict]:
    """Gain-based feature importances, fitted on train rows only."""
    labelled = train.dropna(subset=[target])
    codes = pd.Categorical(labelled[target].astype(str), categories=list(classes)).codes
    model = XGBClassifier(n_estimators=120, max_depth=4, learning_rate=0.08, random_state=42, n_jobs=2)
    model.fit(labelled[list(ENGINEERED_FEATURES)], codes)
    scores = model.get_booster().get_score(importance_type="gain")
    # Keys are column names when fit on a DataFrame, else f0..fN.
    ranked = sorted(
        ({"feature": name, "gain": float(scores.get(name, scores.get(f"f{i}", 0.0)))}
         for i, name in enumerate(ENGINEERED_FEATURES)),
        key=lambda r: -r["gain"],
    )
    return [{"rank": i + 1, **r} for i, r in enumerate(ranked)]


def main() -> None:
    events = load_activity_events()
    print("verifying no future leakage ...", flush=True)
    assert verify_no_future_leakage(events), "future leakage detected"
    print("leakage check passed")

    df = add_engineered_features(build_hillclimb_dataset(events), events)
    panel = select_eval_panel(df, "val", n=800, seed=42)
    panel = panel.copy()
    panel["recent_events_text"] = attach_recent_event_text(panel, events, k=4)
    train = df[df["split"] == "train"]
    print(f"dataset: {len(df):,} rows (snapshot={df.attrs.get('snapshot')}); val panel: {len(panel)} rows")

    results: dict[str, dict[str, dict]] = {}
    rankings: dict[str, list[dict]] = {}
    for target, classes in TARGETS.items():
        probs = run_xgboost(train, panel, ENGINEERED_FEATURES, target, classes)
        results.setdefault("iter1_xgb_engineered", {})[target] = compute_metrics(
            panel[target], probs, classes, train_df=train, target=target, eval_df=panel,
        )
        print(f"xgb {target}: {results['iter1_xgb_engineered'][target]}")
        rankings[target] = _feature_rankings(train, target, classes)

    RANKINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RANKINGS_PATH.write_text(json.dumps(rankings, indent=2, sort_keys=True))
    print(f"feature rankings: {RANKINGS_PATH}")

    jev_probs, usage = run_jev(
        panel, engineered_state, engineered_questions,
        cache_name="iter1_jev_engineered", model="jev-latest", concurrency=16,
        postprocess_fn=engineered_postprocess,
    )
    print(f"jev usage: {usage}")
    for target, classes in TARGETS.items():
        if target not in jev_probs:
            print(f"jev {target}: no predictions")
            continue
        results.setdefault("iter1_jev_engineered", {})[target] = compute_metrics(
            panel[target], jev_probs[target], classes, train_df=train, target=target, eval_df=panel,
        )
        print(f"jev {target}: {results['iter1_jev_engineered'][target]}")

    # Full comparison: Iteration 0 from the ledger + Iteration 1 just run.
    iter0 = next((r for r in load_ledger(LEDGER_PATH) if r.get("iteration") == 0), {})
    combined: dict[str, dict[str, dict]] = {}
    for model in ("iter0_xgb_baseline", "iter0_jev_baseline"):
        if model in iter0.get("results", {}):
            combined[model] = iter0["results"][model]
    combined.update(results)
    rows = []
    for model, by_target in combined.items():
        for target, metrics in by_target.items():
            rows.append({"model": model, "target": target, **{c: metrics.get(c) for c in METRIC_COLS}})
    table = pd.DataFrame(rows).set_index(["model", "target"])
    print("\n=== Iteration 1 comparison (val, n=800) ===")
    print(table.round(4).to_string())

    print("\n=== per-class: iter1_jev_engineered ===")
    for target, classes in TARGETS.items():
        if target not in jev_probs:
            continue
        print(f"-- {target} --")
        print(per_class_metrics(panel[target], jev_probs[target], classes).round(4).to_string())

    print("\n=== top 15 features per target (train only, gain) ===")
    for target, ranked in rankings.items():
        print(f"-- {target} --")
        for r in ranked[:15]:
            print(f"  {r['rank']:>2}. {r['feature']:<38} gain={r['gain']:.2f}")

    print(f"\nJev cost: {usage.get('input_tokens')} input tokens, ${usage.get('usd_cost'):.6f}")

    record_experiment(LEDGER_PATH, {
        "iteration": 1, "split": "val", "panel_n": len(panel), "seed": 42,
        "snapshot": df.attrs.get("snapshot"), "results": results, "jev_usage": usage,
        "feature_rankings_path": str(RANKINGS_PATH),
    })
    print(f"\nledger: {LEDGER_PATH} ({len(load_ledger(LEDGER_PATH))} records)")


if __name__ == "__main__":
    main()
