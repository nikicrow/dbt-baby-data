"""Iteration 5: strictly-causal survival & transition priors + KNN few-shots.

Same ``val`` panel as Iterations 0-4 (``n=800``, ``seed=42``); never touches
``test``.

* ``iter5a_xgb_priors_full`` / ``iter5a_xgb_priors_30d``: XGBoost on
  ``ENGINEERED_FEATURES + PRIOR_FEATURES``, trained on all ``train`` rows
  and on the last 30 days of ``train`` (per baby).
* ``iter5b_jev_priors``: Jev (``jev-latest``, concurrency 16, cache
  ``iter5b_jev_priors``) with ``state_priors_narrative``.
* ``iter5c_jev_priors_knn``: Jev (``jev-latest``, concurrency 16, cache
  ``iter5c_jev_priors_knn``) with ``state_priors_knn_narrative`` (K=6
  recent few-shot examples retrieved from ``train`` only).

Both Jev variants use ``engineered_questions`` / ``engineered_postprocess``.
Appends Iteration 5 results to the hill-climb ledger.
"""

import json
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from baby_ml.activity import load_activity_events
from baby_ml.hillclimb import (
    LEDGER_PATH,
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
)
from baby_ml.hillclimb_priors import (
    PRIOR_FEATURES,
    add_causal_prior_features,
    retrieve_knn_examples,
    state_priors_knn_narrative,
    state_priors_narrative,
    verify_prior_causality,
)
from baby_ml.hillclimb_states import engineered_postprocess, engineered_questions

METRIC_COLS = ["precision", "recall", "f1", "auroc", "auprc", "brier", "log_loss", "mae_minutes"]
FEATURES = tuple(ENGINEERED_FEATURES) + tuple(PRIOR_FEATURES)


def filter_train_by_history(train: pd.DataFrame, train_days: int | None) -> pd.DataFrame:
    """Keep only rows within ``train_days`` of each baby's max train time."""
    if train_days is None:
        return train.copy()
    max_time = train.groupby("baby_id")["prediction_time"].max()
    cutoff = max_time - pd.Timedelta(days=train_days)
    return train.loc[train["prediction_time"] >= train["baby_id"].map(cutoff)].copy()


def _print_table(title: str, rows: list[dict]) -> pd.DataFrame:
    table = pd.DataFrame(rows).set_index(["model", "target"])
    print(f"\n=== {title} ===")
    print(table.round(4).to_string())
    return table


def main() -> None:
    events = load_activity_events()
    df = add_engineered_features(build_hillclimb_dataset(events), events, baseline_window_days=14)
    df = add_causal_prior_features(df, events, prior_window_days=30)
    print(f"dataset: {len(df):,} rows (snapshot={df.attrs.get('snapshot')})")

    print("verifying prior causality ...", flush=True)
    assert verify_prior_causality(df, events), "prior causality check failed"
    print("prior causality check passed")

    val_panel = select_eval_panel(df, "val", n=800, seed=42).copy()
    val_panel["recent_events_text"] = attach_recent_event_text(val_panel, events, k=2)
    train_full = df.loc[df["split"] == "train"]
    print(f"val panel: {len(val_panel)} rows; train: {len(train_full):,} rows")

    results: dict[str, dict[str, dict]] = {}
    usages: dict[str, dict] = {}
    xgb_train_counts: dict[str, dict] = {}

    # --- XGBoost with priors: full train vs last 30 days of train ---
    for name, train_days in (("iter5a_xgb_priors_full", None), ("iter5a_xgb_priors_30d", 30)):
        filtered = filter_train_by_history(train_full, train_days)
        xgb_train_counts[name] = {
            "train_days": train_days,
            "total_rows": int(len(filtered)),
            "per_baby": {str(k): int(v) for k, v in filtered.groupby("baby_id").size().items()},
        }
        print(f"\n{name}: train_days={train_days} -> {len(filtered):,} train rows")
        for target, classes in TARGETS.items():
            probs = run_xgboost(filtered, val_panel, FEATURES, target, classes)
            results.setdefault(name, {})[target] = compute_metrics(
                val_panel[target], probs, classes, train_df=filtered, target=target, eval_df=val_panel)
        print(f"{name} done: " + ", ".join(f"{t} f1={results[name][t]['f1']:.4f}" for t in TARGETS))

    # --- Jev: priors narrative ---
    print("\n=== sample state_priors_narrative (panel row 0) ===")
    print(json.dumps(state_priors_narrative(val_panel.iloc[0]), indent=2, default=str))

    probs_b, usage_b = run_jev(
        val_panel, state_priors_narrative, engineered_questions,
        cache_name="iter5b_jev_priors", model="jev-latest", concurrency=16,
        postprocess_fn=engineered_postprocess,
    )
    usages["iter5b_jev_priors"] = usage_b
    print(f"iter5b_jev_priors usage: {usage_b}")
    for target, classes in TARGETS.items():
        if target not in probs_b:
            print(f"iter5b_jev_priors {target}: no predictions")
            continue
        results.setdefault("iter5b_jev_priors", {})[target] = compute_metrics(
            val_panel[target], probs_b[target], classes, train_df=train_full, target=target, eval_df=val_panel)
        print(f"iter5b_jev_priors {target}: {results['iter5b_jev_priors'][target]}")

    # --- Jev: priors + KNN few-shot narrative ---
    knn_map = retrieve_knn_examples(val_panel, train_full, k=6, recent_days=45)
    print(f"\nKNN: {len(knn_map)} query rows, "
          f"mean {sum(len(v) for v in knn_map.values()) / max(len(knn_map), 1):.2f} examples/row")
    print("=== sample state_priors_knn_narrative (panel row 0) ===")
    print(json.dumps(state_priors_knn_narrative(val_panel.iloc[0], knn_map), indent=2, default=str))

    probs_c, usage_c = run_jev(
        val_panel, partial(state_priors_knn_narrative, knn_map=knn_map), engineered_questions,
        cache_name="iter5c_jev_priors_knn", model="jev-latest", concurrency=16,
        postprocess_fn=engineered_postprocess,
    )
    usages["iter5c_jev_priors_knn"] = usage_c
    print(f"iter5c_jev_priors_knn usage: {usage_c}")
    for target, classes in TARGETS.items():
        if target not in probs_c:
            print(f"iter5c_jev_priors_knn {target}: no predictions")
            continue
        results.setdefault("iter5c_jev_priors_knn", {})[target] = compute_metrics(
            val_panel[target], probs_c[target], classes, train_df=train_full, target=target, eval_df=val_panel)
        print(f"iter5c_jev_priors_knn {target}: {results['iter5c_jev_priors_knn'][target]}")

    # --- Full metrics table ---
    rows: list[dict] = []
    for name in ("iter5a_xgb_priors_full", "iter5a_xgb_priors_30d"):
        for target, metrics in results.get(name, {}).items():
            rows.append({"model": name, "target": target,
                         **{c: metrics.get(c) for c in METRIC_COLS},
                         "train_rows": xgb_train_counts[name]["total_rows"],
                         "train_days": xgb_train_counts[name]["train_days"],
                         "mean_input_tokens": None, "usd_cost": None})
    for name, probs in (("iter5b_jev_priors", probs_b), ("iter5c_jev_priors_knn", probs_c)):
        usage = usages.get(name) or {}
        for target, metrics in results.get(name, {}).items():
            rows.append({"model": name, "target": target,
                         **{c: metrics.get(c) for c in METRIC_COLS},
                         "train_rows": None, "train_days": None,
                         "mean_input_tokens": (usage["input_tokens"] / usage["rows"]) if usage else None,
                         "usd_cost": usage.get("usd_cost") if usage else None})
    _print_table("Iteration 5 full metrics (val, n=800, seed=42)", rows)

    # --- Per-class breakdowns for the two Jev variants ---
    for name, probs in (("iter5b_jev_priors", probs_b), ("iter5c_jev_priors_knn", probs_c)):
        print(f"\n=== per-class: {name} ===")
        for target, classes in TARGETS.items():
            if target not in probs:
                continue
            print(f"-- {target} --")
            print(per_class_metrics(val_panel[target], probs[target], classes).round(4).to_string())

    record_experiment(LEDGER_PATH, {
        "iteration": 5, "split": "val", "panel_n": len(val_panel), "seed": 42,
        "snapshot": df.attrs.get("snapshot"),
        "results": results, "jev_usage": usages,
        "xgb_train_row_counts": xgb_train_counts,
        "features": list(FEATURES),
        "prior_window_days": 30, "knn_k": 6, "knn_recent_days": 45,
    })
    print(f"\nledger: {LEDGER_PATH} ({len(load_ledger(LEDGER_PATH))} records)")


if __name__ == "__main__":
    main()
