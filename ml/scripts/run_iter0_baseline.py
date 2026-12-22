"""Iteration 0: baseline parity, XGBoost vs Jev on ``val`` only (never test)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from baby_ml.activity import FEATURES
from baby_ml.hillclimb import (
    LEDGER_PATH,
    TARGETS,
    baseline_questions,
    baseline_state,
    build_hillclimb_dataset,
    compute_metrics,
    load_ledger,
    per_class_metrics,
    record_experiment,
    run_jev,
    run_xgboost,
    select_eval_panel,
)

METRIC_COLS = ["precision", "recall", "f1", "auroc", "auprc", "brier", "log_loss", "mae_minutes"]


def main() -> None:
    df = build_hillclimb_dataset()
    panel = select_eval_panel(df, "val", n=800, seed=42)
    train = df[df["split"] == "train"]
    print(f"dataset: {len(df):,} rows (snapshot={df.attrs.get('snapshot')}); val panel: {len(panel)} rows")

    results: dict[str, dict[str, dict]] = {}
    for target, classes in TARGETS.items():
        probs = run_xgboost(train, panel, FEATURES, target, classes)
        results.setdefault("iter0_xgb_baseline", {})[target] = compute_metrics(
            panel[target], probs, classes, train_df=train, target=target, eval_df=panel,
        )
        print(f"xgb {target}: {results['iter0_xgb_baseline'][target]}")

    jev_probs, usage = run_jev(
        panel, baseline_state, baseline_questions,
        cache_name="iter0_jev_baseline", model="jev-latest", concurrency=16,
    )
    print(f"jev usage: {usage}")
    for target, classes in TARGETS.items():
        if target not in jev_probs:
            print(f"jev {target}: no predictions")
            continue
        results.setdefault("iter0_jev_baseline", {})[target] = compute_metrics(
            panel[target], jev_probs[target], classes, train_df=train, target=target, eval_df=panel,
        )
        print(f"jev {target}: {results['iter0_jev_baseline'][target]}")

    # Comparison table.
    rows = []
    for model, by_target in results.items():
        for target, metrics in by_target.items():
            rows.append({"model": model, "target": target, **{c: metrics.get(c) for c in METRIC_COLS}})
    table = pd.DataFrame(rows).set_index(["model", "target"])
    print("\n=== Iteration 0 comparison (val, n=800) ===")
    print(table.round(4).to_string())

    for model, probs_by_target in (("iter0_xgb_baseline", None), ("iter0_jev_baseline", jev_probs)):
        print(f"\n=== per-class: {model} ===")
        for target, classes in TARGETS.items():
            if model == "iter0_jev_baseline" and target not in jev_probs:
                continue
            probs = jev_probs[target] if model == "iter0_jev_baseline" else run_xgboost(
                train, panel, FEATURES, target, classes,
            )
            print(f"-- {target} --")
            print(per_class_metrics(panel[target], probs, classes).round(4).to_string())

    record_experiment(LEDGER_PATH, {
        "iteration": 0, "split": "val", "panel_n": len(panel), "seed": 42,
        "snapshot": df.attrs.get("snapshot"), "results": results, "jev_usage": usage,
    })
    print(f"\nledger: {LEDGER_PATH} ({len(load_ledger(LEDGER_PATH))} records)")


if __name__ == "__main__":
    main()
