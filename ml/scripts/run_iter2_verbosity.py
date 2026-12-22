"""Iteration 2: feature text verbosity sweep for Jev on ``val`` only.

Holds the engineered features and ``engineered_questions`` /
``engineered_postprocess`` (now in ``baby_ml.hillclimb_states``) constant and
varies only the state formatter: terse KV, structured JSON, concise
narrative, verbose narrative. Same panel as Iteration 1
(``val``, n=800, seed=42). Never touches ``test``.
"""

import json
import sys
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
from baby_ml.hillclimb_states import (
    engineered_postprocess,
    engineered_questions,
    state_concise_narrative,
    state_structured_json,
    state_terse_kv,
    state_verbose_narrative,
)

METRIC_COLS = ["precision", "recall", "f1", "auroc", "auprc", "brier", "log_loss", "mae_minutes"]
VARIANTS = {
    "iter2_jev_v1_terse_kv": state_terse_kv,
    "iter2_jev_v2_structured_json": state_structured_json,
    "iter2_jev_v3_concise_narrative": state_concise_narrative,
    "iter2_jev_v4_verbose_narrative": state_verbose_narrative,
}


def main() -> None:
    events = load_activity_events()
    df = add_engineered_features(build_hillclimb_dataset(events), events)
    panel = select_eval_panel(df, "val", n=800, seed=42)
    panel = panel.copy()
    panel["recent_events_text"] = attach_recent_event_text(panel, events, k=4)
    train = df[df["split"] == "train"]
    print(f"dataset: {len(df):,} rows (snapshot={df.attrs.get('snapshot')}); val panel: {len(panel)} rows")

    # One sample rendered state per variant, for token-length / wording inspection.
    sample = panel.iloc[0]
    print(f"\n=== sample states (panel row 0: state={sample['state']}, {sample['prediction_time']}) ===")
    for name, fn in VARIANTS.items():
        rendered = fn(sample)
        text = json.dumps(rendered, indent=2, default=str)
        print(f"\n--- {name} ({len(text)} chars, ~{len(text) // 4} tokens) ---")
        print(text)

    results: dict[str, dict[str, dict]] = {}
    usages: dict[str, dict] = {}

    # Comparison baselines: XGB re-run (cheap, deterministic); Jev iter1 from ledger.
    for target, classes in TARGETS.items():
        probs = run_xgboost(train, panel, ENGINEERED_FEATURES, target, classes)
        results.setdefault("iter1_xgb_engineered", {})[target] = compute_metrics(
            panel[target], probs, classes, train_df=train, target=target, eval_df=panel,
        )
    print("iter1_xgb_engineered re-run done")

    for name, fn in VARIANTS.items():
        probs, usage = run_jev(
            panel, fn, engineered_questions,
            cache_name=name, model="jev-latest", concurrency=16,
            postprocess_fn=engineered_postprocess,
        )
        usages[name] = usage
        print(f"{name} usage: {usage}")
        for target, classes in TARGETS.items():
            if target not in probs:
                print(f"{name} {target}: no predictions")
                continue
            results.setdefault(name, {})[target] = compute_metrics(
                panel[target], probs[target], classes, train_df=train, target=target, eval_df=panel,
            )
            print(f"{name} {target}: {results[name][target]}")

    # Merge iter1 Jev from the ledger for the comparison table.
    iter1 = next((r for r in load_ledger(LEDGER_PATH) if r.get("iteration") == 1), {})
    combined: dict[str, dict[str, dict]] = {}
    if "iter1_jev_engineered" in iter1.get("results", {}):
        combined["iter1_jev_engineered"] = iter1["results"]["iter1_jev_engineered"]
    combined.update(results)

    rows = []
    for model, by_target in combined.items():
        usage = usages.get(model) or (iter1.get("jev_usage") if model == "iter1_jev_engineered" else None)
        for target, metrics in by_target.items():
            rows.append({
                "model": model, "target": target,
                **{c: metrics.get(c) for c in METRIC_COLS},
                "mean_input_tokens": (usage["input_tokens"] / usage["rows"]) if usage else None,
                "usd_cost": usage.get("usd_cost") if usage else None,
            })
    table = pd.DataFrame(rows).set_index(["model", "target"])
    print("\n=== Iteration 2 comparison (val, n=800, seed=42) ===")
    print(table.round(4).to_string())

    # Winner per target among the 4 verbosity variants (macro F1, then Brier).
    print("\n=== verbosity winner per target (macro F1) ===")
    for target in TARGETS:
        scored = [(m, combined[m][target]["f1"], combined[m][target].get("brier"))
                  for m in VARIANTS if target in combined.get(m, {})]
        if not scored:
            continue
        scored.sort(key=lambda r: (-r[1], r[2] if r[2] is not None else 1e9))
        print(f"  {target}: {scored[0][0]} (f1={scored[0][1]:.4f}, brier={scored[0][2]}) "
              f"-- all: " + ", ".join(f"{m} f1={f:.4f}" for m, f, _ in scored))

    record_experiment(LEDGER_PATH, {
        "iteration": 2, "split": "val", "panel_n": len(panel), "seed": 42,
        "snapshot": df.attrs.get("snapshot"),
        "results": {k: v for k, v in results.items() if k in VARIANTS},
        "jev_usage": usages,
    })
    print(f"\nledger: {LEDGER_PATH} ({len(load_ledger(LEDGER_PATH))} records)")


if __name__ == "__main__":
    main()
