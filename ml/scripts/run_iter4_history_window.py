"""Iteration 4: recent-data vs full-history sweep for BOTH XGBoost and Jev.

Same ``val`` panel as Iterations 1-3 (``n=800``, ``seed=42``); never touches
``test``.

XGBoost sweep (``ENGINEERED_FEATURES``, default 14-day baselines): train is
filtered per baby to the last ``train_days`` of that baby's train rows
(``14`` / ``30`` / ``60`` / ``None`` = all train history), then fit and
evaluated on the val panel for all three targets.

Jev sweep (``jev-latest``, concurrency 16, ``engineered_questions`` /
``engineered_postprocess``): ``state_focused_narrative`` (Top-10 consensus
facts + the three session-duration facts + clock time + last 2 events) over
causal rolling baselines of different lookbacks -- ``3h_only`` (no
baselines), ``7d``, ``14d``, ``60d`` and expanding all-history -- each with
its own cache name. Appends Iteration 4 results to the hill-climb ledger.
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
    state_focused_narrative,
)

METRIC_COLS = ["precision", "recall", "f1", "auroc", "auprc", "brier", "log_loss", "mae_minutes"]
XGB_WINDOWS: tuple[tuple[int | None, str], ...] = ((14, "14d"), (30, "30d"), (60, "60d"), (None, "full"))
# (name, baseline_window_days, window_label, include_baselines)
JEV_VARIANTS: tuple[tuple[str, int | None, str, bool], ...] = (
    ("iter4_jev_hist_3h_only", 14, "14-day", False),
    ("iter4_jev_hist_7d", 7, "7-day", True),
    ("iter4_jev_hist_14d", 14, "14-day", True),
    ("iter4_jev_hist_60d", 60, "60-day", True),
    ("iter4_jev_hist_all", None, "all-history", True),
)


def filter_train_by_history(train: pd.DataFrame, train_days: int | None) -> pd.DataFrame:
    """Keep only rows within ``train_days`` of each baby's max train time.

    ``None`` keeps all train rows. The cutoff is per baby, from the full
    train frame's max ``prediction_time`` for that baby.
    """
    if train_days is None:
        return train.copy()
    max_time = train.groupby("baby_id")["prediction_time"].max()
    cutoff = max_time - pd.Timedelta(days=train_days)
    keep = train["prediction_time"] >= train["baby_id"].map(cutoff)
    return train.loc[keep].copy()


def build_panel(events: pd.DataFrame, base: pd.DataFrame, window_days: int | None,
                cache: dict) -> pd.DataFrame:
    """Val panel (n=800, seed=42) with baselines computed for ``window_days``."""
    if window_days not in cache:
        cache[window_days] = add_engineered_features(base, events, baseline_window_days=window_days)
    panel = select_eval_panel(cache[window_days], "val", n=800, seed=42).copy()
    panel["recent_events_text"] = attach_recent_event_text(panel, events, k=4)
    return panel


def _print_table(title: str, rows: list[dict]) -> pd.DataFrame:
    table = pd.DataFrame(rows).set_index(["model", "target"])
    print(f"\n=== {title} ===")
    print(table.round(4).to_string())
    return table


def _winner(rows: list[dict], models: list[str]) -> None:
    print("\n=== winner per target (macro F1, then Brier) ===")
    for target in TARGETS:
        scored = [(r["model"], r["f1"], r["brier"]) for r in rows
                  if r["target"] == target and r["model"] in models and r.get("f1") is not None]
        if not scored:
            continue
        scored.sort(key=lambda r: (-r[1], r[2] if r[2] is not None else 1e9))
        print(f"  {target}: {scored[0][0]} (f1={scored[0][1]:.4f}, brier={scored[0][2]:.4f})"
              f" -- all: " + ", ".join(f"{m} f1={f:.4f}" for m, f, _ in scored))


def main() -> None:
    events = load_activity_events()
    base = build_hillclimb_dataset(events)
    feature_cache: dict[int | None, pd.DataFrame] = {}
    panel14 = build_panel(events, base, 14, feature_cache)
    train_full = feature_cache[14].loc[feature_cache[14]["split"] == "train"]
    print(f"dataset: {len(feature_cache[14]):,} rows (snapshot={feature_cache[14].attrs.get('snapshot')}); "
          f"val panel: {len(panel14)} rows; train: {len(train_full):,} rows")

    results: dict[str, dict[str, dict]] = {}
    xgb_train_counts: dict[str, dict] = {}

    # --- XGBoost: training-history window sweep (ENGINEERED_FEATURES) ---
    for train_days, suffix in XGB_WINDOWS:
        name = f"iter4_xgb_hist_{suffix}"
        filtered = filter_train_by_history(train_full, train_days)
        per_baby = {str(k): int(v) for k, v in filtered.groupby("baby_id").size().items()}
        xgb_train_counts[name] = {"train_days": train_days, "total_rows": int(len(filtered)),
                                  "per_baby": per_baby}
        print(f"\n{name}: train_days={train_days} -> {len(filtered):,} train rows {per_baby}")
        for target, classes in TARGETS.items():
            probs = run_xgboost(filtered, panel14, ENGINEERED_FEATURES, target, classes)
            results.setdefault(name, {})[target] = compute_metrics(
                panel14[target], probs, classes, train_df=filtered, target=target, eval_df=panel14)
        print(f"{name} done: " + ", ".join(f"{t} f1={results[name][t]['f1']:.4f}" for t in TARGETS))

    # --- Jev: lookback-history window sweep (focused narrative) ---
    usages: dict[str, dict] = {}
    sample = panel14.iloc[0]
    print(f"\n=== sample focused states (panel row 0: state={sample['state']}, {sample['prediction_time']}) ===")
    for name, window_days, window_label, include_baselines in JEV_VARIANTS:
        rendered = state_focused_narrative(sample, include_baselines=include_baselines,
                                           window_label=window_label)
        print(f"\n--- {name} (window_days={window_days}, include_baselines={include_baselines}) ---")
        print(json.dumps(rendered, indent=2, default=str))

    for name, window_days, window_label, include_baselines in JEV_VARIANTS:
        panel = panel14 if window_days == 14 else build_panel(events, base, window_days, feature_cache)
        assert panel.index.equals(panel14.index), f"{name}: panel indices differ from 14d panel"
        probs, usage = run_jev(
            panel,
            partial(state_focused_narrative, include_baselines=include_baselines,
                    window_label=window_label),
            engineered_questions, cache_name=name, model="jev-latest", concurrency=16,
            postprocess_fn=engineered_postprocess,
        )
        usages[name] = usage
        print(f"{name} usage: {usage}")
        for target, classes in TARGETS.items():
            if target not in probs:
                print(f"{name} {target}: no predictions")
                continue
            results.setdefault(name, {})[target] = compute_metrics(
                panel[target], probs[target], classes, train_df=train_full, target=target, eval_df=panel)
            print(f"{name} {target}: {results[name][target]}")

    # --- Comparison tables ---
    xgb_rows, jev_rows, combined_rows = [], [], []
    for name in [f"iter4_xgb_hist_{s}" for _, s in XGB_WINDOWS]:
        for target, metrics in results.get(name, {}).items():
            row = {"model": name, "target": target, **{c: metrics.get(c) for c in METRIC_COLS},
                   "train_rows": xgb_train_counts[name]["total_rows"],
                   "train_days": xgb_train_counts[name]["train_days"],
                   "mean_input_tokens": None, "usd_cost": None}
            xgb_rows.append(row)
            combined_rows.append(row)
    for name, _, _, _ in JEV_VARIANTS:
        usage = usages.get(name) or {}
        for target, metrics in results.get(name, {}).items():
            row = {"model": name, "target": target, **{c: metrics.get(c) for c in METRIC_COLS},
                   "train_rows": None, "train_days": None,
                   "mean_input_tokens": (usage["input_tokens"] / usage["rows"]) if usage else None,
                   "usd_cost": usage.get("usd_cost") if usage else None}
            jev_rows.append(row)
            combined_rows.append(row)
    _print_table("Iteration 4 XGBoost training-history sweep (val, n=800, seed=42)", xgb_rows)
    _print_table("Iteration 4 Jev lookback-history sweep (val, n=800, seed=42)", jev_rows)
    _print_table("Iteration 4 combined (val, n=800, seed=42)", combined_rows)
    _winner(xgb_rows, [f"iter4_xgb_hist_{s}" for _, s in XGB_WINDOWS])
    _winner(jev_rows, [v[0] for v in JEV_VARIANTS])

    record_experiment(LEDGER_PATH, {
        "iteration": 4, "split": "val", "panel_n": len(panel14), "seed": 42,
        "snapshot": feature_cache[14].attrs.get("snapshot"),
        "results": results, "jev_usage": usages,
        "xgb_train_row_counts": xgb_train_counts,
        "jev_variants": [{"name": n, "baseline_window_days": w, "window_label": lab,
                          "include_baselines": inc} for n, w, lab, inc in JEV_VARIANTS],
    })
    print(f"\nledger: {LEDGER_PATH} ({len(load_ledger(LEDGER_PATH))} records)")


if __name__ == "__main__":
    main()
