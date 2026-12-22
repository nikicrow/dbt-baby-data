"""Iteration 6A: clean KNN-10 in-context learning + decomposed Choice/Noul.

Same ``val`` panel as Iterations 0-5 (``n=800``, ``seed=42``); never touches
``test``.

* ``iter6a_jev_latest_knn10_decomposed`` (``jev-latest``) and
  ``iter6a_jev_preview_knn10_decomposed`` (``jev-preview``): one Jev call per
  row with ``state_knn10_clean`` + ``decomposed_questions``.  From each
  cached run, all three zero-shot views (``choice``, ``noul``,
  ``blend_50_50``) are scored across all three targets.
* Comparators: ``iter5a_xgb_priors_full`` and ``iter1_xgb_engineered``
  (re-run), plus ``iter5c_jev_priors_knn`` (re-extracted from its cache,
  falling back to the Iter-5 ledger record if the cache is absent).
* Appends Iteration 6A results to the hill-climb ledger.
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
from baby_ml.hillclimb_decomposed import (
    decomposed_questions,
    extract_blend_probs,
    extract_choice_probs,
    extract_noul_probs,
    probs_from_cache,
    retrieve_knn_weighted,
    state_knn10_clean,
)
from baby_ml.hillclimb_features import (
    ENGINEERED_FEATURES,
    add_engineered_features,
    attach_recent_event_text,
)
from baby_ml.hillclimb_priors import (
    PRIOR_FEATURES,
    add_causal_prior_features,
    verify_prior_causality,
)
from baby_ml.hillclimb_states import engineered_postprocess

METRIC_COLS = ["precision", "recall", "f1", "auroc", "auprc", "brier", "log_loss", "mae_minutes"]
FEATURES_PRIORS = tuple(ENGINEERED_FEATURES) + tuple(PRIOR_FEATURES)
VIEWS = {
    "choice": extract_choice_probs,
    "noul": extract_noul_probs,
    "blend_50_50": partial(extract_blend_probs, alpha=0.5),
}
JEV_RUNS = (
    ("iter6a_jev_latest_knn10_decomposed", "jev-latest"),
    ("iter6a_jev_preview_knn10_decomposed", "jev-preview"),
)


def _print_table(title: str, rows: list[dict]) -> pd.DataFrame:
    table = pd.DataFrame(rows).set_index(["model", "target"])
    print(f"\n=== {title} ===")
    print(table.round(4).to_string())
    return table


def _evaluate(name: str, probs_by_target: dict, val_panel: pd.DataFrame, train_df: pd.DataFrame) -> dict:
    results = {}
    for target, classes in TARGETS.items():
        if target not in probs_by_target:
            print(f"{name} {target}: no predictions")
            continue
        results[target] = compute_metrics(
            val_panel[target], probs_by_target[target], classes,
            train_df=train_df, target=target, eval_df=val_panel)
        print(f"{name} {target}: f1={results[target]['f1']:.4f} auroc={results[target]['auroc']:.4f} "
              f"brier={results[target]['brier']:.4f} log_loss={results[target]['log_loss']:.4f} "
              f"mae={results[target].get('mae_minutes')}")
    return results


def _mean_f1(results: dict) -> float:
    vals = [m["f1"] for m in results.values() if "f1" in m]
    return sum(vals) / len(vals) if vals else float("nan")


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

    knn_map = retrieve_knn_weighted(val_panel, train_full, k=10, recent_days=60)
    knn_counts = [len(entry.get("lines", [])) for entry in knn_map.values()]
    print(f"KNN-10: {len(knn_map)} query rows, mean {sum(knn_counts) / max(len(knn_counts), 1):.2f} neighbours/row, "
          f"rows with <10: {sum(c < 10 for c in knn_counts)}")
    print("=== sample state_knn10_clean (panel row 0) ===")
    print(json.dumps(state_knn10_clean(val_panel.iloc[0], knn_map), indent=2, default=str))

    state_fn = partial(state_knn10_clean, knn_map=knn_map)
    results: dict[str, dict[str, dict]] = {}
    usages: dict[str, dict] = {}
    view_probs: dict[str, dict[str, dict[str, pd.DataFrame]]] = {}

    for cache_name, model in JEV_RUNS:
        print(f"\n=== {cache_name} (model={model}) ===")
        _probs, usage = run_jev(
            val_panel, state_fn, decomposed_questions,
            cache_name=cache_name, model=model, concurrency=16,
            postprocess_fn=extract_choice_probs,
        )
        usages[cache_name] = usage
        print(f"{cache_name} usage: {usage}")
        view_probs[cache_name] = {}
        for view, extractor in VIEWS.items():
            probs = probs_from_cache(cache_name, val_panel, extractor)
            view_probs[cache_name][view] = probs
            name = f"{cache_name}__{view}"
            results[name] = _evaluate(name, probs, val_panel, train_full)

    # --- XGBoost comparators (re-run on the same panel) ---
    print("\n=== XGBoost comparators ===")
    for name, features in (
        ("iter5a_xgb_priors_full", FEATURES_PRIORS),
        ("iter1_xgb_engineered", tuple(ENGINEERED_FEATURES)),
    ):
        results[name] = {}
        for target, classes in TARGETS.items():
            probs = run_xgboost(train_full, val_panel, features, target, classes)
            results[name][target] = compute_metrics(
                val_panel[target], probs, classes, train_df=train_full, target=target, eval_df=val_panel)
        print(f"{name} done: " + ", ".join(f"{t} f1={results[name][t]['f1']:.4f}" for t in TARGETS))

    # --- Prior Jev comparator: re-extract from its cache, else ledger ---
    iter5c_results = None
    iter5c_probs = probs_from_cache("iter5c_jev_priors_knn", val_panel, engineered_postprocess)
    if iter5c_probs:
        iter5c_results = _evaluate("iter5c_jev_priors_knn", iter5c_probs, val_panel, train_full)
    else:
        for record in load_ledger(LEDGER_PATH):
            if record.get("iteration") == 5 and "iter5c_jev_priors_knn" in record.get("results", {}):
                iter5c_results = record["results"]["iter5c_jev_priors_knn"]
                print("iter5c_jev_priors_knn: cache absent, using Iter-5 ledger metrics")
                break
    if iter5c_results:
        results["iter5c_jev_priors_knn"] = iter5c_results

    # --- Full comparison table ---
    rows: list[dict] = []
    for name, res in results.items():
        usage = usages.get(name.split("__")[0]) if "__" in name else None
        for target, metrics in res.items():
            rows.append({"model": name, "target": target,
                         **{c: metrics.get(c) for c in METRIC_COLS},
                         "mean_input_tokens": (usage["input_tokens"] / usage["rows"]) if usage else None,
                         "usd_cost": usage.get("usd_cost") if usage else None})
    _print_table("Iteration 6A full metrics (val, n=800, seed=42)", rows)

    # --- Per-class breakdown for the best view (highest mean F1) ---
    best_name, best_results = max(
        ((name, res) for name, res in results.items() if name.startswith("iter6a_")),
        key=lambda item: _mean_f1(item[1]), default=(None, {}),
    )
    print(f"\nBest Iter-6A view by mean F1: {best_name} (mean F1={_mean_f1(best_results):.4f})")
    if best_name:
        cache_name, view = best_name.split("__", 1)
        for target, classes in TARGETS.items():
            probs = view_probs[cache_name][view].get(target)
            if probs is not None:
                print(f"\n=== per-class: {best_name} -- {target} ===")
                print(per_class_metrics(val_panel[target], probs, classes).round(4).to_string())

    record_experiment(LEDGER_PATH, {
        "iteration": 6, "sub_iteration": "6A", "split": "val", "panel_n": len(val_panel), "seed": 42,
        "snapshot": df.attrs.get("snapshot"),
        "results": results, "jev_usage": usages,
        "knn_k": 10, "knn_recent_days": 60,
        "knn_mean_neighbours": sum(knn_counts) / max(len(knn_counts), 1),
        "knn_rows_with_lt_10": int(sum(c < 10 for c in knn_counts)),
        "best_iter6a_view": best_name, "best_iter6a_mean_f1": _mean_f1(best_results) if best_name else None,
        "features": list(FEATURES_PRIORS), "prior_window_days": 30,
    })
    print(f"\nledger: {LEDGER_PATH} ({len(load_ledger(LEDGER_PATH))} records)")


if __name__ == "__main__":
    main()
