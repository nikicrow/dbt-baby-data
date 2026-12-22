"""Iteration 3: feature-subset selection (Top 5/10/15 vs All 44) on ``val`` only.

Consensus ranking is computed strictly from the train-only gain rankings in
``hillclimb_feature_rankings.json`` (per-target gain normalised by that
target's max gain, averaged across the 3 targets). XGBoost is fit on train
with only the consensus Top-K features; Jev (``jev-latest``, concurrency 16)
reads ``state_concise_narrative_topk`` restricted to the same Top-K, plus
``engineered_questions`` / ``engineered_postprocess``. Same panel as
Iterations 1-2 (``val``, n=800, seed=42). Never touches ``test``.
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
    SNAPSHOT_DIR,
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
    state_concise_narrative_topk,
)

METRIC_COLS = ["precision", "recall", "f1", "auroc", "auprc", "brier", "log_loss", "mae_minutes"]
RANKINGS_PATH = SNAPSHOT_DIR / "hillclimb_feature_rankings.json"
KS = (5, 10, 15)


def compute_consensus(rankings: dict) -> list[dict]:
    """Average per-target max-normalised gains across the 3 targets."""
    scores: dict[str, float] = {}
    for target in TARGETS:
        entries = rankings[target]
        max_gain = max(e["gain"] for e in entries) or 1.0
        for e in entries:
            scores[e["feature"]] = scores.get(e["feature"], 0.0) + e["gain"] / max_gain
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    return [{"rank": i + 1, "feature": f, "consensus_score": v / len(TARGETS)}
            for i, (f, v) in enumerate(ranked)]


def main() -> None:
    rankings = json.loads(RANKINGS_PATH.read_text())
    consensus = compute_consensus(rankings)
    assert [c["feature"] for c in consensus] and len(consensus) == len(ENGINEERED_FEATURES), consensus
    assert set(c["feature"] for c in consensus) == set(ENGINEERED_FEATURES)
    rankings["consensus"] = consensus
    RANKINGS_PATH.write_text(json.dumps(rankings, indent=2, sort_keys=True))
    print(f"consensus ranking saved to {RANKINGS_PATH} (preserved per-target keys)")
    print("=== Top 15 consensus features (train-only, max-normalised mean gain) ===")
    for c in consensus[:15]:
        print(f"  {c['rank']:>2}. {c['feature']:<38} consensus_score={c['consensus_score']:.4f}")
    topk = {k: [c["feature"] for c in consensus[:k]] for k in KS}
    for k, feats in topk.items():
        print(f"Top {k}: {feats}")

    events = load_activity_events()
    df = add_engineered_features(build_hillclimb_dataset(events), events)
    panel = select_eval_panel(df, "val", n=800, seed=42)
    panel = panel.copy()
    panel["recent_events_text"] = attach_recent_event_text(panel, events, k=4)
    train = df[df["split"] == "train"]
    print(f"dataset: {len(df):,} rows (snapshot={df.attrs.get('snapshot')}); val panel: {len(panel)} rows")

    results: dict[str, dict[str, dict]] = {}
    usages: dict[str, dict] = {}

    # --- XGBoost: consensus Top-K ---
    for k in KS:
        name = f"iter3_xgb_top{k}"
        for target, classes in TARGETS.items():
            probs = run_xgboost(train, panel, topk[k], target, classes)
            results.setdefault(name, {})[target] = compute_metrics(
                panel[target], probs, classes, train_df=train, target=target, eval_df=panel)
        print(f"{name} done: " + ", ".join(f"{t} f1={results[name][t]['f1']:.4f}" for t in TARGETS))

    # --- XGBoost: per-target Top-K (check vs consensus) ---
    per_target_results: dict[str, dict[str, dict]] = {}
    per_target_topk: dict[str, dict[str, list[str]]] = {}
    for target, classes in TARGETS.items():
        per_target_topk[target] = {}
        for k in KS:
            feats = [e["feature"] for e in rankings[target][:k]]
            per_target_topk[target][f"top{k}"] = feats
            probs = run_xgboost(train, panel, feats, target, classes)
            per_target_results.setdefault(f"iter3_xgb_per_target_{target}", {})[f"top{k}"] = compute_metrics(
                panel[target], probs, classes, train_df=train, target=target, eval_df=panel)
    print("\n=== per-target Top-K XGBoost vs consensus Top-K (same K, same target) ===")
    for target in TARGETS:
        for k in KS:
            pt = per_target_results[f"iter3_xgb_per_target_{target}"][f"top{k}"]
            co = results[f"iter3_xgb_top{k}"][target]
            overlap = len(set(per_target_topk[target][f"top{k}"]) & set(topk[k]))
            print(f"  {target} top{k}: per-target f1={pt['f1']:.4f} brier={pt['brier']:.4f} | "
                  f"consensus f1={co['f1']:.4f} brier={co['brier']:.4f} | feature overlap {overlap}/{k} "
                  f"{'(notably different)' if abs(pt['f1'] - co['f1']) >= 0.03 else ''}")

    # --- All (44) XGBoost baseline (re-run, deterministic) ---
    for target, classes in TARGETS.items():
        probs = run_xgboost(train, panel, ENGINEERED_FEATURES, target, classes)
        results.setdefault("iter1_xgb_engineered", {})[target] = compute_metrics(
            panel[target], probs, classes, train_df=train, target=target, eval_df=panel)
    print("iter1_xgb_engineered (All 44) re-run done")

    # --- Samples for Top 5 / 10 / 15 ---
    sample = panel.iloc[0]
    print(f"\n=== sample rendered states (panel row 0: state={sample['state']}, {sample['prediction_time']}) ===")
    for k in KS:
        rendered = state_concise_narrative_topk(sample, topk[k])
        print(f"\n--- iter3_jev_top{k} (allowed={topk[k]}) ---")
        print(json.dumps(rendered, indent=2, default=str))

    # --- Jev: consensus Top-K ---
    for k in KS:
        name = f"iter3_jev_top{k}"
        probs, usage = run_jev(
            panel, partial(state_concise_narrative_topk, allowed_features=topk[k]),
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
                panel[target], probs[target], classes, train_df=train, target=target, eval_df=panel)
            print(f"{name} {target}: {results[name][target]}")

    # --- All (44) Jev baseline: Iter 2 v3 concise narrative from ledger ---
    iter2 = next((r for r in load_ledger(LEDGER_PATH) if r.get("iteration") == 2), {})
    combined: dict[str, dict[str, dict]] = {}
    if "iter2_jev_v3_concise_narrative" in iter2.get("results", {}):
        combined["iter2_jev_v3_concise_narrative"] = iter2["results"]["iter2_jev_v3_concise_narrative"]
    combined.update(results)

    order = [f"iter3_xgb_top{k}" for k in KS] + ["iter1_xgb_engineered"] + \
            [f"iter3_jev_top{k}" for k in KS] + ["iter2_jev_v3_concise_narrative"]
    rows = []
    for model in order:
        if model not in combined:
            continue
        usage = usages.get(model) or (iter2.get("jev_usage", {}).get(model) if model == "iter2_jev_v3_concise_narrative" else None)
        for target, metrics in combined[model].items():
            rows.append({
                "model": model, "target": target,
                **{c: metrics.get(c) for c in METRIC_COLS},
                "mean_input_tokens": (usage["input_tokens"] / usage["rows"]) if usage else None,
                "usd_cost": usage.get("usd_cost") if usage else None,
            })
    table = pd.DataFrame(rows).set_index(["model", "target"])
    print("\n=== Iteration 3 comparison (val, n=800, seed=42) ===")
    print(table.round(4).to_string())

    record_experiment(LEDGER_PATH, {
        "iteration": 3, "split": "val", "panel_n": len(panel), "seed": 42,
        "snapshot": df.attrs.get("snapshot"),
        "results": {k: v for k, v in results.items() if k.startswith("iter3_")},
        "jev_usage": usages,
        "consensus_topk": topk,
        "consensus_ranking": consensus,
        "per_target_topk": per_target_topk,
        "per_target_results": per_target_results,
        "feature_rankings_path": str(RANKINGS_PATH),
    })
    print(f"\nledger: {LEDGER_PATH} ({len(load_ledger(LEDGER_PATH))} records)")


if __name__ == "__main__":
    main()
