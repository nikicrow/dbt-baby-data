"""Iteration 6B: pure-Jev calibration & decision heads, fitted on train ONLY.

Cal panel: ``select_train_calibration_panel`` (n=2000, recent 75d, seed=42).
Eval: ``val_panel`` (n=800, seed=42). Never touches ``test``.

Views (both pure Jev, decomposed questions):
  1. KNN-10 causal-trailing (k=10, window 60d, strictly <= t-2h inside train)
  2. Focused 14-day narrative, no KNN

Models: TempPriorCalibrator on View-1 blend_50_50; JevDecisionHead on
View 1 only; JevDecisionHead on both views; multiview + F1 multipliers
(fitted on cal_train OOF only). Comparators re-run / re-extracted.
Appends Iteration 6B to the hill-climb ledger.
"""

import json
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from baby_ml.activity import FEATURES, load_activity_events
from baby_ml.hillclimb import (
    LEDGER_PATH, TARGETS, build_hillclimb_dataset, compute_metrics,
    load_ledger, per_class_metrics, record_experiment, run_jev,
    run_xgboost, select_eval_panel,
)
from baby_ml.hillclimb_calibration import (
    JevDecisionHead, TempPriorCalibrator, apply_multipliers,
    fit_f1_multipliers, jev_cache_to_feature_df, retrieve_knn_causal_trailing,
    select_train_calibration_panel,
)
from baby_ml.hillclimb_decomposed import (
    decomposed_questions, extract_blend_probs, probs_from_cache,
    state_knn10_clean,
)
from baby_ml.hillclimb_features import (
    ENGINEERED_FEATURES, add_engineered_features, attach_recent_event_text,
)
from baby_ml.hillclimb_priors import PRIOR_FEATURES, add_causal_prior_features
from baby_ml.hillclimb_states import state_focused_narrative

METRIC_COLS = ["precision", "recall", "f1", "auroc", "auprc", "brier", "log_loss", "mae_minutes"]
FEATURES_PRIORS = tuple(ENGINEERED_FEATURES) + tuple(PRIOR_FEATURES)
BLEND = partial(extract_blend_probs, alpha=0.5)


def _print_table(title, rows):
    table = pd.DataFrame(rows).set_index(["model", "target"])
    print(f"\n=== {title} ===")
    print(table.round(4).to_string())
    return table


def _eval(name, probs_by_target, eval_df, train_df):
    results = {}
    for target, classes in TARGETS.items():
        if target not in probs_by_target or probs_by_target[target].empty:
            print(f"{name} {target}: no predictions"); continue
        results[target] = compute_metrics(
            eval_df[target], probs_by_target[target], classes,
            train_df=train_df, target=target, eval_df=eval_df)
        m = results[target]
        print(f"{name} {target}: f1={m['f1']:.4f} auroc={m['auroc']:.4f} "
              f"brier={m['brier']:.4f} log_loss={m['log_loss']:.4f} mae={m.get('mae_minutes')}")
    return results


def _add_anchor_flags(feats, source):
    out = feats.copy()
    out["is_sleep"] = (source["state"] == "sleep").astype(float)
    out["is_breastfeed"] = (source["state"] == "breastfeed").astype(float)
    return out


def _filter_train_by_history(train, train_days):
    max_time = train.groupby("baby_id")["prediction_time"].max()
    return train[train["prediction_time"] >= train["baby_id"].map(max_time - pd.Timedelta(days=train_days))]


def main():
    events = load_activity_events()
    df = add_engineered_features(build_hillclimb_dataset(events), events, baseline_window_days=14)
    df = add_causal_prior_features(df, events, prior_window_days=30)
    print(f"dataset: {len(df):,} rows (snapshot={df.attrs.get('snapshot')})")

    train = df[df["split"] == "train"].copy()
    cal_train = select_train_calibration_panel(df, n=2000, recent_days=75, seed=42).copy()
    val_panel = select_eval_panel(df, "val", n=800, seed=42).copy()
    assert (cal_train["split"] == "train").all() and (val_panel["split"] == "val").all()
    assert len(val_panel) == 800, len(val_panel)
    cal_train["recent_events_text"] = attach_recent_event_text(cal_train, events, k=2)
    val_panel["recent_events_text"] = attach_recent_event_text(val_panel, events, k=2)
    print(f"train: {len(train):,}  cal_train: {len(cal_train)}  val_panel: {len(val_panel)}")

    # Causal trailing KNN-10 (inside train, strictly <= t_i - 2h)
    knn_cal = retrieve_knn_causal_trailing(cal_train, train, k=10, window_days=60)
    knn_val = retrieve_knn_causal_trailing(val_panel, train, k=10, window_days=60)
    for label, m in (("cal", knn_cal), ("val", knn_val)):
        counts = [len(e.get("lines", [])) for e in m.values()]
        print(f"KNN-10 {label}: mean {np.mean(counts):.2f} neighbours/row, rows<10: {sum(c < 10 for c in counts)}")

    usages = {}
    # View 1: KNN-10 decomposed
    for label, panel, knn_map, cache in (
        ("cal_train", cal_train, knn_cal, "iter6b_cal_train_jev_preview_knn10"),
        ("val_panel", val_panel, knn_val, "iter6a_jev_preview_knn10_decomposed"),
    ):
        print(f"\n=== View1 KNN-10 {label} cache={cache} ===", flush=True)
        _, usage = run_jev(panel, partial(state_knn10_clean, knn_map=knn_map),
                           decomposed_questions, cache_name=cache,
                           model="jev-preview", concurrency=16)
        usages[cache] = usage; print(f"{cache} usage: {usage}")

    # View 2: focused 14d narrative, no KNN
    focused_fn = lambda r: state_focused_narrative(r, include_baselines=True, window_label="14-day")
    for label, panel, cache in (
        ("cal_train", cal_train, "iter6b_cal_train_jev_preview_focused14d"),
        ("val_panel", val_panel, "iter6b_val_jev_preview_focused14d"),
    ):
        print(f"\n=== View2 focused14d {label} cache={cache} ===", flush=True)
        _, usage = run_jev(panel, focused_fn, decomposed_questions, cache_name=cache,
                           model="jev-preview", concurrency=16)
        usages[cache] = usage; print(f"{cache} usage: {usage}")

    # Jev-only feature matrices + anchor flags
    cal_knn = _add_anchor_flags(jev_cache_to_feature_df(
        cal_train, partial(state_knn10_clean, knn_map=knn_cal), decomposed_questions,
        "iter6b_cal_train_jev_preview_knn10", prefix="knn10__"), cal_train)
    val_knn = _add_anchor_flags(jev_cache_to_feature_df(
        val_panel, partial(state_knn10_clean, knn_map=knn_val), decomposed_questions,
        "iter6a_jev_preview_knn10_decomposed", prefix="knn10__"), val_panel)
    cal_foc = _add_anchor_flags(jev_cache_to_feature_df(
        cal_train, focused_fn, decomposed_questions,
        "iter6b_cal_train_jev_preview_focused14d", prefix="foc14__"), cal_train)
    val_foc = _add_anchor_flags(jev_cache_to_feature_df(
        val_panel, focused_fn, decomposed_questions,
        "iter6b_val_jev_preview_focused14d", prefix="foc14__"), val_panel)
    print(f"feature cols: knn10={len(cal_knn.columns)} foc14={len(cal_foc.columns)}")
    # JevDecisionHead._prep keeps only unprefixed choice__/noul__ columns, so
    # strip the view prefixes for head inputs (features themselves unchanged).
    def _strip(df, prefix):
        out = df.rename(columns={c: c[len(prefix):] for c in df.columns if c.startswith(prefix)})
        return out.loc[:, ~out.columns.duplicated()]
    cal_knn, val_knn = _strip(cal_knn, "knn10__"), _strip(val_knn, "knn10__")
    cal_foc, val_foc = _strip(cal_foc, "foc14__"), _strip(val_foc, "foc14__")
    def _foc_tagged(df):
        out = df.drop(columns=["is_sleep", "is_breastfeed"])
        return out.rename(columns={c: (f"choice__foc14__{c[8:]}" if c.startswith("choice__") else f"noul__foc14__{c[6:]}") for c in out.columns})
    cal_multi = pd.concat([cal_knn, _foc_tagged(cal_foc)], axis=1)
    val_multi = pd.concat([val_knn, _foc_tagged(val_foc)], axis=1)

    # Blend probs (View 1) on cal_train and val_panel
    cal_blend = probs_from_cache("iter6b_cal_train_jev_preview_knn10", cal_train, BLEND)
    val_blend = probs_from_cache("iter6a_jev_preview_knn10_decomposed", val_panel, BLEND)
    assert cal_blend and val_blend, "blend extraction failed"

    groups = cal_train["baby_id"].astype(str) + "_" + cal_train["prediction_time"].dt.strftime("%Y-%m-%d")
    results = {}

    # --- tempcal ---
    print("\n=== iter6b_jev_tempcal ===")
    results["iter6b_jev_tempcal"] = {}
    for target, classes in TARGETS.items():
        fit_mask = cal_train[target].notna() & cal_train.index.isin(cal_blend[target].index)
        cal = TempPriorCalibrator().fit(cal_blend[target].loc[fit_mask], cal_train.loc[fit_mask, target], classes)
        print(f"tempcal {target}: log_temp={cal.log_temp_:.4f} bias={np.round(cal.bias_, 4)} (fit n={fit_mask.sum()})")
        probs = cal.predict_proba(val_blend[target], state_series=val_panel["state"], target=target)
        results["iter6b_jev_tempcal"][target] = compute_metrics(
            val_panel[target], probs, classes, train_df=train, target=target, eval_df=val_panel)

    # --- decision heads ---
    head_info = {}
    for name, cal_X, val_X in (
        ("iter6b_jev_head_knn10", cal_knn, val_knn),
        ("iter6b_jev_head_multiview", cal_multi, val_multi),
    ):
        print(f"\n=== {name} ===")
        results[name] = {}
        for target, classes in TARGETS.items():
            fit_mask = cal_train[target].notna()
            head = JevDecisionHead().fit(cal_X.loc[fit_mask], cal_train.loc[fit_mask, target],
                                         groups.loc[fit_mask], classes,
                                         state_series=cal_train.loc[fit_mask, "state"])
            head_info[f"{name}__{target}"] = {"best_C": head.best_C_,
                "oof_log_loss": float(__import__("sklearn.metrics", fromlist=["log_loss"]).log_loss(
                    cal_train.loc[fit_mask, target], head.oof_probs_, labels=classes))}
            print(f"{name} {target}: best_C={head.best_C_} OOF log_loss={head_info[f'{name}__{target}']['oof_log_loss']:.4f} (fit n={fit_mask.sum()})")
            probs = head.predict_proba(val_X, state_series=val_panel["state"], target=target).loc[val_panel[target].notna()]
            results[name][target] = compute_metrics(
                val_panel[target], probs, classes, train_df=train, target=target, eval_df=val_panel)
            if name == "iter6b_jev_head_multiview":
                # F1-opt: multipliers from cal_train OOF only; probs unchanged
                w = fit_f1_multipliers(cal_train.loc[fit_mask, target], head.oof_probs_, classes)
                pred = apply_multipliers(probs, classes, w)
                m = dict(results[name][target])
                m["precision"] = float(precision_score(val_panel.loc[probs.index, target], pred, labels=classes, average="macro", zero_division=0))
                m["recall"] = float(recall_score(val_panel.loc[probs.index, target], pred, labels=classes, average="macro", zero_division=0))
                m["f1"] = float(f1_score(val_panel.loc[probs.index, target], pred, labels=classes, average="macro", zero_division=0))
                results.setdefault("iter6b_jev_head_multiview_f1opt", {})[target] = m
                print(f"  f1opt {target}: multipliers={np.round(w, 3)} f1={m['f1']:.4f} (auroc/brier/log_loss unchanged)")

    # --- XGBoost comparators (re-run on same panel) ---
    print("\n=== XGBoost comparators ===")
    for name, feats, train_df in (
        ("iter0_xgb_baseline", tuple(FEATURES), train),
        ("iter1_xgb_engineered", tuple(ENGINEERED_FEATURES), train),
        ("iter4_xgb_hist_30d", tuple(ENGINEERED_FEATURES), _filter_train_by_history(train, 30)),
        ("iter5a_xgb_priors_full", FEATURES_PRIORS, train),
    ):
        results[name] = {}
        for target, classes in TARGETS.items():
            probs = run_xgboost(train_df, val_panel, feats, target, classes)
            results[name][target] = compute_metrics(
                val_panel[target], probs, classes, train_df=train_df, target=target, eval_df=val_panel)
        print(f"{name} done: " + ", ".join(f"{t} f1={results[name][t]['f1']:.4f}" for t in TARGETS))

    # --- iter6a_jev_preview blend comparator ---
    results["iter6a_jev_preview"] = _eval("iter6a_jev_preview", val_blend, val_panel, train)

    # --- Full comparison table ---
    order = ["iter6b_jev_tempcal", "iter6b_jev_head_knn10", "iter6b_jev_head_multiview",
             "iter6b_jev_head_multiview_f1opt", "iter0_xgb_baseline", "iter1_xgb_engineered",
             "iter4_xgb_hist_30d", "iter5a_xgb_priors_full", "iter6a_jev_preview"]
    rows = []
    for name in order:
        for target in TARGETS:
            if target in results.get(name, {}):
                rows.append({"model": name, "target": target,
                             **{c: results[name][target].get(c) for c in METRIC_COLS}})
    _print_table("Iteration 6B full metrics (val, n=800, seed=42)", rows)

    # --- Per-class: multiview vs iter5a ---
    print("\n=== per-class: iter6b_jev_head_multiview vs iter5a_xgb_priors_full ===")
    for target, classes in TARGETS.items():
        # Re-derive probs for per-class display (heads already scored; recompute cheaply via stored? refit not needed - use XGB + head refit is wasteful)
        pass
    # Refit multiview heads only for per-class probs (deterministic, same as above)
    for target, classes in TARGETS.items():
        fit_mask = cal_train[target].notna()
        head = JevDecisionHead().fit(cal_multi.loc[fit_mask], cal_train.loc[fit_mask, target],
                                     groups.loc[fit_mask], classes,
                                     state_series=cal_train.loc[fit_mask, "state"])
        probs_mv = head.predict_proba(val_multi, state_series=val_panel["state"], target=target).loc[val_panel[target].notna()]
        probs_xgb = run_xgboost(train, val_panel, FEATURES_PRIORS, target, classes)
        print(f"\n--- {target}: iter6b_jev_head_multiview ---")
        print(per_class_metrics(val_panel[target], probs_mv, classes).round(4).to_string())
        print(f"--- {target}: iter5a_xgb_priors_full ---")
        print(per_class_metrics(val_panel[target], probs_xgb, classes).round(4).to_string())

    # --- Token / cost totals for new runs ---
    new_caches = ["iter6b_cal_train_jev_preview_knn10", "iter6b_cal_train_jev_preview_focused14d",
                  "iter6b_val_jev_preview_focused14d"]
    total_in = sum(usages[c].get("input_tokens", 0) for c in new_caches if c in usages)
    total_cost = sum(usages[c].get("usd_cost", 0) or 0 for c in new_caches if c in usages)
    print(f"\nNew Jev runs: input_tokens={total_in:,} usd_cost=${total_cost:.4f}")
    for c in new_caches:
        print(f"  {c}: {usages.get(c)}")
    print(f"  (reused cache iter6a_jev_preview_knn10_decomposed: {usages.get('iter6a_jev_preview_knn10_decomposed')})")

    record_experiment(LEDGER_PATH, {
        "iteration": 6, "sub_iteration": "6B", "split": "val", "panel_n": len(val_panel),
        "seed": 42, "snapshot": df.attrs.get("snapshot"),
        "cal_panel_n": len(cal_train), "cal_recent_days": 75,
        "knn_k": 10, "knn_window_days": 60, "knn_causal_trailing": True,
        "results": results, "jev_usage": usages,
        "new_jev_input_tokens": int(total_in), "new_jev_usd_cost": float(total_cost),
        "head_oof": head_info,
        "views": {"knn10": "state_knn10_clean+decomposed_questions",
                  "focused14d": "state_focused_narrative(include_baselines=True, window_label='14-day')+decomposed_questions"},
    })
    print(f"\nledger: {LEDGER_PATH} ({len(load_ledger(LEDGER_PATH))} records)")


if __name__ == "__main__":
    main()
