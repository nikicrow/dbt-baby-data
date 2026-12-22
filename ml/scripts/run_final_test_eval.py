"""ONE-TIME locked blind hold-out `test` evaluation (n=1200, seed=42).

ZERO re-tuning on `test`, ZERO `val` labels used for training: every model
(XGBoost, KNN/calibration heads, F1 multipliers) is fitted STRICTLY on
`train` only (`train` / `cal_train_2k` / `cal_train_4k`); KNN retrieval for
`test_panel` uses ONLY `train`. Formatters, head classes and cache schemas
are imported verbatim from iter8 / iter9 -- nothing is re-implemented.

Locked models (10, + `test_jev_v4_zeroshot_noul` diagnostic variant):
  XGB:  test_xgb_baseline_14, test_xgb_engineered_44, test_xgb_recent_30d,
        test_xgb_priors_57_full
  Jev:  test_jev_baseline (jev-latest, baseline_state/questions),
        test_jev_v4_zeroshot (jev-preview, state_v4_otherfeed_pace,
        decomposed_questions, blend_50_50 [+ noul variant]),
        test_jev_v4_4k_hier_int / _f1opt (HierarchicalBabyJevHead on
        cal_train_4k, pure-Jev uncertainty/state interactions),
        test_jev_perbaby_3v / _f1opt (3-view head on cal_train_2k)

Outputs: ml/data/hillclimb_test_predictions.parquet,
         ml/data/hillclimb_test_results.json,
         appended `"split": "test", "iteration": "final_test"` ledger record.
"""
import importlib.util, json, sys
from functools import partial
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np, pandas as pd
from sklearn.metrics import (average_precision_score, f1_score, log_loss,
                             precision_score, recall_score, roc_auc_score)

import baby_ml.hillclimb as hillclimb
from baby_ml.activity import FEATURES, load_activity_events
from baby_ml.hillclimb import (LEDGER_PATH, TARGETS, baseline_questions,
    baseline_state, build_hillclimb_dataset, compute_metrics, load_ledger,
    per_class_metrics, record_experiment, run_jev, run_xgboost,
    select_eval_panel)
from baby_ml.hillclimb_calibration import (jev_cache_to_feature_df,
    retrieve_knn_causal_trailing, select_train_calibration_panel)
from baby_ml.hillclimb_decomposed import (decomposed_questions,
    extract_blend_probs, extract_noul_probs, probs_from_cache,
    state_knn10_clean)
from baby_ml.hillclimb_features import (ENGINEERED_FEATURES,
    add_engineered_features, attach_recent_event_text)
from baby_ml.hillclimb_priors import PRIOR_FEATURES, add_causal_prior_features
from baby_ml.hillclimb_states import state_focused_narrative
from baby_ml.hillclimb_view3 import (retrieve_knn_rich_causal, state_view3_rich,
    view3_questions)

def _load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"run_{name}.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

iter8 = _load("iter8_perbaby_and_v4")
iter9 = _load("iter9_scale_cal_and_interactions")
state_v4_otherfeed_pace = iter8.state_v4_otherfeed_pace
HierarchicalBabyJevHead = iter8.HierarchicalBabyJevHead
CS, LAMS, _EPS = iter8.CS, iter8.LAMS, iter8._EPS
_safe_log_loss = iter8._safe_log_loss
_strip, _tag, _view3_feature_df = iter8._strip, iter8._tag, iter8._view3_feature_df
add_jev_output_interactions = iter9.add_jev_output_interactions
_sample_extra_2k = iter9._sample_extra_2k

METRIC_COLS = ["precision", "recall", "f1", "auroc", "auprc", "brier", "log_loss", "mae_minutes"]
FEATURES_PRIORS = tuple(ENGINEERED_FEATURES) + tuple(PRIOR_FEATURES)
BLEND = partial(extract_blend_probs, alpha=0.5)
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
PRED_PATH = DATA_DIR / "hillclimb_test_predictions.parquet"
RESULTS_PATH = DATA_DIR / "hillclimb_test_results.json"


def _score(name, probs_by_target, eval_df, train_df, results, test_probs):
    results[name] = {}
    for target, classes in TARGETS.items():
        p = probs_by_target[target].loc[eval_df[target].notna()]
        results[name][target] = compute_metrics(eval_df[target], p, classes, train_df=train_df,
                                                target=target, eval_df=eval_df)
        test_probs.setdefault(name, {})[target] = p
        print(f"{name} {target}: f1={results[name][target]['f1']:.4f} auroc={results[name][target]['auroc']:.4f} "
              f"brier={results[name][target]['brier']:.4f} log_loss={results[name][target]['log_loss']:.4f} "
              f"mae={results[name][target].get('mae_minutes')}", flush=True)


def _score_f1opt(name, head, probs, eval_df, train_df, results, test_probs):
    """Same probs as base; P/R/F1 from head's OOF-fitted multipliers (train only)."""
    results[name] = {}
    for target, classes in TARGETS.items():
        p = probs[target].loc[eval_df[target].notna()]
        m = compute_metrics(eval_df[target], p, classes, train_df=train_df, target=target, eval_df=eval_df)
        pred = head[target].f1_predict(p, eval_df.loc[p.index, "baby_id"])
        yv = eval_df.loc[p.index, target]
        m["precision"] = float(precision_score(yv, pred, labels=classes, average="macro", zero_division=0))
        m["recall"] = float(recall_score(yv, pred, labels=classes, average="macro", zero_division=0))
        m["f1"] = float(f1_score(yv, pred, labels=classes, average="macro", zero_division=0))
        results[name][target] = m
        test_probs.setdefault(name, {})[target] = p
        print(f"{name} {target}: f1={m['f1']:.4f} (auroc/brier/log_loss unchanged)", flush=True)


def _fit_hier(name, cal_X, test_X, cal, test_panel, train, groups, results, test_probs, oof_info, f1opt=False):
    print(f"\n=== {name} (f1opt={f1opt}) ===", flush=True)
    heads, probs = {}, {}
    for target, classes in TARGETS.items():
        fm = cal[target].notna()
        head = HierarchicalBabyJevHead().fit(cal_X.loc[fm], cal.loc[fm, target], groups.loc[fm],
                                             classes, cal.loc[fm, "baby_id"],
                                             state_series=cal.loc[fm, "state"], fit_f1_multipliers=f1opt)
        heads[target] = head
        oof_info[f"{name}__{target}"] = {"lam": head.lam_, "oof_log_loss": head.oof_log_loss_,
            "pooled_best_C": head.pooled_.best_C_,
            "baby_best_C": {b: h.best_C_ for b, h in head.baby_heads_.items()},
            "f1_mode": getattr(head, "f1_mode_", None)}
        print(f"{name} {target}: lam={head.lam_} OOF log_loss={head.oof_log_loss_:.4f} "
              f"pooled_C={head.pooled_.best_C_} baby_C={oof_info[f'{name}__{target}']['baby_best_C']} (fit n={fm.sum()})", flush=True)
        probs[target] = head.predict_proba(test_X, test_panel["baby_id"],
                                           state_series=test_panel["state"], target=target)
    _score(name, probs, test_panel, train, results, test_probs)
    if f1opt:
        _score_f1opt(name + "_f1opt", heads, probs, test_panel, train, results, test_probs)
    return heads, probs


def _per_class_with_preds(y_true, probs, classes, pred=None):
    """per_class_metrics but with explicit preds (for F1-multiplier models)."""
    classes = list(classes); y_true = y_true.loc[probs.index]
    P = probs[list(classes)].to_numpy(dtype=float)
    P = np.divide(P, P.sum(axis=1, keepdims=True), out=np.zeros_like(P), where=P.sum(axis=1, keepdims=True) > 0)
    if pred is None:
        pred = np.array(classes, dtype=object)[P.argmax(axis=1)]
    rows = []
    for j, cls in enumerate(classes):
        binary = (y_true == cls).to_numpy()
        rows.append({"class": cls,
            "precision": float(precision_score(binary, (pred == cls), zero_division=0)),
            "recall": float(recall_score(binary, (pred == cls), zero_division=0)),
            "f1": float(f1_score(binary, (pred == cls), zero_division=0)),
            "auroc": float(roc_auc_score(binary, P[:, j])) if binary.any() and (~binary).any() else float("nan"),
            "auprc": float(average_precision_score(binary, P[:, j])) if binary.any() else float("nan"),
            "brier": float(np.mean((P[:, j] - binary.astype(float)) ** 2)),
            "support": int(binary.sum())})
    return pd.DataFrame(rows).set_index("class")


def _target_metrics(y, P, classes):
    """f1/auroc/auprc/brier/log_loss (safe sorted-label) for one target."""
    classes = list(classes); y = pd.Series(y).astype(str).to_numpy()
    P = np.asarray(P, dtype=float); P = np.divide(P, P.sum(axis=1, keepdims=True),
                                                 out=np.zeros_like(P), where=P.sum(axis=1, keepdims=True) > 0)
    pred = np.array(classes, dtype=object)[P.argmax(axis=1)]
    aurocs, auprcs = [], []
    for j, cls in enumerate(classes):
        b = (y == cls)
        if b.any() and (~b).any(): aurocs.append(roc_auc_score(b, P[:, j]))
        if b.any(): auprcs.append(average_precision_score(b, P[:, j]))
    onehot = np.zeros_like(P)
    for i, v in enumerate(y):
        if v in classes: onehot[i, classes.index(v)] = 1.0
    sc = sorted(classes); idx = [classes.index(c) for c in sc]
    return {"f1": float(f1_score(y, pred, labels=classes, average="macro", zero_division=0)),
            "auroc": float(np.mean(aurocs)) if aurocs else float("nan"),
            "auprc": float(np.mean(auprcs)) if auprcs else float("nan"),
            "brier": float(np.mean(np.sum((P - onehot) ** 2, axis=1))),
            "log_loss": float(log_loss(y, np.clip(P[:, idx], _EPS, 1.0), labels=sc))}


def _bootstrap(jev_name, xgb_name, test_panel, test_probs, n_boot=1000, seed=42):
    """Paired baby-day bootstrap of (Jev - XGBoost) gaps on test_panel."""
    groups = test_panel["baby_id"].astype(str) + "_" + test_panel["prediction_time"].dt.strftime("%Y-%m-%d")
    keys = sorted(groups.unique())
    rng = np.random.default_rng(seed)
    out = {}
    for target, classes in TARGETS.items():
        pj, px = test_probs[jev_name][target], test_probs[xgb_name][target]
        common = pj.index.intersection(px.index).intersection(test_panel[test_panel[target].notna()].index)
        y = test_panel.loc[common, target].astype(str)
        Pj = pj.loc[common, list(classes)].to_numpy(dtype=float)
        Px = px.loc[common, list(classes)].to_numpy(dtype=float)
        g = groups.loc[common].to_numpy()
        pos = {k: np.flatnonzero(g == k) for k in keys}
        gaps = {m: [] for m in ("f1", "auroc", "auprc", "brier", "log_loss")}
        for _ in range(n_boot):
            sel = np.concatenate([pos[k] for k in rng.choice(keys, size=len(keys), replace=True)])
            mj, mx = _target_metrics(y.iloc[sel], Pj[sel], classes), _target_metrics(y.iloc[sel], Px[sel], classes)
            for m in gaps: gaps[m].append(mj[m] - mx[m])
        out[target] = {m: {"mean_gap": float(np.mean(v)), "ci95_low": float(np.percentile(v, 2.5)),
                          "ci95_high": float(np.percentile(v, 97.5)), "n_boot": n_boot}
                       for m, v in gaps.items()}
        print(f"  boot {jev_name} vs {xgb_name} {target}: " +
              " ".join(f"{m}={out[target][m]['mean_gap']:+.4f} [{out[target][m]['ci95_low']:+.4f},{out[target][m]['ci95_high']:+.4f}]"
                       for m in gaps), flush=True)
    return out


def main():
    events = load_activity_events()
    df = add_engineered_features(build_hillclimb_dataset(events), events, baseline_window_days=14)
    df = add_causal_prior_features(df, events, prior_window_days=30)
    print(f"dataset: {len(df):,} rows (snapshot={df.attrs.get('snapshot')})", flush=True)
    train = df[df["split"] == "train"].copy()
    assert not train["split"].isin(["val", "test"]).any()
    test_panel = select_eval_panel(df, "test", n=1200, seed=42, allow_test=True).copy()
    assert (test_panel["split"] == "test").all() and len(test_panel) == 1200
    cal2k = select_train_calibration_panel(df, n=2000, recent_days=75, seed=42).copy()
    extra = _sample_extra_2k(train, cal2k.index, n=2000, recent_days=120, seed=100)
    cal4k = pd.concat([cal2k, extra]).sort_index()
    assert len(cal2k) == 2000 and len(cal4k) == 4000 and (cal4k["split"] == "train").all()
    assert not set(extra.index) & set(cal2k.index)
    for panel in (cal2k, cal4k, test_panel):
        panel["recent_events_text"] = attach_recent_event_text(panel, events, k=2)
    print(f"train: {len(train):,}  cal_train_2k: {len(cal2k)}  cal_train_4k: {len(cal4k)}  test_panel: {len(test_panel)}", flush=True)

    # KNN retrieval: train pool ONLY (asserted inside retrieve_*).
    knn_cal2k = retrieve_knn_causal_trailing(cal2k, train, k=10, window_days=60)
    knn_test = retrieve_knn_causal_trailing(test_panel, train, k=10, window_days=60)
    knn_cal4k = retrieve_knn_causal_trailing(cal4k, train, k=10, window_days=60)
    rich_cal2k = retrieve_knn_rich_causal(cal2k, train, k=15, window_days=75)
    rich_test = retrieve_knn_rich_causal(test_panel, train, k=15, window_days=75)
    focused_fn = lambda r: state_focused_narrative(r, include_baselines=True, window_label="14-day")

    results, test_probs, oof_info, usages = {}, {}, {}, {}

    # --- Jev runs on test_panel (new caches; cal caches already exist) ---
    print("\n=== test_jev_baseline (jev-latest) ===", flush=True)
    base_probs, usages["test_jev_baseline"] = run_jev(
        test_panel, baseline_state, baseline_questions,
        cache_name="test_jev_baseline", model="jev-latest", concurrency=16)
    print("usage:", usages["test_jev_baseline"], flush=True)
    _score("test_jev_baseline", base_probs, test_panel, train, results, test_probs)

    print("\n=== test v1 knn10 ===", flush=True)
    _, usages["test_jev_preview_knn10"] = run_jev(
        test_panel, partial(state_knn10_clean, knn_map=knn_test), decomposed_questions,
        cache_name="test_jev_preview_knn10", model="jev-preview", concurrency=16)
    print("\n=== test v2 focused14d ===", flush=True)
    _, usages["test_jev_preview_focused14d"] = run_jev(
        test_panel, focused_fn, decomposed_questions,
        cache_name="test_jev_preview_focused14d", model="jev-preview", concurrency=16)
    test_v3_panel = test_panel.copy()
    test_v3_panel["recent_events_text"] = attach_recent_event_text(test_panel, events, k=4)
    print("\n=== test v3 rich_probes ===", flush=True)
    _, usages["test_jev_preview_view3"] = run_jev(
        test_v3_panel, partial(state_view3_rich, knn_rich_map=rich_test), view3_questions,
        cache_name="test_jev_preview_view3", model="jev-preview", concurrency=16)
    print("\n=== test v4 otherfeed_pace ===", flush=True)
    _, usages["test_jev_preview_v4"] = run_jev(
        test_panel, partial(state_v4_otherfeed_pace, knn_map=knn_test), decomposed_questions,
        cache_name="test_jev_preview_v4", model="jev-preview", concurrency=16)
    for k, u in usages.items(): print(f"  {k}: {u}", flush=True)

    # --- View 4 zero-shot (blend_50_50 + noul diagnostic) ---
    blend_v4 = probs_from_cache("test_jev_preview_v4", test_panel, BLEND)
    assert blend_v4, "v4 blend extraction failed"
    _score("test_jev_v4_zeroshot", blend_v4, test_panel, train, results, test_probs)
    noul_v4 = probs_from_cache("test_jev_preview_v4", test_panel, extract_noul_probs)
    if noul_v4: _score("test_jev_v4_zeroshot_noul", noul_v4, test_panel, train, results, test_probs)

    # --- Feature matrices (cal from existing caches, test from new caches) ---
    cal_v1 = _strip(jev_cache_to_feature_df(cal2k, partial(state_knn10_clean, knn_map=knn_cal2k),
                                            decomposed_questions, "iter6b_cal_train_jev_preview_knn10", prefix="knn10__"), "knn10__")
    test_v1 = _strip(jev_cache_to_feature_df(test_panel, partial(state_knn10_clean, knn_map=knn_test),
                                             decomposed_questions, "test_jev_preview_knn10", prefix="knn10__"), "knn10__")
    cal_v2 = _strip(jev_cache_to_feature_df(cal2k, focused_fn, decomposed_questions,
                                            "iter6b_cal_train_jev_preview_focused14d", prefix="foc14__"), "foc14__")
    test_v2 = _strip(jev_cache_to_feature_df(test_panel, focused_fn, decomposed_questions,
                                             "test_jev_preview_focused14d", prefix="foc14__"), "foc14__")
    cal_v3_panel = cal2k.copy(); cal_v3_panel["recent_events_text"] = attach_recent_event_text(cal2k, events, k=4)
    cal_v3 = _view3_feature_df(cal_v3_panel, rich_cal2k, "iter7a_cal_train_jev_preview_view3")
    test_v3 = _view3_feature_df(test_v3_panel, rich_test, "test_jev_preview_view3")
    cal_3v = pd.concat([_tag(cal_v1, "v1"), _tag(cal_v2, "v2"), _tag(cal_v3, "v3")], axis=1)
    test_3v = pd.concat([_tag(test_v1, "v1"), _tag(test_v2, "v2"), _tag(test_v3, "v3")], axis=1)
    for nm, X in (("cal_3v", cal_3v), ("test_3v", test_3v)):
        assert X.isna().sum().sum() == 0 and all(c.startswith(("choice__", "noul__", "score__")) for c in X.columns), nm
    print(f"3v cols={len(cal_3v.columns)}", flush=True)

    cal_v4 = _strip(jev_cache_to_feature_df(cal4k, partial(state_v4_otherfeed_pace, knn_map=knn_cal4k),
                                            decomposed_questions, "iter9_cal_train_4k_jev_preview_v4", prefix="v4__"), "v4__")
    test_v4 = _strip(jev_cache_to_feature_df(test_panel, partial(state_v4_otherfeed_pace, knn_map=knn_test),
                                             decomposed_questions, "test_jev_preview_v4", prefix="v4__"), "v4__")
    assert cal_v4.isna().sum().sum() == 0 and test_v4.isna().sum().sum() == 0
    cal_int = add_jev_output_interactions(cal_v4, cal4k["state"])
    test_int = add_jev_output_interactions(test_v4, test_panel["state"])
    print(f"v4 cols={len(cal_v4.columns)}  v4_int cols={len(cal_int.columns)}", flush=True)

    groups2k = cal2k["baby_id"].astype(str) + "_" + cal2k["prediction_time"].dt.strftime("%Y-%m-%d")
    groups4k = cal4k["baby_id"].astype(str) + "_" + cal4k["prediction_time"].dt.strftime("%Y-%m-%d")

    # --- Locked Jev heads (fit on train-only cal panels) ---
    _fit_hier("test_jev_v4_4k_hier_int", cal_int, test_int, cal4k, test_panel, train, groups4k,
              results, test_probs, oof_info, f1opt=True)
    heads_3v, _ = _fit_hier("test_jev_perbaby_3v", cal_3v, test_3v, cal2k, test_panel, train, groups2k,
              results, test_probs, oof_info, f1opt=True)

    # --- XGBoost comparators (train ONLY) ---
    print("\n=== XGBoost comparators ===", flush=True)
    max_t = train.groupby("baby_id")["prediction_time"].max()
    train30 = train[train["prediction_time"] >= train["baby_id"].map(max_t - pd.Timedelta(days=30))]
    for name, feats, tdf in (
        ("test_xgb_baseline_14", tuple(FEATURES), train),
        ("test_xgb_engineered_44", tuple(ENGINEERED_FEATURES), train),
        ("test_xgb_recent_30d", tuple(ENGINEERED_FEATURES), train30),
        ("test_xgb_priors_57_full", FEATURES_PRIORS, train),
    ):
        results[name] = {}
        for target, classes in TARGETS.items():
            p = run_xgboost(tdf, test_panel, feats, target, classes)
            results[name][target] = compute_metrics(test_panel[target], p, classes, train_df=tdf,
                                                    target=target, eval_df=test_panel)
            test_probs.setdefault(name, {})[target] = p
        print(f"{name} done: " + ", ".join(f"{t} f1={results[name][t]['f1']:.4f}" for t in TARGETS), flush=True)

    # --- Full comparison table (10 locked + noul diagnostic) ---
    order = ["test_xgb_baseline_14", "test_xgb_engineered_44", "test_xgb_recent_30d",
             "test_xgb_priors_57_full", "test_jev_baseline", "test_jev_v4_zeroshot",
             "test_jev_v4_zeroshot_noul", "test_jev_v4_4k_hier_int",
             "test_jev_v4_4k_hier_int_f1opt", "test_jev_perbaby_3v", "test_jev_perbaby_3v_f1opt"]
    rows = [{"model": n, "target": t, **{c: results[n][t].get(c) for c in METRIC_COLS}}
            for n in order for t in TARGETS if t in results.get(n, {})]
    print("\n=== FINAL blind test comparison (test, n=1200, seed=42) ===", flush=True)
    print(pd.DataFrame(rows).set_index(["model", "target"]).round(4).to_string(), flush=True)

    # --- Paired baby-day bootstrap (1000, seed=42) ---
    print("\n=== Paired baby-day bootstrap (1000 resamples, seed=42) ===", flush=True)
    bootstrap = {}
    for jev in ("test_jev_v4_4k_hier_int_f1opt", "test_jev_perbaby_3v_f1opt"):
        for xgb in ("test_xgb_baseline_14", "test_xgb_priors_57_full"):
            print(f"-- {jev} vs {xgb} --", flush=True)
            bootstrap[f"{jev}__vs__{xgb}"] = _bootstrap(jev, xgb, test_panel, test_probs)

    # --- Per-class: perbaby_3v_f1opt vs XGB comparators ---
    print("\n=== Per-class breakdown (test) ===", flush=True)
    per_class = {}
    for target, classes in TARGETS.items():
        per_class[target] = {}
        for name in ("test_jev_perbaby_3v_f1opt", "test_xgb_baseline_14", "test_xgb_priors_57_full"):
            pred = None
            if name == "test_jev_perbaby_3v_f1opt":
                pred = heads_3v[target].f1_predict(test_probs[name][target],
                                                   test_panel.loc[test_probs[name][target].index, "baby_id"])
            pc = _per_class_with_preds(test_panel[target], test_probs[name][target], classes, pred=pred)
            per_class[target][name] = pc.reset_index().to_dict("records")
            print(f"\n-- {target} / {name} --\n{pc.round(4).to_string()}", flush=True)
    print("NOTE: per-class for test_jev_perbaby_3v_f1opt uses OOF-fitted F1-multiplier preds; "
          "XGB per-class uses argmax of saved probabilities.", flush=True)

    # --- Save probabilities (long format) ---
    frames = []
    for model, by_target in test_probs.items():
        for target, classes in TARGETS.items():
            if target not in by_target: continue
            p = by_target[target]
            frame = pd.DataFrame({"model": model, "target": target, "panel_index": p.index,
                                  "baby_id": test_panel.loc[p.index, "baby_id"].to_numpy(),
                                  "prediction_time": test_panel.loc[p.index, "prediction_time"].to_numpy(),
                                  "split": "test", "y_true": test_panel.loc[p.index, target].to_numpy()})
            for cls in classes: frame[f"prob__{cls}"] = p[cls].to_numpy(dtype=float)
            frames.append(frame)
    pred_df = pd.concat(frames, ignore_index=True)
    pred_df.to_parquet(PRED_PATH, index=False)
    print(f"\nsaved {len(pred_df):,} probability rows -> {PRED_PATH}", flush=True)

    # --- API cost: sum over the 5 new test_* caches (all rows are test rows) ---
    total_in = sum(u.get("input_tokens", 0) for u in usages.values())
    total_cost = sum(u.get("usd_cost", 0.0) or 0 for u in usages.values())
    print(f"\nTEST API: input_tokens={total_in:,} usd_cost=${total_cost:.4f}", flush=True)
    for k, u in usages.items(): print(f"  {k}: {u}", flush=True)

    record = {"iteration": "final_test", "split": "test", "panel_n": len(test_panel), "seed": 42,
              "snapshot": df.attrs.get("snapshot"), "cal_panel_n": {"cal_train_2k": len(cal2k), "cal_train_4k": len(cal4k)},
              "cal_train_4k": {"base_2k": {"n": 2000, "recent_days": 75, "seed": 42},
                               "extra_2k": {"n": 2000, "recent_days": 120, "seed": 100}},
              "hygiene": "all models fitted on train only; KNN retrieval from train only; no val/test labels used for training or tuning",
              "results": results, "oof_info": oof_info, "bootstrap": bootstrap,
              "per_class": per_class, "jev_usage": usages,
              "test_input_tokens": int(total_in), "test_usd_cost": float(total_cost),
              "predictions_parquet": str(PRED_PATH)}
    RESULTS_PATH.write_text(json.dumps(record, indent=2, sort_keys=True, default=str))
    print(f"saved -> {RESULTS_PATH}", flush=True)
    record_experiment(LEDGER_PATH, record)
    print(f"ledger: {LEDGER_PATH} ({len(load_ledger(LEDGER_PATH))} records)", flush=True)


if __name__ == "__main__":
    main()
