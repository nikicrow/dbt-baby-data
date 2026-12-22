"""Iteration 9: scale cal_train 2k -> 4k + pure-Jev uncertainty/state interactions.

Reuses EXACT state_v4_otherfeed_pace / HierarchicalBabyJevHead from Iter 8
(imported, not copied). cal_train_4k = existing 2k (75d, seed=42) + 2k new
train rows from each baby's most recent 120 days (seed=100, proportional
baby-day quotas, excluding 2k indices). View-4 cache seeded from
iter8b_cal_train_jev_preview_v4 so only new rows hit the API; val reuses
iter8b_val_jev_preview_v4 ($0). Eval: val_panel n=800 seed=42. NEVER test.
"""
import importlib.util, json, sys
from functools import partial
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np, pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import f1_score, log_loss, precision_score, recall_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import baby_ml.hillclimb as hillclimb
from baby_ml.activity import FEATURES, load_activity_events
from baby_ml.hillclimb import (LEDGER_PATH, TARGETS, build_hillclimb_dataset,
    compute_metrics, load_ledger, record_experiment, run_jev, run_xgboost,
    select_eval_panel)
from baby_ml.hillclimb_calibration import (JevDecisionHead, TempPriorCalibrator,
    _mask_impossible, _renormalise, apply_multipliers, fit_f1_multipliers,
    jev_cache_to_feature_df, retrieve_knn_causal_trailing,
    select_train_calibration_panel)
from baby_ml.hillclimb_decomposed import decomposed_questions
from baby_ml.hillclimb_features import (ENGINEERED_FEATURES, add_engineered_features,
    attach_recent_event_text)
from baby_ml.hillclimb_priors import PRIOR_FEATURES, add_causal_prior_features

_spec = importlib.util.spec_from_file_location("iter8", Path(__file__).with_name("run_iter8_perbaby_and_v4.py"))
iter8 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(iter8)
state_v4_otherfeed_pace = iter8.state_v4_otherfeed_pace
HierarchicalBabyJevHead = iter8.HierarchicalBabyJevHead
CS, LAMS, _EPS = iter8.CS, iter8.LAMS, iter8._EPS
_safe_log_loss = iter8._safe_log_loss
_strip = iter8._strip

METRIC_COLS = ["precision", "recall", "f1", "auroc", "auprc", "brier", "log_loss", "mae_minutes"]
FEATURES_PRIORS = tuple(ENGINEERED_FEATURES) + tuple(PRIOR_FEATURES)
NEXT4 = ["nap", "nappy_change", "breastfeed", "play"]  # play == no_care_event_within_30m
TIME4 = ["0_to_15", "15_to_30", "30_to_60", "over_60"]
END4 = ["0_to_5", "5_to_15", "15_to_30", "over_30"]


def _entropy(p):
    p = np.clip(np.asarray(p, dtype=float), 0, None); s = p.sum()
    if s <= 0: return 0.0
    p = p / s; p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def _get(df, col, default=0.0):
    return df[col].to_numpy(dtype=float) if col in df.columns else np.full(len(df), default)


def add_jev_output_interactions(jev_df, state_series):
    """Pure-Jev features only: Jev probs/logits + state anchor flags."""
    out = jev_df.copy()
    s = pd.Series(state_series, index=jev_df.index).astype(str)
    is_sleep = (s == "sleep").astype(float).to_numpy()
    is_bf = (s == "breastfeed").astype(float).to_numpy()
    # choice probs (play proxied by no_care_event_within_30m)
    cp = np.column_stack([_get(out, f"choice__next_activity__{c}") if c != "play"
                          else _get(out, "choice__next_activity__no_care_event_within_30m") for c in NEXT4])
    tp = np.column_stack([_get(out, f"choice__time_to_next__{c}") for c in TIME4])
    ep = np.column_stack([_get(out, f"choice__ending__{c}") for c in END4])
    out["choice__next_entropy"] = [_entropy(r) for r in cp]
    out["choice__time_entropy"] = [_entropy(r) for r in tp]
    out["choice__end_entropy"] = np.where(s == "between_events", 0.0, [_entropy(r) for r in ep])
    np_ = np.column_stack([_get(out, f"noul__noul_next_{c}") for c in NEXT4])
    out["noul__disagree_next_max"] = np.max(np.abs(cp - np_), axis=1)
    out["noul__coherence_play_vs_le30"] = cp[:, 3] - (1.0 - _get(out, "noul__noul_time_le_30"))
    # state x Jev-logit interactions (14)
    for flag, name in ((is_sleep, "sleep"), (is_bf, "bf")):
        for c in NEXT4:
            out[f"noul__int_{name}__next_{c}"] = flag * _get(out, f"noul__noul_next_{c}__logit")
        for m in (15, 30, 60):
            out[f"noul__int_{name}__time_le_{m}"] = flag * _get(out, f"noul__noul_time_le_{m}__logit")
    return out


def _sample_extra_2k(train, exclude_idx, n=2000, recent_days=120, seed=100):
    pool = train[(train["next_activity"].notna()) & (~train.index.isin(set(exclude_idx)))].copy()
    max_time = pool.groupby("baby_id")["prediction_time"].max()
    pool = pool[pool["prediction_time"] >= pool["baby_id"].map(max_time - pd.Timedelta(days=recent_days))]
    groups = {}
    for idx, (baby, day) in zip(pool.index, zip(pool["baby_id"], pool["prediction_time"].dt.normalize())):
        groups.setdefault((baby, day), []).append(idx)
    keys = sorted(groups, key=lambda k: (str(k[0]), str(k[1])))
    sizes = np.array([len(groups[k]) for k in keys], dtype=float)
    quotas = n * sizes / sizes.sum(); counts = np.floor(quotas).astype(int)
    rem = n - counts.sum()
    if rem:
        for j in np.argsort(-(quotas - counts), kind="stable")[:rem]: counts[j] += 1
    rng = np.random.default_rng(seed); chosen = []
    for key, count in zip(keys, counts, strict=True):
        if count > 0:
            chosen.extend(groups[key][i] for i in rng.choice(len(groups[key]), size=min(count, len(groups[key])), replace=False))
    return pool.loc[chosen].sort_index()


def _seed_cache(src_name, dst_name):
    src, dst = hillclimb.CACHE_DIR / f"{src_name}.parquet", hillclimb.CACHE_DIR / f"{dst_name}.parquet"
    if dst.exists() or not src.exists(): return
    pd.read_parquet(src).to_parquet(dst, index=False)
    print(f"seeded {dst_name} from {src_name} ({len(pd.read_parquet(dst))} rows)")


def _new_usage(cache_name, pre_keys):
    p = hillclimb.CACHE_DIR / f"{cache_name}.parquet"
    if not p.exists(): return {"rows": 0, "input_tokens": 0, "usd_cost": 0.0}
    d = pd.read_parquet(p); new = d[~d["cache_key"].isin(pre_keys)] if len(d) else d
    tok = int(new["input_tokens"].fillna(0).sum()) if len(new) else 0
    return {"rows": int(len(new)), "input_tokens": tok, "usd_cost": tok / 1e6 * hillclimb.PRICE_PER_MILLION_INPUT_TOKENS}


def _score(name, probs_by_target, eval_df, train_df, results, val_probs=None):
    results[name] = {}
    for target, classes in TARGETS.items():
        p = probs_by_target[target].loc[eval_df[target].notna()]
        results[name][target] = compute_metrics(eval_df[target], p, classes, train_df=train_df, target=target, eval_df=eval_df)
        if val_probs is not None: val_probs.setdefault(name, {})[target] = p
        print(f"{name} {target}: f1={results[name][target]['f1']:.4f} auroc={results[name][target]['auroc']:.4f} "
              f"brier={results[name][target]['brier']:.4f} log_loss={results[name][target]['log_loss']:.4f} mae={results[name][target].get('mae_minutes')}")


def _score_f1opt(name, probs, eval_df, train_df, results, val_probs, mult_map, classes_by_target):
    results[name] = {}
    for target, classes in classes_by_target.items():
        p = probs[target].loc[eval_df[target].notna()]
        m = compute_metrics(eval_df[target], p, classes, train_df=train_df, target=target, eval_df=eval_df)
        pred = apply_multipliers(p, classes, mult_map[target])
        yv = eval_df.loc[p.index, target]
        m["precision"] = float(precision_score(yv, pred, labels=classes, average="macro", zero_division=0))
        m["recall"] = float(recall_score(yv, pred, labels=classes, average="macro", zero_division=0))
        m["f1"] = float(f1_score(yv, pred, labels=classes, average="macro", zero_division=0))
        results[name][target] = m
        if val_probs is not None: val_probs.setdefault(name, {})[target] = p
        print(f"{name} {target}: f1={m['f1']:.4f} (other metrics unchanged)")


def _fit_hier(name, cal_X, val_X, cal, val_panel, train, groups, results, val_probs, oof_info, f1opt=False):
    print(f"\n=== {name} (f1opt={f1opt}) ==="); heads, probs = {}, {}
    for target, classes in TARGETS.items():
        fm = cal[target].notna()
        head = HierarchicalBabyJevHead().fit(cal_X.loc[fm], cal.loc[fm, target], groups.loc[fm], classes,
                                             cal.loc[fm, "baby_id"], state_series=cal.loc[fm, "state"], fit_f1_multipliers=f1opt)
        heads[target] = head
        oof_info[f"{name}__{target}"] = {"lam": head.lam_, "oof_log_loss": head.oof_log_loss_, "pooled_best_C": head.pooled_.best_C_,
            "baby_best_C": {b: h.best_C_ for b, h in head.baby_heads_.items()}, "f1_mode": getattr(head, "f1_mode_", None)}
        print(f"{name} {target}: lam={head.lam_} OOF log_loss={head.oof_log_loss_:.4f} pooled_C={head.pooled_.best_C_} "
              f"baby_C={oof_info[f'{name}__{target}']['baby_best_C']} (fit n={fm.sum()})")
        probs[target] = head.predict_proba(val_X, val_panel["baby_id"], state_series=val_panel["state"], target=target)
    _score(name, probs, val_panel, train, results, val_probs)
    if f1opt: _score_f1opt(name + "_f1opt", heads, probs, val_panel, train, results, val_probs,
                           {t: heads[t].global_mult_ for t in heads}, TARGETS) if False else None
    return heads, probs


def _prep_mlp(X_df, state_series):
    cols = [c for c in X_df.columns if c.startswith(("choice__", "noul__", "score__"))]
    out = X_df[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).copy()
    s = pd.Series(state_series, index=X_df.index).astype(str)
    out["is_sleep"] = (s == "sleep").astype(float); out["is_breastfeed"] = (s == "breastfeed").astype(float)
    return out


def _mlp_bagged(Xtr, ytr, Xte, alpha, seeds=range(5)):
    Xte = Xte.reindex(columns=Xtr.columns, fill_value=0.0); preds = []
    for seed in seeds:
        m = Pipeline([("scaler", StandardScaler()), ("clf", MLPClassifier(hidden_layer_sizes=(32,), alpha=alpha,
                      max_iter=500, early_stopping=True, n_iter_no_change=15, random_state=seed))])
        m.fit(Xtr, ytr)
        preds.append(m.predict_proba(Xte)[:, [list(m.classes_).index(c) for c in sorted(set(ytr))]])
    return np.mean(preds, axis=0)


def _mlp_oof(X, y, groups, classes, alpha):
    pred = np.zeros((len(X), len(classes)))
    for tr, te in GroupKFold(5).split(X, y, groups):
        raw = _mlp_bagged(X.iloc[tr], y.iloc[tr], X.iloc[te], alpha)
        uniq = sorted(set(y.iloc[tr]))
        for j, c in enumerate(classes):
            if c in uniq: pred[te, j] = raw[:, uniq.index(c)]
    return pd.DataFrame(pred, index=X.index, columns=classes)


def main():
    events = load_activity_events()
    df = add_engineered_features(build_hillclimb_dataset(events), events, baseline_window_days=14)
    df = add_causal_prior_features(df, events, prior_window_days=30)
    print(f"dataset: {len(df):,} rows (snapshot={df.attrs.get('snapshot')})")
    train = df[df["split"] == "train"].copy()
    cal2k = select_train_calibration_panel(df, n=2000, recent_days=75, seed=42).copy()
    extra = _sample_extra_2k(train, cal2k.index, n=2000, recent_days=120, seed=100)
    cal_train = pd.concat([cal2k, extra]).sort_index()
    assert len(cal_train) == 4000 and (cal_train["split"] == "train").all() and cal_train.index.is_unique
    assert len(extra) == 2000 and not set(extra.index) & set(cal2k.index)
    val_panel = select_eval_panel(df, "val", n=800, seed=42).copy()
    assert len(val_panel) == 800 and (val_panel["split"] == "val").all()
    cal_train["recent_events_text"] = attach_recent_event_text(cal_train, events, k=2)
    val_panel["recent_events_text"] = attach_recent_event_text(val_panel, events, k=2)
    print(f"train: {len(train):,}  cal_train_4k: {len(cal_train)} (2k+{len(extra)})  val_panel: {len(val_panel)}")
    print("cal4k babies:", cal_train["baby_id"].str[:8].value_counts().to_dict())

    knn_cal = retrieve_knn_causal_trailing(cal_train, train, k=10, window_days=60)
    knn_val = retrieve_knn_causal_trailing(val_panel, train, k=10, window_days=60)
    # causality assert: retrieve_knn_causal_trailing asserts <= t-2h internally; verify no val/test in train
    assert not train["split"].isin(["val", "test"]).any()

    _seed_cache("iter8b_cal_train_jev_preview_v4", "iter9_cal_train_4k_jev_preview_v4")
    pre = set(pd.read_parquet(hillclimb.CACHE_DIR / "iter9_cal_train_4k_jev_preview_v4.parquet")["cache_key"]) \
        if (hillclimb.CACHE_DIR / "iter9_cal_train_4k_jev_preview_v4.parquet").exists() else set()
    pre_val = set(pd.read_parquet(hillclimb.CACHE_DIR / "iter8b_val_jev_preview_v4.parquet")["cache_key"])
    print("\n=== View4 cal_train_4k ===", flush=True)
    _, usage_cal = run_jev(cal_train, partial(state_v4_otherfeed_pace, knn_map=knn_cal), decomposed_questions,
                           cache_name="iter9_cal_train_4k_jev_preview_v4", model="jev-preview", concurrency=16)
    print("cal usage (incl. seeded):", usage_cal)
    print("\n=== View4 val_panel (cached) ===", flush=True)
    _, usage_val = run_jev(val_panel, partial(state_v4_otherfeed_pace, knn_map=knn_val), decomposed_questions,
                           cache_name="iter8b_val_jev_preview_v4", model="jev-preview", concurrency=16)
    print("val usage (incl. cached):", usage_val)
    new_cal, new_val = _new_usage("iter9_cal_train_4k_jev_preview_v4", pre), _new_usage("iter8b_val_jev_preview_v4", pre_val)
    print(f"NEW API: cal {new_cal}  val {new_val}")

    cal_v4 = _strip(jev_cache_to_feature_df(cal_train, partial(state_v4_otherfeed_pace, knn_map=knn_cal),
                                            decomposed_questions, "iter9_cal_train_4k_jev_preview_v4", prefix="v4__"), "v4__")
    val_v4 = _strip(jev_cache_to_feature_df(val_panel, partial(state_v4_otherfeed_pace, knn_map=knn_val),
                                            decomposed_questions, "iter8b_val_jev_preview_v4", prefix="v4__"), "v4__")
    assert cal_v4.isna().sum().sum() == 0 and val_v4.isna().sum().sum() == 0, "missing Jev cache rows"
    print(f"v4 cols={len(cal_v4.columns)}")
    cal_int = add_jev_output_interactions(cal_v4, cal_train["state"])
    val_int = add_jev_output_interactions(val_v4, val_panel["state"])
    new_cols = [c for c in cal_int.columns if c not in cal_v4.columns]
    print(f"interaction cols ({len(new_cols)}): {new_cols}")
    assert len(new_cols) == 19  # 5 uncertainty/coherence + 14 state x logit

    groups = cal_train["baby_id"].astype(str) + "_" + cal_train["prediction_time"].dt.strftime("%Y-%m-%d")
    results, val_probs, oof_info = {}, {}, {}

    heads_plain, probs_plain = _fit_hier("iter9_jev_v4_4k_hier", cal_v4, val_v4, cal_train, val_panel, train, groups, results, val_probs, oof_info)
    heads_int, probs_int = _fit_hier("iter9_jev_v4_4k_hier_int", cal_int, val_int, cal_train, val_panel, train, groups, results, val_probs, oof_info, f1opt=True)
    # f1opt from same probs, using heads_int multipliers (per-baby/global handled by f1_predict)
    results["iter9_jev_v4_4k_hier_int_f1opt"] = {}
    for target, classes in TARGETS.items():
        p = probs_int[target].loc[val_panel[target].notna()]
        m = compute_metrics(val_panel[target], p, classes, train_df=train, target=target, eval_df=val_panel)
        pred = heads_int[target].f1_predict(p, val_panel.loc[p.index, "baby_id"])
        yv = val_panel.loc[p.index, target]
        m["precision"] = float(precision_score(yv, pred, labels=classes, average="macro", zero_division=0))
        m["recall"] = float(recall_score(yv, pred, labels=classes, average="macro", zero_division=0))
        m["f1"] = float(f1_score(yv, pred, labels=classes, average="macro", zero_division=0))
        results["iter9_jev_v4_4k_hier_int_f1opt"][target] = m
        val_probs.setdefault("iter9_jev_v4_4k_hier_int_f1opt", {})[target] = p
        print(f"iter9_jev_v4_4k_hier_int_f1opt {target}: f1={m['f1']:.4f}")

    # --- MLP blend per target ---
    blend_probs, blend_oof_info, blend_oof = {}, {}, {}
    for target, classes in TARGETS.items():
        fm = cal_train[target].notna()
        Xc, Xv = _prep_mlp(cal_int.loc[fm], cal_train.loc[fm, "state"]), _prep_mlp(val_int, val_panel["state"])
        yc, gc = cal_train.loc[fm, target].astype(str), groups.loc[fm]
        best_a, best_l, best_oof = None, np.inf, None
        for alpha in (1.0, 3.0, 10.0):
            o = _mlp_oof(Xc, yc, gc, classes, alpha); l = _safe_log_loss(yc, o, classes)
            print(f"  mlp {target} alpha={alpha}: OOF={l:.4f}")
            if l < best_l: best_a, best_l, best_oof = alpha, l, o
        cal_mlp = TempPriorCalibrator().fit(best_oof, yc, classes)
        oof_mlp_cal = cal_mlp.predict_proba(best_oof, state_series=cal_train.loc[fm, "state"], target=target)
        raw_val = _mlp_bagged(Xc, yc, Xv, best_a)
        val_mlp = pd.DataFrame(raw_val, index=val_int.index, columns=sorted(set(yc))).reindex(columns=classes).fillna(0.0)
        val_mlp = cal_mlp.predict_proba(val_mlp, state_series=val_panel["state"], target=target)
        hier_oof = heads_int[target].oof_probs_[list(classes)].to_numpy(dtype=float)
        hier_val = probs_int[target][list(classes)].to_numpy(dtype=float)
        # OOF-optimal convex weight w on MLP (grid, safe log-loss)
        ws = np.linspace(0, 1, 101)
        losses = [_safe_log_loss(yc, (1 - w) * hier_oof + w * oof_mlp_cal[list(classes)].to_numpy(dtype=float), classes) for w in ws]
        w_best = float(ws[int(np.argmin(losses))])
        blend_oof_df = pd.DataFrame((1 - w_best) * hier_oof + w_best * oof_mlp_cal[list(classes)].to_numpy(dtype=float),
                                 index=cal_train.loc[fm].index, columns=classes)
        blend_val = pd.DataFrame((1 - w_best) * hier_val + w_best * val_mlp[list(classes)].to_numpy(dtype=float),
                                 index=val_panel.index, columns=classes)
        blend_val = _renormalise(_mask_impossible(blend_val, val_panel["state"], target))
        blend_probs[target] = blend_val
        blend_oof[target] = blend_oof_df
        blend_oof_info[f"iter9_jev_v4_4k_mlp_blend__{target}"] = {
            "alpha": best_a, "mlp_oof_log_loss_raw": best_l,
            "mlp_oof_log_loss_calibrated": _safe_log_loss(yc, oof_mlp_cal, classes),
            "log_temp": cal_mlp.log_temp_, "w_mlp": w_best, "blend_oof_log_loss": float(min(losses)),
            "hier_oof_log_loss": heads_int[target].oof_log_loss_}
        print(f"blend {target}: alpha={best_a} w_mlp={w_best} OOF blend={min(losses):.4f} (hier {heads_int[target].oof_log_loss_:.4f}, mlp_cal {blend_oof_info[f'iter9_jev_v4_4k_mlp_blend__{target}']['mlp_oof_log_loss_calibrated']:.4f})")
        oof_info.update(blend_oof_info)
    _score("iter9_jev_v4_4k_mlp_blend", blend_probs, val_panel, train, results, val_probs)
    # f1opt: multipliers fitted on blended OOF (per target)
    _score_f1opt("iter9_jev_v4_4k_mlp_blend_f1opt", blend_probs, val_panel, train, results, val_probs,
                 {t: fit_f1_multipliers(cal_train.loc[blend_oof[t].index, t], blend_oof[t], TARGETS[t]) for t in TARGETS}, TARGETS)

    # --- Comparators (refit, same panels) ---
    print("\n=== XGBoost comparators ===")
    for name, feats, tdf, edf in (
        ("iter0_xgb_baseline", tuple(FEATURES), train, val_panel),
        ("iter1_xgb_engineered", tuple(ENGINEERED_FEATURES), train, val_panel),
        ("iter5a_xgb_priors_full", FEATURES_PRIORS, train, val_panel),
    ):
        results[name] = {}
        for target, classes in TARGETS.items():
            p = run_xgboost(tdf, edf, feats, target, classes)
            results[name][target] = compute_metrics(edf[target], p, classes, train_df=tdf, target=target, eval_df=edf)
            val_probs.setdefault(name, {})[target] = p
        print(f"{name} done")
    # iter4 30d: train filtered to 30d of 14d-engineered frame, panel14
    max_t = train.groupby("baby_id")["prediction_time"].max()
    train30 = train[train["prediction_time"] >= train["baby_id"].map(max_t - pd.Timedelta(days=30))]
    results["iter4_xgb_hist_30d"] = {}
    for target, classes in TARGETS.items():
        p = run_xgboost(train30, val_panel, tuple(ENGINEERED_FEATURES), target, classes)
        results["iter4_xgb_hist_30d"][target] = compute_metrics(val_panel[target], p, classes, train_df=train30, target=target, eval_df=val_panel)
        val_probs.setdefault("iter4_xgb_hist_30d", {})[target] = p
    print("iter4_xgb_hist_30d done")
    # Iter 8 comparators: load from ledger (same val_panel n=800 seed=42, same snapshot).
    # (Refitting iter8b v4_only in-script gave a degenerate fit, so ledger values are used.)
    for rec in load_ledger(LEDGER_PATH):
        if rec.get("iteration") == 8:
            for nm in ("iter8b_jev_perbaby_v4_only", "iter8a_jev_perbaby_3v_f1opt"):
                if nm in rec.get("results", {}): results[nm] = rec["results"][nm]
            break

    order = ["iter9_jev_v4_4k_hier", "iter9_jev_v4_4k_hier_int", "iter9_jev_v4_4k_hier_int_f1opt",
             "iter9_jev_v4_4k_mlp_blend", "iter9_jev_v4_4k_mlp_blend_f1opt",
             "iter8b_jev_perbaby_v4_only", "iter8a_jev_perbaby_3v_f1opt",
             "iter0_xgb_baseline", "iter1_xgb_engineered", "iter4_xgb_hist_30d", "iter5a_xgb_priors_full"]
    rows = [{"model": n, "target": t, **{c: results[n][t].get(c) for c in METRIC_COLS}}
            for n in order for t in TARGETS if t in results.get(n, {})]
    print("\n=== Iteration 9 full metrics (val, n=800, seed=42) ===")
    print(pd.DataFrame(rows).set_index(["model", "target"]).round(4).to_string())

    total_new_in = new_cal["input_tokens"] + new_val["input_tokens"]
    total_new_cost = new_cal["usd_cost"] + new_val["usd_cost"]
    print(f"\nNEW API tokens={total_new_in:,} usd=${total_new_cost:.4f}  cal_new={new_cal} val_new={new_val}")
    record_experiment(LEDGER_PATH, {
        "iteration": 9, "split": "val", "panel_n": len(val_panel), "seed": 42,
        "snapshot": df.attrs.get("snapshot"), "cal_panel_n": len(cal_train),
        "cal_train_4k": {"base_2k": {"n": 2000, "recent_days": 75, "seed": 42},
                         "extra_2k": {"n": 2000, "recent_days": 120, "seed": 100}},
        "view": "state_v4_otherfeed_pace+decomposed_questions (iter9_cal_train_4k_jev_preview_v4 seeded from iter8b)",
        "n_jev_only_cols": {"v4": int(len(cal_v4.columns)), "v4_int": int(len(cal_int.columns))},
        "interaction_cols": new_cols,
        "hierarchical": {"Cs": list(CS), "lams": list(LAMS), "folds": 5, "grouping": "baby-day"},
        "mlp_blend": {"hidden": (32,), "seeds": 5, "alphas_tried": [1.0, 3.0, 10.0], "temp_calibrated_on_oof": True},
        "results": results, "oof_info": oof_info,
        "jev_usage_reported": {"cal_train_4k": usage_cal, "val_panel": usage_val},
        "new_jev_input_tokens": int(total_new_in), "new_jev_usd_cost": float(total_new_cost),
        "new_jev_usage": {"cal_train_4k": new_cal, "val_panel": new_val},
    })
    print(f"\nledger: {LEDGER_PATH} ({len(load_ledger(LEDGER_PATH))} records)")


if __name__ == "__main__":
    main()
