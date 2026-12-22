"""Iteration 7B: fine-tuned pure-Jev decision heads over all 3 Jev views.

100% cached (Iter 6B & 7A) -- zero Jev API calls. Fit STRICTLY on cal_train
(n=2000) via 5-fold baby-day GroupKFold OOF; score on val_panel (n=800,
seed=42). NEVER touches test. Jev-only features: choice__/noul__/score__
probabilities & logits + is_sleep/is_breastfeed anchors. No tabular features.
"""
import json, sys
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
    compute_metrics, load_ledger, per_class_metrics, record_experiment, run_xgboost,
    select_eval_panel)
from baby_ml.hillclimb_calibration import (JevDecisionHead, TempPriorCalibrator,
    apply_multipliers, fit_f1_multipliers, jev_cache_to_feature_df,
    retrieve_knn_causal_trailing, select_train_calibration_panel)
from baby_ml.hillclimb_decomposed import decomposed_questions, state_knn10_clean
from baby_ml.hillclimb_features import (ENGINEERED_FEATURES, add_engineered_features,
    attach_recent_event_text)
from baby_ml.hillclimb_priors import PRIOR_FEATURES, add_causal_prior_features
from baby_ml.hillclimb_states import state_focused_narrative
from baby_ml.hillclimb_view3 import (extract_view3_feature_row, retrieve_knn_rich_causal,
    state_view3_rich, view3_questions)

METRIC_COLS = ["precision", "recall", "f1", "auroc", "auprc", "brier", "log_loss", "mae_minutes"]
FEATURES_PRIORS = tuple(ENGINEERED_FEATURES) + tuple(PRIOR_FEATURES)
CS = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
_EPS = 1e-4


def _safe_log_loss(y_true, P, classes):
    """log_loss with lexicographically sorted labels + matching column order."""
    classes = list(classes); sc = sorted(classes)
    idx = [classes.index(c) for c in sc]
    if isinstance(P, pd.DataFrame):
        P = P[classes].to_numpy(dtype=float)
    return float(log_loss(pd.Series(y_true).astype(str), np.clip(P[:, idx], _EPS, 1.0), labels=sc))


def _prep_X(X_df, state_series):
    cols = [c for c in X_df.columns if c.startswith(("choice__", "noul__", "score__"))]
    out = X_df[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).copy()
    s = pd.Series(state_series, index=X_df.index).astype(str)
    out["is_sleep"] = (s == "sleep").astype(float)
    out["is_breastfeed"] = (s == "breastfeed").astype(float)
    return out


def _tag(df, view):
    out = df.drop(columns=[c for c in ("is_sleep", "is_breastfeed") if c in df.columns])
    def ren(c):
        if c.startswith("choice__"): return f"choice__{view}__{c[8:]}"
        if c.startswith("noul__"): return f"noul__{view}__{c[6:]}"
        if c.startswith("score__"): return f"score__{view}__{c[7:]}"
        return c
    return out.rename(columns=ren)


def _view3_feature_df(eval_df, knn_map, cache_name):
    path = hillclimb.CACHE_DIR / f"{cache_name}.parquet"
    by_key = {}
    if path.exists():
        for _, rec in pd.read_parquet(path).iterrows():
            if "cache_key" in rec: by_key[rec["cache_key"]] = rec["answers"]
    rows = {}
    for idx, row in eval_df.iterrows():
        answers = by_key.get(hillclimb._cache_key("jev-preview",
            state_view3_rich(row, knn_rich_map=knn_map), view3_questions(row)))
        if answers is None: continue
        if isinstance(answers, str): answers = json.loads(answers)
        feats = extract_view3_feature_row(answers, row)
        for col in list(feats):
            if 0.0 <= feats[col] <= 1.0 and f"{col}__logit" not in feats:
                p = np.clip(feats[col], _EPS, 1 - _EPS)
                feats[f"{col}__logit"] = float(np.log(p / (1 - p)))
        rows[idx] = feats
    return pd.DataFrame.from_dict(rows, orient="index").reindex(eval_df.index).fillna(0.0)


def _filter_train_by_history(train, days):
    mx = train.groupby("baby_id")["prediction_time"].max()
    return train[train["prediction_time"] >= train["baby_id"].map(mx - pd.Timedelta(days=days))]


class StateCondHead:
    """Two JevDecisionHeads routed by state; OOF assembled from sub-heads."""
    def __init__(self, target): self.target = target
    def fit(self, X, y, groups, classes, state_series):
        self.classes_ = list(classes); self.state_ = pd.Series(state_series, index=X.index).astype(str)
        if self.target == "ending":
            parts = [("sleep", self.state_ == "sleep"), ("breastfeed", self.state_ == "breastfeed")]
        else:
            parts = [("between_events", self.state_ == "between_events"),
                     ("ongoing", self.state_ != "between_events")]
        self.parts_ = []; oof = pd.DataFrame(np.nan, index=X.index, columns=self.classes_)
        for name, mask in parts:
            sub_y = y[mask]
            ok = mask.sum() >= 30 and sub_y.nunique() >= 2 and set(sub_y.unique()) == set(self.classes_)
            if not ok:
                print(f"  statecond {self.target} {name}: fallback pooled (n={mask.sum()}, classes={sub_y.nunique()})")
                h = JevDecisionHead().fit(X, y, groups, self.classes_, Cs=CS, state_series=self.state_)
                self.parts_.append((name, None, h)); oof.loc[X.index] = h.oof_probs_.to_numpy()
                continue
            h = JevDecisionHead().fit(X[mask], sub_y, groups[mask], self.classes_, Cs=CS,
                                      state_series=self.state_[mask])
            self.parts_.append((name, mask, h)); oof.loc[X[mask].index] = h.oof_probs_.to_numpy()
        self.oof_probs_ = oof; return self
    def predict_proba(self, X, state_series=None, target=None):
        s = pd.Series(state_series, index=X.index).astype(str)
        out = pd.DataFrame(np.nan, index=X.index, columns=self.classes_)
        for name, mask, h in self.parts_:
            if mask is None: sel = pd.Series(True, index=X.index)
            elif self.target == "ending": sel = (s == name)
            else: sel = (s == "between_events") if name == "between_events" else (s != "between_events")
            if sel.any():
                out.loc[sel] = h.predict_proba(X[sel], state_series=s[sel], target=target).to_numpy()
        return out.fillna(1.0 / len(self.classes_))


def _mlp_bagged_fit_predict(Xtr, ytr, Xte, alpha, seeds=range(5)):
    Xte = Xte.reindex(columns=Xtr.columns, fill_value=0.0)
    preds = []
    for seed in seeds:
        m = Pipeline([("scaler", StandardScaler()),
                      ("clf", MLPClassifier(hidden_layer_sizes=(32,), alpha=alpha, max_iter=500,
                                            early_stopping=True, n_iter_no_change=15, random_state=seed))])
        m.fit(Xtr, ytr)
        preds.append(m.predict_proba(Xte)[:, [list(m.classes_).index(c) for c in sorted(set(ytr))]])
    return np.mean(preds, axis=0)


def _mlp_oof(X, y, groups, classes, alpha):
    """Bagged MLP OOF; columns in `classes` order."""
    pred = np.zeros((len(X), len(classes)))
    for tr, te in GroupKFold(5).split(X, y, groups):
        raw = _mlp_bagged_fit_predict(X.iloc[tr], y.iloc[tr], X.iloc[te], alpha)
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
    cal_train = select_train_calibration_panel(df, n=2000, recent_days=75, seed=42).copy()
    val_panel = select_eval_panel(df, "val", n=800, seed=42).copy()
    assert (cal_train["split"] == "train").all() and (val_panel["split"] == "val").all()
    assert len(cal_train) == 2000 and len(val_panel) == 800
    cal_train["recent_events_text"] = attach_recent_event_text(cal_train, events, k=2)
    val_panel["recent_events_text"] = attach_recent_event_text(val_panel, events, k=2)
    print(f"train: {len(train):,}  cal_train: {len(cal_train)}  val_panel: {len(val_panel)}")

    knn_cal = retrieve_knn_causal_trailing(cal_train, train, k=10, window_days=60)
    knn_val = retrieve_knn_causal_trailing(val_panel, train, k=10, window_days=60)
    rich_cal = retrieve_knn_rich_causal(cal_train, train, k=15, window_days=75)
    rich_val = retrieve_knn_rich_causal(val_panel, train, k=15, window_days=75)
    focused_fn = lambda r: state_focused_narrative(r, include_baselines=True, window_label="14-day")

    def _strip(df_, prefix):
        out = df_.rename(columns={c: c[len(prefix):] for c in df_.columns if c.startswith(prefix)})
        return out.loc[:, ~out.columns.duplicated()]

    cal_v1 = _strip(jev_cache_to_feature_df(cal_train, partial(state_knn10_clean, knn_map=knn_cal), decomposed_questions, "iter6b_cal_train_jev_preview_knn10", prefix="knn10__"), "knn10__")
    val_v1 = _strip(jev_cache_to_feature_df(val_panel, partial(state_knn10_clean, knn_map=knn_val), decomposed_questions, "iter6a_jev_preview_knn10_decomposed", prefix="knn10__"), "knn10__")
    cal_v2 = _strip(jev_cache_to_feature_df(cal_train, focused_fn, decomposed_questions, "iter6b_cal_train_jev_preview_focused14d", prefix="foc14__"), "foc14__")
    val_v2 = _strip(jev_cache_to_feature_df(val_panel, focused_fn, decomposed_questions, "iter6b_val_jev_preview_focused14d", prefix="foc14__"), "foc14__")
    # View 3 (Iter 7A) was cached with k=4 recent events; its concise narrative
    # uses the full text, unlike Views 1-2 (k=2). Use k=4 copies for View 3 only.
    cal_v3_panel = cal_train.copy(); cal_v3_panel["recent_events_text"] = attach_recent_event_text(cal_train, events, k=4)
    val_v3_panel = val_panel.copy(); val_v3_panel["recent_events_text"] = attach_recent_event_text(val_panel, events, k=4)
    cal_v3 = _view3_feature_df(cal_v3_panel, rich_cal, "iter7a_cal_train_jev_preview_view3")
    val_v3 = _view3_feature_df(val_v3_panel, rich_val, "iter7a_val_jev_preview_view3")

    cal_3 = pd.concat([_tag(cal_v1, "v1"), _tag(cal_v2, "v2"), _tag(cal_v3, "v3")], axis=1)
    val_3 = pd.concat([_tag(val_v1, "v1"), _tag(val_v2, "v2"), _tag(val_v3, "v3")], axis=1)
    cal_v3t, val_v3t = _tag(cal_v3, "v3"), _tag(val_v3, "v3")
    cal_multi = pd.concat([_tag(cal_v1, "v1"), _tag(cal_v2, "v2")], axis=1)  # 6B multiview (v1+v2)
    val_multi = pd.concat([_tag(val_v1, "v1"), _tag(val_v2, "v2")], axis=1)
    for nm, X in (("cal_3view", cal_3), ("val_3view", val_3), ("cal_v3", cal_v3t), ("val_v3", val_v3t)):
        assert X.isna().sum().sum() == 0, nm
        assert all(c.startswith(("choice__", "noul__", "score__")) for c in X.columns), nm
    print(f"3view cols: {len(cal_3.columns)} (v1={len(_tag(cal_v1,'v1').columns)} v2={len(_tag(cal_v2,'v2').columns)} v3={len(cal_v3t.columns)})")
    assert len(cal_3.columns) > 100

    groups = cal_train["baby_id"].astype(str) + "_" + cal_train["prediction_time"].dt.strftime("%Y-%m-%d")
    results, val_probs, oof_info = {}, {}, {}

    def _score(name, probs_by_target):
        results[name] = {}
        for target, classes in TARGETS.items():
            p = probs_by_target[target].loc[val_panel[target].notna()]
            results[name][target] = compute_metrics(val_panel[target], p, classes, train_df=train, target=target, eval_df=val_panel)
            print(f"{name} {target}: f1={results[name][target]['f1']:.4f} auroc={results[name][target]['auroc']:.4f} "
                  f"brier={results[name][target]['brier']:.4f} log_loss={results[name][target]['log_loss']:.4f} mae={results[name][target].get('mae_minutes')}")

    # --- per-target Jev models ---
    for target, classes in TARGETS.items():
        fm = cal_train[target].notna()
        Xc, Xv, yc, gc, sc, sv = cal_3.loc[fm], val_3, cal_train.loc[fm, target], groups.loc[fm], cal_train.loc[fm, "state"], val_panel["state"]
        print(f"\n=== {target} (fit n={fm.sum()}) ===")
        # view3 only
        h = JevDecisionHead().fit(cal_v3t.loc[fm], yc, gc, classes, Cs=CS, state_series=sc)
        oof_info[f"iter7b_jev_head_view3_only__{target}"] = {"best_C": h.best_C_, "oof_log_loss": _safe_log_loss(yc, h.oof_probs_, classes)}
        print(f"view3_only: best_C={h.best_C_} OOF={oof_info[f'iter7b_jev_head_view3_only__{target}']['oof_log_loss']:.4f}")
        val_probs.setdefault("iter7b_jev_head_view3_only", {})[target] = h.predict_proba(val_v3t, state_series=sv, target=target)
        # linear 3view
        h = JevDecisionHead().fit(Xc, yc, gc, classes, Cs=CS, state_series=sc)
        oof_info[f"iter7b_jev_3view_linear__{target}"] = {"best_C": h.best_C_, "oof_log_loss": _safe_log_loss(yc, h.oof_probs_, classes)}
        print(f"3view_linear: best_C={h.best_C_} OOF={oof_info[f'iter7b_jev_3view_linear__{target}']['oof_log_loss']:.4f}")
        val_probs.setdefault("iter7b_jev_3view_linear", {})[target] = h.predict_proba(Xv, state_series=sv, target=target)
        oof_lin = h.oof_probs_
        # statecond
        sc_head = StateCondHead(target).fit(Xc, yc, gc, classes, sc)
        oof_info[f"iter7b_jev_3view_statecond__{target}"] = {"oof_log_loss": _safe_log_loss(yc, sc_head.oof_probs_, classes)}
        print(f"3view_statecond: OOF={oof_info[f'iter7b_jev_3view_statecond__{target}']['oof_log_loss']:.4f}")
        val_probs.setdefault("iter7b_jev_3view_statecond", {})[target] = sc_head.predict_proba(Xv, state_series=sv, target=target)
        oof_sc = sc_head.oof_probs_
        # MLP: tune alpha on OOF, then bagged fit + TempPriorCalibrator on OOF
        Xp, Xpv = _prep_X(Xc, sc), _prep_X(Xv, sv)
        best_a, best_l, best_oof = None, np.inf, None
        for alpha in (0.3, 1.0, 3.0, 10.0):
            o = _mlp_oof(Xp, yc.astype(str), gc, classes, alpha)
            l = _safe_log_loss(yc, o, classes)
            print(f"  mlp alpha={alpha}: OOF={l:.4f}")
            if l < best_l: best_a, best_l, best_oof = alpha, l, o
        cal_mlp = TempPriorCalibrator().fit(best_oof, yc, classes)
        oof_mlp_cal = cal_mlp.predict_proba(best_oof, state_series=sc, target=target)
        oof_info[f"iter7b_jev_3view_mlp__{target}"] = {"alpha": best_a, "oof_log_loss_raw": best_l,
            "oof_log_loss_calibrated": _safe_log_loss(yc, oof_mlp_cal, classes), "log_temp": cal_mlp.log_temp_}
        print(f"3view_mlp: alpha={best_a} OOF_raw={best_l:.4f} OOF_cal={oof_info[f'iter7b_jev_3view_mlp__{target}']['oof_log_loss_calibrated']:.4f}")
        raw_val = _mlp_bagged_fit_predict(Xp, yc.astype(str), Xpv, best_a)
        val_mlp = pd.DataFrame(raw_val, index=Xv.index, columns=sorted(set(yc.astype(str))))
        val_mlp = val_mlp.reindex(columns=classes).fillna(0.0)
        val_probs.setdefault("iter7b_jev_3view_mlp", {})[target] = cal_mlp.predict_proba(val_mlp, state_series=sv, target=target)
        # ensemble: SLSQP convex blend on OOF (mlp calibrated OOF)
        O = [oof_lin[list(classes)].to_numpy(), oof_sc[list(classes)].to_numpy(), oof_mlp_cal[list(classes)].to_numpy()]
        y_arr = yc.astype(str).to_numpy()
        def _blend_loss(w):
            P = np.clip(sum(wi * Pi for wi, Pi in zip(w, O)), _EPS, 1.0)
            return _safe_log_loss(y_arr, P, classes)
        res = minimize(_blend_loss, np.array([1/3, 1/3, 1/3]), method="SLSQP",
                       bounds=[(0, 1)] * 3, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}])
        w = np.clip(res.x, 0, None); w = w / w.sum()
        oof_info[f"iter7b_jev_3view_ens__{target}"] = {"weights": w.tolist(), "oof_log_loss": float(_blend_loss(w))}
        print(f"3view_ens: weights={np.round(w, 4)} OOF={oof_info[f'iter7b_jev_3view_ens__{target}']['oof_log_loss']:.4f}")
        V = [val_probs["iter7b_jev_3view_linear"][target][list(classes)].to_numpy(),
             val_probs["iter7b_jev_3view_statecond"][target][list(classes)].to_numpy(),
             val_probs["iter7b_jev_3view_mlp"][target][list(classes)].to_numpy()]
        ens_val = pd.DataFrame(sum(wi * Pi for wi, Pi in zip(w, V)), index=val_panel.index, columns=classes)
        val_probs.setdefault("iter7b_jev_3view_ens", {})[target] = ens_val
        # f1opt on ens OOF only
        oof_ens = pd.DataFrame(sum(wi * Pi for wi, Pi in zip(w, O)), index=Xc.index, columns=classes)
        mult = fit_f1_multipliers(yc, oof_ens, classes)
        oof_info[f"iter7b_jev_3view_ens_f1opt__{target}"] = {"multipliers": mult.tolist()}
        print(f"3view_ens_f1opt: multipliers={np.round(mult, 3)}")
        val_probs.setdefault("iter7b_jev_3view_ens_f1opt", {})[target] = ens_val  # probs unchanged; metrics adjusted below

    for name in ["iter7b_jev_head_view3_only", "iter7b_jev_3view_linear", "iter7b_jev_3view_statecond",
                 "iter7b_jev_3view_mlp", "iter7b_jev_3view_ens"]:
        _score(name, val_probs[name])
    # f1opt: same probs, P/R/F1 from multipliers fitted on OOF
    results["iter7b_jev_3view_ens_f1opt"] = {}
    for target, classes in TARGETS.items():
        p = val_probs["iter7b_jev_3view_ens"][target].loc[val_panel[target].notna()]
        m = dict(results["iter7b_jev_3view_ens"][target])
        pred = apply_multipliers(p, classes, oof_info[f"iter7b_jev_3view_ens_f1opt__{target}"]["multipliers"])
        yv = val_panel.loc[p.index, target]
        m["precision"] = float(precision_score(yv, pred, labels=classes, average="macro", zero_division=0))
        m["recall"] = float(recall_score(yv, pred, labels=classes, average="macro", zero_division=0))
        m["f1"] = float(f1_score(yv, pred, labels=classes, average="macro", zero_division=0))
        results["iter7b_jev_3view_ens_f1opt"][target] = m
        print(f"iter7b_jev_3view_ens_f1opt {target}: f1={m['f1']:.4f} (auroc/brier/log_loss unchanged)")

    # --- comparators ---
    print("\n=== XGBoost comparators ===")
    for name, feats, tdf in (("iter0_xgb_baseline", tuple(FEATURES), train),
                             ("iter1_xgb_engineered", tuple(ENGINEERED_FEATURES), train),
                             ("iter4_xgb_hist_30d", tuple(ENGINEERED_FEATURES), _filter_train_by_history(train, 30)),
                             ("iter5a_xgb_priors_full", FEATURES_PRIORS, train)):
        results[name] = {}
        for target, classes in TARGETS.items():
            p = run_xgboost(tdf, val_panel, feats, target, classes)
            results[name][target] = compute_metrics(val_panel[target], p, classes, train_df=tdf, target=target, eval_df=val_panel)
            val_probs.setdefault(name, {})[target] = p
        print(f"{name} done: " + ", ".join(f"{t} f1={results[name][t]['f1']:.4f}" for t in TARGETS))
    # 6B multiview f1opt (refit v1+v2 head, multipliers on OOF)
    results["iter6b_jev_head_multiview_f1opt"] = {}
    for target, classes in TARGETS.items():
        fm = cal_train[target].notna()
        h = JevDecisionHead().fit(cal_multi.loc[fm], cal_train.loc[fm, target], groups.loc[fm], classes, state_series=cal_train.loc[fm, "state"])
        p = h.predict_proba(val_multi, state_series=val_panel["state"], target=target).loc[val_panel[target].notna()]
        m = compute_metrics(val_panel[target], p, classes, train_df=train, target=target, eval_df=val_panel)
        mult = fit_f1_multipliers(cal_train.loc[fm, target], h.oof_probs_, classes)
        pred = apply_multipliers(p, classes, mult)
        yv = val_panel.loc[p.index, target]
        m["precision"] = float(precision_score(yv, pred, labels=classes, average="macro", zero_division=0))
        m["recall"] = float(recall_score(yv, pred, labels=classes, average="macro", zero_division=0))
        m["f1"] = float(f1_score(yv, pred, labels=classes, average="macro", zero_division=0))
        results["iter6b_jev_head_multiview_f1opt"][target] = m
        val_probs.setdefault("iter6b_jev_head_multiview_f1opt", {})[target] = p
        print(f"iter6b_jev_head_multiview_f1opt {target}: f1={m['f1']:.4f}")

    order = ["iter7b_jev_head_view3_only", "iter7b_jev_3view_linear", "iter7b_jev_3view_statecond",
             "iter7b_jev_3view_mlp", "iter7b_jev_3view_ens", "iter7b_jev_3view_ens_f1opt",
             "iter0_xgb_baseline", "iter1_xgb_engineered", "iter4_xgb_hist_30d",
             "iter5a_xgb_priors_full", "iter6b_jev_head_multiview_f1opt"]
    rows = [{"model": n, "target": t, **{c: results[n][t].get(c) for c in METRIC_COLS}}
            for n in order for t in TARGETS if t in results.get(n, {})]
    print("\n=== Iteration 7B full metrics (val, n=800, seed=42) ===")
    print(pd.DataFrame(rows).set_index(["model", "target"]).round(4).to_string())

    # best Iter 7B model by mean F1 across targets
    cand = [n for n in order[:6]]
    best = max(cand, key=lambda n: np.mean([results[n][t]["f1"] for t in TARGETS]))
    print(f"\nBest Iter 7B Jev model by mean F1: {best}")
    for target, classes in TARGETS.items():
        print(f"\n--- {target}: {best} ---")
        print(per_class_metrics(val_panel[target], val_probs[best][target], classes).round(4).to_string())
        print(f"--- {target}: iter5a_xgb_priors_full ---")
        print(per_class_metrics(val_panel[target], val_probs["iter5a_xgb_priors_full"][target], classes).round(4).to_string())

    record_experiment(LEDGER_PATH, {
        "iteration": 7, "sub_iteration": "7B", "split": "val", "panel_n": len(val_panel),
        "seed": 42, "snapshot": df.attrs.get("snapshot"), "cal_panel_n": len(cal_train),
        "cal_recent_days": 75, "jev_api_cost_usd": 0.0, "cached_only": True,
        "views": {"v1_knn10": "iter6b_cal_train_jev_preview_knn10 / iter6a_jev_preview_knn10_decomposed",
                  "v2_focused14d": "iter6b_cal_train_jev_preview_focused14d / iter6b_val_jev_preview_focused14d",
                  "v3_rich_probes": "iter7a_cal_train_jev_preview_view3 / iter7a_val_jev_preview_view3"},
        "n_jev_only_cols_3view": int(len(cal_3.columns)), "results": results, "oof_info": oof_info,
        "best_iter7b_model": best,
    })
    print(f"\nledger: {LEDGER_PATH} ({len(load_ledger(LEDGER_PATH))} records)")


if __name__ == "__main__":
    main()
