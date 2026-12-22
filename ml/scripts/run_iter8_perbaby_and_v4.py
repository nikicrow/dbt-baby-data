"""Iteration 8: per-baby hierarchical pure-Jev calibration + View 4.

Motivation (residual diagnosis on val): Jev already beat 57-feature XGBoost
on Baby 2 (e2bbb283) but lagged on Baby 1 (3d6aea57), whose class mix differs
sharply (38.9% nappy_change / 11.5% breastfeed vs 21.0% / 22.4%) while
``JevDecisionHead`` pooled both babies into one global bias; and the #1
feature correlated with XGBoost's advantage (r=0.181) was
``other_feed_count_3h``, omitted from Jev's narrative.

Step 8A (cached Views 1+2+3, $0): ``HierarchicalBabyJevHead`` -- pooled +
per-baby ``JevDecisionHead``s fitted strictly on cal_train (n=2000, 75d,
seed=42, baby-day GroupKFold), shrinkage lam chosen by safe sorted-label
OOF log-loss; optional F1 multipliers fitted on cal_train OOF only.

Step 8B (new View 4 ``state_v4_otherfeed_pace``): KNN-10 clean narrative
plus explicit ``other_feeds`` (3h count / minutes since) and
``baby_14d_daily_pace`` facts. Zero-shot blend, per-baby View-4-only head,
and all-4-view per-baby head (100% pure Jev, no tabular/tree features).

Fairness: ``iter8_xgb_priors_with_babyid`` adds binary ``is_baby_1`` to
FEATURES_PRIORS. Eval: val_panel (n=800, seed=42). NEVER touches test.
"""
import json, sys
from functools import partial
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np, pandas as pd
from sklearn.metrics import f1_score, log_loss, precision_score, recall_score

import baby_ml.hillclimb as hillclimb
from baby_ml.activity import FEATURES, load_activity_events
from baby_ml.hillclimb import (LEDGER_PATH, TARGETS, build_hillclimb_dataset,
    compute_metrics, load_ledger, per_class_metrics, record_experiment, run_jev,
    run_xgboost, select_eval_panel)
from baby_ml.hillclimb_calibration import (JevDecisionHead, _mask_impossible,
    _renormalise, apply_multipliers, fit_f1_multipliers,
    jev_cache_to_feature_df, retrieve_knn_causal_trailing,
    select_train_calibration_panel)
from baby_ml.hillclimb_decomposed import (_num, decomposed_questions,
    extract_blend_probs, probs_from_cache, state_knn10_clean)
from baby_ml.hillclimb_features import (ENGINEERED_FEATURES, add_engineered_features,
    attach_recent_event_text)
from baby_ml.hillclimb_priors import PRIOR_FEATURES, add_causal_prior_features
from baby_ml.hillclimb_states import state_focused_narrative
from baby_ml.hillclimb_view3 import (extract_view3_feature_row, retrieve_knn_rich_causal,
    state_view3_rich, view3_questions)

METRIC_COLS = ["precision", "recall", "f1", "auroc", "auprc", "brier", "log_loss", "mae_minutes"]
FEATURES_PRIORS = tuple(ENGINEERED_FEATURES) + tuple(PRIOR_FEATURES)
CS = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3)
LAMS = (0.0, 0.25, 0.5, 0.75, 1.0)
_EPS = 1e-4
BABY1_PREFIX = "3d6aea57"
BLEND = partial(extract_blend_probs, alpha=0.5)


def _safe_log_loss(y_true, P, classes):
    classes = list(classes); sc = sorted(classes)
    idx = [classes.index(c) for c in sc]
    if isinstance(P, pd.DataFrame):
        P = P[classes].to_numpy(dtype=float)
    return float(log_loss(pd.Series(y_true).astype(str), np.clip(P[:, idx], _EPS, 1.0), labels=sc))


def _fmt_hm(minutes):
    v = _num(minutes)
    if v is None: return "unknown"
    h, m = int(v // 60), int(round(v % 60))
    return f"{h}h {m:02d}m" if h else f"{m} min"


def state_v4_otherfeed_pace(row, knn_map):
    """KNN-10 clean narrative + explicit other-feed & 14d daily-pace facts."""
    out = state_knn10_clean(row, knn_map)
    cnt = _num(row.get("other_feed_count_3h"))
    since = _num(row.get("minutes_since_other_feed"))
    if cnt is not None and cnt > 0:
        out["other_feeds"] = (
            f"{int(cnt)} bottle/solid feed{'s' if cnt != 1 else ''} in the last 3 hours "
            f"(last other feed {_fmt_hm(since)} ago — baby may be full and less likely to breastfeed).")
    elif cnt is not None:
        out["other_feeds"] = f"No bottle/solid feeds in the last 3 hours (last other feed {_fmt_hm(since)} ago)."
    else:
        out["other_feeds"] = "Other-feed history unknown."
    naps, feeds, nappies = (_num(row.get(c)) for c in
        ("recent_14d_naps_per_day", "recent_14d_feeds_per_day", "recent_14d_nappies_per_day"))
    if any(v is not None for v in (naps, feeds, nappies)):
        out["baby_14d_daily_pace"] = (
            "This baby's 14-day daily pace: "
            f"{naps if naps is not None else 'unknown'} naps/day, "
            f"{feeds if feeds is not None else 'unknown'} breastfeeds/day, "
            f"{nappies if nappies is not None else 'unknown'} nappy changes/day.")
    return out


class HierarchicalBabyJevHead:
    """Pooled + per-baby JevDecisionHeads, shrinkage lam by OOF log-loss."""

    def fit(self, X_df, y_true, groups, classes, baby_series, state_series=None,
            Cs=CS, fit_f1_multipliers=False):
        self.classes_ = list(classes)
        self.baby_series_ = pd.Series(baby_series, index=X_df.index).astype(str)
        self.state_series_ = pd.Series(state_series, index=X_df.index).astype(str) if state_series is not None else None
        y = pd.Series(y_true, index=X_df.index).astype(str)
        self.pooled_ = JevDecisionHead().fit(X_df, y, groups, self.classes_, Cs=Cs,
                                             state_series=self.state_series_)
        self.baby_heads_ = {}
        baby_oof = pd.DataFrame(np.nan, index=X_df.index, columns=self.classes_)
        for baby, mask in self.baby_series_.groupby(self.baby_series_).groups.items():
            sub_y = y.loc[mask]
            ok = len(sub_y) >= 30 and set(sub_y.unique()) == set(self.classes_)
            if not ok:
                print(f"  hier baby={baby}: fallback pooled (n={len(sub_y)}, classes={sorted(sub_y.unique())})")
                baby_oof.loc[mask] = self.pooled_.oof_probs_.loc[mask].to_numpy()
                continue
            h = JevDecisionHead().fit(X_df.loc[mask], sub_y, groups.loc[mask], self.classes_,
                                      Cs=Cs, state_series=self.state_series_.loc[mask] if self.state_series_ is not None else None)
            self.baby_heads_[baby] = h
            baby_oof.loc[mask] = h.oof_probs_.to_numpy()
        pooled_oof = self.pooled_.oof_probs_[self.classes_].to_numpy(dtype=float)
        baby_oof_arr = baby_oof[self.classes_].to_numpy(dtype=float)
        best_lam, best_loss = 0.0, np.inf
        for lam in LAMS:
            blended = lam * baby_oof_arr + (1 - lam) * pooled_oof
            loss = _safe_log_loss(y, blended, self.classes_)
            if loss < best_loss: best_lam, best_loss = lam, loss
        self.lam_, self.oof_log_loss_ = best_lam, best_loss
        self.oof_probs_ = pd.DataFrame(best_lam * baby_oof_arr + (1 - best_lam) * pooled_oof,
                                       index=X_df.index, columns=self.classes_)
        self.fit_f1_multipliers_ = fit_f1_multipliers
        if fit_f1_multipliers:
            self._fit_f1(y)
        return self

    def _fit_f1(self, y):
        y = pd.Series(y, index=self.oof_probs_.index).astype(str)
        self.global_mult_ = fit_f1_multipliers(y, self.oof_probs_, self.classes_)
        self.per_baby_mult_ = {}
        for baby, idx in self.baby_series_.groupby(self.baby_series_).groups.items():
            self.per_baby_mult_[baby] = fit_f1_multipliers(y.loc[idx], self.oof_probs_.loc[idx], self.classes_)
        def _f1(mult_map):
            pred = np.empty(len(y), dtype=object)
            for baby, idx in self.baby_series_.groupby(self.baby_series_).groups.items():
                pred[self.oof_probs_.index.get_indexer(idx)] = apply_multipliers(
                    self.oof_probs_.loc[idx], self.classes_, mult_map[baby])
            return f1_score(y, pred, labels=self.classes_, average="macro", zero_division=0)
        self.f1_mode_ = "per_baby" if _f1(self.per_baby_mult_) >= _f1({b: self.global_mult_ for b in self.per_baby_mult_}) else "global"
        print(f"  hier F1 multipliers: mode={self.f1_mode_} global={np.round(self.global_mult_, 3)} "
              f"per_baby={ {b: np.round(m, 3).tolist() for b, m in self.per_baby_mult_.items()} }")

    def predict_proba(self, X_df, baby_series, state_series=None, target=None):
        pooled = self.pooled_.predict_proba(X_df, state_series=state_series, target=target)
        out = pooled.copy()
        babies = pd.Series(baby_series, index=X_df.index).astype(str)
        for baby, h in self.baby_heads_.items():
            sel = babies == baby
            if sel.any():
                out.loc[sel] = self.lam_ * h.predict_proba(X_df.loc[sel], state_series=(
                    pd.Series(state_series, index=X_df.index).astype(str).loc[sel] if state_series is not None else None),
                    target=target).to_numpy() + (1 - self.lam_) * pooled.loc[sel].to_numpy()
        return _renormalise(_mask_impossible(out, state_series, target))

    def f1_predict(self, probs_df, baby_series):
        babies = pd.Series(baby_series, index=probs_df.index).astype(str)
        pred = np.empty(len(probs_df), dtype=object)
        for baby, idx in babies.groupby(babies).groups.items():
            w = self.per_baby_mult_.get(baby, self.global_mult_) if self.f1_mode_ == "per_baby" else self.global_mult_
            pred[probs_df.index.get_indexer(idx)] = apply_multipliers(probs_df.loc[idx], self.classes_, w)
        return pd.Series(pred, index=probs_df.index)


def _strip(df, prefix):
    out = df.rename(columns={c: c[len(prefix):] for c in df.columns if c.startswith(prefix)})
    return out.loc[:, ~out.columns.duplicated()]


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


def _score(name, probs_by_target, eval_df, train_df, results, val_probs=None):
    results[name] = {}
    for target, classes in TARGETS.items():
        p = probs_by_target[target].loc[eval_df[target].notna()]
        results[name][target] = compute_metrics(eval_df[target], p, classes, train_df=train_df,
                                                target=target, eval_df=eval_df)
        if val_probs is not None: val_probs.setdefault(name, {})[target] = p
        print(f"{name} {target}: f1={results[name][target]['f1']:.4f} auroc={results[name][target]['auroc']:.4f} "
              f"brier={results[name][target]['brier']:.4f} log_loss={results[name][target]['log_loss']:.4f} "
              f"mae={results[name][target].get('mae_minutes')}")


def _score_f1opt(name, head, probs, eval_df, train_df, results, val_probs=None):
    """Same probs as base model; P/R/F1 from head's OOF-fitted multipliers."""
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
        if val_probs is not None: val_probs.setdefault(name, {})[target] = p
        print(f"{name} {target}: f1={m['f1']:.4f} (auroc/brier/log_loss unchanged)")


def _fit_hier(name, cal_X, val_X, cal_train, val_panel, train, groups, results, val_probs, oof_info, f1opt=False):
    print(f"\n=== {name} (f1opt={f1opt}) ===")
    heads, probs = {}, {}
    for target, classes in TARGETS.items():
        fm = cal_train[target].notna()
        head = HierarchicalBabyJevHead().fit(cal_X.loc[fm], cal_train.loc[fm, target], groups.loc[fm],
                                             classes, cal_train.loc[fm, "baby_id"],
                                             state_series=cal_train.loc[fm, "state"],
                                             fit_f1_multipliers=f1opt)
        heads[target] = head
        oof_info[f"{name}__{target}"] = {"lam": head.lam_, "oof_log_loss": head.oof_log_loss_,
            "pooled_best_C": head.pooled_.best_C_,
            "baby_best_C": {b: h.best_C_ for b, h in head.baby_heads_.items()},
            "f1_mode": getattr(head, "f1_mode_", None)}
        print(f"{name} {target}: lam={head.lam_} OOF log_loss={head.oof_log_loss_:.4f} "
              f"pooled_C={head.pooled_.best_C_} baby_C={oof_info[f'{name}__{target}']['baby_best_C']} (fit n={fm.sum()})")
        probs[target] = head.predict_proba(val_X, val_panel["baby_id"], state_series=val_panel["state"], target=target)
    _score(name, probs, val_panel, train, results, val_probs)
    if f1opt:
        _score_f1opt(name + "_f1opt", heads, probs, val_panel, train, results, val_probs)
    return heads, probs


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
    print("cal_train babies:", cal_train["baby_id"].str[:8].value_counts().to_dict(),
          "| val babies:", val_panel["baby_id"].str[:8].value_counts().to_dict())

    knn_cal = retrieve_knn_causal_trailing(cal_train, train, k=10, window_days=60)
    knn_val = retrieve_knn_causal_trailing(val_panel, train, k=10, window_days=60)
    rich_cal = retrieve_knn_rich_causal(cal_train, train, k=15, window_days=75)
    rich_val = retrieve_knn_rich_causal(val_panel, train, k=15, window_days=75)
    focused_fn = lambda r: state_focused_narrative(r, include_baselines=True, window_label="14-day")

    # --- cached Views 1+2+3 feature matrices ---
    cal_v1 = _strip(jev_cache_to_feature_df(cal_train, partial(state_knn10_clean, knn_map=knn_cal), decomposed_questions,
                                            "iter6b_cal_train_jev_preview_knn10", prefix="knn10__"), "knn10__")
    val_v1 = _strip(jev_cache_to_feature_df(val_panel, partial(state_knn10_clean, knn_map=knn_val), decomposed_questions,
                                            "iter6a_jev_preview_knn10_decomposed", prefix="knn10__"), "knn10__")
    cal_v2 = _strip(jev_cache_to_feature_df(cal_train, focused_fn, decomposed_questions,
                                            "iter6b_cal_train_jev_preview_focused14d", prefix="foc14__"), "foc14__")
    val_v2 = _strip(jev_cache_to_feature_df(val_panel, focused_fn, decomposed_questions,
                                            "iter6b_val_jev_preview_focused14d", prefix="foc14__"), "foc14__")
    cal_v3_panel = cal_train.copy(); cal_v3_panel["recent_events_text"] = attach_recent_event_text(cal_train, events, k=4)
    val_v3_panel = val_panel.copy(); val_v3_panel["recent_events_text"] = attach_recent_event_text(val_panel, events, k=4)
    cal_v3 = _view3_feature_df(cal_v3_panel, rich_cal, "iter7a_cal_train_jev_preview_view3")
    val_v3 = _view3_feature_df(val_v3_panel, rich_val, "iter7a_val_jev_preview_view3")
    cal_2v = pd.concat([_tag(cal_v1, "v1"), _tag(cal_v2, "v2")], axis=1)
    val_2v = pd.concat([_tag(val_v1, "v1"), _tag(val_v2, "v2")], axis=1)
    cal_3v = pd.concat([_tag(cal_v1, "v1"), _tag(cal_v2, "v2"), _tag(cal_v3, "v3")], axis=1)
    val_3v = pd.concat([_tag(val_v1, "v1"), _tag(val_v2, "v2"), _tag(val_v3, "v3")], axis=1)
    for nm, X in (("cal_2v", cal_2v), ("val_2v", val_2v), ("cal_3v", cal_3v), ("val_3v", val_3v)):
        assert X.isna().sum().sum() == 0 and all(c.startswith(("choice__", "noul__", "score__")) for c in X.columns), nm
    print(f"2v cols={len(cal_2v.columns)} 3v cols={len(cal_3v.columns)}")

    groups = cal_train["baby_id"].astype(str) + "_" + cal_train["prediction_time"].dt.strftime("%Y-%m-%d")
    results, val_probs, oof_info = {}, {}, {}

    # --- Step 8A ---
    _fit_hier("iter8a_jev_perbaby_2v", cal_2v, val_2v, cal_train, val_panel, train, groups,
              results, val_probs, oof_info, f1opt=True)
    _fit_hier("iter8a_jev_perbaby_3v", cal_3v, val_3v, cal_train, val_panel, train, groups,
              results, val_probs, oof_info, f1opt=True)

    # --- Step 8B: View 4 ---
    print("\n=== View 4 state_v4_otherfeed_pace ===")
    print("sample:", state_v4_otherfeed_pace(val_panel.iloc[0], knn_val))
    usages = {}
    for label, panel, knn_map, cache in (
        ("cal_train", cal_train, knn_cal, "iter8b_cal_train_jev_preview_v4"),
        ("val_panel", val_panel, knn_val, "iter8b_val_jev_preview_v4"),
    ):
        print(f"\n=== View4 {label} cache={cache} ===", flush=True)
        _, usage = run_jev(panel, partial(state_v4_otherfeed_pace, knn_map=knn_map),
                           decomposed_questions, cache_name=cache, model="jev-preview", concurrency=16)
        usages[cache] = usage; print(f"{cache} usage: {usage}")
    cal_v4 = _strip(jev_cache_to_feature_df(cal_train, partial(state_v4_otherfeed_pace, knn_map=knn_cal),
                                           decomposed_questions, "iter8b_cal_train_jev_preview_v4", prefix="v4__"), "v4__")
    val_v4 = _strip(jev_cache_to_feature_df(val_panel, partial(state_v4_otherfeed_pace, knn_map=knn_val),
                                           decomposed_questions, "iter8b_val_jev_preview_v4", prefix="v4__"), "v4__")
    assert cal_v4.isna().sum().sum() == 0 and val_v4.isna().sum().sum() == 0
    print(f"v4 cols={len(cal_v4.columns)}")
    cal_4v = pd.concat([_tag(cal_v1, "v1"), _tag(cal_v2, "v2"), _tag(cal_v3, "v3"), _tag(cal_v4, "v4")], axis=1)
    val_4v = pd.concat([_tag(val_v1, "v1"), _tag(val_v2, "v2"), _tag(val_v3, "v3"), _tag(val_v4, "v4")], axis=1)
    assert cal_4v.isna().sum().sum() == 0 and all(c.startswith(("choice__", "noul__", "score__")) for c in cal_4v.columns)
    print(f"4v cols={len(cal_4v.columns)}")

    val_blend_v4 = probs_from_cache("iter8b_val_jev_preview_v4", val_panel, BLEND)
    assert val_blend_v4, "v4 blend extraction failed"
    _score("iter8b_jev_v4_zeroshot_blend", val_blend_v4, val_panel, train, results, val_probs)
    _fit_hier("iter8b_jev_perbaby_v4_only", cal_v4, val_v4, cal_train, val_panel, train, groups,
              results, val_probs, oof_info)
    _fit_hier("iter8b_jev_perbaby_all4v", cal_4v, val_4v, cal_train, val_panel, train, groups,
              results, val_probs, oof_info, f1opt=True)

    # --- XGBoost comparators + baby-id fairness check ---
    print("\n=== XGBoost comparators ===")
    train_b = train.copy(); val_b = val_panel.copy()
    train_b["is_baby_1"] = train_b["baby_id"].str.startswith(BABY1_PREFIX).astype(float)
    val_b["is_baby_1"] = val_b["baby_id"].str.startswith(BABY1_PREFIX).astype(float)
    for name, feats, tdf, edf in (
        ("iter0_xgb_baseline", tuple(FEATURES), train, val_panel),
        ("iter1_xgb_engineered", tuple(ENGINEERED_FEATURES), train, val_panel),
        ("iter5a_xgb_priors_full", FEATURES_PRIORS, train, val_panel),
        ("iter8_xgb_priors_with_babyid", FEATURES_PRIORS + ("is_baby_1",), train_b, val_b),
    ):
        results[name] = {}
        for target, classes in TARGETS.items():
            p = run_xgboost(tdf, edf, feats, target, classes)
            results[name][target] = compute_metrics(edf[target], p, classes, train_df=tdf, target=target, eval_df=edf)
            val_probs.setdefault(name, {})[target] = p
        print(f"{name} done: " + ", ".join(f"{t} f1={results[name][t]['f1']:.4f}" for t in TARGETS))

    # --- iter6b multiview f1opt comparator (refit pooled v1+v2 head) ---
    print("\n=== iter6b_jev_head_multiview_f1opt (comparator) ===")
    results["iter6b_jev_head_multiview_f1opt"] = {}
    for target, classes in TARGETS.items():
        fm = cal_train[target].notna()
        h = JevDecisionHead().fit(cal_2v.loc[fm], cal_train.loc[fm, target], groups.loc[fm], classes,
                                  Cs=CS, state_series=cal_train.loc[fm, "state"])
        p = h.predict_proba(val_2v, state_series=val_panel["state"], target=target).loc[val_panel[target].notna()]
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

    # --- Full comparison table ---
    order = ["iter8a_jev_perbaby_2v", "iter8a_jev_perbaby_2v_f1opt", "iter8a_jev_perbaby_3v",
             "iter8a_jev_perbaby_3v_f1opt", "iter8b_jev_v4_zeroshot_blend", "iter8b_jev_perbaby_v4_only",
             "iter8b_jev_perbaby_all4v", "iter8b_jev_perbaby_all4v_f1opt",
             "iter0_xgb_baseline", "iter1_xgb_engineered", "iter5a_xgb_priors_full",
             "iter8_xgb_priors_with_babyid", "iter6b_jev_head_multiview_f1opt"]
    rows = [{"model": n, "target": t, **{c: results[n][t].get(c) for c in METRIC_COLS}}
            for n in order for t in TARGETS if t in results.get(n, {})]
    print("\n=== Iteration 8 full metrics (val, n=800, seed=42) ===")
    print(pd.DataFrame(rows).set_index(["model", "target"]).round(4).to_string())

    # --- Per-baby breakdown: best Iter 8 Jev vs iter5a, next_activity ---
    iter8_names = [n for n in order[:8] if n in results]
    best = max(iter8_names, key=lambda n: np.mean([results[n][t]["f1"] for t in TARGETS]))
    print(f"\nBest Iter 8 Jev model by mean F1: {best}")
    classes = TARGETS["next_activity"]
    for baby, sub in val_panel.groupby("baby_id"):
        print(f"\n--- next_activity, baby {baby[:8]} (n={len(sub)}) ---")
        for name in (best, "iter5a_xgb_priors_full"):
            p = val_probs[name]["next_activity"].loc[sub.index.intersection(val_probs[name]["next_activity"].index)]
            m = compute_metrics(sub.loc[p.index, "next_activity"], p, classes, train_df=train,
                                target="next_activity", eval_df=sub)
            print(f"{name}: f1={m['f1']:.4f} precision={m['precision']:.4f} recall={m['recall']:.4f} "
                  f"auroc={m['auroc']:.4f} brier={m['brier']:.4f} log_loss={m['log_loss']:.4f}")
            print(per_class_metrics(sub.loc[p.index, "next_activity"], p, classes).round(4).to_string())

    total_in = sum(u.get("input_tokens", 0) for u in usages.values())
    total_cost = sum(u.get("usd_cost", 0.0) or 0 for u in usages.values())
    print(f"\nView 4 Jev runs: input_tokens={total_in:,} usd_cost=${total_cost:.4f}")
    for c, u in usages.items(): print(f"  {c}: {u}")

    record_experiment(LEDGER_PATH, {
        "iteration": 8, "split": "val", "panel_n": len(val_panel), "seed": 42,
        "snapshot": df.attrs.get("snapshot"), "cal_panel_n": len(cal_train), "cal_recent_days": 75,
        "views": {"v1": "state_knn10_clean+decomposed_questions (iter6b/iter6a caches)",
                  "v2": "state_focused_narrative 14-day+decomposed_questions (iter6b caches)",
                  "v3": "state_view3_rich+view3_questions (iter7a caches)",
                  "v4": "state_v4_otherfeed_pace+decomposed_questions (iter8b caches)"},
        "hierarchical": {"Cs": list(CS), "lams": list(LAMS), "folds": 5, "grouping": "baby-day"},
        "n_jev_only_cols": {"2v": int(len(cal_2v.columns)), "3v": int(len(cal_3v.columns)),
                            "v4": int(len(cal_v4.columns)), "4v": int(len(cal_4v.columns))},
        "results": results, "oof_info": oof_info, "best_iter8_jev_model": best,
        "jev_usage": usages, "view4_input_tokens": int(total_in), "view4_usd_cost": float(total_cost),
    })
    print(f"\nledger: {LEDGER_PATH} ({len(load_ledger(LEDGER_PATH))} records)")


if __name__ == "__main__":
    main()
