"""Train-only Jev calibration & decision-head fine-tuning (zero val/test leakage)."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import baby_ml.hillclimb as hillclimb
from baby_ml.hillclimb import CACHE_DIR
from baby_ml.hillclimb_decomposed import (
    _KNN_FEATURE_WEIGHTS,
    _ONGOING_ONLY,
    _knn_summary,
    extract_jev_feature_row,
)
from baby_ml.hillclimb_priors import _format_neighbor, _ns

_NS_PER_MIN = 60e9
_EPS = 1e-4


def _mask_impossible(probs: pd.DataFrame, state_series, target) -> pd.DataFrame:
    if state_series is None or target not in (None, "next_activity"):
        return probs
    out = probs.copy()
    states = pd.Series(state_series, index=probs.index).astype(str)
    if "nap" in out.columns:
        out.loc[states == "sleep", "nap"] = 0.0
    if "breastfeed" in out.columns:
        out.loc[states == "breastfeed", "breastfeed"] = 0.0
    return out


def _renormalise(probs: pd.DataFrame) -> pd.DataFrame:
    totals = probs.sum(axis=1)
    return probs.div(totals.where(totals > 0, 1.0), axis=0)


def select_train_calibration_panel(df, n=2000, recent_days=75, seed=42):
    pool = df[(df["split"] == "train") & df["next_activity"].notna()].copy()
    if pool.empty:
        return pool.sort_index()
    max_time = pool.groupby("baby_id")["prediction_time"].max()
    pool = pool[pool["prediction_time"] >= pool["baby_id"].map(max_time - pd.Timedelta(days=recent_days))]
    if len(pool) <= n:
        out = pool.sort_index()
    else:
        groups: dict[tuple[Any, Any], list] = {}
        for idx, (baby, day) in zip(pool.index, zip(pool["baby_id"], pool["prediction_time"].dt.normalize())):
            groups.setdefault((baby, day), []).append(idx)
        keys = sorted(groups, key=lambda k: (str(k[0]), str(k[1])))
        sizes = np.array([len(groups[k]) for k in keys], dtype=float)
        quotas = n * sizes / sizes.sum()
        counts = np.floor(quotas).astype(int)
        rem = n - counts.sum()
        if rem:
            for j in np.argsort(-(quotas - counts), kind="stable")[:rem]:
                counts[j] += 1
        rng = np.random.default_rng(seed)
        chosen = []
        for key, count in zip(keys, counts, strict=True):
            if count > 0:
                chosen.extend(groups[key][i] for i in rng.choice(len(groups[key]), size=min(count, len(groups[key])), replace=False))
        out = pool.loc[chosen].sort_index()
    assert (out["split"] == "train").all()
    return out


def retrieve_knn_causal_trailing(query_df, train_df, k=10, window_days=60):
    if "split" in train_df.columns and train_df["split"].isin(["val", "test"]).any():
        raise ValueError("Refusing to retrieve KNN examples from val/test rows.")
    empty = {idx: {"lines": [], "summary": ""} for idx in query_df.index}
    if query_df.empty or train_df.empty:
        return empty
    labelled = train_df[train_df["next_activity"].notna()].copy()
    if labelled.empty:
        return empty
    max_time = labelled.groupby("baby_id")["prediction_time"].max()
    stats = {}
    for col, _w in _KNN_FEATURE_WEIGHTS:
        v = pd.to_numeric(labelled[col], errors="coerce") if col in labelled else pd.Series(dtype=float)
        med = float(v.median()) if len(v) and v.notna().any() else 0.0
        stats[col] = (float(v.mean()) if len(v) and v.notna().any() else med,
                      float(v.std()) if len(v) and v.notna().any() and v.std() > 0 else 1.0, med)

    def standardise(frame):
        return np.column_stack([
            (pd.to_numeric(frame[col], errors="coerce").fillna(stats[col][2]).to_numpy(dtype=float) - stats[col][0]) / stats[col][1]
            if col in frame else np.full(len(frame), stats[col][2]) for col, _w in _KNN_FEATURE_WEIGHTS
        ])

    cand_X, cand_times = standardise(labelled), _ns(pd.DatetimeIndex(labelled["prediction_time"]))
    cand_baby, cand_state = labelled["baby_id"].to_numpy(), labelled["state"].to_numpy()
    result = {}
    for idx, qrow in query_df.iterrows():
        q_time = int(pd.Timestamp(qrow["prediction_time"]).value)
        state = str(qrow.get("state", "between_events"))
        baby_max = max_time.get(qrow["baby_id"])
        if baby_max is not None and q_time <= pd.Timestamp(baby_max).value:
            lo, hi = q_time - int(window_days * 24 * 60 * _NS_PER_MIN), q_time - 2 * 60 * _NS_PER_MIN
            mask = (cand_baby == qrow["baby_id"]) & (cand_state == state) & (cand_times >= lo) & (cand_times <= hi)
            assert not mask.any() or (cand_times[mask] <= q_time - 2 * 60 * _NS_PER_MIN).all(), "future/self leakage"
        elif baby_max is not None:
            hi = int(pd.Timestamp(baby_max).value)
            mask = (cand_baby == qrow["baby_id"]) & (cand_state == state) & (cand_times >= hi - int(window_days * 24 * 60 * _NS_PER_MIN)) & (cand_times <= hi)
        else:
            result[idx] = {"lines": [], "summary": ""}; continue
        cand_idx = np.flatnonzero(mask)
        if len(cand_idx) == 0:
            result[idx] = {"lines": [], "summary": ""}; continue
        weights = np.array([0.0 if (col in _ONGOING_ONLY and state == "between_events") else w for col, w in _KNN_FEATURE_WEIGHTS])
        dists = np.sqrt((weights * (cand_X[cand_idx] - standardise(pd.DataFrame([qrow]))[0]) ** 2).sum(axis=1))
        chosen = []
        for pos in cand_idx[np.argsort(dists, kind="stable")]:
            if len(chosen) >= k: break
            if all(abs(int(cand_times[pos]) - int(cand_times[c])) >= 60 * _NS_PER_MIN for c in chosen):
                chosen.append(int(pos))
        neighbors = labelled.iloc[chosen]
        result[idx] = {"lines": [_format_neighbor(r) for _, r in neighbors.iterrows()],
                       "summary": _knn_summary(neighbors) if len(neighbors) else ""}
    return result


def jev_cache_to_feature_df(eval_df, state_fn, questions_fn, cache_name, model="jev-preview", prefix=""):
    path = CACHE_DIR / f"{cache_name}.parquet"
    by_key = {}
    if path.exists():
        cache = pd.read_parquet(path)
        for _, rec in cache.iterrows():
            if "cache_key" in cache.columns:
                by_key[rec["cache_key"]] = rec["answers"]
    rows = {}
    for idx, row in eval_df.iterrows():
        answers = by_key.get(hillclimb._cache_key(model, state_fn(row), questions_fn(row)))
        if answers is None: continue
        if isinstance(answers, str): answers = json.loads(answers)
        feats = extract_jev_feature_row(answers, row)
        for col in list(feats):
            if 0.0 <= feats[col] <= 1.0:  # probability-like: add logit transform
                p = np.clip(feats[col], _EPS, 1 - _EPS)
                feats[f"{col}__logit"] = float(np.log(p / (1 - p)))
        rows[idx] = feats
    out = pd.DataFrame.from_dict(rows, orient="index").reindex(eval_df.index).fillna(0.0)
    return out.add_prefix(prefix) if prefix else out


class TempPriorCalibrator:
    def fit(self, probs_df, y_true, classes):
        self.classes_ = list(classes)
        P = np.clip(probs_df[self.classes_].to_numpy(dtype=float), _EPS, 1.0)
        y_idx = pd.Series(y_true).map({c: i for i, c in enumerate(self.classes_)}).to_numpy()
        logP = np.log(P)
        def loss(params):
            temp, b = np.exp(params[0]), params[1:]
            z = logP / temp + b
            z -= z.max(axis=1, keepdims=True)
            e = np.exp(z); logp = z - np.log(e.sum(axis=1, keepdims=True))
            return -logp[np.arange(len(y_idx)), y_idx].mean() + 1e-3 * (params[0] ** 2 + np.sum(b ** 2))
        res = minimize(loss, np.zeros(len(self.classes_) + 1), method="L-BFGS-B")
        self.log_temp_, self.bias_ = float(res.x[0]), np.asarray(res.x[1:], dtype=float)
        return self

    def predict_proba(self, probs_df, state_series=None, target=None):
        P = np.clip(probs_df[self.classes_].to_numpy(dtype=float), _EPS, 1.0)
        z = np.log(P) / np.exp(self.log_temp_) + self.bias_
        z -= z.max(axis=1, keepdims=True); e = np.exp(z)
        out = pd.DataFrame(e / e.sum(axis=1, keepdims=True), index=probs_df.index, columns=self.classes_)
        return _renormalise(_mask_impossible(out, state_series, target))


class JevDecisionHead:
    def _prep(self, X_df, state_series=None):
        cols = [c for c in X_df.columns if c.startswith(("choice__", "noul__", "score__"))]
        out = X_df[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).copy()
        if state_series is not None:
            s = pd.Series(state_series, index=X_df.index).astype(str)
            out["is_sleep"] = (s == "sleep").astype(float); out["is_breastfeed"] = (s == "breastfeed").astype(float)
        else:
            if "is_sleep" in X_df.columns:
                out["is_sleep"] = pd.to_numeric(X_df["is_sleep"], errors="coerce").fillna(0.0)
            if "is_breastfeed" in X_df.columns:
                out["is_breastfeed"] = pd.to_numeric(X_df["is_breastfeed"], errors="coerce").fillna(0.0)
        return out.reindex(columns=self.feature_cols_, fill_value=0.0) if hasattr(self, "feature_cols_") else out

    def fit(self, X_df, y_true, groups, classes, Cs=(0.002, 0.005, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0), state_series=None):
        self.classes_ = list(classes)
        sorted_classes = sorted(self.classes_)
        sort_idx = [self.classes_.index(c) for c in sorted_classes]
        X = self._prep(X_df, state_series); self.feature_cols_ = list(X.columns)
        y = pd.Series(y_true).astype(str)
        best, best_loss, oof = None, np.inf, None
        for C in Cs:
            pred = np.zeros((len(X), len(self.classes_)))
            for tr, te in GroupKFold(5).split(X, y, groups):
                m = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=2000, C=C))])
                m.fit(X.iloc[tr], y.iloc[tr])
                pred[te] = m.predict_proba(X.iloc[te])[:, [list(m.classes_).index(c) for c in self.classes_]]
            loss = log_loss(y, pred[:, sort_idx], labels=sorted_classes)
            if loss < best_loss: best, best_loss, oof = C, loss, pred
        self.best_C_, self.oof_probs_ = best, pd.DataFrame(oof, index=X.index, columns=self.classes_)
        self.model_ = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=2000, C=best))])
        self.model_.fit(X, y); return self

    def predict_proba(self, X_df, state_series=None, target=None):
        pred = self.model_.predict_proba(self._prep(X_df, state_series))
        out = pd.DataFrame(pred[:, [list(self.model_.classes_).index(c) for c in self.classes_]], index=X_df.index, columns=self.classes_)
        return _renormalise(_mask_impossible(out, state_series, target))


def fit_f1_multipliers(y_true, oof_probs, classes):
    classes = list(classes); P = oof_probs[classes].to_numpy(dtype=float)
    y = pd.Series(y_true).astype(str).to_numpy()
    w = np.ones(len(classes))
    def score(w_): return f1_score(y, np.array(classes)[np.argmax(P * w_, axis=1)], labels=classes, average="macro", zero_division=0)
    for _ in range(3):
        for j in range(len(classes)):
            best_w, best_s = w[j], score(w)
            for cand in np.linspace(0.5, 2.5, 41):
                trial = w.copy(); trial[j] = cand
                if (s := score(trial)) > best_s: best_w, best_s = cand, s
            w[j] = best_w
    return w


def apply_multipliers(probs_df, classes, weights):
    return pd.Series(np.array(classes)[np.argmax(probs_df[list(classes)].to_numpy(dtype=float) * np.asarray(weights), axis=1)], index=probs_df.index)
