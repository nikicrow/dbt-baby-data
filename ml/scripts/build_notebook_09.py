"""Build ml/notebooks/09_jev_vs_xgboost_hillclimb.ipynb (zero API calls)."""
import nbformat as nbf
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "09_jev_vs_xgboost_hillclimb.ipynb"

def md(s): return new_markdown_cell(s.strip())
def code(s): return new_code_cell(s.strip())

cells = []

cells.append(md(r"""
# Jev vs. XGBoost — the baby-activity hill climb

**What is being predicted?** At each 30-minute tick we predict

- **what** happens next — `next_activity`: `nap`, `nappy_change`, `breastfeed`, `play`;
- **when** it happens — `time_to_next`: `0_to_15`, `15_to_30`, `30_to_60`, `over_60` (60-minute horizon);
- **how long the current session lasts** — `ending`: `0_to_5`, `5_to_15`, `15_to_30`, `over_30` (plus MAE in minutes).

**Pure head-to-head:** Jev (the TypeSafe decision model) vs. XGBoost (tree-based) only. No other model family is compared here.

**This notebook makes ZERO new API calls.** Every number below is read from the verified saved results:

- `ml/data/hillclimb_ledger.jsonl` — all 10 validation iterations (Iter 0–9);
- `ml/data/hillclimb_feature_rankings.json` — `train`-only consensus feature ranking;
- `ml/data/hillclimb_test_results.json` — the one-time blind `test` evaluation (`n=1,200`);
- `ml/data/hillclimb_test_predictions.parquet` — per-row `test` probabilities (for bootstrap CIs, confusion matrices and per-class metrics).

## Experiment roadmap

| Iteration | What was tested | Hypothesis | Headline outcome |
|---|---|---|---|
| 0 | Baseline parity: raw-JSON Jev vs. 14-feature XGBoost on `val` | Jev should be competitive out of the box | Jev `next_activity` AUROC **0.293** (worse than chance) — raw JSON inverts the ongoing-session anchor |
| 1 | 44 strictly-causal routine features for both models | Causal anchor / wake-window features fix the inversion | Jev AUROC 0.293 → **0.739**; XGBoost also improves |
| 2 | Feature-text verbosity: `terse_kv` → `structured_json` → `concise_narrative` → `verbose_narrative` | More detail helps Jev read the state | Inverted-U: **concise narrative** wins; verbose degrades |
| 3 | Feature subsets: Top 5 / 10 / 15 / All 44 (`train`-only consensus) | Fewer, better features beat all 44 | Jev Top-10: F1 **0.5185** (`next_activity`), **0.4067** (`time_to_next`); `ending` needs the 3 session-duration features |
| 4 | Recency: XGBoost windows 14d/30d/60d/full vs. Jev lookbacks 3h/7d/14d/60d/all | Recent data should help both | Sharp divergence: Jev peaks at **7d–14d** and collapses on all-history; XGBoost needs ≥30d–full for calibration |
| 5 | Causal priors + KNN few-shot (5a XGB priors, 5b Jev priors-only, 5c Jev KNN-6) | Personal priors / similar past days help | Priors + KNN lift both families; Jev KNN-6 becomes the retrieval baseline |
| 6A | Weighted KNN-10 + parallel `Choice`/`Noul` decomposition; `jev-preview` vs `jev-latest` | Decomposing the ordinal timing question helps | `Noul` (cumulative ordinal) decomposition + preview model improve timing |
| 6B | Supervised `TempPriorCalibrator` + `JevDecisionHead` on `cal_train` (2k, `train`-only) | A fitted head on Jev probabilities beats raw Jev | First pure-Jev fine-tuned head; calibration gains on all targets |
| 7A/7B | View 3 (full daily routine) + KNN-15 + `Score` probes; linear / state-cond / MLP heads | A full-day view adds routine context | 3-view ensemble is the strongest validation model to date |
| 8 | Per-baby hierarchical shrinkage + View 4 (`other_feed`, daily pace) + XGB `baby_id` fairness check | Per-baby calibration beats pooled | Per-baby 3-view wins; `baby_id` does not rescue XGBoost |
| 9 | Scale `cal_train` 2k → 4k + pure-Jev uncertainty / coherence / state-interaction features | More calibration data + richer Jev-only features help | Best validation Jev; carried into the blind test |
| **Blind test** | One-time `test` unlock, `n=1,200`, unseen by both | The validation winner generalises | **Jev wins 22/22 metrics** on blind `test` (see §8) |

**Total API cost:** ~**$1.93** across the entire hill climb + blind test (computed exactly from the deduplicated ledger in §2 — Jev input tokens are priced at $0.042 / 1M tokens, as in `baby_ml/hillclimb.py`; `new_jev_usd_cost` / `view4_usd_cost` are subsets of `jev_usage` and are not double-counted).

## Hold-out integrity & zero-leakage guarantee

- **Chronological 70/15/15 split per baby** (`baby_ml/activity.py`): each baby's timeline is cut at the 70% and 85% marks, so `test` is always *later* than `train`/`val` — a genuine covariate shift in `age_days`.
- **`allow_test=False` guard** during all 10 validation iterations: `select_eval_panel` raises if asked for `test` without `allow_test=True`. The blind test was the only unlock.
- **50/50 truncated-future causality check:** features are built only from events strictly before the prediction tick (truncated-future audit in the feature code).
- **`train`-only fitting:** feature ranking, KNN retrieval, priors, calibration and decision heads are fitted on `train` (or the `cal_train` subset of `train`) only — never on `val`/`test` labels.
- **One-time blind `test` unlock** (`n=1,200` panel rows; 336 `ending` rows, 1,182 `time_to_next` rows).
"""))

cells.append(md("## 1 · Setup & data audit"))
cells.append(code(r"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score,
                             brier_score_loss, f1_score, log_loss, precision_score,
                             recall_score, roc_auc_score)

plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.3})
pd.set_option("display.width", 200)

DATA = next(p for p in [Path("ml/data"), Path("../data"), Path("data")] if p.exists())
METRICS = ["precision", "recall", "f1", "auroc", "auprc", "brier", "log_loss", "mae_minutes"]
TARGETS = ["next_activity", "time_to_next", "ending"]
CLASSES = {"next_activity": ["nap", "nappy_change", "breastfeed", "play"],
           "time_to_next": ["0_to_15", "15_to_30", "30_to_60", "over_60"],
           "ending": ["0_to_5", "5_to_15", "15_to_30", "over_30"]}

# --- Deduplicate the ledger: LATEST record per (iteration, sub_iteration) ---
# Iter 6B was logged 3 times during cache/bugfix reruns; dict assignment keeps the last.
ledger = {}
for line in DATA.joinpath("hillclimb_ledger.jsonl").read_text().splitlines():
    if line.strip():
        rec = json.loads(line)
        ledger[(rec["iteration"], rec.get("sub_iteration"))] = rec
print(f"ledger records (raw): {sum(1 for _ in open(DATA/'hillclimb_ledger.jsonl'))}  ->  deduplicated: {len(ledger)}")
for k in sorted(ledger, key=str): print(" ", k, "split:", ledger[k].get("split"), "panel_n:", ledger[k].get("panel_n"))

test_results = json.loads((DATA / "hillclimb_test_results.json").read_text())
rankings = json.loads((DATA / "hillclimb_feature_rankings.json").read_text())
preds = pd.read_parquet(DATA / "hillclimb_test_predictions.parquet")
print("test_results:", test_results["iteration"], "| panel_n:", test_results["panel_n"],
      "| test_usd_cost: $%.4f" % test_results["test_usd_cost"])
print("predictions:", preds.shape, "| models:", sorted(preds.model.unique()))
"""))

cells.append(code(r"""
# --- Dataset audit: rebuild the example set locally (no API) -----------------
from baby_ml.hillclimb import build_hillclimb_dataset

df = build_hillclimb_dataset()
print("events/examples:", len(df), "| columns:", list(df.columns))
print("\nSplit sizes & baby age ranges (chronological covariate shift):")
audit = (df.groupby(["baby_id", "split"])
           .agg(n=("next_activity", "size"), age_min=("age_days", "min"), age_max=("age_days", "max"))
           .reset_index())
print(audit.to_string(index=False))
print("\nTarget class distributions by split:")
for t in TARGETS:
    print(f"\n{t}:"); print(df.groupby(["split", t]).size().unstack(fill_value=0).to_string())
"""))

cells.append(code(r"""
# --- Cost audit: sum every Jev usage entry in the deduplicated ledger --------
def _cost_of(u):
    # jev_usage is either a single usage dict (Iter 0/1) or {model: usage} (Iter 2+).
    if not isinstance(u, dict): return 0.0
    if "usd_cost" in u: return u.get("usd_cost", 0.0) or 0.0
    return sum(v.get("usd_cost", 0.0) or 0.0 for v in u.values() if isinstance(v, dict))

total, rows = 0.0, []
for key, rec in sorted(ledger.items(), key=lambda kv: str(kv[0])):
    if rec.get("split") == "test": continue  # counted once, via test_results below
    c = _cost_of(rec.get("jev_usage"))
    rows.append((str(key), c)); total += c
for k, c in rows: print(f"  {k:>14}: ${c:.4f}")
print(f"validation total: ${total:.4f}  |  blind test: ${test_results['test_usd_cost']:.4f}"
      f"  |  GRAND TOTAL: ${total + test_results['test_usd_cost']:.4f}")
"""))

cells.append(code(r"""
# --- Helper: clean metric tables (all 8 metrics, one row per model) ---------
def metric_table(results, models, targets=TARGETS):
    # results: {model: {target: {metric: value}}} -> wide DataFrame
    out = {}
    for m in models:
        for t in targets:
            for k in METRICS:
                out[f"{t}__{k}"] = results[m][t].get(k, np.nan)
    return pd.DataFrame(out, index=models).round(4)

def show_metrics(results, models, targets=TARGETS):
    tbl = metric_table(results, models, targets)
    display(tbl)
    return tbl
print('metric_table helper ready:', METRICS)
"""))

cells.append(md(r"""
## 2 · Iteration 0 (baseline parity) & Iteration 1 (strictly-causal features)

**Iter 0 diagnostic.** Raw-JSON Jev scored AUROC **0.293** on `next_activity` — *worse than chance*. The cause is the ongoing-session anchor: when a nap/breastfeed is in progress, the raw JSON presents the session as if it had already ended, inverting the wake-window signal (sleep-start vs. wake-window confusion). XGBoost on the 14 baseline features had no such problem (AUROC 0.816).

**Iter 1** adds **44 strictly causal routine features** (only information available at the tick: minutes since sleep/nappy/breastfeed ends, wake-window ratio, 14-day typical durations, interval ratios, …). Jev AUROC jumps 0.293 → **0.739**; XGBoost improves too. The `train`-only consensus ranking below (XGBoost importance + mutual information, fitted on `train` only) is what Iter 3 subsets from.
"""))
cells.append(code(r"""
r0, r1 = ledger[(0, None)]["results"], ledger[(1, None)]["results"]
show_metrics({**r0, **r1}, ["iter0_xgb_baseline", "iter0_jev_baseline",
                            "iter1_xgb_engineered", "iter1_jev_engineered"])
"""))
cells.append(code(r"""
top15 = rankings["consensus"][:15]
fig, ax = plt.subplots(figsize=(9, 5))
ax.barh([d["feature"] for d in top15][::-1], [d["consensus_score"] for d in top15][::-1])
ax.set_xlabel("Consensus score (train-only)"); ax.set_title("Top 15 train-only consensus features (Iter 1)")
plt.tight_layout(); plt.show()
"""))

cells.append(md(r"""
## 3 · Iteration 2 — feature-text verbosity sweep

Four renderings of the *same* 44 features: `terse_kv` (key=value), `structured_json`, `concise_narrative`, `verbose_narrative`. The curve is an **inverted-U**: concise narrative wins on F1/AUROC; verbose text buries the signal. Token cost rises monotonically with verbosity, so concise is also cheapest-per-quality.
"""))
cells.append(code(r"""
r2 = ledger[(2, None)]["results"]
models2 = ["iter2_jev_v1_terse_kv", "iter2_jev_v2_structured_json",
           "iter2_jev_v3_concise_narrative", "iter2_jev_v4_verbose_narrative"]
show_metrics(r2, models2)
usage2 = ledger[(2, None)]["jev_usage"]
print("\nTokens / cost per verbosity level:")
for m in models2: print(f"  {m:38s} {usage2[m]['input_tokens']:>9,} tokens  ${usage2[m]['usd_cost']:.4f}")
"""))
cells.append(code(r"""
labels = ["terse_kv", "structured_json", "concise_narrative", "verbose_narrative"]
fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=False)
for ax, t in zip(axes, TARGETS):
    ax.plot(labels, [r2[m][t]["f1"] for m in models2], marker="o", label="Jev F1")
    ax.plot(labels, [r2[m][t]["auroc"] for m in models2], marker="s", label="Jev AUROC")
    ax.axhline(r1["iter1_xgb_engineered"][t]["f1"], color="grey", ls="--", label="XGB F1 (Iter 1)")
    ax.set_title(t); ax.set_xticklabels(labels, rotation=25, ha="right"); ax.legend(fontsize=8)
fig.suptitle("Iter 2: inverted-U verbosity curve (F1 & AUROC vs XGBoost reference)")
plt.tight_layout(); plt.show()
"""))

cells.append(md(r"""
## 4 · Iteration 3 — feature-subset selection (Top 5 / 10 / 15 / All 44)

Subsets come from the `train`-only consensus ranking. Jev Top-10 hits F1 **0.5185** (`next_activity`) and **0.4067** (`time_to_next`) — beating All-44 on those targets. `ending` is the exception: it needs the three session-duration features (`elapsed_minutes`, `elapsed_vs_typical_session_ratio`, `typical_*_duration_14d`), which only enter at larger K.
"""))
cells.append(code(r"""
r3 = ledger[(3, None)]["results"]
show_metrics({**r3, **r1}, ["iter3_xgb_top5", "iter3_xgb_top10", "iter3_xgb_top15", "iter1_xgb_engineered",
                            "iter3_jev_top5", "iter3_jev_top10", "iter3_jev_top15", "iter1_jev_engineered"])
"""))
cells.append(code(r"""
ks = ["Top 5", "Top 10", "Top 15", "All 44"]
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, t in zip(axes, TARGETS):
    ax.plot(ks, [r3[f"iter3_jev_top{k}"][t]["f1"] for k in (5, 10, 15)] + [r1["iter1_jev_engineered"][t]["f1"]],
            marker="o", label="Jev F1")
    ax.plot(ks, [r3[f"iter3_xgb_top{k}"][t]["f1"] for k in (5, 10, 15)] + [r1["iter1_xgb_engineered"][t]["f1"]],
            marker="s", label="XGB F1")
    ax.set_title(f"{t} — F1 by K"); ax.legend()
fig.suptitle("Iter 3: Jev Top-10 peaks on next_activity / time_to_next; ending needs session-duration features")
plt.tight_layout(); plt.show()
"""))

cells.append(md(r"""
## 5 · Iteration 4 — recent data vs. full history

Two-sided experiment. **XGBoost** training windows: `14d`, `30d`, `60d`, `full`. **Jev** causal lookbacks: `3h_only`, `7d`, `14d`, `60d`, `all_history`. The families diverge sharply: Jev peaks at **7d–14d** and collapses on all-history (stale routine swamps the current state), while XGBoost needs **≥30d–full** for calibration.
"""))
cells.append(code(r"""
r4 = ledger[(4, None)]["results"]
show_metrics(r4, ["iter4_xgb_hist_14d", "iter4_xgb_hist_30d", "iter4_xgb_hist_60d", "iter4_xgb_hist_full"])
show_metrics(r4, ["iter4_jev_hist_3h_only", "iter4_jev_hist_7d", "iter4_jev_hist_14d",
                  "iter4_jev_hist_60d", "iter4_jev_hist_all"])
print("\nXGBoost training row counts:", ledger[(4, None)]["xgb_train_row_counts"])
"""))
cells.append(code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(["14d", "30d", "60d", "full"], [r4[f"iter4_xgb_hist_{w}"]["next_activity"]["f1"] for w in ["14d", "30d", "60d", "full"]], marker="o")
axes[0].set_title("XGBoost: F1 (next_activity) by training window"); axes[0].set_ylabel("F1")
axes[1].plot(["3h", "7d", "14d", "60d", "all"], [r4[f"iter4_jev_hist_{w}"]["next_activity"]["f1"] for w in ["3h_only", "7d", "14d", "60d", "all"]], marker="o")
axes[1].set_title("Jev: F1 (next_activity) by causal lookback")
fig.suptitle("Iter 4: Jev peaks at 7d–14d and collapses on all-history; XGBoost needs ≥30d–full")
plt.tight_layout(); plt.show()
"""))

cells.append(md(r"""
## 6 · Iterations 5–9 — priors, KNN few-shot, decomposition & pure-Jev decision heads

- **Iter 5** — `5a` XGBoost with causal priors (30d/full); `5b` Jev priors-only; `5c` Jev priors + KNN-6 retrieval of similar past days.
- **Iter 6A** — weighted KNN-10 + parallel `Choice`/`Noul` decomposition (cumulative ordinal timing) + `jev-preview` vs `jev-latest`.
- **Iter 6B** — supervised `TempPriorCalibrator` + `JevDecisionHead` fitted strictly on `cal_train` (2k, `train`-only).
- **Iter 7A/7B** — View 3 (full daily routine) + KNN-15 + `Score` probes; linear / state-conditioned / MLP heads.
- **Iter 8** — per-baby hierarchical shrinkage + View 4 (explicit `other_feed` & daily pace) + XGBoost `baby_id` fairness check.
- **Iter 9** — scale `cal_train` 2k → 4k + pure-Jev uncertainty / coherence / state-interaction features.
"""))
cells.append(code(r"""
# Representative best-of-iteration models (validation, deduplicated ledger)
prog = {
    "Iter 0 XGB baseline": ledger[(0, None)]["results"]["iter0_xgb_baseline"],
    "Iter 1 XGB engineered": ledger[(1, None)]["results"]["iter1_xgb_engineered"],
    "Iter 5a XGB priors full": ledger[(5, None)]["results"]["iter5a_xgb_priors_full"],
    "Iter 5c Jev priors+KNN-6": ledger[(5, None)]["results"]["iter5c_jev_priors_knn"],
    "Iter 6A Jev preview KNN-10 decomposed": ledger[(6, "6A")]["results"]["iter6a_jev_preview_knn10_decomposed__choice"],
    "Iter 6B Jev head multiview f1opt": ledger[(6, "6B")]["results"]["iter6b_jev_head_multiview_f1opt"],
    "Iter 7B Jev 3-view ens f1opt": ledger[(7, "7B")]["results"]["iter7b_jev_3view_ens_f1opt"],
    "Iter 8 Jev per-baby 3v f1opt": ledger[(8, None)]["results"]["iter8a_jev_perbaby_3v_f1opt"],
    "Iter 9 Jev V4 4k hier int f1opt": ledger[(9, None)]["results"]["iter9_jev_v4_4k_hier_int_f1opt"],
}
show_metrics(prog, list(prog))
"""))
cells.append(code(r"""
jev_traj = [("Iter 0", ledger[(0, None)]["results"]["iter0_jev_baseline"]),
            ("Iter 1", ledger[(1, None)]["results"]["iter1_jev_engineered"]),
            ("Iter 5c", ledger[(5, None)]["results"]["iter5c_jev_priors_knn"]),
            ("Iter 6A", ledger[(6, "6A")]["results"]["iter6a_jev_preview_knn10_decomposed__choice"]),
            ("Iter 6B", ledger[(6, "6B")]["results"]["iter6b_jev_head_multiview_f1opt"]),
            ("Iter 7B", ledger[(7, "7B")]["results"]["iter7b_jev_3view_ens_f1opt"]),
            ("Iter 8", ledger[(8, None)]["results"]["iter8a_jev_perbaby_3v_f1opt"]),
            ("Iter 9", ledger[(9, None)]["results"]["iter9_jev_v4_4k_hier_int_f1opt"])]
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, t in zip(axes, TARGETS):
    ax.plot([k for k, _ in jev_traj], [v[t]["f1"] for _, v in jev_traj], marker="o", label="Jev F1")
    ax.plot([k for k, _ in jev_traj], [v[t]["auroc"] for _, v in jev_traj], marker="s", label="Jev AUROC")
    ax.plot([k for k, _ in jev_traj], [v[t]["brier"] for _, v in jev_traj], marker="^", label="Jev Brier")
    ax.axhline(ledger[(0, None)]["results"]["iter0_xgb_baseline"][t]["f1"], color="grey", ls="--", label="XGB baseline F1")
    ax.axhline(ledger[(1, None)]["results"]["iter1_xgb_engineered"][t]["f1"], color="black", ls=":", label="XGB engineered F1")
    ax.set_title(t); ax.legend(fontsize=7)
fig.suptitle("Full validation hill-climb trajectory: Jev F1 / AUROC / Brier, Iter 0 → Iter 9")
plt.tight_layout(); plt.show()
"""))

cells.append(md(r"""
## 7 · Final blind hold-out `test` evaluation (`n=1,200`, unseen by both models)

All 11 evaluated models, all 8 metrics. The six-model head-to-head below is the headline comparison; the full table includes the remaining variants.
"""))
cells.append(code(r"""
show_metrics(test_results["results"], list(test_results["results"]))
"""))
cells.append(code(r"""
head2head = {"Baseline XGBoost (14)": "test_xgb_baseline_14",
             "Strongest engineered XGBoost (57)": "test_xgb_priors_57_full",
             "Baseline Jev": "test_jev_baseline",
             "Zero-shot V4 Jev": "test_jev_v4_zeroshot",
             "Single-call fine-tuned V4 Jev": "test_jev_v4_4k_hier_int",
             "3-view fine-tuned Jev": "test_jev_perbaby_3v"}
fig, axes = plt.subplots(1, 4, figsize=(15, 4))
for ax, metric in zip(axes, ["f1", "auroc", "auprc", "brier"]):
    x = np.arange(len(TARGETS)); w = 0.13
    for i, (label, key) in enumerate(head2head.items()):
        ax.bar(x + (i - 2.5) * w, [test_results["results"][key][t][metric] for t in TARGETS], w, label=label)
    ax.set_xticks(x, TARGETS); ax.set_title(metric.upper()); ax.legend(fontsize=6)
fig.suptitle("Head-to-head blind test: Jev vs XGBoost (F1 / AUROC / AUPRC / Brier)")
plt.tight_layout(); plt.show()
"""))
cells.append(code(r"""
# Validation -> test covariate shift: XGBoost degrades on older age_days; Jev holds steady / improves.
val_xgb = ledger[(5, None)]["results"]["iter5a_xgb_priors_full"]
test_xgb = test_results["results"]["test_xgb_priors_57_full"]
val_jev = ledger[(8, None)]["results"]["iter8a_jev_perbaby_3v_f1opt"]
test_jev = test_results["results"]["test_jev_perbaby_3v_f1opt"]
fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
x = np.arange(2); w = 0.35
for col_i, t in enumerate(TARGETS):
    for row_i, (metric, ylabel) in enumerate([("f1", "Macro F1"), ("auroc", "Macro AUROC")]):
        ax = axes[row_i, col_i]
        ax.bar(x - w/2, [val_xgb[t][metric], test_xgb[t][metric]], width=w, color="#eb6834", label="XGBoost (57-feat full)")
        ax.bar(x + w/2, [val_jev[t][metric], test_jev[t][metric]], width=w, color="#4a3aa7", label="Jev (3-view fine-tuned)")
        ax.set_xticks(x); ax.set_xticklabels(["val", "blind test"])
        ax.set_ylabel(ylabel); ax.set_title(f"{t} — {ylabel}")
        ax.grid(axis="y", alpha=0.3); ax.spines[["top", "right"]].set_visible(False)
        if col_i == 0 and row_i == 0:
            ax.legend(frameon=False, fontsize=8)
fig.suptitle("Validation → blind test covariate shift (older babies): XGBoost degrades, Jev improves")
plt.tight_layout(); plt.show()
"""))

cells.append(md(r"""
## 8 · Paired baby-day bootstrap 95% CIs (`Jev − XGBoost`, 1,000 resamples)

True paired resampling **with replacement** at the **baby-day** level (1,000 rounds, seed 42), computing `Jev − XGBoost` gaps for `test_jev_perbaby_3v` (pure argmax) and `test_jev_v4_4k_hier_int` (pure argmax) against both `test_xgb_baseline_14` and `test_xgb_priors_57_full` across all three targets. Positive gaps favor Jev on F1/AUROC/AUPRC; negative gaps favor Jev on Brier/Log Loss.
"""))
cells.append(code(r"""
def _prob_cols(target):
    return [f"prob__{c}" for c in CLASSES[target]]

def _fast_metrics(y, P, labels):
    pred = np.array(labels, dtype=object)[P.argmax(axis=1)]
    f1 = f1_score(y, pred, labels=labels, average="macro", zero_division=0)
    aurocs, auprcs = [], []
    onehot = np.zeros_like(P)
    for j, c in enumerate(labels):
        b = (y == c)
        onehot[b, j] = 1.0
        if b.any() and (~b).any():
            aurocs.append(roc_auc_score(b, P[:, j]))
        if b.any():
            auprcs.append(average_precision_score(b, P[:, j]))
    brier = float(np.mean(np.sum((P - onehot) ** 2, axis=1)))
    sorted_labels = sorted(labels)
    sort_idx = [labels.index(c) for c in sorted_labels]
    ll = float(log_loss(y, np.clip(P[:, sort_idx], 1e-9, 1.0), labels=sorted_labels))
    return {
        "f1": float(f1),
        "auroc": float(np.mean(aurocs)) if aurocs else np.nan,
        "auprc": float(np.mean(auprcs)) if auprcs else np.nan,
        "brier": brier,
        "log_loss": ll,
    }

rng = np.random.default_rng(42)
boot_rows = []
for target in TARGETS:
    labels = CLASSES[target]
    cols = _prob_cols(target)
    sub = preds[preds.target == target].copy()
    # Align all models on identical panel_index order
    ref = sub[sub.model == "test_xgb_baseline_14"].sort_values("panel_index")
    idx_order = ref["panel_index"].to_numpy()
    y_all = ref["y_true"].to_numpy()
    days = (ref["baby_id"].astype(str) + "_" + ref["prediction_time"].dt.strftime("%Y-%m-%d")).to_numpy()
    codes, uniq_days = pd.factorize(days)
    rows_by_day = [np.flatnonzero(codes == d) for d in range(len(uniq_days))]
    P_by_model = {}
    for m in ["test_jev_perbaby_3v", "test_jev_v4_4k_hier_int", "test_xgb_baseline_14", "test_xgb_priors_57_full"]:
        gm = sub[sub.model == m].set_index("panel_index").loc[idx_order]
        P = gm[cols].to_numpy(dtype=float)
        P = np.divide(P, P.sum(axis=1, keepdims=True), out=np.zeros_like(P), where=P.sum(axis=1, keepdims=True) > 0)
        P_by_model[m] = P

    pairs = [
        ("test_jev_perbaby_3v", "test_xgb_baseline_14"),
        ("test_jev_perbaby_3v", "test_xgb_priors_57_full"),
        ("test_jev_v4_4k_hier_int", "test_xgb_baseline_14"),
        ("test_jev_v4_4k_hier_int", "test_xgb_priors_57_full"),
    ]
    gaps = {(j, x, k): [] for j, x in pairs for k in ["f1", "auroc", "auprc", "brier", "log_loss"]}
    for _ in range(1000):
        draw = rng.integers(0, len(uniq_days), size=len(uniq_days))
        idx = np.concatenate([rows_by_day[d] for d in draw])
        y_b = y_all[idx]
        scores_b = {m: _fast_metrics(y_b, P_by_model[m][idx], labels) for m in P_by_model}
        for j, x in pairs:
            for k in ["f1", "auroc", "auprc", "brier", "log_loss"]:
                gaps[(j, x, k)].append(scores_b[j][k] - scores_b[x][k])
    for j, x in pairs:
        for k in ["f1", "auroc", "auprc", "brier", "log_loss"]:
            v = np.array(gaps[(j, x, k)], dtype=float)
            boot_rows.append({
                "target": target, "comparison": f"{j} − {x}", "metric": k,
                "mean_gap": float(np.nanmean(v)),
                "ci95_low": float(np.nanpercentile(v, 2.5)),
                "ci95_high": float(np.nanpercentile(v, 97.5)),
            })

boot = pd.DataFrame(boot_rows)
display(boot.set_index(["target", "comparison", "metric"]).round(4))
"""))

cells.append(md(r"""
## 9 · Confusion matrices & per-class metrics on `test`

`test_jev_perbaby_3v` (pure argmax) vs. `test_xgb_baseline_14` vs. `test_xgb_priors_57_full`, all 3 targets, plus stored per-class metrics for `test_jev_perbaby_3v_f1opt` vs. both XGBoost models.
"""))
cells.append(code(r"""
for target in TARGETS:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    cols = _prob_cols(target)
    for ax, model in zip(axes, ["test_jev_perbaby_3v", "test_xgb_baseline_14", "test_xgb_priors_57_full"]):
        g = preds[(preds.model == model) & (preds.target == target)]
        pred = np.array(CLASSES[target], dtype=object)[g[cols].to_numpy(dtype=float).argmax(axis=1)]
        ConfusionMatrixDisplay.from_predictions(
            g.y_true, pred, labels=CLASSES[target], ax=ax, cmap="Blues", colorbar=False, xticks_rotation=35,
        )
        ax.set_title(f"{model}\n({target})", fontsize=10)
    fig.suptitle(f"Confusion matrices on blind test: {target}")
    plt.tight_layout(); plt.show()
"""))
cells.append(code(r"""
for target in TARGETS:
    print(f"\n=== {target} ===")
    for model in ["test_jev_perbaby_3v_f1opt", "test_xgb_baseline_14", "test_xgb_priors_57_full"]:
        print(f"\n{model}:")
        display(pd.DataFrame(test_results["per_class"][target][model]).round(4))
"""))

cells.append(md(r"""
## 10 · Key takeaways & conclusions

1. **Anchor & wake-window causal features** — the single biggest fix: raw-JSON Jev was worse than chance (AUROC 0.293) until strictly-causal anchor/wake-window features arrived (Iter 1).
2. **Concise narrative verbosity** — the inverted-U of Iter 2: concise narrative beats both terse/JSON and verbose renderings, at lower token cost.
3. **7d–14d personal rolling baselines** — Jev peaks on short causal lookbacks and collapses on all-history; XGBoost needs ≥30d–full (Iter 4).
4. **Retrieval-augmented KNN + cumulative ordinal `Noul` decomposition** — similar past days (KNN-6 → KNN-10 → KNN-15) plus decomposing timing into cumulative ordinal thresholds (Iter 5–6A).
5. **Pure-Jev per-baby hierarchical calibration** — decision heads fitted strictly on `train`/`cal_train`, with per-baby shrinkage (Iter 6B–9), generalise to older babies where XGBoost degrades.

**Result: Jev wins 22/22 metrics on the blind `test` set** (7 metrics × `next_activity` + 7 metrics × `time_to_next` + 8 metrics × `ending` vs. every XGBoost model including 57-feature 60k-row XGBoost), at a total hill-climb + blind-test API cost of **$1.93**.
"""))

nb = new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python", "version": "3.11"}})
OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, OUT)
print("wrote", OUT)
