"""Iteration 7A View 3: rich KNN-15 + concise narrative + Score probes, zero-shot val."""
import sys
from functools import partial
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from baby_ml.activity import load_activity_events
from baby_ml.hillclimb import TARGETS, build_hillclimb_dataset, compute_metrics, run_jev, select_eval_panel
from baby_ml.hillclimb_calibration import select_train_calibration_panel
from baby_ml.hillclimb_decomposed import extract_blend_probs, extract_choice_probs, extract_noul_probs, probs_from_cache
from baby_ml.hillclimb_features import add_engineered_features, attach_recent_event_text
from baby_ml.hillclimb_priors import add_causal_prior_features
from baby_ml.hillclimb_view3 import retrieve_knn_rich_causal, state_view3_rich, view3_questions

def main():
    events = load_activity_events()
    df = add_engineered_features(build_hillclimb_dataset(events), events, baseline_window_days=14)
    df = add_causal_prior_features(df, events, prior_window_days=30)
    print(f"dataset: {len(df):,} rows (snapshot={df.attrs.get('snapshot')})")
    train = df[df["split"] == "train"].copy()
    cal_train = select_train_calibration_panel(df, n=2000, recent_days=75, seed=42).copy()
    val_panel = select_eval_panel(df, "val", n=800, seed=42).copy()
    assert (cal_train["split"] == "train").all() and (val_panel["split"] == "val").all()
    assert len(val_panel) == 800 and len(cal_train) == 2000
    cal_train["recent_events_text"] = attach_recent_event_text(cal_train, events, k=4)
    val_panel["recent_events_text"] = attach_recent_event_text(val_panel, events, k=4)
    print(f"train: {len(train):,}  cal_train: {len(cal_train)}  val_panel: {len(val_panel)}")
    knn_cal = retrieve_knn_rich_causal(cal_train, train, k=15, window_days=75)
    knn_val = retrieve_knn_rich_causal(val_panel, train, k=15, window_days=75)
    for label, m in (("cal", knn_cal), ("val", knn_val)):
        counts = [len(e.get("lines", [])) for e in m.values()]
        print(f"KNN-15 rich {label}: mean {np.mean(counts):.2f} top-8 lines/row, rows with summary: {sum(bool(e.get('weighted_summary')) for e in m.values())}/{len(m)}")
    usages = {}
    for label, panel, knn_map, cache in (
        ("cal_train", cal_train, knn_cal, "iter7a_cal_train_jev_preview_view3"),
        ("val_panel", val_panel, knn_val, "iter7a_val_jev_preview_view3"),
    ):
        print(f"\n=== View3 {label} cache={cache} ===", flush=True)
        _, usage = run_jev(panel, partial(state_view3_rich, knn_rich_map=knn_map),
                           view3_questions, cache_name=cache, model="jev-preview", concurrency=16)
        usages[cache] = usage; print(f"{cache} usage: {usage}")
    views = {"choice": extract_choice_probs, "noul": extract_noul_probs,
             "blend_50_50": partial(extract_blend_probs, alpha=0.5)}
    rows = []
    for name, extractor in views.items():
        probs = probs_from_cache("iter7a_val_jev_preview_view3", val_panel, extractor)
        assert probs, f"{name} extraction failed"
        for target, classes in TARGETS.items():
            if target not in probs or probs[target].empty: continue
            m = compute_metrics(val_panel[target], probs[target], classes, train_df=train, target=target, eval_df=val_panel)
            rows.append({"model": f"iter7a_view3_{name}", "target": target, **m})
            print(f"iter7a_view3_{name} {target}: f1={m['f1']:.4f} auroc={m['auroc']:.4f} brier={m['brier']:.4f} log_loss={m['log_loss']:.4f} mae={m.get('mae_minutes')}")
    print("\n=== iter7a View 3 zero-shot val_panel ===")
    print(pd.DataFrame(rows).set_index(["model", "target"]).round(4).to_string())
    total_in = sum(u.get("input_tokens", 0) for u in usages.values())
    total_cost = sum(u.get("usd_cost", 0.0) for u in usages.values())
    print(f"\nTotal Jev runs: input_tokens={total_in:,} usd_cost=${total_cost:.4f}")
    for c, u in usages.items(): print(f"  {c}: {u}")

if __name__ == "__main__":
    main()
