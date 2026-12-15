"""Fine-tune the in-context stage of the pinned TabICL classifier on dev data."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from baby_ml.data import SNAPSHOT_DIR, SNAPSHOT_PREFIX, load_training_set, pull_snapshot
from baby_ml.evaluation import Predictions, bootstrap_by_day, metrics_table
from baby_ml.features import FeatureSpec
from baby_ml.settings import DatabaseSettings
from baby_ml.tabicl import CHECKPOINT, LABELS, REVISION, download_model


def training_pools(df):
    """Reserve the latest 10% of training days per baby for checkpoint selection."""
    train = df.loc[df.split_forward_time.eq("train")]
    first_validation_day = (
        df.loc[df.split_forward_time.eq("val")].groupby("baby_id").calendar_date.min()
    )
    train = train.loc[train.calendar_date < train.baby_id.map(first_validation_day) - pd.Timedelta(days=1)]
    dates = train[["baby_id", "calendar_date"]].drop_duplicates().sort_values("calendar_date")
    by_baby = dates.groupby("baby_id")["calendar_date"]
    cutoffs = by_baby.quantile(0.90, interpolation="higher")
    cutoff = train.baby_id.map(cutoffs)
    # A whole-day gap keeps labels looking up to 60 minutes ahead from
    # crossing the boundary, including on Sydney daylight-saving transitions.
    return train.loc[train.calendar_date < cutoff - pd.Timedelta(days=1)], train.loc[
        train.calendar_date >= cutoff
    ]


def probabilities(model, features):
    return np.concatenate([
        model.predict_proba(features.iloc[start:start + 1024].copy())[:, 1]
        for start in range(0, len(features), 1024)
    ])


def run(df, label, split, output, *, context_rows, selection_rows, steps, seed, device):
    import torch
    from tabicl import TabICLClassifier
    from tabicl._sklearn.preprocessing import EnsembleGenerator, TransformToNumerical

    torch.manual_seed(seed)
    pool, selection_pool = training_pools(df)
    context = pool.sample(n=min(context_rows, len(pool)), random_state=seed)
    selection = selection_pool.sample(n=min(selection_rows, len(selection_pool)), random_state=seed)
    query = df.loc[df.split_forward_time.eq(split)]
    features = FeatureSpec().feature_columns(df)
    for rows in (context, selection, query):
        if rows[label].isna().any() or set(rows[label].unique()) != {0, 1}:
            raise ValueError(f"Expected both classes and no missing targets for {label}.")

    estimator = TabICLClassifier(
        model_path=download_model(), checkpoint_version=CHECKPOINT,
        allow_auto_download=False, n_estimators=1, norm_methods=["none"],
        class_shuffle_method="none", use_amp=False, n_jobs=torch.get_num_threads(),
        random_state=seed, device=device,
    ).fit(context[features], context[label].astype(int))
    model = estimator.model_
    baseline = probabilities(estimator, query[features])
    y_selection = selection[label].to_numpy(dtype=int)
    best_loss = log_loss(y_selection, probabilities(estimator, selection[features]))
    initial_loss = best_loss
    best_step = 0
    model.requires_grad_(False)
    model.icl_predictor.requires_grad_(True)
    optimizer = torch.optim.AdamW(model.icl_predictor.parameters(), lr=1e-5)
    best_state = {key: value.detach().cpu().clone()
                  for key, value in model.icl_predictor.state_dict().items()}
    print(f"{label} | {len(context)} context rows | initial selection log loss {best_loss:.5f}", flush=True)

    day_codes = pool.groupby(["baby_id", "calendar_date"]).ngroup()
    days = day_codes.unique()
    rng = np.random.default_rng(seed)
    for step in range(1, steps + 1):
        query_days = rng.choice(days, size=max(1, len(days) // 5), replace=False)
        query_mask = day_codes.isin(query_days)
        episode_context = pool.loc[~query_mask].sample(n=256, random_state=seed + step)
        episode_query = pool.loc[query_mask].sample(n=128, random_state=seed + step)
        y_context = episode_context[label].to_numpy(dtype=int)
        y_query = episode_query[label].to_numpy(dtype=int)
        if len(episode_query) == 0 or len(np.unique(y_context)) != 2:
            raise ValueError(f"Could not form a binary training episode for {label}.")
        encoder = TransformToNumerical().fit(episode_context[features])
        ensemble = EnsembleGenerator(
            classification=True, n_estimators=1, norm_methods=["none"],
            class_shuffle_method="none", random_state=seed + step,
        ).fit(encoder.transform(episode_context[features]), y_context)
        x_batch, y_batch = ensemble.transform(encoder.transform(episode_query[features]))["none"]
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(torch.as_tensor(x_batch, dtype=torch.float32, device=device),
                       torch.as_tensor(y_batch, dtype=torch.float32, device=device))
        loss = torch.nn.functional.cross_entropy(
            logits[0, :, :2], torch.tensor(y_query, device=device)
        )
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite training loss at step {step}.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.icl_predictor.parameters(), 1.0)
        optimizer.step()
        model.eval()
        score = log_loss(y_selection, probabilities(estimator, selection[features]))
        print(f"  step {step:2} | training loss {loss.item():.5f} | selection log loss {score:.5f}", flush=True)
        if score < best_loss:
            best_loss, best_step = score, step
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.icl_predictor.state_dict().items()}

    model.icl_predictor.load_state_dict(best_state)
    tuned = probabilities(estimator, query[features]) if best_step else baseline
    torch.save({
        "config": estimator.model_config_,
        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
    }, output / f"{label}.ckpt")
    pd.DataFrame({"prediction_id": query.prediction_id, "tabicl_frozen": baseline,
                  "tabicl_finetuned": tuned}).to_parquet(output / f"{label}.parquet", index=False)
    details = dict(checkpoint_revision=REVISION, snapshot=df.attrs["snapshot"], feature_columns=features,
                   context_ids=context.prediction_id.tolist(), selection_ids=selection.prediction_id.tolist(),
                   initial_log_loss=initial_loss, selected_log_loss=best_loss, selected_step=best_step)
    (output / f"{label}.json").write_text(json.dumps(details, indent=2))
    print(f"{label} | selected step {best_step}", flush=True)
    return [
        Predictions(name=name, label=label, split=split, y_true=query[label].to_numpy(), p=scores)
        for name, scores in (("tabicl_frozen", baseline), ("tabicl_finetuned", tuned))
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--snapshot", type=Path)
    inputs.add_argument("--refresh-dev", action="store_true")
    parser.add_argument("--label", choices=LABELS)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--context-rows", type=int, default=768)
    parser.add_argument("--selection-rows", type=int, default=256)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    if min(args.context_rows, args.selection_rows, args.steps, args.threads) < 1:
        parser.error("Row counts, steps and threads must be positive.")

    import torch

    torch.set_num_threads(args.threads)
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("PyTorch cannot access MPS in this session. Use --device cpu.")

    dev_dir = SNAPSHOT_DIR / "dev"
    snapshot = args.snapshot
    if args.refresh_dev:
        snapshot = pull_snapshot(DatabaseSettings.local_dev(), directory=dev_dir)
    if snapshot is None:
        snapshot = max(dev_dir.glob(f"{SNAPSHOT_PREFIX}*.parquet"), default=None)
    if snapshot is None:
        parser.error("No dev snapshot. Pass --snapshot or use --refresh-dev.")

    df = load_training_set(path=snapshot)
    output = dev_dir / "tabicl_finetune" / datetime.now().strftime("%Y%m%dT%H%M%S%f")
    output.mkdir(parents=True)
    (output / "run.json").write_text(json.dumps(vars(args) | {"snapshot": str(snapshot.resolve())}, indent=2))
    print(f"Snapshot {snapshot}\nResults {output}", flush=True)
    predictions = []
    for label in (args.label,) if args.label else LABELS:
        predictions.extend(run(df, label, args.split, output, context_rows=args.context_rows,
                               selection_rows=args.selection_rows, steps=args.steps,
                               seed=args.seed, device=args.device))
    metrics = metrics_table(predictions)
    metrics.to_csv(output / "metrics.csv")
    print(metrics.round(4).to_string(), flush=True)
    query = df.loc[df.split_forward_time.eq(args.split)]
    days = query.baby_id.astype(str) + "/" + query.calendar_date.astype(str)
    intervals = bootstrap_by_day(predictions, days.to_numpy(), reference="tabicl_frozen")
    intervals.to_csv(output / "bootstrap.csv")


if __name__ == "__main__":
    main()
