"""Hill-climb experimentation harness: XGBoost vs Jev on the activity task.

Iteration 0 is a baseline-parity check on ``val`` only. ``test`` is a strict
holdout: :func:`select_eval_panel` refuses it unless ``allow_test=True``.
"""

import asyncio
import hashlib
import json
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from typesafe_sdk import AsyncTypeSafeClient, Choice, RetryPolicy
from xgboost import XGBClassifier

from baby_ml.activity import (
    ENDING,
    FEATURES,
    NEXT,
    build_activity_examples,
    load_activity_events,
    remaining_minute_estimates,
)
from baby_ml.activity_decisions import _activity_state
from baby_ml.data import SNAPSHOT_DIR
from baby_ml.jev import JevSettings

TIME_TO_NEXT = ("0_to_15", "15_to_30", "30_to_60", "over_60")
TARGETS = {"next_activity": NEXT, "time_to_next": TIME_TO_NEXT, "ending": ENDING}
PRICE_PER_MILLION_INPUT_TOKENS = 0.042

CACHE_DIR = SNAPSHOT_DIR / "hillclimb_cache"
LEDGER_PATH = SNAPSHOT_DIR / "hillclimb_ledger.jsonl"


# --- dataset -----------------------------------------------------------------


def build_hillclimb_dataset(events: pd.DataFrame | None = None) -> pd.DataFrame:
    """Build the 30-minute example set, adding a 60-minute time-to-next label."""
    if events is None:
        events = load_activity_events()
    ex30 = build_activity_examples(events, 30)
    ex60 = build_activity_examples(events, 60)
    ex60 = ex60.reindex(ex30.index)

    eligible = ex60["next_label_status"] == "eligible"
    bucketed = pd.cut(
        ex60["minutes_to_next_after_anchor"].fillna(999.0),
        [-0.01, 15, 30, 60, np.inf],
        labels=TIME_TO_NEXT,
    )
    ex30["time_to_next"] = pd.Series(
        np.where(eligible, bucketed.astype(object), np.nan),
        index=ex30.index,
        dtype=object,
    )
    ex30["time_to_next_minutes"] = ex60["minutes_to_next_after_anchor"].where(eligible)
    if "snapshot" in events.attrs:
        ex30.attrs["snapshot"] = events.attrs["snapshot"]
    return ex30


def select_eval_panel(
    df: pd.DataFrame, split: str = "val", n: int = 800, seed: int = 42,
    allow_test: bool = False,
) -> pd.DataFrame:
    """Sample ``n`` labelled rows from ``split``, spread across baby-days.

    Allocation is proportional to group size across
    ``(baby_id, prediction_time.dt.normalize())`` groups, with a deterministic
    ``np.random.default_rng(seed)``. Target labels are never consulted.
    """
    if split == "test" and not allow_test:
        raise ValueError("Refusing to sample from the test holdout (allow_test=False).")
    pool = df[(df["split"] == split) & df["next_activity"].notna()]
    if pool.empty:
        return pool.sort_index()
    k = min(n, len(pool))
    if k >= len(pool):
        return pool.sort_index()

    groups: dict[tuple[Any, Any], pd.Index] = {}
    for idx, (baby_id, day) in zip(pool.index, zip(pool["baby_id"], pool["prediction_time"].dt.normalize())):
        groups.setdefault((baby_id, day), []).append(idx)
    keys = sorted(groups, key=lambda key: (str(key[0]), str(key[1])))
    sizes = np.array([len(groups[key]) for key in keys], dtype=float)
    quotas = k * sizes / sizes.sum()
    counts = np.floor(quotas).astype(int)
    remainder = k - counts.sum()
    if remainder:
        order = np.argsort(-(quotas - counts), kind="stable")
        for j in order[:remainder]:
            counts[j] += 1

    rng = np.random.default_rng(seed)
    chosen: list[Any] = []
    for key, count in zip(keys, counts, strict=True):
        if count <= 0:
            continue
        members = groups[key]
        picks = rng.choice(len(members), size=min(count, len(members)), replace=False)
        chosen.extend(members[i] for i in picks)
    return pool.loc[chosen].sort_index()


# --- metrics -----------------------------------------------------------------


def _normalised_probs(probs: pd.DataFrame, classes: Sequence[str]) -> np.ndarray:
    P = probs[list(classes)].to_numpy(dtype=float)
    totals = P.sum(axis=1, keepdims=True)
    return np.divide(P, totals, out=np.zeros_like(P), where=totals > 0)


def compute_metrics(
    y_true: pd.Series, probs: pd.DataFrame, classes: Sequence[str], *,
    train_df: pd.DataFrame | None = None, target: str | None = None,
    eval_df: pd.DataFrame | None = None,
) -> dict:
    """Macro metrics for aligned, row-normalised probabilities."""
    classes = list(classes)
    y_true = y_true.loc[probs.index]
    P = _normalised_probs(probs, classes)
    y_pred = np.array(classes, dtype=object)[P.argmax(axis=1)]

    aurocs, auprcs = [], []
    for j, cls in enumerate(classes):
        binary = (y_true == cls).to_numpy()
        if binary.any() and (~binary).any():
            aurocs.append(roc_auc_score(binary, P[:, j]))
        if binary.any():
            auprcs.append(average_precision_score(binary, P[:, j]))

    onehot = np.zeros_like(P)
    class_index = {cls: j for j, cls in enumerate(classes)}
    for i, value in enumerate(y_true):
        if value in class_index:
            onehot[i, class_index[value]] = 1.0

    sorted_classes = sorted(classes)
    sorted_idx = [classes.index(cls) for cls in sorted_classes]
    P_sorted = P[:, sorted_idx]

    metrics: dict[str, Any] = {
        "rows": int(len(y_true)),
        "precision": float(precision_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)),
        "auroc": float(np.mean(aurocs)) if aurocs else float("nan"),
        "auprc": float(np.mean(auprcs)) if auprcs else float("nan"),
        "brier": float(np.mean(np.sum((P - onehot) ** 2, axis=1))),
        "log_loss": float(log_loss(y_true, P_sorted, labels=sorted_classes)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }
    if target == "ending" and train_df is not None and eval_df is not None:
        estimates = remaining_minute_estimates(train_df, probs)
        truth = eval_df.loc[probs.index, "remaining_minutes"]
        pairs = pd.DataFrame({"est": estimates, "truth": truth}).dropna()
        metrics["mae_minutes"] = float(np.mean(np.abs(pairs["est"] - pairs["truth"]))) if len(pairs) else float("nan")
    return metrics


def per_class_metrics(y_true: pd.Series, probs: pd.DataFrame, classes: Sequence[str]) -> pd.DataFrame:
    """One row per class with precision/recall/f1/auroc/auprc/brier/support."""
    classes = list(classes)
    y_true = y_true.loc[probs.index]
    P = _normalised_probs(probs, classes)
    y_pred = np.array(classes, dtype=object)[P.argmax(axis=1)]
    rows = []
    for j, cls in enumerate(classes):
        binary = (y_true == cls).to_numpy()
        rows.append({
            "class": cls,
            "precision": float(precision_score(binary, (y_pred == cls), zero_division=0)),
            "recall": float(recall_score(binary, (y_pred == cls), zero_division=0)),
            "f1": float(f1_score(binary, (y_pred == cls), zero_division=0)),
            "auroc": float(roc_auc_score(binary, P[:, j])) if binary.any() and (~binary).any() else float("nan"),
            "auprc": float(average_precision_score(binary, P[:, j])) if binary.any() else float("nan"),
            "brier": float(np.mean((P[:, j] - binary.astype(float)) ** 2)),
            "support": int(binary.sum()),
        })
    return pd.DataFrame(rows).set_index("class")


# --- XGBoost -----------------------------------------------------------------


def run_xgboost(
    train_df: pd.DataFrame, eval_df: pd.DataFrame, feature_cols: Sequence[str],
    target: str, classes: Sequence[str], xgb_params: dict | None = None,
) -> pd.DataFrame:
    """Fit XGBoost on labelled train rows only; predict ``eval_df`` rows."""
    if "split" in train_df.columns and (train_df["split"] == "test").any():
        raise ValueError("Refusing to train on test rows.")
    params = dict(n_estimators=120, max_depth=4, learning_rate=0.08, random_state=42, n_jobs=2)
    if xgb_params:
        params.update(xgb_params)
    train = train_df.dropna(subset=[target])
    evaluate = eval_df.dropna(subset=[target])
    model = XGBClassifier(**params)
    codes = pd.Categorical(train[target].astype(str), categories=list(classes)).codes
    model.fit(train[list(feature_cols)], codes)
    scores = pd.DataFrame(0.0, index=evaluate.index, columns=list(classes))
    raw = model.predict_proba(evaluate[list(feature_cols)])
    for j, code in enumerate(model.classes_):
        scores[list(classes)[int(code)]] = raw[:, j]
    totals = scores.sum(axis=1)
    return scores.div(totals.where(totals > 0, 1.0), axis=0)


# --- Jev ---------------------------------------------------------------------


def _question_dump(question: Any) -> Any:
    return question.model_dump() if hasattr(question, "model_dump") else question


def _cache_key(model: str, state: Any, questions: Mapping[str, Any]) -> str:
    payload = [model, state, {k: _question_dump(q) for k, q in questions.items()}]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def _load_cache(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_parquet(path)
    return pd.DataFrame(columns=["example_id", "cache_key", "answers", "input_tokens", "jev_model"])


def _save_cache(path: Path, cache: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cache.to_parquet(path, index=False)


def _extract_probs(answers: Mapping[str, Any], row: pd.Series) -> dict[str, dict[str, float]]:
    """Default postprocess: normalised ``probabilities`` for labelled targets."""
    out: dict[str, dict[str, float]] = {}
    for target, classes in TARGETS.items():
        if target not in answers or target not in row.index or pd.isna(row[target]):
            continue
        answer = answers[target]
        probs = answer.get("probabilities") if isinstance(answer, Mapping) else getattr(answer, "probabilities", None)
        if not probs:
            continue
        values = {cls: float(probs.get(cls, 0.0)) for cls in classes}
        total = sum(values.values())
        if total > 0:
            out[target] = {cls: value / total for cls, value in values.items()}
    return out


async def _run_jev_async(
    eval_df: pd.DataFrame, state_fn: Callable, questions_fn: Callable, *,
    cache_name: str, model: str, concurrency: int, postprocess_fn: Callable | None,
) -> tuple[dict[str, pd.DataFrame], dict]:
    started = time.monotonic()
    cache_path = CACHE_DIR / f"{cache_name}.parquet"
    cache = _load_cache(cache_path)
    cached_by_key = dict(zip(cache["cache_key"], cache["answers"])) if len(cache) else {}

    records: list[dict[str, Any]] = []
    for index, row in eval_df.iterrows():
        state = state_fn(row)
        questions = questions_fn(row)
        records.append({
            "index": index, "row": row, "state": state, "questions": questions,
            "key": _cache_key(model, state, questions),
        })

    todo = [r for r in records if r["key"] not in cached_by_key]
    new: list[dict[str, Any]] = []
    if todo:
        settings = JevSettings()
        semaphore = asyncio.Semaphore(concurrency)
        async with AsyncTypeSafeClient(
            api_key=settings.api_key.get_secret_value(),
            base_url=settings.base_url,
            retry=RetryPolicy(max_retries=5, backoff_max=20.0, timeout=60.0),
        ) as client:
            async def ask(record: dict[str, Any]) -> None:
                async with semaphore:
                    response = await client.system_one(
                        state=record["state"], questions=record["questions"], model=model,
                    )
                answers = {k: v.model_dump() for k, v in response.answers.items()}
                new.append({
                    "example_id": record["index"], "cache_key": record["key"],
                    "answers": json.dumps(answers, sort_keys=True),
                    "input_tokens": response.usage.input_tokens or 0,
                    "jev_model": response.model,
                })

            for start in range(0, len(todo), 100):
                chunk = todo[start:start + 100]
                results = await asyncio.gather(*(ask(r) for r in chunk), return_exceptions=True)
                if new:
                    cache = pd.concat([cache, pd.DataFrame(new)], ignore_index=True)
                    cache = cache.drop_duplicates("cache_key", keep="last")
                    _save_cache(cache_path, cache)
                    cached_by_key = dict(zip(cache["cache_key"], cache["answers"]))
                    new = []
                errors = [r for r in results if isinstance(r, BaseException)]
                if errors:
                    raise errors[0]

    # Rebuild probabilities in eval order, from cache (hits + fresh).
    final_cache = _load_cache(cache_path) if todo else cache
    by_key = dict(zip(final_cache["cache_key"], final_cache["answers"])) if len(final_cache) else {}
    collected: dict[str, dict[Any, dict[str, float]]] = {target: {} for target in TARGETS}
    for record in records:
        raw = by_key.get(record["key"])
        if raw is None:
            continue
        answers = json.loads(raw) if isinstance(raw, str) else raw
        extracted = postprocess_fn(answers, record["row"]) if postprocess_fn else _extract_probs(answers, record["row"])
        for target, values in extracted.items():
            if target in collected and values:
                collected[target][record["index"]] = values

    probs_by_target = {
        target: pd.DataFrame.from_dict(values, orient="index", columns=list(classes)).reindex(columns=list(classes))
        for target, (values, classes) in zip(TARGETS, [(collected[t], TARGETS[t]) for t in TARGETS], strict=True)
        if values
    }
    # Normalise any postprocessed rows defensively.
    for target, frame in probs_by_target.items():
        totals = frame.sum(axis=1)
        probs_by_target[target] = frame.div(totals.where(totals > 0, 1.0), axis=0)

    used = final_cache[final_cache["cache_key"].isin({r["key"] for r in records})] if len(final_cache) else final_cache
    input_tokens = int(used["input_tokens"].fillna(0).sum()) if len(used) else 0
    usage = {
        "rows": int(len(eval_df)),
        "input_tokens": input_tokens,
        "usd_cost": input_tokens / 1e6 * PRICE_PER_MILLION_INPUT_TOKENS,
        "wall_seconds": float(time.monotonic() - started),
        "jev_model": model,
    }
    return probs_by_target, usage


def run_jev(
    eval_df: pd.DataFrame, state_fn: Callable, questions_fn: Callable, *,
    cache_name: str, model: str = "jev-latest", concurrency: int = 16,
    postprocess_fn: Callable | None = None,
) -> tuple[dict[str, pd.DataFrame], dict]:
    """Sync wrapper around the async Jev runner; cached runs are free."""
    return asyncio.run(_run_jev_async(
        eval_df, state_fn, questions_fn, cache_name=cache_name, model=model,
        concurrency=concurrency, postprocess_fn=postprocess_fn,
    ))


# --- baseline state & questions ----------------------------------------------


def baseline_state(row: pd.Series) -> dict:
    """State for the baseline Jev prompt (same as ``_activity_state``)."""
    return _activity_state(row)


def baseline_questions(row: pd.Series, horizon_minutes: int = 30) -> dict[str, Choice]:
    """Original-wording Choice questions for all three targets."""
    anchor = "after the current activity ends" if row["state"] != "between_events" else "from now"
    questions: dict[str, Choice] = {
        "next_activity": Choice(
            instructions=(
                f"Forecast the first logged care event within {horizon_minutes} minutes {anchor}, "
                "based on the current state. Use play if none is expected in the window."
            ),
            criteria={
                "nap": "Daytime sleep begins first.",
                "nappy_change": "A nappy change occurs first.",
                "breastfeed": "Nursing begins first.",
                "play": "No nap, nappy change, or breastfeed begins in the window.",
            },
        ),
        "time_to_next": Choice(
            instructions=(
                f"Forecast how long after the anchor ({anchor}) the first logged care event begins, "
                "based on the current state."
            ),
            criteria={
                "0_to_15": "Begins within 15 minutes after the anchor.",
                "15_to_30": "Begins after 15 and within 30 minutes after the anchor.",
                "30_to_60": "Begins after 30 and within 60 minutes after the anchor.",
                "over_60": "Begins after more than 60 minutes after the anchor.",
            },
        ),
    }
    if row["state"] != "between_events":
        questions["ending"] = Choice(
            instructions="Forecast how much time remains in the activity currently in progress.",
            criteria={
                "0_to_5": "Ends within 5 minutes.",
                "5_to_15": "Ends after 5 and within 15 minutes.",
                "15_to_30": "Ends after 15 and within 30 minutes.",
                "over_30": "Ends after more than 30 minutes.",
            },
        )
    return questions


# --- ledger ------------------------------------------------------------------


def _resolve_ledger(ledger_path: Path | str | None) -> Path:
    return Path(ledger_path) if ledger_path is not None else LEDGER_PATH


def record_experiment(ledger_path: Path | str | None, record_dict: dict) -> None:
    """Append one JSON record to the hill-climb ledger."""
    path = _resolve_ledger(ledger_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as file:
        file.write(json.dumps(record_dict, sort_keys=True, default=str) + "\n")


def load_ledger(ledger_path: Path | str | None = None) -> list[dict]:
    """Read all JSONL records from the hill-climb ledger."""
    path = _resolve_ledger(ledger_path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
