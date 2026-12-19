"""Point-in-time examples and supervised baselines for activity transitions."""

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss
from sqlalchemy import create_engine
from sqlalchemy.engine import URL
from xgboost import XGBClassifier

from baby_ml.data import SNAPSHOT_DIR
from baby_ml.settings import DatabaseSettings

NEXT = ("nap", "nappy_change", "breastfeed", "play")
ENDING = ("0_to_5", "5_to_15", "15_to_30", "over_30")
HISTORY = ("sleep", "nappy_change", "breastfeed", "other_feed")
STATES = ("between_events", "sleep", "breastfeed")
FEATURES = (
    "age_days", "local_hour", "elapsed_minutes",
    *(f"state_{state}" for state in STATES),
    *(column for kind in HISTORY for column in
      (f"minutes_since_{kind}", f"{kind}_count_3h")),
)


def load_activity_events(
    path: Path | None = None, *, refresh: bool = False,
    settings: DatabaseSettings | None = None,
) -> pd.DataFrame:
    """Read a frozen snapshot, pulling the dbt timeline when needed."""
    if path is None and not refresh:
        snapshots = sorted(SNAPSHOT_DIR.glob("ml_activity_events_*.parquet"))
        path = snapshots[-1] if snapshots else None
    if path is not None and refresh:
        raise ValueError("Choose a pinned snapshot or a refresh.")
    if path is None:
        settings = settings or DatabaseSettings()
        url = URL.create(
            "postgresql+psycopg2", username=settings.user,
            password=settings.password.get_secret_value(), database=settings.name,
        )
        engine = create_engine(
            url, connect_args={"host": settings.host, "port": settings.port, "connect_timeout": 10},
        )
        try:
            with engine.connect() as connection:
                events = pd.read_sql(
                    "select * from ml.ml_activity_events order by baby_id, start_time, event_id",
                    connection,
                )
        finally:
            engine.dispose()
        SNAPSHOT_DIR.mkdir(exist_ok=True)
        path = SNAPSHOT_DIR / f"ml_activity_events_{datetime.now():%Y%m%dT%H%M%S%f}.parquet"
        events.to_parquet(path, index=False)
    else:
        events = pd.read_parquet(path)
    events.attrs["snapshot"] = path.name
    return events


def build_activity_examples(events: pd.DataFrame, horizon_minutes: int = 30) -> pd.DataFrame:
    """Sample every ten minutes and retain label eligibility reasons for auditing."""
    if horizon_minutes <= 0 or events.empty:
        raise ValueError("Supply events and a positive forecast horizon.")
    results = [
        _baby_examples(group, pd.Timedelta(minutes=horizon_minutes))
        for _, group in events.groupby("baby_id", sort=True)
    ]
    examples = pd.concat(results, ignore_index=True)
    examples.index.name = "example_id"
    return examples


def _baby_examples(events: pd.DataFrame, horizon: pd.Timedelta) -> pd.DataFrame:
    events = events.sort_values(["start_time", "event_id"]).reset_index(drop=True)
    starts = pd.DatetimeIndex(events["start_time"]).as_unit("ns")
    ends = pd.DatetimeIndex(events["end_time"]).as_unit("ns")
    types = events["event_type"].to_numpy()
    session = types != "nappy_change"
    complete = session & (ends > starts)
    unknown_end = session & ends.isna()
    active_interval = complete | unknown_end

    # The union of observed intervals bounds the grid. A gap greater than
    # six hours between observations starts a fresh coverage segment.
    evidence_end = np.where(complete, ends.asi8, starts.asi8)
    running_end = np.maximum.accumulate(evidence_end)
    segment_start = np.r_[True, starts.asi8[1:] - running_end[:-1] > pd.Timedelta(hours=6).value]
    first = np.flatnonzero(segment_start)
    last = np.r_[first[1:] - 1, len(starts) - 1]
    grids = [
        pd.date_range(starts[a].ceil("10min"), pd.Timestamp(running_end[b]), freq="10min")
        for a, b in zip(first, last, strict=True)
    ]
    times = pd.DatetimeIndex(np.concatenate([grid.to_numpy() for grid in grids])).as_unit("ns")
    coverage_end = np.repeat(running_end[last], [len(grid) for grid in grids])
    coverage_start = np.repeat(starts.asi8[first], [len(grid) for grid in grids])

    # Count active intervals and recover the ID when exactly one is active.
    # Missing ends taint their coverage segment until it closes.
    event_indexes = np.flatnonzero(active_interval)
    end_for_grid = evidence_end.copy()
    end_for_grid[unknown_end] = running_end[last][np.cumsum(segment_start)[unknown_end] - 1] + 1
    left = times.searchsorted(starts[active_interval])
    right = times.asi8.searchsorted(end_for_grid[active_interval])
    counts = np.zeros(len(times) + 1, dtype=int)
    ids = np.zeros_like(counts)
    np.add.at(counts, left, 1)
    np.add.at(counts, right, -1)
    np.add.at(ids, left, event_indexes)
    np.add.at(ids, right, -event_indexes)
    count = counts.cumsum()[:-1]
    active = np.where(count == 1, ids.cumsum()[:-1], 0)

    active_type = types[active]
    sleep = np.isin(active_type, ["nap", "night_sleep"])
    daytime = (starts[active].hour >= 7) & (starts[active].hour < 18)
    supported = (count == 1) & complete[active] & ((sleep & daytime) | (active_type == "breastfeed"))
    state = np.select(
        [count == 0, supported & sleep, supported],
        STATES,
        default="excluded_active_state",
    )
    anchor = np.where(supported, ends.asi8[active], times.asi8)
    stop = anchor + horizon.value
    # Starts at the current tick are already observed. An event starting
    # exactly at the end of an in-progress session counts as a transition.
    next_index = np.where(
        supported, starts.asi8.searchsorted(anchor, side="left"),
        starts.asi8.searchsorted(anchor, side="right"),
    )
    index = np.minimum(next_index, len(starts) - 1)
    within = (next_index < len(starts)) & (starts.asi8[index] <= stop)
    same_start_conflict = events.groupby("start_time")["event_type"].transform("nunique").to_numpy() > 1
    next_type = types[index]
    reason = np.select(
        [
            ~np.isin(state, STATES),
            stop > coverage_end,
            within & same_start_conflict[index],
            within & ~np.isin(next_type, NEXT),
        ],
        ["active_state", "incomplete_followup", "tied_event_types", "other_event"],
        default="eligible",
    )

    days = pd.DatetimeIndex(starts.normalize().unique()).sort_values()
    boundaries = days.take([int(len(days) * .70), int(len(days) * .85)]).asi8
    split = np.where(times.asi8 < boundaries[0], "train", np.where(times.asi8 < boundaries[1], "val", "test"))
    crosses = np.logical_or.reduce([
        ((times.asi8 < boundary) & (stop >= boundary))
        | (supported & (starts.asi8[active] < boundary) & (anchor >= boundary))
        for boundary in boundaries
    ])
    enough_history = times.asi8 - coverage_start >= pd.Timedelta(hours=3).value
    reason = np.where(crosses, "split_boundary", np.where(enough_history, reason, "insufficient_history"))
    remaining = np.where(supported & ~crosses & enough_history, (anchor - times.asi8) / 60e9, np.nan)

    rows = pd.DataFrame({
        "baby_id": events["baby_id"].iloc[0],
        "prediction_time": times,
        "split": split,
        "state": state,
        "age_days": (times.normalize() - pd.Timestamp(events["date_of_birth"].iloc[0])).days,
        "local_hour": times.hour + times.minute / 60,
        "elapsed_minutes": np.where(supported, (times.asi8 - starts.asi8[active]) / 60e9, np.nan),
        "remaining_minutes": remaining,
        "ending": pd.cut(remaining, [0, 5, 15, 30, np.inf], labels=ENDING),
        "next_activity": np.where(reason == "eligible", np.where(within, next_type, "play"), None),
        "next_event_time": pd.to_datetime(np.where(within, starts.asi8[index], pd.NaT.value)),
        "minutes_to_next_after_anchor": np.where(
            within & (reason == "eligible"), (starts.asi8[index] - anchor) / 60e9, np.nan,
        ),
        "next_label_status": reason,
    })
    for name in STATES:
        rows[f"state_{name}"] = (state == name).astype(int)
    for name in HISTORY:
        match = np.isin(types, ["nap", "night_sleep"]) if name == "sleep" else types == name
        history = starts.asi8[match]
        observed = history.searchsorted(times.asi8, side="right")
        trailing = history.searchsorted(times.asi8 - pd.Timedelta(hours=3).value)
        rows[f"{name}_count_3h"] = observed - trailing
        rows[f"minutes_since_{name}"] = np.where(
            np.r_[np.iinfo(np.int64).min, history][observed] >= coverage_start,
            (times.asi8 - np.r_[0, history][observed]) / 60e9,
            np.nan,
        )
    return rows


def baseline_probabilities(
    train: pd.DataFrame, evaluate: pd.DataFrame, target: str, classes: tuple[str, ...],
) -> dict[str, pd.DataFrame]:
    """Compare an empirical class prior and XGBoost on the same class vocabulary."""
    train = train.dropna(subset=[target])
    codes = pd.Categorical(train[target], categories=classes).codes
    seen, labels = np.unique(codes, return_inverse=True)
    if len(seen) < 2:
        raise ValueError(f"Training data needs at least two classes for {target}.")
    prior = (np.bincount(codes, minlength=len(classes)) + 1) / (len(train) + len(classes))
    model = XGBClassifier(n_estimators=120, max_depth=4, learning_rate=.08, random_state=42, n_jobs=2)
    model.fit(train[list(FEATURES)], labels)
    scores = pd.DataFrame(0.0, index=evaluate.index, columns=classes)
    scores.iloc[:, seen] = model.predict_proba(evaluate[list(FEATURES)])
    return {
        "class_prior": pd.DataFrame(np.tile(prior, (len(evaluate), 1)), index=evaluate.index, columns=classes),
        "xgboost": scores,
    }


def score_probabilities(truth: pd.Series, probabilities: pd.DataFrame) -> dict:
    """Score aligned four-way predictions, with explicit column ordering."""
    classes = sorted(probabilities.columns)
    truth = truth.loc[probabilities.index]
    return {
        "rows": len(truth),
        "macro_f1": f1_score(truth, probabilities.idxmax(axis=1), labels=classes, average="macro", zero_division=0),
        "log_loss": log_loss(truth, probabilities[classes], labels=classes),
    }


def remaining_minute_estimates(train: pd.DataFrame, probabilities: pd.DataFrame) -> pd.Series:
    """Translate an ending distribution into minutes using training-only bucket medians."""
    medians = train.groupby("ending", observed=True)["remaining_minutes"].median()
    representatives = medians.reindex(ENDING).fillna(pd.Series(dict(zip(ENDING, (2.5, 10, 22.5, 45)))))
    # The median bucket minimizes absolute error on the discrete estimate.
    median_bucket = (probabilities[list(ENDING)].cumsum(axis=1) < .5).sum(axis=1)
    return pd.Series(representatives.to_numpy()[median_bucket], index=probabilities.index)


def add_recent_activity_history(rows: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Attach the last four starts and latest completed breastfeed as of each row."""
    enriched = rows.copy()
    enriched["recent_event_starts"] = pd.Series(index=rows.index, dtype=object)
    enriched["minutes_since_breastfeed_end"] = np.nan
    for baby_id, group in rows.groupby("baby_id", sort=False):
        timeline = events.loc[events["baby_id"].eq(baby_id)].sort_values(["start_time", "event_id"])
        starts = pd.DatetimeIndex(timeline["start_time"])
        kinds = timeline["event_type"].replace({"nap": "sleep", "night_sleep": "sleep"}).tolist()
        feed_ends = pd.DatetimeIndex(timeline.loc[
            timeline["event_type"].eq("breastfeed")
            & timeline["end_time"].gt(timeline["start_time"]), "end_time"
        ]).sort_values()
        for index, tick in group["prediction_time"].items():
            stop = starts.searchsorted(tick, side="right")
            enriched.at[index, "recent_event_starts"] = [
                {"activity": kinds[i], "minutes_ago": (tick - starts[i]).total_seconds() / 60}
                for i in range(max(0, stop - 4), stop)
            ]
            completed = feed_ends.searchsorted(tick, side="right")
            if completed:
                enriched.at[index, "minutes_since_breastfeed_end"] = (
                    tick - feed_ends[completed - 1]
                ).total_seconds() / 60
    return enriched
