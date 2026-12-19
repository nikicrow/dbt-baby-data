"""Shared System One questions and resumable provider comparisons."""

import hashlib
import json
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pandas as pd
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from baby_ml.activity import ENDING, HISTORY, NEXT
from baby_ml.data import SNAPSHOT_DIR
from baby_ml.settings import ML_DIR

ONEJEV_URL = "http://127.0.0.1:8000/v1/systemone"
JEV_URL = "https://api.typesafe.ai/v1/systemone"
SUBQ_URL = "https://api.subq.ai/v1/systemone"


class SubQSettings(BaseSettings):
    """Read the SubQ credential from the environment or the ML dotenv file."""

    api_key: SecretStr

    model_config = SettingsConfigDict(
        env_prefix="SUBQ_", env_file=ML_DIR / ".env", extra="ignore",
        env_ignore_empty=True, hide_input_in_errors=True,
    )


def _number(value: float) -> int | float | None:
    return round(float(value), 1) if pd.notna(value) else None


def _activity_state(row: pd.Series) -> dict:
    return {
        "age_days": _number(row["age_days"]),
        "local_hour_decimal": _number(row["local_hour"]),
        "current_activity": row["state"],
        "elapsed_minutes": _number(row["elapsed_minutes"]),
        "recent_activity": {
            kind: {
                "minutes_since_last_start": _number(row[f"minutes_since_{kind}"]),
                "starts_in_last_3_hours": int(row[f"{kind}_count_3h"]),
            }
            for kind in HISTORY
        },
    }


def training_examples_by_state(rows: pd.DataFrame) -> dict[str, list[dict]]:
    """Select one reproducible training example per outcome and current state."""
    training = rows.loc[rows["split"].eq("train")].dropna(subset=["next_activity"])
    examples = {}
    for state, group in training.groupby("state", sort=True):
        sampled = [
            outcome.sample(n=1, random_state=42).iloc[0]
            for _, outcome in group.groupby("next_activity", sort=True)
        ]
        examples[state] = [
            {"state": _activity_state(row), "observed_next_activity": row["next_activity"]}
            for row in sampled
        ]
    return examples


def decision_payload(
    row: pd.Series, horizon_minutes: int, *, variant: str = "original",
    examples_by_state: dict[str, list[dict]] | None = None,
) -> dict:
    """Serialize only derived state. Null means the measurement is unavailable."""
    state = _activity_state(row)
    anchor = "after the current activity ends" if row["state"] != "between_events" else "from now"
    questions = {
        "next_activity": {
            "type": "choice",
            "instructions": (
                f"Forecast the first logged care event within {horizon_minutes} minutes {anchor}, "
                "based on the current state. Use play if none is expected in the window."
            ),
            "criteria": {
                "nap": "Daytime sleep begins first.",
                "nappy_change": "A nappy change occurs first.",
                "breastfeed": "Nursing begins first.",
                "play": "No nap, nappy change, or breastfeed begins in the window.",
            },
        },
    }
    choice = questions["next_activity"]
    if variant in ("renamed", "renamed_with_history"):
        fallback = f"no_care_event_within_{horizon_minutes}m"
        choice["criteria"][fallback] = choice["criteria"].pop("play")
        choice["instructions"] = choice["instructions"].replace("Use play", f"Use {fallback}")
    elif variant == "two_question":
        choice["criteria"].pop("play")
        choice["instructions"] = (
            f"Assuming a nap, nappy change, or breastfeed occurs within {horizon_minutes} minutes "
            f"{anchor}, forecast which of those events happens first."
        )
        questions["any_care_event"] = {
            "type": "noul",
            "instructions": (
                f"Will at least one nap, nappy change, or breastfeed occur within "
                f"{horizon_minutes} minutes {anchor}?"
            ),
            "criteria": {
                "true": "One or more of the three care events occur in the window.",
                "false": "None of the three care events occur in the window.",
            },
        }
    elif variant != "original":
        raise ValueError(f"Unknown prompt variant: {variant}")
    if row["state"] != "between_events":
        questions["ending"] = {
            "type": "choice",
            "instructions": "Forecast how much time remains in the activity currently in progress.",
            "criteria": {
                "0_to_5": "Ends within 5 minutes.",
                "5_to_15": "Ends after 5 and within 15 minutes.",
                "15_to_30": "Ends after 15 and within 30 minutes.",
                "over_30": "Ends after more than 30 minutes.",
            },
        }
    if variant == "renamed_with_history":
        state["recent_event_starts_oldest_first"] = row["recent_event_starts"]
        state["minutes_since_breastfeed_end"] = _number(row["minutes_since_breastfeed_end"])
    if examples_by_state is not None:
        if variant != "renamed":
            raise ValueError("Training examples require the renamed fallback variant.")
        examples = [
            {
                **example,
                "observed_next_activity": (
                    f"no_care_event_within_{horizon_minutes}m"
                    if example["observed_next_activity"] == "play"
                    else example["observed_next_activity"]
                ),
            }
            for example in examples_by_state[row["state"]]
        ]
        state = {"training_examples": examples, "current_snapshot": state}
        choice["instructions"] += " Predict the current snapshot using the labelled training examples as reference."
    return {"state": json.dumps(state, allow_nan=False), "questions": questions}


def _probabilities(answers: dict, questions: dict) -> dict:
    predictions = {}
    gate = None
    for target, question in questions.items():
        if question["type"] == "noul":
            gate = answers[target]["noul"]
            if not isfinite(gate) or not 0 <= gate <= 1:
                raise ValueError(f"Invalid probability for {target}.")
            continue
        values = answers[target]["probabilities"]
        if set(values) != set(question["criteria"]):
            raise ValueError(f"Unexpected choice vocabulary for {target}.")
        if any(not isfinite(value) or not 0 <= value <= 1 for value in values.values()):
            raise ValueError(f"Invalid probabilities for {target}.")
        total = sum(values.values())
        if not .99 <= total <= 1.01:
            raise ValueError(f"Probabilities do not sum to one for {target}.")
        predictions[target] = {key: value / total for key, value in values.items()}
    next_activity = predictions["next_activity"]
    if gate is not None:
        predictions["next_activity"] = {
            **{label: gate * probability for label, probability in next_activity.items()},
            "play": 1 - gate,
        }
    elif "play" not in next_activity:
        fallback = next(label for label in next_activity if label.startswith("no_care_event_within_"))
        next_activity["play"] = next_activity.pop(fallback)
    return predictions


def predict_system_one(
    rows: pd.DataFrame,
    *,
    endpoint: str,
    model: str,
    horizon_minutes: int = 30,
    api_key: str | None = None,
    variant: str = "original",
    examples_by_state: dict[str, list[dict]] | None = None,
    cache_dir: Path = SNAPSHOT_DIR / "activity_decisions",
) -> dict[str, pd.DataFrame]:
    """Score the selected rows. Cache each validated request for repeat runs."""
    if endpoint in (JEV_URL, SUBQ_URL) and not api_key:
        raise ValueError("The hosted Decisions endpoint requires an API key.")
    cache_dir.mkdir(parents=True, exist_ok=True)
    predictions = {"next_activity": {}, "ending": {}}
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    for index, row in rows.iterrows():
        payload = decision_payload(
            row, horizon_minutes, variant=variant, examples_by_state=examples_by_state,
        )
        # The local server chooses its checkpoint at startup. Include the
        # notebook's checkpoint identifier in the cache key either way.
        if endpoint != ONEJEV_URL:
            payload["model"] = model
        body = json.dumps(payload, sort_keys=True).encode()
        digest = hashlib.sha256(json.dumps([endpoint, model]).encode() + body).hexdigest()
        path = cache_dir / f"{digest}.json"
        if path.exists():
            answers = json.loads(path.read_text())
            validated = _probabilities(answers, payload["questions"])
        else:
            request = Request(endpoint, data=body, headers=headers, method="POST")
            try:
                with urlopen(request, timeout=60) as response:
                    answers = json.load(response)["answers"]
            except HTTPError as error:
                raise RuntimeError(
                    f"{model} returned HTTP {error.code} for example {index}. "
                    "Completed requests are cached."
                ) from None
            validated = _probabilities(answers, payload["questions"])
            with NamedTemporaryFile(mode="w", dir=cache_dir, delete=False) as file:
                json.dump(answers, file)
            Path(file.name).replace(path)
        for target, values in validated.items():
            if pd.notna(row[target]):
                predictions[target][index] = values
    return {
        target: pd.DataFrame.from_dict(values, orient="index", columns=classes)
        for target, values, classes in (
            ("next_activity", predictions["next_activity"], NEXT),
            ("ending", predictions["ending"], ENDING),
        )
    }
