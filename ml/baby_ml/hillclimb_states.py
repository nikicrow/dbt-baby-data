"""Reusable Jev state formatters for the hill-climb iterations.

Iteration 1 established the engineered feature set and the
``engineered_questions`` / ``engineered_postprocess`` contract. Iteration 2
holds those constant and varies only *how verbosely* the same facts are
written down for Jev:

- ``state_terse_kv``            -- ultra-compact flat dict, zero prose.
- ``state_structured_json``     -- self-describing JSON keys, no prose.
- ``state_concise_narrative``   -- short telegraphic sentences, pre-computed
  durations / percentages (inspired by ``baby_ml.layouts.NarrativeLayout``).
- ``state_verbose_narrative``   -- rich prose with qualitative judgements
  alongside exact numbers.

All four read only the engineered columns produced by
``baby_ml.hillclimb_features.add_engineered_features`` plus
``recent_events_text`` (``attach_recent_event_text``); none sees a label,
a date, or a baby name. Missing values become ``None`` / are omitted
(terse) rather than invented.
"""

from collections.abc import Sequence
from math import atan2, degrees, isfinite

import pandas as pd
from typesafe_sdk import Choice

from baby_ml.hillclimb import TARGETS

HORIZON = 30

# --- shared helpers ----------------------------------------------------------


def _num(value) -> int | float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if not isfinite(v):
        return None
    return round(v, 1) if isfinite(v) else None


def _int(value) -> int | None:
    v = _num(value)
    return int(round(v)) if v is not None else None


def _clock(row: pd.Series) -> str:
    """Local ``HH:MM`` from ``local_hour`` (fallback: ``prediction_time``)."""
    hour = _num(row.get("local_hour"))
    if hour is not None:
        total = int(round(hour * 60)) % (24 * 60)
        return f"{total // 60:02d}:{total % 60:02d}"
    ts = row.get("prediction_time")
    if ts is not None and not pd.isna(ts):
        return pd.Timestamp(ts).strftime("%H:%M")
    return "unknown"


def _part_of_day(hour: float) -> str:
    if hour < 5:
        return "night"
    if hour < 12:
        return "morning"
    if hour < 17:
        return "afternoon"
    if hour < 21:
        return "evening"
    return "night"


def _hour(row: pd.Series) -> float:
    v = _num(row.get("local_hour"))
    return v if v is not None else 0.0


def _duration(minutes) -> str:
    """``1h 20m`` / ``45 min`` / ``unknown`` -- as in ``layouts._duration``."""
    v = _int(minutes)
    if v is None:
        return "unknown"
    hours, mins = divmod(v, 60)
    if hours == 0:
        return f"{mins} min"
    return f"{hours} h" if mins == 0 else f"{hours} h {mins} min"


def _pct(ratio) -> str:
    v = _num(ratio)
    return f"{v:.0%}" if v is not None else "unknown"


def _fmt(value, suffix=" min") -> str:
    v = _num(value)
    return f"{v:g}{suffix}" if v is not None else "unknown"


def _age_months(row: pd.Series) -> int | float | None:
    days = _num(row.get("age_days"))
    return round(days / 30.44, 1) if days is not None else None


def _anchor_for(state: str) -> str:
    return {
        "sleep": "after_current_sleep_ends",
        "breastfeed": "after_current_breastfeed_ends",
    }.get(state, "now")


def _seq_compact(text) -> str:
    """``"sleep 14:20-15:05 (45 min); breastfeed 15:30 (in progress)"`` -> ``"s14:20 bf15:30"``."""
    if not text or text == "none recorded":
        return "none"
    abbrev = {"sleep": "s", "breastfeed": "bf", "nappy_change": "np", "other_feed": "of"}
    parts = []
    for chunk in str(text).split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        words = chunk.split()
        label = abbrev.get(words[0], words[0][:2])
        time = words[1].split("-")[0] if len(words) > 1 else ""
        parts.append(f"{label}{time}" if time else label)
    return " ".join(parts[-4:]) or "none"


def _count(n, noun: str) -> str:
    v = _int(n)
    if v is None:
        return f"unknown {noun}s"
    return f"{v} {noun}" if v == 1 else f"{v} {noun}s"


def _nappies(n) -> str:
    v = _int(n)
    return "unknown nappy changes" if v is None else ("1 nappy change" if v == 1 else f"{v} nappy changes")


# Qualitative judgements (shared by concise / verbose narratives) ----------


def _wake_judgement(row: pd.Series) -> str:
    ratio = _num(row.get("wake_window_ratio"))
    awake = _num(row.get("minutes_since_sleep_end"))
    if awake is None:
        return "no wake window to judge yet"
    if awake <= 10:
        return "only just woken up"
    if ratio is None:
        return "awake, with no typical wake window to compare against"
    if ratio < 0.5:
        return "early in her wake window"
    if ratio < 0.8:
        return "past the halfway point of her wake window"
    if ratio < 1.0:
        return "near the end of her wake window"
    if ratio < 1.3:
        return "a little past her wake window"
    return "well past her wake window"


def _feed_judgement(row: pd.Series) -> str:
    ratio = _num(row.get("feed_interval_ratio"))
    since = _num(row.get("minutes_since_breastfeed_end"))
    if since is None:
        return "no breastfeed recorded yet"
    if since <= 30:
        return "fed very recently"
    if ratio is None:
        return "fed a while ago, with no typical feed interval to compare against"
    if ratio < 0.6:
        return "not due for a feed yet"
    if ratio < 1.0:
        return "getting close to when she usually feeds next"
    if ratio < 1.3:
        return "due for a feed"
    return "overdue for a feed"


def _nappy_judgement(row: pd.Series) -> str:
    ratio = _num(row.get("nappy_interval_ratio"))
    since = _num(row.get("minutes_since_nappy_change"))
    if since is None:
        return "no nappy change recorded yet"
    if since <= 30:
        return "nappy changed very recently"
    if ratio is None:
        return "nappy changed a while ago"
    if ratio < 0.6:
        return "not due for a nappy change yet"
    if ratio < 1.0:
        return "getting close to when she usually needs a nappy change"
    if ratio < 1.3:
        return "due for a nappy change"
    return "overdue for a nappy change"


def _elapsed_judgement(row: pd.Series) -> str:
    ratio = _num(row.get("elapsed_vs_typical_session_ratio"))
    if ratio is None:
        return "no typical duration to compare against"
    if ratio < 0.5:
        return "early in this session"
    if ratio < 0.8:
        return "past the halfway point of a typical session"
    if ratio < 1.0:
        return "near the end of a typical session"
    if ratio < 1.3:
        return "a little past a typical session length"
    return "well past a typical session length"


# --- 1. terse key/value ------------------------------------------------------


def state_terse_kv(row: pd.Series) -> dict:
    """Ultra-compact flat dict, zero prose, minimal tokens."""
    state = str(row.get("state", "between_events"))
    out: dict = {
        "st": {"between_events": "between", "sleep": "sleep", "breastfeed": "feed"}.get(state, state),
        "age_mo": _age_months(row),
        "hr": _clock(row),
    }
    if state in ("sleep", "breastfeed"):
        elapsed = _num(row.get("elapsed_minutes"))
        if elapsed is not None:
            out["elap_m"] = elapsed
        out["elap_rat"] = _num(row.get("elapsed_vs_typical_session_ratio"))
    out.update({
        "wake_m": _num(row.get("minutes_since_sleep_end")),
        "wake_typ": _num(row.get("typical_wake_window_14d")),
        "wake_rat": _num(row.get("wake_window_ratio")),
        "bf_end_m": _num(row.get("minutes_since_breastfeed_end")),
        "bf_typ": _num(row.get("typical_feed_interval_14d")),
        "bf_rat": _num(row.get("feed_interval_ratio")),
        "nap_m": _num(row.get("minutes_since_nappy_change")),
        "nap_typ": _num(row.get("typical_nappy_interval_14d")),
        "nap_rat": _num(row.get("nappy_interval_ratio")),
        "today": (
            f"{_int(row.get('naps_today_so_far')) or 0}nap "
            f"{_int(row.get('breastfeeds_today_so_far')) or 0}bf "
            f"{_int(row.get('nappies_today_so_far')) or 0}np"
        ),
        "d14": (
            f"{_num(row.get('recent_14d_naps_per_day')) or 0:.1f}n "
            f"{_num(row.get('recent_14d_feeds_per_day')) or 0:.1f}f "
            f"{_num(row.get('recent_14d_nappies_per_day')) or 0:.1f}p/d"
        ),
        "seq": _seq_compact(row.get("recent_events_text")),
    })
    return {k: v for k, v in out.items() if v is not None}


# --- 2. structured JSON ------------------------------------------------------


def state_structured_json(row: pd.Series) -> dict:
    """Self-describing JSON keys with units; no prose, no opaque codes."""
    state = str(row.get("state", "between_events"))
    return {
        "current_activity": state,
        "forecast_anchor": _anchor_for(state),
        "age_months": _age_months(row),
        "local_time_24h": _clock(row),
        "part_of_day": _part_of_day(_hour(row)),
        "elapsed_minutes": _num(row.get("elapsed_minutes")),
        "elapsed_vs_typical_duration_ratio": _num(row.get("elapsed_vs_typical_session_ratio")),
        "minutes_awake_since_last_sleep": _num(row.get("minutes_since_sleep_end")),
        "typical_wake_window_14d_min": _num(row.get("typical_wake_window_14d")),
        "wake_window_ratio": _num(row.get("wake_window_ratio")),
        "last_sleep_duration_min": _num(row.get("last_sleep_duration_min")),
        "minutes_since_breastfeed_end": _num(row.get("minutes_since_breastfeed_end")),
        "typical_feed_interval_14d_min": _num(row.get("typical_feed_interval_14d")),
        "feed_interval_ratio": _num(row.get("feed_interval_ratio")),
        "minutes_since_nappy_change": _num(row.get("minutes_since_nappy_change")),
        "typical_nappy_interval_14d_min": _num(row.get("typical_nappy_interval_14d")),
        "nappy_interval_ratio": _num(row.get("nappy_interval_ratio")),
        "naps_today": _int(row.get("naps_today_so_far")),
        "nap_minutes_today": _num(row.get("nap_minutes_today_so_far")),
        "breastfeeds_today": _int(row.get("breastfeeds_today_so_far")),
        "nappies_today": _int(row.get("nappies_today_so_far")),
        "sleep_minutes_24h": _num(row.get("sleep_minutes_24h")),
        "recent_14d_naps_per_day": _num(row.get("recent_14d_naps_per_day")),
        "recent_14d_feeds_per_day": _num(row.get("recent_14d_feeds_per_day")),
        "recent_14d_nappies_per_day": _num(row.get("recent_14d_nappies_per_day")),
        "recent_events_oldest_first": row.get("recent_events_text") or "none recorded",
    }


# --- 3. concise narrative ----------------------------------------------------


def state_concise_narrative(row: pd.Series) -> dict:
    """Short telegraphic sentences; durations and percentages pre-computed."""
    state = str(row.get("state", "between_events"))
    if state == "sleep":
        typical = _num(row.get("typical_nap_duration_14d"))
        status = (
            f"Currently napping, {_duration(row.get('elapsed_minutes'))} in, "
            f"{_pct(row.get('elapsed_vs_typical_session_ratio'))} of a typical nap "
            f"({_duration(typical)})."
        )
    elif state == "breastfeed":
        typical = _num(row.get("typical_breastfeed_duration_14d"))
        status = (
            f"Currently breastfeeding, {_duration(row.get('elapsed_minutes'))} in, "
            f"{_pct(row.get('elapsed_vs_typical_session_ratio'))} of a typical feed "
            f"({_duration(typical)})."
        )
    else:
        status = "Currently awake, between logged care events."
    return {
        "baby": f"{_age_months(row)} months old." if _age_months(row) is not None else "Age unknown.",
        "time_now": f"{_clock(row)} ({_part_of_day(_hour(row))}).",
        "status": status,
        "sleep_rhythm": (
            f"Awake {_duration(row.get('minutes_since_sleep_end'))} since last sleep "
            f"({_duration(row.get('last_sleep_duration_min'))}); typical wake window "
            f"{_duration(row.get('typical_wake_window_14d'))} ({_pct(row.get('wake_window_ratio'))} used) "
            f"-- {_wake_judgement(row)}."
        ),
        "feeding_rhythm": (
            f"Last breastfeed ended {_duration(row.get('minutes_since_breastfeed_end'))} ago; "
            f"typical feed interval {_duration(row.get('typical_feed_interval_14d'))} "
            f"({_pct(row.get('feed_interval_ratio'))} elapsed) -- {_feed_judgement(row)}."
        ),
        "nappy_rhythm": (
            f"Last nappy change {_duration(row.get('minutes_since_nappy_change'))} ago; "
            f"typical interval {_duration(row.get('typical_nappy_interval_14d'))} "
            f"({_pct(row.get('nappy_interval_ratio'))} elapsed) -- {_nappy_judgement(row)}."
        ),
        "today_and_24h": (
            f"Today: {_count(row.get('naps_today_so_far'), 'nap')} "
            f"({_duration(row.get('nap_minutes_today_so_far'))}), "
            f"{_count(row.get('breastfeeds_today_so_far'), 'breastfeed')}, "
            f"{_nappies(row.get('nappies_today_so_far'))}. "
            f"Sleep last 24h: {_duration(row.get('sleep_minutes_24h'))}. "
            f"14-day pace: {_num(row.get('recent_14d_naps_per_day'))} naps, "
            f"{_num(row.get('recent_14d_feeds_per_day'))} feeds, "
            f"{_num(row.get('recent_14d_nappies_per_day'))} nappies per day."
        ),
        "recent_sequence": f"Recent events, oldest first: {row.get('recent_events_text') or 'none recorded'}.",
    }


# --- 3b. concise narrative restricted to an allowed feature subset ---------


def _part_of_day_from_sincos(row: pd.Series) -> str | None:
    """Part of day from ``sin_hour``/``cos_hour`` alone (no ``local_hour``)."""
    sin_v, cos_v = _num(row.get("sin_hour")), _num(row.get("cos_hour"))
    if sin_v is None or cos_v is None:
        return None
    hour = (degrees(atan2(sin_v, cos_v)) % 360) / 15.0
    return _part_of_day(hour)


def state_concise_narrative_topk(row: pd.Series, allowed_features: Sequence[str]) -> dict:
    """Concise (v3) narrative mentioning ONLY facts derivable from ``allowed_features``.

    The current-activity anchor (``state``) is always stated so the question
    makes sense; every other fact is gated on its source feature being in
    ``allowed_features``. In particular ``elapsed_minutes`` is shown only
    when it is allowed, and no feature outside the subset leaks into text.
    """
    allowed = set(allowed_features)
    state = str(row.get("state", "between_events"))
    out: dict = {}

    if "age_days" in allowed and _age_months(row) is not None:
        out["baby"] = f"{_age_months(row)} months old."

    if "local_hour" in allowed:
        out["time_now"] = f"{_clock(row)} ({_part_of_day(_hour(row))})."
    elif ({"sin_hour", "cos_hour"} & allowed) and _part_of_day_from_sincos(row):
        out["time_now"] = f"{_part_of_day_from_sincos(row)} (clock time not shown)."

    # Anchor: always. Elapsed / typical-session facts only when allowed.
    if state == "sleep":
        status = "Currently napping"
        if "elapsed_minutes" in allowed:
            status += f", {_duration(row.get('elapsed_minutes'))} in"
        if "elapsed_vs_typical_session_ratio" in allowed:
            status += f", {_pct(row.get('elapsed_vs_typical_session_ratio'))} of a typical nap"
        if "typical_nap_duration_14d" in allowed:
            status += f" ({_duration(row.get('typical_nap_duration_14d'))})"
        out["status"] = status + "."
    elif state == "breastfeed":
        status = "Currently breastfeeding"
        if "elapsed_minutes" in allowed:
            status += f", {_duration(row.get('elapsed_minutes'))} in"
        if "elapsed_vs_typical_session_ratio" in allowed:
            status += f", {_pct(row.get('elapsed_vs_typical_session_ratio'))} of a typical feed"
        if "typical_breastfeed_duration_14d" in allowed:
            status += f" ({_duration(row.get('typical_breastfeed_duration_14d'))})"
        out["status"] = status + "."
    else:
        out["status"] = "Currently awake, between logged care events."

    # Wake window: only allowed pieces, judgement only if both inputs allowed.
    wake_parts = []
    if "minutes_since_sleep_end" in allowed:
        wake_parts.append(f"Awake {_duration(row.get('minutes_since_sleep_end'))} since last sleep")
    if "last_sleep_duration_min" in allowed:
        wake_parts.append(f"last sleep {_duration(row.get('last_sleep_duration_min'))}")
    if "typical_wake_window_14d" in allowed:
        wake_parts.append(f"typical wake window {_duration(row.get('typical_wake_window_14d'))}")
    if "wake_window_ratio" in allowed:
        wake_parts.append(f"{_pct(row.get('wake_window_ratio'))} used")
    if "minutes_since_morning_wake" in allowed:
        wake_parts.append(f"{_duration(row.get('minutes_since_morning_wake'))} since morning wake")
    if "minutes_since_sleep" in allowed:
        wake_parts.append(f"{_duration(row.get('minutes_since_sleep'))} since last sleep started")
    if wake_parts:
        text = "; ".join(wake_parts)
        if {"minutes_since_sleep_end", "wake_window_ratio"} <= allowed:
            text += f" -- {_wake_judgement(row)}"
        out["sleep_rhythm"] = text + "."

    # Feeding: only allowed pieces.
    feed_parts = []
    if "minutes_since_breastfeed_end" in allowed:
        feed_parts.append(f"Last breastfeed ended {_duration(row.get('minutes_since_breastfeed_end'))} ago")
    if "minutes_since_breastfeed" in allowed:
        feed_parts.append(f"last breastfeed started {_duration(row.get('minutes_since_breastfeed'))} ago")
    if "typical_feed_interval_14d" in allowed:
        feed_parts.append(f"typical feed interval {_duration(row.get('typical_feed_interval_14d'))}")
    if "feed_interval_ratio" in allowed:
        feed_parts.append(f"{_pct(row.get('feed_interval_ratio'))} elapsed")
    if feed_parts:
        text = "; ".join(feed_parts)
        if {"minutes_since_breastfeed_end", "feed_interval_ratio"} <= allowed:
            text += f" -- {_feed_judgement(row)}"
        out["feeding_rhythm"] = text + "."

    # Nappy: only allowed pieces.
    nappy_parts = []
    if "minutes_since_nappy_change" in allowed:
        nappy_parts.append(f"Last nappy change {_duration(row.get('minutes_since_nappy_change'))} ago")
    if "typical_nappy_interval_14d" in allowed:
        nappy_parts.append(f"typical interval {_duration(row.get('typical_nappy_interval_14d'))}")
    if "nappy_interval_ratio" in allowed:
        nappy_parts.append(f"{_pct(row.get('nappy_interval_ratio'))} elapsed")
    if nappy_parts:
        text = "; ".join(nappy_parts)
        if {"minutes_since_nappy_change", "nappy_interval_ratio"} <= allowed:
            text += f" -- {_nappy_judgement(row)}"
        out["nappy_rhythm"] = text + "."

    # Today / 24h / 14-day pace: only allowed pieces.
    today_parts = []
    if "naps_today_so_far" in allowed:
        today_parts.append(_count(row.get("naps_today_so_far"), "nap"))
    if "nap_minutes_today_so_far" in allowed:
        today_parts.append(f"{_duration(row.get('nap_minutes_today_so_far'))} of nap time")
    if "breastfeeds_today_so_far" in allowed:
        today_parts.append(_count(row.get("breastfeeds_today_so_far"), "breastfeed"))
    if "nappies_today_so_far" in allowed:
        today_parts.append(_nappies(row.get("nappies_today_so_far")))
    if "sleep_minutes_24h" in allowed:
        today_parts.append(f"sleep last 24h: {_duration(row.get('sleep_minutes_24h'))}")
    if "breastfeed_count_24h" in allowed:
        today_parts.append(f"{_count(row.get('breastfeed_count_24h'), 'breastfeed')} in last 24h")
    if "nappy_count_24h" in allowed:
        today_parts.append(f"{_count(row.get('nappy_count_24h'), 'nappy change')} in last 24h")
    pace_parts = []
    if "recent_14d_naps_per_day" in allowed:
        pace_parts.append(f"{_num(row.get('recent_14d_naps_per_day'))} naps")
    if "recent_14d_feeds_per_day" in allowed:
        pace_parts.append(f"{_num(row.get('recent_14d_feeds_per_day'))} feeds")
    if "recent_14d_nappies_per_day" in allowed:
        pace_parts.append(f"{_num(row.get('recent_14d_nappies_per_day'))} nappies")
    if today_parts or pace_parts:
        text = "; ".join(today_parts)
        if pace_parts:
            text += ("; " if text else "") + "14-day pace: " + ", ".join(pace_parts) + " per day"
        out["today_and_24h"] = text + "."

    # Other recency / counts.
    other_parts = []
    if "minutes_since_any_event" in allowed:
        other_parts.append(f"{_duration(row.get('minutes_since_any_event'))} since any event")
    if "other_feed_count_3h" in allowed:
        other_parts.append(f"{_count(row.get('other_feed_count_3h'), 'other feed')} in last 3h")
    if other_parts:
        out["other_rhythm"] = "; ".join(other_parts) + "."

    # Recent sequence only when a sequence feature is allowed.
    if {"last_event_code", "prev_event_code"} & allowed:
        out["recent_sequence"] = f"Recent events, oldest first: {row.get('recent_events_text') or 'none recorded'}."
    return out


# --- 3c. focused narrative (Iteration 4: Top-10 + session durations) --------


def _first_num(row: pd.Series, *names: str) -> int | float | None:
    """First non-missing ``_num`` among ``names`` (canonical ``*_14d`` first)."""
    for name in names:
        if name in row.index:
            value = _num(row.get(name))
            if value is not None:
                return value
    return None


def _window_label_text(window_label: str) -> str:
    """Normalise a window label to e.g. ``"7-day typical"`` / ``"all-history typical"``."""
    label = str(window_label).strip()
    if label in ("", "None", "all", "full", "full-history"):
        return "all-history typical"
    if label.endswith(" typical"):
        return label
    if label.isdigit():
        return f"{label}-day typical"
    return f"{label} typical"


def _seq_compact_last2(text) -> str:
    """Compact form of only the last 2 events in ``recent_events_text``."""
    if not text or text == "none recorded":
        return "none"
    abbrev = {"sleep": "s", "breastfeed": "bf", "nappy_change": "np", "other_feed": "of"}
    parts = []
    for chunk in str(text).split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        words = chunk.split()
        label = abbrev.get(words[0], words[0][:2])
        time = words[1].split("-")[0] if len(words) > 1 else ""
        parts.append(f"{label}{time}" if time else label)
    return " ".join(parts[-2:]) or "none"


def state_focused_narrative(
    row: pd.Series, *, include_baselines: bool = True, window_label: str = "14-day",
) -> dict:
    """Concise narrative restricted to the Iteration-3 Top-10 consensus facts
    plus the three session-duration facts dropped by Top-10
    (``elapsed_vs_typical_session_ratio``, ``typical_nap_duration_14d``,
    ``typical_breastfeed_duration_14d``), clock time, and the last 2 events.

    With ``include_baselines=False`` (the ``3h_only`` ultra-recent variant)
    only immediate recency and the current session are shown: age, clock
    time, status with ``elapsed_minutes`` only, the three ``minutes_since_*``
    recencies, 3h event counts and the last 2 events -- no typical
    durations, ratios or per-day pace. With ``include_baselines=True`` the
    same facts are shown plus the personal rolling baselines and ratios,
    labelled with ``window_label`` (e.g. ``"7-day"`` -> ``"7-day typical"``).
    Baseline columns are read from the canonical ``*_14d`` / ``recent_14d_*``
    names (whose values reflect the requested window) with generic
    ``typical_*`` / ``recent_*_per_day`` fallbacks.
    """
    state = str(row.get("state", "between_events"))
    label = _window_label_text(window_label)
    elapsed = _num(row.get("elapsed_minutes"))
    elapsed_ratio = _num(row.get("elapsed_vs_typical_session_ratio"))
    typ_nap = _first_num(row, "typical_nap_duration_14d", "typical_nap_duration")
    typ_bf = _first_num(row, "typical_breastfeed_duration_14d", "typical_breastfeed_duration")
    typ_wake = _first_num(row, "typical_wake_window_14d", "typical_wake_window")
    typ_feed = _first_num(row, "typical_feed_interval_14d", "typical_feed_interval")
    typ_nappy = _first_num(row, "typical_nappy_interval_14d", "typical_nappy_interval")
    wake_ratio = _num(row.get("wake_window_ratio"))
    feed_ratio = _num(row.get("feed_interval_ratio"))
    nappy_ratio = _num(row.get("nappy_interval_ratio"))

    if state == "sleep":
        status = "Currently napping"
        if elapsed is not None:
            status += f", {_duration(elapsed)} in"
        if include_baselines:
            if elapsed_ratio is not None:
                status += f", {_pct(elapsed_ratio)} of a typical nap"
            if typ_nap is not None:
                status += f" ({_duration(typ_nap)})"
        status += "."
    elif state == "breastfeed":
        status = "Currently breastfeeding"
        if elapsed is not None:
            status += f", {_duration(elapsed)} in"
        if include_baselines:
            if elapsed_ratio is not None:
                status += f", {_pct(elapsed_ratio)} of a typical feed"
            if typ_bf is not None:
                status += f" ({_duration(typ_bf)})"
        status += "."
    else:
        status = "Currently awake, between logged care events."

    sleep_rhythm = f"Awake {_duration(row.get('minutes_since_sleep_end'))} since last sleep"
    if include_baselines:
        sleep_rhythm += f"; {label} wake window {_duration(typ_wake)} ({_pct(wake_ratio)} used)"
        if wake_ratio is not None:
            sleep_rhythm += f" -- {_wake_judgement(row)}"
    sleep_rhythm += "."

    feeding_rhythm = f"Last breastfeed ended {_duration(row.get('minutes_since_breastfeed_end'))} ago"
    if include_baselines:
        feeding_rhythm += f"; {label} feed interval {_duration(typ_feed)} ({_pct(feed_ratio)} elapsed)"
        if feed_ratio is not None:
            feeding_rhythm += f" -- {_feed_judgement(row)}"
    feeding_rhythm += "."

    nappy_rhythm = f"Last nappy change {_duration(row.get('minutes_since_nappy_change'))} ago"
    if include_baselines:
        nappy_rhythm += f"; {label} nappy interval {_duration(typ_nappy)} ({_pct(nappy_ratio)} elapsed)"
        if nappy_ratio is not None:
            nappy_rhythm += f" -- {_nappy_judgement(row)}"
    nappy_rhythm += "."

    out: dict = {
        "baby": f"{_age_months(row)} months old." if _age_months(row) is not None else "Age unknown.",
        "time_now": f"{_clock(row)} ({_part_of_day(_hour(row))}).",
        "status": status,
        "sleep_rhythm": sleep_rhythm,
        "feeding_rhythm": feeding_rhythm,
        "nappy_rhythm": nappy_rhythm,
        "recent_3h": (
            f"Last 3h: {_count(row.get('sleep_count_3h'), 'sleep')}, "
            f"{_count(row.get('breastfeed_count_3h'), 'breastfeed')}, "
            f"{_nappies(row.get('nappy_change_count_3h'))}, "
            f"{_count(row.get('other_feed_count_3h'), 'other feed')}."
        ),
    }
    if include_baselines:
        def _pace(value) -> str:
            return f"{value:g}" if value is not None else "unknown"
        out["pace"] = (
            f"{label} pace: {_pace(_first_num(row, 'recent_14d_naps_per_day', 'recent_naps_per_day'))} naps, "
            f"{_pace(_first_num(row, 'recent_14d_feeds_per_day', 'recent_feeds_per_day'))} feeds, "
            f"{_pace(_first_num(row, 'recent_14d_nappies_per_day', 'recent_nappies_per_day'))} nappies per day."
        )
    out["recent_sequence"] = (
        f"Recent events (last 2, oldest first): {_seq_compact_last2(row.get('recent_events_text'))}."
    )
    return out


# --- 4. verbose narrative ----------------------------------------------------


def _remaining_text(row: pd.Series) -> str:
    elapsed = _num(row.get("elapsed_minutes"))
    typical = _num(row.get("typical_nap_duration_14d") if row.get("state") == "sleep"
                   else row.get("typical_breastfeed_duration_14d"))
    if elapsed is None or typical is None:
        return ""
    remaining = typical - elapsed
    if remaining > 0:
        return f" Roughly {_duration(remaining)} of a typical session may remain."
    return f" It has already run {_duration(-remaining)} longer than a typical session."


def state_verbose_narrative(row: pd.Series) -> dict:
    """Rich prose: exact numbers plus what each one means for her routine."""
    state = str(row.get("state", "between_events"))
    age = _age_months(row)
    if state == "sleep":
        status = (
            f"The baby is currently asleep in a nap that has been going for "
            f"{_duration(row.get('elapsed_minutes'))}, which is "
            f"{_pct(row.get('elapsed_vs_typical_session_ratio'))} of her 14-day typical nap length "
            f"of {_duration(row.get('typical_nap_duration_14d'))} -- {_elapsed_judgement(row)}."
            f"{_remaining_text(row)} "
            "The next_activity and time_to_next questions ask what happens AFTER this nap ends, "
            "so a second nap does not immediately follow a nap; after waking she typically needs "
            "a nappy change or a feed rather than another nap."
        )
    elif state == "breastfeed":
        status = (
            f"The baby is currently breastfeeding, {_duration(row.get('elapsed_minutes'))} into the feed, "
            f"which is {_pct(row.get('elapsed_vs_typical_session_ratio'))} of her 14-day typical feed length "
            f"of {_duration(row.get('typical_breastfeed_duration_14d'))} -- {_elapsed_judgement(row)}."
            f"{_remaining_text(row)} "
            "The next_activity and time_to_next questions ask what happens AFTER this feed ends, "
            "so another breastfeed does not immediately follow."
        )
    else:
        status = (
            "The baby is currently awake and between logged care events, so the forecast is "
            "from now. What happens next depends mainly on how long she has been awake, how long "
            "it has been since her last feed and her last nappy change, and what her routine "
            "has looked like today and over the last two weeks."
        )
    return {
        "baby": (
            f"This is a baby of about {age} months" if age is not None else "The baby's age is unknown"
        ) + f", and it is {_clock(row)} ({_part_of_day(_hour(row))}).",
        "time_now": (
            f"It is {_clock(row)}, in the {_part_of_day(_hour(row))}. "
            f"She has been up for the day for {_duration(row.get('minutes_since_morning_wake'))} "
            "since her last night sleep ended."
        ),
        "status": status,
        "sleep_rhythm": (
            f"She has been awake for {_duration(row.get('minutes_since_sleep_end'))} since her last sleep, "
            f"which lasted {_duration(row.get('last_sleep_duration_min'))}. Her 14-day typical wake window "
            f"is {_duration(row.get('typical_wake_window_14d'))}, so she is "
            f"{_pct(row.get('wake_window_ratio'))} of the way through a typical wake window -- "
            f"{_wake_judgement(row)}. "
            + (
                "She is unlikely to need a nap immediately."
                if (_num(row.get("wake_window_ratio")) or 1) < 0.5
                else "A nap is becoming plausible as the window runs out."
                if (_num(row.get("wake_window_ratio")) or 0) >= 0.8
                else "She is in the middle of a typical wake window, so a nap is not yet pressing."
            )
        ),
        "feeding_rhythm": (
            f"Her last breastfeed ended {_duration(row.get('minutes_since_breastfeed_end'))} ago. "
            f"Her 14-day typical feed interval is {_duration(row.get('typical_feed_interval_14d'))}, "
            f"so {_pct(row.get('feed_interval_ratio'))} of a typical interval has elapsed -- "
            f"{_feed_judgement(row)}. "
            + (
                "A breastfeed is likely soon."
                if (_num(row.get("feed_interval_ratio")) or 0) >= 1.0
                else "A feed is not yet pressing."
            )
        ),
        "nappy_rhythm": (
            f"Her last nappy change was {_duration(row.get('minutes_since_nappy_change'))} ago. "
            f"Her 14-day typical nappy interval is {_duration(row.get('typical_nappy_interval_14d'))}, "
            f"so {_pct(row.get('nappy_interval_ratio'))} of a typical interval has elapsed -- "
            f"{_nappy_judgement(row)}. "
            + (
                "A nappy change is likely soon."
                if (_num(row.get("nappy_interval_ratio")) or 0) >= 1.0
                else "A nappy change is not yet pressing."
            )
        ),
        "today_and_24h": (
            f"So far today she has had {_count(row.get('naps_today_so_far'), 'nap')} totalling "
            f"{_duration(row.get('nap_minutes_today_so_far'))}, "
            f"{_count(row.get('breastfeeds_today_so_far'), 'breastfeed')} and "
            f"{_nappies(row.get('nappies_today_so_far'))}. "
            f"In the last 24 hours she has slept {_duration(row.get('sleep_minutes_24h'))} in total. "
            f"Over the last 14 days her daily pace has been about "
            f"{_num(row.get('recent_14d_naps_per_day'))} naps, "
            f"{_num(row.get('recent_14d_feeds_per_day'))} breastfeeds and "
            f"{_num(row.get('recent_14d_nappies_per_day'))} nappy changes per day, "
            "which is the baseline her routine today should be read against."
        ),
        "recent_sequence": (
            "Her most recent logged events, oldest first, were: "
            f"{row.get('recent_events_text') or 'none recorded'}. "
            "This sequence shows the immediate run-up to the current moment, including any "
            "session still in progress."
        ),
    }


# --- shared questions / postprocess (moved from run_iter1_features.py) ------


def engineered_questions(row: pd.Series) -> dict[str, Choice]:
    """Engineered Choice questions with an unambiguous anchor and fallback."""
    state = row["state"]
    if state == "sleep":
        anchor = "after the current nap ends"
        anchor_note = (
            "The anchor is the end of the current nap. next_activity and time_to_next ask what "
            "happens AFTER this nap ends — a second nap does not immediately follow a nap."
        )
    elif state == "breastfeed":
        anchor = "after the current breastfeed ends"
        anchor_note = (
            "The anchor is the end of the current breastfeed. next_activity and time_to_next ask "
            "what happens AFTER this feed ends — another breastfeed does not immediately follow."
        )
    else:
        anchor = "from now"
        anchor_note = (
            "The baby is awake and between logged care events. The anchor is NOW; predict what "
            "happens starting from now."
        )
    questions: dict[str, Choice] = {
        "next_activity": Choice(
            instructions=(
                f"{anchor_note} Forecast the first logged care event within {HORIZON} minutes {anchor}, "
                "based on the current state and the baby's personal routine facts. "
                f"Use no_care_event_within_{HORIZON}m if no nap, nappy change, or breastfeed begins in the window."
            ),
            criteria={
                "nap": "A daytime sleep (nap) begins first, after the anchor.",
                "nappy_change": "A nappy change occurs first, after the anchor.",
                "breastfeed": "Breastfeeding begins first, after the anchor.",
                f"no_care_event_within_{HORIZON}m": (
                    f"No nap, nappy change, or breastfeed begins within {HORIZON} minutes {anchor}."
                ),
            },
        ),
        "time_to_next": Choice(
            instructions=(
                f"{anchor_note} Forecast how long after the anchor ({anchor}) the first logged care "
                "event begins, based on the current state and the baby's personal routine facts."
            ),
            criteria={
                "0_to_15": "The first care event begins within 15 minutes after the anchor.",
                "15_to_30": "The first care event begins after 15 and within 30 minutes after the anchor.",
                "30_to_60": "The first care event begins after 30 and within 60 minutes after the anchor.",
                "over_60": "The first care event begins after more than 60 minutes after the anchor.",
            },
        ),
    }
    if state != "between_events":
        questions["ending"] = Choice(
            instructions=(
                "Forecast how much time remains in the activity currently in progress, "
                "using its elapsed time versus the baby's typical duration for this kind of session."
            ),
            criteria={
                "0_to_5": "The current activity ends within 5 minutes.",
                "5_to_15": "The current activity ends after 5 and within 15 minutes.",
                "15_to_30": "The current activity ends after 15 and within 30 minutes.",
                "over_30": "The current activity ends after more than 30 minutes.",
            },
        )
    return questions


def engineered_postprocess(answers, row: pd.Series) -> dict[str, dict[str, float]]:
    """Extract probabilities, mapping the renamed fallback back to ``play``."""
    out: dict[str, dict[str, float]] = {}
    for target, classes in TARGETS.items():
        if target not in answers or target not in row.index or pd.isna(row[target]):
            continue
        answer = answers[target]
        probs = answer.get("probabilities") if isinstance(answer, dict) else getattr(answer, "probabilities", None)
        if not probs:
            continue
        values = {cls: float(probs.get(cls, 0.0)) for cls in classes}
        if target == "next_activity":
            fallback = probs.get(f"no_care_event_within_{HORIZON}m", 0.0)
            values["play"] = float(probs.get("play", 0.0)) + float(fallback)
        total = sum(values.values())
        if total > 0:
            out[target] = {cls: value / total for cls, value in values.items()}
    return out
