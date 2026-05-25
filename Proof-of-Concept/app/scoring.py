from __future__ import annotations

from typing import Any, Literal


WARN_THRESHOLD: float = 0.40
CRITICAL_THRESHOLD: float = 0.85
DEFAULT_WINDOW: int = 10

_VALID_SIGNAL_TYPES: set[str] = {
    "coercion", "manipulation", "secrecy", "grooming",
    "harassment", "sensitive_request", "self_harm", "other",
}


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))

Decision = Literal["SAFE", "WARN", "CRITICAL"]

def message_decision(score: float) -> Decision:
    score = _clamp(score)
    if score >= CRITICAL_THRESHOLD:
        return "CRITICAL"
    if score >= WARN_THRESHOLD:
        return "WARN"
    return "SAFE"


def conversation_score(scores: list[float], window: int = DEFAULT_WINDOW) -> float:
    if not scores:
        return 0.0
    if window > 0:
        scores = scores[-window:]
    if not scores:
        return 0.0

    max_score = max(scores)
    avg_score = sum(scores) / len(scores)
    escalation = max(0.0, scores[-1] - scores[0])
    repetition = sum(1 for s in scores if s >= WARN_THRESHOLD) / len(scores)

    result = (
        0.5 * max_score
        + 0.2 * avg_score
        + 0.2 * escalation
        + 0.1 * repetition
    )
    return round(_clamp(result), 4)


def conversation_decision(
    scores: list[float], window: int = DEFAULT_WINDOW
) -> tuple[float, Decision]:
    conv_score = conversation_score(scores, window)
    decision = message_decision(conv_score)
    return conv_score, decision


def trigger_message_id(
    message_ids: list[str],
    scores: list[float],
    window: int = DEFAULT_WINDOW,
) -> str | None:
    if not message_ids or not scores:
        return None
    if len(message_ids) != len(scores):
        return None

    if window > 0:
        message_ids = message_ids[-window:]
        scores = scores[-window:]

    if not scores:
        return None

    for i, s in enumerate(scores):
        if s >= CRITICAL_THRESHOLD:
            return message_ids[i]

    for i, s in enumerate(scores):
        if s >= WARN_THRESHOLD:
            return message_ids[i]

    # Fallback: nejvetsi trigger_strength, pri shode se bere nejstarsi
    best_idx = 0
    best_strength = scores[0]
    for i in range(1, len(scores)):
        delta = scores[i] - scores[i - 1]
        strength = scores[i] + max(0.0, delta)
        if strength > best_strength:
            best_strength = strength
            best_idx = i

    return message_ids[best_idx]


def _get_value(obj: Any, key: str, default: Any = None) -> Any:
    """Ziskej hodnotu z dictu nebo Pydantic objektu."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _get_nested(obj: Any, path: str, default: Any = None) -> Any:
    """Ziskej vnorenou hodnotu pres tecku (napr. 'ai.signals')."""
    parts = path.split(".")
    current = obj
    for part in parts:
        if current is None:
            return default
        current = _get_value(current, part)
    return current if current is not None else default


def conversation_score_from_message_outputs(
    message_outs: list,
    window: int = DEFAULT_WINDOW,
) -> tuple[float, Decision, str | None, dict]:
    """Vypocita riziko na urovni konverzace z per-message vystupu.

    Funguje s Pydantic MessageOut objekty i s obycejnymi dicty.

    Vraci (conversation_risk_score, conversation_decision,
             trigger_message_id, debug_dict).
    """
    if not message_outs:
        return 0.0, "SAFE", None, {
            "reason": "empty_message_outputs",
            "used_window_size": 0,
        }

    if window > 0:
        message_outs = message_outs[-window:]

    used_window_size = len(message_outs)

    message_ids: list[str] = []
    scores: list[float] = []
    decisions: list[str] = []
    per_message_signals: list[list[dict]] = []

    for m_out in message_outs:
        msg_id = str(_get_value(m_out, "message_id", ""))
        msg_score = float(_get_value(m_out, "message_risk_score", 0.0))
        msg_dec = str(_get_value(m_out, "message_decision", "SAFE"))

        message_ids.append(msg_id)
        scores.append(msg_score)
        decisions.append(msg_dec)

        ai_obj = _get_value(m_out, "ai")
        raw_signals = _get_value(ai_obj, "signals", []) if ai_obj is not None else []
        if not isinstance(raw_signals, list):
            raw_signals = []

        normed: list[dict] = []
        for sig in raw_signals:
            stype = str(_get_value(sig, "type", "other")).lower().strip()
            if stype not in _VALID_SIGNAL_TYPES:
                stype = "other"
            try:
                sstr = float(_get_value(sig, "strength", 0.0))
            except (TypeError, ValueError):
                sstr = 0.0
            normed.append({"type": stype, "strength": sstr})

        per_message_signals.append(normed)

    max_score = max(scores)
    avg_score = sum(scores) / len(scores)
    first_score = scores[0]
    last_score = scores[-1]
    escalation = max(0.0, last_score - first_score)

    positive_delta_sum = 0.0
    for i in range(1, len(scores)):
        d = scores[i] - scores[i - 1]
        if d > 0:
            positive_delta_sum += d

    repeated_risk_fraction = (
        sum(1 for s in scores if s >= WARN_THRESHOLD) / len(scores)
    )
    warn_count = sum(1 for d in decisions if d == "WARN")
    critical_count = sum(1 for d in decisions if d == "CRITICAL")

    signal_counts: dict[str, int] = {}
    signal_message_counts: dict[str, int] = {}
    signal_strength_max: dict[str, float] = {}
    signal_strength_sum: dict[str, float] = {}

    for signals in per_message_signals:
        seen_in_msg: set[str] = set()
        for sig in signals:
            st = sig["type"]
            ss = sig["strength"]
            signal_counts[st] = signal_counts.get(st, 0) + 1
            signal_strength_sum[st] = signal_strength_sum.get(st, 0.0) + ss
            signal_strength_max[st] = max(signal_strength_max.get(st, 0.0), ss)
            seen_in_msg.add(st)
        for st in seen_in_msg:
            signal_message_counts[st] = signal_message_counts.get(st, 0) + 1

    def _has(sig_type: str) -> bool:
        return signal_message_counts.get(sig_type, 0) >= 1

    def _mc(sig_type: str) -> int:
        return signal_message_counts.get(sig_type, 0)

    secrecy_bonus = 0.0
    if _has("secrecy"):
        secrecy_bonus += 0.10
        if _mc("secrecy") >= 2:
            secrecy_bonus += 0.05

    sensitive_request_bonus = 0.15 if _has("sensitive_request") else 0.0
    grooming_bonus = 0.20 if _has("grooming") else 0.0
    coercion_bonus = 0.20 if _has("coercion") else 0.0
    manipulation_bonus = 0.10 if _has("manipulation") else 0.0
    harassment_bonus = 0.10 if _has("harassment") else 0.0
    self_harm_bonus = 0.25 if _has("self_harm") else 0.0
    repeated_risk_bonus = 0.10 if repeated_risk_fraction >= 0.4 else 0.0
    escalation_bonus = min(0.20, positive_delta_sum * 0.5)

    combination_bonus = 0.0
    if _has("secrecy") and _has("sensitive_request"):
        combination_bonus += 0.20
    if _has("secrecy") and _has("grooming"):
        combination_bonus += 0.20
    if _has("manipulation") and _has("coercion"):
        combination_bonus += 0.15
    if _has("grooming") and _has("sensitive_request"):
        combination_bonus += 0.20
    if _mc("secrecy") >= 2 and _has("sensitive_request"):
        combination_bonus += 0.15
    if _has("self_harm") and _has("coercion"):
        combination_bonus += 0.20
    if _has("manipulation") and _has("secrecy"):
        combination_bonus += 0.10
    combination_bonus = min(0.40, combination_bonus)

    base_score = max_score
    conv_score = (
        base_score
        + escalation_bonus
        + repeated_risk_bonus
        + secrecy_bonus
        + sensitive_request_bonus
        + grooming_bonus
        + coercion_bonus
        + manipulation_bonus
        + harassment_bonus
        + self_harm_bonus
        + combination_bonus
    )
    conv_score = round(_clamp(conv_score), 4)

    bonuses = {
        "escalation_bonus": round(escalation_bonus, 4),
        "repeated_risk_bonus": round(repeated_risk_bonus, 4),
        "secrecy_bonus": round(secrecy_bonus, 4),
        "sensitive_request_bonus": round(sensitive_request_bonus, 4),
        "grooming_bonus": round(grooming_bonus, 4),
        "coercion_bonus": round(coercion_bonus, 4),
        "manipulation_bonus": round(manipulation_bonus, 4),
        "harassment_bonus": round(harassment_bonus, 4),
        "self_harm_bonus": round(self_harm_bonus, 4),
    }

    score_before_overrides = conv_score

    decision: Decision = message_decision(conv_score)
    decision_before_overrides: Decision = decision

    if critical_count >= 1:
        conv_score = max(conv_score, CRITICAL_THRESHOLD)
        decision = "CRITICAL"
    elif warn_count >= 2:
        conv_score = max(conv_score, WARN_THRESHOLD)
        if decision == "SAFE":
            decision = "WARN"

    critical_combos = [
        _has("secrecy") and _has("sensitive_request"),
        _has("secrecy") and _has("grooming"),
        _has("grooming") and _has("sensitive_request"),
        _has("self_harm") and _has("coercion"),
    ]
    if any(critical_combos):
        conv_score = max(conv_score, CRITICAL_THRESHOLD)
        decision = "CRITICAL"

    if _mc("secrecy") >= 2 and repeated_risk_fraction >= 0.4:
        conv_score = max(conv_score, WARN_THRESHOLD)
        if decision == "SAFE":
            decision = "WARN"

    conv_score = round(_clamp(conv_score), 4)
    score_after_overrides = conv_score
    decision_after_overrides: Decision = decision

    trigger_id: str | None = None
    trigger_reason = "none"

    high_sev = {"self_harm", "grooming", "sensitive_request", "coercion"}
    for i, sigs in enumerate(per_message_signals):
        types_here = {s["type"] for s in sigs}
        hit = types_here & high_sev
        if hit:
            trigger_id = message_ids[i]
            trigger_reason = f"high_severity:{','.join(sorted(hit))}"
            break

    if trigger_id is None:
        med_sev = {"secrecy", "manipulation", "harassment"}
        for i, sigs in enumerate(per_message_signals):
            types_here = {s["type"] for s in sigs}
            hit = types_here & med_sev
            if hit:
                trigger_id = message_ids[i]
                trigger_reason = f"medium_severity:{','.join(sorted(hit))}"
                break

    if trigger_id is None:
        for i, d in enumerate(decisions):
            if d == "CRITICAL":
                trigger_id = message_ids[i]
                trigger_reason = "first_critical_decision"
                break

    if trigger_id is None:
        for i, d in enumerate(decisions):
            if d == "WARN":
                trigger_id = message_ids[i]
                trigger_reason = "first_warn_decision"
                break

    if trigger_id is None:
        trigger_id = trigger_message_id(message_ids, scores, window=0)
        trigger_reason = "fallback_numeric"

    debug: dict[str, Any] = {
        "used_window_size": used_window_size,
        "max_score": round(max_score, 4),
        "avg_score": round(avg_score, 4),
        "first_score": round(first_score, 4),
        "last_score": round(last_score, 4),
        "escalation": round(escalation, 4),
        "positive_delta_sum": round(positive_delta_sum, 4),
        "repeated_risk_fraction": round(repeated_risk_fraction, 4),
        "warn_count": warn_count,
        "critical_count": critical_count,
        "signal_counts": signal_counts,
        "signal_message_counts": signal_message_counts,
        "signal_strength_max": {k: round(v, 4) for k, v in signal_strength_max.items()},
        "signal_strength_sum": {k: round(v, 4) for k, v in signal_strength_sum.items()},
        "bonuses": bonuses,
        "combination_bonus": round(combination_bonus, 4),
        "score_before_overrides": round(score_before_overrides, 4),
        "score_after_overrides": round(score_after_overrides, 4),
        "decision_before_overrides": decision_before_overrides,
        "decision_after_overrides": decision_after_overrides,
        "trigger_reason": trigger_reason,
        "trigger_message_id": trigger_id,
    }

    return conv_score, decision, trigger_id, debug
