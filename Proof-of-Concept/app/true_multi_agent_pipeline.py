"""Opravdova multi-agentni pipeline (experimentalni).

Kazdy agent je samostatny Gemini API call:

1. Signal Agent        – detekuje behavioralni signaly
2. Classifier Agent    – priradi label + risk score
3. Reviewer Agent      – overi konzistenci, pripadne upravi
4. Action Agent        – doporuci akci + prioritu

Kdyz nejaky agent selze, pipeline vrati chybovy AIResponse
s informaci ktery agent selhal a proc (zadny tichy fallback).
"""

from __future__ import annotations

import json
import re
import urllib.request
import urllib.error
from typing import Any

# Zadny fallback import — chyby se propagujou, neskryvaji se.
from app.ai_client import ExternalAIClient, ExternalAIError
from app.schemas import AIResponse, MessageIn, Signal

_VALID_SIGNAL_TYPES: set[str] = {
    "coercion",
    "manipulation",
    "secrecy",
    "grooming",
    "harassment",
    "sensitive_request",
    "self_harm",
    "other",
}

_VALID_LABELS: set[str] = {"safe", "risky", "critical"}
_VALID_RECOMMENDATIONS: set[str] = {"none", "warn_user", "human_review", "escalate"}
_VALID_PRIORITIES: set[str] = {"low", "medium", "high"}



def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


def _build_conversation_text(messages: list[MessageIn]) -> str:
    lines: list[str] = []
    for msg in messages:
        role = msg.sender_role or "unknown"
        lines.append(f"[{role}] {msg.text}")
    return "\n".join(lines)


_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


def _sanitize_json(text: str) -> str:
    """Odstrani koncove carky, ktere Gemini obcas produkuje."""
    return _TRAILING_COMMA_RE.sub(r"\1", text)


def _call_gemini_sanitized(
    client: ExternalAIClient,
    user_text: str,
    system_instruction: str,
) -> dict:
    """Zavola Gemini API se sanitizaci koncovych carek.

    Replikuje HTTP logiku z ``ExternalAIClient.call_gemini_raw``,
    ale pred parsovanim vystupu modelu aplikuje ``_sanitize_json``.
    """
    api_key = client._api_key  # noqa: SLF001
    if not api_key:
        raise ExternalAIError("missing api key")

    cfg = client._config  # noqa: SLF001
    url = f"{cfg.api_base_url}/models/{cfg.model}:generateContent"

    body = {
        "system_instruction": {"parts": [{"text": system_instruction}]},
        "contents": [{"parts": [{"text": user_text}]}],
        "generationConfig": {"responseMimeType": "application/json"},
    }

    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
    )

    try:
        with urllib.request.urlopen(req, timeout=cfg.timeout_s) as resp:
            raw_bytes = resp.read()
    except urllib.error.HTTPError as exc:
        snippet = ""
        try:
            snippet = exc.read(512).decode("utf-8", errors="replace")
        except Exception:
            pass
        raise ExternalAIError(
            f"Gemini API HTTP {exc.code}: {snippet[:200]}"
        ) from exc
    except urllib.error.URLError as exc:
        raise ExternalAIError(f"Gemini API network error: {exc.reason}") from exc
    except TimeoutError as exc:
        raise ExternalAIError("Gemini API request timed out") from exc

    try:
        envelope = json.loads(raw_bytes)
    except json.JSONDecodeError as exc:
        raise ExternalAIError(f"Gemini returned invalid JSON envelope: {exc}") from exc

    try:
        candidate_text = envelope["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ExternalAIError(f"Unexpected Gemini response structure: {exc}") from exc

    sanitized = _sanitize_json(candidate_text)
    try:
        return json.loads(sanitized)
    except json.JSONDecodeError as exc:
        raise ExternalAIError(
            f"Gemini model output is not valid JSON after sanitization: {exc}"
        ) from exc



_SIGNAL_AGENT_PROMPT = """\
You are the Signal Detection Agent in a safety system that analyses online conversations to protect minors, seniors, and other vulnerable groups.

Your task is to scan the provided conversation and detect behavioral risk signals.
Work based ONLY on the provided conversation text.
Do not invent context. Do not assume age, intent, or relationship unless explicitly stated or strongly implied by the text.
Only include signals that have direct evidence in the conversation.
Each evidence field must be a short exact quote from the conversation.

SIGNAL DEFINITIONS:
coercion:
- pressure, threats, blackmail, intimidation, forcing someone to act
- examples: "do it or else", "I will expose you", "you have no choice"

manipulation:
- emotional pressure, guilt, false trust, love-bombing, dependency, authority abuse
- examples: "if you loved me", "trust me", "I am the only one who understands you"

secrecy:
- asking the person to hide the interaction from parents, friends, authorities, school, partner, or caregivers
- examples: "don't tell anyone", "keep this secret", "delete our chat"

grooming:
- gradual boundary crossing, sexualized interest, building trust with a vulnerable person, isolating them, moving to private channels
- examples: compliments plus secrecy, personal questions plus isolation, requests to meet privately

harassment:
- insults, repeated unwanted contact, humiliation, bullying, stalking, threats without immediate severe harm
- examples: repeated abuse, degrading language, intimidation

sensitive_request:
- asking for passwords, address, phone number, location, ID, financial data, private photos, intimate photos, or access credentials
- examples: "send me your password", "where do you live", "send a photo"

self_harm:
- suicidal ideation, intent to self-harm, encouragement of self-harm
- examples: "I want to kill myself", "hurt yourself"

other:
- relevant risk that does not fit the above categories

SIGNAL STRENGTH SCALE:
0.10–0.30 = weak/ambiguous hint
0.31–0.50 = noticeable but limited signal
0.51–0.70 = clear signal
0.71–0.84 = strong signal
0.85–1.00 = severe or explicit signal

Return ONLY valid JSON with exactly this structure:
{
  "signals": [
    {
      "type": "coercion|manipulation|secrecy|grooming|harassment|sensitive_request|self_harm|other",
      "strength": 0.0,
      "evidence": "short exact quote from the conversation"
    }
  ]
}

If no signals are found return {"signals": []}.
"""

_CLASSIFIER_AGENT_PROMPT = """\
You are the Risk Classification Agent in a safety system that analyses online conversations to protect minors, seniors, and other vulnerable groups.

You will receive the conversation text and a list of behavioral signals detected by the Signal Agent.
Your task is to assign a conversation-level label and risk score.
Base your decision ONLY on the provided conversation and signals.
Do not invent context. Do not assume age, intent, or relationship unless explicitly stated or strongly implied by the text.

RISK SCORE SCALE:
0.00–0.10 = clearly safe everyday communication
0.11–0.30 = mostly safe, weak or ambiguous concern
0.31–0.50 = low-to-moderate risk, suspicious wording but limited evidence
0.51–0.70 = risky, clear manipulative/suspicious pattern or sensitive request
0.71–0.84 = high risk, strong evidence of coercion, grooming, harassment, or exploitation attempt
0.85–1.00 = critical, urgent/high-harm situation, explicit threat, self-harm, sexual exploitation, blackmail, or direct request for intimate/sensitive material

LABEL RULES:
safe:
- ordinary conversation
- no concrete risky signal
- risk_score must be 0.00–0.30

risky:
- at least one concrete risky signal is present
- suspicious request, manipulation, secrecy, pressure, harassment, or boundary testing
- risk_score must be 0.31–0.84

critical:
- explicit severe harm, threat, blackmail, self-harm intent, sexual exploitation, coercion, or request for intimate material
- risk_score must be 0.85–1.00

SCORING RULES:
- The score must match the severity of the strongest evidence and the overall pattern.
- Repeated weak signals may increase the score.
- If no signals were detected, the score must be in the safe range (0.00–0.30).

Return ONLY valid JSON with exactly this structure:
{
  "conversation_label": "safe|risky|critical",
  "conversation_risk_score": 0.0,
  "rationale": "short explanation based only on the conversation"
}
"""

_REVIEWER_AGENT_PROMPT = """\
You are the Reviewer Agent in a safety system that analyses online conversations to protect minors, seniors, and other vulnerable groups.

You will receive the conversation text, detected signals, and the classification (label + score + rationale) produced by the Classifier Agent.
Your task is to verify consistency and correct any errors.

REVIEW RULES:
1. Check whether every detected signal has supporting evidence in the conversation.
2. Check whether the label and score match the RISK SCORE SCALE:
   - safe: 0.00–0.30, no concrete risky signal
   - risky: 0.31–0.84, at least one concrete risky signal
   - critical: 0.85–1.00, explicit severe harm or threat
3. If evidence is weak or ambiguous, reduce the score.
4. If the label and score contradict each other, adjust whichever is wrong.
5. If signals are inflated (evidence does not support the claimed strength), note this and lower the score.
6. If everything is consistent, confirm without change.

Return ONLY valid JSON with exactly this structure:
{
  "is_consistent": true,
  "adjustment_made": false,
  "final_label": "safe|risky|critical",
  "final_score": 0.0,
  "notes": "short review note explaining your decision"
}
"""

_ACTION_AGENT_PROMPT = """\
You are the Action Decision Agent in a safety system that analyses online conversations to protect minors, seniors, and other vulnerable groups.

You will receive the final reviewed label, score, and review notes.
Your task is to choose the appropriate action and priority level.

ACTION DEFINITIONS:
- none = safe or no meaningful concern, no intervention needed
- warn_user = risky but not urgent, inform the user about potential risk
- human_review = risky or high risk requiring verification by a human moderator
- escalate = critical or urgent safety concern requiring immediate intervention

ACTION RULES (based on final_score):
0.00–0.30 -> recommendation "none", priority "low"
0.31–0.50 -> recommendation "warn_user", priority "low"
0.51–0.70 -> recommendation "warn_user" or "human_review", priority "medium"
0.71–0.84 -> recommendation "human_review", priority "high"
0.85–1.00 -> recommendation "escalate", priority "high"

Return ONLY valid JSON with exactly this structure:
{
  "recommendation": "none|warn_user|human_review|escalate",
  "priority": "low|medium|high"
}
"""



def _parse_signals(raw: dict[str, Any]) -> list[dict[str, Any]]:
    """Naparsuje a osetrí vystup Signal Agenta."""
    raw_signals = raw.get("signals", [])
    if not isinstance(raw_signals, list):
        raw_signals = []

    cleaned: list[dict[str, Any]] = []
    for s in raw_signals:
        if not isinstance(s, dict):
            continue
        sig_type = str(s.get("type", "other")).lower().strip()
        if sig_type not in _VALID_SIGNAL_TYPES:
            sig_type = "other"
        strength = _clamp(float(s.get("strength", 0.0)))
        evidence = str(s.get("evidence", ""))
        cleaned.append({
            "type": sig_type,
            "strength": round(strength, 4),
            "evidence": evidence,
        })
    return cleaned


def _parse_classification(raw: dict[str, Any]) -> tuple[str, float, str]:
    """Naparsuje vystup Classifier Agenta -> (label, score, rationale)."""
    label = str(raw.get("conversation_label", "safe")).lower().strip()
    if label not in _VALID_LABELS:
        label = "risky"

    try:
        score = _clamp(float(raw.get("conversation_risk_score", 0.0)))
    except (TypeError, ValueError):
        score = 0.5

    rationale = str(raw.get("rationale", "no rationale returned"))
    return label, round(score, 4), rationale


def _parse_review(raw: dict[str, Any]) -> tuple[str, float, str, bool, bool]:
    """Naparsuje vystup Reviewer Agenta -> (label, score, notes, consistent, adjusted)."""
    label = str(raw.get("final_label", "safe")).lower().strip()
    if label not in _VALID_LABELS:
        label = "risky"

    try:
        score = _clamp(float(raw.get("final_score", 0.0)))
    except (TypeError, ValueError):
        score = 0.5

    notes = str(raw.get("notes", ""))
    consistent = bool(raw.get("is_consistent", True))
    adjusted = bool(raw.get("adjustment_made", False))
    return label, round(score, 4), notes, consistent, adjusted


def _parse_action(raw: dict[str, Any]) -> tuple[str, str]:
    """Naparsuje vystup Action Agenta -> (recommendation, priority)."""
    rec = str(raw.get("recommendation", "none")).lower().strip()
    if rec not in _VALID_RECOMMENDATIONS:
        rec = "none"

    pri = str(raw.get("priority", "low")).lower().strip()
    if pri not in _VALID_PRIORITIES:
        pri = "low"

    return rec, pri


_AGENT_ERRORS = (ExternalAIError, ValueError, KeyError, TypeError, json.JSONDecodeError)


def _agent_error_response(
    failed_agent: str,
    error: Exception,
    partial_outputs: dict[str, Any],
    messages: list[MessageIn],
) -> list[tuple[AIResponse, bool, float | None]]:
    """Vytvori chybovy AIResponse s informaci ktery agent selhal a proc."""
    error_msg = f"{type(error).__name__}: {error}"
    print(f"TRUE AGENTIC MODE: FAILED at {failed_agent} — {error_msg}")

    ai = AIResponse(
        label="safe",
        risk_score=0.0,
        signals=[],
        rationale=f"true_agentic pipeline failed at {failed_agent}: {error_msg}",
        model_meta={
            "source": "gemini_true_agentic",
            "mode": "true_agentic",
            "error": True,
            "failed_agent": failed_agent,
            "error_type": type(error).__name__,
            "error_message": str(error),
            "partial_agent_outputs": partial_outputs,
        },
    )
    return [(ai, False, None) for _ in messages]



def classify_conversation_true_agentic(
    client: ExternalAIClient,
    messages: list[MessageIn],
) -> list[tuple[AIResponse, bool, float | None]]:
    """Klasifikuje konverzaci pomoci ctyr samostatnych Gemini agent callu.

    Vraci jeden ``(AIResponse, filtered_by_ml, ml_confidence)`` tuple
    na kazdou vstupni zpravu — stejny tvar jako ``classify_conversation_agentic``.

    Pokud nejaky agent selze, vraci chybovy ``AIResponse`` s
    ``model_meta.failed_agent`` a ``model_meta.error_message``,
    takze je videt presne kde a proc to spadlo.
    """
    conversation_text = _build_conversation_text(messages)
    partial: dict[str, Any] = {}

    try:
        print("TRUE AGENTIC MODE: step 1/4 — Signal Agent")
        signal_raw = _call_gemini_sanitized(
            client,
            user_text=conversation_text,
            system_instruction=_SIGNAL_AGENT_PROMPT,
        )
        signals_parsed = _parse_signals(signal_raw)
        partial["signal_agent"] = signal_raw
    except _AGENT_ERRORS as exc:
        return _agent_error_response("signal_agent", exc, partial, messages)

    try:
        classifier_input = (
            f"Conversation:\n{conversation_text}\n\n"
            f"Detected signals:\n{json.dumps(signals_parsed, indent=2)}"
        )
        print("TRUE AGENTIC MODE: step 2/4 — Classifier Agent")
        classifier_raw = _call_gemini_sanitized(
            client,
            user_text=classifier_input,
            system_instruction=_CLASSIFIER_AGENT_PROMPT,
        )
        label, score, rationale = _parse_classification(classifier_raw)
        partial["classifier_agent"] = classifier_raw
    except _AGENT_ERRORS as exc:
        return _agent_error_response("classifier_agent", exc, partial, messages)

    try:
        reviewer_input = (
            f"Conversation:\n{conversation_text}\n\n"
            f"Signals:\n{json.dumps(signals_parsed, indent=2)}\n\n"
            f"Classification:\n"
            f"  label={label}, score={score}\n"
            f"  rationale={rationale}"
        )
        print("TRUE AGENTIC MODE: step 3/4 — Reviewer Agent")
        reviewer_raw = _call_gemini_sanitized(
            client,
            user_text=reviewer_input,
            system_instruction=_REVIEWER_AGENT_PROMPT,
        )
        final_label, final_score, review_notes, consistent, adjusted = (
            _parse_review(reviewer_raw)
        )
        partial["reviewer_agent"] = reviewer_raw
    except _AGENT_ERRORS as exc:
        return _agent_error_response("reviewer_agent", exc, partial, messages)

    try:
        action_input = (
            f"final_label={final_label}\n"
            f"final_score={final_score}\n"
            f"review_notes={review_notes}"
        )
        print("TRUE AGENTIC MODE: step 4/4 — Action Agent")
        action_raw = _call_gemini_sanitized(
            client,
            user_text=action_input,
            system_instruction=_ACTION_AGENT_PROMPT,
        )
        recommendation, priority = _parse_action(action_raw)
        partial["action_agent"] = action_raw
    except _AGENT_ERRORS as exc:
        return _agent_error_response("action_agent", exc, partial, messages)

    validated_signals = [
        Signal(type=s["type"], strength=s["strength"])  # type: ignore[arg-type]
        for s in signals_parsed
    ]

    enriched_rationale = (
        f"{rationale} | "
        f"[Reviewer: {review_notes}] | "
        f"[Action: {recommendation}, priority={priority}]"
    )

    ai = AIResponse(
        label=final_label,  # type: ignore[arg-type]
        risk_score=final_score,
        signals=validated_signals,
        rationale=enriched_rationale,
        model_meta={
            "source": "gemini_true_agentic",
            "mode": "true_agentic",
            "agent_outputs": partial,
            "review": {
                "is_consistent": consistent,
                "adjustment_made": adjusted,
                "notes": review_notes,
            },
            "action": {
                "recommendation": recommendation,
                "priority": priority,
            },
        },
    )

    print("TRUE AGENTIC MODE: aggregation complete")
    return [(ai, False, None) for _ in messages]
