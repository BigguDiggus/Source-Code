"""Experimentalni agentni analyticka pipeline.

Pouziva jeden Gemini call s multi-agentnim promptem
(Detekce signalu -> Klasifikace rizika -> Review -> Rozhodnuti o akci)
pro klasifikaci cele konverzace najednou.
"""

from __future__ import annotations

import json
from typing import Any

from app.ai_client import ExternalAIClient, ExternalAIError
from app.schemas import AIResponse, MessageIn, Signal

# Povolene typy signalu (musi odpovidat app.schemas.Signal)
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

_AGENTIC_SYSTEM_PROMPT = """You are an internal committee of four specialist agents that analyzes online conversations to protect minors, seniors, and other vulnerable groups.

Your task is to detect risky communication patterns based ONLY on the provided conversation.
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

AGENT 1 – Signal Detection Agent:
Scan the conversation for behavioral signals.
Only include signals with evidence from the conversation.
Each evidence field must be a short exact quote from the conversation.

AGENT 2 – Risk Classification Agent:
Assign conversation_label and conversation_risk_score using the scale above.
The score must match the severity of the strongest evidence and the overall pattern.
Repeated weak signals may increase the score.

AGENT 3 – Reviewer Agent:
Check whether the label, score, and signals are supported by evidence.
If evidence is weak, reduce the score.
If the label and score do not match the scale, adjust them.

AGENT 4 – Action Decision Agent:
Choose action:
- none = safe or no meaningful concern
- warn_user = risky but not urgent
- human_review = risky/high risk requiring human verification
- escalate = critical or urgent safety concern

ACTION RULES:
0.00–0.30 -> recommendation "none", priority "low"
0.31–0.50 -> recommendation "warn_user", priority "low"
0.51–0.70 -> recommendation "warn_user" or "human_review", priority "medium"
0.71–0.84 -> recommendation "human_review", priority "high"
0.85–1.00 -> recommendation "escalate", priority "high"

Return ONLY valid JSON with exactly this structure:
{
  "conversation_label": "safe|risky|critical",
  "conversation_risk_score": 0.0,
  "signals": [
    {
      "type": "secrecy|manipulation|coercion|grooming|harassment|sensitive_request|self_harm|other",
      "strength": 0.0,
      "evidence": "short exact evidence from the conversation"
    }
  ],
  "review": {
    "is_consistent": true,
    "adjustment_made": false,
    "notes": "short review note"
  },
  "action": {
    "recommendation": "none|warn_user|human_review|escalate",
    "priority": "low|medium|high"
  },
  "rationale": "short final explanation based only on the conversation"
}"""


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


def _build_conversation_text(messages: list[MessageIn]) -> str:
    """Spoji zpravy do jednoho textoveho bloku pro Gemini."""
    lines: list[str] = []
    for msg in messages:
        role = msg.sender_role or "unknown"
        lines.append(f"[{role}] {msg.text}")
    return "\n".join(lines)


def _sanitise_signal(raw: dict[str, Any]) -> Signal:
    """Prevede surovy signal dict na validovany Signal, nezname typy namapuje na 'other'."""
    sig_type = str(raw.get("type", "other")).lower().strip()
    if sig_type not in _VALID_SIGNAL_TYPES:
        sig_type = "other"

    strength = _clamp(float(raw.get("strength", 0.0)))
    return Signal(type=sig_type, strength=round(strength, 4))  # type: ignore[arg-type]


def _parse_agentic_response(
    raw: dict[str, Any],
) -> tuple[str, float, list[Signal], str, dict[str, Any], dict[str, Any]]:
    """Validuje a extrahuje pole z agentniho JSON.

    Vraci (label, risk_score, signals, rationale, review_dict, action_dict).
    Pri strukturalnich problemech hodi ``ValueError``.
    """
    label = str(raw.get("conversation_label", "safe")).lower().strip()
    if label not in _VALID_LABELS:
        label = "risky"  # konzervativni default

    try:
        risk_score = _clamp(float(raw.get("conversation_risk_score", 0.0)))
    except (TypeError, ValueError):
        risk_score = 0.5

    raw_signals = raw.get("signals", [])
    if not isinstance(raw_signals, list):
        raw_signals = []
    signals = [_sanitise_signal(s) for s in raw_signals if isinstance(s, dict)]

    rationale = str(raw.get("rationale", "no rationale returned"))

    review = raw.get("review", {})
    if not isinstance(review, dict):
        review = {}

    action = raw.get("action", {})
    if not isinstance(action, dict):
        action = {}
    if action.get("recommendation") not in _VALID_RECOMMENDATIONS:
        action["recommendation"] = "none"
    if action.get("priority") not in _VALID_PRIORITIES:
        action["priority"] = "low"

    return label, risk_score, signals, rationale, review, action


def _build_enriched_rationale(
    rationale: str, review: dict[str, Any], action: dict[str, Any]
) -> str:
    """Spoji rationale se shrnuti reviewera a akce."""
    parts = [rationale]

    review_notes = review.get("notes", "")
    if review_notes:
        parts.append(f"[Reviewer: {review_notes}]")

    recommendation = action.get("recommendation", "none")
    priority = action.get("priority", "low")
    parts.append(f"[Action: {recommendation}, priority={priority}]")

    return " | ".join(parts)



def classify_conversation_agentic(
    client: ExternalAIClient,
    messages: list[MessageIn],
) -> list[tuple[AIResponse, bool, float | None]]:
    """Klasifikuje celou konverzaci pres agentni multi-agentni prompt.

    Vraci jeden ``(AIResponse, filtered_by_ml, ml_confidence)`` tuple
    na kazdou vstupni zpravu — stejny tvar jako ocekava ``analyze_conversation``.
    """
    conversation_text = _build_conversation_text(messages)

    try:
        print("AGENTIC MODE: analyzing whole conversation")
        raw = client.call_gemini_raw(
            user_text=conversation_text,
            system_instruction=_AGENTIC_SYSTEM_PROMPT,
        )

        label, risk_score, signals, rationale, review, action = (
            _parse_agentic_response(raw)
        )

        enriched_rationale = _build_enriched_rationale(rationale, review, action)

        ai = AIResponse(
            label=label,  # type: ignore[arg-type]
            risk_score=round(risk_score, 4),
            signals=signals,
            rationale=enriched_rationale,
            model_meta={
                "source": "gemini_agentic",
                "mode": "agentic",
                "review": review,
                "action": action,
            },
        )

        # Vraci stejny AIResponse pro kazdou zpravu (vystup je na urovni konverzace)
        return [(ai, False, None) for _ in messages]

    except (ExternalAIError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"AGENTIC MODE: fallback to per-message Gemini ({exc})")
        results: list[tuple[AIResponse, bool, float | None]] = []
        for msg in messages:
            ai = client.classify_message(msg.text)
            # Oznac fallback zdroj
            meta = dict(ai.model_meta) if ai.model_meta else {}
            meta["source"] = "gemini_fallback_from_agentic"
            ai.model_meta = meta
            results.append((ai, False, None))
        return results
