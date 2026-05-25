from __future__ import annotations

import os

from fastapi import FastAPI

from app.agentic_pipeline import classify_conversation_agentic
from app.true_multi_agent_pipeline import classify_conversation_true_agentic
from app.ai_client import ExternalAIClient, ExternalAIClientConfig
from app.ml_filter import predict as ml_predict, SAFE_CONFIDENCE_THRESHOLD
from app.schemas import (
    AIResponse,
    ConversationIn,
    ConversationOut,
    MessageIn,
    MessageOut,
)
from app.scoring import (
    DEFAULT_WINDOW,
    conversation_decision,
    conversation_score_from_message_outputs,
    message_decision,
    trigger_message_id,
)

app = FastAPI(
    title="Early Warning PoC",
    description="Intelligent early warning system for protecting vulnerable internet users",
    version="0.1.0",
)

_client = ExternalAIClient(ExternalAIClientConfig(failure_mode="none", use_real_api=True))

# Povolene hodnoty: "hybrid" (vychozi), "gemini_only", "ml_only", "agentic", "true_agentic"
CONVERSATION_MODE: str = os.environ.get("CONVERSATION_MODE", "hybrid")


def _ensure_source_meta(ai: AIResponse, source: str) -> AIResponse:
    """Zajisti, ze ai.model_meta obsahuje pole 'source'."""
    meta = dict(ai.model_meta) if ai.model_meta else {}
    if "source" not in meta:
        meta["source"] = source
    ai.model_meta = meta
    return ai


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


def _classify_message(text: str) -> tuple[AIResponse, bool, float | None]:
    """Dvoustupnova pipeline: ML filtr -> Gemini.

    Vraci (ai_response, filtered_by_ml, ml_confidence).
    """
    ml_label, ml_conf = ml_predict(text)

    if ml_label == "safe" and ml_conf > SAFE_CONFIDENCE_THRESHOLD:
        print(f"ML FILTER: skipped Gemini (conf={ml_conf:.4f})")
        ai = AIResponse(
            label="safe",
            risk_score=0.1,
            signals=[],
            rationale="ML pre-filter classified as safe with high confidence",
            model_meta={"source": "ml_filter", "filtered": True},
        )
        return ai, True, ml_conf

    ai = _client.classify_message(text)
    ai = _ensure_source_meta(ai, "gemini")
    return ai, False, ml_conf


def _classify_gemini_only(text: str) -> tuple[AIResponse, bool, float | None]:
    """Preskoci ML filtr, posle text rovnou do Gemini."""
    ai = _client.classify_message(text)
    ai = _ensure_source_meta(ai, "gemini")
    return ai, False, None


def _classify_ml_only(text: str) -> tuple[AIResponse, bool, float | None]:
    """Pouzije pouze ML filtr, bez volani Gemini."""
    ml_label, ml_conf = ml_predict(text)

    if ml_label == "safe" and ml_conf >= SAFE_CONFIDENCE_THRESHOLD:
        ai = AIResponse(
            label="safe",
            risk_score=0.1,
            signals=[],
            rationale="ML filter classified as safe with high confidence",
            model_meta={"source": "ml_filter", "filtered": True},
        )
        return ai, True, ml_conf

    ai = AIResponse(
        label="risky",
        risk_score=round(ml_conf * 0.8, 4),
        signals=[],
        rationale="ML filter classified as suspicious",
        model_meta={"source": "ml_filter", "filtered": False},
    )
    return ai, True, ml_conf


@app.post("/analyze_message", response_model=MessageOut)
def analyze_message(message: MessageIn) -> MessageOut:
    ai, filtered, ml_conf = _classify_message(message.text)
    decision = message_decision(ai.risk_score)
    return MessageOut(
        message_id=message.message_id,
        message_risk_score=ai.risk_score,
        message_decision=decision,
        ai=ai,
        filtered_by_ml=filtered,
        ml_confidence=ml_conf,
    )


@app.post("/analyze_conversation", response_model=ConversationOut)
def analyze_conversation(conversation: ConversationIn) -> ConversationOut:
    message_outs: list[MessageOut] = []
    ml_filtered_count = 0

    if CONVERSATION_MODE in ("agentic", "true_agentic"):
        if CONVERSATION_MODE == "true_agentic":
            agentic_results = classify_conversation_true_agentic(
                _client, conversation.messages
            )
        else:
            agentic_results = classify_conversation_agentic(
                _client, conversation.messages
            )
        for msg, (ai, filtered, ml_conf) in zip(
            conversation.messages, agentic_results
        ):
            decision = message_decision(ai.risk_score)
            message_outs.append(
                MessageOut(
                    message_id=msg.message_id,
                    message_risk_score=ai.risk_score,
                    message_decision=decision,
                    ai=ai,
                    filtered_by_ml=filtered,
                    ml_confidence=ml_conf,
                )
            )
            if filtered:
                ml_filtered_count += 1
    else:
        for msg in conversation.messages:
            if CONVERSATION_MODE == "gemini_only":
                ai, filtered, ml_conf = _classify_gemini_only(msg.text)
            elif CONVERSATION_MODE == "ml_only":
                ai, filtered, ml_conf = _classify_ml_only(msg.text)
            else:
                ai, filtered, ml_conf = _classify_message(msg.text)

            decision = message_decision(ai.risk_score)
            message_outs.append(
                MessageOut(
                    message_id=msg.message_id,
                    message_risk_score=ai.risk_score,
                    message_decision=decision,
                    ai=ai,
                    filtered_by_ml=filtered,
                    ml_confidence=ml_conf,
                )
            )
            if filtered:
                ml_filtered_count += 1
    if CONVERSATION_MODE in ("agentic", "true_agentic"):
        # Agentni pipeline maji vlastni Gemini scoring,
        # tady pouzijeme jednoduchou numerickou agregaci.
        scores = [m.message_risk_score for m in message_outs]
        ids = [m.message_id for m in message_outs]

        conv_score, conv_decision = conversation_decision(scores, window=DEFAULT_WINDOW)

        has_critical = any(m.message_decision == "CRITICAL" for m in message_outs)
        warn_or_critical_count = sum(
            1 for m in message_outs if m.message_decision in ("WARN", "CRITICAL")
        )

        if has_critical:
            conv_decision = "CRITICAL"
            conv_score = max(conv_score, 0.85)
        elif warn_or_critical_count >= 2:
            if conv_decision == "SAFE":
                conv_decision = "WARN"
            conv_score = max(conv_score, 0.40)

        trigger_id: str | None = None
        for m in message_outs:
            if m.message_decision == "CRITICAL":
                trigger_id = m.message_id
                break
        if trigger_id is None:
            for m in message_outs:
                if m.message_decision == "WARN":
                    trigger_id = m.message_id
                    break
        if trigger_id is None:
            trigger_id = trigger_message_id(ids, scores, window=DEFAULT_WINDOW)
    else:
        conv_score, conv_decision, trigger_id, conv_debug = (
            conversation_score_from_message_outputs(message_outs, window=DEFAULT_WINDOW)
        )

    print(f"CONV SCORING: score={conv_score:.4f} decision={conv_decision} trigger={trigger_id}")

    return ConversationOut(
        conversation_id=conversation.conversation_id,
        messages=message_outs,
        conversation_risk_score=conv_score,
        conversation_decision=conv_decision,
        trigger_message_id=trigger_id,
        filtered_by_ml=ml_filtered_count,
        ml_filter_total=len(conversation.messages),
    )
