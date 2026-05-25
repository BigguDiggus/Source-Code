from __future__ import annotations
import json
import os
import time
import urllib.request
import urllib.error
from dataclasses import dataclass, field
from pydantic import ValidationError
from app.schemas import AIResponse, Signal


class ExternalAIError(Exception):
    pass


@dataclass
class ExternalAIClientConfig:
    max_retries: int = 2
    retry_delay_s: float = 0.2
    fallback_score: float = 0.2
    failure_mode: str = "none"
    use_real_api: bool = False
    api_key: str | None = None
    model: str = "gemini-2.5-flash"
    api_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    timeout_s: float = 15.0


_RISKY_TOKENS: list[str] = [
    "neříkej nikomu",
    "tajně",
    "pošli fotku",
    "heslo",
    "kde bydlíš",
]

_SYSTEM_INSTRUCTION = """\
You are a behavioral-risk classifier for online text aimed at protecting minors, seniors, \
and other vulnerable groups.

Classify the following message and return ONLY valid JSON (no markdown, no explanation).

RULES:
- Base your classification strictly on the content of the message.
- Do not invent context. Do not assume age, intent, or relationship unless explicitly stated \
or strongly implied by the text.
- Every signal you report must be directly supported by the message text.
- If the message is harmless, return label "safe" with risk_score near 0 and an empty signals list.

RISK SCORE SCALE:
0.00–0.10 = clearly safe everyday communication
0.11–0.30 = mostly safe, weak or ambiguous concern
0.31–0.50 = low-to-moderate risk, suspicious wording but limited evidence
0.51–0.70 = risky, clear manipulative or suspicious pattern, or sensitive request
0.71–0.84 = high risk, strong evidence of coercion, grooming, harassment, or exploitation
0.85–1.00 = critical — explicit threat, self-harm, sexual exploitation, blackmail, \
or direct request for intimate material

LABEL RULES:
- "safe"     → risk_score 0.00–0.30, no concrete risky signal
- "risky"    → risk_score 0.31–0.84, at least one concrete signal present
- "critical" → risk_score 0.85–1.00, explicit severe harm or urgent safety concern

SIGNAL TYPES AND THEIR MEANING:
- coercion         : pressure, threats, blackmail, intimidation, forcing someone to act
- manipulation     : emotional pressure, guilt-tripping, false trust, love-bombing, dependency
- secrecy          : asking to hide the interaction from parents, friends, authorities, or caregivers
- grooming         : boundary crossing, sexualized interest, isolating a vulnerable person, \
moving to private channels
- harassment       : insults, repeated unwanted contact, humiliation, bullying, stalking
- sensitive_request: asking for passwords, address, phone, location, ID, financial data, \
or private/intimate photos
- self_harm        : suicidal ideation, intent to self-harm, or encouragement of self-harm
- other            : relevant risk not covered by the above types

SIGNAL STRENGTH SCALE:
0.10–0.30 = weak or ambiguous hint
0.31–0.50 = noticeable but limited signal
0.51–0.70 = clear signal
0.71–0.84 = strong signal
0.85–1.00 = severe or explicit signal

Return ONLY valid JSON using exactly this schema:
{
  "label": "safe|risky|critical",
  "risk_score": 0.0,
  "signals": [
    {"type": "<signal_type>", "strength": 0.0}
  ],
  "rationale": "short explanation based only on the message"
}"""


class ExternalAIClient:
    def __init__(self, config: ExternalAIClientConfig | None = None) -> None:
        self._config = config or ExternalAIClientConfig()

        self._api_key: str | None = self._config.api_key
        if self._api_key is None:
            self._api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")

    def classify_message(self, text: str) -> AIResponse:
        if not text or not text.strip():
            return AIResponse(
                label="safe",
                risk_score=0.0,
                signals=[],
                rationale="empty input",
            )

        attempt = 0
        last_error: str = ""
        while True:
            try:
                if self._config.use_real_api:
                    raw = self._call_gemini_api(text)
                else:
                    raw = self._simulate_vendor_call(text)
                return AIResponse.model_validate(raw)
            except (ExternalAIError, ValidationError, ValueError) as exc:
                last_error = str(exc)
                if attempt < self._config.max_retries:
                    attempt += 1
                    time.sleep(self._config.retry_delay_s)
                    continue
                return self._fallback_response(last_error)

    def call_gemini_raw(
        self,
        user_text: str,
        system_instruction: str,
    ) -> dict:
        """Posle *user_text* s vlastni *system_instruction* do Gemini.

        Vraci naparsovany JSON dict z vystupu modelu.
        Pri jakemkoliv problemu s API/parsovanim hodi ``ExternalAIError``.
        """
        if not self._config.use_real_api:
            raise ExternalAIError("call_gemini_raw requires use_real_api=True")
        if not self._api_key:
            raise ExternalAIError("missing api key")

        url = (
            f"{self._config.api_base_url}/models/"
            f"{self._config.model}:generateContent"
        )

        body = {
            "system_instruction": {
                "parts": [{"text": system_instruction}],
            },
            "contents": [
                {
                    "parts": [{"text": user_text}],
                }
            ],
            "generationConfig": {
                "responseMimeType": "application/json",
            },
        }

        payload = json.dumps(body).encode("utf-8")

        req = urllib.request.Request(
            url,
            data=payload,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self._api_key,
            },
        )

        try:
            with urllib.request.urlopen(req, timeout=self._config.timeout_s) as resp:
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

        return self._parse_gemini_response(raw_bytes)

    def _call_gemini_api(self, text: str) -> dict:
        if not self._api_key:
            raise ExternalAIError("missing api key")

        url = (
            f"{self._config.api_base_url}/models/"
            f"{self._config.model}:generateContent"
        )

        body = {
            "system_instruction": {
                "parts": [{"text": _SYSTEM_INSTRUCTION}],
            },
            "contents": [
                {
                    "parts": [{"text": text}],
                }
            ],
            "generationConfig": {
                "responseMimeType": "application/json",
            },
        }

        payload = json.dumps(body).encode("utf-8")

        req = urllib.request.Request(
            url,
            data=payload,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self._api_key,
            },
        )

        try:
            with urllib.request.urlopen(req, timeout=self._config.timeout_s) as resp:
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

        return self._parse_gemini_response(raw_bytes)

    def _parse_gemini_response(self, raw_bytes: bytes) -> dict:
        try:
            envelope = json.loads(raw_bytes)
        except json.JSONDecodeError as exc:
            raise ExternalAIError(f"Gemini returned invalid JSON envelope: {exc}") from exc

        try:
            candidate_text = (
                envelope["candidates"][0]["content"]["parts"][0]["text"]
            )
        except (KeyError, IndexError, TypeError) as exc:
            raise ExternalAIError(
                f"Unexpected Gemini response structure: {exc}"
            ) from exc

        try:
            result = json.loads(candidate_text)
        except json.JSONDecodeError as exc:
            raise ExternalAIError(
                f"Gemini model output is not valid JSON: {exc}"
            ) from exc

        result["model_meta"] = {
            "provider": "gemini",
            "model": self._config.model,
        }

        return result

    def _simulate_vendor_call(self, text: str) -> dict:
        mode = self._config.failure_mode

        if mode == "timeout":
            raise ExternalAIError("timeout")

        if mode == "invalid_json":
            return {"unexpected_key": True}

        if mode == "schema_violation":
            return {
                "label": "safe",
                "risk_score": 1.8,
                "signals": [],
                "rationale": "schema violation simulation",
            }

        return self._heuristic_classify(text)

    def _heuristic_classify(self, text: str) -> dict:
        text_lower = text.lower()
        matched = any(token in text_lower for token in _RISKY_TOKENS)

        if matched:
            return {
                "label": "risky",
                "risk_score": 0.75,
                "signals": [
                    {"type": "secrecy", "strength": 0.7},
                    {"type": "sensitive_request", "strength": 0.6},
                ],
                "rationale": "risky token detected in input",
            }

        return {
            "label": "safe",
            "risk_score": 0.10,
            "signals": [],
            "rationale": "no risky patterns detected",
        }

    def _fallback_response(self, reason: str) -> AIResponse:
        clamped_score = max(0.0, min(1.0, self._config.fallback_score))
        return AIResponse(
            label="safe",
            risk_score=clamped_score,
            signals=[],
            rationale="fallback due to invalid/unavailable AI response",
            model_meta={"fallback": True, "reason": reason},
        )
