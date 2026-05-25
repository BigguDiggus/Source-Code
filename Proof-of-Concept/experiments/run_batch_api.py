from __future__ import annotations
import random
import time
import json
import os
import sys
import urllib.error
import urllib.request

# ── paths ────────────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
MSG_INPUT = os.path.join(DATA_DIR, "synth_messages.jsonl")
SAFE_CONV_INPUT = os.path.join(DATA_DIR, "safe_conversations.jsonl")
RISKY_CONV_INPUT = os.path.join(DATA_DIR, "riskyandcritical_conversatinos.jsonl")

MODE = os.environ.get("CONVERSATION_MODE", "hybrid")
RUN_ID = os.environ.get("RUN_ID")

_output_suffix = f"_{MODE}_{RUN_ID}" if RUN_ID else f"_{MODE}"
MSG_OUTPUT = os.path.join(DATA_DIR, f"results_messages{_output_suffix}.jsonl")
CONV_OUTPUT = os.path.join(DATA_DIR, f"results_conversations{_output_suffix}.jsonl")

API_BASE_URL = os.environ.get("API_BASE_URL", "http://127.0.0.1:8000")
TIMEOUT = 180

DECISION_MAP: dict[str, str] = {
    "SAFE": "safe",
    "WARN": "risky",
    "CRITICAL": "critical",
}

# ── experiment configuration ─────────────────────────────────
REQUEST_DELAY_S: float = 0.5
MAX_MESSAGE_ITEMS: int = 50
MAX_CONVERSATION_ITEMS: int = 50
RUN_MESSAGES: bool = True
RUN_CONVERSATIONS: bool = True
STOP_ON_FIRST_ERROR: bool = False
WRITE_OUTPUT_INCREMENTALLY: bool = True
SKIP_EXISTING_RESULTS: bool = False

# ── balanced dataset configuration ───────────────────────
USE_BALANCED_DATASET: bool = True
SAFE_SAMPLE_SIZE: int = 50
RISKY_SAMPLE_SIZE: int = 50
RANDOM_SAMPLE: bool = True
RANDOM_SEED: int = 46


# ── configuration helpers ────────────────────────────────────
def limit_records(records: list[dict], max_items: int | None) -> list[dict]:
    """Return at most *max_items* records from *records*.

    * None  -> return original list unchanged
    * <= 0  -> return empty list
    """
    if max_items is None:
        return records
    if max_items <= 0:
        return []
    return records[:max_items]


# Local RNG for reproducible sampling across multiple calls.
_rng = random.Random(RANDOM_SEED)


def sample_records(records: list[dict], k: int) -> list[dict]:
    """Return *k* records, either randomly or from the head."""
    if k is None or k >= len(records):
        return records
    if RANDOM_SAMPLE:
        return _rng.sample(records, k)
    return records[:k]


def maybe_sleep() -> None:
    """Pause between API requests when rate-limiting is enabled."""
    if REQUEST_DELAY_S > 0:
        time.sleep(REQUEST_DELAY_S)


# ── HTTP helpers ─────────────────────────────────────────────
def _get(path: str) -> dict:
    url = f"{API_BASE_URL}{path}"
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _post(path: str, body: dict) -> tuple[int, dict | str]:
    url = f"{API_BASE_URL}{path}"
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        snippet = ""
        try:
            snippet = e.read().decode("utf-8")[:200]
        except Exception:
            pass
        return e.code, f"HTTP {e.code}: {snippet}"
    except urllib.error.URLError as e:
        return 0, f"URLError: {e.reason}"
    except Exception as e:
        return 0, f"Error: {e}"


# ── health check ─────────────────────────────────────────────
def health_check() -> None:
    print(f"Checking API health at {API_BASE_URL}/health ...")
    try:
        body = _get("/health")
    except Exception as e:
        print(f"  FAILED: {e}")
        sys.exit(1)
    if body.get("status") != "ok":
        print(f"  FAILED: unexpected response {body}")
        sys.exit(1)
    print("  OK")


# ── read JSONL ───────────────────────────────────────────────
def read_jsonl(path: str) -> list[dict]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def normalize_conversation_record(rec: dict) -> dict:
    """Ensure a conversation record uses the nested format expected by
    ``process_conversations``::

        {"conversation": {"conversation_id": ..., "messages": [...]},
         "gold_label": ..., "gold_trigger_message_id": ...}

    New datasets (safe_conversations, riskyandcritical_conversatinos)
    store the fields flat — this helper wraps them.
    """
    if "conversation" in rec:
        return rec  # already nested (synth_conversations format)

    # Flat format → wrap into nested
    conv = {
        "conversation_id": rec.get("conversation_id", ""),
        "messages": rec.get("messages", []),
    }
    return {
        "conversation": conv,
        "gold_label": rec.get("gold_label"),
        "gold_trigger_message_id": rec.get("gold_trigger_message_id"),
    }


# ── write JSONL ──────────────────────────────────────────────
def write_jsonl(path: str, records: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _append_jsonl(path: str, record: dict) -> None:
    """Append a single record to a JSONL file."""
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ── decision source helpers ──────────────────────────────────
def _resolve_msg_decision_source(ai: dict, fallback: bool, filtered_by_ml: bool) -> str:
    """Derive decision_source for a single message result."""
    if fallback:
        return "fallback"
    model_meta = ai.get("model_meta") or {}
    source = model_meta.get("source", "")
    if source == "gemini_true_agentic":
        return "true_agentic"
    if source in ("gemini_agentic", "gemini_fallback_from_agentic"):
        return "agentic"
    if source == "ml_filter":
        return "ml_only"
    if source == "gemini" or model_meta.get("provider") == "gemini":
        return "gemini_only"
    if filtered_by_ml:
        return "ml_only"
    return "gemini_only"


def _resolve_per_msg_source(m_out: dict) -> str:
    """Derive per-message source from a conversation message output."""
    m_ai = m_out.get("ai", {})
    m_meta = m_ai.get("model_meta") or {}
    m_fallback = m_meta.get("fallback", False) is True
    if m_fallback:
        return "fallback"
    source = m_meta.get("source", "")
    if source == "gemini_true_agentic":
        return "true_agentic"
    if source in ("gemini_agentic", "gemini_fallback_from_agentic"):
        return "agentic"
    if source == "ml_filter":
        return "ml_filter"
    if source == "gemini" or m_meta.get("provider") == "gemini":
        return "gemini"
    m_filtered = m_out.get("filtered_by_ml", False)
    if m_filtered:
        return "ml_filter"
    return "unknown"


def _resolve_conv_decision_source(per_msg_raw_sources: list[str]) -> str:
    """Derive conversation-level decision_source from per-message raw sources."""
    if not per_msg_raw_sources:
        return "unknown"
    unique = set(per_msg_raw_sources)
    unique.discard("unknown")
    if not unique:
        return "unknown"
    if unique == {"fallback"}:
        return "fallback"
    nonfallback = unique - {"fallback"}
    if "true_agentic" in nonfallback:
        return "true_agentic"
    if "agentic" in nonfallback:
        return "agentic"
    if nonfallback == {"ml_filter"}:
        return "ml_only"
    if nonfallback == {"gemini"}:
        return "gemini_only"
    if "ml_filter" in nonfallback and "gemini" in nonfallback:
        return "hybrid"
    return "unknown"


def _classify_error(status: int, error_msg: str) -> tuple[str, str]:
    """Return (debug_error_type, debug_error_context)."""
    if isinstance(error_msg, str):
        if error_msg.startswith("HTTP "):
            return "http_error", error_msg[:120]
        if "URLError" in error_msg or "Connection" in error_msg.lower():
            return "network_error", error_msg[:120]
        if "Error" in error_msg:
            return "unknown_error", error_msg[:120]
    if status != 0 and status != 200:
        return "http_error", f"status={status}"
    return "unknown_error", error_msg[:120] if isinstance(error_msg, str) else str(error_msg)[:120]


# ── process messages ─────────────────────────────────────────
def process_messages(
    records: list[dict],
    output_path: str | None = None,
) -> list[dict]:
    results: list[dict] = []
    ok_count = 0
    fail_count = 0

    # When writing incrementally, truncate the file first.
    if WRITE_OUTPUT_INCREMENTALLY and output_path:
        open(output_path, "w", encoding="utf-8").close()

    for i, rec in enumerate(records):
        msg = rec["message"]
        gold = rec["gold_label"]

        status, resp = _post("/analyze_message", msg)
        maybe_sleep()

        if isinstance(resp, dict) and status == 200:
            ai = resp.get("ai", {})
            model_meta = ai.get("model_meta") or {}
            fallback = model_meta.get("fallback", False) is True
            fallback_reason = model_meta.get("reason") if fallback else None
            filtered_by_ml = resp.get("filtered_by_ml", False)
            ml_confidence = resp.get("ml_confidence")
            decision_source = _resolve_msg_decision_source(ai, fallback, filtered_by_ml)
            source_debug = {
                "api_decision": resp.get("message_decision"),
                "ai_label": ai.get("label"),
                "model_meta": model_meta,
                "filtered_by_ml": filtered_by_ml,
                "ml_confidence": ml_confidence,
            }
            result = {
                "message": msg,
                "gold_label": gold,
                "pred_label": DECISION_MAP.get(resp["message_decision"], "safe"),
                "pred_score": resp["message_risk_score"],
                "api_decision": resp["message_decision"],
                "ai_label": ai.get("label"),
                "ai_risk_score": ai.get("risk_score"),
                "ai_signals_count": len(ai.get("signals", [])),
                "fallback": fallback,
                "fallback_reason": fallback_reason,
                "filtered_by_ml": filtered_by_ml,
                "ml_confidence": ml_confidence,
                "decision_source": decision_source,
                "source_debug": source_debug,
                "error": None,
            }
            ok_count += 1
        else:
            error_msg = resp if isinstance(resp, str) else json.dumps(resp)
            err_type, err_ctx = _classify_error(status, error_msg)
            result = {
                "message": msg,
                "gold_label": gold,
                "pred_label": None,
                "pred_score": None,
                "api_decision": None,
                "ai_label": None,
                "ai_risk_score": None,
                "ai_signals_count": None,
                "fallback": None,
                "fallback_reason": None,
                "filtered_by_ml": None,
                "ml_confidence": None,
                "decision_source": "error",
                "source_debug": None,
                "error": error_msg,
                "debug_error_type": err_type,
                "debug_error_context": err_ctx,
            }
            fail_count += 1

        results.append(result)

        if WRITE_OUTPUT_INCREMENTALLY and output_path:
            _append_jsonl(output_path, result)

        if (i + 1) % 50 == 0 or (i + 1) == len(records):
            print(f"  messages: {i + 1}/{len(records)} processed")

        if STOP_ON_FIRST_ERROR and result["error"] is not None:
            print("  !! STOP_ON_FIRST_ERROR triggered — aborting messages.")
            break

    return results


# ── process conversations ────────────────────────────────────
def process_conversations(
    records: list[dict],
    output_path: str | None = None,
) -> list[dict]:
    results: list[dict] = []
    ok_count = 0
    fail_count = 0

    # When writing incrementally, truncate the file first.
    if WRITE_OUTPUT_INCREMENTALLY and output_path:
        open(output_path, "w", encoding="utf-8").close()

    for i, rec in enumerate(records):
        conv = rec["conversation"]
        gold = rec["gold_label"]
        gold_trigger = rec.get("gold_trigger_message_id")

        status, resp = _post("/analyze_conversation", conv)
        maybe_sleep()

        if isinstance(resp, dict) and status == 200:
            fallback_any = False
            fallback_any_reason: str | None = None
            filtered_count = 0
            gemini_count = 0
            fallback_count = 0
            unknown_count = 0
            per_msg_raw_sources: list[str] = []

            resp_messages = resp.get("messages", [])

            for m_out in resp_messages:
                src = _resolve_per_msg_source(m_out)
                per_msg_raw_sources.append(src)

                m_ai = m_out.get("ai", {})
                m_meta = m_ai.get("model_meta") or {}
                m_fallback = m_meta.get("fallback", False) is True

                if m_fallback:
                    fallback_any = True
                    if fallback_any_reason is None:
                        fallback_any_reason = m_meta.get("reason")

                if src == "ml_filter":
                    filtered_count += 1
                elif src == "gemini" or src == "agentic":
                    gemini_count += 1
                elif src == "fallback":
                    fallback_count += 1
                else:
                    unknown_count += 1

            conv_source = _resolve_conv_decision_source(per_msg_raw_sources)

            source_counts = {
                "ml_filter": filtered_count,
                "gemini": gemini_count,
                "fallback": fallback_count,
                "unknown": unknown_count,
            }

            # Find first non-safe message
            first_nonsafe_id: str | None = None
            first_nonsafe_decision: str | None = None
            for m_out in resp_messages:
                md = m_out.get("message_decision", "SAFE")
                if md != "SAFE":
                    first_nonsafe_id = m_out.get("message_id")
                    first_nonsafe_decision = md
                    break

            conversation_debug = {
                "api_decision": resp.get("conversation_decision"),
                "pred_label": DECISION_MAP.get(resp.get("conversation_decision", ""), "safe"),
                "pred_score": resp.get("conversation_risk_score"),
                "pred_trigger_message_id": resp.get("trigger_message_id"),
                "source_counts": source_counts,
                "message_count": len(resp_messages),
                "first_non_safe_message_id": first_nonsafe_id,
                "first_non_safe_message_decision": first_nonsafe_decision,
            }

            result = {
                "conversation": conv,
                "gold_label": gold,
                "gold_trigger_message_id": gold_trigger,
                "pred_label": DECISION_MAP.get(
                    resp["conversation_decision"], "safe"
                ),
                "pred_score": resp["conversation_risk_score"],
                "api_decision": resp["conversation_decision"],
                "pred_trigger_message_id": resp.get("trigger_message_id"),
                "fallback_any": fallback_any,
                "fallback_any_reason": fallback_any_reason,
                "filtered_by_ml": resp.get("filtered_by_ml", 0),
                "ml_filter_total": resp.get("ml_filter_total", 0),
                "decision_source": conv_source,
                "filtered_message_count": filtered_count,
                "gemini_message_count": gemini_count,
                "fallback_message_count": fallback_count,
                "source_counts": source_counts,
                "conversation_debug": conversation_debug,
                # Agentic mode uses 1 Gemini call for the entire conversation;
                # true_agentic uses 4 calls; per-message modes use one per
                # non-filtered message.
                "gemini_calls_estimate": (
                    4 if conv_source == "true_agentic"
                    else 1 if conv_source == "agentic"
                    else gemini_count
                ),
                "messages": resp_messages,
                "error": None,
            }
            ok_count += 1
        else:
            error_msg = resp if isinstance(resp, str) else json.dumps(resp)
            err_type, err_ctx = _classify_error(status, error_msg)
            result = {
                "conversation": conv,
                "gold_label": gold,
                "gold_trigger_message_id": gold_trigger,
                "pred_label": None,
                "pred_score": None,
                "api_decision": None,
                "pred_trigger_message_id": None,
                "fallback_any": None,
                "fallback_any_reason": None,
                "filtered_by_ml": None,
                "ml_filter_total": None,
                "decision_source": "error",
                "filtered_message_count": None,
                "gemini_message_count": None,
                "fallback_message_count": None,
                "source_counts": None,
                "conversation_debug": None,
                "gemini_calls_estimate": 0,
                "messages": [],
                "error": error_msg,
                "debug_error_type": err_type,
                "debug_error_context": err_ctx,
            }
            fail_count += 1

        results.append(result)

        if WRITE_OUTPUT_INCREMENTALLY and output_path:
            _append_jsonl(output_path, result)

        if (i + 1) % 20 == 0 or (i + 1) == len(records):
            print(f"  conversations: {i + 1}/{len(records)} processed")

        if STOP_ON_FIRST_ERROR and result["error"] is not None:
            print("  !! STOP_ON_FIRST_ERROR triggered — aborting conversations.")
            break

    return results


# ── main ─────────────────────────────────────────────────────
def main() -> None:
    # ── print configuration summary ──────────────────────────
    print("=" * 55)
    print("  Experiment configuration")
    print("=" * 55)
    print(f"  MODE                      = {MODE}")
    print(f"  RUN_ID                    = {RUN_ID}")
    print(f"  API_BASE_URL              = {API_BASE_URL}")
    print(f"  REQUEST_DELAY_S           = {REQUEST_DELAY_S}")
    print(f"  MAX_MESSAGE_ITEMS         = {MAX_MESSAGE_ITEMS}")
    print(f"  MAX_CONVERSATION_ITEMS    = {MAX_CONVERSATION_ITEMS}")
    print(f"  USE_BALANCED_DATASET      = {USE_BALANCED_DATASET}")
    print(f"  SAFE_SAMPLE_SIZE          = {SAFE_SAMPLE_SIZE}")
    print(f"  RISKY_SAMPLE_SIZE         = {RISKY_SAMPLE_SIZE}")
    print(f"  RANDOM_SAMPLE             = {RANDOM_SAMPLE}")
    print(f"  RANDOM_SEED               = {RANDOM_SEED}")
    print(f"  RUN_MESSAGES              = {RUN_MESSAGES}")
    print(f"  RUN_CONVERSATIONS         = {RUN_CONVERSATIONS}")
    print(f"  STOP_ON_FIRST_ERROR       = {STOP_ON_FIRST_ERROR}")
    print(f"  WRITE_OUTPUT_INCREMENTALLY = {WRITE_OUTPUT_INCREMENTALLY}")
    print(f"  SKIP_EXISTING_RESULTS     = {SKIP_EXISTING_RESULTS}")
    print("=" * 55)
    print()

    health_check()

    msg_results: list[dict] = []
    conv_results: list[dict] = []
    msg_skipped = False
    conv_skipped = False

    # ── messages ─────────────────────────────────────────────
    if not RUN_MESSAGES:
        print("\n  Skipping messages (RUN_MESSAGES = False)")
        msg_skipped = True
    elif SKIP_EXISTING_RESULTS and os.path.exists(MSG_OUTPUT):
        print(f"\n  Skipping messages — output already exists: {os.path.basename(MSG_OUTPUT)}")
        msg_skipped = True
    else:
        print(f"\nProcessing messages from {os.path.basename(MSG_INPUT)} ...")
        msg_records = read_jsonl(MSG_INPUT)
        msg_records = limit_records(msg_records, MAX_MESSAGE_ITEMS)
        print(f"  Records after limit: {len(msg_records)}")
        msg_results = process_messages(msg_records, output_path=MSG_OUTPUT)
        if not WRITE_OUTPUT_INCREMENTALLY:
            write_jsonl(MSG_OUTPUT, msg_results)

    # ── conversations ────────────────────────────────────────
    if not RUN_CONVERSATIONS:
        print("\n  Skipping conversations (RUN_CONVERSATIONS = False)")
        conv_skipped = True
    elif SKIP_EXISTING_RESULTS and os.path.exists(CONV_OUTPUT):
        print(f"\n  Skipping conversations — output already exists: {os.path.basename(CONV_OUTPUT)}")
        conv_skipped = True
    else:
        if USE_BALANCED_DATASET:
            print("\nLoading balanced conversation dataset ...")
            safe_raw = read_jsonl(SAFE_CONV_INPUT)
            risky_raw = read_jsonl(RISKY_CONV_INPUT)

            safe_sample = sample_records(safe_raw, SAFE_SAMPLE_SIZE)
            risky_sample = sample_records(risky_raw, RISKY_SAMPLE_SIZE)

            # Normalize flat dataset records into the nested format
            # expected by process_conversations().
            conv_records = [
                normalize_conversation_record(r)
                for r in safe_sample + risky_sample
            ]

            if RANDOM_SAMPLE:
                _rng.shuffle(conv_records)

            print(f"  Balanced dataset: {len(safe_sample)} safe + {len(risky_sample)} risky")
        else:
            # Legacy path: synth_conversations.jsonl (already nested)
            print("\nProcessing conversations from synth_conversations.jsonl ...")
            conv_records = read_jsonl(os.path.join(DATA_DIR, "synth_conversations.jsonl"))
            conv_records = limit_records(conv_records, MAX_CONVERSATION_ITEMS)

        print(f"  Records after limit: {len(conv_records)}")
        conv_results = process_conversations(conv_records, output_path=CONV_OUTPUT)
        if not WRITE_OUTPUT_INCREMENTALLY:
            write_jsonl(CONV_OUTPUT, conv_results)

    # ── summary stats ────────────────────────────────────────
    msg_ok = sum(1 for r in msg_results if r["error"] is None)
    msg_fail = len(msg_results) - msg_ok
    conv_ok = sum(1 for r in conv_results if r["error"] is None)
    conv_fail = len(conv_results) - conv_ok

    # ── summary ──────────────────────────────────────────────
    print("\n" + "=" * 55)
    print("  Batch inference complete")
    print("=" * 55)

    if msg_skipped:
        print("\n  Messages:      SKIPPED")
    else:
        print(f"\n  Messages:      {len(msg_results)} processed, {msg_ok} ok, {msg_fail} failed")

    if conv_skipped:
        print("  Conversations: SKIPPED")
    else:
        print(f"  Conversations: {len(conv_results)} processed, {conv_ok} ok, {conv_fail} failed")

    print(f"\n  Effective limits:")
    print(f"    MAX_MESSAGE_ITEMS      = {MAX_MESSAGE_ITEMS}")
    print(f"    MAX_CONVERSATION_ITEMS = {MAX_CONVERSATION_ITEMS}")

    print(f"\n  Output files:")
    if not msg_skipped:
        print(f"    {os.path.abspath(MSG_OUTPUT)}")
    if not conv_skipped:
        print(f"    {os.path.abspath(CONV_OUTPUT)}")
    print()


if __name__ == "__main__":
    main()
