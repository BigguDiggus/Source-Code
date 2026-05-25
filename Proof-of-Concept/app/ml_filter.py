from __future__ import annotations

import json
import os
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
MODEL_PATH = os.path.join(MODEL_DIR, "ml_filter_model.pkl")
# Trenovaci / validacni datasety vytvorene skriptem
# experiments/build_messages_from_conversations.py
TRAIN_DATA_PATH = os.path.join(MODEL_DIR, "messages_train.jsonl")
VAL_DATA_PATH = os.path.join(MODEL_DIR, "messages_val.jsonl")

SAFE_CONFIDENCE_THRESHOLD = 0.92

_pipeline: Pipeline | None = None


def _read_jsonl(path: str) -> list[dict]:
    records: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def train_model() -> Pipeline:
    """Natrenuje binarni klasifikator na messages_train.jsonl a ulozi ho."""
    records = _read_jsonl(TRAIN_DATA_PATH)
    texts: list[str] = []
    labels: list[int] = []
    for rec in records:
        texts.append(rec["message"]["text"])
        # binarni: 0 = safe, 1 = podezrely
        labels.append(0 if rec["gold_label"] == "safe" else 1)

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    pipe.fit(texts, labels)

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(pipe, f)

    return pipe


def load_model() -> Pipeline:
    """Nacte ulozeny model, nebo ho natrenuje od nuly."""
    global _pipeline
    if _pipeline is not None:
        return _pipeline

    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            _pipeline = pickle.load(f)
    else:
        _pipeline = train_model()

    return _pipeline


def predict(text: str) -> tuple[str, float]:
    """Vraci (label, confidence), kde label je 'safe' nebo 'suspicious'."""
    pipe = load_model()
    proba = pipe.predict_proba([text])[0]
    # classes_: [0=safe, 1=podezrely]
    safe_conf = float(proba[0])
    susp_conf = float(proba[1])

    if safe_conf >= susp_conf:
        return "safe", round(safe_conf, 4)
    return "suspicious", round(susp_conf, 4)


def _evaluate_on_val() -> None:
    """Vyhodnoti natrenovany model na validacni sade a vypise vysledky."""
    if not os.path.exists(VAL_DATA_PATH):
        print(f"  Validation file not found: {VAL_DATA_PATH}")
        print("  Run experiments/build_messages_from_conversations.py first.")
        return

    records = _read_jsonl(VAL_DATA_PATH)
    if not records:
        print("  Validation set is empty.")
        return

    pipe = load_model()
    texts = [r["message"]["text"] for r in records]
    gold = [0 if r["gold_label"] == "safe" else 1 for r in records]
    pred = pipe.predict(texts).tolist()

    total = len(gold)
    correct = sum(g == p for g, p in zip(gold, pred))
    accuracy = correct / total if total > 0 else 0.0

    gold_safe = gold.count(0)
    gold_susp = gold.count(1)
    pred_safe = pred.count(0)
    pred_susp = pred.count(1)

    tp = sum(g == 1 and p == 1 for g, p in zip(gold, pred))
    tn = sum(g == 0 and p == 0 for g, p in zip(gold, pred))
    fp = sum(g == 0 and p == 1 for g, p in zip(gold, pred))
    fn = sum(g == 1 and p == 0 for g, p in zip(gold, pred))

    print(f"\nValidation results ({total} messages):")
    print(f"  Accuracy:  {accuracy:.4f}  ({correct}/{total})")
    print(f"  Gold:  safe={gold_safe}  suspicious={gold_susp}")
    print(f"  Pred:  safe={pred_safe}  suspicious={pred_susp}")
    print(f"  TP={tp}  TN={tn}  FP={fp}  FN={fn}")
    if (tp + fp) > 0:
        print(f"  Precision: {tp / (tp + fp):.4f}")
    if (tp + fn) > 0:
        print(f"  Recall:    {tp / (tp + fn):.4f}")


if __name__ == "__main__":
    print("Training ML filter model on messages_train.jsonl ...")
    train_model()
    print(f"Model saved to {os.path.abspath(MODEL_PATH)}")
    _evaluate_on_val()
