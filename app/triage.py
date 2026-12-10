"""Prompt-engineered ticket triage (Part D task 1)."""
import json
import re

from app import llm

LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]

# Deterministic stub: keyword rules checked in order (used only when the local model is unavailable).
_STUB_RULES = [
    ("payment_failure", ["deducted", "debited", "charged", "payment", "declined", "upi", "wallet"]),
    ("refund", ["refund", "money back", "reimburse"]),
    ("wrong_item", ["missing", "wrong", "different dish", "someone else"]),
    ("food_quality", ["cold", "stale", "tasted", "smelled", "hair", "soggy", "undercooked", "oily", "quality"]),
    ("account", ["log in", "login", "account", "phone number", "otp", "address"]),
    ("delivery_delay", ["late", "rider", "waiting", "delivery time", "an hour", "not reached"]),
]


def load_prompt(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def _stub(text):
    low = text.lower()
    for label, words in _STUB_RULES:
        if any(w in low for w in words):
            return json.dumps({"category": label})
    return json.dumps({"category": "delivery_delay"})


def parse_label(raw):
    """Return the label if raw output is JSON with one key 'category' holding one of the six labels, else None."""
    match = re.search(r"\{.*?\}", raw, flags=re.S)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    label = obj.get("category") if isinstance(obj, dict) else None
    return label if label in LABELS else None


def classify_ticket(text, prompt):
    """Fill the template, run the model with greedy decoding, parse and validate.

    Returns {"category": label or None, "valid": bool, "raw": model output}. An unparsable or invalid output
    has valid=False and counts as an error.
    """
    filled = prompt.replace("{ticket}", text)
    raw = llm.generate(filled, max_new_tokens=20) if llm.is_local() else _stub(text)
    label = parse_label(raw)
    return {"category": label, "valid": label is not None, "raw": raw}