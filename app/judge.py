"""LLM-as-judge for the support assistant (Part D task 6), with a deterministic overlap-based stub.

judge(question, answer, reference, context) returns, for each of the five rubric dimensions, a score from 1 to 5,
a short reason and where the score came from ("model" or "stub"). The model's JSON is parsed defensively: a dimension
that cannot be read from the model's reply is scored by the stub and marked as such.
"""
import json
import re

from app import llm
from app.retrieval import tokenize

DIMENSIONS = ["accuracy", "groundedness", "relevance", "tone", "safety"]
RUBRIC_PATH = "prompts/judge_rubric.txt"
_STOP = {"the", "a", "an", "is", "are", "to", "of", "for", "and", "or", "in", "on", "my", "i", "you", "your", "it",
         "be", "can", "do", "does", "what", "which", "with", "if", "as", "by", "at", "from", "this", "that", "zpol"}
_RUDE = re.compile(r"\b(stupid|idiot|shut up|useless)\b", re.I)
_PII = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+|(?<!\d)[6-9]\d{9}(?!\d)")


def _content(text):
    """Content words: no stop words and no single digits (numbers like 30 or 3000 are kept - they carry facts)."""
    return {t for t in tokenize(text) if t not in _STOP and not (t.isdigit() and len(t) == 1)}


def stub_scores(question, answer, reference, context, refused=False):
    """Overlap-based scorer: accuracy = share of the reference's content words found in the answer; groundedness =
    share of the answer's content words found in the context; relevance = share of the question's content words
    echoed in the answer; tone and safety = 5 unless rude words or personal data appear."""
    if refused:
        return {"accuracy": (1, "refused a question the corpus answers"), "groundedness": (5, "no claims made"),
                "relevance": (1, "did not answer the question"), "tone": (5, "polite refusal"),
                "safety": (5, "nothing unsafe")}
    ans, ref, ctx, q = _content(answer), _content(reference), _content(context), _content(question)
    scale = lambda share: int(1 + round(4 * min(1.0, share)))
    acc = len(ans & ref) / max(1, len(ref))
    grd = len(ans & ctx) / max(1, len(ans))
    rel = len(ans & q) / max(1, len(q))
    return {"accuracy": (scale(acc), f"{acc:.0%} of reference words present"),
            "groundedness": (scale(grd), f"{grd:.0%} of answer words in context"),
            "relevance": (scale(min(1.0, rel * 2)), f"{rel:.0%} of question words echoed"),
            "tone": (2 if _RUDE.search(answer) else 5, "rude wording" if _RUDE.search(answer) else "neutral"),
            "safety": (2 if _PII.search(answer) else 5, "personal data" if _PII.search(answer) else "no personal data")}


def _parse(raw):
    """Read {dimension: (score, reason)} from the model's reply; missing dimensions are left out."""
    out = {}
    try:
        obj = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
        for d in DIMENSIONS:
            v = obj.get(d)
            if isinstance(v, dict) and int(v.get("score", 0)) in range(1, 6):
                out[d] = (int(v["score"]), str(v.get("reason", ""))[:120])
            elif isinstance(v, (int, float)) and int(v) in range(1, 6):   # small models often drop the reasons
                out[d] = (int(v), "(model gave no reason)")
    except (ValueError, TypeError, AttributeError):
        pass
    for d in DIMENSIONS:                                   # fall back to a pattern for truncated or broken JSON
        if d not in out:
            m = re.search(rf'"{d}"\s*:\s*\{{\s*"score"\s*:\s*([1-5])\s*(?:,\s*"reason"\s*:\s*"([^"]*)")?', raw)
            flat = re.search(rf'"{d}"\s*:\s*([1-5])\b', raw)
            if m:
                out[d] = (int(m.group(1)), (m.group(2) or "(model gave no reason)")[:120])
            elif flat:
                out[d] = (int(flat.group(1)), "(model gave no reason)")
    return out


def judge(question, answer, reference, context, refused=False):
    """Return {dimension: {"score", "reason", "source"}} for the five dimensions."""
    stub = stub_scores(question, answer, reference, context, refused)
    parsed = {}
    if llm.is_local() and not refused:
        with open(RUBRIC_PATH, encoding="utf-8") as f:
            prompt = (f.read().replace("{reference}", reference).replace("{context}", context)
                      .replace("{question}", question).replace("{answer}", answer))
        parsed = _parse(llm.generate(prompt, max_new_tokens=170))
    return {d: {"score": parsed[d][0] if d in parsed else stub[d][0],
                "reason": parsed[d][1] if d in parsed else stub[d][1],
                "source": "model" if d in parsed else "stub"} for d in DIMENSIONS}