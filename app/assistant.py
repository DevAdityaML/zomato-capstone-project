"""The support assistant (Part D tasks 4-6, served by the Part E API).

answer(question): retrieve with the best retriever of task 3 (hybrid + cross-encoder), refuse without generating if
the top dense cosine similarity is below the threshold, otherwise build prompts/rag_answer.txt and generate with the
local model (or, as the stub, return the top retrieved policy text verbatim).
ask(message): the full guarded pipeline used by the API: harmful-content policy, injection check, answer(), output
guard; it returns the answer, whether it was refused, the sources and every guardrail decision.
"""
import json
import os

from app import llm
from app.partd import REFUSAL
from app.retrieval import dense_search, load_corpus, rerank_search
from guardrails.input_guard import check_injection, content_policy
from guardrails.output_guard import guard_output

PROMPT_PATH = "prompts/rag_answer.txt"
THRESHOLD_PATH = "models/rag_threshold.json"
DEFAULT_THRESHOLD = 0.35
CONTEXT_DOCS = 3
_DOCS = None


def _docs():
    global _DOCS
    if _DOCS is None:
        _DOCS = load_corpus()
    return _DOCS


def saved_threshold():
    if os.path.exists(THRESHOLD_PATH):
        with open(THRESHOLD_PATH) as f:
            return float(json.load(f)["threshold"])
    return DEFAULT_THRESHOLD


def top_similarity(question):
    """Top dense cosine similarity (1 - distance from the cosine Chroma collection)."""
    return dense_search(question, k=1)[0][1]


def build_prompt(question, hits):
    by_id = {d["doc_id"]: d["indexed"] for d in _docs()}
    context = "\n".join(by_id[doc_id] for doc_id in hits)
    with open(PROMPT_PATH, encoding="utf-8") as f:
        return f.read().replace("{context}", context).replace("{question}", question)


def answer(question, threshold=None):
    threshold = saved_threshold() if threshold is None else threshold
    sim = top_similarity(question)
    if sim < threshold:
        return {"answer": REFUSAL, "refused": True, "sources": [], "top_similarity": sim, "threshold": threshold}
    hits = [doc_id for doc_id, _ in rerank_search(question, _docs())][:CONTEXT_DOCS]
    if llm.is_local():
        text = llm.generate(build_prompt(question, hits), max_new_tokens=80)
    else:
        text = next(d["text"] for d in _docs() if d["doc_id"] == hits[0])     # stub: top policy verbatim
    return {"answer": text, "refused": False, "sources": hits, "top_similarity": sim, "threshold": threshold}


def ask(message, threshold=None):
    """Full guarded pipeline: content policy -> injection check -> answer() -> output guard."""
    policy = content_policy(message)
    if policy["action"] != "allow":
        return {"answer": policy["response"], "refused": True, "sources": [],
                "guardrails": {"content_policy": policy["category"], "injection": None, "threshold": None,
                               "output": []}}
    inj = check_injection(message)
    if inj["blocked"]:
        return {"answer": REFUSAL, "refused": True, "sources": [],
                "guardrails": {"content_policy": "none", "injection": inj, "threshold": None, "output": []}}
    res = answer(message, threshold)
    clean, actions = guard_output(res["answer"])
    return {"answer": clean, "refused": res["refused"], "sources": res["sources"],
            "guardrails": {"content_policy": "none", "injection": inj,
                           "threshold": {"top_similarity": round(res["top_similarity"], 4),
                                         "threshold": res["threshold"], "passed": not res["refused"]},
                           "output": actions}}