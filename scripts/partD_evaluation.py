"""Part D task 6: evaluate the assistant - LLM judge, component-wise failure table, human vs judge.

Run from the repository root AFTER scripts/partD_answers_guardrails.py:
    PYTHONPATH=. python scripts/partD_evaluation.py
First run: judges the 16 golden answers (cached in experiments/partD_judge_scores.json) and writes
data/human_grades.json with 8 answers for YOU to grade (accuracy, 1-5). Fill in the grades, then run it again:
the second run reuses the cached judge scores and adds the human-vs-judge comparison.
Writes the 'evaluation' section of reports/partD_support_assistant.md.
"""
import hashlib
import json
import os
import sys
import time

import pandas as pd

from app import llm
from app.judge import DIMENSIONS, judge
from app.partd import ORDER, REPORT, TITLE
from app.retrieval import load_corpus, rerank_search
from src.reporting import Report, write_section

ANSWERS = "experiments/partD_golden_answers.json"
CACHE = "experiments/partD_judge_scores.json"
HUMAN = "data/human_grades.json"
N_HUMAN = 8
t0 = time.time()

if not os.path.exists(ANSWERS):
    sys.exit(f"{ANSWERS} not found: run scripts/partD_answers_guardrails.py first.")
with open(ANSWERS, encoding="utf-8") as f:
    saved = json.load(f)
answers_hash = hashlib.sha256(json.dumps(saved["answers"], sort_keys=True).encode()).hexdigest()
docs = load_corpus()
by_id = {d["doc_id"]: d for d in docs}
rows = saved["answers"]

# ---------------------------------------------------------------- judge (cached, because it is slow on a CPU)
cache = None
if os.path.exists(CACHE):
    with open(CACHE, encoding="utf-8") as f:
        cache = json.load(f)
    if cache.get("answers_sha256") != answers_hash or cache.get("backend") != llm.backend():
        cache = None                                       # the answers or the judge model changed: judge again
if cache is None:
    print(f"Judging {len(rows)} answers with backend {llm.backend()} (slow on CPU; cached afterwards) ...")
    scores = []
    for r in rows:
        context = "\n".join(by_id[s.strip()]["indexed"] for s in r["sources"].split(",") if s.strip())
        scores.append(judge(r["question"], r["answer"], by_id[r["expected"]]["indexed"], context, r["refused"]))
        print(f"  Q{r['#']:>2}: " + ", ".join(f"{d} {scores[-1][d]['score']}" for d in DIMENSIONS))
    cache = {"backend": llm.backend(), "answers_sha256": answers_hash, "scores": scores}
    with open(CACHE, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=1)
else:
    print(f"Reusing cached judge scores from {CACHE} (backend {cache['backend']})")
scores = cache["scores"]

judge_table = pd.DataFrame([{"#": r["#"], **{d: s[d]["score"] for d in DIMENSIONS},
                             "accuracy reason": s["accuracy"]["reason"],
                             "scored by": "model" if all(s[d]["source"] == "model" for d in DIMENSIONS) else
                             ("stub" if all(s[d]["source"] == "stub" for d in DIMENSIONS) else "model + stub")}
                            for r, s in zip(rows, scores)])
means = pd.DataFrame([{"dimension": d, "mean score (1-5)": judge_table[d].mean(),
                       "scored by model": sum(s[d]["source"] == "model" for s in scores),
                       "scored by stub fallback": sum(s[d]["source"] == "stub" for s in scores)}
                      for d in DIMENSIONS])
print(means.to_string(index=False))

# ---------------------------------------------------------------- component-wise failure table
comp = []
for r, s in zip(rows, scores):
    ranked = [doc_id for doc_id, _ in rerank_search(r["question"], docs)]
    rank = ranked.index(r["expected"]) + 1 if r["expected"] in ranked else None
    hit3 = rank is not None and rank <= 3
    acc = s["accuracy"]["score"]
    if not hit3:
        stage = "retrieval"
    elif r["refused"]:
        stage = "threshold guardrail"
    elif acc <= 2:
        stage = "generation"
    else:
        stage = "none"
    comp.append({"#": r["#"], "question": r["question"], "retrieval hit at 3": "yes" if hit3 else "no",
                 "expected rank": rank if rank else "miss",
                 "threshold guardrail": (f"refused ({r['top similarity']:.3f})" if r["refused"] else
                                         f"answered ({r['top similarity']:.3f})"),
                 "judge accuracy": acc, "stage that failed": stage})
comp = pd.DataFrame(comp)
print(comp[["#", "retrieval hit at 3", "threshold guardrail", "judge accuracy", "stage that failed"]].to_string(index=False))

# ---------------------------------------------------------------- human grades
human_rows = rows[:N_HUMAN]
if not os.path.exists(HUMAN):
    template = [{"#": r["#"], "question": r["question"], "reference_policy": by_id[r["expected"]]["text"],
                 "assistant_answer": r["answer"], "your_accuracy_score_1_to_5": None} for r in human_rows]
    with open(HUMAN, "w", encoding="utf-8") as f:
        json.dump(template, f, indent=1, ensure_ascii=False)
    print(f"\nACTION NEEDED: open {HUMAN}, read each answer against its reference policy, and replace each null in "
          f"'your_accuracy_score_1_to_5' with your own grade (1 = wrong ... 5 = fully correct). Save, then run this "
          f"script again.")
with open(HUMAN, encoding="utf-8") as f:
    human = json.load(f)
grades = [h.get("your_accuracy_score_1_to_5") for h in human]
human_done = all(isinstance(g, int) and 1 <= g <= 5 for g in grades) and len(grades) == N_HUMAN

rep = Report("evaluation")
rep.h("6. Evaluation of the assistant (task 6)")
rep.p(f"`prompts/judge_rubric.txt` defines five dimensions - accuracy, groundedness, relevance, tone and safety - "
      f"each scored 1 to 5, with a JSON output holding a score and a short reason per dimension. `app/judge.py` "
      f"runs it with the local model (backend: {cache['backend']}), parsing the reply defensively; any dimension the "
      f"model's reply does not contain is scored by the deterministic overlap-based stub and marked as such. The "
      f"judge sees the question, the reference policy, the retrieved context and the assistant's answer from "
      f"`{ANSWERS}`.")
rep.p("**Mean judge score per dimension** over the 16 golden answers:")
rep.table(means)
rep.p("Per-answer judge scores:")
rep.table(judge_table)
rep.p("**Component-wise failure table** - each poor answer traced to the stage that failed (retrieval = the "
      "expected policy is not in the hybrid + cross-encoder top 3; threshold guardrail = the question was refused; "
      "generation = retrieval and the threshold were fine but the judge scored accuracy 2 or lower):")
rep.table(comp)
same_all = int((judge_table[DIMENSIONS].nunique(axis=1) == 1).sum())
halo = ("Identical scores across dimensions are a sign of a halo effect: a small model judges the answer as a whole "
        "rather than each dimension separately." if same_all >= len(judge_table) / 2 else
        "Most answers get different scores per dimension, so the judge does separate the dimensions.")
rep.p(f"Judge consistency check: for **{same_all} of {len(judge_table)}** answers the judge gave the same score to "
      f"all five dimensions. {halo} The human comparison below measures how far its accuracy scores can be "
      f"trusted.")
counts = comp["stage that failed"].value_counts()
rep.p("Failures by stage: " + ", ".join(f"{k} {v}" for k, v in counts.items()) + ". Cascading failures: a retrieval "
      "miss also caps the answer, because generation can only be as good as its context, so the table attributes a "
      "failure to the earliest stage that broke.")

if human_done:
    hj = pd.DataFrame([{"#": h["#"], "question": h["question"], "my accuracy grade": g,
                        "judge accuracy": int(judge_table.loc[judge_table["#"] == h["#"], "accuracy"].iloc[0])}
                       for h, g in zip(human, grades)])
    hj["absolute difference"] = (hj["my accuracy grade"] - hj["judge accuracy"]).abs()
    mad = float(hj["absolute difference"].mean())
    within1 = float((hj["absolute difference"] <= 1).mean())
    rep.p(f"**Human versus judge** - I graded {N_HUMAN} answers myself on accuracy (1 to 5) in `{HUMAN}`, reading "
          f"each answer against its reference policy:")
    rep.table(hj)
    rep.p(f"Mean absolute difference between my grades and the judge's: **{mad:.2f}** points; share within one "
          f"point: **{within1:.0%}**.")
    print(f"Human vs judge: MAD {mad:.2f}, within one point {within1:.0%}")
else:
    rep.p(f"**Human versus judge:** pending - fill in `{HUMAN}` and run the script again.")
    print("Human grades not filled in yet; the comparison will be added on the next run.")

write_section(REPORT, "evaluation", rep.body(), TITLE, ORDER)
print(f"Evaluation section written to {REPORT} ({time.time() - t0:.0f} s)")