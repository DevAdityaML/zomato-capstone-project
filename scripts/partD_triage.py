"""Part D task 1: prompt-engineered ticket triage, zero-shot vs few-shot, on the same 100 tickets.

Run from the repository root:  PYTHONPATH=. python scripts/partD_triage.py
Writes the 'setup' and 'triage' sections of reports/partD_support_assistant.md.
Uses the local model (Qwen2.5-0.5B-Instruct) if it can be loaded, otherwise the keyword stub (see app/llm.py).
"""
import re
import time

import pandas as pd

from app import llm
from app.partd import ORDER, REPORT, TITLE
from app.triage import LABELS, classify_ticket, load_prompt
from src.reporting import Report, write_section

t0 = time.time()
tickets = pd.read_csv("data/tickets.csv")
sample = tickets.sample(100, random_state=42)
PROMPTS = {"zero-shot": "prompts/triage_zero_shot.txt", "few-shot": "prompts/triage_few_shot.txt"}

# ---------------------------------------------------------------- few-shot examples must not be evaluation texts
few_text = load_prompt(PROMPTS["few-shot"])
examples = re.findall(r"^Ticket: (.+)\n(\{.*\})$", few_text, flags=re.M)
eval_texts = set(sample["text"])
example_texts = [t for t, _ in examples]
assert len(examples) == 6, f"expected 6 worked examples, found {len(examples)}"
assert sorted(re.search(r'"category": "(\w+)"', j).group(1) for _, j in examples) == sorted(LABELS), \
    "need exactly one example per category"
assert not set(example_texts) & eval_texts, "a few-shot example text occurs in the 100 evaluation tickets"
for name, path in PROMPTS.items():
    body = load_prompt(path)
    assert "{ticket}" in body and all(lbl in body for lbl in LABELS) and '"category"' in body, name
print(f"Few-shot examples: 6, one per category, none of them among the {len(eval_texts)} distinct evaluation texts")

backend = llm.backend()
print(f"Language model backend: {backend}")


def evaluate(prompt_path):
    prompt = load_prompt(prompt_path)
    rows = []
    for _, r in sample.iterrows():
        out = classify_ticket(r["text"], prompt)
        rows.append({"ticket_id": r["ticket_id"], "actual": r["category"],
                     "predicted": out["category"] if out["valid"] else "INVALID", "raw": out["raw"]})
    return pd.DataFrame(rows)


results, metrics, per_class, confusions = {}, [], {}, {}
for name, path in PROMPTS.items():
    t1 = time.time()
    res = evaluate(path)
    results[name] = res
    acc = float((res["actual"] == res["predicted"]).mean())     # an invalid output counts as wrong
    invalid = float((res["predicted"] == "INVALID").mean())
    metrics.append({"prompt": name, "accuracy": acc, "invalid-output rate": invalid,
                    "correct": int((res["actual"] == res["predicted"]).sum()),
                    "invalid outputs": int((res["predicted"] == "INVALID").sum()),
                    "seconds": round(time.time() - t1, 1)})
    pc = []
    for lbl in LABELS:
        tp = int(((res["predicted"] == lbl) & (res["actual"] == lbl)).sum())
        pred_n, act_n = int((res["predicted"] == lbl).sum()), int((res["actual"] == lbl).sum())
        pc.append({"category": lbl, "support": act_n, "predicted": pred_n,
                   "precision": tp / pred_n if pred_n else 0.0, "recall": tp / act_n})
    per_class[name] = pd.DataFrame(pc)
    valid = res[res["predicted"] != "INVALID"]                  # the 6 x 6 matrix holds the parsed outputs only
    cm = pd.crosstab(pd.Categorical(valid["actual"], LABELS), pd.Categorical(valid["predicted"], LABELS),
                     dropna=False)
    assert cm.shape == (6, 6) and int(cm.to_numpy().sum()) == len(valid)
    cm.index.name = "actual \\ predicted"
    confusions[name] = (cm, len(valid), len(res) - len(valid))
    print(f"{name:<9} accuracy {acc:.2f}  invalid {invalid:.2f}  ({time.time() - t1:.0f} s)")

# ---------------------------------------------------------------- report sections
setup = Report("setup")
setup.h("0. Free-path choices for this Part")
setup.p(f"- Language model (triage, grounded answers, judge): **{backend}**. `app/llm.py` loads "
        f"`{llm.MODEL_NAME}` with Hugging Face transformers on CPU and decodes greedily (`do_sample=False`). If the "
        f"model cannot be loaded, the same function signatures fall back to a deterministic stub: keyword rules for "
        f"triage, the top retrieved policy text returned verbatim for answers, an overlap-based scorer for the judge.\n"
        f"- Every function the assistant calls lives in importable modules under `app/` and `guardrails/`.")

tri = Report("triage")
tri.h("1. Prompt-engineered ticket triage (task 1)")
tri.p("Two templates, `prompts/triage_zero_shot.txt` and `prompts/triage_few_shot.txt`. Both state a role (support "
      "triage assistant), the task, the six allowed labels with a one-line meaning each, the constraint (exactly one "
      "label, no new labels, no explanation) and the output format (JSON with the single key `category`). The "
      "few-shot template adds six worked examples, one per category.")
tri.p(f"**Text-disjointness:** the 600 tickets come from 30 base complaints with different endings, so the check "
      f"compares texts, not ticket_ids. The script asserts that none of the six example texts occurs among the "
      f"{len(eval_texts)} distinct texts of the 100 evaluation tickets (`tickets.sample(100, random_state=42)`). "
      f"Examples used: " + "; ".join(f"\"{t}\"" for t in example_texts) + ".")
tri.p("`app/triage.py::classify_ticket(text, prompt)` fills the template, generates with greedy decoding, extracts "
      "the first JSON object, and accepts it only if it has the key `category` holding one of the six labels; "
      "anything else is recorded as INVALID and counted as an error (wrong prediction).")
tri.p("**Results on the same 100 tickets:**")
tri.table(pd.DataFrame(metrics))
for name in PROMPTS:
    tri.p(f"**{name}: per-class precision and recall** (INVALID outputs count as wrong for recall):")
    tri.table(per_class[name])
    cm, n_valid, n_invalid = confusions[name]
    tri.p(f"**{name}: 6 by 6 confusion matrix** (rows actual, columns predicted) over the {n_valid} outputs that "
          f"parsed into one of the six labels; the {n_invalid} invalid outputs are not in the matrix and are counted "
          f"as errors in the metrics above:")
    tri.table(cm, index=True, decimals=0)

zs, fs = metrics
changed = results["zero-shot"]["predicted"] != results["few-shot"]["predicted"]
fixed = int((changed & (results["few-shot"]["predicted"] == results["few-shot"]["actual"])).sum())
broken = int((changed & (results["zero-shot"]["predicted"] == results["zero-shot"]["actual"])).sum())
worst_zs = per_class["zero-shot"].sort_values("recall").iloc[0]
if llm.is_local():
    tri.p(f"**What the few-shot examples changed.** Accuracy moved from {zs['accuracy']:.2f} to {fs['accuracy']:.2f} "
          f"and invalid outputs from {zs['invalid outputs']} to {fs['invalid outputs']}. The examples changed "
          f"{int(changed.sum())} of 100 predictions: {fixed} became correct and {broken} became wrong. Showing the exact "
          f"JSON answer six times anchors the small model to the output format, and the examples mark the boundaries "
          f"the label list alone leaves vague - for instance money deducted for a failed order is payment_failure, "
          f"not refund. The weakest zero-shot class was {worst_zs['category']} (recall {worst_zs['recall']:.2f}).")
else:
    tri.p("**What the few-shot examples changed.** With the stub backend both templates give identical results, "
          "because keyword rules ignore the prompt text; the comparison between the templates is only meaningful "
          "with the local model.")

write_section(REPORT, "setup", setup.body(), TITLE, ORDER)
write_section(REPORT, "triage", tri.body(), TITLE, ORDER)
print(f"Triage sections written to {REPORT} ({time.time() - t0:.0f} s)")