# Part D - Support assistant: triage, retrieval-augmented answers, guardrails and evaluation

<!-- section:setup -->

## 0. Free-path choices for this Part

- Language model (triage, grounded answers, judge): **local:Qwen/Qwen2.5-0.5B-Instruct**. `app/llm.py` loads `Qwen/Qwen2.5-0.5B-Instruct` with Hugging Face transformers on CPU and decodes greedily (`do_sample=False`). If the model cannot be loaded, the same function signatures fall back to a deterministic stub: keyword rules for triage, the top retrieved policy text returned verbatim for answers, an overlap-based scorer for the judge.
- Every function the assistant calls lives in importable modules under `app/` and `guardrails/`.
<!-- end:setup -->

<!-- section:triage -->

## 1. Prompt-engineered ticket triage (task 1)

Two templates, `prompts/triage_zero_shot.txt` and `prompts/triage_few_shot.txt`. Both state a role (support triage assistant), the task, the six allowed labels with a one-line meaning each, the constraint (exactly one label, no new labels, no explanation) and the output format (JSON with the single key `category`). The few-shot template adds six worked examples, one per category.

**Text-disjointness:** the 600 tickets come from 30 base complaints with different endings, so the check compares texts, not ticket_ids. The script asserts that none of the six example texts occurs among the 78 distinct texts of the 100 evaluation tickets (`tickets.sample(100, random_state=42)`). Examples used: "delivery time keeps increasing please help"; "I want my money back order placed yesterday"; "half of the items are missing this is the third time"; "money was deducted but order failed this is the third time"; "biryani tasted bad and smelled off"; "OTP not coming to my number urgent".

`app/triage.py::classify_ticket(text, prompt)` fills the template, generates with greedy decoding, extracts the first JSON object, and accepts it only if it has the key `category` holding one of the six labels; anything else is recorded as INVALID and counted as an error (wrong prediction).

**Results on the same 100 tickets:**

| prompt | accuracy | invalid-output rate | correct | invalid outputs | seconds |
|---|---|---|---|---|---|
| zero-shot | 0.6800 | 0.0000 | 68 | 0 | 495.8000 |
| few-shot | 0.8100 | 0.0000 | 81 | 0 | 631.5000 |

**zero-shot: per-class precision and recall** (INVALID outputs count as wrong for recall):

| category | support | predicted | precision | recall |
|---|---|---|---|---|
| delivery_delay | 18 | 18 | 1.0000 | 1.0000 |
| refund | 13 | 0 | 0.0000 | 0.0000 |
| wrong_item | 18 | 30 | 0.6000 | 1.0000 |
| payment_failure | 23 | 43 | 0.5349 | 1.0000 |
| food_quality | 15 | 3 | 1.0000 | 0.2000 |
| account | 13 | 6 | 1.0000 | 0.4615 |

**zero-shot: confusion matrix** (rows actual, columns predicted; the INVALID column counts outputs that could not be parsed into one of the six labels):

| actual \ predicted | delivery_delay | refund | wrong_item | payment_failure | food_quality | account | INVALID |
|---|---|---|---|---|---|---|---|
| delivery_delay | 18 | 0 | 0 | 0 | 0 | 0 | 0 |
| refund | 0 | 0 | 0 | 13 | 0 | 0 | 0 |
| wrong_item | 0 | 0 | 18 | 0 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 23 | 0 | 0 | 0 |
| food_quality | 0 | 0 | 12 | 0 | 3 | 0 | 0 |
| account | 0 | 0 | 0 | 7 | 0 | 6 | 0 |

**few-shot: per-class precision and recall** (INVALID outputs count as wrong for recall):

| category | support | predicted | precision | recall |
|---|---|---|---|---|
| delivery_delay | 18 | 18 | 1.0000 | 1.0000 |
| refund | 13 | 13 | 1.0000 | 1.0000 |
| wrong_item | 18 | 30 | 0.6000 | 1.0000 |
| payment_failure | 23 | 30 | 0.7667 | 1.0000 |
| food_quality | 15 | 3 | 1.0000 | 0.2000 |
| account | 13 | 6 | 1.0000 | 0.4615 |

**few-shot: confusion matrix** (rows actual, columns predicted; the INVALID column counts outputs that could not be parsed into one of the six labels):

| actual \ predicted | delivery_delay | refund | wrong_item | payment_failure | food_quality | account | INVALID |
|---|---|---|---|---|---|---|---|
| delivery_delay | 18 | 0 | 0 | 0 | 0 | 0 | 0 |
| refund | 0 | 13 | 0 | 0 | 0 | 0 | 0 |
| wrong_item | 0 | 0 | 18 | 0 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 23 | 0 | 0 | 0 |
| food_quality | 0 | 0 | 12 | 0 | 3 | 0 | 0 |
| account | 0 | 0 | 0 | 7 | 0 | 6 | 0 |

**What the few-shot examples changed.** Accuracy moved from 0.68 to 0.81 and invalid outputs from 0 to 0. The examples changed 17 of 100 predictions: 15 became correct and 2 became wrong. Showing the exact JSON answer six times anchors the small model to the output format, and the examples mark the boundaries the label list alone leaves vague - for instance money deducted for a failed order is payment_failure, not refund. The weakest zero-shot class was refund (recall 0.00).
<!-- end:triage -->
