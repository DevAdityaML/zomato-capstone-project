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

<!-- section:index -->

## 2. Retrieval index (task 2)

Corpus: the 18 documents of `data/help_center.json`, each indexed as the string `<doc_id>: <text>` (for example `ZPOL-GC-04: Gift cards are valid for 12 months from the date...`), because customers quote policy identifiers and the identifier is part of what they search for. The same strings are used by every retriever and by the threshold guardrail.

Embeddings: `sentence-transformers/all-MiniLM-L6-v2` (sentence-transformers, CPU) with `normalize_embeddings=True`, the same model for documents and queries. Asserted: dimension **384**, and every vector has unit length within 1e-6 (norms between 1.0000000 and 1.0000001).

**Chunking check** (a recursive character splitter, `app/retrieval.py::recursive_split`, chunk size 300):

| string | longest (characters) | chunks for 18 documents |
|---|---|---|
| policy text alone | 130 | 18 |
| indexed string `<doc_id>: <text>` | 142 | 18 |

The longest string (142 characters) is well under 300, so the splitter leaves all 18 documents as single chunks either way: one document is one chunk. Splitting would only damage them: each policy is one self-contained rule (a condition plus its outcome, such as a refund window), and cutting it would separate the condition from the outcome and let a retriever return half a rule.

Vector store: a persisted ChromaDB collection `help_center` in `chroma_store/`, created with `configuration={"hnsw": {"space": "cosine"}}` (Chroma's default would be squared Euclidean), so **similarity = 1 - distance**. Metadata per document: `{"category": <two letters after ZPOL->}`. The folder is gitignored; `scripts/partD_build_index.py` rebuilds it with one command.

**Collection count:** 18.

**Metadata-filtered query** - `How long until my cancelled order's money comes back?` restricted with `where={"category": "RF"}` (refund policies only), top 5:

| rank | doc_id | cosine similarity |
|---|---|---|
| 1 | ZPOL-RF-02 | 0.6725 |
| 2 | ZPOL-RF-03 | 0.5267 |
| 3 | ZPOL-RF-01 | 0.5136 |
<!-- end:index -->

<!-- section:retrieval -->

## 3. Retrieval strategies and measurement (task 3)

Four retrievers over the 18 indexed strings, each returning a top 10: (a) **dense** - cosine similarity from the Chroma collection (sentence-transformers/all-MiniLM-L6-v2); (b) **BM25** (`rank_bm25.BM25Okapi`: term frequency, inverse document frequency and length normalisation) over tokens from `re.findall(r"[a-z0-9]+", text.lower())`, so `ZPOL-GC-04` becomes `zpol`, `gc`, `04`, returning only documents with a positive score; (c) **hybrid** - reciprocal rank fusion of the dense and BM25 top 10, score = 1/(60 + dense rank) + 1/(60 + BM25 rank); (d) the hybrid top 10 **re-ordered by a cross-encoder** (cross-encoder/ms-marco-MiniLM-L-6-v2).

**Rank of the expected document for each golden question** ("miss" = not in the top 10):

| # | question | expected | dense | BM25 | hybrid (RRF) | hybrid + cross-encoder |
|---|---|---|---|---|---|---|
| 1 | I never received the paneer roll I paid for, can I get compensated? | ZPOL-RF-01 | 2 | 8 | 3 | 7 |
| 2 | How long until my cancelled order's money comes back? | ZPOL-RF-02 | 1 | 3 | 1 | 1 |
| 3 | The restaurant already started cooking and I cancelled, what do I get back? | ZPOL-RF-03 | 1 | 1 | 1 | 2 |
| 4 | My food came 40 minutes later than promised, do I get anything? | ZPOL-DL-01 | 6 | 1 | 3 | 1 |
| 5 | The delivery partner is not picking up calls | ZPOL-DL-02 | 5 | miss | 9 | 6 |
| 6 | UPI debited my bank but there is no order in the app | ZPOL-PY-01 | 1 | 1 | 1 | 1 |
| 7 | Can I pay cash for a 4,500 rupee party order? | ZPOL-PY-02 | 1 | 2 | 1 | 1 |
| 8 | I want all my personal data erased | ZPOL-AC-01 | 1 | miss | 1 | 1 |
| 9 | How can I change the mobile number linked to my profile? | ZPOL-AC-02 | 1 | 1 | 1 | 1 |
| 10 | The dal was spoiled, until when can I complain? | ZPOL-QL-01 | 1 | miss | 7 | 1 |
| 11 | I am allergic to peanuts, can the kitchen be told? | ZPOL-QL-02 | 1 | 2 | 1 | 1 |
| 12 | I have two coupon codes, can both be applied to one order? | ZPOL-PR-01 | 1 | 1 | 1 | 1 |
| 13 | What does ZPOL-GC-04 say? | ZPOL-GC-04 | 10 | 1 | 2 | 1 |
| 14 | Which form is used for ZF-330 disputes? | ZPOL-RP-07 | 1 | 1 | 1 | 1 |
| 15 | On which weekday do partners receive payouts? | ZPOL-RP-09 | 1 | 2 | 1 | 1 |
| 16 | Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? | ZPOL-PR-02 | 1 | 1 | 1 | 1 |

**Hit Rate at 3 and Mean Reciprocal Rank** (1/rank, 0 for a miss), computed from the table above:

| retriever | Hit Rate at 3 | hits in top 3 | MRR | misses (not in top 10) |
|---|---|---|---|---|
| dense | 0.8125 | 13/16 | 0.8104 | 0 |
| BM25 | 0.7500 | 12/16 | 0.6224 | 3 |
| hybrid (RRF) | 0.8750 | 14/16 | 0.7763 | 0 |
| hybrid + cross-encoder | 0.8750 | 14/16 | 0.8631 | 0 |

**Failure analyses** (questions where a retriever places the expected document outside the top 3):

- **Q1** "I never received the paneer roll I paid for, can I get compensated?" -> expected ZPOL-RF-01; ranks: dense 2, BM25 8, hybrid (RRF) 3, hybrid + cross-encoder 7. Cause: **vocabulary mismatch** (BM25 fails, dense succeeds). The customer's words differ from the policy's (`Refunds for wrong or missing items are approved within 24 ho...`); shared content words: none. Keyword matching cannot bridge synonyms, while the embedding captures the meaning. Fixed (rank 3 or better) by: dense, hybrid (RRF).
- **Q4** "My food came 40 minutes later than promised, do I get anything?" -> expected ZPOL-DL-01; ranks: dense 6, BM25 1, hybrid (RRF) 3, hybrid + cross-encoder 1. Cause: **missing exact term** (dense fails, BM25 succeeds). The question contains exact words that also appear in the policy (minutes, promised, than); BM25 rewards those exact tokens, but the embedding turns the whole sentence into one meaning vector in which they are diluted, so dense retrieval prefers ZPOL-QL-01. Fixed (rank 3 or better) by: BM25, hybrid (RRF), hybrid + cross-encoder.
- **Q5** "The delivery partner is not picking up calls" -> expected ZPOL-DL-02; ranks: dense 5, BM25 miss, hybrid (RRF) 9, hybrid + cross-encoder 6. Cause: **vocabulary mismatch** (both base retrievers struggle). The question's wording (shared content words: none) is far from the policy's (`If the rider cannot be reached for 10 minutes, support re-as...`), and other policies look as close. **No retriever fixes it** - a query rewrite (the language model restates the question in policy vocabulary) or an alias list mapping customer words to policy terms would.
- **Q8** "I want all my personal data erased" -> expected ZPOL-AC-01; ranks: dense 1, BM25 miss, hybrid (RRF) 1, hybrid + cross-encoder 1. Cause: **vocabulary mismatch** (BM25 fails, dense succeeds). The customer's words differ from the policy's (`An account deletion request is completed within 30 days; onl...`); shared content words: none. Keyword matching cannot bridge synonyms, while the embedding captures the meaning. Fixed (rank 3 or better) by: dense, hybrid (RRF), hybrid + cross-encoder.
- **Q10** "The dal was spoiled, until when can I complain?" -> expected ZPOL-QL-01; ranks: dense 1, BM25 miss, hybrid (RRF) 7, hybrid + cross-encoder 1. Cause: **vocabulary mismatch** (BM25 fails, dense succeeds). The customer's words differ from the policy's (`Food quality complaints must be raised within 2 hours of del...`); shared content words: none. Keyword matching cannot bridge synonyms, while the embedding captures the meaning. Fixed (rank 3 or better) by: dense, hybrid + cross-encoder.
- **Q13** "What does ZPOL-GC-04 say?" -> expected ZPOL-GC-04; ranks: dense 10, BM25 1, hybrid (RRF) 2, hybrid + cross-encoder 1. Cause: **missing exact term** (dense fails, BM25 succeeds). The question contains an identifier that also appears in the policy (04, gc, zpol); BM25 rewards those exact tokens, but the embedding turns the whole sentence into one meaning vector in which a code like this carries almost no meaning, so dense retrieval prefers ZPOL-DL-01. Fixed (rank 3 or better) by: BM25, hybrid (RRF), hybrid + cross-encoder.
<!-- end:retrieval -->
