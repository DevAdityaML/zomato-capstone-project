# Decision records and risk register

## DR-1: Choose the cancel-risk threshold by business cost, not at 0.5

- **Context:** only about 6.5 percent of orders are cancelled. A missed cancellation costs about INR 120 (wasted
  dispatch and food), an unnecessary confirmation about INR 15. At the default threshold of 0.5 the model flags
  very few orders and misses most cancellations.
- **Decision:** pick the threshold that minimises expected cost per 1,000 orders on out-of-fold training
  probabilities (stratified 5-fold, seed 42), save it in `models/cancel_threshold.json`, and serve that value.
- **Consequence:** more orders are flagged and more confirmations are sent, but total cost is lower than at 0.5.
  The threshold must be re-derived whenever the model or the cost figures change.

## DR-2: Put feature engineering inside the saved pipelines

- **Context:** if the API rebuilt features with its own code, any difference from training (for example
  restaurant order counts recomputed from request data) would silently change predictions: training-serving skew.
- **Decision:** both saved pipelines start with `FunctionTransformer(build_features, kw_args={"freq_counts": ...})`
  with the training-set counts frozen inside; the API passes raw order fields only.
- **Consequence:** `tests/api_checks.py` proves the API equals the offline output within 1e-9. The price is that
  any change to `build_features` requires retraining and re-saving both pipelines.

## DR-3: Run a small local language model, with a stub fallback, for the support assistant

- **Context:** the course runs on free resources; a hosted LLM API would need keys, cost money and send customer
  messages to a third party.
- **Decision:** use Qwen2.5-0.5B-Instruct locally with MiniLM embeddings, a cross-encoder reranker and a Chroma
  store; refuse below a similarity threshold; keep a deterministic stub (`ZOMATO_LLM=stub`) for machines without
  the model.
- **Consequence:** no keys and no data leave the machine, but answers are weaker (several wrong answers in the
  golden set), each call takes seconds on a CPU (the P99 latency), and the 0.5B model is an unreliable judge
  (mean absolute difference 1.5 points from my own grades).

## DR-4: Keep identifiers out of the prediction logs

- **Context:** logs are needed for latency, error and drift monitoring, and logs are widely read and kept long.
- **Decision:** each log line holds only timestamp, model version, endpoint, prediction, confidence and latency;
  no request body, customer or restaurant ID, free text or key. `logs/` is gitignored.
- **Consequence:** a single customer's request cannot be traced from the logs; investigating one case would need
  a separate, access-controlled request table.

## Risk register

| Risk | Likelihood | Impact | Mitigation | Owner |
|---|---|---|---|---|
| Input drift (longer distances, monsoon weather) degrades ETA and cancel risk | High (seasonal) | Medium | Weekly KS + PSI checks (`mlops/drift.py`), retraining rule, release gates | ML engineer |
| Assistant gives a wrong policy answer (e.g. on cash limits) | Medium | High | Similarity-threshold refusal, answers cite the policy ID, human escalation link, periodic judge + human review | Support lead |
| Prompt injection or personal data in assistant output | Medium | High | Two-level injection check, output guard masking e-mail, phone, card numbers and unknown links | ML engineer |
| Cancel-risk flag treats some cities or cash-on-delivery customers worse | Medium | Medium | Per-city fairness report each release; actions limited to a message or a helpful call, never a refusal | Product owner |
| Saved models and real data drift apart from the synthetic training data | High | Medium | Model cards state the synthetic origin; retrain on real data before any production use | ML engineer |
| Tail latency from the language model blocks other requests | Medium | Medium | Alert on P99; run the assistant as a separate worker; cache answers to frequent questions | Platform engineer |