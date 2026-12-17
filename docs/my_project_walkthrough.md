# My project walkthrough (in my own words)

## Part A - Data foundation
1. What was dirty in orders.csv, and how did I clean it? 
Ans.orders.csv had 400 exact duplicate rows, city names in mixed case with extra spaces and "Bangalore" instead of "Bengaluru", order times in two formats, some order values stored as text like "INR 1,240", weather written as the text "NA", 25 orders with zero items and 15 negative distances. I removed duplicates, standardised cities, parsed both date formats, converted values to numbers, turned "NA" into a real missing value, and dropped the 40 impossible rows, leaving 11,960 orders.

2. Why did I stratify the 80/20 split on `cancelled`, and why are imputation values computed on the training set only?
Ans. Only about 6.5% of orders are cancelled, so I stratified the 80/20 split on `cancelled` to keep the same cancel rate in train and test (9,568 / 2,392 rows). Missing values are filled with medians and the mode computed on the training set only, because using test statistics would leak information about the test set and make my test score look better than it really is.

## Part B - Predictive models
3. Why Lasso for ETA, and what does "62.2% lower RMSE than the baseline" mean?
Ans. Lasso is a linear model with an L1 penalty that can shrink weak features to exactly zero, so it is simple and interpretable; it matched the more complex models in cross-validation. Its test RMSE is 5.58 minutes against 14.75 for always predicting the average delivery time, so the error is 62.2% lower, above the 30% target.
4. Why PR-AUC instead of accuracy for cancellation risk?
Ans. With 6.5% cancellations, predicting "never cancelled" is already 93.5% accurate but catches no cancellation at all. PR-AUC measures how well the model ranks the rare positive class; a model with no skill scores about 0.065, and mine scores 0.337, about 5 times better.
5. Why is my threshold 0.60 and not 0.5? Why did a Linux run pick a different model?
Ans. Missing a cancellation costs about INR 120 but an unnecessary confirmation only INR 15, so I chose the threshold that minimises total cost on out-of-fold training predictions instead of the default 0.5. On my laptop XGBoost won with threshold 0.60. On Linux, logistic regression won, because the top models were a near-tie and tiny CPU differences flipped the winner; its probabilities are on a different scale, so its best threshold was 0.10. Every later script reads the saved model and threshold, so nothing breaks.
6. Why did the neural network lose, and what does early stopping do?
Ans. The data is small, tabular and mostly linear, where tree models and logisti regression are hard to beat; the MLP reached test PR-AUC 0.30 against about 0.33 for Stage 2. Early stopping watched validation PR-AUC: the best was at epoch 9, training stopped after 8 epochs without improvement (epoch 17), and the weights from epoch 9 were restored to avoid overfitting.

## Part C - Customer intelligence
7. How did I choose K = 3 segments?
Ans. I ran K-Means for several K on standardised customer features. The elbow of the inertia curve and the best Dunn index (well-separated, compact clusters) both pointed to K = 3, so the choice is supported by two independent criteria.
8. Why did the z-score detector beat IQR and Isolation Forest here?
Ans. The injected anomalies are baskets with extreme order values, far beyond three standard deviations, so a z-score on order value catches all 120 with no false alarms (F1 1.0). The IQR rule also flags the natural long tail of large but normal orders (156 flagged, precision 0.77), and Isolation Forest uses five features, which dilutes the one signal that matters and makes it sensitive to the contamination setting.


## Part D - Support assistant
9. How does my assistant answer a question, step by step (retrieval -> threshold -> prompt -> guardrails)?
Ans.  First, a content policy checks for self-harm (supportive message), violence, harassment or hate (blocked). Then a two-level injection check: keywords, plus a Qwen classifier. Next, if the top dense cosine similarity is below 0.25, it refuses without generating. Otherwise it retrieves with BM25 + dense search fused by reciprocal rank fusion, reranks with a cross-encoder, puts the top 3 policies into the prompt ("answer only using the context"), and Qwen generates the answer. Finally, an output guard masks e-mails, phone and card numbers and removes unknown links.
10. Why threshold 0.25, and which out-of-scope questions still got through?
Ans. I swept thresholds from 0.25 to 0.50. 0.25 gave the best combined result (all 16 real questions answered and 6 of 8 out-of-scope questions refused, 0.917); a higher threshold started refusing real questions. "Do you deliver to London?" (0.379) and "Can I order alcohol?" (0.317) still passed, because they use delivery words; the prompt's "say you do not know" is the second line of defence.
11. What did comparing my grades with the LLM judge show?
Ans. I graded 8 answers myself. The mean absolute difference from the Qwen 0.5B judge was 1.5 points, and only 50% were within one point. The judge also gave the same score to all five dimensions for most answers (a halo effect), and scored a wrong answer 5 out of 5, so a 0.5B model is not a reliable judge; a bigger judge model or human review is needed.

## Part E - Serving and responsible AI
12. What is training-serving skew, and how does my pipeline prevent it?
Ans. Skew happens when the features at serving time are computed differently from training, so the model silently gets different inputs. I avoided it by putting `build_features` inside the saved pipeline as its first step, with the training-set restaurant counts frozen in it; the API only passes raw order fields. My API checks prove the API output equals the offline pipeline to within 1e-9 (the difference was exactly 0).
13. Why does P99 latency matter more than the average? What does PSI 4.89 on distance mean?
Ans. The average latency (367 ms) hides the slow requests; P99 (7,369 ms) is what 1 request in 100 actually experiences, here the assistant calls, so latency targets and alerts are set on P99. PSI compares a feature's distribution with the training data: below 0.1 is no drift, above 0.2 is significant. Adding 4 km to every distance gave PSI 4.89, a massive shift, so the model would need retraining before its estimates could be trusted. 
14. My selection ratio across cities is 0.754. What does that mean, and what would I do about it?
Ans. The lowest city's flag rate (Delhi 14.2%) divided by the highest (Mumbai 18.9%) is 0.754, below the 0.80 rule of thumb, so it is flagged. But each city has only 25 to 41 cancellations in the test set, so the gap rests on a few orders, and part of it reflects real risk differences. I would keep measuring on more data; one mitigation is a separate threshold per city to equalise the true-positive rate, at the cost of slightly higher total cost and treating cities differently.