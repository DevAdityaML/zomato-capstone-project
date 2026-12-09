# Part C - Customer segmentation, anomaly detection and restaurant recommendation

All numbers are produced by `scripts/partC_customer_intelligence.py` (helpers in `src/unsupervised.py` and `src/recommender.py`). Every random step uses seed 42.


## 1. Customer segmentation with K-Means (task 1)

The four behavioural columns of customers.csv (monthly_orders, avg_order_value_inr, promo_share, late_night_share) are standardised (mean 0, std 1) so that rupees do not dominate shares. K-Means with 10 initialisations and seed 42 for K = 2 to 7 on 1,800 customers. Dunn index computed from its definition: the minimum Euclidean distance between two points in different clusters divided by the maximum distance between two points in the same cluster.

| K | WCSS (inertia) | Dunn index | min inter-cluster distance | max intra-cluster diameter | WCSS drop from K-1 (%) |
|---|---|---|---|---|---|
| 2 | 3,587.0425 | 0.1740 | 1.0276 | 5.9042 |  |
| 3 | 900.6426 | 0.3342 | 1.0276 | 3.0750 | 74.9000 |
| 4 | 811.7905 | 0.0108 | 0.0333 | 3.0750 | 9.9000 |
| 5 | 741.7513 | 0.0138 | 0.0333 | 2.4213 | 8.6000 |
| 6 | 702.1487 | 0.0282 | 0.0682 | 2.4213 | 5.3000 |
| 7 | 667.2131 | 0.0282 | 0.0682 | 2.4213 | 5.0000 |

**Elbow:** WCSS falls by 74.9% from K = 2 to 3 but only by 9.9% from K = 3 to 4, and by 5.3% and 5.0% at K = 6 and 7; the bend is at **K = 3**. **Dunn index** is highest at **K = 3** (0.3342). Both columns agree, so **K = 3**: beyond it WCSS keeps falling only because more centroids always fit closer, while the Dunn index drops because the extra clusters cut through dense groups.


## 2. Segment profiles and PCA (task 2)

Segment sizes and **unscaled** means for K = 3, with a business name and one action each:

| segment | business name | customers | monthly_orders | avg_order_value_inr | promo_share | late_night_share | recommended action |
|---|---|---|---|---|---|---|---|
| 0 | Premium late-night spenders | 338 | 5.08 | 647.27 | 0.15 | 0.40 | Guarantee rider supply and premium restaurants from 10 pm to 1 am and promote late-night bundles instead of discounts. |
| 1 | Occasional budget customers | 842 | 3.06 | 280.62 | 0.10 | 0.05 | Send a reactivation coupon after 14 days without an order, tied to low-price restaurants, to raise order frequency. |
| 2 | Frequent deal-hunters | 620 | 9.01 | 421.31 | 0.45 | 0.10 | Offer a subscription (free delivery for a monthly fee) to keep their high order frequency while cutting the per-order promo cost. |

**PCA** on the four standardised features:

| component | explained variance ratio | cumulative |
|---|---|---|
| PC1 | 0.5341 | 0.5341 |
| PC2 | 0.4046 | 0.9387 |
| PC3 | 0.0337 | 0.9724 |
| PC4 | 0.0276 | 1.0000 |

The ratios sum to 1.000000 (asserted 1 within 1e-6). **3 components** keep at least 95% of the variance.

Two-dimensional PCA coordinates of each cluster centroid:

| segment | business name | PC1 | PC2 |
|---|---|---|---|
| 0 | Premium late-night spenders | 1.4340 | 2.2305 |
| 1 | Occasional budget customers | -1.5106 | 0.0398 |
| 2 | Frequent deal-hunters | 1.2697 | -1.2700 |

**Limitation:** PCA is linear and ranks directions by variance, not by how well they separate segments, so a 2-D view can overlap groups that are distinct in 4-D. With only four correlated features it barely reduces dimension (3 of 4 components needed for 95%), and each component mixes all features in scaled units, which is hard to explain to a marketing team.


## 3. Anomaly detection: three methods (task 3)

Data: the 11,960 cleaned orders of Part A (train + test together); missing numeric values filled with the column median. Ground truth: 120 of the 120 injected abnormal baskets (`anomaly_truth.csv`) survive cleaning. Isolation Forest uses items, order_value_inr, distance_km, prep_time_min and rider_load, seed 42.

| method | flagged | true positives | precision | recall | F1 |
|---|---|---|---|---|---|
| z-score on order_value_inr (\|z\| > 3) | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| IQR rule on order_value_inr (1.5 x IQR) | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| Isolation Forest, contamination 0.01 (5 features) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |


## 4. Sensitivity and limits (task 4)

Isolation Forest at three contamination levels:

| contamination | flagged | true positives | precision | recall | F1 |
|---|---|---|---|---|---|
| 0.0050 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| 0.0100 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| 0.0200 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

**Which method to deploy (102 words):** Deploy the **z-score on order_value_inr**: in our table it has the highest F1 (1.000). A z-score rule fails when the data is strongly skewed, because the mean and standard deviation no longer describe a typical order, and when many extreme values inflate the standard deviation and so hide each other (masking). Both conditions are present: order_value_inr has skewness 10.58 (Part A), and the 120 huge baskets lift the standard deviation to INR 2,721, so the z cut-off sits at INR 9,184. Even so, these injected baskets are so extreme that z-score still catches them all; IQR flags 156 orders for precision 0.77.

Contamination is a guess of the anomaly share: at 0.005 the forest flags too few orders to catch all 120 (recall 0.50), at 0.02 it flags twice as many as exist (precision 0.50); 0.01 matches the true rate of 1%, which is why it scores best (F1 0.975).


## 5. Item-based collaborative filtering (task 5)

interactions.csv: 19,694 ratings from 2,996 users on 80 restaurants. **Sparsity = 1 - 19,694 / (2,996 x 80) = 0.9178**: about 91.8% of user-restaurant pairs are unrated. (With the full 3,000-user panel as the denominator it is 0.9179.)

Method: 20% of ratings held out at random (seed 42; 15,755 fit / 3,939 test). Each user's fit ratings are mean-centred by that user's mean; item-item cosine similarity is computed between the mean-centred restaurant columns of the user x restaurant matrix, an unrated entry counting as 0. **Neighbour rule:** for user u and restaurant i, take the restaurants u rated in the fit data that have positive similarity to i, keep the 10 most similar (ties by smaller restaurant_id), and predict mean_u + sum(sim x centred rating) / sum(|sim|); with no positive neighbour predict mean_u; for a user with no fit rating predict the global fit mean. Similarities and user means come from the fit ratings only.

| predictor | test RMSE |
|---|---|
| global mean of fit ratings | 1.1751 |
| item-based CF (k = 10, mean-centred cosine) | 1.0055 |

The item-based predictor is lower by 0.170. It wins because it uses each user's own taste (their mean and how they rated similar restaurants), but the gain is limited by sparsity: with 91.8% of the matrix empty, a typical user has rated only about 5.3 restaurants in the fit data, so many predictions rest on one or two neighbours or fall back to the user's mean.

**Top-5 recommendations** after refitting on all ratings (already-rated restaurants excluded; ordered by predicted rating rounded to 6 decimals, ties by smaller restaurant_id):

User 1 (7 ratings, mean 2.14):

| restaurant_id | predicted_rating |
|---|---|
| 71 | 2.469076 |
| 58 | 2.343936 |
| 56 | 2.288605 |
| 46 | 2.282392 |
| 6 | 2.278685 |

User 2 (6 ratings, mean 3.00):

| restaurant_id | predicted_rating |
|---|---|
| 42 | 4.781524 |
| 68 | 4.723649 |
| 10 | 4.698831 |
| 8 | 4.680101 |
| 59 | 4.644614 |

User 3 (3 ratings, mean 2.67):

| restaurant_id | predicted_rating |
|---|---|
| 1 | 4.000000 |
| 11 | 4.000000 |
| 12 | 4.000000 |
| 13 | 4.000000 |
| 14 | 4.000000 |

User 3 has only 3 ratings, so no candidate has a positive-similarity neighbour among them and every prediction equals the user's mean (4.0); the tie-break by smaller restaurant_id decides the list. This is the cold-start problem: such users are better served by popularity or segment-based recommendations.
