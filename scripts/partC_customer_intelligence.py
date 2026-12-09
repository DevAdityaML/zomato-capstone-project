"""Part C: customer segmentation, anomaly detection and item-based restaurant recommendation.

Run from the repository root:  PYTHONPATH=. python scripts/partC_customer_intelligence.py
Reads data/customers.csv, data/train.csv + data/test.csv (Part A cleaned orders), data/anomaly_truth.csv and
data/interactions.csv. Writes reports/partC_customer_intelligence.md.
"""
import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.recommender import ItemCF
from src.reporting import Report
from src.unsupervised import dunn_index, score_flags

SEED = 42
t0 = time.time()
rep = Report("Part C - Customer segmentation, anomaly detection and restaurant recommendation")
rep.p("All numbers are produced by `scripts/partC_customer_intelligence.py` (helpers in `src/unsupervised.py` and "
      "`src/recommender.py`). Every random step uses seed 42.")

# ====================================================================== Task 1: segmentation
FEATS = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
customers = pd.read_csv("data/customers.csv")
Xc = StandardScaler().fit_transform(customers[FEATS])
k_rows, fits = [], {}
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Xc)
    dunn, min_inter, max_intra = dunn_index(Xc, km.labels_)
    fits[k] = km
    k_rows.append({"K": k, "WCSS (inertia)": float(km.inertia_), "Dunn index": dunn,
                   "min inter-cluster distance": min_inter, "max intra-cluster diameter": max_intra})
k_df = pd.DataFrame(k_rows)
k_df["WCSS drop from K-1 (%)"] = (-k_df["WCSS (inertia)"].pct_change() * 100).round(1)
best_dunn_k = int(k_df.loc[k_df["Dunn index"].idxmax(), "K"])
drops = k_df.set_index("K")["WCSS drop from K-1 (%)"]
# Elbow: the last K whose WCSS drop is still large (at least twice the next drop).
elbow_k = next((k for k in range(3, 7) if drops[k] >= 2 * drops[k + 1]), 3)
K = elbow_k if elbow_k == best_dunn_k else best_dunn_k
km = fits[K]
customers["segment"] = km.labels_
print(f"Segmentation: elbow K={elbow_k}, best Dunn K={best_dunn_k}; chosen K={K}")

rep.h("1. Customer segmentation with K-Means (task 1)")
rep.p(f"The four behavioural columns of customers.csv ({', '.join(FEATS)}) are standardised (mean 0, std 1) so that "
      f"rupees do not dominate shares. K-Means with 10 initialisations and seed 42 for K = 2 to 7 on {len(customers):,} "
      f"customers. Dunn index computed from its definition: the minimum Euclidean distance between two points in "
      f"different clusters divided by the maximum distance between two points in the same cluster.")
rep.table(k_df)
rep.p(f"**Elbow:** WCSS falls by {drops[3]:.1f}% from K = 2 to 3 but only by {drops[4]:.1f}% from K = 3 to 4, and by "
      f"{drops[6]:.1f}% and {drops[7]:.1f}% at K = 6 and 7; the bend is at **K = {elbow_k}**. **Dunn index** is highest "
      f"at **K = {best_dunn_k}** ({k_df.loc[k_df.K == best_dunn_k, 'Dunn index'].iloc[0]:.4f}). "
      + (f"Both columns agree, so **K = {K}**: beyond it WCSS keeps falling only because more centroids always fit "
         f"closer, while the Dunn index drops because the extra clusters cut through dense groups." if elbow_k == best_dunn_k
         else f"The two disagree; we choose **K = {K}**, the Dunn maximum, because it measures separation directly "
              f"while WCSS always falls as K grows."))

# ====================================================================== Task 2: profiles and PCA
prof = customers.groupby("segment").agg(customers=("customer_id", "size"),
                                        **{f: (f, "mean") for f in FEATS}).reset_index()
z = (prof[FEATS] - customers[FEATS].mean()) / customers[FEATS].std()
NAMES = {"monthly_orders": "Frequent deal-hunters", "promo_share": "Frequent deal-hunters",
         "avg_order_value_inr": "Premium late-night spenders", "late_night_share": "Premium late-night spenders"}
ACTIONS = {
    "Frequent deal-hunters": "Offer a subscription (free delivery for a monthly fee) to keep their high order "
                             "frequency while cutting the per-order promo cost.",
    "Premium late-night spenders": "Guarantee rider supply and premium restaurants from 10 pm to 1 am and promote "
                                   "late-night bundles instead of discounts.",
    "Occasional budget customers": "Send a reactivation coupon after 14 days without an order, tied to low-price "
                                   "restaurants, to raise order frequency.",
}
names, actions = [], []
for _, r in z.iterrows():
    if r.max() < 0.3:                                       # below average on everything that drives value
        name = "Occasional budget customers"
    else:
        name = NAMES[r.idxmax()]
    if name in names:
        name = f"{name} ({r.idxmax().replace('_', ' ')})"
    names.append(name)
    actions.append(ACTIONS.get(name.split(" (")[0], "Target with offers matched to its strongest trait."))
prof.insert(1, "business name", names)
prof["recommended action"] = actions

pca = PCA(random_state=SEED).fit(Xc)
evr = pca.explained_variance_ratio_
n95 = int(np.searchsorted(np.cumsum(evr), 0.95) + 1)
assert abs(evr.sum() - 1) < 1e-6
centroids_2d = pca.transform(km.cluster_centers_)[:, :2]

rep.h("2. Segment profiles and PCA (task 2)")
rep.p(f"Segment sizes and **unscaled** means for K = {K}, with a business name and one action each:")
rep.table(prof, decimals=2)
rep.p("**PCA** on the four standardised features:")
rep.table(pd.DataFrame({"component": [f"PC{i + 1}" for i in range(len(evr))], "explained variance ratio": evr,
                        "cumulative": np.cumsum(evr)}))
rep.p(f"The ratios sum to {evr.sum():.6f} (asserted 1 within 1e-6). **{n95} components** keep at least 95% of the "
      f"variance.")
rep.p("Two-dimensional PCA coordinates of each cluster centroid:")
rep.table(pd.DataFrame({"segment": range(K), "business name": names, "PC1": centroids_2d[:, 0],
                        "PC2": centroids_2d[:, 1]}))
rep.p("**Limitation:** PCA is linear and ranks directions by variance, not by how well they separate segments, so a "
      "2-D view can overlap groups that are distinct in 4-D. With only four correlated features it barely reduces "
      f"dimension ({n95} of 4 components needed for 95%), and each component mixes all features in scaled units, "
      "which is hard to explain to a marketing team.")

# ====================================================================== Task 3: anomaly detection
orders = pd.concat([pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")], ignore_index=True)
truth_ids = set(pd.read_csv("data/anomaly_truth.csv")["order_id"])
truth = orders["order_id"].isin(truth_ids).to_numpy()
AF = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
for c in AF:
    orders[c] = orders[c].fillna(orders[c].median())        # median imputation, as the brief asks
v = orders["order_value_inr"]
z_flags = (np.abs((v - v.mean()) / v.std()) > 3).to_numpy()
q1, q3 = v.quantile([0.25, 0.75])
iqr_flags = ((v < q1 - 1.5 * (q3 - q1)) | (v > q3 + 1.5 * (q3 - q1))).to_numpy()


def iso_flags(contamination):
    iso = IsolationForest(contamination=contamination, random_state=SEED).fit(orders[AF])
    return iso.predict(orders[AF]) == -1


anom = pd.DataFrame([
    {"method": "z-score on order_value_inr (|z| > 3)", **score_flags(z_flags, truth)},
    {"method": "IQR rule on order_value_inr (1.5 x IQR)", **score_flags(iqr_flags, truth)},
    {"method": "Isolation Forest, contamination 0.01 (5 features)", **score_flags(iso_flags(0.01), truth)},
])
print(anom[["method", "flagged", "true positives", "precision", "recall", "F1"]].to_string(index=False))

rep.h("3. Anomaly detection: three methods (task 3)")
rep.p(f"Data: the {len(orders):,} cleaned orders of Part A (train + test together); missing numeric values filled "
      f"with the column median. Ground truth: {int(truth.sum())} of the 120 injected abnormal baskets "
      f"(`anomaly_truth.csv`) survive cleaning. Isolation Forest uses items, order_value_inr, distance_km, "
      f"prep_time_min and rider_load, seed 42.")
rep.table(anom)

# ====================================================================== Task 4: sensitivity and limits
sens = pd.DataFrame([{"contamination": c, **score_flags(iso_flags(c), truth)} for c in (0.005, 0.01, 0.02)])
skew_train = float(stats.skew(pd.read_csv("data/train.csv")["order_value_inr"]))
mean_all, std_all = float(v.mean()), float(v.std())
normal_v = v[~truth]
z_threshold_value = mean_all + 3 * std_all
best = anom.loc[anom["F1"].idxmax()]
iqr_row, z_row = anom.iloc[1], anom.iloc[0]

rep.h("4. Sensitivity and limits (task 4)")
rep.p("Isolation Forest at three contamination levels:")
rep.table(sens)
iso_best = sens.loc[sens["F1"].idxmax()]
paragraph = (
    f"Deploy the **{best['method'].split(' (')[0].split(',')[0]}**: in our table it has the highest F1 "
    f"({best['F1']:.3f}). A z-score rule fails when the data is strongly skewed, because the mean and standard "
    f"deviation no longer describe a typical order, and when many extreme values inflate the standard deviation and "
    f"so hide each other (masking). Both conditions are present: order_value_inr has skewness {skew_train:.2f} "
    f"(Part A), and the 120 huge baskets lift the standard deviation to INR {std_all:,.0f}, so the z cut-off sits at "
    f"INR {z_threshold_value:,.0f}. Even so, these injected baskets are so extreme that z-score still "
    f"{'catches them all' if z_row['recall'] == 1 else f'reaches recall {z_row.recall:.2f}'}; IQR flags "
    f"{int(iqr_row['flagged'])} orders for precision {iqr_row['precision']:.2f}.")
n_words = len(paragraph.replace("**", "").split())
assert n_words <= 120, n_words
rep.p(f"**Which method to deploy ({n_words} words):** {paragraph}")
rep.p(f"Contamination is a guess of the anomaly share: at 0.005 the forest flags too few orders to catch all 120 "
      f"(recall {sens.loc[0, 'recall']:.2f}), at 0.02 it flags twice as many as exist (precision "
      f"{sens.loc[2, 'precision']:.2f}); 0.01 matches the true rate of 1%, which is why it scores best "
      f"(F1 {iso_best['F1']:.3f}).")
print(f"Isolation Forest F1 by contamination: {dict(zip(sens.contamination, sens.F1.round(3)))}")

# ====================================================================== Task 5: item-based collaborative filtering
ratings = pd.read_csv("data/interactions.csv")
n_users, n_items = ratings["user_id"].nunique(), ratings["restaurant_id"].nunique()
sparsity = 1 - len(ratings) / (n_users * n_items)
r_train, r_test = train_test_split(ratings, test_size=0.2, random_state=SEED)
cf = ItemCF(k=10).fit(r_train)
pred = cf.predict(r_test)
rmse_item = float(np.sqrt(((r_test["rating"] - pred) ** 2).mean()))
rmse_global = float(np.sqrt(((r_test["rating"] - r_train["rating"].mean()) ** 2).mean()))
assert rmse_item < rmse_global
print(f"Recommender: sparsity {sparsity:.4f}; test RMSE global mean {rmse_global:.4f}, item-based {rmse_item:.4f}")

cf_all = ItemCF(k=10).fit(ratings)                      # refit on all ratings for the final lists
lists = []
for u in (1, 2, 3):
    rated = set(ratings.loc[ratings["user_id"] == u, "restaurant_id"])
    rec = cf_all.recommend(u, rated, n=5)
    assert not set(rec["restaurant_id"]) & rated
    lists.append((u, len(rated), cf_all.user_mean[u], rec))
    print(f"  user {u} ({len(rated)} ratings): {rec['restaurant_id'].tolist()}")

rep.h("5. Item-based collaborative filtering (task 5)")
rep.p(f"interactions.csv: {len(ratings):,} ratings from {n_users:,} users on {n_items} restaurants. "
      f"**Sparsity = 1 - {len(ratings):,} / ({n_users:,} x {n_items}) = {sparsity:.4f}**: about "
      f"{100 * sparsity:.1f}% of user-restaurant pairs are unrated. (With the full 3,000-user panel as the "
      f"denominator it is {1 - len(ratings) / (3000 * n_items):.4f}.)")
rep.p(f"Method: 20% of ratings held out at random (seed 42; {len(r_train):,} fit / {len(r_test):,} test). Each user's "
      f"fit ratings are mean-centred by that user's mean; item-item cosine similarity is computed between the "
      f"mean-centred restaurant columns of the user x restaurant matrix, an unrated entry counting as 0. "
      f"**Neighbour rule:** for user u and restaurant i, take the restaurants u rated in the fit data that have "
      f"positive similarity to i, keep the 10 most similar (ties by smaller restaurant_id), and predict "
      f"mean_u + sum(sim x centred rating) / sum(|sim|); with no positive neighbour predict mean_u; for a user with no "
      f"fit rating predict the global fit mean. Similarities and user means come from the fit ratings only.")
rep.table(pd.DataFrame([
    {"predictor": "global mean of fit ratings", "test RMSE": rmse_global},
    {"predictor": "item-based CF (k = 10, mean-centred cosine)", "test RMSE": rmse_item},
]))
rep.p(f"The item-based predictor is lower by {rmse_global - rmse_item:.3f}. It wins because it uses each user's own "
      f"taste (their mean and how they rated similar restaurants), but the gain is limited by sparsity: with "
      f"{100 * sparsity:.1f}% of the matrix empty, a typical user has rated only about "
      f"{len(r_train) / n_users:.1f} restaurants in the fit data, so many predictions rest on one or two neighbours or "
      f"fall back to the user's mean.")
rep.p("**Top-5 recommendations** after refitting on all ratings (already-rated restaurants excluded; ordered by "
      "predicted rating rounded to 6 decimals, ties by smaller restaurant_id):")
for u, n_rated, mu, rec in lists:
    rep.p(f"User {u} ({n_rated} ratings, mean {mu:.2f}):")
    rep.table(rec, decimals=6)
rep.p("User 3 has only 3 ratings, so no candidate has a positive-similarity neighbour among them and every "
      "prediction equals the user's mean (4.0); the tie-break by smaller restaurant_id decides the list. This is the "
      "cold-start problem: such users are better served by popularity or segment-based recommendations.")

rep.save("reports/partC_customer_intelligence.md")
print(f"Report written to reports/partC_customer_intelligence.md ({time.time() - t0:.0f} s)")