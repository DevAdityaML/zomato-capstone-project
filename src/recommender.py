"""Item-based collaborative filtering with mean-centred cosine similarity (Part C).

Prediction rule for user u and restaurant i (exactly as the brief specifies):
  neighbours = restaurants u rated (in the fitted ratings) with POSITIVE similarity to i,
               keep at most k=10 with the highest similarity (ties broken by smaller restaurant_id);
  prediction = mean_u + sum(sim * centred rating of u) / sum(|sim|)
  no positive neighbour -> mean_u ; user with no fitted rating -> global mean.
"""
import numpy as np
import pandas as pd


class ItemCF:
    def __init__(self, k=10):
        self.k = k

    def fit(self, ratings):
        """ratings: DataFrame with user_id, restaurant_id, rating."""
        self.items = np.sort(ratings["restaurant_id"].unique())
        self.item_pos = {r: j for j, r in enumerate(self.items)}
        self.global_mean = float(ratings["rating"].mean())
        self.user_mean = ratings.groupby("user_id")["rating"].mean().to_dict()
        centred = ratings["rating"] - ratings["user_id"].map(self.user_mean)
        self.user_items = {}                                  # user -> {restaurant_id: centred rating}
        for u, r, c in zip(ratings["user_id"], ratings["restaurant_id"], centred):
            self.user_items.setdefault(u, {})[r] = float(c)
        users = np.sort(ratings["user_id"].unique())
        upos = {u: n for n, u in enumerate(users)}
        M = np.zeros((len(users), len(self.items)))           # unrated entries count as 0
        M[ratings["user_id"].map(upos).to_numpy(), ratings["restaurant_id"].map(self.item_pos).to_numpy()] = centred
        norms = np.linalg.norm(M, axis=0)
        norms[norms == 0] = 1.0
        self.sim = (M.T @ M) / np.outer(norms, norms)         # item-item cosine similarity
        return self

    def predict_one(self, u, i):
        if u not in self.user_items:
            return self.global_mean
        mu = self.user_mean[u]
        if i not in self.item_pos:
            return mu
        si = self.item_pos[i]
        cand = [(self.sim[si, self.item_pos[j]], j, c) for j, c in self.user_items[u].items()
                if j != i and self.sim[si, self.item_pos[j]] > 0]
        if not cand:
            return mu
        cand.sort(key=lambda t: (-t[0], t[1]))                 # highest similarity, then smaller restaurant_id
        top = cand[: self.k]
        num = sum(s * c for s, _, c in top)
        den = sum(abs(s) for s, _, _ in top)
        return mu + num / den

    def predict(self, df):
        return np.array([self.predict_one(u, i) for u, i in zip(df["user_id"], df["restaurant_id"])])

    def recommend(self, u, already_rated, n=5):
        """Top-n unrated restaurants by predicted rating (rounded to 6 decimals), ties by smaller restaurant_id."""
        rows = [(round(self.predict_one(u, r), 6), r) for r in self.items if r not in already_rated]
        rows.sort(key=lambda t: (-t[0], t[1]))
        return pd.DataFrame(rows[:n], columns=["predicted_rating", "restaurant_id"])[["restaurant_id", "predicted_rating"]]