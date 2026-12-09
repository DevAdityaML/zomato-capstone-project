"""Helpers for Part C: Dunn index (from its definition) and scoring anomaly flags against ground truth."""
import numpy as np
from scipy.spatial.distance import pdist, squareform


def dunn_index(X, labels):
    """Dunn index = min distance between points of DIFFERENT clusters / max distance between two points of the SAME
    cluster (the largest cluster diameter). Higher is better: compact, well-separated clusters."""
    D = squareform(pdist(X))
    same = labels[:, None] == labels[None, :]
    min_inter = D[~same].min()
    max_intra = D[same].max()
    return float(min_inter / max_intra), float(min_inter), float(max_intra)


def score_flags(flags, truth):
    """flags, truth: boolean arrays over the same rows. Returns flagged count, TP, precision, recall, F1."""
    flags, truth = np.asarray(flags, bool), np.asarray(truth, bool)
    tp = int((flags & truth).sum())
    flagged = int(flags.sum())
    precision = tp / flagged if flagged else 0.0
    recall = tp / int(truth.sum())
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"flagged": flagged, "true positives": tp, "precision": precision, "recall": recall, "F1": f1}