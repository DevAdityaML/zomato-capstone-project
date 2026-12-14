"""Structured prediction logging and in-process metrics (Part E task 4).

Every prediction request writes ONE JSON line to logs/predictions.jsonl with: timestamp, model version, endpoint,
the prediction, a confidence value and the latency in milliseconds. The raw request body, customer or restaurant
identifiers, free text and keys are never written. logs/ is gitignored.

Metrics kept in memory by the running service:
- counter: total predictions and total errors
- gauge: share of the last 100 cancel-risk predictions that were flagged
- latency distribution: every request's latency, summarised as P50 / P95 / P99
"""
import json
import os
import threading
import time
from collections import deque

import numpy as np

LOG_PATH = os.environ.get("ZOMATO_LOG_PATH", "logs/predictions.jsonl")


class Metrics:
    def __init__(self, window=100):
        self._lock = threading.Lock()
        self.total_predictions = 0              # counter
        self.total_errors = 0                   # counter
        self._flags = deque(maxlen=window)      # gauge source: last 100 cancel-risk flags
        self.latencies_ms = []                  # latency distribution

    def record(self, endpoint, latency_ms, flagged=None):
        with self._lock:
            self.total_predictions += 1
            self.latencies_ms.append(latency_ms)
            if endpoint == "/predict/cancel-risk" and flagged is not None:
                self._flags.append(int(flagged))

    def record_error(self):
        with self._lock:
            self.total_errors += 1

    def flagged_share(self):
        """Gauge: share of the last 100 cancel-risk predictions that were flagged (None before the first one)."""
        with self._lock:
            return float(np.mean(self._flags)) if self._flags else None

    def latency_percentiles(self):
        with self._lock:
            if not self.latencies_ms:
                return {"p50_ms": None, "p95_ms": None, "p99_ms": None, "mean_ms": None}
            arr = np.array(self.latencies_ms)
        return {"p50_ms": float(np.percentile(arr, 50)), "p95_ms": float(np.percentile(arr, 95)),
                "p99_ms": float(np.percentile(arr, 99)), "mean_ms": float(arr.mean())}

    def snapshot(self):
        return {"total_predictions": self.total_predictions, "total_errors": self.total_errors,
                "flagged_share_last_100": self.flagged_share(), **self.latency_percentiles()}


def log_prediction(endpoint, model_version, prediction, confidence, latency_ms, path=None):
    """Append one JSON line. Only the fields below are written - never the request body or personal data."""
    path = path or LOG_PATH
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    line = {"timestamp": round(time.time(), 3), "model_version": model_version, "endpoint": endpoint,
            "prediction": prediction, "confidence": round(float(confidence), 4), "latency_ms": round(latency_ms, 3)}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")
    return line