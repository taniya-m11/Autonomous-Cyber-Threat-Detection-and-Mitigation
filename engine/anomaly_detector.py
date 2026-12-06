"""
anomaly_detector.py
--------------------
Novel Module 1 — Zero-Day Anomaly Sentinel.

A second model, trained completely differently from the Random Forest
classifier: an Isolation Forest shown ONLY normal traffic, never a single
attack example. It learns the shape of ordinary behavior and flags
anything that doesn't match it -- including attack types the classifier
was never trained to recognize by name.
"""

import os
import json
import joblib
import numpy as np
from sklearn.ensemble import IsolationForest

from .data_simulator import generate_dataset, FEATURE_NAMES

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
MODEL_PATH = os.path.join(MODEL_DIR, "anomaly_detector.joblib")

CONFIDENCE_FLOOR = 0.55     # below this, the classifier is "not sure"
ANOMALY_THRESHOLD = 0.62    # anomaly score at/above this counts as suspicious
NORMAL_OVERRIDE_THRESHOLD = 0.85  # catches a confidently-wrong "normal" call


class AnomalySentinel:
    def __init__(self):
        self.model = None

    def train(self, n_per_class=1500, save=True):
        data = generate_dataset(n_per_class=n_per_class)
        normal_only = data[data["label"] == "normal"][FEATURE_NAMES].values

        self.model = IsolationForest(
            n_estimators=200, contamination=0.05, random_state=7, n_jobs=-1
        )
        self.model.fit(normal_only)

        if save:
            os.makedirs(MODEL_DIR, exist_ok=True)
            joblib.dump(self.model, MODEL_PATH)
        return self

    def load(self):
        self.model = joblib.load(MODEL_PATH)
        return self

    def _anomaly_score(self, event: dict) -> float:
        x = np.array([[event[f] for f in FEATURE_NAMES]])
        raw = self.model.decision_function(x)[0]   # ~ +0.3 normal .. -0.3 unusual
        return float(np.clip(0.5 - raw, 0.0, 1.0))

    def evaluate(self, predicted_label, confidence, event):
        """Returns (is_zero_day: bool, anomaly_score: float)."""
        score = self._anomaly_score(event)

        if predicted_label == "normal":
            is_zero_day = score >= NORMAL_OVERRIDE_THRESHOLD
        else:
            is_zero_day = (confidence < CONFIDENCE_FLOOR) and (score >= ANOMALY_THRESHOLD)

        return is_zero_day, round(score, 4)


if __name__ == "__main__":
    s = AnomalySentinel()
    s.train()
    print("Anomaly sentinel trained.")
