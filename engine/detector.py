"""
detector.py
-----------
The AI/ML threat-detection engine. A RandomForestClassifier learns to tell
apart normal traffic from 8 attack patterns using the synthetic features
from data_simulator.py.
"""

import os
import json
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler

from .data_simulator import generate_dataset, FEATURE_NAMES, LABELS

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
MODEL_PATH = os.path.join(MODEL_DIR, "threat_detector.joblib")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.joblib")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.json")
NORMAL_PROFILE_PATH = os.path.join(MODEL_DIR, "normal_profile.json")

BASE_SEVERITY = {
    "normal": 0, "probe": 35, "brute_force": 55, "sql_injection": 60,
    "phishing": 65, "malware_c2": 75, "data_exfiltration": 80,
    "dos": 85, "ransomware": 95,
}


class ThreatDetector:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.normal_profile = None   # mean/std per feature for normal traffic

    def train(self, n_per_class=1500, save=True):
        data = generate_dataset(n_per_class=n_per_class)
        X = data[FEATURE_NAMES].values
        y = data["label"].values

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=7, stratify=y
        )

        self.scaler = StandardScaler().fit(X_train)
        X_train_s = self.scaler.transform(X_train)
        X_test_s = self.scaler.transform(X_test)

        self.model = RandomForestClassifier(
            n_estimators=200, max_depth=12, random_state=7,
            n_jobs=-1, class_weight="balanced",
        )
        self.model.fit(X_train_s, y_train)

        preds = self.model.predict(X_test_s)
        acc = accuracy_score(y_test, preds)
        cm = confusion_matrix(y_test, preds, labels=LABELS).tolist()
        report = classification_report(y_test, preds, labels=LABELS, output_dict=True)
        importances = dict(zip(FEATURE_NAMES, self.model.feature_importances_.tolist()))

        normal_rows = data[data["label"] == "normal"][FEATURE_NAMES]
        self.normal_profile = {
            "mean": normal_rows.mean().to_dict(),
            "std": (normal_rows.std() + 1e-6).to_dict(),
        }

        metrics = {
            "accuracy": acc, "labels": LABELS, "confusion_matrix": cm,
            "classification_report": report, "feature_importances": importances,
        }

        if save:
            os.makedirs(MODEL_DIR, exist_ok=True)
            joblib.dump(self.model, MODEL_PATH)
            joblib.dump(self.scaler, SCALER_PATH)
            with open(METRICS_PATH, "w") as f:
                json.dump(metrics, f, indent=2)
            with open(NORMAL_PROFILE_PATH, "w") as f:
                json.dump(self.normal_profile, f, indent=2)

        return metrics

    def load(self):
        self.model = joblib.load(MODEL_PATH)
        self.scaler = joblib.load(SCALER_PATH)
        with open(NORMAL_PROFILE_PATH) as f:
            self.normal_profile = json.load(f)
        return self

    def is_ready(self):
        return self.model is not None and self.scaler is not None

    def predict_event(self, event: dict):
        x = np.array([[event[f] for f in FEATURE_NAMES]])
        x_s = self.scaler.transform(x)
        proba = self.model.predict_proba(x_s)[0]
        classes = self.model.classes_
        idx = int(np.argmax(proba))
        label = classes[idx]
        confidence = float(proba[idx])

        base = BASE_SEVERITY.get(label, 40)
        severity = int(min(100, base * (0.5 + confidence)))

        top_factors = self._explain(event, label)

        return {
            "predicted_label": label,
            "confidence": round(confidence, 4),
            "severity": severity,
            "class_probabilities": {c: round(float(p), 4) for c, p in zip(classes, proba)},
            "top_factors": top_factors,
        }

    def _explain(self, event, label):
        """Local explainability: z-score each feature against the normal
        profile, weight by global feature importance, return top 3."""
        if self.normal_profile is None:
            return []
        metrics = ThreatDetector.load_saved_metrics()
        importances = metrics["feature_importances"] if metrics else {f: 1 for f in FEATURE_NAMES}
        scored = []
        for f in FEATURE_NAMES:
            mean = self.normal_profile["mean"][f]
            std = self.normal_profile["std"][f]
            z = abs(event[f] - mean) / std
            scored.append((f, z * importances.get(f, 1)))
        scored.sort(key=lambda t: -t[1])
        return [f for f, _ in scored[:3]]

    @staticmethod
    def load_saved_metrics():
        if os.path.exists(METRICS_PATH):
            with open(METRICS_PATH) as f:
                return json.load(f)
        return None


if __name__ == "__main__":
    det = ThreatDetector()
    m = det.train()
    print("Accuracy:", m["accuracy"])
