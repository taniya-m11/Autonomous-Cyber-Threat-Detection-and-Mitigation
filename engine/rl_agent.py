"""
rl_agent.py
-----------
Reinforcement-Learning based automated mitigation agent.

State  : (threat_type, severity_bucket)
Action : 0 = ignore, 1 = alert_only, 2 = block_ip, 3 = isolate_host
Reward : shaped so the agent learns to match response strength to threat
         severity -- overreacting to normal traffic and underreacting to
         severe attacks are both penalised.

Tabular Q-learning, implemented directly with NumPy -- no external RL
library needed, since the state/action space is small (9 threat labels +
1 zero-day state) x 3 severity buckets x 4 actions.

"Blocking an IP" or "isolating a host" here means writing an action label
to the database and dashboard -- it never touches a real firewall,
router, or OS network stack, which is what keeps this project 100% safe
to run on a personal laptop.
"""

import os
import json
import numpy as np

from .data_simulator import LABELS

ACTIONS = ["ignore", "alert_only", "block_ip", "isolate_host"]
SEVERITY_BUCKETS = ["low", "medium", "high"]
ALL_STATES_LABELS = LABELS + ["unknown_zero_day"]

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
QTABLE_PATH = os.path.join(MODEL_DIR, "q_table.json")

IDEAL_ACTION = {
    ("normal", "low"): 0, ("normal", "medium"): 0, ("normal", "high"): 1,
    ("probe", "low"): 1, ("probe", "medium"): 2, ("probe", "high"): 2,
    ("brute_force", "low"): 1, ("brute_force", "medium"): 2, ("brute_force", "high"): 3,
    ("phishing", "low"): 1, ("phishing", "medium"): 2, ("phishing", "high"): 3,
    ("sql_injection", "low"): 1, ("sql_injection", "medium"): 2, ("sql_injection", "high"): 3,
    ("malware_c2", "low"): 2, ("malware_c2", "medium"): 3, ("malware_c2", "high"): 3,
    ("data_exfiltration", "low"): 2, ("data_exfiltration", "medium"): 3, ("data_exfiltration", "high"): 3,
    ("dos", "low"): 2, ("dos", "medium"): 3, ("dos", "high"): 3,
    ("ransomware", "low"): 2, ("ransomware", "medium"): 3, ("ransomware", "high"): 3,
    ("unknown_zero_day", "low"): 1, ("unknown_zero_day", "medium"): 2, ("unknown_zero_day", "high"): 3,
}


def severity_to_bucket(severity: int) -> str:
    if severity < 34:
        return "low"
    if severity < 67:
        return "medium"
    return "high"


class MitigationAgent:
    def __init__(self, alpha=0.2, gamma=0.9, epsilon=0.15):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.q = {}
        for label in ALL_STATES_LABELS:
            for bucket in SEVERITY_BUCKETS:
                self.q[f"{label}|{bucket}"] = [0.0] * len(ACTIONS)

    def _reward(self, label, bucket, action_idx):
        ideal = IDEAL_ACTION[(label, bucket)]
        if action_idx == ideal:
            return 10
        diff = abs(action_idx - ideal)
        return -6 * diff if action_idx < ideal else -3 * diff

    def train(self, episodes=20000, save=True):
        rng = np.random.default_rng(11)
        states = list(self.q.keys())
        history_reward = []

        for ep in range(episodes):
            state_key = states[rng.integers(0, len(states))]
            label, bucket = state_key.split("|")

            if rng.random() < self.epsilon:
                action_idx = int(rng.integers(0, len(ACTIONS)))
            else:
                action_idx = int(np.argmax(self.q[state_key]))

            reward = self._reward(label, bucket, action_idx)
            history_reward.append(reward)

            old_q = self.q[state_key][action_idx]
            self.q[state_key][action_idx] = old_q + self.alpha * (reward - old_q)

        if save:
            os.makedirs(MODEL_DIR, exist_ok=True)
            with open(QTABLE_PATH, "w") as f:
                json.dump(self.q, f, indent=2)

        return {"avg_reward_last_1000": float(np.mean(history_reward[-1000:])), "episodes": episodes}

    def load(self):
        with open(QTABLE_PATH) as f:
            self.q = json.load(f)
        return self

    def choose_action(self, label: str, severity: int) -> dict:
        bucket = severity_to_bucket(severity)
        key = f"{label}|{bucket}"
        q_values = self.q.get(key, [0.0] * len(ACTIONS))
        action_idx = int(np.argmax(q_values))
        return {
            "action": ACTIONS[action_idx],
            "severity_bucket": bucket,
            "q_values": dict(zip(ACTIONS, q_values)),
        }

    def online_update(self, label: str, severity: int, action: str, correct: bool):
        """Human-in-the-loop continuous learning: an analyst confirming or
        overriding a decision on the dashboard nudges this one Q-value
        immediately -- no retraining job, no restart needed."""
        bucket = severity_to_bucket(severity)
        key = f"{label}|{bucket}"
        if key not in self.q:
            self.q[key] = [0.0] * len(ACTIONS)
        action_idx = ACTIONS.index(action)
        reward = 12 if correct else -10
        old_q = self.q[key][action_idx]
        self.q[key][action_idx] = old_q + self.alpha * (reward - old_q)
        with open(QTABLE_PATH, "w") as f:
            json.dump(self.q, f, indent=2)
        return {"state": key, "action": action, "new_q": self.q[key][action_idx]}


if __name__ == "__main__":
    agent = MitigationAgent()
    stats = agent.train()
    print(stats)
