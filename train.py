"""
train.py
--------
Run this once before starting the dashboard:  python train.py
Trains the Random Forest detector, the Isolation Forest zero-day
sentinel, and the Q-learning mitigation agent, then initializes the
local SQLite database. Runs in under a minute on a normal laptop CPU --
no GPU, no cloud account, no cost.
"""

from engine.detector import ThreatDetector
from engine.anomaly_detector import AnomalySentinel
from engine.rl_agent import MitigationAgent
from engine import database as db


def main():
    print("1/4  Training ML threat-detection model (Random Forest) on synthetic traffic...")
    detector = ThreatDetector()
    metrics = detector.train(n_per_class=1500)
    print(f"     -> validation accuracy: {metrics['accuracy']*100:.2f}%")

    print("2/4  Training zero-day anomaly sentinel (Isolation Forest, normal traffic only)...")
    AnomalySentinel().train(n_per_class=1500)
    print("     -> anomaly sentinel ready")

    print("3/4  Training reinforcement-learning mitigation agent (Q-learning)...")
    agent = MitigationAgent()
    stats = agent.train(episodes=20000)
    print(f"     -> avg reward (last 1000 episodes): {stats['avg_reward_last_1000']:.2f}")

    print("4/4  Initializing local event database...")
    db.init_db()

    print("\nSetup complete. Start the dashboard with:  python app.py")


if __name__ == "__main__":
    main()
