"""
core.py
-------
Ties every module together into one autonomous pipeline:

    live event
        --> ML threat detector (detector.py)
        --> Zero-Day Anomaly Sentinel (anomaly_detector.py)
        --> RL mitigation agent (rl_agent.py)
        --> Campaign Correlator (correlation.py)
        --> Narrative generator (reporting.py)
        --> SQLite log (database.py)

BUG FIX (campaign correlation): the correlator needs 2+ different
kill-chain stages from the SAME source IP within a short window. The
original LiveSimulator generated a brand-new random IP for every single
event, so the same attacker IP almost never appeared twice -- campaigns
essentially never triggered naturally. LiveSimulator now occasionally
runs a short "attacker session": a few consecutive events reusing one
IP and progressing through real kill-chain stages, so campaigns show up
organically during a live run. There is also a guaranteed, instant
`run_campaign_drill()` for on-demand demos.
"""

import threading
import time

from .detector import ThreatDetector
from .anomaly_detector import AnomalySentinel
from .rl_agent import MitigationAgent
from .correlation import CampaignCorrelator
from .reporting import generate_narrative
from .data_simulator import generate_single_event, RNG
from . import database as db

# Realistic multi-stage progressions used for organic in-stream campaigns
# and the guaranteed on-demand demo drill.
CAMPAIGN_PROGRESSIONS = [
    ["probe", "brute_force", "data_exfiltration"],
    ["probe", "sql_injection", "data_exfiltration"],
    ["brute_force", "malware_c2", "ransomware"],
    ["probe", "brute_force", "ransomware"],
]


def _random_ip():
    return f"{RNG.integers(1,255)}.{RNG.integers(0,255)}.{RNG.integers(0,255)}.{RNG.integers(1,255)}"


class ThreatEngine:
    def __init__(self):
        self.detector = ThreatDetector().load()
        self.sentinel = AnomalySentinel().load()
        self.agent = MitigationAgent().load()
        self.correlator = CampaignCorrelator()

    def process_event(self, event: dict):
        true_label = event.pop("true_label", None)
        src_ip = event.pop("src_ip", "unknown")

        # 1. Supervised classification (Random Forest)
        result = self.detector.predict_event(event)

        # 2. Unsupervised zero-day check (Isolation Forest)
        is_zero_day, anomaly_score = self.sentinel.evaluate(
            result["predicted_label"], result["confidence"], event
        )
        effective_label = "unknown_zero_day" if is_zero_day else result["predicted_label"]
        if is_zero_day:
            result["severity"] = max(result["severity"], 70)

        # 3. RL agent decides the mitigation action for this (label, severity)
        decision = self.agent.choose_action(effective_label, result["severity"])

        # 4. Multi-stage campaign correlation across recent events per source IP
        campaign = None
        if effective_label != "normal":
            campaign = self.correlator.observe(src_ip, result["predicted_label"])
            if campaign:
                result["severity"] = 100
                decision["action"] = "isolate_host"

        full_result = {
            "src_ip": src_ip, "true_label": true_label,
            "is_zero_day": is_zero_day, "anomaly_score": anomaly_score,
            **result, **decision,
        }

        # 5. Human-readable incident narrative (template-based NLG)
        narrative = generate_narrative(full_result, campaign)
        full_result["narrative"] = narrative
        full_result["campaign"] = campaign

        # 6. Persist to local SQLite log
        db.log_event(
            src_ip=src_ip, predicted_label=result["predicted_label"], true_label=true_label,
            confidence=result["confidence"], severity=result["severity"], action=decision["action"],
            is_zero_day=is_zero_day, anomaly_score=anomaly_score, is_campaign=bool(campaign),
            campaign_chain=campaign["chain"] if campaign else None, narrative=narrative,
        )

        return full_result

    def run_campaign_drill(self):
        """Guaranteed, instant campaign demonstration: fires a real
        multi-stage progression from ONE fixed attacker IP through the
        full pipeline, back to back, so the correlator is certain to
        confirm a campaign by the 2nd event. Returns every step's result."""
        attacker_ip = _random_ip()
        progression = CAMPAIGN_PROGRESSIONS[int(RNG.integers(0, len(CAMPAIGN_PROGRESSIONS)))]
        results = []
        for stage_label in progression:
            event = generate_single_event(force_label=stage_label, src_ip=attacker_ip)
            results.append(self.process_event(event))
        return results


class LiveSimulator:
    """Runs the engine on a stream of synthetic traffic in a background
    thread so the dashboard can show near-real-time activity.

    To make multi-stage campaigns show up organically (not just via the
    on-demand drill), the simulator occasionally starts a short "attacker
    session": a queue of 2-3 upcoming events that all reuse the same
    source IP and progress through a real kill-chain, interleaved with
    the normal random single-event stream.
    """

    def __init__(self, engine: ThreatEngine, events_per_second=1.5, attack_probability=0.35,
                 session_probability=0.12):
        self.engine = engine
        self.interval = 1.0 / max(events_per_second, 0.1)
        self.attack_probability = attack_probability
        self.session_probability = session_probability
        self._thread = None
        self._stop_flag = threading.Event()
        self._pending_session = []   # queued (label, ip) tuples for an in-progress attacker session

    def start(self):
        if self._thread and self._thread.is_alive():
            return False
        self._stop_flag.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return True

    def stop(self):
        self._stop_flag.set()
        return True

    def is_running(self):
        return self._thread is not None and self._thread.is_alive()

    def _next_event(self):
        # If an attacker session is in progress, play its next stage first.
        if self._pending_session:
            label, ip = self._pending_session.pop(0)
            return generate_single_event(force_label=label, src_ip=ip)

        # Otherwise, roll the dice: sometimes kick off a NEW attacker
        # session (so a real campaign will naturally appear a few events
        # from now), most of the time just generate one ordinary event.
        if RNG.random() < self.session_probability:
            progression = CAMPAIGN_PROGRESSIONS[int(RNG.integers(0, len(CAMPAIGN_PROGRESSIONS)))]
            attacker_ip = _random_ip()
            first_label = progression[0]
            self._pending_session = [(lbl, attacker_ip) for lbl in progression[1:]]
            return generate_single_event(force_label=first_label, src_ip=attacker_ip)

        return generate_single_event(attack_probability=self.attack_probability)

    def _run(self):
        while not self._stop_flag.is_set():
            event = self._next_event()
            self.engine.process_event(event)
            time.sleep(self.interval)
