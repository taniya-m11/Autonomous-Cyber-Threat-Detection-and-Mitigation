"""
correlation.py
---------------
Novel Module 2 — Attack Campaign Correlator (kill-chain analysis).

Every other module judges one event at a time. Real attackers move
through stages over time (recon -> initial access -> command & control ->
impact). This module tracks recent events per source IP, maps each threat
label onto a kill-chain stage, and raises a "campaign" verdict when 2 or
more DIFFERENT stages appear from the same source within a short window
-- turning a disconnected alert list into real threat intelligence.
"""

import time
from collections import defaultdict, deque

WINDOW_SECONDS = 120       # how far back we look for a coordinated campaign
MAX_HISTORY_PER_IP = 25    # cap memory per source IP

KILL_CHAIN_STAGES = {
    "recon": {"probe"},
    "initial_access": {"brute_force", "sql_injection"},
    "command_and_control": {"malware_c2"},
    "impact": {"data_exfiltration", "ransomware", "phishing"},
}


def _stage_of(label):
    for stage, labels in KILL_CHAIN_STAGES.items():
        if label in labels:
            return stage
    return None


class CampaignCorrelator:
    def __init__(self, window_seconds=WINDOW_SECONDS):
        self.window_seconds = window_seconds
        self.history = defaultdict(lambda: deque(maxlen=MAX_HISTORY_PER_IP))

    def observe(self, src_ip, label, now=None):
        now = now if now is not None else time.time()
        stage = _stage_of(label)
        if stage is None:
            return None

        self.history[src_ip].append((now, label, stage))

        recent = [(t, l, s) for (t, l, s) in self.history[src_ip] if now - t <= self.window_seconds]
        self.history[src_ip] = deque(recent, maxlen=MAX_HISTORY_PER_IP)

        stages_seen = []
        seen_set = set()
        chain_parts = []
        for (t, l, s) in recent:
            if s not in seen_set:
                seen_set.add(s)
                stages_seen.append(s)
            chain_parts.append(f"{l}({s})")

        if len(seen_set) >= 2:
            return {
                "src_ip": src_ip,
                "stages": stages_seen,
                "num_events": len(recent),
                "chain": " -> ".join(chain_parts),
                "window_seconds": round(recent[-1][0] - recent[0][0], 1),
                "first_seen": recent[0][0],
                "last_seen": recent[-1][0],
            }
        return None


if __name__ == "__main__":
    corr = CampaignCorrelator()
    t0 = time.time()
    print(corr.observe("10.0.0.99", "probe", t0))
    print(corr.observe("10.0.0.99", "brute_force", t0 + 15))
