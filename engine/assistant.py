"""
assistant.py
------------
Novel Module 5 -- AI Security Analyst Assistant.

A chat interface for asking plain-English questions about the live
detection data ("what's my threat level right now?", "show me recent
ransomware events", "why was this flagged as a campaign?") instead of
only reading raw tables.

Deliberately NOT a hosted LLM call: like reporting.py's narrative
writer, this is a deterministic, rule-based intent matcher that reads
directly from the same SQLite database and trained-model metrics the
rest of the dashboard already uses. That keeps it free, offline, and
incapable of inventing a fact that isn't actually in the data -- the
same design philosophy used throughout this project.

The companion voice features (speech-to-text input, text-to-speech
replies, audio alerts, "read aloud" buttons) are implemented entirely
in the browser via the free, built-in Web Speech API -- there is no
server-side audio/speech code, so no extra Python dependency is needed
for any of this.
"""

import re

from . import database as db
from .detector import ThreatDetector
from .data_simulator import LABELS
from .reporting import LABEL_PHRASES

GREETING_WORDS = {"hi", "hello", "hey", "yo", "greetings"}

HELP_TEXT = (
    "I can answer questions about the live detection data. Try asking things like: "
    "\"what's the threat level?\", \"how many events so far?\", \"any zero-day catches?\", "
    "\"any active campaigns?\", \"show me ransomware events\", \"how accurate is the model?\", "
    "\"what should I do?\", or ask about a specific IP address."
)

IP_PATTERN = re.compile(r"\b(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})\b")


def _severity_word(sev):
    if sev >= 67:
        return "high"
    if sev >= 34:
        return "moderate"
    return "low"


def _fmt_event_line(e):
    label = "unknown_zero_day" if e["is_zero_day"] else e["predicted_label"]
    return (f"{e['src_ip']} was classified as {LABEL_PHRASES.get(label, label)} "
            f"(severity {e['severity']}/100, action: {e['action']}).")


def answer_question(question: str) -> str:
    q = (question or "").strip().lower()
    if not q:
        return "Go ahead and ask me something about the current detection data."

    # Greeting
    if q.rstrip("!.? ") in GREETING_WORDS:
        return "Hello! I'm the AI analyst assistant. " + HELP_TEXT

    # Help
    if any(w in q for w in ["help", "what can you", "what do you do"]):
        return HELP_TEXT

    summary = db.get_summary()
    recent = db.get_recent_events(limit=50)

    # IP-specific lookup
    ip_match = IP_PATTERN.search(q)
    if ip_match:
        ip = ip_match.group(1)
        matches = [e for e in recent if e["src_ip"] == ip]
        if not matches:
            return f"I don't have any recent events on record for {ip}."
        latest = matches[0]
        extra = f" This source has {len(matches)} recent event(s) on record." if len(matches) > 1 else ""
        base = latest.get("narrative") or _fmt_event_line(latest)
        return base + extra

    # Threat level / overall status
    if any(w in q for w in ["threat level", "how dangerous", "how risky", "status", "how are things", "overview"]):
        sev = summary["avg_recent_severity"]
        return (f"Current threat level is {_severity_word(sev)} at {sev}/100 "
                f"(average over the last 20 events). {summary['total_events']} events processed so far, "
                f"{summary['campaign_count']} confirmed campaign(s), {summary['zero_day_count']} zero-day catch(es).")

    # Total events
    if any(w in q for w in ["how many event", "total event", "event count"]):
        return f"{summary['total_events']} events have been processed so far this session."

    # Zero-day
    if "zero-day" in q or "zero day" in q or "unknown pattern" in q:
        zd_events = [e for e in recent if e["is_zero_day"]]
        if summary["zero_day_count"] == 0 or not zd_events:
            return "No zero-day / unrecognized-pattern events have been flagged yet this session."
        latest = zd_events[0]
        return (f"{summary['zero_day_count']} zero-day catch(es) so far. Most recent: "
                f"{latest.get('narrative') or _fmt_event_line(latest)}")

    # Campaign
    if any(w in q for w in ["campaign", "coordinated", "kill chain", "kill-chain", "multi-stage", "multi stage"]):
        camp_events = [e for e in recent if e["is_campaign"]]
        if summary["campaign_count"] == 0 or not camp_events:
            return "No multi-stage attack campaigns have been confirmed yet this session."
        latest = camp_events[0]
        chain = latest.get("campaign_chain") or "chain details unavailable"
        return (f"{summary['campaign_count']} campaign(s) confirmed so far. Most recent: "
                f"from {latest['src_ip']} -- {chain}. Action taken: {latest['action']}.")

    # Accuracy / model performance
    if any(w in q for w in ["accuracy", "how good", "how accurate", "performance", "reliable"]):
        metrics = ThreatDetector.load_saved_metrics()
        if not metrics:
            return "The model hasn't been trained yet -- run train.py first."
        acc = metrics["accuracy"] * 100
        top_feat = max(metrics["feature_importances"].items(), key=lambda kv: kv[1])
        return (f"The Random Forest classifier scores {acc:.1f}% accuracy on held-out test data. "
                f"The single most influential feature overall is '{top_feat[0]}' "
                f"({top_feat[1]*100:.1f}% importance).")

    # Recommendation / what to do
    if any(w in q for w in ["what should i do", "recommend", "advice", "what action", "what next"]):
        if not recent:
            return "No events logged yet -- start the simulation or inject a threat to see a recommendation."
        latest = recent[0]
        label = "unknown_zero_day" if latest["is_zero_day"] else latest["predicted_label"]
        if latest["action"] == "ignore":
            return f"The most recent event ({label} from {latest['src_ip']}) needed no action -- traffic looked benign."
        return (f"For the most recent event -- {label} from {latest['src_ip']}, severity {latest['severity']}/100 -- "
                f"the system already took action: {latest['action']}. "
                f"{latest.get('narrative') or ''}")

    # Specific threat-type queries (e.g. "show me ransomware events")
    for label in LABELS:
        if label.replace("_", " ") in q or label in q:
            count = summary["by_label"].get(label, 0)
            matches = [e for e in recent if e["predicted_label"] == label]
            if count == 0 or not matches:
                return f"No {label.replace('_', ' ')} events have been detected yet this session."
            latest = matches[0]
            return (f"{count} {label.replace('_', ' ')} event(s) detected so far. Most recent: "
                    f"{latest.get('narrative') or _fmt_event_line(latest)}")

    # Fallback
    return ("I'm not sure how to answer that yet. " + HELP_TEXT)
