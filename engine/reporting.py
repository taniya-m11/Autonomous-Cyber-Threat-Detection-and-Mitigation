"""
reporting.py
------------
Novel Module 4 — Generative Incident Narrative Writer.

Template-based Natural Language Generation: takes the structured output
of every other module and composes it into a short, plain-English
paragraph. Deterministic, so it can never "hallucinate" a fact that
isn't actually in the data -- a safe, offline, zero-cost stand-in for
an LLM call.
"""

LABEL_PHRASES = {
    "normal": "ordinary traffic",
    "dos": "a denial-of-service flood",
    "probe": "network reconnaissance / port scanning",
    "brute_force": "a brute-force login attempt",
    "phishing": "a phishing-pattern web/email exchange",
    "sql_injection": "a SQL injection attempt",
    "malware_c2": "malware command-and-control beaconing",
    "data_exfiltration": "a data exfiltration attempt",
    "ransomware": "ransomware-style mass file activity",
    "unknown_zero_day": "an unrecognized pattern (possible zero-day)",
}

ACTION_PHRASES = {
    "ignore": "no action was taken",
    "alert_only": "an alert was raised for analyst review",
    "block_ip": "the source IP was automatically blocked",
    "isolate_host": "the affected host was automatically isolated from the network",
}

FEATURE_PHRASES = {
    "duration": "connection duration",
    "protocol_type": "protocol used",
    "src_bytes": "outbound data volume",
    "dst_bytes": "inbound data volume",
    "count": "connection count",
    "srv_count": "service connection count",
    "serror_rate": "connection error rate",
    "rerror_rate": "connection rejection rate",
    "same_srv_rate": "same-service repetition",
    "dst_host_count": "number of distinct hosts contacted",
    "num_failed_logins": "number of failed logins",
    "is_guest_login": "guest-account login usage",
}


def generate_narrative(result: dict, campaign: dict = None) -> str:
    label = result.get("predicted_label", "normal")
    is_zd = result.get("is_zero_day", False)
    effective_label = "unknown_zero_day" if is_zd else label
    src_ip = result.get("src_ip", "an unknown host")
    confidence = result.get("confidence", 0)
    severity = result.get("severity", 0)
    action = result.get("action", "ignore")
    top_factors = result.get("top_factors", [])

    phrase = LABEL_PHRASES.get(effective_label, effective_label)
    action_phrase = ACTION_PHRASES.get(action, action)

    if is_zd:
        sentence = (
            f"Traffic from {src_ip} did not confidently match any known signature and was "
            f"flagged by the anomaly sentinel as a possible zero-day pattern (severity {severity}/100)."
        )
    else:
        sentence = (
            f"Traffic from {src_ip} was classified as {phrase} with {confidence*100:.0f}% "
            f"model confidence (severity {severity}/100)."
        )

    if top_factors:
        readable = [FEATURE_PHRASES.get(f, f) for f in top_factors[:1]]
        sentence += f" The strongest contributing factor was an unusual '{top_factors[0]}' value compared to normal traffic."

    sentence += f" In response, {action_phrase}."

    if campaign:
        sentence += (
            f" This event is part of a wider multi-stage attack campaign from {src_ip}: "
            f"{campaign['chain']}, spanning {campaign['window_seconds']:.0f} seconds across "
            f"{len(campaign['stages'])} kill-chain stages."
        )

    return sentence
