"""
database.py
-----------
Lightweight local SQLite storage for detected events and mitigation
actions. One file on disk (models/events.db) -- no server, no external
service, no account, no cost.
"""

import os
import sqlite3
import time

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "events.db")


def get_conn():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    return conn


def init_db():
    conn = get_conn()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts REAL,
            src_ip TEXT,
            predicted_label TEXT,
            true_label TEXT,
            confidence REAL,
            severity INTEGER,
            action TEXT,
            is_zero_day INTEGER DEFAULT 0,
            anomaly_score REAL DEFAULT 0,
            is_campaign INTEGER DEFAULT 0,
            campaign_chain TEXT,
            narrative TEXT
        )
    """)
    existing_cols = {row[1] for row in conn.execute("PRAGMA table_info(events)")}
    for col, ddl in [
        ("is_zero_day", "INTEGER DEFAULT 0"), ("anomaly_score", "REAL DEFAULT 0"),
        ("is_campaign", "INTEGER DEFAULT 0"), ("campaign_chain", "TEXT"), ("narrative", "TEXT"),
    ]:
        if col not in existing_cols:
            conn.execute(f"ALTER TABLE events ADD COLUMN {col} {ddl}")
    conn.commit()
    conn.close()


def log_event(src_ip, predicted_label, true_label, confidence, severity, action,
              is_zero_day=False, anomaly_score=0.0, is_campaign=False,
              campaign_chain=None, narrative=None):
    conn = get_conn()
    conn.execute(
        "INSERT INTO events (ts, src_ip, predicted_label, true_label, confidence, severity, "
        "action, is_zero_day, anomaly_score, is_campaign, campaign_chain, narrative) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (time.time(), src_ip, predicted_label, true_label, confidence, severity, action,
         int(is_zero_day), anomaly_score, int(is_campaign), campaign_chain, narrative),
    )
    conn.commit()
    conn.close()


def get_recent_events(limit=100):
    conn = get_conn()
    cur = conn.execute(
        "SELECT ts, src_ip, predicted_label, true_label, confidence, severity, action, "
        "is_zero_day, anomaly_score, is_campaign, campaign_chain, narrative "
        "FROM events ORDER BY id DESC LIMIT ?", (limit,),
    )
    rows = cur.fetchall()
    conn.close()
    cols = ["ts", "src_ip", "predicted_label", "true_label", "confidence", "severity", "action",
            "is_zero_day", "anomaly_score", "is_campaign", "campaign_chain", "narrative"]
    return [dict(zip(cols, r)) for r in rows]


def get_summary():
    conn = get_conn()
    total = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
    by_label = conn.execute("SELECT predicted_label, COUNT(*) FROM events GROUP BY predicted_label").fetchall()
    by_action = conn.execute("SELECT action, COUNT(*) FROM events GROUP BY action").fetchall()
    zero_day_count = conn.execute("SELECT COUNT(*) FROM events WHERE is_zero_day = 1").fetchone()[0]
    campaign_count = conn.execute("SELECT COUNT(*) FROM events WHERE is_campaign = 1").fetchone()[0]
    avg_severity_row = conn.execute("SELECT AVG(severity) FROM events WHERE id > (SELECT MAX(id)-20 FROM events)").fetchone()
    avg_recent_severity = avg_severity_row[0] if avg_severity_row and avg_severity_row[0] is not None else 0
    conn.close()
    return {
        "total_events": total, "by_label": dict(by_label), "by_action": dict(by_action),
        "zero_day_count": zero_day_count, "campaign_count": campaign_count,
        "avg_recent_severity": round(avg_recent_severity, 1),
    }


def clear_events():
    conn = get_conn()
    conn.execute("DELETE FROM events")
    conn.commit()
    conn.close()
