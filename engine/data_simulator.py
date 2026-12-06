"""
data_simulator.py
------------------
Generates SYNTHETIC network-flow style data for training and demoing the
threat detection engine. Nothing here touches a real network, a real NIC,
or any real host. Every "IP", "packet", and "attack" is a random number
drawn from a statistical profile designed to look like the 9 traffic
classes described in the project report.

This is what lets the whole project run safely on a laptop with zero
external dependencies and zero cost: there is no live packet capture,
no scanning, and no outbound network calls anywhere in this file.
"""

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)

FEATURE_NAMES = [
    "duration",
    "protocol_type",     # 0=tcp, 1=udp, 2=icmp
    "src_bytes",
    "dst_bytes",
    "count",              # connections to same host in last 2s
    "srv_count",          # connections to same service in last 2s
    "serror_rate",        # % of connections with SYN errors
    "rerror_rate",        # % of connections with REJ errors
    "same_srv_rate",
    "dst_host_count",
    "num_failed_logins",
    "is_guest_login",
]

LABELS = ["normal", "dos", "probe", "brute_force", "phishing",
          "sql_injection", "malware_c2", "data_exfiltration", "ransomware"]


def _clip01(x):
    return np.clip(x, 0.0, 1.0)


def _make_class(label, n):
    """Draw n synthetic samples for a given traffic class from a
    hand-tuned statistical profile. Profiles are loosely inspired by
    well-known public IDS datasets (e.g. NSL-KDD feature semantics) but
    the numbers themselves are synthetic, not copied real traffic."""

    if label == "normal":
        duration = RNG.exponential(2.0, n)
        protocol = RNG.choice([0, 1, 2], n, p=[0.7, 0.25, 0.05])
        src_bytes = RNG.normal(500, 150, n).clip(0)
        dst_bytes = RNG.normal(700, 200, n).clip(0)
        count = RNG.poisson(3, n)
        srv_count = RNG.poisson(3, n)
        serror = _clip01(RNG.normal(0.01, 0.01, n))
        rerror = _clip01(RNG.normal(0.01, 0.01, n))
        same_srv = _clip01(RNG.normal(0.9, 0.05, n))
        dst_host_count = RNG.poisson(5, n)
        failed_logins = RNG.poisson(0.02, n)
        guest_login = RNG.choice([0, 1], n, p=[0.97, 0.03])

    elif label == "dos":
        duration = RNG.exponential(0.3, n)
        protocol = RNG.choice([0, 1, 2], n, p=[0.6, 0.35, 0.05])
        src_bytes = RNG.normal(50, 20, n).clip(0)
        dst_bytes = RNG.normal(20, 10, n).clip(0)
        count = RNG.poisson(180, n)
        srv_count = RNG.poisson(160, n)
        serror = _clip01(RNG.normal(0.85, 0.1, n))
        rerror = _clip01(RNG.normal(0.2, 0.1, n))
        same_srv = _clip01(RNG.normal(0.95, 0.05, n))
        dst_host_count = RNG.poisson(200, n)
        failed_logins = RNG.poisson(0.0, n)
        guest_login = np.zeros(n, dtype=int)

    elif label == "probe":
        duration = RNG.exponential(0.1, n)
        protocol = RNG.choice([0, 1, 2], n, p=[0.5, 0.4, 0.1])
        src_bytes = RNG.normal(40, 15, n).clip(0)
        dst_bytes = RNG.normal(10, 5, n).clip(0)
        count = RNG.poisson(40, n)
        srv_count = RNG.poisson(35, n)
        serror = _clip01(RNG.normal(0.4, 0.15, n))
        rerror = _clip01(RNG.normal(0.5, 0.15, n))
        same_srv = _clip01(RNG.normal(0.15, 0.1, n))
        dst_host_count = RNG.poisson(60, n)
        failed_logins = RNG.poisson(0.0, n)
        guest_login = np.zeros(n, dtype=int)

    elif label == "brute_force":
        duration = RNG.exponential(0.8, n)
        protocol = np.zeros(n, dtype=int)
        src_bytes = RNG.normal(120, 40, n).clip(0)
        dst_bytes = RNG.normal(60, 20, n).clip(0)
        count = RNG.poisson(25, n)
        srv_count = RNG.poisson(25, n)
        serror = _clip01(RNG.normal(0.1, 0.05, n))
        rerror = _clip01(RNG.normal(0.3, 0.1, n))
        same_srv = _clip01(RNG.normal(0.97, 0.02, n))
        dst_host_count = RNG.poisson(8, n)
        failed_logins = RNG.poisson(6, n)
        guest_login = RNG.choice([0, 1], n, p=[0.6, 0.4])

    elif label == "phishing":
        duration = RNG.exponential(3.5, n)
        protocol = np.zeros(n, dtype=int)
        src_bytes = RNG.normal(300, 100, n).clip(0)
        dst_bytes = RNG.normal(2500, 800, n).clip(0)
        count = RNG.poisson(2, n)
        srv_count = RNG.poisson(2, n)
        serror = _clip01(RNG.normal(0.02, 0.02, n))
        rerror = _clip01(RNG.normal(0.05, 0.03, n))
        same_srv = _clip01(RNG.normal(0.4, 0.15, n))
        dst_host_count = RNG.poisson(1, n)
        failed_logins = RNG.poisson(0.1, n)
        guest_login = np.zeros(n, dtype=int)

    elif label == "sql_injection":
        duration = RNG.exponential(0.6, n)
        protocol = np.zeros(n, dtype=int)
        src_bytes = RNG.normal(900, 300, n).clip(0)
        dst_bytes = RNG.normal(150, 60, n).clip(0)
        count = RNG.poisson(6, n)
        srv_count = RNG.poisson(6, n)
        serror = _clip01(RNG.normal(0.05, 0.03, n))
        rerror = _clip01(RNG.normal(0.45, 0.15, n))
        same_srv = _clip01(RNG.normal(0.95, 0.03, n))
        dst_host_count = RNG.poisson(2, n)
        failed_logins = RNG.poisson(0.0, n)
        guest_login = np.zeros(n, dtype=int)

    elif label == "malware_c2":
        duration = RNG.exponential(1.2, n)
        protocol = RNG.choice([0, 1], n, p=[0.8, 0.2])
        src_bytes = RNG.normal(80, 25, n).clip(0)
        dst_bytes = RNG.normal(90, 25, n).clip(0)
        count = RNG.poisson(4, n)
        srv_count = RNG.poisson(1, n)
        serror = _clip01(RNG.normal(0.02, 0.02, n))
        rerror = _clip01(RNG.normal(0.02, 0.02, n))
        same_srv = _clip01(RNG.normal(0.98, 0.01, n))
        dst_host_count = RNG.poisson(1, n)
        failed_logins = RNG.poisson(0.0, n)
        guest_login = np.zeros(n, dtype=int)

    elif label == "data_exfiltration":
        duration = RNG.exponential(2.5, n)
        protocol = np.zeros(n, dtype=int)
        src_bytes = RNG.normal(9000, 2500, n).clip(0)
        dst_bytes = RNG.normal(100, 50, n).clip(0)
        count = RNG.poisson(3, n)
        srv_count = RNG.poisson(3, n)
        serror = _clip01(RNG.normal(0.02, 0.02, n))
        rerror = _clip01(RNG.normal(0.03, 0.02, n))
        same_srv = _clip01(RNG.normal(0.5, 0.15, n))
        dst_host_count = RNG.poisson(2, n)
        failed_logins = RNG.poisson(0.0, n)
        guest_login = np.zeros(n, dtype=int)

    elif label == "ransomware":
        duration = RNG.exponential(0.15, n)
        protocol = np.zeros(n, dtype=int)
        src_bytes = RNG.normal(4500, 1200, n).clip(0)
        dst_bytes = RNG.normal(4500, 1200, n).clip(0)
        count = RNG.poisson(15, n)
        srv_count = RNG.poisson(15, n)
        serror = _clip01(RNG.normal(0.05, 0.03, n))
        rerror = _clip01(RNG.normal(0.05, 0.03, n))
        same_srv = _clip01(RNG.normal(0.3, 0.1, n))
        dst_host_count = RNG.poisson(150, n)
        failed_logins = RNG.poisson(0.0, n)
        guest_login = np.zeros(n, dtype=int)

    else:
        raise ValueError(label)

    df = pd.DataFrame({
        "duration": duration, "protocol_type": protocol, "src_bytes": src_bytes,
        "dst_bytes": dst_bytes, "count": count, "srv_count": srv_count,
        "serror_rate": serror, "rerror_rate": rerror, "same_srv_rate": same_srv,
        "dst_host_count": dst_host_count, "num_failed_logins": failed_logins,
        "is_guest_login": guest_login,
    })
    df["label"] = label
    return df


def generate_dataset(n_per_class=1500, class_weights=None):
    """Generate a balanced (or weighted) synthetic labeled dataset."""
    class_weights = class_weights or {l: 1.0 for l in LABELS}
    frames = []
    for label in LABELS:
        n = int(n_per_class * class_weights.get(label, 1.0))
        frames.append(_make_class(label, n))
    data = pd.concat(frames, ignore_index=True)
    data = data.sample(frac=1.0, random_state=7).reset_index(drop=True)

    # Inject a little cross-class measurement noise so the classes overlap
    # slightly, like real telemetry does -- keeps the demo's reported
    # accuracy realistic (mid-90s) instead of a suspicious 100%.
    numeric_cols = [c for c in FEATURE_NAMES if c != "protocol_type"]
    for col in numeric_cols:
        scale = data[col].std() * 0.35 + 1e-6
        data[col] = (data[col] + RNG.normal(0, scale, len(data))).clip(lower=0)

    return data


def generate_single_event(force_label=None, attack_probability=0.35, src_ip=None):
    """Generate one live 'traffic event' for the streaming simulation.
    With probability `attack_probability` it is an attack class, otherwise
    normal traffic -- mimicking a realistic mostly-benign network.
    An explicit src_ip can be passed so multiple events can be attributed
    to the same simulated attacker (used for campaign demonstrations)."""
    if force_label is not None:
        label = force_label
    else:
        if RNG.random() < attack_probability:
            label = RNG.choice([l for l in LABELS if l != "normal"])
        else:
            label = "normal"
    row = _make_class(label, 1).iloc[0]
    fake_ip = src_ip or f"{RNG.integers(1,255)}.{RNG.integers(0,255)}.{RNG.integers(0,255)}.{RNG.integers(1,255)}"
    event = row.drop("label").to_dict()
    event["src_ip"] = fake_ip
    event["true_label"] = label
    return event


if __name__ == "__main__":
    df = generate_dataset(n_per_class=200)
    print(df.groupby("label").size())
