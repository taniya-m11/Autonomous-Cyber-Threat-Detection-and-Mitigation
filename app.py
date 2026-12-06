"""
app.py
------
Flask backend. Serves the dashboard and a small JSON REST API it polls.
Run with: python app.py  --  then open http://127.0.0.1:5000

Everything (model, database, simulator) runs in-process on your own
machine only. Flask's dev server binds to 127.0.0.1 (localhost) -- it is
not exposed to your network or the internet.
"""

from flask import Flask, jsonify, request, send_from_directory

from engine.core import ThreatEngine, LiveSimulator
from engine.detector import ThreatDetector
from engine import database as db
from engine.assistant import answer_question

app = Flask(__name__, static_folder="static")

db.init_db()
engine = ThreatEngine()
simulator = LiveSimulator(engine)


@app.route("/")
def dashboard():
    return send_from_directory("static", "dashboard.html")


@app.route("/api/status")
def status():
    summary = db.get_summary()
    summary["simulation_running"] = simulator.is_running()
    return jsonify(summary)


@app.route("/api/events")
def events():
    limit = int(request.args.get("limit", 50))
    return jsonify(db.get_recent_events(limit=limit))


@app.route("/api/model_metrics")
def model_metrics():
    metrics = ThreatDetector.load_saved_metrics()
    if metrics is None:
        return jsonify({"error": "Model not trained yet. Run: python train.py"}), 404
    return jsonify(metrics)


@app.route("/api/simulate/start", methods=["POST"])
def sim_start():
    body = request.get_json(silent=True) or {}
    simulator.attack_probability = float(body.get("attack_probability", 0.35))
    simulator.interval = 1.0 / max(float(body.get("events_per_second", 1.5)), 0.1)
    started = simulator.start()
    return jsonify({"started": started, "running": simulator.is_running()})


@app.route("/api/simulate/stop", methods=["POST"])
def sim_stop():
    simulator.stop()
    return jsonify({"running": simulator.is_running()})


@app.route("/api/events/clear", methods=["POST"])
def events_clear():
    db.clear_events()
    return jsonify({"cleared": True})


@app.route("/api/manual_event", methods=["POST"])
def manual_event():
    """Lets the dashboard inject one specific threat type on demand."""
    from engine.data_simulator import generate_single_event
    body = request.get_json(silent=True) or {}
    label = body.get("label")
    event = generate_single_event(force_label=label if label != "random" else None)
    result = engine.process_event(event)
    return jsonify(result)


@app.route("/api/simulate_campaign", methods=["POST"])
def simulate_campaign():
    """Guaranteed, instant multi-stage attack campaign demonstration --
    fires a real kill-chain progression from one fixed attacker IP so the
    correlator is certain to confirm a campaign by the 2nd event."""
    results = engine.run_campaign_drill()
    return jsonify({"steps": results, "campaign_confirmed": bool(results[-1]["campaign"])})


@app.route("/api/feedback", methods=["POST"])
def feedback():
    """Human-in-the-loop continuous learning: an analyst confirming or
    overriding a mitigation decision nudges the RL agent's Q-table
    immediately -- no restart needed."""
    body = request.get_json(silent=True) or {}
    label = body.get("label")
    severity = int(body.get("severity", 0))
    action = body.get("action")
    correct = bool(body.get("correct", True))
    if not label or not action:
        return jsonify({"error": "label and action are required"}), 400
    update = engine.agent.online_update(label, severity, action, correct)
    return jsonify({"updated": update})


@app.route("/api/assistant/ask", methods=["POST"])
def assistant_ask():
    """AI Security Analyst Assistant -- answers plain-English questions
    about the live detection data. Deterministic rule-based intent
    matching over the same database/model-metrics the rest of the
    dashboard already uses (see engine/assistant.py) -- not a hosted
    LLM call, so it stays free, offline, and never invents a fact."""
    body = request.get_json(silent=True) or {}
    question = body.get("question", "")
    if not question.strip():
        return jsonify({"error": "question is required"}), 400
    answer = answer_question(question)
    return jsonify({"question": question, "answer": answer})


if __name__ == "__main__":
    if ThreatDetector.load_saved_metrics() is None:
        print("WARNING: model not trained yet. Run `python train.py` first.")
    app.run(host="127.0.0.1", port=5000, debug=False)
