"""Flask web application and REST API for 30-day hospital readmission prediction."""

from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "readmission_model.joblib"
METRICS_PATH = BASE_DIR / "models" / "metrics.json"
DB_PATH = BASE_DIR / "data" / "readmissions.db"

REQUIRED_FIELDS = [
    "patient_name",
    "age",
    "length_of_stay",
    "num_lab_procedures",
    "num_medications",
    "prior_inpatient_visits",
    "prior_emergency_visits",
    "comorbidity_score",
    "admission_type",
    "discharge_disposition",
    "primary_diagnosis",
]


def init_db(db_path: Path = DB_PATH) -> None:
    """Create the SQLite predictions log table if it does not exist."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_name TEXT NOT NULL,
                age INTEGER NOT NULL,
                primary_diagnosis TEXT NOT NULL,
                risk_probability REAL NOT NULL,
                risk_tier TEXT NOT NULL,
                predicted_readmission INTEGER NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def create_app(db_path: Path = DB_PATH) -> Flask:
    """Create and configure the Flask application instance."""
    app = Flask(__name__)
    app.config["DB_PATH"] = db_path
    init_db(db_path)

    model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.exists() else {}

    @app.get("/")
    def index():
        return render_template("index.html", metrics=metrics)

    @app.get("/api/health")
    def health():
        return jsonify({
            "status": "ok",
            "model_loaded": model is not None,
            "metrics": metrics,
        })

    @app.post("/api/predict")
    def predict():
        if model is None:
            return jsonify({"error": "Model artifact not found. Run src/train_model.py first."}), 503

        payload = request.get_json(silent=True) or {}
        missing = [field for field in REQUIRED_FIELDS if field not in payload]
        if missing:
            return jsonify({"error": f"Missing required fields: {', '.join(missing)}"}), 400

        try:
            features = pd.DataFrame([{
                "age": int(payload["age"]),
                "length_of_stay": int(payload["length_of_stay"]),
                "num_lab_procedures": int(payload["num_lab_procedures"]),
                "num_medications": int(payload["num_medications"]),
                "prior_inpatient_visits": int(payload["prior_inpatient_visits"]),
                "prior_emergency_visits": int(payload["prior_emergency_visits"]),
                "comorbidity_score": int(payload["comorbidity_score"]),
                "admission_type": str(payload["admission_type"]),
                "discharge_disposition": str(payload["discharge_disposition"]),
                "primary_diagnosis": str(payload["primary_diagnosis"]),
            }])
        except (TypeError, ValueError) as exc:
            return jsonify({"error": f"Invalid numeric field value: {exc}"}), 400

        probability = round(float(model.predict_proba(features)[0, 1]), 4)
        predicted_label = int(probability >= 0.5)
        if probability >= 0.65:
            risk_tier = "High"
        elif probability >= 0.35:
            risk_tier = "Moderate"
        else:
            risk_tier = "Low"

        created_at = datetime.now(timezone.utc).isoformat()
        with closing(sqlite3.connect(app.config["DB_PATH"])) as conn:
            conn.execute(
                """
                INSERT INTO prediction_logs (
                    patient_name, age, primary_diagnosis,
                    risk_probability, risk_tier, predicted_readmission, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(payload["patient_name"]).strip() or "Anonymous",
                    int(payload["age"]),
                    str(payload["primary_diagnosis"]),
                    probability,
                    risk_tier,
                    predicted_label,
                    created_at,
                ),
            )
            conn.commit()

        return jsonify({
            "patient_name": str(payload["patient_name"]).strip() or "Anonymous",
            "risk_probability": probability,
            "risk_percentage": round(probability * 100, 1),
            "risk_tier": risk_tier,
            "predicted_readmission": predicted_label,
            "created_at": created_at,
        }), 201

    @app.get("/api/predictions")
    def list_predictions():
        with closing(sqlite3.connect(app.config["DB_PATH"])) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT id, patient_name, age, primary_diagnosis,
                       risk_probability, risk_tier, predicted_readmission, created_at
                FROM prediction_logs
                ORDER BY id DESC
                LIMIT 20
                """
            ).fetchall()
        return jsonify([dict(r) for r in rows])

    return app


if __name__ == "__main__":
    application = create_app()
    application.run(host="127.0.0.1", port=5000, debug=False)
