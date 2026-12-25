"""Flask API and dashboard for the fraud model. Train first with `python train.py`."""
import json
import os
from pathlib import Path

import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request

FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
MAX_RECORDS = 10_000


class BadInput(ValueError):
    pass


def parse_records(records):
    if not isinstance(records, list) or not records:
        raise BadInput("Send at least one record.")
    if len(records) > MAX_RECORDS:
        raise BadInput(f"Send at most {MAX_RECORDS} records at a time.")
    for i, row in enumerate(records):
        if not isinstance(row, list) or len(row) != len(FEATURES):
            raise BadInput(f"Record {i} must be a list of {len(FEATURES)} numbers.")
    try:
        X = np.array(records, dtype=float)
    except (TypeError, ValueError):
        raise BadInput("Every feature must be a number.") from None
    if not np.isfinite(X).all():
        raise BadInput("Every feature must be a finite number.")
    return X


def create_app(bundle=None, model_dir=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
    folder = Path(model_dir or os.environ.get("MODEL_DIR", "models"))
    if bundle is None and (folder / "fraud_model.joblib").exists():
        bundle = joblib.load(folder / "fraud_model.joblib")
    metrics_file = folder / "metrics.json"
    metrics = json.loads(metrics_file.read_text()) if metrics_file.exists() else None

    def predict_rows(X):
        """One model call for the whole batch."""
        scores = bundle["pipeline"].predict_proba(X)[:, 1]
        return [{"prediction": int(s >= bundle["threshold"]),
                 "label": "FRAUD" if s >= bundle["threshold"] else "LEGITIMATE",
                 "fraud_score": round(float(s), 4)} for s in scores]

    def body():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            raise BadInput("Send a JSON object.")
        return data

    @app.errorhandler(BadInput)
    def bad_input(error):
        return jsonify(error=str(error)), 400

    @app.before_request
    def need_model():
        if bundle is None and request.path in ("/predict", "/batch_predict", "/model_info"):
            return jsonify(error="No model yet. Run train.py first."), 503

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/health")
    def health():
        return jsonify(status="ok", model_loaded=bundle is not None)

    @app.get("/model_info")
    def model_info():
        return jsonify(model=bundle["name"], threshold=bundle["threshold"],
                       features=FEATURES, metrics=metrics)

    @app.post("/predict")
    def predict():
        return jsonify({**predict_rows(parse_records([body().get("features")]))[0],
                        "threshold": round(bundle["threshold"], 4)})

    @app.post("/batch_predict")
    def batch_predict():
        results = predict_rows(parse_records(body().get("records")))
        return jsonify(total=len(results), results=results,
                       fraud_detected=sum(r["prediction"] for r in results))

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5000)
