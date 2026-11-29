import json
import os
import subprocess
import sys
import threading
import time

import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

from data import meta_path, model_path, transform, validate_csv, write_json_atomic

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "uploads"
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB upload limit
os.makedirs("uploads", exist_ok=True)

NUM_ROUNDS = 5
NUM_CLIENTS = 2

training_status = {"running": False, "finished": False, "error": None}

# form field -> dataset column, in the exact column order the model expects
FORM_FIELDS = {
    "diabetes": {
        "disease": "Diabetes",
        "fields": [
            "pregnancies", "glucose", "blood_pressure", "skin_thickness",
            "insulin", "bmi", "diabetes_pedigree", "age",
        ],
    },
    "heart": {
        "disease": "Heart Disease",
        "fields": [
            "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal",
        ],
    },
}

# loaded models are cached and reloaded only when retraining changes the file
_model_cache = {}


def load_artifacts(name):
    path = model_path(name)
    if not os.path.exists(path) or not os.path.exists(meta_path(name)):
        return None, None
    mtime = os.path.getmtime(path)
    cached = _model_cache.get(name)
    if cached is None or cached["mtime"] != mtime:
        with open(meta_path(name)) as f:
            meta = json.load(f)
        _model_cache[name] = {
            "mtime": mtime,
            "model": tf.keras.models.load_model(path, compile=False),
            "meta": meta,
        }
    return _model_cache[name]["model"], _model_cache[name]["meta"]


def run_training(file_path):
    training_status.update(running=True, finished=False, error=None)

    write_json_atomic("training_results.json", [])

    python = sys.executable
    server = subprocess.Popen(
        [python, "server.py", file_path, str(NUM_ROUNDS), str(NUM_CLIENTS)]
    )
    time.sleep(3)
    clients = [
        subprocess.Popen([python, "client.py", str(i), file_path, str(NUM_CLIENTS)])
        for i in range(NUM_CLIENTS)
    ]

    server.wait()
    for c in clients:
        c.wait()

    if server.returncode != 0:
        training_status["error"] = "Training failed. Check the server logs."
    training_status.update(running=False, finished=True)


@app.route("/")
def index():
    return render_template("landing.html")


@app.route("/dashboard")
def dashboard():
    return render_template("index.html")


@app.route("/predict")
def predict():
    return render_template("predict.html")


@app.route("/predict_result", methods=["POST"])
def predict_result():
    diagnosis_type = request.form.get("diagnosis_type", "diabetes")
    spec = FORM_FIELDS.get(diagnosis_type)
    if spec is None:
        return jsonify({"error": "Invalid diagnosis type"}), 400

    try:
        features = [float(request.form.get(field, 0) or 0) for field in spec["fields"]]
    except ValueError:
        return jsonify({"error": "All inputs must be numbers"}), 400

    model, meta = load_artifacts(diagnosis_type)
    if model is None:
        return jsonify({"error": f"No trained {spec['disease']} model yet. Train it first."}), 503

    X = transform(np.array([features]), meta["preprocessing"])
    prediction = float(model.predict(X, verbose=0)[0][0])

    risk = "High Risk" if prediction > 0.5 else "Low Risk"
    confidence = prediction if prediction > 0.5 else 1 - prediction

    return jsonify({
        "risk": risk,
        "confidence": round(confidence * 100, 1),
        "probability": round(prediction * 100, 1),
        "disease": spec["disease"],
        "model_metrics": meta.get("metrics", {}),
    })


@app.route("/start_training", methods=["POST"])
def start_training():
    if training_status["running"]:
        return jsonify({"status": "already running"})

    file_path = "diabetes.csv"

    if "file" in request.files and request.files["file"].filename != "":
        file = request.files["file"]
        filename = secure_filename(file.filename)
        if not filename.lower().endswith(".csv"):
            return jsonify({"status": "error", "error": "Only .csv files are allowed"}), 400
        file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(file_path)
        error = validate_csv(file_path)
        if error:
            return jsonify({"status": "error", "error": error}), 400

    thread = threading.Thread(target=run_training, args=(file_path,), daemon=True)
    thread.start()
    return jsonify({"status": "started"})


@app.route("/status")
def status():
    results = []
    try:
        with open("training_results.json", "r") as f:
            results = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        results = []
    return jsonify({
        "running": training_status["running"],
        "finished": training_status["finished"],
        "error": training_status["error"],
        "rounds": results,
    })


if __name__ == "__main__":
    app.run(debug=False, port=8000)
