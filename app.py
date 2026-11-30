import atexit
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
from urllib.parse import urlparse

import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, render_template, request
from werkzeug.middleware.proxy_fix import ProxyFix

from data import meta_path, model_path, transform, validate_csv, write_json_atomic
from explain import explain

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "uploads"
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB upload limit
# seconds one visitor must wait between training runs, and the longest a run may take
app.config["TRAINING_COOLDOWN"] = int(os.environ.get("PRIVAMED_TRAINING_COOLDOWN", 60))
app.config["TRAINING_TIMEOUT"] = int(os.environ.get("PRIVAMED_TRAINING_TIMEOUT", 900))
os.makedirs("uploads", exist_ok=True)

# behind a reverse proxy (e.g. Hugging Face Spaces) take the client IP from X-Forwarded-For
if os.environ.get("PRIVAMED_BEHIND_PROXY") == "1":
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)

UPLOAD_PATH = os.path.join("uploads", "uploaded_dataset.csv")
MAX_FEATURE_VALUE = 1e5  # larger inputs are not plausible patient measurements

CSP = "; ".join([
    "default-src 'self'",
    "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net",
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com",
    "font-src 'self' https://fonts.gstatic.com",
    "img-src 'self' data:",
    "connect-src 'self'",
    "base-uri 'self'",
    "form-action 'self'",
    # Hugging Face shows the Space inside an iframe on huggingface.co
    "frame-ancestors 'self' https://huggingface.co https://*.hf.space",
])

NUM_ROUNDS = 5
ALLOWED_HOSPITALS = {2, 3, 5, 8, 10}
ALLOWED_ALPHAS = {0.0, 1.0, 0.3}  # 0 = IID, 1.0 = non-IID, 0.3 = very non-IID
ALLOWED_EPSILONS = {0.0, 8.0, 3.0, 1.0}  # 0 = differential privacy off
ALLOWED_STRATEGIES = {"fedavg", "fedprox"}
ALLOWED_AGGREGATIONS = {"mean", "median", "trimmed", "krum"}
# dashboard option -> (malicious hospitals, attack)
THREAT_SCENARIOS = {
    "none": (0, "none"),
    "1:label_flip": (1, "label_flip"),
    "1:sign_flip": (1, "sign_flip"),
    "2:sign_flip": (2, "sign_flip"),
}
BUILTIN_DATASETS = {"diabetes": "diabetes.csv", "heart": "heart.csv"}
RESULTS_FILE = "training_results.json"
HOSPITALS_FILE = "hospitals.json"
AUDIT_FILE = "privacy_audit.json"
LOG_FILE = "training.log"

training_status = {"running": False, "finished": False, "error": None}
training_lock = threading.Lock()  # only one training run at a time
last_training_by_client = {}  # client IP -> time of their last training start
current_process = {"process": None}  # the running simulate.py, stopped if the app exits


def stop_current_training():
    process = current_process["process"]
    if process is not None and process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


atexit.register(stop_current_training)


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


def run_training(file_path, num_hospitals, alpha, epsilon, strategy, aggregation, malicious, attack):
    try:
        _run_training(file_path, num_hospitals, alpha, epsilon, strategy, aggregation, malicious, attack)
    except Exception:
        app.logger.exception("Training crashed")
        training_status["error"] = "Training failed. Try different settings."
    finally:
        # uploaded data is only kept for the run that uses it
        if file_path == UPLOAD_PATH and os.path.exists(UPLOAD_PATH):
            os.remove(UPLOAD_PATH)
        training_status.update(running=False, finished=True)
        if training_lock.locked():
            training_lock.release()


def _run_training(file_path, num_hospitals, alpha, epsilon, strategy, aggregation, malicious, attack):
    write_json_atomic(RESULTS_FILE, [])
    write_json_atomic(HOSPITALS_FILE, {})
    write_json_atomic(AUDIT_FILE, {})

    command = [
        sys.executable, "simulate.py",
        "--data", file_path,
        "--hospitals", str(num_hospitals),
        "--alpha", str(alpha),
        "--rounds", str(NUM_ROUNDS),
        "--epsilon", str(epsilon),
        "--strategy", strategy,
        "--aggregation", aggregation,
        "--malicious", str(malicious),
        "--attack", attack,
    ]
    with open(LOG_FILE, "w") as log:
        # own process group, so a timeout can stop simulate.py and every Ray worker it started
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        current_process["process"] = process
        try:
            returncode = process.wait(timeout=app.config["TRAINING_TIMEOUT"])
        except subprocess.TimeoutExpired:
            stop_current_training()
            process.wait()
            training_status["error"] = "Training took too long and was stopped. Try fewer hospitals."
            return

    if returncode != 0:
        training_status["error"] = public_error(last_log_line())


def last_log_line():
    try:
        with open(LOG_FILE) as f:
            lines = [line.strip() for line in f if line.strip()]
        return lines[-1][:300] if lines else None
    except FileNotFoundError:
        return None


def public_error(line):
    """Turn the last log line into a message that is safe to show to visitors."""
    generic = "Training failed. Try different settings or fewer hospitals."
    if not line:
        return generic
    message = re.sub(r"^[A-Za-z]+(Error|Exception): ", "", line.strip())
    # never show tracebacks, file paths or internals
    if any(marker in message for marker in ("Traceback", 'File "', "/", "\\", "0x")):
        return generic
    return message[:200]


def client_id():
    return request.remote_addr or "unknown"


def same_origin():
    """Reject form posts sent by other websites (a browser always sends Origin on them)."""
    origin = request.headers.get("Origin")
    if not origin or origin == "null":
        return origin is None
    return urlparse(origin).netloc == request.host


def read_json(path, default):
    try:
        with open(path) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


@app.after_request
def security_headers(response):
    response.headers["Content-Security-Policy"] = CSP
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    return response


@app.errorhandler(413)
def too_large(_):
    return jsonify({"status": "error", "error": "The file is too large. The limit is 5 MB."}), 413


@app.route("/")
def index():
    return render_template("landing.html", active="overview")


@app.route("/dashboard")
def dashboard():
    return render_template("index.html", active="training")


@app.route("/predict")
def predict():
    return render_template("predict.html", active="predict")


@app.route("/predict_result", methods=["POST"])
def predict_result():
    if not same_origin():
        return jsonify({"error": "Requests from other sites are not allowed"}), 403
    diagnosis_type = request.form.get("diagnosis_type", "diabetes")
    spec = FORM_FIELDS.get(diagnosis_type)
    if spec is None:
        return jsonify({"error": "Invalid diagnosis type"}), 400

    try:
        # empty fields are missing values (None), not zeros
        features = [
            None if str(request.form.get(field, "")).strip() == "" else float(request.form[field])
            for field in spec["fields"]
        ]
    except ValueError:
        return jsonify({"error": "All inputs must be numbers"}), 400
    if any(v is not None and (not math.isfinite(v) or abs(v) > MAX_FEATURE_VALUE) for v in features):
        return jsonify({"error": "One of the values is outside the plausible range"}), 400

    try:
        model, meta = load_artifacts(diagnosis_type)
    except Exception as exc:  # e.g. a model saved by an incompatible Keras version
        app.logger.exception("Could not load %s model", diagnosis_type)
        return jsonify({"error": f"Could not load the {spec['disease']} model: {exc.__class__.__name__}. "
                                 "Retrain it from the dashboard."}), 503
    if model is None:
        return jsonify({"error": f"No trained {spec['disease']} model yet. Train it first."}), 503

    prep = meta["preprocessing"]
    # fill missing values with the training average, so they don't move the score
    filled = [prep["mean"][i] if v is None else v for i, v in enumerate(features)]
    X = transform(np.array([filled]), prep)
    prediction = float(model.predict(X, verbose=0)[0][0])

    # threshold chosen on the validation set during training (Youden's J)
    threshold = float(meta.get("threshold", 0.5))
    risk = "High Risk" if prediction >= threshold else "Low Risk"
    confidence = prediction if prediction >= threshold else 1 - prediction

    return jsonify({
        "risk": risk,
        "confidence": round(confidence * 100, 1),
        "probability": round(prediction * 100, 1),
        "threshold": round(threshold * 100, 1),
        "disease": spec["disease"],
        "model_metrics": meta.get("metrics", {}),
        "model_info": {
            "strategy": meta.get("strategy", "fedavg"),
            "hospitals": meta.get("num_hospitals"),
            "target_epsilon": meta.get("target_epsilon"),
        },
        "explanation": explain(model, X[0], features, prep),
    })


@app.route("/start_training", methods=["POST"])
def start_training():
    if not same_origin():
        return jsonify({"status": "error", "error": "Requests from other sites are not allowed"}), 403
    if training_status["running"]:
        return jsonify({"status": "error", "error": "A training run is already in progress. Wait for it to finish."}), 409

    cooldown = app.config["TRAINING_COOLDOWN"]
    waited = time.time() - last_training_by_client.get(client_id(), 0)
    if waited < cooldown:
        return jsonify({"status": "error",
                        "error": f"Please wait {int(cooldown - waited) + 1} seconds before starting another run."}), 429

    try:
        num_hospitals = int(request.form.get("hospitals", 5))
        alpha = float(request.form.get("alpha", 1.0))
        epsilon = float(request.form.get("epsilon", 0))
        strategy = request.form.get("strategy", "fedavg")
        aggregation = request.form.get("aggregation", "mean")
        threat = request.form.get("threat", "none")
    except ValueError:
        return jsonify({"status": "error", "error": "Invalid training settings"}), 400
    if (num_hospitals not in ALLOWED_HOSPITALS or alpha not in ALLOWED_ALPHAS
            or epsilon not in ALLOWED_EPSILONS or strategy not in ALLOWED_STRATEGIES
            or aggregation not in ALLOWED_AGGREGATIONS or threat not in THREAT_SCENARIOS):
        return jsonify({"status": "error", "error": "Invalid training settings"}), 400
    malicious, attack = THREAT_SCENARIOS[threat]
    if aggregation != "mean" and strategy == "fedprox":
        return jsonify({"status": "error",
                         "error": "FedProx uses mean aggregation. Pick FedAvg with a robust aggregation."}), 400
    if aggregation == "krum" and num_hospitals < 2 * max(1, malicious) + 3:
        return jsonify({"status": "error",
                         "error": f"Krum needs at least {2 * max(1, malicious) + 3} hospitals here."}), 400
    if malicious >= num_hospitals / 2:
        return jsonify({"status": "error", "error": "Malicious hospitals must be fewer than half."}), 400
    if epsilon > 0 and strategy == "fedprox":
        return jsonify({"status": "error",
                         "error": "FedProx with differential privacy is not supported yet. Use FedAvg."}), 400

    dataset = request.form.get("dataset", "diabetes")
    if dataset not in BUILTIN_DATASETS:
        return jsonify({"status": "error", "error": "Unknown dataset"}), 400
    file_path = BUILTIN_DATASETS[dataset]

    if not training_lock.acquire(blocking=False):
        return jsonify({"status": "error", "error": "A training run is already in progress. Wait for it to finish."}), 409

    try:
        if "file" in request.files and request.files["file"].filename != "":
            file = request.files["file"]
            if not file.filename.lower().endswith(".csv"):
                raise ValueError("Only .csv files are allowed")
            # one fixed name: the upload is deleted when its run ends
            file.save(UPLOAD_PATH)
            file_path = UPLOAD_PATH
            error = validate_csv(file_path)
            if error:
                os.remove(UPLOAD_PATH)
                raise ValueError(error)
    except ValueError as exc:
        training_lock.release()
        return jsonify({"status": "error", "error": str(exc)}), 400

    last_training_by_client[client_id()] = time.time()
    training_status.update(running=True, finished=False, error=None)
    thread = threading.Thread(
        target=run_training,
        args=(file_path, num_hospitals, alpha, epsilon, strategy, aggregation, malicious, attack),
        daemon=True,
    )
    thread.start()
    return jsonify({"status": "started"})


@app.route("/status")
def status():
    return jsonify({
        "running": training_status["running"],
        "finished": training_status["finished"],
        "error": training_status["error"],
        "setup": read_json(HOSPITALS_FILE, {}),
        "rounds": read_json(RESULTS_FILE, []),
        "audit": read_json(AUDIT_FILE, {}),
    })


if __name__ == "__main__":
    app.run(debug=False, port=8000)
