"""Per-patient explanations for PrivaMed predictions (Integrated Gradients).

Integrated Gradients (Sundararajan et al., 2017) attributes a prediction to
the input features by integrating the model's gradients along a straight path
from a baseline patient to the real patient. The baseline is the average
training patient (all zeros after standardization), so each contribution says
how much a feature moved this patient's risk score compared with an average
patient, and all contributions add up to (patient score - average score).
"""

import numpy as np
import tensorflow as tf

FEATURE_LABELS = {
    # diabetes
    "Pregnancies": "Pregnancies",
    "Glucose": "Glucose",
    "BloodPressure": "Blood pressure",
    "SkinThickness": "Skin thickness",
    "Insulin": "Insulin",
    "BMI": "BMI",
    "DiabetesPedigreeFunction": "Diabetes pedigree",
    "Age": "Age",
    # heart
    "age": "Age",
    "sex": "Sex",
    "cp": "Chest pain type",
    "trestbps": "Resting blood pressure",
    "chol": "Cholesterol",
    "fbs": "Fasting blood sugar > 120",
    "restecg": "Resting ECG",
    "thalach": "Max heart rate",
    "exang": "Exercise-induced angina",
    "oldpeak": "ST depression",
    "slope": "ST slope",
    "ca": "Major vessels",
    "thal": "Thalassemia",
}


def integrated_gradients(model, x, baseline=None, steps=64):
    """Attributions of the model's output probability for one standardized patient x (shape [d])."""
    x = np.asarray(x, dtype="float32").reshape(1, -1)
    baseline = np.zeros_like(x) if baseline is None else np.asarray(baseline, "float32").reshape(1, -1)
    alphas = tf.reshape(tf.linspace(0.0, 1.0, steps + 1), (-1, 1))
    path = tf.constant(baseline) + alphas * tf.constant(x - baseline)
    with tf.GradientTape() as tape:
        tape.watch(path)
        out = model(path, training=False)
    grads = tape.gradient(out, path).numpy()
    # trapezoidal rule over the path
    avg_grads = (grads[:-1] + grads[1:]).mean(axis=0) / 2.0
    attributions = (x - baseline)[0] * avg_grads
    score = float(out[-1, 0])
    baseline_score = float(out[0, 0])
    return attributions, score, baseline_score


def explain(model, x_std, raw_values, prep, top=None):
    """Readable explanation: contributions in risk-score percentage points."""
    attributions, score, baseline_score = integrated_gradients(model, x_std)
    names = prep["feature_names"]
    imputed = prep.get("zero_as_missing_medians", {})
    items = []
    for name, value, contribution in zip(names, raw_values, attributions):
        missing = value is None or (name in imputed and float(value) == 0)
        items.append({
            "feature": FEATURE_LABELS.get(name, name),
            "value": None if missing else float(value),
            "contribution": round(float(contribution) * 100, 1),
        })
    items.sort(key=lambda item: abs(item["contribution"]), reverse=True)
    return {
        "baseline_score": round(baseline_score * 100, 1),
        "score": round(score * 100, 1),
        "contributions": items[:top] if top else items,
    }
