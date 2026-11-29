---
title: PrivaMed
emoji: 🏥
colorFrom: blue
colorTo: blue
sdk: docker
pinned: false
---

# PrivaMed - Federated Learning for Medical AI

A privacy-preserving federated learning system that trains AI models across multiple hospitals without sharing patient data, with optional patient-level differential privacy.

## 🎯 Live Demo
[Try PrivaMed](https://huggingface.co/spaces/NMMAITA/PrivaMed)

## 🔬 What It Does

PrivaMed lets hospitals collaboratively train medical AI models while raw patient data stays inside each hospital. The system currently supports:

- **Diabetes Risk Assessment**
- **Heart Disease Prediction**
- **Cancer Screening** - Coming Soon

## 🛡️ How It Works

1. **Local Training**: Each hospital (a Flower `ClientApp`) trains on its own data, and raw records never leave it
2. **Weight Sharing**: Only model parameters are sent to the central server
3. **FedAvg Aggregation**: The server (a Flower `ServerApp`) combines the weights into a stronger global model
4. **Global Evaluation**: The global model is scored every round on a held-out test set that no hospital trained on, and the best round is saved

## 🔐 Differential Privacy

Keeping raw data local is not enough on its own: model weights can still leak information about individual patients. PrivaMed can train every hospital with **DP-SGD** (`privacy.py`):

1. **Poisson sampling**: each training step includes every patient with probability *q*
2. **Per-patient clipping**: each patient's gradient is clipped to a maximum norm, so no single patient can move the model too much
3. **Gaussian noise**: calibrated noise is added to the summed gradients before every update

You choose a target **ε** (lower = stronger privacy). Each hospital calibrates its own noise level from its number of patients, so smaller hospitals add more noise and **every patient in every hospital gets an (ε, δ = 10⁻⁵) guarantee** for the whole federated training. ε is computed with Google's [`dp-accounting`](https://github.com/google/differential-privacy/tree/main/python) RDP accountant.

This is record-level (per-patient) privacy, which protects each patient's contribution. Secure aggregation (hiding individual hospital updates from the server) is not implemented yet.

## 🧪 Data Pipeline

All hospitals and the server share one deterministic pipeline (`data.py`):

- **Duplicate removal**: `heart.csv` has 1025 rows but only 302 unique patients. Duplicates appearing in both train and test inflate accuracy.
- **Stratified, shuffled train/test split** (80/20, fixed seed)
- **Missing values**: impossible zeros in the diabetes data (Glucose, BloodPressure, SkinThickness, Insulin, BMI) are replaced with the training median
- **Standardization** fitted on the training split only, so nothing leaks from the test set
- **Hospital partitions**: the training data is split between 2-10 hospitals, either IID (every hospital sees the same mix of patients) or non-IID with a Dirichlet(α) split, where a lower α makes hospitals more different

The fitted preprocessing is saved next to each model in `<dataset>_meta.json`, so the prediction page transforms user input exactly the way the model was trained.

## 📊 Features

- **Federated Training Dashboard**: Real-time visualization of distributed training
- **Configurable Federation**: Choose 2-10 hospitals and how different their patients are (IID or non-IID)
- **Differential Privacy**: Patient-level DP-SGD with a selectable privacy budget (ε = 8, 3 or 1)
- **Multi-Disease Prediction**: Instant risk assessment for diabetes and heart disease
- **Medical Metrics**: Accuracy, AUC, Recall, Precision and F1 every round
- **Input Validation**: Uploaded CSVs and prediction inputs are checked before use
- **No Telemetry**: Flower usage telemetry is switched off
- **Scalable Architecture**: Easily add new disease models

## 🏗️ Project Structure
```
PrivaMed/
├── app.py                  # Flask web application
├── simulate.py             # Runs a federated simulation (Flower + Ray)
├── server.py               # Flower ServerApp (FedAvg, evaluation, best-model saving)
├── client.py               # Flower ClientApp (local training at each hospital)
├── data.py                 # Shared data pipeline (split, preprocessing, hospital partitions)
├── privacy.py              # DP-SGD training and epsilon accounting
├── model.py                # Neural network definition
├── results.py              # Plot the latest training run
├── diabetes_model.keras    # Trained diabetes model
├── diabetes_meta.json      # Diabetes preprocessing + metrics
├── heart_model.keras       # Trained heart disease model
├── heart_meta.json         # Heart preprocessing + metrics
├── templates/
│   ├── landing.html        # Marketing page
│   ├── index.html          # Training dashboard
│   └── predict.html        # Prediction interface
├── diabetes.csv            # Diabetes dataset
└── heart.csv               # Heart disease dataset
```

## 🚀 Quick Start
```bash
pip install -r requirements.txt
python3 app.py
```

Open `http://localhost:8000`

To train from the terminal instead:
```bash
# 5 hospitals with very different patients
python3 simulate.py --data diabetes.csv --hospitals 5 --alpha 0.3 --rounds 5

# 5 hospitals with the same mix of patients (IID)
python3 simulate.py --data diabetes.csv --hospitals 5 --alpha 0

# 5 hospitals with differential privacy: every patient gets epsilon <= 3
python3 simulate.py --data diabetes.csv --hospitals 5 --alpha 0 --epsilon 3
```

## 📈 Results

5 simulated hospitals (IID), 5 federated rounds, evaluated on a held-out test set that no hospital trained on:

| Dataset | Accuracy | AUC | Recall |
|---|---|---|---|
| Diabetes (768 patients) | ~71-72% | ~0.81 | ~0.56 |
| Heart Disease (302 unique patients) | ~74% | ~0.85 | ~0.73 |

Recall matters most in a medical setting because a missed patient costs more than a false alarm.

### Effect of non-IID hospitals (Diabetes, 5 hospitals)

| Patient distribution | Accuracy | AUC | Recall |
|---|---|---|---|
| IID (similar hospitals) | ~72% | ~0.82 | ~0.56 |
| Non-IID, α = 1.0 | ~71% | ~0.82 | ~0.43 |
| Non-IID, α = 0.3 | ~71% | ~0.82 | ~0.19 |

When hospitals see very different patients, accuracy barely moves but recall collapses: the global model misses most diabetic patients. Accuracy alone hides this, which is why PrivaMed tracks recall every round.

### Privacy vs. utility (5 IID hospitals, mean of 3 runs)

| Privacy budget | Diabetes AUC | Diabetes Recall | Heart AUC | Heart Recall |
|---|---|---|---|---|
| No DP | 0.81 | 0.53 | 0.88 | 0.84 |
| ε = 8 | 0.75 | 0.50 | 0.79 | 0.86 |
| ε = 3 | 0.69 | 0.44 | 0.70 | 0.89 |
| ε = 1 | 0.59 | 0.30 | — | — |

Stronger privacy costs accuracy, and the cost is high here because each hospital holds only ~50-120 patients: DP noise is easier to absorb with larger datasets. DP runs also vary more from run to run (standard deviation of AUC up to ±0.15 at ε = 1).

> Earlier versions reported higher heart-disease accuracy, which came from duplicate patients appearing in both the train and test sets. The numbers above use deduplicated data.

> PrivaMed is a research and portfolio project. Its predictions are not medical advice.

## 🛠️ Tech Stack

- Python 3.9
- Flower (Federated Learning, ServerApp/ClientApp + Ray simulation)
- TensorFlow/Keras
- scikit-learn
- dp-accounting (Google)
- Flask
- Pandas
- Chart.js

## 💡 Use Cases

- Multi-hospital disease prediction
- Privacy-preserving medical research
- Collaborative AI training without data centralization

## 📫 Contact

- GitHub: [nmaaitall](https://github.com/nmaaitall)
- LinkedIn: [Nour Maaita](https://www.linkedin.com/in/nour-maaita-197733243/)

---

© 2026 Nour Maaita. All rights reserved.
