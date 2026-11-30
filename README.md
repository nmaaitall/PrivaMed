---
title: PrivaMed
emoji: 🏥
colorFrom: blue
colorTo: blue
sdk: docker
pinned: false
---

# PrivaMed - Federated Learning for Medical AI

[![tests](https://github.com/nmaaitall/PrivaMed/actions/workflows/tests.yml/badge.svg)](https://github.com/nmaaitall/PrivaMed/actions/workflows/tests.yml)

A privacy-preserving federated learning system that trains AI models across multiple hospitals without sharing patient data, with optional patient-level differential privacy.

## 🎯 Live Demo
**[nmmaita-privamed.hf.space](https://nmmaita-privamed.hf.space)**: run a federated training round or check a patient's risk in the browser.

![PrivaMed demo: overview, risk check with explanation, and training dashboard](docs/demo.gif)

## 🔬 What It Does

PrivaMed lets hospitals collaboratively train medical AI models while raw patient data stays inside each hospital. The system currently supports:

- **Diabetes Risk Assessment**
- **Heart Disease Prediction**
- **Cancer Screening** - Coming Soon

## 🛡️ How It Works

1. **Local Training**: Each hospital (a Flower `ClientApp`) trains on its own data, and raw records never leave it
2. **Weight Sharing**: Only model parameters are sent to the central server
3. **Aggregation**: The server (a Flower `ServerApp`) combines the weights into a stronger global model with FedAvg or FedProx
4. **Validation**: The server scores the global model every round on its own validation set, keeps the round with the best validation AUC, and picks the decision threshold there (Youden's J)
5. **Testing**: Results are reported on a separate test set that is never used to make any choice

## 🔐 Differential Privacy

Keeping raw data local is not enough on its own: model weights can still leak information about individual patients. PrivaMed can train every hospital with **DP-SGD** (`privacy.py`):

1. **Poisson sampling**: each training step includes every patient with probability *q*
2. **Per-patient clipping**: each patient's gradient is clipped to a maximum norm, so no single patient can move the model too much
3. **Gaussian noise**: calibrated noise is added to the summed gradients before every update

You choose a target **ε** (lower = stronger privacy). Each hospital calibrates its own noise level from its number of patients, so smaller hospitals add more noise and **every patient in every hospital gets an (ε, δ = 10⁻⁵) guarantee** for the whole federated training. ε is computed with Google's [`dp-accounting`](https://github.com/google/differential-privacy/tree/main/python) RDP accountant.

This is record-level (per-patient) privacy, which protects each patient's contribution. Secure aggregation (hiding individual hospital updates from the server) is not implemented yet.

## 🕵️ Privacy Audit (Membership Inference Attack)

An ε value is a guarantee on paper, so PrivaMed also **attacks its own models** (`attacks.py`). After every training run, the server runs a membership inference attack: given a patient, can it tell whether that patient was in a hospital's training data? Patients a model trained on usually get a lower loss, and the attack exploits that (Yeom et al., 2018).

The attack is scored with ROC AUC: **0.50 = the attacker is guessing, 1.00 = the attacker knows exactly who was in the data**. Because the server receives every hospital's update, it attacks each hospital's update, not only the shared model.

5 IID hospitals, 5 rounds, mean of 3 runs (`python experiments.py --audit`):

| Dataset | Privacy | Test AUC | Attack on shared model | Attack on hospital updates (mean / worst) |
|---|---|---|---|---|
| Heart (~38 patients per hospital) | No DP | 0.84 | 0.60 | **0.65 / 0.70** |
| Heart | ε = 8 | 0.80 | 0.53 | 0.55 / 0.60 |
| Heart | ε = 3 | 0.72 | 0.53 | 0.54 / 0.59 |
| Heart | ε = 1 | 0.71 | 0.51 | 0.52 / 0.57 |
| Diabetes (~98 patients per hospital) | No DP | 0.80 | 0.50 | 0.51 / 0.54 |
| Diabetes | ε = 8 | 0.73 | 0.50 | 0.51 / 0.54 |
| Diabetes | ε = 3 | 0.65 | 0.51 | 0.52 / 0.54 |
| Diabetes | ε = 1 | 0.64 | 0.51 | 0.52 / 0.55 |

- **Small hospitals leak.** With ~38 patients each, a curious server can tell members from non-members with AUC up to 0.70 from a single hospital's update. Keeping data local is not enough on its own.
- **DP closes most of the gap.** ε = 8 brings the attack on hospital updates from 0.65 to 0.55 while test AUC drops only from 0.84 to 0.80.
- **Larger hospitals leak little with this model and training length**, so there DP mostly costs accuracy. The right ε depends on hospital size.
- This is a simple attack, so these numbers are a lower bound on leakage: stronger attacks (e.g. LiRA) can extract more. The DP guarantee holds against any attack.

## 🧪 Data Pipeline

All hospitals and the server share one deterministic pipeline (`data.py`):

- **Duplicate removal**: `heart.csv` has 1025 rows but only 302 unique patients. Duplicates appearing in both train and test inflate accuracy.
- **Stratified, shuffled split** (fixed seed): 20% test, then 20% of the rest as the server's validation set, and the remainder as hospital training data
- **Missing values**: impossible zeros in the diabetes data (Glucose, BloodPressure, SkinThickness, Insulin, BMI) are replaced with the training median
- **Standardization** fitted on the training split only, so nothing leaks from the validation or test sets
- **Hospital partitions**: the training data is split between 2-10 hospitals, either IID (every hospital sees the same mix of patients) or non-IID with a Dirichlet(α) split, where a lower α makes hospitals more different

The fitted preprocessing is saved next to each model in `<dataset>_meta.json`, so the prediction page transforms user input exactly the way the model was trained.

## 🛡️ Malicious Hospitals (Byzantine Robustness)

Federated learning trusts every hospital to send an honest update. PrivaMed simulates hospitals that do not (`robust.py`):

- **Label flipping**: a hospital trains on flipped diagnoses (sick ↔ healthy), like corrupted or deliberately poisoned records
- **Model poisoning**: a hospital sends its update reversed and amplified (×5) to sabotage the shared model

and compares FedAvg's weighted mean with three robust aggregation rules from Flower: **coordinate-wise median**, **trimmed mean** (20% cut from each side) and **Krum** (picks the update closest to the others).

5 hospitals, 5 rounds, test AUC, mean of 3 runs (`python experiments.py --robust`):

| Dataset | Scenario | FedAvg (mean) | Median | Trimmed mean | Krum |
|---|---|---|---|---|---|
| Diabetes | No attack | 0.80 | 0.80 | 0.81 | 0.80 |
| Diabetes | 1 hospital flips labels | 0.79 | 0.81 | 0.79 | 0.79 |
| Diabetes | 1 hospital poisons updates | **0.39** | 0.80 | 0.79 | 0.81 |
| Diabetes | 2 hospitals poison updates | **0.25** | 0.78 | **0.31** | 0.77 |
| Diabetes | Very different hospitals (α=0.3), no attack | 0.81 | 0.81 | 0.80 | **0.60** |
| Heart | No attack | 0.89 | 0.87 | 0.85 | 0.84 |
| Heart | 1 hospital flips labels | 0.84 | 0.84 | 0.84 | 0.83 |
| Heart | 1 hospital poisons updates | **0.26** | 0.86 | 0.81 | 0.82 |
| Heart | 2 hospitals poison updates | **0.15** | 0.81 | **0.17** | 0.84 |
| Heart | Very different hospitals (α=0.3), no attack | 0.87 | 0.84 | 0.81 | **0.77** |

- **One poisoning hospital breaks FedAvg**: AUC falls below 0.5, so the shared model learns the opposite of the truth.
- **Robust rules hold**, but each has a limit: a 20% trimmed mean cuts only one update per side, so two attackers break it too.
- **Robustness is not free**: when honest hospitals are very different, Krum keeps only one hospital's update and loses up to 0.21 AUC. The median is the best balance here.
- Label flipping by one of five hospitals barely hurts any rule: 20% wrong labels is diluted by the other 80%.

Models trained with malicious hospitals are never deployed (`simulate.py` refuses `--deploy` with `--malicious`).

## 🔒 Running It as a Public Demo

The web app is built to be safe to expose as a public demo (it is not a medical product):

- **One training run at a time**, guarded by a lock, and a **cooldown per visitor** (`PRIVAMED_TRAINING_COOLDOWN`, 120 s in Docker) so one client cannot keep the server busy
- **Time limit** on every run (`PRIVAMED_TRAINING_TIMEOUT`, 15 min): the run and all its Ray workers are stopped, and they are also stopped when the app shuts down
- **Uploaded CSVs** are capped at 5 MB, 50,000 rows and 50 columns, saved under a fixed name and **deleted when their run ends**
- **Error messages** shown to visitors never include tracebacks or file paths
- **Requests from other websites are rejected** (Origin check), and prediction inputs must be finite, plausible numbers
- **Security headers**: Content Security Policy (framing allowed only by Hugging Face), `nosniff`, referrer and permissions policies; Chart.js is pinned and checked with Subresource Integrity
- Every visitor sees the same latest training run: do not upload real patient data to the public demo

## 📊 Features

- **Federated Training Dashboard**: Real-time visualization of distributed training
- **Configurable Federation**: Choose 2-10 hospitals, how different their patients are (IID or non-IID), and FedAvg or FedProx
- **Honest Model Selection**: Best round and decision threshold are picked on validation data, never on the test set
- **Differential Privacy**: Patient-level DP-SGD with a selectable privacy budget (ε = 8, 3 or 1)
- **Multi-Disease Prediction**: Instant risk assessment for diabetes and heart disease
- **Explainable Predictions**: Every prediction shows how each value moved the risk score (Integrated Gradients), and missing values are filled with the training average instead of zero
- **Safe Deployment**: Training from the dashboard is saved under `runs/` and never replaces the deployed prediction models
- **Malicious Hospital Simulation**: Label flipping or model poisoning, defended by median, trimmed mean or Krum aggregation
- **Privacy Audit**: After every training run, a membership inference attack measures how much the shared model and each hospital's update leak, shown in the dashboard
- **Tested**: 64 pytest tests (data pipeline, privacy accounting, attacks, robust aggregation, FedProx, explanations, API, security) run on every push with GitHub Actions
- **Medical Metrics**: Accuracy, AUC, Recall, Precision and F1 every round
- **Input Validation**: Uploaded CSVs and prediction inputs are checked before use
- **No Telemetry**: Flower usage telemetry is switched off
- **Scalable Architecture**: Easily add new disease models

## 🏗️ Project Structure
```
PrivaMed/
├── app.py                  # Flask web application
├── simulate.py             # Runs a federated simulation (Flower + Ray)
├── experiments.py          # Local vs FedAvg vs FedProx vs Centralized comparison
├── training.py             # Local training (FedAvg / FedProx), threshold and evaluation
├── server.py               # Flower ServerApp (FedAvg, evaluation, best-model saving)
├── client.py               # Flower ClientApp (local training at each hospital)
├── data.py                 # Shared data pipeline (split, preprocessing, hospital partitions)
├── privacy.py              # DP-SGD training and epsilon accounting
├── attacks.py              # Membership inference attack (privacy audit)
├── robust.py               # Malicious hospitals + robust aggregation rules
├── model.py                # Neural network definition
├── explain.py              # Per-prediction explanations (Integrated Gradients)
├── results.py              # Plot the latest training run
├── tests/                  # pytest suite
├── runs/                   # Dashboard / simulation runs (not deployed, git-ignored)
├── experiments/            # Comparison + privacy audit results
├── diabetes_model.keras    # Deployed diabetes model
├── diabetes_meta.json      # Diabetes preprocessing, threshold + metrics
├── heart_model.keras       # Deployed heart disease model
├── heart_meta.json         # Heart preprocessing, threshold + metrics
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

# FedProx instead of FedAvg
python3 simulate.py --data diabetes.csv --hospitals 5 --alpha 0.3 --strategy fedprox --mu 0.1

# Full comparison: local only vs FedAvg vs FedProx vs centralized (about 30 minutes)
python3 experiments.py --data diabetes.csv heart.csv --seeds 3

# Privacy audit: membership inference attack with and without DP (about 30 minutes)
python3 experiments.py --audit --data heart.csv diabetes.csv --seeds 3

# One hospital poisons its updates; the server uses the median
python3 simulate.py --data diabetes.csv --hospitals 5 --alpha 0 --malicious 1 --attack sign_flip --aggregation median

# Robustness comparison: malicious hospitals vs aggregation rules (about 30 minutes)
python3 experiments.py --robust --data diabetes.csv heart.csv --seeds 3

# Replace the deployed prediction model (otherwise runs are saved under runs/)
python3 simulate.py --data diabetes.csv --hospitals 5 --alpha 0 --deploy
```

Run the tests:
```bash
pip install pytest
pytest -q
```

Run with Docker (the same image as the Hugging Face Space):
```bash
docker build -t privamed .
docker run -p 7860:7860 privamed
```

## 📈 Results

All numbers are on the held-out test set, with the decision threshold chosen on validation data.

### Deployed models (5 IID hospitals, FedAvg, 5 rounds)

| Dataset | Accuracy | AUC | Recall |
|---|---|---|---|
| Diabetes (768 patients) | ~73% | ~0.82 | ~0.87 |
| Heart Disease (302 unique patients) | ~84% | ~0.89 | ~0.76 |

Recall matters most in a medical setting because a missed patient costs more than a false alarm.

### Local vs federated vs centralized (5 hospitals, mean of 3 runs)

![Comparison](experiments/comparison.png)

Test AUC:

| Dataset | Hospitals | Local only | FedAvg | FedProx (μ=0.1) | Centralized |
|---|---|---|---|---|---|
| Diabetes | IID | 0.79 | 0.80 | 0.80 | 0.80 |
| Diabetes | non-IID α=1.0 | 0.75 | 0.78 | 0.78 | 0.81 |
| Diabetes | non-IID α=0.3 | 0.68 | 0.82 | 0.79 | 0.81 |
| Heart | IID | 0.84 | 0.86 | 0.84 | 0.89 |
| Heart | non-IID α=1.0 | 0.80 | 0.86 | 0.87 | 0.88 |
| Heart | non-IID α=0.3 | 0.78 | 0.85 | 0.85 | 0.88 |

- **Federated learning beats training alone in every setting**, and the gap grows as hospitals become more different: with very different hospitals (α=0.3) a diabetes model trained by one hospital reaches AUC 0.68, while FedAvg reaches 0.82.
- **FedAvg comes close to pooling all the data** (within ~0.03 AUC) without moving any patient record.
- **FedProx gave no consistent gain over FedAvg** here: the differences are within run-to-run variation. With only 5 rounds and small hospitals, FedAvg is already stable.

### What fixed the "recall collapse"

Before validation-based thresholds, non-IID training looked like it destroyed recall (0.56 → 0.19 at α=0.3) while accuracy stayed flat. The model was still ranking patients well (AUC unchanged); the fixed 0.5 threshold was the problem. Choosing the threshold on validation data brings recall at α=0.3 back to ~0.80.

### Privacy vs. utility (5 IID hospitals, mean of 3 runs)

| Privacy budget | Diabetes AUC | Heart AUC |
|---|---|---|
| No DP | 0.81 | 0.88 |
| ε = 8 | 0.75 | 0.79 |
| ε = 3 | 0.69 | 0.70 |
| ε = 1 | 0.59 | — |

Stronger privacy costs accuracy, and the cost is high here because each hospital holds only ~40-100 patients: DP noise is easier to absorb with larger datasets. DP runs also vary more from run to run (standard deviation of AUC up to ±0.15 at ε = 1).

The DP table was measured before the validation split was added, so its AUC values come from slightly larger hospitals. With the validation-chosen threshold, a single ε = 3 diabetes run keeps recall at ~0.74.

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
- pytest + GitHub Actions
- Docker (Hugging Face Spaces)

## 💡 Use Cases

- Multi-hospital disease prediction
- Privacy-preserving medical research
- Collaborative AI training without data centralization

## 📫 Contact

- GitHub: [nmaaitall](https://github.com/nmaaitall)
- LinkedIn: [Nour Maaita](https://www.linkedin.com/in/nour-maaita-197733243/)

---

## License

© 2026 Nour Maaita. All rights reserved. The code is public so it can be read and reviewed; please ask before reusing it.

PrivaMed is a research demo, not a medical device. Its predictions are not a diagnosis or medical advice.
