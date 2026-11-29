# PrivaMed - Federated Learning for Medical AI

A privacy-preserving federated learning system that trains a shared AI model across multiple hospitals without sharing patient data.

## Live Demo
[Try PrivaMed](https://privamed.onrender.com)

## How It Works

Each hospital trains on its own local data. Only model weights are sent to the central server, and raw patient data never leaves the hospital. The server aggregates the weights with the FedAvg algorithm and sends a stronger global model back to every hospital.

## Data Pipeline

All hospitals and the server share one deterministic pipeline (`data.py`):

- **Duplicate removal.** `heart.csv` has 1025 rows but only 302 unique patients, and duplicates in both train and test inflate accuracy.
- **Stratified, shuffled train/test split** (80/20, fixed seed).
- **Missing values.** In the diabetes data, impossible zeros (Glucose, BloodPressure, SkinThickness, Insulin, BMI) are replaced with the training median.
- **Standardization** fitted on the training split only, so no information leaks from the test set.
- **Stratified partition** of the training data between hospitals.

The fitted preprocessing is saved next to each model in `<dataset>_meta.json`, so the web app transforms user input exactly the way the model was trained.

## Project Structure

- `data.py` - Shared data pipeline (split, preprocessing, hospital partitions)
- `model.py` - Neural network model
- `client.py` - Hospital client (local training)
- `server.py` - Central server (FedAvg aggregation, evaluation, saves the best model)
- `app.py` - Flask web application
- `results.py` - Plot the latest training run from `training_results.json`
- `templates/` - Web interface

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python3 app.py
```

Then open http://localhost:8000

To train from the terminal instead (3 terminals):

```bash
python3 server.py diabetes.csv 5 2
python3 client.py 0 diabetes.csv 2
python3 client.py 1 diabetes.csv 2
```

## Results

2 hospitals, 5 federated rounds, evaluated on a held-out test set that no hospital trained on:

| Dataset | Accuracy | AUC | Recall |
|---|---|---|---|
| Diabetes (768 patients) | ~71-74% | ~0.81 | ~0.56 |
| Heart Disease (302 unique patients) | ~77% | ~0.85 | ~0.79 |

Each round reports accuracy, AUC, recall, precision and F1. Recall matters most in a medical setting because a missed patient costs more than a false alarm.

> PrivaMed is a research and portfolio project. Its predictions are not medical advice.

## Tech Stack

- Python 3.9
- Flower (flwr)
- TensorFlow
- scikit-learn
- Flask
- Pandas
- Matplotlib

## Contact

- GitHub: [nmaaitallh](https://github.com/nmaaitallh)
- LinkedIn: [Nour Maaita](https://www.linkedin.com/in/nour-maaita-197733243/)

© 2026 Nour Maaita. All rights reserved.
