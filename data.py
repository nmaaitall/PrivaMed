"""Shared data pipeline for PrivaMed.

Every hospital (client) and the server use exactly the same deterministic
pipeline, so they all agree on the train/test split and on preprocessing:

1. Drop duplicate patient rows (heart.csv has 1025 rows but only 302 unique).
2. Stratified, shuffled split with a fixed seed into:
   - test (20%): untouched until the final report
   - validation (20% of the rest): held by the server to pick the best round
     and the decision threshold, so the test set is never used for choices
   - train: divided between the hospitals
3. Preprocessing is fitted on the TRAIN split only (no leakage):
   - impossible zero values (e.g. Glucose = 0) are treated as missing and
     replaced with the train median of that column
   - features are standardized with the train mean / std
4. The train split is divided between hospitals:
   - alpha <= 0: IID, every hospital gets the same mix of sick/healthy patients
   - alpha > 0: non-IID, label proportions per hospital are drawn from a
     Dirichlet(alpha) distribution. Small alpha (e.g. 0.3) = very different
     hospitals, large alpha (e.g. 100) = almost IID.

The fitted preprocessing is saved next to the model as <name>_meta.json so
the web app transforms user input exactly the way the model was trained.
"""

import json
import os
import tempfile

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
TEST_SIZE = 0.2
MAX_ROWS = 50_000  # uploaded datasets: keeps a public demo run short
MAX_COLUMNS = 50
VAL_SIZE = 0.2  # share of the non-test data held by the server for validation

# Columns where 0 is not a real measurement and means "missing".
ZERO_AS_MISSING = {
    "diabetes": ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"],
    "heart": [],
}


def dataset_name(file_path):
    stem = os.path.splitext(os.path.basename(file_path))[0].lower()
    if "diabetes" in stem:
        return "diabetes"
    if "heart" in stem:
        return "heart"
    return stem


# Deployed models (used by the prediction page) live in the project root.
# Training started from the dashboard is saved under runs/ and never replaces them.
DEPLOYED_DIR = "."
RUNS_DIR = "runs"


def model_path(name, folder=DEPLOYED_DIR):
    return os.path.join(folder, f"{name}_model.keras")


def meta_path(name, folder=DEPLOYED_DIR):
    return os.path.join(folder, f"{name}_meta.json")


def write_json_atomic(path, obj, **kwargs):
    """Write JSON to a temp file then rename, so readers never see a half-written file."""
    folder = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(dir=folder, suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f, **kwargs)
    os.replace(tmp, path)


def validate_csv(file_path):
    """Return an error message if the CSV can't be used for training, else None."""
    try:
        data = pd.read_csv(file_path)
    except Exception as exc:
        return f"Could not read CSV: {exc}"
    if data.shape[1] < 2:
        return "CSV needs at least one feature column and a target column."
    if len(data) < 50:
        return "CSV needs at least 50 rows."
    if len(data) > MAX_ROWS:
        return f"CSV can have at most {MAX_ROWS:,} rows."
    if data.shape[1] > MAX_COLUMNS:
        return f"CSV can have at most {MAX_COLUMNS} columns."
    if not all(pd.api.types.is_numeric_dtype(t) for t in data.dtypes):
        return "All columns must be numeric."
    if data.isnull().any().any():
        return "CSV contains empty cells."
    if sorted(data.iloc[:, -1].unique().tolist()) != [0, 1]:
        return "Last column must be the target with values 0 and 1."
    return None


def load_raw(file_path):
    data = pd.read_csv(file_path).drop_duplicates().reset_index(drop=True)
    feature_names = list(data.columns[:-1])
    target_name = data.columns[-1]
    X = data[feature_names].values.astype("float32")
    y = data[target_name].values.astype("float32")
    return X, y, feature_names, target_name


def split(X, y):
    return train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
    )


def fit_preprocessor(X_train, feature_names, name):
    zero_cols = [c for c in ZERO_AS_MISSING.get(name, []) if c in feature_names]
    medians = {}
    X = X_train.copy()
    for col in zero_cols:
        i = feature_names.index(col)
        valid = X[:, i][X[:, i] != 0]
        medians[col] = float(np.median(valid)) if len(valid) else 0.0
        X[:, i] = np.where(X[:, i] == 0, medians[col], X[:, i])
    mean = X.mean(axis=0)
    std = X.std(axis=0) + 1e-8
    return {
        "feature_names": feature_names,
        "zero_as_missing_medians": medians,
        "mean": mean.tolist(),
        "std": std.tolist(),
    }


def transform(X, prep):
    X = np.array(X, dtype="float32").copy()
    names = prep["feature_names"]
    for col, median in prep["zero_as_missing_medians"].items():
        i = names.index(col)
        X[:, i] = np.where(X[:, i] == 0, median, X[:, i])
    return (X - np.array(prep["mean"], dtype="float32")) / np.array(
        prep["std"], dtype="float32"
    )


MIN_PATIENTS_PER_HOSPITAL = 10


def _iid_parts(y, num_clients, rng):
    parts = [[] for _ in range(num_clients)]
    for label in np.unique(y):
        idx = rng.permutation(np.where(y == label)[0])
        for k, chunk in enumerate(np.array_split(idx, num_clients)):
            parts[k].extend(chunk.tolist())
    return parts


def _dirichlet_parts(y, num_clients, alpha, rng):
    labels = np.unique(y)
    # resample until every hospital has a usable number of patients
    for _ in range(1000):
        parts = [[] for _ in range(num_clients)]
        for label in labels:
            idx = rng.permutation(np.where(y == label)[0])
            proportions = rng.dirichlet([alpha] * num_clients)
            cuts = (np.cumsum(proportions) * len(idx)).astype(int)[:-1]
            for k, chunk in enumerate(np.split(idx, cuts)):
                parts[k].extend(chunk.tolist())
        if min(len(p) for p in parts) >= MIN_PATIENTS_PER_HOSPITAL:
            return parts
    raise ValueError(
        f"Could not give every hospital {MIN_PATIENTS_PER_HOSPITAL}+ patients. "
        "Use fewer hospitals or a larger alpha."
    )


def partition_all(y, num_clients, alpha=0.0):
    """Split training indices between all hospitals (deterministic)."""
    rng = np.random.RandomState(SEED)
    if alpha <= 0:
        parts = _iid_parts(y, num_clients, rng)
    else:
        parts = _dirichlet_parts(y, num_clients, alpha, rng)
    return [np.array(sorted(p)) for p in parts]


def partition(y, num_clients, client_id, alpha=0.0):
    return partition_all(y, num_clients, alpha)[client_id]


def hospital_stats(file_path, num_clients, alpha=0.0):
    """Size and share of positive patients per hospital (for the dashboard)."""
    d = prepare(file_path)
    y = d["y_train"]
    return [
        {
            "hospital": k,
            "patients": int(len(idx)),
            "positive_rate": round(float(y[idx].mean()), 4) if len(idx) else 0.0,
        }
        for k, idx in enumerate(partition_all(y, num_clients, alpha))
    ]


def prepare(file_path):
    """Full pipeline: returns transformed splits plus everything needed to save."""
    name = dataset_name(file_path)
    X, y, feature_names, target_name = load_raw(file_path)
    X_rest, X_test, y_rest, y_test = split(X, y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=VAL_SIZE, random_state=SEED, stratify=y_rest
    )
    prep = fit_preprocessor(X_train, feature_names, name)
    prep["target_name"] = target_name
    return {
        "name": name,
        "prep": prep,
        "X_train": transform(X_train, prep),
        "y_train": y_train,
        "X_val": transform(X_val, prep),
        "y_val": y_val,
        "X_test": transform(X_test, prep),
        "y_test": y_test,
    }


def load_client_data(file_path, client_id, num_clients, alpha=0.0):
    d = prepare(file_path)
    idx = partition(d["y_train"], num_clients, client_id, alpha)
    return d["X_train"][idx], d["y_train"][idx], d["X_test"], d["y_test"]
