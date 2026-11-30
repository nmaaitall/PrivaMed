"""Compare PrivaMed training strategies under different hospital distributions.

Methods:
- Local only:  each hospital trains alone on its own patients (mean over hospitals)
- FedAvg:      federated averaging across hospitals
- FedProx:     FedAvg + proximal term (mu) for non-IID hospitals
- Centralized: all training patients pooled in one place (upper bound, not private)

Every method gets the same training budget (5 checkpoints x 5 epochs), picks
its best checkpoint and decision threshold on the server's validation set,
and is scored once on the untouched test set.

This runs the federated algorithms in a single process (same local training
code as client.py) so many seeds and settings finish in minutes.

Example:
    python experiments.py --data diabetes.csv heart.csv --seeds 3
"""

import argparse
import gc
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

from data import partition_all, prepare  # noqa: E402
from model import create_model  # noqa: E402
from training import evaluate, local_train  # noqa: E402

OUT_DIR = "experiments"
ROUNDS = 5
LOCAL_EPOCHS = 5
BATCH_SIZE = 32
SETTINGS = {"IID": 0.0, "non-IID α=1.0": 1.0, "non-IID α=0.3": 0.3}
METHODS = ["Local only", "FedAvg", "FedProx", "Centralized"]
METRICS = ["auc", "recall", "accuracy", "f1"]


def fresh_session():
    """Free models and graphs from the previous run (avoids running out of memory)."""
    tf.keras.backend.clear_session()
    gc.collect()


def best_of(model, d, chunks):
    """Run `chunks` training steps, return metrics of the best validation-AUC checkpoint."""
    best = None
    for train_chunk in chunks:
        train_chunk()
        m = evaluate(model, d)
        if best is None or m["val_auc"] > best["val_auc"]:
            best = m
    return best


def run_local_only(d, parts, seed):
    fresh_session()
    results = []
    for k, idx in enumerate(parts):
        tf.random.set_seed(seed * 100 + k)
        model = create_model(d["X_train"].shape[1])
        x, y = d["X_train"][idx], d["y_train"][idx]
        chunks = [lambda: local_train(model, x, y, LOCAL_EPOCHS, BATCH_SIZE)] * ROUNDS
        results.append(best_of(model, d, chunks))
    return {m: float(np.mean([r[m] for r in results])) for m in METRICS}


def run_centralized(d, seed):
    fresh_session()
    tf.random.set_seed(seed)
    model = create_model(d["X_train"].shape[1])
    chunks = [lambda: local_train(model, d["X_train"], d["y_train"], LOCAL_EPOCHS, BATCH_SIZE)] * ROUNDS
    best = best_of(model, d, chunks)
    return {m: best[m] for m in METRICS}


def run_federated(d, parts, seed, proximal_mu=0.0):
    fresh_session()
    tf.random.set_seed(seed)
    global_model = create_model(d["X_train"].shape[1])
    sizes = np.array([len(idx) for idx in parts], dtype="float64")

    def one_round(r):
        global_weights = global_model.get_weights()
        updates = []
        for k, idx in enumerate(parts):
            local = create_model(d["X_train"].shape[1])
            local.set_weights(global_weights)
            local_train(local, d["X_train"][idx], d["y_train"][idx], LOCAL_EPOCHS, BATCH_SIZE,
                        proximal_mu=proximal_mu, seed=seed * 10000 + r * 100 + k)
            updates.append(local.get_weights())
        # FedAvg: average weighted by number of patients
        global_model.set_weights([
            sum(w * u[i] for w, u in zip(sizes / sizes.sum(), updates))
            for i in range(len(global_weights))
        ])

    chunks = [lambda r=r: one_round(r) for r in range(ROUNDS)]
    best = best_of(global_model, d, chunks)
    return {m: best[m] for m in METRICS}


def plot(results, path):
    datasets = list(results)
    fig, axes = plt.subplots(1, len(datasets), figsize=(7 * len(datasets), 5), squeeze=False)
    colors = {"Local only": "#94a3b8", "FedAvg": "#38bdf8", "FedProx": "#a78bfa", "Centralized": "#34d399"}
    width = 0.2
    for ax, name in zip(axes[0], datasets):
        x = np.arange(len(SETTINGS))
        for i, method in enumerate(METHODS):
            means = [results[name][s][method]["auc"]["mean"] for s in SETTINGS]
            stds = [results[name][s][method]["auc"]["std"] for s in SETTINGS]
            ax.bar(x + (i - 1.5) * width, means, width, yerr=stds, capsize=3,
                   label=method, color=colors[method])
        ax.set_xticks(x)
        ax.set_xticklabels(list(SETTINGS))
        ax.set_ylim(0.5, 1.0)
        ax.set_ylabel("Test AUC")
        ax.set_title(f"{name.capitalize()}: test AUC by method")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(loc="lower left", fontsize=9)
    plt.suptitle("PrivaMed - Local vs Federated vs Centralized (5 hospitals)")
    plt.tight_layout()
    plt.savefig(path, dpi=120)


def main():
    parser = argparse.ArgumentParser(description="PrivaMed strategy comparison")
    parser.add_argument("--data", nargs="+", default=["diabetes.csv", "heart.csv"])
    parser.add_argument("--hospitals", type=int, default=5)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--mu", type=float, default=0.1, help="FedProx proximal term strength")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    results_path = os.path.join(OUT_DIR, "results.json")
    results = {}
    if os.path.exists(results_path):
        with open(results_path) as f:
            results = json.load(f)

    config = {
        "hospitals": args.hospitals, "seeds": args.seeds, "rounds": ROUNDS,
        "local_epochs": LOCAL_EPOCHS, "fedprox_mu": args.mu,
    }
    if results.get("_config") != config:
        results = {}  # settings changed: start over
    results["_config"] = config

    for file_path in args.data:
        d = prepare(file_path)
        name = d["name"]
        results.setdefault(name, {})
        for setting, alpha in SETTINGS.items():
            if setting in results[name]:
                print(f"{name} | {setting} | already done, skipping", flush=True)
                continue
            parts = partition_all(d["y_train"], args.hospitals, alpha)
            runs = {m: [] for m in METHODS}
            for seed in range(1, args.seeds + 1):
                runs["Local only"].append(run_local_only(d, parts, seed))
                runs["FedAvg"].append(run_federated(d, parts, seed))
                runs["FedProx"].append(run_federated(d, parts, seed, proximal_mu=args.mu))
                runs["Centralized"].append(run_centralized(d, seed))
            results[name][setting] = {
                method: {
                    metric: {
                        "mean": round(float(np.mean([r[metric] for r in runs[method]])), 4),
                        "std": round(float(np.std([r[metric] for r in runs[method]])), 4),
                    }
                    for metric in METRICS
                }
                for method in METHODS
            }
            row = ", ".join(
                f"{m} {results[name][setting][m]['auc']['mean']:.3f}" for m in METHODS
            )
            print(f"{name} | {setting} | AUC: {row}", flush=True)
            # save after every setting so an interrupted run can resume
            with open(results_path, "w") as f:
                json.dump(results, f, indent=2)
    plot({k: v for k, v in results.items() if not k.startswith("_")},
         os.path.join(OUT_DIR, "comparison.png"))
    print(f"Saved {results_path} and {OUT_DIR}/comparison.png")


if __name__ == "__main__":
    main()
