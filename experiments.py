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

Privacy audit (membership inference attack with and without DP):
    python experiments.py --audit --data diabetes.csv heart.csv --seeds 3

Robustness (malicious hospitals vs aggregation rules):
    python experiments.py --robust --data diabetes.csv heart.csv --seeds 3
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

import privacy  # noqa: E402
import robust  # noqa: E402
from attacks import audit  # noqa: E402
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


AUDIT_EPSILONS = [0.0, 8.0, 3.0, 1.0]  # 0 = no differential privacy


def run_audited_fedavg(d, parts, seed, target_epsilon):
    """FedAvg (optionally with DP-SGD), then attack the final model and last updates."""
    fresh_session()
    tf.random.set_seed(seed)
    shape = d["X_train"].shape[1]
    global_model = create_model(shape)
    sizes = np.array([len(idx) for idx in parts], dtype="float64")
    noise = ([privacy.noise_for_target_epsilon(len(idx), target_epsilon, ROUNDS) for idx in parts]
             if target_epsilon > 0 else None)
    locals_ = {}
    for r in range(ROUNDS):
        global_weights = global_model.get_weights()
        for k, idx in enumerate(parts):
            local = create_model(shape)
            local.set_weights(global_weights)
            x, y = d["X_train"][idx], d["y_train"][idx]
            if noise:
                privacy.dp_train(local, x, y, noise[k], seed=seed * 10000 + r * 100 + k)
            else:
                local_train(local, x, y, LOCAL_EPOCHS, BATCH_SIZE, seed=seed * 10000 + r * 100 + k)
            locals_[k] = local
        global_model.set_weights([
            sum(w * locals_[k].get_weights()[i] for k, w in enumerate(sizes / sizes.sum()))
            for i in range(len(global_weights))
        ])
    attack = audit(global_model, locals_, d, parts)
    return {
        "test_auc": evaluate(global_model, d)["auc"],
        "global_attack_auc": attack["global"]["attack_auc"],
        "hospital_mean_attack_auc": attack["hospital_mean_auc"],
        "hospital_max_attack_auc": attack["hospital_max_auc"],
    }


def run_privacy_audit(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "privacy_audit.json")
    config = {"hospitals": args.hospitals, "seeds": args.seeds, "rounds": ROUNDS, "local_epochs": LOCAL_EPOCHS}
    results = {}
    if os.path.exists(path):
        with open(path) as f:
            results = json.load(f)
    if results.get("_config") != config:
        results = {}
    results["_config"] = config
    for file_path in args.data:
        d = prepare(file_path)
        parts = partition_all(d["y_train"], args.hospitals, 0.0)
        results.setdefault(d["name"], {})
        for eps in AUDIT_EPSILONS:
            key = f"epsilon={eps:g}" if eps else "no DP"
            if key in results[d["name"]]:
                print(f"{d['name']} | {key} | already done, skipping", flush=True)
                continue
            runs = [run_audited_fedavg(d, parts, seed, eps) for seed in range(1, args.seeds + 1)]
            results[d["name"]][key] = {
                m: {"mean": round(float(np.mean([r[m] for r in runs])), 4),
                    "std": round(float(np.std([r[m] for r in runs])), 4)}
                for m in runs[0]
            }
            row = results[d["name"]][key]
            print(f"{d['name']} | {key} | test AUC {row['test_auc']['mean']:.3f} | attack AUC: "
                  f"global {row['global_attack_auc']['mean']:.3f}, "
                  f"hospital mean {row['hospital_mean_attack_auc']['mean']:.3f}, "
                  f"max {row['hospital_max_attack_auc']['mean']:.3f}", flush=True)
            with open(path, "w") as f:
                json.dump(results, f, indent=2)
    print(f"Saved {path}")


# name -> (alpha, malicious hospitals, attack)
ROBUST_SCENARIOS = {
    "no attack": (0.0, 0, "none"),
    "1 label flipping": (0.0, 1, "label_flip"),
    "1 model poisoning": (0.0, 1, "sign_flip"),
    "2 model poisoning": (0.0, 2, "sign_flip"),
    "non-IID α=0.3, no attack": (0.3, 0, "none"),
}


def run_robust_fedavg(d, parts, seed, rule, num_malicious, attack):
    """FedAvg-style training where the first `num_malicious` hospitals attack."""
    fresh_session()
    tf.random.set_seed(seed)
    shape = d["X_train"].shape[1]
    global_model = create_model(shape)
    sizes = [len(idx) for idx in parts]
    # one model per hospital, reused every round (avoids recompiling Keras models)
    hospital_models = [create_model(shape) for _ in parts]
    for r in range(ROUNDS):
        global_weights = global_model.get_weights()
        updates = []
        for k, idx in enumerate(parts):
            bad = k < num_malicious
            local = hospital_models[k]
            local.set_weights(global_weights)
            for var in local.optimizer.variables:  # fresh optimizer state, like a Flower client
                if not var.path.endswith("learning_rate"):
                    var.assign(tf.zeros_like(var))
            y = robust.poison_labels(d["y_train"][idx], attack) if bad else d["y_train"][idx]
            local_train(local, d["X_train"][idx], y, LOCAL_EPOCHS, BATCH_SIZE,
                        seed=seed * 10000 + r * 100 + k)
            weights = local.get_weights()
            updates.append(robust.poison_update(global_weights, weights, attack) if bad else weights)
        global_model.set_weights(robust.aggregate(updates, sizes, rule, num_malicious=max(1, num_malicious)))
    return evaluate(global_model, d)["auc"]


def run_robustness(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "robustness.json")
    config = {"hospitals": args.hospitals, "seeds": args.seeds, "rounds": ROUNDS,
              "local_epochs": LOCAL_EPOCHS, "sign_flip_scale": robust.SIGN_FLIP_SCALE,
              "trim_beta": robust.TRIM_BETA}
    results = {}
    if os.path.exists(path):
        with open(path) as f:
            results = json.load(f)
    if results.get("_config") != config:
        results = {}
    results["_config"] = config
    for file_path in args.data:
        d = prepare(file_path)
        results.setdefault(d["name"], {})
        for scenario, (alpha, num_malicious, attack) in ROBUST_SCENARIOS.items():
            if scenario in results[d["name"]]:
                print(f"{d['name']} | {scenario} | already done, skipping", flush=True)
                continue
            parts = partition_all(d["y_train"], args.hospitals, alpha)
            row = {}
            for rule in robust.AGGREGATIONS:
                aucs = [run_robust_fedavg(d, parts, seed, rule, num_malicious, attack)
                        for seed in range(1, args.seeds + 1)]
                row[rule] = {"mean": round(float(np.mean(aucs)), 4), "std": round(float(np.std(aucs)), 4)}
            results[d["name"]][scenario] = row
            print(f"{d['name']} | {scenario} | test AUC: "
                  + ", ".join(f"{r} {row[r]['mean']:.3f}" for r in robust.AGGREGATIONS), flush=True)
            with open(path, "w") as f:
                json.dump(results, f, indent=2)
    print(f"Saved {path}")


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
    parser.add_argument("--audit", action="store_true",
                        help="run the membership inference privacy audit instead of the comparison")
    parser.add_argument("--robust", action="store_true",
                        help="run the malicious-hospital robustness comparison instead")
    args = parser.parse_args()

    if args.audit:
        run_privacy_audit(args)
        return
    if args.robust:
        run_robustness(args)
        return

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
