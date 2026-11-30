"""PrivaMed central server (Flower ServerApp).

Runs FedAvg or FedProx across the hospitals, or a robust aggregation rule
(median, trimmed mean, Krum) that resists malicious hospitals. After every round the global
model is scored on two sets that no hospital trained on:
- a validation set held by the server, used to pick the best round (highest
  validation AUC) and the decision threshold (Youden's J)
- a test set, used only to report results, never to make choices
After training, a privacy audit runs a membership inference attack on the
final global model and on every hospital's last update (attacks.py).
The best round is saved together with its preprocessing and threshold, in
runs/ by default, or in the project root (the deployed prediction models)
when "output-dir" is "." (simulate.py --deploy).
"""

import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord  # noqa: E402
from flwr.serverapp import Grid, ServerApp  # noqa: E402
from flwr.serverapp.strategy import FedAvg, FedMedian, FedProx, FedTrimmedAvg, Krum  # noqa: E402

from attacks import audit  # noqa: E402
from data import RUNS_DIR, meta_path, model_path, partition_all, prepare, write_json_atomic  # noqa: E402
from model import create_model  # noqa: E402
from robust import TRIM_BETA  # noqa: E402
from training import evaluate  # noqa: E402

RESULTS_FILE = "training_results.json"
AUDIT_FILE = "privacy_audit.json"

DEFAULTS = {
    "data-path": "diabetes.csv",
    "num-server-rounds": 5,
    "num-hospitals": 5,
    "alpha": 1.0,
    "local-epochs": 5,
    "batch-size": 32,
    "target-epsilon": 0.0,  # 0 = differential privacy off
    "strategy": "fedavg",  # "fedavg" or "fedprox"
    "proximal-mu": 0.1,  # FedProx only
    "output-dir": RUNS_DIR,  # "." replaces the deployed prediction models
    "aggregation": "mean",  # "mean", "median", "trimmed" or "krum"
    "malicious-hospitals": 0,  # robustness experiments: number of attacking hospitals
    "attack": "none",  # "none", "label_flip" or "sign_flip"
}


def get_evaluate_fn(cfg):
    d = prepare(cfg["data-path"])
    name = d["name"]
    out = cfg["output-dir"]
    os.makedirs(out, exist_ok=True)
    results_log = []
    best = {"val_auc": -1.0}

    def evaluate_round(server_round: int, arrays: ArrayRecord) -> MetricRecord:
        model = create_model(input_shape=d["X_test"].shape[1])
        model.set_weights(arrays.to_numpy_ndarrays())
        metrics = evaluate(model, d)

        results_log.append({"round": server_round, **metrics})
        write_json_atomic(RESULTS_FILE, results_log)

        # keep the round with the best VALIDATION AUC (the test set is never used to choose)
        if server_round > 0 and metrics["val_auc"] > best["val_auc"]:
            best["val_auc"] = metrics["val_auc"]
            model.save(model_path(name, out))
            write_json_atomic(
                meta_path(name, out),
                {
                    "dataset": name,
                    "best_round": server_round,
                    "num_rounds": cfg["num-server-rounds"],
                    "num_hospitals": cfg["num-hospitals"],
                    "alpha": cfg["alpha"],
                    "strategy": cfg["strategy"],
                    "aggregation": cfg["aggregation"],
                    "malicious_hospitals": int(cfg["malicious-hospitals"]),
                    "attack": cfg["attack"],
                    "proximal_mu": cfg["proximal-mu"] if cfg["strategy"] == "fedprox" else None,
                    "target_epsilon": cfg["target-epsilon"] or None,
                    "train_size": int(len(d["y_train"])),
                    "val_size": int(len(d["y_val"])),
                    "test_size": int(len(d["y_test"])),
                    "threshold": metrics["threshold"],
                    "metrics": metrics,
                    "preprocessing": d["prep"],
                },
                indent=2,
            )
            print(f"Round {server_round}: new best model saved as {model_path(name, out)}")

        return MetricRecord({k: float(v) for k, v in metrics.items()})

    return evaluate_round


def with_update_capture(strategy_cls):
    """Strategy that keeps each hospital's latest update for the privacy audit."""

    class CapturingStrategy(strategy_cls):
        latest_updates = {}

        def aggregate_train(self, server_round, replies):
            replies = list(replies)
            for msg in replies:
                if msg.has_content() and "hospital-id" in msg.content["metrics"]:
                    hospital = int(msg.content["metrics"]["hospital-id"])
                    self.latest_updates[hospital] = msg.content["arrays"].to_numpy_ndarrays()
            return super().aggregate_train(server_round, replies)

    return CapturingStrategy


def run_privacy_audit(cfg, final_arrays, updates):
    d = prepare(cfg["data-path"])
    shape = d["X_test"].shape[1]

    def model_from(weights):
        model = create_model(input_shape=shape)
        model.set_weights(weights)
        return model

    partitions = partition_all(d["y_train"], int(cfg["num-hospitals"]), float(cfg["alpha"]))
    result = audit(
        model_from(final_arrays.to_numpy_ndarrays()),
        {h: model_from(w) for h, w in updates.items()},
        d,
        partitions,
    )
    result["target_epsilon"] = cfg["target-epsilon"] or None
    write_json_atomic(AUDIT_FILE, result, indent=2)

    # attach the audit to the saved model's metadata
    path = meta_path(d["name"], cfg["output-dir"])
    if os.path.exists(path):
        with open(path) as f:
            meta = json.load(f)
        meta["privacy_audit"] = result
        write_json_atomic(path, meta, indent=2)
    print(f"Privacy audit: global attack AUC {result['global']['attack_auc']}, "
          f"hospital updates mean {result.get('hospital_mean_auc')} / max {result.get('hospital_max_auc')}")


def run_federation(grid: Grid, cfg: dict) -> None:
    write_json_atomic(RESULTS_FILE, [])
    write_json_atomic(AUDIT_FILE, {})

    input_shape = prepare(cfg["data-path"])["X_test"].shape[1]
    initial = ArrayRecord(create_model(input_shape=input_shape).get_weights())
    num_hospitals = int(cfg["num-hospitals"])

    common = dict(
        fraction_train=1.0,
        fraction_evaluate=0.0,  # evaluation happens centrally on the server's sets
        min_train_nodes=num_hospitals,
        min_available_nodes=num_hospitals,
    )
    rule = cfg["aggregation"]
    if rule == "median":
        strategy = with_update_capture(FedMedian)(**common)
    elif rule == "trimmed":
        strategy = with_update_capture(FedTrimmedAvg)(beta=TRIM_BETA, **common)
    elif rule == "krum":
        num_malicious = max(1, int(cfg["malicious-hospitals"]))
        strategy = with_update_capture(Krum)(num_malicious_nodes=num_malicious, **common)
    elif cfg["strategy"] == "fedprox":
        strategy = with_update_capture(FedProx)(proximal_mu=float(cfg["proximal-mu"]), **common)
    else:
        strategy = with_update_capture(FedAvg)(**common)
    strategy.latest_updates = {}

    result = strategy.start(
        grid=grid,
        initial_arrays=initial,
        num_rounds=int(cfg["num-server-rounds"]),
        train_config=ConfigRecord({
            "data-path": cfg["data-path"],
            "alpha": float(cfg["alpha"]),
            "local-epochs": int(cfg["local-epochs"]),
            "batch-size": int(cfg["batch-size"]),
            "target-epsilon": float(cfg["target-epsilon"]),
            "num-rounds": int(cfg["num-server-rounds"]),
            "malicious-hospitals": int(cfg["malicious-hospitals"]),
            "attack": str(cfg["attack"]),
        }),
        evaluate_fn=get_evaluate_fn(cfg),
    )
    run_privacy_audit(cfg, result.arrays, strategy.latest_updates)


def make_server_app(overrides=None) -> ServerApp:
    app = ServerApp()

    @app.main()
    def main(grid: Grid, context: Context) -> None:
        cfg = {**DEFAULTS, **dict(context.run_config), **(overrides or {})}
        run_federation(grid, cfg)

    return app


app = make_server_app()
