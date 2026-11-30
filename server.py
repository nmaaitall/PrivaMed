"""PrivaMed central server (Flower ServerApp).

Runs FedAvg or FedProx across the hospitals. After every round the global
model is scored on two sets that no hospital trained on:
- a validation set held by the server, used to pick the best round (highest
  validation AUC) and the decision threshold (Youden's J)
- a test set, used only to report results, never to make choices
The best round is saved together with its preprocessing and threshold, in
runs/ by default, or in the project root (the deployed prediction models)
when "output-dir" is "." (simulate.py --deploy).
"""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord  # noqa: E402
from flwr.serverapp import Grid, ServerApp  # noqa: E402
from flwr.serverapp.strategy import FedAvg, FedProx  # noqa: E402

from data import RUNS_DIR, meta_path, model_path, prepare, write_json_atomic  # noqa: E402
from model import create_model  # noqa: E402
from training import evaluate  # noqa: E402

RESULTS_FILE = "training_results.json"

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


def run_federation(grid: Grid, cfg: dict) -> None:
    write_json_atomic(RESULTS_FILE, [])

    input_shape = prepare(cfg["data-path"])["X_test"].shape[1]
    initial = ArrayRecord(create_model(input_shape=input_shape).get_weights())
    num_hospitals = int(cfg["num-hospitals"])

    common = dict(
        fraction_train=1.0,
        fraction_evaluate=0.0,  # evaluation happens centrally on the server's sets
        min_train_nodes=num_hospitals,
        min_available_nodes=num_hospitals,
    )
    if cfg["strategy"] == "fedprox":
        strategy = FedProx(proximal_mu=float(cfg["proximal-mu"]), **common)
    else:
        strategy = FedAvg(**common)

    strategy.start(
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
        }),
        evaluate_fn=get_evaluate_fn(cfg),
    )


def make_server_app(overrides=None) -> ServerApp:
    app = ServerApp()

    @app.main()
    def main(grid: Grid, context: Context) -> None:
        cfg = {**DEFAULTS, **dict(context.run_config), **(overrides or {})}
        run_federation(grid, cfg)

    return app


app = make_server_app()
