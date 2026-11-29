"""PrivaMed central server (Flower ServerApp).

Runs FedAvg across the hospitals. After every round the global model is
evaluated on a held-out test set that no hospital trained on, and the best
round (lowest test loss) is saved together with its preprocessing.
"""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord  # noqa: E402
from flwr.serverapp import Grid, ServerApp  # noqa: E402
from flwr.serverapp.strategy import FedAvg  # noqa: E402
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score  # noqa: E402

from data import meta_path, model_path, prepare, write_json_atomic  # noqa: E402
from model import create_model  # noqa: E402

RESULTS_FILE = "training_results.json"

DEFAULTS = {
    "data-path": "diabetes.csv",
    "num-server-rounds": 5,
    "num-hospitals": 5,
    "alpha": 1.0,
    "local-epochs": 5,
    "batch-size": 32,
    "target-epsilon": 0.0,  # 0 = differential privacy off
}


def get_evaluate_fn(cfg):
    d = prepare(cfg["data-path"])
    X_test, y_test = d["X_test"], d["y_test"]
    name = d["name"]
    results_log = []
    best = {"loss": float("inf")}

    def evaluate(server_round: int, arrays: ArrayRecord) -> MetricRecord:
        model = create_model(input_shape=X_test.shape[1])
        model.set_weights(arrays.to_numpy_ndarrays())
        loss, accuracy = model.evaluate(X_test, y_test, verbose=0)

        prob = model.predict(X_test, verbose=0).ravel()
        pred = (prob > 0.5).astype(int)
        metrics = {
            "accuracy": round(float(accuracy), 4),
            "auc": round(float(roc_auc_score(y_test, prob)), 4),
            "recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
            "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, pred, zero_division=0)), 4),
        }

        results_log.append({"round": server_round, "loss": round(float(loss), 4), **metrics})
        write_json_atomic(RESULTS_FILE, results_log)

        # keep the best global model (lowest test loss), skipping the random init
        if server_round > 0 and loss < best["loss"]:
            best["loss"] = loss
            model.save(model_path(name))
            write_json_atomic(
                meta_path(name),
                {
                    "dataset": name,
                    "best_round": server_round,
                    "num_rounds": cfg["num-server-rounds"],
                    "num_hospitals": cfg["num-hospitals"],
                    "alpha": cfg["alpha"],
                    "target_epsilon": cfg["target-epsilon"] or None,
                    "train_size": int(len(d["y_train"])),
                    "test_size": int(len(y_test)),
                    "metrics": {"loss": round(float(loss), 4), **metrics},
                    "preprocessing": d["prep"],
                },
                indent=2,
            )
            print(f"Round {server_round}: new best model saved as {model_path(name)}")

        return MetricRecord({"loss": float(loss), **metrics})

    return evaluate


def run_federation(grid: Grid, cfg: dict) -> None:
    write_json_atomic(RESULTS_FILE, [])

    input_shape = prepare(cfg["data-path"])["X_test"].shape[1]
    initial = ArrayRecord(create_model(input_shape=input_shape).get_weights())
    num_hospitals = int(cfg["num-hospitals"])

    strategy = FedAvg(
        fraction_train=1.0,
        fraction_evaluate=0.0,  # evaluation happens centrally on the held-out test set
        min_train_nodes=num_hospitals,
        min_available_nodes=num_hospitals,
    )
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
