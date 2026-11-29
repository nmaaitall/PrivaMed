import sys

import flwr as fl
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from data import meta_path, model_path, prepare, write_json_atomic
from model import create_model

RESULTS_FILE = "training_results.json"

results_log = []


def get_evaluate_fn(file_path, num_rounds, num_clients):
    d = prepare(file_path)
    X_test, y_test = d["X_test"], d["y_test"]
    input_shape = X_test.shape[1]
    name = d["name"]
    best = {"loss": float("inf")}

    def evaluate(server_round, parameters, config):
        model = create_model(input_shape=input_shape)
        model.set_weights(parameters)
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
                    "num_rounds": num_rounds,
                    "num_clients": num_clients,
                    "train_size": int(len(d["y_train"])),
                    "test_size": int(len(y_test)),
                    "metrics": {"loss": round(float(loss), 4), **metrics},
                    "preprocessing": d["prep"],
                },
                indent=2,
            )
            print(f"Round {server_round}: new best model saved as {model_path(name)}")

        return loss, metrics

    return evaluate


def main(file_path="diabetes.csv", num_rounds=5, num_clients=2):
    global results_log
    results_log = []

    write_json_atomic(RESULTS_FILE, [])

    strategy = fl.server.strategy.FedAvg(
        min_fit_clients=num_clients,
        min_evaluate_clients=num_clients,
        min_available_clients=num_clients,
        evaluate_fn=get_evaluate_fn(file_path, num_rounds, num_clients),
    )

    fl.server.start_server(
        server_address="localhost:8080",
        config=fl.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
    )


if __name__ == "__main__":
    file_path = sys.argv[1] if len(sys.argv) > 1 else "diabetes.csv"
    num_rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    num_clients = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    main(file_path, num_rounds, num_clients)
