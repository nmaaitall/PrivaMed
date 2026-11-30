"""Run a PrivaMed federated training simulation.

Example:
    python simulate.py --data diabetes.csv --hospitals 5 --alpha 0.3 --rounds 5

--alpha 0    every hospital has the same mix of patients (IID)
--alpha 1.0  hospitals differ moderately (non-IID)
--alpha 0.3  hospitals differ strongly (very non-IID)

--strategy fedprox --mu 0.1   FedProx instead of FedAvg

--deploy     save the best model as the deployed prediction model
             (default: save it under runs/ and leave the deployed model alone)

--epsilon 0  no differential privacy
--epsilon 3  every patient gets a (3, 1e-5) differential privacy guarantee

--malicious 1 --attack sign_flip --aggregation median
             one hospital poisons its updates; the server uses the median
"""

import argparse
import json
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
# PrivaMed is about privacy: do not send usage telemetry to Flower
os.environ["FLWR_TELEMETRY_ENABLED"] = "0"
# simulated hospitals run in separate worker processes and must import our modules
os.environ["PYTHONPATH"] = BASE_DIR + os.pathsep + os.environ.get("PYTHONPATH", "")

from flwr.simulation import run_simulation  # noqa: E402

from client import app as client_app  # noqa: E402
from data import DEPLOYED_DIR, RUNS_DIR, hospital_stats, write_json_atomic  # noqa: E402
from privacy import DELTA, noise_for_target_epsilon  # noqa: E402
from robust import AGGREGATIONS, ATTACKS  # noqa: E402
from server import RESULTS_FILE, make_server_app  # noqa: E402

HOSPITALS_FILE = "hospitals.json"


def main():
    parser = argparse.ArgumentParser(description="PrivaMed federated simulation")
    parser.add_argument("--data", default="diabetes.csv")
    parser.add_argument("--hospitals", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--epsilon", type=float, default=0.0,
                        help="target differential privacy epsilon per patient (0 = off)")
    parser.add_argument("--strategy", choices=["fedavg", "fedprox"], default="fedavg")
    parser.add_argument("--mu", type=float, default=0.1, help="FedProx proximal term strength")
    parser.add_argument("--aggregation", choices=list(AGGREGATIONS), default="mean",
                        help="how the server combines updates (mean = FedAvg)")
    parser.add_argument("--malicious", type=int, default=0, help="number of malicious hospitals")
    parser.add_argument("--attack", choices=list(ATTACKS), default="none",
                        help="what the malicious hospitals do")
    parser.add_argument("--deploy", action="store_true",
                        help="replace the deployed prediction model with this run's best model")
    args = parser.parse_args()

    if not 2 <= args.hospitals <= 10:
        sys.exit("--hospitals must be between 2 and 10")
    if args.epsilon < 0:
        sys.exit("--epsilon must be 0 (off) or positive")
    if args.epsilon > 0 and args.strategy == "fedprox":
        sys.exit("FedProx with differential privacy is not supported yet: use FedAvg with --epsilon")
    if args.aggregation != "mean" and args.strategy == "fedprox":
        sys.exit("FedProx uses mean aggregation: use --strategy fedavg with a robust --aggregation")
    if not 0 <= args.malicious < args.hospitals / 2:
        sys.exit("--malicious must be less than half of the hospitals")
    if (args.malicious > 0) != (args.attack != "none"):
        sys.exit("use --malicious together with --attack (label_flip or sign_flip)")
    if args.aggregation == "krum" and args.hospitals < 2 * max(1, args.malicious) + 3:
        sys.exit("Krum needs at least 2 x malicious + 3 hospitals")
    if args.deploy and args.malicious > 0:
        sys.exit("refusing to deploy a model trained with malicious hospitals")

    data_path = os.path.abspath(args.data)
    hospitals = hospital_stats(data_path, args.hospitals, args.alpha)
    for h in hospitals:
        h["malicious"] = h["hospital"] < args.malicious
    if args.epsilon > 0:
        for h in hospitals:
            h["noise_multiplier"] = round(
                noise_for_target_epsilon(h["patients"], args.epsilon, args.rounds), 3
            )
    write_json_atomic(
        HOSPITALS_FILE,
        {
            "num_hospitals": args.hospitals,
            "alpha": args.alpha,
            "strategy": args.strategy,
            "aggregation": args.aggregation,
            "attack": args.attack if args.malicious else None,
            "target_epsilon": args.epsilon or None,
            "delta": DELTA if args.epsilon > 0 else None,
            "hospitals": hospitals,
        },
    )

    server_app = make_server_app({
        "data-path": data_path,
        "num-server-rounds": args.rounds,
        "num-hospitals": args.hospitals,
        "alpha": args.alpha,
        "local-epochs": args.epochs,
        "target-epsilon": args.epsilon,
        "strategy": args.strategy,
        "proximal-mu": args.mu,
        "aggregation": args.aggregation,
        "malicious-hospitals": args.malicious,
        "attack": args.attack,
        "output-dir": DEPLOYED_DIR if args.deploy else RUNS_DIR,
    })

    run_simulation(
        server_app=server_app,
        client_app=client_app,
        num_supernodes=args.hospitals,
        backend_config={
            "client_resources": {"num_cpus": 1, "num_gpus": 0.0},
            "init_args": {"num_cpus": min(os.cpu_count() or 1, 4), "include_dashboard": False},
        },
    )

    # run_simulation logs failures instead of raising, so check the results
    with open(RESULTS_FILE) as f:
        completed = len(json.load(f))
    if completed < args.rounds + 1:
        sys.exit(f"Training did not finish: {completed - 1}/{args.rounds} rounds completed")
    privacy = f", epsilon <= {args.epsilon}" if args.epsilon > 0 else ""
    print(f"Training finished: {args.strategy}, {args.rounds} rounds with "
          f"{args.hospitals} hospitals{privacy}")
    print("Saved as the deployed prediction model" if args.deploy
          else f"Saved under {RUNS_DIR}/ (deployed prediction model unchanged)")


if __name__ == "__main__":
    main()
