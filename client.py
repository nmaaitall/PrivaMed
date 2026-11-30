"""PrivaMed hospital node (Flower ClientApp).

Each hospital receives the current global weights, trains on its own local
patients only, and sends back the updated weights. Raw records never leave
the hospital. With differential privacy on, the hospital trains with DP-SGD
so the weights it sends reveal provably little about any single patient.
With FedProx, a proximal term keeps local training close to the global model,
which helps when hospitals see very different patients.
"""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict  # noqa: E402
from flwr.clientapp import ClientApp  # noqa: E402

from data import load_client_data  # noqa: E402
from model import create_model  # noqa: E402
from privacy import dp_train, noise_for_target_epsilon  # noqa: E402
from training import local_train  # noqa: E402

app = ClientApp()


@app.train()
def train(msg: Message, context: Context):
    config = msg.content["config"]
    hospital_id = int(context.node_config["partition-id"])
    num_hospitals = int(context.node_config["num-partitions"])

    x_train, y_train, _, _ = load_client_data(
        config["data-path"], hospital_id, num_hospitals, float(config["alpha"])
    )

    model = create_model(input_shape=x_train.shape[1])
    model.set_weights(msg.content["arrays"].to_numpy_ndarrays())

    target_epsilon = float(config["target-epsilon"])
    if target_epsilon > 0:
        # calibrate noise to this hospital's size so its patients get <= target epsilon
        noise = noise_for_target_epsilon(len(x_train), target_epsilon, int(config["num-rounds"]))
        train_loss = dp_train(
            model, x_train, y_train, noise,
            seed=int(config["server-round"]) * 1000 + hospital_id,
        )
        metrics = {"num-examples": len(x_train), "train_loss": train_loss, "noise_multiplier": noise,
                   "hospital-id": hospital_id}
    else:
        # FedProx sends "proximal-mu" in the config; plain FedAvg does not
        train_loss = local_train(
            model, x_train, y_train,
            epochs=int(config["local-epochs"]),
            batch_size=int(config["batch-size"]),
            proximal_mu=float(config.get("proximal-mu", 0.0)),
            seed=int(config["server-round"]) * 1000 + hospital_id,
        )
        metrics = {"num-examples": len(x_train), "train_loss": train_loss, "hospital-id": hospital_id}

    metrics = MetricRecord(metrics)
    content = RecordDict({"arrays": ArrayRecord(model.get_weights()), "metrics": metrics})
    return Message(content=content, reply_to=msg)
