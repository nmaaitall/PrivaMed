"""PrivaMed hospital node (Flower ClientApp).

Each hospital receives the current global weights, trains on its own local
patients only, and sends back the updated weights. Raw records never leave
the hospital.
"""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict  # noqa: E402
from flwr.clientapp import ClientApp  # noqa: E402

from data import load_client_data  # noqa: E402
from model import create_model  # noqa: E402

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
    history = model.fit(
        x_train,
        y_train,
        epochs=int(config["local-epochs"]),
        batch_size=int(config["batch-size"]),
        verbose=0,
    )

    metrics = MetricRecord({
        "num-examples": len(x_train),
        "train_loss": float(history.history["loss"][-1]),
        "train_accuracy": float(history.history["accuracy"][-1]),
    })
    content = RecordDict({"arrays": ArrayRecord(model.get_weights()), "metrics": metrics})
    return Message(content=content, reply_to=msg)
