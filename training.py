"""Local training and evaluation shared by the Flower apps and experiments.py.

- local_train: one hospital's local update, plain (FedAvg) or with the FedProx
  proximal term that keeps local weights close to the global model
- choose_threshold: decision threshold picked on the validation set
- evaluate: scores a model on the validation and test sets
"""

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

LEARNING_RATE = 0.001  # same as the Adam default used by model.create_model


def local_train(model, x, y, epochs, batch_size, proximal_mu=0.0, seed=None):
    """Train `model` in place on one hospital's data. Returns the last epoch's mean loss.

    proximal_mu > 0 adds the FedProx term (mu / 2) * ||w - w_global||^2, where
    w_global are the weights the model holds when this function is called.
    """
    if proximal_mu <= 0:
        history = model.fit(x, y, epochs=epochs, batch_size=batch_size, verbose=0)
        return float(history.history["loss"][-1])

    x = np.asarray(x, dtype="float32")
    y = np.asarray(y, dtype="float32").reshape(-1, 1)
    variables = model.trainable_variables
    global_weights = [tf.constant(v.numpy()) for v in variables]
    optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
    bce = tf.keras.losses.BinaryCrossentropy()
    mu = tf.constant(proximal_mu, dtype=tf.float32)

    @tf.function(input_signature=[
        tf.TensorSpec([None, x.shape[1]], tf.float32),
        tf.TensorSpec([None, 1], tf.float32),
    ])
    def step(xb, yb):
        with tf.GradientTape() as tape:
            loss = bce(yb, model(xb, training=True))
            proximal = tf.add_n([
                tf.reduce_sum(tf.square(v - g)) for v, g in zip(variables, global_weights)
            ])
            total = loss + (mu / 2.0) * proximal
        optimizer.apply_gradients(zip(tape.gradient(total, variables), variables))
        return loss

    rng = np.random.default_rng(seed)
    losses = []
    for _ in range(epochs):
        order = rng.permutation(len(x))
        losses = [
            float(step(x[order[i:i + batch_size]], y[order[i:i + batch_size]]))
            for i in range(0, len(x), batch_size)
        ]
    return float(np.mean(losses))


def choose_threshold(y_true, prob):
    """Threshold that maximizes Youden's J (sensitivity + specificity - 1)."""
    if len(np.unique(y_true)) < 2:
        return 0.5
    fpr, tpr, thresholds = roc_curve(y_true, prob)
    best = int(np.argmax(tpr - fpr))
    return float(np.clip(thresholds[best], 0.0, 1.0))


def evaluate(model, d):
    """Validation AUC + threshold, and test metrics at that threshold."""
    val_prob = model.predict(d["X_val"], verbose=0).ravel()
    test_prob = model.predict(d["X_test"], verbose=0).ravel()
    threshold = choose_threshold(d["y_val"], val_prob)
    y_test = d["y_test"]
    pred = (test_prob >= threshold).astype(int)
    test_loss = float(tf.keras.losses.BinaryCrossentropy()(y_test.reshape(-1, 1), test_prob.reshape(-1, 1)))
    return {
        "val_auc": round(float(roc_auc_score(d["y_val"], val_prob)), 4),
        "threshold": round(threshold, 4),
        "loss": round(test_loss, 4),
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "auc": round(float(roc_auc_score(y_test, test_prob)), 4),
        "recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, pred, zero_division=0)), 4),
    }
