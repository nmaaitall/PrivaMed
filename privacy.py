"""Patient-level differential privacy for PrivaMed hospitals (DP-SGD).

When privacy is on, each hospital trains with DP-SGD instead of plain SGD:
1. every step samples a random batch (each patient joins with probability q)
2. the gradient of each patient is computed separately and clipped to a
   maximum norm, so no single patient can move the model too much
3. Gaussian noise is added to the summed gradients before the update

The user picks a target epsilon. Each hospital calibrates its own noise level
from its number of patients, so every patient in every hospital gets an
(epsilon, delta) guarantee for the whole federated training. Epsilon is
computed with Google's dp-accounting library (RDP accountant).
Lower epsilon = stronger privacy.
"""

import math

import numpy as np
import tensorflow as tf
from absl import logging as absl_logging
from dp_accounting import dp_event, rdp

absl_logging.set_verbosity(absl_logging.ERROR)

DELTA = 1e-5
CLIP_NORM = 0.5
LEARNING_RATE = 0.03
DP_LOCAL_EPOCHS = 1
DP_BATCH_SIZE = 16


def steps_per_epoch(num_patients, batch_size):
    return max(1, math.ceil(num_patients / batch_size))


def compute_epsilon(num_patients, batch_size, local_epochs, rounds, noise_multiplier, delta=DELTA):
    """Epsilon a hospital's patients get after the whole federated training."""
    if noise_multiplier <= 0:
        return float("inf")
    q = min(1.0, batch_size / num_patients)
    steps = steps_per_epoch(num_patients, batch_size) * local_epochs * rounds
    accountant = rdp.RdpAccountant()
    event = dp_event.PoissonSampledDpEvent(q, dp_event.GaussianDpEvent(noise_multiplier))
    accountant.compose(event, steps)
    return float(accountant.get_epsilon(delta))


def noise_for_target_epsilon(num_patients, target_epsilon, rounds,
                             batch_size=DP_BATCH_SIZE, local_epochs=DP_LOCAL_EPOCHS):
    """Smallest noise multiplier that keeps this hospital at or below target epsilon."""
    low, high = 0.3, 50.0
    if compute_epsilon(num_patients, batch_size, local_epochs, rounds, high) > target_epsilon:
        raise ValueError(f"Target epsilon {target_epsilon} is unreachable for {num_patients} patients")
    for _ in range(40):
        mid = (low + high) / 2
        if compute_epsilon(num_patients, batch_size, local_epochs, rounds, mid) > target_epsilon:
            low = mid
        else:
            high = mid
    return high


def dp_train(model, x, y, noise_multiplier, local_epochs=DP_LOCAL_EPOCHS,
             batch_size=DP_BATCH_SIZE, clip_norm=CLIP_NORM, seed=None,
             learning_rate=LEARNING_RATE):
    """Train `model` in place with DP-SGD. Returns the mean loss of the last epoch."""
    x = np.asarray(x, dtype="float32")
    y = np.asarray(y, dtype="float32").reshape(-1, 1)
    n = len(x)
    q = min(1.0, batch_size / n)
    expected_batch = q * n
    rng = np.random.default_rng(seed)
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    variables = model.trainable_variables
    bce = tf.keras.losses.BinaryCrossentropy()

    def example_grad(example):
        xi, yi = example
        with tf.GradientTape() as tape:
            loss = bce(yi[None, :], model(xi[None, :], training=True))
        grads = tape.gradient(loss, variables)
        norm = tf.sqrt(tf.add_n([tf.reduce_sum(tf.square(g)) for g in grads]))
        scale = tf.minimum(1.0, clip_norm / (norm + 1e-12))
        return [g * scale for g in grads], loss

    @tf.function(input_signature=[
        tf.TensorSpec([None, x.shape[1]], tf.float32),
        tf.TensorSpec([None, 1], tf.float32),
    ])
    def dp_step(xb, yb):
        clipped, losses = tf.vectorized_map(example_grad, (xb, yb))
        grads = [
            (tf.reduce_sum(g, axis=0) + tf.random.normal(v.shape, stddev=noise_multiplier * clip_norm))
            / expected_batch
            for g, v in zip(clipped, variables)
        ]
        optimizer.apply_gradients(zip(grads, variables))
        return tf.reduce_mean(losses)

    @tf.function
    def noise_only_step():
        grads = [tf.random.normal(v.shape, stddev=noise_multiplier * clip_norm) / expected_batch
                 for v in variables]
        optimizer.apply_gradients(zip(grads, variables))

    last_losses = []
    for _ in range(local_epochs):
        last_losses = []
        for _ in range(steps_per_epoch(n, batch_size)):
            # Poisson sampling: each patient joins this step with probability q
            idx = np.flatnonzero(rng.random(n) < q)
            if len(idx) == 0:
                noise_only_step()
                continue
            last_losses.append(float(dp_step(x[idx], y[idx])))
    return float(np.mean(last_losses)) if last_losses else float("nan")
