import math

import numpy as np
import pytest

import data
import privacy
from explain import integrated_gradients
from model import create_model
from training import choose_threshold, evaluate, local_train


def test_epsilon_is_infinite_without_noise():
    assert math.isinf(privacy.compute_epsilon(100, 16, 1, 5, 0.0))


def test_more_noise_means_smaller_epsilon():
    eps = [privacy.compute_epsilon(120, 16, 1, 5, s) for s in (0.8, 1.5, 3.0)]
    assert eps[0] > eps[1] > eps[2]


@pytest.mark.parametrize("target", [8.0, 3.0, 1.0])
def test_noise_calibration_meets_target_epsilon(target):
    noise = privacy.noise_for_target_epsilon(120, target, rounds=5)
    eps = privacy.compute_epsilon(120, privacy.DP_BATCH_SIZE, privacy.DP_LOCAL_EPOCHS, 5, noise)
    assert eps <= target
    assert eps > target * 0.95  # not wastefully noisy


def test_smaller_hospitals_need_more_noise():
    assert privacy.noise_for_target_epsilon(30, 3.0, 5) > privacy.noise_for_target_epsilon(200, 3.0, 5)


def test_dp_training_updates_the_model():
    d = data.prepare("diabetes.csv")
    model = create_model(d["X_train"].shape[1])
    before = [w.copy() for w in model.get_weights()]
    privacy.dp_train(model, d["X_train"][:100], d["y_train"][:100], noise_multiplier=1.0, seed=0)
    assert any(not np.allclose(a, b) for a, b in zip(before, model.get_weights()))


def test_fedprox_stays_closer_to_global_weights():
    d = data.prepare("diabetes.csv")
    x, y = d["X_train"][:120], d["y_train"][:120]
    start = create_model(x.shape[1]).get_weights()

    def drift(mu):
        model = create_model(x.shape[1])
        model.set_weights(start)
        local_train(model, x, y, epochs=5, batch_size=16, proximal_mu=mu, seed=0)
        return sum(float(np.sum((a - b) ** 2)) for a, b in zip(model.get_weights(), start))

    assert drift(10.0) < drift(0.0)


def test_threshold_maximizes_youden_j():
    y = np.array([0, 0, 0, 1, 1, 1])
    prob = np.array([0.1, 0.2, 0.3, 0.35, 0.6, 0.9])
    assert choose_threshold(y, prob) == pytest.approx(0.35)


def test_evaluate_reports_all_metrics():
    d = data.prepare("heart.csv")
    metrics = evaluate(create_model(d["X_test"].shape[1]), d)
    for key in ("val_auc", "threshold", "accuracy", "auc", "recall", "precision", "f1"):
        assert key in metrics


def test_integrated_gradients_add_up_to_score_difference():
    model = create_model(8)
    x = np.random.default_rng(0).normal(size=8)
    attributions, score, baseline_score = integrated_gradients(model, x, steps=128)
    assert attributions.sum() == pytest.approx(score - baseline_score, abs=2e-3)
