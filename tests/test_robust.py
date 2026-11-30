import numpy as np
import pytest

import robust

import app as privamed


def honest_updates(n=4, seed=0):
    rng = np.random.default_rng(seed)
    return [[rng.normal(1.0, 0.05, size=(3, 2)), rng.normal(0.0, 0.05, size=2)] for _ in range(n)]


def test_label_flip_inverts_diagnoses():
    np.testing.assert_array_equal(robust.poison_labels(np.array([0, 1, 1]), "label_flip"), [1, 0, 0])
    np.testing.assert_array_equal(robust.poison_labels(np.array([0, 1]), "none"), [0, 1])


def test_sign_flip_reverses_and_scales_the_update():
    g, w = [np.zeros(2)], [np.ones(2)]
    poisoned = robust.poison_update(g, w, "sign_flip", scale=5)
    np.testing.assert_allclose(poisoned[0], [-5, -5])


@pytest.mark.parametrize("rule", ["median", "trimmed", "krum"])
def test_robust_rules_ignore_one_poisoned_update(rule):
    updates = honest_updates() + [[np.full((3, 2), -50.0), np.full(2, -50.0)]]
    result = robust.aggregate(updates, [100] * 5, rule, num_malicious=1)
    assert np.all(np.abs(result[0] - 1.0) < 0.3)


def test_mean_is_dragged_by_one_poisoned_update():
    updates = honest_updates() + [[np.full((3, 2), -50.0), np.full(2, -50.0)]]
    result = robust.aggregate(updates, [100] * 5, "mean")
    assert np.all(result[0] < -5)


def test_mean_is_weighted_by_hospital_size():
    updates = [[np.array([0.0])], [np.array([1.0])]]
    assert robust.aggregate(updates, [300, 100], "mean")[0][0] == pytest.approx(0.25)


@pytest.mark.parametrize("form", [
    {"threat": "3:sign_flip"},
    {"aggregation": "average"},
    {"aggregation": "median", "strategy": "fedprox"},
    {"aggregation": "krum", "hospitals": "3"},
    {"threat": "2:sign_flip", "hospitals": "3"},
])
def test_dashboard_rejects_invalid_robustness_settings(form):
    res = privamed.app.test_client().post("/start_training", data=form)
    assert res.status_code == 400
