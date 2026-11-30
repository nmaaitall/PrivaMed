import numpy as np
import pytest

import data
from attacks import audit, membership_attack
from model import create_model
from training import local_train


@pytest.fixture(scope="module")
def heart():
    return data.prepare("heart.csv")


def test_untrained_model_does_not_leak(heart):
    # an untrained model has never seen the members, so the attack must be guessing
    model = create_model(heart["X_train"].shape[1])
    x_non = np.concatenate([heart["X_val"], heart["X_test"]])
    y_non = np.concatenate([heart["y_val"], heart["y_test"]])
    result = membership_attack(model, heart["X_train"], heart["y_train"], x_non, y_non, repeats=10)
    assert 0.4 < result["attack_auc"] < 0.6


def test_overfitted_model_leaks(heart):
    # a model trained for many epochs on 40 patients memorizes them
    idx = np.arange(40)
    model = create_model(heart["X_train"].shape[1])
    local_train(model, heart["X_train"][idx], heart["y_train"][idx], epochs=300, batch_size=8)
    result = membership_attack(
        model, heart["X_train"][idx], heart["y_train"][idx], heart["X_test"], heart["y_test"]
    )
    assert result["attack_auc"] > 0.65
    assert 0 <= result["advantage"] <= 1


def test_audit_reports_every_hospital(heart):
    parts = data.partition_all(heart["y_train"], 3, 0.0)
    shape = heart["X_train"].shape[1]
    locals_ = {k: create_model(shape) for k in range(3)}
    result = audit(create_model(shape), locals_, heart, parts)
    assert [h["hospital"] for h in result["hospitals"]] == [0, 1, 2]
    assert result["hospital_max_auc"] >= result["hospital_mean_auc"]
