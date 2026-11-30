"""Privacy audit: membership inference attacks on PrivaMed models.

A membership inference attack tries to tell whether a given patient was in
a model's training data. Models usually fit their own training patients
better, so a lower loss hints "member" (Yeom et al., 2018).

We measure how well the attack separates members from non-members with ROC
AUC: 0.5 means the attacker is guessing (no measurable leakage), 1.0 means
the attacker knows exactly who was in the training data. We also report the
membership advantage, max(TPR - FPR), which differential privacy bounds.

Threat model: in federated learning the server receives each hospital's
update. Without secure aggregation, a curious server can run this attack on
every hospital's local model, using its own validation and test patients as
known non-members.
"""

import numpy as np
import tensorflow as tf
from sklearn.metrics import roc_auc_score, roc_curve

_bce = tf.keras.losses.BinaryCrossentropy(reduction="none")


def per_patient_loss(model, x, y):
    y = np.asarray(y, dtype="float32").reshape(-1, 1)
    return _bce(y, model(np.asarray(x, dtype="float32"), training=False)).numpy().ravel()


def membership_attack(model, x_members, y_members, x_nonmembers, y_nonmembers, repeats=5, seed=0):
    """Loss-threshold attack on balanced member / non-member samples.

    Returns the mean attack AUC and membership advantage over `repeats` random
    balanced draws (so a small hospital is compared with as many non-members).
    """
    loss_m = per_patient_loss(model, x_members, y_members)
    loss_n = per_patient_loss(model, x_nonmembers, y_nonmembers)
    k = min(len(loss_m), len(loss_n))
    rng = np.random.default_rng(seed)
    aucs, advantages = [], []
    for _ in range(repeats):
        m = rng.choice(loss_m, k, replace=False)
        n = rng.choice(loss_n, k, replace=False)
        scores = -np.concatenate([m, n])  # lower loss = more likely a member
        labels = np.concatenate([np.ones(k), np.zeros(k)])
        aucs.append(roc_auc_score(labels, scores))
        fpr, tpr, _ = roc_curve(labels, scores)
        advantages.append(float(np.max(tpr - fpr)))
    return {
        "attack_auc": round(float(np.mean(aucs)), 4),
        "advantage": round(float(np.mean(advantages)), 4),
        "members": int(k),
    }


def audit(global_model, local_models, d, partitions):
    """Attack the global model and every hospital's local model.

    local_models: {hospital_id: keras model holding that hospital's update}
    partitions:   list of training indices per hospital
    """
    x_non = np.concatenate([d["X_val"], d["X_test"]])
    y_non = np.concatenate([d["y_val"], d["y_test"]])
    result = {
        "global": membership_attack(global_model, d["X_train"], d["y_train"], x_non, y_non),
        "hospitals": [],
    }
    for hospital_id in sorted(local_models):
        idx = partitions[hospital_id]
        attack = membership_attack(
            local_models[hospital_id], d["X_train"][idx], d["y_train"][idx], x_non, y_non,
            seed=hospital_id,
        )
        result["hospitals"].append({"hospital": hospital_id, "patients": int(len(idx)), **attack})
    if result["hospitals"]:
        aucs = [h["attack_auc"] for h in result["hospitals"]]
        result["hospital_mean_auc"] = round(float(np.mean(aucs)), 4)
        result["hospital_max_auc"] = round(float(np.max(aucs)), 4)
    return result
