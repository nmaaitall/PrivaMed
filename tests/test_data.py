import numpy as np
import pytest

import data


def test_heart_duplicates_are_removed():
    X, y, _, _ = data.load_raw("heart.csv")
    assert len(X) == 302


def test_splits_are_disjoint_and_complete():
    d = data.prepare("diabetes.csv")
    total = len(d["y_train"]) + len(d["y_val"]) + len(d["y_test"])
    assert total == 768
    assert len(d["y_test"]) == round(768 * data.TEST_SIZE)


def test_split_is_deterministic():
    a, b = data.prepare("diabetes.csv"), data.prepare("diabetes.csv")
    np.testing.assert_array_equal(a["X_test"], b["X_test"])


def test_preprocessing_is_fitted_on_train_only():
    d = data.prepare("diabetes.csv")
    # standardized training data has mean ~0; validation/test do not have to
    assert np.allclose(d["X_train"].mean(axis=0), 0, atol=1e-4)


def test_zero_glucose_is_treated_as_missing():
    d = data.prepare("diabetes.csv")
    prep = d["prep"]
    i = prep["feature_names"].index("Glucose")
    row = np.zeros((1, len(prep["feature_names"])))
    transformed = data.transform(row, prep)
    expected = (prep["zero_as_missing_medians"]["Glucose"] - prep["mean"][i]) / prep["std"][i]
    assert transformed[0, i] == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize("alpha", [0.0, 1.0, 0.3])
def test_partition_covers_every_patient_once(alpha):
    y = data.prepare("diabetes.csv")["y_train"]
    parts = data.partition_all(y, 5, alpha)
    joined = np.concatenate(parts)
    assert sorted(joined.tolist()) == list(range(len(y)))
    assert min(len(p) for p in parts) >= data.MIN_PATIENTS_PER_HOSPITAL


def test_non_iid_hospitals_differ_more_than_iid():
    y = data.prepare("diabetes.csv")["y_train"]

    def spread(alpha):
        rates = [y[p].mean() for p in data.partition_all(y, 5, alpha)]
        return max(rates) - min(rates)

    assert spread(0.3) > spread(0.0) + 0.2


def test_validate_csv_rejects_bad_files(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b\n1,2\n")
    assert data.validate_csv(str(bad)) is not None
    assert data.validate_csv("diabetes.csv") is None


def test_deployed_and_run_paths_are_separate():
    assert data.model_path("diabetes") != data.model_path("diabetes", data.RUNS_DIR)
