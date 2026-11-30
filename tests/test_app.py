import io

import pytest

import app as privamed

SICK_PATIENT = {
    "diagnosis_type": "diabetes", "pregnancies": 6, "glucose": 148, "blood_pressure": 72,
    "skin_thickness": 35, "insulin": 0, "bmi": 33.6, "diabetes_pedigree": 0.627, "age": 50,
}


@pytest.fixture
def client():
    privamed.app.config["TESTING"] = True
    return privamed.app.test_client()


def test_pages_load(client):
    for path in ("/", "/dashboard", "/predict"):
        assert client.get(path).status_code == 200


def test_prediction_returns_risk_and_explanation(client):
    res = client.post("/predict_result", data=SICK_PATIENT).get_json()
    assert res["risk"] in ("High Risk", "Low Risk")
    assert 0 <= res["probability"] <= 100
    explanation = res["explanation"]
    total = sum(c["contribution"] for c in explanation["contributions"])
    assert total == pytest.approx(explanation["score"] - explanation["baseline_score"], abs=0.5)


def test_sick_patient_scores_higher_than_healthy_patient(client):
    healthy = dict(SICK_PATIENT, pregnancies=1, glucose=85, skin_thickness=29, bmi=26.6,
                   diabetes_pedigree=0.351, age=31)
    sick = client.post("/predict_result", data=SICK_PATIENT).get_json()["probability"]
    well = client.post("/predict_result", data=healthy).get_json()["probability"]
    assert sick > well


def test_prediction_rejects_bad_input(client):
    assert client.post("/predict_result", data=dict(SICK_PATIENT, glucose="abc")).status_code == 400
    assert client.post("/predict_result", data={"diagnosis_type": "x"}).status_code == 400


@pytest.mark.parametrize("form", [
    {"hospitals": "7"},
    {"alpha": "0.5"},
    {"epsilon": "5"},
    {"strategy": "fedsgd"},
    {"epsilon": "3", "strategy": "fedprox"},
])
def test_training_rejects_invalid_settings(client, form):
    res = client.post("/start_training", data=form)
    assert res.status_code == 400
    assert res.get_json()["status"] == "error"


def test_training_rejects_non_csv_upload(client):
    res = client.post(
        "/start_training",
        data={"file": (io.BytesIO(b"hello"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 400


def test_status_shape(client):
    status = client.get("/status").get_json()
    for key in ("running", "finished", "error", "setup", "rounds"):
        assert key in status


def test_empty_fields_are_missing_not_zero(client):
    partial = {"diagnosis_type": "diabetes", "glucose": 148, "bmi": 33.6, "age": 50, "pregnancies": 6}
    res = client.post("/predict_result", data=partial).get_json()
    missing = [c for c in res["explanation"]["contributions"] if c["value"] is None]
    assert {c["feature"] for c in missing} == {"Blood pressure", "Skin thickness", "Insulin", "Diabetes pedigree"}
    assert all(abs(c["contribution"]) < 0.5 for c in missing)
