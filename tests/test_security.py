import io
import os
import time

import pytest

import app as privamed

PATIENT = {"diagnosis_type": "diabetes", "glucose": 148, "bmi": 33.6, "age": 50}


@pytest.fixture
def client(monkeypatch):
    # never start a real training run in these tests
    def fake_run_training(file_path, *args):
        if file_path == privamed.UPLOAD_PATH and os.path.exists(file_path):
            os.remove(file_path)
        privamed.training_status.update(running=False, finished=True)
        privamed.training_lock.release()

    monkeypatch.setattr(privamed, "run_training", fake_run_training)
    monkeypatch.setitem(privamed.app.config, "TRAINING_COOLDOWN", 60)
    privamed.last_training_by_client.clear()
    privamed.training_status.update(running=False, finished=False, error=None)
    if privamed.training_lock.locked():
        privamed.training_lock.release()
    return privamed.app.test_client()


def wait_for_run_to_finish():
    for _ in range(50):
        if not privamed.training_lock.locked():
            return
        time.sleep(0.02)


def test_security_headers(client):
    res = client.get("/")
    assert "frame-ancestors" in res.headers["Content-Security-Policy"]
    assert res.headers["X-Content-Type-Options"] == "nosniff"


def test_same_visitor_must_wait_between_runs(client):
    assert client.post("/start_training", data={}).status_code == 200
    wait_for_run_to_finish()
    res = client.post("/start_training", data={})
    assert res.status_code == 429
    assert "wait" in res.get_json()["error"]


def test_only_one_run_at_a_time(client):
    privamed.training_status["running"] = True
    res = client.post("/start_training", data={})
    assert res.status_code == 409


def test_requests_from_other_sites_are_rejected(client):
    headers = {"Origin": "https://evil.example"}
    assert client.post("/start_training", data={}, headers=headers).status_code == 403
    assert client.post("/predict_result", data=PATIENT, headers=headers).status_code == 403


def test_same_site_requests_are_allowed(client):
    res = client.post("/predict_result", data=PATIENT, headers={"Origin": "http://localhost"})
    assert res.status_code == 200


@pytest.mark.parametrize("value", ["inf", "nan", "1e9", "-1e9"])
def test_implausible_values_are_rejected(client, value):
    res = client.post("/predict_result", data=dict(PATIENT, glucose=value))
    assert res.status_code == 400


def test_uploaded_file_is_deleted_after_its_run(client):
    rows = "a,b,target\n" + "\n".join(f"{i},{i % 7},{i % 2}" for i in range(80))
    res = client.post(
        "/start_training",
        data={"file": (io.BytesIO(rows.encode()), "../../etc/passwd.csv")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 200
    wait_for_run_to_finish()
    assert not os.path.exists(privamed.UPLOAD_PATH)


def test_invalid_upload_is_deleted_and_unlocks(client):
    res = client.post(
        "/start_training",
        data={"file": (io.BytesIO(b"a,b\n1,2\n"), "tiny.csv")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 400
    assert not os.path.exists(privamed.UPLOAD_PATH)
    assert not privamed.training_lock.locked()


@pytest.mark.parametrize("line, safe", [
    ("ValueError: Could not give every hospital 10+ patients. Use fewer hospitals or a larger alpha.",
     "Could not give every hospital 10+ patients. Use fewer hospitals or a larger alpha."),
    ('File "/home/user/app/server.py", line 12, in run', None),
    ("KeyError: '/secret/path'", None),
    (None, None),
])
def test_errors_shown_to_visitors_hide_internals(line, safe):
    message = privamed.public_error(line)
    if safe:
        assert message == safe
    else:
        assert "/" not in message and "File" not in message
