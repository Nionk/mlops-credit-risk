import joblib
import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.api.schemas import PredictResponse
from src.data import RAW_CAT_FEATURES, RAW_NUM_FEATURES
from src.train import build_pipeline
from tests.test_preprocessing import make_sample_df

VALID_PAYLOAD = {
    "person_age": 32,
    "person_income": 75000,
    "person_home_ownership": "MORTGAGE",
    "person_emp_length": 6.0,
    "loan_intent": "EDUCATION",
    "loan_grade": "A",
    "loan_amnt": 8000,
    "loan_int_rate": 7.5,
    "loan_percent_income": 0.11,
    "cb_person_default_on_file": "N",
    "cb_person_cred_hist_length": 8,
}


@pytest.fixture
def client(tmp_path, monkeypatch):
    df = make_sample_df(30)
    raw_cols = RAW_NUM_FEATURES + RAW_CAT_FEATURES
    pipeline = build_pipeline("hgb", "v2", {"max_iter": 10, "min_samples_leaf": 2}, 42)
    pipeline.fit(df[raw_cols], df["loan_status"])

    model_path = tmp_path / "model.joblib"
    joblib.dump(pipeline, model_path)

    monkeypatch.setenv("MODEL_PATH", str(model_path))
    monkeypatch.setenv("MODEL_VERSION", "test-v1")

    with TestClient(app) as test_client:
        yield test_client


def test_health_ok(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_loaded": True,
        "model_version": "test-v1",
    }


def test_predict_ok(client):
    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in (0, 1)
    assert 0.0 <= body["default_probability"] <= 1.0
    assert body["model_version"] == "test-v1"


def test_predict_response_schema_and_stateless(client):
    first = client.post("/predict", json=VALID_PAYLOAD)
    second = client.post("/predict", json=VALID_PAYLOAD)
    assert first.status_code == 200
    assert second.status_code == 200

    parsed = PredictResponse.model_validate(first.json())
    assert parsed.model_version == "test-v1"
    assert first.json() == second.json()


def test_predict_invalid_input(client):
    bad_payload = {
        "person_age": 10,
        "person_income": -500,
        "loan_grade": "Z",
    }
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422
    assert "detail" in response.json()


def test_predict_missing_optional_fields(client):
    payload = {**VALID_PAYLOAD, "person_emp_length": None, "loan_int_rate": None}
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    PredictResponse.model_validate(response.json())
