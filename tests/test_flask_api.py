"""Integration tests for the decoupled Flask ML Inference Microservice."""
import pytest
from ml_service.app import app


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_health_endpoint(client):
    res = client.get("/health")
    assert res.status_code == 200
    data = res.get_json()
    assert data["status"] == "ok"
    assert data["tracked_skills"] >= 40
    assert "X-Response-Time-Ms" in res.headers


def test_batch_match_endpoint(client):
    payload = {
        "resume_text": "Python Django Flask REST APIs scikit-learn SQL Git",
        "jobs": [
            {"id": 1, "title": "Python ML Intern", "description": "Python Django Flask REST APIs scikit-learn"},
            {"id": 2, "title": "iOS Developer", "description": "Swift Objective-C Xcode UIKit"},
        ],
    }
    res = client.post("/api/v1/match", json=payload)
    assert res.status_code == 200
    data = res.get_json()
    assert data["results"][0]["job_id"] == 1
    assert data["results"][0]["score"] > data["results"][1]["score"]


def test_validation_error_on_short_resume(client):
    res = client.post("/api/v1/match", json={"resume_text": "short", "jobs": [{"id": 1, "description": "Python"}]})
    assert res.status_code == 400
    assert "error" in res.get_json()
