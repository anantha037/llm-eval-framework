import pytest
from fastapi.testclient import TestClient
from api.main import app

@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c

def test_read_root(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

def test_get_models(client):
    response = client.get("/models")
    assert response.status_code == 200
    data = response.json()
    assert "models" in data
    assert len(data["models"]) == 3

def test_get_questions(client):
    response = client.get("/questions")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert len(data) == 25

def test_get_results(client):
    response = client.get("/results")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)

def test_get_runs(client):
    response = client.get("/runs")
    assert response.status_code == 200
    data = response.json()
    assert "run_ids" in data
    assert isinstance(data["run_ids"], list)

@pytest.mark.slow
def test_post_query(client):
    payload = {
        "question": "What is AI?",
        "context": "AI is artificial intelligence.",
        "reference_answer": "AI stands for artificial intelligence."
    }
    response = client.post("/query", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert len(data) == 3
    for item in data:
        assert "model" in item
        assert "rouge1_f1" in item
        assert "overall_score" in item
