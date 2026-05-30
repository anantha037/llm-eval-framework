import pytest

def test_read_root(api_client):
    response = api_client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

def test_get_models(api_client):
    response = api_client.get("/models")
    assert response.status_code == 200
    data = response.json()
    assert "models" in data
    assert len(data["models"]) == 3

def test_get_questions(api_client):
    response = api_client.get("/questions")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert len(data) == 25

def test_get_results(api_client):
    response = api_client.get("/results")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)

def test_get_runs(api_client):
    response = api_client.get("/runs")
    assert response.status_code == 200
    data = response.json()
    assert "run_ids" in data
    assert isinstance(data["run_ids"], list)

@pytest.mark.slow
def test_post_query(api_client):
    payload = {
        "question": "What is AI?",
        "context": "AI is artificial intelligence.",
        "reference_answer": "AI stands for artificial intelligence."
    }
    response = api_client.post("/query", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert len(data) == 3
    for item in data:
        assert "model" in item
        assert "rouge1_f1" in item
        assert "overall_score" in item
