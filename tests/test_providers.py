import pytest
import config

pytestmark = pytest.mark.slow

def test_provider_initialization(groq_provider):
    assert len(groq_provider.clients) == 3

def test_query_single_valid_model(groq_provider, sample_question):
    model = config.GROQ_MODELS[0]
    result = groq_provider.query_single(model, sample_question["question"])
    
    expected_keys = [
        "model", "response", "input_tokens", "output_tokens", 
        "total_tokens", "latency_seconds", "estimated_cost_usd"
    ]
    for key in expected_keys:
        assert key in result
        
    assert result["model"] == model
    assert isinstance(result["response"], str)
    assert len(result["response"]) > 0
    assert isinstance(result["latency_seconds"], float)
    assert result["latency_seconds"] > 0

def test_query_single_invalid_model(groq_provider, sample_question):
    result = groq_provider.query_single("invalid-model", sample_question["question"])
    assert result["model"] == "invalid-model"
    assert result["response"].startswith("ERROR:")

def test_query_all(groq_provider, sample_question):
    results = groq_provider.query_all(sample_question["question"])
    
    assert isinstance(results, list)
    assert len(results) == 3
    
    for r in results:
        assert isinstance(r["response"], str)
        assert len(r["response"]) > 0
        assert isinstance(r["latency_seconds"], float)
        assert r["latency_seconds"] > 0
