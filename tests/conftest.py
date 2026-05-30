import pytest
from fastapi.testclient import TestClient
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from database.results_db import ResultsDB
from evaluators.rouge_evaluator import RougeEvaluator
from evaluators.bertscore_evaluator import BertScoreEvaluator
from evaluators.custom_evaluator import CustomEvaluator
from providers.groq_provider import GroqProvider
from api.main import app

@pytest.fixture(scope="session")
def db():
    return ResultsDB()

@pytest.fixture(scope="session")
def rouge_evaluator():
    return RougeEvaluator()

@pytest.fixture(scope="session")
def bert_evaluator():
    return BertScoreEvaluator()

@pytest.fixture(scope="session")
def custom_evaluator():
    return CustomEvaluator()

@pytest.fixture(scope="session")
def groq_provider():
    return GroqProvider()

@pytest.fixture(scope="module")
def sample_question():
    return {
        "question": "What is a transformer model?",
        "reference": "A transformer is a deep learning architecture based on self-attention mechanisms.",
        "context": "Transformers were introduced in the paper Attention Is All You Need. They use self-attention to process sequences in parallel."
    }

@pytest.fixture(scope="session")
def api_client():
    with TestClient(app) as client:
        yield client
