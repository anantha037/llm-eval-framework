import os
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# Variables read from environment
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
LANGSMITH_API_KEY = os.environ.get("LANGSMITH_API_KEY")
LANGCHAIN_TRACING_V2 = os.environ.get("LANGCHAIN_TRACING_V2", "true")
LANGCHAIN_PROJECT = os.environ.get("LANGCHAIN_PROJECT", "llm-eval-framework")
MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "mlruns")

# Hardcoded constants
SQLITE_DB_PATH = "database/results.db"
GROQ_MODELS = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "qwen/qwen3-32b"]
BENCHMARK_QUESTIONS_PATH = "benchmarks/questions.json"
BERTSCORE_MODEL = "distilbert-base-uncased"
MAX_TOKENS = 1024
TEMPERATURE = 0.0
