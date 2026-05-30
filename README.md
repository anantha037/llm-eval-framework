# LLM Observability & Evaluation Framework
![Python 3.10](https://img.shields.io/badge/Python-3.10-blue.svg) ![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=flat&logo=fastapi) ![LangSmith](https://img.shields.io/badge/LangSmith-000000?style=flat) ![MLflow](https://img.shields.io/badge/MLflow-0194E2?style=flat&logo=mlflow) ![Groq](https://img.shields.io/badge/Groq-f55036?style=flat) ![Docker](https://img.shields.io/badge/Docker-2496ED?style=flat&logo=docker) ![Tests](https://github.com/anantha037/llm-eval-framework/actions/workflows/test.yml/badge.svg)

A production-grade LLM evaluation and observability framework designed to systematically measure, trace, and compare the performance of top-tier Open Source models (LLaMA 3.3, LLaMA 3.1, Qwen3) running on Groq. By standardizing automated evaluation metrics—ranging from ROUGE and BERTScore to RAGAS and LLM-as-a-judge pipelines—this framework solves the critical problem of LLM regression and hallucination detection. It provides engineering teams with the tooling needed to guarantee AI quality before, during, and after deployment.

## Features

- **Multi-model benchmarking**: Seamlessly compare LLaMA 3.3 70B, LLaMA 3.1 8B, and Qwen3 32B via high-throughput Groq inference.
- **5 Evaluation Metrics**: Quantify response quality using ROUGE-1/2/L, BERTScore, RAGAS (answer relevancy, faithfulness, context precision), and a Custom LLM-as-judge (accuracy, completeness, clarity).
- **Full LangSmith Observability**: Every single LLM invocation is fully traced with exact latency, token counts, and cost estimates.
- **MLflow Experiment Tracking**: Aggregates metric performance natively per-run and securely exports artifacts.
- **Interactive Plotly Dash Dashboard**: A real-time telemetry center with a radar chart, metric trends, latency histograms, and a token-to-quality scatter plot.
- **Gradio Live Demo**: Interactively type any question to test all 3 models side-by-side with localized scores.
- **FastAPI REST Layer**: A robust API layer featuring 9 fully-tested endpoints handling benchmarking pipelines and queries.
- **SQLite Persistence**: Zero-configuration, zero-dependency database setup for storing all runs.
- **Full Pytest Suite**: Complete unit and integration test coverage with configurable slow/fast markers.
- **Docker Support**: Containerized architecture ready for deployment.

## Architecture

```text
Questions JSON → BenchmarkSuite → GroqProvider → [LLaMA 3.3 | LLaMA 3.1 | Qwen3]
                      ↓                                        ↓
                  Evaluators                            LangSmith Traces
          [ROUGE | BERTScore | RAGAS | Custom]
                      ↓
                  ResultsDB (SQLite)
                      ↓
          ┌───────────┬───────────┐
        FastAPI    Dash UI    MLflow
          ↓
       Gradio Demo
```

## Screenshots

### Evaluation Dashboard (Plotly Dash)
![Dashboard](assets/dashboard.png)

### Live Model Comparison (Gradio)
![Gradio Demo](assets/gradio_demo.png)

## Project Structure

```text
llm-eval-framework/
├── api/
│   └── main.py                 # FastAPI application defining all REST endpoints
├── benchmarks/
│   ├── benchmark_suite.py      # Orchestrator running providers and evaluators
│   └── questions.json          # 25 benchmark queries across various technical categories
├── dashboard/
│   └── app.py                  # Plotly Dash frontend for data visualization
├── database/
│   └── results_db.py           # SQLite persistence layer using Pandas and SQLAlchemy
├── demo/
│   └── gradio_app.py           # Gradio live interactive demo for side-by-side model tests
├── evaluators/
│   ├── bertscore_evaluator.py  # BERTScore metric measuring semantic similarity
│   ├── custom_evaluator.py     # LLM-as-a-judge pipeline for subjective scoring
│   ├── ragas_evaluator.py      # RAGAS framework evaluating RAG quality
│   └── rouge_evaluator.py      # ROUGE metric evaluating text overlap
├── providers/
│   └── groq_provider.py        # Centralized async/sync integration to Groq's APIs
├── tests/
│   ├── conftest.py             # Shared pytest fixtures and configurations
│   ├── test_api.py             # Comprehensive test coverage of the FastAPI endpoints
│   ├── test_database.py        # Validates SQLite queries, schemas, and inserts
│   ├── test_evaluators.py      # Evaluates evaluation metrics to ensure calculation accuracy
│   └── test_providers.py       # Validates the Groq API provider logic
├── tracing/
│   ├── langsmith_tracer.py     # Traces individual LLM completions to LangSmith
│   └── mlflow_tracker.py       # Logs overall experiment parameters and metrics to MLflow
├── .dockerignore               # Defines paths Docker should skip
├── .env                        # Local environment file holding private API credentials
├── config.py                   # Central repository mapping models and configuration values
├── Dockerfile                  # Multi-port container image definition
├── pytest.ini                  # Configures Pytest markers and execution patterns
└── requirements.txt            # All required Python dependencies
```

## Setup

**Prerequisites:**
- Python 3.10+
- Groq API Key (Free tier at [console.groq.com](https://console.groq.com/))
- LangSmith API Key (Free tier at [smith.langchain.com](https://smith.langchain.com/), select US Region)

**Step-by-step Execution (Windows CMD Compatible):**

1. **Clone the repository**
2. **Create the virtual environment**:
   ```cmd
   python -m venv venv
   venv\Scripts\activate
   ```
3. **Install dependencies**:
   ```cmd
   pip install -r requirements.txt
   ```
4. **Configure your environment**: Open the `.env` file and insert your respective keys:
   ```env
   GROQ_API_KEY=your_groq_key_here
   LANGSMITH_API_KEY=your_langsmith_key_here
   ```
5. **Start FastAPI**:
   ```cmd
   uvicorn api.main:app --host 0.0.0.0 --port 8000
   ```
6. **Start the Dashboard**:
   ```cmd
   python dashboard/app.py
   ```
7. **Start the Live Demo**:
   ```cmd
   python demo/gradio_app.py
   ```

## API Reference

| Method | Path | Description | Example Response Shape |
|--------|------|-------------|------------------------|
| GET | `/` | Health check endpoint | `{"status": "ok", "version": "1.0.0"}` |
| GET | `/models` | Returns available Groq models | `{"models": ["llama...", "qwen..."]}` |
| GET | `/questions` | Returns all 25 benchmark JSON questions | `[{"question": "...", "category": "..."}]` |
| POST | `/evaluate` | Triggers a live suite benchmark (very slow) | `{"run_id": "uuid", "mean_overall_score": 0.92}` |
| GET | `/results` | Returns raw database run outputs | `[{"model": "llama", "rouge1_f1": 0.81}]` |
| GET | `/runs` | Gets distinct execution runs | `{"run_ids": ["uuid-1", "uuid-2"]}` |
| GET | `/runs/{id}/summary`| Gets a grouped summary of a specific run | `[{"model": "qwen", "overall_score": 0.88}]` |
| GET | `/runs/{id}/results`| Returns specific outputs from one run ID | `[{"latency_seconds": 1.2, "response": "..."}]` |
| POST | `/query` | Interactive 3-model side-by-side run | `[{"model": "llama", "rouge1_f1": 0.8, "overall_score": 0.9}]` |

## Running Evaluations

- **Full Benchmark via API**: Make a `POST /evaluate` call with an empty body to execute all 25 questions against all three models.
- **Specific Questions**: Pass a payload `{"question_ids": ["q1", "q2"]}` to run targeted evaluations.
- **Viewing Results**: Navigate to the Plotly Dash instance at `http://localhost:8050` and select your `run_id` from the top dropdown to see the radar graphs immediately update.
- **MLflow Tracking**: Launch the tracking server by running `mlflow ui` from the project root and heading to `http://localhost:5000` to review aggregated metrics.

## Testing

The testing suite relies on Pytest and splits computationally expensive live-API calls from standard unit tests using markers.

- **Fast tests**: Executes unit validations and schema verifications within seconds.
  ```cmd
  pytest -m "not slow" -v
  ```
- **Slow tests**: Performs live API evaluations *(Note: running the full suite heavily impacts the Groq free-tier daily token quota limit!)*.
  ```cmd
  pytest -m "slow" -v
  ```
- **Coverage**: Evaluates test coverage limits spanning the entire domain footprint.
  ```cmd
  pytest --cov=. --cov-report=term-missing -v
  ```

## Docker

Deploying this architecture to the cloud is simplified via multi-port Docker routing.

**Build Command**:
```cmd
docker build -t llm-eval-framework .
```

**Run Command**:
Injecting API keys dynamically limits credential drift in production deployment:
```cmd
docker run -p 8000:8000 -p 8050:8050 -p 7860:7860 -e GROQ_API_KEY="your_key" -e LANGSMITH_API_KEY="your_key" llm-eval-framework
```

**Port Mapping Explained**:
- `8000`: FastAPI Service
- `8050`: Plotly Dash Interface
- `7860`: Gradio Demo App

## Tech Stack

| Tool | Purpose | Why Chosen |
|------|---------|------------|
| **Python 3.10** | Core Runtime | Modern typing compatibility and standard ML ecosystem stability. |
| **FastAPI** | REST Server Layer | Extremely performant, heavily async-compatible, with auto-swagger docs. |
| **Groq API** | Model Inference | Sub-second LPU inferencing providing near-instant pipeline evaluations. |
| **LangSmith** | Trace Observability | Top-tier deep inspection and token/cost analytics natively tied to Langchain. |
| **MLflow** | Experiment Tracking | Standardized scientific methodology log-keeping for run-to-run parameter analysis. |
| **RAGAS** | Pipeline Evaluation | Provides specific reference-aware RAG scoring components. |
| **HuggingFace** | Vector Embeddings | Provides `all-MiniLM-L6-v2` bypassing rate-limited remote OpenAI APIs. |
| **Plotly Dash** | Complex Analytics UI | Offers high-fidelity dynamic grid visualizations without JavaScript setup overhead. |
| **Gradio** | Interaction Interface | Allows non-engineers to type prompt inputs instantly and view parallel model outputs. |
| **SQLAlchemy** | Relational DB Core | Robust ORM connection into SQLite, eliminating container-hosted DB dependencies. |

## Key Metrics Explained

- **ROUGE-1 / ROUGE-2 / ROUGE-L**: Measures precision/recall via lexical overlap. Evaluates exact unigrams, bigrams, and longest sequential continuous subsets (respectively) against a human truth-string.
- **BERTScore**: Extracts embedded token vectors via language models (e.g., DistilBERT (distilbert-base-uncased)) and identifies semantic distance and contextual similarity, rewarding identical meaning rather than identical words.
- **Answer Relevancy**: Verifies that the LLM response is not tangential and successfully targets the direct intent of the user's prompt.
- **Faithfulness**: Validates that all factual claims generated in an LLM output are rigorously grounded in the provided contextual inputs.
- **Context Precision**: Determines whether the provided search-context successfully surfaces the necessary information at the top of the returned results.
- **Accuracy**: (LLM-as-a-judge) Grades factual precision on a rigid rubric scale from 0.0 to 1.0.
- **Completeness**: Evaluates if edge-cases or implicit sub-questions from the original prompt were satisfactorily addressed.
- **Clarity**: Subjectively determines syntax quality, paragraph flow, and legibility of output.
- **Overall Score**: The arithmetic mean of Accuracy, Completeness, and Clarity scores from the LLM-as-judge evaluator. Ranges from 0.0 to 1.0 — higher is better.

## What I Learned

- *Evaluating non-deterministic outputs requires diverse metric arrays.* I quickly discovered that ROUGE overlap fails on highly semantic generative responses; bridging BERTScore with RAGAS effectively closed that false-negative gap.
- *LLM-as-a-judge patterns drastically minimize developer toil.* Prompting an overarching LLaMA-70b model to explicitly grade 8B outputs on targeted rubric criteria gave me extremely reliable proxy measurements in scenarios lacking reference documents.
- *Graceful error trapping is pivotal in remote pipelines.* Dealing with sporadic 429 rate limitations during large benchmark jobs forced me to adopt strict `try/except` encapsulation and `asyncio.to_thread` usage so the greater API loop doesn't crash on single timeouts.
- *Observability transforms a black-box into a measurable engineering system.* Hooking directly into LangSmith taught me how critical token-level cost-tracking and latency waterfalls are when deciding between model deployments.
- *End-to-End systems demonstrate ML maturity.* Combining a REST architecture, telemetry dashboards, SQL persistence, and experiment trackers transitioned my thinking from pure data-science scripting into holistic AI platform engineering.
