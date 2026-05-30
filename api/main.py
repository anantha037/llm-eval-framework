from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import asyncio
import json

import config
from database.results_db import ResultsDB
from benchmarks.benchmark_suite import BenchmarkSuite
from providers.groq_provider import GroqProvider
from evaluators.rouge_evaluator import RougeEvaluator
from evaluators.bertscore_evaluator import BertScoreEvaluator
from evaluators.custom_evaluator import CustomEvaluator

# Globals for lifespan
db: ResultsDB = None
suite: BenchmarkSuite = None
provider: GroqProvider = None
rouge: RougeEvaluator = None
bertscore: BertScoreEvaluator = None
custom: CustomEvaluator = None
questions_data: list = []

@asynccontextmanager
async def lifespan(app: FastAPI):
    global db, suite, provider, rouge, bertscore, custom, questions_data
    db = ResultsDB()
    suite = BenchmarkSuite() # Defaults to using tracing and mlflow from config
    provider = GroqProvider()
    rouge = RougeEvaluator()
    bertscore = BertScoreEvaluator()
    custom = CustomEvaluator()
    
    with open(config.BENCHMARK_QUESTIONS_PATH, "r", encoding="utf-8") as f:
        questions_data = json.load(f)
        
    yield

app = FastAPI(
    title="LLM Eval Framework API",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class EvaluationRequest(BaseModel):
    question_ids: Optional[List[str]] = None

class SingleQueryRequest(BaseModel):
    question: str
    context: str = ""
    reference_answer: str = ""

class RunSummaryResponse(BaseModel):
    run_id: str
    total_rows: int
    models: List[str]
    mean_overall_score: float

@app.get("/")
async def root():
    """Health check endpoint."""
    return {"status": "ok", "service": "LLM Eval Framework", "version": "1.0.0"}

@app.get("/models")
async def get_models():
    """Return the list of configured Groq models."""
    return {"models": config.GROQ_MODELS}

@app.get("/questions")
async def get_questions():
    """Return all benchmark questions."""
    return questions_data

@app.post("/evaluate", response_model=RunSummaryResponse)
async def evaluate(req: EvaluationRequest):
    """
    Run the BenchmarkSuite. 
    Note: Since the full benchmark is slow, this runs synchronously for now.
    In a production environment, this should be executed via BackgroundTasks or Celery.
    """
    def run_benchmark():
        return suite.run(req.question_ids)
        
    run_id = await asyncio.to_thread(run_benchmark)
    
    summary_df = await asyncio.to_thread(suite.get_summary, run_id)
    if summary_df.empty:
        raise HTTPException(status_code=500, detail="Evaluation produced no results")
        
    full_df = db.get_results_by_run(run_id)
    total_rows = len(full_df)
    
    mean_overall = 0.0
    if "overall_score" in summary_df.columns:
        mean_overall = float(summary_df["overall_score"].mean())
        
    return RunSummaryResponse(
        run_id=run_id,
        total_rows=total_rows,
        models=config.GROQ_MODELS,
        mean_overall_score=mean_overall
    )

@app.get("/results")
async def get_results(model: Optional[str] = Query(None), run_id: Optional[str] = Query(None)):
    """Return all rows from ResultsDB, with optional filtering."""
    if run_id:
        df = db.get_results_by_run(run_id)
        if model and not df.empty:
            df = df[df['model'] == model]
    elif model:
        df = db.get_results_by_model(model)
    else:
        df = db.get_all_results()
        
    if df.empty:
        return []
    return df.to_dict(orient="records")

@app.get("/runs")
async def get_runs():
    """Return all distinct run IDs."""
    run_ids = db.get_run_ids()
    return {"run_ids": run_ids}

@app.get("/runs/{run_id}/summary")
async def get_run_summary(run_id: str):
    """Return the summary DataFrame for a run as a list of dicts."""
    df = await asyncio.to_thread(suite.get_summary, run_id)
    if df.empty:
        raise HTTPException(status_code=404, detail="Run ID not found")
    return df.to_dict(orient="records")

@app.get("/runs/{run_id}/results")
async def get_run_results(run_id: str):
    """Return all rows for a specific run."""
    df = db.get_results_by_run(run_id)
    if df.empty:
        raise HTTPException(status_code=404, detail="Run ID not found")
    return df.to_dict(orient="records")

@app.post("/query")
async def query_models(req: SingleQueryRequest):
    """
    Send a question to all models, then run Rouge, BertScore, and Custom evaluations.
    Does NOT use RAGAS since context may be empty.
    Returns results side-by-side.
    """
    def run_queries_and_evals():
        provider_res = provider.query_all(req.question)
        final_results = []
        for p in provider_res:
            m = p["model"]
            resp = p["response"]
            
            try:
                r_res = rouge.evaluate(resp, req.reference_answer)
                b_res = bertscore.evaluate(resp, req.reference_answer)
                c_res = custom.evaluate(req.question, req.reference_answer, resp)
            except Exception as e:
                r_res = {"rouge1_f1": 0.0, "rouge2_f1": 0.0, "rougeL_f1": 0.0}
                b_res = {"bertscore_f1": 0.0}
                c_res = {"accuracy": 0.0, "completeness": 0.0, "clarity": 0.0, "overall_score": 0.0}
                
            res_dict = {
                "model": m,
                "response": resp,
                "latency_seconds": p.get("latency_seconds", 0.0),
                "total_tokens": p.get("total_tokens", 0)
            }
            res_dict.update(r_res)
            res_dict.update(b_res)
            res_dict.update(c_res)
            final_results.append(res_dict)
            
        return final_results

    results = await asyncio.to_thread(run_queries_and_evals)
    return results
