import pandas as pd
import config
import uuid
import datetime

def test_get_all_results(db):
    df = db.get_all_results()
    assert isinstance(df, pd.DataFrame)
    
def test_results_columns(db):
    df = db.get_all_results()
    if not df.empty:
        expected_cols = ["run_id", "model", "question_id", "overall_score", "rouge1_f1", "bertscore_f1"]
        for col in expected_cols:
            assert col in df.columns

def test_get_run_ids(db):
    run_ids = db.get_run_ids()
    assert isinstance(run_ids, list)

def test_get_results_by_run_nonexistent(db):
    df = db.get_results_by_run("nonexistent-run-id")
    assert isinstance(df, pd.DataFrame)
    assert df.empty

def test_get_results_by_model(db):
    model_name = config.GROQ_MODELS[0]
    df = db.get_results_by_model(model_name)
    assert isinstance(df, pd.DataFrame)
    if not df.empty:
        assert (df["model"] == model_name).all()

def test_insert_result(db):
    run_id = f"test-run-{uuid.uuid4()}"
    row = {
        "run_id": run_id,
        "question_id": "test-q-1",
        "question": "test question",
        "category": "test",
        "model": "test-model",
        "response": "test response",
        "reference_answer": "test reference",
        "latency_seconds": 1.5,
        "input_tokens": 10,
        "output_tokens": 20,
        "total_tokens": 30,
        "estimated_cost_usd": 0.001,
        "rouge1_f1": 0.5,
        "rouge2_f1": 0.4,
        "rougeL_f1": 0.45,
        "bertscore_f1": 0.8,
        "answer_relevancy": 0.9,
        "faithfulness": 0.85,
        "context_precision": 0.95,
        "accuracy": 1.0,
        "completeness": 0.9,
        "clarity": 0.95,
        "overall_score": 0.95,
        "timestamp": datetime.datetime.utcnow().isoformat()
    }
    db.insert_result(row)
    
    df = db.get_results_by_run(run_id)
    assert not df.empty
    assert len(df) == 1
    assert df.iloc[0]["model"] == "test-model"
    assert df.iloc[0]["overall_score"] == 0.95
