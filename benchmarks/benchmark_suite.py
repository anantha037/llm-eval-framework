import json
import uuid
import datetime
import pandas as pd
import config

from providers.groq_provider import GroqProvider
from evaluators.rouge_evaluator import RougeEvaluator
from evaluators.bertscore_evaluator import BertScoreEvaluator
from evaluators.ragas_evaluator import RagasEvaluator
from evaluators.custom_evaluator import CustomEvaluator
from database.results_db import ResultsDB
from tracing.langsmith_tracer import LangSmithTracer
from tracing.mlflow_tracker import MLflowTracker

class BenchmarkSuite:
    def __init__(self, use_tracing: bool = True, use_mlflow: bool = True):
        self.tracer = None
        if use_tracing:
            try:
                self.tracer = LangSmithTracer()
            except Exception as e:
                print(f"Failed to initialize LangSmithTracer: {e}")
                
        self.mlflow_tracker = None
        if use_mlflow:
            try:
                self.mlflow_tracker = MLflowTracker()
            except Exception as e:
                print(f"Failed to initialize MLflowTracker: {e}")
                
        self.provider = GroqProvider(tracer=self.tracer)
        self.rouge = RougeEvaluator()
        self.bertscore = BertScoreEvaluator()
        self.ragas = RagasEvaluator()
        self.custom = CustomEvaluator()
        self.db = ResultsDB()
        
        with open(config.BENCHMARK_QUESTIONS_PATH, "r", encoding="utf-8") as f:
            self.questions = json.load(f)

    def run(self, question_ids: list[str] = None) -> str:
        run_id = str(uuid.uuid4())
        
        questions_to_run = self.questions
        if question_ids:
            questions_to_run = [q for q in self.questions if q["id"] in question_ids]
            
        if self.tracer:
            try:
                self.tracer.start_run(
                    run_name=f"benchmark-run-{run_id}", 
                    metadata={"question_count": len(questions_to_run), "models": config.GROQ_MODELS}
                )
            except Exception as e:
                print(f"Tracer start_run failed: {e}")
            
        for q in questions_to_run:
            q_id = q["id"]
            question_text = q["question"]
            category = q["category"]
            reference = q["reference_answer"]
            context = q["context"]
            
            provider_results = self.provider.query_all(question_text)
            
            for provider_res in provider_results:
                model = provider_res["model"]
                response = provider_res["response"]
                
                try:
                    rouge_res = self.rouge.evaluate(response, reference)
                    bert_res = self.bertscore.evaluate(response, reference)
                    ragas_res = self.ragas.evaluate_single(question_text, response, context)
                    custom_res = self.custom.evaluate(question_text, reference, response)
                    
                    row = {
                        "run_id": run_id,
                        "question_id": q_id,
                        "question": question_text,
                        "category": category,
                        "model": model,
                        "response": response,
                        "reference_answer": reference,
                        "latency_seconds": provider_res["latency_seconds"],
                        "input_tokens": provider_res["input_tokens"],
                        "output_tokens": provider_res["output_tokens"],
                        "total_tokens": provider_res["total_tokens"],
                        "estimated_cost_usd": provider_res["estimated_cost_usd"],
                        "rouge1_f1": rouge_res["rouge1_f1"],
                        "rouge2_f1": rouge_res["rouge2_f1"],
                        "rougeL_f1": rouge_res["rougeL_f1"],
                        "bertscore_f1": bert_res["bertscore_f1"],
                        "answer_relevancy": ragas_res["answer_relevancy"],
                        "faithfulness": ragas_res["faithfulness"],
                        "context_precision": ragas_res["context_precision"],
                        "accuracy": custom_res["accuracy"],
                        "completeness": custom_res["completeness"],
                        "clarity": custom_res["clarity"],
                        "overall_score": custom_res["overall_score"],
                        "timestamp": datetime.datetime.utcnow().isoformat()
                    }
                    self.db.insert_result(row)
                    
                    if self.tracer and self.tracer.current_run_id:
                        try:
                            self.tracer.log_evaluation_result(
                                run_id=self.tracer.current_run_id, 
                                key="overall_score", 
                                score=row.get("overall_score", 0.0), 
                                comment=f"{model} | {q_id}"
                            )
                        except Exception as e:
                            print(f"Tracer log_evaluation_result failed: {e}")
                            
                    print(f"[{q_id}] {model} — done")
                except Exception as e:
                    print(f"[{q_id}] {model} — error: {e}")
                    
        if self.tracer:
            try:
                self.tracer.end_run(outputs={"total_rows": len(questions_to_run) * len(config.GROQ_MODELS)})
            except Exception as e:
                print(f"Tracer end_run failed: {e}")
                
        if self.mlflow_tracker:
            try:
                self.mlflow_tracker.start_run(
                    run_name=f"benchmark-{run_id[:8]}", 
                    params={"question_count": len(questions_to_run), "models": str(config.GROQ_MODELS), "run_id": run_id}
                )
                
                summary_df = self.get_summary(run_id)
                self.mlflow_tracker.log_model_comparison(summary_df)
                
                full_results_df = self.db.get_results_by_run(run_id)
                self.mlflow_tracker.log_artifact_dataframe(full_results_df, filename=f"results_{run_id[:8]}")
                
                if not summary_df.empty:
                    agg_metrics = {
                        "mean_rouge1_f1": summary_df["rouge1_f1"].mean(),
                        "mean_bertscore_f1": summary_df["bertscore_f1"].mean(),
                        "mean_overall_score": summary_df["overall_score"].mean()
                    }
                    self.mlflow_tracker.log_metrics(agg_metrics)
                    
                self.mlflow_tracker.end_run()
            except Exception as e:
                print(f"MLflow tracking failed: {e}")
                
        return run_id

    def get_summary(self, run_id: str) -> pd.DataFrame:
        df = self.db.get_results_by_run(run_id)
        if df.empty:
            return df
        
        numeric_cols = df.select_dtypes(include=['number']).columns
        cols_to_mean = [c for c in numeric_cols if c != 'id']
        
        summary = df.groupby('model')[cols_to_mean].mean().reset_index()
        return summary
