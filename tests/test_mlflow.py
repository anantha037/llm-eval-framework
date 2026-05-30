import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tracing.mlflow_tracker import MLflowTracker
from benchmarks.benchmark_suite import BenchmarkSuite

def main():
    print("\n--- Testing MLflowTracker Directly ---")
    tracker = MLflowTracker()
    
    run_id = tracker.start_run(run_name="test-mlflow-run", params={"test": True, "models": "3"})
    print(f"Started trace with run ID: {run_id}")
    
    tracker.log_metrics({"rouge1_f1": 0.75, "bertscore_f1": 0.88, "overall_score": 0.82})
    print("Logged evaluation metrics.")
    
    tracker.end_run()
    
    runs = tracker.get_experiment_runs()
    print(f"Recent runs in project, shape: {runs.shape}")
        
    print("\n--- Testing BenchmarkSuite MLflow Tracing ---")
    suite = BenchmarkSuite(use_tracing=True, use_mlflow=True)
    print("Running pipeline for question q01...")
    suite_run_id = suite.run(question_ids=["q01"])
    print(f"Benchmark run completed with ID: {suite_run_id}")
    print("No MLflow tracing errors occurred.")
    
    print("\nMLflow UI command: mlflow ui --port 5000")

if __name__ == "__main__":
    main()
