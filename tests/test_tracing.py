import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tracing.langsmith_tracer import LangSmithTracer
from benchmarks.benchmark_suite import BenchmarkSuite

def main():
    print("\n--- Testing LangSmithTracer Directly ---")
    tracer = LangSmithTracer()
    
    run_id = tracer.start_run(run_name="test-trace-run", metadata={"test": True})
    print(f"Started trace with run ID: {run_id}")
    
    tracer.log_evaluation_result(run_id=run_id, key="overall_score", score=0.85)
    print("Logged evaluation result.")
    
    tracer.end_run(outputs={"status": "test complete"})
    
    runs = tracer.get_project_runs(limit=5)
    print("Recent runs in project:")
    for r in runs:
        print(f" - {r['name']} ({r['id']}): {r['status']}")
        
    print("\n--- Testing BenchmarkSuite Tracing ---")
    suite = BenchmarkSuite(use_tracing=True)
    print("Running pipeline for question q01...")
    suite_run_id = suite.run(question_ids=["q01"])
    print(f"Benchmark run completed with ID: {suite_run_id}")
    print("No tracing errors occurred.")

if __name__ == "__main__":
    main()
