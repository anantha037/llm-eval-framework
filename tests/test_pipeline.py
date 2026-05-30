import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from benchmarks.benchmark_suite import BenchmarkSuite

def main():
    print("Initializing Benchmark Suite...")
    suite = BenchmarkSuite()
    print("Running pipeline for questions q01 and q02...")
    run_id = suite.run(question_ids=["q01", "q02"])
    
    print(f"\nRun ID: {run_id}\n")
    
    summary_df = suite.get_summary(run_id)
    print("--- SUMMARY DATAFRAME ---")
    print(summary_df)
    
    all_results_df = suite.db.get_all_results()
    print("\n--- FULL RESULTS DATAFRAME SHAPE ---")
    print(all_results_df.shape)

if __name__ == "__main__":
    main()
