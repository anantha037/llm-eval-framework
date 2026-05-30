import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from database.results_db import ResultsDB

def main():
    print("Testing Dashboard Dependencies...")
    try:
        from dashboard import app
        print("Dashboard app loaded successfully.")
    except Exception as e:
        print(f"Failed to load dashboard app: {e}")
        sys.exit(1)
        
    print("\nTesting Database Connection...")
    db = ResultsDB()
    df = db.get_all_results()
    
    if df.empty:
        print("Warning: Database is empty. Dashboard will display 'No data available' annotations.")
    else:
        print(f"Database contains records. Results DataFrame shape: {df.shape}")
        
    run_ids = db.get_run_ids()
    print(f"\nAvailable Run IDs: {len(run_ids)}")
    for r in run_ids[:5]:
        print(f" - {r}")
        
    if len(run_ids) > 5:
        print(f" ... and {len(run_ids) - 5} more.")
        
    print("\nDashboard ready — run: python dashboard/app.py")

if __name__ == "__main__":
    main()
