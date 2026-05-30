import os
import config
from datetime import datetime
import langsmith

class LangSmithTracer:
    def __init__(self):
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_API_KEY"] = config.LANGSMITH_API_KEY
        os.environ["LANGCHAIN_PROJECT"] = config.LANGCHAIN_PROJECT

        self.client = langsmith.Client()
        self.current_run_id = None
        print(f"LangSmith tracing active — project: {config.LANGCHAIN_PROJECT}")

    def start_run(self, run_name: str, metadata: dict = None) -> str:
        import uuid
        try:
            run_id = uuid.uuid4()
            self.client.create_run(
                id=run_id,
                name=run_name,
                run_type="chain",
                inputs=metadata or {}
            )
            self.current_run_id = str(run_id)
            return self.current_run_id
        except Exception as e:
            print(f"LangSmith start_run failed: {e}")
            self.current_run_id = "dummy-run-id"
            return self.current_run_id

    def end_run(self, outputs: dict = None):
        if not self.current_run_id or self.current_run_id == "dummy-run-id":
            return
        try:
            self.client.update_run(
                self.current_run_id,
                outputs=outputs or {},
                end_time=datetime.utcnow()
            )
            print(f"LangSmith run ended: {self.current_run_id}")
        except Exception as e:
            print(f"LangSmith end_run failed: {e}")

    def log_evaluation_result(self, run_id: str, key: str, score: float, comment: str = ""):
        if not run_id or run_id == "dummy-run-id":
            return
        try:
            self.client.create_feedback(
                run_id=run_id,
                key=key,
                score=score,
                comment=comment
            )
        except Exception as e:
            print(f"LangSmith log_evaluation_result failed: {e}")

    def get_project_runs(self, limit: int = 10) -> list[dict]:
        try:
            runs = self.client.list_runs(project_name=config.LANGCHAIN_PROJECT, limit=limit)
            return [
                {
                    "id": str(r.id),
                    "name": r.name,
                    "status": r.status,
                    "start_time": r.start_time,
                    "end_time": r.end_time
                } for r in runs
            ]
        except Exception as e:
            print(f"LangSmith get_project_runs failed: {e}")
            return []
