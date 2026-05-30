import mlflow
import config
import pandas as pd
import os

class MLflowTracker:
    def __init__(self, experiment_name: str = "llm-eval-framework"):
        mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
        mlflow.set_experiment(experiment_name)
        self.experiment_name = experiment_name
        print(f"MLflow tracking active — experiment: {experiment_name}")

    def start_run(self, run_name: str, params: dict = None) -> str:
        mlflow.start_run(run_name=run_name)
        if params:
            mlflow.log_params(params)
        return mlflow.active_run().info.run_id

    def log_metrics(self, metrics: dict, step: int = None):
        float_metrics = {k: float(v) for k, v in metrics.items()}
        mlflow.log_metrics(float_metrics, step=step)

    def log_model_comparison(self, summary_df: pd.DataFrame):
        for _, row in summary_df.iterrows():
            model_name = row['model']
            safe_model_name = model_name.replace("/", "_").replace("-", "_")
            numeric_cols = summary_df.select_dtypes(include=['number']).columns
            for col in numeric_cols:
                if col in row:
                    mlflow.log_metric(f"{safe_model_name}_{col}", float(row[col]))

    def log_artifact_dataframe(self, df: pd.DataFrame, filename: str):
        filepath = f"database/{filename}.csv"
        df.to_csv(filepath, index=False)
        mlflow.log_artifact(filepath)

    def end_run(self):
        mlflow.end_run()
        print("MLflow run ended")

    def get_experiment_runs(self) -> pd.DataFrame:
        experiment = mlflow.get_experiment_by_name(self.experiment_name)
        if not experiment:
            return pd.DataFrame()
        runs_df = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
        return runs_df if not runs_df.empty else pd.DataFrame()
