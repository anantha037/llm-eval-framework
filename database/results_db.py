import os
import pandas as pd
from sqlalchemy import create_engine, MetaData, Table, Column, Integer, String, Float
import config

class ResultsDB:
    def __init__(self):
        os.makedirs(os.path.dirname(config.SQLITE_DB_PATH), exist_ok=True)
        
        self.engine = create_engine(f"sqlite:///{config.SQLITE_DB_PATH}")
        self.metadata = MetaData()
        
        self.evaluation_results = Table(
            "evaluation_results",
            self.metadata,
            Column("id", Integer, primary_key=True, autoincrement=True),
            Column("run_id", String),
            Column("question_id", String),
            Column("question", String),
            Column("category", String),
            Column("model", String),
            Column("response", String),
            Column("reference_answer", String),
            Column("latency_seconds", Float),
            Column("input_tokens", Integer),
            Column("output_tokens", Integer),
            Column("total_tokens", Integer),
            Column("estimated_cost_usd", Float),
            Column("rouge1_f1", Float),
            Column("rouge2_f1", Float),
            Column("rougeL_f1", Float),
            Column("bertscore_f1", Float),
            Column("answer_relevancy", Float),
            Column("faithfulness", Float),
            Column("context_precision", Float),
            Column("accuracy", Float),
            Column("completeness", Float),
            Column("clarity", Float),
            Column("overall_score", Float),
            Column("timestamp", String)
        )
        
        self.metadata.create_all(self.engine)

    def insert_result(self, row: dict):
        with self.engine.begin() as conn:
            conn.execute(self.evaluation_results.insert().values(**row))

    def get_all_results(self) -> pd.DataFrame:
        return pd.read_sql_table("evaluation_results", self.engine)

    def get_results_by_run(self, run_id: str) -> pd.DataFrame:
        query = self.evaluation_results.select().where(self.evaluation_results.c.run_id == run_id)
        return pd.read_sql_query(query, self.engine)

    def get_results_by_model(self, model: str) -> pd.DataFrame:
        query = self.evaluation_results.select().where(self.evaluation_results.c.model == model)
        return pd.read_sql_query(query, self.engine)

    def get_run_ids(self) -> list[str]:
        query = self.evaluation_results.select().with_only_columns(self.evaluation_results.c.run_id).distinct()
        with self.engine.connect() as conn:
            result = conn.execute(query).fetchall()
        run_ids = [row[0] for row in result]
        return sorted(run_ids)
