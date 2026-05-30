import math
import config
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings
from ragas.metrics import answer_relevancy, faithfulness, context_precision
from ragas.run_config import RunConfig
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas import evaluate
import datasets

class RagasEvaluator:
    def __init__(self):
        self.llm = LangchainLLMWrapper(ChatGroq(model=config.GROQ_MODELS[0], temperature=0.0))
        
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.ragas_embeddings = LangchainEmbeddingsWrapper(embeddings)
        
        answer_relevancy.embeddings = self.ragas_embeddings
        context_precision.embeddings = self.ragas_embeddings
        
        self.metrics = [answer_relevancy, faithfulness, context_precision]
        for metric in self.metrics:
            metric.llm = self.llm
            metric.init(run_config=RunConfig())

    def evaluate_single(self, question: str, answer: str, context: str) -> dict:
        try:
            data = {
                "question": [question],
                "answer": [answer],
                "contexts": [[context]],
                "ground_truth": [""]
            }
            dataset = datasets.Dataset.from_dict(data)
            result = evaluate(dataset, self.metrics)
            
            def safe_round(val):
                if val is None or math.isnan(val):
                    return 0.0
                return round(float(val), 4)

            return {
                "answer_relevancy": safe_round(result.get("answer_relevancy", 0.0)),
                "faithfulness": safe_round(result.get("faithfulness", 0.0)),
                "context_precision": safe_round(result.get("context_precision", 0.0))
            }
        except Exception as e:
            print(f"RAGAS evaluation failed: {e}")
            return {
                "answer_relevancy": 0.0,
                "faithfulness": 0.0,
                "context_precision": 0.0
            }

    def evaluate_batch(self, questions: list[str], answers: list[str], contexts: list[str]) -> list[dict]:
        if not (len(questions) == len(answers) == len(contexts)):
            raise ValueError("Mismatched list lengths")
        return [self.evaluate_single(q, a, c) for q, a, c in zip(questions, answers, contexts)]
