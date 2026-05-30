# NOTE: First run downloads distilbert-base-uncased (~250MB). Cached after first use.
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bert_score
import config

class BertScoreEvaluator:
    def __init__(self):
        self.model_type = config.BERTSCORE_MODEL

    def evaluate(self, prediction: str, reference: str) -> dict:
        P, R, F1 = bert_score.score(
            cands=[prediction], 
            refs=[reference], 
            lang="en", 
            model_type=self.model_type, 
            verbose=False, 
            device="cpu"
        )
        return {
            "bertscore_precision": round(P.item(), 4),
            "bertscore_recall": round(R.item(), 4),
            "bertscore_f1": round(F1.item(), 4),
        }

    def evaluate_batch(self, predictions: list[str], references: list[str]) -> list[dict]:
        if len(predictions) != len(references):
            raise ValueError("Predictions and references lists must have the same length.")
            
        P, R, F1 = bert_score.score(
            cands=predictions, 
            refs=references, 
            lang="en", 
            model_type=self.model_type, 
            verbose=False, 
            device="cpu"
        )
        
        results = []
        for p, r, f1 in zip(P, R, F1):
            results.append({
                "bertscore_precision": round(p.item(), 4),
                "bertscore_recall": round(r.item(), 4),
                "bertscore_f1": round(f1.item(), 4),
            })
            
        return results
