from rouge_score import rouge_scorer

class RougeEvaluator:
    def __init__(self):
        self.scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    def evaluate(self, prediction: str, reference: str) -> dict:
        scores = self.scorer.score(reference, prediction)
        
        return {
            "rouge1_precision": round(scores["rouge1"].precision, 4),
            "rouge1_recall": round(scores["rouge1"].recall, 4),
            "rouge1_f1": round(scores["rouge1"].fmeasure, 4),
            "rouge2_precision": round(scores["rouge2"].precision, 4),
            "rouge2_recall": round(scores["rouge2"].recall, 4),
            "rouge2_f1": round(scores["rouge2"].fmeasure, 4),
            "rougeL_precision": round(scores["rougeL"].precision, 4),
            "rougeL_recall": round(scores["rougeL"].recall, 4),
            "rougeL_f1": round(scores["rougeL"].fmeasure, 4),
        }

    def evaluate_batch(self, predictions: list[str], references: list[str]) -> list[dict]:
        if len(predictions) != len(references):
            raise ValueError("Predictions and references lists must have the same length.")
            
        return [self.evaluate(p, r) for p, r in zip(predictions, references)]
