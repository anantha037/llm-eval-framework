import pytest
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluators.ragas_evaluator import RagasEvaluator

class TestRougeEvaluator:
    def test_identical_strings(self, rouge_evaluator):
        result = rouge_evaluator.evaluate("The quick brown fox", "The quick brown fox")
        assert result["rouge1_f1"] == pytest.approx(1.0)
        assert result["rouge2_f1"] == pytest.approx(1.0)
        assert result["rougeL_f1"] == pytest.approx(1.0)

    def test_completely_different_strings(self, rouge_evaluator):
        result = rouge_evaluator.evaluate("The quick brown fox", "A lazy dog")
        assert result["rouge1_f1"] == pytest.approx(0.0)

    def test_evaluate_batch_length(self, rouge_evaluator):
        preds = ["Test one", "Test two"]
        refs = ["Test one", "Test two"]
        results = rouge_evaluator.evaluate_batch(preds, refs)
        assert len(results) == 2

    def test_evaluate_batch_mismatch(self, rouge_evaluator):
        preds = ["Test one", "Test two"]
        refs = ["Test one"]
        with pytest.raises(ValueError):
            rouge_evaluator.evaluate_batch(preds, refs)

@pytest.mark.slow
class TestBertScoreEvaluator:
    def test_identical_strings(self, bert_evaluator):
        result = bert_evaluator.evaluate("The quick brown fox", "The quick brown fox")
        assert result["bertscore_f1"] >= 0.99

    def test_semantically_similar_strings(self, bert_evaluator):
        result = bert_evaluator.evaluate("The cat sat on the mat", "A cat was sitting on the mat")
        assert result["bertscore_f1"] >= 0.85

    def test_evaluate_batch_length(self, bert_evaluator):
        preds = ["Test one", "Test two"]
        refs = ["Test one", "Test two"]
        results = bert_evaluator.evaluate_batch(preds, refs)
        assert len(results) == 2

@pytest.mark.slow
class TestCustomEvaluator:
    def test_identical_strings(self, custom_evaluator):
        result = custom_evaluator.evaluate("What is 2+2?", "4", "4")
        assert result["overall_score"] >= 0.8

    def test_wrong_prediction(self, custom_evaluator):
        result = custom_evaluator.evaluate("What is Python?", "A programming language.", "Cooking pasta is fun.")
        assert result["overall_score"] <= 0.5

    def test_evaluate_batch_length(self, custom_evaluator):
        res = custom_evaluator.evaluate_batch(["Q1", "Q2"], ["R1", "R2"], ["P1", "P2"])
        assert len(res) == 2

    def test_evaluate_batch_mismatch(self, custom_evaluator):
        with pytest.raises(ValueError):
            custom_evaluator.evaluate_batch(["Q1"], ["R1"], ["P1", "P2"])

@pytest.mark.slow
class TestRagasEvaluator:
    def setup_method(self):
        self.evaluator = RagasEvaluator()

    def test_evaluate_single_keys(self):
        res = self.evaluator.evaluate_single("What is AI?", "AI is artificial intelligence.", "Artificial Intelligence (AI) is a field.")
        assert "answer_relevancy" in res
        assert "faithfulness" in res
        assert "context_precision" in res

    def test_scores_range(self):
        res = self.evaluator.evaluate_single("What is AI?", "AI is artificial intelligence.", "Artificial Intelligence (AI) is a field.")
        assert 0.0 <= res["answer_relevancy"] <= 1.0
        assert 0.0 <= res["faithfulness"] <= 1.0
        assert 0.0 <= res["context_precision"] <= 1.0

    def test_evaluate_batch_mismatch(self):
        with pytest.raises(ValueError):
            self.evaluator.evaluate_batch(["Q1"], ["A1"], ["C1", "C2"])
