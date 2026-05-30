import pytest
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluators.rouge_evaluator import RougeEvaluator
from evaluators.bertscore_evaluator import BertScoreEvaluator

class TestRougeEvaluator:
    def setup_method(self):
        self.evaluator = RougeEvaluator()

    def test_identical_strings(self):
        result = self.evaluator.evaluate("The quick brown fox", "The quick brown fox")
        assert result["rouge1_f1"] == pytest.approx(1.0)
        assert result["rouge2_f1"] == pytest.approx(1.0)
        assert result["rougeL_f1"] == pytest.approx(1.0)

    def test_completely_different_strings(self):
        result = self.evaluator.evaluate("The quick brown fox", "A lazy dog")
        assert result["rouge1_f1"] == pytest.approx(0.0)

    def test_evaluate_batch_length(self):
        preds = ["Test one", "Test two"]
        refs = ["Test one", "Test two"]
        results = self.evaluator.evaluate_batch(preds, refs)
        assert len(results) == 2

    def test_evaluate_batch_mismatch(self):
        preds = ["Test one", "Test two"]
        refs = ["Test one"]
        with pytest.raises(ValueError):
            self.evaluator.evaluate_batch(preds, refs)

@pytest.mark.slow
class TestBertScoreEvaluator:
    def setup_method(self):
        self.evaluator = BertScoreEvaluator()

    def test_identical_strings(self):
        result = self.evaluator.evaluate("The quick brown fox", "The quick brown fox")
        assert result["bertscore_f1"] >= 0.99

    def test_semantically_similar_strings(self):
        result = self.evaluator.evaluate("The cat sat on the mat", "A cat was sitting on the mat")
        assert result["bertscore_f1"] >= 0.85

    def test_evaluate_batch_length(self):
        preds = ["Test one", "Test two"]
        refs = ["Test one", "Test two"]
        results = self.evaluator.evaluate_batch(preds, refs)
        assert len(results) == 2
