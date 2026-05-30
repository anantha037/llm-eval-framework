import json
import config
from langchain_groq import ChatGroq

class CustomEvaluator:
    def __init__(self):
        self.llm = ChatGroq(model=config.GROQ_MODELS[0], temperature=0.0)

    def evaluate(self, question: str, reference: str, prediction: str) -> dict:
        prompt = f"""You are an impartial judge evaluating an AI model's response.
Evaluate the following prediction based on the reference answer to the question.

Question: {question}
Reference: {reference}
Prediction: {prediction}

Score the prediction on three dimensions, each from 0.0 to 1.0:
1. accuracy - how factually correct the answer is compared to the reference
2. completeness - how thoroughly the answer addresses the question
3. clarity - how clearly and concisely the answer is written

Respond with ONLY a JSON object in this exact format with no extra text:
{{"accuracy": 0.0, "completeness": 0.0, "clarity": 0.0}}
"""
        try:
            response = self.llm.invoke(prompt)
            content = response.content.strip()
            
            # Handle possible markdown blocks
            if content.startswith("```json"):
                content = content[7:-3].strip()
            elif content.startswith("```"):
                content = content[3:-3].strip()
                
            scores = json.loads(content)
            accuracy = float(scores.get("accuracy", 0.0))
            completeness = float(scores.get("completeness", 0.0))
            clarity = float(scores.get("clarity", 0.0))
            overall_score = round((accuracy + completeness + clarity) / 3.0, 4)
            
            return {
                "accuracy": round(accuracy, 4),
                "completeness": round(completeness, 4),
                "clarity": round(clarity, 4),
                "overall_score": overall_score
            }
        except Exception as e:
            print(f"Custom evaluation failed: {e}")
            try:
                print(f"Raw response: {response.content}")
            except:
                pass
            return {
                "accuracy": 0.0,
                "completeness": 0.0,
                "clarity": 0.0,
                "overall_score": 0.0
            }

    def evaluate_batch(self, questions: list[str], references: list[str], predictions: list[str]) -> list[dict]:
        if not (len(questions) == len(references) == len(predictions)):
            raise ValueError("Mismatched list lengths")
        return [self.evaluate(q, r, p) for q, r, p in zip(questions, references, predictions)]
