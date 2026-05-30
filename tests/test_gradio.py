import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from providers.groq_provider import GroqProvider
from evaluators.rouge_evaluator import RougeEvaluator
from evaluators.custom_evaluator import CustomEvaluator

def main():
    print("Testing Gradio Dependencies...")
    try:
        provider = GroqProvider()
        rouge = RougeEvaluator()
        custom = CustomEvaluator()
        print("Modules loaded successfully.")
    except Exception as e:
        print(f"Failed to load modules: {e}")
        sys.exit(1)
        
    print("\nTesting Provider Query...")
    responses = provider.query_all("What is a vector database?")
    for r in responses:
        print(f" - {r['model']}: {len(r['response'])} chars")
        
    print("\nTesting Rouge Evaluator...")
    ref = "A vector database stores embeddings for similarity search."
    r_score = rouge.evaluate(responses[0]["response"], ref)
    print(r_score)
    
    print("\nTesting Custom Evaluator...")
    c_score = custom.evaluate("What is a vector database?", ref, responses[0]["response"])
    print(c_score)
    
    print("\nGradio demo ready — run: python demo/gradio_app.py")

if __name__ == "__main__":
    main()
