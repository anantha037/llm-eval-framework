import sys
import os

# Add project root to sys.path so config and providers can be imported
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from providers.groq_provider import GroqProvider

def test_groq_provider():
    provider = GroqProvider()
    prompt = "What is the transformer architecture in one sentence?"
    print(f"Sending prompt to all models: '{prompt}'\n")
    
    results = provider.query_all(prompt)
    for res in results:
        print("---")
        for key, value in res.items():
            print(f"{key}: {value}")
            
if __name__ == "__main__":
    test_groq_provider()
