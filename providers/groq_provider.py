import time
import os
from typing import List, Dict, Any
from langchain_groq import ChatGroq
import config
from tracing.langsmith_tracer import LangSmithTracer

class GroqProvider:
    def __init__(self, tracer: LangSmithTracer = None):
        self.tracer = None
        if tracer:
            self.set_tracer(tracer)
            
        self.clients = {}
        for model in config.GROQ_MODELS:
            self.clients[model] = ChatGroq(
                model=model,
                temperature=config.TEMPERATURE,
                max_tokens=config.MAX_TOKENS,
                api_key=config.GROQ_API_KEY
            )

    def set_tracer(self, tracer: LangSmithTracer):
        self.tracer = tracer
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_API_KEY"] = config.LANGSMITH_API_KEY
        os.environ["LANGCHAIN_PROJECT"] = config.LANGCHAIN_PROJECT
            
    def query_single(self, model_name: str, prompt: str) -> Dict[str, Any]:
        start_time = time.time()
        try:
            client = self.clients[model_name]
            response = client.invoke(prompt)
            latency = time.time() - start_time
            
            # Extract token usage
            usage = response.usage_metadata or {}
            input_tokens = usage.get("input_tokens", 0)
            output_tokens = usage.get("output_tokens", 0)
            total_tokens = usage.get("total_tokens", 0)
            
            estimated_cost_usd = total_tokens * 0.0000005
            
            return {
                "model": model_name,
                "response": response.content,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
                "latency_seconds": latency,
                "estimated_cost_usd": estimated_cost_usd
            }
        except Exception as e:
            latency = time.time() - start_time
            return {
                "model": model_name,
                "response": f"ERROR: {str(e)}",
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "latency_seconds": latency,
                "estimated_cost_usd": 0.0
            }

    def query_all(self, prompt: str) -> List[Dict[str, Any]]:
        results = []
        for model_name in config.GROQ_MODELS:
            results.append(self.query_single(model_name, prompt))
        return results
