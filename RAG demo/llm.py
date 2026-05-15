"""
llm.py — Perplexity API wrapper compatible with LangChain-style invocation.
"""
import os
import requests
from typing import List, Union


class PerplexityLLM:
    def __init__(self, model_name: str = "sonar", api_key: str = None):
        self.model_name = model_name
        self.api_key = api_key or os.environ.get("PERPLEXITY_API_KEY")
        if not self.api_key:
            raise ValueError("Set PERPLEXITY_API_KEY environment variable or pass api_key.")
        self.base_url = "https://api.perplexity.ai/chat/completions"

    def invoke(self, messages: List[Union[str, object]], temperature: float = 0.1, max_tokens: int = 1024) -> str:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "user", "content": m if isinstance(m, str) else m.content}
                for m in messages
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        response = requests.post(self.base_url, headers=headers, json=payload)
        if response.status_code != 200:
            raise Exception(f"API Error {response.status_code}: {response.text}")
        return response.json()["choices"][0]["message"]["content"]
