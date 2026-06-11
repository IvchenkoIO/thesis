# invoice_agent/llm.py
from functools import lru_cache
from langchain_openai import ChatOpenAI
from invoice_agent.config import OPENAI_API_KEY, DEFAULT_MODEL

@lru_cache(maxsize=8)
def get_llm(model: str = DEFAULT_MODEL, temperature: float = 0.0) -> ChatOpenAI:
    return ChatOpenAI(
        model=model,
        temperature=temperature,
        max_retries=2,
        timeout=None,
    )
