"""The language model the agent thinks with (moved here from agent.py in step 3.3, now that more
than one file asks it things).

Works with any OpenAI-compatible API. By default it uses a local Ollama model. To switch provider,
set MODEL_BASE_URL, MODEL_API_KEY and MODEL_NAME (for example to OpenRouter, Groq or OpenAI).
"""

import base64
import os

from langchain_openai import ChatOpenAI
from pydantic import SecretStr

MODEL_BASE_URL = os.environ.get("MODEL_BASE_URL", "http://localhost:11434/v1")
MODEL_API_KEY = os.environ.get("MODEL_API_KEY", "ollama")  # Ollama ignores it, but the client needs one
MODEL_NAME = os.environ.get("MODEL_NAME", "qwen3-vl:4b-instruct")
MAX_ANSWER_TOKENS = 1500  # a normal answer is ~100-200 tokens; this stops a model that gets stuck repeating itself


def make_llm(max_tokens: int) -> ChatOpenAI:
    """The model client, limited to `max_tokens` for its answer. A normal answer is short (LLM), but a
    whole cohort of personas is much longer, so personas.py asks for a bigger limit."""
    # The token limit goes in `extra_body` as "max_tokens", because LangChain's own setting is sent
    # under a newer name that Ollama ignores.
    return ChatOpenAI(
        model=MODEL_NAME,
        base_url=MODEL_BASE_URL,
        api_key=SecretStr(MODEL_API_KEY),
        extra_body={"max_tokens": max_tokens},
    )


LLM = make_llm(MAX_ANSWER_TOKENS)


def image_part(png: bytes) -> dict:
    """A screenshot in the form a chat message carries images."""
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64.b64encode(png).decode('ascii')}"}}
