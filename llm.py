"""
Thin LLM wrapper used by app.py.

Config is read from environment variables (set in .env, copied from .env.example):
    LLM_API_BASE    e.g. https://api.openai.com/v1
    LLM_API_KEY     your API key
    LLM_EMBED_MODEL e.g. text-embedding-3-small
    LLM_CHAT_MODEL  e.g. gpt-4o-mini

Defaults assume an OpenAI-compatible API. For Azure OpenAI, point LLM_API_BASE at
your deployment endpoint. To use Anthropic or a local model, swap the request bodies
in embed() and complete() accordingly.

Headers are built on first call so that a .env loaded after import is picked up.
"""

import os
import requests

API_BASE = os.environ.get("LLM_API_BASE", "https://api.openai.com/v1")
EMBED_MODEL = os.environ.get("LLM_EMBED_MODEL", "text-embedding-3-small")
CHAT_MODEL = os.environ.get("LLM_CHAT_MODEL", "gpt-4o-mini")


def _headers():
    return {
        "Authorization": f"Bearer {os.environ.get('LLM_API_KEY', '')}",
        "Content-Type": "application/json",
    }


def embed(texts):
    """Return a list of embedding vectors, one per input string."""
    resp = requests.post(
        f"{API_BASE}/embeddings",
        headers=_headers(),
        json={"model": EMBED_MODEL, "input": texts},
        timeout=30,
    )
    resp.raise_for_status()
    return [item["embedding"] for item in resp.json()["data"]]


def complete(system, user):
    """Return the model's text reply to a system + user prompt."""
    resp = requests.post(
        f"{API_BASE}/chat/completions",
        headers=_headers(),
        json={
            "model": CHAT_MODEL,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0,
        },
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]
