"""One OpenAI-compatible chat call. Works with Ollama (default), Groq, Gemini, OpenAI."""
import asyncio
import os

import httpx

BASE = os.getenv("VAT_BASE_URL", "http://localhost:11434/v1").rstrip("/")
MODEL = os.getenv("VAT_MODEL", "qwen3.5")
JUDGE_MODEL = os.getenv("VAT_JUDGE_MODEL", MODEL)
# Ollama thinking models take ~50x longer per turn with reasoning on; other providers may reject "none".
EFFORT = os.getenv("VAT_REASONING_EFFORT", "none" if ":11434" in BASE else "")


async def chat(messages, model=MODEL, tools=None, json_mode=False, temperature=0.7) -> dict:
    body = {"model": model, "messages": messages, "temperature": temperature}
    if tools:
        body["tools"] = tools
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    if EFFORT:
        body["reasoning_effort"] = EFFORT
    headers = {"Authorization": f"Bearer {os.getenv('VAT_API_KEY', 'ollama')}"}
    async with httpx.AsyncClient(timeout=300) as c:
        for attempt in range(4):
            r = await c.post(f"{BASE}/chat/completions", json=body, headers=headers)
            if r.status_code not in (429, 500, 502, 503) or attempt == 3:
                break
            await asyncio.sleep(2 ** attempt * 2)  # free tiers rate-limit; back off and retry
        r.raise_for_status()
    m = r.json()["choices"][0]["message"]
    return {k: m[k] for k in ("role", "content", "tool_calls") if m.get(k) is not None}
