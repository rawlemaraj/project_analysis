from __future__ import annotations

import os
from typing import Optional

try:
    import requests
except Exception:
    requests = None

try:
    from google import genai
except Exception:
    genai = None

API_URL_OPENAI = "https://api.openai.com/v1/chat/completions"
GOOGLE_GEN_API_BASES = [
    "https://generativelanguage.googleapis.com/v1beta/models",
    "https://generativelanguage.googleapis.com/v1beta2/models",
    "https://generativelanguage.googleapis.com/v1/models",
]


def call_openai_api(api_key: str, prompt: str, model: str, temperature: float, max_tokens: int) -> str:
    if requests is None:
        raise RuntimeError("`requests` is not installed. Install with: pip install requests")
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    resp = requests.post(API_URL_OPENAI, headers=headers, json=payload, timeout=60)
    try:
        data = resp.json()
    except Exception:
        resp.raise_for_status()
    if resp.status_code >= 400:
        err = data.get("error") if isinstance(data, dict) else None
        raise RuntimeError(f"API error {resp.status_code}: {err or resp.text}")
    choices = data.get("choices") or []
    if not choices:
        return ""
    first = choices[0]
    msg = first.get("message") or first.get("text") or {}
    if isinstance(msg, dict):
        return msg.get("content", "")
    return str(msg)


def call_google_gen_api(api_key: str, prompt: str, model: str, temperature: float, max_tokens: int) -> str:
    """Fallback HTTP call to Google's generative language endpoints.

    Tries a few known base paths and method suffixes; intended as a fallback if
    the official `google-genai` client is not available.
    """
    if requests is None:
        raise RuntimeError("`requests` is not installed. Install with: pip install requests")

    payload = {
        "prompt": {"text": prompt},
        "temperature": temperature,
        "maxOutputTokens": max_tokens,
    }

    suffixes = (":generateText", ":generate", ":generateMessage", ":generateContent")
    last_err = None
    data = None
    resp = None
    for base in GOOGLE_GEN_API_BASES:
        for suffix in suffixes:
            url = f"{base}/{model}{suffix}?key={api_key}"
            try:
                resp = requests.post(url, json=payload, timeout=60)
            except Exception as e:
                last_err = e
                resp = None
                continue

            if resp.status_code == 404:
                last_err = RuntimeError(f"404 Not Found for URL: {url}")
                data = None
                resp = None
                continue

            if resp.status_code >= 400:
                try:
                    err_data = resp.json()
                    err = err_data.get("error") if isinstance(err_data, dict) else None
                except Exception:
                    err = None
                raise RuntimeError(f"Google API error {resp.status_code}: {err or resp.text}")

            try:
                data = resp.json()
            except Exception as e:
                last_err = e
                data = None
                resp = None
                continue

            break
        if resp is not None and data is not None:
            break

    if resp is None or data is None:
        raise RuntimeError(f"Google API request failed: {last_err}")

    candidates = data.get("candidates") or []
    if candidates:
        first = candidates[0]
        for key in ("output", "content", "text", "reply"):
            if isinstance(first, dict) and key in first:
                return first.get(key, "")
        if isinstance(first, dict):
            for v in first.values():
                if isinstance(v, str):
                    return v
        return str(first)

    for top_key in ("output", "result", "content"):
        if top_key in data:
            val = data[top_key]
            if isinstance(val, dict):
                for k in ("content", "text", "output"):
                    if k in val:
                        return val[k]
            if isinstance(val, str):
                return val
            return str(val)

    return ""


def call_llm(provider: str, api_key: Optional[str], prompt: str, model: str = "text-bison-001", temperature: float = 0.7, max_tokens: int = 512) -> str:
    """Unified entrypoint to call the configured LLM provider.

    Returns the assistant reply text or raises on unrecoverable errors.
    """
    if provider == "google":
        if not api_key:
            raise RuntimeError("No Google API key provided")
        # prefer official client
        if genai is not None:
            try:
                client = genai.Client(api_key=api_key)
                resp = client.models.generate_content(model=model, contents=prompt)
                return getattr(resp, "text", None) or getattr(resp, "result", None) or str(resp)
            except Exception:
                # fallback to HTTP
                return call_google_gen_api(api_key=api_key, prompt=prompt, model=model, temperature=temperature, max_tokens=max_tokens)
        else:
            return call_google_gen_api(api_key=api_key, prompt=prompt, model=model, temperature=temperature, max_tokens=max_tokens)
    elif provider == "openai":
        if not api_key:
            raise RuntimeError("No OpenAI API key provided")
        return call_openai_api(api_key=api_key, prompt=prompt, model=model, temperature=temperature, max_tokens=max_tokens)
    else:
        raise RuntimeError(f"Unknown provider: {provider}")
