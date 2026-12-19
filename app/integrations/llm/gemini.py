import asyncio
import json
import random
import time
from typing import Any

import httpx

from app.integrations.llm.base import (
    LLMInvalidResponseError,
    LLMRequest,
    LLMResponse,
    LLMTransientError,
)

_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"
_TYPE_MAP = {
    "string": "STRING",
    "number": "NUMBER",
    "integer": "INTEGER",
    "boolean": "BOOLEAN",
}
_RETRYABLE = {429, 500, 502, 503, 504}


def _to_gemini_schema(schema: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "OBJECT",
        "properties": {
            name: {
                "type": _TYPE_MAP.get(kind, "STRING") if isinstance(kind, str) else "STRING",
                "nullable": True,
            }
            for name, kind in schema.items()
        },
        "required": list(schema.keys()),
    }


class GeminiClient:
    def __init__(
        self,
        api_key: str,
        default_model: str,
        timeout: float,
        max_retries: int,
        backoff_base: float,
        http: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_key = api_key
        self._default_model = default_model
        self._max_retries = max_retries
        self._backoff_base = backoff_base
        self._http = http or httpx.AsyncClient(timeout=timeout)

    async def aclose(self) -> None:
        await self._http.aclose()

    async def extract(self, request: LLMRequest) -> LLMResponse:
        model = request.model or self._default_model
        payload = {
            "systemInstruction": {"parts": [{"text": request.system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": request.user_content}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseSchema": _to_gemini_schema(request.response_schema),
                "temperature": 0,
            },
        }
        started = time.perf_counter()
        body, attempts = await self._post_with_retry(model, payload)
        latency_ms = int((time.perf_counter() - started) * 1000)

        try:
            text = body["candidates"][0]["content"]["parts"][0]["text"]
            data = json.loads(text)
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise LLMInvalidResponseError("Gemini returned no valid JSON content") from exc
        if not isinstance(data, dict):
            raise LLMInvalidResponseError("Gemini JSON is not an object")

        usage = body.get("usageMetadata", {})
        return LLMResponse(
            data=data,
            provider="gemini",
            model=model,
            prompt_tokens=usage.get("promptTokenCount", 0),
            completion_tokens=usage.get("candidatesTokenCount", 0),
            latency_ms=latency_ms,
            attempts=attempts,
        )

    async def _post_with_retry(self, model: str, payload: dict[str, Any]) -> tuple[dict[str, Any], int]:
        url = f"{_BASE_URL}/{model}:generateContent"
        headers = {"x-goog-api-key": self._api_key}
        last_error = "unknown"

        for attempt in range(1, self._max_retries + 2):
            try:
                resp = await self._http.post(url, json=payload, headers=headers)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = f"{type(exc).__name__}"
            else:
                if resp.status_code == 200:
                    return resp.json(), attempt
                if resp.status_code not in _RETRYABLE:
                    raise LLMInvalidResponseError(f"Gemini HTTP {resp.status_code}: {resp.text[:300]}")
                last_error = f"HTTP {resp.status_code}"
                retry_after = resp.headers.get("Retry-After")
                if retry_after and retry_after.isdigit():
                    await asyncio.sleep(min(int(retry_after), 30))
                    continue

            if attempt <= self._max_retries:
                delay = self._backoff_base * (2 ** (attempt - 1))
                await asyncio.sleep(delay + random.uniform(0, delay * 0.25))

        raise LLMTransientError(f"Gemini unavailable after {self._max_retries + 1} attempts: {last_error}")