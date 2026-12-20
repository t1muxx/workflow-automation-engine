import asyncio
import hashlib
import hmac
import json
import random
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urljoin

import httpx

from app.core.url_guard import UnsafeURLError, assert_public_host, check_url_syntax

_RETRYABLE = {408, 425, 429, 500, 502, 503, 504}
_REDIRECT_STATUSES = {301, 302, 303}
_MAX_REDIRECTS = 3
_MAX_BODY_CHARS = 2048


@dataclass(frozen=True, slots=True)
class WebhookAttempt:
    attempt_no: int
    success: bool
    http_status: int | None
    response_body: str | None
    error: str | None
    duration_ms: int


def sign(secret: str, timestamp: str, body: bytes) -> str:
    """HMAC-SHA256 над '<timestamp>.<body>': получатель проверяет подлинность и свежесть."""
    mac = hmac.new(secret.encode("utf-8"), timestamp.encode("utf-8") + b"." + body, hashlib.sha256)
    return f"sha256={mac.hexdigest()}"


class WebhookClient:
    def __init__(
        self,
        timeout: float,
        max_attempts: int,
        backoff_base: float,
        allow_private: bool = False,
        http: httpx.AsyncClient | None = None,
    ) -> None:
        self._max_attempts = max_attempts
        self._backoff_base = backoff_base
        self._allow_private = allow_private
        # follow_redirects=False: каждый редирект проверяем вручную через url_guard
        self._http = http or httpx.AsyncClient(timeout=timeout, follow_redirects=False)

    async def aclose(self) -> None:
        await self._http.aclose()

    async def deliver(
        self,
        url: str,
        payload: dict[str, Any],
        secret: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> list[WebhookAttempt]:
        """Возвращает список всех попыток: сервис пишет по строке в delivery_logs на каждую."""
        if not self._allow_private:
            try:
                await assert_public_host(url)
            except UnsafeURLError as exc:
                return [WebhookAttempt(1, False, None, None, f"blocked: {exc}", 0)]

        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        attempts: list[WebhookAttempt] = []

        for n in range(1, self._max_attempts + 1):
            timestamp = str(int(time.time()))
            request_headers = {
                **(headers or {}),
                "Content-Type": "application/json",
                "X-Webhook-Timestamp": timestamp,
            }
            if secret:
                request_headers["X-Webhook-Signature"] = sign(secret, timestamp, body)

            started = time.perf_counter()
            try:
                resp, redirect_error = await self._send_following_redirects(
                    url, body, request_headers
                )
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                attempt = WebhookAttempt(
                    n, False, None, None, type(exc).__name__, self._ms(started)
                )
                retry = True
            else:
                if redirect_error is not None:
                    attempt = WebhookAttempt(
                        n,
                        False,
                        resp.status_code,
                        None,
                        redirect_error,
                        self._ms(started),
                    )
                    retry = False
                else:
                    ok = 200 <= resp.status_code < 300
                    attempt = WebhookAttempt(
                        n,
                        ok,
                        resp.status_code,
                        resp.text[:_MAX_BODY_CHARS],
                        None if ok else f"HTTP {resp.status_code}",
                        self._ms(started),
                    )
                    retry = resp.status_code in _RETRYABLE
            attempts.append(attempt)

            if attempt.success or not retry or n == self._max_attempts:
                break
            delay = self._backoff_base * (2 ** (n - 1))
            await asyncio.sleep(delay + random.uniform(0, delay * 0.25))

        return attempts

    async def _send_following_redirects(
        self, url: str, body: bytes, headers: dict[str, str]
    ) -> tuple[httpx.Response, str | None]:
        """POST с ручным переходом по 301/302/303 (GET без тела и заголовков подписи)."""
        current_url = url
        resp = await self._http.post(current_url, content=body, headers=headers)

        for hop in range(_MAX_REDIRECTS + 1):
            if resp.status_code not in _REDIRECT_STATUSES:
                return resp, None
            if hop == _MAX_REDIRECTS:
                return resp, "too many redirects"

            location = resp.headers.get("Location")
            if not location:
                return resp, f"HTTP {resp.status_code}: missing Location"

            next_url = urljoin(current_url, location)
            try:
                check_url_syntax(next_url, self._allow_private)
                if not self._allow_private:
                    await assert_public_host(next_url)
            except UnsafeURLError as exc:
                return resp, f"blocked: {exc}"

            current_url = next_url
            resp = await self._http.get(current_url)

        return resp, "too many redirects"

    @staticmethod
    def _ms(started: float) -> int:
        return int((time.perf_counter() - started) * 1000)