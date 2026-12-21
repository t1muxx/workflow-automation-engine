import json

import httpx

from app.core.url_guard import assert_public_host as real_assert_public_host
from app.integrations.webhook import WebhookClient, sign


async def _ingest(client, auth, content):
    return await client.post("/ingest/leads-test", json={"content": content}, headers=auth)


async def test_delivery_success_signed(client, auth, make_workflow, webhook_requests):
    await make_workflow(webhook_url="https://crm.test/hook", webhook_secret="s3cret")
    raw_text = "Request from Ivan regarding website redesign"
    r = await _ingest(client, auth, raw_text)
    assert r.status_code == 201
    item_id = r.json()["item"]["id"]

    assert len(webhook_requests) == 1
    req = webhook_requests[0]
    assert req.headers["Idempotency-Key"] == item_id
    ts = req.headers["X-Webhook-Timestamp"]
    assert req.headers["X-Webhook-Signature"] == sign("s3cret", ts, req.content)
    body = json.loads(req.content)
    assert body["workflow"] == "leads-test"
    assert body["original_text"] == raw_text
    assert set(body["data"]) == {"name", "contact"}

    detail = (await client.get(f"/items/{item_id}", headers=auth)).json()
    assert detail["item"]["status"] == "delivered"
    assert len(detail["deliveries"]) == 1
    assert detail["deliveries"][0]["status"] == "success"


async def test_delivery_failure_then_manual_retry(client, auth, make_workflow, webhook_status):
    webhook_status["code"] = 503
    await make_workflow(webhook_url="https://crm.test/hook")
    r = await _ingest(client, auth, "Заявка от Анны")
    item_id = r.json()["item"]["id"]

    detail = (await client.get(f"/items/{item_id}", headers=auth)).json()
    assert detail["item"]["status"] == "failed"
    assert len(detail["deliveries"]) == 2  # в тестах WEBHOOK max_attempts=2

    webhook_status["code"] = 200
    retry = await client.post(f"/items/{item_id}/retry", headers=auth)
    assert retry.status_code == 202

    detail = (await client.get(f"/items/{item_id}", headers=auth)).json()
    assert detail["item"]["status"] == "delivered"
    assert len(detail["deliveries"]) == 3  # история попыток не затирается


def _allow_test_public_hosts(monkeypatch):
    async def _fake_assert(url: str) -> None:
        if url.startswith(("https://script.google.com/", "https://script.googleusercontent.com/")):
            return
        await real_assert_public_host(url)

    monkeypatch.setattr("app.integrations.webhook.assert_public_host", _fake_assert)


async def test_webhook_follows_302_redirect_with_get(monkeypatch):
    _allow_test_public_hosts(monkeypatch)
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if str(request.url) == "https://script.google.com/macros/s/abc/exec":
            return httpx.Response(302, headers={"Location": "/macros/step2"})
        if str(request.url) == "https://script.google.com/macros/step2":
            return httpx.Response(
                302, headers={"Location": "https://script.googleusercontent.com/macros/echo?k=1"}
            )
        return httpx.Response(200, text="ok")

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler), follow_redirects=False
    ) as http:
        wh = WebhookClient(timeout=5.0, max_attempts=2, backoff_base=0.01, http=http)
        attempts = await wh.deliver(
            "https://script.google.com/macros/s/abc/exec",
            {"item_id": "1"},
            secret="s3cret",
            headers={"Idempotency-Key": "1"},
        )

    assert len(attempts) == 1
    assert attempts[0].success is True
    assert attempts[0].http_status == 200
    assert [r.method for r in seen] == ["POST", "GET", "GET"]
    for get_req in seen[1:]:
        assert get_req.content == b""
        assert "content-type" not in get_req.headers
        assert "x-webhook-signature" not in get_req.headers
        assert "x-webhook-timestamp" not in get_req.headers
        assert "idempotency-key" not in get_req.headers


async def test_webhook_blocks_redirect_to_private_address(monkeypatch):
    _allow_test_public_hosts(monkeypatch)
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(302, headers={"Location": "http://127.0.0.1/internal"})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler), follow_redirects=False
    ) as http:
        wh = WebhookClient(timeout=5.0, max_attempts=2, backoff_base=0.01, http=http)
        attempts = await wh.deliver(
            "https://script.google.com/macros/s/abc/exec", {"item_id": "1"}
        )

    assert len(seen) == 1  # на 127.0.0.1 запрос не уходил
    assert len(attempts) == 1
    assert attempts[0].success is False
    assert attempts[0].error is not None and "blocked" in attempts[0].error


async def test_webhook_fails_after_more_than_3_redirects(monkeypatch):
    _allow_test_public_hosts(monkeypatch)
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            302, headers={"Location": f"https://script.googleusercontent.com/hop-{len(seen)}"}
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler), follow_redirects=False
    ) as http:
        wh = WebhookClient(timeout=5.0, max_attempts=2, backoff_base=0.01, http=http)
        attempts = await wh.deliver(
            "https://script.google.com/macros/s/abc/exec", {"item_id": "1"}
        )

    assert len(seen) == 4  # 1 POST + 3 GET
    assert len(attempts) == 1
    assert attempts[0].success is False
    assert attempts[0].error == "too many redirects"