import pytest

from app.integrations.llm.base import LLMInvalidResponseError
from app.integrations.llm.gemini import _to_gemini_schema
from app.services.extraction import build_request, validate_extraction


async def _ingest(client, auth, content, slug="leads-test"):
    return await client.post(f"/ingest/{slug}", json={"content": content}, headers=auth)


async def test_ingest_creates_item_and_result(client, auth, make_workflow):
    await make_workflow()
    r = await _ingest(client, auth, "Я Иван, ivan@example.com, нужен сайт")
    assert r.status_code == 201
    body = r.json()
    assert body["duplicate"] is False
    assert body["item"]["status"] == "approved"
    assert body["result"]["is_mock"] is True
    assert body["result"]["prompt_tokens"] > 0
    assert set(body["result"]["extracted_data"]) == {"name", "contact"}


async def test_ingest_pending_when_approval_required(client, auth, make_workflow):
    await make_workflow(require_approval=True)
    r = await _ingest(client, auth, "Нужна консультация")
    assert r.status_code == 201
    assert r.json()["item"]["status"] == "pending_approval"


async def test_ingest_duplicate_returns_existing(client, auth, make_workflow):
    await make_workflow()
    first = await _ingest(client, auth, "Привет  мир")
    second = await _ingest(client, auth, "Привет мир\n")  # другие пробелы, тот же текст
    assert first.status_code == 201
    assert second.status_code == 200
    assert second.json()["duplicate"] is True
    assert second.json()["item"]["id"] == first.json()["item"]["id"]

    stats = await client.get("/stats", headers=auth)
    assert stats.json()["tokens"]["mock"]["requests"] == 1  # LLM вызвана один раз


async def test_ingest_unknown_workflow(client, auth):
    r = await _ingest(client, auth, "текст", slug="nope")
    assert r.status_code == 404


async def test_ingest_inactive_workflow(client, auth, make_workflow):
    await make_workflow(is_active=False)
    r = await _ingest(client, auth, "текст")
    assert r.status_code == 409


def test_extraction_allows_null_for_all_types():
    schema = {
        "name": "string",
        "budget": "number",
        "count": "integer",
        "urgent": "boolean",
    }
    data = {"name": None, "budget": None, "count": None, "urgent": None}
    assert validate_extraction(schema, data) == data


def test_extraction_rejects_empty_string_for_number():
    with pytest.raises(LLMInvalidResponseError):
        validate_extraction({"budget": "number"}, {"budget": ""})


def test_extraction_prompt_and_gemini_schema_request_null():
    schema = {"name": "string", "budget": "number", "count": "integer", "urgent": "boolean"}
    req = build_request("Extract lead", schema, "Привет")
    assert "return null" in req.system_prompt
    assert "empty string" not in req.system_prompt

    gemini_schema = _to_gemini_schema(schema)
    assert gemini_schema["required"] == list(schema.keys())
    for prop in gemini_schema["properties"].values():
        assert prop["nullable"] is True