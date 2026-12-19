import json
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError, create_model

from app.integrations.llm.base import LLMInvalidResponseError, LLMRequest

_TYPE_MAP: dict[str, type] = {
    "string": str,
    "number": float,
    "integer": int,
    "boolean": bool,
}


def build_request(
    system_prompt: str,
    extraction_schema: dict[str, Any],
    raw_content: str,
    model: str | None = None,
) -> LLMRequest:
    """Собирает запрос: промпт клиента + жёсткая JSON-инструкция из схемы."""
    schema_json = json.dumps(extraction_schema, ensure_ascii=False)
    full_prompt = (
        f"{system_prompt}\n\n"
        "Return ONLY a valid JSON object, no explanations, no markdown. "
        f"Keys and types strictly per this schema: {schema_json}. "
        "Fill every key. If a value is not in the text, return null "
        "(for any field type: string, number, integer, boolean)."
    )
    return LLMRequest(
        system_prompt=full_prompt,
        user_content=raw_content,
        response_schema=extraction_schema,
        model=model,
    )


def build_output_model(extraction_schema: dict[str, Any]) -> type[BaseModel]:
    """Динамическая Pydantic-модель из схемы workflow. Все поля Optional."""
    fields: dict[str, Any] = {}
    for name, kind in extraction_schema.items():
        py_type = _TYPE_MAP.get(kind, str) if isinstance(kind, str) else str
        fields[name] = (py_type | None, None)
    return create_model(
        "ExtractedData",
        __config__=ConfigDict(extra="forbid"),
        **fields,
    )


def validate_extraction(extraction_schema: dict[str, Any], data: dict[str, Any]) -> dict[str, Any]:
    model = build_output_model(extraction_schema)
    try:
        return model.model_validate(data).model_dump()
    except ValidationError as exc:
        raise LLMInvalidResponseError(f"Schema validation failed: {exc.error_count()} error(s)") from exc


def parse_json_response(text: str) -> dict[str, Any]:
    """Достаёт JSON-объект из ответа LLM (с учётом ```json ... ``` обёрток)."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:]
    try:
        parsed = json.loads(cleaned.strip())
    except json.JSONDecodeError as exc:
        raise LLMInvalidResponseError("Response is not valid JSON") from exc
    if not isinstance(parsed, dict):
        raise LLMInvalidResponseError("Response JSON is not an object")
    return parsed