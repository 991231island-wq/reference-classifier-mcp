from __future__ import annotations

import json
import re
from typing import Any, Iterable

from .exceptions import PolicyError, ResponseStructureError
from .utils import clean_text


_TEXT_KEYS = (
    "final",
    "answer",
    "output_text",
    "text",
    "content",
    "reasoning_content",
    "reasoning",
    "analysis",
    "value",
    "parts",
)
_WRAPPER_KEYS = ("message", "messages", "delta", "response", "result", "output", "data")


def extract_json_object(text: str) -> dict:
    raw = str(text or "").strip()
    if not raw:
        raise PolicyError("AI 没有返回内容。")
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.I)
    raw = re.sub(r"\s*```$", "", raw)
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    decoder = json.JSONDecoder()
    for index, char in enumerate(raw):
        if char != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(raw[index:])
        except Exception:
            continue
        if isinstance(obj, dict):
            return obj
    raise PolicyError("AI 返回内容不是可解析的 JSON 对象。")


def content_to_text(value: Any, *, _depth: int = 0) -> str:
    """Convert common multimodal/OpenAI-compatible content shapes to text."""
    if _depth > 10:
        return ""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float, bool)):
        return str(value)
    if isinstance(value, list):
        parts = [content_to_text(item, _depth=_depth + 1) for item in value]
        return "\n".join(part for part in parts if part).strip()
    if not isinstance(value, dict):
        return ""

    # Prefer explicit final-answer fields before reasoning/analysis fields.
    for key in _TEXT_KEYS:
        if key in value:
            text = content_to_text(value.get(key), _depth=_depth + 1)
            if text:
                return text

    # Some gateways place the answer under nested message/data wrappers.
    for key in _WRAPPER_KEYS:
        if key in value:
            text = content_to_text(value.get(key), _depth=_depth + 1)
            if text:
                return text

    # Tool-call compatible fallbacks.
    function = value.get("function")
    if isinstance(function, dict):
        text = content_to_text(function.get("arguments"), _depth=_depth + 1)
        if text:
            return text
    tool_calls = value.get("tool_calls")
    if isinstance(tool_calls, (list, dict)):
        text = content_to_text(tool_calls, _depth=_depth + 1)
        if text:
            return text

    # A few providers expose a content part as {"type":"json", "json": {...}}.
    if "json" in value:
        json_value = value.get("json")
        if isinstance(json_value, (dict, list)):
            try:
                return json.dumps(json_value, ensure_ascii=False)
            except Exception:
                pass
    return ""


def _value_shape(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, str):
        return f"str({len(value)})"
    if isinstance(value, list):
        return f"list({len(value)})"
    if isinstance(value, dict):
        return "dict(" + ",".join(map(str, list(value.keys())[:8])) + ")"
    return type(value).__name__


def _choice_candidates(choices: Any) -> list[Any]:
    """Normalize provider-specific ``choices`` shapes into candidate choices.

    Standard OpenAI returns a list, but some gateways have been observed to
    expose a dict (numeric-key mapping, ``items`` wrapper, or a single choice).
    """
    if choices is None:
        return []
    if isinstance(choices, list):
        return list(choices)
    if isinstance(choices, tuple):
        return list(choices)
    if isinstance(choices, str):
        return [choices]
    if not isinstance(choices, dict):
        return [choices]

    # Common list wrappers under choices.
    for key in ("items", "data", "results", "choices", "outputs"):
        value = choices.get(key)
        if isinstance(value, list):
            return list(value)
        if isinstance(value, dict):
            nested = _choice_candidates(value)
            if nested:
                return nested

    # Numeric-key mappings: {"0": {...}, "1": {...}}
    numeric_items: list[tuple[int, Any]] = []
    for key, value in choices.items():
        try:
            numeric_items.append((int(str(key)), value))
        except Exception:
            pass
    if numeric_items and len(numeric_items) == len(choices):
        return [value for _, value in sorted(numeric_items, key=lambda item: item[0])]

    # Treat the dict itself as a single choice. _extract_from_choice and the
    # JSON-looking recursive fallback can then inspect provider-specific fields.
    return [choices]


def response_shape_hint(data: Any) -> str:
    if not isinstance(data, dict):
        return type(data).__name__
    keys = list(data.keys())[:12]
    hint = f"顶层字段={','.join(map(str, keys)) or '无'}"
    choices = data.get("choices")
    if choices is not None:
        hint += f"，choices={_value_shape(choices)}"
        candidates = _choice_candidates(choices)
        hint += f"，choice_candidates={len(candidates)}"
        if candidates:
            first = candidates[0]
            if isinstance(first, dict):
                hint += f"，choice字段={','.join(map(str, list(first.keys())[:8]))}"
                message = first.get("message")
                hint += f"，message={_value_shape(message)}"
                if isinstance(message, dict):
                    for key in ("content", "reasoning_content", "reasoning", "analysis", "output_text", "text"):
                        if key in message:
                            hint += f"，{key}={_value_shape(message.get(key))}"
            else:
                hint += f"，choice0={_value_shape(first)}"
    return hint[:1200]


def _extract_from_choice(choice: Any) -> str:
    if isinstance(choice, str):
        return choice.strip()
    if isinstance(choice, list):
        return content_to_text(choice)
    if not isinstance(choice, dict):
        return ""

    # OpenAI-style message first.
    if "message" in choice:
        text = content_to_text(choice.get("message"))
        if text:
            return text

    # Streaming/legacy/alternate completion layouts.
    for key in (
        "content",
        "text",
        "output_text",
        "answer",
        "final",
        "reasoning_content",
        "reasoning",
        "analysis",
        "delta",
        "messages",
        "response",
        "result",
        "output",
        "data",
    ):
        if key in choice:
            text = content_to_text(choice.get(key))
            if text:
                return text

    for key in ("tool_calls", "function"):
        if key in choice:
            text = content_to_text(choice.get(key))
            if text:
                return text
    return ""


def _find_jsonish_text(value: Any, *, _depth: int = 0) -> str:
    """Last-resort search for a JSON-looking completion string."""
    if _depth > 12 or value is None:
        return ""
    if isinstance(value, str):
        text = value.strip()
        if len(text) >= 2 and (text.startswith("{") or text.startswith("[") or text.startswith("```")):
            return text
        return ""
    if isinstance(value, (list, tuple)):
        for item in value:
            text = _find_jsonish_text(item, _depth=_depth + 1)
            if text:
                return text
        return ""
    if isinstance(value, dict):
        skip = {"role", "type", "name", "id", "index", "finish_reason", "logprobs"}
        for key, item in value.items():
            if str(key) in skip:
                continue
            # If the provider returns an actual JSON object directly under a
            # completion field, serialize it as text for the normal parser.
            if isinstance(item, dict) and _depth >= 1:
                if any(str(k).isdigit() or str(k).startswith("image_") for k in item.keys()):
                    try:
                        return json.dumps(item, ensure_ascii=False)
                    except Exception:
                        pass
            text = _find_jsonish_text(item, _depth=_depth + 1)
            if text:
                return text
    return ""


def extract_message_text(data: dict) -> str:
    if not isinstance(data, dict):
        raise ResponseStructureError(
            f"AI 返回的数据结构无法识别（{response_shape_hint(data)}）。",
            response_data=data,
        )

    if data.get("error"):
        err = data.get("error")
        if isinstance(err, dict):
            detail = clean_text(err.get("message") or err.get("detail") or err.get("code") or err, max_chars=700)
        else:
            detail = clean_text(err, max_chars=700)
        raise PolicyError(f"AI 服务返回错误：{detail or '未知错误'}")

    choices = data.get("choices")
    candidates = _choice_candidates(choices)
    if candidates:
        for choice in candidates:
            text = _extract_from_choice(choice)
            if text:
                return text
        for choice in candidates:
            text = _find_jsonish_text(choice)
            if text:
                return text

    for key in ("output_text", "content", "text", "answer", "final"):
        text = content_to_text(data.get(key))
        if text:
            return text

    for key in ("response", "result", "output", "data"):
        wrapped = data.get(key)
        if isinstance(wrapped, dict):
            try:
                return extract_message_text(wrapped)
            except ResponseStructureError:
                text = content_to_text(wrapped)
                if text:
                    return text
        elif isinstance(wrapped, list):
            for item in wrapped:
                if isinstance(item, dict):
                    try:
                        return extract_message_text(item)
                    except ResponseStructureError:
                        pass
                text = content_to_text(item)
                if text:
                    return text
        else:
            text = content_to_text(wrapped)
            if text:
                return text

    raise ResponseStructureError(
        f"AI 返回的数据结构无法识别（{response_shape_hint(data)}）。请重试或更换视觉模型。",
        response_data=data,
    )
