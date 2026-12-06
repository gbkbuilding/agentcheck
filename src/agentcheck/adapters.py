"""Read provider payloads that a test already has.

These helpers do not send HTTP requests. They copy messages, tool calls, and
usage fields from an OpenAI Chat Completions body or an Anthropic Messages
body onto an :class:`AgentTrace`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping, Optional

from agentcheck.errors import AgentCheckError
from agentcheck.trace import AgentTrace


@dataclass
class ProviderUsage:
    """Token counts copied from a provider payload.

    Counts stay ``None`` when the payload did not include them. Nothing here
    estimates tokens from text.
    """

    model: Optional[str] = None
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    finish_reason: Optional[str] = None
    failure: Optional[str] = None


def apply_openai_chat_response(
    trace: AgentTrace,
    response: Mapping[str, Any],
    *,
    latency_ms: Optional[float] = None,
) -> ProviderUsage:
    """Record ``choices[0]`` from an OpenAI Chat Completions response body.

    Assistant text, tool calls, and the legacy ``function_call`` field are
    recorded. Only the first choice is recorded. An error envelope with no
    ``choices`` marks the trace failed and records nothing else.
    """

    if not isinstance(response, Mapping):
        raise AgentCheckError("OpenAI response must be an object")
    failure = _openai_failure(response)
    if failure:
        trace.fail(failure)
        return ProviderUsage(failure=failure)
    choices = response.get("choices") or []
    if not choices:
        raise AgentCheckError("OpenAI response has no choices")
    choice = choices[0]
    if not isinstance(choice, Mapping):
        raise AgentCheckError("OpenAI choice must be an object")
    message = choice.get("message") or {}
    if not isinstance(message, Mapping):
        raise AgentCheckError("OpenAI message must be an object")
    text = _text_content(message.get("content"))
    if text is not None:
        trace.message(str(message.get("role") or "assistant"), text)
    _record_openai_tool_calls(trace, message)
    model = response.get("model")
    usage = response.get("usage") if isinstance(response.get("usage"), Mapping) else {}
    prompt = _optional_int(usage.get("prompt_tokens") if isinstance(usage, Mapping) else None)
    completion = _optional_int(usage.get("completion_tokens") if isinstance(usage, Mapping) else None)
    finish = choice.get("finish_reason")
    finish_text = finish if isinstance(finish, str) else None
    if isinstance(model, str) and model:
        trace.model_call(
            model,
            text or "",
            prompt_tokens=prompt,
            completion_tokens=completion,
            latency_ms=latency_ms,
            finish_reason=finish_text,
        )
    return ProviderUsage(
        model=model if isinstance(model, str) else None,
        prompt_tokens=prompt,
        completion_tokens=completion,
        finish_reason=finish_text,
    )


def apply_openai_messages(trace: AgentTrace, messages: list[Any]) -> None:
    """Record an OpenAI message list in order.

    ``role=tool`` entries become tool results. JSON object or array strings in
    tool content are parsed. Other strings are stored as text. A missing tool
    name is filled from an earlier tool call with the same id when one exists.
    """

    if not isinstance(messages, list):
        raise AgentCheckError("OpenAI messages must be a list")
    names_by_id: dict[str, str] = {}
    for message in messages:
        if not isinstance(message, Mapping):
            raise AgentCheckError("each OpenAI message must be an object")
        role = message.get("role")
        if not isinstance(role, str) or not role:
            raise AgentCheckError("OpenAI message is missing role")
        if role == "tool":
            call_id = message.get("tool_call_id")
            call_id_text = call_id if isinstance(call_id, str) else None
            name = message.get("name")
            if not isinstance(name, str) or not name:
                name = names_by_id.get(call_id_text or "", "unknown")
            trace.tool_result(name, _tool_output(message.get("content")), call_id=call_id_text)
            continue
        text = _text_content(message.get("content"))
        if text is not None:
            trace.message(role, text)
        if role == "assistant":
            for call in _iter_openai_tool_calls(message):
                names_by_id[call[2] or ""] = call[0]
            _record_openai_tool_calls(trace, message)


def apply_anthropic_message(
    trace: AgentTrace,
    response: Mapping[str, Any],
    *,
    latency_ms: Optional[float] = None,
) -> ProviderUsage:
    """Record an Anthropic Messages response body.

    Text blocks are joined with newlines. ``tool_use`` blocks become tool
    calls. An error envelope marks the trace failed.
    """

    if not isinstance(response, Mapping):
        raise AgentCheckError("Anthropic response must be an object")
    if response.get("type") == "error" or (
        isinstance(response.get("error"), Mapping) and "content" not in response
    ):
        message = _anthropic_error_message(response)
        trace.fail(message)
        return ProviderUsage(failure=message)
    content = response.get("content")
    role = str(response.get("role") or "assistant")
    texts: list[str] = []
    if isinstance(content, str):
        texts.append(content)
        trace.message(role, content)
    elif isinstance(content, list):
        for block in content:
            if not isinstance(block, Mapping):
                continue
            if block.get("type") == "text" and isinstance(block.get("text"), str):
                texts.append(block["text"])
                trace.message(role, block["text"])
            elif block.get("type") == "tool_use":
                name = block.get("name")
                if not isinstance(name, str) or not name:
                    raise AgentCheckError("Anthropic tool_use block is missing name")
                raw_input = block.get("input")
                arguments: Any
                if raw_input is None:
                    arguments = {}
                elif isinstance(raw_input, str):
                    arguments = raw_input
                elif isinstance(raw_input, Mapping):
                    arguments = dict(raw_input)
                else:
                    raise AgentCheckError("Anthropic tool input must be an object or a JSON string")
                call_id = block.get("id")
                trace.tool_call(name, arguments, call_id=call_id if isinstance(call_id, str) else None)
    elif content is not None:
        raise AgentCheckError("Anthropic content must be a string or a list of blocks")
    text = "\n".join(texts)
    usage = response.get("usage") if isinstance(response.get("usage"), Mapping) else {}
    prompt = _optional_int(usage.get("input_tokens") if isinstance(usage, Mapping) else None)
    completion = _optional_int(usage.get("output_tokens") if isinstance(usage, Mapping) else None)
    model = response.get("model")
    stop = response.get("stop_reason")
    finish = stop if isinstance(stop, str) else None
    if isinstance(model, str) and model:
        trace.model_call(
            model,
            text,
            prompt_tokens=prompt,
            completion_tokens=completion,
            latency_ms=latency_ms,
            finish_reason=finish,
        )
    return ProviderUsage(
        model=model if isinstance(model, str) else None,
        prompt_tokens=prompt,
        completion_tokens=completion,
        finish_reason=finish,
    )


def _openai_failure(response: Mapping[str, Any]) -> Optional[str]:
    if "choices" in response:
        return None
    error = response.get("error")
    if error is None:
        return None
    if isinstance(error, str):
        return error
    if isinstance(error, Mapping):
        message = error.get("message") or error.get("code") or error.get("type")
        if message:
            return str(message)
    return "OpenAI response contained an error"


def _anthropic_error_message(response: Mapping[str, Any]) -> str:
    error = response.get("error")
    if isinstance(error, Mapping):
        message = error.get("message") or error.get("type")
        if message:
            return str(message)
    if isinstance(error, str):
        return error
    return "Anthropic response contained an error"


def _record_openai_tool_calls(trace: AgentTrace, message: Mapping[str, Any]) -> None:
    for name, arguments, call_id in _iter_openai_tool_calls(message):
        trace.tool_call(name, arguments, call_id=call_id)


def _iter_openai_tool_calls(message: Mapping[str, Any]) -> list[tuple[str, Any, Optional[str]]]:
    calls = []
    raw_calls = message.get("tool_calls")
    if isinstance(raw_calls, list):
        for call in raw_calls:
            if not isinstance(call, Mapping):
                raise AgentCheckError("OpenAI tool call must be an object")
            function = call.get("function")
            if not isinstance(function, Mapping):
                raise AgentCheckError("OpenAI tool call is missing function")
            name = function.get("name")
            if not isinstance(name, str) or not name:
                raise AgentCheckError("OpenAI tool call is missing function name")
            call_id = call.get("id")
            calls.append((name, function.get("arguments") or {}, call_id if isinstance(call_id, str) else None))
    legacy = message.get("function_call")
    if isinstance(legacy, Mapping) and not raw_calls:
        name = legacy.get("name")
        if not isinstance(name, str) or not name:
            raise AgentCheckError("OpenAI function_call is missing name")
        calls.append((name, legacy.get("arguments") or {}, None))
    return calls


def _text_content(content: Any) -> Optional[str]:
    if content is None:
        return None
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping) and item.get("type") in (None, "text") and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(parts)
    return str(content)


def _tool_output(content: Any) -> Any:
    if not isinstance(content, str):
        return content
    stripped = content.strip()
    if not stripped or stripped[0] not in "[{":
        return content
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        return content


def _optional_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise AgentCheckError("provider token count must be an integer greater than or equal to zero")
    return value
