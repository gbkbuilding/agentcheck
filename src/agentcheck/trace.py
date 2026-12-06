"""Ordered record of messages, tool calls, and model completions."""

from __future__ import annotations

import json
from typing import Any, Mapping, Optional

from agentcheck.errors import AgentCheckError
from agentcheck.models import (
    MODEL,
    MESSAGE,
    TOOL_CALL,
    TOOL_RESULT,
    Event,
    Message,
    ModelCall,
    ToolCall,
    ToolResult,
)


class AgentTrace:
    """One agent run.

    Recording methods return the trace so calls can be chained. The trace does
    not talk to a model. It stores what an agent, or a test double, already did.

    The object is not thread-safe.
    """

    def __init__(self, name: str = "agent") -> None:
        if not isinstance(name, str) or not name.strip():
            raise AgentCheckError("trace name must be a non-empty string")
        self.name = name
        self.events: list[Event] = []
        self.metadata: dict[str, Any] = {}
        self.status = "running"
        self.failure_reason: Optional[str] = None

    def message(self, role: str, content: str) -> "AgentTrace":
        """Record a chat message. ``content`` is stored as text."""

        if not isinstance(role, str) or not role.strip():
            raise AgentCheckError("message role must be a non-empty string")
        if content is None:
            content = ""
        if not isinstance(content, str):
            content = json.dumps(content, sort_keys=True, default=str)
        self.events.append(Event(MESSAGE, Message(role, content)))
        return self

    def tool_call(
        self,
        name: str,
        arguments: Optional[Mapping[str, Any] | str] = None,
        *,
        call_id: Optional[str] = None,
    ) -> "AgentTrace":
        """Record a tool call.

        ``arguments`` may be a mapping or a JSON object string. A JSON string
        that does not decode to an object raises :class:`AgentCheckError`.
        """

        self.events.append(Event(TOOL_CALL, ToolCall(name=_tool_name(name), arguments=_arguments(arguments), call_id=call_id)))
        return self

    def tool_result(
        self,
        name: str,
        output: Any = None,
        *,
        call_id: Optional[str] = None,
        is_error: bool = False,
    ) -> "AgentTrace":
        """Record a tool result. Set ``is_error`` when the tool failed."""

        self.events.append(
            Event(
                TOOL_RESULT,
                ToolResult(name=_tool_name(name), output=output, call_id=call_id, is_error=is_error),
            )
        )
        return self

    def model_call(
        self,
        model: str,
        content: str = "",
        *,
        prompt_tokens: Optional[int] = None,
        completion_tokens: Optional[int] = None,
        latency_ms: Optional[float] = None,
        finish_reason: Optional[str] = None,
    ) -> "AgentTrace":
        """Record a model completion. Token counts are optional on a trace.

        Pass counts through only when the provider returned them. A trace does
        not invent token counts from ``content``.
        """

        if not isinstance(model, str) or not model.strip():
            raise AgentCheckError("model must be a non-empty string")
        if content is None:
            content = ""
        if not isinstance(content, str):
            content = str(content)
        self._check_tokens(prompt_tokens, completion_tokens, latency_ms)
        self.events.append(
            Event(
                MODEL,
                ModelCall(
                    model=model,
                    content=content,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    latency_ms=None if latency_ms is None else float(latency_ms),
                    finish_reason=finish_reason,
                ),
            )
        )
        return self

    def succeed(self) -> "AgentTrace":
        """Mark the run succeeded and clear any previous failure reason."""

        self.status = "succeeded"
        self.failure_reason = None
        return self

    def fail(self, reason: str) -> "AgentTrace":
        """Mark the run failed."""

        if not isinstance(reason, str) or not reason.strip():
            raise AgentCheckError("failure reason must be a non-empty string")
        self.status = "failed"
        self.failure_reason = reason
        return self

    @property
    def messages(self) -> list[Message]:
        return [event.data for event in self.events if event.kind == MESSAGE]

    @property
    def tool_calls(self) -> list[ToolCall]:
        return [event.data for event in self.events if event.kind == TOOL_CALL]

    @property
    def tool_results(self) -> list[ToolResult]:
        return [event.data for event in self.events if event.kind == TOOL_RESULT]

    @property
    def model_calls(self) -> list[ModelCall]:
        return [event.data for event in self.events if event.kind == MODEL]

    def tool_calls_named(self, name: str) -> list[ToolCall]:
        """Return tool calls with this name, in recorded order."""

        return [call for call in self.tool_calls if call.name == name]

    def final_message(self, role: Optional[str] = None) -> Optional[Message]:
        """Return the last message, optionally restricted to ``role``."""

        for message in reversed(self.messages):
            if role is None or message.role == role:
                return message
        return None

    def pair_tools(self) -> tuple[list[tuple[ToolCall, Optional[ToolResult]]], list[ToolResult]]:
        """Match tool calls to results.

        A call with a ``call_id`` matches only a result with that id. A call
        without an id matches the next unused result with the same name.
        The second list contains results that matched no call.
        """

        results = self.tool_results
        used = [False] * len(results)
        pairs: list[tuple[ToolCall, Optional[ToolResult]]] = []
        for call in self.tool_calls:
            match: Optional[ToolResult] = None
            for index, result in enumerate(results):
                if used[index]:
                    continue
                if call.call_id is not None:
                    if result.call_id == call.call_id:
                        match = result
                        used[index] = True
                        break
                elif result.call_id is None and result.name == call.name:
                    match = result
                    used[index] = True
                    break
            pairs.append((call, match))
        orphans = [result for index, result in enumerate(results) if not used[index]]
        return pairs, orphans

    def behavior_signature(self) -> dict[str, Any]:
        """Return a stable snapshot of tools, final assistant text, and status.

        Use this for regression checks. It deliberately omits latency, token
        counts, and timestamps, which change between runs.
        """

        final = self.final_message("assistant")
        return {
            "status": self.status,
            "tools": [{"name": call.name, "arguments": call.arguments} for call in self.tool_calls],
            "assistant": None if final is None else final.content,
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize the trace to plain JSON-compatible objects."""

        events = []
        for event in self.events:
            events.append({"kind": event.kind, "data": _event_data(event)})
        return {
            "name": self.name,
            "status": self.status,
            "failure_reason": self.failure_reason,
            "metadata": self.metadata,
            "events": events,
        }

    @staticmethod
    def _check_tokens(
        prompt_tokens: Optional[int],
        completion_tokens: Optional[int],
        latency_ms: Optional[float],
    ) -> None:
        for label, value in (("prompt_tokens", prompt_tokens), ("completion_tokens", completion_tokens)):
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise AgentCheckError(f"{label} must be an integer greater than or equal to zero")
        if latency_ms is None:
            return
        if isinstance(latency_ms, bool) or not isinstance(latency_ms, (int, float)) or latency_ms < 0:
            raise AgentCheckError("latency_ms must be a number greater than or equal to zero")


def _tool_name(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise AgentCheckError("tool name must be a non-empty string")
    return name


def _arguments(arguments: Optional[Mapping[str, Any] | str]) -> dict[str, Any]:
    if arguments is None:
        return {}
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
        except json.JSONDecodeError as exc:
            raise AgentCheckError(f"tool arguments are not valid JSON: {exc.msg}") from exc
        if not isinstance(parsed, dict):
            raise AgentCheckError("tool arguments JSON must be an object")
        return parsed
    if isinstance(arguments, Mapping):
        return dict(arguments)
    raise AgentCheckError("tool arguments must be a mapping or a JSON object string")


def _event_data(event: Event) -> dict[str, Any]:
    data = event.data
    if isinstance(data, Message):
        return {"role": data.role, "content": data.content}
    if isinstance(data, ToolCall):
        return {"name": data.name, "arguments": data.arguments, "call_id": data.call_id}
    if isinstance(data, ToolResult):
        return {
            "name": data.name,
            "output": data.output,
            "call_id": data.call_id,
            "is_error": data.is_error,
        }
    if isinstance(data, ModelCall):
        return {
            "model": data.model,
            "content": data.content,
            "prompt_tokens": data.prompt_tokens,
            "completion_tokens": data.completion_tokens,
            "latency_ms": data.latency_ms,
            "finish_reason": data.finish_reason,
        }
    return {"repr": repr(data)}
