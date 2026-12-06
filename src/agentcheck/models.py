"""Recorded events for one agent run."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class Message:
    """A chat message recorded on a trace."""

    role: str
    content: str


@dataclass
class ToolCall:
    """A tool invocation requested by the agent."""

    name: str
    arguments: dict[str, Any]
    call_id: Optional[str] = None


@dataclass
class ToolResult:
    """The output returned for a tool call."""

    name: str
    output: Any
    call_id: Optional[str] = None
    is_error: bool = False


@dataclass
class ModelCall:
    """One model completion observed during a run."""

    model: str
    content: str = ""
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    latency_ms: Optional[float] = None
    finish_reason: Optional[str] = None


@dataclass
class Event:
    """An ordered trace event.

    ``data`` is a :class:`Message`, :class:`ToolCall`, :class:`ToolResult`,
    or :class:`ModelCall`.
    """

    kind: str
    data: Any = field(repr=False)


MESSAGE = "message"
TOOL_CALL = "tool_call"
TOOL_RESULT = "tool_result"
MODEL = "model"
