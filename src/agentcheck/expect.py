"""Assertions over an :class:`AgentTrace`.

Failed checks raise :class:`ToolAssertionError`, a subclass of
``AssertionError``. Messages include the expected value and the recorded
value so a pytest failure is readable without opening a debugger.
"""

from __future__ import annotations

import json
import re
from typing import Any, Mapping, Optional, Sequence

from agentcheck._format import display
from agentcheck.errors import ToolAssertionError
from agentcheck.models import Message, ToolCall
from agentcheck.schema import validate_output
from agentcheck.trace import AgentTrace


def expect(target: Any) -> "Expectation":
    """Return an assertion helper for a trace or an object with ``.trace``.

    :class:`agentcheck.Session` works here because it exposes ``.trace``.
    """

    trace = target
    if not isinstance(target, AgentTrace):
        candidate = getattr(target, "trace", None)
        if isinstance(candidate, AgentTrace):
            trace = candidate
    if not isinstance(trace, AgentTrace):
        raise TypeError("expect() requires an AgentTrace or an object with a .trace AgentTrace")
    return Expectation(trace)


class Expectation:
    """Assertions for a whole run."""

    def __init__(self, trace: AgentTrace) -> None:
        self.trace = trace

    def tool(self, name: str) -> "ToolExpectation":
        """Narrow later assertions to tool calls named ``name``."""

        return ToolExpectation(self.trace, name)

    def message(self, role: Optional[str] = None) -> "MessageExpectation":
        """Assert against every message, or every message with ``role``."""

        return MessageExpectation(self.trace, role=role, final_only=False)

    def final_message(self, role: Optional[str] = None) -> "MessageExpectation":
        """Assert against the last message, optionally of a given role."""

        return MessageExpectation(self.trace, role=role, final_only=True)

    def tool_sequence(self, names: Sequence[str]) -> "Expectation":
        """Require this exact tool-call order, including repeats."""

        actual = [call.name for call in self.trace.tool_calls]
        expected = list(names)
        if actual != expected:
            raise ToolAssertionError(
                f"tool sequence mismatch on {self.trace.name}\n  expected: {expected}\n  actual:   {actual}"
            )
        return self

    def tool_subsequence(self, names: Sequence[str]) -> "Expectation":
        """Require these tool names in order, with other calls allowed between them."""

        expected = list(names)
        actual = [call.name for call in self.trace.tool_calls]
        cursor = 0
        for name in actual:
            if cursor < len(expected) and name == expected[cursor]:
                cursor += 1
        if cursor != len(expected):
            raise ToolAssertionError(
                f"tool subsequence not found on {self.trace.name}\n"
                f"  expected in order: {expected}\n"
                f"  actual:            {actual}"
            )
        return self

    def only_tools(self, allowed: Sequence[str]) -> "Expectation":
        """Fail if any tool outside ``allowed`` was called."""

        permitted = set(allowed)
        extra = sorted({call.name for call in self.trace.tool_calls if call.name not in permitted})
        if extra:
            raise ToolAssertionError(
                f"unexpected tools on {self.trace.name}: {extra}\n  allowed: {sorted(permitted)}"
            )
        return self

    def used_tools(self, required: Sequence[str]) -> "Expectation":
        """Fail if any required tool name was never called. Order does not matter."""

        seen = {call.name for call in self.trace.tool_calls}
        missing = [name for name in required if name not in seen]
        if missing:
            raise ToolAssertionError(f"missing tools on {self.trace.name}: {missing}")
        return self

    def no_repeated_calls(self, *, limit: int = 1) -> "Expectation":
        """Fail when the same tool name and arguments appear more than ``limit`` times.

        ``limit`` is the maximum allowed count of one identical call. The
        default of 1 fails a duplicated call, which is the usual agent loop.
        """

        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ToolAssertionError("limit must be an integer greater than or equal to 1")
        counts: dict[str, int] = {}
        labels: dict[str, tuple[str, dict[str, Any]]] = {}
        for call in self.trace.tool_calls:
            key = json.dumps({"name": call.name, "arguments": call.arguments}, sort_keys=True, default=str)
            counts[key] = counts.get(key, 0) + 1
            labels[key] = (call.name, call.arguments)
        for key, count in counts.items():
            if count > limit:
                name, arguments = labels[key]
                raise ToolAssertionError(
                    f"tool {name!r} was called {count} times with the same arguments "
                    f"{display(arguments)}; limit is {limit}"
                )
        return self

    def tools_resolved(self) -> "Expectation":
        """Fail if a tool call has no result or a result has no call."""

        pairs, orphans = self.trace.pair_tools()
        missing = [call for call, result in pairs if result is None]
        if not missing and not orphans:
            return self
        lines = [f"tool calls and results do not match on {self.trace.name}"]
        for call in missing:
            lines.append(f"  unresolved call: {call.name} id={call.call_id!r} args={display(call.arguments)}")
        for result in orphans:
            lines.append(f"  orphan result: {result.name} id={result.call_id!r}")
        raise ToolAssertionError("\n".join(lines))

    def no_tool_errors(self) -> "Expectation":
        """Fail if any tool result was recorded with ``is_error=True``."""

        failed = [result for result in self.trace.tool_results if result.is_error]
        if not failed:
            return self
        lines = [f"tool errors on {self.trace.name}:"]
        for result in failed:
            lines.append(f"  {result.name}: {display(result.output)}")
        raise ToolAssertionError("\n".join(lines))

    def max_events(self, count: int) -> "Expectation":
        """Fail if the trace has more than ``count`` events."""

        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ToolAssertionError("count must be an integer greater than or equal to zero")
        actual = len(self.trace.events)
        if actual > count:
            raise ToolAssertionError(f"{self.trace.name} has {actual} events; limit is {count}")
        return self

    def succeeded(self) -> "Expectation":
        """Fail unless :meth:`AgentTrace.succeed` was called and not later cleared."""

        if self.trace.status != "succeeded":
            reason = f" Failure: {self.trace.failure_reason}" if self.trace.failure_reason else ""
            raise ToolAssertionError(f"{self.trace.name} status is {self.trace.status}, expected succeeded.{reason}")
        return self

    def failed(self) -> "Expectation":
        """Fail unless the trace was marked failed."""

        if self.trace.status != "failed":
            raise ToolAssertionError(f"{self.trace.name} status is {self.trace.status}, expected failed")
        return self

    def failure_contains(self, text: str) -> "Expectation":
        """Fail unless the failure reason contains ``text``."""

        reason = self.trace.failure_reason or ""
        if self.trace.status != "failed" or text not in reason:
            raise ToolAssertionError(
                f"failure reason on {self.trace.name} does not contain {text!r}\n  reason: {reason!r}"
            )
        return self

    def finish_reason(self, expected: str) -> "Expectation":
        """Fail unless the last model call finished with ``expected``."""

        calls = self.trace.model_calls
        if not calls:
            raise ToolAssertionError(f"{self.trace.name} has no model calls")
        actual = calls[-1].finish_reason
        if actual != expected:
            raise ToolAssertionError(f"finish_reason is {actual!r}, expected {expected!r}")
        return self

    def signature(self, expected: Mapping[str, Any]) -> "Expectation":
        """Fail unless :meth:`AgentTrace.behavior_signature` equals ``expected``."""

        actual = self.trace.behavior_signature()
        if dict(expected) != actual:
            raise ToolAssertionError(
                "behavior signature mismatch\n"
                f"  expected: {display(dict(expected), limit=500)}\n"
                f"  actual:   {display(actual, limit=500)}"
            )
        return self


class ToolExpectation:
    """Assertions for the calls of one tool."""

    def __init__(self, trace: AgentTrace, name: str, *, index: Optional[int] = None) -> None:
        self.trace = trace
        self.name = name
        self.index = index

    def nth(self, index: int) -> "ToolExpectation":
        """Return a helper bound to the nth call of this tool. ``index`` starts at 0."""

        calls = self.trace.tool_calls_named(self.name)
        if isinstance(index, bool) or not isinstance(index, int) or index < 0 or index >= len(calls):
            raise ToolAssertionError(
                f"tool {self.name!r} has {len(calls)} calls; cannot select index {index}"
            )
        return ToolExpectation(self.trace, self.name, index=index)

    def called(self, times: Optional[int] = None) -> "ToolExpectation":
        """Fail if the tool was never called, or not called ``times`` times."""

        count = len(self._selected())
        if times is None:
            if count == 0:
                raise ToolAssertionError(f"expected tool {self.name!r} to be called on {self.trace.name}")
            return self
        if isinstance(times, bool) or not isinstance(times, int) or times < 0:
            raise ToolAssertionError("times must be an integer greater than or equal to zero")
        if count != times:
            raise ToolAssertionError(
                f"tool {self.name!r} was called {count} times on {self.trace.name}, expected {times}"
            )
        return self

    def called_once(self) -> "ToolExpectation":
        """Fail unless the tool was called exactly once."""

        return self.called(1)

    def not_called(self) -> "ToolExpectation":
        """Fail if the tool was called."""

        return self.called(0)

    def called_with(self, arguments: Optional[Mapping[str, Any]] = None, **kwargs: Any) -> "ToolExpectation":
        """Fail unless one selected call contains these arguments.

        Nested mappings are compared as a subset: extra keys in the recorded
        arguments are allowed. Pass ``arguments`` or keyword pairs, not both
        with overlapping meaning; keywords update ``arguments``.
        """

        expected = _expected_args(arguments, kwargs)
        return self._match(expected, partial=True)

    def called_with_exact(self, arguments: Optional[Mapping[str, Any]] = None, **kwargs: Any) -> "ToolExpectation":
        """Fail unless one selected call's arguments are exactly this object."""

        expected = _expected_args(arguments, kwargs)
        return self._match(expected, partial=False)

    def every_call_with(self, arguments: Optional[Mapping[str, Any]] = None, **kwargs: Any) -> "ToolExpectation":
        """Fail unless every selected call contains these arguments."""

        expected = _expected_args(arguments, kwargs)
        calls = self._selected()
        if not calls:
            raise ToolAssertionError(f"expected tool {self.name!r} to be called on {self.trace.name}")
        for index, call in enumerate(calls):
            problems = _diff(expected, call.arguments, partial=True)
            if problems:
                raise ToolAssertionError(
                    f"tool {self.name!r} call {index} arguments did not contain {display(expected)}\n"
                    f"  actual: {display(call.arguments)}\n"
                    + "\n".join(f"  - {problem}" for problem in problems)
                )
        return self

    def arguments_valid(self, schema: Mapping[str, Any] | bool) -> "ToolExpectation":
        """Validate each selected call's arguments against a JSON Schema."""

        calls = self._selected()
        if not calls:
            raise ToolAssertionError(f"expected tool {self.name!r} to be called on {self.trace.name}")
        for index, call in enumerate(calls):
            result = validate_output(call.arguments, schema)
            if not result.ok:
                raise ToolAssertionError(
                    f"tool {self.name!r} call {index} arguments failed schema validation\n"
                    + "\n".join(f"  {issue}" for issue in result.issues)
                )
        return self

    def _match(self, expected: Mapping[str, Any], *, partial: bool) -> "ToolExpectation":
        calls = self._selected()
        if not calls:
            raise ToolAssertionError(
                f"expected tool {self.name!r} to be called with {display(expected)}, but it was not called"
            )
        rendered = []
        for index, call in enumerate(calls):
            problems = _diff(expected, call.arguments, partial=partial)
            if not problems:
                return self
            rendered.append((index, call, problems))
        lines = [
            f"tool {self.name!r} arguments did not match on {self.trace.name}",
            f"  expected: {display(expected)}",
        ]
        for index, call, problems in rendered:
            lines.append(f"  call {index}: {display(call.arguments)}")
            lines.extend(f"    - {problem}" for problem in problems)
        raise ToolAssertionError("\n".join(lines))

    def _selected(self) -> list[ToolCall]:
        calls = self.trace.tool_calls_named(self.name)
        if self.index is None:
            return calls
        return [calls[self.index]]


class MessageExpectation:
    """Assertions for one or more messages."""

    def __init__(self, trace: AgentTrace, *, role: Optional[str], final_only: bool) -> None:
        self.trace = trace
        self.role = role
        self.final_only = final_only

    def contains(self, text: str) -> "MessageExpectation":
        """Fail unless a selected message contains ``text``."""

        messages = self._selected()
        if not any(text in message.content for message in messages):
            raise ToolAssertionError(self._missing(f"contain {text!r}", messages))
        return self

    def matches(self, pattern: str) -> "MessageExpectation":
        """Fail unless a selected message matches ``pattern`` with ``re.search``."""

        try:
            compiled = re.compile(pattern)
        except re.error as exc:
            raise ToolAssertionError(f"invalid message pattern: {exc}") from exc
        messages = self._selected()
        if not any(compiled.search(message.content) for message in messages):
            raise ToolAssertionError(self._missing(f"match /{pattern}/", messages))
        return self

    def equals(self, text: str) -> "MessageExpectation":
        """Fail unless a selected message is exactly ``text``."""

        messages = self._selected()
        if not any(message.content == text for message in messages):
            raise ToolAssertionError(self._missing(f"equal {text!r}", messages))
        return self

    def count(self, expected: int) -> "MessageExpectation":
        """Fail unless the number of selected messages is ``expected``."""

        if isinstance(expected, bool) or not isinstance(expected, int) or expected < 0:
            raise ToolAssertionError("expected count must be an integer greater than or equal to zero")
        actual = len(self._messages())
        if self.final_only:
            raise ToolAssertionError("count() applies to message filters, not final_message()")
        if actual != expected:
            role = "any role" if self.role is None else f"role {self.role!r}"
            raise ToolAssertionError(f"found {actual} messages with {role}, expected {expected}")
        return self

    def _selected(self) -> list[Message]:
        messages = self._messages()
        if self.final_only:
            return messages[-1:] if messages else []
        return messages

    def _messages(self) -> list[Message]:
        if self.role is None:
            return list(self.trace.messages)
        return [message for message in self.trace.messages if message.role == self.role]

    def _missing(self, expectation: str, messages: Sequence[Message]) -> str:
        role = "any role" if self.role is None else f"role {self.role!r}"
        scope = "final message" if self.final_only else "messages"
        if not messages:
            return f"no {scope} with {role} on {self.trace.name}; expected content to {expectation}"
        preview = " | ".join(display(message.content, limit=120) for message in messages[:3])
        return (
            f"{scope} with {role} on {self.trace.name} did not {expectation}\n"
            f"  recorded: {preview}"
        )


def _expected_args(arguments: Optional[Mapping[str, Any]], kwargs: Mapping[str, Any]) -> dict[str, Any]:
    if arguments is not None and not isinstance(arguments, Mapping):
        raise ToolAssertionError("arguments must be a mapping")
    expected = {} if arguments is None else dict(arguments)
    expected.update(kwargs)
    return expected


def _diff(expected: Any, actual: Any, *, partial: bool, prefix: str = "") -> list[str]:
    if partial and isinstance(expected, Mapping) and isinstance(actual, Mapping):
        problems = []
        for key, value in expected.items():
            label = f"{prefix}.{key}" if prefix else str(key)
            if key not in actual:
                problems.append(f"missing key {label}")
            else:
                problems.extend(_diff(value, actual[key], partial=True, prefix=label))
        return problems
    if expected != actual:
        where = f"{prefix}: " if prefix else ""
        return [f"{where}expected {display(expected)}, got {display(actual)}"]
    return []
