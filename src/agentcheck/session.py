"""One handle for a trace, API notes, and token usage."""

from __future__ import annotations

import time
from typing import Any, Mapping, Optional

from agentcheck.adapters import ProviderUsage, apply_anthropic_message, apply_openai_chat_response, apply_openai_messages
from agentcheck.api import APIDebugger
from agentcheck.pricing import ModelPrice
from agentcheck.report import render_report
from agentcheck.trace import AgentTrace
from agentcheck.usage import UsageTracker


class Session:
    """Collect behavior, HTTP exchanges, and model usage for one agent run.

    The session does not call a model. Record events as the agent runs, or
    pass provider payloads you already received to :meth:`observe_openai` and
    :meth:`observe_anthropic`.
    """

    def __init__(
        self,
        name: str = "agent",
        *,
        prices: Optional[Mapping[str, ModelPrice]] = None,
        strict_prices: bool = False,
    ) -> None:
        self.trace = AgentTrace(name)
        self.api = APIDebugger()
        self.usage = UsageTracker(prices, strict=strict_prices)

    def user(self, content: str) -> "Session":
        """Record a user message."""

        self.trace.message("user", content)
        return self

    def assistant(self, content: str) -> "Session":
        """Record an assistant message."""

        self.trace.message("assistant", content)
        return self

    def tool_call(
        self,
        name: str,
        arguments: Optional[Mapping[str, Any] | str] = None,
        *,
        call_id: Optional[str] = None,
    ) -> "Session":
        """Record a tool call. See :meth:`AgentTrace.tool_call`."""

        self.trace.tool_call(name, arguments, call_id=call_id)
        return self

    def tool_result(
        self,
        name: str,
        output: Any = None,
        *,
        call_id: Optional[str] = None,
        is_error: bool = False,
    ) -> "Session":
        """Record a tool result. See :meth:`AgentTrace.tool_result`."""

        self.trace.tool_result(name, output, call_id=call_id, is_error=is_error)
        return self

    def model(
        self,
        *,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        content: str = "",
        latency_ms: Optional[float] = None,
        finish_reason: Optional[str] = None,
    ) -> "Session":
        """Record a model completion on the trace and the usage tracker.

        Token counts are required. Use :meth:`track` to measure latency around
        a call you are about to make.
        """

        self.usage.record(
            model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
        )
        try:
            self.trace.model_call(
                model,
                content,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                latency_ms=latency_ms,
                finish_reason=finish_reason,
            )
        except Exception:
            self.usage.records.pop()
            raise
        return self

    def track(self, model: str) -> "SessionCall":
        """Measure one live call and record tokens when the block ends.

        Call :meth:`SessionCall.tokens` with the provider usage before the
        block exits. Missing counts raise, and no usage row is written.
        """

        return SessionCall(self, model)

    def api_call(
        self,
        *,
        method: str,
        url: str,
        status: Optional[int] = None,
        request_headers: Optional[Mapping[str, Any]] = None,
        request_body: Any = None,
        response_headers: Optional[Mapping[str, Any]] = None,
        response_body: Any = None,
        elapsed_ms: Optional[float] = None,
        error: Optional[str] = None,
    ) -> "Session":
        """Record an HTTP exchange. Secrets are redacted. See :class:`APIDebugger`."""

        self.api.record(
            method=method,
            url=url,
            status=status,
            request_headers=request_headers,
            request_body=request_body,
            response_headers=response_headers,
            response_body=response_body,
            elapsed_ms=elapsed_ms,
            error=error,
        )
        return self

    def observe_openai(self, response: Mapping[str, Any], *, latency_ms: Optional[float] = None) -> "Session":
        """Record an OpenAI Chat Completions body already in memory.

        When the body includes a model and usage counts, those counts are
        added to the usage tracker as given. They are not estimated.
        """

        observed = apply_openai_chat_response(self.trace, response, latency_ms=latency_ms)
        self._record_observed_usage(observed, latency_ms)
        return self

    def observe_openai_messages(self, messages: list[Any]) -> "Session":
        """Record an OpenAI message list. No usage is invented for transcripts."""

        apply_openai_messages(self.trace, messages)
        return self

    def observe_anthropic(self, response: Mapping[str, Any], *, latency_ms: Optional[float] = None) -> "Session":
        """Record an Anthropic Messages body already in memory."""

        observed = apply_anthropic_message(self.trace, response, latency_ms=latency_ms)
        self._record_observed_usage(observed, latency_ms)
        return self

    def succeed(self) -> "Session":
        """Mark the run succeeded."""

        self.trace.succeed()
        return self

    def fail(self, reason: str) -> "Session":
        """Mark the run failed."""

        self.trace.fail(reason)
        return self

    def report(self) -> str:
        """Render the trace, usage, and API exchanges."""

        return render_report(self.trace, self.usage, self.api)

    def _record_observed_usage(self, observed: ProviderUsage, latency_ms: Optional[float]) -> None:
        if observed.failure:
            return
        if observed.model is None or observed.prompt_tokens is None or observed.completion_tokens is None:
            return
        self.usage.record(
            observed.model,
            prompt_tokens=observed.prompt_tokens,
            completion_tokens=observed.completion_tokens,
            latency_ms=latency_ms,
        )


class SessionCall:
    """Context manager returned by :meth:`Session.track`."""

    def __init__(self, session: Session, model: str) -> None:
        self.session = session
        self.model = model
        self.prompt_tokens: Optional[int] = None
        self.completion_tokens: Optional[int] = None
        self.content = ""
        self.finish_reason: Optional[str] = None
        self._started = 0.0

    def tokens(self, *, prompt: int, completion: int) -> "SessionCall":
        """Set provider token counts for this timed call."""

        self.prompt_tokens = prompt
        self.completion_tokens = completion
        return self

    def response(self, content: str) -> "SessionCall":
        """Store assistant text on the model event written when the block exits."""

        self.content = content
        return self

    def stopped(self, reason: str) -> "SessionCall":
        """Store a finish reason such as ``stop`` or ``tool_calls``."""

        self.finish_reason = reason
        return self

    def __enter__(self) -> "SessionCall":
        self._started = time.perf_counter()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        if exc_type is not None:
            return False
        if self.prompt_tokens is None or self.completion_tokens is None:
            from agentcheck.errors import UsageError

            raise UsageError(
                "tracked call is missing tokens(); call tokens(prompt=..., completion=...) before the block ends"
            )
        elapsed = (time.perf_counter() - self._started) * 1000.0
        self.session.model(
            model=self.model,
            content=self.content,
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            latency_ms=elapsed,
            finish_reason=self.finish_reason,
        )
        return False
