#!/usr/bin/env python3
"""Explain a rate limit and a context-length error from recorded responses."""

from agentcheck import APIDebugError, APIDebugger, explain_error, format_exchange

RATE_LIMIT = {
    "error": {
        "message": "Rate limit reached for gpt-4o-mini",
        "type": "rate_limit_error",
        "code": "rate_limit_exceeded",
    }
}

CONTEXT = {
    "error": {
        "message": "This model's maximum context length was exceeded",
        "type": "invalid_request_error",
        "code": "context_length_exceeded",
    }
}


def main() -> None:
    debugger = APIDebugger()
    limited = debugger.record(
        method="POST",
        url="https://api.openai.com/v1/chat/completions?api_key=sk-live-secret",
        status=429,
        request_headers={"Authorization": "Bearer sk-live-secret"},
        request_body={"model": "gpt-4o-mini", "api_key": "sk-live-secret"},
        response_headers={"retry-after": "8", "x-request-id": "req_example"},
        response_body=RATE_LIMIT,
        elapsed_ms=90,
    )
    context = explain_error(400, CONTEXT, url="https://api.openai.com/v1/chat/completions")

    assert limited.request_headers["Authorization"] == "***"
    assert limited.request_body["api_key"] == "***"
    assert "sk-live-secret" not in limited.url
    assert "api_key=%2A%2A%2A" in limited.url or "api_key=***" in limited.url
    diagnosis = limited.diagnose()
    assert diagnosis.category == "rate_limit"
    assert diagnosis.retryable
    assert diagnosis.provider == "openai"
    assert diagnosis.retry_after == "8"
    assert context.category == "context_length"
    assert not context.retryable

    print(format_exchange(limited), end="")
    print(context.summary)
    print("hint:", context.hint)
    debugger.raise_for_errors()
    raise SystemExit("raise_for_errors should have failed")


if __name__ == "__main__":
    try:
        main()
    except APIDebugError as exc:
        if "rate_limit" not in str(exc):
            raise
        print("api debug example passed")
