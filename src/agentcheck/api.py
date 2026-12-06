"""Record HTTP exchanges and explain provider failures.

The debugger never sends a request. Callers hand it a response they already
received, or the status and body they already parsed. Secret header values,
secret JSON fields, and secret query parameters are replaced with ``***``
before they are stored.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import Any, Mapping, Optional
from urllib.parse import parse_qsl, urlsplit, urlunsplit, urlencode

from agentcheck._format import display, format_ms
from agentcheck.errors import APIDebugError

AUTH = "authentication"
PERMISSION = "permission"
NOT_FOUND = "not_found"
RATE_LIMIT = "rate_limit"
QUOTA = "quota"
INVALID_REQUEST = "invalid_request"
CONTEXT_LENGTH = "context_length"
CONTENT_FILTER = "content_filter"
SERVER = "server"
TIMEOUT = "timeout"
NETWORK = "network"
REDIRECT = "redirect"
OK = "ok"
UNKNOWN = "unknown"

_SECRET_HEADERS = {
    "authorization",
    "proxy-authorization",
    "x-api-key",
    "api-key",
    "x-api-token",
    "cookie",
    "set-cookie",
}
_SECRET_FIELDS = {
    "api_key",
    "apikey",
    "api-key",
    "access_token",
    "refresh_token",
    "token",
    "secret",
    "password",
    "authorization",
    "client_secret",
}
_SECRET_QUERY = _SECRET_FIELDS | {"key"}
_REQUEST_ID_HEADERS = ("x-request-id", "request-id", "x-requestid", "cf-ray")


@dataclass(frozen=True)
class APIDiagnosis:
    """Classification of one HTTP exchange."""

    category: str
    summary: str
    hint: str
    provider: str
    status: Optional[int]
    retryable: bool
    retry_after: Optional[str] = None
    code: Optional[str] = None


@dataclass
class HTTPExchange:
    """One request and response pair, with secrets already redacted."""

    method: str
    url: str
    status: Optional[int] = None
    request_headers: Optional[dict[str, str]] = None
    request_body: Any = None
    response_headers: Optional[dict[str, str]] = None
    response_body: Any = None
    elapsed_ms: Optional[float] = None
    error: Optional[str] = None

    def __post_init__(self) -> None:
        self.method = self.method.upper()
        self.request_headers = self.request_headers or {}
        self.response_headers = self.response_headers or {}

    def diagnose(self) -> APIDiagnosis:
        """Classify this exchange."""

        return diagnose(self)


class APIDebugger:
    """Collect exchanges and render a debugging report."""

    def __init__(self) -> None:
        self.exchanges: list[HTTPExchange] = []

    def record(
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
    ) -> HTTPExchange:
        """Store one exchange.

        Headers, JSON bodies, and query parameters are copied and redacted.
        The caller's objects are not modified.
        """

        if elapsed_ms is not None and elapsed_ms < 0:
            raise APIDebugError("elapsed_ms must be greater than or equal to zero")
        exchange = HTTPExchange(
            method=method,
            url=redact_url(url),
            status=status,
            request_headers=redact_headers(request_headers),
            request_body=redact_body(request_body),
            response_headers=redact_headers(response_headers),
            response_body=redact_body(response_body),
            elapsed_ms=elapsed_ms,
            error=error,
        )
        self.exchanges.append(exchange)
        return exchange

    def record_response(self, response: Any, *, elapsed_ms: Optional[float] = None) -> HTTPExchange:
        """Record a duck-typed HTTP response.

        The object may be a ``requests`` or ``httpx`` response. Used attributes,
        when present, are ``request.method``, ``request.url``, ``status_code``
        (or ``status``), ``headers``, ``text`` (or ``content``), and
        ``elapsed``. The body is read from memory; this does not rewind a
        streaming response that has not been read yet.
        """

        request = getattr(response, "request", None)
        method = str(getattr(request, "method", None) or "GET")
        url = str(getattr(request, "url", None) or "")
        status = getattr(response, "status_code", None)
        if status is None:
            status = getattr(response, "status", None)
        if elapsed_ms is None:
            delta = getattr(response, "elapsed", None)
            if delta is not None and hasattr(delta, "total_seconds"):
                elapsed_ms = delta.total_seconds() * 1000.0
        return self.record(
            method=method,
            url=url,
            status=status,
            request_headers=_header_mapping(getattr(request, "headers", None)),
            request_body=_request_body(request),
            response_headers=_header_mapping(getattr(response, "headers", None)),
            response_body=_response_body(response),
            elapsed_ms=elapsed_ms,
        )

    def record_exception(
        self,
        exc: BaseException,
        *,
        method: str,
        url: str,
        elapsed_ms: Optional[float] = None,
        request_headers: Optional[Mapping[str, Any]] = None,
        request_body: Any = None,
    ) -> HTTPExchange:
        """Record a client exception that produced no HTTP status."""

        return self.record(
            method=method,
            url=url,
            request_headers=request_headers,
            request_body=request_body,
            elapsed_ms=elapsed_ms,
            error=f"{type(exc).__name__}: {exc}",
        )

    def diagnoses(self) -> list[APIDiagnosis]:
        """Classify every recorded exchange."""

        return [diagnose(exchange) for exchange in self.exchanges]

    def report(self) -> str:
        """Return a short report. Failed exchanges include a next step."""

        if not self.exchanges:
            return "API: no exchanges recorded\n"
        lines = ["API:"]
        for exchange in self.exchanges:
            diagnosis = diagnose(exchange)
            lines.append(_summary_line(exchange, diagnosis))
            if diagnosis.category != OK:
                lines.append(f"    {diagnosis.summary}")
                lines.append(f"    hint: {diagnosis.hint}")
        return "\n".join(lines) + "\n"

    def detail(self) -> str:
        """Return a report that includes redacted bodies."""

        if not self.exchanges:
            return "API: no exchanges recorded\n"
        blocks = [format_exchange(exchange) for exchange in self.exchanges]
        return "\n".join(blocks)

    def raise_for_errors(self) -> None:
        """Raise :class:`APIDebugError` if any exchange is not a 2xx success."""

        failed = [item for item in self.diagnoses() if item.category != OK]
        if not failed:
            return
        lines = ["API exchanges need attention:"]
        for diagnosis in failed:
            lines.append(f"  [{diagnosis.category}] {diagnosis.summary}")
            lines.append(f"    hint: {diagnosis.hint}")
        raise APIDebugError("\n".join(lines), diagnoses=failed)


def diagnose(exchange: HTTPExchange) -> APIDiagnosis:
    """Classify an exchange without recording it."""

    provider = detect_provider(exchange.url, exchange.response_body)
    message, code = extract_error(exchange.response_body)
    if exchange.error and not message:
        message = exchange.error
    retry_after = _header(exchange.response_headers, "retry-after")
    status = exchange.status
    category, retryable, hint = _classify(status, code, message, exchange.error)
    if retry_after and category in (RATE_LIMIT, QUOTA, SERVER):
        hint = f"{hint} Retry-After: {retry_after}."
    request_id = _request_id(exchange.response_headers)
    if request_id and category != OK:
        hint = f"{hint} Request id: {request_id}."
    summary = _build_summary(provider, category, status, message, code)
    return APIDiagnosis(
        category=category,
        summary=summary,
        hint=hint,
        provider=provider,
        status=status,
        retryable=retryable,
        retry_after=retry_after,
        code=code,
    )


def explain_error(
    status: Optional[int],
    body: Any,
    *,
    method: str = "POST",
    url: str = "",
    error: Optional[str] = None,
) -> APIDiagnosis:
    """Classify a status code and body without constructing a debugger."""

    return diagnose(
        HTTPExchange(method=method, url=url, status=status, response_body=redact_body(body), error=error)
    )


def format_exchange(exchange: HTTPExchange) -> str:
    """Return a multi-line debug view of one redacted exchange."""

    diagnosis = diagnose(exchange)
    elapsed = format_ms(exchange.elapsed_ms) if exchange.elapsed_ms is not None else "n/a"
    status = exchange.status if exchange.status is not None else "-"
    lines = [
        f"{exchange.method} {exchange.url}",
        f"status: {status}    latency: {elapsed}    category: {diagnosis.category}",
        f"summary: {diagnosis.summary}",
        f"hint: {diagnosis.hint}",
    ]
    if exchange.request_headers:
        lines.append("request headers: " + display(exchange.request_headers, limit=400))
    if exchange.request_body is not None:
        lines.append("request body: " + display(exchange.request_body, limit=800))
    if exchange.response_headers:
        lines.append("response headers: " + display(exchange.response_headers, limit=400))
    if exchange.response_body is not None:
        lines.append("response body: " + display(exchange.response_body, limit=800))
    if exchange.error:
        lines.append("error: " + exchange.error)
    return "\n".join(lines) + "\n"


def detect_provider(url: str, body: Any = None) -> str:
    """Guess the API vendor from the URL, then from the error envelope."""

    host = urlsplit(url).netloc.lower()
    if host.endswith("api.openai.com") or host == "openai.com":
        return "openai"
    if "anthropic.com" in host:
        return "anthropic"
    if "googleapis.com" in host:
        return "google"
    if "groq.com" in host:
        return "groq"
    if "mistral.ai" in host:
        return "mistral"
    if "openrouter.ai" in host:
        return "openrouter"
    if isinstance(body, dict):
        error = body.get("error")
        if body.get("type") == "error" and isinstance(error, dict) and "type" in error:
            return "anthropic"
        if isinstance(error, dict) and ("code" in error or "type" in error) and "message" in error:
            return "openai"
    return "unknown"


def extract_error(body: Any) -> tuple[Optional[str], Optional[str]]:
    """Pull a message and machine code out of a provider error body."""

    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict):
            message = error.get("message") or error.get("msg")
            code = error.get("code") or error.get("type")
            return _as_text(message), _as_text(code)
        if isinstance(error, str):
            return error, _as_text(body.get("code") or body.get("type"))
        if body.get("message"):
            return _as_text(body.get("message")), _as_text(body.get("type") or body.get("code"))
    if isinstance(body, str) and body.strip():
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError:
            return body.strip()[:500], None
        return extract_error(parsed)
    return None, None


def redact_headers(headers: Optional[Mapping[str, Any]]) -> dict[str, str]:
    """Copy headers and replace secret values."""

    if not headers:
        return {}
    redacted: dict[str, str] = {}
    for key, value in dict(headers).items():
        text = value if isinstance(value, str) else str(value)
        if str(key).lower() in _SECRET_HEADERS:
            redacted[str(key)] = "***"
        else:
            redacted[str(key)] = text
    return redacted


def redact_body(body: Any) -> Any:
    """Return a deep copy of ``body`` with secret object keys replaced."""

    if body is None:
        return None
    try:
        cloned = copy.deepcopy(body)
    except Exception:
        return display(body, limit=800)
    return _redact_value(cloned)


def redact_url(url: str) -> str:
    """Replace secret query-parameter values and leave the rest of the URL."""

    if not url:
        return url
    parts = urlsplit(url)
    if not parts.query:
        return url
    pairs = parse_qsl(parts.query, keep_blank_values=True)
    cleaned = []
    for key, value in pairs:
        if key.lower() in _SECRET_QUERY:
            cleaned.append((key, "***"))
        else:
            cleaned.append((key, value))
    return urlunsplit(parts._replace(query=urlencode(cleaned)))


def _redact_value(value: Any) -> Any:
    if isinstance(value, dict):
        cleaned = {}
        for key, item in value.items():
            if str(key).lower() in _SECRET_FIELDS:
                cleaned[key] = "***"
            else:
                cleaned[key] = _redact_value(item)
        return cleaned
    if isinstance(value, list):
        return [_redact_value(item) for item in value]
    return value


def _classify(
    status: Optional[int],
    code: Optional[str],
    message: Optional[str],
    error: Optional[str],
) -> tuple[str, bool, str]:
    blob = " ".join(part.lower() for part in (code or "", message or "", error or "") if part)
    if status is not None and 200 <= status < 300:
        return OK, False, "The response status is in the 200 range."
    if status is None and error:
        if "timeout" in blob or "timed out" in blob:
            return TIMEOUT, True, "Increase the client timeout, or retry the request once with backoff."
        if _contains(blob, "connect", "connection", "name or service not known", "nodename", "network is unreachable"):
            return (
                NETWORK,
                True,
                "The request did not reach a complete HTTP response. Check DNS, the base URL, and the local network.",
            )
        return UNKNOWN, False, "The client raised before an HTTP status was available. Inspect the exception text in the exchange."
    if _contains(blob, "context_length", "context window", "maximum context", "too many tokens", "context_length_exceeded"):
        return (
            CONTEXT_LENGTH,
            False,
            "Shorten the prompt, drop older turns, or use a model with a larger context window.",
        )
    if _contains(blob, "content_policy", "content_filter", "content filter"):
        return (
            CONTENT_FILTER,
            False,
            "The provider rejected the prompt or completion on a content-policy check. Rephrase the input or inspect the moderation result.",
        )
    if _contains(blob, "insufficient_quota", "billing_hard_limit", "exceeded your current quota"):
        return QUOTA, False, "The account is out of quota. Check the provider billing page. Retrying will not help until the quota changes."
    if status == 429 or _contains(blob, "rate_limit", "rate limit", "too many requests"):
        return RATE_LIMIT, True, "The provider is throttling this client. Honor Retry-After when it is present, and slow the send rate."
    if status == 401 or _contains(blob, "invalid_api_key", "invalid api key", "incorrect api key"):
        return (
            AUTH,
            False,
            "Check the API key and the header that provider expects. OpenAI uses Authorization: Bearer. Anthropic uses x-api-key.",
        )
    if status == 403:
        return PERMISSION, False, "The key was recognized but is not allowed to call this model or project. Confirm the model id and the key's project access."
    if status == 404 or _contains(blob, "model_not_found", "model not found", "no such model"):
        return NOT_FOUND, False, "Check the model id and the endpoint path. A typo in the model name often shows up as 404."
    if status is not None and 300 <= status < 400:
        return REDIRECT, False, "The endpoint returned a redirect. Check the base URL; LLM APIs are not usually called through a redirect."
    if status == 408:
        return TIMEOUT, True, "The server timed out waiting for the request. Retry once, and send a smaller payload if the body is large."
    if status == 413:
        return INVALID_REQUEST, False, "The request body is too large. Reduce the prompt or the number of attached items."
    if status is not None and status >= 500:
        return SERVER, True, "The provider returned a server error. Retry with backoff. If it persists, check the provider status page and include the request id if you contact them."
    if status is not None and status >= 400:
        return INVALID_REQUEST, False, "The provider rejected the request body. Compare the payload with the API reference for this endpoint, including model name and parameter types."
    if status is None:
        return UNKNOWN, False, "No HTTP status was recorded. Attach the status code or the client exception."
    return UNKNOWN, False, "The status code did not match a known provider failure."


def _build_summary(
    provider: str,
    category: str,
    status: Optional[int],
    message: Optional[str],
    code: Optional[str],
) -> str:
    vendor = provider if provider != "unknown" else "HTTP"
    status_text = f" ({status})" if status is not None else ""
    label = category.replace("_", " ")
    head = f"{vendor} {label}{status_text}"
    if code and message:
        return f"{head}: {code}: {message}"
    if message:
        return f"{head}: {message}"
    if code:
        return f"{head}: {code}"
    return head


def _summary_line(exchange: HTTPExchange, diagnosis: APIDiagnosis) -> str:
    status = exchange.status if exchange.status is not None else "-"
    elapsed = format_ms(exchange.elapsed_ms) if exchange.elapsed_ms is not None else "n/a"
    return f"  {exchange.method} {exchange.url}  {status}  {elapsed}  {diagnosis.category}"


def _contains(blob: str, *needles: str) -> bool:
    return any(needle in blob for needle in needles)


def _header(headers: Optional[Mapping[str, str]], name: str) -> Optional[str]:
    if not headers:
        return None
    for key, value in headers.items():
        if key.lower() == name:
            return value
    return None


def _request_id(headers: Optional[Mapping[str, str]]) -> Optional[str]:
    for name in _REQUEST_ID_HEADERS:
        found = _header(headers, name)
        if found:
            return found
    return None


def _as_text(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _header_mapping(headers: Any) -> Optional[dict[str, str]]:
    if headers is None:
        return None
    if isinstance(headers, Mapping):
        return {str(key): str(value) for key, value in headers.items()}
    items = getattr(headers, "items", None)
    if callable(items):
        return {str(key): str(value) for key, value in items()}
    return None


def _request_body(request: Any) -> Any:
    if request is None:
        return None
    body = getattr(request, "content", None)
    if body is None:
        body = getattr(request, "body", None)
    return _decode_body(body)


def _response_body(response: Any) -> Any:
    text = getattr(response, "text", None)
    if isinstance(text, str):
        return _decode_body(text)
    content = getattr(response, "content", None)
    return _decode_body(content)


def _decode_body(body: Any) -> Any:
    if body is None:
        return None
    if isinstance(body, (dict, list)):
        return body
    if isinstance(body, bytes):
        try:
            body = body.decode("utf-8")
        except UnicodeDecodeError:
            return "<binary body>"
    if isinstance(body, str):
        stripped = body.strip()
        if not stripped:
            return ""
        if stripped[0] in "[{":
            try:
                return json.loads(stripped)
            except json.JSONDecodeError:
                return body
        return body
    return str(body)
