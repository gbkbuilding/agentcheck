"""Test, monitor, and debug AI agent runs.

Record what an agent did, then assert on tool calls, validate structured
output, explain HTTP failures, and total token cost. AgentCheck does not call
a model and does not invent token counts.
"""

from __future__ import annotations

from agentcheck.adapters import apply_anthropic_message, apply_openai_chat_response, apply_openai_messages
from agentcheck.api import (
    APIDebugger,
    APIDiagnosis,
    HTTPExchange,
    diagnose,
    explain_error,
    format_exchange,
)
from agentcheck.errors import (
    APIDebugError,
    AgentCheckError,
    SchemaDefinitionError,
    SchemaError,
    ToolAssertionError,
    UsageError,
)
from agentcheck.expect import expect
from agentcheck.pricing import DEFAULT_PRICES, PRICES_REVIEWED, ModelPrice
from agentcheck.report import render_report
from agentcheck.schema import SchemaIssue, StructuredOutput, ValidationResult, assert_valid, validate_output
from agentcheck.session import Session
from agentcheck.trace import AgentTrace
from agentcheck.usage import UsageRecord, UsageSummary, UsageTracker, estimate_tokens

__version__ = "0.1.0"

__all__ = [
    "APIDebugError",
    "APIDebugger",
    "APIDiagnosis",
    "AgentCheckError",
    "AgentTrace",
    "DEFAULT_PRICES",
    "HTTPExchange",
    "ModelPrice",
    "PRICES_REVIEWED",
    "SchemaDefinitionError",
    "SchemaError",
    "SchemaIssue",
    "Session",
    "StructuredOutput",
    "ToolAssertionError",
    "UsageError",
    "UsageRecord",
    "UsageSummary",
    "UsageTracker",
    "ValidationResult",
    "apply_anthropic_message",
    "apply_openai_chat_response",
    "apply_openai_messages",
    "assert_valid",
    "diagnose",
    "estimate_tokens",
    "expect",
    "explain_error",
    "format_exchange",
    "render_report",
    "validate_output",
    "__version__",
]
