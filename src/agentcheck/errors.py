"""Exception types raised by AgentCheck.

Every public failure subclasses ``AssertionError`` so pytest reports it as a
failed assertion rather than an unexpected error.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Sequence

if TYPE_CHECKING:
    from agentcheck.api import APIDiagnosis
    from agentcheck.schema import SchemaIssue


class AgentCheckError(AssertionError):
    """Base class for failures raised by AgentCheck."""


class ToolAssertionError(AgentCheckError):
    """A tool-call or agent-behavior assertion failed."""


class SchemaDefinitionError(AgentCheckError):
    """The JSON Schema document itself is malformed or uses an unsupported keyword."""


class SchemaError(AgentCheckError):
    """Structured output did not match its schema."""

    def __init__(self, message: str, *, issues: Optional[Sequence["SchemaIssue"]] = None) -> None:
        super().__init__(message)
        self.issues = list(issues or [])


class APIDebugError(AgentCheckError):
    """One or more recorded API exchanges were classified as errors."""

    def __init__(self, message: str, *, diagnoses: Optional[Sequence["APIDiagnosis"]] = None) -> None:
        super().__init__(message)
        self.diagnoses = list(diagnoses or [])


class UsageError(AgentCheckError):
    """Token, latency, or price input could not be recorded."""
