"""Pytest fixtures for AgentCheck.

The plugin registers itself through the ``pytest11`` entry point. When the
package is not installed, ``tests/conftest.py`` registers this module so the
fixtures still exist.
"""

from __future__ import annotations

from typing import Any

import pytest

from agentcheck.api import APIDebugger
from agentcheck.session import Session
from agentcheck.trace import AgentTrace
from agentcheck.usage import UsageTracker


def pytest_configure(config: Any) -> None:
    """Register the ``agentcheck`` marker."""

    config.addinivalue_line(
        "markers",
        "agentcheck: a test that exercises agent behavior, schema, API, or usage checks",
    )


@pytest.fixture
def agent_trace() -> AgentTrace:
    """Empty trace named ``test``."""

    return AgentTrace("test")


@pytest.fixture
def usage_tracker() -> UsageTracker:
    """Usage tracker with the built-in price table."""

    return UsageTracker()


@pytest.fixture
def api_debugger() -> APIDebugger:
    """Empty API debugger."""

    return APIDebugger()


@pytest.fixture
def agent_session() -> Session:
    """Empty session named ``test``."""

    return Session("test")
