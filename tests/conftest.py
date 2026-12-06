"""Load the pytest plugin when the package is not installed as an entry point."""

from __future__ import annotations

from typing import Any


def pytest_configure(config: Any) -> None:
    if config.pluginmanager.has_plugin("agentcheck"):
        return
    from agentcheck import pytest_plugin

    config.pluginmanager.register(pytest_plugin, "agentcheck")
