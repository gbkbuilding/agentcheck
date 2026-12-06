"""Print the installed AgentCheck version."""

from __future__ import annotations

from agentcheck import __version__


def main() -> None:
    print(f"agentcheck {__version__}")


if __name__ == "__main__":
    main()
