#!/usr/bin/env python3
"""Track tokens, latency, and cost. Unknown models stay unpriced."""

from decimal import Decimal

from agentcheck import ModelPrice, UsageTracker, estimate_tokens

REVIEWED = "2025-12-01"


def main() -> None:
    tracker = UsageTracker()
    priced = tracker.record(
        "gpt-4o-mini-2024-07-18",
        prompt_tokens=1_000_000,
        completion_tokens=0,
        latency_ms=300,
    )
    tracker.record(
        "gpt-4o-mini",
        prompt_tokens=80,
        completion_tokens=24,
        latency_ms=412,
    )
    unpriced = tracker.record(
        "local-llama",
        prompt_tokens=50,
        completion_tokens=10,
        latency_ms=20,
    )
    summary = tracker.summary()

    assert priced.priced_as == "gpt-4o-mini"
    assert priced.cost_usd == Decimal("0.15")
    assert unpriced.cost_usd is None
    assert summary.unpriced_models == ["local-llama"]
    assert summary.cost_complete is False
    assert summary.cost_usd == Decimal("0.15") + Decimal("0.0000264")
    assert summary.latency_samples == 3
    assert summary.latency_ms_p95 is not None
    assert summary.prices_reviewed == REVIEWED
    assert estimate_tokens("hello") == 2
    assert estimate_tokens("") == 0

    custom = UsageTracker(
        {"local-llama": ModelPrice("0.20", "0.20")},
        replace_defaults=True,
    )
    custom.record("local-llama", prompt_tokens=1_000_000, completion_tokens=0)
    assert custom.summary().cost_usd == Decimal("0.20")

    print(summary.format(), end="")
    print("usage example passed")


if __name__ == "__main__":
    main()
