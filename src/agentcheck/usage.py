"""Latency, token, and cost tracking for model calls.

Token counts are whatever the caller supplies, usually the provider usage
object. :func:`estimate_tokens` is a separate sizing helper and is never
applied automatically. Cost is computed only when a price is configured.
Unknown models stay unpriced.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Mapping, Optional

from agentcheck._format import format_ms, format_usd
from agentcheck.errors import UsageError
from agentcheck.pricing import DEFAULT_PRICES, PRICES_REVIEWED, ModelPrice, resolve_price

__all__ = [
    "PRICES_REVIEWED",
    "ModelPrice",
    "UsageCall",
    "UsageRecord",
    "UsageSummary",
    "UsageTracker",
    "estimate_tokens",
]


def estimate_tokens(text: str) -> int:
    """Estimate a token count at about four characters per token.

    The result is a rough size check for a prompt before a provider returns
    usage. It is not a model tokenizer and it is not a billed token count.
    """

    if not isinstance(text, str):
        raise UsageError("estimate_tokens expects a string")
    if text == "":
        return 0
    return max(1, (len(text) + 3) // 4)


@dataclass
class UsageRecord:
    """One recorded model call."""

    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: Optional[float]
    cost_usd: Optional[Decimal]
    priced_as: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> dict[str, Any]:
        """Serialize the record. Money is a decimal string, not a float."""

        return {
            "model": self.model,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "latency_ms": self.latency_ms,
            "cost_usd": None if self.cost_usd is None else format(self.cost_usd, "f"),
            "priced_as": self.priced_as,
            "metadata": dict(self.metadata),
        }


@dataclass
class ModelUsage:
    """Aggregated usage for a single model id."""

    model: str
    calls: int
    prompt_tokens: int
    completion_tokens: int
    cost_usd: Optional[Decimal]
    cost_complete: bool

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class UsageSummary:
    """Totals across every record in a tracker."""

    calls: int
    prompt_tokens: int
    completion_tokens: int
    cost_usd: Optional[Decimal]
    cost_complete: bool
    unpriced_models: list[str]
    latency_ms_total: Optional[float]
    latency_ms_mean: Optional[float]
    latency_ms_min: Optional[float]
    latency_ms_max: Optional[float]
    latency_samples: int
    latency_ms_p95: Optional[float]
    by_model: dict[str, ModelUsage]
    prices_reviewed: str = PRICES_REVIEWED

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> dict[str, Any]:
        """Serialize the summary. Money is a decimal string, not a float."""

        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": None if self.cost_usd is None else format(self.cost_usd, "f"),
            "cost_complete": self.cost_complete,
            "unpriced_models": list(self.unpriced_models),
            "latency_ms_total": self.latency_ms_total,
            "latency_ms_mean": self.latency_ms_mean,
            "latency_ms_min": self.latency_ms_min,
            "latency_ms_max": self.latency_ms_max,
            "latency_samples": self.latency_samples,
            "latency_ms_p95": self.latency_ms_p95,
            "prices_reviewed": self.prices_reviewed,
            "by_model": {
                name: {
                    "calls": row.calls,
                    "prompt_tokens": row.prompt_tokens,
                    "completion_tokens": row.completion_tokens,
                    "total_tokens": row.total_tokens,
                    "cost_usd": None if row.cost_usd is None else format(row.cost_usd, "f"),
                    "cost_complete": row.cost_complete,
                }
                for name, row in self.by_model.items()
            },
        }

    def format(self) -> str:
        """Return a multi-line usage report."""

        if self.calls == 0:
            return "Usage: no model calls recorded\n"
        lines = [
            "Usage:",
            f"  calls: {self.calls}",
            f"  tokens: {self.prompt_tokens} prompt + {self.completion_tokens} completion = {self.total_tokens}",
        ]
        if self.cost_usd is None:
            lines.append("  cost: unavailable (no priced calls)")
        else:
            note = ""
            if not self.cost_complete:
                note = " (incomplete, unpriced models: " + ", ".join(self.unpriced_models) + ")"
            lines.append(f"  cost: {format_usd(self.cost_usd)}{note}")
            lines.append(f"  price table reviewed: {self.prices_reviewed}")
        if self.latency_ms_mean is None or self.latency_ms_min is None or self.latency_ms_max is None:
            lines.append("  latency: not recorded")
        else:
            text = (
                f"  latency: mean {format_ms(self.latency_ms_mean)}, "
                f"min {format_ms(self.latency_ms_min)}, "
                f"max {format_ms(self.latency_ms_max)}"
            )
            if self.latency_ms_p95 is not None:
                text += f", p95 {format_ms(self.latency_ms_p95)}"
            if self.latency_samples != self.calls:
                text += f" ({self.latency_samples} of {self.calls} calls timed)"
            lines.append(text)
        for name, row in self.by_model.items():
            if row.cost_usd is None:
                cost = "unpriced"
            elif row.cost_complete:
                cost = format_usd(row.cost_usd)
            else:
                cost = format_usd(row.cost_usd) + ", incomplete"
            lines.append(f"  {name}: {row.calls} calls, {row.total_tokens} tokens, {cost}")
        return "\n".join(lines) + "\n"


class UsageTracker:
    """Collect model calls and summarize tokens, latency, and cost."""

    def __init__(
        self,
        prices: Optional[Mapping[str, ModelPrice]] = None,
        *,
        replace_defaults: bool = False,
        strict: bool = False,
    ) -> None:
        """Create a tracker.

        ``prices`` overlays :data:`agentcheck.pricing.DEFAULT_PRICES` unless
        ``replace_defaults`` is true. With ``strict=True``, recording an
        unknown model raises :class:`UsageError` instead of storing an
        unpriced call.
        """

        custom = dict(prices or {})
        for name, item in custom.items():
            if not isinstance(item, ModelPrice):
                raise UsageError(f"price for {name} must be a ModelPrice")
        if replace_defaults:
            self.prices = custom
        else:
            self.prices = {**DEFAULT_PRICES, **custom}
        self.strict = strict
        self.records: list[UsageRecord] = []

    def record(
        self,
        model: str,
        *,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: Optional[float] = None,
        **metadata: Any,
    ) -> UsageRecord:
        """Append one call.

        ``prompt_tokens`` and ``completion_tokens`` are required. This method
        does not estimate them from text.
        """

        if not isinstance(model, str) or not model.strip():
            raise UsageError("model must be a non-empty string")
        prompt_tokens = _non_negative_int(prompt_tokens, "prompt_tokens")
        completion_tokens = _non_negative_int(completion_tokens, "completion_tokens")
        if latency_ms is not None:
            if isinstance(latency_ms, bool) or not isinstance(latency_ms, (int, float)):
                raise UsageError("latency_ms must be a number")
            if latency_ms < 0:
                raise UsageError("latency_ms must be greater than or equal to zero")
            latency_ms = float(latency_ms)
        priced_as, price = _lookup(model, self.prices)
        if price is None and self.strict:
            raise UsageError(
                f"no price configured for model {model!r}. Pass prices= or record it as unpriced with strict=False."
            )
        cost = None if price is None else price.cost(prompt_tokens, completion_tokens)
        item = UsageRecord(
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            cost_usd=cost,
            priced_as=priced_as,
            metadata=dict(metadata),
        )
        self.records.append(item)
        return item

    def track(self, model: str) -> "UsageCall":
        """Time one call. Set tokens with :meth:`UsageCall.tokens` before exit.

        Leaving the block without token counts raises :class:`UsageError` and
        does not record a call. An exception inside the block is not swallowed
        and does not record a call.
        """

        return UsageCall(self, model)

    def summary(self) -> UsageSummary:
        """Aggregate every recorded call."""

        prompt = 0
        completion = 0
        cost = Decimal(0)
        priced_calls = 0
        unpriced: list[str] = []
        latencies: list[float] = []
        grouped: dict[str, list[UsageRecord]] = {}
        for item in self.records:
            prompt += item.prompt_tokens
            completion += item.completion_tokens
            grouped.setdefault(item.model, []).append(item)
            if item.cost_usd is None:
                if item.model not in unpriced:
                    unpriced.append(item.model)
            else:
                cost += item.cost_usd
                priced_calls += 1
            if item.latency_ms is not None:
                latencies.append(item.latency_ms)
        by_model: dict[str, ModelUsage] = {}
        for name, rows in grouped.items():
            row_cost = Decimal(0)
            row_priced = 0
            for row in rows:
                if row.cost_usd is None:
                    continue
                row_cost += row.cost_usd
                row_priced += 1
            by_model[name] = ModelUsage(
                model=name,
                calls=len(rows),
                prompt_tokens=sum(row.prompt_tokens for row in rows),
                completion_tokens=sum(row.completion_tokens for row in rows),
                cost_usd=None if row_priced == 0 else row_cost,
                cost_complete=row_priced == len(rows),
            )
        if not latencies:
            latency_total = latency_mean = latency_min = latency_max = latency_p95 = None
        else:
            latency_total = float(sum(latencies))
            latency_mean = latency_total / len(latencies)
            latency_min = min(latencies)
            latency_max = max(latencies)
            latency_p95 = _percentile(latencies, 95) if len(latencies) >= 2 else None
        return UsageSummary(
            calls=len(self.records),
            prompt_tokens=prompt,
            completion_tokens=completion,
            cost_usd=None if priced_calls == 0 else cost,
            cost_complete=priced_calls == len(self.records) and len(self.records) > 0,
            unpriced_models=unpriced,
            latency_ms_total=latency_total,
            latency_ms_mean=latency_mean,
            latency_ms_min=latency_min,
            latency_ms_max=latency_max,
            latency_samples=len(latencies),
            latency_ms_p95=latency_p95,
            by_model=by_model,
        )

    def ingest(self, trace: Any) -> list[UsageRecord]:
        """Copy model events that already include token counts.

        Events without ``prompt_tokens`` or ``completion_tokens`` are skipped.
        Counts are not estimated from the response text.
        """

        created: list[UsageRecord] = []
        for call in getattr(trace, "model_calls", []):
            if call.prompt_tokens is None or call.completion_tokens is None:
                continue
            created.append(
                self.record(
                    call.model,
                    prompt_tokens=call.prompt_tokens,
                    completion_tokens=call.completion_tokens,
                    latency_ms=call.latency_ms,
                )
            )
        return created


class UsageCall:
    """Context manager returned by :meth:`UsageTracker.track`."""

    def __init__(self, tracker: UsageTracker, model: str) -> None:
        self.tracker = tracker
        self.model = model
        self.prompt_tokens: Optional[int] = None
        self.completion_tokens: Optional[int] = None
        self.metadata: dict[str, Any] = {}
        self._started = 0.0
        self.record: Optional[UsageRecord] = None

    def tokens(self, *, prompt: int, completion: int) -> "UsageCall":
        """Set the provider token counts for this call."""

        self.prompt_tokens = prompt
        self.completion_tokens = completion
        return self

    def __enter__(self) -> "UsageCall":
        self._started = time.perf_counter()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        if exc_type is not None:
            return False
        if self.prompt_tokens is None or self.completion_tokens is None:
            raise UsageError(
                "tracked call is missing tokens(); call tokens(prompt=..., completion=...) before the block ends"
            )
        elapsed = (time.perf_counter() - self._started) * 1000.0
        self.record = self.tracker.record(
            self.model,
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            latency_ms=elapsed,
            **self.metadata,
        )
        return False


def _lookup(model: str, prices: Mapping[str, ModelPrice]) -> tuple[Optional[str], Optional[ModelPrice]]:
    if model in prices:
        return model, prices[model]
    price = resolve_price(model, prices)
    if price is None:
        return None, None
    for name, item in prices.items():
        if item is price:
            return name, item
    return None, price


def _non_negative_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise UsageError(f"{label} must be an integer")
    if value < 0:
        raise UsageError(f"{label} must be greater than or equal to zero")
    return value


def _percentile(values: list[float], pct: float) -> float:
    """Linear-interpolation percentile of the recorded samples.

    This describes the calls already stored on the tracker. It is not a
    confidence interval and it is not a forecast.
    """

    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (pct / 100.0)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    fraction = rank - low
    return ordered[low] * (1.0 - fraction) + ordered[high] * fraction
