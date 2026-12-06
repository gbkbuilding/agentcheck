"""Text reports for a trace, a usage tracker, and an API debugger."""

from __future__ import annotations

from collections import Counter
from typing import Any, Optional

from agentcheck._format import format_ms, format_usd
from agentcheck.api import OK, APIDebugger, diagnose
from agentcheck.trace import AgentTrace
from agentcheck.usage import UsageTracker


def render_report(
    trace: AgentTrace,
    usage: Optional[UsageTracker] = None,
    api: Optional[APIDebugger] = None,
) -> str:
    """Render a multi-line report.

    The report includes only values stored on the given objects. It does not
    fill in latency, token counts, or cost that were not recorded.
    """

    lines = [
        f"AgentCheck report: {trace.name}",
        f"Status: {trace.status}",
    ]
    if trace.failure_reason:
        lines.append(f"Failure: {trace.failure_reason}")
    lines.append(f"Events: {len(trace.events)}")
    calls = trace.tool_calls
    if calls:
        lines.append("Tools:")
        counts = Counter(call.name for call in calls)
        for name, count in counts.items():
            lines.append(f"  {name}: {count}")
    else:
        lines.append("Tools: none")
    if trace.metadata:
        lines.append("Metadata: " + ", ".join(f"{key}={value}" for key, value in trace.metadata.items()))
    if usage is not None and usage.records:
        summary = usage.summary()
        lines.append("Usage:")
        lines.append(f"  calls: {summary.calls}")
        lines.append(
            f"  tokens: {summary.prompt_tokens} prompt + {summary.completion_tokens} completion = {summary.total_tokens}"
        )
        if summary.cost_usd is None:
            lines.append("  cost: unavailable (no priced calls)")
        else:
            note = ""
            if not summary.cost_complete:
                note = " (incomplete, unpriced models: " + ", ".join(summary.unpriced_models) + ")"
            lines.append(f"  cost: {format_usd(summary.cost_usd)}{note}")
            lines.append(f"  price table reviewed: {summary.prices_reviewed}")
        if summary.latency_ms_mean is None or summary.latency_ms_min is None or summary.latency_ms_max is None:
            lines.append("  latency: not recorded")
        else:
            text = (
                f"  latency: mean {format_ms(summary.latency_ms_mean)}, "
                f"min {format_ms(summary.latency_ms_min)}, "
                f"max {format_ms(summary.latency_ms_max)}"
            )
            if summary.latency_ms_p95 is not None:
                text += f", p95 {format_ms(summary.latency_ms_p95)}"
            if summary.latency_samples != summary.calls:
                text += f" ({summary.latency_samples} of {summary.calls} calls timed)"
            lines.append(text)
        for name, row in summary.by_model.items():
            if row.cost_usd is None:
                cost = "unpriced"
            else:
                cost = format_usd(row.cost_usd)
            lines.append(f"  {name}: {row.calls} calls, {row.total_tokens} tokens, {cost}")
    if api is not None and api.exchanges:
        lines.append("API:")
        for exchange in api.exchanges:
            diagnosis = diagnose(exchange)
            status: Any = exchange.status if exchange.status is not None else "-"
            elapsed = format_ms(exchange.elapsed_ms) if exchange.elapsed_ms is not None else "n/a"
            lines.append(f"  {exchange.method} {exchange.url}  {status}  {elapsed}  {diagnosis.category}")
            if diagnosis.category != OK:
                lines.append(f"    {diagnosis.summary}")
                lines.append(f"    hint: {diagnosis.hint}")
    return "\n".join(lines) + "\n"
