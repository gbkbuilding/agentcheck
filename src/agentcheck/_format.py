"""Small display helpers shared by reports and assertion messages."""

from __future__ import annotations

import json
from decimal import Decimal
from typing import Any


def display(value: Any, *, limit: int = 240) -> str:
    """Return a single-line preview of ``value`` for reports and errors."""

    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            text = repr(value)
    text = text.replace("\n", "\\n")
    if len(text) <= limit:
        return text
    return text[:limit] + "...(truncated)"


def format_ms(value: float) -> str:
    """Format a millisecond duration for a report line."""

    if abs(value) >= 100:
        return f"{value:.0f} ms"
    return f"{value:.1f} ms"


def format_usd(amount: Decimal) -> str:
    """Format a USD amount without pretending at sub-microdollar precision."""

    quantized = amount.quantize(Decimal("0.000001"))
    text = f"{quantized:.6f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    if "." not in text:
        text = text + ".00"
    else:
        fraction = text.split(".", 1)[1]
        if len(fraction) < 2:
            text = text + ("0" * (2 - len(fraction)))
    return "$" + text
