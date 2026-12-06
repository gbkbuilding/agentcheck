"""Default model prices and lookup.

The bundled numbers are public list prices reviewed on 2025-12-01. They are a
convenience for local tests and reports. They are not an invoice. Vendor prices
change, and a model that is missing from the table is left unpriced rather than
assigned a guessed rate. Pass your own :class:`ModelPrice` values for anything
you bill against.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Mapping, Optional

from agentcheck.errors import UsageError

PRICES_REVIEWED = "2025-12-01"


@dataclass(frozen=True)
class ModelPrice:
    """USD price per one million tokens."""

    input_per_million: Decimal
    output_per_million: Decimal

    def __post_init__(self) -> None:
        input_price = _decimal(self.input_per_million, "input_per_million")
        output_price = _decimal(self.output_per_million, "output_per_million")
        if input_price < 0 or output_price < 0:
            raise UsageError("model prices must be greater than or equal to zero")
        object.__setattr__(self, "input_per_million", input_price)
        object.__setattr__(self, "output_per_million", output_price)

    def cost(self, prompt_tokens: int, completion_tokens: int) -> Decimal:
        """Return the USD cost of one call at this price."""

        prompt = Decimal(prompt_tokens)
        completion = Decimal(completion_tokens)
        million = Decimal(1_000_000)
        return (prompt * self.input_per_million + completion * self.output_per_million) / million


def _decimal(value: Decimal | int | str | float, label: str) -> Decimal:
    try:
        return Decimal(str(value))
    except Exception as exc:  # Decimal raises several subclasses
        raise UsageError(f"{label} is not a number") from exc


def _price(input_per_million: str, output_per_million: str) -> ModelPrice:
    return ModelPrice(input_per_million, output_per_million)


# Keys are canonical model ids. A dated snapshot such as
# "gpt-4o-mini-2024-07-18" matches the longest canonical id that is a
# hyphen-prefix of the requested name.
DEFAULT_PRICES: dict[str, ModelPrice] = {
    "gpt-4o": _price("2.50", "10"),
    "gpt-4o-mini": _price("0.15", "0.60"),
    "gpt-4.1": _price("2", "8"),
    "gpt-4.1-mini": _price("0.40", "1.60"),
    "gpt-4.1-nano": _price("0.10", "0.40"),
    "gpt-4-turbo": _price("10", "30"),
    "gpt-3.5-turbo": _price("0.50", "1.50"),
    "o1": _price("15", "60"),
    "o1-mini": _price("1.10", "4.40"),
    "o3-mini": _price("1.10", "4.40"),
    "claude-3-5-sonnet": _price("3", "15"),
    "claude-3-5-haiku": _price("0.80", "4"),
    "claude-3-opus": _price("15", "75"),
    "claude-3-haiku": _price("0.25", "1.25"),
    "claude-sonnet-4": _price("3", "15"),
    "claude-opus-4": _price("15", "75"),
}


def resolve_price(model: str, prices: Optional[Mapping[str, ModelPrice]] = None) -> Optional[ModelPrice]:
    """Return the price for ``model``.

    Exact ids win. Otherwise the longest configured id that is followed by a
    hyphen in ``model`` wins, so dated snapshots share the family price.
    ``gpt-4o-mini-2024-07-18`` matches ``gpt-4o-mini``, and ``gpt-4o`` does not
    steal that match. Returns ``None`` when nothing matches.
    """

    table = DEFAULT_PRICES if prices is None else prices
    if model in table:
        return table[model]
    best_name: Optional[str] = None
    best: Optional[ModelPrice] = None
    for name, item in table.items():
        if model.startswith(name + "-") and (best_name is None or len(name) > len(best_name)):
            best_name = name
            best = item
    return best
