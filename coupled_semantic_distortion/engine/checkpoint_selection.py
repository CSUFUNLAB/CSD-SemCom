"""Validation-only checkpoint selection helpers."""

from __future__ import annotations

import math
from numbers import Number
from typing import Any


LEXICOGRAPHIC_SELECTION_ID = "validation_only_lexicographic_v1"
LEXICOGRAPHIC_EPS = 1e-6
LEXICOGRAPHIC_ORDER = (
    ("val_score", "max"),
    ("val_worst_group_acc", "max"),
    ("val_acc", "max"),
    ("val_loss", "min"),
)


def require_finite_number(record: dict[str, Any], field: str) -> float:
    if field not in record:
        raise KeyError(f"{LEXICOGRAPHIC_SELECTION_ID} requires missing field {field!r}")
    value = record[field]
    if isinstance(value, bool) or not isinstance(value, Number):
        raise TypeError(
            f"{LEXICOGRAPHIC_SELECTION_ID} field {field!r} must be numeric, "
            f"got {type(value).__name__}"
        )
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{LEXICOGRAPHIC_SELECTION_ID} field {field!r} must be finite")
    return value


def lexicographic_selection_tuple(record: dict[str, Any]) -> dict[str, float | int]:
    """Return the validated selection tuple recorded with a checkpoint."""

    epoch = require_finite_number(record, "epoch")
    if int(epoch) != epoch or int(epoch) < 1:
        raise ValueError(f"{LEXICOGRAPHIC_SELECTION_ID} requires positive integer epoch")
    values: dict[str, float | int] = {
        field: require_finite_number(record, field) for field, _direction in LEXICOGRAPHIC_ORDER
    }
    values["epoch"] = int(epoch)
    return values


def is_lexicographic_better(
    candidate: dict[str, Any],
    incumbent: dict[str, Any] | None,
    eps: float = LEXICOGRAPHIC_EPS,
) -> bool:
    """Compare validation summaries using Revision-1 lexicographic semantics.

    The order is:
    val_score -> val_worst_group_acc -> val_acc -> val_loss -> earliest epoch.
    No test, external, validation-CF, or last-checkpoint fields are consulted.
    """

    cand = lexicographic_selection_tuple(candidate)
    if incumbent is None:
        return True
    inc = lexicographic_selection_tuple(incumbent)
    for field, direction in LEXICOGRAPHIC_ORDER:
        delta = float(cand[field]) - float(inc[field])
        if abs(delta) <= eps:
            continue
        if direction == "max":
            return delta > eps
        if direction == "min":
            return delta < -eps
        raise ValueError(f"Unknown lexicographic direction {direction!r}")
    return int(cand["epoch"]) < int(inc["epoch"])


def lexicographic_metadata(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "selection_source": LEXICOGRAPHIC_SELECTION_ID,
        "selection_epsilon": LEXICOGRAPHIC_EPS,
        "selection_compare_order": [
            {"field": field, "direction": direction} for field, direction in LEXICOGRAPHIC_ORDER
        ],
        "selection_tuple": lexicographic_selection_tuple(record),
    }
