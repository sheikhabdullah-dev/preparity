"""Compare the preprocessing behind two tensors that were made from the same image."""

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from preparity.recipe import LAYOUTS, TURNS, Recipe, from_layout
from preparity.recover import SETTLED, recover


@dataclass(frozen=True)
class Difference:
    step: str
    expected: str
    actual: str
    effect: float | None  # levels out of 255 that this step alone changes, or None if it changes the tensor's shape


@dataclass(frozen=True)
class Comparison:
    expected: Recipe
    actual: Recipe
    differences: tuple[Difference, ...]

    @property
    def same(self) -> bool:
        return self.expected.explains and self.actual.explains and not self.differences


# Each step: its name, the recipe's fields that hold it, and how to describe it.
STEPS: list[tuple[str, tuple[str, ...], Callable[[Recipe], str]]] = [
    ("turn", ("orientation",), lambda recipe: TURNS[recipe.orientation]),
    ("size", ("geometry", "padding"), lambda recipe: describe_size(recipe)),
    ("method", ("method", "rounding"), lambda recipe: f"{recipe.method.name} ({recipe.method.used_by})"),
    ("channels", ("channels",), lambda recipe: ", ".join(recipe.channels)),
    ("values", ("scale", "offset", "normalisation", "kind"), lambda recipe: recipe.normalisation),
    ("layout", ("layout",), lambda recipe: LAYOUTS[recipe.layout]),
]


def describe_size(recipe: Recipe) -> str:
    if recipe.padding is None:
        return str(recipe.geometry)
    levels = sorted({round(level) for level in recipe.padding})
    return f"{recipe.geometry} with level {', '.join(map(str, levels))}"


def compare(image: np.ndarray, expected: np.ndarray, actual: np.ndarray) -> Comparison:
    """Find the steps in which `actual` was made differently from `expected`, both from the same image."""
    right, wrong = recover(image, expected), recover(image, actual)
    differences = []
    if right.explains and wrong.explains:
        for name, fields, describe in STEPS:
            if all(getattr(right, field) == getattr(wrong, field) for field in fields):
                continue
            effect = _effect(image, right, replace(right, **{field: getattr(wrong, field) for field in fields}))
            if effect is None or effect > SETTLED:
                differences.append(Difference(name, describe(right), describe(wrong), effect))
    return Comparison(right, wrong, tuple(differences))


def _effect(image: np.ndarray, right: Recipe, changed: Recipe) -> float | None:
    if len(right.channels) != len(changed.channels) or len(changed.scale) != len(changed.channels):
        return None
    before, after = right(image), changed(image)
    if before.shape != after.shape:
        return None
    gap = from_layout(after.astype(np.float64) - before, right.layout) / np.abs(right.scale)
    return float(np.sqrt(np.mean(gap**2)))
