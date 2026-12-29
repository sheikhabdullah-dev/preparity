"""The command line: preparity IMAGE TENSOR [--expected TENSOR]"""

import argparse
import sys
from pathlib import Path

import numpy as np

import preparity
from preparity.compare import STEPS, Comparison, compare
from preparity.files import load_image, load_tensor, stored_image
from preparity.recipe import Recipe, turn
from preparity.recover import recover


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="preparity",
        description="Find out how an image was turned into a model's input tensor, from the numbers alone.",
        epilog="example: preparity photo.jpg app.npy --expected training.npy",
    )
    parser.add_argument("image", type=Path, help="the image that was preprocessed")
    parser.add_argument("tensor", type=Path, help="the model input made from it, as .npy or plain numbers")
    parser.add_argument("--expected", type=Path, metavar="TENSOR", help="the input that training code makes")
    parser.add_argument("--shape", type=_shape, help="for files of plain numbers, such as 1,3,224,224")
    parser.add_argument("--dtype", default="float32", help="for files of plain numbers (default: float32)")
    parser.add_argument("--version", action="version", version=preparity.__version__)
    options = parser.parse_args(arguments)
    try:
        image, stored = load_image(options.image), stored_image(options.image)
        tensor = _read(options.tensor, options)
        if options.expected is None:
            recipe = recover(image, tensor)
            print(_single(recipe, options, tensor, image, stored))
            return 0 if recipe.explains else 1
        comparison = compare(image, _read(options.expected, options), tensor)
    except (OSError, TypeError, ValueError) as error:
        print(f"preparity: {error}", file=sys.stderr)
        return 2
    print(_both(comparison, options, image, stored))
    return 0 if comparison.same else 1


def _shape(text: str) -> tuple[int, ...]:
    return tuple(int(side) for side in text.split(","))


def _read(path: Path, options) -> np.ndarray:
    return load_tensor(path, None if path.suffix == ".npy" else options.shape, options.dtype)


def _steps(recipe: Recipe) -> list[str]:
    return [f"  {name:<9} {describe(recipe)}" for name, _, describe in STEPS]


def _single(recipe: Recipe, options, tensor: np.ndarray, image: np.ndarray, stored: np.ndarray) -> str:
    what = f"{options.tensor.name} ({' x '.join(map(str, tensor.shape))}, {tensor.dtype})"
    if not recipe.explains:
        return "\n".join(
            [f"No known steps turn {options.image.name} into {what}.", "", "The closest:", *_closest(recipe)]
        )
    lines = [f"{what} was made from {options.image.name} with these steps:", "", *_steps(recipe), "", _fit(recipe)]
    if recipe.alternatives:
        names = "; ".join(method.name for method in recipe.alternatives)
        lines.append(f"Other methods fit this image as well: {names}.")
    hints = _hints(recipe, image, stored)
    return "\n".join([*lines, *(["", "Worth a look:"] if hints else []), *(f"- {hint}" for hint in hints)])


def _closest(recipe: Recipe) -> list[str]:
    return [*_steps(recipe), "", f"They miss the tensor by {recipe.error:.1f} levels out of 255."]


def _fit(recipe: Recipe) -> str:
    if recipe.exact:
        return f"Repeating them gives the tensor back to within {max(recipe.error, 0.01):.2f} levels out of 255."
    return (
        f"Repeating them misses the tensor by {recipe.error:.1f} levels out of 255, about what a different "
        "JPEG decoder changes."
    )


def _hints(recipe: Recipe, image: np.ndarray, stored: np.ndarray) -> list[str]:
    """Steps that are nearly always mistakes."""
    hints = []
    if np.array_equal(turn(image, recipe.orientation), stored) and not np.array_equal(image, stored):
        hints.append("The photo's EXIF rotation was ignored, so the model sees it turned.")
    if "read as" in recipe.layout:
        hints.append("The numbers were reshaped where they should have been transposed, so the picture is scrambled.")
    if "swapped" in recipe.normalisation:
        hints.append("The mean and std of red were used for blue, and the other way round.")
    if "twice" in recipe.normalisation or "without dividing" in recipe.normalisation:
        hints.append("The values are far outside the range that a model is trained on.")
    shrink = _shrink(recipe, image)
    if not recipe.method.smooths and shrink >= 2:
        hints.append(
            f"The image shrinks {shrink:.1f} times without smoothing, so most of its pixels are never looked at. "
            "Pillow, torchvision and OpenCV INTER_AREA smooth."
        )
    return hints


def _shrink(recipe: Recipe, image: np.ndarray) -> float:
    height, width = turn(image, recipe.orientation).shape[:2]
    if recipe.geometry.cut is not None:
        left, top, right, bottom = recipe.geometry.cut
        width, height = right - left, bottom - top
    return max(width / recipe.geometry.resized[0], height / recipe.geometry.resized[1])


def _both(comparison: Comparison, options, image: np.ndarray, stored: np.ndarray) -> str:
    expected, actual = options.expected.name, options.tensor.name
    for name, recipe in ((expected, comparison.expected), (actual, comparison.actual)):
        if not recipe.explains:
            return "\n".join(
                [f"No known steps turn {options.image.name} into {name}.", "", "The closest:", *_closest(recipe)]
            )
    if comparison.same:
        return f"{actual} and {expected} were made with the same steps:\n\n" + "\n".join(_steps(comparison.actual))
    count = len(comparison.differences)
    lines = [f"{actual} was made differently from {expected}, in {count} step{'s' * (count > 1)}:"]
    width = max(len(expected), len(actual))
    for difference in comparison.differences:
        changed = (
            "changes the shape" if difference.effect is None else f"changes levels by {difference.effect:.1f} of 255"
        )
        lines += ["", f"{difference.step}, which alone {changed}"]
        lines += [f"  {expected:<{width}}  {difference.expected}", f"  {actual:<{width}}  {difference.actual}"]
    lines += ["", f"Every other step is the same. {_proof(comparison)}"]
    hints = _hints(comparison.actual, image, stored)
    return "\n".join([*lines, *(["", "Worth a look:"] if hints else []), *(f"- {hint}" for hint in hints)])


def _proof(comparison: Comparison) -> str:
    worst = max(comparison.expected.error, comparison.actual.error)
    return f"Repeating the steps gives both tensors back to within {max(worst, 0.01):.2f} levels."
