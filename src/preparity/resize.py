"""Resizing the way each library does it.

Every method here is a weighted sum along one axis at a time, so a resize is two matrix products and a method is a
rule that fills in the matrix.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

import numpy as np


@dataclass(frozen=True)
class Method:
    name: str
    used_by: str
    matrix: Callable[[int, int], np.ndarray]  # (pixels in, pixels out) -> weights, one row per output pixel
    smooths: bool  # averages all pixels when shrinking, instead of skipping most of them


def _pillow(support: float, kernel: Callable[[np.ndarray], np.ndarray]):
    def matrix(size: int, out: int) -> np.ndarray:
        scale = size / out
        stretch = max(scale, 1.0)
        centre = (np.arange(out) + 0.5) * scale
        first = np.maximum(np.trunc(centre - support * stretch + 0.5), 0)
        last = np.minimum(np.trunc(centre + support * stretch + 0.5), size)
        pixel = np.arange(size)
        weights = kernel((pixel + 0.5 - centre[:, None]) / stretch)
        weights[(pixel < first[:, None]) | (pixel >= last[:, None])] = 0
        return weights / weights.sum(axis=1, keepdims=True)

    return matrix


def _box(x):
    return ((x > -0.5) & (x <= 0.5)).astype(float)


def _triangle(x):
    return np.maximum(1 - np.abs(x), 0)


def _hamming(x):
    return np.where(np.abs(x) < 1, np.sinc(x) * (0.54 + 0.46 * np.cos(np.pi * x)), 0)


def _cubic(a: float):
    def kernel(x):
        x = np.abs(x)
        near = ((a + 2) * x - (a + 3)) * x * x + 1
        far = (((x - 5) * x + 8) * x - 4) * a
        return np.where(x < 1, near, np.where(x < 2, far, 0))

    return kernel


def _lanczos(lobes: int):
    return lambda x: np.where(np.abs(x) < lobes, np.sinc(x) * np.sinc(x / lobes), 0)


def _half_pixel(size: int, out: int) -> np.ndarray:
    return (np.arange(out) + 0.5) * (size / out) - 0.5


def _corner(size: int, out: int) -> np.ndarray:
    return np.arange(out) * (size / out)


def _aligned(size: int, out: int) -> np.ndarray:
    return np.arange(out) * ((size - 1) / max(out - 1, 1))


def _sampled(position, taps: int, kernel):
    """Look at a few pixels around each position, however much the image shrinks."""

    def matrix(size: int, out: int) -> np.ndarray:
        where = position(size, out)
        base = np.floor(where).astype(int)
        weights = np.zeros((out, size))
        for tap in range(1 - taps // 2, taps // 2 + 1):
            np.add.at(weights, (np.arange(out), np.clip(base + tap, 0, size - 1)), kernel(base + tap - where))
        return weights / weights.sum(axis=1, keepdims=True)

    return matrix


def _pick(chosen: np.ndarray, size: int) -> np.ndarray:
    return np.eye(size)[np.clip(chosen, 0, size - 1)]


def _nearest(size: int, out: int) -> np.ndarray:
    return _pick(np.floor(np.arange(out) * (1 / (out / size))).astype(int), size)


def _nearest_single(shift: float):
    """The same in single precision; its rounding errors decide the positions right between two pixels."""

    def matrix(size: int, out: int) -> np.ndarray:
        return _pick(
            np.floor((np.arange(out, dtype=np.float32) + np.float32(shift)) * np.float32(size / out)).astype(int), size
        )

    return matrix


def _nearest_stepped(size: int, out: int) -> np.ndarray:
    """Adds the step up pixel by pixel; its rounding errors decide the positions right between two pixels."""
    step = size / out
    return _pick(np.cumsum(np.r_[step / 2, np.full(out - 1, step)]).astype(int), size)


def _nearest_fixed_point(size: int, out: int) -> np.ndarray:
    """The same with the step rounded to 1/65536 pixel."""
    step = ((size << 16) + out // 2) // out
    return _pick((np.arange(out) * step + step // 2 - size % 2) >> 16, size)


def _area(size: int, out: int) -> np.ndarray:
    edges = np.arange(out + 1) * (size / out)
    pixel = np.arange(size)
    covered = np.minimum(edges[1:, None], pixel + 1) - np.maximum(edges[:-1, None], pixel)
    return np.maximum(covered, 0) / (size / out)


METHODS = [
    Method(
        "bilinear, smoothed",
        "Pillow BILINEAR, torchvision and TensorFlow 2 with antialias",
        _pillow(1, _triangle),
        True,
    ),
    Method(
        "bicubic, smoothed",
        "Pillow BICUBIC, torchvision and TensorFlow 2 with antialias",
        _pillow(2, _cubic(-0.5)),
        True,
    ),
    Method("Lanczos, smoothed", "Pillow LANCZOS, TensorFlow 2 LANCZOS3 with antialias", _pillow(3, _lanczos(3)), True),
    Method("box", "Pillow BOX", _pillow(0.5, _box), True),
    Method("Hamming", "Pillow HAMMING", _pillow(1, _hamming), True),
    Method("area", "OpenCV INTER_AREA, TensorFlow AREA", _area, True),
    Method(
        "bilinear, not smoothed",
        "OpenCV INTER_LINEAR, PyTorch interpolate, TensorFlow 2",
        _sampled(_half_pixel, 2, _triangle),
        False,
    ),
    Method(
        "bicubic, not smoothed",
        "OpenCV INTER_CUBIC, PyTorch interpolate",
        _sampled(_half_pixel, 4, _cubic(-0.75)),
        False,
    ),
    Method("Lanczos, not smoothed", "OpenCV INTER_LANCZOS4", _sampled(_half_pixel, 8, _lanczos(4)), False),
    Method(
        "bilinear, corners aligned",
        "PyTorch interpolate with align_corners=True",
        _sampled(_aligned, 2, _triangle),
        False,
    ),
    Method(
        "bilinear, from the corner",
        "TensorFlow 1, TensorFlow Lite by default",
        _sampled(_corner, 2, _triangle),
        False,
    ),
    Method("nearest pixel", "OpenCV INTER_NEAREST", _nearest, False),
    Method("nearest pixel, single precision", "PyTorch nearest, TensorFlow 1", _nearest_single(0), False),
    Method("nearest pixel to the centre", "PyTorch nearest-exact, TensorFlow 2", _nearest_single(0.5), False),
    Method(
        "nearest pixel to the centre, stepped",
        "Pillow NEAREST, OpenCV 5 INTER_NEAREST_EXACT",
        _nearest_stepped,
        False,
    ),
    Method(
        "nearest pixel to the centre, fixed point",
        "OpenCV 4 INTER_NEAREST_EXACT",
        _nearest_fixed_point,
        False,
    ),
]


@lru_cache(maxsize=256)
def _weights(method: Method, size: int, out: int) -> np.ndarray:
    if size == out:
        return np.eye(size, dtype=np.float32)
    return method.matrix(size, out).astype(np.float32)


def resize(
    image: np.ndarray, width: int, height: int, method: Method, window=None, rounding: str = "none", rows=None
) -> np.ndarray:
    """Resize a height x width x channels image, and return the (left, top, right, bottom) window of the result.

    Rounding to whole levels from 0 to 255 happens never ("none"), once at the end ("end", as OpenCV does with whole
    levels) or after each of the two passes ("each pass" and "each pass, down first": Pillow uses both, depending on
    the sizes). `rows` picks some rows of the window.
    """
    left, top, right, bottom = window or (0, 0, width, height)
    across = _weights(method, image.shape[1], width)[left:right]
    down = _weights(method, image.shape[0], height)[top:bottom]
    if rows is not None:
        down = down[rows]
    used_columns, used_rows = np.flatnonzero(across.any(axis=0)), np.flatnonzero(down.any(axis=0))
    across, down = across[:, used_columns], down[:, used_rows]
    image = image[_block(used_rows)][:, _block(used_columns)].astype(np.float32, copy=False)
    if rounding == "each pass":
        return _round(_down(down, _round(_across(across, image))))
    if rounding == "each pass, down first":
        return _round(_across(across, _round(_down(down, image))))
    result = _across(across, _down(down, image))
    return _round(result) if rounding == "end" else result


def _block(used: np.ndarray):
    """A slice where possible, because it does not copy."""
    return slice(used[0], used[-1] + 1) if len(used) == used[-1] - used[0] + 1 else used


def _down(weights: np.ndarray, image: np.ndarray) -> np.ndarray:
    return (weights @ image.reshape(len(image), -1)).reshape(-1, *image.shape[1:])


def _across(weights: np.ndarray, image: np.ndarray) -> np.ndarray:
    return weights @ image


def _round(values: np.ndarray) -> np.ndarray:
    return np.clip(np.floor(values + 0.5), 0, 255)
