"""Find the recipe that turns an image into a given tensor."""

import math
from collections.abc import Iterator
from dataclasses import dataclass, replace
from itertools import product

import numpy as np

from preparity.recipe import MATCH, SOURCES, TURNS, Geometry, Recipe, from_layout, turn
from preparity.resize import METHODS, Method, resize

SETTLED = 0.35  # levels out of 255: only rounding is left, so there is nothing to improve
NEAR = 12.0  # levels out of 255: with a larger error the position is not just a pixel off
ROUNDINGS = ("none", "end", "each pass", "each pass, down first")
MOST_CUT = 2.0  # look for images resized to at most this many times the size that is kept

_WEIGHTS = np.array(list(SOURCES.values())).T
_SMOOTH = METHODS[0]
_TRIED_FIRST = [method for method in METHODS if method.name.startswith(("bilinear", "nearest pixel"))]

_IMAGENET_MEAN, _IMAGENET_STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
_CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073])
_CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711])

# value = (level - mean) / std, with levels from 0 to 255, for red, green and blue
NORMALISATIONS = [
    ("0 to 255, not changed", 0, 1),
    ("0 to 1", 0, 255),
    ("-1 to 1", 127.5, 127.5),
    ("ImageNet mean and std", 255 * _IMAGENET_MEAN, 255 * _IMAGENET_STD),
    ("CLIP mean and std", 255 * _CLIP_MEAN, 255 * _CLIP_STD),
    ("ImageNet mean only, on 0 to 255 (Caffe)", np.array([123.68, 116.779, 103.939]), 1),
    ("ImageNet mean only, on 0 to 1", 255 * _IMAGENET_MEAN, 255),
    ("ImageNet std only, on 0 to 1", 0, 255 * _IMAGENET_STD),
    ("ImageNet mean and std, without dividing by 255 first", _IMAGENET_MEAN, _IMAGENET_STD),
    ("divided by 255 twice", 0, 255**2),
    ("-128 to 127", 128, 1),
    ("divided by 256", 0, 256),
    ("(level - 128) / 128", 128, 128),
    ("(level - 127.5) / 128", 127.5, 128),
    ("1 to 0, inverted", 255, -255),
]


@dataclass(frozen=True)
class _View:
    """One way to read the tensor, and the image turned to match it."""

    layout: str
    orientation: tuple[int, bool]
    image: np.ndarray
    pixels: np.ndarray


def recover(image: np.ndarray, tensor: np.ndarray) -> Recipe:
    """Find the preprocessing that made `tensor` out of `image`.

    The image is height x width x 3 with levels from 0 to 255. The result always holds the closest recipe found; its
    `explains` attribute says whether that recipe really gives the tensor.
    """
    tensor = _single(np.asarray(tensor))
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"the image must be height x width x 3, not {' x '.join(map(str, image.shape))}")
    starts = sorted(_rough_matches(image, tensor), key=lambda start: -start.agreement)[:4]
    starts = [start for start in starts if 1 - start.agreement <= 3 * (1 - starts[0].agreement) + 0.05]
    _, view, geometry = min((_refine(start) for start in starts), key=lambda found: found[0])
    if geometry is None:
        raise ValueError("every value in one of the tensor's channels is the same")
    return _finish(view, geometry, tensor)


def _single(tensor: np.ndarray) -> np.ndarray:
    shape = " x ".join(map(str, tensor.shape))
    while tensor.ndim > 3 and tensor.shape[0] == 1:
        tensor = tensor[0]
    if tensor.ndim == 2:
        tensor = tensor[None]
    if tensor.ndim != 3 or not {1, 3} & {tensor.shape[0], tensor.shape[2]}:
        raise ValueError(f"the tensor must hold one image with 1 or 3 channels, but its shape is {shape}")
    if not np.isfinite(tensor).all():
        raise ValueError("the tensor holds NaN or infinite values")
    if min(sorted(tensor.shape)[1:]) < 16:
        raise ValueError(f"the tensor is too small to compare with an image: {shape}")
    if np.ptp(tensor) == 0:
        raise ValueError("every value in the tensor is the same")
    return tensor


def _layouts(shape: tuple[int, ...]) -> list[str]:
    layouts = []
    if shape[0] in (1, 3):
        layouts += ["CHW", "HWC read as CHW"] if shape[0] == 3 else ["CHW"]
    if shape[2] in (1, 3):
        layouts += ["HWC", "CHW read as HWC"] if shape[2] == 3 else ["HWC"]
    return layouts


# Fitting: each tensor channel should be a straight line in the level of one colour.


def _fit(levels: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """For each channel: the best source, its scale and offset, and the typical error in levels."""
    sources = levels.reshape(-1, 3).astype(np.float64) @ _WEIGHTS
    values = values.reshape(-1, values.shape[-1]).astype(np.float64)
    source_mean, value_mean = sources.mean(axis=0), values.mean(axis=0)
    sources, values = sources - source_mean, values - value_mean
    spread, total = (sources**2).sum(axis=0), (values**2).sum(axis=0)
    shared = sources.T @ values
    explained = shared**2 / np.maximum(spread, 1e-12)[:, None]
    if values.shape[1] == 3:  # an image without colour fits every order, so keep the usual one
        explained[[0, 1, 2], [0, 1, 2]] *= 1 + 1e-9
    source = explained.argmax(axis=0)
    channel = np.arange(values.shape[1])
    scale = shared[source, channel] / np.maximum(spread[source], 1e-12)
    offset = value_mean - scale * source_mean[source]
    left = np.maximum(total - explained[source, channel], 0) / len(values)
    with np.errstate(divide="ignore", invalid="ignore"):
        error = np.where(total > 0, np.sqrt(left) / np.abs(scale), np.inf)  # nothing explains a flat channel
    return source, scale, offset, error


def _agreement(levels: np.ndarray, values: np.ndarray) -> float:
    """1 when the levels explain the values completely, 0 when they say nothing about them."""
    _, scale, _, error = _fit(levels, values)
    if not np.isfinite(error).all():
        return 0.0
    return float(1 - np.mean((scale * error / values.reshape(-1, values.shape[-1]).std(axis=0)) ** 2))


# Rough search: every reading, orientation and amount of cropping, on small copies.


@dataclass(frozen=True)
class _Start:
    agreement: float
    view: _View
    shorter: int = 0  # shorter side after resizing, before the middle is cut out
    keep_shape: bool = False
    content: tuple[int, int, int, int] | None = None  # left, top, right, bottom of the picture inside its padding


def _rough_matches(image: np.ndarray, tensor: np.ndarray) -> Iterator[_Start]:
    small_image = _shrink(image, 192)
    for layout in _layouts(tensor.shape):
        pixels = from_layout(tensor, layout)
        small = _shrink(pixels, 48)
        inside = [(content, _shrink(_part(pixels, content), 48)) for content in _borders(pixels)]
        for orientation in TURNS:
            view = _View(layout, orientation, turn(image, orientation), pixels)
            turned = turn(small_image, orientation)
            for content, part in inside:
                levels = resize(turned, part.shape[1], part.shape[0], _SMOOTH)
                yield _Start(_agreement(levels, part), view, content=content)
            for keep_shape in (False, True):
                least = _least(pixels.shape[1::-1], view.image.shape[1::-1], keep_shape)
                yield max(
                    (
                        _rough_crop(view, turned, small, shorter, keep_shape)
                        for shorter in np.geomspace(1, MOST_CUT, 25) * least
                    ),
                    key=lambda start: start.agreement,
                )


def _rough_crop(view: _View, image: np.ndarray, small: np.ndarray, shorter: float, keep_shape: bool) -> _Start:
    factor = min(small.shape[:2]) / min(view.pixels.shape[:2])
    size, image_size = small.shape[1::-1], image.shape[1::-1]
    resized = _resized(size, image_size, shorter * factor, keep_shape, round)
    levels = _middle(size, resized).apply(image, _SMOOTH)
    return _Start(_agreement(levels, small), view, round(shorter), keep_shape)


def _shrink(pixels: np.ndarray, longest: int) -> np.ndarray:
    height, width = pixels.shape[:2]
    factor = min(1, longest / max(height, width))
    return resize(pixels, max(round(width * factor), 8), max(round(height * factor), 8), _SMOOTH)


def _part(pixels: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    left, top, right, bottom = box
    return pixels[top:bottom, left:right]


def _borders(pixels: np.ndarray) -> list[tuple[int, int, int, int]]:
    """The left, top, right and bottom of the picture inside a border of one value, if there is a border."""
    boxes = []
    height, width = pixels.shape[:2]
    for value in (pixels[0, 0], pixels[-1, -1]):
        filled = np.isclose(pixels, value, rtol=1e-5, atol=1e-6).all(axis=2)
        rows, columns = np.flatnonzero(~filled.all(axis=1)), np.flatnonzero(~filled.all(axis=0))
        if len(rows) < 8 or len(columns) < 8:
            continue
        box = int(columns[0]), int(rows[0]), int(columns[-1]) + 1, int(rows[-1]) + 1
        if box != (0, 0, width, height) and box not in boxes:
            boxes.append(box)
    return boxes


def _resized(size, image_size, shorter: float, keep_shape: bool, to_whole) -> tuple[int, int]:
    """Width and height after resizing, large enough to cut `size` out of the middle."""
    basis = image_size if keep_shape else size
    factor = max(shorter / min(basis), size[0] / basis[0], size[1] / basis[1])
    return tuple(max(to_whole(round(side * factor, 6)), needed) for side, needed in zip(basis, size, strict=True))


def _least(size, image_size, keep_shape: bool) -> int:
    """The smallest shorter side that still covers `size`."""
    return min(_resized(size, image_size, 0, keep_shape, math.ceil))


def _middle(size, resized, up: tuple[int, int] = (0, 0)) -> Geometry:
    """Cut the middle out after resizing; `up` rounds a half pixel up instead of down, across and down."""
    if resized == size:
        return Geometry(size, resized)
    left, top = ((whole - kept + half) // 2 for whole, kept, half in zip(resized, size, up, strict=True))
    return Geometry(size, resized, window=(left, top, left + size[0], top + size[1]))


# Fine search: at full size, on some of the rows, changing the method and the geometry in turn.


def _refine(start: _Start) -> tuple[float, _View, Geometry | None]:
    known = {}
    # A plain block of floats, so that not every try has to convert and turn the photo again.
    view = replace(start.view, image=np.ascontiguousarray(start.view.image, np.float32))

    def error(geometry: Geometry, method: Method) -> float:
        if (geometry, method.name) not in known:
            pixels = geometry.content(view.pixels)
            rows = np.unique(np.linspace(0, len(pixels) - 1, 48).astype(int))
            levels = geometry.apply(view.image, method, rows=rows)
            known[geometry, method.name] = float(np.sqrt(np.mean(_fit(levels, pixels[rows])[3] ** 2)))
        return known[geometry, method.name]

    def closest(geometries, methods) -> list[Geometry]:
        return sorted(geometries, key=lambda geometry: min(error(geometry, method) for method in methods))

    def best_of(geometries) -> tuple[float, Geometry | None]:
        pairs = ((error(geometry, method), geometry) for geometry in geometries for method in METHODS)
        return min(pairs, key=lambda pair: pair[0], default=(math.inf, None))

    size, image_size = view.pixels.shape[1::-1], view.image.shape[1::-1]
    if start.content is not None:
        families = [_padded(size, image_size, start.content)]
    else:
        shorter, least = start.shorter, _least(size, image_size, start.keep_shape)
        for step in (4, 2, 1):
            tried = {
                geometry: near
                for near in range(max(shorter - 3 * step, least - 1), shorter + 3 * step + 1, step)
                for geometry in _resized_first(size, image_size, near, start.keep_shape)
            }
            shorter = tried[closest(tried, [_SMOOTH])[0]]
        families = [
            (
                geometry
                for near in range(max(shorter - 1, least - 1), shorter + 2)
                for geometry in _resized_first(size, image_size, near, start.keep_shape)
            ),
            _cut_first(size, image_size, shorter, start.keep_shape),
        ]

    def settle(geometries) -> tuple[float, Geometry | None]:
        # The right method is only clear at the right position, so every method is tried at each of the best ones.
        found = best_of(closest(set(geometries), _TRIED_FIRST)[:20])
        # Then the edges are moved by a pixel for as long as that helps, for code with a rounding of its own.
        while found[1] is not None and found[0] > SETTLED:
            better = best_of(_neighbours(found[1], image_size, together=False))
            if better[0] >= found[0] and MATCH < found[0] < NEAR:
                better = best_of(_neighbours(found[1], image_size, together=True))
            if better[0] >= found[0]:
                break
            found = better
        return found

    best = settle(families[0])
    if best[0] > SETTLED and len(families) > 1:
        best = min(best, settle(families[1]), key=lambda found: found[0])
    return best[0], view, best[1]


def _neighbours(geometry: Geometry, image_size: tuple[int, int], together: bool) -> Iterator[Geometry]:
    """Every geometry with one edge, or several together, moved by a pixel."""
    width, height = geometry.size
    for steps in product((-1, 0, 1), repeat=4):
        if not any(steps) or (not together and sum(map(abs, steps)) > 1):
            continue
        if geometry.cut is not None:
            left, top, right, bottom = map(sum, zip(geometry.cut, steps, strict=True))
            if 0 <= left < right <= image_size[0] and 0 <= top < bottom <= image_size[1]:
                everything = (left, top, right, bottom) == (0, 0, *image_size)
                yield replace(geometry, cut=None if everything else (left, top, right, bottom))
            continue
        start = geometry.corner or (geometry.window or (0, 0))[:2]
        across, down, left, top = map(sum, zip((*geometry.resized, *start), steps, strict=True))
        if geometry.corner is not None:
            if 0 <= left <= width - across and 0 <= top <= height - down:
                yield Geometry(geometry.size, (across, down), corner=(left, top))
        elif 0 <= left <= across - width and 0 <= top <= down - height:
            window = (left, top, left + width, top + height)
            yield Geometry(geometry.size, (across, down), window=None if (across, down) == geometry.size else window)


def _resized_first(size, image_size, shorter: int, keep_shape: bool) -> Iterator[Geometry]:
    """Resize, then cut out the middle, with every way to round the size and the position."""
    for to_whole in (math.floor, round, math.ceil):
        resized = _resized(size, image_size, shorter, keep_shape, to_whole)
        for up in product((0, 1), repeat=2):
            yield _middle(size, resized, up)


def _cut_first(size, image_size, shorter: int, keep_shape: bool) -> Iterator[Geometry]:
    """The other way round: cut out the middle, then resize it."""
    exact = _resized(size, image_size, shorter, keep_shape, float)
    cut = [side * kept / whole for side, kept, whole in zip(image_size, size, exact, strict=True)]
    near = [
        {min(to_whole(side + spare), full) for spare in range(-2, 3) for to_whole in (math.floor, round)}
        for side, full in zip(cut, image_size, strict=True)
    ]
    for across, down in product(*near):
        if min(across, down) < 8 or (across, down) == image_size:
            continue
        for up in product((0, 1), repeat=2):
            left, top = (image_size[0] - across + up[0]) // 2, (image_size[1] - down + up[1]) // 2
            yield Geometry(size, size, cut=(left, top, left + across, top + down))


def _padded(size, image_size, content: tuple[int, int, int, int]) -> Iterator[Geometry]:
    left, top, right, bottom = content
    yield Geometry(size, (right - left, bottom - top), corner=(left, top))
    factor = min(size[0] / image_size[0], size[1] / image_size[1])
    for across, down in product((math.floor, round, math.ceil), repeat=2):
        resized = min(across(image_size[0] * factor), size[0]), min(down(image_size[1] * factor), size[1])
        gaps = size[0] - resized[0], size[1] - resized[1]
        for corner in product(*({0, gap // 2, (gap + 1) // 2, gap} for gap in gaps)):
            yield Geometry(size, resized, corner=corner)


# The recipe itself.


def _finish(view: _View, geometry: Geometry, tensor: np.ndarray) -> Recipe:
    wanted = geometry.content(view.pixels)

    def error(method: Method, rounding: str) -> float:
        return float(np.sqrt(np.mean(_fit(geometry.apply(view.image, method, rounding), wanted)[3] ** 2)))

    unrounded = {method: error(method, "none") for method in METHODS}
    likely = [method for method in METHODS if unrounded[method] <= min(unrounded.values()) + 2]
    tried = {(method, rounding): error(method, rounding) for method in likely for rounding in ROUNDINGS}
    method, rounding = min(tried, key=tried.get)
    errors = unrounded | {method: min(tried[method, rounding] for rounding in ROUNDINGS) for method in likely}
    source, scale, offset, _ = _fit(geometry.apply(view.image, method, rounding), wanted)
    name, scale, offset = _normalisation(source, scale, offset, tolerance=MATCH + min(errors[method], 1.4))
    padding = None
    if geometry.corner is not None:
        outside = np.ones(view.pixels.shape[:2], bool)
        geometry.content(outside)[:] = False
        values = view.pixels[outside].mean(axis=0, dtype=np.float64) if outside.any() else np.zeros(len(scale))
        padding = tuple(float(level) for level in (values - offset) / scale)
    recipe = Recipe(
        layout=view.layout,
        orientation=view.orientation,
        geometry=geometry,
        method=method,
        rounding=rounding,
        channels=tuple(list(SOURCES)[index] for index in source),
        scale=tuple(scale.tolist()),
        offset=tuple(offset.tolist()),
        normalisation=name,
        padding=padding,
        kind=tensor.dtype,
    )
    difference = np.abs(from_layout(recipe.apply(view.image) - tensor.astype(np.float64), view.layout) / scale)
    typical = float(np.sqrt(np.mean(difference**2)))
    limit = max(recipe.limit, typical + 0.05)
    also = [other for other in METHODS if other != method and errors[other] <= limit]
    return replace(recipe, error=typical, largest_error=float(difference.max()), alternatives=tuple(also))


def _normalisation(source, scale, offset, tolerance: float) -> tuple[str, np.ndarray, np.ndarray]:
    """Name the scale and offset, and replace them by the exact ones when the name is known."""
    orders = [("", source)]
    if sorted(source) == [0, 1, 2]:
        orders.append((", with the red and blue numbers swapped", 2 - source))
    ends = np.array([0, 255])[:, None]
    best = (tolerance, "", scale, offset)
    for name, mean, std in NORMALISATIONS:
        uniform = np.ndim(mean) == np.ndim(std) == 0
        if not uniform and max(source) > 2:
            continue
        for note, order in orders[:1] if uniform else orders:
            exact_mean = np.broadcast_to(mean, 3)[order % 3]
            exact_std = np.broadcast_to(std, 3)[order % 3]
            exact_scale, exact_offset = 1 / exact_std, -exact_mean / exact_std
            gap = np.abs((ends * scale + offset) - (ends * exact_scale + exact_offset)) / np.abs(scale)
            if gap.max() < best[0]:
                best = (gap.max(), name + note, exact_scale, exact_offset)
    _, name, scale, offset = best
    if not name:
        mean, std = -offset / scale, 1 / scale
        name = f"(level - mean) / std with mean {_numbers(mean)} and std {_numbers(std)}"
    return name, scale, offset


def _numbers(values: np.ndarray) -> str:
    return ", ".join(f"{value:.4g}" for value in values)
