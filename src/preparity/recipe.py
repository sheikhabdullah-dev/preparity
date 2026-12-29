"""A recipe is the list of steps that turned an image into a tensor."""

from dataclasses import dataclass, field

import numpy as np

from preparity.resize import Method, resize

MATCH = 0.6  # levels out of 255: rounding inside a library causes about half of this
DECODER = 2.0  # another JPEG decoder changes a photo by about this much; seen with libjpeg-turbo and FFmpeg

TURNS = {
    (0, False): "upright",
    (1, False): "turned 90 degrees to the left",
    (2, False): "turned 180 degrees",
    (3, False): "turned 90 degrees to the right",
    (0, True): "mirrored left to right",
    (1, True): "mirrored, then turned 90 degrees to the left",
    (2, True): "mirrored top to bottom",
    (3, True): "mirrored, then turned 90 degrees to the right",
}

# What a tensor channel can be made of, as weights of red, green and blue.
SOURCES = {
    "red": (1, 0, 0),
    "green": (0, 1, 0),
    "blue": (0, 0, 1),
    "grey": (0.299, 0.587, 0.114),
    "grey with red and blue swapped": (0.114, 0.587, 0.299),
    "grey (BT.709)": (0.2126, 0.7152, 0.0722),
    "grey (plain average)": (1 / 3, 1 / 3, 1 / 3),
}

LAYOUTS = {
    "CHW": "channels first",
    "HWC": "channels last",
    "HWC read as CHW": "channels-last data read as channels first (reshaped, not transposed)",
    "CHW read as HWC": "channels-first data read as channels last (reshaped, not transposed)",
}


def turn(image: np.ndarray, orientation: tuple[int, bool]) -> np.ndarray:
    quarter_turns, mirrored = orientation
    return np.rot90(image[:, ::-1] if mirrored else image, quarter_turns)


def to_layout(pixels: np.ndarray, layout: str) -> np.ndarray:
    """Turn height x width x channels into the tensor's own order."""
    height, width, channels = pixels.shape
    first = pixels.transpose(2, 0, 1)
    return {
        "CHW": first,
        "HWC": pixels,
        "HWC read as CHW": pixels.reshape(channels, height, width),
        "CHW read as HWC": first.reshape(height, width, channels),
    }[layout]


def from_layout(tensor: np.ndarray, layout: str) -> np.ndarray:
    if layout == "HWC":
        return tensor
    if layout == "CHW":
        return tensor.transpose(1, 2, 0)
    if layout == "HWC read as CHW":
        channels, height, width = tensor.shape
        return tensor.reshape(height, width, channels)
    height, width, channels = tensor.shape
    return tensor.reshape(channels, height, width).transpose(1, 2, 0)


@dataclass(frozen=True)
class Geometry:
    """Cut out a part, resize it, keep a window of the result and place it on a canvas."""

    size: tuple[int, int]  # the tensor's width and height
    resized: tuple[int, int]
    cut: tuple[int, int, int, int] | None = None  # left, top, right, bottom in the image
    window: tuple[int, int, int, int] | None = None  # left, top, right, bottom in the resized image
    corner: tuple[int, int] | None = None  # where the resized image starts on a padded canvas

    def __str__(self) -> str:
        width, height = self.size
        resized = f"{self.resized[0]} x {self.resized[1]}"
        if self.corner is not None:
            left, top = self.corner
            right, bottom = width - self.resized[0] - left, height - self.resized[1] - top
            sides = [("left", left), ("top", top), ("right", right), ("bottom", bottom)]
            padding = ", ".join(f"{amount} {side}" for side, amount in sides if amount)
            return f"resized to {resized}, then padded to {width} x {height} ({padding})"
        if self.cut is not None:
            left, top, right, bottom = self.cut
            return f"cut to {right - left} x {bottom - top} from ({left}, {top}), then resized to {resized}"
        if self.window is not None:
            left, top, _, _ = self.window
            return f"resized to {resized}, then cut to {width} x {height} from ({left}, {top})"
        return f"resized to {resized}"

    def apply(self, image: np.ndarray, method: Method, rounding: str = "none", rows=None) -> np.ndarray:
        """The resized pixels, without the padding."""
        if self.cut is not None:
            left, top, right, bottom = self.cut
            image = image[top:bottom, left:right]
        return resize(image, *self.resized, method, self.window, rounding, rows)

    def content(self, pixels: np.ndarray) -> np.ndarray:
        """The part of a height x width x channels tensor that is not padding."""
        if self.corner is None:
            return pixels
        left, top = self.corner
        return pixels[top : top + self.resized[1], left : left + self.resized[0]]


@dataclass(frozen=True)
class Recipe:
    layout: str
    orientation: tuple[int, bool]
    geometry: Geometry
    method: Method
    rounding: str  # to whole levels while resizing: see resize()
    channels: tuple[str, ...]
    scale: tuple[float, ...]  # tensor value = scale * level + offset, one of each per channel
    offset: tuple[float, ...]
    normalisation: str
    padding: tuple[float, ...] | None  # the padding of each channel, in levels from 0 to 255
    kind: np.dtype
    error: float = field(default=0.0, compare=False)  # typical difference from the tensor, in levels
    largest_error: float = field(default=0.0, compare=False)
    alternatives: tuple[Method, ...] = field(default=(), compare=False)  # other resizing methods that fit as well

    @property
    def limit(self) -> float:
        """The typical error, in levels, that rounding alone can cause."""
        return MATCH + (0.3 / min(map(abs, self.scale)) if self.kind.kind in "iu" else 0)

    @property
    def exact(self) -> bool:
        """These steps give the tensor, up to rounding."""
        return self.error <= self.limit

    @property
    def explains(self) -> bool:
        """These steps give the tensor, up to rounding or the small differences between two JPEG decoders."""
        return self.error <= self.limit + DECODER

    def __call__(self, image: np.ndarray) -> np.ndarray:
        """Preprocess an image (height x width x 3, levels 0 to 255) with this recipe."""
        return self.apply(turn(image, self.orientation))

    def apply(self, upright: np.ndarray) -> np.ndarray:
        """The same for an image that is already turned the right way."""
        pixels = self.geometry.apply(upright, self.method, self.rounding)
        levels = pixels.astype(np.float64) @ np.array([SOURCES[name] for name in self.channels]).T
        if self.geometry.corner is not None:
            width, height = self.geometry.size
            canvas = np.empty((height, width, len(self.channels)))
            canvas[:] = self.padding
            self.geometry.content(canvas)[:] = levels
            levels = canvas
        tensor = to_layout(levels * self.scale + self.offset, self.layout)
        if self.kind.kind in "iu":
            limits = np.iinfo(self.kind)
            tensor = np.clip(np.rint(tensor), limits.min, limits.max)
        return tensor.astype(self.kind)
