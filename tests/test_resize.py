"""The matrices must do what the libraries do, for sizes nobody chose."""

import cv2
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from preparity.resize import METHODS, resize

BY_NAME = {method.name: method for method in METHODS}
RANDOM = np.random.default_rng(7)
SIZES = [tuple(int(side) for side in RANDOM.integers(16, 400, 4)) for _ in range(12)]
SHRINKING = [(max(a, c), max(b, d), min(a, c), min(b, d)) for a, b, c, d in SIZES]
EXACT = f"nearest pixel to the centre, {'stepped' if int(cv2.__version__.split('.')[0]) >= 5 else 'fixed point'}"
NOISE = RANDOM.integers(0, 256, (400, 400, 3), np.uint8)


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize(
    ("name", "library"),
    [
        ("bilinear, smoothed", Image.Resampling.BILINEAR),
        ("bicubic, smoothed", Image.Resampling.BICUBIC),
        ("Lanczos, smoothed", Image.Resampling.LANCZOS),
        ("box", Image.Resampling.BOX),
        ("Hamming", Image.Resampling.HAMMING),
        ("nearest pixel to the centre, stepped", Image.Resampling.NEAREST),
    ],
)
def test_pillow(name, library, size):
    height, width, new_height, new_width = size
    image = NOISE[:height, :width]
    wanted = np.asarray(Image.fromarray(image).resize((new_width, new_height), library)).astype(int)
    orders = ("each pass", "each pass, down first")
    results = [resize(image, new_width, new_height, BY_NAME[name], rounding=order) for order in orders]
    wrong = min(results, key=lambda result: np.mean(result != wanted)) - wanted
    assert np.abs(wrong).max() <= 1  # exact ties may round the other way
    assert np.mean(wrong != 0) < 0.03


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize(
    ("name", "library"),
    [
        ("bilinear, not smoothed", cv2.INTER_LINEAR),
        ("bicubic, not smoothed", cv2.INTER_CUBIC),
        ("Lanczos, not smoothed", cv2.INTER_LANCZOS4),
        ("nearest pixel", cv2.INTER_NEAREST),
        (EXACT, cv2.INTER_NEAREST_EXACT),
    ],
)
def test_opencv(name, library, size):
    height, width, new_height, new_width = size
    image = NOISE[:height, :width].astype(np.float32)
    wanted = cv2.resize(image, (new_width, new_height), interpolation=library)
    assert np.abs(resize(image, new_width, new_height, BY_NAME[name]) - wanted).max() < 0.05


@pytest.mark.parametrize("size", SHRINKING)
def test_opencv_area(size):
    height, width, new_height, new_width = size
    image = NOISE[:height, :width].astype(np.float32)
    wanted = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
    assert np.abs(resize(image, new_width, new_height, BY_NAME["area"]) - wanted).max() < 0.05


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize(
    ("name", "options"),
    [
        ("bilinear, smoothed", {"mode": "bilinear", "antialias": True}),
        ("bicubic, smoothed", {"mode": "bicubic", "antialias": True}),
        ("bilinear, not smoothed", {"mode": "bilinear"}),
        ("bicubic, not smoothed", {"mode": "bicubic"}),
        ("bilinear, corners aligned", {"mode": "bilinear", "align_corners": True}),
        ("nearest pixel, single precision", {"mode": "nearest"}),
        ("nearest pixel to the centre", {"mode": "nearest-exact"}),
    ],
)
def test_pytorch(name, options, size):
    height, width, new_height, new_width = size
    image = NOISE[:height, :width]
    batch = torch.tensor(image.astype(np.float32)).permute(2, 0, 1)[None]
    wanted = F.interpolate(batch, (new_height, new_width), **options)[0].permute(1, 2, 0).numpy()
    assert np.abs(resize(image, new_width, new_height, BY_NAME[name]) - wanted).max() < 0.05


def test_a_window_is_part_of_the_whole():
    whole = resize(NOISE, 120, 90, METHODS[0])
    window = resize(NOISE, 120, 90, METHODS[0], window=(10, 20, 74, 60))
    assert np.abs(window - whole[20:60, 10:74]).max() < 0.001
    assert np.abs(resize(NOISE, 120, 90, METHODS[0], rows=[3, 50]) - whole[[3, 50]]).max() < 0.001
