"""Read the image and the tensors."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def load_image(path: str | Path) -> np.ndarray:
    """The image as people see it: height x width x 3, turned the way its EXIF data says."""
    with Image.open(path) as image:
        return np.asarray(ImageOps.exif_transpose(image).convert("RGB"))


def stored_image(path: str | Path) -> np.ndarray:
    """The image as it is stored, before its EXIF rotation."""
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def load_tensor(path: str | Path, shape: tuple[int, ...] | None = None, kind: str = "float32") -> np.ndarray:
    """A tensor from a .npy file, or from a file of plain numbers when its shape is given."""
    if shape is None:
        tensor = np.load(path)
        if not isinstance(tensor, np.ndarray):
            raise ValueError(f"{path} holds several arrays; save the one tensor with numpy.save")
        return tensor
    numbers = np.fromfile(path, kind)
    if numbers.size != np.prod(shape):
        raise ValueError(f"{path} holds {numbers.size} {kind} numbers, but shape {shape} needs {np.prod(shape)}")
    return numbers.reshape(shape)
