import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from preparity.cli import main

EXAMPLES = Path(__file__).parent.parent / "examples"
sys.path.insert(0, str(EXAMPLES))
from make_tensors import app, training  # noqa: E402

COFFEE = str(EXAMPLES / "coffee.jpg")


@pytest.fixture(scope="module")
def tensors(tmp_path_factory) -> dict[str, str]:
    folder = tmp_path_factory.mktemp("tensors")
    np.save(folder / "app.npy", app(COFFEE))
    np.save(folder / "training.npy", training(COFFEE))
    app(COFFEE).tofile(folder / "app.bin")
    np.save(folder / "noise.npy", np.random.default_rng(0).random((3, 64, 64)))
    return {path.name: str(path) for path in folder.iterdir()}


def test_one_tensor(tensors, capsys):
    assert main([COFFEE, tensors["app.npy"]]) == 0
    text = capsys.readouterr().out
    assert "blue, green, red" in text
    assert "OpenCV INTER_LINEAR" in text
    assert "red were used for blue" in text


def test_plain_numbers(tensors, capsys):
    assert main([COFFEE, tensors["app.bin"], "--shape", "1,3,224,224"]) == 0
    assert "blue, green, red" in capsys.readouterr().out


def test_two_tensors(tensors, capsys):
    assert main([COFFEE, tensors["app.npy"], "--expected", tensors["training.npy"]]) == 1
    text = capsys.readouterr().out
    assert "in 3 steps" in text
    assert "resized to 384 x 256, then cut to 224 x 224 from (80, 16)" in text


def test_the_same_steps(tensors, capsys):
    assert main([COFFEE, tensors["training.npy"], "--expected", tensors["training.npy"]]) == 0
    assert "the same steps" in capsys.readouterr().out


def test_no_known_steps(tensors, capsys):
    assert main([COFFEE, tensors["noise.npy"]]) == 1
    assert "No known steps" in capsys.readouterr().out


@pytest.mark.parametrize(
    "arguments",
    [["missing.jpg", "app.npy"], [COFFEE, "missing.npy"], [COFFEE, COFFEE], [COFFEE, "app.bin", "--shape", "3,5"]],
)
def test_files_that_cannot_be_read(tensors, capsys, arguments):
    assert main([tensors.get(argument, argument) for argument in arguments]) == 2
    assert capsys.readouterr().err.startswith("preparity: ")


def test_ignored_exif_rotation(tmp_path, capsys):
    photo = Image.open(COFFEE)
    exif = Image.Exif()
    exif[0x0112] = 6
    photo.save(tmp_path / "phone.jpg", exif=exif, quality=95)
    stored = cv2.imread(str(tmp_path / "phone.jpg"), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)[..., ::-1]
    np.save(tmp_path / "app.npy", cv2.resize(stored.copy(), (224, 224), interpolation=cv2.INTER_AREA) / 255)
    assert main([str(tmp_path / "phone.jpg"), str(tmp_path / "app.npy")]) == 0
    assert "EXIF rotation was ignored" in capsys.readouterr().out
