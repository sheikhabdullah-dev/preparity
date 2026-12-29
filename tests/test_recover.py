"""Preprocess a photo with real libraries, then see whether the steps are found from the numbers."""

import cv2
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

from preparity import compare, recover
from preparity.recipe import LAYOUTS, TURNS, to_layout, turn

IMAGENET = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


@pytest.mark.parametrize(
    "weights",
    [
        models.ResNet50_Weights.IMAGENET1K_V1,
        models.ResNet50_Weights.IMAGENET1K_V2,
        models.EfficientNet_B1_Weights.IMAGENET1K_V2,
        models.EfficientNet_V2_L_Weights.IMAGENET1K_V1,
        models.Swin_S_Weights.IMAGENET1K_V1,
        models.Inception_V3_Weights.IMAGENET1K_V1,
        models.ViT_B_16_Weights.IMAGENET1K_SWAG_E2E_V1,
    ],
    ids=str,
)
def test_torchvision_models(photo, weights):
    transform = weights.transforms()
    recipe = recover(photo, transform(Image.fromarray(photo)).numpy())
    shorter = transform.resize_size[0]
    assert recipe.exact
    assert recipe.geometry.resized == (int(shorter * 600 / 400), shorter)
    assert recipe.method.name == f"{transform.interpolation.value}, smoothed"
    assert recipe.channels == ("red", "green", "blue")
    assert recipe.layout == "CHW"
    assert np.allclose(-np.array(recipe.offset) / recipe.scale / 255, transform.mean, atol=1e-3)
    assert np.allclose(1 / np.array(recipe.scale) / 255, transform.std, atol=1e-3)


def test_opencv_in_the_wrong_colour_order(photo):
    pixels = cv2.resize(photo[..., ::-1], (224, 224))
    recipe = recover(photo, ((pixels / 255 - MEAN) / STD).astype(np.float32))
    assert recipe.exact
    assert recipe.method.name == "bilinear, not smoothed"
    assert recipe.channels == ("blue", "green", "red")
    assert recipe.normalisation == "ImageNet mean and std, with the red and blue numbers swapped"
    assert recipe.layout == "HWC"


@pytest.mark.parametrize("top", [0, 107])
def test_letterbox(photo, top):
    canvas = np.full((640, 640, 3), 114, np.uint8)
    canvas[top : top + 427] = cv2.resize(photo, (640, 427))
    recipe = recover(photo, canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255)
    assert recipe.exact
    assert recipe.geometry.resized == (640, 427)
    assert recipe.geometry.corner == (0, top)
    assert np.allclose(recipe.padding, 114, atol=0.01)


@pytest.mark.parametrize("orientation", TURNS, ids=TURNS.values())
def test_turned_images(photo, orientation):
    pixels = cv2.resize(turn(photo, orientation).copy(), (160, 160), interpolation=cv2.INTER_AREA)
    recipe = recover(photo, pixels / 127.5 - 1)
    assert recipe.exact
    assert recipe.orientation == orientation
    assert recipe.normalisation == "-1 to 1"


def test_turns_mean_what_their_names_say():
    image = np.arange(6).reshape(2, 3, 1)
    names = {name: turn(image, orientation) for orientation, name in TURNS.items()}
    assert np.array_equal(
        names["turned 90 degrees to the left"], cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)[..., None]
    )
    assert np.array_equal(
        names["turned 90 degrees to the right"], cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)[..., None]
    )
    assert np.array_equal(names["mirrored left to right"], image[:, ::-1])
    assert np.array_equal(names["mirrored top to bottom"], image[::-1])


@pytest.mark.parametrize(
    ("name", "mean", "std"),
    [
        ("CLIP mean and std", (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
        ("ImageNet mean only, on 0 to 1", (0.485, 0.456, 0.406), 1),
        ("divided by 255 twice", 0, 255),
        ("(level - mean) / std with mean 51, 76.5, 102 and std 76.5, 76.5, 102", (0.2, 0.3, 0.4), (0.3, 0.3, 0.4)),
    ],
)
def test_values(photo, name, mean, std):
    pixels = cv2.resize(photo, (96, 96), interpolation=cv2.INTER_AREA)
    assert recover(photo, (pixels / 255 - np.array(mean)) / np.array(std)).normalisation == name


@pytest.mark.parametrize("layout", LAYOUTS)
def test_layouts(photo, layout):
    pixels = np.asarray(Image.fromarray(photo).resize((128, 192), Image.Resampling.BICUBIC))
    recipe = recover(photo, to_layout(pixels, layout) / 255)
    assert recipe.exact
    assert recipe.layout == layout
    assert recipe.normalisation == "0 to 1"


def test_cut_first_then_resized(photo):
    square = photo[25:375, 125:475].copy()
    recipe = recover(photo, cv2.resize(square, (96, 96), interpolation=cv2.INTER_CUBIC).astype(np.float32))
    assert recipe.exact
    assert recipe.geometry.cut == (125, 25, 475, 375)


def test_a_cut_that_is_a_pixel_off_on_two_sides_at_first(photo):
    square = photo[25:374, 125:474].copy()
    recipe = recover(photo, cv2.resize(square, (96, 96), interpolation=cv2.INTER_NEAREST).astype(np.float32))
    assert recipe.exact
    assert recipe.geometry.cut == (125, 25, 474, 374)


def test_grey_and_quantised(photo):
    grey = cv2.resize(cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY), (96, 96)).astype(int)
    recipe = recover(photo, (grey - 128).astype(np.int8)[None, ..., None])
    assert recipe.exact
    assert recipe.channels == ("grey",)
    assert recipe.normalisation == "-128 to 127"


def test_floats_that_leave_the_usual_range(photo):
    batch = torch.tensor(photo).permute(2, 0, 1)[None] / 255
    tensor = IMAGENET(F.interpolate(batch, (224, 224), mode="bicubic")).numpy()
    recipe = recover(photo, tensor)
    assert recipe.exact
    assert (recipe.method.name, recipe.rounding) == ("bicubic, not smoothed", "none")


def test_a_recipe_repeats_the_preprocessing(photo):
    transform = models.ResNet50_Weights.IMAGENET1K_V2.transforms()
    recipe = recover(photo, transform(Image.fromarray(photo)).numpy())
    other = photo[::-1, ::-1].copy()
    wanted = transform(Image.fromarray(other)).numpy()
    assert np.abs(recipe(other) - wanted).max() < 0.02


def test_another_jpeg_decoder_is_told_apart_from_an_exact_match(photo):
    noisy = photo + np.random.default_rng(3).normal(0, 3, photo.shape)
    tensor = cv2.resize(np.clip(np.rint(noisy), 0, 255).astype(np.uint8), (224, 224)).astype(np.float32)
    recipe = recover(photo, tensor)
    assert recipe.explains
    assert not recipe.exact
    assert recipe.method.name == "bilinear, not smoothed"
    assert recipe.normalisation == "0 to 255, not changed"


@pytest.mark.parametrize("seed", range(3))
def test_noise_has_no_recipe(photo, seed):
    assert not recover(photo, np.random.default_rng(seed).random((3, 64, 64))).explains


def test_another_photo_has_no_recipe(photo):
    other = cv2.resize(cv2.GaussianBlur(photo[:, ::-1], (0, 0), 20), (224, 224))
    other = np.roll(other, 60, axis=0)
    assert not recover(photo, other).explains


def test_blur_has_no_recipe(photo):
    assert not recover(photo, cv2.GaussianBlur(cv2.resize(photo, (224, 224)), (0, 0), 1.5)).explains


@pytest.mark.parametrize(
    ("tensor", "message"),
    [
        (np.zeros((3, 224, 224)), "the same"),
        (np.full((3, 224, 224), np.nan), "NaN"),
        (np.random.default_rng(0).random((2, 3, 224, 224)), "one image"),
        (np.random.default_rng(0).random((3, 8, 8)), "too small"),
        (np.random.default_rng(0).random(1000), "one image"),
    ],
)
def test_tensors_that_cannot_be_used(photo, tensor, message):
    with pytest.raises(ValueError, match=message):
        recover(photo, tensor)


def test_compare_finds_every_difference(photo):
    right = models.ResNet50_Weights.IMAGENET1K_V1.transforms()(Image.fromarray(photo)).numpy()
    pixels = cv2.resize(photo[..., ::-1], (224, 224))
    wrong = (pixels / 255).transpose(2, 0, 1).astype(np.float32)
    comparison = compare(photo, right, wrong)
    assert [difference.step for difference in comparison.differences] == ["size", "method", "channels", "values"]
    assert not comparison.same


def test_compare_ignores_rounding(photo):
    whole = np.asarray(Image.fromarray(photo).resize((224, 224), Image.Resampling.BILINEAR)) / 255
    batch = torch.tensor(photo).permute(2, 0, 1)[None] / 255
    exact = F.interpolate(batch, (224, 224), mode="bilinear", antialias=True)[0].permute(1, 2, 0).numpy()
    assert compare(photo, whole, exact).same
