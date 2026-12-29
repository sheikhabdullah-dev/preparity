# Preparity

Find out how a photo was turned into a model's input tensor, from the numbers alone.

A vision model that scores well in training often gets worse inside an app, because the app prepares its images a little differently: another resize, blue and red swapped, a crop that is missing. Nothing crashes. Preparity takes the photo and the numbers the app gave the model, and tells you what the app did:

```console
$ preparity coffee.jpg app.npy --expected training.npy
app.npy was made differently from training.npy, in 3 steps:

size, which alone changes levels by 69.7 of 255
  training.npy  resized to 384 x 256, then cut to 224 x 224 from (80, 16)
  app.npy       resized to 224 x 224

method, which alone changes levels by 2.8 of 255
  training.npy  bilinear, smoothed (Pillow BILINEAR, torchvision and TensorFlow 2 with antialias)
  app.npy       bilinear, not smoothed (OpenCV INTER_LINEAR, PyTorch interpolate, TensorFlow 2)

channels, which alone changes levels by 95.9 of 255
  training.npy  red, green, blue
  app.npy       blue, green, red

Every other step is the same. Repeating the steps gives both tensors back to within 0.31 levels.

Worth a look:
- The mean and std of red were used for blue, and the other way round.
- The image shrinks 2.7 times without smoothing, so most of its pixels are never looked at. Pillow, torchvision and OpenCV INTER_AREA smooth.
```

It never sees the app's code, so the app can be written in anything: Swift, Kotlin, C++, JavaScript. The answer is checked by repeating the steps and comparing every number.

These differences cost accuracy. The [SysNoise study](https://arxiv.org/abs/2307.00280) measured 0.6 to 2.3% less on average from image decoding and resizing alone.

## Install

Python 3.11 or newer. Preparity itself needs only NumPy and Pillow; the example also uses OpenCV.

```bash
git clone https://github.com/sheikhabdullah-dev/preparity
cd preparity
python3 -m venv .venv
.venv/bin/pip install . opencv-python-headless
cd examples
../.venv/bin/python make_tensors.py
../.venv/bin/preparity coffee.jpg app.npy --expected training.npy
```

## Use

1. In the app, save the model's input for one photo: the raw numbers, just before the model runs. Any file of plain numbers will do.
2. In the training code, save the input for the same photo with `numpy.save`.
3. Compare them:

```bash
preparity photo.jpg app.npy --expected training.npy
preparity photo.jpg app.bin --shape 1,3,224,224 --dtype float32   # plain numbers, and only the app's steps
```

Use a photo that is larger than the model's input, not square, and has colour and detail. The exit code is 0 when the steps are the same (or were found), 1 when they are not, and 2 when a file cannot be read.

In Python:

```python
from preparity import compare, load_image, recover

photo = load_image("photo.jpg")
recipe = recover(photo, tensor)
recipe.exact  # True when the steps give the tensor back, up to rounding
recipe.method.name  # "bilinear, not smoothed"
recipe(photo)  # do the same preprocessing again, on this photo or another one

assert compare(photo, expected, actual).same  # in a test
```

## What it recognises

| Step | Kinds |
|---|---|
| Turn | upright, turned by 90, 180 or 270 degrees, mirrored, a photo's EXIF rotation ignored |
| Size | stretched; resized, then the middle cut out; the middle cut out, then resized; padded to a square or another shape |
| Method | 15 ways to resize, as Pillow, OpenCV, PyTorch and TensorFlow do it |
| Channels | any order of red, green and blue; grey in four mixes |
| Values | 15 usual ranges, such as ImageNet or CLIP mean and std, -1 to 1, 0 to 255 and int8; any other mean and std as numbers |
| Layout | channels first or last, or one read as the other |

## How it works

Every resize in the list is a weighted sum of pixels, so Preparity can repeat it exactly with two matrix products. It first compares small copies of the photo and the tensor to find the turn, the layout and roughly the crop. Then it tries the methods and the exact pixel positions at full size. For each try, every tensor channel should be a straight line in one colour of the photo; the slope and the start of that line give the std and the mean, and the distance from it says how wrong the try is.

To see how much one step matters, it swaps only that step in the training recipe and measures what changes.

## How it was tested

- The resizing matrices are compared with Pillow, OpenCV and PyTorch themselves, at random sizes. TensorFlow 2, TensorFlow 1 and TensorFlow Lite resizing was compared once, outside the automatic tests: the largest difference was 0.005 levels.
- The 28 different transforms of torchvision's classification models, each on 6 photos: the right steps were found in all 168 cases. In 10 of them other methods fit the photo as well, and the report lists those.
- 300 random setups made with Pillow, OpenCV and PyTorch, drawn after the search was finished: the right steps were found in 295. In 3 the report says that no known steps fit, although some do. In 2 it names a slightly different crop, which gives the tensor back to within 0.14 and 2.1 levels.
- Photos decoded by FFmpeg instead of Pillow, which changes the pixels by about 2 levels: the steps were still found, and the report says that the match is not exact.

`python -m pytest` runs the automatic tests after `pip install ".[test]"`.

## Limits

- One photo at a time, with 1 or 3 channels. A crop has to be in the middle, and keep at least half of the shorter side.
- Random training augmentation, blur, gamma and colour profiles are not recognised. The report then says that no known steps fit.
- Some steps cannot be told apart from one photo, for example two methods that give the same numbers at a size. The report lists the other methods that fit.
- It takes a few seconds for a small photo and up to about 15 seconds for one of 12 megapixels.

[ML-EXray](https://arxiv.org/abs/2111.04779) goes further inside a model: it logs every layer, with a few lines of code added to the app.

The coffee photo is by Rachel Michetti, courtesy of Pikolo Espresso Bar, and is in the public domain (CC0). It comes from [scikit-image](https://scikit-image.org).

## License

MIT
