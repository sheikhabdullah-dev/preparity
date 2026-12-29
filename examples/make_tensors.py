"""Make the model input for one photo twice: as training code does, and as an app with three common mistakes does."""

import cv2
import numpy as np
from PIL import Image

MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def training(path: str) -> np.ndarray:
    photo = Image.open(path).convert("RGB")
    scale = 256 / min(photo.size)
    photo = photo.resize((int(photo.width * scale), int(photo.height * scale)), Image.Resampling.BILINEAR)
    left, top = (photo.width - 224) // 2, (photo.height - 224) // 2
    pixels = np.asarray(photo.crop((left, top, left + 224, top + 224)))
    return ((pixels / 255 - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)


def app(path: str) -> np.ndarray:
    pixels = cv2.resize(cv2.imread(path), (224, 224))
    return ((pixels / 255 - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)


if __name__ == "__main__":
    np.save("training.npy", training("coffee.jpg"))
    np.save("app.npy", app("coffee.jpg"))
