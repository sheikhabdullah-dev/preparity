from pathlib import Path

import numpy as np
import pytest

from preparity import load_image

COFFEE = Path(__file__).parent.parent / "examples" / "coffee.jpg"


@pytest.fixture(scope="session")
def photo() -> np.ndarray:
    return load_image(COFFEE)
