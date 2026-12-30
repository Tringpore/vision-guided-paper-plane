import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from vision.detector import Detector, load_config  # noqa: E402
from vision.verifier import candidate_crop  # noqa: E402


def reference_crop(frame, cx, cy, w, size=96):
    """The crop the checker was trained on: reflect-pad the whole frame, cut, shrink."""
    h = int(max(32, 1.3 * w))
    pad = cv2.copyMakeBorder(frame, h, h, h, h, cv2.BORDER_REFLECT)
    c = pad[int(cy):int(cy) + 2 * h, int(cx):int(cx) + 2 * h]
    return cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA)


@pytest.fixture
def frame():
    rng = np.random.default_rng(3)
    img = cv2.resize(rng.integers(0, 255, (81, 144, 3), dtype=np.uint8), (2304, 1296))
    return cv2.GaussianBlur(img, (0, 0), 3)


@pytest.mark.parametrize("cx, cy, w", [(1152, 648, 40), (0, 0, 30), (2303, 1295, 100), (5, 640, 140),
                                       (1152, 3, 90), (2290, 700, 45), (700.6, 300.2, 12)])
def test_small_crops_match_training_exactly(frame, cx, cy, w):
    assert np.array_equal(candidate_crop(frame, cx, cy, w), reference_crop(frame, cx, cy, w))


@pytest.mark.parametrize("cx, cy, w", [(1152, 648, 300), (40, 1200, 600), (2200, 100, 250)])
def test_big_crops_are_close_to_training(frame, cx, cy, w):
    a = candidate_crop(frame, cx, cy, w).astype(int)
    b = reference_crop(frame, cx, cy, w).astype(int)
    assert a.shape == (96, 96, 3)
    assert np.abs(a - b).mean() < 2.0


@pytest.mark.parametrize("light", ["daylight", "lowlight", "artificial"])
def test_light_colour_files_load_and_run(light, frame):
    cfg = load_config(REPO / "config" / f"detector_{light}.json")
    assert cfg["plane_mode"] == "wings"
    Detector(cfg).detect(frame, find_target=False, learn=False)
