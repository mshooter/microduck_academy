"""The fetch_ball GUI module shows images the way student code would call it.

CI has no display, so these tests replace cv2 with a fake that records calls
instead of opening a window. One test uses the real OpenCV, without a window,
to check that the installed version works with our numpy.
"""

import importlib
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

EXERCISE = (
    Path(__file__).resolve().parents[1] / "exercises" / "fetch_ball" / "python_template"
)


@pytest.fixture(scope="module")
def GUI():
    """Import GUI.py the way a student's script does: from its own folder.

    GUI.py does not connect to the server, so no test server is needed.
    """
    with pytest.MonkeyPatch.context() as mp:
        # monkeypatch syspath to make exercise folder importable
        mp.syspath_prepend(str(EXERCISE))

        # pop any possibly cached GUI module before re-importing
        sys.modules.pop("GUI", None)
        module = importlib.import_module("GUI")

    yield module

    # don't leave this GUI cached for later imports
    sys.modules.pop("GUI", None)


@pytest.fixture
def fake_cv2(monkeypatch):
    """A stand-in cv2 module that records imshow and waitKey calls."""
    fake = mock.Mock(spec=["imshow", "waitKey"])
    monkeypatch.setitem(sys.modules, "cv2", fake)
    return fake


BGR_FRAME = np.random.default_rng(0).integers(0, 256, (360, 640, 3), dtype=np.uint8)
MASK = np.zeros((360, 640), dtype=bool)
MASK[100:200, 300:400] = True
MASK_UINT8 = np.where(MASK, 255, 0).astype(np.uint8)  # True -> 255, False -> 0


@pytest.mark.parametrize(
    ["image", "expected"],
    [
        (BGR_FRAME, BGR_FRAME),
        (MASK, MASK_UINT8),
        (MASK_UINT8, MASK_UINT8),
    ],
    ids=["BGR-frame", "bool-mask", "uint8-mask"],
)
def test_showImage(GUI, fake_cv2, image, expected):
    """Check showImage with expected valid inputs.

    We check that:
    * a BGR frame reaches imshow unchanged;
    * a boolean mask arrives as uint8 values 0 and 255;
    * a uint8 mask reaches imshow unchanged;
    * in all cases, waitKey(1) is called.
    """
    GUI.showImage(image)

    # check imshow and waitKey are called
    fake_cv2.imshow.assert_called_once()
    window, img_shown = fake_cv2.imshow.call_args.args
    fake_cv2.waitKey.assert_called_once_with(1)

    assert window == GUI.WINDOW

    assert img_shown.dtype == np.uint8
    np.testing.assert_array_equal(img_shown, expected)


def test_showImage_wrong_shape(GUI, fake_cv2):
    """
    Check an H x W x 4 image raises ValueError, and nothing is shown.
    """
    # fake_cv2 is needed: showImage looks for OpenCV before it checks the shape,
    # so without it CI would raise SystemExit instead
    with pytest.raises(ValueError, match="expected H x W x 3"):
        GUI.showImage(np.zeros((360, 640, 4), dtype=np.uint8))

    fake_cv2.imshow.assert_not_called()


def test_import_works_without_opencv():
    """GUI imports without OpenCV, and defines showImage.

    Simply importing the module does not require cv2. Calling
    showImage would raise an error without OpenCV; here we
    just check it is defined in the module.
    """
    with pytest.MonkeyPatch.context() as mp:
        # force import cv2 to return ImportError
        mp.setitem(sys.modules, "cv2", None)

        # replicate import path of a student
        mp.syspath_prepend(str(EXERCISE))

        # pop any possibly cached GUI module before importing
        sys.modules.pop("GUI", None)
        module = importlib.import_module("GUI")

        # check showImage
        assert callable(module.showImage)

    # don't leave this GUI cached for later imports
    sys.modules.pop("GUI", None)


def test_showImage_no_opencv(GUI, monkeypatch):
    """Without OpenCV, showImage stops with a message saying how to install it."""
    # monkeypatch cv2 to None to force ImportError
    monkeypatch.setitem(sys.modules, "cv2", None)

    with pytest.raises(SystemExit, match="GUI.showImage needs OpenCV: run uv sync"):
        GUI.showImage(np.zeros((2, 2, 3), dtype=np.uint8))


def test_real_opencv_works_with_our_numpy():
    """Check the installed OpenCV imports and processes a frame.

    This test catches an OpenCV release that does not work
    with the pinned numpy (which the fake cv2 above cannot check).
    """
    cv2 = pytest.importorskip("cv2")
    bgr = np.zeros((360, 640, 3), dtype=np.uint8)
    bgr[..., 2] = 255  # pure red, in BGR order

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    assert hsv.shape == bgr.shape
    assert hsv[0, 0].tolist() == [0, 255, 255]  # hue 0 (red), full saturation and value
