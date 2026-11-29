"""Student-facing GUI to show an image in a window.

The window is an OpenCV window on the client. When this exercise moves to
the Academy repo, this module becomes the web GUI, and student code stays the same.

The exercise needs OpenCV, which lives in the `exercise` dependency group:
`uv sync --group exercise`. (Use opencv-python, not opencv-python-headless,
which cannot open windows.)

On macOS, OpenCV windows only work from the main thread, which is where the
student's loop runs.
"""

import numpy as np

WINDOW = "Duck camera"


def _require_cv2():
    try:
        import cv2
    except ImportError:
        raise SystemExit(
            "GUI.showImage needs OpenCV: uv sync --group exercise"
        ) from None
    return cv2


def showImage(image: np.ndarray) -> None:
    """Show `image` in the camera window, replacing the last one.

    Accepts both:
    * what HAL.getImage() returns (H x W x 3 BGR uint8), or
    * a one-channel image such as a threshold mask (H x W, uint8 or bool).
    """
    cv2 = _require_cv2()
    image = np.asarray(image)

    # For a mask: show True as white
    if image.dtype == bool:
        image = image.astype(np.uint8) * 255

    if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] != 3):
        raise ValueError(
            f"showImage: expected H x W x 3 (BGR) or H x W, got shape {image.shape}"
        )

    cv2.imshow(WINDOW, image)
    cv2.waitKey(1)  # lets OpenCV draw the window; without it nothing appears
