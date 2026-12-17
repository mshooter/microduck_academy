"""Detection of the ball in the duck camera frame."""

from typing import NamedTuple

import cv2
import numpy as np

# Ball colour
BALL_HUE_RANGE = (10, 35)  # orange to yellow hue (full hue range is 0 to 179)
MIN_SATURATION = 120  # strongly coloured: rules out grey floor and white lines
MIN_BRIGHTNESS = 100  # rules out deep shadow only; any brighter is accepted

BALL_HSV_LOWER = (BALL_HUE_RANGE[0], MIN_SATURATION, MIN_BRIGHTNESS)
BALL_HSV_UPPER = (BALL_HUE_RANGE[1], 255, 255)

# Ball mask
MORPHO_KERNEL = np.ones((5, 5), np.uint8)
MIN_AREA = 50  # for the ball in the frame, in pixels

# Target visualisation
TARGET_COLOR = (0, 255, 0)  # BGR: green, stands out on the blue floor and orange ball
NO_BALL_COLOR = (0, 0, 255)  # BGR: red
CROSSHAIR_SIZE = 10  # half-length of each crosshair arm, in pixels


class Ball(NamedTuple):
    """A detected ball, in pixels. Origin is the top-left corner, y grows downwards."""

    cx: int
    cy: int
    r: int


def compute_ball_mask(frame_bgr: np.ndarray) -> np.ndarray:
    """Return a mask of the ball-coloured pixels: 255 where orange, 0 elsewhere.

    Useful for debugging: GUI.showImage(vision.compute_ball_mask(frame))
    """
    # Working in HSV is good because shading mostly changes V (brightness),
    # while the hue stays about the same
    frame_hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(frame_hsv, BALL_HSV_LOWER, BALL_HSV_UPPER)

    # Remove specks
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, MORPHO_KERNEL)


def detect_ball(frame_bgr: np.ndarray) -> Ball | None:
    """Localise the ball centre and radius in the frame, or None if there is no ball."""
    mask = compute_ball_mask(frame_bgr)

    # Extract the outer contour of each blob
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    # Keep the largest one, if it is big enough to be the ball
    largest_contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest_contour) < MIN_AREA:
        return None

    # The enclosing circle copes better than the centroid when the ball is cut
    # off by the frame edge. However, the radius comes out a bit small
    (x, y), r = cv2.minEnclosingCircle(largest_contour)
    return Ball(int(x), int(y), int(r))


def draw_target(frame_bgr: np.ndarray, ball: Ball | None) -> np.ndarray:
    """Return a copy of the frame with the detected ball marked on it.

    Draws a circle around the ball and a crosshair at its centre, or a
    "no ball" label if `ball` is None. The input frame is left unchanged.

    The loop for the student would be:
        frame = HAL.getImage()
        ball = vision.detect_ball(frame)
        GUI.showImage(vision.draw_target(frame, ball))
    """
    # cv2 drawing functions change the input array, so we draw on a copy
    annotated = frame_bgr.copy()

    if ball is None:
        cv2.putText(
            annotated,
            "no ball",
            (10, 30),  # bottom-left corner of the text
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,  # font scale
            NO_BALL_COLOR,
            2,  # thickness
        )
        return annotated

    cv2.circle(annotated, (ball.cx, ball.cy), ball.r, TARGET_COLOR, 2)
    cv2.drawMarker(
        annotated,
        (ball.cx, ball.cy),
        TARGET_COLOR,
        cv2.MARKER_CROSS,
        2 * CROSSHAIR_SIZE,
        2,  # thickness
    )
    return annotated
