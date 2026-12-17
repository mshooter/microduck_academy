"""Tests for the vision module of the demo solution."""

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "exercises/fetch_ball/solution"))
import vision  # noqa: E402

# Head camera with the ball ahead, saved by `uv run python -m microduck_academy.smoke`
FRAME = Path(__file__).parent / "data" / "ball_ahead.jpg"
EXPECTED_BALL_CENTRE_X = 246


def test_detect_ball_finds_the_ball_in_a_sim_frame():
    ball = vision.detect_ball(cv2.imread(str(FRAME)))
    assert ball is not None
    assert abs(ball.cx - EXPECTED_BALL_CENTRE_X) < 10
    assert ball.r > 20


def test_detect_ball_returns_none_without_a_ball():
    assert vision.detect_ball(np.zeros((360, 640, 3), np.uint8)) is None
