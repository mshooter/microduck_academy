"""State machine for the fetch exercise: find the ball and walk up to it.

First version: SEARCH -> APPROACH -> DONE. The duck turns until it sees the
ball, then walks towards it, steering to keep it in the middle of the frame,
and stops when the ball reaches the bottom of the frame.

Planned next: ROULADE at the ball, then RETURN to where the duck started.

Start duckd_sim.py first, then:
    uv run python exercises/fetch_ball/solution/fetch.py
"""

import sys
from pathlib import Path

import vision
from vision import Ball

# A student's script sits next to HAL.py, GUI.py and Frequency.py. This
# solution lives in its own folder, so make the template folder importable.
TEMPLATE = Path(__file__).resolve().parents[1] / "python_template"
sys.path.insert(0, str(TEMPLATE))

import Frequency  # noqa: E402  (must come after the sys.path change)
import GUI  # noqa: E402
import HAL  # noqa: E402  (connects to the duck server on import)

LOOP_HZ = 20

# Frame size, in pixels
FRAME_WIDTH = 640
FRAME_HEIGHT = 360

# SEARCH parameters
# w = 1.0 turns it about 0.4 rad/s in practice.
SEARCH_W = 1.0  # w command, positive turns left; at about 0.5 the duck barely moves

# APPROACH parameters
APPROACH_V = 0.3  # m/s; below about 0.25 the duck stands still
APPROACH_P_GAIN = 0.8  # proportional gain applied to the ball horizontal error
MAX_NO_BALL_FRAMES = 5  # frames in a row without the ball before searching again

# Ball REACHED state
# The ball is "reached" once its bottom edge is 1/10 from the bottom edge of the frame.
# With the head level, the floor closer than about 0.5 m is out of view, so this
# stops the duck at roughly half a metre from the ball.
REACHED_BOTTOM_Y = 0.9 * FRAME_HEIGHT
REACHED_DELTA_X_RANGE = 0.2  # the ball also has to be within 20% of the frame centre


def search(ball: Ball | None, missed: int) -> str:
    """Turn in place until the ball is seen.

    `missed` is unused here; every state handler takes
    the same arguments so main can dispatch through STATE_HANDLERS.
    """
    if ball is not None:
        return "APPROACH"
    HAL.setV(0)
    HAL.setW(SEARCH_W)
    return "SEARCH"


def approach(ball: Ball | None, missed: int) -> str:
    """Walk towards the ball, keeping it in the middle of the frame."""
    if ball is None:
        # A couple missed frames may be common while the duck sways, so
        # we keep the APPROACH state for a few frames before going back to search
        if missed >= MAX_NO_BALL_FRAMES:
            return "SEARCH"
        return "APPROACH"

    # delta_x is the ball's horizontal offset from the frame centre,
    # normalised by the half-width: -1 at the left edge, +1 at the right.
    delta_x = (ball.cx - FRAME_WIDTH / 2) / (FRAME_WIDTH / 2)
    ball_bottom_y = ball.cy + ball.r

    if ball_bottom_y >= REACHED_BOTTOM_Y:
        if abs(delta_x) <= REACHED_DELTA_X_RANGE:
            return "DONE"

        # If ball is not horizontally centred: walking on would lose it out of the
        # bottom of the frame, so turn in place to face it first
        HAL.setV(0)

        # A ball on the left side (i.e. delta_x < 0) needs a left turn,
        # which is a positive w.
        HAL.setW(SEARCH_W if delta_x < 0 else -SEARCH_W)
        return "APPROACH"

    HAL.setV(APPROACH_V)
    HAL.setW(
        -APPROACH_P_GAIN * delta_x
    )  # w and delta_x have opposite signs; w<0 turns right, delta_x > 0 has the ball to the right
    return "APPROACH"


STATE_HANDLERS = {
    "SEARCH": search,
    "APPROACH": approach,
}


def main() -> None:
    state = "SEARCH"
    frames_no_ball = 0  # frames in a row without the ball
    print("state:", state)

    try:
        while state != "DONE":
            frame = HAL.getImage()
            ball = vision.detect_ball(frame)
            GUI.showImage(vision.draw_target(frame, ball))

            if HAL.isFallen():
                print("the duck fell over")
                break

            if ball is not None:
                frames_no_ball = 0
            else:
                frames_no_ball += 1

            new_state = STATE_HANDLERS[state](ball, frames_no_ball)

            if new_state != state:
                print("state:", new_state, ball)
            state = new_state

            Frequency.tick(LOOP_HZ)
    finally:
        HAL.stop()


if __name__ == "__main__":
    main()
