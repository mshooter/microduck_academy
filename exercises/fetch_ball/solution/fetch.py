"""State machine for the fetch exercise: find the ball, walk up to it and sit.

SEARCH -> APPROACH -> LOOK_DOWN -> CLOSE_IN -> LOOK_CLOSER -> LAST_STEP -> DONE, then sit.
The duck turns until it sees the ball, then walks towards it, steering to keep it in
the middle of the frame. Each time the ball reaches the bottom of the frame it looks
lower and walks on, so it stops right by the ball. Then it sits, looking at it.

Start duckd_sim.py first:
    uv run python -m microduck_academy.duckd_sim --viewer

Then in a separate terminal, run this script:
    uv run python exercises/fetch_ball/solution/fetch.py

Each run resets the sim first, which places the duck at the start position and the ball at a
random spot in front of it. The ball placement is the same for every run with the same seed.
The seed is 42 by default. To pass a different seed:
    uv run python exercises/fetch_ball/solution/fetch.py --ball-seed 888
"""

import argparse
import sys
import time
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

# Points to look at, m, trunk frame. Each time the ball reaches the bottom of the view the
# duck looks lower and walks on, so it ends within beak reach. Measured in the sim:
# LOOK_DOWN stops it ~0.2 m from the ball, LOOK_CLOSER ~0.1 m. LOOK_CLOSER is about as low
# as the head goes.
LOOK_LEVEL = (1.0, 0.0, 0.05)  # straight ahead at camera height: the default head pose
LOOK_DOWN = (0.3, 0.0, -0.12)
LOOK_CLOSER = (0.1, 0.0, -0.12)
SETTLE_SECONDS = 1.0  # standing still before sitting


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


def walk_to_ball(ball: Ball | None, missed: int, state: str, reached: str) -> str:
    """Walk towards the ball, keeping it in the middle of the frame."""
    if ball is None:
        # A couple missed frames may be common while the duck sways, so
        # we keep the APPROACH state for a few frames before going back to search
        if missed >= MAX_NO_BALL_FRAMES:
            HAL.lookAt(*LOOK_LEVEL)  # search with the head level
            return "SEARCH"
        return state

    # delta_x is the ball's horizontal offset from the frame centre,
    # normalised by the half-width: -1 at the left edge, +1 at the right.
    delta_x = (ball.cx - FRAME_WIDTH / 2) / (FRAME_WIDTH / 2)
    ball_bottom_y = ball.cy + ball.r

    if ball_bottom_y >= REACHED_BOTTOM_Y:
        if abs(delta_x) <= REACHED_DELTA_X_RANGE:
            return reached

        # If ball is not horizontally centred: walking on would lose it out of the
        # bottom of the frame, so turn in place to face it first
        HAL.setV(0)

        # A ball on the left side (i.e. delta_x < 0) needs a left turn,
        # which is a positive w.
        HAL.setW(SEARCH_W if delta_x < 0 else -SEARCH_W)
        return state

    HAL.setV(APPROACH_V)
    HAL.setW(
        -APPROACH_P_GAIN * delta_x
    )  # w and delta_x have opposite signs; w<0 turns right, delta_x > 0 has the ball to the right
    return state


def wait_for_head(ball: Ball | None, missed: int, state: str, next_state: str) -> str:
    """Stand still while the head tilts, until the ball has risen off the bottom of the view."""
    HAL.setV(0)
    HAL.setW(0)
    if ball is None:
        return "SEARCH" if missed >= MAX_NO_BALL_FRAMES else state
    return next_state if ball.cy + ball.r < REACHED_BOTTOM_Y else state


def approach(ball: Ball | None, missed: int) -> str:
    if (
        new_state := walk_to_ball(ball, missed, "APPROACH", reached="LOOK_DOWN")
    ) == "LOOK_DOWN":
        HAL.lookAt(*LOOK_DOWN)
    return new_state


def look_down(ball: Ball | None, missed: int) -> str:
    return wait_for_head(ball, missed, "LOOK_DOWN", next_state="CLOSE_IN")


def close_in(ball: Ball | None, missed: int) -> str:
    if (
        new_state := walk_to_ball(ball, missed, "CLOSE_IN", reached="LOOK_CLOSER")
    ) == "LOOK_CLOSER":
        HAL.lookAt(*LOOK_CLOSER)
    return new_state


def look_closer(ball: Ball | None, missed: int) -> str:
    return wait_for_head(ball, missed, "LOOK_CLOSER", next_state="LAST_STEP")


def last_step(ball: Ball | None, missed: int) -> str:
    return walk_to_ball(ball, missed, "LAST_STEP", reached="DONE")


def show_camera() -> None:
    frame = HAL.getImage()
    GUI.showImage(vision.draw_target(frame, vision.detect_ball(frame)))


def show_camera_for(seconds: float) -> None:
    """Keep the camera window live for a while, e.g. while the duck settles or sits."""
    start = time.monotonic()
    while time.monotonic() - start < seconds:
        show_camera()
        Frequency.tick(LOOP_HZ)


def sit() -> None:
    """Sit down by the ball, still looking at it, and keep the camera live while it settles."""
    # Stop and let the duck settle first: sitting while it still walks carries it onto the ball.
    HAL.stop()
    show_camera_for(SETTLE_SECONDS)
    print("sit_toggle", "started" if HAL.doSkill("sit_toggle") else "refused")
    show_camera_for(4.0)


STATE_HANDLERS = {
    "SEARCH": search,
    "APPROACH": approach,
    "LOOK_DOWN": look_down,
    "CLOSE_IN": close_in,
    "LOOK_CLOSER": look_closer,
    "LAST_STEP": last_step,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--ball-seed",
        type=int,
        default=42,
        help="Seed for the ball's random placement after the sim reset (default: %(default)s)",
    )
    args = ap.parse_args()

    reply = HAL.duck.call("sim.reset", {"ball_seed": args.ball_seed})
    if not reply.get("accepted"):
        sys.exit(f"sim.reset refused: {reply.get('reason')}")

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
        if state == "DONE":
            sit()
    finally:
        HAL.stop()


if __name__ == "__main__":
    main()
