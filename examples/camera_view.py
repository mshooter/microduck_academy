"""Demo usage of student-facing GUI.

It connects to the duck server, then loops over CameraDuck.getImage() → GUI.showImage()
for a few seconds, while walking forward.

Needs OpenCV: uv sync --group exercise

Start duckd_sim.py first, then:
    uv run python examples/camera_view.py

To set the walking speed (default 0.3):
    uv run python examples/camera_view.py --vx 0.5

To just look, set vx to 0:
    uv run python examples/camera_view.py --vx 0
"""

import argparse
import sys
import time
from pathlib import Path

from microduck_academy.hal_interfaces.camera import CameraDuck
from microduck_academy.hal_interfaces.client import API_VERSION, DuckClient
from microduck_academy.hal_interfaces.motors import MotorsDuck

# GUI.py lives with the exercise template, not in the package: make that folder
# importable, like it is for a student script running from it.
TEMPLATE = (
    Path(__file__).resolve().parents[1] / "exercises" / "fetch_ball" / "python_template"
)
sys.path.insert(0, str(TEMPLATE))

import GUI  # noqa: E402  (must come after the sys.path change)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--socket", default="/tmp/duckd.sock")
    ap.add_argument(
        "--vx",
        type=float,
        default=0.3,
        help="m/s; below ~0.25 the walker does not move",
    )
    ap.add_argument("--seconds", type=float, default=5.0)
    args = ap.parse_args()

    # instantiate client and connect
    duck = DuckClient(args.socket)
    print("hello ->", duck.call("hello", {"api_version": API_VERSION}))

    # instantiate hardware interfaces
    motors = MotorsDuck(duck)
    camera = CameraDuck(duck)

    # walk forward for a few seconds and show camera view
    motors.sendV(args.vx)
    t_start = time.monotonic()
    t_end = t_start + args.seconds
    frame_counter = 0
    while time.monotonic() < t_end:
        frame = camera.getImage()
        GUI.showImage(frame)
        frame_counter += 1

    # frame rate
    elapsed = time.monotonic() - t_start
    print(
        f"{frame_counter} frames in {elapsed:.1f} s: {frame_counter / elapsed:.1f} fps"
    )

    # stop and close motors
    motors.stop()
    motors.close()

    # close connection
    duck.close()


if __name__ == "__main__":
    main()
