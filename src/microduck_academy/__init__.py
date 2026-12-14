import os
import sys

# MuJoCo's default GL backend (GLFW) needs a display. So on Linux with no display (SSH,
# Docker, WSL without WSLg) we default MUJOCO_GL to EGL, which renders headless.
# This must run before mujoco is imported; a MUJOCO_GL the user sets wins.
if (
    sys.platform.startswith("linux")
    and not os.environ.get("DISPLAY")
    and not os.environ.get("WAYLAND_DISPLAY")
):
    os.environ.setdefault("MUJOCO_GL", "egl")


def main() -> None:
    print("Hello from microduck-academy!")
