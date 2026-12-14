import os
import sys

# MuJoCo picks its GL backend from MUJOCO_GL when mujoco is first imported, and defaults to
# GLFW, which needs a display. On Linux with no display (SSH, WSL without WSLg, Docker) use
# EGL instead: it renders headless, on the GPU or on Mesa's software renderer. This runs
# before any of our modules import mujoco. A MUJOCO_GL the user set is kept.
if (
    sys.platform.startswith("linux")
    and not os.environ.get("DISPLAY")
    and not os.environ.get("WAYLAND_DISPLAY")
):
    os.environ.setdefault("MUJOCO_GL", "egl")


def main() -> None:
    print("Hello from microduck-academy!")
