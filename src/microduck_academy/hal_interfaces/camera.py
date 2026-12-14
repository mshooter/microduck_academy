"""
Camera interface to extract BGR image from sim.frame

Follows the Academy's CameraNode. When porting to hardware, this is the only class
to replace. It uses `sim.frame` which exists only in the simulator. Everything else
in `hal_interfaces` already uses the real duck's protocol.

The real duck streams images from a separate video service. Its camera is mounted
90 degrees from upright, so frames arrive sideways. The hardware CameraDuck must
rotate them upright. See docs/api.md.
"""

import base64
import io

import numpy as np
from PIL import Image

from microduck_academy.hal_interfaces.client import DuckClient


class CameraDuck:
    def __init__(self, client: DuckClient):
        self._duck = client

    def getImage(self) -> np.ndarray:
        """Head camera, 360x640x3 BGR uint8."""
        # Longer than the server's own 5 s wait for the render thread (DuckSim.frame_jpeg),
        # so a slow first frame (the renderer is still being created) still arrives, and a
        # failed render comes back as the server's error rather than a client timeout.
        frame = self._duck.call("sim.frame", timeout=10.0)

        # Check format
        if frame["format"] != "jpeg":
            raise ValueError(f"sim.frame: expected a jpeg, got {frame['format']!r}")

        rgb = np.asarray(
            Image.open(
                io.BytesIO(base64.b64decode(frame["data"])),
            ).convert("RGB"),
        )
        # return BGR order like the other Academy's getImage() functions
        return rgb[:, :, ::-1].copy()
