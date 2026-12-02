"""Simulation setup shared by the server and the smoke test.

Loading the model with the numbers the policies were trained with, building Pollen's policy
loop, resetting the pose, the two halves of the control loop (policy and physics), reading the
trunk pose and rendering the head camera. duckd_sim.py and smoke.py are built from these.
"""

import math
from pathlib import Path

import mujoco
import numpy as np

from microduck_academy.vendor.infer_policy import PolicyInference

# --- setup -------------------------------------------------------------------
# TODO: Works for an editable install (uv sync). If the package is ever installed non-editable,
# the assets must move into the package; this is a later problem.
ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets"
SCENE = ASSETS / "microduck" / "scene_ball.xml"
POLICIES = ASSETS / "policies"

# --- numbers the policies were trained with ---------------------------------------------
PHYSICS_DT = 0.005  # duck_playground.py overrides the XML's 0.002 to this
DECIMATION = 4  # one policy call per 4 physics steps: 50 Hz
CONTROL_DT = PHYSICS_DT * DECIMATION
# XL330 servos saturate at ~1.75 A. Torque = kt * I with kt = 0.36601 from Pollen's `bam`
# motor model (xl330, m6). Computed 2026-09-26; hardcoded so we do not depend on `bam`.
TORQUE_LIMIT_NM = 0.6405
FALL_Z = 0.08  # trunk lower than this means the duck fell (duck_bench.py)

# --- camera ------------------------------------------------------------------------------
CAMERA = "head_camera"
FRAME_W, FRAME_H = (
    640,
    360,
)  # the real duck's default stream (robotd-params Quality::Q360p30)
# Pollen's MJCF places `head_camera` with the CAD frame: as exported it looks BACKWARDS into the
# head shell and is rolled a quarter turn (the real sensor is mounted that way too; mediad leaves
# the rotation to the consumer). MuJoCo cameras look along their own -z with +y up. This is the
# orientation, in the head body's frame, that looks forward and upright. Derived 2026-09-26 by
# expressing (right=-y, up=+z, look=+x) in the world and converting with the body's rotation.
CAMERA_QUAT_FORWARD = (0.7071068, 0.0, 0.0, -0.7071068)

# PolicyInference's argument -> (file in assets/policies, key in the robot.subscribe reply).
# The keys are the real robot's SubscribeResult fields (duck-ipc-proto lib.rs 1775 to 1800).
POLICY_ROLES = {
    "walking_onnx_path": ("alpha_walking.onnx", "walk"),
    "standing_onnx_path": ("alpha_stand.onnx", "stand"),
    "sitstand_onnx_path": ("alpha_sitstand.onnx", "sitstand"),
    "ground_pick_onnx_path": ("alpha_ground_pick.onnx", "ground_pick"),
    "kick_left_onnx_path": ("ball_kick_left.onnx", "kick_left"),
    "kick_right_onnx_path": ("ball_kick_right.onnx", "kick_right"),
    "roulade_onnx_path": ("roulade.onnx", "roulade"),
}


def load_model() -> mujoco.MjModel:
    """The scene with the training timestep and the real servo's torque cap."""
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    model.opt.timestep = PHYSICS_DT
    model.actuator_forcerange[:, 0] = -TORQUE_LIMIT_NM
    model.actuator_forcerange[:, 1] = TORQUE_LIMIT_NM
    model.actuator_forcelimited[:] = 1
    cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, CAMERA)
    model.cam_quat[cam] = CAMERA_QUAT_FORWARD
    return model


def build_policy(model, data) -> PolicyInference:
    """Pollen's loop around the policies, with all shipped roles loaded."""
    paths = {role: str(POLICIES / file) for role, (file, _) in POLICY_ROLES.items()}
    return PolicyInference(
        model, data, new_cmd_obs=True, use_projected_gravity=True, **paths
    )


def reset_pose(model, data, policy) -> None:
    """Stand the duck at the origin in its default pose, standing policy active."""
    mujoco.mj_resetData(model, data)
    adr = policy._trunk_qpos_adr
    data.qpos[adr : adr + 3] = [0.0, 0.0, 0.125]  # trunk x, y, z
    data.qpos[adr + 3 : adr + 7] = [1, 0, 0, 0]  # no rotation
    for i, qi in enumerate(policy.joint_qpos_indices):
        data.qpos[qi] = policy.default_pose[i]
    data.ctrl[:] = policy.default_pose
    policy.last_action[:] = 0
    policy.set_vel_cmd(0.0, 0.0, 0.0)
    mujoco.mj_forward(model, data)


# --- the two halves of the loop, kept apart on purpose (this is what Gazebo replaces) ---


def control_tick(policy) -> None:
    """One 50 Hz step: advance timed behaviours, run the policy, write motor targets."""
    policy.update_ground_pick_phase(CONTROL_DT)
    policy.update_behavior(CONTROL_DT)
    policy.apply_action(policy.infer())


def step_physics(model, data, n: int = DECIMATION) -> None:
    for _ in range(n):
        mujoco.mj_step(model, data)


# --- reading the robot ------------------------------------------------------------------


def trunk_pose(policy):
    """x, y, z in metres and yaw in radians, from the trunk's free joint."""
    q = policy.data.qpos
    adr = policy._trunk_qpos_adr
    x, y, z = (float(v) for v in q[adr : adr + 3])
    qw, qx, qy, qz = q[adr + 3 : adr + 7]
    yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    return x, y, z, yaw


_gl_error: Exception | None = None


def make_renderer(
    model, width: int = FRAME_W, height: int = FRAME_H
) -> mujoco.Renderer:
    """Make a mujoco.Renderer, trying OpenGL at most once per process.

    On a machine with no display (like CI), the first try fails. Trying again
    after that can hang, so later calls re-raise the first error instead.

    Both render_frame and every DuckSim get their renderer from here, so they
    share that one try.
    """
    global _gl_error
    if _gl_error is not None:
        raise RuntimeError(f"no OpenGL context (first failure: {_gl_error})")
    try:
        return mujoco.Renderer(model, height=height, width=width)
    except Exception as e:
        _gl_error = e
        raise


def render_frame(
    model, data, width: int = FRAME_W, height: int = FRAME_H
) -> np.ndarray:
    """RGB image from the head camera, no window needed. Needs an OpenGL context (EGL/GLX/CGL)."""
    renderer = make_renderer(model, width=width, height=height)
    try:
        renderer.update_scene(data, camera=CAMERA)
        return renderer.render().copy()
    finally:
        renderer.close()
