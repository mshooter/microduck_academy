"""The server and the example client agree with docs/api.md, over a real socket.

One server is started for the whole module (loading the model and policies takes
about a second). Physics tests run in real time, so this file takes a few seconds.
"""

import base64
import subprocess
import sys
import time
from pathlib import Path

import pytest
from microduck_academy import duckd_sim
from microduck_academy.duckd_sim import BALL_RADIUS, ball_placement
from microduck_academy.hal_interfaces.client import DuckClient

ROOT = Path(__file__).resolve().parents[1]

# docs/api.md, section 2, robot.state: the keys every frame carries.
STATE_KEYS = {
    "t",
    "move",
    "head",
    "policy",
    "safety",
    "loop",
    "joints",
    "targets",
    "odom",
}
SAFETY_KEYS = {"fallen", "limp", "gravity"}
# docs/api.md, section 2, robot.subscribe: Pollen's SubscribeResult (lib.rs 1775 to 1800).
SUBSCRIBE_KEYS = {
    "accepted",
    "walk",
    "stand",
    "unavailable",
    "sitstand",
    "ground_pick",
    "kick_left",
    "kick_right",
    "roulade",
}


@pytest.fixture
def duck(server):
    server.sim.reset()
    d = DuckClient(server.path)
    d.call("hello", {"api_version": 16})
    yield d
    d.close()  # so the server stops streaming to a dead socket


def ball_xy(sim):
    """The ball's (x, y), world frame, read under the sim lock so x and y come from the same step."""
    with sim.lock:
        adr = sim.policy.ball_qpos_adr
        return tuple(sim.data.qpos[adr : adr + 2])


# -- wire shapes ------------------------------------------------------------------


def test_hello_reply_has_documented_fields(duck):
    reply = duck.call("hello", {"api_version": 16})
    assert set(reply) == {"api_version", "daemon_version", "revision"}
    assert reply["api_version"] == 16


def test_subscribe_reply_names_policies_with_the_real_robots_keys(duck):
    reply = duck.call("robot.subscribe", {"hz": 10})
    assert reply["accepted"] is True
    assert set(reply) <= SUBSCRIBE_KEYS, f"unknown keys {set(reply) - SUBSCRIBE_KEYS}"
    # check every loaded policy in the reply is specified as a file name, not a path
    # (`unavailable` is a reason, not a file; the simulator never sends it)
    policies = {k: v for k, v in reply.items() if k not in {"accepted", "unavailable"}}
    assert {"walk", "stand"} <= set(policies)
    for key, name in policies.items():
        assert name.endswith(".onnx") and "/" not in name, f"{key}: {name!r}"


def test_state_frame_has_documented_keys_and_nested_fallen(duck):
    reply = duck.call("robot.subscribe", {"hz": 50})
    assert reply["accepted"] is True
    state = duck.wait_for_state()
    assert set(state) == STATE_KEYS
    assert set(state["safety"]) == SAFETY_KEYS
    assert state["safety"]["fallen"] is False
    assert "fallen" not in state, "fallen must be nested under safety, not top level"
    assert (
        len(state["joints"]) == 14 and len(state["targets"]) == 14
    )  # this model has no mouth servo
    assert len(state["head"]) == 4
    assert state["policy"] in {"walk", "stand", "sit"}
    assert (
        state["safety"]["gravity"][2] < -0.9
    ), "upright: projected gravity points down"


def test_discrete_intents_answer_accepted(duck):
    assert duck.call("robot.stop") == {"accepted": True}
    look = duck.call("robot.look", {"x": 0.3, "y": 0.0, "z": -0.12})
    assert set(look) == {"head", "clamped"}
    assert set(look["head"]) == {"neck_pitch", "head_pitch", "head_yaw", "head_roll"}
    do = duck.call("robot.do", {"skill": "kick_left"})
    assert set(do) >= {"accepted"}


def test_unknown_method_and_bad_params_fail_loudly(duck):
    with pytest.raises(RuntimeError, match="-32601"):
        duck.call("robot.enable", {"enabled": True})
    with pytest.raises(RuntimeError, match="-32602"):
        duck.call("robot.do", {"skill": "kick_lef"})
    with pytest.raises(RuntimeError, match="-32602"):
        duck.call("robot.move", {"vx": 0.3, "speed": 1})


@pytest.mark.gl
def test_sim_frame_is_a_640x360_jpeg(duck):
    # 10 s, like CameraDuck.getImage: the first frame waits for the renderer to be created.
    reply = duck.call("sim.frame", timeout=10.0)
    assert (reply["width"], reply["height"], reply["format"]) == (640, 360, "jpeg")
    assert base64.b64decode(reply["data"])[:2] == b"\xff\xd8", "JPEG magic bytes"


def test_sim_frame_does_not_hold_the_sim_lock_while_rendering(monkeypatch):
    """A slow render must not stall the 50 Hz loop: the lock is held only to copy the state.

    Uses its own DuckSim with a fake renderer, so the test controls what happens mid-render.
    Calls frame_jpeg directly: the socket adds nothing to what is tested here. The fakes are
    patched on this instance, not the class: the module's server has its own render thread,
    which may still be warming up and must not run them.
    """
    import threading

    import numpy as np
    from microduck_academy import sim_setup

    lock_free_during_render = []

    sim = duckd_sim.DuckSim()

    def fake_render_one_frame(renderer, data):
        def probe():  # another thread that will ask for the lock
            got = sim.lock.acquire(timeout=0.5)
            lock_free_during_render.append(got)
            if got:
                sim.lock.release()

        t = threading.Thread(target=probe)

        t.start()
        t.join()
        return np.zeros((sim_setup.FRAME_H, sim_setup.FRAME_W, 3), dtype=np.uint8)

    monkeypatch.setattr(sim, "_make_renderer", lambda: object())
    monkeypatch.setattr(sim, "_render_one_frame", fake_render_one_frame)

    jpeg = sim.frame_jpeg()

    assert jpeg[:2] == b"\xff\xd8", "JPEG magic bytes"
    assert lock_free_during_render == [
        True
    ], "the control loop could not take the lock during a render"


def test_sim_frame_does_not_retry_a_renderer_that_failed(monkeypatch):
    """Retrying GLFW after it failed to start can hang: try once, then resend the first error.

    Own DuckSim, fake patched on the instance, as in the lock test above.
    """
    sim = duckd_sim.DuckSim()
    calls = []

    def broken_renderer():
        calls.append(1)
        raise RuntimeError("no display")

    monkeypatch.setattr(sim, "_make_renderer", broken_renderer)

    for _ in range(2):
        with pytest.raises(duckd_sim.RpcError, match="no display"):
            sim.frame_jpeg()
    assert (
        len(calls) == 1
    ), "the renderer must be tried once, then the first error resent"


def test_demo_script_runs_against_the_server(server):
    out = subprocess.run(
        [
            sys.executable,
            "examples/demo.py",
            "--socket",
            server.path,
            "--seconds",
            "0.5",
            "--vx",
            "0.3",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert out.returncode == 0, out.stderr
    assert "hello ->" in out.stdout and "subscribe -> {'accepted': True" in out.stdout
    assert "t=" in out.stdout and "x=" in out.stdout, "demo printed no odometry poses"


# -- physics, real time ----------------------------------------------------------


def test_walking_moves_the_duck_forward(duck):
    duck.call("robot.subscribe", {"hz": 20})
    first = duck.wait_for_state()
    x0, t0 = first["odom"]["position"][0], first["t"]
    wall_limit = time.monotonic() + 10.0
    while (
        duck.state()["t"] - t0 < 3.0 and time.monotonic() < wall_limit
    ):  # 3 s of simulated time
        duck.notify(
            "robot.move", {"vx": 0.3, "vy": 0.0, "vyaw": 0.0}
        )  # resend, or the deadman stops it
        time.sleep(0.05)
    state = duck.state()
    assert (
        state["t"] - t0 >= 3.0
    ), f"only {state['t'] - t0:.1f} s simulated in 10 s: the loop is far below real time"
    assert state["policy"] == "walk"
    assert state["move"]["applied"][0] == pytest.approx(0.3)
    assert (
        state["odom"]["position"][0] - x0 > 0.2
    ), "0.3 m/s commanded for 3 s (measured ~0.12 m/s achieved)"
    assert state["safety"]["fallen"] is False


def test_move_expires_without_resend(duck, wait_sim_seconds):
    duck.call("robot.subscribe", {"hz": 20})
    duck.notify("robot.move", {"vx": 0.3})
    state = wait_sim_seconds(duck, duckd_sim.MOVE_EXPIRY + 0.3)
    assert state["move"]["applied"] == [0.0, 0.0, 0.0]
    assert state["move"]["limited_by"] == ["expired"]


def head_offset(sim) -> list[float]:
    """The head command the policy is following right now, in HEAD_FIELDS order."""
    with sim.lock:
        return [round(float(v), 4) for v in sim.policy.head_offset]


HEAD_DOWN = {"neck_pitch": 0.0, "head_pitch": 0.4, "head_yaw": 0.0, "head_roll": 0.0}


def test_head_expires_without_resend(duck, server, wait_sim_seconds):
    duck.call("robot.subscribe", {"hz": 20})
    level = wait_sim_seconds(duck, 0.5)["head"][1]  # head_pitch, standing
    duck.notify("robot.head", HEAD_DOWN)
    held = wait_sim_seconds(duck, 0.3)["head"][1]
    assert head_offset(server.sim) == [0.0, 0.4, 0.0, 0.0]
    state = wait_sim_seconds(duck, duckd_sim.HEAD_EXPIRY + 0.7)
    assert head_offset(server.sim) == [0.0, 0.0, 0.0, 0.0]
    assert abs(state["head"][1] - level) < abs(
        held - level
    ), f"head_pitch {level:.2f} -> {held:.2f} -> {state['head'][1]:.2f}, expected back towards level"


def test_head_holds_while_resent(duck, server, wait_sim_seconds):
    duck.call("robot.subscribe", {"hz": 20})
    t0 = duck.wait_for_state()["t"]
    while duck.state()["t"] - t0 < duckd_sim.HEAD_EXPIRY * 3:
        duck.notify("robot.head", HEAD_DOWN)
        wait_sim_seconds(duck, 0.05)
    assert head_offset(server.sim) == [0.0, 0.4, 0.0, 0.0]


def test_look_does_not_expire_and_cancels_head_expiry(duck, server, wait_sim_seconds):
    duck.call("robot.subscribe", {"hz": 20})
    duck.notify("robot.head", {"head_yaw": 0.3})
    look = duck.call("robot.look", {"x": 0.3, "y": 0.0, "z": -0.12})
    wanted = [look["head"][k] for k in duckd_sim.HEAD_FIELDS]
    assert any(wanted)
    wait_sim_seconds(duck, duckd_sim.HEAD_EXPIRY + 0.5)
    assert head_offset(server.sim) == wanted


def camera_look_z(sim) -> float:
    """z of the camera's look direction in the world: 0 level, negative is down."""
    with sim.lock:
        R = sim.data.cam_xmat[sim.cam].reshape(3, 3)
        return float(-R[2, 2])  # MuJoCo cameras look along their own -z


def test_look_at_the_floor_turns_the_camera_down(duck, server, wait_sim_seconds):
    duck.call("robot.subscribe", {"hz": 20})
    wait_sim_seconds(duck, 1.0)  # settle standing
    z_level = camera_look_z(server.sim)
    duck.call("robot.look", {"x": 0.3, "y": 0.0, "z": -0.12})
    wait_sim_seconds(duck, 1.5)
    z_down = camera_look_z(server.sim)
    assert (
        z_down < z_level - 0.1
    ), f"look z went {z_level:.2f} -> {z_down:.2f}, expected more negative"


def test_spawn_ball_at_position(duck, server):
    reply = duck.call("sim.spawnBall", {"x": 0.8, "y": -0.2})
    assert reply["accepted"] is True

    adr = server.sim.policy.ball_qpos_adr
    with server.sim.lock:
        x, y, z = server.sim.data.qpos[adr : adr + 3].copy()

    assert (x, y) == pytest.approx((0.8, -0.2), abs=1e-3)
    assert z == pytest.approx(BALL_RADIUS, abs=1e-3)


@pytest.mark.parametrize(
    "params", [{}, {"ball_seed": None}], ids=["no-seed", "null-seed"]
)
def test_reset_without_seed_returns_ball_to_start(duck, server, params):
    # Move the ball away first: the fixture already reset it, so without this the test
    # would pass even if sim.reset never touched the ball.
    duck.call("sim.spawnBall", {"x": 1.0, "y": 0.4})

    reply = duck.call("sim.reset", params)

    assert reply["accepted"] is True
    assert ball_xy(server.sim) == pytest.approx((0.3, 0.0), abs=1e-3)


@pytest.mark.parametrize("seed", [0, 7])
def test_reset_with_seed_uses_ball_placement(duck, server, seed):
    reply = duck.call("sim.reset", {"ball_seed": seed})

    assert reply["accepted"] is True
    assert ball_xy(server.sim) == pytest.approx(ball_placement(seed), abs=1e-3)


@pytest.mark.parametrize(
    "bad_seed",
    ["42", True, 1.5, -1],
    ids=["string", "bool", "float", "negative"],
)
def test_reset_rejects_bad_seed(duck, server, bad_seed):
    duck.call("sim.spawnBall", {"x": 1.0, "y": 0.4})

    with pytest.raises(RuntimeError, match="-32602"):
        duck.call("sim.reset", {"ball_seed": bad_seed})

    # A rejected request changes nothing.
    assert ball_xy(server.sim) == pytest.approx((1.0, 0.4), abs=1e-3)


def test_reset_with_seed_refused_without_ball(
    duck, server, wait_sim_seconds, monkeypatch
):
    duck.notify("robot.move", {"vx": 0.3})
    duck.call("robot.subscribe", {"hz": 20})
    # Let the clock run, so a reset to 0 shows
    before = wait_sim_seconds(duck, 0.5)["t"]

    # What PolicyInference sets when the scene has no ball, so the real has_ball runs
    monkeypatch.setattr(server.sim.policy, "ball_qpos_adr", None)

    reply = duck.call("sim.reset", {"ball_seed": 7})

    assert reply == {"accepted": False, "reason": "no ball in this scene"}
    # A refused reset leaves the duck alone: the sim clock is not set back to 0 (every
    # reset goes through mj_resetData), and the last robot.move is not forgotten.
    with server.sim.lock:
        assert server.sim.data.time > before - 0.01
    assert server.sim.deadman.requested == [0.3, 0.0, 0.0]
