"""Learned policies: matching them with robots and cameras, the control loop and the policy server.

The model is a stand-in here. ``test_lerobot_real.py`` runs real LeRobot policies in their own process.
"""

from __future__ import annotations

import importlib.util
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from zion_agent.cameras.base import CameraFrame
from zion_agent.config import AppConfig, PolicyProfile
from zion_agent.lerobot_bridge.client import WorkerError
from zion_agent.robots.base import CommandResult, RobotError, RobotState
from zion_agent.vla.base import VLAError
from zion_agent.vla.binding import bind
from zion_agent.vla.manager import VLAManager

SO101 = {j: (-100.0, 100.0) for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")}
SO101["gripper"] = (0.0, 100.0)
B601 = {j: (-150.0, 150.0) for j in (*list(SO101)[:4], "wrist_yaw", "wrist_roll")} | {"gripper": (0.0, 270.0)}


class Arm:
    """A robot that goes where it is told and remembers it."""

    is_connected = True

    def __init__(self, limits=SO101):
        self.limits, self.sent, self.error = limits, [], None
        self.now = dict.fromkeys(limits, 0.0)

    def get_joint_limits(self):
        return self.limits

    def normalize_joint_name(self, name):
        if name not in self.limits:
            raise RobotError("invalid_joint", name)
        return name

    def get_state(self):
        return RobotState(ts=0.0, joint_positions_deg=dict(self.now), gripper_open_percent=0.0)

    def gripper_percent_to_raw(self, percent):
        return percent / 100 * self.limits["gripper"][1]

    def gripper_raw_to_percent(self, raw):
        return raw / self.limits["gripper"][1] * 100

    def stream_joints(self, targets, duration_s):
        if self.error:
            return CommandResult(ok=False, message=self.error, error={"code": self.error})
        self.sent.append(dict(targets))
        self.now.update(targets)
        time.sleep(duration_s)
        return CommandResult(ok=True)


class Cameras:
    def __init__(self, *names):
        self.names, self.asked = names, []

    def list_cameras(self):
        return [{"camera_id": f"cam:{n}", "alias": n, "enabled": True} for n in self.names]

    def resolve(self, name):
        return name if name.startswith("cam:") else f"cam:{name}"

    def capture(self, camera, *, width, height, **_):
        self.asked.append((camera, width, height))
        return CameraFrame(camera=camera, rgb=np.zeros((height, width, 3), np.uint8))


def spec(action=6, state=6, images=("top",), **more):
    return {
        "type": "act",
        "images": {f"observation.images.{n}": [3, 48, 64] for n in images},
        "action_dim": action,
        "state_dim": state,
        "state_names": [],
        "action_names": [],
        "other_inputs": [],
        "fps": 100.0,
        **more,
    }


class Worker:
    """Answers like the LeRobot process, with a policy that adds one to every joint."""

    running = True

    def __init__(self, description):
        self.spec, self.calls, self.fail = description, [], {}
        self.rows = 2

    def problem(self):
        return ""

    def retain(self, user):
        pass

    def close(self):
        self.calls.append("close")

    def call(self, op, *, timeout_s=None, **args):
        self.calls.append(op)
        if op in self.fail:
            raise self.fail[op]
        if op == "policy_load":
            return {**self.spec, "path": args["path"], "revision": "abc"}
        if op == "policy_predict":
            self.last = args
            return np.tile(np.asarray(args["state"]) + 1, (self.rows, 1))
        return None


def manager(worker, arms, cameras, *profiles, backend="lerobot", **settings):
    config = AppConfig()
    config.vla.policies = list(profiles) or [PolicyProfile(name="pick", path="someone/pick")]
    for name, value in settings.items():
        setattr(config.vla, name, value)
    m = VLAManager(config, context_provider=lambda: {"robots": arms, "cameras": cameras})
    m.lerobot_worker = worker
    m.set_backend(backend)
    return m


def finish(m, **kw):
    return m.wait(m.start_task("pick the cube", **kw)["execution_id"], timeout_s=10)


# -- binding ------------------------------------------------------------------- #


def test_joints_are_matched_by_the_names_in_the_training_data():
    names = [f"{j}.pos" for j in reversed(SO101)]
    b = bind(spec(action_names=names, state_names=names), PolicyProfile(), {"main": Arm()}, Cameras("top"))
    assert [c.joint for c in b.action] == list(reversed(SO101)) and b.notes == []
    assert b.targets([1, 2, 3, 4, 5, 6])["main"]["gripper"] == 1


def test_two_arm_policy_moves_the_arm_its_joint_names_say():
    names = [f"{arm}_{j}.pos" for arm in ("left", "right") for j in SO101]
    arms = {"right": Arm(), "left": Arm()}
    b = bind(spec(12, 12, action_names=names, state_names=names), PolicyProfile(), arms, Cameras("top"))
    targets = b.targets(range(12))
    assert targets["left"]["shoulder_pan"] == 0 and targets["right"]["shoulder_pan"] == 6
    arms["right"].now["gripper"] = 9.0
    assert b.read_state()[-1] == 9.0


def test_one_arm_policy_with_two_robots_needs_to_know_which():
    arms = {"left": Arm(), "right": Arm()}
    names = [f"{j}.pos" for j in SO101]
    with pytest.raises(VLAError, match=r"left\.shoulder_pan"):
        bind(spec(action_names=names), PolicyProfile(), arms, Cameras("top"))
    b = bind(spec(action_names=names), PolicyProfile(arm="right"), arms, Cameras("top"))
    assert b.arms == ["right"]


def test_so101_policy_holds_the_extra_joint_of_a_b601():
    b = bind(spec(), PolicyProfile(), {"main": Arm(B601)}, Cameras("top"))
    assert "wrist_yaw is held" in b.notes[0]
    assert b.targets([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])["main"] == {
        "shoulder_pan": 1.0,
        "shoulder_lift": 2.0,
        "elbow_flex": 3.0,
        "wrist_flex": 4.0,
        "wrist_roll": 5.0,
        "gripper": 6.0,
    }


def test_an_action_that_is_not_joints_is_refused():
    names = ["x", "y", "z", "roll", "pitch", "yaw"]
    with pytest.raises(VLAError, match="x, y, z") as err:
        bind(spec(action_names=names), PolicyProfile(), {"main": Arm()}, Cameras("top"))
    assert err.value.code == "invalid_binding"
    with pytest.raises(VLAError, match="4 action values"):
        bind(spec(action=4), PolicyProfile(), {"main": Arm()}, Cameras("top"))
    with pytest.raises(VLAError, match="environment_state"):
        bind(spec(other_inputs=["observation.environment_state"]), PolicyProfile(), {"main": Arm()}, Cameras("top"))


def test_listed_joints_and_reversed_sign_win_over_the_names():
    profile = PolicyProfile(joints=["-shoulder_lift", "gripper"])
    arm = Arm()
    arm.now["shoulder_lift"] = 5.0
    b = bind(spec(2, 2, action_names=["a", "b"]), profile, {"main": arm}, Cameras("top"))
    assert b.targets([10, 20])["main"] == {"shoulder_lift": -10, "gripper": 20}
    assert b.read_state().tolist() == [-5.0, 0.0]
    with pytest.raises(VLAError, match="same joint twice"):
        bind(spec(2, 2), PolicyProfile(joints=["gripper", "gripper"]), {"main": arm}, Cameras("top"))


@pytest.mark.parametrize(
    "units,pan,gripper", [("robot", 50.0, 50.0), ("gripper_percent", 50.0, 135.0), ("normalized", 75.0, 135.0)]
)
def test_units_convert_both_ways(units, pan, gripper):
    arm = Arm(B601)
    b = bind(spec(7, 7), PolicyProfile(units=units), {"main": arm}, Cameras("top"))
    targets = b.targets([50.0] * 7)["main"]
    assert targets["shoulder_pan"] == pytest.approx(pan) and targets["gripper"] == pytest.approx(gripper)
    arm.now.update(targets)
    assert b.read_state() == pytest.approx([50.0] * 7)


def test_cameras_are_matched_by_setting_then_name_then_order():
    s, arms = spec(images=("wrist", "front")), {"main": Arm()}
    b = bind(s, PolicyProfile(), arms, Cameras("front", "wrist"))
    assert b.cameras == {"observation.images.wrist": "cam:wrist", "observation.images.front": "cam:front"}
    b = bind(s, PolicyProfile(cameras={"front": "side"}), arms, Cameras("side", "wrist"))
    assert b.cameras["observation.images.front"] == "cam:side" and not [n for n in b.notes if "camera" in n]
    b = bind(s, PolicyProfile(), arms, Cameras("a", "b"))
    assert list(b.cameras.values()) == ["cam:a", "cam:b"] and sum("No camera is called" in n for n in b.notes) == 2
    with pytest.raises(VLAError, match="none left for front"):
        bind(s, PolicyProfile(), arms, Cameras("wrist"))


# -- control loop -------------------------------------------------------------- #


def test_policy_moves_the_robot_and_asks_for_verification():
    worker, arm, cameras = Worker(spec()), Arm(), Cameras("top")
    m = manager(worker, {"main": arm}, cameras)
    status = m.status()
    assert status["available"] and not status["loaded"]
    record = finish(m, max_steps=5)
    assert record["state"] == "succeeded" and record["needs_verification"], record
    assert record["result"]["steps_executed"] == 5 and record["result"]["prediction_chunks"] == 3
    assert record["result"]["revision"] == "abc"
    assert [s["elbow_flex"] for s in arm.sent] == [1, 1, 2, 2, 3]
    assert cameras.asked[0] == ("cam:top", 64, 48) and worker.last["task"] == "pick the cube"
    assert m.status()["loaded"]
    finish(m, max_steps=1)
    assert worker.calls.count("policy_load") == 1 and worker.calls.count("policy_reset") == 2


def test_chunk_limit_looks_at_the_scene_more_often():
    worker, arm = Worker(spec()), Arm()
    finish(manager(worker, {"main": arm}, Cameras("top"), chunk_size=1), max_steps=4)
    assert worker.calls.count("policy_predict") == 4


def test_the_language_model_can_choose_between_policies():
    worker = Worker(spec())
    pick = PolicyProfile(name="pick", path="a/pick", description="Picks cubes")
    fold = PolicyProfile(name="fold", path="a/fold", description="Folds towels")
    m = manager(worker, {"main": Arm()}, Cameras("top"), pick, fold)
    listed = m.status()["policies"]
    assert [(p["name"], p["description"], p["selected"]) for p in listed] == [
        ("pick", "Picks cubes", True),
        ("fold", "Folds towels", False),
    ]
    assert finish(m, max_steps=1, policy="fold")["result"]["model_id"] == "a/fold"
    with pytest.raises(VLAError, match="Available: pick, fold"):
        m.start_task("x", policy="cook")


def test_stopping_the_robot_ends_the_policy():
    worker, arm = Worker(spec()), Arm()
    m = manager(worker, {"main": arm}, Cameras("top"))
    started = m.start_task("pick", max_steps=5000)
    time.sleep(0.2)
    m.cancel_active()
    assert m.wait(started["execution_id"], timeout_s=5)["state"] == "cancelled"
    count = len(arm.sent)
    time.sleep(0.05)
    assert count and len(arm.sent) == count


def test_emergency_stop_and_model_errors_end_the_execution():
    worker, arm = Worker(spec()), Arm()
    m = manager(worker, {"main": arm}, Cameras("top"))
    arm.error = "estop_latched"
    record = finish(m)
    assert record["state"] == "failed" and record["error"]["details"]["code"] == "estop_latched"
    arm.error = None
    worker.fail["policy_predict"] = WorkerError("invalid_action", "not a number")
    assert finish(m)["error"]["message"] == "not a number" and arm.sent == []
    m.backend.spec = {}
    worker.fail["policy_load"] = WorkerError("low_memory", "needs 9 GB")
    record = finish(m)
    assert record["error"]["code"] == "unavailable" and "9 GB" in record["error"]["message"]


def test_time_limit_does_not_count_loading():
    class Slow(Worker):
        def call(self, op, **kw):
            if op == "policy_load":
                time.sleep(0.6)
            return super().call(op, **kw)

    m = manager(Slow(spec()), {"main": Arm()}, Cameras("top"))
    assert finish(m, max_steps=3, timeout_s=0.5)["state"] == "succeeded"


def test_other_settings_do_not_unload_the_policy():
    worker = Worker(spec())
    m = manager(worker, {"main": Arm()}, Cameras("top"))
    m.load()
    m.config.vla.max_steps = 7
    m.apply_config()
    assert m.status()["loaded"] and "close" not in worker.calls
    m.config.vla.backend = "none"
    m.apply_config()
    assert not m.status()["available"] and "close" in worker.calls


def test_policies_survive_saving():
    config = AppConfig()
    config.vla.policies = [PolicyProfile(name="a", path="x/y", joints=["left.gripper"], cameras={"top": "c"})]
    assert AppConfig.from_dict(config.to_dict()).vla.policies == config.vla.policies


# -- server -------------------------------------------------------------------- #


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setenv("ZION_AGENT_VLA_TOKEN", "test-token")
    path = Path(__file__).resolve().parents[1] / "scripts" / "vla_server.py"
    module_spec = importlib.util.spec_from_file_location("vla_server", path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)

    class Runtime:
        loaded = False
        error = None

        def load(self, path, revision, device):
            self.loaded = True
            return spec(path=path)

        def reset(self):
            pass

        def unload(self):
            self.loaded = False

        def predict(self, images, state, task):
            if self.error:
                raise self.error
            assert images["observation.images.top"].shape == (48, 64, 3)
            return np.asarray([state + 1])

    runtime = Runtime()
    http = ThreadingHTTPServer(("127.0.0.1", 0), module.make_handler(runtime, "test-token", 4))
    threading.Thread(target=http.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    yield runtime, f"http://127.0.0.1:{http.server_address[1]}", module
    http.shutdown()
    http.server_close()


def test_policy_on_another_computer(server, monkeypatch):
    runtime, url, module = server
    arm = Arm()
    m = manager(None, {"main": arm}, Cameras("top"), backend="remote", remote_url=url)
    assert m.status()["available"]
    record = finish(m, max_steps=2)
    assert record["state"] == "succeeded", record
    assert [s["gripper"] for s in arm.sent] == [1, 2] and m.status()["loaded"]
    runtime.error = module.zion_policy.PolicyError("invalid_action", "exploded")
    assert "exploded" in finish(m)["error"]["message"]
    m.unload()
    assert runtime.loaded is False
    monkeypatch.setenv("ZION_AGENT_VLA_TOKEN", "wrong")
    assert "token" in m.status()["reason"]


def test_unreachable_server_is_unavailable():
    m = manager(None, {"main": Arm()}, Cameras("top"), backend="remote", remote_url="http://127.0.0.1:9")
    with pytest.raises(VLAError, match="No policy server answers") as err:
        m.start_task("pick")
    assert err.value.code == "unavailable"
