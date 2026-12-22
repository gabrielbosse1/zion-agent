"""VLA delegation tests: lifecycle, timeouts, cancellation, verification notices, backends, server protocol."""

from __future__ import annotations

import base64
import importlib.util
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from helpers import GroundTruthSegmentationProvider
from zion_agent.config import AppConfig, VLAConfig
from zion_agent.events import EventBus
from zion_agent.resources import MemoryMonitor
from zion_agent.robots.base import JOINT_NAMES, READY_POSE_DEG
from zion_agent.vla.base import VLABackend, VLAError
from zion_agent.vla.demonstration import (
    DEMO_MODEL_ID,
    DemonstrationVLABackend,
    parse_pick_place_task,
)
from zion_agent.vla.manager import MockVLABackend, VLAManager
from zion_agent.vla.remote import RemoteSmolVLABackend


def make_manager(
    backend: VLABackend | None = None,
    *,
    bus: EventBus | None = None,
    max_duration: float = 5.0,
    max_steps: int = 10,
    name: str = "mock",
) -> VLAManager:
    cfg = AppConfig(vla=VLAConfig(backend=name, max_duration_s=max_duration, max_steps=max_steps))
    mgr = VLAManager(cfg, event_bus=bus, context_provider=lambda: {}, monitor=MemoryMonitor())
    if backend is not None:
        mgr._backend = backend
    return mgr


# --------------------------------------------------------------------------- #
# Task parsing
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "task,expected",
    [
        ("pick up the red cube and place it in the green bin", ("red cube", "green bin")),
        ("Pick up red cube and put it into the bin.", ("red cube", "bin")),
        ("please pick the yellow cylinder and place it on the blue zone!", ("yellow cylinder", "blue zone")),
        ("pick red block and move it to the tray", ("red block", "tray")),
        ("pick up the cable connector and set it down at the port", ("cable connector", "port")),
        ("place the cube in the bin", None),
        ("pick up the red cube", None),
        ("", None),
    ],
)
def test_parse_pick_place_task(task, expected):
    assert parse_pick_place_task(task) == expected


# --------------------------------------------------------------------------- #
# Manager lifecycle with mock backend
# --------------------------------------------------------------------------- #


def test_mock_execution_success_requires_verification_and_emits_events():
    bus = EventBus()
    mgr = make_manager(MockVLABackend(duration_s=0.05, steps=3), bus=bus)
    started = mgr.start_task("pick up the red cube")
    eid = started["execution_id"]
    assert started["state"] in ("queued", "running") and started["needs_verification"] is False
    final = mgr.wait(eid, timeout_s=3.0)
    assert final["finished"] and final["state"] == "succeeded"
    assert final["needs_verification"] is True and final["verified"] is None  # never auto-verified
    assert final["progress"] == 1.0 and final["result"] == {"mock": True, "steps": 3}
    assert len(final["steps"]) == 3 and final["warnings"]
    assert "NOT verified" in final["message"] or "verification required" in final["message"].lower()
    kinds = [e.kind for e in bus.history()]
    assert kinds[0] == "vla.started" and "vla.finished" in kinds and "vla.verification_required" in kinds
    fin = next(e for e in bus.history() if e.kind == "vla.finished")
    assert fin.data["needs_verification"] is True and fin.data["execution_id"] == eid
    req = next(e for e in bus.history() if e.kind == "vla.verification_required")
    assert "verify" in req.data["instruction"].lower()
    assert mgr.get_execution(eid)["state"] == "succeeded"
    assert len(mgr.list_executions()) == 1
    assert mgr.status()["running_execution_id"] is None
    mgr.close()


def test_mock_execution_failure_timeout_and_cancel():
    mgr = make_manager(MockVLABackend(duration_s=0.02, steps=2, fail_with="gripper slipped"))
    ex = mgr.start_task("pick cube")
    fin = mgr.wait(ex["execution_id"], timeout_s=2.0)
    assert fin["state"] == "failed" and fin["needs_verification"] is False and fin["verified"] is None
    assert fin["error"]["code"] == "execution_failed" and "gripper slipped" in fin["error"]["message"]
    # timeout
    mgr._backend = MockVLABackend(duration_s=2.0, steps=20)
    ex = mgr.start_task("slow task", timeout_s=0.15)
    fin = mgr.wait(ex["execution_id"], timeout_s=3.0)
    assert fin["state"] == "timed_out" and fin["needs_verification"] is False
    assert fin["error"]["code"] == "timed_out" and "timeout" in fin["message"].lower()
    # cancellation
    mgr._backend = MockVLABackend(duration_s=3.0, steps=30)
    ex = mgr.start_task("long task", timeout_s=10.0)
    time.sleep(0.05)
    mgr.cancel(ex["execution_id"])
    fin = mgr.wait(ex["execution_id"], timeout_s=3.0)
    assert fin["state"] == "cancelled" and fin["needs_verification"] is False and fin["error"]["code"] == "cancelled"
    assert fin["duration_s"] < 1.5
    mgr.close()


def test_busy_invalid_unavailable_and_not_found_errors():
    cfg = AppConfig(vla=VLAConfig(backend="none"))
    mgr = VLAManager(cfg, context_provider=lambda: {})
    assert mgr.status()["available"] is False and mgr.backend is None
    with pytest.raises(VLAError) as exc:
        mgr.start_task("pick cube")
    assert exc.value.code == "unavailable"
    with pytest.raises(VLAError) as exc:
        mgr.load()
    assert exc.value.code == "unavailable"
    mgr._backend = MockVLABackend(duration_s=0.3, steps=3)
    with pytest.raises(VLAError) as exc:
        mgr.start_task("   ")
    assert exc.value.code == "invalid_arguments"
    with pytest.raises(VLAError) as exc:
        mgr.start_task("pick", timeout_s=-1)
    assert exc.value.code == "invalid_arguments"
    ex = mgr.start_task("first")
    with pytest.raises(VLAError) as exc:
        mgr.start_task("second")
    assert exc.value.code == "busy" and exc.value.details["running_execution_id"] == ex["execution_id"]
    with pytest.raises(VLAError) as exc:
        mgr.set_backend("none")
    assert exc.value.code == "busy"
    mgr.wait(ex["execution_id"], timeout_s=2.0)
    with pytest.raises(VLAError) as exc:
        mgr.get_execution("vla_missing")
    assert exc.value.code == "not_found"
    with pytest.raises(VLAError):
        mgr.wait("nope")
    with pytest.raises(VLAError):
        mgr.cancel("nope")
    with pytest.raises(VLAError) as exc:
        mgr.set_backend("bogus")
    assert exc.value.code == "invalid_arguments"
    # Cancelling a finished execution is a no-op returning its record.
    assert mgr.cancel(ex["execution_id"])["state"] == "succeeded"
    mgr.close()


def test_backend_unavailable_blocks_start_and_wait_timeout_returns_running():
    mgr = make_manager(MockVLABackend(duration_s=0.4, steps=4, available=False), name="mock")
    with pytest.raises(VLAError) as exc:
        mgr.start_task("pick")
    assert exc.value.code == "unavailable"
    mgr._backend = MockVLABackend(duration_s=0.4, steps=4, available=True)
    ex = mgr.start_task("pick")
    partial = mgr.wait(ex["execution_id"], timeout_s=0.05)
    assert not partial["finished"] and partial["state"] in ("queued", "running")
    fin = mgr.wait(ex["execution_id"], timeout_s=3.0)
    assert fin["finished"] and fin["state"] == "succeeded"
    mgr.close()


def test_load_unload_and_set_backend_delegate():
    mgr = make_manager(name="mock")
    mock = MockVLABackend()
    mgr._backend = mock
    mgr.load()
    assert mock.load_calls == 1 and mgr.status()["loaded"] is True
    mgr.unload()
    assert mock.unload_calls == 1
    st = mgr.set_backend("none")
    assert st["backend"] == "none" and mgr.backend is None
    st2 = mgr.set_backend("mock")
    assert st2["backend"] == "mock_vla"
    mgr.close()


# --------------------------------------------------------------------------- #
# Demonstration backend (integration with MuJoCo simulation)
# --------------------------------------------------------------------------- #


def _install_ground_truth(app):
    provider = GroundTruthSegmentationProvider(app.engine, "overhead_rgb")
    app.perception._provider = provider
    return provider


def test_demonstration_backend_status_labelled_not_smolvla(sim_app):
    st = sim_app.vla.status()
    assert st["backend"] == "demonstration" and st["is_smolvla"] is False and st["available"] is True
    assert "NOT SmolVLA" in st["reason"] and "NOT SmolVLA" in st["model_id"]
    demo = sim_app.vla.backend
    assert isinstance(demo, DemonstrationVLABackend) and demo.model_id == DEMO_MODEL_ID


def test_demonstration_picks_red_cube_into_bin_and_does_not_claim_success(sim_app):
    app = sim_app
    _install_ground_truth(app)
    app.call_tool("move_ready", {})
    res = app.call_tool(
        "wam_act", {"task": "pick up the red cube and place it in the green bin", "wait": True, "timeout_s": 60}
    )
    assert res.ok, res.error
    d = res.data
    assert d["state"] == "succeeded" and d["needs_verification"] is True and d["verified"] is None
    assert d["backend"] == "demonstration" and d["is_smolvla"] is False
    assert any("NOT SmolVLA" in w for w in d["warnings"])
    assert "NOT verified" in d["message"] and "not verified" in d["verification_notice"].lower()
    phases = [s["phase"] for s in d["steps"]]
    for expected in ("perceive", "gripper_open", "move_to_pose", "gripper_close", "gripper_release"):
        assert expected in phases
    # Ground-truth verification that the cube ended up inside the bin (x 0.405..0.535, y 0.135..0.305, z > 0.11).
    cube = next(o for o in app.engine.ground_truth_objects() if o["name"] == "red_cube")
    x, y, z = cube["position_m"]
    assert 0.405 <= x <= 0.535 and 0.135 <= y <= 0.305, cube
    assert 0.118 <= z <= 0.20, cube
    # The TODO list was not touched by the VLA; verification is left to the agent.
    assert app.todo_manager.counts()["completed"] == 0


def test_demonstration_fails_cleanly_for_unsupported_instruction_and_missing_perception(sim_app):
    app = sim_app
    _install_ground_truth(app)
    res = app.call_tool("wam_act", {"task": "assemble the toy plane", "wait": True, "timeout_s": 10})
    assert res.ok and res.data["state"] == "failed" and res.data["needs_verification"] is False
    assert res.data["error"]["code"] == "unsupported"
    # Fallback colour segmenter cannot semantically localise "red cube" -> clear failure, no motion claimed.
    app.perception.set_provider("fallback")
    res2 = app.call_tool(
        "wam_act", {"task": "pick up the red cube and place it in the green bin", "wait": True, "timeout_s": 30}
    )
    # Fallback returns anonymous regions, so the demo picks *some* region; either it fails to localise or it
    # executes but still requires verification.  It must never report verified success.
    assert res2.ok and res2.data["finished"] and res2.data["verified"] is None
    if res2.data["state"] == "succeeded":
        assert res2.data["needs_verification"] is True
    else:
        assert res2.data["needs_verification"] is False


def test_demonstration_unavailable_without_cartesian_robot(make_config, tmp_path):
    from zion_agent.app import HarnessApp
    from zion_agent.robots.mock import MockReBot

    cfg = make_config(robot="sim://rebot_b601_rs/pick_place")
    app = HarnessApp(cfg, connect=False)
    app.start()
    robot = MockReBot()
    robot.connect()
    app.robot = robot
    app.robot_system = None
    app.robots = {}
    app.cameras.attach_robot(robot, None)
    try:
        st = app.vla.status()
        assert st["available"] is False and "Cartesian" in st["reason"]
        res = app.call_tool("wam_act", {"task": "pick up the red cube and place it in the bin"})
        assert not res.ok and res.error["code"] == "unavailable"
    finally:
        app.shutdown()


# --------------------------------------------------------------------------- #
# Remote SmolVLA backend + server protocol
# --------------------------------------------------------------------------- #


class StubVLAHandler(BaseHTTPRequestHandler):
    mode = "ok"
    seen: list = []

    def log_message(self, *a):
        pass

    def _send(self, status, obj):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send(
                200,
                {
                    "status": "ok",
                    "model": "SmolVLA",
                    "model_id": "stub-smolvla",
                    "loaded": True,
                    "checkpoint": "stub",
                    "device": "cpu",
                    "ram_mb": 1000.0,
                    "chunk_size": 2,
                },
            )
        else:
            self._send(404, {"error": {"code": "not_found", "message": self.path}})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(n) or b"{}")
        StubVLAHandler.seen.append((self.path, req))
        if self.path == "/load":
            return self._send(200, {"ok": True, "loaded": True, "model_id": "stub-smolvla"})
        if self.path == "/unload":
            return self._send(200, {"ok": True, "loaded": False})
        if self.path == "/predict":
            if self.mode == "slow":
                time.sleep(0.5)
            if self.mode == "error":
                return self._send(
                    500, {"ok": False, "error": {"code": "inference_failed", "message": "policy exploded"}}
                )
            if self.mode == "empty":
                return self._send(200, {"ok": True, "actions": []})
            # Two actions holding the ready pose with gripper 50 % (135 raw deg).
            action = [READY_POSE_DEG[j] for j in JOINT_NAMES[:6]] + [135.0]
            n_actions = 1 if self.mode == "one" else 2
            return self._send(
                200, {"ok": True, "actions": [action] * n_actions, "latency_ms": 3.0, "model_id": "stub-smolvla"}
            )
        self._send(404, {"error": {"code": "not_found", "message": self.path}})


@pytest.fixture
def stub_vla_server():
    StubVLAHandler.mode = "ok"
    StubVLAHandler.seen = []
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), StubVLAHandler)
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def test_remote_smolvla_executes_action_chunks_on_robot(sim_app, stub_vla_server):
    app = sim_app
    app.vla._backend = RemoteSmolVLABackend(
        stub_vla_server, timeout_s=5.0, control_fps=20.0, context_provider=app.vla_context
    )
    app.config.vla.backend = "remote"
    st = app.vla.status()
    assert st["backend"] == "remote_smolvla" and st["is_smolvla"] is True and st["available"] and st["loaded"] is True
    assert st["model_id"] == "stub-smolvla"
    ex = app.vla.start_task("pick up the blue block", origin="tool", max_steps=3, timeout_s=20.0)
    fin = app.vla.wait(ex["execution_id"], timeout_s=15.0)
    assert fin["state"] == "succeeded", fin
    assert fin["needs_verification"] is True and fin["is_smolvla"] is True and fin["verified"] is None
    assert fin["result"]["steps_executed"] >= 2 and fin["result"]["prediction_chunks"] >= 1
    assert fin["result"]["model_id"] == "stub-smolvla"
    # Actions were executed on the simulated robot: ready pose reached, gripper ~50 %.
    state = app.robot.get_state()
    assert abs(state.joint_positions_deg["shoulder_lift"] - 45.0) < 3.0
    assert abs(state.gripper_open_percent - 50.0) < 6.0
    # Server received JPEG observations for both cameras + a 7-element state vector.
    path, req = StubVLAHandler.seen[-1]
    assert path == "/predict" and req["task"] == "pick up the blue block" and len(req["state"]) == 7
    assert req["state_names"] == list(JOINT_NAMES) and 1 <= len(req["images"]) <= 2
    img = base64.b64decode(next(iter(req["images"].values())))
    assert img[:2] == b"\xff\xd8"  # JPEG
    # Load/unload forwarded to server
    app.vla.load()
    app.vla.unload()
    assert StubVLAHandler.seen[-2][0] == "/load" and StubVLAHandler.seen[-1][0] == "/unload"


def test_remote_smolvla_failure_modes_do_not_crash(sim_app, stub_vla_server):
    app = sim_app
    app.vla._backend = RemoteSmolVLABackend(
        stub_vla_server, timeout_s=5.0, control_fps=20.0, context_provider=app.vla_context
    )
    StubVLAHandler.mode = "error"
    ex = app.vla.start_task("pick", max_steps=2, timeout_s=10.0)
    fin = app.vla.wait(ex["execution_id"], timeout_s=10.0)
    assert fin["state"] == "failed" and "policy exploded" in fin["error"]["message"]
    StubVLAHandler.mode = "empty"
    ex = app.vla.start_task("pick", max_steps=2, timeout_s=10.0)
    fin = app.vla.wait(ex["execution_id"], timeout_s=10.0)
    assert fin["state"] == "failed" and "no actions" in fin["error"]["message"]
    # Unreachable server -> backend unavailable, start_task refused with VLAError('unavailable').
    dead = RemoteSmolVLABackend("http://127.0.0.1:9", timeout_s=0.3, context_provider=app.vla_context)
    st = dead.status()
    assert not st.available and "unavailable" in st.reason.lower()
    app.vla._backend = dead
    res = app.call_tool("wam_act", {"task": "pick cube"})
    assert not res.ok and res.error["code"] == "unavailable"
    # The harness itself is unaffected.
    assert app.call_tool("get_robot_state", {}).ok


def test_remote_smolstop_wam_during_slow_prediction(sim_app, stub_vla_server):
    app = sim_app
    app.vla._backend = RemoteSmolVLABackend(
        stub_vla_server, timeout_s=5.0, control_fps=20.0, context_provider=app.vla_context
    )
    StubVLAHandler.mode = "slow"
    ex = app.vla.start_task("pick", max_steps=5, timeout_s=10.0)
    time.sleep(0.1)
    app.vla.cancel(ex["execution_id"])
    fin = app.vla.wait(ex["execution_id"], timeout_s=5.0)
    assert fin["state"] == "cancelled"


def test_vla_server_handler_protocol_with_fake_runtime():
    """Exercise scripts/vla_server.py HTTP handler using a stub runtime (no LeRobot/SmolVLA weights)."""
    path = Path(__file__).resolve().parents[1] / "scripts" / "vla_server.py"
    spec = importlib.util.spec_from_file_location("vla_server_mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class StubRuntime:
        checkpoint = "stub"
        model_id = "stub-smolvla"
        device = "cpu"
        loaded = False
        load_error = ""
        load_seconds = None
        inference_count = 0
        last_latency_ms = None
        chunk_size = 0

        def load(self):
            self.loaded = True

        def unload(self):
            self.loaded = False

        def predict(self, task, images, state, options=None):
            assert task and images and len(state) == 7
            self.loaded = True
            self.inference_count += 1
            return [[45.0, 30.0, 20.0, 0.0, 0.0, 0.0, 100.0]]

    rt = StubRuntime()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), mod._make_handler(rt, token="", max_body_mb=4))
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}"
    import io

    import requests
    from PIL import Image

    try:
        h = requests.get(f"{url}/health", timeout=2).json()
        assert h["model"] == "SmolVLA" and h["loaded"] is False
        buf = io.BytesIO()
        Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)).save(buf, format="JPEG")
        payload = {
            "task": "pick cube",
            "images": {"overhead": base64.b64encode(buf.getvalue()).decode()},
            "state": [0.0] * 7,
            "state_names": list(JOINT_NAMES),
            "options": {},
        }
        r = requests.post(f"{url}/predict", json=payload, timeout=5).json()
        assert r["ok"] and r["actions"] == [[45.0, 30.0, 20.0, 0.0, 0.0, 0.0, 100.0]] and rt.loaded
        assert r["note"].startswith("Action chunk predicted")
        bad = requests.post(f"{url}/predict", json={"task": "", "images": {}, "state": []}, timeout=5)
        assert bad.status_code == 400
        assert requests.post(f"{url}/unload", json={}, timeout=5).json()["loaded"] is False
        # The real client against the real server handler.
        client = RemoteSmolVLABackend(url, timeout_s=5.0)
        assert client.status().available and "stub-smolvla" in client.status().model_id
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_local_smolvla_backend_reports_unavailability_without_lerobot():
    cfg = AppConfig(vla=VLAConfig(backend="local", required_free_ram_mb=1))
    mgr = VLAManager(cfg, context_provider=lambda: {}, monitor=MemoryMonitor())
    st = mgr.status()
    assert st["backend"] == "local_smolvla" and st["is_smolvla"] is True
    assert st["available"] is False
    assert "Missing packages" in st["reason"] or "RAM" in st["reason"] or "torch" in st["reason"]
    with pytest.raises(VLAError) as exc:
        mgr.load()
    assert exc.value.code == "unavailable"
    assert "not been validated" in st["details"]["warning"]
    mgr.close()
