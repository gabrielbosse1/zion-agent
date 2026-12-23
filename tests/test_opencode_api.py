"""OpenCode HTTP API integration tests (real localhost server, structured endpoints)."""

from __future__ import annotations

import json

import numpy as np
import pytest
import requests
from PIL import Image

from zion_agent.perception.base import rle_encode


@pytest.fixture
def api(mock_app):
    app = mock_app
    st = app.testing.start_api(host="127.0.0.1", port=0, token="secret-token")
    base = st["base_url"]
    yield app, base, {"Authorization": "Bearer secret-token"}
    app.testing.stop_api()


def test_api_auth_status_context_and_routes(api):
    app, base, headers = api
    r = requests.get(f"{base}/", timeout=5)
    assert r.status_code == 401 and r.json()["error"]["code"] == "unauthorized"
    r = requests.get(f"{base}/", headers=headers, timeout=5)
    assert r.status_code == 200
    endpoints = r.json()["endpoints"]
    assert any("sessions" in e for e in endpoints) and any("observations" in e for e in endpoints)
    st = requests.get(f"{base}/status", headers=headers, timeout=5).json()
    assert st["ok"] and st["harness"]["mode"]
    # No ground truth in status.
    assert "ground_truth" not in json.dumps(st)
    # Start a session.
    r = requests.post(f"{base}/sessions", headers=headers, json={"objective": "Inspect robot via OpenCode"}, timeout=5)
    assert r.status_code == 201
    data = r.json()
    sid = data["session_id"]
    assert data["context"]["objective"] == "Inspect robot via OpenCode"
    assert data["context"]["model_facing"]["system_prompt"]
    # Context endpoint with model_only returns only model-facing data.
    ctx = requests.get(f"{base}/sessions/{sid}/context?model_only=1", headers=headers, timeout=5).json()
    assert "model_facing" in ctx and "inspection_only" not in ctx
    msgs = requests.get(f"{base}/sessions/{sid}/messages", headers=headers, timeout=5).json()
    assert msgs["messages"][0]["role"] == "user" and msgs["readable_transcript"]
    tools = requests.get(f"{base}/sessions/{sid}/tools", headers=headers, timeout=5).json()
    assert any(t["name"] == "move_to_pose" for t in tools["tools"])
    # Execute a tool: validation/errors use the production pipeline.
    bad = requests.post(
        f"{base}/sessions/{sid}/tools/execute",
        headers=headers,
        json={"name": "move_to_joints", "arguments": {"positions": {"shoulder_pan": "fast"}}},
        timeout=5,
    ).json()
    assert bad["tool_result"]["ok"] is False and bad["tool_result"]["error"]["code"] == "invalid_arguments"
    good = requests.post(
        f"{base}/sessions/{sid}/tools/execute",
        headers=headers,
        json={"name": "get_robot_state", "arguments": {}},
        timeout=5,
    ).json()
    assert good["tool_result"]["ok"] is True and good["tool_result"]["data"]["robot_id"]
    # Multiple calls in one turn.
    multi = requests.post(
        f"{base}/sessions/{sid}/tool_calls",
        headers=headers,
        json={
            "tool_calls": [
                {"id": "a", "name": "get_robot_state", "arguments": {}},
                {"id": "b", "name": "list_tools", "arguments": {}},
            ]
        },
        timeout=5,
    ).json()
    assert [r["ok"] for r in multi["result"]["results"]] == [True, True]
    # Submit a text response / end; export, logs and policies inspectable.
    ended = requests.post(
        f"{base}/sessions/{sid}/response", headers=headers, json={"text": "Finished inspection."}, timeout=5
    ).json()
    assert ended["result"]["status"] == "ended"
    exported = requests.get(f"{base}/sessions/{sid}/export", headers=headers, timeout=5).json()
    assert exported["session"]["messages"][-1]["content"] == "Finished inspection."
    logs = requests.get(f"{base}/sessions/{sid}/logs", headers=headers, timeout=5).json()
    assert logs["events"] and logs["session_trace"]["tool_calls"]
    # Interrupt/reset require a live session; reset session archives and restarts.
    reset = requests.post(
        f"{base}/sessions/{sid}/reset", headers=headers, json={"objective": "Fresh API objective"}, timeout=5
    ).json()
    assert reset["ok"] and reset["status"] == "active"
    inter = requests.post(
        f"{base}/sessions/{sid}/interrupt", headers=headers, json={"reason": "opencode_stop"}, timeout=5
    ).json()
    assert inter["status"] == "interrupted"
    # Replay transcript endpoint.
    rep = requests.post(
        f"{base}/sessions/{sid}/replay", headers=headers, json={"execute_tools": False}, timeout=5
    ).json()
    assert rep["ok"] and rep["mode"] == "transcript"
    # Environment reset on the supported simulation uses the single shared engine reset.
    er = requests.post(f"{base}/environment/reset", headers=headers, timeout=5)
    assert er.status_code == 200 and er.json()["ok"] is True


def test_api_observation_assets_and_source_inspection(api, tmp_path):
    app, base, headers = api
    sid = requests.post(f"{base}/sessions", headers=headers, json={"objective": "Observe"}).json()["session_id"]
    # Inject a synthetic observation through the inspector (exact tool-output shape).
    rgb = np.zeros((30, 40, 3), dtype=np.uint8)
    rgb[:, :, 1] = 200
    src = tmp_path / "a.jpg"
    Image.fromarray(rgb, mode="RGB").save(src, format="JPEG")
    depth = np.full((30, 40), 0.6, dtype=np.float32)
    dp = tmp_path / "d.npy"
    np.save(dp, depth)
    mask = np.zeros((30, 40), dtype=bool)
    mask[5:15, 10:20] = True
    app.testing.observations.register(
        sid,
        {
            "observation_id": "obs_api",
            "tool": "localize_object",
            "kind": "segmentation_overlay",
            "result_data": {
                "camera": "overhead",
                "provider": "test-double",
                "backend_kind": "mock",
                "source_image_path": str(src),
                "npy_path": str(dp),
                "intrinsics": {"width": 40, "height": 30, "fx": 50, "fy": 50, "cx": 20, "cy": 15},
                "camera_pose": {"position_m": [0, 0, 1], "quaternion_wxyz": [1, 0, 0, 0]},
                "instances": [{"id": 0, "label": "green", "score": 0.9, "mask_rle": rle_encode(mask)}],
            },
        },
    )
    obs_list = requests.get(f"{base}/sessions/{sid}/observations", headers=headers, timeout=5).json()
    assert obs_list["observations"] and obs_list["observations"][0]["mask_count"] == 1
    got = requests.get(f"{base}/observations/obs_api", headers=headers, timeout=5).json()["observation"]
    assert got["masks"][0]["label"] == "green"
    orig = requests.get(f"{base}/observations/obs_api/asset/original", headers=headers, timeout=5)
    assert orig.status_code == 200 and orig.content == src.read_bytes()
    mask_resp = requests.get(f"{base}/observations/obs_api/asset/mask?mask=0", headers=headers, timeout=5)
    assert mask_resp.status_code == 200 and mask_resp.content[:8] == b"\x89PNG\r\n\x1a\n"
    comb = requests.get(f"{base}/observations/obs_api/asset/combined?masks=0", headers=headers, timeout=5)
    assert comb.status_code == 200 and comb.content[:8] == b"\x89PNG\r\n\x1a\n"
    dep = requests.get(f"{base}/observations/obs_api/asset/depth", headers=headers, timeout=5)
    assert dep.status_code == 200 and "derived" in dep.headers.get("X-Zion-Agent-Meta", "")
    pc = requests.get(f"{base}/observations/obs_api/pointcloud?max_points=10", headers=headers, timeout=5).json()
    assert pc["ok"] and pc["available"] is True and len(pc["points"]) <= 10
    # Source code/config inspection is read-only and path-confined.
    src_resp = requests.get(f"{base}/source", headers=headers, params={"path": "src/zion_agent/app.py"}, timeout=5)
    assert src_resp.status_code == 200 and "class HarnessApp" in src_resp.json()["content"]
    traversal = requests.get(f"{base}/source", headers=headers, params={"path": "../etc/passwd"}, timeout=5)
    assert traversal.status_code == 400 and traversal.json()["error"]["code"] == "invalid_path"
    forbidden = requests.get(f"{base}/source", headers=headers, params={"path": "data/zion_agent.db"}, timeout=5)
    assert forbidden.status_code == 400
    search = requests.get(
        f"{base}/source/search",
        headers=headers,
        params={"q": "ToolRegistry", "roots": "src/zion_agent", "limit": 10},
        timeout=5,
    ).json()
    assert search["ok"] and search["count"] >= 1 and search["hits"][0]["file"].startswith("src/")


def test_api_evaluate_dataset_review_and_export(api):
    app, base, headers = api
    scenarios = requests.get(f"{base}/scenarios", headers=headers, timeout=5).json()["scenarios"]
    ids = {s["id"] for s in scenarios}
    assert {"grasp_cube", "fold_cloth", "phone_flat_on_table", "grasp_slip_recovery"} <= ids
    # Unavailable scenario is reported honestly as inconclusive.
    unavailable = requests.post(
        f"{base}/evaluate", headers=headers, json={"scenario_id": "fold_cloth"}, timeout=10
    ).json()
    assert unavailable["evaluation"]["classification"] == "inconclusive"
    assert unavailable["evaluation"]["scenario"]["available"] is False
    # No provider configured -> infrastructure failure, preserved as failed sample.
    failed = requests.post(f"{base}/evaluate", headers=headers, json={"scenario_id": "grasp_cube"}, timeout=10).json()[
        "evaluation"
    ]
    assert failed["classification"] == "infrastructure_failure"
    samples = requests.get(f"{base}/dataset/samples", headers=headers, timeout=5).json()["samples"]
    assert samples and samples[0]["suitable_for_training"] is False
    sample_id = samples[0]["id"]
    # Approving an infrastructure failure is rejected.
    bad = requests.post(
        f"{base}/dataset/samples/{sample_id}/review",
        headers=headers,
        json={"reviewer": "opencode", "decision": "approve"},
        timeout=5,
    )
    assert bad.status_code == 400 and bad.json()["error"]["code"] == "invalid_review"
    rej = requests.post(
        f"{base}/dataset/samples/{sample_id}/review",
        headers=headers,
        json={"reviewer": "opencode", "decision": "reject", "notes": "provider missing"},
        timeout=5,
    )
    assert rej.status_code == 200 and rej.json()["sample"]["review_status"] == "rejected"
    reviews = requests.get(f"{base}/dataset/samples/{sample_id}/reviews", headers=headers, timeout=5).json()
    assert len(reviews["reviews"]) == 1 and reviews["reviews"][-1]["reviewer"] == "opencode"
    assert reviews["reviews"][-1]["decision"] == "reject"
    exp = requests.post(f"{base}/dataset/export", headers=headers, json={}, timeout=15).json()
    assert exp["ok"] and exp["export"]["qwen_sft"]["rows"] == 0
    assert exp["export"]["qwen_sft"]["excluded_rows"] >= 1
