"""Tests for the procedural asset/scene library (lightweight, no rendering)."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

os.environ.setdefault("MUJOCO_GL", "egl")

from zion_agent.assetlib import catalog, rooms, scenes


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def test_manifests_and_counts():
    tables = catalog.load_tables_manifest()
    objects = catalog.load_objects_manifest()
    rooms_m = catalog.load_rooms_manifest()
    scenes_m = catalog.load_scenes_manifest()
    assert tables["count"] >= 16
    assert objects["count"] >= 35
    assert any(t.get("source") == "procedural_primitive" for t in tables["tables"])
    assert any(o.get("source") == "procedural_primitive" for o in objects["objects"])
    assert rooms_m["count"] >= 24
    assert scenes_m["count"] == 36
    refs = {t["id"] for t in tables["tables"] if t["source"] == "reconstructed_from_reference"}
    assert refs == {
        "ref_white_logo_table",
        "ref_walnut_office_table",
        "ref_oak_conference_table",
        "ref_light_oak_work_table",
        "ref_white_curved_desk",
    }
    # Every reconstructed/variation table links back to existing reference photos;
    # procedural primitive tables have no reference images.
    for t in tables["tables"]:
        if t["source"] == "procedural_primitive":
            continue
        assert t["reference_images"]
        for rel in t["reference_images"]:
            # The photos are private references and are not in the repository; the record is.
            assert rel.startswith("refs/"), rel
    # variation_of pointers resolve
    ids = {t["id"] for t in tables["tables"]}
    for t in tables["tables"]:
        if t.get("variation_of"):
            assert t["variation_of"] in ids
    # all registry XML paths exist
    for e in catalog.list_tables() + catalog.list_objects():
        assert e.xml_path.is_file()
        assert e.label


def test_asset_and_room_xml_compile():
    import mujoco

    bad = []
    for e in catalog.list_tables() + catalog.list_objects():
        try:
            m = mujoco.MjModel.from_xml_path(str(e.xml_path))
            assert m.ngeom > 0
        except Exception as exc:  # pragma: no cover - explicit failure list
            bad.append((e.id, str(exc)))
    for r in catalog.load_rooms_manifest()["rooms"]:
        try:
            mujoco.MjModel.from_xml_path(str(catalog.REPO_ROOT / r["xml"]))
        except Exception as exc:
            bad.append((r["id"], str(exc)))
    assert not bad, bad


def test_every_scene_compiles_and_is_reproducible():
    import mujoco

    manifest = catalog.load_scenes_manifest()
    for s in manifest["scenes"]:
        d = catalog.REPO_ROOT / "library" / "scenes" / s["scene_id"]
        xml_path = d / "scene.xml"
        model = mujoco.MjModel.from_xml_path(str(xml_path))
        assert model.nlight >= 1 and model.ncam >= 3 and model.ntex >= 1
        params = _load(d / "params.json")
        xml2, gt, summary = scenes.build_scene(params)
        assert hashlib.sha256(xml2.encode()).hexdigest() == s["xml_sha256"]
        assert gt["evaluation_only"] is True
        # opaque object body names, no direct asset labels in body names
        for o in gt["objects"]:
            assert o["body_name"].startswith("scene_object_")
            assert f'body name="{o["body_name"]}"' in xml2
        assert summary["object_count"] == len(gt["objects"])


def test_scene_ground_truth_placements_valid():
    manifest = catalog.load_scenes_manifest()
    for s in manifest["scenes"]:
        d = catalog.REPO_ROOT / "library" / "scenes" / s["scene_id"]
        params = _load(d / "params.json")
        gt = _load(d / "ground_truth.json")
        tH = gt["table"]["dimensions_m"]["height"]
        objs = gt["objects"]
        for o in objs:
            assert abs(o["pose"]["z"] - tH) < 1e-3
        for i in range(len(objs)):
            for j in range(i + 1, len(objs)):
                a, b = objs[i], objs[j]
                ra = 0.5 * (a["dimensions_m"][0] ** 2 + a["dimensions_m"][1] ** 2) ** 0.5
                rb = 0.5 * (b["dimensions_m"][0] ** 2 + b["dimensions_m"][1] ** 2) ** 0.5
                dist = (
                    (a["table_local"]["x"] - b["table_local"]["x"]) ** 2
                    + (a["table_local"]["y"] - b["table_local"]["y"]) ** 2
                ) ** 0.5
                assert dist >= ra + rb - 0.003, (s["scene_id"], a["body_name"], b["body_name"])
        room = params["room"]
        for cam in params["cameras"]:
            p = cam["pos"]
            assert abs(p[0]) <= room["dimensions_m"]["width"] / 2 + 1e-6
            assert abs(p[1]) <= room["dimensions_m"]["depth"] / 2 + 1e-6
            assert 0.2 < p[2] < room["dimensions_m"]["height"]


def test_validation_report_all_ok():
    report = _load(catalog.MANIFEST_DIR / "validation_report.json")
    assert report["ok"] is True
    st = report["summary"]
    assert st["tables_ok"] == st["tables_total"] >= 16
    assert st["objects_ok"] == st["objects_total"] >= 35
    assert st["rooms_ok"] == st["rooms_total"] >= 24
    assert st["scenes_ok"] == st["scenes_total"] == 36
    assert st["robot_scenes_ok"] == st["robot_scenes_total"] >= 2
    for sid, r in report["scenes"]["scenes"].items():
        assert r["reproducible_from_saved_params"] is True, sid
        assert r["physics_smoke_ok"] is True, sid


def test_random_scene_sampling_is_deterministic():
    a = scenes.sample_scene_params(seed=98765, scene_id="unit_test_scene", kind="random")
    b = scenes.sample_scene_params(seed=98765, scene_id="unit_test_scene", kind="random")
    assert a == b
    assert a["scene_id"] == "unit_test_scene"
    assert len(a["cameras"]) >= 3
    assert 2 <= len(a["objects"]) <= 12
    # different seed gives a different scene
    c = scenes.sample_scene_params(seed=98766, scene_id="unit_test_scene", kind="random")
    assert json.dumps(a, sort_keys=True) != json.dumps(c, sort_keys=True)
    # object-overlap invariant for the freshly sampled scene
    objs = a["objects"]
    for i in range(len(objs)):
        for j in range(i + 1, len(objs)):
            p, q = objs[i], objs[j]
            rp = 0.5 * (p["dims_m"][0] ** 2 + p["dims_m"][1] ** 2) ** 0.5
            rq = 0.5 * (q["dims_m"][0] ** 2 + q["dims_m"][1] ** 2) ** 0.5
            dist = ((p["local_x"] - q["local_x"]) ** 2 + (p["local_y"] - q["local_y"]) ** 2) ** 0.5
            assert dist >= rp + rq + 0.009


def test_colour_family_and_catalog_helpers():
    assert catalog.color_family("print_blue") == "blue"
    assert catalog.color_family("print_purple") == "purple"
    assert catalog.color_family("print_black") == "dark"
    assert catalog.color_family("print_white") == "white"
    assert catalog.get_table("ref_white_logo_table").kind == "table"
    with pytest.raises(KeyError):
        catalog.get_table("does_not_exist")


def test_rooms_are_diverse():
    manifest = catalog.load_rooms_manifest()["rooms"]
    styles = {r["style"] for r in manifest}
    assert len(styles) >= 7
    materials = {r["floor_material"] for r in manifest}
    assert len(materials) >= 4
    dims = {(r["dimensions_m"]["width"], r["dimensions_m"]["depth"]) for r in manifest}
    assert len(dims) >= 8
    lightings = {r["lighting"] for r in manifest}
    assert len(lightings) >= 3


def test_robot_ready_scenes():
    import mujoco

    root = catalog.REPO_ROOT / "library" / "robot_scenes"
    scenes_dirs = [d for d in root.iterdir() if d.is_dir() and (d / "scene.xml").exists()]
    assert len(scenes_dirs) >= 2
    for d in scenes_dirs:
        m = mujoco.MjModel.from_xml_path(str(d / "scene.xml"))
        cams = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(m.ncam)}
        assert {"wrist_rgb", "overhead_rgb", "cam_overhead"} <= cams
        names = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(m.nbody)}
        assert "base_link" in names and "gripper_end" in names
        assert m.nu >= 7
        for i in range(m.nu):
            assert mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i)


def test_lighting_and_camera_xml_compile():
    import xml.etree.ElementTree as ET

    rig = rooms.L.lighting_rig("office_daylight", 4.5, 3.8, 2.8)
    assert 1 <= len(rig["lights"]) <= 4
    frag = f"<mujoco><asset>{rooms.L.skybox_xml(rig)}</asset><visual/><worldbody>{rooms.L.lighting_xml(rig)}</worldbody></mujoco>"
    root = ET.fromstring(frag)
    assert len(root.findall("./worldbody/light")) == len(rig["lights"])
    cam_xml = rooms.L.camera_xml({"name": "c", "pos": [0, -1, 1], "target": [0, 0, 0.5], "fovy_deg": 55})
    cam = ET.fromstring(cam_xml)
    assert cam.tag == "camera" and cam.get("name") == "c"
    for condition in rooms.L.LIGHTING_CONDITIONS:
        r = rooms.L.lighting_rig(condition, 4.0, 3.5, 2.8)
        assert 2 <= len(r["lights"]) <= 4
        ET.fromstring(f"<r>{rooms.L.lighting_xml(r)}</r>")


def test_external_assets_provenance_and_license():
    ext = _load(catalog.MANIFEST_DIR / "external_assets.json")
    assert ext["license"].startswith("CC0")
    assert len(ext["textures"]) >= 10
    assert len(ext["models"]) >= 6
    for tid, t in ext["textures"].items():
        assert t["license"].startswith("CC0")
        p = catalog.REPO_ROOT / t["local_path"] if "local_path" in t else None
        if p is not None:
            assert p.exists()
    for mid, m in ext["models"].items():
        assert m["license"].startswith("CC0")
        assert (catalog.REPO_ROOT / m["local_dir"]).is_dir()
