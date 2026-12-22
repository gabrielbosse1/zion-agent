"""Lightweight tests for visual-fidelity presets and MJCF fragment helpers.

These tests avoid starting the simulation engine or rendering.  Pure-Python
tests parse generated XML strings; optional compile tests use
``mujoco.MjModel.from_xml_string`` on tiny models and skip if MuJoCo is not
installed.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import pytest

from zion_agent.sim import visual_fidelity as vf


def _root(fragment: str) -> ET.Element:
    """Parse one or more XML fragments by wrapping them in a dummy root."""
    return ET.fromstring(f"<root>{fragment}</root>")


# ---------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------


def test_presets_registry_and_metadata():
    all_presets = vf.presets()
    assert list(all_presets) == [
        "lightweight_dev",
        "balanced",
        "high_quality",
        "dedicated_pc",
    ]
    for name, preset in all_presets.items():
        assert preset.name == name
        assert preset.width > 0 and preset.height > 0
        assert preset.offwidth >= preset.width
        assert preset.offheight >= preset.height
        assert preset.offsamples >= 0
        assert preset.shadowsize > 0
        assert len(preset.geomgroup) == 6
        assert preset.max_geom > 0
        assert preset.texture_size > 0 and preset.skybox_size > 0
        assert preset.rasterization_only is True
        assert "mjRND_SHADOW" in preset.scene_flags
    assert vf.get_preset("balanced") is all_presets["balanced"]

    # returned dict is a copy
    all_presets.pop("balanced")
    assert "balanced" in vf.presets()

    with pytest.raises(KeyError, match="Unknown rendering preset"):
        vf.get_preset("ultra_raytraced")

    # as_dict is plain data
    d = vf.get_preset("lightweight_dev").as_dict()
    assert d["name"] == "lightweight_dev"
    assert isinstance(d["scene_flags"], dict)


def test_preset_progression_is_ordered():
    light = vf.get_preset("lightweight_dev")
    balanced = vf.get_preset("balanced")
    high = vf.get_preset("high_quality")
    pc = vf.get_preset("dedicated_pc")
    assert light.width < balanced.width < high.width < pc.width
    assert light.shadowsize < balanced.shadowsize < high.shadowsize < pc.shadowsize
    assert light.max_geom < balanced.max_geom < high.max_geom < pc.max_geom
    assert light.offsamples == 0
    assert balanced.offsamples >= 1
    assert light.shadow_enabled is False
    assert balanced.shadow_enabled is True


# ---------------------------------------------------------------------------
# Camera helper
# ---------------------------------------------------------------------------


def test_camera_xml_look_at_orientation():
    xml = vf.camera_xml("cam", (0.0, -1.0, 0.5), (0.0, 0.0, 0.0), fovy=50)
    el = ET.fromstring(xml)
    assert el.tag == "camera"
    assert el.attrib["name"] == "cam"
    assert el.attrib["fovy"] == "50"
    pos = [float(x) for x in el.attrib["pos"].split()]
    xy = [float(x) for x in el.attrib["xyaxes"].split()]
    assert len(xy) == 6
    right, up = xy[:3], xy[3:]
    assert math.isclose(sum(v * v for v in right), 1.0, abs_tol=1e-5)
    assert math.isclose(sum(v * v for v in up), 1.0, abs_tol=1e-5)
    assert abs(sum(a * b for a, b in zip(right, up))) < 1e-5
    # MuJoCo camera local -Z is forward.
    forward = [0.0 - pos[0], 0.0 - pos[1], 0.0 - pos[2]]
    norm = math.sqrt(sum(v * v for v in forward))
    forward = [v / norm for v in forward]
    local_z = vf._cross(right, up)
    assert all(math.isclose(-local_z[i], forward[i], abs_tol=1e-5) for i in range(3))


def test_camera_xml_validation_and_options():
    xml = vf.camera_xml(
        "wrist",
        (0, 0, 1),
        (0, 1, 0),
        mode="fixed",
        target_body="gripper",
        projection="perspective",
        resolution=(640, 480),
    )
    el = ET.fromstring(xml)
    assert el.attrib["mode"] == "targetbody"
    assert el.attrib["target"] == "gripper"
    assert el.attrib["resolution"] == "640 480"

    with pytest.raises(ValueError):
        vf.camera_xml("bad", (0, 0, 0), (0, 0, 0))
    with pytest.raises(ValueError):
        # up parallel to view direction
        vf.camera_xml("bad", (0, 0, 1), (0, 0, 0), up=(0, 0, 1))
    with pytest.raises(ValueError):
        vf.camera_xml("bad", (0, -1, 0), (0, 0, 0), fovy=180)
    with pytest.raises(ValueError):
        vf.camera_xml("bad", (0, -1, 0), (0, 0, 0), resolution=(0, 480))


# ---------------------------------------------------------------------------
# Lights and lighting rigs
# ---------------------------------------------------------------------------


def test_light_xml_types_and_validation():
    el = ET.fromstring(vf.light_xml("key", kind="directional", pos=(0, 0, 2), target=(0, 0, 0), castshadow=True))
    assert el.attrib["type"] == "directional"
    assert el.attrib["dir"] == "0 0 -1"
    assert el.attrib["castshadow"] == "true"

    spot = ET.fromstring(vf.light_xml("lamp", kind="spot", pos=(0, 0, 1), direction=(0, 0, -2), cutoff=50, exponent=4))
    assert spot.attrib["type"] == "spot"
    assert spot.attrib["dir"] == "0 0 -1"
    assert spot.attrib["cutoff"] == "50"
    assert "attenuation" in spot.attrib

    with pytest.raises(ValueError, match="Filament/PBR"):
        vf.light_xml("ibl", kind="image")
    with pytest.raises(ValueError):
        vf.light_xml("bad", kind="laser")
    with pytest.raises(ValueError):
        vf.light_xml("bad", target=(0, 0, 0), direction=(0, 0, -1))
    with pytest.raises(ValueError):
        vf.light_xml("bad", diffuse=(1.5, 0, 0))
    with pytest.raises(ValueError):
        vf.light_xml("bad", kind="spot", cutoff=120)


def test_lighting_conditions_present_and_aliases():
    names = set(vf.lighting_conditions())
    assert names == {
        "office_daylight",
        "office_warm",
        "overcast",
        "evening_lamp",
        "lab_bright",
        "dramatic_side",
    }
    assert vf.resolve_condition("daylight").name == "office_daylight"
    assert vf.resolve_condition("warm").name == "office_warm"
    assert vf.resolve_condition("evening").name == "evening_lamp"
    assert vf.resolve_condition("dramatic").name == "dramatic_side"
    cond = vf.resolve_condition("overcast")
    assert vf.resolve_condition(cond) is cond
    with pytest.raises(ValueError):
        vf.resolve_condition("disco_ball")


@pytest.mark.parametrize("condition", list(vf.LIGHTING_CONDITIONS))
def test_lighting_rig_xml_shapes(condition):
    cond = vf.resolve_condition(condition)
    xml = vf.lighting_rig_xml(condition, center=(0.25, 0.0, 0.18))
    root = _root(xml)
    lights = list(root.findall("light"))
    assert len(lights) == len(cond.lights)
    assert all(el.attrib["type"] in {"directional", "spot"} for el in lights)
    # Every rig has at least a key light and one fill/rim; only one casts shadows.
    assert sum(el.attrib["castshadow"] == "true" for el in lights) == 1


def test_lighting_rig_cast_shadow_and_scale_overrides():
    xml_off = vf.lighting_rig_xml("office_daylight", cast_shadows=False)
    assert all(el.attrib["castshadow"] == "false" for el in _root(xml_off).findall("light"))

    xml_half = vf.lighting_rig_xml("dramatic_side", intensity_scale=0.5, name_prefix="p_")
    lights = _root(xml_half).findall("light")
    assert all(el.attrib["name"].startswith("p_") for el in lights)
    first = lights[0]
    base = vf.resolve_condition("dramatic_side").lights[0]
    diffuse = [float(x) for x in first.attrib["diffuse"].split()]
    assert all(math.isclose(d, b * 0.5, abs_tol=1e-5) for d, b in zip(diffuse, base.diffuse))

    with pytest.raises(ValueError):
        vf.lighting_rig_xml("office_daylight", center=(0, 0))
    with pytest.raises(ValueError):
        vf.lighting_rig_xml("office_daylight", intensity_scale=-1)


# ---------------------------------------------------------------------------
# Materials / ground / visual XML
# ---------------------------------------------------------------------------


def test_material_xml_classic_and_pbr_fields():
    el = ET.fromstring(
        vf.material_xml(
            "mat",
            rgba=(0.5, 0.4, 0.3, 1.0),
            texture="tex",
            texrepeat=(3, 2),
            texuniform=True,
            emission=0.1,
            specular=0.7,
            shininess=0.8,
            reflectance=0.25,
            metallic=0.9,
            roughness=0.2,
        )
    )
    assert el.tag == "material"
    assert el.attrib["texture"] == "tex"
    assert el.attrib["texrepeat"] == "3 2"
    assert el.attrib["texuniform"] == "true"
    assert el.attrib["emission"] == "0.1"
    assert el.attrib["reflectance"] == "0.25"
    # PBR fields are emitted only when requested (ignored by classic renderer).
    assert el.attrib["metallic"] == "0.9"
    assert el.attrib["roughness"] == "0.2"

    plain = ET.fromstring(vf.material_xml("plain", rgba=(1, 0, 0, 1)))
    assert "metallic" not in plain.attrib
    assert "texture" not in plain.attrib

    with pytest.raises(ValueError):
        vf.material_xml("bad", rgba=(0, 0, 0))
    with pytest.raises(ValueError):
        vf.material_xml("bad", reflectance=1.5)
    with pytest.raises(ValueError):
        vf.material_xml("bad", texrepeat=(2, 2))


def test_ground_helpers():
    geom = ET.fromstring(
        vf.ground_xml("floor", half_size=(2.0, 1.5), material="room_ground", friction=(1.2, 0.01, 0.001))
    )
    assert geom.tag == "geom"
    assert geom.attrib["type"] == "plane"
    assert geom.attrib["size"] == "2 1.5 0.05"
    assert geom.attrib["material"] == "room_ground"

    frag = _root(vf.ground_asset_xml("room_ground", tex_width=128, tex_height=64))
    tex, mat = frag.findall("texture")[0], frag.findall("material")[0]
    assert tex.attrib["type"] == "2d"
    assert tex.attrib["builtin"] == "checker"
    assert tex.attrib["width"] == "128"
    assert mat.attrib["texture"] == "room_ground_tex"
    assert mat.attrib["texuniform"] == "true"

    with pytest.raises(ValueError):
        vf.ground_xml("bad", half_size=(0, 1))
    with pytest.raises(ValueError):
        vf.ground_xml("bad", grid_spacing=0)


def test_visual_xml_fields_and_validation():
    hl = vf.HeadlightSpec(active="auto", ambient=(0.1, 0.2, 0.3), diffuse=(0.4, 0.4, 0.4), specular=(0.0, 0.0, 0.0))
    xml = vf.visual_xml(
        offwidth=800,
        offheight=600,
        offsamples=4,
        shadowsize=1024,
        headlight=hl,
        fog_rgba=(0.2, 0.3, 0.4, 1),
        haze_rgba=(0.6, 0.7, 0.8, 1),
        azimuth=120,
        elevation=-20,
    )
    root = _root(xml)
    vis = root.find("visual")
    assert vis is not None
    assert vis.find("global").attrib["offwidth"] == "800"
    assert vis.find("global").attrib["azimuth"] == "120"
    assert vis.find("quality").attrib["offsamples"] == "4"
    assert vis.find("quality").attrib["shadowsize"] == "1024"
    assert vis.find("headlight").attrib["active"] == "auto"
    assert vis.find("rgba").attrib["fog"] == "0.2 0.3 0.4 1"
    assert vis.find("rgba").attrib["haze"] == "0.6 0.7 0.8 1"

    with pytest.raises(ValueError):
        vf.visual_xml(offwidth=0)
    with pytest.raises(ValueError):
        vf.visual_xml(offsamples=-1)
    with pytest.raises(ValueError):
        vf.visual_xml(fogstart=5, fogend=5)
    with pytest.raises(ValueError):
        vf.visual_xml(znear=0)
    with pytest.raises(ValueError):
        vf.visual_xml(haze_strength=2)


@pytest.mark.parametrize("condition", list(vf.LIGHTING_CONDITIONS))
def test_room_visual_fragments_shape(condition):
    block = vf.room_visual_fragments(condition, preset="lightweight_dev")
    assert block.condition == condition
    assert block.preset == "lightweight_dev"
    assert "<visual>" in block.visual
    assert "<texture" in block.asset and "<material" in block.asset
    assert "<light" in block.lights
    # fragments must be well-formed individually when wrapped
    _root(block.visual)
    _root(f"<asset>{block.asset}</asset>")
    _root(block.lights)

    # Combined string exposes the same sections
    combined = vf.room_visual_xml(condition, preset="lightweight_dev")
    assert "<visual>" in combined and "<worldbody>" not in combined


# ---------------------------------------------------------------------------
# MuJoCo compilation / runtime-vis integration (tiny models only)
# ---------------------------------------------------------------------------


def test_demo_room_mjcf_compiles_for_all_conditions():
    mujoco = pytest.importorskip("mujoco")
    for condition in vf.LIGHTING_CONDITIONS:
        xml = vf.demo_room_mjcf(condition, preset="lightweight_dev")
        model = mujoco.MjModel.from_xml_string(xml)
        assert model.nlight == 3
        assert model.ncam == 1
        assert model.ngeom >= 4
        assert model.ntex >= 2
        assert model.nmat >= 3
        # Skybox is a gradient texture; ground is checker.
        types = {model.tex_type[i] for i in range(model.ntex)}
        assert mujoco.mjtTexture.mjTEXTURE_SKYBOX.value in types
        assert mujoco.mjtTexture.mjTEXTURE_2D.value in types


def test_compiled_room_scene_shadow_override_and_camera_pose():
    mujoco = pytest.importorskip("mujoco")
    xml = vf.demo_room_mjcf("evening_lamp", preset="balanced")
    model = mujoco.MjModel.from_xml_string(xml)
    assert list(model.light_castshadow) == [1, 0, 0]

    xml_no_shadow = vf.room_visual_fragments("evening_lamp", preset="balanced", cast_shadows=False)
    model2 = mujoco.MjModel.from_xml_string(
        "<mujoco>"
        + xml_no_shadow.visual
        + "<asset>"
        + xml_no_shadow.asset
        + "</asset><worldbody>"
        + xml_no_shadow.lights
        + "</worldbody></mujoco>"
    )
    assert list(model2.light_castshadow) == [0, 0, 0]

    # Camera helper compiles and looks at its target.
    cam_xml = vf.camera_xml("look", (0.5, -0.5, 0.5), (0.0, 0.0, 0.1), fovy=45)
    cam_model = mujoco.MjModel.from_xml_string(f"<mujoco><worldbody>{cam_xml}</worldbody></mujoco>")
    data = mujoco.MjData(cam_model)
    mujoco.mj_forward(cam_model, data)
    pos = data.cam_xpos[0]
    mat = data.cam_xmat[0].reshape(3, 3)
    # MuJoCo camera xmat columns are local axes in world frame; local +Z is backward.
    forward = -mat[:, 2]
    expected = [0.0 - pos[0], 0.0 - pos[1], 0.1 - pos[2]]
    norm = math.sqrt(sum(v * v for v in expected))
    expected = [v / norm for v in expected]
    for i in range(3):
        assert math.isclose(forward[i], expected[i], abs_tol=1e-4)


def test_apply_preset_and_renderer_helpers():
    mujoco = pytest.importorskip("mujoco")
    xml = vf.demo_room_mjcf("office_daylight", preset="lightweight_dev")
    model = mujoco.MjModel.from_xml_string(xml)

    opts = vf.apply_preset(model, "high_quality", condition="office_warm")
    assert opts.preset_name == "high_quality"
    assert opts.width == 1280 and opts.height == 720
    assert opts.offwidth >= opts.width and opts.offheight >= opts.height
    assert opts.geomgroup == (1, 1, 0, 0, 0, 0)
    assert opts.renderer_rebuild_required is True
    assert opts.condition == "office_warm"
    assert model.vis.quality.offsamples == vf.get_preset("high_quality").offsamples
    assert model.vis.quality.shadowsize == 4096
    assert model.vis.global_.offwidth == 1280
    assert model.vis.headlight.active == 0
    assert abs(float(model.vis.rgba.fog[0]) - 0.50) < 1e-5
    assert abs(float(model.vis.map.haze) - 0.3) < 1e-5

    # Custom geomgroup override
    opts2 = vf.apply_preset(model, "balanced", geomgroup=(1, 0, 1, 0, 0, 0))
    assert opts2.geomgroup == (1, 0, 1, 0, 0, 0)
    with pytest.raises(ValueError):
        vf.apply_preset(model, "balanced", geomgroup=(1, 2, 0, 0, 0, 0))
    with pytest.raises(TypeError):
        vf.apply_preset(object(), "balanced")
    with pytest.raises(ValueError):
        vf.apply_preset(model, "nope")

    scene_opt = vf.make_scene_option(opts2)
    assert list(scene_opt.geomgroup) == [1, 0, 1, 0, 0, 0]

    # apply_render_flags only needs a scene.flags array; use a lightweight stand-in.
    class _Scene:
        def __init__(self):
            self.flags = [0] * int(mujoco.mjtRndFlag.mjNRNDFLAG)

    class _Renderer:
        def __init__(self):
            self.scene = _Scene()

    renderer = _Renderer()
    vf.apply_render_flags(renderer, opts2)
    assert renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] == 1
    assert renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] == 1
    assert renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] == 0
    with pytest.raises(ValueError):
        vf.apply_render_flags(
            renderer,
            vf.RenderOptions(
                preset_name="x",
                width=1,
                height=1,
                offwidth=1,
                offheight=1,
                max_geom=1,
                geomgroup=(1, 1, 0, 0, 0, 0),
                scene_flags={"mjRND_NOT_A_FLAG": True},
                offsamples=0,
                shadowsize=1,
            ),
        )
