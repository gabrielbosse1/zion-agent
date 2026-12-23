#!/usr/bin/env python3
"""Build the contact bench: five fixtures that move only when the robot pushes, pulls or turns them.

    python scripts/assets/build_contact_bench.py

The room, table, lights and cameras come from ``scene_pick_place.xml``. The loose objects of that
scene are replaced by the fixtures. Masses and frictions are estimates.
"""

from __future__ import annotations

from pathlib import Path

ASSETS = Path(__file__).resolve().parents[2] / "src" / "zion_agent" / "sim" / "assets"
TABLE_Z = 0.10

MATERIALS = """
    <material name="bench_body" rgba="0.30 0.24 0.17 1" specular="0.2" shininess="0.2" roughness="0.6" />
    <material name="bench_dark" rgba="0.13 0.14 0.16 1" specular="0.2" shininess="0.2" roughness="0.6" />
    <material name="bench_purple" rgba="0.42 0.10 0.80 1" specular="0.3" shininess="0.3" roughness="0.45" />
    <material name="bench_green" rgba="0.05 0.62 0.20 1" specular="0.3" shininess="0.3" roughness="0.45" />
    <material name="bench_orange" rgba="0.95 0.38 0.03 1" specular="0.3" shininess="0.3" roughness="0.45" />
"""


def box(name: str, pos: tuple[float, ...], size: tuple[float, ...], material: str, extra: str = "") -> str:
    """Return a box geom; ``size`` holds half lengths."""
    p, s = (" ".join(f"{v:g}" for v in values) for values in (pos, size))
    return f'<geom name="{name}" type="box" pos="{p}" size="{s}" material="{material}" {extra}/>'


def moving(name: str, pos: str, joint: str, geoms: str, mass: float, armature: float = 0.01) -> str:
    """Return a body on one joint. Friction in the joint holds it where the robot leaves it.

    A light part that is held by its sides along the joint needs a large ``armature``. Without it
    the solver shares the friction between fingers and joint, and the part creeps at a third of it.
    """
    inertia = f"{mass * 2e-4:g} {mass * 2e-4:g} {mass * 2e-4:g}"
    return (
        f'<body name="{name}" pos="{pos}" gravcomp="1">'
        f'<inertial pos="0 0 0" mass="{mass:g}" diaginertia="{inertia}" />'
        f'<joint name="{name}_joint" limited="true" armature="{armature:g}" '
        f'solreffriction="0.002 1" solimpfriction="0.9999 0.9999 0.0001" '
        f'solreflimit="0.004 1" solimplimit="0.98 0.999 0.0005" {joint} />{geoms}</body>'
    )


def fixtures() -> str:
    """Return the five fixtures as MJCF bodies."""
    grip = 'friction="1.0 0.02 0.002" density="0"'
    stop_button = (
        f'<body name="stop_button_base" pos="0.29 -0.26 {TABLE_Z}">'
        + box("stop_button_box", (0, 0, 0.012), (0.028, 0.028, 0.012), "bench_body")
        + moving(
            "stop_button",
            "0 0 0.037",
            'type="slide" axis="0 0 -1" range="0 0.008" frictionloss="3" damping="8"',
            f'<geom name="stop_button_cap" type="cylinder" size="0.018 0.008" pos="0 0 0.005" material="app_red" {grip}/>'
            '<geom name="stop_button_stem" type="cylinder" size="0.008 0.009" pos="0 0 -0.009" material="bench_dark" '
            'contype="0" conaffinity="0" density="0"/>',
            0.02,
        )
        + "</body>"
    )
    knob = (
        f'<body name="knob_base" pos="0.33 -0.12 {TABLE_Z}">'
        '<geom name="knob_plate" type="cylinder" size="0.032 0.006" pos="0 0 0.006" material="bench_body"/>'
        + moving(
            "knob",
            "0 0 0.012",
            'type="hinge" axis="0 0 1" range="-0.2 1.6" frictionloss="0.05" damping="0.05"',
            box("knob_bar", (0, 0, 0.019), (0.021, 0.0075, 0.018), "bench_purple", grip),
            0.03,
        )
        + "</body>"
    )
    x, half = 0.46, 0.05  # centre and half length of the cabinet
    drawer = (
        f'<body name="cabinet" pos="{x} 0.02 {TABLE_Z}">'
        + box("cabinet_left", (0, 0.045, 0.030), (half, 0.004, 0.030), "bench_body")
        + box("cabinet_right", (0, -0.045, 0.030), (half, 0.004, 0.030), "bench_body")
        + box("cabinet_top", (0, 0, 0.063), (half, 0.049, 0.003), "bench_body")
        + box("cabinet_back", (half, 0, 0.030), (0.003, 0.049, 0.030), "bench_body")
        + moving(
            "drawer",
            f"{-half - 0.004} 0 0.030",
            'type="slide" axis="-1 0 0" range="0 0.075" frictionloss="3" damping="10"',
            box("drawer_front", (0, 0, 0), (0.004, 0.038, 0.026), "bench_dark", 'density="0"')
            + box("drawer_tray", (0.045, 0, -0.018), (0.042, 0.036, 0.003), "bench_dark", 'density="0"')
            + box("drawer_handle", (-0.018, 0, 0.006), (0.014, 0.007, 0.016), "bench_green", grip),
            0.12,
        )
        + "</body>"
    )
    cover = (
        f'<body name="cover_box" pos="0.29 0.12 {TABLE_Z}">'
        + box("cover_box_body", (0, 0.02, 0.012), (0.040, 0.060, 0.012), "bench_body")
        + box("cover_rail_a", (0.0375, 0.02, 0.027), (0.0025, 0.060, 0.003), "bench_dark")
        + box("cover_rail_b", (-0.0375, 0.02, 0.027), (0.0025, 0.060, 0.003), "bench_dark")
        + moving(
            "cover",
            "0 -0.01 0.0285",
            'type="slide" axis="0 1 0" range="0 0.055" frictionloss="0.8" damping="4"',
            box("cover_plate", (0, 0, 0), (0.034, 0.027, 0.004), "app_blue", grip),
            0.03,
        )
        + "</body>"
    )
    plug = (
        f'<body name="socket" pos="0.30 0.245 {TABLE_Z}">'
        + box("socket_a", (0.019, 0, 0.012), (0.010, 0.029, 0.012), "bench_body")
        + box("socket_b", (-0.019, 0, 0.012), (0.010, 0.029, 0.012), "bench_body")
        + box("socket_c", (0, 0.019, 0.012), (0.009, 0.010, 0.012), "bench_body")
        + box("socket_d", (0, -0.019, 0.012), (0.009, 0.010, 0.012), "bench_body")
        + moving(
            "plug",
            "0 0 0.034",
            'type="slide" axis="0 0 -1" range="-0.06 0.012" frictionloss="3.5" damping="8"',
            box("plug_block", (0, 0, 0), (0.008, 0.008, 0.021), "bench_orange", grip),
            0.02,
            armature=1.0,
        )
        + "</body>"
    )
    return "\n    ".join((stop_button, knob, drawer, cover, plug))


def build() -> str:
    """Return the scene as text."""
    xml = (ASSETS / "scene_pick_place.xml").read_text(encoding="utf-8")
    start, end = xml.index('<body name="bin"'), xml.rindex("</worldbody>")
    xml = xml[:start] + fixtures() + "\n  " + xml[end:]
    xml = xml.replace("  </asset>", MATERIALS.strip("\n") + "\n  </asset>", 1)
    xml = xml.replace('model="rebot_rs_pick_place_scene"', 'model="rebot_rs_contact_bench_scene"', 1)
    head, tail = xml.index("<!--"), xml.index("-->") + 3
    note = "<!-- Contact bench, written by scripts/assets/build_contact_bench.py. Do not edit by hand. -->"
    return xml[:head] + note + xml[tail:]


if __name__ == "__main__":
    out = ASSETS / "scene_contact_bench.xml"
    out.write_text(build(), encoding="utf-8")
    print(f"wrote {out.name}")
