"""Room materials, lighting rigs and camera helpers for generated scenes.

Everything here emits standard MuJoCo MJCF (rasterisation-friendly, no ray
tracing).  Visual quality and physics are kept separate: this module only
describes appearance (textures, materials, lights, skybox, cameras); collision
geometry is emitted by the room/scene generator.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

# ---------------------------------------------------------------------------
# Room surface materials
# ---------------------------------------------------------------------------
# texture: directory under library/textures (PNG must exist); tile: target
# physical size of one texture repeat in metres (used to compute texrepeat).
ROOM_MATERIALS: dict[str, dict[str, Any]] = {
    "wall_white": {"rgba": [0.85, 0.85, 0.82, 1.0], "reflectance": 0.04},
    "wall_offwhite": {"rgba": [0.84, 0.83, 0.80, 1.0], "reflectance": 0.04},
    "wall_plaster": {
        "rgba": [0.86, 0.85, 0.82, 1.0],
        "texture": "painted_plaster_wall",
        "tile": 1.6,
        "reflectance": 0.03,
    },
    "wall_grey_plaster": {"rgba": [0.64, 0.64, 0.62, 1.0], "texture": "grey_plaster", "tile": 1.6, "reflectance": 0.03},
    "wall_blue": {"rgba": [0.39, 0.51, 0.63, 1.0], "reflectance": 0.04},
    "wall_sage": {"rgba": [0.61, 0.68, 0.60, 1.0], "reflectance": 0.04},
    "wall_warm": {"rgba": [0.83, 0.77, 0.68, 1.0], "reflectance": 0.04},
    "wall_dark": {"rgba": [0.22, 0.23, 0.25, 1.0], "reflectance": 0.05},
    "floor_carpet": {"rgba": [0.42, 0.44, 0.44, 1.0], "texture": "dirty_carpet", "tile": 0.9, "reflectance": 0.02},
    "floor_tile": {"rgba": [0.68, 0.68, 0.66, 1.0], "texture": "floor_tiles_02", "tile": 1.0, "reflectance": 0.08},
    "floor_granite": {"rgba": [0.52, 0.52, 0.51, 1.0], "texture": "granite_tile", "tile": 0.9, "reflectance": 0.12},
    "floor_marble": {"rgba": [0.78, 0.77, 0.75, 1.0], "texture": "marble_01", "tile": 1.2, "reflectance": 0.10},
    "floor_wood": {"rgba": [0.58, 0.45, 0.32, 1.0], "texture": "fine_grained_wood", "tile": 1.4, "reflectance": 0.05},
    "floor_plywood": {"rgba": [0.69, 0.57, 0.41, 1.0], "texture": "plywood", "tile": 1.2, "reflectance": 0.05},
    "ceiling_white": {"rgba": [0.88, 0.88, 0.86, 1.0], "texture": "ceiling_tiles", "tile": 1.2, "reflectance": 0.02},
    "ceiling_grey": {"rgba": [0.62, 0.63, 0.64, 1.0], "texture": "ceiling_tiles", "tile": 1.2, "reflectance": 0.02},
    "trim_white": {"rgba": [0.87, 0.87, 0.85, 1.0], "reflectance": 0.03},
    "trim_dark": {"rgba": [0.16, 0.16, 0.17, 1.0], "reflectance": 0.04},
    "door_wood": {"rgba": [0.54, 0.40, 0.26, 1.0], "texture": "fine_grained_wood", "tile": 0.8, "reflectance": 0.05},
    "door_white": {"rgba": [0.86, 0.86, 0.84, 1.0], "reflectance": 0.05},
    "window_frame": {"rgba": [0.79, 0.80, 0.81, 1.0], "metallic": True},
    "window_glass": {"rgba": [0.58, 0.74, 0.88, 0.28], "reflectance": 0.25, "specular": 0.5},
    "light_panel": {"rgba": [1.0, 0.99, 0.94, 1.0], "emissive": True, "emission": 0.85},
    "whiteboard": {"rgba": [0.92, 0.93, 0.92, 1.0], "reflectance": 0.18},
    "board_frame": {"rgba": [0.20, 0.20, 0.21, 1.0], "metallic": True},
    # ---- environment / furniture materials ----
    "env_wood_cabinet": {
        "rgba": [0.66, 0.52, 0.36, 1.0],
        "texture": "fine_grained_wood",
        "tile": 0.85,
        "reflectance": 0.05,
    },
    "env_wood_dark": {"rgba": [0.36, 0.25, 0.16, 1.0], "texture": "plywood", "tile": 0.9, "reflectance": 0.04},
    "env_counter": {"rgba": [0.74, 0.75, 0.76, 1.0], "texture": "brushed_metal", "tile": 1.2, "reflectance": 0.14},
    "env_lab_top": {"rgba": [0.20, 0.24, 0.27, 1.0], "texture": "esd_mat_dark", "tile": 0.8, "reflectance": 0.06},
    "env_metal": {
        "rgba": [0.56, 0.58, 0.60, 1.0],
        "metallic": True,
        "texture": "brushed_metal",
        "tile": 1.4,
        "reflectance": 0.18,
    },
    "env_metal_dark": {"rgba": [0.16, 0.17, 0.19, 1.0], "reflectance": 0.08, "specular": 0.6, "shininess": 0.5},
    "env_plastic_dark": {"rgba": [0.07, 0.075, 0.085, 1.0], "reflectance": 0.04},
    "env_plastic_grey": {"rgba": [0.44, 0.46, 0.48, 1.0], "reflectance": 0.04},
    "env_plastic_white": {"rgba": [0.92, 0.92, 0.90, 1.0], "reflectance": 0.05},
    "env_cardboard": {"rgba": [0.62, 0.47, 0.30, 1.0], "reflectance": 0.02},
    "env_bin_blue": {"rgba": [0.10, 0.30, 0.58, 1.0], "reflectance": 0.05},
    "env_bin_green": {"rgba": [0.12, 0.38, 0.22, 1.0], "reflectance": 0.05},
    "env_book_red": {"rgba": [0.54, 0.12, 0.12, 1.0]},
    "env_book_blue": {"rgba": [0.12, 0.22, 0.46, 1.0]},
    "env_book_green": {"rgba": [0.14, 0.38, 0.22, 1.0]},
    "env_book_yellow": {"rgba": [0.78, 0.62, 0.14, 1.0]},
    "env_paper": {"rgba": [0.90, 0.90, 0.87, 1.0]},
    "env_plant": {"rgba": [0.16, 0.42, 0.20, 1.0], "reflectance": 0.03},
    "env_plant_dark": {"rgba": [0.09, 0.26, 0.12, 1.0], "reflectance": 0.03},
    "env_pot": {"rgba": [0.62, 0.34, 0.22, 1.0], "reflectance": 0.05},
    "env_cloth": {"rgba": [0.32, 0.42, 0.52, 1.0], "reflectance": 0.02},
    "env_outlet": {"rgba": [0.93, 0.93, 0.91, 1.0], "reflectance": 0.06},
    "env_outlet_dark": {"rgba": [0.03, 0.03, 0.035, 1.0], "reflectance": 0.02},
    "env_conduit": {"rgba": [0.68, 0.69, 0.70, 1.0], "metallic": True},
    "env_poster_blueprint": {"rgba": [0.9, 0.94, 0.98, 1.0], "texture": "poster_blueprint", "tile": 0.9},
    "env_sign_safety": {"rgba": [0.95, 0.95, 0.92, 1.0], "texture": "sign_safety", "tile": 0.8},
    "env_clock_face": {"rgba": [0.94, 0.94, 0.92, 1.0]},
    "env_clock_rim": {"rgba": [0.12, 0.12, 0.13, 1.0], "specular": 0.6, "shininess": 0.5},
    "env_clock_hand": {"rgba": [0.04, 0.04, 0.04, 1.0]},
    "env_rug": {"rgba": [0.62, 0.55, 0.47, 1.0], "texture": "woven_rug", "tile": 1.1, "reflectance": 0.01},
    "env_poster_blank": {"rgba": [0.82, 0.78, 0.68, 1.0]},
}


def material_xml(
    name: str, spec: dict[str, Any], tex_file: str | None = None, texrepeat: tuple[float, float] = (1.0, 1.0)
) -> str:
    """Return a ``<material>`` (and optional ``<texture>``) XML fragment.

    Classic MuJoCo uses Phong specular/shininess; ``metallic``/``roughness``
    scalars are emitted as PBR metadata for Filament/forward-compatible tools
    (not evaluated by the classic rasteriser).
    """
    metallic = float(spec.get("metallic", 1.0 if spec.get("metallic_attr") else 0.0) or 0.0)
    rough = float(spec.get("roughness", 0.72 if not spec.get("metallic") else 0.32))
    if tex_file:
        tex_name = f"rtex_{name}"
        tex = f'<texture type="2d" name="{tex_name}" file="{tex_file}"/>'
        rgba = spec.get("rgba", [1.0, 1.0, 1.0, 1.0])
        mat = (
            f'<material name="{name}" texture="{tex_name}" '
            f'rgba="{rgba[0]:g} {rgba[1]:g} {rgba[2]:g} {rgba[3]:g}" '
            f'texrepeat="{texrepeat[0]:g} {texrepeat[1]:g}" '
            f'specular="{0.62 if metallic > 0.4 else 0.28:g}" shininess="{0.5 if metallic > 0.4 else 0.22:g}" '
            f'metallic="{metallic:g}" roughness="{rough:g}" '
            f'reflectance="{spec.get("reflectance", 0.04):g}"/>'
        )
        return tex + mat
    rgba = spec.get("rgba", [0.7, 0.7, 0.7, 1.0])
    rgba_s = " ".join(f"{v:g}" for v in rgba)
    attrs = [f'name="{name}"', f'rgba="{rgba_s}"']
    if spec.get("metallic"):
        attrs += ['specular="0.6"', 'shininess="0.55"', f'metallic="{metallic:g}"', f'roughness="{rough:g}"']
    else:
        attrs += ['metallic="0"', f'roughness="{rough:g}"']
    if spec.get("reflectance"):
        attrs.append(f'reflectance="{spec["reflectance"]:g}"')
    if spec.get("emissive"):
        attrs += ['specular="0.05"', 'shininess="0.0"', f'emission="{float(spec.get("emission", 0.7)):g}"']
    return f"<material {' '.join(attrs)}/>"


# ---------------------------------------------------------------------------
# Lighting presets
# ---------------------------------------------------------------------------
LIGHTING_CONDITIONS = (
    "office_daylight",
    "office_warm",
    "overcast",
    "lab_bright",
    "evening_lamp",
    "dramatic_side",
)


def lighting_rig(
    condition: str, room_w: float, room_d: float, room_h: float, table_pos: Sequence[float] = (0.0, 0.0, 0.75)
) -> dict[str, Any]:
    """Return a tuned classic-rasteriser lighting rig for a room.

    Design (classic MuJoCo cannot transport soft area-light radiance):

    * one ceiling-mounted wide spot acts as a soft overhead fixture and is the
      only shadow-casting light, giving grounded contact shadows;
    * a directional window/room fill without shadows provides subtle bounce
      and keeps shadowed surfaces readable without a large flat ambient term;
    * a low-intensity opposite-side rim/bounce adds separation;
    * the camera headlight is kept deliberately low to avoid harsh uncalibrated
      fill; emissive ceiling panels describe the fixtures visually.

    At most four lights are emitted; values are rasterisation-tuned, not
    physical photometric units.
    """
    tx, ty, tz = (float(v) for v in table_pos)
    sx = room_w * 0.42
    sy = room_d * 0.42
    overhead = (tx, ty, min(room_h - 0.16, tz + 1.28))
    lights: list[dict[str, str]] = []

    def add(**kw):
        lights.append({k: str(v) for k, v in kw.items()})

    def ceiling_fixtures(n: int, size: tuple[float, float] = (0.62, 0.42)):
        out = []
        if n <= 1:
            positions = [(tx, ty)]
        elif n == 2:
            positions = [(tx - min(0.55, room_w * 0.18), ty), (tx + min(0.55, room_w * 0.18), ty)]
        else:
            dx = min(room_w * 0.22, 0.9)
            dy = min(room_d * 0.20, 0.7)
            positions = [(tx - dx, ty - dy), (tx + dx, ty - dy), (tx - dx, ty + dy), (tx + dx, ty + dy)]
        for px, py in positions:
            px = max(-sx + 0.25, min(sx - 0.25, px))
            py = max(-sy + 0.25, min(sy - 0.25, py))
            out.append({"pos": (px, py, room_h - 0.025), "size": (size[0], size[1], 0.018)})
        return out

    def overhead_key(
        diffuse: str, specular: str, cutoff: str = "84", exponent: str = "1.5", ambient: str = "0.06 0.06 0.07"
    ):
        add(
            pos=f"{overhead[0]:g} {overhead[1]:g} {overhead[2]:g}",
            dir="0 0 -1",
            cutoff=cutoff,
            exponent=exponent,
            diffuse=diffuse,
            specular=specular,
            ambient=ambient,
            attenuation="0.85 0.06 0",
            castshadow="true",
        )

    if condition == "office_daylight":
        head = {"diffuse": "0.22 0.23 0.25", "ambient": "0.22 0.23 0.25", "specular": "0.10 0.10 0.11"}
        sky = ("0.68 0.80 0.93", "0.24 0.30 0.38")
        haze = "0.82 0.88 0.94 0.22"
        overhead_key("0.72 0.74 0.78", "0.20 0.21 0.23", cutoff="84", exponent="1.4")
        add(
            pos=f"{sx:g} {-sy:g} {room_h - 0.26:g}",
            dir=f"{-0.55:g} {0.58:g} -0.60",
            directional="true",
            diffuse="0.34 0.40 0.48",
            specular="0.05 0.06 0.08",
            ambient="0.05 0.06 0.07",
            castshadow="false",
        )
        add(
            pos=f"{-sx:g} {sy:g} {room_h - 0.42:g}",
            dir="0.52 -0.48 -0.70",
            directional="true",
            diffuse="0.18 0.15 0.12",
            specular="0.10 0.08 0.06",
            ambient="0.03 0.025 0.02",
            castshadow="false",
        )
        fixtures = ceiling_fixtures(4, (0.62, 0.40))

    elif condition == "office_warm":
        head = {"diffuse": "0.20 0.20 0.20", "ambient": "0.20 0.19 0.19", "specular": "0.08 0.07 0.06"}
        sky = ("0.76 0.64 0.48", "0.25 0.19 0.15")
        haze = "0.90 0.84 0.74 0.25"
        overhead_key("0.74 0.64 0.50", "0.20 0.16 0.12", cutoff="84", exponent="1.4")
        add(
            pos=f"{sx:g} {-sy:g} {room_h - 0.24:g}",
            dir=f"{-0.54:g} {0.56:g} -0.62",
            directional="true",
            diffuse="0.26 0.31 0.40",
            specular="0.05 0.06 0.08",
            ambient="0.04 0.05 0.06",
            castshadow="false",
        )
        add(
            pos=f"{-sx:g} {sy:g} {room_h - 0.44:g}",
            dir="0.50 -0.50 -0.70",
            directional="true",
            diffuse="0.20 0.15 0.10",
            specular="0.08 0.06 0.04",
            ambient="0.03 0.02 0.015",
            castshadow="false",
        )
        fixtures = ceiling_fixtures(3, (0.58, 0.42))

    elif condition == "overcast":
        head = {"diffuse": "0.28 0.29 0.31", "ambient": "0.26 0.27 0.29", "specular": "0.08 0.08 0.08"}
        sky = ("0.74 0.78 0.82", "0.38 0.41 0.45")
        haze = "0.86 0.89 0.92 0.38"
        overhead_key("0.62 0.65 0.70", "0.12 0.12 0.13", cutoff="88", exponent="1.2")
        add(
            pos=f"{-sx:g} {sy:g} {room_h - 0.22:g}",
            dir="0.44 -0.52 -0.72",
            directional="true",
            diffuse="0.30 0.33 0.38",
            specular="0.04 0.04 0.05",
            ambient="0.05 0.06 0.07",
            castshadow="false",
        )
        add(
            pos=f"{sx:g} {sy:g} {room_h - 0.40:g}",
            dir="-0.40 -0.42 -0.75",
            directional="true",
            diffuse="0.18 0.19 0.21",
            specular="0.04 0.04 0.04",
            ambient="0.03 0.03 0.035",
            castshadow="false",
        )
        fixtures = ceiling_fixtures(4, (0.66, 0.46))

    elif condition == "lab_bright":
        head = {"diffuse": "0.22 0.23 0.25", "ambient": "0.22 0.23 0.25", "specular": "0.12 0.12 0.13"}
        sky = ("0.72 0.84 0.95", "0.30 0.36 0.42")
        haze = "0.86 0.91 0.95 0.22"
        overhead_key("0.68 0.71 0.75", "0.20 0.21 0.23", cutoff="82", exponent="1.4")
        add(
            pos=f"{sx:g} {-sy:g} {room_h - 0.24:g}",
            dir=f"{-0.48:g} {0.55:g} -0.66",
            directional="true",
            diffuse="0.30 0.35 0.43",
            specular="0.05 0.06 0.08",
            ambient="0.04 0.05 0.06",
            castshadow="false",
        )
        add(
            pos=f"{-sx:g} {sy:g} {room_h - 0.40:g}",
            dir="0.48 -0.46 -0.72",
            directional="true",
            diffuse="0.16 0.17 0.19",
            specular="0.06 0.06 0.07",
            ambient="0.03 0.03 0.035",
            castshadow="false",
        )
        fixtures = ceiling_fixtures(4, (0.62, 0.38))

    elif condition == "evening_lamp":
        head = {"diffuse": "0.16 0.16 0.17", "ambient": "0.15 0.14 0.14", "specular": "0.06 0.06 0.06"}
        sky = ("0.22 0.26 0.38", "0.07 0.08 0.13")
        haze = "0.36 0.39 0.48 0.25"
        lamp_x, lamp_y = tx + 0.42, ty + 0.22
        add(
            pos=f"{lamp_x:g} {lamp_y:g} {tz + 0.48:g}",
            dir="0.50 -0.32 -1",
            cutoff="66",
            exponent="2.2",
            diffuse="0.96 0.80 0.58",
            specular="0.30 0.22 0.13",
            ambient="0.07 0.055 0.035",
            attenuation="0.85 0.06 0",
            castshadow="true",
        )
        add(
            pos=f"{overhead[0]:g} {overhead[1]:g} {overhead[2]:g}",
            dir="0 0 -1",
            cutoff="88",
            exponent="1",
            diffuse="0.28 0.32 0.40",
            specular="0.05 0.06 0.08",
            ambient="0.04 0.045 0.055",
            attenuation="0.85 0.06 0",
            castshadow="false",
        )
        add(
            pos=f"{-sx:g} {-sy:g} {room_h - 0.4:g}",
            dir="0.55 0.55 -0.62",
            directional="true",
            diffuse="0.16 0.18 0.24",
            specular="0.04 0.045 0.06",
            ambient="0.025 0.03 0.04",
            castshadow="false",
        )
        fixtures = ceiling_fixtures(2, (0.50, 0.50))

    elif condition == "dramatic_side":
        head = {"diffuse": "0.18 0.18 0.19", "ambient": "0.17 0.17 0.18", "specular": "0.05 0.05 0.05"}
        sky = ("0.28 0.32 0.44", "0.08 0.09 0.14")
        haze = "0.36 0.40 0.48 0.25"
        add(
            pos=f"{sx:g} {-sy:g} {room_h - 0.28:g}",
            dir=f"{-0.60:g} {0.56:g} -0.54",
            directional="true",
            diffuse="0.86 0.80 0.70",
            specular="0.30 0.26 0.20",
            ambient="0.06 0.055 0.045",
            castshadow="true",
        )
        add(
            pos=f"{overhead[0]:g} {overhead[1]:g} {overhead[2]:g}",
            dir="0 0 -1",
            cutoff="86",
            exponent="1.2",
            diffuse="0.34 0.36 0.40",
            specular="0.08 0.08 0.09",
            ambient="0.045 0.05 0.055",
            attenuation="0.85 0.06 0",
            castshadow="false",
        )
        add(
            pos=f"{-sx:g} {sy:g} {room_h - 0.34:g}",
            dir="0.60 -0.56 -0.54",
            directional="true",
            diffuse="0.18 0.21 0.28",
            specular="0.04 0.05 0.07",
            ambient="0.025 0.03 0.04",
            castshadow="false",
        )
        fixtures = ceiling_fixtures(2, (0.50, 0.50))

    else:
        raise ValueError(f"Unknown lighting condition {condition!r}; choose from {LIGHTING_CONDITIONS}")

    return {
        "condition": condition,
        "headlight": head,
        "sky": sky,
        "haze": haze,
        "lights": lights,
        "fixtures": fixtures,
    }


def lighting_xml(rig: dict[str, Any]) -> str:
    """Serialise a lighting rig dict into MJCF ``<light>`` elements."""
    parts = []
    for attrs in rig["lights"]:
        a = " ".join(f'{k}="{v}"' for k, v in attrs.items())
        parts.append(f"<light {a}/>")
    return "\n".join(parts)


def skybox_xml(rig: dict[str, Any]) -> str:
    c1, c2 = rig["sky"]
    return f'<texture type="skybox" builtin="gradient" rgb1="{c1}" rgb2="{c2}" width="512" height="3072"/>'


def visual_xml(rig: dict[str, Any]) -> str:
    h = rig["headlight"]
    return (
        "<visual>\n"
        f'  <headlight diffuse="{h["diffuse"]}" ambient="{h["ambient"]}" '
        f'specular="{h["specular"]}"/>\n'
        f'  <rgba haze="{rig["haze"]}"/>\n'
        '  <global azimuth="130" elevation="-22"/>\n'
        '  <quality shadowsize="4096"/>\n'
        "</visual>"
    )


# ---------------------------------------------------------------------------
# Cameras
# ---------------------------------------------------------------------------
def _normalize(v):
    n = math.sqrt(sum(x * x for x in v))
    if n < 1e-12:
        return (0.0, 0.0, -1.0)
    return tuple(x / n for x in v)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def camera_axes(pos: Sequence[float], target: Sequence[float]):
    """Compute MuJoCo camera ``xyaxes`` (right, up) looking from pos to target."""
    fwd = _normalize(tuple(target[i] - pos[i] for i in range(3)))
    up_ref = (0.0, 1.0, 0.0) if abs(fwd[2]) > 0.98 else (0.0, 0.0, 1.0)
    right = _normalize(_cross(fwd, up_ref))
    up = _normalize(_cross(right, fwd))
    if abs(fwd[2]) > 0.98:
        # keep image "up" aligned with world +Y for top-down cameras
        pass
    return right, up


def camera_xml(spec: dict[str, Any]) -> str:
    """Return a MuJoCo ``<camera>`` element from a camera spec dict."""
    pos = spec["pos"]
    target = spec["target"]
    right, up = camera_axes(pos, target)
    xy = " ".join(f"{v:.6f}" for v in (*right, *up))
    fovy = float(spec.get("fovy_deg", 55.0))
    return (
        f'<camera name="{spec["name"]}" mode="fixed" '
        f'pos="{pos[0]:.5g} {pos[1]:.5g} {pos[2]:.5g}" xyaxes="{xy}" '
        f'fovy="{fovy:.4g}"/>'
    )
