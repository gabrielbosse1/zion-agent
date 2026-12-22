"""MuJoCo visual-fidelity presets and pure-Python MJCF authoring helpers.

This module is intentionally independent of the simulation engine and of the
rest of the harness.  It only generates MJCF fragments, derives camera
orientations, and applies conservative rendering presets to a compiled
``mujoco.MjModel``/``mujoco.Renderer`` pair.  ``mujoco`` is imported lazily
inside the few functions that touch live MuJoCo objects, so importing this
module stays cheap and does not require MuJoCo to be installed.

Scope and honesty about the renderers
-------------------------------------
The presets and rigs target the classic MuJoCo OpenGL rasteriser (``mjr``),
which is what ``mujoco.Renderer`` provides and what ``MuJoCoEngine`` uses
(verified with MuJoCo 4.2.0 in this environment).  It is a fixed-function-style
Phong rasteriser with shadow mapping, a procedural/file skybox (background
only), linear fog/haze, and a limited stencil-buffer planar reflection
approximation.  It does **not** do ray tracing, screen-space reflections,
ambient occlusion, image-based lighting from the skybox, HDR tone mapping,
bloom, depth of field, soft-area light shadows, or PBR shading.

MuJoCo 4.2 also ships an optional Filament-based PBR renderer exposed through
``mujoco.mjrf`` and ``mujoco.rendering.filament`` (importable and functional on
Vulkan in the tested environment).  Filament adds metallic/roughness PBR
materials, image-based lights (``light type="image" intensity=...``), soft
shadow options, screen-space ambient occlusion, bloom, depth of field, tone
mapping and screen-space reflections.  It is still a real-time rasteriser, not
a path tracer (no ray-traced GI/caustics).  The classic OpenGL ``mujoco.Renderer``
remains the engine's current backend, so this module's presets, runtime
``model.vis`` application and light rigs are authored for ``mjr``.  MJCF
attributes such as ``material metallic/roughness`` and photometric
``light intensity`` parse in 4.2 but only take effect under Filament.

All functions are deterministic, side-effect free except where explicitly
documented (``apply_preset``, ``apply_render_flags``, ``make_scene_option``).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Mapping, Sequence
from xml.sax.saxutils import quoteattr

Color3 = tuple[float, float, float]
Color4 = tuple[float, float, float, float]


# ---------------------------------------------------------------------------
# Formatting and validation helpers (pure Python)
# ---------------------------------------------------------------------------

def _num(value: float) -> str:
    """Format a float compactly for MJCF attributes."""
    return f"{float(value):.6g}"


def _vec(values: Sequence[float]) -> str:
    """Format a numeric vector as a space-separated MJCF string."""
    return " ".join(_num(v) for v in values)


def _bool(value: bool) -> str:
    """Format a boolean as the MJCF literals ``"true"``/``"false"``."""
    return "true" if value else "false"


def _attrs(pairs: Iterable[tuple[str, Any]]) -> str:
    """Build an XML attribute string; values are converted with ``quoteattr``."""
    return " ".join(f"{key}={quoteattr(str(value))}" for key, value in pairs)


def _check_color(value: Sequence[float], n: int, name: str) -> tuple[float, ...]:
    """Validate an RGB/RGBA colour tuple.

    Args:
        value: Sequence of ``n`` numbers.
        n: Expected number of channels (3 or 4).
        name: Argument name used in error messages.

    Returns:
        A tuple of ``n`` floats.

    Raises:
        ValueError: Wrong length, non-numeric, outside ``[0, 1]``, or NaN.
    """
    if len(value) != n:
        raise ValueError(f"{name} must have {n} components, got {len(value)}")
    out: list[float] = []
    for component in value:
        c = float(component)
        if not math.isfinite(c) or c < 0.0 or c > 1.0:
            raise ValueError(f"{name} components must be finite and in [0, 1], got {c!r}")
        out.append(c)
    return tuple(out)


def _check_vec3(value: Sequence[float], name: str) -> tuple[float, float, float]:
    """Validate an arbitrary finite 3-vector."""
    if len(value) != 3:
        raise ValueError(f"{name} must have 3 components, got {len(value)}")
    out = tuple(float(v) for v in value)
    if not all(math.isfinite(v) for v in out):
        raise ValueError(f"{name} must contain finite values")
    return out  # type: ignore[return-value]


def _normalize(value: Sequence[float], name: str = "vector") -> tuple[float, float, float]:
    """Return a normalised 3-vector; raise ValueError for a zero/non-finite vector."""
    x, y, z = _check_vec3(value, name)
    norm = math.sqrt(x * x + y * y + z * z)
    if norm <= 1e-12:
        raise ValueError(f"{name} must be non-zero")
    return (x / norm, y / norm, z / norm)


def _cross(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    """Cross product of two 3-vectors."""
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _add(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    """Element-wise sum of two 3-vectors."""
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _scale_color(value: Sequence[float], factor: float, name: str = "color") -> tuple[float, ...]:
    """Scale an RGB/RGBA colour and clamp components to ``[0, 1]``."""
    if not math.isfinite(factor) or factor < 0.0:
        raise ValueError(f"intensity_scale must be finite and >= 0, got {factor!r}")
    return tuple(min(1.0, max(0.0, float(c) * factor)) for c in value)


# ---------------------------------------------------------------------------
# Quality presets
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RenderPreset:
    """Rasterisation/performance preset for the classic MuJoCo renderer.

    Attributes:
        name: Stable preset identifier passed to :func:`get_preset`.
        label: Human-readable name for UI/config listings.
        description: What the preset is meant for.
        width, height: Default RGB/depth render resolution in pixels.
        offwidth, offheight: MuJoCo offscreen framebuffer size
            (``vis.global.offwidth/offheight``).  Must be >= ``width/height``.
        offsamples: Multi-sample count for the offscreen framebuffer
            (``vis.quality.offsamples``).  Values <= 1 disable MSAA.  The
            classic renderer reads this when the OpenGL context/renderer is
            created, so changing it later requires recreating the renderer.
        shadowsize: Shadow-map texture width/height in pixels.
        shadow_enabled: Initial ``mjRND_SHADOW`` scene flag.
        shadowclip: Directional-light shadow volume half-size multiplier
            (``vis.map.shadowclip``; relative to model extent).
        shadowscale: Spotlight shadow cone multiplier
            (``vis.map.shadowscale``; applied to light cutoff).
        max_geom: Recommended ``mujoco.Renderer(..., max_geom=...)`` cap.
        geomgroup: Six element ``MjvOption.geomgroup`` visibility flags.
            Default ``(1, 1, 0, 0, 0, 0)`` shows default/visual groups and
            hides collision-proxy groups.
        numquads, numslices, numstacks: Primitive tessellation settings
            copied to ``vis.quality``.
        headlight_active: Whether the camera-aligned headlight is enabled.
        headlight_ambient/diffuse/specular: Headlight RGB components.
        scene_flags: Mapping of ``mjtRndFlag`` names to booleans.  Apply via
            :func:`apply_render_flags` after ``update_scene`` (the Python
            renderer does not overwrite ``scene.flags`` on update).
        texture_size: Suggested maximum 2D texture edge length in pixels.
        skybox_size: Suggested skybox texture edge length in pixels.
        estimated_cost: Qualitative cost note (not a benchmark).
        notes: Honesty/limitations note.
        renderer_backend: Backend these settings target (always
            ``"classic_opengl"`` = MuJoCo ``mjr`` / ``mujoco.Renderer``).
        rasterization_only: Always True for these presets (classic rasteriser;
            Filament is also a real-time rasteriser but has extra PBR effects).
    """

    name: str
    label: str
    description: str
    width: int
    height: int
    offwidth: int
    offheight: int
    offsamples: int
    shadowsize: int
    shadow_enabled: bool
    shadowclip: float
    shadowscale: float
    max_geom: int
    geomgroup: tuple[int, ...]
    numquads: int
    numslices: int
    numstacks: int
    headlight_active: bool
    headlight_ambient: Color3
    headlight_diffuse: Color3
    headlight_specular: Color3
    scene_flags: dict[str, bool]
    texture_size: int
    skybox_size: int
    estimated_cost: str
    notes: str
    renderer_backend: str = "classic_opengl"
    rasterization_only: bool = True

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dictionary copy of the preset."""
        return asdict(self)


_PRESET_ORDER = ("lightweight_dev", "balanced", "high_quality", "dedicated_pc")


def _build_presets() -> dict[str, RenderPreset]:
    presets = {
        "lightweight_dev": RenderPreset(
            name="lightweight_dev",
            label="Lightweight development",
            description="Fast low-memory offscreen rendering for tests, CI and CPU-only development.",
            width=320,
            height=240,
            offwidth=640,
            offheight=480,
            offsamples=0,
            shadowsize=512,
            shadow_enabled=False,
            shadowclip=1.0,
            shadowscale=0.6,
            max_geom=5000,
            geomgroup=(1, 1, 0, 0, 0, 0),
            numquads=2,
            numslices=16,
            numstacks=10,
            headlight_active=True,
            headlight_ambient=(0.28, 0.28, 0.28),
            headlight_diffuse=(0.58, 0.58, 0.58),
            headlight_specular=(0.10, 0.10, 0.10),
            scene_flags={
                "mjRND_SHADOW": False,
                "mjRND_SKYBOX": True,
                "mjRND_FOG": False,
                "mjRND_HAZE": True,
                "mjRND_REFLECTION": False,
                "mjRND_WIREFRAME": False,
                "mjRND_SEGMENT": False,
                "mjRND_DEPTH": False,
            },
            texture_size=256,
            skybox_size=512,
            estimated_cost="Lowest; no MSAA, no shadows, no reflection pass, 320x240.",
            notes="Classic rasteriser only. Disable castshadow on lights for best software speed.",
        ),
        "balanced": RenderPreset(
            name="balanced",
            label="Balanced",
            description="Default desktop/notebook quality with 4x MSAA and one shadow map.",
            width=640,
            height=480,
            offwidth=640,
            offheight=480,
            offsamples=4,
            shadowsize=2048,
            shadow_enabled=True,
            shadowclip=1.0,
            shadowscale=0.6,
            max_geom=10000,
            geomgroup=(1, 1, 0, 0, 0, 0),
            numquads=4,
            numslices=28,
            numstacks=16,
            headlight_active=False,
            headlight_ambient=(0.22, 0.22, 0.22),
            headlight_diffuse=(0.48, 0.48, 0.48),
            headlight_specular=(0.15, 0.15, 0.15),
            scene_flags={
                "mjRND_SHADOW": True,
                "mjRND_SKYBOX": True,
                "mjRND_FOG": False,
                "mjRND_HAZE": True,
                "mjRND_REFLECTION": False,
                "mjRND_WIREFRAME": False,
                "mjRND_SEGMENT": False,
                "mjRND_DEPTH": False,
            },
            texture_size=512,
            skybox_size=1024,
            estimated_cost="Moderate; 640x480, 4x MSAA, one 2048 shadow map pass per shadow-casting light.",
            notes="Classic rasteriser only; no PBR, SSR or image-based lighting from the skybox.",
        ),
        "high_quality": RenderPreset(
            name="high_quality",
            label="High quality",
            description="High-resolution stills/recordings on a machine with a real GPU.",
            width=1280,
            height=720,
            offwidth=1280,
            offheight=720,
            offsamples=4,
            shadowsize=4096,
            shadow_enabled=True,
            shadowclip=1.0,
            shadowscale=0.6,
            max_geom=50000,
            geomgroup=(1, 1, 0, 0, 0, 0),
            numquads=4,
            numslices=32,
            numstacks=20,
            headlight_active=False,
            headlight_ambient=(0.20, 0.20, 0.20),
            headlight_diffuse=(0.45, 0.45, 0.45),
            headlight_specular=(0.18, 0.18, 0.18),
            scene_flags={
                "mjRND_SHADOW": True,
                "mjRND_SKYBOX": True,
                "mjRND_FOG": True,
                "mjRND_HAZE": True,
                "mjRND_REFLECTION": True,
                "mjRND_WIREFRAME": False,
                "mjRND_SEGMENT": False,
                "mjRND_DEPTH": False,
            },
            texture_size=1024,
            skybox_size=2048,
            estimated_cost="High; 1280x720, 4x MSAA, 4096 shadow map(s) plus one planar reflection pass.",
            notes=(
                "Classic rasteriser only. Reflection is the stencil-buffer planar floor/box-top "
                "approximation, not ray tracing or SSR; still rasterisation."
            ),
        ),
        "dedicated_pc": RenderPreset(
            name="dedicated_pc",
            label="Dedicated PC / GPU",
            description="Maximum classic-renderer quality for a desktop with a discrete GPU.",
            width=1920,
            height=1080,
            offwidth=1920,
            offheight=1080,
            offsamples=8,
            shadowsize=8192,
            shadow_enabled=True,
            shadowclip=1.0,
            shadowscale=0.6,
            max_geom=100000,
            geomgroup=(1, 1, 0, 0, 0, 0),
            numquads=4,
            numslices=48,
            numstacks=28,
            headlight_active=False,
            headlight_ambient=(0.20, 0.20, 0.20),
            headlight_diffuse=(0.45, 0.45, 0.45),
            headlight_specular=(0.20, 0.20, 0.20),
            scene_flags={
                "mjRND_SHADOW": True,
                "mjRND_SKYBOX": True,
                "mjRND_FOG": True,
                "mjRND_HAZE": True,
                "mjRND_REFLECTION": True,
                "mjRND_WIREFRAME": False,
                "mjRND_SEGMENT": False,
                "mjRND_DEPTH": False,
            },
            texture_size=2048,
            skybox_size=4096,
            estimated_cost=(
                "Highest classic cost; 1920x1080, 8x MSAA, up to 8192 shadow map(s) and a reflection "
                "pass. Not recommended on software/llvmpipe renderers."
            ),
            notes=(
                "Still MuJoCo's classic rasteriser: no ray tracing, no PBR, no SSR, no IBL from the "
                "skybox. For those use an optional Filament build or an external renderer."
            ),
        ),
    }
    return {name: presets[name] for name in _PRESET_ORDER}


PRESETS: dict[str, RenderPreset] = _build_presets()


def presets() -> dict[str, RenderPreset]:
    """Return a shallow copy of the available rendering presets keyed by name.

    Returns:
        Ordered dict ``{name: RenderPreset}``.  Mutating the returned mapping
        does not affect the module registry.
    """
    return dict(PRESETS)


def get_preset(name: str) -> RenderPreset:
    """Return a rendering preset by name.

    Args:
        name: One of ``lightweight_dev``, ``balanced``, ``high_quality``,
            ``dedicated_pc``.

    Returns:
        The immutable :class:`RenderPreset`.

    Raises:
        KeyError: If ``name`` is unknown (message lists available presets).
    """
    try:
        return PRESETS[name]
    except KeyError:
        raise KeyError(f"Unknown rendering preset {name!r}. Available: {sorted(PRESETS)}") from None


# ---------------------------------------------------------------------------
# Lighting rigs
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HeadlightSpec:
    """Camera-aligned headlight configuration (``<visual><headlight>``).

    Attributes:
        active: ``True``/``False`` or ``"auto"``.  Note that legacy renderers
            treat ``"auto"`` as always on.
        ambient, diffuse, specular: RGB components in ``[0, 1]``.
    """

    active: bool | str = True
    ambient: Color3 = (0.25, 0.25, 0.25)
    diffuse: Color3 = (0.55, 0.55, 0.55)
    specular: Color3 = (0.15, 0.15, 0.15)


@dataclass(frozen=True)
class LightSpec:
    """Description of one classic-renderer light in a lighting rig.

    Positions/targets are offsets relative to the rig centre (the workspace
    centre) so a rig can be moved by translating ``center``.

    Attributes:
        name: Light name in the generated MJCF.
        kind: ``"directional"`` or ``"spot"`` (the two types the classic
            native renderer documents as supported).  ``"point"`` compiles in
            MuJoCo 4.2 but is not guaranteed by the classic renderer docs and
            is not used by the built-in rigs.
        offset: Position offset from the rig centre in metres.
        target_offset: Aim-point offset from the rig centre in metres.
        diffuse, specular, ambient: Classic Phong RGB light colours.
        castshadow: Whether the light casts shadow-mapped shadows (each true
            light adds one scene pass).
        cutoff: Spot cutoff angle in degrees (spot only).
        exponent: Spot falloff exponent for classic Phong (spot only).
        attenuation: Constant/linear/quadratic attenuation (spot only).
        range_m: Spot range in metres.
        active: Whether the light is enabled.
    """

    name: str
    kind: str
    offset: tuple[float, float, float]
    target_offset: tuple[float, float, float]
    diffuse: Color3
    specular: Color3 = (0.25, 0.25, 0.25)
    ambient: Color3 = (0.0, 0.0, 0.0)
    castshadow: bool = False
    cutoff: float = 45.0
    exponent: float = 10.0
    attenuation: tuple[float, float, float] = (1.0, 0.0, 0.0)
    range_m: float = 10.0
    active: bool = True


@dataclass(frozen=True)
class GroundLook:
    """Procedural ground texture and material guidance for a lighting condition."""

    rgb1: Color3
    rgb2: Color3
    markrgb: Color3
    texrepeat: tuple[float, float] = (8.0, 8.0)
    reflectance: float = 0.0
    specular: float = 0.4
    shininess: float = 0.4


@dataclass(frozen=True)
class LightingCondition:
    """A complete lighting/atmosphere look for the rasteriser.

    Attributes:
        name: Stable condition identifier.
        label: Human-readable label.
        description: Intended mood/use.
        lights: Tuple of :class:`LightSpec` (key/fill/rim and optional extra).
        headlight: Headlight configuration for this condition.
        skybox_rgb1, skybox_rgb2: Procedural skybox gradient colours (affects
            the background only in the classic renderer; it is not an IBL).
        fog_rgba: Linear fog colour.
        fogstart, fogend: Fog start/end as multiples of model extent.
        haze_rgba: Horizon haze colour (blend between infinite plane/skybox).
        haze_strength: ``vis.map.haze`` value in ``[0, 1]``.
        ground: Floor procedural texture/material guidance.
        wall_rgba: Suggested matte wall colour.
        notes: Honest notes about what the classic renderer cannot reproduce.
    """

    name: str
    label: str
    description: str
    lights: tuple[LightSpec, ...]
    headlight: HeadlightSpec
    skybox_rgb1: Color3
    skybox_rgb2: Color3
    fog_rgba: Color4
    fogstart: float
    fogend: float
    haze_rgba: Color4
    haze_strength: float
    ground: GroundLook
    wall_rgba: Color4
    notes: str


def _lc3(values: Sequence[float], name: str) -> Color3:
    """Validate and convert an RGB colour tuple."""
    return _check_color(values, 3, name)  # type: ignore[return-value]


def _lc4(values: Sequence[float], name: str) -> Color4:
    """Validate and convert an RGBA colour tuple."""
    return _check_color(values, 4, name)  # type: ignore[return-value]


def _build_conditions() -> dict[str, LightingCondition]:
    """Construct the six built-in lighting conditions."""
    no_headlight = HeadlightSpec(
        active=False, ambient=(0.18, 0.18, 0.18), diffuse=(0.25, 0.25, 0.25), specular=(0.10, 0.10, 0.10)
    )
    conditions = [
        LightingCondition(
            name="office_daylight",
            label="Office daylight",
            description="Neutral cool daylight from a large window with soft warm rim.",
            lights=(
                LightSpec(
                    name="key_daylight",
                    kind="directional",
                    offset=(0.6, -0.8, 1.4),
                    target_offset=(0.0, 0.0, 0.0),
                    diffuse=(0.82, 0.86, 0.92),
                    specular=(0.22, 0.22, 0.22),
                    ambient=(0.16, 0.17, 0.19),
                    castshadow=True,
                ),
                LightSpec(
                    name="fill_wall",
                    kind="directional",
                    offset=(-0.9, 0.6, 1.0),
                    target_offset=(0.0, 0.0, 0.0),
                    diffuse=(0.30, 0.34, 0.40),
                    specular=(0.05, 0.05, 0.06),
                    ambient=(0.05, 0.05, 0.06),
                    castshadow=False,
                ),
                LightSpec(
                    name="rim_warm",
                    kind="directional",
                    offset=(-0.4, 1.0, 0.9),
                    target_offset=(0.0, 0.0, 0.0),
                    diffuse=(0.26, 0.23, 0.18),
                    specular=(0.12, 0.11, 0.08),
                    castshadow=False,
                ),
            ),
            headlight=no_headlight,
            skybox_rgb1=(0.42, 0.58, 0.74),
            skybox_rgb2=(0.10, 0.14, 0.19),
            fog_rgba=(0.62, 0.70, 0.78, 1.0),
            fogstart=4.0,
            fogend=18.0,
            haze_rgba=(0.60, 0.68, 0.76, 1.0),
            haze_strength=0.3,
            ground=GroundLook(
                rgb1=(0.28, 0.31, 0.34),
                rgb2=(0.16, 0.18, 0.20),
                markrgb=(0.55, 0.58, 0.60),
                texrepeat=(8.0, 8.0),
                reflectance=0.08,
                specular=0.35,
                shininess=0.4,
            ),
            wall_rgba=(0.72, 0.72, 0.70, 1.0),
            notes="Classic Phong look; skybox is background only, not image-based lighting.",
        ),
        LightingCondition(
            name="office_warm",
            label="Office warm",
            description="Warm tungsten-style key with a cool window fill.",
            lights=(
                LightSpec(
                    name="key_warm",
                    kind="directional",
                    offset=(0.5, -0.5, 1.4),
                    target_offset=(0.0, 0.0, 0.0),
                    diffuse=(0.78, 0.67, 0.52),
                    specular=(0.20, 0.16, 0.11),
                    ambient=(0.14, 0.11, 0.08),
                    castshadow=True,
                ),
                LightSpec(
                    name="fill_cool",
                    kind="directional",
                    offset=(-0.9, 0.7, 1.0),
                    target_offset=(0.0, 0.0, 0.0),
                    diffuse=(0.23, 0.28, 0.38),
                    specular=(0.05, 0.06, 0.08),
                    ambient=(0.04, 0.05, 0.06),
                    castshadow=False,
                ),
                LightSpec(
                    name="rim_warm",
                    kind="directional",
                    offset=(-0.3, 1.0, 0.9),
                    target_offset=(0.0, 0.0, 0.0),
                    diffuse=(0.24, 0.18, 0.11),
                    specular=(0.12, 0.09, 0.05),
                    castshadow=False,
                ),
            ),
            headlight=no_headlight,
            skybox_rgb1=(0.55, 0.48, 0.38),
            skybox_rgb2=(0.16, 0.12, 0.08),
            fog_rgba=(0.50, 0.44, 0.36, 1.0),
            fogstart=5.0,
            fogend=20.0,
            haze_rgba=(0.58, 0.52, 0.44, 1.0),
            haze_strength=0.3,
            ground=GroundLook(
                rgb1=(0.34, 0.30, 0.25),
                rgb2=(0.18, 0.16, 0.13),
                markrgb=(0.60, 0.55, 0.48),
                texrepeat=(8.0, 8.0),
                reflectance=0.08,
                specular=0.35,
                shininess=0.4,
            ),
            wall_rgba=(0.78, 0.72, 0.64, 1.0),
            notes="Classic Phong look; warm/cool contrast is baked into light diffuse colours.",
        ),
        LightingCondition(
            name="overcast",
            label="Overcast sky",
            description="Low-contrast diffuse cool light with a grey gradient sky and stronger haze.",
            lights=(
                LightSpec(
                    name="key_overcast",
                    kind="directional",
                    offset=(0.1, -0.2, 1.7),
                    target_offset=(0.0, 0.0, 0.0),
                    diffuse=(0.50, 0.53, 0.57),
                    specular=(0.14, 0.15, 0.17),
                    ambient=(0.12, 0.13, 0.14),
                    castshadow=True,
                ),
                LightSpec(
                    name="fill_overcast",
                    kind="directional",
                    offset=(-1.0, 0.5, 1.2),
                    target_offset=(0.0, 0.0, 0.0),
                    diffuse=(0.30, 0.32, 0.36),
                    specular=(0.05, 0.06, 0.07),
                    ambient=(0.06, 0.07, 0.08),
                    castshadow=False,
                ),
                LightSpec(
                    name="rim_overcast",
                    kind="directional",
                    offset=(0.5, 0.9, 1.0),
                    target_offset=(0.0, 0.0, 0.0),
                    diffuse=(0.20, 0.21, 0.24),
                    specular=(0.05, 0.05, 0.06),
                    castshadow=False,
                ),
            ),
            headlight=no_headlight,
            skybox_rgb1=(0.62, 0.66, 0.70),
            skybox_rgb2=(0.22, 0.24, 0.27),
            fog_rgba=(0.66, 0.69, 0.73, 1.0),
            fogstart=3.0,
            fogend=14.0,
            haze_rgba=(0.68, 0.71, 0.75, 1.0),
            haze_strength=0.5,
            ground=GroundLook(
                rgb1=(0.32, 0.34, 0.36),
                rgb2=(0.22, 0.24, 0.26),
                markrgb=(0.56, 0.58, 0.60),
                texrepeat=(8.0, 8.0),
                reflectance=0.05,
                specular=0.30,
                shininess=0.3,
            ),
            wall_rgba=(0.74, 0.75, 0.76, 1.0),
            notes="No soft-area/ambient-occlusion lighting in the classic renderer; contrast comes from light rig.",
        ),
        LightingCondition(
            name="evening_lamp",
            label="Evening lamp",
            description="Dark room with a warm practical spot lamp and cool low dusk fill.",
            lights=(
                LightSpec(
                    name="lamp_spot",
                    kind="spot",
                    offset=(0.35, 0.15, 0.95),
                    target_offset=(0.05, 0.0, 0.0),
                    diffuse=(1.0, 0.78, 0.50),
                    specular=(0.35, 0.24, 0.12),
                    ambient=(0.08, 0.06, 0.04),
                    castshadow=True,
                    cutoff=58.0,
                    exponent=3.0,
                    attenuation=(1.0, 0.0, 0.0),
                    range_m=6.0,
                ),
                LightSpec(
                    name="fill_dusk",
                    kind="directional",
                    offset=(-0.8, 0.7, 1.2),
                    target_offset=(0.0, 0.0, 0.0),
                    diffuse=(0.16, 0.19, 0.28),
                    specular=(0.04, 0.05, 0.08),
                    ambient=(0.05, 0.06, 0.09),
                    castshadow=False,
                ),
                LightSpec(
                    name="rim_lamp",
                    kind="directional",
                    offset=(-0.4, 1.1, 0.9),
                    target_offset=(0.0, 0.0, 0.0),
                    diffuse=(0.25, 0.16, 0.08),
                    specular=(0.10, 0.07, 0.03),
                    castshadow=False,
                ),
            ),
            headlight=no_headlight,
            skybox_rgb1=(0.16, 0.15, 0.24),
            skybox_rgb2=(0.025, 0.025, 0.045),
            fog_rgba=(0.12, 0.11, 0.15, 1.0),
            fogstart=4.0,
            fogend=16.0,
            haze_rgba=(0.24, 0.22, 0.26, 1.0),
            haze_strength=0.3,
            ground=GroundLook(
                rgb1=(0.20, 0.18, 0.16),
                rgb2=(0.10, 0.09, 0.085),
                markrgb=(0.42, 0.38, 0.33),
                texrepeat=(8.0, 8.0),
                reflectance=0.10,
                specular=0.40,
                shininess=0.5,
            ),
            wall_rgba=(0.48, 0.44, 0.40, 1.0),
            notes=(
                "Practical is a spot light (classic renderer documents spot/directional support; "
                "bulb glow/bloom is not available)."
            ),
        ),
        LightingCondition(
            name="lab_bright",
            label="Lab bright",
            description="Bright neutral clinical lighting with high ambient fill.",
            lights=(
                LightSpec(
                    name="key_lab",
                    kind="directional",
                    offset=(0.2, -0.3, 1.7),
                    target_offset=(0.0, 0.0, 0.0),
                    diffuse=(0.48, 0.50, 0.52),
                    specular=(0.22, 0.22, 0.22),
                    ambient=(0.14, 0.15, 0.16),
                    castshadow=True,
                ),
                LightSpec(
                    name="fill_lab",
                    kind="directional",
                    offset=(-1.0, 0.8, 1.2),
                    target_offset=(0.0, 0.0, 0.0),
                    diffuse=(0.22, 0.25, 0.29),
                    specular=(0.07, 0.08, 0.09),
                    ambient=(0.05, 0.06, 0.07),
                    castshadow=False,
                ),
                LightSpec(
                    name="rim_lab",
                    kind="directional",
                    offset=(0.7, 1.0, 1.0),
                    target_offset=(0.0, 0.0, 0.0),
                    diffuse=(0.19, 0.20, 0.22),
                    specular=(0.08, 0.08, 0.09),
                    castshadow=False,
                ),
            ),
            headlight=no_headlight,
            skybox_rgb1=(0.70, 0.78, 0.86),
            skybox_rgb2=(0.34, 0.38, 0.42),
            fog_rgba=(0.74, 0.78, 0.82, 1.0),
            fogstart=5.0,
            fogend=22.0,
            haze_rgba=(0.72, 0.76, 0.80, 1.0),
            haze_strength=0.25,
            ground=GroundLook(
                rgb1=(0.40, 0.42, 0.43),
                rgb2=(0.28, 0.30, 0.31),
                markrgb=(0.65, 0.67, 0.68),
                texrepeat=(8.0, 8.0),
                reflectance=0.10,
                specular=0.45,
                shininess=0.5,
            ),
            wall_rgba=(0.76, 0.78, 0.79, 1.0),
            notes="Classic Phong look; no bloom/ambient occlusion.",
        ),
        LightingCondition(
            name="dramatic_side",
            label="Dramatic side light",
            description="Low-angle warm side key with deep shadows and a cool rim.",
            lights=(
                LightSpec(
                    name="key_side",
                    kind="directional",
                    offset=(-1.4, -0.5, 0.55),
                    target_offset=(0.15, 0.05, 0.05),
                    diffuse=(1.0, 0.86, 0.68),
                    specular=(0.35, 0.28, 0.18),
                    ambient=(0.04, 0.035, 0.03),
                    castshadow=True,
                ),
                LightSpec(
                    name="fill_cool",
                    kind="directional",
                    offset=(1.1, 0.6, 0.9),
                    target_offset=(0.0, 0.0, 0.0),
                    diffuse=(0.10, 0.15, 0.24),
                    specular=(0.03, 0.04, 0.06),
                    ambient=(0.03, 0.04, 0.06),
                    castshadow=False,
                ),
                LightSpec(
                    name="rim_cool",
                    kind="directional",
                    offset=(0.4, 1.3, 0.9),
                    target_offset=(0.0, 0.0, 0.0),
                    diffuse=(0.35, 0.48, 0.68),
                    specular=(0.25, 0.30, 0.38),
                    castshadow=False,
                ),
            ),
            headlight=no_headlight,
            skybox_rgb1=(0.10, 0.12, 0.18),
            skybox_rgb2=(0.015, 0.018, 0.025),
            fog_rgba=(0.08, 0.09, 0.12, 1.0),
            fogstart=4.0,
            fogend=15.0,
            haze_rgba=(0.18, 0.20, 0.24, 1.0),
            haze_strength=0.4,
            ground=GroundLook(
                rgb1=(0.20, 0.20, 0.22),
                rgb2=(0.10, 0.10, 0.12),
                markrgb=(0.40, 0.40, 0.42),
                texrepeat=(8.0, 8.0),
                reflectance=0.12,
                specular=0.40,
                shininess=0.5,
            ),
            wall_rgba=(0.42, 0.40, 0.38, 1.0),
            notes="Strong shadow-map edges are possible; lower shadowclip or use spot for tighter shadows.",
        ),
    ]
    return {c.name: c for c in conditions}


LIGHTING_CONDITIONS: dict[str, LightingCondition] = _build_conditions()

LIGHTING_ALIASES: dict[str, str] = {
    "daylight": "office_daylight",
    "office": "office_daylight",
    "cool": "office_daylight",
    "cool_daylight": "office_daylight",
    "warm": "office_warm",
    "evening": "evening_lamp",
    "lamp": "evening_lamp",
    "lab": "lab_bright",
    "dramatic": "dramatic_side",
    "overcast_sky": "overcast",
}


def lighting_conditions() -> dict[str, LightingCondition]:
    """Return a copy of the built-in lighting conditions keyed by name."""
    return dict(LIGHTING_CONDITIONS)


def resolve_condition(condition: str | LightingCondition) -> LightingCondition:
    """Resolve a condition name/alias or pass through a ``LightingCondition``.

    Args:
        condition: One of the six condition names (``office_daylight``,
            ``office_warm``, ``overcast``, ``evening_lamp``, ``lab_bright``,
            ``dramatic_side``), one of :data:`LIGHTING_ALIASES`, or an existing
            :class:`LightingCondition`.

    Returns:
        The resolved :class:`LightingCondition`.

    Raises:
        ValueError: If the name is unknown.
    """
    if isinstance(condition, LightingCondition):
        return condition
    if not isinstance(condition, str):
        raise ValueError(f"condition must be a string or LightingCondition, got {type(condition).__name__}")
    key = LIGHTING_ALIASES.get(condition, condition)
    try:
        return LIGHTING_CONDITIONS[key]
    except KeyError:
        raise ValueError(
            f"Unknown lighting condition {condition!r}. Available: {sorted(LIGHTING_CONDITIONS)}"
        ) from None


# ---------------------------------------------------------------------------
# XML fragment generators
# ---------------------------------------------------------------------------

def _escape_name(name: str, what: str = "name") -> str:
    """Validate a non-empty MJCF identifier/name string."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{what} must be a non-empty string")
    return name


def camera_xml(
    name: str,
    pos: Sequence[float],
    target: Sequence[float],
    fovy: float = 45.0,
    *,
    mode: str = "fixed",
    up: Sequence[float] = (0.0, 0.0, 1.0),
    target_body: str | None = None,
    projection: str | None = None,
    resolution: tuple[int, int] | None = None,
) -> str:
    """Build an MJCF ``<camera>`` looking from ``pos`` at ``target``.

    MuJoCo cameras look along their local ``-Z`` axis, with local ``+X`` to
    the right and local ``+Y`` up (OpenGL convention).  This helper computes
    the ``xyaxes`` attribute from a world-frame look-at pair and a world-up
    vector.

    Args:
        name: Camera name.
        pos: Camera position in parent frame (metres).
        target: Look-at point in the same frame; must differ from ``pos``.
        fovy: Vertical field of view in degrees for perspective cameras
            (0, 180); for orthographic cameras this is the view height in
            model units and must be > 0.
        mode: MJCF camera mode (``fixed``, ``track``, ``trackcom``,
            ``targetbody``, ``targetbodycom``).  If ``target_body`` is given
            and mode is left ``fixed``, mode becomes ``targetbody``.
        up: World-up vector; must not be parallel to the view direction.
        target_body: Optional body name for targetbody modes.
        projection: Optional ``"perspective"``/``"orthographic"`` attribute.
        resolution: Optional ``(width, height)`` fixed-camera resolution.

    Returns:
        A single-line ``<camera .../>`` XML fragment.

    Raises:
        ValueError: Degenerate positions/directions, invalid fovy, unknown
            mode/projection, or invalid resolution.
    """
    name = _escape_name(name, "camera name")
    p = _check_vec3(pos, "pos")
    t = _check_vec3(target, "target")
    up_v = _normalize(up, "up")
    forward = _normalize((t[0] - p[0], t[1] - p[1], t[2] - p[2]), "target - pos")
    right = _normalize(_cross(forward, up_v), "look direction cross up (check up is not parallel to view)")
    cam_up = _cross(right, forward)
    xyaxes = (*right, *cam_up)

    mode = mode.strip().lower()
    if mode not in {"fixed", "track", "trackcom", "targetbody", "targetbodycom"}:
        raise ValueError(f"Unknown camera mode {mode!r}")
    if target_body is not None:
        target_body = _escape_name(target_body, "target_body")
        if mode == "fixed":
            mode = "targetbody"
    if projection is not None and projection not in {"perspective", "orthographic"}:
        raise ValueError(f"Unknown camera projection {projection!r}")

    f = float(fovy)
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"fovy must be finite and > 0, got {fovy!r}")
    if projection != "orthographic" and f >= 180.0:
        raise ValueError(f"perspective fovy must be < 180 degrees, got {fovy!r}")

    pairs: list[tuple[str, Any]] = [
        ("name", name),
        ("mode", mode),
        ("pos", _vec(p)),
        ("xyaxes", _vec(xyaxes)),
    ]
    if target_body is not None:
        pairs.append(("target", target_body))
    if projection is not None:
        pairs.append(("projection", projection))
    pairs.append(("fovy", _num(f)))
    if resolution is not None:
        w, h = resolution
        if int(w) <= 0 or int(h) <= 0:
            raise ValueError(f"resolution must be positive, got {resolution!r}")
        pairs.append(("resolution", f"{int(w)} {int(h)}"))
    return f"<camera {_attrs(pairs)}/>"


def light_xml(
    name: str | None = None,
    *,
    kind: str = "directional",
    pos: Sequence[float] = (0.0, 0.0, 2.0),
    target: Sequence[float] | None = None,
    direction: Sequence[float] | None = None,
    diffuse: Sequence[float] = (0.8, 0.8, 0.8),
    specular: Sequence[float] = (0.25, 0.25, 0.25),
    ambient: Sequence[float] = (0.0, 0.0, 0.0),
    castshadow: bool = True,
    active: bool = True,
    cutoff: float = 45.0,
    exponent: float = 10.0,
    range_m: float = 10.0,
    attenuation: Sequence[float] = (1.0, 0.0, 0.0),
) -> str:
    """Build a classic-renderer MJCF ``<light>`` fragment.

    Args:
        name: Optional light name.
        kind: ``"directional"``, ``"spot"``, or ``"point"``.  The classic
            renderer documents spot/directional support; point compiles but
            is not used by built-in rigs.  ``"image"`` is rejected because
            image-based/IBL lights require MuJoCo's Filament/PBR renderer
            (``mujoco.mjrf``), not the classic ``mujoco.Renderer``.
        pos: Light position in world/parent frame (metres).
        target: Optional aim point; mutually exclusive with ``direction``.
        direction: Optional raw direction vector; normalised automatically.
            Defaults to ``(0, 0, -1)`` when neither target nor direction is
            given.
        diffuse, specular, ambient: Classic Phong RGB colours in ``[0, 1]``.
        castshadow: Enable shadow-map casting for this light (extra pass).
        active: Whether the light is enabled.
        cutoff: Spot cutoff in degrees (spot only).
        exponent: Spot falloff exponent (spot only).
        range_m: Spot range in metres (spot only).
        attenuation: Constant/linear/quadratic attenuation (spot only).

    Returns:
        A single-line ``<light .../>`` XML fragment.

    Raises:
        ValueError: Invalid kind, colours, geometry, or PBR-only request.
    """
    kind = kind.strip().lower()
    if kind == "image":
        raise ValueError(
            "image/IBL lights require the Filament/PBR renderer; the classic MuJoCo renderer "
            "does not use light textures"
        )
    if kind not in {"directional", "spot", "point"}:
        raise ValueError(f"Unknown light kind {kind!r}; expected directional, spot or point")
    if target is not None and direction is not None:
        raise ValueError("Specify target or direction, not both")
    p = _check_vec3(pos, "pos")
    if target is not None:
        t = _check_vec3(target, "target")
        dir_v = _normalize((t[0] - p[0], t[1] - p[1], t[2] - p[2]), "target - pos")
    elif direction is not None:
        dir_v = _normalize(direction, "direction")
    else:
        dir_v = (0.0, 0.0, -1.0)

    d_col = _check_color(diffuse, 3, "diffuse")
    s_col = _check_color(specular, 3, "specular")
    a_col = _check_color(ambient, 3, "ambient")

    pairs: list[tuple[str, Any]] = []
    if name is not None:
        pairs.append(("name", _escape_name(name, "light name")))
    pairs.extend(
        [
            ("type", kind),
            ("pos", _vec(p)),
            ("dir", _vec(dir_v)),
            ("diffuse", _vec(d_col)),
            ("specular", _vec(s_col)),
            ("ambient", _vec(a_col)),
            ("castshadow", _bool(castshadow)),
            ("active", _bool(active)),
        ]
    )
    if kind == "spot":
        c = float(cutoff)
        if not math.isfinite(c) or c <= 0.0 or c > 90.0:
            raise ValueError(f"spot cutoff must be in (0, 90] degrees, got {cutoff!r}")
        e = float(exponent)
        if not math.isfinite(e) or e < 0.0:
            raise ValueError(f"spot exponent must be finite and >= 0, got {exponent!r}")
        r = float(range_m)
        if not math.isfinite(r) or r <= 0.0:
            raise ValueError(f"spot range_m must be finite and > 0, got {range_m!r}")
        att = _check_vec3(attenuation, "attenuation")
        if any(v < 0.0 for v in att):
            raise ValueError("attenuation components must be >= 0")
        pairs.extend(
            [
                ("cutoff", _num(c)),
                ("exponent", _num(e)),
                ("range", _num(r)),
                ("attenuation", _vec(att)),
            ]
        )
    elif kind == "point":
        att = _check_vec3(attenuation, "attenuation")
        pairs.append(("attenuation", _vec(att)))
        pairs.append(("range", _num(float(range_m))))
    return f"<light {_attrs(pairs)}/>"


def lighting_rig_xml(
    condition: str | LightingCondition = "office_daylight",
    *,
    center: Sequence[float] = (0.25, 0.0, 0.18),
    cast_shadows: bool = True,
    intensity_scale: float = 1.0,
    name_prefix: str = "",
) -> str:
    """Generate the ``<light>`` elements for a named lighting condition.

    Args:
        condition: Condition name, alias, or :class:`LightingCondition`.
        center: World-space workspace/table centre (metres); light offsets
            from the condition are added to it.
        cast_shadows: Master switch; if False every light gets
            ``castshadow="false"`` (saves one scene pass per light).
        intensity_scale: Multiplier applied to each light's diffuse,
            specular and ambient colours, clamped to ``[0, 1]``.
        name_prefix: Optional prefix added to generated light names to avoid
            collisions in composed scenes.

    Returns:
        Newline-separated ``<light .../>`` XML elements suitable for
        inclusion inside ``<worldbody>`` (or a static child body).  Includes
        an XML comment with the condition and a classic-renderer note.

    Raises:
        ValueError: Unknown condition, invalid centre/scale, or invalid spec.
    """
    cond = resolve_condition(condition)
    c = _check_vec3(center, "center")
    if not math.isfinite(float(intensity_scale)) or float(intensity_scale) < 0.0:
        raise ValueError(f"intensity_scale must be finite and >= 0, got {intensity_scale!r}")

    lines = [
        f"<!-- Lighting rig: {cond.name} ({cond.label}). Classic MuJoCo rasteriser (Phong); "
        "skybox is background only, not IBL. -->"
    ]
    for spec in cond.lights:
        pos = _add(c, spec.offset)
        target = _add(c, spec.target_offset)
        light_name = f"{name_prefix}{spec.name}"
        # Validate/scale colours (already validated at condition construction).
        diffuse = _scale_color(spec.diffuse, float(intensity_scale), "diffuse")
        specular = _scale_color(spec.specular, float(intensity_scale), "specular")
        ambient = _scale_color(spec.ambient, float(intensity_scale), "ambient")
        lines.append(
            light_xml(
                light_name,
                kind=spec.kind,
                pos=pos,
                target=target,
                diffuse=diffuse,
                specular=specular,
                ambient=ambient,
                castshadow=bool(spec.castshadow and cast_shadows),
                active=spec.active,
                cutoff=spec.cutoff,
                exponent=spec.exponent,
                range_m=spec.range_m,
                attenuation=spec.attenuation,
            )
        )
    return "\n".join(lines)


def material_xml(
    name: str,
    *,
    rgba: Sequence[float] = (1.0, 1.0, 1.0, 1.0),
    texture: str | None = None,
    texrepeat: Sequence[float] | None = None,
    texuniform: bool | None = None,
    emission: float = 0.0,
    specular: float = 0.5,
    shininess: float = 0.5,
    reflectance: float = 0.0,
    metallic: float | None = None,
    roughness: float | None = None,
) -> str:
    """Build an MJCF ``<material>`` fragment with classic Phong parameters.

    Args:
        name: Material name referenced by geoms.
        rgba: Colour/alpha in ``[0, 1]``; multiplied with the texture colour.
        texture: Optional texture asset name (must exist in ``<asset>``).
        texrepeat: Optional texture repeat ``(u, v)`` (2D textures only).
        texuniform: Optional uniform texture scaling flag (2D/cube only).
        emission: Emission strength in ``[0, 1]`` (scalar; RGB = rgba RGB * emission).
        specular: Specular strength in ``[0, 1]``.
        shininess: Phong shininess in ``[0, 1]`` (multiplied by 128).
        reflectance: Planar stencil reflection strength in ``[0, 1]``.  Only
            the first reflective plane or box ``+Z`` face is reflected; this
            is an approximation, not ray tracing.
        metallic, roughness: Optional PBR coefficients (``[0, 1]``).  They
            are parsed by MuJoCo 4.2 and used by the Filament/PBR renderer,
            but ignored by the classic OpenGL renderer (``mujoco.Renderer``).
        Returns:
            A single-line ``<material .../>`` fragment.

    Raises:
        ValueError: Invalid name, colour, range, texture reference, or
            texture repeat.
    """
    name = _escape_name(name, "material name")
    col = _check_color(rgba, 4, "rgba")
    tex = _escape_name(texture, "texture") if texture is not None else None
    if tex is not None and texuniform is None:
        texuniform = False
    if tex is None and (texrepeat is not None or texuniform is not None):
        raise ValueError("texrepeat/texuniform only apply when texture is specified")
    pairs: list[tuple[str, Any]] = [("name", name), ("rgba", _vec(col))]
    if tex is not None:
        pairs.append(("texture", tex))
        if texrepeat is not None:
            if len(texrepeat) != 2:
                raise ValueError("texrepeat must have 2 components")
            rx, ry = float(texrepeat[0]), float(texrepeat[1])
            if not (math.isfinite(rx) and math.isfinite(ry)) or rx <= 0.0 or ry <= 0.0:
                raise ValueError(f"texrepeat components must be finite and > 0, got {texrepeat!r}")
            pairs.append(("texrepeat", _vec((rx, ry))))
        pairs.append(("texuniform", _bool(bool(texuniform))))
    for label, value in (
        ("emission", emission),
        ("specular", specular),
        ("shininess", shininess),
        ("reflectance", reflectance),
    ):
        v = float(value)
        if not math.isfinite(v) or v < 0.0 or v > 1.0:
            raise ValueError(f"{label} must be finite and in [0, 1], got {value!r}")
        pairs.append((label, _num(v)))
    for label, value in (("metallic", metallic), ("roughness", roughness)):
        if value is not None:
            v = float(value)
            if not math.isfinite(v) or v < 0.0 or v > 1.0:
                raise ValueError(f"{label} must be finite and in [0, 1], got {value!r}")
            pairs.append((label, _num(v)))
    return f"<material {_attrs(pairs)}/>"


def ground_xml(
    name: str = "room_floor",
    *,
    half_size: Sequence[float] = (2.0, 2.0),
    material: str | None = "room_ground",
    pos: Sequence[float] = (0.0, 0.0, 0.0),
    friction: Sequence[float] = (1.0, 0.005, 0.0001),
    grid_spacing: float = 0.05,
    rgba: Sequence[float] | None = None,
) -> str:
    """Build an MJCF plane ``<geom>`` for the ground/floor.

    MuJoCo's plane rendering uses ``size = "half_x half_y grid_spacing"``;
    the third number is the render tessellation spacing (which improves
    per-vertex lighting/shadow interpolation), not a collision size.

    Args:
        name: Geom name.
        half_size: X/Y half extents in metres (both > 0).
        material: Optional material asset name.  If neither material nor
            rgba is given, MuJoCo's default material is used.
        pos: Plane centre position (z is floor height).
        friction: Sliding/torsional/rolling friction tuple.
        grid_spacing: Rendering grid spacing in metres (> 0).
        rgba: Optional local RGBA override in ``[0, 1]``.

    Returns:
        A single-line ``<geom .../>`` fragment.

    Raises:
        ValueError: Invalid dimensions, friction, rgba, or material name.
    """
    name = _escape_name(name, "geom name")
    if len(half_size) < 2:
        raise ValueError("half_size must provide at least x and y extents")
    hx, hy = float(half_size[0]), float(half_size[1])
    if not (math.isfinite(hx) and math.isfinite(hy)) or hx <= 0.0 or hy <= 0.0:
        raise ValueError(f"half_size x/y must be finite and > 0, got {half_size!r}")
    spacing = float(grid_spacing)
    if not math.isfinite(spacing) or spacing <= 0.0:
        raise ValueError(f"grid_spacing must be finite and > 0, got {grid_spacing!r}")
    fr = _check_vec3(friction, "friction")
    pairs: list[tuple[str, Any]] = [
        ("name", name),
        ("type", "plane"),
        ("pos", _vec(_check_vec3(pos, "pos"))),
        ("size", _vec((hx, hy, spacing))),
        ("friction", _vec(fr)),
    ]
    if material is not None:
        pairs.append(("material", _escape_name(material, "material")))
    if rgba is not None:
        pairs.append(("rgba", _vec(_check_color(rgba, 4, "rgba"))))
    return f"<geom {_attrs(pairs)}/>"


def ground_asset_xml(
    material_name: str = "room_ground",
    *,
    rgb1: Sequence[float] = (0.28, 0.31, 0.34),
    rgb2: Sequence[float] = (0.16, 0.18, 0.20),
    markrgb: Sequence[float] = (0.55, 0.58, 0.60),
    texrepeat: Sequence[float] = (8.0, 8.0),
    tex_width: int = 512,
    tex_height: int = 512,
    reflectance: float = 0.08,
    specular: float = 0.35,
    shininess: float = 0.4,
) -> str:
    """Build a procedural checker ground texture and matching material.

    Args:
        material_name: Material name to generate; the texture name is
            ``f"{material_name}_tex"``.
        rgb1, rgb2, markrgb: Checker colours in ``[0, 1]``.
        texrepeat: Texture repeats across the plane.
        tex_width, tex_height: Procedural texture dimensions in pixels (> 0).
        reflectance, specular, shininess: Classic material parameters.

    Returns:
        Two XML elements (``<texture .../>`` and ``<material .../>``) meant
        for inclusion inside ``<asset>``.
    """
    material_name = _escape_name(material_name, "material_name")
    tex_name = f"{material_name}_tex"
    c1 = _check_color(rgb1, 3, "rgb1")
    c2 = _check_color(rgb2, 3, "rgb2")
    cm = _check_color(markrgb, 3, "markrgb")
    w, h = int(tex_width), int(tex_height)
    if w <= 0 or h <= 0:
        raise ValueError(f"texture dimensions must be positive, got {(w, h)!r}")
    tex = (
        "<texture "
        + _attrs(
            [
                ("name", tex_name),
                ("type", "2d"),
                ("builtin", "checker"),
                ("mark", "edge"),
                ("rgb1", _vec(c1)),
                ("rgb2", _vec(c2)),
                ("markrgb", _vec(cm)),
                ("width", w),
                ("height", h),
            ]
        )
        + "/>"
    )
    mat = material_xml(
        material_name,
        texture=tex_name,
        rgba=(1.0, 1.0, 1.0, 1.0),
        texrepeat=texrepeat,
        texuniform=True,
        reflectance=reflectance,
        specular=specular,
        shininess=shininess,
    )
    return f"{tex}\n{mat}"


def visual_xml(
    *,
    offwidth: int = 640,
    offheight: int = 480,
    offsamples: int = 4,
    shadowsize: int = 2048,
    headlight: HeadlightSpec | None = None,
    shadowclip: float = 1.0,
    shadowscale: float = 0.6,
    fog_rgba: Sequence[float] = (0.0, 0.0, 0.0, 1.0),
    fogstart: float = 3.0,
    fogend: float = 10.0,
    haze_rgba: Sequence[float] = (1.0, 1.0, 1.0, 1.0),
    haze_strength: float = 0.3,
    znear: float = 0.01,
    zfar: float = 50.0,
    numquads: int = 4,
    numslices: int = 28,
    numstacks: int = 16,
    azimuth: float | None = None,
    elevation: float | None = None,
    fovy: float | None = None,
) -> str:
    """Build a complete MJCF ``<visual>`` settings block.

    Args:
        offwidth, offheight: Offscreen framebuffer dimensions in pixels (> 0).
        offsamples: MSAA samples for offscreen rendering (>= 0; <= 1 off).
        shadowsize: Shadow-map resolution (> 0, typically power of two).
        headlight: Optional :class:`HeadlightSpec`; defaults to enabled
            ambient 0.1 / diffuse 0.4 / specular 0.5.
        shadowclip: Directional shadow extent multiplier (> 0).
        shadowscale: Spot shadow cone multiplier (0, 1] typically.
        fog_rgba: Linear fog RGBA in ``[0, 1]``.
        fogstart, fogend: Fog start/end as multiples of model extent.
        haze_rgba: Horizon haze RGBA in ``[0, 1]``.
        haze_strength: Haze coverage fraction in ``[0, 1]``.
        znear, zfar: Near/far clipping plane multipliers relative to model
            extent; ``znear > 0`` and ``zfar > znear``.
        numquads, numslices, numstacks: Primitive tessellation quality (> 0).
        azimuth, elevation: Optional initial free-camera angles in degrees.
        fovy: Optional free-camera vertical FOV in degrees.

    Returns:
        A ``<visual>...</visual>`` XML fragment for the top level of
        ``<mujoco>``.

    Raises:
        ValueError: Any parameter out of range or invalid colour.
    """
    ow, oh = int(offwidth), int(offheight)
    if ow <= 0 or oh <= 0:
        raise ValueError(f"offwidth/offheight must be positive, got {(ow, oh)!r}")
    samples = int(offsamples)
    if samples < 0:
        raise ValueError(f"offsamples must be >= 0, got {offsamples!r}")
    ss = int(shadowsize)
    if ss <= 0:
        raise ValueError(f"shadowsize must be > 0, got {shadowsize!r}")
    hl = headlight if headlight is not None else HeadlightSpec(
        active=True, ambient=(0.1, 0.1, 0.1), diffuse=(0.4, 0.4, 0.4), specular=(0.5, 0.5, 0.5)
    )
    if isinstance(hl.active, bool):
        active_token: Any = _bool(hl.active)
    elif str(hl.active).lower() == "auto":
        active_token = "auto"
    else:
        raise ValueError("HeadlightSpec.active must be bool or 'auto'")
    hl_ambient = _check_color(hl.ambient, 3, "headlight ambient")
    hl_diffuse = _check_color(hl.diffuse, 3, "headlight diffuse")
    hl_specular = _check_color(hl.specular, 3, "headlight specular")

    fog_col = _check_color(fog_rgba, 4, "fog_rgba")
    haze_col = _check_color(haze_rgba, 4, "haze_rgba")
    sc, ssc = float(shadowclip), float(shadowscale)
    if not math.isfinite(sc) or sc <= 0.0:
        raise ValueError(f"shadowclip must be finite and > 0, got {shadowclip!r}")
    if not math.isfinite(ssc) or ssc <= 0.0:
        raise ValueError(f"shadowscale must be finite and > 0, got {shadowscale!r}")
    fs, fe = float(fogstart), float(fogend)
    if not (math.isfinite(fs) and math.isfinite(fe)) or fs < 0.0 or fe <= fs:
        raise ValueError(f"fogstart/fogend must satisfy 0 <= fogstart < fogend, got {(fs, fe)!r}")
    hz = float(haze_strength)
    if not math.isfinite(hz) or hz < 0.0 or hz > 1.0:
        raise ValueError(f"haze_strength must be in [0, 1], got {haze_strength!r}")
    zn, zf = float(znear), float(zfar)
    if not (math.isfinite(zn) and math.isfinite(zf)) or zn <= 0.0 or zf <= zn:
        raise ValueError(f"znear/zfar must satisfy 0 < znear < zfar, got {(zn, zf)!r}")
    for label, value in (("numquads", numquads), ("numslices", numslices), ("numstacks", numstacks)):
        if int(value) <= 0:
            raise ValueError(f"{label} must be > 0, got {value!r}")

    global_pairs: list[tuple[str, Any]] = [
        ("offwidth", ow),
        ("offheight", oh),
    ]
    if azimuth is not None:
        global_pairs.append(("azimuth", _num(float(azimuth))))
    if elevation is not None:
        global_pairs.append(("elevation", _num(float(elevation))))
    if fovy is not None:
        fv = float(fovy)
        if not math.isfinite(fv) or fv <= 0.0 or fv >= 180.0:
            raise ValueError(f"fovy must be in (0, 180) degrees, got {fovy!r}")
        global_pairs.append(("fovy", _num(fv)))

    return "\n".join(
        [
            "<visual>",
            f"  <global {_attrs(global_pairs)}/>",
            "  <quality "
            + _attrs(
                [
                    ("shadowsize", ss),
                    ("offsamples", samples),
                    ("numslices", int(numslices)),
                    ("numstacks", int(numstacks)),
                    ("numquads", int(numquads)),
                ]
            )
            + "/>",
            "  <headlight "
            + _attrs(
                [
                    ("active", active_token),
                    ("ambient", _vec(hl_ambient)),
                    ("diffuse", _vec(hl_diffuse)),
                    ("specular", _vec(hl_specular)),
                ]
            )
            + "/>",
            "  <map "
            + _attrs(
                [
                    ("shadowclip", _num(sc)),
                    ("shadowscale", _num(ssc)),
                    ("fogstart", _num(fs)),
                    ("fogend", _num(fe)),
                    ("haze", _num(hz)),
                    ("znear", _num(zn)),
                    ("zfar", _num(zf)),
                ]
            )
            + "/>",
            "  <rgba "
            + _attrs(
                [
                    ("fog", _vec(fog_col)),
                    ("haze", _vec(haze_col)),
                ]
            )
            + "/>",
            "</visual>",
        ]
    )


@dataclass(frozen=True)
class RoomVisualBlock:
    """Decomposed room visual fragments returned by :func:`room_visual_fragments`.

    Attributes:
        condition: Lighting condition name.
        preset: Rendering preset name.
        visual: Complete ``<visual>`` block for the top level of ``<mujoco>``.
        asset: ``<texture>``/``<material>`` elements for an ``<asset>`` block.
        lights: ``<light>`` elements to place inside ``<worldbody>``.
    """

    condition: str
    preset: str
    visual: str
    asset: str
    lights: str

    @property
    def combined(self) -> str:
        """All fragments concatenated with placement comments."""
        return "\n".join(
            [
                "<!-- Place visual and asset content directly under mujoco; "
                "place light elements inside worldbody. -->",
                self.visual,
                "<asset>",
                self.asset,
                "</asset>",
                "<!-- Lights (place inside worldbody): -->",
                self.lights,
            ]
        )


def room_visual_fragments(
    condition: str | LightingCondition = "office_daylight",
    *,
    preset: str | RenderPreset = "balanced",
    center: Sequence[float] = (0.25, 0.0, 0.18),
    cast_shadows: bool | None = None,
    intensity_scale: float = 1.0,
    name_prefix: str = "room_",
    include_skybox: bool = True,
) -> RoomVisualBlock:
    """Build complete room ``<visual>``, asset and light fragments.

    The generated assets include a procedural gradient skybox, a checker
    ground texture/material named ``<prefix>ground`` (referenced by
    :func:`ground_xml`'s default material name only when prefix is empty;
    use the returned asset material name accordingly), a matte wall material
    and a faint emissive lamp material.  The skybox only affects the visible
    background in the classic renderer; it does not illuminate the scene.

    Args:
        condition: Lighting condition name/alias/object.
        preset: Rendering preset name or :class:`RenderPreset` controlling
            framebuffer size, MSAA, shadow settings and texture resolution
            guidance.
        center: Workspace/table centre in metres used by the light rig.
        cast_shadows: Optional override for the condition's shadow flags;
            defaults to the preset's ``shadow_enabled``.
        intensity_scale: Multiplier on light colours.
        name_prefix: Prefix for generated asset/material/light names.
        include_skybox: Emit a procedural gradient skybox texture.  Set
            False for compositions where an external skybox file (#HDRI as
            background only) is supplied.

    Returns:
        A :class:`RoomVisualBlock`.

    Raises:
        ValueError: Unknown condition/preset or invalid parameters.
    """
    cond = resolve_condition(condition)
    p = get_preset(preset) if isinstance(preset, str) else preset
    if not isinstance(p, RenderPreset):
        raise ValueError(f"preset must be a name or RenderPreset, got {type(preset).__name__}")
    _check_vec3(center, "center")
    if cast_shadows is None:
        cast_shadows = p.shadow_enabled
    prefix = _escape_name(name_prefix, "name_prefix") if name_prefix else ""
    if prefix and not prefix.replace("_", "").replace("-", "").isalnum():
        raise ValueError("name_prefix may only contain letters, digits, '_' and '-'")
    ground_mat_name = f"{prefix}ground"
    texture_name = f"{ground_mat_name}_tex"
    skybox_name = f"{prefix}skybox"

    visual = visual_xml(
        offwidth=p.offwidth,
        offheight=p.offheight,
        offsamples=p.offsamples,
        shadowsize=p.shadowsize,
        headlight=cond.headlight,
        shadowclip=p.shadowclip,
        shadowscale=p.shadowscale,
        fog_rgba=cond.fog_rgba,
        fogstart=cond.fogstart,
        fogend=cond.fogend,
        haze_rgba=cond.haze_rgba,
        haze_strength=cond.haze_strength,
        numquads=p.numquads,
        numslices=p.numslices,
        numstacks=p.numstacks,
        azimuth=135.0,
        elevation=-24.0,
    )

    asset_parts: list[str] = []
    if include_skybox:
        sky = (
            "<texture "
            + _attrs(
                [
                    ("name", skybox_name),
                    ("type", "skybox"),
                    ("builtin", "gradient"),
                    ("rgb1", _vec(cond.skybox_rgb1)),
                    ("rgb2", _vec(cond.skybox_rgb2)),
                    ("width", int(p.skybox_size)),
                    ("height", int(p.skybox_size) * 6),
                ]
            )
            + "/>"
        )
        asset_parts.append(sky)
    asset_parts.append(
        f"<!-- Material {ground_mat_name!r} is for ground_xml(..., material={ground_mat_name!r}). -->"
    )
    asset_parts.append(
        ground_asset_xml(
            ground_mat_name,
            rgb1=cond.ground.rgb1,
            rgb2=cond.ground.rgb2,
            markrgb=cond.ground.markrgb,
            texrepeat=cond.ground.texrepeat,
            tex_width=p.texture_size,
            tex_height=p.texture_size,
            reflectance=cond.ground.reflectance,
            specular=cond.ground.specular,
            shininess=cond.ground.shininess,
        )
    )
    asset_parts.append(
        material_xml(
            f"{prefix}wall",
            rgba=cond.wall_rgba,
            specular=0.15,
            shininess=0.2,
        )
    )
    asset_parts.append(
        material_xml(
            f"{prefix}lamp",
            rgba=(1.0, 0.86, 0.65, 1.0),
            emission=0.35,
            specular=0.2,
            shininess=0.3,
        )
    )
    asset = "\n".join(asset_parts)

    lights = lighting_rig_xml(
        cond,
        center=center,
        cast_shadows=bool(cast_shadows),
        intensity_scale=intensity_scale,
        name_prefix=prefix,
    )
    return RoomVisualBlock(
        condition=cond.name,
        preset=p.name,
        visual=visual,
        asset=asset,
        lights=lights,
    )


def room_visual_xml(
    condition: str | LightingCondition = "office_daylight",
    *,
    preset: str | RenderPreset = "balanced",
    center: Sequence[float] = (0.25, 0.0, 0.18),
    cast_shadows: bool | None = None,
    intensity_scale: float = 1.0,
    name_prefix: str = "room_",
    include_skybox: bool = True,
) -> str:
    """Return the combined room visual/asset/light XML string.

    Convenience wrapper around :func:`room_visual_fragments`; see its
    docstring for parameters and placement notes.  Use
    :func:`room_visual_fragments` when you need to inject the ``<visual>``,
    ``<asset>`` and lights into separate existing sections.
    """
    return room_visual_fragments(
        condition,
        preset=preset,
        center=center,
        cast_shadows=cast_shadows,
        intensity_scale=intensity_scale,
        name_prefix=name_prefix,
        include_skybox=include_skybox,
    ).combined


def demo_room_mjcf(
    condition: str | LightingCondition = "office_daylight",
    *,
    preset: str | RenderPreset = "balanced",
    width: int | None = None,
    height: int | None = None,
    center: Sequence[float] = (0.25, 0.0, 0.18),
) -> str:
    """Assemble a tiny self-contained MJCF scene using the room helpers.

    Intended for tests, documentation examples and the verification script.
    It contains a floor plane, a table-like box and a coloured cube; it is
    not a physics benchmark scene.

    Args:
        condition: Lighting condition name/alias/object.
        preset: Rendering preset name or object; controls ``<visual>``.
        width, height: Optional render-resolution override written into
            ``vis.global.offwidth/offheight`` (must be positive and at least
            the requested render size).
        center: Workspace centre used for the light rig and props.

    Returns:
        A complete ``<mujoco>...</mujoco>`` XML document string.

    Raises:
        ValueError: Invalid condition/preset/dimensions.
    """
    p = get_preset(preset) if isinstance(preset, str) else preset
    if not isinstance(p, RenderPreset):
        raise ValueError(f"preset must be a name or RenderPreset, got {type(preset).__name__}")
    cond = resolve_condition(condition)
    c = _check_vec3(center, "center")
    block = room_visual_fragments(
        cond,
        preset=p,
        center=c,
        name_prefix="room_",
    )
    visual = block.visual
    if width is not None or height is not None:
        ow = int(width if width is not None else p.offwidth)
        oh = int(height if height is not None else p.offheight)
        if ow <= 0 or oh <= 0:
            raise ValueError(f"width/height must be positive, got {(ow, oh)!r}")
        visual = visual_xml(
            offwidth=ow,
            offheight=oh,
            offsamples=p.offsamples,
            shadowsize=p.shadowsize,
            headlight=cond.headlight,
            shadowclip=p.shadowclip,
            shadowscale=p.shadowscale,
            fog_rgba=cond.fog_rgba,
            fogstart=cond.fogstart,
            fogend=cond.fogend,
            haze_rgba=cond.haze_rgba,
            haze_strength=cond.haze_strength,
            numquads=p.numquads,
            numslices=p.numslices,
            numstacks=p.numstacks,
            azimuth=135.0,
            elevation=-24.0,
        )
    table_x, table_y, table_z = c
    return "\n".join(
        [
            '<mujoco model="visual_fidelity_demo_room">',
            visual,
            "<asset>",
            block.asset,
            "</asset>",
            "<statistic center=\"%s\" extent=\"0.62\"/>" % _vec(c),
            "<worldbody>",
            block.lights,
            ground_xml("room_floor", half_size=(2.0, 2.0), material="room_ground"),
            f'<geom name="room_wall" type="box" pos="{_num(table_x - 0.9)} {_num(table_y)} {_num(table_z + 0.75)}" '
            f'size="0.02 1.2 0.75" material="room_wall"/>',
            f'<geom name="room_table" type="box" pos="{_vec(c)}" size="0.25 0.45 0.015" '
            'material="room_wall" friction="1.8 0.02 0.002"/>',
            f'<geom name="room_cube" type="box" pos="{_num(table_x)} {_num(table_y)} {_num(table_z + 0.06)}" '
            'size="0.025 0.025 0.025" rgba="0.92 0.30 0.10 1"/>',
            f'<camera name="room_overhead" mode="fixed" pos="{_num(table_x)} {_num(table_y - 0.55)} {_num(table_z + 0.50)}" '
            'xyaxes="1 0 0 0 0.674 0.739" fovy="50"/>',
            "</worldbody>",
            "</mujoco>",
        ]
    )


# ---------------------------------------------------------------------------
# Runtime application to MuJoCo models/renderers (lazy mujoco import)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RenderOptions:
    """Resolved runtime rendering options produced by :func:`apply_preset`.

    Attributes:
        preset_name: Name of the preset that was applied.
        width, height: Intended render resolution.
        offwidth, offheight: Offscreen framebuffer dimensions applied to
            ``model.vis.global``.
        max_geom: Recommended ``Renderer(max_geom=...)`` cap.
        geomgroup: Six-element ``MjvOption.geomgroup`` visibility tuple.
        scene_flags: Mapping of ``mjtRndFlag`` names to booleans.  Apply with
            :func:`apply_render_flags`.
        offsamples: Applied MSAA sample count.
        shadowsize: Applied shadow-map size.
        renderer_rebuild_required: Always True because the classic MuJoCo
            ``Renderer`` copies font/context/framebuffer/shadow/fog state from
            the model at construction time; recreate it after changing
            presets rather than mutating an existing renderer.
        condition: Optional lighting condition name used for headlight/fog.
    """

    preset_name: str
    width: int
    height: int
    offwidth: int
    offheight: int
    max_geom: int
    geomgroup: tuple[int, ...]
    scene_flags: dict[str, bool]
    offsamples: int
    shadowsize: int
    renderer_rebuild_required: bool = True
    condition: str | None = None


def apply_preset(
    model: Any,
    preset: str | RenderPreset,
    *,
    condition: str | LightingCondition | None = None,
    geomgroup: Sequence[int] | None = None,
) -> RenderOptions:
    """Apply visual/rendering preset fields to a compiled ``MjModel``.

    Mutates ``model.vis`` (global offscreen size, quality/MSAA/shadow map
    size, shadow clip/scale, headlight, fog/haze parameters) in place.  It
    does not change physics, collision, or scene geometry.  The classic
    ``mujoco.Renderer`` copies several of these values into its GL context at
    construction time, so call this **before** creating a new Renderer (or
    recreate the Renderer afterwards).  Scene flags are returned in
    :class:`RenderOptions`; apply them with :func:`apply_render_flags`.

    Args:
        model: An ``MjModel``-like object exposing a ``.vis`` struct
            (``vis.global_``, ``vis.quality``, ``vis.headlight``, ``vis.map``,
            ``vis.rgba``).
        preset: Preset name or :class:`RenderPreset`.
        condition: Optional lighting condition name/object whose headlight,
            fog and haze colours override the preset defaults for runtime
            visual settings (lights themselves live in the MJCF/model).
        geomgroup: Optional six-element geometry-group visibility override;
            defaults to the preset's ``geomgroup``.

    Returns:
        :class:`RenderOptions` describing what to pass to the renderer and
        which scene flags to set.

    Raises:
        TypeError: If ``model`` has no usable ``vis`` struct.
        ValueError: Invalid preset/condition/geomgroup or out-of-range vis
            fields.
    """
    if isinstance(preset, str):
        try:
            p = get_preset(preset)
        except KeyError as exc:
            raise ValueError(str(exc)) from None
    else:
        p = preset
    if not isinstance(p, RenderPreset):
        raise ValueError(f"preset must be a name or RenderPreset, got {type(preset).__name__}")
    if not hasattr(model, "vis") or model.vis is None:
        raise TypeError("apply_preset expects a compiled MuJoCo MjModel with a .vis struct")

    cond: LightingCondition | None = resolve_condition(condition) if condition is not None else None
    if geomgroup is None:
        groups = tuple(int(v) for v in p.geomgroup)
    else:
        groups = tuple(int(v) for v in geomgroup)
    if len(groups) != 6 or any(v not in (0, 1) for v in groups):
        raise ValueError(f"geomgroup must contain six 0/1 flags, got {groups!r}")

    vis = model.vis
    offw = max(int(p.offwidth), int(p.width))
    offh = max(int(p.offheight), int(p.height))
    try:
        vis.global_.offwidth = offw
        vis.global_.offheight = offh
        vis.quality.offsamples = int(p.offsamples)
        vis.quality.shadowsize = int(p.shadowsize)
        vis.quality.numquads = int(p.numquads)
        vis.quality.numslices = int(p.numslices)
        vis.quality.numstacks = int(p.numstacks)
        vis.map.shadowclip = float(p.shadowclip)
        vis.map.shadowscale = float(p.shadowscale)

        hl = cond.headlight if cond is not None else HeadlightSpec(
            active=p.headlight_active,
            ambient=p.headlight_ambient,
            diffuse=p.headlight_diffuse,
            specular=p.headlight_specular,
        )
        if isinstance(hl.active, bool):
            vis.headlight.active = 1 if hl.active else 0
        elif str(hl.active).lower() == "auto":
            vis.headlight.active = 2
        else:
            raise ValueError("HeadlightSpec.active must be bool or 'auto'")
        vis.headlight.ambient[:] = hl.ambient
        vis.headlight.diffuse[:] = hl.diffuse
        vis.headlight.specular[:] = hl.specular

        if cond is not None:
            vis.map.fogstart = float(cond.fogstart)
            vis.map.fogend = float(cond.fogend)
            vis.map.haze = float(cond.haze_strength)
            vis.rgba.fog[:] = cond.fog_rgba
            vis.rgba.haze[:] = cond.haze_rgba
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"could not apply rendering preset to model.vis: {exc}") from exc

    return RenderOptions(
        preset_name=p.name,
        width=int(p.width),
        height=int(p.height),
        offwidth=offw,
        offheight=offh,
        max_geom=int(p.max_geom),
        geomgroup=groups,
        scene_flags=dict(p.scene_flags),
        offsamples=int(p.offsamples),
        shadowsize=int(p.shadowsize),
        renderer_rebuild_required=True,
        condition=cond.name if cond is not None else None,
    )


def apply_render_flags(renderer: Any, options: RenderOptions | RenderPreset | str) -> None:
    """Apply scene render flags (``mjtRndFlag``) to a live ``mujoco.Renderer``.

    The Python ``Renderer.update_scene`` does not overwrite
    ``renderer.scene.flags``, so flags set here persist across frames until
    changed again.  Flags are taken from ``scene_flags`` on a
    :class:`RenderOptions`/:class:`RenderPreset`, or from a preset name.

    Args:
        renderer: A live ``mujoco.Renderer`` instance with ``.scene.flags``.
        options: :class:`RenderOptions`, :class:`RenderPreset`, or preset
            name.

    Side effects:
        Writes ``renderer.scene.flags[flag_enum]`` entries.

    Raises:
        ValueError: Unknown preset or unknown flag name.
    """
    import mujoco  # lazy: only needed for live renderer objects

    if isinstance(options, str):
        flags = dict(get_preset(options).scene_flags)
    elif isinstance(options, RenderPreset):
        flags = dict(options.scene_flags)
    elif isinstance(options, RenderOptions):
        flags = dict(options.scene_flags)
    else:
        raise ValueError(f"unsupported options object {type(options).__name__}")
    scene = getattr(renderer, "scene", None)
    if scene is None or not hasattr(scene, "flags"):
        raise TypeError("renderer must expose a .scene.flags array")
    for flag_name, enabled in flags.items():
        enum = getattr(mujoco.mjtRndFlag, flag_name, None)
        if enum is None:
            raise ValueError(f"Unknown mjtRndFlag {flag_name!r}")
        scene.flags[enum] = 1 if enabled else 0


def make_scene_option(options: RenderOptions | RenderPreset | str) -> Any:
    """Create an ``MjvOption`` with geometry groups from a preset/options.

    Args:
        options: :class:`RenderOptions`, :class:`RenderPreset`, or preset
            name.

    Returns:
        A new ``mujoco.MjvOption`` with ``geomgroup`` set.  All other flags
        keep MuJoCo defaults (diagnostic overlays mostly off).

    Raises:
        ValueError: Unknown preset or invalid geometry-group tuple.
    """
    import mujoco  # lazy: only needed for live MuJoCo objects

    if isinstance(options, str):
        groups = get_preset(options).geomgroup
    elif isinstance(options, RenderPreset):
        groups = options.geomgroup
    elif isinstance(options, RenderOptions):
        groups = options.geomgroup
    else:
        raise ValueError(f"unsupported options object {type(options).__name__}")
    groups = tuple(int(v) for v in groups)
    opt = mujoco.MjvOption()
    if len(groups) != len(opt.geomgroup) or any(v not in (0, 1) for v in groups):
        raise ValueError(f"geomgroup must contain six 0/1 flags, got {groups!r}")
    opt.geomgroup[:] = groups
    return opt


__all__ = [
    "PRESETS",
    "LIGHTING_CONDITIONS",
    "LIGHTING_ALIASES",
    "RenderPreset",
    "RenderOptions",
    "HeadlightSpec",
    "LightSpec",
    "GroundLook",
    "LightingCondition",
    "RoomVisualBlock",
    "presets",
    "get_preset",
    "lighting_conditions",
    "resolve_condition",
    "camera_xml",
    "light_xml",
    "lighting_rig_xml",
    "material_xml",
    "ground_xml",
    "ground_asset_xml",
    "visual_xml",
    "room_visual_fragments",
    "room_visual_xml",
    "demo_room_mjcf",
    "apply_preset",
    "apply_render_flags",
    "make_scene_option",
]
