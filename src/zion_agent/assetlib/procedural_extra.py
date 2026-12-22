"""Additional detailed procedural assets for the expanded task suite.

Covers the task families requested for the simulation-realistics upgrade:
power/charging (USB charger brick, compact USB hub, DC barrel panel/cable),
audio/data insertion (3.5 mm headphone plug, USB audio interface), NVMe USB
enclosure, flat phone, stackable cups, tabletop buttons, PCB + snap-fit case
base/lid, DIN rail/terminal blocks.

All geometry follows the library conventions (metres, Z-up, bottom-centre
origin, visual geoms group 1 with no collision/density, collision geoms
group 3, estimated mass/friction/inertia explicitly labelled).  These are
procedural reference-based approximations, not CAD.  Source/licence metadata
is CC0-1.0 project-generated; reference descriptions cite public connector
form factors (no third-party mesh data is copied).
"""

from __future__ import annotations

from typing import Any

from .procedural_assets import _spec, box, capsule, cyl


def _meta(spec: dict[str, Any], *, reference: str, tags_extra: list[str] | None = None) -> dict[str, Any]:
    spec.setdefault("tags", [])
    if tags_extra:
        spec["tags"] = list(dict.fromkeys(spec["tags"] + tags_extra))
    spec["source"] = "procedural_primitive"
    spec["source_url"] = None
    spec["author"] = "Zion Agent procedural generator"
    spec["license"] = "CC0-1.0 (project-generated, no third-party mesh data)"
    spec["attribution"] = f"Zion Agent procedural reference model; form-factor reference: {reference}"
    return spec


def build_extra_specs() -> list[dict[str, Any]]:
    """Return newly added procedural object specs (in insertion order)."""
    specs: list[dict[str, Any]] = []

    # ---------------- Power & charging ----------------
    specs.append(
        _meta(
            _spec(
                "usb_charger_brick",
                "USB wall charger brick (USB-A + USB-C)",
                "Compact 20 W USB charger brick with folded prongs, separate USB-A and USB-C receptacles, contacts and LED.",
                "electronics",
                ["usb", "charger", "adapter", "power", "ports", "small"],
                [
                    box("housing", (0.052, 0.048, 0.026), (0, 0, 0.013), "plastic_white"),
                    box("housing_seam", (0.0525, 0.0485, 0.0012), (0, 0, 0.017), "plastic_light_grey", collision=False),
                    box(
                        "front_face", (0.050, 0.003, 0.024), (0, -0.0245, 0.013), "plastic_light_grey", collision=False
                    ),
                    # USB-A receptacle (left)
                    box("usb_a_bezel", (0.016, 0.002, 0.009), (-0.013, -0.0262, 0.014), "metal_steel", collision=False),
                    box(
                        "usb_a_cavity", (0.0135, 0.0016, 0.0065), (-0.013, -0.0272, 0.014), "port_dark", collision=False
                    ),
                    box(
                        "usb_a_tongue",
                        (0.0115, 0.0012, 0.0022),
                        (-0.013, -0.0276, 0.0152),
                        "plastic_white",
                        collision=False,
                    ),
                    box(
                        "usb_a_pins", (0.0100, 0.0010, 0.0010), (-0.013, -0.0280, 0.0152), "port_gold", collision=False
                    ),
                    # USB-C receptacle (right): oval stadium shell + central tongue
                    box("usb_c_bezel", (0.011, 0.002, 0.005), (0.010, -0.0262, 0.013), "metal_steel", collision=False),
                    box("usb_c_cavity", (0.009, 0.0016, 0.0032), (0.010, -0.0272, 0.013), "port_dark", collision=False),
                    box(
                        "usb_c_tongue",
                        (0.0075, 0.0012, 0.0011),
                        (0.010, -0.0276, 0.013),
                        "plastic_white",
                        collision=False,
                    ),
                    box("usb_c_pins", (0.0060, 0.0010, 0.0007), (0.010, -0.0280, 0.0136), "port_gold", collision=False),
                    # status LED and printed rating label
                    box(
                        "led_bezel",
                        (0.005, 0.0012, 0.003),
                        (0.016, -0.0260, 0.021),
                        "plastic_dark_grey",
                        collision=False,
                    ),
                    box("led", (0.003, 0.0014, 0.0018), (0.016, -0.0268, 0.021), "emissive_green", collision=False),
                    box("label", (0.020, 0.001, 0.005), (-0.005, -0.0255, 0.004), "label_white", collision=False),
                    cyl(
                        "rating_mark", 0.0022, 0.0010, (-0.018, -0.0252, 0.021), "label_blue", axis="y", collision=False
                    ),
                    # foldable prongs on rear (+Y) side, retracted lines + hinge barrels
                    box("prong_plate", (0.034, 0.002, 0.020), (0, 0.025, 0.013), "metal_steel", collision=False),
                    box("prong_slot_a", (0.0016, 0.0012, 0.015), (-0.006, 0.0262, 0.013), "port_dark", collision=False),
                    box("prong_slot_b", (0.0016, 0.0012, 0.015), (0.006, 0.0262, 0.013), "port_dark", collision=False),
                    cyl("prong_hinge", 0.0022, 0.030, (0, 0.0258, 0.003), "metal_steel", axis="x", collision=False),
                    # subtle corner ribs (molded housing wear lines)
                    box(
                        "grip_rib_a",
                        (0.0012, 0.038, 0.0012),
                        (-0.0245, 0, 0.006),
                        "plastic_light_grey",
                        collision=False,
                    ),
                    box(
                        "grip_rib_b", (0.0012, 0.038, 0.0012), (0.0245, 0, 0.006), "plastic_light_grey", collision=False
                    ),
                ],
                mass_kg=0.085,
                friction=0.62,
                category="electronics",
                material="plastic_white",
                notes="Procedural USB charger reference model (estimated dimensions/mass); supports USB-A/C cable-insertion tasks.",
            ),
            reference="USB Type-A / Type-C receptacle dimensions (USB-IF public specifications)",
        )
    )

    specs.append(
        _meta(
            _spec(
                "usb_hub_tight_4port",
                "Compact 4-port USB hub (tight port spacing)",
                "Palm-sized USB hub with four closely spaced USB-A ports, USB-C upstream port, LEDs, switch and rubber base.",
                "electronics",
                ["usb", "hub", "ports", "small", "electronics", "tight"],
                [
                    box("body", (0.094, 0.036, 0.012), (0, 0, 0.007), "metal_anodized"),
                    box("top_plate", (0.092, 0.034, 0.0012), (0, 0, 0.0136), "plastic_dark_grey", collision=False),
                    box("label", (0.038, 0.018, 0.0008), (0, 0, 0.0144), "label_white", collision=False),
                    box("rubber_base", (0.090, 0.032, 0.002), (0, 0, 0.001), "rubber_black", collision=False),
                    # upstream USB-C on left end
                    box("upstream_bezel", (0.002, 0.011, 0.005), (-0.048, 0, 0.007), "metal_steel", collision=False),
                    box("upstream_cavity", (0.0016, 0.009, 0.0032), (-0.0492, 0, 0.007), "port_dark", collision=False),
                    box(
                        "upstream_tongue",
                        (0.0012, 0.0075, 0.0011),
                        (-0.0498, 0, 0.007),
                        "plastic_white",
                        collision=False,
                    ),
                    box(
                        "upstream_led", (0.002, 0.003, 0.002), (-0.0485, 0.011, 0.008), "emissive_blue", collision=False
                    ),
                    # power switch
                    box(
                        "switch_bezel", (0.008, 0.006, 0.0015), (0.038, 0.008, 0.0142), "plastic_black", collision=False
                    ),
                    box("switch", (0.005, 0.003, 0.0025), (0.038, 0.008, 0.0150), "emissive_green", collision=False),
                ]
                + [
                    p
                    for i in range(4)
                    for p in (
                        box(
                            f"port_bezel_{i}",
                            (0.0118, 0.0016, 0.0072),
                            (-0.0315 + i * 0.0172, -0.0185, 0.007),
                            "metal_steel",
                            collision=False,
                        ),
                        box(
                            f"port_cavity_{i}",
                            (0.0098, 0.0014, 0.0052),
                            (-0.0315 + i * 0.0172, -0.0194, 0.007),
                            "port_dark",
                            collision=False,
                        ),
                        box(
                            f"port_tongue_{i}",
                            (0.0082, 0.0010, 0.0018),
                            (-0.0315 + i * 0.0172, -0.0198, 0.0082),
                            "plastic_white",
                            collision=False,
                        ),
                        box(
                            f"port_pins_{i}",
                            (0.0070, 0.0008, 0.0009),
                            (-0.0315 + i * 0.0172, -0.0201, 0.0082),
                            "port_gold",
                            collision=False,
                        ),
                        box(
                            f"port_led_{i}",
                            (0.0022, 0.001, 0.0012),
                            (-0.0315 + i * 0.0172, -0.0188, 0.0115),
                            "emissive_green",
                            collision=False,
                        ),
                    )
                ],
                mass_kg=0.055,
                friction=0.58,
                category="electronics",
                material="metal_anodized",
                notes="Close-spaced 17.2 mm USB-A port pitch for tight adjacent-port insertion tasks (estimated).",
            ),
            reference="USB Type-A receptacle/hub layout (USB-IF public specifications)",
        )
    )

    # ---------------- USB-C / NVMe enclosure ----------------
    specs.append(
        _meta(
            _spec(
                "nvme_usb_enclosure",
                "NVMe USB-C enclosure (M.2 SSD)",
                "Aluminium M.2 NVMe-to-USB-C enclosure with ribbed shell, USB-C port, status LED, screw and orientation markings.",
                "computer_hardware",
                ["nvme", "ssd", "enclosure", "usb-c", "storage", "electronics", "orientation"],
                [
                    box("lower_shell", (0.112, 0.040, 0.006), (0, 0, 0.003), "metal_anodized"),
                    box("upper_shell", (0.112, 0.040, 0.0055), (0, 0, 0.0115), "metal_steel"),
                    box("seam_gasket", (0.113, 0.0405, 0.0012), (0, 0, 0.0068), "rubber_black", collision=False),
                    box("label", (0.064, 0.026, 0.0008), (-0.004, 0, 0.0148), "label_white", collision=False),
                    box("label_stripe", (0.050, 0.006, 0.0009), (-0.004, 0.006, 0.0150), "label_blue", collision=False),
                    # orientation arrow + top/bottom marking (rotation-sensitive cues)
                    box("arrow_shaft", (0.018, 0.0022, 0.0009), (0.034, -0.004, 0.0151), "port_dark", collision=False),
                    box(
                        "arrow_head_a",
                        (0.004, 0.0015, 0.0009),
                        (0.041, 0.0005, 0.0151),
                        "port_dark",
                        collision=False,
                        yaw_deg=35,
                    ),
                    box(
                        "arrow_head_b",
                        (0.004, 0.0015, 0.0009),
                        (0.041, -0.0085, 0.0151),
                        "port_dark",
                        collision=False,
                        yaw_deg=-35,
                    ),
                    # USB-C receptacle on -X end
                    box("usb_c_bezel", (0.0018, 0.011, 0.005), (-0.0562, 0, 0.009), "metal_steel", collision=False),
                    box("usb_c_cavity", (0.0014, 0.009, 0.0032), (-0.0572, 0, 0.009), "port_dark", collision=False),
                    box(
                        "usb_c_tongue", (0.0011, 0.0075, 0.0011), (-0.0577, 0, 0.009), "plastic_white", collision=False
                    ),
                    box("usb_c_pins", (0.0008, 0.006, 0.0007), (-0.0580, 0, 0.0095), "port_gold", collision=False),
                    # status LED + end screw + M.2 outline ribs
                    box("led", (0.002, 0.002, 0.0012), (-0.047, 0.012, 0.0151), "emissive_green", collision=False),
                    cyl("end_screw", 0.0028, 0.0012, (0.0535, 0, 0.015), "metal_steel", collision=False),
                    box("end_screw_slot", (0.0038, 0.0008, 0.0005), (0.0535, 0, 0.0158), "port_dark", collision=False),
                    box("m2_outline", (0.070, 0.020, 0.0005), (-0.004, 0, 0.0146), "port_dark", collision=False),
                ]
                + [
                    box(
                        f"rib_{i}",
                        (0.080, 0.0012, 0.0022),
                        (0, -0.016 + i * 0.008, 0.002),
                        "metal_dark",
                        collision=False,
                    )
                    for i in range(5)
                ],
                mass_kg=0.070,
                friction=0.58,
                category="computer_hardware",
                material="metal_anodized",
                notes="NVMe USB-C enclosure with asymmetric markings/arrow for orientation-sensitive insertion tasks (estimated).",
            ),
            reference="M.2 2230/2242 NVMe enclosure and USB Type-C form factors (public specs)",
        )
    )

    specs.append(
        _meta(
            _spec(
                "nvme_ssd_module",
                "M.2 NVMe SSD module (2280)",
                "M.2 NVMe SSD with green PCB, controller/NAND packages, label, gold NVMe edge connector and semicircular mounting notch.",
                "computer_hardware",
                ["nvme", "ssd", "m2", "module", "electronics", "thin"],
                [
                    box("pcb", (0.080, 0.022, 0.0016), (0, 0, 0.0008), "pcb_soldermask"),
                    box("controller", (0.010, 0.012, 0.0018), (-0.012, 0, 0.0025), "plastic_black", collision=False),
                    box("nand_a", (0.016, 0.014, 0.0020), (0.008, 0, 0.0026), "plastic_black", collision=False),
                    box("nand_b", (0.016, 0.014, 0.0020), (0.030, 0, 0.0026), "plastic_black", collision=False),
                    box("label", (0.024, 0.012, 0.0006), (0.019, 0, 0.0041), "label_white", collision=False),
                    box("edge_connector", (0.0016, 0.018, 0.0022), (-0.0408, 0, 0.0011), "port_gold", collision=False),
                    box("edge_notch", (0.003, 0.003, 0.0024), (-0.0408, 0.002, 0.0012), "port_dark", collision=False),
                    cyl("mount_half_hole", 0.0026, 0.0018, (0.0388, 0, 0.0009), "port_dark", collision=False),
                    cyl("mount_ring", 0.0042, 0.0016, (0.0388, 0, 0.0008), "port_gold", collision=False),
                ]
                + [
                    box(
                        f"edge_pin_{i}",
                        (0.0010, 0.0008, 0.0022),
                        (-0.0375 + i * 0.0012, -0.009, 0.0011),
                        "port_gold",
                        collision=False,
                    )
                    for i in range(6)
                ]
                + [
                    box(
                        f"edge_pin_b_{i}",
                        (0.0010, 0.0008, 0.0022),
                        (-0.0375 + i * 0.0012, 0.006, 0.0011),
                        "port_gold",
                        collision=False,
                    )
                    for i in range(4)
                ],
                mass_kg=0.008,
                friction=0.5,
                category="computer_hardware",
                material="pcb_soldermask",
                notes="M.2 2280 NVMe module asset for enclosure/case assembly tasks (estimated).",
            ),
            reference="M.2 2280 mechanical form factor (PCI-SIG public spec)",
        )
    )

    # ---------------- Audio ----------------
    specs.append(
        _meta(
            _spec(
                "headphone_plug_35mm",
                "3.5 mm TRS headphone plug with cable",
                "Gold 3.5 mm TRS audio plug with insulator rings, molded strain relief and short cable.",
                "electronics",
                ["audio", "3.5mm", "jack", "plug", "connector", "thin", "small"],
                [
                    cyl("tip", 0.00175, 0.0040, (-0.0100, 0, 0.0035), "port_gold", axis="x"),
                    cyl(
                        "ring_insulator_a",
                        0.00172,
                        0.0010,
                        (-0.0068, 0, 0.0035),
                        "plastic_black",
                        axis="x",
                        collision=False,
                    ),
                    cyl("ring", 0.00175, 0.0050, (-0.0037, 0, 0.0035), "port_gold", axis="x"),
                    cyl(
                        "sleeve_insulator",
                        0.00172,
                        0.0010,
                        (-0.0007, 0, 0.0035),
                        "plastic_black",
                        axis="x",
                        collision=False,
                    ),
                    cyl("sleeve", 0.00180, 0.0060, (0.0023, 0, 0.0035), "metal_steel", axis="x"),
                    cyl("barrel_collar", 0.0038, 0.0080, (0.0088, 0, 0.0038), "metal_aluminium", axis="x"),
                    cyl("boot_rib_a", 0.0034, 0.0030, (0.0142, 0, 0.0038), "rubber_black", axis="x", collision=False),
                    cyl("boot_rib_b", 0.0030, 0.0030, (0.0180, 0, 0.0038), "rubber_black", axis="x", collision=False),
                    cyl("boot_rib_c", 0.0027, 0.0040, (0.0220, 0, 0.0038), "rubber_black", axis="x", collision=False),
                    capsule(
                        "cable_a", 0.0021, 0.050, (0.050, 0.004, 0.0035), "rubber_black", axis="x", collision=False
                    ),
                    capsule(
                        "cable_b", 0.0021, 0.050, (0.095, 0.022, 0.0035), "rubber_black", axis="x", collision=False
                    ),
                    box("grip_band", (0.0012, 0.0068, 0.0068), (0.0100, 0, 0.0038), "metal_dark", collision=False),
                ],
                mass_kg=0.020,
                friction=0.55,
                category="cables",
                material="metal_steel",
                notes="3.5mm TRS plug/cable assembly; insertion force/detent modelled by contact compliance (estimated).",
            ),
            reference="3.5 mm TRS (Tip-Ring-Sleeve) audio connector dimensions (public standard)",
        )
    )

    specs.append(
        _meta(
            _spec(
                "audio_interface_usb",
                "Compact USB audio interface (3.5 mm jack)",
                "Portable audio interface box with 3.5 mm headphone jack, volume knob, USB-C port, LED and label.",
                "electronics",
                ["audio", "jack", "3.5mm", "interface", "dac", "usb", "electronics", "ports"],
                [
                    box("housing", (0.058, 0.046, 0.018), (0, 0, 0.009), "metal_anodized"),
                    box("top_plate", (0.057, 0.045, 0.0012), (0, 0, 0.0186), "plastic_dark_grey", collision=False),
                    box("label", (0.026, 0.016, 0.0007), (-0.010, 0.008, 0.0194), "label_white", collision=False),
                    # 3.5mm jack on -Y face (dark bore + brass ring)
                    box("jack_bezel", (0.010, 0.0018, 0.010), (0.016, -0.0235, 0.010), "metal_steel", collision=False),
                    cyl("jack_bore", 0.0035, 0.0035, (0.016, -0.0240, 0.010), "port_dark", axis="y", collision=False),
                    cyl("jack_ring", 0.0046, 0.0018, (0.016, -0.0246, 0.010), "metal_brass", axis="y", collision=False),
                    # volume knob
                    cyl("knob_base", 0.0085, 0.0020, (-0.014, -0.004, 0.0200), "plastic_dark_grey", collision=False),
                    cyl("knob", 0.0065, 0.0060, (-0.014, -0.004, 0.0240), "metal_aluminium", collision=False),
                    box(
                        "knob_mark", (0.0012, 0.0050, 0.0010), (-0.014, -0.001, 0.0272), "label_white", collision=False
                    ),
                    # USB-C upstream on +X face
                    box("usb_c_bezel", (0.0018, 0.011, 0.005), (0.0292, 0, 0.009), "metal_steel", collision=False),
                    box("usb_c_cavity", (0.0014, 0.009, 0.0032), (0.0302, 0, 0.009), "port_dark", collision=False),
                    box("usb_c_tongue", (0.0011, 0.0075, 0.0011), (0.0307, 0, 0.009), "plastic_white", collision=False),
                    box("led", (0.003, 0.002, 0.0012), (0.020, 0.014, 0.0192), "emissive_blue", collision=False),
                    box(
                        "rubber_foot_a",
                        (0.008, 0.008, 0.0015),
                        (-0.022, -0.016, 0.0008),
                        "rubber_black",
                        collision=False,
                    ),
                    box(
                        "rubber_foot_b",
                        (0.008, 0.008, 0.0015),
                        (0.022, -0.016, 0.0008),
                        "rubber_black",
                        collision=False,
                    ),
                    box(
                        "rubber_foot_c",
                        (0.008, 0.008, 0.0015),
                        (-0.022, 0.016, 0.0008),
                        "rubber_black",
                        collision=False,
                    ),
                    box(
                        "rubber_foot_d", (0.008, 0.008, 0.0015), (0.022, 0.016, 0.0008), "rubber_black", collision=False
                    ),
                ],
                mass_kg=0.095,
                friction=0.6,
                category="electronics",
                material="metal_anodized",
                notes="USB audio interface fixture with recessed 3.5mm jack for headphone plug insertion tasks (estimated).",
            ),
            reference="3.5 mm jack / USB audio interface form factors (public specifications)",
        )
    )

    # ---------------- Phone / cups / buttons ----------------
    specs.append(
        _meta(
            _spec(
                "smartphone_flat",
                "Smartphone (flat, screen up)",
                "Thin aluminium-framed smartphone with dark glass screen, camera bump, side buttons, USB-C port and speaker grilles.",
                "electronics",
                ["phone", "smartphone", "flat", "thin", "glass", "electronics", "fragile"],
                [
                    box("body", (0.150, 0.072, 0.0078), (0, 0, 0.0039), "metal_aluminium"),
                    box("glass_front", (0.147, 0.069, 0.0014), (0, 0, 0.0084), "screen_glass", collision=False),
                    box("screen_border", (0.141, 0.063, 0.0005), (0, 0, 0.0092), "plastic_black", collision=False),
                    box("screen_display", (0.132, 0.058, 0.0004), (0, 0, 0.00935), "screen_glass", collision=False),
                    box("rear_glass", (0.147, 0.069, 0.0008), (0, 0, 0.0005), "metal_anodized", collision=False),
                    # camera island + lenses at top-left
                    box(
                        "camera_island",
                        (0.022, 0.032, 0.0018),
                        (-0.056, 0.014, 0.0096),
                        "metal_anodized",
                        collision=False,
                    ),
                    cyl("lens_a", 0.0048, 0.0016, (-0.058, 0.022, 0.0104), "screen_glass", collision=False),
                    cyl("lens_b", 0.0048, 0.0016, (-0.058, 0.011, 0.0104), "screen_glass", collision=False),
                    cyl("lens_ring_a", 0.0058, 0.0012, (-0.058, 0.022, 0.0100), "metal_steel", collision=False),
                    cyl("lens_ring_b", 0.0058, 0.0012, (-0.058, 0.011, 0.0100), "metal_steel", collision=False),
                    box(
                        "side_button_power",
                        (0.015, 0.0016, 0.0034),
                        (0.018, 0.0365, 0.0040),
                        "metal_steel",
                        collision=False,
                    ),
                    box(
                        "side_button_vol",
                        (0.024, 0.0016, 0.0034),
                        (-0.008, 0.0365, 0.0040),
                        "metal_steel",
                        collision=False,
                    ),
                    # bottom edge USB-C and speaker/mic holes
                    box("usb_c_bezel", (0.009, 0.0016, 0.003), (0.0, -0.0362, 0.004), "metal_steel", collision=False),
                    box("usb_c_cavity", (0.0075, 0.0014, 0.0022), (0.0, -0.0370, 0.004), "port_dark", collision=False),
                    box(
                        "usb_c_tongue",
                        (0.0062, 0.0010, 0.0008),
                        (0.0, -0.0374, 0.004),
                        "plastic_white",
                        collision=False,
                    ),
                ]
                + [
                    cyl(
                        f"speaker_hole_{i}",
                        0.0011,
                        0.0010,
                        (0.020 + i * 0.004, -0.0362, 0.004),
                        "port_dark",
                        axis="y",
                        collision=False,
                    )
                    for i in range(5)
                ]
                + [
                    box(
                        f"antenna_band_{i}_{s}",
                        (0.0012, 0.0725, 0.008),
                        (-0.070 + i * 0.140, 0, 0.0039),
                        "plastic_dark_grey",
                        collision=False,
                    )
                    for i in range(2)
                    for s in (0,)
                ],
                mass_kg=0.185,
                friction=0.55,
                category="electronics",
                material="metal_aluminium",
                notes="Flat smartphone with low-profile edge (7.8 mm); glass/screen has low force limit for damage telemetry (estimated).",
            ),
            reference="Contemporary smartphone envelope (public form-factor dimensions, no vendor geometry)",
        )
    )

    def cup(aid: str, colour: str, mat: str) -> dict[str, Any]:
        # Tapered stackable cup with hollow visual rim and base ring.
        r_bot, r_top, h = 0.026, 0.038, 0.088
        return _meta(
            _spec(
                aid,
                f"Stackable cup ({colour})",
                "Tapered reusable stacking cup with rolled rim, recessed base and stacking lip.",
                "household",
                ["cup", "stacking", "container", "round", "dishware"],
                [
                    cyl("body_lower", r_bot + 0.003, h * 0.55, (0, 0, h * 0.275), mat),
                    cyl("body_upper", (r_bot + r_top) / 2 + 0.001, h * 0.50, (0, 0, h * 0.72), mat),
                    cyl("base_recess", r_bot * 0.78, 0.004, (0, 0, 0.002), mat, collision=False),
                    cyl("stacking_lip", r_top + 0.003, 0.005, (0, 0, h - 0.003), mat, collision=False),
                    cyl("rim_roll", r_top + 0.004, 0.0035, (0, 0, h + 0.001), mat, collision=False),
                    cyl("inner_dark", r_top - 0.004, 0.0015, (0, 0, h - 0.001), "port_dark", collision=False),
                    cyl(
                        "label_band",
                        (r_bot + r_top) / 2 + 0.0012,
                        0.026,
                        (0, 0, h * 0.48),
                        "label_white",
                        collision=False,
                    ),
                ],
                mass_kg=0.045,
                friction=0.62,
                category="household",
                material=mat,
                notes="Stackable cup with tapered wall/stacking lip for cup stacking tasks (estimated geometry/mass).",
            ),
            reference="Reusable tapered stacking cup form factor (engineering estimate)",
        )

    specs.append(cup("stacking_cup_blue", "blue", "hdpe_blue"))
    specs.append(cup("stacking_cup_red", "red", "hdpe_red"))
    specs.append(cup("stacking_cup_yellow", "yellow", "hdpe_yellow"))
    specs.append(cup("stacking_cup_white", "white", "hdpe_white"))

    specs.append(
        _meta(
            _spec(
                "tactile_button_flat",
                "Flat tactile tabletop button",
                "Low-profile metal-dome tactile button module with LED ring, housing, flexible membrane and contact pads.",
                "electronics",
                ["button", "tactile", "flat", "input", "electrical", "small"],
                [
                    box("housing", (0.036, 0.036, 0.007), (0, 0, 0.0035), "plastic_dark_grey"),
                    box("housing_flange", (0.040, 0.040, 0.002), (0, 0, 0.0012), "metal_steel", collision=False),
                    cyl("bezel_ring", 0.0135, 0.0020, (0, 0, 0.0078), "metal_steel", collision=False),
                    cyl("led_ring", 0.0112, 0.0014, (0, 0, 0.0084), "emissive_green", collision=False),
                    cyl("button_cap", 0.0092, 0.0030, (0, 0, 0.0094), "plastic_black"),
                    cyl("button_top", 0.0082, 0.0012, (0, 0, 0.0112), "plastic_light_grey", collision=False),
                    box("label", (0.018, 0.006, 0.0006), (0, -0.015, 0.0072), "label_white", collision=False),
                ]
                + [
                    cyl(
                        f"solder_pad_{i}",
                        0.0022,
                        0.0012,
                        (sx * 0.013, sy * 0.013, 0.0008),
                        "port_gold",
                        collision=False,
                    )
                    for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1)))
                ],
                mass_kg=0.020,
                friction=0.62,
                category="electronics",
                material="plastic_dark_grey",
                notes="Flat tactile button with short travel; press force ~2-4 N engineering estimate.",
            ),
            reference="Tactile push-button / illuminated ring button form factors",
        )
    )

    specs.append(
        _meta(
            _spec(
                "table_button_box",
                "Raised tabletop push-button box",
                "Raised industrial push-button enclosure with guarded collar, red/green actuator cap, terminal block and mounting screws.",
                "electronics",
                ["button", "push", "box", "input", "electrical", "raised"],
                [
                    box("base", (0.070, 0.060, 0.030), (0, 0, 0.015), "plastic_light_grey"),
                    box("lid", (0.066, 0.056, 0.006), (0, 0, 0.033), "plastic_dark_grey", collision=False),
                    cyl("collar_base", 0.022, 0.006, (0, 0, 0.038), "metal_steel", collision=False),
                    cyl("collar_wall", 0.020, 0.010, (0, 0, 0.044), "metal_aluminium", collision=False),
                    cyl("collar_inner", 0.016, 0.012, (0, 0, 0.044), "port_dark", collision=False),
                    cyl("stem", 0.008, 0.014, (0, 0, 0.050), "metal_steel", collision=False),
                    cyl("cap", 0.0145, 0.010, (0, 0, 0.056), "plastic_green"),
                    cyl("cap_top", 0.0125, 0.002, (0, 0, 0.062), "plastic_green", collision=False),
                ]
                + [
                    cyl(
                        f"terminal_{i}",
                        0.0042,
                        0.008,
                        (-0.020 + i * 0.020, -0.032, 0.012),
                        "metal_brass",
                        axis="y",
                        collision=False,
                    )
                    for i in range(3)
                ]
                + [
                    cyl(
                        f"mount_screw_{i}",
                        0.0028,
                        0.002,
                        (sx * 0.027, sy * 0.021, 0.037),
                        "metal_steel",
                        collision=False,
                    )
                    for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1)))
                ],
                mass_kg=0.16,
                friction=0.62,
                category="electronics",
                material="plastic_light_grey",
                notes="Raised push-button box with ~2.5 mm plunger travel; press force ~5-10 N estimate.",
            ),
            reference="Industrial 22 mm push-button enclosure form factor",
        )
    )

    # ---------------- PCB and snap-fit case ----------------
    pcb_prims = [
        box("pcb", (0.086, 0.060, 0.0016), (0, 0, 0.0008), "pcb_soldermask"),
        box("mcu", (0.014, 0.014, 0.0018), (-0.004, 0.004, 0.0025), "plastic_black", collision=False),
        box("mcu_pin_a", (0.0008, 0.012, 0.0008), (-0.0115, 0.004, 0.0020), "port_gold", collision=False),
        box("mcu_pin_b", (0.0008, 0.012, 0.0008), (0.0035, 0.004, 0.0020), "port_gold", collision=False),
        box("regulator", (0.008, 0.006, 0.0016), (0.020, -0.012, 0.0024), "plastic_black", collision=False),
        box("header", (0.024, 0.006, 0.006), (0.018, 0.024, 0.0038), "plastic_black", collision=False),
        box("usb_c_bezel", (0.009, 0.0018, 0.0032), (-0.044, 0, 0.0022), "metal_steel", collision=False),
        box("usb_c_cavity", (0.0078, 0.0014, 0.0022), (-0.0450, 0, 0.0022), "port_dark", collision=False),
        box("label", (0.034, 0.020, 0.0005), (0.004, -0.008, 0.0036), "label_white", collision=False),
        box("silkscreen_a", (0.028, 0.0012, 0.0004), (-0.020, -0.022, 0.0018), "label_white", collision=False),
        box("silkscreen_b", (0.040, 0.0010, 0.0004), (-0.008, 0.018, 0.0018), "label_white", collision=False),
    ] + [
        cyl(f"mount_hole_{i}", 0.0032, 0.0020, (sx * 0.037, sy * 0.023, 0.0010), "port_dark", collision=False)
        for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1)))
    ]
    pcb_prims += [
        cyl(f"mount_ring_{i}", 0.0048, 0.0018, (sx * 0.037, sy * 0.023, 0.0009), "solder_silver", collision=False)
        for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1)))
    ]
    pcb_prims += [
        cyl(f"cap_{i}", 0.0028, 0.006, (0.028 + i * 0.007, 0.006, 0.0038), "ceramic_cap", collision=False)
        for i in range(2)
    ]
    pcb_prims += [
        box(
            f"smd_r_{i}",
            (0.0032, 0.0016, 0.0008),
            (-0.026 + i * 0.006, -0.004, 0.0020),
            "plastic_black",
            collision=False,
        )
        for i in range(4)
    ]
    pcb_prims += [
        box(
            f"header_pin_{i}", (0.0010, 0.0010, 0.005), (0.008 + i * 0.003, 0.024, 0.0052), "port_gold", collision=False
        )
        for i in range(8)
    ]
    specs.append(
        _meta(
            _spec(
                "pcb_board_small",
                "Small PCB assembly board",
                "Detailed PCB with MCU, regulator, pin header, USB-C port, capacitors, silkscreen, solder pads and four mounting holes.",
                "computer_hardware",
                ["pcb", "board", "electronics", "component", "precision", "mounting"],
                pcb_prims,
                mass_kg=0.028,
                friction=0.55,
                category="computer_hardware",
                material="pcb_soldermask",
                notes="Reference PCB assembly with mounting holes for board-into-case insertion tasks (estimated).",
            ),
            reference="Generic PCB assembly / mounting hole pattern (engineering estimate)",
        )
    )

    specs.append(
        _meta(
            _spec(
                "pcb_enclosure_base",
                "PCB enclosure base (open, mounting posts)",
                "Open injection-molded enclosure base with four mounting posts, PCB guides, cable cut-outs and internal snap-fit catches.",
                "computer_hardware",
                ["case", "enclosure", "base", "pcb", "snap-fit", "fixture", "electronics"],
                [
                    box("floor", (0.126, 0.096, 0.004), (0, 0, 0.002), "plastic_dark_grey"),
                    box("wall_left", (0.004, 0.096, 0.030), (-0.061, 0, 0.019), "plastic_dark_grey"),
                    box("wall_right", (0.004, 0.096, 0.030), (0.061, 0, 0.019), "plastic_dark_grey"),
                    box("wall_front", (0.126, 0.004, 0.030), (0, -0.046, 0.019), "plastic_dark_grey"),
                    box("wall_back", (0.126, 0.004, 0.030), (0, 0.046, 0.019), "plastic_dark_grey"),
                    box(
                        "pcb_ledge_left",
                        (0.005, 0.080, 0.004),
                        (-0.054, 0, 0.010),
                        "plastic_light_grey",
                        collision=False,
                    ),
                    box(
                        "pcb_ledge_right",
                        (0.005, 0.080, 0.004),
                        (0.054, 0, 0.010),
                        "plastic_light_grey",
                        collision=False,
                    ),
                    box(
                        "cable_cutout_left", (0.006, 0.020, 0.008), (-0.061, 0.018, 0.012), "port_dark", collision=False
                    ),
                    box(
                        "cable_cutout_front",
                        (0.020, 0.006, 0.008),
                        (0.036, -0.046, 0.012),
                        "port_dark",
                        collision=False,
                    ),
                    box("label_recess", (0.050, 0.018, 0.002), (0, -0.048, 0.012), "label_white", collision=False),
                ]
                + [
                    cyl(f"post_{i}", 0.0055, 0.022, (sx * 0.044, sy * 0.030, 0.015), "plastic_light_grey")
                    for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1)))
                ]
                + [
                    box(
                        f"post_boss_{i}",
                        (0.012, 0.012, 0.006),
                        (sx * 0.044, sy * 0.030, 0.005),
                        "plastic_light_grey",
                        collision=False,
                    )
                    for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1)))
                ]
                + [
                    box(
                        f"snap_catch_left_{i}",
                        (0.004, 0.010, 0.012),
                        (-0.056, -0.024 + i * 0.048, 0.026),
                        "plastic_light_grey",
                        collision=False,
                    )
                    for i in range(2)
                ]
                + [
                    box(
                        f"snap_catch_right_{i}",
                        (0.004, 0.010, 0.012),
                        (0.056, -0.024 + i * 0.048, 0.026),
                        "plastic_light_grey",
                        collision=False,
                    )
                    for i in range(2)
                ],
                mass_kg=0.075,
                friction=0.58,
                category="fixture",
                manipulative=False,
                material="plastic_dark_grey",
                notes="Open enclosure base with locating posts and internal snap catches for PCB/case assembly tasks (estimated).",
            ),
            reference="Two-part snap-fit electronics enclosure (engineering estimate)",
        )
    )

    # Lid with perimeter internal snap-fit tabs (push-in style locking clips)
    lid_prims = [
        box("lid_top", (0.132, 0.102, 0.004), (0, 0, 0.020), "plastic_light_grey"),
        box("lid_lip_left", (0.003, 0.090, 0.014), (-0.0645, 0, 0.011), "plastic_light_grey"),
        box("lid_lip_right", (0.003, 0.090, 0.014), (0.0645, 0, 0.011), "plastic_light_grey"),
        box("lid_lip_front", (0.126, 0.003, 0.014), (0, -0.0495, 0.011), "plastic_light_grey"),
        box("lid_lip_back", (0.126, 0.003, 0.014), (0, 0.0495, 0.011), "plastic_light_grey"),
        box("label", (0.050, 0.022, 0.0007), (0, 0.004, 0.0224), "label_white", collision=False),
        box("rib_a", (0.090, 0.002, 0.002), (0, -0.024, 0.0222), "plastic_grey", collision=False),
        box("rib_b", (0.090, 0.002, 0.002), (0, 0.026, 0.0222), "plastic_grey", collision=False),
    ] + [
        box(
            f"snap_tab_left_{i}",
            (0.004, 0.010, 0.022),
            (-0.064, -0.026 + i * 0.052, 0.007),
            "plastic_light_grey",
            collision=False,
        )
        for i in range(2)
    ]
    lid_prims += [
        box(
            f"snap_tab_right_{i}",
            (0.004, 0.010, 0.022),
            (0.064, -0.026 + i * 0.052, 0.007),
            "plastic_light_grey",
            collision=False,
        )
        for i in range(2)
    ]
    lid_prims += [
        box(
            f"clip_hook_{i}",
            (0.004, 0.010, 0.004),
            (sx * 0.064, -0.026 + i * 0.052, 0.002),
            "plastic_light_grey",
            collision=False,
        )
        for i in range(2)
        for sx in (-1, 1)
    ]
    lid_prims += [
        box(
            f"snap_tab_front_{i}",
            (0.010, 0.004, 0.020),
            (-0.026 + i * 0.052, -0.049, 0.008),
            "plastic_light_grey",
            collision=False,
        )
        for i in range(2)
    ]
    specs.append(
        _meta(
            _spec(
                "pcb_snap_case_lid",
                "PCB enclosure snap-fit lid",
                "Enclosure lid with four internal push-in snap-fit locking tabs, ribs and label area; press perimeter clips until they snap into base catches.",
                "computer_hardware",
                ["case", "lid", "snap-fit", "clip", "enclosure", "electronics", "precision"],
                lid_prims,
                mass_kg=0.045,
                friction=0.58,
                category="computer_hardware",
                material="plastic_light_grey",
                notes="Snap-fit lid: clips are visual/compliant-contact proxies; over-force causes fracture telemetry (estimated).",
            ),
            reference="Snap-fit enclosure lid with internal cantilever clips (engineering estimate)",
        )
    )

    # ---------------- DIN rail / terminal / DC barrel ----------------
    specs.append(
        _meta(
            _spec(
                "din_rail_section",
                "DIN rail section (35 mm)",
                "Steel top-hat DIN rail section with mounting slots and end stops for terminal/breaker mounting tasks.",
                "electrical",
                ["din", "rail", "fixture", "electrical", "mounting"],
                [
                    box("top_hat", (0.210, 0.035, 0.0015), (0, 0, 0.018), "metal_steel"),
                    box("flange_a", (0.210, 0.002, 0.010), (0, -0.0165, 0.0125), "metal_steel"),
                    box("flange_b", (0.210, 0.002, 0.010), (0, 0.0165, 0.0125), "metal_steel"),
                    box("foot_a", (0.210, 0.012, 0.0015), (0, -0.0255, 0.0075), "metal_steel"),
                    box("foot_b", (0.210, 0.012, 0.0015), (0, 0.0255, 0.0075), "metal_steel"),
                    box("end_stop_a", (0.012, 0.045, 0.015), (-0.112, 0, 0.010), "plastic_yellow"),
                    box("end_stop_b", (0.012, 0.045, 0.015), (0.112, 0, 0.010), "plastic_yellow"),
                ]
                + [
                    box(
                        f"slot_{i}", (0.014, 0.008, 0.001), (-0.075 + i * 0.050, 0, 0.019), "port_dark", collision=False
                    )
                    for i in range(4)
                ],
                mass_kg=0.18,
                friction=0.65,
                category="fixture",
                manipulative=False,
                material="metal_steel",
                notes="35 mm top-hat DIN rail fixture section (estimated).",
            ),
            reference="EN 60715 35 mm top-hat DIN rail dimensions",
        )
    )

    specs.append(
        _meta(
            _spec(
                "terminal_block_din_4way",
                "DIN terminal block (4-way screw)",
                "4-way DIN-rail screw terminal block with wire clamps, test holes, terminal screws and side marking strip.",
                "electrical",
                ["terminal", "block", "din", "screw", "wiring", "electrical", "small"],
                [
                    box("body", (0.048, 0.030, 0.034), (0, 0, 0.017), "plastic_green"),
                    box("body_seam", (0.0485, 0.0305, 0.001), (0, 0, 0.022), "plastic_dark_grey", collision=False),
                    box("din_clip", (0.030, 0.010, 0.008), (0, 0.012, 0.004), "metal_steel", collision=False),
                    box("marking_strip", (0.046, 0.002, 0.010), (0, -0.0155, 0.025), "label_white", collision=False),
                ]
                + [
                    p
                    for i in range(4)
                    for p in (
                        box(
                            f"wire_entry_{i}",
                            (0.008, 0.002, 0.010),
                            (-0.017 + i * 0.0113, 0.0156, 0.016),
                            "port_dark",
                            collision=False,
                        ),
                        cyl(
                            f"screw_{i}",
                            0.0038,
                            0.003,
                            (-0.017 + i * 0.0113, -0.004, 0.0355),
                            "metal_steel",
                            collision=False,
                        ),
                        box(
                            f"screw_slot_{i}",
                            (0.0048, 0.0010, 0.0008),
                            (-0.017 + i * 0.0113, -0.004, 0.0372),
                            "port_dark",
                            collision=False,
                        ),
                        cyl(
                            f"test_hole_{i}",
                            0.0018,
                            0.002,
                            (-0.017 + i * 0.0113, 0.006, 0.0345),
                            "port_dark",
                            collision=False,
                        ),
                    )
                ],
                mass_kg=0.032,
                friction=0.6,
                category="electrical",
                material="plastic_green",
                notes="Screw terminal block for wire termination / tightening tasks; screw torque limit ~0.5 N*m estimate.",
            ),
            reference="Pluggable DIN screw terminal block form factor (engineering estimate)",
        )
    )

    specs.append(
        _meta(
            _spec(
                "dc_power_panel",
                "DC barrel-jack power panel",
                "Small DC power distribution panel with 5.5/2.1 mm barrel jack, rocker switch, LED indicator, screw terminals and label.",
                "electrical",
                ["barrel", "jack", "dc", "power", "panel", "connector", "electrical"],
                [
                    box("housing", (0.072, 0.052, 0.024), (0, 0, 0.012), "plastic_dark_grey"),
                    box("faceplate", (0.070, 0.002, 0.022), (0, -0.0262, 0.012), "plastic_black", collision=False),
                    # barrel jack: metal bezel + dark bore + center pin on -Y face
                    cyl(
                        "jack_bezel", 0.0062, 0.0030, (-0.020, -0.0268, 0.012), "metal_steel", axis="y", collision=False
                    ),
                    cyl("jack_bore", 0.0042, 0.0040, (-0.020, -0.0282, 0.012), "port_dark", axis="y", collision=False),
                    cyl("jack_pin", 0.0016, 0.0060, (-0.020, -0.0300, 0.012), "metal_brass", axis="y", collision=False),
                    # rocker switch and LED
                    box(
                        "switch_bezel",
                        (0.014, 0.003, 0.010),
                        (0.008, -0.0275, 0.012),
                        "plastic_steel" if False else "plastic_dark_grey",
                        collision=False,
                    ),
                    box(
                        "switch_rocker", (0.010, 0.0035, 0.007), (0.008, -0.0282, 0.012), "plastic_red", collision=False
                    ),
                    cyl("led_bezel", 0.0032, 0.0026, (0.024, -0.0272, 0.016), "metal_steel", axis="y", collision=False),
                    cyl("led", 0.0022, 0.0022, (0.024, -0.0280, 0.016), "emissive_green", axis="y", collision=False),
                    box("label", (0.024, 0.001, 0.006), (0.008, -0.0272, 0.004), "label_white", collision=False),
                ]
                + [
                    cyl(
                        f"terminal_{i}",
                        0.0030,
                        0.006,
                        (-0.026 + i * 0.016, 0.027, 0.008),
                        "metal_brass",
                        axis="y",
                        collision=False,
                    )
                    for i in range(4)
                ],
                mass_kg=0.08,
                friction=0.6,
                category="electrical",
                material="plastic_dark_grey",
                notes="DC barrel jack panel (5.5/2.1 mm class) for barrel plug seating tasks (estimated).",
            ),
            reference="5.5 x 2.1 mm DC barrel jack/panel mount (public form-factor dimensions)",
        )
    )

    specs.append(
        _meta(
            _spec(
                "barrel_plug_cable",
                "DC barrel plug with cable",
                "5.5/2.1 mm DC barrel plug with metal sleeve, center socket, molded strain relief and flexible cable.",
                "cables",
                ["barrel", "plug", "dc", "power", "cable", "connector", "small"],
                [
                    cyl("tip", 0.0014, 0.0028, (-0.0120, 0, 0.0030), "metal_brass", axis="x"),
                    cyl(
                        "tip_insulator",
                        0.0018,
                        0.0012,
                        (-0.0096, 0, 0.0030),
                        "plastic_black",
                        axis="x",
                        collision=False,
                    ),
                    cyl("sleeve", 0.00275, 0.0072, (-0.0052, 0, 0.0030), "metal_steel", axis="x"),
                    cyl("sleeve_collar", 0.0038, 0.0050, (0.0008, 0, 0.0030), "metal_aluminium", axis="x"),
                    cyl("body", 0.0050, 0.0220, (0.0148, 0, 0.0050), "plastic_black", axis="x"),
                    cyl("grip_rib_a", 0.0054, 0.0030, (0.0088, 0, 0.0050), "rubber_black", axis="x", collision=False),
                    cyl("grip_rib_b", 0.0054, 0.0030, (0.0138, 0, 0.0050), "rubber_black", axis="x", collision=False),
                    cyl("boot_a", 0.0042, 0.0050, (0.0280, 0, 0.0050), "rubber_black", axis="x", collision=False),
                    cyl("boot_b", 0.0034, 0.0050, (0.0325, 0, 0.0050), "rubber_black", axis="x", collision=False),
                    capsule(
                        "cable_a", 0.0024, 0.050, (0.060, 0.004, 0.0040), "rubber_black", axis="x", collision=False
                    ),
                    capsule(
                        "cable_b", 0.0024, 0.050, (0.105, 0.020, 0.0040), "rubber_black", axis="x", collision=False
                    ),
                    box(
                        "polarity_mark",
                        (0.008, 0.006, 0.0006),
                        (0.0150, 0.0045, 0.0050),
                        "label_white",
                        collision=False,
                    ),
                ],
                mass_kg=0.035,
                friction=0.58,
                category="cables",
                material="plastic_black",
                notes="DC barrel plug/cable assembly for barrel jack seating tasks (estimated).",
            ),
            reference="5.5 x 2.1 mm DC barrel plug form factor (public dimensions)",
        )
    )

    return specs
