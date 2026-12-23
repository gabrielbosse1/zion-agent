"""Task-local staging for the Ethernet patch scene.

Presents the network switch with its real port face (-Y face of the asset)
toward the robot and aligns the blue patch cable on the tabletop so connector
A's plug axis faces the hollow port-7 cavity.  All objects stay on the same
bench; no visual aids are added.
"""

from __future__ import annotations


def apply(fixtures: list[dict], objects: list[dict]) -> None:
    for rec in objects:
        if rec.get("asset_id") == "ethernet_cable_1m":
            rec["yaw_local_deg"] = -90.0
        elif rec.get("asset_id") == "network_switch_8port":
            rec["local_x"] = 0.10445
            rec["local_y"] = 0.0262
            rec["yaw_local_deg"] = 0.0
