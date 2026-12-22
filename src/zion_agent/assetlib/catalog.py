"""Read-only catalog access to the procedural asset/scene library.

The library lives in ``library/`` at the repository root.  This module is the
runtime entry point used by generators, validation scripts and tests; it never
modifies assets and imports no heavy dependencies at module import time.

Layout::

    library/textures/<name>/albedo.(png|jpg)   CC0 / generated textures
    library/external/<id>/                     raw CC0 downloads (provenance)
    library/tables/<id>/                       table OBJ/XML/blend/meta
    library/objects/<id>/                      object OBJ/XML/blend/meta
    library/rooms/<room_id>/                   procedural room XML + params
    library/scenes/<scene_id>/                 generated MuJoCo scene + params
    library/manifests/                         JSON manifests
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
LIBRARY_ROOT = REPO_ROOT / "library"
MANIFEST_DIR = LIBRARY_ROOT / "manifests"


def _load(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_tables_manifest() -> dict[str, Any]:
    """Return the tables manifest (empty schema if not generated yet)."""
    return _load(MANIFEST_DIR / "tables.json")


def load_objects_manifest() -> dict[str, Any]:
    """Return the objects manifest."""
    return _load(MANIFEST_DIR / "objects.json")


def load_rooms_manifest() -> dict[str, Any]:
    """Return the generated rooms manifest."""
    return _load(MANIFEST_DIR / "rooms.json")


def load_scenes_manifest() -> dict[str, Any]:
    """Return the generated scenes manifest."""
    return _load(MANIFEST_DIR / "scenes.json")


@dataclass(frozen=True)
class AssetEntry:
    """Lightweight view of a table or object manifest entry."""

    id: str
    kind: str
    label: str
    xml_path: Path
    data: dict[str, Any]

    @property
    def tags(self) -> list[str]:
        return list(self.data.get("tags", []))

    @property
    def dimensions_m(self) -> dict[str, float]:
        return dict(self.data.get("dimensions_m", {}))


def _entries(manifest: dict[str, Any], key: str, kind: str) -> list[AssetEntry]:
    out = []
    for item in manifest.get(key, []):
        xml_rel = item.get("xml")
        if not xml_rel:
            continue
        out.append(AssetEntry(item["id"], kind, item.get("label", item["id"]),
                              REPO_ROOT / xml_rel, item))
    return out


def list_tables() -> list[AssetEntry]:
    """List all table assets in manifest order."""
    return _entries(load_tables_manifest(), "tables", "table")


def list_objects() -> list[AssetEntry]:
    """List all object assets (reconstructed, generic and external)."""
    return _entries(load_objects_manifest(), "objects", "object")


def list_manipulable_objects() -> list[AssetEntry]:
    """List object assets that are suitable for free-body tabletop placement."""
    out = []
    for e in list_objects():
        if e.data.get("category") in ("furniture",):
            continue
        if e.data.get("manipulable") is False:
            continue
        # Reconstructed/generic objects default to manipulable; external room
        # props are explicitly marked.
        if e.data.get("source") == "polyhaven_cc0" and not e.data.get("manipulable"):
            continue
        out.append(e)
    return out


def get_table(table_id: str) -> AssetEntry:
    """Return one table entry or raise ``KeyError``."""
    for e in list_tables():
        if e.id == table_id:
            return e
    raise KeyError(f"Unknown table {table_id!r}")


def get_object(object_id: str) -> AssetEntry:
    """Return one object entry or raise ``KeyError``."""
    for e in list_objects():
        if e.id == object_id:
            return e
    raise KeyError(f"Unknown object {object_id!r}")


def get_room(room_id: str) -> dict[str, Any]:
    """Return a room manifest entry or raise ``KeyError``."""
    for r in load_rooms_manifest().get("rooms", []):
        if r["id"] == room_id:
            return r
    raise KeyError(f"Unknown room {room_id!r}")


def get_scene(scene_id: str) -> dict[str, Any]:
    """Return a scene manifest entry or raise ``KeyError``."""
    for s in load_scenes_manifest().get("scenes", []):
        if s["id"] == scene_id:
            return s
    raise KeyError(f"Unknown scene {scene_id!r}")


def color_family(material_key: str, tags: list[str] | None = None) -> str:
    """Coarse colour family for similar-colour perception experiments."""
    k = (material_key or "").lower()
    if "blue" in k:
        return "blue"
    if "purple" in k:
        return "purple"
    if "orange" in k:
        return "orange"
    if "green" in k or "scour" in k:
        return "green"
    if "gold" in k or "terracotta" in k:
        return "gold_brown"
    if "red" in k or "gift" in k:
        return "red"
    if any(t in k for t in ("black", "charcoal", "remote", "laptop", "cable", "rubber", "gloss")):
        return "dark"
    if any(t in k for t in ("grey", "print_grey")):
        return "grey"
    if any(t in k for t in ("white", "sensor_white", "cup_plastic", "mug", "foam")):
        return "white"
    if any(t in k for t in ("walnut", "oak", "cardboard", "wood")):
        return "wood"
    return "other"
