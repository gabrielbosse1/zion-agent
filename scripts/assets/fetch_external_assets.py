#!/usr/bin/env python3
"""Fetch a small, license-clean set of Poly Haven CC0 textures and 3D models.

Purpose
-------
Populate ``library/textures`` and ``library/external`` with modest 1k-resolution
CC0 assets for the robotics scene library, and write provenance metadata plus a
combined manifest (``library/manifests/external_assets.json``).

Inputs / outputs
----------------
* Input: the public Poly Haven API (``https://api.polyhaven.com``), no API key.
* Outputs: per-asset ``meta.json`` + payload files, and the combined manifest.

Assumptions / side effects
--------------------------
* Safe to re-run: existing local files whose recorded sha256 still matches are
  not downloaded again. Partial downloads go to ``*.part`` and are renamed
  atomically.
* Requires Pillow only for image validation (``.venv`` has it); if Pillow is
  missing, image validation falls back to magic-byte checks and is noted.
* Never downloads anything at 2k or above and rejects any asset whose planned
  package exceeds ``MAX_MODEL_BYTES`` (~40 MB).
* Network failures are recorded in the manifest under ``failures`` and the
  script continues with the remaining assets; it exits non-zero only if a
  requested asset failed on every run and produced no local output.
"""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
TEXTURE_DIR = ROOT / "library" / "textures"
MODEL_DIR = ROOT / "library" / "external"
MANIFEST_PATH = ROOT / "library" / "manifests" / "external_assets.json"

API_BASE = "https://api.polyhaven.com"
WEB_BASE = "https://polyhaven.com/a"
USER_AGENT = "Zion AgentAssetFetcher/1.0 (research; https://polyhaven.com/license)"
LICENSE_NAME = "CC0 1.0 Universal (Public Domain Dedication)"
LICENSE_URL = "https://polyhaven.com/license"
RESOLUTION = "1k"
MAX_MODEL_BYTES = 40 * 1024 * 1024

# Curated selections (see docs/external_assets.md for rationale).
TEXTURES: list[tuple[str, str]] = [
    ("oak_veneer_01", "table/furniture wood veneer (warm oak)"),
    ("american_walnut_veneer", "table/furniture wood veneer (walnut)"),
    ("white_oak_veneer", "light wood veneer (shelves/cabinets)"),
    ("plywood", "utility wood surface / crates"),
    ("fine_grained_wood", "generic fine-grain wood (desks/floor)"),
    ("dirty_carpet", "office carpet floor"),
    ("floor_tiles_02", "kitchen/bathroom floor tiles"),
    ("granite_tile", "stone countertop / floor tile"),
    ("painted_plaster_wall", "painted interior wall"),
    ("grey_plaster", "grey plaster wall/ceiling"),
    ("metal_plate", "industrial metal panel/table frame"),
    ("marble_01", "polished marble tabletop/floor"),
]

MODELS: list[tuple[str, str]] = [
    ("classic_laptop", "office desk prop"),
    ("cardboard_box_01", "packaging / tabletop prop"),
    ("desk_lamp_arm_01", "articulated desk lamp prop"),
    ("dining_chair_02", "chair for office/table scenes"),
    ("office_notepads", "desk stationery prop"),
    ("clipboard", "desk/office prop"),
    ("plastic_container", "tabletop container prop"),
    ("ceramic_pot", "tabletop vessel prop"),
]

TEXTURE_MAP_PREFERENCE = ("Diffuse", "diffuse", "Albedo", "albedo", "diff", "col")
IMAGE_FORMAT_PREFERENCE = ("jpg", "png")


class FetchError(RuntimeError):
    """Raised when an asset cannot be fetched or fails validation."""


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _request(url: str, timeout: float = 60.0) -> urllib.request.Request:
    return urllib.request.Request(url, headers={"User-Agent": USER_AGENT})


def fetch_json(url: str, timeout: float = 60.0) -> Any:
    """GET ``url`` and decode JSON; raises FetchError on HTTP/schema failure."""
    try:
        with urllib.request.urlopen(_request(url, timeout), timeout=timeout) as resp:
            raw = resp.read()
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
        raise FetchError(f"GET {url} failed: {exc}") from exc
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FetchError(f"GET {url} returned non-JSON payload") from exc


def fetch_file(url: str, dest: Path, expected_bytes: int | None = None,
               timeout: float = 120.0) -> None:
    """Download ``url`` to ``dest`` atomically, checking size when known."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(_request(url, timeout), timeout=timeout) as resp:
            length = resp.headers.get("Content-Length")
            if expected_bytes is not None and length is not None:
                if int(length) != expected_bytes:
                    raise FetchError(
                        f"Content-Length mismatch for {url}: {length} != {expected_bytes}"
                    )
            with tmp.open("wb") as out:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
        size = tmp.stat().st_size
        if expected_bytes is not None and size != expected_bytes:
            raise FetchError(f"size mismatch for {url}: {size} != {expected_bytes}")
        tmp.replace(dest)
    except FetchError:
        tmp.unlink(missing_ok=True)
        raise
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
        tmp.unlink(missing_ok=True)
        raise FetchError(f"download {url} failed: {exc}") from exc


def validate_image(path: Path) -> dict[str, Any]:
    """Verify ``path`` is a real raster image (not HTML); return format/size."""
    head = path.read_bytes()[:64]
    if head.lstrip().lower().startswith((b"<!doctype", b"<html", b"<?xml")):
        raise FetchError(f"{path.name} looks like HTML/XML, not an image")
    info: dict[str, Any] = {"validated_with": "magic_bytes"}
    if head.startswith(b"\xff\xd8\xff"):
        info["format"] = "JPEG"
    elif head.startswith(b"\x89PNG\r\n\x1a\n"):
        info["format"] = "PNG"
    else:
        raise FetchError(f"{path.name} has unrecognized image magic bytes")
    try:
        from PIL import Image  # type: ignore
    except Exception:
        info["note"] = "Pillow unavailable; only magic bytes checked"
        return info
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            info["width"], info["height"] = img.size
            info["mode"] = img.mode
            info["format"] = img.format or info["format"]
        info["validated_with"] = "PIL.Image.verify"
    except Exception as exc:
        raise FetchError(f"{path.name} failed PIL validation: {exc}") from exc
    return info


def _authors(author_map: dict[str, Any] | None) -> str:
    if not author_map:
        return "Unknown"
    return ", ".join(sorted(author_map.keys()))


def _safe_relpath(rel: str) -> Path:
    p = Path(rel)
    if p.is_absolute() or ".." in p.parts:
        raise FetchError(f"unsafe relative path in API response: {rel!r}")
    return p


def _existing_valid(meta_path: Path, asset_dir: Path) -> dict[str, Any] | None:
    """Return existing meta when every recorded file is present and matches sha256."""
    if not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        for entry in meta.get("files", []):
            p = asset_dir / _safe_relpath(entry["local_path"])
            if not p.is_file() or _sha256(p) != entry["sha256"]:
                return None
        return meta
    except Exception:
        return None


def _meta_file_entry(local_path: str, url: str, size: int, path: Path) -> dict[str, Any]:
    return {
        "local_path": local_path,
        "url": url,
        "bytes": size,
        "sha256": _sha256(path),
        "md5": _md5(path),
    }


def fetch_texture(asset_id: str, usage: str) -> dict[str, Any]:
    """Download the 1k diffuse map for one Poly Haven texture."""
    asset_dir = TEXTURE_DIR / asset_id
    meta_path = asset_dir / "meta.json"
    existing = _existing_valid(meta_path, asset_dir)
    if existing is not None:
        return existing

    info = fetch_json(f"{API_BASE}/info/{asset_id}")
    files = fetch_json(f"{API_BASE}/files/{asset_id}")
    map_name = next((m for m in TEXTURE_MAP_PREFERENCE if m in files), None)
    if map_name is None:
        raise FetchError(f"no diffuse/albedo map found for {asset_id}: {sorted(files)}")
    res_block = files[map_name].get(RESOLUTION)
    if not isinstance(res_block, dict):
        raise FetchError(f"{asset_id}: no {RESOLUTION} {map_name} variants")
    fmt = next((f for f in IMAGE_FORMAT_PREFERENCE if f in res_block), None)
    if fmt is None:
        raise FetchError(f"{asset_id}: no jpg/png in {RESOLUTION} {map_name}: {sorted(res_block)}")
    entry = res_block[fmt]
    url = entry["url"]
    size = int(entry["size"])
    asset_dir.mkdir(parents=True, exist_ok=True)
    albedo = asset_dir / f"albedo.{fmt}"
    fetch_file(url, albedo, expected_bytes=size)
    image_info = validate_image(albedo)

    # Record availability of supplementary maps (informational only; not downloaded).
    supplementary = {}
    for map_key in ("nor_gl", "Rough", "arm", "AO", "Metal", "Displacement"):
        block = files.get(map_key, {}).get(RESOLUTION, {})
        if isinstance(block, dict) and "jpg" in block:
            supplementary[map_key] = {
                "available_1k_jpg": True,
                "bytes": block["jpg"].get("size"),
                "note": "not downloaded (MuJoCo does not consume PBR maps directly)",
            }

    meta = {
        "asset_type": "texture",
        "asset_id": asset_id,
        "name": info.get("name", asset_id),
        "usage": usage,
        "source_page": f"{WEB_BASE}/{asset_id}",
        "source_api": f"{API_BASE}/files/{asset_id}",
        "authors": info.get("authors") or {},
        "author": _authors(info.get("authors")),
        "license": LICENSE_NAME,
        "license_url": LICENSE_URL,
        "resolution": RESOLUTION,
        "map": map_name,
        "original_map_name": url.rsplit("/", 1)[-1],
        "supplementary_maps_not_downloaded": supplementary,
        "image": image_info,
        "files": [_meta_file_entry(f"albedo.{fmt}", url, size, albedo)],
        "total_bytes": albedo.stat().st_size,
        "downloaded_utc": _now_utc(),
        "notes": (
            "Albedo/diffuse map only; normal/roughness/ARM maps exist on Poly Haven "
            "but are not needed by MuJoCo. Material assignment in Blender/MJCF is manual."
        ),
    }
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta


def _analyze_gltf(gltf_path: Path) -> dict[str, Any]:
    """Cheaply derive vertex/triangle counts and POSITION bounds from glTF JSON."""
    result: dict[str, Any] = {
        "vertices": None,
        "triangles": None,
        "bounding_box": None,
        "analysis_note": "derived from glTF accessor metadata; node transforms not applied",
    }
    try:
        doc = json.loads(gltf_path.read_text(encoding="utf-8"))
    except Exception as exc:
        result["analysis_note"] = f"could not parse glTF JSON: {exc}"
        return result
    accessors = doc.get("accessors", [])
    meshes = doc.get("meshes", [])
    vertices = 0
    triangles = 0
    bb_min: list[float] | None = None
    bb_max: list[float] | None = None
    for mesh in meshes:
        for prim in mesh.get("primitives", []):
            attrs = prim.get("attributes", {})
            pos_idx = attrs.get("POSITION")
            if pos_idx is not None and pos_idx < len(accessors):
                acc = accessors[pos_idx]
                count = int(acc.get("count", 0))
                vertices += count
                amin, amax = acc.get("min"), acc.get("max")
                if (isinstance(amin, list) and isinstance(amax, list)
                        and len(amin) == 3 and len(amax) == 3):
                    if bb_min is None:
                        bb_min, bb_max = list(amin), list(amax)
                    else:
                        bb_min = [min(a, b) for a, b in zip(bb_min, amin)]
                        bb_max = [max(a, b) for a, b in zip(bb_max, amax)]
            idx_acc = prim.get("indices")
            if idx_acc is not None and idx_acc < len(accessors):
                ind = accessors[idx_acc]
                tris = int(ind.get("count", 0)) // 3
            elif pos_idx is not None and pos_idx < len(accessors):
                tris = int(accessors[pos_idx].get("count", 0)) // 3
            else:
                tris = 0
            triangles += tris
    result["vertices"] = vertices
    result["triangles"] = triangles
    if bb_min is not None and bb_max is not None:
        result["bounding_box"] = {
            "min": [round(v, 6) for v in bb_min],
            "max": [round(v, 6) for v in bb_max],
            "dimensions": [round(b - a, 6) for a, b in zip(bb_min, bb_max)],
            "units": "glTF units (conventionally metres) in mesh-local space",
        }
    return result


def fetch_model(asset_id: str, usage: str) -> dict[str, Any]:
    """Download a self-contained 1k glTF package for one Poly Haven model."""
    asset_dir = MODEL_DIR / asset_id
    meta_path = asset_dir / "meta.json"
    existing = _existing_valid(meta_path, asset_dir)
    if existing is not None:
        return existing

    info = fetch_json(f"{API_BASE}/info/{asset_id}")
    files = fetch_json(f"{API_BASE}/files/{asset_id}")
    gltf_res = files.get("gltf", {}).get(RESOLUTION, {})
    main = gltf_res.get("gltf")
    if not isinstance(main, dict) or "url" not in main:
        raise FetchError(f"{asset_id}: no {RESOLUTION} glTF entry")
    main_name = main["url"].rsplit("/", 1)[-1]
    if gltf_res.get("gltf", {}).get("format") not in (None, "gltf"):
        # Poly Haven uses either separate gltf or GLB; handle GLB if chosen.
        pass
    includes: dict[str, dict[str, Any]] = main.get("include", {}) or {}
    planned_bytes = int(main.get("size", 0)) + sum(
        int(v.get("size", 0)) for v in includes.values()
    )
    if planned_bytes > MAX_MODEL_BYTES:
        raise FetchError(
            f"{asset_id}: package {planned_bytes / 1e6:.1f} MB exceeds "
            f"{MAX_MODEL_BYTES / 1e6:.0f} MB cap; skipped"
        )

    # Validate all relative paths before creating/downloading anything.
    targets: list[tuple[Path, str, int, str]] = []
    main_rel = _safe_relpath(main_name)
    targets.append((main_rel, main["url"], int(main["size"]), main.get("md5", "")))
    for rel, entry in includes.items():
        targets.append((
            _safe_relpath(rel), entry["url"], int(entry["size"]), entry.get("md5", "")
        ))

    asset_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[dict[str, Any]] = []
    for rel, url, size, md5 in targets:
        dest = asset_dir / rel
        if dest.is_file() and dest.stat().st_size == size:
            pass  # reuse; hash recorded below
        else:
            fetch_file(url, dest, expected_bytes=size)
        if rel.suffix.lower() in (".jpg", ".jpeg", ".png"):
            validate_image(dest)
        downloaded.append(_meta_file_entry(rel.as_posix(), url, size, dest))
        if md5 and downloaded[-1]["md5"] != md5:
            raise FetchError(f"{asset_id}: md5 mismatch for {rel}")

    analysis = _analyze_gltf(asset_dir / main_rel)
    meta = {
        "asset_type": "model",
        "asset_id": asset_id,
        "name": info.get("name", asset_id),
        "usage": usage,
        "source_page": f"{WEB_BASE}/{asset_id}",
        "source_api": f"{API_BASE}/files/{asset_id}",
        "authors": info.get("authors") or {},
        "author": _authors(info.get("authors")),
        "license": LICENSE_NAME,
        "license_url": LICENSE_URL,
        "resolution": RESOLUTION,
        "format": "gltf",
        "entrypoint": main_rel.as_posix(),
        "files": downloaded,
        "total_bytes": sum(f["bytes"] for f in downloaded),
        **analysis,
        "downloaded_utc": _now_utc(),
        "notes": (
            "CC0 glTF visual mesh only. No physics/collision data, scale and origin are "
            "unverified, and high poly counts may need decimation before MuJoCo use."
        ),
    }
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta


def main() -> int:
    """Fetch all curated assets and update the combined manifest."""
    TEXTURE_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)

    failures: list[dict[str, str]] = []
    textures_out: dict[str, Any] = {}
    models_out: dict[str, Any] = {}

    for asset_id, usage in TEXTURES:
        try:
            meta = fetch_texture(asset_id, usage)
            textures_out[asset_id] = {
                "name": meta["name"],
                "usage": usage,
                "author": meta["author"],
                "license": meta["license"],
                "resolution": meta["resolution"],
                "source_page": meta["source_page"],
                "local_dir": f"library/textures/{asset_id}",
                "albedo": f"library/textures/{asset_id}/{meta['files'][0]['local_path']}",
                "bytes": meta["total_bytes"],
                "sha256": meta["files"][0]["sha256"],
            }
            print(f"[texture] ok {asset_id} ({meta['total_bytes'] / 1024:.0f} KiB)")
        except Exception as exc:
            failures.append({"asset_id": asset_id, "type": "texture", "error": str(exc)})
            print(f"[texture] FAIL {asset_id}: {exc}", file=sys.stderr)

    for asset_id, usage in MODELS:
        try:
            meta = fetch_model(asset_id, usage)
            models_out[asset_id] = {
                "name": meta["name"],
                "usage": usage,
                "author": meta["author"],
                "license": meta["license"],
                "resolution": meta["resolution"],
                "format": meta["format"],
                "source_page": meta["source_page"],
                "local_dir": f"library/external/{asset_id}",
                "entrypoint": f"library/external/{asset_id}/{meta['entrypoint']}",
                "bytes": meta["total_bytes"],
                "file_count": len(meta["files"]),
                "vertices": meta.get("vertices"),
                "triangles": meta.get("triangles"),
                "bounding_box": meta.get("bounding_box"),
            }
            print(f"[model] ok {asset_id} ({meta['total_bytes'] / 1e6:.2f} MB)")
        except Exception as exc:
            failures.append({"asset_id": asset_id, "type": "model", "error": str(exc)})
            print(f"[model] FAIL {asset_id}: {exc}", file=sys.stderr)

    texture_bytes = sum(v["bytes"] for v in textures_out.values())
    model_bytes = sum(v["bytes"] for v in models_out.values())
    manifest = {
        "generated_utc": _now_utc(),
        "generator": "scripts/assets/fetch_external_assets.py",
        "source": "Poly Haven (https://polyhaven.com)",
        "license": LICENSE_NAME,
        "license_url": LICENSE_URL,
        "resolution": RESOLUTION,
        "totals": {
            "textures": len(textures_out),
            "models": len(models_out),
            "texture_bytes": texture_bytes,
            "model_bytes": model_bytes,
            "total_bytes": texture_bytes + model_bytes,
            "total_mib": round((texture_bytes + model_bytes) / (1024 ** 2), 2),
        },
        "textures": textures_out,
        "models": models_out,
        "failures": failures,
    }
    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"Done: {len(textures_out)} textures, {len(models_out)} models, "
        f"{manifest['totals']['total_mib']} MiB, {len(failures)} failures. "
        f"Manifest: {MANIFEST_PATH.relative_to(ROOT)}"
    )
    for failure in failures:
        print(f"FAILED {failure['type']} {failure['asset_id']}: {failure['error']}", file=sys.stderr)
    return 1 if failures and not (textures_out or models_out) else 0


if __name__ == "__main__":
    raise SystemExit(main())
