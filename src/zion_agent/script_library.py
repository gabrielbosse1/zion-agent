"""Organized script library for code-as-policy programs saved by the LLM.

Scripts written by the reasoning model (or the operator) are stored as plain Python files
under ``<data_dir>/scripts/<folder>/<name>.py`` with a JSON index at
``<data_dir>/scripts/index.json``.  Every saved script is statically validated with
:func:`zion_agent.sandbox.validate_code_ast`, so only sandbox-safe code can be stored; it is
executed by :class:`zion_agent.sandbox.PythonSandbox` with the same tool functions available
to ``execute_python`` (one capability, one implementation).

Organisation:
    * ``folder`` groups related skills (e.g. ``grasping``, ``sorting``, ``folding``, ``cables``).
    * ``name`` is a unique snake_case identifier inside its folder.
    * saving an existing script requires ``overwrite=True`` and bumps its ``version``.
"""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Any

from .sandbox import SandboxViolation, validate_code_ast

_IDENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,40}$")


class ScriptLibraryError(Exception):
    """Structured error raised by :class:`ScriptLibrary`."""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


def _validate_ident(kind: str, value: str) -> str:
    value = str(value or "").strip()
    if not _IDENT_RE.match(value):
        raise ScriptLibraryError(
            "invalid_arguments",
            f"{kind} must match [A-Za-z0-9][A-Za-z0-9_-]{{0,40}} (letters, digits, '_' or '-'), got {value!r}.",
        )
    return value


class ScriptLibrary:
    """Persistent, folder-organised store of validated code-as-policy scripts.

    Args:
        data_dir: Harness data directory; scripts live in ``<data_dir>/scripts``.
    """

    def __init__(self, data_dir: str | Path):
        self.root = Path(data_dir) / "scripts"
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.json"
        self._lock = threading.RLock()
        self._index: dict[str, dict[str, Any]] = self._load_index()

    # -- persistence -------------------------------------------------------- #

    def _load_index(self) -> dict[str, dict[str, Any]]:
        if not self.index_path.exists():
            return {}
        try:
            raw = json.loads(self.index_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        entries = raw.get("scripts") if isinstance(raw, dict) else None
        if not isinstance(entries, dict):
            return {}
        out: dict[str, dict[str, Any]] = {}
        for key, val in entries.items():
            if isinstance(val, dict) and "folder" in val and "name" in val:
                out[str(key)] = dict(val)
        return out

    def _save_index(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "scripts": self._index}
        tmp = self.index_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(self.index_path)

    @staticmethod
    def _key(folder: str, name: str) -> str:
        return f"{folder}/{name}"

    @staticmethod
    def _public(meta: dict[str, Any], *, include_code: bool = False) -> dict[str, Any]:
        out = {
            "name": meta["name"],
            "folder": meta["folder"],
            "description": meta.get("description", ""),
            "tags": list(meta.get("tags") or []),
            "version": int(meta.get("version", 1)),
            "path": meta.get("path", ""),
            "created_at": meta.get("created_at"),
            "updated_at": meta.get("updated_at"),
            "size_bytes": meta.get("size_bytes", 0),
            "lines": meta.get("lines", 0),
        }
        if include_code:
            out["code"] = meta.get("code", "")
        return out

    def _resolve(self, name: str, folder: str | None) -> tuple[str, dict[str, Any]]:
        name = _validate_ident("name", name)
        if folder:
            folder = _validate_ident("folder", folder)
            key = self._key(folder, name)
            if key not in self._index:
                raise ScriptLibraryError(
                    "not_found", f"Script {key!r} does not exist.", {"available": sorted(self._index)}
                )
            return key, self._index[key]
        matches = [k for k, m in self._index.items() if m.get("name") == name]
        if not matches:
            raise ScriptLibraryError(
                "not_found", f"Script {name!r} does not exist.", {"available": sorted(self._index)}
            )
        if len(matches) > 1:
            raise ScriptLibraryError(
                "ambiguous",
                f"Script name {name!r} exists in multiple folders; pass folder.",
                {"folders": sorted(m.split("/", 1)[0] for m in matches)},
            )
        return matches[0], self._index[matches[0]]

    # -- API ---------------------------------------------------------------- #

    def save(
        self,
        name: str,
        code: str,
        *,
        folder: str = "general",
        description: str | None = None,
        tags: list[str] | None = None,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Validate and save a script, returning its metadata (without code).

        When overwriting, omitted ``description``/``tags`` keep the previous values.

        Raises:
            ScriptLibraryError: invalid name/folder/code, or ``already_exists`` when the
                script exists and ``overwrite`` is False.
        """
        name = _validate_ident("name", name)
        folder = _validate_ident("folder", folder)
        code = str(code or "")
        if not code.strip():
            raise ScriptLibraryError("invalid_arguments", "code must not be empty.")
        try:
            validate_code_ast(code)
        except SandboxViolation as exc:
            raise ScriptLibraryError("invalid_code", f"Script failed sandbox validation: {exc}") from exc
        key = self._key(folder, name)
        now = time.time()
        with self._lock:
            existing = self._index.get(key)
            if existing is not None and not overwrite:
                raise ScriptLibraryError(
                    "already_exists",
                    f"Script {key!r} already exists (version {existing.get('version', 1)}); pass overwrite=true to replace it.",
                    {"folder": folder, "name": name, "version": existing.get("version", 1)},
                )
            folder_dir = self.root / folder
            folder_dir.mkdir(parents=True, exist_ok=True)
            path = folder_dir / f"{name}.py"
            path.write_text(code, encoding="utf-8")
            prev = existing or {}
            meta = {
                "name": name,
                "folder": folder,
                "description": str(prev.get("description", "") if description is None else description),
                "tags": ([str(t) for t in (prev.get("tags") or [])] if tags is None else [str(t) for t in tags])[:20],
                "version": int(prev.get("version", 0)) + 1 if existing else 1,
                "path": str(path),
                "created_at": prev.get("created_at") if existing else now,
                "updated_at": now,
                "size_bytes": len(code.encode("utf-8")),
                "lines": len(code.splitlines()),
            }
            self._index[key] = meta
            self._save_index()
            return self._public(meta)

    def get(self, name: str, folder: str | None = None) -> dict[str, Any]:
        """Return script metadata including its source ``code``."""
        with self._lock:
            key, meta = self._resolve(name, folder)
            try:
                code = Path(meta["path"]).read_text(encoding="utf-8")
            except OSError as exc:
                raise ScriptLibraryError("not_found", f"Script file for {key!r} could not be read: {exc}") from exc
            out = self._public({**meta, "code": code}, include_code=True)
            return out

    def list(self, folder: str | None = None) -> dict[str, Any]:
        """List scripts (metadata only), optionally filtered to one folder."""
        with self._lock:
            entries = [m for m in self._index.values() if folder is None or m.get("folder") == folder]
            entries.sort(key=lambda m: (str(m.get("folder", "")), str(m.get("name", ""))))
            scripts = [self._public(m) for m in entries]
            folders: dict[str, int] = {}
            for m in self._index.values():
                f = str(m.get("folder", ""))
                folders[f] = folders.get(f, 0) + 1
            return {"root": str(self.root), "count": len(scripts), "folders": folders, "scripts": scripts}

    def delete(self, name: str, folder: str | None = None) -> dict[str, Any]:
        """Delete a script file and its index entry, returning the deleted metadata."""
        with self._lock:
            key, meta = self._resolve(name, folder)
            try:
                Path(meta["path"]).unlink(missing_ok=True)
            except OSError:
                pass
            self._index.pop(key, None)
            self._save_index()
            return self._public(meta)


def scripts_from_services(ctx: Any) -> ScriptLibrary:
    """Return the :class:`ScriptLibrary` attached to ``ctx.services`` or raise ``ToolError``."""
    from .tools.base import ToolError

    lib = getattr(getattr(ctx, "services", None), "scripts", None)
    if lib is None:
        raise ToolError("script_library_unavailable", "Script library is not available.")
    return lib
