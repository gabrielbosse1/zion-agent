"""Version identifiers for reproducible agent/testing sessions.

Prompt text, tool schemas, robot configuration and model settings are hashed so a
recorded interaction or training sample can always be tied to the exact harness
version that produced it.  Hashes are deterministic JSON-SHA256 prefixes.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any


def _digest(obj: Any) -> str:
    text = json.dumps(obj, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def tool_schemas(registry: Any) -> list[dict[str, Any]]:
    """Serialisable definitions of all visible tools (without handlers)."""
    return [t.to_dict() for t in registry.list()]


def version_bundle(app: Any, *, system_prompt: str | None = None) -> dict[str, Any]:
    """Return version identifiers for prompt, tools, config, robot and models.

    Args:
        app: :class:`~zion_agent.app.HarnessApp` (or a lightweight test double with
            ``config``, ``tool_registry`` and optionally ``environment_snapshot``).
        system_prompt: Optional rendered system prompt to hash; when omitted the
            static base prompt is hashed.

    Returns:
        Dict with ``harness_version``, ``stage``, ``prompt_sha256``,
        ``tools_sha256``, ``config_sha256``, ``robot_id``, ``scene`` and
        ``models`` (provider names/model ids only; never credentials).
    """
    from ..agent.prompts import SYSTEM_PROMPT
    from ..version_info import STAGE, VERSION

    cfg = getattr(app, "config", None)
    registry = getattr(app, "tool_registry", None)
    tools = tool_schemas(registry) if registry is not None else []
    prompt = SYSTEM_PROMPT if system_prompt is None else str(system_prompt)
    robot = getattr(app, "robot", None)
    engine = getattr(app, "engine", None)
    cfg_dict: dict[str, Any] = {}
    if cfg is not None:
        try:
            cfg_dict = cfg.to_dict()
        except Exception:
            cfg_dict = {}
        # Never hash credential-like fields; config stores only env var names, but be defensive.
        for forbidden in ("api_key", "token", "password", "secret"):
            cfg_dict.pop(forbidden, None)
    models: dict[str, Any] = {}
    llm = getattr(app, "llm", None)
    if llm is not None:
        try:
            st = llm.status()
            models["llm"] = {
                "provider": (st.get("provider") or {}).get("name"),
                "model": (st.get("provider") or {}).get("model"),
                "context_window": st.get("context_window"),
            }
        except Exception:
            pass
    perception = getattr(app, "perception", None)
    if perception is not None:
        try:
            st = perception.status()
            models["perception"] = {
                "provider": st.get("provider"),
                "model_id": st.get("model_id"),
                "backend_kind": st.get("backend_kind"),
                "is_sam31": bool(st.get("is_sam31")),
            }
        except Exception:
            pass
    vla = getattr(app, "vla", None)
    if vla is not None:
        try:
            st = vla.status()
            models["vla"] = {
                "backend": st.get("backend"),
                "kind": st.get("kind"),
                "is_smolvla": bool(st.get("is_smolvla")),
            }
        except Exception:
            pass
    return {
        "harness_version": VERSION,
        "stage": STAGE,
        "prompt_sha256": _digest(prompt),
        "tools_sha256": _digest(tools),
        "config_sha256": _digest(cfg_dict),
        "robot_id": getattr(robot, "robot_id", None) or (getattr(cfg, "robot", "") if cfg else ""),
        "robot_kind": getattr(robot, "kind", None),
        "scene": getattr(engine, "scene", None),
        "models": models,
    }
