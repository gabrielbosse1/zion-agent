"""Unified tool system: schema validation, registry, execution and results.

Every capability exposed to the reasoning LLM, to the UI and to sandboxed
Python code goes through a :class:`Tool`.  A tool has a strict JSON-Schema
subset (validated locally without external dependencies), documented side
effects, and a single handler function.  There is exactly **one**
implementation of each capability: the UI, the Python sandbox and future LLM
providers all call :meth:`ToolRegistry.execute`.

Categories:
    * ``observation`` – read cameras, depth, robot state, environment state.
    * ``control``     – move joints/pose, gripper, stop, emergency stop.
    * ``perception``  – run segmentation (SAM 3.1 or configured provider).
    * ``vla``         – delegate manipulation to a VLA backend.
    * ``task``        – persistent TODO/objective management.
    * ``code``        – controlled Python execution.
    * ``meta``        – tool discovery and simple waits.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import traceback
from dataclasses import dataclass, field, replace
from typing import Any, Callable

from ..cameras.base import CameraError

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


class ToolError(Exception):
    """Structured error raised by tool handlers.

    Attributes:
        code: Machine readable error code (``invalid_arguments``,
            ``robot_unavailable``, ``timeout`` ...).
        message: Human readable explanation.
        details: Optional JSON-serialisable context.
    """

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


def raise_robot_error(exc: Any) -> None:
    """Raise ``exc`` (a robot/camera-style error with ``code``/``message``/``details``) as a ``ToolError``.

    The one canonical conversion used by every tool module; adapters raise their
    own coded errors and tools re-raise them uniformly. Duck-typed on purpose:
    importing robot modules here would create a cycle.
    """
    raise ToolError(
        str(getattr(exc, "code", "robot_error")), str(getattr(exc, "message", exc)), getattr(exc, "details", None)
    )


# --------------------------------------------------------------------------- #
# JSON-Schema subset validation
# --------------------------------------------------------------------------- #

_TYPES: dict[str, Callable[[Any], bool]] = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
}


def validate_schema(value: Any, schema: dict[str, Any], path: str = "arguments") -> list[str]:
    """Validate ``value`` against a JSON-Schema subset.

    Supported keywords: ``type`` (string or list), ``properties``,
    ``required``, ``additionalProperties`` (bool), ``enum``, ``minimum``,
    ``maximum``, ``minLength``, ``maxLength``, ``minItems``, ``maxItems``,
    ``items``.  ``default`` values are applied by :func:`apply_defaults`.

    Returns:
        A list of readable error strings (empty when valid).
    """
    errors: list[str] = []
    if not isinstance(schema, dict):
        return errors
    t = schema.get("type")
    if t is not None:
        allowed = t if isinstance(t, list) else [t]
        if not any(_TYPES.get(a, lambda _v: True)(value) for a in allowed):
            errors.append(f"{path}: expected {'|'.join(allowed)}, got {type(value).__name__}")
            return errors
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: must be one of {schema['enum']!r}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: must be >= {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: must be <= {schema['maximum']}")
    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            errors.append(f"{path}: must have length >= {schema['minLength']}")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errors.append(f"{path}: must have length <= {schema['maxLength']}")
    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append(f"{path}: must have at least {schema['minItems']} items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"{path}: must have at most {schema['maxItems']} items")
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for i, item in enumerate(value):
                errors.extend(validate_schema(item, item_schema, f"{path}[{i}]"))
    if isinstance(value, dict):
        props: dict[str, Any] = schema.get("properties", {})
        if "minProperties" in schema and len(value) < int(schema["minProperties"]):
            errors.append(f"{path}: must have at least {schema['minProperties']} properties")
        for req in schema.get("required", []):
            if req not in value:
                errors.append(f"{path}: missing required property '{req}'")
        additional = schema.get("additionalProperties", True)
        for key, item in value.items():
            if key in props:
                errors.extend(validate_schema(item, props[key], f"{path}.{key}"))
            elif additional is False:
                errors.append(f"{path}: unexpected property '{key}'")
            elif isinstance(additional, dict):
                errors.extend(validate_schema(item, additional, f"{path}.{key}"))
    for comb in ("oneOf", "anyOf"):
        if comb in schema and isinstance(schema[comb], list):
            valid_count = sum(1 for sub in schema[comb] if not validate_schema(value, sub, path))
            if comb == "oneOf" and valid_count != 1:
                errors.append(f"{path}: must match exactly one schema in oneOf (matched {valid_count})")
            elif comb == "anyOf" and valid_count < 1:
                errors.append(f"{path}: must match at least one schema in anyOf")
    if "allOf" in schema and isinstance(schema["allOf"], list):
        for sub in schema["allOf"]:
            errors.extend(validate_schema(value, sub, path))
    return errors


def apply_defaults(value: Any, schema: dict[str, Any]) -> Any:
    """Return a copy of ``value`` with schema defaults filled in for objects.

    A number where the schema wants a text becomes a text. Qwen writes all values without quotes, so ``0`` could
    be either, and "Unknown robot '0'. Available arms: ..." helps a model more than "expected string, got int".
    """
    if not isinstance(schema, dict):
        return value
    if schema.get("type") == "string" and isinstance(value, (bool, int, float)):
        return json.dumps(value)
    if isinstance(value, dict):
        props: dict[str, Any] = schema.get("properties", {})
        out = dict(value)
        for key, sub in props.items():
            if key not in out and isinstance(sub, dict) and "default" in sub:
                out[key] = sub["default"]
            elif key in out:
                out[key] = apply_defaults(out[key], sub)
        return out
    return value


# --------------------------------------------------------------------------- #
# Tool context & services
# --------------------------------------------------------------------------- #


@dataclass
class Services:
    """Container of harness services passed to tool handlers.

    Using a plain container avoids circular imports between the tool modules
    and :class:`zion_agent.app.HarnessApp`.  All fields may be ``None`` when a
    subsystem is unavailable; handlers must check and raise ``ToolError``.
    """

    app: Any = None
    config: Any = None
    events: Any = None
    monitor: Any = None
    robot_provider: Callable[..., Any] | None = None
    cameras: Any = None
    perception: Any = None
    tracker: Any = None
    vla: Any = None
    todos: Any = None
    context: Any = None
    recorder: Any = None
    sandbox: Any = None
    scripts: Any = None
    data_dir: Any = None
    registry: Any = None


class ToolContext:
    """Execution context handed to every tool handler."""

    def __init__(
        self,
        services: Services,
        *,
        session_id: str = "",
        origin: str = "direct",
        script_config: Any = None,
        robot_selector: str | None = None,
    ):
        self.services = services
        self.session_id = session_id
        self.origin = origin  # "ui" | "python" | "llm" | "direct" | "test"
        # Optional arm namespace/robot selector for multi-robot systems.
        self.robot_selector = robot_selector
        # Isolated per-execution script configuration (see robots/end_effector.py).
        # None outside Code-as-Policy executions (tools use robot defaults).
        self.script_config = script_config
        # Per-object property memory: records what the policy has learned about an object
        # (fragility, slipperiness) so recovery tools can choose a gentle force without the
        # caller re-supplying max_force_n on every call.  Keyed by object id/label.
        self.object_properties: dict[str, dict[str, Any]] = {}

    def remember_object(self, object_id: str, **props: Any) -> None:
        """Record a property of an object for later recovery/force decisions."""
        if not object_id:
            return
        entry = self.object_properties.setdefault(str(object_id), {})
        for key, value in props.items():
            if value is not None:
                entry[key] = value

    def object_property(self, object_id: str, key: str, default: Any = None) -> Any:
        """Read a remembered property of an object, or ``default`` when unknown."""
        return self.object_properties.get(str(object_id), {}).get(key, default)

    # -- convenience accessors --------------------------------------------- #

    def emit(self, kind: str, data: dict[str, Any] | None = None, source: str = "tool") -> None:
        """Publish an event on the harness event bus (no-op when absent)."""
        if self.services.events is not None:
            from ..events import Event

            self.services.events.publish(Event(kind=kind, data=data or {}, source=source, session_id=self.session_id))

    def require_robot(self) -> Any:
        """Return the active robot (or selected arm) or raise a structured ``ToolError``.

        When ``robot_selector`` is set (from the optional ``robot`` tool
        argument), the provider resolves that arm namespace/robot id.  Unknown
        arm selectors preserve their structured error code (``unknown_arm``).
        """
        robot = None
        if self.services.robot_provider:
            try:
                if self.robot_selector is not None:
                    robot = self.services.robot_provider(self.robot_selector)
                else:
                    robot = self.services.robot_provider()
            except TypeError:
                robot = self.services.robot_provider()
            except Exception as exc:
                code = getattr(exc, "code", "robot_unavailable")
                msg = getattr(exc, "message", str(exc))
                details = getattr(exc, "details", None)
                raise ToolError(code, msg, details) from exc
        if robot is None:
            raise ToolError("robot_unavailable", "No robot is connected.")
        return robot

    def require_cameras(self) -> Any:
        """Return the camera manager or raise ``ToolError('cameras_unavailable')``."""
        if self.services.cameras is None:
            raise ToolError("cameras_unavailable", "Camera manager is not available.")
        return self.services.cameras

    def camera_or_default(self, camera: str) -> str:
        """The named camera, or the one this setup uses when none is named. Not every setup has ``overhead``."""
        if camera:
            return camera
        try:
            return self.require_cameras().default_camera()
        except CameraError as exc:
            raise ToolError(exc.code, exc.message, exc.details) from exc

    def require_perception(self) -> Any:
        """Return the perception manager or raise ``ToolError('perception_unavailable')``."""
        if self.services.perception is None:
            raise ToolError("perception_unavailable", "Perception manager is not available.")
        return self.services.perception

    def require_vla(self) -> Any:
        """Return the VLA manager or raise ``ToolError('vla_unavailable')``."""
        if self.services.vla is None:
            raise ToolError("vla_unavailable", "VLA manager is not available.")
        return self.services.vla

    def require_todos(self) -> Any:
        """Return the TODO manager or raise ``ToolError('task_manager_unavailable')``."""
        if self.services.todos is None:
            raise ToolError("task_manager_unavailable", "Task manager is not available.")
        return self.services.todos


# --------------------------------------------------------------------------- #
# Tool definition, result, registry
# --------------------------------------------------------------------------- #


@dataclass
class Tool:
    """A callable capability with a strict schema and documented side effects.

    Attributes:
        name: Unique snake_case identifier (used as function name in sandbox).
        description: What the tool does, for humans and LLM providers.
        category: One of the categories listed in the module docstring.
        input_schema: JSON-Schema subset describing keyword arguments.
        handler: ``callable(ctx: ToolContext, **args) -> dict``.
        side_effects: Human readable description of side effects ("" if none).
        timeout_s: Advisory timeout in seconds (handlers enforce deadlines).
        returns: Human readable description of the return payload.
        destructive: True for actions that change the physical world.
        exposed_to_sandbox: Whether sandboxed Python may call this tool.
        hidden: Not listed and not callable by a model or its scripts (interface and test helpers).
    """

    name: str
    description: str
    category: str
    handler: Callable[..., dict[str, Any]]
    input_schema: dict[str, Any] = field(
        default_factory=lambda: {"type": "object", "properties": {}, "additionalProperties": False}
    )
    side_effects: str = ""
    timeout_s: float | None = None
    returns: str = ""
    destructive: bool = False
    exposed_to_sandbox: bool = True
    hidden: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialisable model-facing description (without the handler)."""
        from ..sim2real import sanitize_tool_definition

        return sanitize_tool_definition(
            {
                "name": self.name,
                "description": self.description,
                "category": self.category,
                "input_schema": self.input_schema,
                "side_effects": self.side_effects,
                "timeout_s": self.timeout_s,
                "returns": self.returns,
                "destructive": self.destructive,
            }
        )

    def to_openai_tool(self) -> dict[str, Any]:
        """OpenAI ``tools`` entry for this tool (sanitized model-facing text)."""
        info = self.to_dict()
        return {
            "type": "function",
            "function": {
                "name": info["name"],
                "description": info["description"],
                "parameters": info["input_schema"],
            },
        }

    def to_anthropic_tool(self) -> dict[str, Any]:
        """Anthropic ``tools`` entry for this tool (sanitized model-facing text)."""
        info = self.to_dict()
        return {
            "name": info["name"],
            "description": info["description"],
            "input_schema": info["input_schema"],
        }

    def to_mcp_tool(self) -> dict[str, Any]:
        """MCP-style tool descriptor (sanitized model-facing text)."""
        info = self.to_dict()
        return {
            "name": info["name"],
            "description": info["description"],
            "inputSchema": info["input_schema"],
        }


@dataclass
class ToolResult:
    """Uniform result returned by every tool execution."""

    ok: bool
    tool: str
    data: dict[str, Any] = field(default_factory=dict)
    error: dict[str, Any] | None = None
    duration_ms: float = 0.0
    started_at: float = 0.0
    finished_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "tool": self.tool,
            "data": self.data,
            "error": self.error,
            "duration_ms": self.duration_ms,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }

    def to_json(self) -> str:
        """Compact JSON string (numpy-safe)."""
        from ..events import json_dumps

        return json_dumps(self.to_dict())


def _with_robot_choices(tool: Tool, names: tuple[str, ...]) -> Tool:
    """List the arms a tool can act on, and require the choice in the schema.

    Every arm-capable tool carries ``robot`` as a required argument whose enum is the robot's arms: one
    entry for a single-arm robot (``main``), one per arm for a multi-arm robot. Trajectories, training rows,
    evaluation and deployment all show this same schema for the same robot. The runtime still accepts a call
    without ``robot`` and uses the primary arm, so existing internal callers keep working.
    """
    props = tool.input_schema.get("properties", {})
    if props.get("robot") is None:
        return tool
    arms = list(names) or ["main"]
    listed = dict(props)
    listed["robot"] = {**ROBOT_SELECTOR, "enum": arms}
    required = list(tool.input_schema.get("required", []))
    if "robot" not in required:
        required.append("robot")
    return replace(tool, input_schema={**tool.input_schema, "properties": listed, "required": required})


def _without_required(schema: dict[str, Any], name: str) -> dict[str, Any]:
    """The schema with one argument no longer required (the runtime default applies to it)."""
    if name not in schema.get("required", []):
        return schema
    return {**schema, "required": [r for r in schema["required"] if r != name]}


ROBOT_SELECTOR = {
    "type": "string",
    "description": (
        "Optional arm/robot selector for multi-robot systems (e.g. 'left', 'right', 'main', or a full robot_id). "
        "Omit for the primary arm."
    ),
}


class ToolRegistry:
    """Thread-safe registry that validates and executes tools.

    Execution side effects:
        * Publishes ``tool.call`` before and ``tool.result`` after the handler.
        * Forwards ``tool.call``/``tool.result`` to the active dataset recorder.
        * Never raises for handler errors: they become ``ok=False`` results.
    """

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}
        self._conditions: dict[str, Callable[[], bool]] = {}
        # Arms to choose from in the listed tools. None: not known, so the argument is listed as registered.
        self.robot_names: Callable[[], tuple[str, ...]] | None = None
        self._lock = threading.RLock()

    # -- registration ------------------------------------------------------- #

    def register(self, tool: Tool, *, replace: bool = False) -> None:
        """Register a tool.  Raises ``ValueError`` on duplicates unless ``replace``."""
        if not tool.name or not tool.name.isidentifier():
            raise ValueError(f"Tool name must be a valid identifier, got {tool.name!r}")
        if tool.category not in {
            "observation",
            "control",
            "perception",
            "vla",
            "task",
            "code",
            "meta",
        }:
            raise ValueError(f"Unknown tool category {tool.category!r}")
        with self._lock:
            if tool.name in self._tools and not replace:
                raise ValueError(f"Tool {tool.name!r} is already registered")
            # Multi-robot selector: observation/control/perception/vla tools accept
            # an optional ``robot`` argument (arm id / robot id).  Inject it in
            # one place so handlers stay unchanged and all paths share resolution.
            if tool.category in {"observation", "control", "perception"} and tool.name != "execute_python":
                schema = tool.input_schema
                if isinstance(schema, dict) and schema.get("type") == "object":
                    props = schema.setdefault("properties", {})
                    props.setdefault("robot", ROBOT_SELECTOR)
            self._tools[tool.name] = tool

    def unregister(self, name: str) -> None:
        """Remove a tool if present."""
        with self._lock:
            self._tools.pop(name, None)

    def get(self, name: str) -> Tool | None:
        """Return the tool with ``name`` or ``None``."""
        with self._lock:
            return self._tools.get(name)

    def show_category_when(self, category: str, condition: Callable[[], bool]) -> None:
        """Hide a whole category from models while ``condition()`` is false, as if each tool were ``hidden``."""
        with self._lock:
            self._conditions[category] = condition

    def visible(self, tool: Tool) -> bool:
        """Whether a model may know and call this tool now."""
        condition = self._conditions.get(tool.category)
        return not tool.hidden and (condition is None or bool(condition()))

    def list(self, category: str | None = None, *, include_hidden: bool = False) -> list[Tool]:
        """List registered tools sorted by category then name."""
        with self._lock:
            tools = [t for t in self._tools.values() if category is None or t.category == category]
        tools = [t for t in tools if include_hidden or self.visible(t)]
        if self.robot_names is not None:
            names = self.robot_names()
            tools = [_with_robot_choices(t, names) for t in tools]
        return sorted(tools, key=lambda t: (t.category, t.name))

    def names(self, *, include_hidden: bool = False) -> list[str]:
        """Sorted tool names."""
        return [t.name for t in self.list(include_hidden=include_hidden)]

    def categories(self) -> dict[str, list[str]]:
        """Mapping category -> sorted tool names."""
        out: dict[str, list[str]] = {}
        for t in self.list():
            out.setdefault(t.category, []).append(t.name)
        return out

    def sandbox_tools(self) -> list[Tool]:
        """Tools that may be called from sandboxed Python code.

        Hidden helper tools are for the interface and tests: a script is written by a model.
        """
        return [t for t in self.list() if t.exposed_to_sandbox and t.category != "code"]

    # -- execution ---------------------------------------------------------- #

    def execute(
        self,
        name: str,
        arguments: dict[str, Any] | None,
        ctx: ToolContext | None = None,
        *,
        record: bool = True,
    ) -> ToolResult:
        """Validate arguments and execute a tool, capturing all errors.

        Args:
            name: Tool name.
            arguments: Keyword arguments mapping (``None`` treated as ``{}``).
            ctx: Execution context; a default context wrapping no services is
                created when omitted (handlers then report unavailable errors).
            record: Publish ``tool.call`` / ``tool.result`` events.

        Returns:
            :class:`ToolResult` – never raises for tool-level failures.
        """
        started = time.time()
        t0 = time.perf_counter()
        if ctx is None:
            ctx = ToolContext(Services())
        args: dict[str, Any] = {} if arguments is None else arguments
        tool = self.get(name)

        def _finish(ok: bool, data: dict[str, Any], error: dict[str, Any] | None) -> ToolResult:
            dur = (time.perf_counter() - t0) * 1000.0
            res = ToolResult(
                ok=ok,
                tool=name,
                data=data,
                error=error,
                duration_ms=round(dur, 2),
                started_at=started,
                finished_at=time.time(),
            )
            if record:
                ctx.emit(
                    "tool.result",
                    {
                        "tool": name,
                        "ok": ok,
                        "duration_ms": res.duration_ms,
                        "error": error,
                        "data_summary": _summarize(data),
                    },
                    source="tools",
                )
            # Dataset recording is event-driven: the recorder subscribes to the
            # event bus (see DatasetRecorder.attach), so there is exactly one path.
            return res

        from ..sim2real import MODEL_ORIGINS, sanitize_model_payload

        for_model = str(getattr(ctx, "origin", "")).lower() in MODEL_ORIGINS
        if tool is None or (for_model and not self.visible(tool)):
            err = ToolError("unknown_tool", f"Tool {name!r} is not registered.", {"available": self.names()})
            return _finish(False, {}, err.to_dict())
        if not isinstance(args, dict):
            err = ToolError("invalid_arguments", "Tool arguments must be a JSON object.")
            return _finish(False, {}, err.to_dict())

        if record:
            ctx.emit(
                "tool.call",
                {"tool": name, "arguments": _summarize(args), "origin": ctx.origin, "category": tool.category},
                source="tools",
            )

        known = tool.input_schema.get("properties", {})
        # Qwen sends an empty argument called "parameters" to tools that take none.
        given = {k: v for k, v in args.items() if k in known or v not in ("", None, {}, [])}
        prepared = apply_defaults(given, tool.input_schema)
        # ``robot`` is required in the model-facing schema; a call without it means the primary arm.
        errors = validate_schema(prepared, _without_required(tool.input_schema, "robot"))
        if errors:
            err = ToolError("invalid_arguments", "Tool argument validation failed.", {"errors": errors})
            return _finish(False, {}, err.to_dict())
        selector = prepared.pop("robot", None)
        old_selector = getattr(ctx, "robot_selector", None)
        if selector is not None:
            ctx.robot_selector = str(selector)
        try:
            data = tool.handler(ctx, **prepared)
            if data is None:
                data = {}
            if not isinstance(data, dict):
                data = {"result": data}
            # Model-facing contract: model/sandbox callers receive only
            # real-robot-observable fields; simulator bookkeeping fields are
            # stripped in one place (never in individual handlers).
            if for_model:
                data = sanitize_model_payload(data)
            return _finish(True, data, None)
        except ToolError as exc:
            return _finish(False, {}, sanitize_model_payload(exc.to_dict()) if for_model else exc.to_dict())
        except Exception as exc:  # defensive: unexpected handler bug
            logger.error("Tool %s crashed: %s\n%s", name, exc, traceback.format_exc())
            err = ToolError("internal_error", f"{type(exc).__name__}: {exc}")
            return _finish(False, {}, sanitize_model_payload(err.to_dict()) if for_model else err.to_dict())
        finally:
            if selector is not None:
                ctx.robot_selector = old_selector


def _summarize(obj: Any, max_str: int = 400, max_items: int = 12) -> Any:
    """Return a bounded, JSON-safe summary of ``obj`` for events/logs.

    Large values (base64 images, masks, long lists) are truncated with a marker
    so event logs never accumulate megabytes of redundant data in memory.
    """
    if isinstance(obj, str):
        if len(obj) > max_str:
            return obj[:max_str] + f"...<truncated {len(obj)} chars>"
        return obj
    if isinstance(obj, dict):
        out = {}
        for i, (k, v) in enumerate(obj.items()):
            if i >= max_items * 4:
                out["..."] = f"{len(obj) - i} more keys"
                break
            out[k] = _summarize(v, max_str, max_items)
        return out
    if isinstance(obj, (list, tuple)):
        items = [_summarize(v, max_str, max_items) for v in obj[:max_items]]
        if len(obj) > max_items:
            items.append(f"...<{len(obj) - max_items} more items>")
        return items
    if isinstance(obj, float):
        return round(obj, 6)
    if obj is None or isinstance(obj, (int, bool)):
        return obj
    return _summarize(str(obj), max_str, max_items)


CAMERA = {
    "type": "string",
    "description": "Camera id or alias from get_camera_list. Default: overhead if there is one, else another camera.",
}


def tool_schema(
    properties: dict[str, Any] | None = None,
    required: list[str] | None = None,
    *,
    additional: bool = False,
) -> dict[str, Any]:
    """Helper building an object schema with ``additionalProperties`` set."""
    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties or {},
        "additionalProperties": additional,
    }
    if required:
        schema["required"] = list(required)
    return schema


def prop(type_: str, description: str, **extra: Any) -> dict[str, Any]:
    """Helper building a property schema."""
    d: dict[str, Any] = {"type": type_, "description": description}
    d.update(extra)
    return d
