"""Long-horizon context management and structured compaction.

Motivation
----------
A long robotics task produces thousands of events (images, depth maps, tool
responses, retries).  Feeding all of them to a future reasoning LLM would
exhaust its context window.  Inspired by OpenCode's compaction approach, this
module keeps a **structured state** of the task alongside a deterministic
natural-language summary.  Compaction folds old execution history into a
digest while always preserving:

1. overall objective,
2. current task,
3. completed tasks,
4. remaining TODOs,
5. important observations,
6. relevant robot and environment state,
7. important tool outputs,
8. failures and recovery attempts,
9. important decisions,
10. relevant execution history.

The structured state is the source of truth (stored in SQLite via
:class:`~zion_agent.todo.TodoManager` state table); the summary text is
regenerated from it.  No LLM is required: compaction is deterministic and
works in Stage 1, and the same structure can later be summarised by an LLM.

Failure behaviour: compaction with no events is a no-op record; any issue
with the backing store is raised to the caller (the app logs and continues).
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any

from .config import ContextConfig
from .events import Event
from .tools.base import _summarize

STATE_KEY = "context_state"
LOG_KEY = "compaction_log"

# Event kinds that carry information worth keeping across compactions.
_OBSERVATION_KINDS = {"perception.result", "camera.captured", "environment.observed"}
# What happens to the application or the simulation is not something a robot can observe.
_NOT_FOR_MODELS = ("app.", "ui.", "simulation.", "testing.", "benchmark.", "robot.reset", "robot.simulation")
_INTERFACE_TOOLS = frozenset({"reset_simulation", "set_simulation_robot"})
_FAILURE_HINTS = ("error", "failed", "timeout", "cancelled", "estop")


def estimate_tokens(obj: Any) -> int:
    """Cheap heuristic token estimate (~4 characters per token).

    This is deliberately dependency-free.  When a real LLM provider reports
    token counts they take precedence; otherwise values derived from this
    function are labelled ``estimated`` in the UI and API.
    """
    if obj is None:
        return 0
    if isinstance(obj, str):
        return max(1, len(obj) // 4) if obj else 0
    if isinstance(obj, (int, float, bool)):
        return 1
    try:
        text = json.dumps(obj, default=str, ensure_ascii=False)
    except Exception:  # pragma: no cover
        text = str(obj)
    return max(1, len(text) // 4)


@dataclass
class ContextState:
    """Structured long-horizon state (the single source of truth for prompts).

    Attributes:
        objective: Overall natural-language objective.
        current_task: In-progress task dict (or ``None``).
        completed_tasks: Completed task dicts (id, title, verification).
        remaining_todos: Unfinished task tree (nested).
        important_observations: Bounded list of perception/camera observations.
        environment_state: Latest robot/environment summary.
        important_tool_outputs: Bounded list of significant tool results.
        failures_and_recoveries: Bounded list of failures/recovery attempts.
        decisions: Bounded list of important decisions.
        recent_events: Summaries of events since the last compaction.
        history_digest: Compressed digest of all earlier events
            (``counts_by_kind``, ``key_actions``, ``first_ts``, ``last_ts``).
        compacted_events: Total number of events folded by compactions.
        compactions: Number of compactions performed.
        updated_at: Last update timestamp.
    """

    objective: str = ""
    current_task: dict[str, Any] | None = None
    completed_tasks: list[dict[str, Any]] = field(default_factory=list)
    remaining_todos: list[dict[str, Any]] = field(default_factory=list)
    important_observations: list[dict[str, Any]] = field(default_factory=list)
    environment_state: dict[str, Any] = field(default_factory=dict)
    important_tool_outputs: list[dict[str, Any]] = field(default_factory=list)
    failures_and_recoveries: list[dict[str, Any]] = field(default_factory=list)
    decisions: list[dict[str, Any]] = field(default_factory=list)
    recent_events: list[dict[str, Any]] = field(default_factory=list)
    history_digest: dict[str, Any] = field(
        default_factory=lambda: {"counts_by_kind": {}, "key_actions": [], "first_ts": None, "last_ts": None}
    )
    compacted_events: int = 0
    compactions: int = 0
    updated_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ContextState":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in d.items() if k in known})


class ContextManager:
    """Maintains :class:`ContextState`, ingests events and compacts history.

    Args:
        todo_manager: Provides persistent state storage and TODO snapshots.
        config: Compaction thresholds and bounds.
        session_id: Current session id (informational).
    """

    def __init__(
        self,
        todo_manager: Any,
        config: ContextConfig | None = None,
        session_id: str = "",
    ):
        self.todos = todo_manager
        self.config = config or ContextConfig()
        self.session_id = session_id
        self._lock = threading.RLock()
        self.state: ContextState = self._load_or_init()
        self._sync_from_todos()

    # -- persistence -------------------------------------------------------- #

    def _load_or_init(self) -> ContextState:
        raw = self.todos.get_state(STATE_KEY)
        if isinstance(raw, dict):
            try:
                return ContextState.from_dict(raw)
            except Exception:  # pragma: no cover - corrupted state falls back
                pass
        return ContextState()

    def _persist(self) -> None:
        self.state.updated_at = time.time()
        self.todos.set_state(STATE_KEY, self.state.to_dict())

    def _sync_from_todos(self) -> None:
        """Refresh objective/tasks from the TODO manager (source of truth)."""
        snap = self.todos.snapshot()
        if snap["objective"]:
            self.state.objective = snap["objective"]
        self.state.completed_tasks = [
            {
                "id": t["id"],
                "title": t["title"],
                "status": t["status"],
                "verification_status": t["verification_status"],
                "verification_note": t["verification_note"],
                "completed_at": t["completed_at"],
            }
            for t in snap["completed"]
        ]
        remaining = self.todos.tree(include_completed=False)
        self.state.remaining_todos = remaining
        in_prog = [t for t in snap["remaining"] if t["status"] == "in_progress"]
        in_prog.sort(key=lambda t: (-t["priority"], t["order_index"]))
        self.state.current_task = {"id": in_prog[0]["id"], "title": in_prog[0]["title"]} if in_prog else None

    # -- ingestion ---------------------------------------------------------- #

    def ingest(self, event: Event | dict[str, Any]) -> None:
        """Fold one event into the structured state (bounded, never grows forever)."""
        if isinstance(event, Event):
            kind, source, data, ts = event.kind, event.source, event.data, event.ts
        else:
            kind = event.get("kind", "")
            source = event.get("source", "")
            data = event.get("data") or {}
            ts = float(event.get("ts", time.time()))
        if kind.startswith(_NOT_FOR_MODELS) or str(data.get("tool", "")) in _INTERFACE_TOOLS:
            return
        cfg = self.config
        summary = self._summarize_event(kind, source, data)
        with self._lock:
            st = self.state
            st.recent_events.append({"ts": ts, "kind": kind, "source": source, **summary})
            # Cap the in-memory recent list at a generous multiple of the keep window.
            cap = max(cfg.keep_recent_events * 4, 100)
            if len(st.recent_events) > cap:
                # Fold the excess into the digest immediately (counts only).
                excess = st.recent_events[: len(st.recent_events) - cap]
                st.recent_events = st.recent_events[-cap:]
                self._fold_into_digest(excess, fold_actions=False)

            if kind.startswith("tool.") or kind == "python.executed":
                if self._is_failure(kind, data):
                    self._add_bounded(
                        st.failures_and_recoveries,
                        {"ts": ts, "kind": kind, "summary": summary.get("summary", ""), **self._failure_info(data)},
                        cfg.max_failures,
                    )
                self._add_bounded(
                    st.important_tool_outputs,
                    {"ts": ts, "kind": kind, **summary},
                    cfg.max_tool_outputs,
                )
            if kind in _OBSERVATION_KINDS or kind.startswith("perception.") or kind.startswith("camera."):
                self._add_bounded(
                    st.important_observations,
                    {"ts": ts, "kind": kind, **summary},
                    cfg.max_observations,
                )
            if kind.startswith("robot.") or kind.startswith("environment.") or kind == "context.environment":
                self._update_environment(kind, data, ts)
            if kind == "context.decision" or kind == "agent.decision":
                self._add_bounded(
                    st.decisions,
                    {
                        "ts": ts,
                        "decision": str(data.get("decision", data.get("text", "")))[:1000],
                        "reason": str(data.get("reason", ""))[:1000],
                    },
                    cfg.max_decisions,
                )
            if kind.startswith("todo."):
                self._sync_from_todos()
            if kind == "vla.finished" or kind == "vla.failed" or kind == "vla.timed_out" or kind == "vla.cancelled":
                if kind != "vla.finished":
                    self._add_bounded(
                        st.failures_and_recoveries,
                        {"ts": ts, "kind": kind, **self._failure_info(data)},
                        cfg.max_failures,
                    )
                self._add_bounded(
                    st.important_tool_outputs,
                    {"ts": ts, "kind": kind, **summary},
                    cfg.max_tool_outputs,
                )
            self._persist()

    def _summarize_event(self, kind: str, source: str, data: dict[str, Any]) -> dict[str, Any]:
        """Build a compact, human-readable summary of an event."""
        summary = ""
        detail: dict[str, Any] = {}
        if kind == "tool.call":
            summary = f"call {data.get('tool')}({_short_args(data.get('arguments'))})"
            detail["tool"] = data.get("tool")
        elif kind == "tool.result":
            if data.get("ok"):
                summary = f"{data.get('tool')} ok in {data.get('duration_ms', 0):.0f} ms"
            else:
                err = data.get("error") or {}
                summary = f"{data.get('tool')} FAILED: {err.get('code')}: {err.get('message')}"
            detail["tool"] = data.get("tool")
            detail["ok"] = bool(data.get("ok"))
            detail["data_summary"] = _summarize(data.get("data_summary"), max_str=220, max_items=6)
        elif kind == "python.executed":
            code = str(data.get("code", ""))
            summary = f"python exec ({len(code)} chars) -> {'ok' if data.get('ok') else 'FAILED'}"
            detail["ok"] = bool(data.get("ok"))
            detail["code_excerpt"] = code[:200]
        elif kind.startswith("robot."):
            summary = f"{kind}: {json.dumps(_summarize(data, max_str=140, max_items=8), default=str)[:300]}"
        elif kind.startswith("perception."):
            prompts = data.get("prompts")
            n = data.get("instance_count", data.get("count"))
            summary = f"{kind}: prompts={prompts} instances={n}"
            detail["provider"] = data.get("provider")
            detail["prompts"] = prompts
            detail["instance_count"] = n
        elif kind.startswith("vla."):
            summary = (
                f"{kind}: task={str(data.get('task', ''))[:120]!r} state={data.get('state')} "
                f"execution={data.get('execution_id', '')}"
            )
        elif kind.startswith("todo."):
            summary = f"{kind}: {data.get('task', {}).get('title') or data.get('action') or ''}"[:200]
        elif kind == "context.compacted":
            summary = f"context compacted ({data.get('events_compacted')} events folded)"
        elif kind == "error":
            summary = f"ERROR: {data.get('message', data.get('error', ''))}"[:300]
        else:
            summary = f"{kind}: {json.dumps(_summarize(data, max_str=120, max_items=5), default=str)[:240]}"
        return {"summary": summary, **detail}

    @staticmethod
    def _is_failure(kind: str, data: dict[str, Any]) -> bool:
        if kind == "tool.result":
            return not data.get("ok", True)
        if kind == "python.executed":
            return not data.get("ok", True)
        state = str(data.get("state", "")).lower()
        return any(h in state for h in _FAILURE_HINTS)

    @staticmethod
    def _failure_info(data: dict[str, Any]) -> dict[str, Any]:
        err = data.get("error")
        info: dict[str, Any] = {}
        if isinstance(err, dict):
            info["error"] = f"{err.get('code')}: {err.get('message')}"
        elif err:
            info["error"] = str(err)[:300]
        for key in ("tool", "state", "message", "execution_id", "task"):
            if key in data:
                info[key] = _summarize(data[key], max_str=160, max_items=4)
        return info

    @staticmethod
    def _add_bounded(lst: list[dict[str, Any]], item: dict[str, Any], max_len: int) -> None:
        """Append ``item`` to ``lst``, collapsing consecutive duplicates and bounding length."""
        if lst:
            last = lst[-1]
            # Collapse consecutive identical events (same kind and summary) into a count.
            if last.get("summary") == item.get("summary") and last.get("kind") == item.get("kind"):
                last["count"] = int(last.get("count", 1)) + 1
                if "ts" in item:
                    last["ts"] = item["ts"]
                return
        lst.append(item)
        if len(lst) > max_len:
            del lst[: len(lst) - max_len]

    def _update_environment(self, kind: str, data: dict[str, Any], ts: float) -> None:
        env = self.state.environment_state
        brief = _summarize(data, max_str=160, max_items=10)
        if isinstance(brief, dict):
            env["last_event"] = {"ts": ts, "kind": kind, "data": brief}
        if kind in ("robot.connected", "robot.state", "robot.command", "environment.observed"):
            env.setdefault("robot", {})
            if isinstance(brief, dict):
                for key in (
                    "robot_id",
                    "name",
                    "robot",
                    "joints",
                    "joint_positions_deg",
                    "gripper_open_percent",
                    "tcp_pose",
                    "reached",
                ):
                    if key in brief:
                        env["robot"][key] = brief[key]

    # -- compaction --------------------------------------------------------- #

    def needs_compaction(self) -> bool:
        """True when the configured event threshold has been reached."""
        with self._lock:
            return len(self.state.recent_events) >= self.config.max_events_before_compaction

    def maybe_compact(self) -> dict[str, Any] | None:
        """Compact automatically if :meth:`needs_compaction`; returns the record or None."""
        if self.needs_compaction():
            return self.compact(trigger="auto")
        return None

    def _fold_into_digest(self, events: list[dict[str, Any]], *, fold_actions: bool = True) -> None:
        """Fold summarized events into the bounded history digest."""
        d = self.state.history_digest
        counts: dict[str, int] = d.setdefault("counts_by_kind", {})
        for e in events:
            k = e.get("kind", "unknown")
            counts[k] = int(counts.get(k, 0)) + 1
            ts = e.get("ts")
            if ts is not None:
                if d.get("first_ts") is None or ts < d["first_ts"]:
                    d["first_ts"] = ts
                if d.get("last_ts") is None or ts > d["last_ts"]:
                    d["last_ts"] = ts
            if fold_actions:
                self._add_key_action(e)
        # Keep the digest's action list bounded (newest matter most).
        actions = d.get("key_actions", [])
        if len(actions) > 40:
            d["key_actions"] = actions[-40:]

    def _add_key_action(self, e: dict[str, Any]) -> None:
        kind = e.get("kind", "")
        significant = (
            kind
            in (
                "tool.result",
                "python.executed",
                "vla.finished",
                "vla.failed",
                "vla.timed_out",
                "vla.cancelled",
                "todo.completed",
                "todo.failed",
                "todo.added",
                "error",
            )
            or (kind.startswith("perception.") and e.get("provider") is not None)
            or kind in ("robot.command", "robot.emergency_stop", "robot.connected")
        )
        if not significant:
            return
        actions = self.state.history_digest.setdefault("key_actions", [])
        entry = {"ts": e.get("ts"), "kind": kind, "summary": e.get("summary", "")[:240]}
        if e.get("ok") is False:
            entry["ok"] = False
        if actions and actions[-1].get("summary") == entry["summary"] and actions[-1].get("kind") == kind:
            actions[-1]["count"] = int(actions[-1].get("count", 1)) + 1
            return
        actions.append(entry)

    def compact(self, trigger: str = "manual") -> dict[str, Any]:
        """Fold recent events into the history digest and persist the state.

        Returns:
            A compaction record with ``id``, timestamps, ``events_compacted``,
            ``tokens_before``, ``tokens_after``, the summary text and the
            structured state snapshot.
        """
        cfg = self.config
        with self._lock:
            self._sync_from_todos()
            st = self.state
            before = estimate_tokens(self._prompt_payload())
            folded = list(st.recent_events)
            self._fold_into_digest(folded, fold_actions=True)
            # Keep a short tail of the most recent events for continuity.
            keep = max(0, int(cfg.keep_recent_events))
            st.recent_events = folded[-keep:] if keep else []
            st.compacted_events += len(folded) - len(st.recent_events)
            st.compactions += 1
            st.updated_at = time.time()
            summary_text = self._render_summary()
            after = estimate_tokens(self._prompt_payload())
            record = {
                "id": "cmp_" + uuid.uuid4().hex[:10],
                "ts": st.updated_at,
                "trigger": trigger,
                "events_compacted": len(folded) - len(st.recent_events),
                "recent_kept": len(st.recent_events),
                "total_compacted_events": st.compacted_events,
                "tokens_before": before,
                "tokens_after": after,
                "summary_text": summary_text,
                "state": st.to_dict(),
            }
            log = self.todos.get_state(LOG_KEY, [])
            if not isinstance(log, list):
                log = []
            log.append({k: v for k, v in record.items() if k != "state"})
            self.todos.set_state(LOG_KEY, log[-10:])
            self._persist()
        return record

    def compaction_log(self) -> list[dict[str, Any]]:
        """Return the most recent compaction records (without state snapshots)."""
        log = self.todos.get_state(LOG_KEY, [])
        return log if isinstance(log, list) else []

    # -- rendering / prompt payload ---------------------------------------- #

    def _prompt_payload(self) -> dict[str, Any]:
        """The subset of state that would be sent to a reasoning model."""
        st = self.state
        return {
            "objective": st.objective,
            "current_task": st.current_task,
            "completed_tasks": st.completed_tasks,
            "remaining_todos": st.remaining_todos,
            "important_observations": st.important_observations,
            "environment_state": st.environment_state,
            "important_tool_outputs": st.important_tool_outputs,
            "failures_and_recoveries": st.failures_and_recoveries,
            "decisions": st.decisions,
            "history_digest": st.history_digest,
            "recent_events": st.recent_events,
        }

    def prompt_payload(self) -> dict[str, Any]:
        """Public accessor for the structured prompt payload (thread-safe copy)."""
        with self._lock:
            return json.loads(json.dumps(self._prompt_payload(), default=str))

    def estimated_tokens(self) -> int:
        """Estimated token count of the structured prompt payload."""
        with self._lock:
            return estimate_tokens(self._prompt_payload())

    def summary_text(self) -> str:
        """Render the natural-language summary of the current structured state."""
        with self._lock:
            self._sync_from_todos()
            return self._render_summary()

    def _render_summary(self) -> str:
        st = self.state
        lines: list[str] = ["# Task Context Summary"]
        lines.append(f"## Objective\n{st.objective or '(none set)'}")
        lines.append("## Current Task")
        if st.current_task:
            lines.append(f"- {st.current_task['id']}: {st.current_task['title']}")
        else:
            lines.append("- (none in progress)")
        lines.append("## Completed Tasks")
        if st.completed_tasks:
            for t in st.completed_tasks:
                lines.append(f"- {t['id']}: {t['title']} [{t.get('verification_status', 'n/a')}]")
        else:
            lines.append("- (none)")
        lines.append("## Remaining TODOs")
        lines.append(self.todos.render_text(include_completed=False) or "- (none)")
        lines.append("## Important Observations")
        if st.important_observations:
            for o in st.important_observations[-self.config.max_observations :]:
                lines.append(
                    f"- [{o.get('kind')}] {o.get('summary', '')}" + (f" (x{o['count']})" if o.get("count") else "")
                )
        else:
            lines.append("- (none)")
        lines.append("## Environment State")
        lines.append("```json\n" + json.dumps(st.environment_state, default=str, indent=1)[:2000] + "\n```")
        lines.append("## Important Tool Outputs")
        if st.important_tool_outputs:
            for t in st.important_tool_outputs[-self.config.max_tool_outputs :]:
                lines.append(f"- {t.get('summary', '')}" + (f" (x{t['count']})" if t.get("count") else ""))
        else:
            lines.append("- (none)")
        lines.append("## Failures and Recoveries")
        if st.failures_and_recoveries:
            for f in st.failures_and_recoveries[-self.config.max_failures :]:
                lines.append(
                    f"- [{f.get('kind')}] {f.get('summary', '')}" + (f" (x{f['count']})" if f.get("count") else "")
                )
        else:
            lines.append("- (none)")
        lines.append("## Important Decisions")
        if st.decisions:
            for d in st.decisions[-self.config.max_decisions :]:
                lines.append(f"- {d.get('decision', '')}" + (f" — {d['reason']}" if d.get("reason") else ""))
        else:
            lines.append("- (none)")
        lines.append("## Execution History Digest")
        d = st.history_digest
        if d.get("counts_by_kind"):
            counts = ", ".join(f"{k}={v}" for k, v in sorted(d["counts_by_kind"].items()))
            lines.append(f"- Events folded: {st.compacted_events} ({counts})")
            for a in d.get("key_actions", [])[-20:]:
                lines.append(f"- {a.get('summary', '')}" + (f" (x{a['count']})" if a.get("count") else ""))
        else:
            lines.append("- (nothing compacted yet)")
        lines.append("## Recent Events")
        if st.recent_events:
            for e in st.recent_events[-self.config.keep_recent_events :]:
                lines.append(f"- [{e.get('kind')}] {e.get('summary', '')}")
        else:
            lines.append("- (none)")
        return "\n".join(lines)

    # -- restart support ---------------------------------------------------- #

    def resume(self) -> dict[str, Any]:
        """Reload state from disk and resynchronise with the TODO manager.

        Used after an application restart so a long-horizon task continues
        with the same objective, TODO list, observations and failures.
        """
        with self._lock:
            self.state = self._load_or_init()
            self._sync_from_todos()
            self._persist()
            return {
                "objective": self.state.objective,
                "compactions": self.state.compactions,
                "recent_events": len(self.state.recent_events),
                "compacted_events": self.state.compacted_events,
                "remaining_todos": len(self.state.remaining_todos),
            }


def _short_args(args: Any, limit: int = 120) -> str:
    """Compact one-line representation of tool arguments for summaries."""
    if not isinstance(args, dict):
        return ""
    s = ", ".join(f"{k}={json.dumps(v, default=str)[:40]}" for k, v in list(args.items())[:5])
    return s[:limit]
