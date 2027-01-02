"""Persistent long-horizon task (TODO) management.

The task list is the agent's durable plan.  It is stored in SQLite so that an
interrupted long-horizon task can be resumed after an application restart.

Features:
    * create / update / complete / fail / reopen / delete tasks,
    * subtasks (``parent_id``) and dependency tracking (``depends_on``),
    * manual ordering (``order_index`` + :meth:`TodoManager.reorder`),
    * verification status separate from execution status,
    * failure recording (count + last error) for recovery reasoning,
    * a structured :meth:`TodoManager.snapshot` used by context compaction
      and the future LLM prompt,
    * a generic key/value table (:class:`PersistentState`) for objective and
      context state.

All public methods are thread-safe (single re-entrant lock around one SQLite
connection in WAL mode).
"""

from __future__ import annotations

import json
import threading
import time
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


class TodoError(Exception):
    """Error raised for invalid task operations.

    Attributes:
        code: Machine readable code (``not_found``, ``invalid``,
            ``dependency_not_met``, ``cycle``).
    """

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


VALID_STATUSES = ("pending", "in_progress", "completed", "failed", "blocked", "cancelled")
VALID_VERIFICATION = ("not_required", "unverified", "verified", "failed")


@dataclass
class Task:
    """A single TODO item.

    Attributes:
        id: Short unique identifier.
        title: Short imperative title.
        description: Optional detail.
        status: One of :data:`VALID_STATUSES`.
        priority: Higher numbers are more urgent (default 0).
        order_index: Sort key among siblings (ascending).
        parent_id: Parent task id for subtasks.
        depends_on: Task ids that must complete before this task starts.
        verification_required: Whether completion needs explicit verification.
        verification_status: One of :data:`VALID_VERIFICATION`.
        verification_note: Evidence / note from verifier.
        failure_count: Number of recorded failures.
        last_error: Most recent failure message.
        created_at / updated_at / completed_at: Unix timestamps.
        metadata: Arbitrary JSON-serialisable extra data.
    """

    id: str
    title: str
    description: str = ""
    status: str = "pending"
    priority: int = 0
    order_index: float = 0.0
    parent_id: str | None = None
    depends_on: list[str] = field(default_factory=list)
    verification_required: bool = False
    verification_status: str = "not_required"
    verification_note: str = ""
    failure_count: int = 0
    last_error: str = ""
    created_at: float = 0.0
    updated_at: float = 0.0
    completed_at: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TodoManager:
    """SQLite-backed persistent task manager.

    Args:
        db_path: Path to the SQLite database (shared file with context state).
        on_change: Optional callback invoked with ``(action, task_dict)`` after
            every mutation so the UI/event log can react.
    """

    def __init__(self, db_path: str | Path, on_change: Callable[[str, dict[str, Any]], None] | None = None):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._on_change = on_change
        self._conn = self._connect()
        self._init_schema()

    # -- infrastructure ----------------------------------------------------- #

    def _connect(self):
        import sqlite3

        conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'pending',
                    priority INTEGER NOT NULL DEFAULT 0,
                    order_index REAL NOT NULL DEFAULT 0,
                    parent_id TEXT,
                    depends_on TEXT NOT NULL DEFAULT '[]',
                    verification_required INTEGER NOT NULL DEFAULT 0,
                    verification_status TEXT NOT NULL DEFAULT 'not_required',
                    verification_note TEXT NOT NULL DEFAULT '',
                    failure_count INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    completed_at REAL,
                    metadata TEXT NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS idx_tasks_parent ON tasks(parent_id);
                CREATE TABLE IF NOT EXISTS state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        """Close the SQLite connection."""
        with self._lock:
            try:
                self._conn.close()
            except Exception:  # pragma: no cover
                pass

    def _notify(self, action: str, task: dict[str, Any]) -> None:
        if self._on_change is not None:
            try:
                self._on_change(action, task)
            except Exception:  # pragma: no cover - callbacks must not break state
                pass

    def _row_to_task(self, row: Any) -> Task:
        return Task(
            id=row["id"],
            title=row["title"],
            description=row["description"],
            status=row["status"],
            priority=int(row["priority"]),
            order_index=float(row["order_index"]),
            parent_id=row["parent_id"],
            depends_on=json.loads(row["depends_on"] or "[]"),
            verification_required=bool(row["verification_required"]),
            verification_status=row["verification_status"],
            verification_note=row["verification_note"],
            failure_count=int(row["failure_count"]),
            last_error=row["last_error"],
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
            completed_at=row["completed_at"],
            metadata=json.loads(row["metadata"] or "{}"),
        )

    def _get(self, task_id: str) -> Task:
        row = self._conn.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
        if row is None:
            raise TodoError("not_found", f"Task {task_id!r} does not exist.")
        return self._row_to_task(row)

    def _save(self, task: Task) -> None:
        self._conn.execute(
            """
            UPDATE tasks SET title=?, description=?, status=?, priority=?, order_index=?,
                parent_id=?, depends_on=?, verification_required=?, verification_status=?,
                verification_note=?, failure_count=?, last_error=?, updated_at=?,
                completed_at=?, metadata=? WHERE id=?
            """,
            (
                task.title,
                task.description,
                task.status,
                task.priority,
                task.order_index,
                task.parent_id,
                json.dumps(task.depends_on),
                int(task.verification_required),
                task.verification_status,
                task.verification_note,
                task.failure_count,
                task.last_error,
                task.updated_at,
                task.completed_at,
                json.dumps(task.metadata),
                task.id,
            ),
        )
        self._conn.commit()

    # -- queries ------------------------------------------------------------ #

    def get_task(self, task_id: str) -> dict[str, Any]:
        """Return one task as a dict; raises :class:`TodoError` if missing."""
        with self._lock:
            return self._get(task_id).to_dict()

    def list_tasks(
        self,
        status: str | None = None,
        include_completed: bool = True,
        parent_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """List tasks sorted by ``order_index`` then priority (desc).

        Args:
            status: Filter by exact status.
            include_completed: When False, hides ``completed``/``cancelled``.
            parent_id: When given, only direct children of this task.
        """
        sql = "SELECT * FROM tasks WHERE 1=1"
        params: list[Any] = []
        if status:
            sql += " AND status=?"
            params.append(status)
        if not include_completed:
            sql += " AND status NOT IN ('completed','cancelled')"
        if parent_id is not None:
            sql += " AND parent_id=?"
            params.append(parent_id)
        sql += " ORDER BY order_index ASC, priority DESC, created_at ASC"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [self._row_to_task(r).to_dict() for r in rows]

    def tree(self, include_completed: bool = True) -> list[dict[str, Any]]:
        """Return tasks as a nested tree (each task gets a ``children`` list)."""
        with self._lock:
            tasks = self.list_tasks(include_completed=include_completed)
        by_id = {t["id"]: {**t, "children": []} for t in tasks}
        roots: list[dict[str, Any]] = []
        for t in tasks:
            node = by_id[t["id"]]
            parent = by_id.get(t["parent_id"]) if t["parent_id"] else None
            if parent is not None:
                parent["children"].append(node)
            else:
                roots.append(node)
        return roots

    def next_actionable(self) -> list[dict[str, Any]]:
        """Pending/in-progress tasks whose dependencies are all completed.

        Sorted by priority (desc) then ``order_index``; tasks that are blocked
        only by unfinished dependencies are excluded and visible via
        :meth:`blocked_tasks`.
        """
        with self._lock:
            tasks = self.list_tasks(include_completed=False)
            all_tasks = {t["id"]: t for t in self.list_tasks()}
        out = []
        for t in tasks:
            if t["status"] == "blocked":
                continue
            deps = t["depends_on"]
            if all(all_tasks.get(d, {}).get("status") == "completed" for d in deps):
                out.append(t)
        out.sort(key=lambda t: (-t["priority"], t["order_index"]))
        return out

    def blocked_tasks(self) -> list[dict[str, Any]]:
        """Unfinished tasks that still have incomplete dependencies."""
        with self._lock:
            tasks = self.list_tasks(include_completed=False)
            all_tasks = {t["id"]: t for t in self.list_tasks()}
        return [t for t in tasks if any(all_tasks.get(d, {}).get("status") != "completed" for d in t["depends_on"])]

    def counts(self) -> dict[str, int]:
        """Counts per status plus ``total`` and ``verification_pending``."""
        out = {s: 0 for s in VALID_STATUSES}
        with self._lock:
            rows = self._conn.execute("SELECT status, COUNT(*) AS c FROM tasks GROUP BY status").fetchall()
            pend = self._conn.execute(
                "SELECT COUNT(*) AS c FROM tasks WHERE status='completed' AND verification_status='unverified'"
            ).fetchone()["c"]
        for r in rows:
            out[r["status"]] = int(r["c"])
        out["total"] = sum(out[s] for s in VALID_STATUSES)
        out["verification_pending"] = int(pend)
        return out

    def snapshot(self) -> dict[str, Any]:
        """Structured snapshot for context compaction and LLM prompts.

        Contains objective, task tree, completed list, remaining list, counts
        and the next actionable tasks.
        """
        objective = self.get_state("objective", "")
        return {
            "objective": objective,
            "counts": self.counts(),
            "tree": self.tree(include_completed=True),
            "completed": [t for t in self.list_tasks(status="completed")],
            "remaining": self.list_tasks(include_completed=False),
            "next_actionable": [t["id"] for t in self.next_actionable()],
            "generated_at": time.time(),
        }

    def render_text(self, include_completed: bool = True) -> str:
        """Render the TODO tree as compact indented text for prompts."""
        lines: list[str] = []
        marks = {
            "pending": "[ ]",
            "in_progress": "[~]",
            "completed": "[x]",
            "failed": "[!]",
            "blocked": "[b]",
            "cancelled": "[-]",
        }

        def walk(nodes: list[dict[str, Any]], depth: int) -> None:
            for n in nodes:
                if not include_completed and n["status"] in ("completed", "cancelled"):
                    continue
                extra = ""
                if n["depends_on"]:
                    extra += f" deps={','.join(n['depends_on'])}"
                if n["verification_status"] == "unverified":
                    extra += " (needs verification)"
                if n["status"] == "failed" and n["last_error"]:
                    extra += f" error={n['last_error'][:80]!r}"
                lines.append(f"{'  ' * depth}{marks.get(n['status'], '[?]')} {n['id']} {n['title']}{extra}")
                walk(n["children"], depth + 1)

        walk(self.tree(include_completed=include_completed), 0)
        return "\n".join(lines)

    # -- mutations ---------------------------------------------------------- #

    def add_task(
        self,
        title: str,
        description: str = "",
        parent_id: str | None = None,
        depends_on: list[str] | None = None,
        priority: int = 0,
        verification_required: bool = False,
        metadata: dict[str, Any] | None = None,
        task_id: str | None = None,
    ) -> dict[str, Any]:
        """Create a task and return it.

        Raises:
            TodoError: ``invalid`` for empty titles or unknown parent,
                ``not_found`` for unknown dependencies.
        """
        title = (title or "").strip()
        if not title:
            raise TodoError("invalid", "Task title must not be empty.")
        deps = list(dict.fromkeys(depends_on or []))
        now = time.time()
        with self._lock:
            if parent_id is not None:
                self._get(parent_id)
            for d in deps:
                self._get(d)
            row = self._conn.execute(
                "SELECT COALESCE(MAX(order_index), 0) AS m FROM tasks WHERE parent_id IS ?",
                (parent_id,),
            ).fetchone()
            order = float(row["m"]) + 1.0
            # Deterministic ids (sequence + content digest): replaying the same calls must
            # reproduce the same id, or training prompts stop matching deployment prompts.
            seq = 1 + max(
                (
                    int(row_id[1:].split("_", 1)[0])
                    for row_id in (r[0] for r in self._conn.execute("SELECT id FROM tasks"))
                    if row_id[1:].split("_", 1)[0].isdigit()
                ),
                default=0,
            )
            material = f"{title}\n{description or ''}"
            digest = f"{zlib.crc32(material.encode()) & 0xFFFFFF:06x}"
            tid = task_id or f"t{seq}_{digest}"
            task = Task(
                id=tid,
                title=title,
                description=description,
                priority=int(priority),
                order_index=order,
                parent_id=parent_id,
                depends_on=deps,
                verification_required=bool(verification_required),
                verification_status="unverified" if verification_required else "not_required",
                created_at=now,
                updated_at=now,
                metadata=dict(metadata or {}),
            )
            self._conn.execute(
                """
                INSERT INTO tasks (id, title, description, status, priority, order_index, parent_id,
                    depends_on, verification_required, verification_status, verification_note,
                    failure_count, last_error, created_at, updated_at, completed_at, metadata)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    task.id,
                    task.title,
                    task.description,
                    task.status,
                    task.priority,
                    task.order_index,
                    task.parent_id,
                    json.dumps(task.depends_on),
                    int(task.verification_required),
                    task.verification_status,
                    task.verification_note,
                    task.failure_count,
                    task.last_error,
                    task.created_at,
                    task.updated_at,
                    task.completed_at,
                    json.dumps(task.metadata),
                ),
            )
            self._conn.commit()
            result = task.to_dict()
        self._notify("added", result)
        return result

    def add_subtask(self, parent_id: str, title: str, **kwargs: Any) -> dict[str, Any]:
        """Convenience wrapper around :meth:`add_task` with ``parent_id``."""
        return self.add_task(title, parent_id=parent_id, **kwargs)

    def update_task(self, task_id: str, **fields: Any) -> dict[str, Any]:
        """Update mutable fields of a task.

        Allowed fields: ``title``, ``description``, ``priority``,
        ``depends_on``, ``parent_id``, ``verification_required``,
        ``verification_note``, ``metadata``.  Status changes should go through
        the dedicated transition methods.
        """
        allowed = {
            "title",
            "description",
            "priority",
            "depends_on",
            "parent_id",
            "verification_required",
            "verification_note",
            "metadata",
        }
        unknown = set(fields) - allowed
        if unknown:
            raise TodoError("invalid", f"Cannot update fields: {sorted(unknown)}")
        with self._lock:
            task = self._get(task_id)
            if "title" in fields:
                title = str(fields["title"]).strip()
                if not title:
                    raise TodoError("invalid", "Task title must not be empty.")
                task.title = title
            if "description" in fields:
                task.description = str(fields["description"])
            if "priority" in fields:
                task.priority = int(fields["priority"])
            if "depends_on" in fields:
                deps = list(dict.fromkeys(fields["depends_on"] or []))
                for d in deps:
                    if d == task_id:
                        raise TodoError("invalid", "A task cannot depend on itself.")
                    self._get(d)
                task.depends_on = deps
            if "parent_id" in fields:
                new_parent = fields["parent_id"]
                if new_parent is not None:
                    self._get(new_parent)
                    self._check_not_descendant(task_id, new_parent)
                task.parent_id = new_parent
            if "verification_required" in fields:
                task.verification_required = bool(fields["verification_required"])
                if not task.verification_required:
                    task.verification_status = "not_required"
                elif task.verification_status == "not_required":
                    task.verification_status = "unverified"
            if "verification_note" in fields:
                task.verification_note = str(fields["verification_note"])
            if "metadata" in fields:
                task.metadata = dict(fields["metadata"] or {})
            task.updated_at = time.time()
            self._save(task)
            result = task.to_dict()
        self._notify("updated", result)
        return result

    def _check_not_descendant(self, task_id: str, candidate_parent: str) -> None:
        """Raise ``cycle`` if ``candidate_parent`` is ``task_id`` or below it."""
        cur: str | None = candidate_parent
        seen: set[str] = set()
        while cur is not None:
            if cur == task_id:
                raise TodoError("cycle", "A task cannot be moved under itself or its descendants.")
            if cur in seen:
                break
            seen.add(cur)
            cur = self._get(cur).parent_id

    def start_task(self, task_id: str, *, force: bool = False) -> dict[str, Any]:
        """Mark a task ``in_progress`` (checks dependencies unless ``force``)."""
        with self._lock:
            task = self._get(task_id)
            if task.status == "completed":
                raise TodoError("invalid", "Completed task must be reopened before starting.")
            self._ensure_deps(task, force)
            task.status = "in_progress"
            task.updated_at = time.time()
            self._save(task)
            result = task.to_dict()
        self._notify("started", result)
        return result

    def _ensure_deps(self, task: Task, force: bool) -> None:
        if force or not task.depends_on:
            return
        incomplete = []
        for d in task.depends_on:
            try:
                if self._get(d).status != "completed":
                    incomplete.append(d)
            except TodoError:
                incomplete.append(d)
        if incomplete:
            raise TodoError(
                "dependency_not_met",
                f"Task {task.id} depends on incomplete tasks: {', '.join(incomplete)}",
            )

    def complete_task(
        self,
        task_id: str,
        *,
        verified: bool = False,
        verification_note: str = "",
        force: bool = False,
    ) -> dict[str, Any]:
        """Mark a task ``completed`` and record verification state.

        If the task requires verification, ``verification_status`` becomes
        ``verified`` when ``verified=True`` and ``unverified`` otherwise so a
        caller can see that completion was *not* independently verified.
        """
        with self._lock:
            task = self._get(task_id)
            self._ensure_deps(task, force)
            now = time.time()
            task.status = "completed"
            task.completed_at = now
            task.updated_at = now
            if task.verification_required:
                task.verification_status = "verified" if verified else "unverified"
            else:
                task.verification_status = "verified" if verified else "not_required"
            if verification_note:
                task.verification_note = verification_note
            self._save(task)
            result = task.to_dict()
        self._notify("completed", result)
        return result

    def verify_task(self, task_id: str, passed: bool, note: str = "") -> dict[str, Any]:
        """Record an independent verification outcome without changing status."""
        with self._lock:
            task = self._get(task_id)
            task.verification_status = "verified" if passed else "failed"
            task.verification_note = note
            task.updated_at = time.time()
            self._save(task)
            result = task.to_dict()
        self._notify("verified", result)
        return result

    def fail_task(self, task_id: str, error: str) -> dict[str, Any]:
        """Mark a task ``failed`` and increment its failure counter."""
        with self._lock:
            task = self._get(task_id)
            task.status = "failed"
            task.failure_count += 1
            task.last_error = str(error)
            task.updated_at = time.time()
            self._save(task)
            result = task.to_dict()
        self._notify("failed", result)
        return result

    def record_failure(self, task_id: str, error: str, *, set_failed: bool = False) -> dict[str, Any]:
        """Record a non-fatal failure / recovery attempt on a task."""
        with self._lock:
            task = self._get(task_id)
            task.failure_count += 1
            task.last_error = str(error)
            if set_failed:
                task.status = "failed"
            task.updated_at = time.time()
            self._save(task)
            result = task.to_dict()
        self._notify("failure_recorded", result)
        return result

    def reopen_task(self, task_id: str, reason: str = "") -> dict[str, Any]:
        """Move a completed/failed/cancelled task back to ``pending``."""
        with self._lock:
            task = self._get(task_id)
            task.status = "pending"
            task.completed_at = None
            if task.verification_required:
                task.verification_status = "unverified"
            if reason:
                task.last_error = f"reopened: {reason}"
            task.updated_at = time.time()
            self._save(task)
            result = task.to_dict()
        self._notify("reopened", result)
        return result

    def set_blocked(self, task_id: str, blocked: bool = True) -> dict[str, Any]:
        """Toggle the ``blocked`` status for a pending/in-progress task."""
        with self._lock:
            task = self._get(task_id)
            task.status = "blocked" if blocked else "pending"
            task.updated_at = time.time()
            self._save(task)
            result = task.to_dict()
        self._notify("updated", result)
        return result

    def delete_task(self, task_id: str, *, recursive: bool = False) -> dict[str, Any]:
        """Delete a task.

        With ``recursive=False`` a task with subtasks raises ``invalid``.
        References to the deleted id are removed from other tasks' dependency
        lists.  Returns ``{"deleted": [ids]}``.
        """
        with self._lock:
            self._get(task_id)
            children = self._conn.execute("SELECT id FROM tasks WHERE parent_id=?", (task_id,)).fetchall()
            deleted: list[str] = []
            if children and not recursive:
                raise TodoError(
                    "invalid",
                    f"Task {task_id} has {len(children)} subtask(s); pass recursive=True to delete them.",
                )
            stack = [task_id]
            while stack:
                cur = stack.pop()
                kids = self._conn.execute("SELECT id FROM tasks WHERE parent_id=?", (cur,)).fetchall()
                stack.extend(k["id"] for k in kids)
                self._conn.execute("DELETE FROM tasks WHERE id=?", (cur,))
                deleted.append(cur)
            for d in deleted:
                rows = self._conn.execute("SELECT id, depends_on FROM tasks").fetchall()
                for r in rows:
                    deps = json.loads(r["depends_on"] or "[]")
                    if d in deps:
                        deps = [x for x in deps if x != d]
                        self._conn.execute("UPDATE tasks SET depends_on=? WHERE id=?", (json.dumps(deps), r["id"]))
            self._conn.commit()
        self._notify("deleted", {"id": task_id, "deleted": deleted})
        return {"deleted": deleted}

    def reorder(
        self,
        task_id: str,
        *,
        before_id: str | None = None,
        after_id: str | None = None,
    ) -> dict[str, Any]:
        """Move ``task_id`` immediately before or after a sibling task.

        Exactly one of ``before_id`` / ``after_id`` must be given.
        """
        if (before_id is None) == (after_id is None):
            raise TodoError("invalid", "Provide exactly one of before_id or after_id.")
        with self._lock:
            task = self._get(task_id)
            ref_id = before_id or after_id
            ref = self._get(ref_id)  # type: ignore[arg-type]
            if ref.id == task.id:
                raise TodoError("invalid", "Cannot reorder a task relative to itself.")
            siblings = [t for t in self.list_tasks(parent_id=task.parent_id) if t["id"] != task.id]
            ids = [t["id"] for t in siblings]
            idx = ids.index(ref.id)
            insert_at = idx if before_id is not None else idx + 1
            ids.insert(insert_at, task.id)
            # Renumber the whole sibling group to keep indices exact and stable.
            for i, tid in enumerate(ids):
                self._conn.execute(
                    "UPDATE tasks SET order_index=?, updated_at=? WHERE id=?",
                    (float(i + 1), time.time(), tid),
                )
            self._conn.commit()
            result = self._get(task.id).to_dict()
        self._notify("reordered", result)
        return result

    def move(self, task_id: str, direction: str) -> dict[str, Any]:
        """Move a task one slot up/down among its siblings (UI helper)."""
        if direction not in ("up", "down"):
            raise TodoError("invalid", "direction must be 'up' or 'down'")
        with self._lock:
            task = self._get(task_id)
            siblings = [t["id"] for t in self.list_tasks(parent_id=task.parent_id)]
            idx = siblings.index(task_id)
            if direction == "up" and idx > 0:
                return self.reorder(task_id, before_id=siblings[idx - 1])
            if direction == "down" and idx < len(siblings) - 1:
                return self.reorder(task_id, after_id=siblings[idx + 1])
            return task.to_dict()

    # -- generic persistent key/value state --------------------------------- #

    def set_state(self, key: str, value: Any) -> None:
        """Persist a JSON value under ``key`` in the ``state`` table."""
        with self._lock:
            self._conn.execute(
                "INSERT INTO state (key, value, updated_at) VALUES (?,?,?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
                (key, json.dumps(value), time.time()),
            )
            self._conn.commit()

    def get_state(self, key: str, default: Any = None) -> Any:
        """Read a JSON value from the ``state`` table (``default`` if absent)."""
        with self._lock:
            row = self._conn.execute("SELECT value FROM state WHERE key=?", (key,)).fetchone()
        if row is None:
            return default
        try:
            return json.loads(row["value"])
        except Exception:  # pragma: no cover
            return default

    def all_state(self) -> dict[str, Any]:
        """Return the full key/value state as a dict."""
        with self._lock:
            rows = self._conn.execute("SELECT key, value FROM state").fetchall()
        out = {}
        for r in rows:
            try:
                out[r["key"]] = json.loads(r["value"])
            except Exception:  # pragma: no cover
                out[r["key"]] = None
        return out

    def set_objective(self, objective: str) -> None:
        """Persist the current natural-language objective."""
        self.set_state("objective", str(objective))

    def get_objective(self) -> str:
        """Return the persisted objective ("" if none)."""
        return str(self.get_state("objective", "") or "")
