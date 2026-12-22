"""Structured event bus, in-memory ring buffer and SQLite event store.

Every meaningful action in the harness (tool calls, robot commands, perception
results, VLA lifecycle, TODO changes, sandbox executions, context compactions)
is published as an :class:`Event`.  Events are:

* delivered synchronously to subscribers (UI, dataset recorder, context manager),
* kept in a **bounded** in-memory ring buffer for fast UI rendering,
* persisted in SQLite (:class:`EventStore`) so the execution trace survives
  restarts and can be queried later.

The in-memory path never grows without bound; the durable history lives on disk.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

logger = logging.getLogger(__name__)


def _json_default(obj: Any) -> Any:
    """Fallback JSON encoder for numpy scalars/arrays and paths."""
    try:
        import numpy as np  # local import keeps module import light

        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except Exception:  # pragma: no cover
        pass
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (set, tuple)):
        return list(obj)
    return str(obj)


def json_dumps(obj: Any) -> str:
    """Compact JSON serialisation tolerant of numpy/path objects."""
    return json.dumps(obj, default=_json_default, ensure_ascii=False)


@dataclass
class Event:
    """A single structured event.

    Attributes:
        id: Unique event id (uuid4 hex short form).
        ts: Unix timestamp (seconds).
        kind: Dotted event type, e.g. ``tool.call``, ``robot.command``.
        source: Component that emitted the event.
        data: JSON-serialisable payload.
        session_id: Harness session identifier.
    """

    kind: str
    data: dict[str, Any] = field(default_factory=dict)
    source: str = "harness"
    session_id: str = ""
    ts: float = field(default_factory=time.time)
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "ts": self.ts,
            "kind": self.kind,
            "source": self.source,
            "session_id": self.session_id,
            "data": self.data,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Event":
        return cls(
            id=d.get("id") or uuid.uuid4().hex[:16],
            ts=float(d.get("ts", time.time())),
            kind=d.get("kind", "unknown"),
            source=d.get("source", "harness"),
            session_id=d.get("session_id", ""),
            data=d.get("data") or {},
        )


Subscriber = Callable[[Event], None]


class EventBus:
    """Synchronous publish/subscribe bus with a bounded history ring.

    Args:
        maxlen: Maximum number of events kept in memory for UI/history.
    """

    def __init__(self, maxlen: int = 2000):
        self._subscribers: list[Subscriber] = []
        self._history: deque[Event] = deque(maxlen=maxlen)
        self._lock = threading.RLock()
        self._published = 0
        self._dropped = 0

    def subscribe(self, callback: Subscriber) -> Callable[[], None]:
        """Register ``callback``; returns a function that unsubscribes it."""
        with self._lock:
            self._subscribers.append(callback)

        def _unsubscribe() -> None:
            with self._lock:
                if callback in self._subscribers:
                    self._subscribers.remove(callback)

        return _unsubscribe

    def publish(self, event: Event | str, data: dict[str, Any] | None = None, *, source: str = "harness") -> Event:
        """Publish an event (or construct one from ``kind``/``data``).

        Subscriber exceptions are logged and swallowed so a faulty UI widget or
        recorder can never break robot control.
        """
        if isinstance(event, str):
            event = Event(kind=event, data=data or {}, source=source)
        elif data is not None:
            event.data = data
        with self._lock:
            self._published += 1
            self._history.append(event)
            subs = list(self._subscribers)
        for cb in subs:
            try:
                cb(event)
            except Exception:  # pragma: no cover - defensive
                logger.exception("Event subscriber failed for %s", event.kind)
        return event

    def history(self, limit: int | None = None) -> list[Event]:
        """Return a copy of recent in-memory events (oldest first)."""
        with self._lock:
            items = list(self._history)
        return items[-limit:] if limit else items

    @property
    def published_count(self) -> int:
        """Total number of events published through this bus."""
        return self._published

    @property
    def maxlen(self) -> int:
        """Capacity of the in-memory ring buffer."""
        return self._history.maxlen or 0


class EventStore:
    """SQLite-backed durable event log.

    Thread-safety: a single connection guarded by a lock is shared between
    threads (the UI and robot workers).  SQLite WAL mode keeps writes fast.
    """

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=10.0)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS events (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    id TEXT UNIQUE NOT NULL,
                    ts REAL NOT NULL,
                    kind TEXT NOT NULL,
                    source TEXT NOT NULL,
                    session_id TEXT NOT NULL DEFAULT '',
                    data TEXT NOT NULL
                )
                """
            )
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_events_kind ON events(kind)")
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts)")
            self._conn.commit()

    def append(self, event: Event) -> int:
        """Persist an event and return its monotonically increasing sequence."""
        with self._lock:
            cur = self._conn.execute(
                "INSERT OR IGNORE INTO events (id, ts, kind, source, session_id, data) VALUES (?,?,?,?,?,?)",
                (event.id, event.ts, event.kind, event.source, event.session_id, json_dumps(event.data)),
            )
            self._conn.commit()
            if cur.lastrowid:
                return int(cur.lastrowid)
            row = self._conn.execute("SELECT seq FROM events WHERE id=?", (event.id,)).fetchone()
            return int(row["seq"]) if row else 0

    def append_many(self, events: Iterable[Event]) -> None:
        """Persist several events in one transaction."""
        rows = [
            (e.id, e.ts, e.kind, e.source, e.session_id, json_dumps(e.data)) for e in events
        ]
        with self._lock:
            self._conn.executemany(
                "INSERT OR IGNORE INTO events (id, ts, kind, source, session_id, data) VALUES (?,?,?,?,?,?)",
                rows,
            )
            self._conn.commit()

    def query(
        self,
        *,
        kind: str | None = None,
        kind_prefix: str | None = None,
        since_seq: int = 0,
        limit: int = 200,
        ascending: bool = True,
        session_id: str | None = None,
        search: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query events with simple filters.

        Args:
            kind: Exact kind match.
            kind_prefix: Prefix match (e.g. ``"tool."``).
            since_seq: Only events with ``seq > since_seq``.
            limit: Maximum rows returned.
            ascending: Oldest first when True, newest first otherwise.
            session_id: Restrict to a session.
            search: Case-insensitive substring match on the JSON payload.

        Returns:
            List of dicts with ``seq`` plus the serialised event fields.
        """
        clauses = ["seq > ?"]
        params: list[Any] = [since_seq]
        if kind is not None:
            clauses.append("kind = ?")
            params.append(kind)
        if kind_prefix is not None:
            clauses.append("kind LIKE ?")
            params.append(kind_prefix + "%")
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(session_id)
        if search:
            clauses.append("data LIKE ?")
            params.append(f"%{search}%")
        order = "ASC" if ascending else "DESC"
        sql = (
            "SELECT seq, id, ts, kind, source, session_id, data FROM events "
            f"WHERE {' AND '.join(clauses)} ORDER BY seq {order} LIMIT ?"
        )
        params.append(int(limit))
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            try:
                payload = json.loads(r["data"])
            except Exception:  # pragma: no cover - corrupt row safeguard
                payload = {"_raw": r["data"]}
            out.append(
                {
                    "seq": r["seq"],
                    "id": r["id"],
                    "ts": r["ts"],
                    "kind": r["kind"],
                    "source": r["source"],
                    "session_id": r["session_id"],
                    "data": payload,
                }
            )
        return out

    def last_seq(self) -> int:
        """Sequence number of the newest stored event (0 when empty)."""
        with self._lock:
            row = self._conn.execute("SELECT COALESCE(MAX(seq), 0) AS m FROM events").fetchone()
        return int(row["m"])

    def count(self, kind: str | None = None) -> int:
        """Number of stored events, optionally for one kind."""
        with self._lock:
            if kind is None:
                row = self._conn.execute("SELECT COUNT(*) AS c FROM events").fetchone()
            else:
                row = self._conn.execute("SELECT COUNT(*) AS c FROM events WHERE kind=?", (kind,)).fetchone()
        return int(row["c"])

    def close(self) -> None:
        """Close the SQLite connection (idempotent)."""
        with self._lock:
            try:
                self._conn.close()
            except Exception:  # pragma: no cover
                pass


class EventLogPipeline:
    """Wires an :class:`EventBus` to an :class:`EventStore` and optional JSONL file.

    Args:
        bus: Bus to subscribe to.
        store: Durable SQLite store.
        jsonl_path: Optional path for an append-only JSONL mirror.
        session_id: Session id stamped on events that have an empty one.
    """

    def __init__(
        self,
        bus: EventBus,
        store: EventStore,
        jsonl_path: str | Path | None = None,
        session_id: str = "",
    ):
        self.bus = bus
        self.store = store
        self.jsonl_path = Path(jsonl_path) if jsonl_path else None
        self.session_id = session_id
        self._unsub: Callable[[], None] | None = None
        self._lock = threading.Lock()
        if self.jsonl_path:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    def start(self) -> None:
        """Begin mirroring bus events to the store."""
        if self._unsub is None:
            self._unsub = self.bus.subscribe(self._on_event)

    def stop(self) -> None:
        """Stop mirroring."""
        if self._unsub is not None:
            self._unsub()
            self._unsub = None

    def _on_event(self, event: Event) -> None:
        if not event.session_id and self.session_id:
            event.session_id = self.session_id
        try:
            self.store.append(event)
        except Exception:  # pragma: no cover - store failures must not crash control
            logger.exception("Failed to persist event %s", event.kind)
        if self.jsonl_path:
            try:
                with self._lock, self.jsonl_path.open("a", encoding="utf-8") as fh:
                    fh.write(json_dumps(event.to_dict()) + "\n")
            except Exception:  # pragma: no cover
                logger.exception("Failed to append JSONL event log")
