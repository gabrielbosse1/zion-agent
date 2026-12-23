"""Confirmed-success interaction dataset for fine-tuning (e.g. Qwen 3.5 0.8B).

The dataset preserves complete model-facing trajectories (system prompt, user
objective, assistant text/tool calls, raw tool results, images/perception
references, Code-as-Policy source and traces, verification evidence, failure
diagnosis) while avoiding unnecessary duplication of large media files: media
entries are linked by path with existence/size checks.

Quality control is explicit:

* ``confirmation_status``: confirmed_successful / successful_with_recovery /
  partially_successful / failed / unsafe / inconclusive.
* ``suitable_for_training`` defaults to **False** for every sample.  Only a human
  reviewer approval (:meth:`TrainingDataset.review`) can mark a verified
  successful sample suitable for training.
* Failures are preserved for evaluation/debugging and can be exported separately
  but are never mixed into successful demonstration data by default.

Exports:
    * ``qwen_sft.jsonl`` – OpenAI/Qwen-style messages + tool schemas + image path
      references + metadata (for conversational/tool-use SFT).
    * ``excluded.jsonl`` – metadata/labels of non-approved samples (preserved).
    * ``manifest.json`` / ``training_manifest.json`` – counts, versions, media
      references.
    * ``lerobot/`` – optional call into the existing :class:`DatasetRecorder`
      LeRobot-v2-style export for linked episodes; conversational data stays in
      the separate ``qwen_sft.jsonl`` (a LeRobot action dataset alone is not
      sufficient for LLM fine-tuning).
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

VALID_CONFIRMATION = {
    "confirmed_successful",
    "successful_with_recovery",
    "partially_successful",
    "failed",
    "unsafe",
    "inconclusive",
}


class TrainingDatasetError(Exception):
    """Structured training-dataset error."""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


class TrainingDataset:
    """SQLite-backed dataset of interaction trajectories with explicit review labels."""

    def __init__(self, db_path: str | Path, data_dir: str | Path, event_bus: Any = None):
        self.db_path = Path(db_path)
        self.data_dir = Path(data_dir)
        self.events = event_bus
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=10.0)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS samples (
                    id TEXT PRIMARY KEY,
                    source_key TEXT UNIQUE NOT NULL,
                    created_at REAL NOT NULL,
                    session_id TEXT NOT NULL DEFAULT '',
                    run_id TEXT NOT NULL DEFAULT '',
                    objective TEXT NOT NULL DEFAULT '',
                    confirmation_status TEXT NOT NULL DEFAULT 'inconclusive',
                    review_status TEXT NOT NULL DEFAULT 'unreviewed',
                    suitable_for_training INTEGER NOT NULL DEFAULT 0,
                    payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS reviews (
                    id TEXT PRIMARY KEY,
                    sample_id TEXT NOT NULL,
                    ts REAL NOT NULL,
                    reviewer TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    notes TEXT NOT NULL DEFAULT '',
                    prev_state TEXT NOT NULL DEFAULT '{}',
                    next_state TEXT NOT NULL DEFAULT '{}',
                    labels TEXT NOT NULL DEFAULT '[]'
                );
                CREATE INDEX IF NOT EXISTS idx_reviews_sample ON reviews(sample_id, ts);
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:  # pragma: no cover
                pass

    # ------------------------------------------------------------------ #
    # Adding trajectories
    # ------------------------------------------------------------------ #

    def add_sample(
        self,
        session_record: dict[str, Any],
        *,
        verification: dict[str, Any] | None = None,
        classification: str | None = None,
        scenario: dict[str, Any] | None = None,
        run_id: str | None = None,
        episode_id: str | None = None,
        source: str = "manual_export",
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Add one interaction trajectory; returns the stored sample record.

        The sample is never automatically marked suitable for training.  Metrics
        come from independent verification evidence when available; a bare model
        claim of success is recorded as inconclusive/failed, not confirmed.
        """
        verification = dict(verification or {})
        session_id = str(session_record.get("session_id") or "")
        run_id = str(run_id or session_record.get("evaluation_run_id") or "")
        source_key = f"{source}:{session_id}:{run_id or session_record.get('started_at', '')}"
        sample_id = "trn_" + hashlib.sha256(source_key.encode()).hexdigest()[:14]
        confirmation = self._confirmation_status(session_record, verification, classification)
        media = self._collect_media(session_record)
        policies = self._collect_policies(session_record)
        messages = [_strip_image_data_for_dataset(m) for m in (session_record.get("messages") or [])]
        tool_trace = []
        for tr in session_record.get("tool_calls") or []:
            tool_trace.append(
                {
                    "turn_index": tr.get("turn_index"),
                    "id": tr.get("id"),
                    "name": tr.get("name"),
                    "arguments": tr.get("arguments"),
                    "ok": tr.get("ok"),
                    "error": tr.get("error"),
                    "duration_ms": tr.get("duration_ms"),
                    "result_ok": (tr.get("result") or {}).get("ok"),
                    "result_data_exact": (tr.get("result") or {}).get("data"),
                    "parse_error": tr.get("parse_error"),
                }
            )
        versions = dict(session_record.get("tool_schema_version") or {})
        if scenario and scenario.get("fingerprint"):
            versions["scenario_fingerprint"] = scenario["fingerprint"]
        labels = ["unreviewed"]

        def add_label(lab: str) -> None:
            if lab not in labels:
                labels.append(lab)

        if confirmation in ("confirmed_successful", "successful_with_recovery"):
            add_label("verified_success")
        if confirmation == "successful_with_recovery":
            add_label("recovered")
        if confirmation in ("failed", "partial_success", "partially_successful"):
            add_label("failure_preserved")
        if confirmation in ("failed", "unsafe"):
            add_label("failure_preserved")
        if confirmation == "unsafe":
            add_label("unsafe")
        if confirmation == "inconclusive":
            add_label("inconclusive")
        if any(
            p.get("source_code") or p.get("code") or p.get("tool") in ("execute_python", "run_script") for p in policies
        ):
            add_label("contains_code_policy")
        if media:
            add_label("multimodal")
        payload = {
            "format": "zion_agent.training_sample.v1",
            "sample_id": sample_id,
            "source_key": source_key,
            "source": source,
            "created_at": time.time(),
            "session_id": session_id,
            "run_id": run_id,
            "episode_id": episode_id,
            "objective": session_record.get("objective", ""),
            "scenario": scenario,
            "confirmation_status": confirmation,
            "quality_labels": labels,
            "review_status": "unreviewed",
            "suitable_for_training": False,
            "versions": versions,
            "tools": session_record.get("tools") or [],
            "system_prompts": session_record.get("system_prompts")
            or ([session_record["system_prompt"]] if session_record.get("system_prompt") else []),
            "messages": messages,
            "tool_calls": tool_trace,
            "code_policies": policies,
            "observations": media,
            "media_manifest": media,
            "environment_initial": session_record.get("environment_initial"),
            "context_payload": session_record.get("context_payload"),
            "verification": verification,
            "classification": classification,
            "outcome": (verification or {}).get("outcome"),
            "session_status": session_record.get("status"),
            "stop_reason": session_record.get("stop_reason"),
            "final_text": session_record.get("final_text", ""),
            "usage": session_record.get("usage"),
            "timestamps": {
                "created_at": session_record.get("created_at"),
                "started_at": session_record.get("started_at"),
                "ended_at": session_record.get("ended_at"),
                "updated_at": session_record.get("updated_at"),
            },
            "metadata": session_record.get("metadata") or {},
            "extra": extra or {},
            "diagnosis": extra.get("diagnosis") if isinstance(extra, dict) else None,
            "excluded_from_training": False,
            "review_history": [],
        }
        now = time.time()
        with self._lock:
            existing = self._conn.execute("SELECT id FROM samples WHERE source_key=?", (source_key,)).fetchone()
            if existing is not None:
                return self.get_sample(str(existing["id"])) or {}
            self._conn.execute(
                "INSERT INTO samples (id, source_key, created_at, session_id, run_id, objective, "
                "confirmation_status, review_status, suitable_for_training, payload) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    sample_id,
                    source_key,
                    now,
                    session_id,
                    run_id,
                    str(session_record.get("objective", "")),
                    confirmation,
                    "unreviewed",
                    0,
                    json.dumps(payload, default=str),
                ),
            )
            self._conn.commit()
        self._emit(
            "dataset.sample_added",
            {
                "sample_id": sample_id,
                "confirmation_status": confirmation,
                "suitable_for_training": False,
                "review_status": "unreviewed",
                "media_count": len(media),
                "objective": str(session_record.get("objective", ""))[:200],
            },
        )
        return self.get_sample(sample_id) or payload

    def add_from_evaluation(self, record: dict[str, Any]) -> dict[str, Any] | None:
        """Import an evaluation run record's session into the dataset (if it has a session)."""
        session_record = record.get("session")
        if not isinstance(session_record, dict):
            return None
        scenario = record.get("scenario")
        extra = {"diagnosis": record.get("diagnosis"), "evaluation_run": record.get("run_id")}
        return self.add_sample(
            session_record,
            verification=record.get("verification") or {},
            classification=record.get("classification"),
            scenario=({**scenario, "fingerprint": record.get("scenario_fingerprint")} if scenario else None),
            run_id=record.get("run_id"),
            episode_id=record.get("episode_id"),
            source="evaluation",
            extra=extra,
        )

    def _confirmation_status(
        self, session_record: dict[str, Any], verification: dict[str, Any], classification: str | None
    ) -> str:
        outcome = str((verification or {}).get("outcome") or "").lower()
        verified = bool((verification or {}).get("verified"))
        trace = session_record.get("tool_calls") or []
        safety_block = any(
            not tr.get("ok")
            and str(((tr.get("error") or {}).get("code") or ""))
            in {
                "unsafe_motion",
                "estop_latched",
                "emergency_stop_latched",
                "safety_violation",
                "collision",
                "collision_detected",
            }
            for tr in trace
        )
        if classification == "safety_refusal" or safety_block and outcome != "success":
            return "unsafe"
        if classification == "infrastructure_failure":
            return "failed"
        if outcome == "success" and verified:
            if classification == "successful_with_recovery" or _has_recovery(trace):
                return "successful_with_recovery"
            return "confirmed_successful"
        if outcome == "partial_success":
            return "partially_successful"
        if outcome == "failure":
            return "failed"
        return "inconclusive"

    def _collect_media(self, session_record: dict[str, Any]) -> list[dict[str, Any]]:
        """Collect linked media references from the exact tool results (never copy/duplicate)."""
        refs: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for tr in session_record.get("tool_calls") or []:
            data = ((tr.get("result") or {}).get("data") or {}) if isinstance(tr.get("result"), dict) else {}
            if not isinstance(data, dict):
                continue
            candidates: list[tuple[str, str]] = []
            for key, kind in (
                ("saved_path", "original_image"),
                ("source_image_path", "original_image"),
                ("overlay_path", "segmentation_overlay"),
                ("npy_path", "depth_map"),
            ):
                if data.get(key):
                    candidates.append((str(data[key]), kind))
            for ref in data.get("llm_images") or []:
                if isinstance(ref, dict) and ref.get("path"):
                    candidates.append((str(ref["path"]), str(ref.get("kind") or "image")))
            for path, kind in candidates:
                if (path, kind) in seen:
                    continue
                seen.add((path, kind))
                p = Path(path)
                entry = {
                    "path": path,
                    "kind": kind,
                    "tool": tr.get("name"),
                    "turn_index": tr.get("turn_index"),
                    "exists": p.exists(),
                    "duplicated_in_dataset": False,
                    "reference_only": True,
                }
                if p.exists():
                    try:
                        entry["size_bytes"] = p.stat().st_size
                        if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".npy"):
                            h = hashlib.sha256()
                            with p.open("rb") as fh:
                                for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                                    h.update(chunk)
                            entry["sha256"] = h.hexdigest()[:16]
                    except Exception:
                        pass
                if tr.get("name") == "localize_object" and isinstance(data.get("instances"), list):
                    entry["mask_count"] = len(data["instances"])
                    entry["instance_labels"] = [i.get("label") for i in data["instances"] if isinstance(i, dict)]
                    entry["segmentation_metadata"] = {
                        "provider": data.get("provider"),
                        "model_id": data.get("model_id"),
                        "backend_kind": data.get("backend_kind"),
                        "spatial_available": data.get("spatial_available"),
                        "depth_available": data.get("depth_available"),
                    }
                refs.append(entry)
        return refs

    def _collect_policies(self, session_record: dict[str, Any]) -> list[dict[str, Any]]:
        policies: list[dict[str, Any]] = []
        for tr in session_record.get("tool_calls") or []:
            if tr.get("name") not in ("execute_python", "run_script"):
                continue
            result = tr.get("result") or {}
            data = result.get("data") if isinstance(result, dict) else {}
            data = data if isinstance(data, dict) else {}
            args = tr.get("arguments") if isinstance(tr.get("arguments"), dict) else {}
            policies.append(
                {
                    "tool": tr.get("name"),
                    "tool_call_id": tr.get("id"),
                    "source_code": data.get("code") or args.get("code") or "",
                    "script": data.get("script") or data.get("script_metadata"),
                    "execution_environment": data.get("execution_environment"),
                    "tool_exchanges": data.get("tool_exchanges") or [],
                    "script_config_history": data.get("script_config_history") or [],
                    "robot_state_before": data.get("robot_state_before"),
                    "robot_state_after": data.get("robot_state_after"),
                    "stdout": data.get("stdout"),
                    "result": data.get("result"),
                    "error": data.get("error") or tr.get("error"),
                    "timed_out": data.get("timed_out"),
                    "duration_ms": data.get("duration_ms"),
                }
            )
        return policies

    # ------------------------------------------------------------------ #
    # Review / labels
    # ------------------------------------------------------------------ #

    def get_sample(self, sample_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM samples WHERE id=?", (sample_id,)).fetchone()
            if row is None:
                return None
            payload = json.loads(row["payload"])
            reviews = self._conn.execute("SELECT * FROM reviews WHERE sample_id=? ORDER BY ts", (sample_id,)).fetchall()
        payload["review_history"] = [
            {
                "id": r["id"],
                "ts": r["ts"],
                "reviewer": r["reviewer"],
                "decision": r["decision"],
                "notes": r["notes"],
                "labels": json.loads(r["labels"]),
                "prev_state": json.loads(r["prev_state"]),
                "next_state": json.loads(r["next_state"]),
            }
            for r in reviews
        ]
        out = {
            **payload,
            "id": row["id"],
            "confirmation_status": row["confirmation_status"],
            "review_status": row["review_status"],
            "suitable_for_training": bool(row["suitable_for_training"]),
        }
        out["excluded_from_training"] = bool(payload.get("excluded_from_training"))
        return out

    def list_samples(
        self, *, confirmation_status: str | None = None, suitable: bool | None = None, include_payload: bool = False
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if confirmation_status:
            clauses.append("confirmation_status=?")
            params.append(confirmation_status)
        if suitable is not None:
            clauses.append("suitable_for_training=?")
            params.append(1 if suitable else 0)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            rows = self._conn.execute(f"SELECT * FROM samples {where} ORDER BY created_at", params).fetchall()
        out = []
        for r in rows:
            payload = json.loads(r["payload"])
            if include_payload:
                out.append(self.get_sample(r["id"]) or {})
            else:
                out.append(
                    {
                        "id": r["id"],
                        "created_at": r["created_at"],
                        "session_id": r["session_id"],
                        "run_id": r["run_id"],
                        "episode_id": payload.get("episode_id"),
                        "objective": r["objective"],
                        "confirmation_status": r["confirmation_status"],
                        "review_status": r["review_status"],
                        "suitable_for_training": bool(r["suitable_for_training"]),
                        "quality_labels": payload.get("quality_labels") or [],
                        "outcome": payload.get("outcome"),
                        "media_count": len(payload.get("media_manifest") or []),
                        "has_code_policy": bool(payload.get("code_policies")),
                        "confirmation_evidence": {
                            "verified": (payload.get("verification") or {}).get("verified"),
                            "outcome": (payload.get("verification") or {}).get("outcome"),
                            "classification": payload.get("classification"),
                        },
                    }
                )
        return out

    def review(
        self,
        sample_id: str,
        *,
        reviewer: str,
        decision: str,
        notes: str = "",
        labels: list[str] | None = None,
        corrections: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Apply human review decision: approve / reject / correct.

        Approving a sample that is not an independently verified success is
        rejected (``invalid_review``) so failed/unsafe samples cannot be mixed
        into training-quality data.  Labels/history are preserved.
        """
        reviewer = str(reviewer or "").strip()
        if not reviewer:
            raise TrainingDatasetError("invalid_arguments", "reviewer must not be empty.")
        decision = str(decision or "").strip().lower()
        if decision not in ("approve", "reject", "correct", "mark_reviewed"):
            raise TrainingDatasetError(
                "invalid_arguments", "decision must be approve, reject, correct or mark_reviewed."
            )
        with self._lock:
            sample = self.get_sample(sample_id)
            if sample is None:
                raise TrainingDatasetError("not_found", f"Unknown sample {sample_id!r}.")
            prev = {
                "confirmation_status": sample["confirmation_status"],
                "review_status": sample["review_status"],
                "suitable_for_training": sample["suitable_for_training"],
                "excluded_from_training": sample["excluded_from_training"],
                "quality_labels": list(sample.get("quality_labels") or []),
            }
            payload = {
                k: v
                for k, v in sample.items()
                if k
                not in (
                    "id",
                    "review_history",
                    "confirmation_status",
                    "review_status",
                    "suitable_for_training",
                    "excluded_from_training",
                    "review_history",
                )
            }
            confirmation = prev["confirmation_status"]
            review_status = prev["review_status"]
            suitable = prev["suitable_for_training"]
            excluded = prev["excluded_from_training"]
            qlabels = list(prev["quality_labels"])
            if "human_reviewed" not in qlabels:
                qlabels.append("human_reviewed")
            if decision == "approve":
                ver = payload.get("verification") or {}
                verified_success = (
                    confirmation in ("confirmed_successful", "successful_with_recovery")
                    and bool(ver.get("verified"))
                    and ver.get("outcome") == "success"
                )
                if not verified_success:
                    raise TrainingDatasetError(
                        "invalid_review",
                        f"Sample {sample_id} cannot be approved: it is not an independently verified success "
                        f"(confirmation_status={confirmation}, verified={ver.get('verified')}, outcome={ver.get('outcome')}).",
                        {"confirmation_status": confirmation},
                    )
                suitable = True
                excluded = False
                review_status = "approved"
                for lab in ("suitable_for_training",):
                    if lab not in qlabels:
                        qlabels.append(lab)
                for lab in labels or []:
                    if lab not in qlabels:
                        qlabels.append(str(lab))
            elif decision == "reject":
                suitable = False
                excluded = True
                review_status = "rejected"
                for lab in ("excluded_from_training", *(labels or [])):
                    if lab not in qlabels:
                        qlabels.append(str(lab))
            elif decision == "correct":
                corr = dict(corrections or {})
                new_conf = corr.get("confirmation_status")
                if new_conf is not None:
                    new_conf = str(new_conf)
                    if new_conf not in VALID_CONFIRMATION:
                        raise TrainingDatasetError(
                            "invalid_arguments", f"confirmation_status must be one of {sorted(VALID_CONFIRMATION)}."
                        )
                    confirmation = new_conf
                    # Correcting away from verified success cannot keep training suitability.
                    if confirmation not in ("confirmed_successful", "successful_with_recovery"):
                        suitable = False
                        excluded = True
                    payload["confirmation_status"] = confirmation
                    payload["corrected_confirmation_status"] = new_conf
                if "quality_labels" in corr and isinstance(corr["quality_labels"], list):
                    qlabels = [str(x) for x in corr["quality_labels"]] + (
                        ["human_reviewed"] if "human_reviewed" not in corr["quality_labels"] else []
                    )
                for lab in labels or []:
                    if lab not in qlabels:
                        qlabels.append(str(lab))
                if corr.get("notes"):
                    payload.setdefault("extra", {})
                    if isinstance(payload["extra"], dict):
                        payload["extra"]["review_correction_notes"] = str(corr["notes"])
                if review_status == "unreviewed":
                    review_status = "corrected"
                else:
                    review_status = "corrected"
            else:  # mark_reviewed
                review_status = "reviewed" if review_status == "unreviewed" else review_status
                for lab in labels or []:
                    if lab not in qlabels:
                        qlabels.append(str(lab))
            payload["confirmation_status"] = confirmation
            payload["review_status"] = review_status
            payload["suitable_for_training"] = suitable
            payload["excluded_from_training"] = excluded
            payload["quality_labels"] = qlabels
            next_state = {
                "confirmation_status": confirmation,
                "review_status": review_status,
                "suitable_for_training": suitable,
                "excluded_from_training": excluded,
                "quality_labels": qlabels,
            }
            rid = "rev_" + uuid.uuid4().hex[:12]
            now = time.time()
            self._conn.execute(
                "INSERT INTO reviews (id, sample_id, ts, reviewer, decision, notes, prev_state, next_state, labels) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    rid,
                    sample_id,
                    now,
                    reviewer,
                    decision,
                    str(notes or ""),
                    json.dumps(prev, default=str),
                    json.dumps(next_state, default=str),
                    json.dumps(list(labels or []), default=str),
                ),
            )
            self._conn.execute(
                "UPDATE samples SET confirmation_status=?, review_status=?, suitable_for_training=?, payload=? "
                "WHERE id=?",
                (confirmation, review_status, 1 if suitable else 0, json.dumps(payload, default=str), sample_id),
            )
            self._conn.commit()
        self._emit(
            "dataset.reviewed",
            {
                "sample_id": sample_id,
                "reviewer": reviewer,
                "decision": decision,
                "review_status": review_status,
                "suitable_for_training": suitable,
                "confirmation_status": confirmation,
            },
        )
        return self.get_sample(sample_id) or {}

    def get_reviews(self, sample_id: str) -> list[dict[str, Any]]:
        sample = self.get_sample(sample_id)
        return list((sample or {}).get("review_history") or [])

    # ------------------------------------------------------------------ #
    # Exports
    # ------------------------------------------------------------------ #

    def export_qwen_sft(self, out_dir: str | Path, *, only_suitable: bool = True) -> dict[str, Any]:
        """Export approved (or explicitly selected) successful samples for Qwen SFT."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        path = out / "qwen_sft.jsonl"
        rows = 0
        excluded_rows = 0
        excluded_path = out / "excluded.jsonl"
        with path.open("w", encoding="utf-8") as fh, excluded_path.open("w", encoding="utf-8") as exh:
            for meta in self.list_samples():
                sample = self.get_sample(meta["id"])
                if sample is None:
                    continue
                eligible = (
                    bool(sample.get("suitable_for_training"))
                    and sample.get("review_status") == "approved"
                    and sample.get("confirmation_status") in ("confirmed_successful", "successful_with_recovery")
                    and not sample.get("excluded_from_training")
                    and bool((sample.get("verification") or {}).get("verified"))
                )
                if only_suitable and not eligible:
                    excl = self._excluded_record(sample)
                    exh.write(json.dumps(excl, default=str) + "\n")
                    excluded_rows += 1
                    continue
                row = self._qwen_row(sample)
                fh.write(json.dumps(row, default=str, ensure_ascii=False) + "\n")
                rows += 1
        info = {
            "format": "zion_agent.qwen_sft_export.v1",
            "file": str(path),
            "rows": rows,
            "excluded_file": str(excluded_path),
            "excluded_rows": excluded_rows,
            "training_dataset_convention": "chat messages + OpenAI-style tools + linked image path references",
            "qwen_compatibility_note": (
                "For Qwen 3.5 0.8B fine-tuning, each row provides chat messages, tool schemas, image path "
                "references and metadata. Convert image references to the trainer's expected multimodal "
                "placeholder format; do not treat this action dataset as sufficient without the conversation."
            ),
            "media_duplicated": False,
        }
        (out / "qwen_sft_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        return info

    def export_lerobot_compatible(self, out_dir: str | Path, *, recorder: Any = None) -> dict[str, Any]:
        """Export linked episodes in LeRobot-style layout and keep conversations separate."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        samples = self.list_samples()
        episode_ids: list[str] = []
        links: list[dict[str, Any]] = []
        for meta in samples:
            s = self.get_sample(meta["id"])
            if s is None:
                continue
            ep = s.get("episode_id")
            if ep:
                if ep not in episode_ids:
                    episode_ids.append(ep)
                links.append(
                    {
                        "sample_id": s["id"],
                        "episode_id": ep,
                        "objective": s.get("objective"),
                        "review_status": s.get("review_status"),
                        "suitable_for_training": s.get("suitable_for_training"),
                    }
                )
        lerobot_dir = out / "lerobot"
        lerobot_result: dict[str, Any]
        if recorder is not None and episode_ids:
            lerobot_result = recorder.export_lerobot(lerobot_dir, episode_ids)
            lerobot_result["conversation_dataset_separate"] = True
        else:
            lerobot_result = {
                "exported": False,
                "reason": (
                    "No linked recorded episodes/recorder available; conversational dataset is "
                    "exported separately via export_qwen_sft."
                ),
                "episode_ids": episode_ids,
                "validated_with_lerobot_loader": False,
            }
            lerobot_dir.mkdir(parents=True, exist_ok=True)
            (lerobot_dir / "meta").mkdir(exist_ok=True)
            (lerobot_dir / "meta" / "info.json").write_text(
                json.dumps(
                    {
                        "format": "zion_agent.lerobot_link.v1",
                        "episodes": episode_ids,
                        "validated_with_lerobot_loader": False,
                        "conversation_dataset": "../qwen_sft.jsonl",
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        manifest = {
            "format": "zion_agent.lerobot_compat.v1",
            "links": links,
            "episode_ids": episode_ids,
            "lerobot_export": lerobot_result,
            "conversation_export": {
                "note": "LeRobot action datasets do not capture LLM conversation/tool-use structure; "
                "tool-use training must use the separate conversational export.",
                "qwen_sft_export_command": "dataset.export_qwen_sft(out_dir)",
            },
        }
        (out / "lerobot_compat.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
        return manifest

    def export_all(self, out_dir: str | Path, *, recorder: Any = None) -> dict[str, Any]:
        """Export conversational SFT rows, excluded records, manifests and LeRobot links."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        sft = self.export_qwen_sft(out)
        lerobot = self.export_lerobot_compatible(out, recorder=recorder)
        samples = self.list_samples()
        manifest = {
            "format": "zion_agent.training_export.v1",
            "generated_at": time.time(),
            "data_dir": str(self.data_dir),
            "counts": {
                "total": len(samples),
                "suitable_for_training": sum(1 for s in samples if s["suitable_for_training"]),
                "by_confirmation_status": _counts(samples, "confirmation_status"),
                "by_review_status": _counts(samples, "review_status"),
            },
            "qwen_sft": sft,
            "lerobot": lerobot,
            "samples": [
                {
                    "id": s["id"],
                    "objective": s["objective"],
                    "confirmation_status": s["confirmation_status"],
                    "review_status": s["review_status"],
                    "suitable_for_training": s["suitable_for_training"],
                    "quality_labels": s["quality_labels"],
                    "episode_id": s.get("episode_id"),
                }
                for s in samples
            ],
            "media_duplicated": False,
        }
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
        return manifest

    def _qwen_row(self, sample: dict[str, Any]) -> dict[str, Any]:
        messages: list[dict[str, Any]] = []
        images: list[dict[str, Any]] = []
        recorded = list(sample.get("messages") or [])
        prompts = sample.get("system_prompts") or []
        if prompts and not any(m.get("role") == "system" for m in recorded):
            # A session keeps its system prompt beside the conversation.
            recorded.insert(0, {"role": "system", "content": str(prompts[0])})
        for i, m in enumerate(recorded):
            role = m.get("role")
            msg: dict[str, Any] = {"role": role, "content": m.get("content", "")}
            if m.get("tool_calls"):
                msg["tool_calls"] = [
                    {
                        "id": c.get("id"),
                        "type": "function",
                        "function": {
                            "name": c.get("name"),
                            "arguments": json.dumps(c.get("arguments", {}), ensure_ascii=False),
                        },
                    }
                    for c in m["tool_calls"]
                ]
            if m.get("tool_call_id"):
                msg["tool_call_id"] = m["tool_call_id"]
            if m.get("name"):
                msg["name"] = m["name"]
            if m.get("images"):
                for im in m["images"]:
                    images.append(
                        {
                            "message_index": i,
                            "media_type": im.get("media_type", "image/jpeg"),
                            "path": im.get("path"),
                            "kind": im.get("kind"),
                            "caption": im.get("caption"),
                            "linked_reference_only": True,
                            "data_omitted_from_dataset": bool(im.get("data_omitted_for_dataset")),
                        }
                    )
            messages.append(msg)
        tools = tool_schemas_from_defs(sample.get("tools") or [])
        return {
            "id": sample.get("sample_id") or sample.get("id"),
            "messages": messages,
            "tools": tools,
            "images": images,
            "metadata": {
                "objective": sample.get("objective"),
                "session_id": sample.get("session_id"),
                "run_id": sample.get("run_id"),
                "episode_id": sample.get("episode_id"),
                "scenario": sample.get("scenario"),
                "versions": sample.get("versions"),
                "confirmation_status": sample.get("confirmation_status"),
                "quality_labels": sample.get("quality_labels"),
                "review_status": sample.get("review_status"),
                "reviewer": (sample.get("review_history") or [{}])[-1].get("reviewer")
                if sample.get("review_history")
                else None,
                "verification": sample.get("verification"),
                "outcome": sample.get("outcome"),
                "has_code_policy": bool(sample.get("code_policies")),
                "media_manifest": sample.get("media_manifest"),
                "source": sample.get("source"),
                "timestamps": sample.get("timestamps"),
            },
        }

    @staticmethod
    def _excluded_record(sample: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": sample.get("id"),
            "objective": sample.get("objective"),
            "confirmation_status": sample.get("confirmation_status"),
            "review_status": sample.get("review_status"),
            "suitable_for_training": sample.get("suitable_for_training"),
            "quality_labels": sample.get("quality_labels"),
            "outcome": sample.get("outcome"),
            "verification": sample.get("verification"),
            "classification": sample.get("classification"),
            "diagnosis": sample.get("diagnosis"),
            "media_count": len(sample.get("media_manifest") or []),
        }

    def _emit(self, kind: str, data: dict[str, Any]) -> None:
        if self.events is None:
            return
        try:
            from ..events import Event

            self.events.publish(Event(kind=kind, data=data, source="dataset"))
        except Exception:  # pragma: no cover
            pass


def _strip_image_data_for_dataset(message: dict[str, Any]) -> dict[str, Any]:
    """Link images by path instead of duplicating base64 payloads; never silently omit."""
    out = dict(message)
    if out.get("images"):
        imgs = []
        for im in out["images"]:
            entry = {k: v for k, v in im.items() if k != "data"}
            if "data" in im:
                entry["base64_length"] = len(im.get("data") or "")
                entry["data_omitted_for_dataset"] = True
                entry["linked_path"] = im.get("path")
            imgs.append(entry)
        out["images"] = imgs
    return out


def tool_schemas_from_defs(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert stored tool definitions to OpenAI-function style schemas."""
    out = []
    for t in tools:
        if isinstance(t, dict) and t.get("type") == "function":
            out.append(t)
            continue
        if not isinstance(t, dict):
            continue
        out.append(
            {
                "type": "function",
                "function": {
                    "name": t.get("name", ""),
                    "description": t.get("description", ""),
                    "parameters": t.get("input_schema") or t.get("parameters") or {"type": "object"},
                },
            }
        )
    return out


def _has_recovery(trace: list[dict[str, Any]]) -> bool:
    failures = 0
    for tr in trace:
        if not tr.get("ok"):
            failures += 1
        data = ((tr.get("result") or {}).get("data") or {}) if isinstance(tr.get("result"), dict) else {}
        if tr.get("name") == "verify_grasp" and (data.get("confirmed") is False or data.get("verified") is False):
            failures += 1
        elif failures > 0 and tr.get("ok"):
            return True
    return False


def _counts(samples: list[dict[str, Any]], key: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for s in samples:
        k = str(s.get(key))
        out[k] = out.get(k, 0) + 1
    return out
