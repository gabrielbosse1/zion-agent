#!/usr/bin/env python3
"""Build the clean shortest-valid-path chat dataset (v2) by real task attempts.

Every task is attempted through the production HarnessApp -> POVSession ->
ToolRegistry path using only model-facing camera/depth/segmentation/state
telemetry.  Failed attempts are diagnosed and logged outside the clean dataset
folder; each verified success is minimized by remove-and-replay until removing
any further call breaks independent verification, safety or the evidence
contract.  The saved trajectory is a fresh deterministic replay from reset with
the recorded seeds.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from zion_agent.app import HarnessApp  # noqa: E402
from zion_agent.config import AppConfig  # noqa: E402
from zion_agent.sim.scenes import list_scenes  # noqa: E402
from zion_agent.sim2real import audit_model_text, sanitize_model_payload  # noqa: E402
from zion_agent.training.dataset_v2 import (  # noqa: E402
    TaskRunner,
    canonical_messages,
    canonical_signature,
    evidence_ok,
    image_hashes,
    minimize_trajectory,
    replay_turns,
    seeds_for_task,
    trajectory_calls,
)
from zion_agent.training.exporter_v2 import export_dataset_v2, hygiene_dataset_v2  # noqa: E402
from zion_agent.training.tasks_v2 import TASKS_V2  # noqa: E402


def _dict_only(obj: Any) -> Any:
    return json.loads(json.dumps(obj, default=str))


def _failed_messages_for_diagnostics(session_record: dict[str, Any]) -> dict[str, Any]:
    msgs = []
    for m in session_record.get("messages") or []:
        if m.get("role") == "tool":
            try:
                payload = json.loads(m.get("content") or "{}")
                data = payload.get("data") if isinstance(payload, dict) else {}
                if isinstance(data, dict):
                    for k in ("llm_images", "saved_path", "source_image_path", "overlay_path", "depth_grid"):
                        data.pop(k, None)
                m = {**m, "content": json.dumps(payload, ensure_ascii=False, default=str)}
            except Exception:
                pass
        if m.get("role") == "user":
            m = {k: v for k, v in m.items() if k != "images"}
        msgs.append(m)
    return {
        "messages": msgs,
        "tool_calls": [
            {"name": t.get("name"), "arguments": t.get("arguments"),
             "ok": t.get("ok"), "error": t.get("error")}
            for t in (session_record.get("tool_calls") or [])
        ],
    }


def _clean_verification(verification: dict[str, Any]) -> dict[str, Any]:
    return {
        "outcome": verification.get("outcome"),
        "verified": bool(verification.get("verified")),
        "independent": bool(verification.get("independent")),
        "checks": [{"id": c.get("id"), "passed": bool(c.get("passed"))}
                   for c in (verification.get("checks") or [])],
    }


def _first_msg_diff(a: Any, b: Any, path: str = "$") -> dict[str, Any] | None:
    """Return a compact description of the first differing value between two records."""
    if type(a) is not type(b):
        return {"path": path, "a": repr(a)[:300], "b": repr(b)[:300]}
    if isinstance(a, dict):
        for key in sorted(set(a) | set(b)):
            if key not in a or key not in b:
                return {"path": f"{path}.{key}", "a": repr(a.get(key))[:300],
                        "b": repr(b.get(key))[:300]}
            diff = _first_msg_diff(a[key], b[key], f"{path}.{key}")
            if diff:
                return diff
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return {"path": f"{path}.len", "a": len(a), "b": len(b)}
        for i, (x, y) in enumerate(zip(a, b)):
            diff = _first_msg_diff(x, y, f"{path}[{i}]")
            if diff:
                return diff
        return None
    if a != b:
        if isinstance(a, str) and isinstance(b, str):
            i = 0
            while i < min(len(a), len(b)) and a[i] == b[i]:
                i += 1
            return {"path": path, "char": i,
                    "a": a[max(0, i - 120):i + 240], "b": b[max(0, i - 120):i + 240]}
        return {"path": path, "a": repr(a)[:300], "b": repr(b)[:300]}
    return None


def _candidate_plans(task: dict[str, Any], max_attempts: int) -> list[dict[str, Any]]:
    plans: list[dict[str, Any]] = []
    for camera in task["cameras"]:
        for pitch in task["pitch_candidates"]:
            for yaw in task["yaw_candidates"]:
                plans.append({"camera": camera, "pitch": float(pitch), "yaw": float(yaw)})
                if len(plans) >= max_attempts:
                    return plans
    return plans


def run_task(task_id: str, task: dict[str, Any], *, max_attempts: int,
             run_root: Path) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    task = {"task_id": task_id, **dict(task)}
    task_dir = run_root / task_id
    data_dir = task_dir / "app_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    cfg = AppConfig()
    cfg.robot = f"sim://rebot_b601_rs/{task_id}"
    cfg.storage.data_dir = str(data_dir)
    cfg.storage.config_file = str(data_dir / "config.yaml")
    cfg.perception.provider = "fallback"
    cfg.vla.backend = "none"
    cfg.sim.render_width = 320
    cfg.sim.render_height = 240
    app = HarnessApp(cfg)
    app.start()
    diag: dict[str, Any] = {
        "task_id": task_id, "objective": task["objective"],
        "failed_attempts": [], "attempts": [], "status": "not_started",
    }
    try:
        runner = TaskRunner(app, task_id, task, data_dir)
        plans = _candidate_plans(task, max_attempts)
        success = None
        successful_index = -1
        exploration_seeds_tried: list[dict[str, Any]] = []
        for ai, plan in enumerate(plans):
            seeds = seeds_for_task(task, ai)
            exploration_seeds_tried.append(seeds)
            t0 = time.time()
            att = runner.run_attempt(plan, seeds, attempt_index=ai)
            elapsed = round(time.time() - t0, 3)
            att_diag = {
                "attempt_index": ai, "plan": plan, "seeds": seeds, "elapsed_s": elapsed,
                "success": bool(att.success), "failure_reason": att.failure_reason,
                "target_observed": (att.privileged or {}).get("target_observed"),
                "verification": (att.privileged or {}).get("verification"),
            }
            diag["attempts"].append(att_diag)
            print(f"[{task_id}] attempt {ai} plan={plan} success={att.success} "
                  f"reason={att.failure_reason} ({elapsed}s)", flush=True)
            if att.success:
                success = att
                successful_index = ai
                break
            # Diagnose and log the failed attempt outside the clean dataset.
            failed = _dict_only({
                **att_diag,
                "analysis": att.analysis,
                "target": att.target,
                "privileged": att.privileged,
                "trace": _failed_messages_for_diagnostics(att.session_record),
            })
            diag["failed_attempts"].append(failed)
        if success is None:
            diag["status"] = "failed_all_attempts"
            return None, diag
        label = "recovery" if diag["failed_attempts"] else "one_shot"
        # Minimize the verified success trajectory from clean reset/seed.
        min_log: list[dict[str, Any]] = []
        t0 = time.time()
        final, sp_stats = minimize_trajectory(runner, success, success.seeds, log=min_log)
        diag["minimization"] = {
            "stats": sp_stats, "log": min_log,
            "elapsed_s": round(time.time() - t0, 3),
            "success": bool(final.success),
            "failure_reason": final.failure_reason,
        }
        print(f"[{task_id}] minimized {sp_stats.get('calls_before')}->{sp_stats.get('calls_after')} "
              f"success={final.success} ({time.time()-t0:.1f}s)", flush=True)
        if not final.success:
            diag["status"] = "minimization_broke_verification"
            return None, diag
        final_turns = [{"text": t.get("text", ""),
                        "calls": [{"name": c["name"], "arguments": c["arguments"]}
                                  for c in t.get("calls") or []]}
                       for t in final.turns if t.get("calls")]
        flat_calls = [{"name": c["name"], "arguments": c["arguments"]}
                      for t in final_turns for c in t["calls"]]
        ev_ok, ev_reason = evidence_ok(flat_calls)
        if not ev_ok:
            diag["status"] = f"evidence_contract_failed:{ev_reason}"
            return None, diag
        # Independent deterministic replay check from reset with recorded seeds.
        rep = replay_turns(runner, final_turns, success.seeds)
        sig_final = canonical_signature(final)
        sig_rep = canonical_signature(rep)
        hashes_final = image_hashes(final)
        hashes_rep = image_hashes(rep)
        replay_ok = bool(rep.success and sig_final == sig_rep and hashes_final == hashes_rep)
        replay_check = {
            "success": bool(rep.success),
            "verified": bool(rep.success),
            "canonical_signature_match": bool(sig_final == sig_rep),
            "image_sha256_match": bool(hashes_final == hashes_rep),
            "canonical_signature": sig_final,
            "media_sha256": hashes_final,
            "tool_call_count": len(flat_calls),
        }
        if sig_final != sig_rep:
            replay_check["first_message_diff"] = _first_msg_diff(
                canonical_messages(final), canonical_messages(rep))
        if hashes_final != hashes_rep:
            replay_check["first_image_diff"] = _first_msg_diff(hashes_final, hashes_rep)
        diag["replay_check"] = replay_check
        if not replay_ok:
            print(f"[{task_id}] replay mismatch: {json.dumps(replay_check, default=str)[:2000]}", flush=True)
            diag["status"] = "deterministic_replay_failed"
            return None, diag
        # Fresh final record from the replay (exact execution trace of shortest path).
        masked_history_messages: list[dict[str, Any]] = []
        if label == "recovery":
            last_failed = diag["failed_attempts"][-1]
            # Reconstruct raw messages from the failed attempt trace stored above.
            masked_history_messages = last_failed.get("trace", {}).get("messages") or []
        verification = (rep.privileged or {}).get("verification") or {}
        if not (verification.get("verified") and verification.get("outcome") == "success"):
            diag["status"] = "final_verification_failed"
            return None, diag
        episode = {
            "sample_id": f"{task_id}__{label}",
            "task_id": task_id,
            "label": label,
            "objective": task["objective"],
            "final_session_record": rep.session_record,
            "masked_history_messages": masked_history_messages,
            "seeds": dict(success.seeds),
            "exploration_seeds_tried": exploration_seeds_tried,
            "shortest_path": {
                "calls_before": sp_stats["calls_before"],
                "calls_after": sp_stats["calls_after"],
                "removed_calls": sp_stats.get("removed_calls") or [],
            },
            "replay_check": replay_check,
            "verification_clean": _clean_verification(verification),
            "reviewer": "user_session_instruction",
            "approval_source": "explicit user instruction: build clean shortest-valid-path dataset",
            "diag": {
                "successful_attempt_index": successful_index,
                "successful_plan": success.plan,
                "seeds": dict(success.seeds),
                "failed_attempt_count": len(diag["failed_attempts"]),
                "verification_privileged": verification,
                "minimization_log": min_log,
                "initial_final_measurements": (rep.privileged or {}).get("target_observed") or success.privileged.get("target_observed"),
                "contact_seen": bool((rep.privileged or {}).get("contact_seen_during_action")),
            },
        }
        diag["status"] = "success"
        diag["label"] = label
        diag["final"] = episode["diag"]
        diag["replay_check"] = replay_check
        return episode, diag
    finally:
        try:
            app.shutdown()
        except Exception:
            pass


def _checkpoint_path(checkpoint_dir: Path, task_id: str) -> Path:
    return checkpoint_dir / f"{task_id}.json"


def _read_checkpoint(path: Path, task: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    if not path.is_file():
        return None, None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None, None
    if payload.get("schema") != "zion_agent.dataset_task_checkpoint.v1":
        return None, None
    saved_task = payload.get("task") or {}
    for key in ("objective", "cameras", "pitch_candidates", "yaw_candidates", "target_body", "action"):
        if saved_task.get(key) != task.get(key):
            return None, None
    return payload.get("episode"), payload.get("diag")


def _persist_episode_media(episode: dict[str, Any], checkpoint_dir: Path,
                          task_id: str) -> dict[str, Any]:
    """Copy episode-linked camera/overlay JPEGs beside the checkpoint and point
    the stored session record at those stable paths, so a later --resume/export
    still has media after temporary worker data directories are removed."""
    from zion_agent.training.exporter_v2 import _collect_image_candidates, _is_mask_ref

    session = episode.get("final_session_record")
    if not isinstance(session, dict):
        return episode
    msgs = session.get("messages") or []
    media_root = checkpoint_dir / "media" / task_id
    mapping: dict[str, str] = {}
    allowed = {".jpg", ".jpeg", ".png"}
    for cand in _collect_image_candidates(msgs):
        src = str(cand.get("path") or "")
        if not src or src in mapping:
            continue
        p = Path(src)
        if not p.is_file() or p.suffix.lower() not in allowed:
            continue
        if _is_mask_ref({"path": src, "kind": cand.get("kind")}):
            continue
        media_root.mkdir(parents=True, exist_ok=True)
        dest = media_root / p.name
        if dest.exists() and dest.resolve() != p.resolve():
            stem, suf = dest.stem, dest.suffix
            i = 1
            while (media_root / f"{stem}_{i}{suf}").exists() and (media_root / f"{stem}_{i}{suf}").resolve() != p.resolve():
                i += 1
            dest = media_root / f"{stem}_{i}{suf}"
        if dest.resolve() != p.resolve():
            shutil.copyfile(p, dest)
        mapping[src] = str(dest.resolve())
    if not mapping:
        return episode
    ordered = sorted(mapping.items(), key=lambda kv: -len(kv[0]))

    def _rewrite(obj: Any, key: str = "") -> Any:
        if key == "data":
            return obj
        if isinstance(obj, str):
            if "/" not in obj:
                return obj
            out = obj
            for old, new in ordered:
                if old in out:
                    out = out.replace(old, new)
            return out
        if isinstance(obj, dict):
            return {k: _rewrite(v, str(k)) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_rewrite(v, key) for v in obj]
        return obj

    episode = dict(episode)
    episode["final_session_record"] = _rewrite(session)
    if isinstance(episode.get("masked_history_messages"), list):
        episode["masked_history_messages"] = _rewrite(episode["masked_history_messages"])
    return episode


def _write_checkpoint(path: Path, task_id: str, task: dict[str, Any],
                      episode: dict[str, Any] | None, diag: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "zion_agent.dataset_task_checkpoint.v1",
        "task_id": task_id,
        "saved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "task": {k: task.get(k) for k in ("objective", "cameras", "pitch_candidates",
                                          "yaw_candidates", "target_body", "action")},
        "episode": episode,
        "diag": diag,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _run_task_worker(task_id: str, task: dict[str, Any], max_attempts: int,
                     run_root: str, checkpoint_dir: str) -> tuple[str, str, str]:
    """Run one task in a worker process and persist its checkpoint atomically."""
    ckpt = _checkpoint_path(Path(checkpoint_dir), task_id)
    try:
        episode, diag = run_task(task_id, task, max_attempts=max_attempts, run_root=Path(run_root))
    except Exception as exc:  # keep other tasks running; diagnose the failure
        episode = None
        diag = {"task_id": task_id, "objective": task.get("objective", ""),
                "failed_attempts": [], "attempts": [],
                "status": f"worker_error:{type(exc).__name__}: {exc}"}
    if episode is not None:
        episode = _persist_episode_media(episode, Path(checkpoint_dir), task_id)
    _write_checkpoint(ckpt, task_id, task, episode, diag)
    return task_id, str(ckpt), str(diag.get("status"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ROOT / "datasets" / "grpo_dataset_v2"))
    ap.add_argument("--diagnostics", default=str(ROOT / "datasets" / "grpo_dataset_v2_diagnostics"))
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--max-attempts", type=int, default=6)
    ap.add_argument("--workers", type=int, default=1,
                    help="Number of isolated task worker processes (each runs its own HarnessApp).")
    ap.add_argument("--resume", action="store_true",
                    help="Reuse successful per-task checkpoints from --checkpoint-dir.")
    ap.add_argument("--force", action="store_true",
                    help="Ignore existing checkpoints and re-run every selected task.")
    ap.add_argument("--checkpoint-dir", default="",
                    help="Per-task checkpoint directory (default: <diagnostics>/checkpoints).")
    args = ap.parse_args(argv)
    out = Path(args.out)
    diag_dir = Path(args.diagnostics)
    all_tasks = [s.name for s in list_scenes()]
    target_tasks = list(args.tasks) if args.tasks else all_tasks
    unknown = [t for t in target_tasks if t not in TASKS_V2]
    if unknown:
        print(f"Unknown task ids: {unknown}", file=sys.stderr)
        return 2
    run_root = Path(tempfile.mkdtemp(prefix="dataset_v2_run_", dir="/tmp/opencode"))
    checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else (diag_dir / "checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    episodes: list[dict[str, Any]] = []
    diagnostics: dict[str, Any] = {"tasks": {}, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    t0 = time.time()
    try:
        pending: list[str] = []
        for task_id in target_tasks:
            ckpt = _checkpoint_path(checkpoint_dir, task_id)
            if args.resume and not args.force:
                ep, diag = _read_checkpoint(ckpt, TASKS_V2[task_id])
                if ep is not None and diag is not None and diag.get("status") == "success":
                    print(f"[{task_id}] resume: using successful checkpoint", flush=True)
                    diagnostics["tasks"][task_id] = diag
                    episodes.append(ep)
                    continue
            pending.append(task_id)
        workers = max(1, int(args.workers))
        if workers > 1 and len(pending) > 1:
            ctx = multiprocessing.get_context("spawn")
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
                futures = {
                    pool.submit(_run_task_worker, tid, TASKS_V2[tid],                                 int(args.max_attempts), str(run_root), str(checkpoint_dir)): tid
                    for tid in pending
                }
                for fut in concurrent.futures.as_completed(futures):
                    tid = futures[fut]
                    try:
                        _, ckpt_path, status = fut.result()
                        payload = json.loads(Path(ckpt_path).read_text(encoding="utf-8"))
                        ep = payload.get("episode")
                        diag = payload.get("diag") or {"task_id": tid, "status": status}
                    except Exception as exc:
                        ep = None
                        diag = {"task_id": tid, "status": f"worker_error:{type(exc).__name__}: {exc}",
                                "failed_attempts": [], "attempts": []}
                    diagnostics["tasks"][tid] = diag
                    if ep is not None:
                        episodes.append(ep)
                    print(f"[{tid}] finished status={diag.get('status')}", flush=True)
        else:
            for task_id in pending:
                ckpt = _checkpoint_path(checkpoint_dir, task_id)
                ep, diag = run_task(task_id, TASKS_V2[task_id],
                                    max_attempts=args.max_attempts, run_root=run_root)
                if ep is not None:
                    ep = _persist_episode_media(ep, checkpoint_dir, task_id)
                _write_checkpoint(ckpt, task_id, TASKS_V2[task_id], ep, diag)
                diagnostics["tasks"][task_id] = diag
                if ep is not None:
                    episodes.append(ep)
        # Keep a stable task ordering in the exported dataset.
        order = {tid: i for i, tid in enumerate(target_tasks)}
        episodes.sort(key=lambda ep: order.get(str(ep.get("task_id")), 10**9))
        diag_dir.mkdir(parents=True, exist_ok=True)
        # Write privileged diagnostics outside the clean dataset.
        privileged = {
            "schema": "zion_agent.dataset_diagnostics.v2",
            "episodes": {ep["sample_id"]: ep.get("diag") or {} for ep in episodes},
        }
        (diag_dir / "privileged_evaluation.json").write_text(
            json.dumps(privileged, indent=2, sort_keys=True, ensure_ascii=False, default=str), encoding="utf-8")
        failed = {tid: {"attempts": d.get("attempts"), "failed_attempts": d.get("failed_attempts"),
                        "status": d.get("status")}
                  for tid, d in diagnostics["tasks"].items() if d.get("failed_attempts") or d.get("status") != "success"}
        (diag_dir / "failed_attempts.json").write_text(
            json.dumps(failed, indent=2, sort_keys=True, ensure_ascii=False, default=str), encoding="utf-8")
        repro = {ep["sample_id"]: {
            "random_seed": ep["seeds"].get("random_seed"),
            "numpy_seed": ep["seeds"].get("numpy_seed"),
            "scene_seed": ep["seeds"].get("scene_seed"),
            "task_variant_seed": ep["seeds"].get("task_variant_seed"),
            "exploration_seed": ep["seeds"].get("exploration_seed"),
            "exploration_seeds_tried": ep.get("exploration_seeds_tried"),
            "replay_check": ep.get("replay_check"),
        } for ep in episodes}
        (diag_dir / "reproducibility.json").write_text(
            json.dumps(repro, indent=2, sort_keys=True, ensure_ascii=False, default=str), encoding="utf-8")
        if not episodes:
            print("No verified episodes produced.", flush=True)
            return 3
        manifest = export_dataset_v2(episodes, out, manifest_extra={
            "selected_tasks": sorted(ep["task_id"] for ep in episodes),
            "diagnostics_location": "datasets/grpo_dataset_v2_diagnostics",
            "workers": workers,
        })
        hygiene = hygiene_dataset_v2(out)
        # Sanitization audit over the actual exported files.
        audit_rows = []
        for line in (out / "sft.jsonl").read_text(encoding="utf-8").splitlines():
            audit_rows.extend(audit_model_text(line))
        manifest_text = (out / "manifest.json").read_text(encoding="utf-8")
        manifest_audit = audit_model_text(manifest_text)
        sanitization_report = {
            "schema": "zion_agent.sanitization_audit.v2",
            "dataset": str(out),
            "model_facing_banned_terms_found": len(audit_rows),
            "manifest_banned_terms_found": len(manifest_audit),
            "grep_terms_checked": [
                "simulation", "simulated", "simulator", "MuJoCo", "physics", "sim_contact", "sim://",
                "scene_id", "scene_label", "mock", "fallback", "NOT SAM 3.1", "fake", "stub",
                "scripted", "oracle", "evaluation_only", "ground_truth", "privileged", "ReBot",
                "B601", "canonical example", "supports_simulation", "in-process", "source_session_id",
                "episode_generation", "dataset_generation",
            ],
            "findings": audit_rows[:20] + manifest_audit[:20],
            "ok": not audit_rows and not manifest_audit,
        }
        (diag_dir / "sanitization_audit.json").write_text(
            json.dumps(sanitization_report, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
        (diag_dir / "replay_report.json").write_text(
            json.dumps({ep["sample_id"]: ep.get("replay_check") for ep in episodes},
                       indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
        (diag_dir / "minimization_log.json").write_text(
            json.dumps({ep["sample_id"]: ep.get("diag", {}).get("minimization_log")
                        for ep in episodes}, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
        # Write the clean visualizer outside the dataset directory.
        _write_viewer(out, ROOT / "datasets" / "grpo_dataset_v2_viewer")
        result = {
            "out": str(out),
            "counts": manifest["counts"],
            "labels": manifest["counts"]["labels"],
            "shortest_path": manifest["shortest_path"],
            "hygiene": hygiene["ok"],
            "replay_all_pass": manifest["reproducibility"]["deterministic_replay"]["all_pass"],
            "sanitization_ok": sanitization_report["ok"],
            "elapsed_s": round(time.time() - t0, 2),
        }
        (diag_dir / "build_summary.json").write_text(
            json.dumps(result, indent=2, sort_keys=True, default=str), encoding="utf-8")
        print(json.dumps(result, indent=2, default=str), flush=True)
        return 0
    finally:
        shutil.rmtree(run_root, ignore_errors=True)


def _write_viewer(dataset_dir: Path, viewer_dir: Path) -> None:
    rows = [json.loads(line) for line in (dataset_dir / "sft.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    viewer_dir.mkdir(parents=True, exist_ok=True)
    data = []
    for row in rows:
        media = {m["path"]: m for m in row.get("media_files") or []}
        meta = row.get("metadata") or {}
        tid = str(meta.get("task_id") or "")
        task_prompts = TASKS_V2.get(tid, {}) or {}
        data.append({
            "sample_id": row["sample_id"],
            "label": row["label"],
            "objective": row["objective"],
            "prompt_variations": list(task_prompts.get("prompt_variations") or []),
            "prompt_variations_pt_br": list(task_prompts.get("prompt_variations_pt_br") or []),
            "messages": row["messages"],
            "images": row["images"],
            "media": {k: f"../{dataset_dir.name}/{k}" for k in media},
        })
    (viewer_dir / "viewer_data.js").write_text(
        "window.DATASET = " + json.dumps(data, ensure_ascii=False, sort_keys=True, default=str) + ";\n",
        encoding="utf-8")
    html = """<!doctype html><html><head><meta charset="utf-8"><title>Clean shortest-path dataset v2</title>
<style>body{font-family:system-ui,sans-serif;margin:16px;background:#f6f7f9;color:#111}
.row{background:#fff;border:1px solid #d9dde3;border-radius:8px;margin:12px 0;padding:12px}
.msg{padding:8px;margin:6px 0;border-radius:6px;white-space:pre-wrap;font-size:13px}
.system{background:#eef1f6}.user{background:#e8f3ff}.assistant{background:#eefaf0}.tool{background:#f4f4f4;font-family:monospace}
.imgs{display:flex;flex-wrap:wrap;gap:8px;margin-top:6px}.imgs img{max-width:420px;border:1px solid #aaa;border-radius:4px}
.badge{display:inline-block;padding:2px 8px;border-radius:10px;background:#dbeafe;margin-left:6px}
.recovery .badge{background:#fde68a}.one_shot .badge{background:#bbf7d0}.variations{background:#f5f3ff;border-left:3px solid #8b5cf6;padding:6px 8px;margin:6px 0;font-size:13px}.variations ul{margin:4px 0 0 18px;padding:0}.variations li{margin:2px 0}.ptbr{background:#ecfeff;border-left-color:#06b6d4}</style></head><body>
<h1>Clean shortest-valid-path dataset v2</h1><div id="root"></div>
<script src="viewer_data.js"></script><script>
const root=document.getElementById('root');
for (const row of window.DATASET){
  const div=document.createElement('div'); div.className='row '+row.label;
  const h=document.createElement('h3'); h.textContent=row.sample_id;
  const b=document.createElement('span'); b.className='badge'; b.textContent=row.label; h.appendChild(b); div.appendChild(h);
  const o=document.createElement('p'); o.textContent='Prompt: '+row.objective; div.appendChild(o);
  if(row.prompt_variations && row.prompt_variations.length){
    const vd=document.createElement('div'); vd.className='variations';
    const vh=document.createElement('strong'); vh.textContent='Prompt variations:'; vd.appendChild(vh);
    const vul=document.createElement('ul'); for(const p of row.prompt_variations){ const li=document.createElement('li'); li.textContent=p; vul.appendChild(li); }
    vd.appendChild(vul); div.appendChild(vd);
  }
  if(row.prompt_variations_pt_br && row.prompt_variations_pt_br.length){
    const pd=document.createElement('div'); pd.className='variations ptbr';
    const ph=document.createElement('strong'); ph.textContent='Variações em português (pt-BR):'; pd.appendChild(ph);
    const pul=document.createElement('ul'); for(const p of row.prompt_variations_pt_br){ const li=document.createElement('li'); li.textContent=p; pul.appendChild(li); }
    pd.appendChild(pul); div.appendChild(pd);
  }
  for (const m of row.messages){
    if(m.role==='system') continue;
    const md=document.createElement('div'); md.className='msg '+m.role;
    md.textContent=m.role.toUpperCase()+(m.name?' ('+m.name+')':'')+': '+m.content;
    if(m.tool_calls){ for(const c of m.tool_calls){ const tc=document.createElement('pre'); tc.textContent='CALL '+c.name+' '+JSON.stringify(c.arguments); md.appendChild(tc);} }
    if(m.images && m.images.length){ const box=document.createElement('div'); box.className='imgs'; for(const im of m.images){ const a=document.createElement('a'); a.href='../'+DATASET_DIR+'/'+im.path; a.target='_blank'; const img=document.createElement('img'); img.src=a.href; a.appendChild(img); box.appendChild(a);} md.appendChild(box);}
    div.appendChild(md);
  }
  root.appendChild(div);
}
const DATASET_DIR = 'grpo_dataset_v2';
</script></body></html>"""
    html = html.replace("const DATASET_DIR = 'grpo_dataset_v2';", f"const DATASET_DIR = '{dataset_dir.name}';")
    (viewer_dir / "index.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
