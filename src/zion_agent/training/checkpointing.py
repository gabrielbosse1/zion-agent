"""Crash-safe checkpoints: atomic local writes, verified uploads, automatic resume.

A checkpoint is one directory, ``<stage>/step_000025``::

    adapter_state.pt  optimizer.pt  extra.pt  rng.pt  trainer_state.json  manifest.json

``manifest.json`` is written last and lists the size and SHA-256 of every other file, so
a directory without a matching manifest is never treated as a checkpoint. Locally a
checkpoint appears through one rename; on the Hub it appears through one commit, which
means an interrupted save or upload leaves the previous checkpoint in charge.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

CHECKPOINT_FORMAT = "zion_agent.checkpoint.v2"
STAGES = ("sft", "grpo", "rl")
MANIFEST = "manifest.json"
_REF = re.compile(r"^(sft|grpo|rl)/step_(\d{6,})$")
# Changing any of these makes stored tensors meaningless; everything else only warns.
STRICT_KEYS = ("model_id", "model_revision", "adapter")


class CheckpointError(Exception):
    """A checkpoint is missing, corrupted, incompatible or could not be uploaded."""


class Hub(Protocol):
    """Remote storage used by :class:`CheckpointStore`."""

    def files(self) -> dict[str, dict[str, Any]]:
        """Return ``path -> {"size": int, "sha256": str | None}`` for every stored file."""

    def upload(self, folder: Path, ref: str) -> None:
        """Publish ``folder`` as ``ref`` in a single commit."""

    def download(self, ref: str, target: Path) -> None:
        """Copy every file of ``ref`` into ``target``."""

    def delete(self, refs: list[str]) -> None:
        """Remove old checkpoints."""


class HuggingFaceHub:
    """Private model repository on the Hugging Face Hub. The token is only held in memory."""

    def __init__(self, repo_id: str, token: str, *, prefix: str = "checkpoints", private: bool = True):
        from huggingface_hub import HfApi

        if not token:
            raise CheckpointError("A Hugging Face token with write access is required for checkpoint uploads.")
        self.repo_id, self.prefix = repo_id, prefix.strip("/")
        self.api = HfApi(token=token)
        self.api.create_repo(repo_id, private=private, exist_ok=True)

    def files(self) -> dict[str, dict[str, Any]]:
        from huggingface_hub.hf_api import RepoFile

        out = {}
        for entry in self.api.list_repo_tree(self.repo_id, recursive=True):
            if isinstance(entry, RepoFile) and entry.path.startswith(self.prefix + "/"):
                out[entry.path[len(self.prefix) + 1:]] = {
                    "size": entry.size, "sha256": entry.lfs.sha256 if entry.lfs else None}
        return out

    def upload(self, folder: Path, ref: str) -> None:
        self.api.upload_folder(repo_id=self.repo_id, folder_path=str(folder),
                               path_in_repo=f"{self.prefix}/{ref}", commit_message=f"Checkpoint {ref}")

    def download(self, ref: str, target: Path) -> None:
        root = target.parent / f".hub-{target.name}"
        self.api.snapshot_download(self.repo_id, allow_patterns=[f"{self.prefix}/{ref}/*"], local_dir=str(root))
        shutil.copytree(root / self.prefix / ref, target, dirs_exist_ok=True)
        shutil.rmtree(root, ignore_errors=True)

    def delete(self, refs: list[str]) -> None:
        from huggingface_hub import CommitOperationDelete

        operations = [CommitOperationDelete(f"{self.prefix}/{ref}/", is_folder=True) for ref in refs]
        self.api.create_commit(self.repo_id, operations=operations, commit_message="Remove old checkpoints")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def verify(path: str | Path) -> dict[str, Any]:
    """Return the manifest after checking every file, or raise :class:`CheckpointError`."""
    path = Path(path)
    try:
        manifest = json.loads((path / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CheckpointError(f"{path} has no readable manifest") from exc
    if manifest.get("format") != CHECKPOINT_FORMAT:
        raise CheckpointError(f"{path} uses unsupported format {manifest.get('format')!r}")
    for name, info in manifest["files"].items():
        file = path / name
        if not file.is_file() or file.stat().st_size != info["size"] or _sha256(file) != info["sha256"]:
            raise CheckpointError(f"{path}: {name} is missing or corrupted")
    return manifest


def check_compatible(manifest: dict[str, Any], identity: dict[str, Any]) -> list[str]:
    """Refuse a checkpoint of another model or adapter; return the harmless differences."""
    saved = manifest.get("identity") or {}
    broken = [f"{k}: checkpoint {saved.get(k)!r}, run {identity.get(k)!r}"
              for k in STRICT_KEYS if saved.get(k) != identity.get(k)]
    if broken:
        raise CheckpointError("incompatible checkpoint; " + "; ".join(broken))
    return [k for k in sorted(set(saved) | set(identity)) if saved.get(k) != identity.get(k)]


@dataclass
class Checkpoint:
    """A verified local checkpoint."""

    ref: str
    path: Path
    manifest: dict[str, Any]

    @property
    def stage(self) -> str:
        return self.ref.split("/")[0]

    @property
    def step(self) -> int:
        return int(self.manifest["step"])

    @property
    def complete(self) -> bool:
        """True when the stage finished, so a resume continues with the next stage."""
        return bool(self.manifest["complete"])


def _order(ref: str) -> tuple[int, int]:
    match = _REF.match(ref)
    assert match
    return STAGES.index(match[1]), int(match[2])


class CheckpointStore:
    """Save, upload, find and restore the checkpoints of one run.

    Args:
        root: Local checkpoint directory.
        identity: Model, adapter, dataset, prompt and config identifiers of this run.
        hub: Remote storage, or None to keep checkpoints local only.
        keep_last: Checkpoints kept per stage. The best one is kept as well.
        upload_attempts: Tries per upload, with exponential waits in between.
    """

    def __init__(self, root: str | Path, identity: dict[str, Any], *, hub: Hub | None = None,
                 keep_last: int = 3, upload_attempts: int = 4, sleep: Callable[[float], None] = time.sleep):
        self.root, self.identity, self.hub = Path(root), dict(identity), hub
        self.keep_last, self.upload_attempts, self._sleep = max(1, keep_last), max(1, upload_attempts), sleep
        self.root.mkdir(parents=True, exist_ok=True)
        self.pending: list[str] = []
        self.warnings: list[str] = []

    # -- writing ------------------------------------------------------------ #

    def save(self, stage: str, step: int, write: Callable[[Path], None], *, complete: bool = False,
             best: str = "") -> Path:
        """Write one checkpoint atomically, then upload it.

        ``write`` receives an empty directory. A failed upload does not stop training: the
        checkpoint stays queued in ``pending`` and is retried by the next save or :meth:`flush`.
        """
        ref = f"{stage}/step_{step:06d}"
        final = self.root / ref
        staging = final.with_name(f".{final.name}.tmp")
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True)
        write(staging)
        files = {p.relative_to(staging).as_posix(): {"size": p.stat().st_size, "sha256": _sha256(p)}
                 for p in sorted(staging.rglob("*")) if p.is_file()}
        manifest = {"format": CHECKPOINT_FORMAT, "stage": stage, "step": step, "complete": complete,
                    "best": best, "identity": self.identity, "created": time.time(), "files": files}
        with (staging / MANIFEST).open("w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=1)
            handle.flush()
            os.fsync(handle.fileno())
        shutil.rmtree(final, ignore_errors=True)
        staging.rename(final)
        if self.hub is not None:
            self.pending = [r for r in self.pending if r != ref] + [ref]
            self._upload_pending()
        self._prune(stage, best)
        return final

    def _upload_pending(self) -> None:
        for ref in list(self.pending):
            if not (self.root / ref / MANIFEST).is_file():
                self.pending.remove(ref)
                continue
            error = self._upload(ref)
            if error:
                self.warnings.append(f"upload of {ref} failed: {error}")
                print(f"[checkpoint] {self.warnings[-1]}; it will be retried")
                return
            self.pending.remove(ref)

    def _upload(self, ref: str) -> str:
        assert self.hub is not None
        error = ""
        for attempt in range(self.upload_attempts):
            if attempt:
                self._sleep(2.0**attempt)
            try:
                self.hub.upload(self.root / ref, ref)
                self._verify_remote(ref)
                return ""
            except Exception as exc:  # network and Hub errors have no common base class
                error = f"{type(exc).__name__}: {exc}"
        return error

    def _verify_remote(self, ref: str) -> None:
        assert self.hub is not None
        manifest = json.loads((self.root / ref / MANIFEST).read_text(encoding="utf-8"))
        remote = self.hub.files()
        for name, info in manifest["files"].items():
            stored = remote.get(f"{ref}/{name}")
            if stored is None or stored["size"] != info["size"] or stored["sha256"] not in (None, info["sha256"]):
                raise CheckpointError(f"uploaded file {ref}/{name} does not match the local copy")
        if f"{ref}/{MANIFEST}" not in remote:
            raise CheckpointError(f"uploaded checkpoint {ref} has no manifest")

    def flush(self) -> None:
        """Upload everything still queued; raise if the newest state is not safely stored."""
        if self.hub is not None and self.pending:
            self._upload_pending()
            if self.pending:
                raise CheckpointError(f"not uploaded: {self.pending}; {self.warnings[-1]}")

    def _prune(self, stage: str, best: str) -> None:
        def old(refs: list[str]) -> list[str]:
            mine = sorted((r for r in refs if r.startswith(stage + "/")), key=_order)
            return [r for r in mine[: -self.keep_last] if r != best and r not in self.pending]

        for ref in old(self._local_refs()):
            shutil.rmtree(self.root / ref)
        if self.hub is not None and not self.pending:
            try:
                stale = old(self._remote_refs())
                if stale:
                    self.hub.delete(stale)
            except Exception as exc:  # cleanup must never cost a training run
                self.warnings.append(f"could not remove old checkpoints: {exc}")

    # -- reading ------------------------------------------------------------ #

    def _local_refs(self) -> list[str]:
        refs = (p.parent.relative_to(self.root).as_posix() for p in self.root.glob(f"*/step_*/{MANIFEST}"))
        return [r for r in refs if _REF.match(r)]

    def _remote_refs(self) -> list[str]:
        if self.hub is None:
            return []
        return [p[: -len(MANIFEST) - 1] for p in self.hub.files()
                if p.endswith("/" + MANIFEST) and _REF.match(p[: -len(MANIFEST) - 1])]

    def available(self) -> list[str]:
        """Every checkpoint reference, newest first, local and remote."""
        return sorted(set(self._local_refs()) | set(self._remote_refs()), key=_order, reverse=True)

    def load(self, ref: str) -> Checkpoint:
        """Return one verified, compatible checkpoint, downloading it when needed."""
        if not _REF.match(ref):
            raise CheckpointError(f"{ref!r} is not a checkpoint; expected e.g. sft/step_000025")
        path = self.root / ref
        try:
            manifest = verify(path)
        except CheckpointError:
            if ref not in self._remote_refs():
                raise
            assert self.hub is not None
            staging = path.with_name(f".{path.name}.download")
            shutil.rmtree(staging, ignore_errors=True)
            staging.mkdir(parents=True)
            self.hub.download(ref, staging)
            manifest = verify(staging)
            shutil.rmtree(path, ignore_errors=True)
            staging.rename(path)
        changed = check_compatible(manifest, self.identity)
        if changed:
            self.warnings.append(f"{ref} was saved with different {', '.join(changed)}")
            print(f"[checkpoint] {self.warnings[-1]}")
        return Checkpoint(ref, path, manifest)

    def resolve(self, resume: str) -> Checkpoint | None:
        """``"auto"``: newest usable checkpoint; ``"none"``: start fresh; otherwise that reference.

        ``auto`` skips corrupted checkpoints but still raises for an incompatible one, since
        silently training from scratch would hide a configuration mistake.
        """
        if resume in ("", "none"):
            return None
        if resume != "auto":
            return self.load(resume)
        for ref in self.available():
            try:
                return self.load(ref)
            except CheckpointError as exc:
                if "incompatible checkpoint" in str(exc):
                    raise
                self.warnings.append(f"skipped {ref}: {exc}")
                print(f"[checkpoint] {self.warnings[-1]}")
        return None


class ResumableTrainer:
    """Checkpoint behaviour shared by the three stage trainers.

    Subclasses set ``stage``, ``loaded``, ``_optimizer``, ``config``, ``history``,
    ``global_step``, ``best_metric`` and ``checkpoints``, and list their stateful random
    streams in ``rng_streams``. Stage-specific tensors go through ``_extra_state``.
    """

    stage: str = ""
    checkpoints: CheckpointStore
    loaded: Any
    _optimizer: Any
    config: Any
    history: list[dict[str, Any]]
    global_step: int
    best_metric: float
    best_checkpoint: str = ""
    rng_streams: dict[str, Any]

    def _extra_state(self) -> dict[str, Any]:
        """Stage-specific state: data cursor, reference policy, heads."""
        return {}

    def _load_extra_state(self, state: dict[str, Any]) -> None:
        """Inverse of :meth:`_extra_state`."""

    def _save_checkpoint(self, *, complete: bool = False, best: bool = False) -> Path:
        """Save everything needed to continue with the next step as if never interrupted."""
        import torch

        from ..rng import capture_rng_state
        from .lora_adapter import adapter_state_dict

        if best:
            self.best_checkpoint = f"{self.stage}/step_{self.global_step:06d}"

        def write(folder: Path) -> None:
            adapter = adapter_state_dict(self.loaded.model)
            if adapter:
                torch.save(adapter, folder / "adapter_state.pt")
            else:
                self.loaded.model.save_pretrained(str(folder / "model"))
            torch.save(self._optimizer.state_dict(), folder / "optimizer.pt")
            torch.save(self._extra_state(), folder / "extra.pt")
            torch.save(capture_rng_state(**self.rng_streams), folder / "rng.pt")
            state = {
                "stage": self.stage, "global_step": self.global_step, "config": self.config.to_dict(),
                "best_metric": self.best_metric, "best_checkpoint": self.best_checkpoint,
                "learning_rate": self._optimizer.param_groups[0]["lr"],
                # No loss scaling is used: training runs in float32 or bfloat16.
                "grad_scaler": None, "history": self.history[-200:],
            }
            (folder / "trainer_state.json").write_text(json.dumps(state, indent=1, default=str), encoding="utf-8")

        return self.checkpoints.save(self.stage, self.global_step, write, complete=complete,
                                     best=self.best_checkpoint)

    def _load_weights(self, path: Path) -> None:
        import torch

        from .lora_adapter import load_adapter_state_dict, lora_modules

        if (path / "adapter_state.pt").is_file():
            state = torch.load(path / "adapter_state.pt", map_location="cpu", weights_only=True)
            restored = load_adapter_state_dict(self.loaded.model, state)
            if restored != len(lora_modules(self.loaded.model)) or 2 * restored != len(state):
                raise CheckpointError(f"adapter in {path} does not match the model's adapter layers")

    def _load_checkpoint(self, path: str | Path) -> None:
        """Restore a verified checkpoint into the constructed model and optimizer."""
        import torch

        from ..rng import restore_rng_state

        path = Path(path)
        verify(path)
        state = json.loads((path / "trainer_state.json").read_text(encoding="utf-8"))
        if state["stage"] != self.stage:
            raise CheckpointError(f"{path} belongs to stage {state['stage']!r}, not {self.stage!r}")
        self._load_weights(path)
        self._optimizer.load_state_dict(torch.load(path / "optimizer.pt", map_location="cpu", weights_only=True))
        # RNG and cursor state hold Python tuples/NumPy arrays; the SHA-256 check above
        # guarantees the file is the one this project wrote.
        self._load_extra_state(torch.load(path / "extra.pt", map_location="cpu", weights_only=False))
        self.global_step = int(state["global_step"])
        self.best_metric = float(state["best_metric"])
        self.best_checkpoint = str(state["best_checkpoint"])
        self.history = list(state["history"])
        restore_rng_state(torch.load(path / "rng.pt", map_location="cpu", weights_only=False), **self.rng_streams)

    def _restore_best_weights(self) -> str:
        """After a regression gate, go back to the best evaluated weights, whichever step had them."""
        if not self.best_checkpoint:
            return ""
        self._load_weights(self.checkpoints.load(self.best_checkpoint).path)
        return self.best_checkpoint
