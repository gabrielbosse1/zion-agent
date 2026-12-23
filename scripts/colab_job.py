#!/usr/bin/env python3
"""Run one job on a Colab runtime and give the runtime back when it ends, hangs or takes too long.

    nohup python3 scripts/colab_job.py --name grpo --max-hours 3 --hf-repo you/checkpoints \
        --keep outputs/training/pipeline_result.json -- bash job.sh >/dev/null 2>&1 &

Nobody has to stay connected: the job's log and the files named with --keep are uploaded every few
minutes and before the runtime goes. Needs only Python's standard library, so it can start before
anything is installed and count the installation too. The Hugging Face token comes from its login file.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

UPLOAD = """
import sys
from pathlib import Path
from huggingface_hub import CommitOperationAdd, HfApi
repo, folder, *paths = sys.argv[1:]
files = [f for p in map(Path, paths) for f in ([p] if p.is_file() else sorted(p.rglob("*"))) if f.is_file()]
api = HfApi()
api.create_repo(repo, private=True, exist_ok=True)
if files:
    api.create_commit(repo, [CommitOperationAdd(f"{folder}/{f.as_posix().lstrip('/')}", f) for f in files],
                      commit_message=f"Results of {folder}")
"""


def runtime_address() -> str:
    """Address of Colab's runtime manager, also from a shell that did not inherit it."""
    name = "TBE_RUNTIME_ADDR"
    if os.environ.get(name):
        return os.environ[name]
    for environ in Path("/proc").glob("[0-9]*/environ"):
        try:
            entries = environ.read_bytes().split(b"\0")
        except OSError:
            continue
        for entry in entries:
            if entry.startswith(name.encode() + b"="):
                return entry.split(b"=", 1)[1].decode()
    return ""


def release(address: str) -> None:
    """Give the runtime back, as ``google.colab.runtime.unassign`` does. Repeats until it is gone."""
    for _ in range(20):
        try:
            urllib.request.urlopen(urllib.request.Request(f"http://{address}/unassign", method="POST"), timeout=30)
        except OSError as exc:
            print(f"could not release the runtime: {exc}", flush=True)
        time.sleep(15)


def gpu_percent() -> int | None:
    """Current load of the GPU, or None without one."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=20,
        )
        return max(int(line) for line in out.stdout.split())
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def why_stop(now: float, started: float, written: float, busy: float, args: argparse.Namespace, gpu: bool) -> str:
    """The reason to end a running job now, or an empty string."""
    if now - started > args.max_hours * 3600:
        return f"it ran longer than {args.max_hours} hours"
    if now - written > args.silent_minutes * 60:
        return f"it wrote nothing for {args.silent_minutes} minutes"
    if gpu and now - busy > args.idle_minutes * 60:
        return f"the GPU was idle for {args.idle_minutes} minutes"
    return ""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True)
    parser.add_argument("--max-hours", type=float, required=True)
    parser.add_argument("--idle-minutes", type=float, default=12)
    parser.add_argument("--silent-minutes", type=float, default=45)
    parser.add_argument("--upload-minutes", type=float, default=10)
    parser.add_argument("--hf-repo", default="")
    parser.add_argument("--keep", nargs="+", default=[], help="files and folders to upload besides the log")
    parser.add_argument("--log", default="")
    parser.add_argument("--no-release", action="store_true", help="for a test outside Colab")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("there is no command to run")
    address = runtime_address()
    if not address and not args.no_release:
        print("Colab's runtime manager was not found; the runtime could not be released. Nothing was started.")
        return 2
    log = Path(args.log or f"{args.name}.log").resolve()

    def upload(limit_s: float) -> None:
        if not args.hf_repo:
            return
        paths = [str(log), *(p for p in args.keep if Path(p).exists())]
        call = [sys.executable, "-c", UPLOAD, args.hf_repo, f"jobs/{args.name}", *paths]
        try:
            done = subprocess.run(call, capture_output=True, text=True, timeout=limit_s)
            if done.returncode:
                note(f"upload failed: {done.stderr.strip()[-300:]}")
        except subprocess.TimeoutExpired:
            note("upload took too long")

    def note(text: str) -> None:
        with log.open("a", encoding="utf-8") as handle:
            handle.write(f"[job] {time.strftime('%H:%M:%S', time.gmtime())} {text}\n")

    # A second process holds the time limit in case this one is killed, for example without memory.
    if address and not args.no_release and os.fork() == 0:
        os.setsid()
        time.sleep(args.max_hours * 3600 + 1800)
        release(address)
        os._exit(0)
    code = 1
    try:
        note("started: " + " ".join(command))
        with log.open("ab") as out:
            job = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        started = busy = uploaded = time.time()
        gpu, reason = gpu_percent() is not None, ""
        while job.poll() is None and not reason:
            time.sleep(5)
            now = time.time()
            if (gpu_percent() or 0) >= 5:
                busy = now
            if now - uploaded > args.upload_minutes * 60:
                upload(300)
                uploaded = time.time()
            reason = why_stop(now, started, log.stat().st_mtime, busy, args, gpu)
        if reason:
            os.killpg(job.pid, signal.SIGTERM)
            try:
                job.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(job.pid, signal.SIGKILL)
                job.wait()
            note(f"stopped because {reason}")
        code = job.returncode
        note(f"ended with exit code {code} after {(time.time() - started) / 60:.1f} minutes")
        upload(1200)
    finally:
        if address and not args.no_release:
            release(address)
    return code


if __name__ == "__main__":
    sys.exit(main())
