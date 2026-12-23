"""RL environments stepped side by side, spread over the CPU cores.

An environment spends its time in Python, so threads would not help. Workers are started with
``spawn``: a forked copy of a process that already uses CUDA or OpenGL does not work.
"""

from __future__ import annotations

import multiprocessing
import os
import sys
from collections.abc import Callable
from typing import Any

import numpy as np

from ..rng import derive_seed

EnvFactory = Callable[[dict[str, Any], int], Any]
Transition = tuple[dict[str, Any], float, bool, bool, dict[str, Any]]

# A step takes milliseconds and a start up to a minute, so this long means that the simulation hangs.
ANSWER_LIMIT_S = 600.0
MAX_FAILURES = 5
GOOD_STEPS_PER_FAILURE = 50


class WorkerLost(RuntimeError):
    """A worker process ended, hangs or reported an error."""


def _finite(transition: Transition) -> bool:
    """Whether a simulation still has usable numbers; one that has become unstable does not."""
    obs, reward = transition[0], transition[1]
    return bool(np.isfinite(reward)) and all(np.isfinite(np.asarray(v, dtype=float)).all() for v in obs.values())


def _work(pipe: Any, make: EnvFactory, jobs: list[tuple[int, dict[str, Any], int]]) -> None:
    envs: dict[int, Any] = {}
    try:
        for index, config, seed in jobs:
            envs[index] = make(config, seed)
        if "mujoco" in sys.modules:
            # MuJoCo keeps parsed meshes for the next scene, 225 MB for the reBot. There is no next scene here.
            mujoco = sys.modules["mujoco"]
            mujoco.mj_clearCache(mujoco.mj_getCache())
        pipe.send(("ready", {i: int(np.prod(e.action_space.shape)) for i, e in envs.items()}))
        while True:
            command, values = pipe.recv()
            if command == "close":
                return
            if command == "reset":
                pipe.send(("ok", {i: envs[i].reset(seed=v)[0] for i, v in values.items()}))
            else:
                pipe.send(("ok", {i: envs[i].step(v) for i, v in values.items()}))
    except (EOFError, KeyboardInterrupt):
        return
    except Exception as exc:
        pipe.send(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        for env in envs.values():
            env.close()


class VectorEnvs:
    """A fixed list of environments, addressed by index.

    They are spread over ``processes`` worker processes, by default one per CPU core: more would
    not be faster, and each needs memory for its own copy of the libraries. With ``processes=0``
    they run in this process, for tests and for factories that cannot be sent to another one.

    A simulation that crashes, hangs or gives numbers that are not finite is started again, so it
    costs its episode and not the training run. That episode ends with ``info["lost"]``: it says
    nothing about the policy. :data:`GOOD_STEPS_PER_FAILURE` good steps make up for one failure;
    when :data:`MAX_FAILURES` have piled up, something is really broken and the error is raised.
    """

    def __init__(
        self, make: EnvFactory, configs: list[dict[str, Any]], seeds: list[int], *, processes: int | None = None
    ):
        self._local: list[Any] = []
        self._pipes: list[Any] = []
        self._workers: list[Any] = []
        self._make = make
        self._jobs = [(i, c, s) for i, (c, s) in enumerate(zip(configs, seeds, strict=True))]
        self.restarts = 0
        self._failures = 0.0
        self._unready: set[int] = set()  # started again, and not reset since
        jobs = self._jobs
        try:
            if processes == 0:
                self._local = [make(c, s) for _, c, s in jobs]
                self.action_dims = [int(np.prod(e.action_space.shape)) for e in self._local]
                return
            count = min(processes or os.cpu_count() or 1, len(jobs))
            self._pipes, self._workers = [None] * count, [None] * count
            for number in range(count):
                self._start(number)
            dims: dict[int, int] = {}
            for number in range(count):
                dims.update(self._receive(number))
            self.action_dims = [dims[i] for i in range(len(jobs))]
        except BaseException:
            self.close()
            raise

    def __len__(self) -> int:
        return len(self.action_dims)

    def _start(self, number: int) -> None:
        """Start one worker process with its share of the environments."""
        context = multiprocessing.get_context("spawn")
        threads = os.environ.get("OMP_NUM_THREADS")
        os.environ["OMP_NUM_THREADS"] = "1"  # one core per worker, not all cores for each
        try:
            here, there = context.Pipe()
            jobs = self._jobs[number :: len(self._pipes)]
            worker = context.Process(target=_work, args=(there, self._make, jobs), daemon=True)
            worker.start()
            there.close()
            self._pipes[number], self._workers[number] = here, worker
        finally:
            if threads is None:
                del os.environ["OMP_NUM_THREADS"]
            else:
                os.environ["OMP_NUM_THREADS"] = threads

    def _receive(self, number: int) -> Any:
        try:
            if not self._pipes[number].poll(ANSWER_LIMIT_S):
                raise WorkerLost(f"RL worker {number} has not answered for {ANSWER_LIMIT_S:.0f} s")
            status, value = self._pipes[number].recv()
        except (EOFError, OSError) as exc:
            raise WorkerLost(f"RL worker {number} ended unexpectedly, for example without memory") from exc
        if status == "error":
            raise WorkerLost(f"RL worker {number} failed: {value}")
        return value

    def _failed(self, problem: str) -> None:
        self._failures += 1
        self.restarts += 1
        if self._failures >= MAX_FAILURES:
            raise RuntimeError(f"{problem} (simulations fail too often: {self.restarts} times so far)")
        print(f"[RL] WARNING: {problem}; starting it again", flush=True)

    def _restart(self, number: int) -> list[int]:
        """Replace a lost worker and return the environments whose episodes went with it."""
        while True:
            self._workers[number].kill()
            self._workers[number].join()
            self._pipes[number].close()
            self._start(number)
            try:
                return list(self._receive(number))
            except WorkerLost as exc:
                self._failed(str(exc))

    def _ask(self, command: str, values: dict[int, Any]) -> tuple[dict[int, Any], list[int]]:
        """Return the answers, and the environments that were started again and need a reset."""
        count = len(self._pipes)
        shares = {n: {i: v for i, v in values.items() if i % count == n} for n in range(count)}
        shares = {n: share for n, share in shares.items() if share}
        out: dict[int, Any] = {}
        lost: list[int] = []
        for number, share in shares.items():
            try:
                self._pipes[number].send((command, share))
            except OSError:
                pass  # the worker is gone; receiving says so
        for number in shares:
            try:
                out.update(self._receive(number))
            except WorkerLost as exc:
                self._failed(str(exc))
                lost += self._restart(number)
        return {i: out[i] for i in values if i in out}, lost

    def _new_seed(self, index: int) -> int:
        return derive_seed(self._jobs[index][2], "restart", self.restarts)

    def reset(self, seeds: dict[int, int]) -> dict[int, dict[str, Any]]:
        """Start a new episode in the given environments and return their first observations.

        Environments that share a lost worker with one of these lose their episode too; their next
        step says so.
        """
        if self._local:
            return {i: self._local[i].reset(seed=s)[0] for i, s in seeds.items()}
        out: dict[int, dict[str, Any]] = {}
        while len(out) < len(seeds):
            answers, lost = self._ask("reset", {i: s for i, s in seeds.items() if i not in out})
            out.update(answers)
            self._unready |= set(lost)
            self._unready -= set(answers)
            for i in set(lost) & set(seeds):
                out.pop(i, None)
                seeds = {**seeds, i: self._new_seed(i)}
        return {i: out[i] for i in seeds}

    def step(self, actions: dict[int, np.ndarray]) -> dict[int, Transition]:
        """Apply one action in each given environment; those in different processes move at the same time."""
        if self._local:
            out, lost = {i: self._local[i].step(a) for i, a in actions.items()}, set()
        else:
            out, gone = self._ask("step", {i: a for i, a in actions.items() if i not in self._unready})
            self._unready |= set(gone)
            lost = self._unready & set(actions)
        for i, transition in out.items():
            if not _finite(transition):
                self._failed(f"environment {i} gave numbers that are not finite")
                lost.add(i)
        if lost:
            fresh = self.reset({i: self._new_seed(i) for i in lost})
            info = {"success": False, "failed": True, "lost": True}
            out.update({i: (fresh[i], 0.0, False, True, dict(info)) for i in lost})
        else:
            self._failures = max(0.0, self._failures - 1 / GOOD_STEPS_PER_FAILURE)
        return {i: out[i] for i in actions}

    def close(self) -> None:
        """Stop every worker, also after an error."""
        for env in self._local:
            env.close()
        pipes = [p for p in self._pipes if p is not None]
        workers = [w for w in self._workers if w is not None]
        for pipe in pipes:
            try:
                pipe.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for worker in workers:
            worker.join(timeout=5)
            if worker.is_alive():
                worker.terminate()
        for pipe in pipes:
            pipe.close()
        self._local, self._pipes, self._workers = [], [], []
