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

EnvFactory = Callable[[dict[str, Any], int], Any]
Transition = tuple[dict[str, Any], float, bool, bool, dict[str, Any]]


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
    """

    def __init__(
        self, make: EnvFactory, configs: list[dict[str, Any]], seeds: list[int], *, processes: int | None = None
    ):
        self._local: list[Any] = []
        self._pipes: list[Any] = []
        self._workers: list[Any] = []
        jobs = [(i, c, s) for i, (c, s) in enumerate(zip(configs, seeds, strict=True))]
        try:
            if processes == 0:
                self._local = [make(c, s) for _, c, s in jobs]
                self.action_dims = [int(np.prod(e.action_space.shape)) for e in self._local]
                return
            count = min(processes or os.cpu_count() or 1, len(jobs))
            context = multiprocessing.get_context("spawn")
            threads = os.environ.get("OMP_NUM_THREADS")
            os.environ["OMP_NUM_THREADS"] = "1"  # one core per worker, not all cores for each
            try:
                for number in range(count):
                    here, there = context.Pipe()
                    worker = context.Process(target=_work, args=(there, make, jobs[number::count]), daemon=True)
                    worker.start()
                    there.close()
                    self._pipes.append(here)
                    self._workers.append(worker)
            finally:
                if threads is None:
                    del os.environ["OMP_NUM_THREADS"]
                else:
                    os.environ["OMP_NUM_THREADS"] = threads
            dims: dict[int, int] = {}
            for number in range(count):
                dims.update(self._receive(number))
            self.action_dims = [dims[i] for i in range(len(jobs))]
        except BaseException:
            self.close()
            raise

    def __len__(self) -> int:
        return len(self.action_dims)

    def _receive(self, number: int) -> Any:
        try:
            status, value = self._pipes[number].recv()
        except EOFError as exc:
            raise RuntimeError(f"RL worker {number} ended unexpectedly, for example without memory") from exc
        if status == "error":
            raise RuntimeError(f"RL worker {number} failed: {value}")
        return value

    def _ask(self, command: str, values: dict[int, Any]) -> dict[int, Any]:
        count = len(self._pipes)
        shares = {n: {i: v for i, v in values.items() if i % count == n} for n in range(count)}
        shares = {n: share for n, share in shares.items() if share}
        for number, share in shares.items():
            self._pipes[number].send((command, share))
        out: dict[int, Any] = {}
        for number in shares:
            out.update(self._receive(number))
        return {i: out[i] for i in values}

    def reset(self, seeds: dict[int, int]) -> dict[int, dict[str, Any]]:
        """Start a new episode in the given environments and return their first observations."""
        if self._local:
            return {i: self._local[i].reset(seed=s)[0] for i, s in seeds.items()}
        return self._ask("reset", seeds)

    def step(self, actions: dict[int, np.ndarray]) -> dict[int, Transition]:
        """Apply one action in each given environment; those in different processes move at the same time."""
        if self._local:
            return {i: self._local[i].step(a) for i, a in actions.items()}
        return self._ask("step", actions)

    def close(self) -> None:
        """Stop every worker, also after an error."""
        for env in self._local:
            env.close()
        for pipe in self._pipes:
            try:
                pipe.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for worker in self._workers:
            worker.join(timeout=5)
            if worker.is_alive():
                worker.terminate()
        for pipe in self._pipes:
            pipe.close()
        self._local, self._pipes, self._workers = [], [], []
