"""RL environments stepped side by side, each in its own process.

One environment spends its time in Python, so threads would not help. Workers are started with
``spawn``: a forked copy of a process that already uses CUDA or OpenGL does not work.
"""

from __future__ import annotations

import multiprocessing
import os
from collections.abc import Callable
from typing import Any

import numpy as np

EnvFactory = Callable[[dict[str, Any], int], Any]
Transition = tuple[dict[str, Any], float, bool, bool, dict[str, Any]]


def _work(pipe: Any, make: EnvFactory, config: dict[str, Any], seed: int) -> None:
    env = None
    try:
        env = make(config, seed)
        pipe.send(("ready", int(np.prod(env.action_space.shape))))
        while True:
            command, value = pipe.recv()
            if command == "close":
                return
            pipe.send(("ok", env.reset(seed=value)[0] if command == "reset" else env.step(value)))
    except (EOFError, KeyboardInterrupt):
        return
    except Exception as exc:
        pipe.send(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        if env is not None:
            env.close()


class VectorEnvs:
    """A fixed list of environments, addressed by index.

    With ``processes=False`` they run one after another in this process, for tests and for
    factories that cannot be sent to another process.
    """

    def __init__(self, make: EnvFactory, configs: list[dict[str, Any]], seeds: list[int], *, processes: bool = True):
        self._local: list[Any] = []
        self._pipes: list[Any] = []
        self._workers: list[Any] = []
        try:
            if not processes:
                self._local = [make(c, s) for c, s in zip(configs, seeds, strict=True)]
                self.action_dims = [int(np.prod(e.action_space.shape)) for e in self._local]
                return
            context = multiprocessing.get_context("spawn")
            threads = os.environ.get("OMP_NUM_THREADS")
            os.environ["OMP_NUM_THREADS"] = "1"  # one core per worker, not all cores for each
            try:
                for config, seed in zip(configs, seeds, strict=True):
                    here, there = context.Pipe()
                    worker = context.Process(target=_work, args=(there, make, config, seed), daemon=True)
                    worker.start()
                    there.close()
                    self._pipes.append(here)
                    self._workers.append(worker)
            finally:
                if threads is None:
                    del os.environ["OMP_NUM_THREADS"]
                else:
                    os.environ["OMP_NUM_THREADS"] = threads
            self.action_dims = [self._receive(i) for i in range(len(configs))]
        except BaseException:
            self.close()
            raise

    def __len__(self) -> int:
        return len(self._local) or len(self._pipes)

    def _receive(self, index: int) -> Any:
        try:
            status, value = self._pipes[index].recv()
        except EOFError as exc:
            raise RuntimeError(f"RL environment {index} ended unexpectedly") from exc
        if status == "error":
            raise RuntimeError(f"RL environment {index} failed: {value}")
        return value

    def reset(self, seeds: dict[int, int]) -> dict[int, dict[str, Any]]:
        """Start a new episode in the given environments and return their first observations."""
        if self._local:
            return {i: self._local[i].reset(seed=s)[0] for i, s in seeds.items()}
        for i, seed in seeds.items():
            self._pipes[i].send(("reset", seed))
        return {i: self._receive(i) for i in seeds}

    def step(self, actions: dict[int, np.ndarray]) -> dict[int, Transition]:
        """Apply one action in each given environment; they move at the same time."""
        if self._local:
            return {i: self._local[i].step(a) for i, a in actions.items()}
        for i, action in actions.items():
            self._pipes[i].send(("step", action))
        return {i: self._receive(i) for i in actions}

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
