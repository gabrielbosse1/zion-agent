"""Reading each part of a prompt only once.

Every prompt of an attempt begins with the prompt before it, and every attempt begins with the same system
prompt and tools: several thousand tokens that the model would read again for each answer.
"""

from __future__ import annotations

import copy
from typing import Any


class PromptCache:
    """What the model has already read. Valid for one set of weights: make a new one after an update."""

    def __init__(self) -> None:
        self.states: dict[str, tuple[list[int], Any]] = {}  # tokens read, and the model's state after them

    def read(self, model: Any, input_ids: Any) -> Any:
        """Return the model's state after all tokens but the last, for ``generate``."""
        import torch
        from transformers import DynamicCache

        ids = input_ids[0].tolist()
        known = [(len(read), name) for name, (read, _) in self.states.items() if ids[: len(read)] == read]
        done, name = max(((n, name) for n, name in known if n < len(ids)), default=(0, ""))
        answered = self.states.pop("answer", None)  # generate() goes on writing into the state it gets
        if name == "answer" and answered:
            state = answered[1]
        else:
            state = copy.deepcopy(self.states[name][1]) if name else DynamicCache(config=model.config)
        shared = ids.index(ids[0], 1) if ids[0] in ids[1:] else 0  # the system message with the tools
        for stop, part in ((shared, "shared"), (len(ids) - 1, "prompt")):
            if stop <= done:
                continue
            places = torch.arange(done, stop, device=input_ids.device).view(1, 1, -1).expand(4, 1, -1)
            model.model(input_ids=input_ids[:, done:stop], position_ids=places, past_key_values=state, use_cache=True)
            self.states[part] = (ids[:stop], copy.deepcopy(state))
            done = stop
        return state

    def answered(self, all_ids: list[int], state: Any) -> None:
        """Keep the state after an answer. The model has not read the last token that it wrote."""
        self.states["answer"] = (all_ids[:-1], state)
