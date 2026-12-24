"""Reading each part of a prompt only once.

Every prompt of an attempt begins with the prompt before it, and every attempt begins with the same system
prompt and tools: several thousand tokens that the model would read again for each answer.
"""

from __future__ import annotations

import copy
from typing import Any


def _copy(state: Any) -> Any:
    """A copy to go on with. It shares the big tables of the attention layers, which are never changed in place."""
    tables = [t for layer in state.layers for t in (getattr(layer, "keys", None), getattr(layer, "values", None))]
    return copy.deepcopy(state, {id(table): table for table in tables if table is not None})


TOP_K = 50  # the usual value of ``generate``


class PromptCache:
    """What the model has already read. Valid for one set of weights: make a new one after an update.

    Attempts that are played together have a cache each, and share what ``shared`` knows of the tools.
    """

    def __init__(self, shared: PromptCache | None = None) -> None:
        self.states: dict[str, tuple[list[int], Any]] = {}  # tokens read, and the model's state after them
        self.shared: dict[str, tuple[list[int], Any]] = shared.shared if shared else self.states

    def read(self, model: Any, input_ids: Any) -> Any:
        """Return the model's state after all tokens but the last, for ``generate``."""
        import torch
        from transformers import DynamicCache

        ids = input_ids[0].tolist()
        if "shared" in self.shared:
            self.states["shared"] = self.shared["shared"]
        known = [(len(read), name) for name, (read, _) in self.states.items() if ids[: len(read)] == read]
        done, name = max(((n, name) for n, name in known if n < len(ids)), default=(0, ""))
        answered = self.states.pop("answer", None)  # generate() goes on writing into the state it gets
        if name == "answer" and answered:
            state = answered[1]
        else:
            state = _copy(self.states[name][1]) if name else DynamicCache(config=model.config)
        shared = ids.index(ids[0], 1) if ids[0] in ids[1:] else 0  # the system message with the tools
        for stop, part in ((shared, "shared"), (len(ids) - 1, "prompt")):
            if stop <= done:
                continue
            places = torch.arange(done, stop, device=input_ids.device).view(1, 1, -1).expand(4, 1, -1)
            model.model(input_ids=input_ids[:, done:stop], position_ids=places, past_key_values=state, use_cache=True)
            self.states[part] = (ids[:stop], _copy(state))
            done = stop
        if "shared" in self.states:
            self.shared["shared"] = self.states["shared"]
        return state

    def answered(self, all_ids: list[int], state: Any) -> None:
        """Keep the state after an answer. The model has not read the last token that it wrote."""
        self.states["answer"] = (all_ids[:-1], state)
        if "prompt" in self.states:  # its tables are the beginning of the new ones: do not keep them twice
            read, prompt = self.states["prompt"]
            for old, new in zip(prompt.layers, state.layers, strict=True):
                if getattr(old, "keys", None) is not None:
                    old.keys, old.values = new.keys[..., : len(read), :], new.values[..., : len(read), :]


def _stack(states: list[Any]) -> Any:
    """One state for several prompts of different length. The shorter ones are padded on the left."""
    import torch
    from torch.nn.functional import pad

    stacked = _copy(states[0])
    longest = max(state.get_seq_length() for state in states)
    for number, layer in enumerate(stacked.layers):
        rows = [state.layers[number] for state in states]
        if getattr(layer, "keys", None) is not None:
            for name in ("keys", "values"):
                parts = [getattr(row, name) for row in rows]
                padded = [pad(part, (0, 0, longest - part.shape[-2], 0)) for part in parts]
                setattr(layer, name, torch.cat(padded))
        for name in ("conv_states", "recurrent_states"):
            kept = getattr(layer, name, None) or {}
            for key in kept:
                kept[key] = torch.cat([getattr(row, name)[key] for row in rows])
    return stacked


def _row(state: Any, row: int, length: int, like: Any) -> Any:
    """The state of one of the prompts, without its padding; the reverse of :func:`_stack`."""
    single = _copy(like)
    for layer, source in zip(single.layers, state.layers, strict=True):
        if getattr(layer, "keys", None) is not None:
            for name in ("keys", "values"):
                setattr(layer, name, getattr(source, name)[row : row + 1, :, -length:].clone())
        for name in ("conv_states", "recurrent_states"):
            kept = getattr(layer, name, None) or {}
            for key in kept:
                kept[key] = getattr(source, name)[key][row : row + 1].clone()
    return single


def generate_together(
    model: Any,
    prompts: list[Any],
    caches: list[PromptCache],
    seeds: list[int],
    *,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    end: int,
) -> list[list[int]]:
    """Write one answer to each prompt, a token for all of them per pass.

    The words are drawn as ``generate`` draws them for one prompt with the same seed. Call it without
    gradients and with the model in evaluation mode.
    """
    import torch
    from transformers import TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper

    states = [cache.read(model, prompt) for cache, prompt in zip(caches, prompts, strict=True)]
    lengths = [prompt.shape[1] for prompt in prompts]
    state, device, width = _stack(states), prompts[0].device, max(lengths)
    mask = torch.zeros(len(prompts), width + max_new_tokens, dtype=torch.long, device=device)
    for row, length in enumerate(lengths):
        mask[row, width - length :] = 1
    warpers = [TemperatureLogitsWarper(float(temperature)), TopKLogitsWarper(TOP_K)] if temperature > 0 else []
    if temperature > 0 and top_p < 1.0:
        warpers.append(TopPLogitsWarper(float(top_p)))
    draws = [torch.Generator(device).manual_seed(int(seed)) for seed in seeds]
    answers: list[list[int]] = [[] for _ in prompts]
    writing = set(range(len(prompts)))
    words = torch.cat([prompt[:, -1:] for prompt in prompts])
    for step in range(max_new_tokens):
        places = torch.tensor(lengths, device=device).add(step - 1).view(1, -1, 1).expand(4, -1, 1)
        out = model.model(
            input_ids=words,
            attention_mask=mask[:, : width + step],
            position_ids=places,
            past_key_values=state,
            use_cache=True,
        )
        scores = torch.nan_to_num(model.lm_head(out.last_hidden_state[:, -1]).float())
        words = scores.argmax(dim=-1, keepdim=True)
        for warp in warpers:
            scores = warp(None, scores)
        for row in sorted(writing):
            if warpers:
                words[row] = torch.multinomial(scores[row].softmax(dim=-1), 1, generator=draws[row])
            answers[row].append(int(words[row]))
            if answers[row][-1] == end or step == max_new_tokens - 1:
                writing.remove(row)
                read = [*prompts[row][0].tolist(), *answers[row]]
                caches[row].answered(read, _row(state, row, len(read) - 1, states[row]))
        if not writing:
            break
    return answers
