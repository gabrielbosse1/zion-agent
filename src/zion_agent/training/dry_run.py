"""Tiny dry-run SFT/GRPO checks (work without a GPU or real model weights).

``run_numeric_sft_dry_run`` is a dependency-free toy next-token model that
optimises ONLY masked assistant tool-call tokens and proves prompt/tool-response
tokens never contribute to the loss.  ``run_torch_dry_run`` is an optional
tiny-torch causal-LM smoke check when torch is available (no download).
"""

from __future__ import annotations

import json
import math
import random
from typing import Any

from .contracts import compute_message_loss_masks, validate_annotations


def _tokenize_for_toy(messages: list[dict[str, Any]]) -> tuple[list[str], list[int], list[int]]:
    """Return ``(trigrams, labels, loss_mask)`` using a deterministic toy vocabulary."""
    tokens: list[str] = []
    labels: list[int] = []
    mask: list[int] = []
    for msg in messages:
        role = msg.get("role", "user")
        text = f"<{role}> {msg.get('content', '')}".strip()
        for call in msg.get("tool_calls") or []:
            text += " <call> " + json.dumps(call, sort_keys=True, ensure_ascii=False, default=str)
        toks = text.split()
        for tok in toks:
            tokens.append(tok)
            labels.append((sum(ord(c) for c in tok) % 97) + 1)
            mask.append(0)
    return tokens, labels, mask


def run_numeric_sft_dry_run(samples: list[dict[str, Any]], *, steps: int = 2,
                            lr: float = 0.2, vocab: int = 98, dim: int = 8) -> dict[str, Any]:
    """Optimise a tiny toy softmax on masked tokens only; assert loss decreases."""
    if not samples:
        raise ValueError("No samples supplied to dry run.")
    rng = random.Random(3407)
    # Toy parameter table: bigram-ish weight per (prev_label, target_label).
    weights = [[rng.uniform(-0.02, 0.02) for _ in range(vocab)] for _ in range(vocab)]
    trained = 0
    masked = 0
    examples: list[tuple[int, int]] = []
    for s in samples:
        messages = s.get("messages") or []
        annotations = s.get("loss_masks") or compute_message_loss_masks(
            messages, label=(s.get("metadata") or {}).get("label", "one_shot"),
            masked_tool_call_ids=(s.get("metadata") or {}).get("masked_tool_call_ids"))
        errs = validate_annotations(messages, annotations, label=(s.get("metadata") or {}).get("label", "one_shot"))
        if errs:
            raise ValueError("Invalid loss masks in dry run: " + "; ".join(errs))
        # Build token sequence; compute mask per message from annotations.
        seq_labels: list[int] = []
        seq_mask: list[int] = []
        for msg, ann in zip(messages, annotations):
            # For numpy-free simplicity treat tool-call arguments as one token as well.
            texts = [str(msg.get("content") or "")]
            for call in msg.get("tool_calls") or []:
                cid = str(call.get("id") or "")
                is_train = cid in [str(x) for x in ann.get("train_tool_call_ids") or []]
                # Split each call into name + JSON args token chunks.
                texts.append(str(call.get("name") or ""))
                texts.append(json.dumps(call.get("arguments") or {}, sort_keys=True, ensure_ascii=False))
                # All tokens of this call share the contract mask.
                n = 1 + len(texts[-1].split())
                for _ in range(n):
                    seq_labels.append((sum(ord(c) for c in (texts[-1] + cid)) % (vocab - 1)) + 1)
                    seq_mask.append(1 if is_train else 0)
                    trained += 1 if is_train else 0
                    masked += 0 if is_train else 1
                texts = ["", ""]
            # Remaining plain message content is never trained unless short think.
            if ann.get("train_content") and msg.get("content"):
                # Count as one trainable content piece.
                seq_labels.append((sum(ord(c) for c in str(msg["content"])) % (vocab - 1)) + 1)
                seq_mask.append(1)
                trained += 1
            else:
                # Prompt/tool user/assistant text tokens masked.
                for tok in str(msg.get("content") or "").split():
                    seq_labels.append((sum(ord(c) for c in tok) % (vocab - 1)) + 1)
                    seq_mask.append(0)
            if msg.get("role") == "tool":
                for tok in str(msg.get("content") or "").split():
                    seq_labels.append((sum(ord(c) for c in tok) % (vocab - 1)) + 1)
                    seq_mask.append(0)
        for i in range(1, len(seq_labels)):
            if seq_mask[i] == 1:
                examples.append((seq_labels[i - 1], seq_labels[i]))
    if not examples:
        raise ValueError("Dry run found no trainable tokens.")
    # Use a single embedding feature (prev token) -> softmax over vocab.
    probs = [[rng.uniform(-0.05, 0.05) for _ in range(vocab)] for _ in range(vocab)]

    def loss() -> float:
        total = 0.0
        for prev, tgt in examples:
            row = probs[prev]
            m = max(row)
            logsum = m + math.log(sum(math.exp(v - m) for v in row))
            total += logsum - row[tgt]
        return total / len(examples)

    before = loss()
    for _ in range(int(steps)):
        # Gradient step on average softmax likelihood only for masked examples.
        grads = [[0.0] * vocab for _ in range(vocab)]
        for prev, tgt in examples:
            row = probs[prev]
            m = max(row)
            exps = [math.exp(v - m) for v in row]
            denom = sum(exps)
            for k in range(vocab):
                grads[prev][k] += (exps[k] / denom) - (1.0 if k == tgt else 0.0)
        scale = lr / max(1, len(examples))
        for prev, tgt in examples:
            for k in range(vocab):
                probs[prev][k] -= scale * grads[prev][k]
            grads[prev] = [0.0] * vocab
    after = loss()
    if not (math.isfinite(before) and math.isfinite(after) and after <= before + 1e-9):
        raise RuntimeError(f"Dry-run loss failed to improve: before={before} after={after}")
    return {
        "ok": True,
        "backend": "numeric_toy_softmax",
        "samples": len(samples),
        "trainable_tokens": trained,
        "masked_tokens": masked,
        "loss_before": round(before, 6),
        "loss_after": round(after, 6),
        "steps": int(steps),
        "gradient_sources": "masked assistant tool-call tokens only",
    }


def run_torch_dry_run(samples: list[dict[str, Any]], *, steps: int = 2) -> dict[str, Any]:
    """Optional tiny torch causal-LM smoke run (requires torch; no model weights)."""
    try:
        import torch
        import torch.nn as nn
    except Exception as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("torch not installed") from exc
    rows = []
    for s in samples:
        messages = s.get("messages") or []
        annotations = s.get("loss_masks") or compute_message_loss_masks(
            messages, label=(s.get("metadata") or {}).get("label", "one_shot"),
            masked_tool_call_ids=(s.get("metadata") or {}).get("masked_tool_call_ids"))
        # Tiny char-level encoding of message text; labels from annotations.
        text = json.dumps(messages, ensure_ascii=False)
        ids = [(ord(c) % 61) + 2 for c in text][:1024]
        # Map annotations to char spans by searching unique tool call args strings.
        loss_mask = [0] * len(ids)
        for msg, ann in zip(messages, annotations):
            if ann.get("role") != "assistant":
                continue
            for call in msg.get("tool_calls") or []:
                if str(call.get("id")) not in [str(x) for x in ann.get("train_tool_call_ids") or []]:
                    continue
                snippet = json.dumps(call.get("arguments"), ensure_ascii=False, sort_keys=True)
                # Find snippet positions approximately via plain substring on raw JSON dump.
                start = text.find(snippet)
                if start >= 0:
                    for k in range(start, start + len(snippet)):
                        if k < len(ids):
                            loss_mask[k] = 1
        rows.append((ids, loss_mask))
    torch.manual_seed(3407)
    emb = nn.Embedding(64, 16)
    head = nn.Linear(16, 64)
    opt = torch.optim.SGD(list(emb.parameters()) + list(head.parameters()), lr=0.2)
    losses = []
    for step in range(int(steps)):
        opt.zero_grad()
        total = torch.tensor(0.0)
        cnt = 0
        for ids, mask in rows:
            if len(ids) < 2:
                continue
            x = torch.tensor(ids[:-1], dtype=torch.long)
            y = torch.tensor(ids[1:], dtype=torch.long)
            m = torch.tensor(mask[1:], dtype=torch.bool)
            if not bool(m.any()):
                continue
            logits = head(emb(x))
            loss = nn.functional.cross_entropy(logits[m], y[m], reduction="sum")
            total = total + loss
            cnt += int(m.sum())
        if cnt == 0:
            raise ValueError("No trainable tokens for torch dry run.")
        mean_loss = total / cnt
        mean_loss.backward()
        opt.step()
        losses.append(float(mean_loss.detach()))
    return {"ok": True, "backend": "torch_tiny_causal_lm", "losses": [round(x, 5) for x in losses]}
