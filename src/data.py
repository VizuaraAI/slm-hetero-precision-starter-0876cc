"""Calibration and evaluation data.

Nothing here is stored in the repository. Every loader pulls a public dataset
from the Hugging Face hub on first use and caches it under ``~/.cache``.
"""

from __future__ import annotations

from typing import Dict, Iterator, List, Optional, Sequence

import torch

from src.config import DataConfig

# Multiple-choice tasks scored by comparing the length-normalised log
# likelihood of each candidate continuation. Each entry says where to find the
# context, the candidate list and the gold index.
MC_TASKS: Dict[str, Dict[str, str]] = {
    "arc_easy": {
        "path": "allenai/ai2_arc",
        "name": "ARC-Easy",
        "split": "test",
    },
    "arc_challenge": {
        "path": "allenai/ai2_arc",
        "name": "ARC-Challenge",
        "split": "test",
    },
    "piqa": {"path": "ybisk/piqa", "name": "", "split": "validation"},
    "hellaswag": {"path": "Rowan/hellaswag", "name": "", "split": "validation"},
    "winogrande": {
        "path": "allenai/winogrande",
        "name": "winogrande_xl",
        "split": "validation",
    },
}


def _load(path: str, name: str, split: str):
    from datasets import load_dataset

    if name:
        return load_dataset(path, name, split=split)
    return load_dataset(path, split=split)


# --------------------------------------------------------------------------
# calibration and perplexity
# --------------------------------------------------------------------------


def calibration_batches(
    cfg: DataConfig, tokenizer, seq_len: int, device: str = "cpu", seed: int = 0
) -> List[torch.Tensor]:
    """Fixed set of token windows used for sensitivity profiling.

    The same windows are reused for every layer and precision so that the
    sensitivity numbers are comparable across the whole table.
    """

    ds = _load(cfg.calib_dataset, cfg.calib_subset, cfg.calib_split)
    text = "\n\n".join(t for t in ds["text"] if t and t.strip())
    ids = tokenizer(text, return_tensors="pt").input_ids[0]

    generator = torch.Generator().manual_seed(seed)
    max_start = max(1, ids.numel() - seq_len - 1)
    starts = torch.randint(0, max_start, (cfg.calib_samples,), generator=generator)
    return [ids[s : s + seq_len].unsqueeze(0).to(device) for s in starts.tolist()]


def perplexity_windows(
    cfg: DataConfig, tokenizer, seq_len: int, device: str = "cpu", limit: Optional[int] = None
) -> List[torch.Tensor]:
    """Non-overlapping windows over the held-out split, the standard protocol."""

    ds = _load(cfg.ppl_dataset, cfg.ppl_subset, cfg.ppl_split)
    text = "\n\n".join(t for t in ds["text"] if t and t.strip())
    ids = tokenizer(text, return_tensors="pt").input_ids[0]
    n = ids.numel() // seq_len
    if limit is not None:
        n = min(n, limit)
    return [ids[i * seq_len : (i + 1) * seq_len].unsqueeze(0).to(device) for i in range(n)]


# --------------------------------------------------------------------------
# multiple choice tasks
# --------------------------------------------------------------------------


def _normalise_example(task: str, row: dict) -> Optional[Dict[str, object]]:
    """Flatten one row into ``{context, choices, gold}``."""

    if task.startswith("arc"):
        choices = row["choices"]["text"]
        labels = row["choices"]["label"]
        if row["answerKey"] not in labels:
            return None
        return {
            "context": f"Question: {row['question']}\nAnswer:",
            "choices": [f" {c}" for c in choices],
            "gold": labels.index(row["answerKey"]),
        }
    if task == "piqa":
        return {
            "context": f"Question: {row['goal']}\nAnswer:",
            "choices": [f" {row['sol1']}", f" {row['sol2']}"],
            "gold": int(row["label"]),
        }
    if task == "hellaswag":
        return {
            "context": f"{row['activity_label']}: {row['ctx']}",
            "choices": [f" {e}" for e in row["endings"]],
            "gold": int(row["label"]),
        }
    if task == "winogrande":
        # Winogrande scores the *same* continuation under two different
        # substitutions, so context and choice swap roles.
        sentence = row["sentence"]
        idx = sentence.index("_")
        suffix = sentence[idx + 1 :]
        return {
            "context": sentence[:idx],
            "choices": [row["option1"] + suffix, row["option2"] + suffix],
            "gold": int(row["answer"]) - 1,
        }
    raise KeyError(f"no normaliser for task {task!r}")


def load_mc_task(task: str, limit: Optional[int] = None) -> List[Dict[str, object]]:
    if task not in MC_TASKS:
        raise KeyError(f"unknown task {task!r}, known: {sorted(MC_TASKS)}")
    spec = MC_TASKS[task]
    ds = _load(spec["path"], spec["name"], spec["split"])
    out: List[Dict[str, object]] = []
    for row in ds:
        example = _normalise_example(task, row)
        if example is not None:
            out.append(example)
        if limit is not None and len(out) >= limit:
            break
    return out


# --------------------------------------------------------------------------
# instruction tuning data
# --------------------------------------------------------------------------


def _format_alpaca(row: dict) -> str:
    instruction = row.get("instruction", "").strip()
    context = (row.get("input") or "").strip()
    response = (row.get("output") or "").strip()
    if context:
        return (
            f"### Instruction:\n{instruction}\n\n### Input:\n{context}\n\n"
            f"### Response:\n{response}"
        )
    return f"### Instruction:\n{instruction}\n\n### Response:\n{response}"


def sft_batches(
    cfg: DataConfig,
    tokenizer,
    seq_len: int,
    batch_size: int,
    device: str = "cpu",
    seed: int = 0,
) -> Iterator[Dict[str, torch.Tensor]]:
    """Yield padded ``{input_ids, attention_mask, labels}`` batches, shuffled.

    Padding positions are masked out of the loss with ``-100``, which is what
    the Hugging Face causal LM heads expect.
    """

    ds = _load(cfg.sft_dataset, "", cfg.sft_split)
    ds = ds.shuffle(seed=seed).select(range(min(cfg.sft_samples, len(ds))))
    texts = [_format_alpaca(row) for row in ds]

    for start in range(0, len(texts) - batch_size + 1, batch_size):
        chunk = texts[start : start + batch_size]
        enc = tokenizer(
            chunk,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=seq_len,
        )
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100
        yield {
            "input_ids": enc["input_ids"].to(device),
            "attention_mask": enc["attention_mask"].to(device),
            "labels": labels.to(device),
        }


def n_sft_batches(cfg: DataConfig, batch_size: int) -> int:
    """How many batches one epoch will yield, for scheduler setup."""

    return max(1, min(cfg.sft_samples, cfg.sft_samples) // batch_size)


def describe_tasks(tasks: Sequence[str]) -> str:
    return ", ".join(f"{t} ({MC_TASKS[t]['split']})" for t in tasks if t in MC_TASKS)
