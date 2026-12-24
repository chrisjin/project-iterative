from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import torch

from .config import Config
from .data import CharacterTokenizer
from .model import ResidualTransformer, stages


def write_checkpoint(path: Path, model: ResidualTransformer, config: Config,
                     tokenizer: CharacterTokenizer, fingerprint: str, history: list[dict], *,
                     split_fingerprint: str | None = None) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save({"version": 1, "weights": model.state_dict(), "completed": len(model.layers),
                "config": asdict(config), "characters": tokenizer.chars, "dataset_sha256": fingerprint,
                "split_fingerprint": split_fingerprint, "history": history}, tmp)
    tmp.replace(path)


def load_checkpoint(path: Path) -> tuple[ResidualTransformer, CharacterTokenizer, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["version"] != 1:
        raise ValueError("unsupported checkpoint version")
    config = Config(**payload["config"])
    tokenizer = CharacterTokenizer(payload["characters"])
    completed = payload["completed"]
    if not 0 <= completed <= len(list(stages(config))) or len(payload["history"]) != completed + 1:
        raise ValueError("invalid checkpoint stage count")
    model = ResidualTransformer(config, tokenizer.size, completed=completed)
    model.load_state_dict(payload["weights"])
    return model, tokenizer, payload
