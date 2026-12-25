from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, fields
from pathlib import Path

import torch
import yaml


@dataclass(frozen=True)
class Config:
    seed: int = 42
    dataset: str = "tiny_shakespeare"
    tokenizer: str = "character"
    train_tokens: int = 32768
    val_tokens: int = 4096
    full_corpus: bool = False
    context_length: int = 64
    micro_batch_size: int = 8
    hidden_dim: int = 64
    num_heads: int = 4
    mlp_dim: int = 256
    initial_mlp: bool = True
    num_transformer_blocks: int = 3
    rope_base: float = 10000
    rmsnorm_eps: float = 1e-6
    alternating_iterations: int = 2
    module_iterations: dict[str, int] | None = None
    test_fraction: float = 0.0
    save_module_checkpoints: bool = False
    ridge_lambda: float = 0.001
    gn_damping: float = 0.01
    gn_max_attempts: int = 3
    gn_line_search_steps: int = 8
    cg_max_iter: int = 20
    cg_relative_tolerance: float = 1e-4
    dtype: str = "float32"
    device: str = "auto"
    cache_operators: bool = True
    state_cache: str = "cpu"
    cg_log_every: int = 5
    cpu_threads: int = 4

    @property
    def head_dim(self) -> int:
        return self.hidden_dim // self.num_heads

    def iterations_for(self, stage: str) -> int:
        return (self.module_iterations or {}).get(stage, self.alternating_iterations)

    def __post_init__(self) -> None:
        if not 0 <= self.test_fraction < 0.1:
            raise ValueError("test_fraction must be in [0, 0.1); training always uses the first 90%")
        if self.module_iterations is not None:
            if not isinstance(self.module_iterations, dict):
                raise ValueError("module_iterations must map stage names to positive integer counts")
            for stage, count in self.module_iterations.items():
                match = re.fullmatch(r"block_([1-9][0-9]*)_(attention|mlp)", stage)
                if stage != "initial_mlp" and (not match or int(match[1]) > self.num_transformer_blocks):
                    raise ValueError(f"unknown module schedule stage: {stage}")
                if isinstance(count, bool) or not isinstance(count, int) or count < 1:
                    raise ValueError("module iteration counts must be positive integers")
        for name in ("train_tokens", "val_tokens", "context_length", "micro_batch_size",
                     "hidden_dim", "num_heads", "mlp_dim", "alternating_iterations",
                     "cg_max_iter", "gn_max_attempts", "gn_line_search_steps",
                     "cg_log_every", "cpu_threads"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.hidden_dim % (2 * self.num_heads):
            raise ValueError("hidden_dim must be divisible by twice num_heads for paired RoPE")
        if not self.full_corpus and any(n % self.context_length for n in (self.train_tokens, self.val_tokens)):
            raise ValueError("train_tokens and val_tokens must be multiples of context_length")
        if self.num_transformer_blocks < 0 or not (self.num_transformer_blocks or self.initial_mlp):
            raise ValueError("configure at least one residual module")
        if not 0 <= self.ridge_lambda < float("inf"):
            raise ValueError("ridge_lambda must be finite and nonnegative")
        for name in ("gn_damping", "rope_base", "rmsnorm_eps", "cg_relative_tolerance"):
            if not 0 < getattr(self, name) < float("inf"):
                raise ValueError(f"{name} must be finite and positive")
        if self.dtype != "float32" or self.tokenizer != "character":
            raise ValueError("this implementation supports float32 and the character tokenizer")
        if self.state_cache not in ("device", "cpu"):
            raise ValueError("state_cache must be cpu or device")


def parse_train_args() -> tuple[argparse.Namespace, dict]:
    parser = argparse.ArgumentParser(description="Fit frozen residual modules with local least squares")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--resume", type=Path, metavar="CHECKPOINT")
    parser.add_argument("--stop-after", type=int, metavar="MODULE_COUNT",
                        help="save and exit after this many completed modules")
    for field in fields(Config):
        option = "--" + field.name.replace("_", "-")
        default = field.default
        field_type = (json.loads if field.name == "module_iterations" else
                      float if field.name == "rope_base" else type(default))
        if isinstance(default, bool):
            parser.add_argument(option, action=argparse.BooleanOptionalAction, default=None)
        else:
            parser.add_argument(option, type=field_type)
    args = parser.parse_args()
    values = {}
    if args.config is not None:
        with args.config.open() as f:
            values = yaml.safe_load(f) or {}
        if not isinstance(values, dict):
            parser.error("config must be a mapping")
    values.update({field.name: getattr(args, field.name) for field in fields(Config)
                   if getattr(args, field.name) is not None})
    return args, values


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = ("cuda" if torch.cuda.is_available() else
                     "mps" if torch.backends.mps.is_available() else "cpu")
    device = torch.device(requested)
    if device.type not in ("cpu", "mps", "cuda"):
        raise ValueError(f"unsupported device: {device}")
    # Explicit backends must actually execute. Never replace an explicit GPU with CPU.
    (torch.ones(2, device=device) @ torch.ones(2, device=device)).item()
    return device
