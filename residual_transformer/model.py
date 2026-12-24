from __future__ import annotations

import math
from collections.abc import Iterator

import torch
from torch import Tensor, nn

from .config import Config


def fixed_embedding(vocab_size: int, width: int, seed: int) -> Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    weights = torch.randn(vocab_size, width, generator=generator)
    return math.sqrt(width) * torch.nn.functional.normalize(weights, dim=-1)


def rmsnorm(x: Tensor, eps: float) -> Tensor:
    return x * (x.square().mean(dim=-1, keepdim=True) + eps).rsqrt()


def rope_tables(length: int, width: int, base: float, like: Tensor) -> tuple[Tensor, Tensor]:
    inv = base ** (-torch.arange(0, width, 2, device=like.device, dtype=like.dtype) / width)
    angles = torch.arange(length, device=like.device, dtype=like.dtype)[:, None] * inv
    return angles.cos(), angles.sin()


def rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    even, odd = x[..., ::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


def squared_relu(x: Tensor) -> Tensor:
    return x.relu().square()


class MLP(nn.Module):
    def __init__(self, cfg: Config, initial: bool, generator: torch.Generator):
        super().__init__()
        self.initial = initial
        self.eps = cfg.rmsnorm_eps
        self.register_buffer("w1", torch.randn(cfg.hidden_dim, cfg.mlp_dim, generator=generator)
                             / math.sqrt(cfg.hidden_dim))
        self.register_buffer("w2", torch.zeros(cfg.mlp_dim, cfg.hidden_dim))

    def normalized(self, x: Tensor) -> Tensor:
        return x if self.initial else rmsnorm(x, self.eps)

    def forward(self, x: Tensor) -> Tensor:
        return squared_relu(self.normalized(x) @ self.w1) @ self.w2


class Attention(nn.Module):
    def __init__(self, cfg: Config, generator: torch.Generator):
        super().__init__()
        d, heads, width = cfg.hidden_dim, cfg.num_heads, cfg.head_dim
        self.eps, self.base = cfg.rmsnorm_eps, cfg.rope_base
        self.scale = 1 / math.sqrt(width)
        for name in ("wq", "wk", "wv"):
            self.register_buffer(name, torch.randn(heads, d, width, generator=generator) / math.sqrt(d))
        self.register_buffer("wo", torch.zeros(heads, width, d))

    def geometry(self, h: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        cos, sin = rope_tables(h.shape[-2], self.wq.shape[-1], self.base, h)
        positions = torch.arange(h.shape[-2], device=h.device)
        return cos, sin, positions[:, None] < positions[None, :]

    def attention(self, h: Tensor, wq: Tensor, wk: Tensor,
                  geometry: tuple[Tensor, Tensor, Tensor]) -> tuple[Tensor, Tensor, Tensor]:
        cos, sin, future = geometry
        q, k = rope(h @ wq, cos, sin), rope(h @ wk, cos, sin)
        scores = ((q @ k.transpose(-1, -2)) * self.scale).masked_fill(future, -torch.inf)
        return q, k, scores.softmax(dim=-1)

    def context(self, x: Tensor) -> Tensor:
        h = rmsnorm(x, self.eps).unsqueeze(1)  # [batch, 1, time, d]
        _, _, a = self.attention(h, self.wq, self.wk, self.geometry(h))
        # [batch, head, time, head_dim] -> [batch, time, d]
        return (a @ (h @ self.wv)).transpose(1, 2).flatten(-2)

    def forward(self, x: Tensor) -> Tensor:
        return self.context(x) @ self.wo.flatten(0, 1)


Module = Attention | MLP


def stages(config: Config) -> Iterator[tuple[str, int | None, str]]:
    if config.initial_mlp:
        yield "initial_mlp", None, "mlp"
    for index in range(1, config.num_transformer_blocks + 1):
        yield f"block_{index}_attention", index, "attention"
        yield f"block_{index}_mlp", index, "mlp"


class ResidualTransformer(nn.Module):
    def __init__(self, config: Config, vocabulary_size: int, completed: int = 0):
        super().__init__()
        self.config = config
        self.register_buffer("embedding", fixed_embedding(vocabulary_size, config.hidden_dim, config.seed))
        self.layers = nn.ModuleList([self.new_layer(i) for i in range(completed)])

    def new_layer(self, stage_index: int) -> Module:
        label, _, kind = list(stages(self.config))[stage_index]
        generator = torch.Generator(device="cpu").manual_seed(self.config.seed + 1009 * (stage_index + 1))
        if kind == "attention":
            return Attention(self.config, generator)
        return MLP(self.config, label == "initial_mlp", generator)

    def forward(self, ids: Tensor) -> Tensor:
        z = self.embedding[ids]
        for layer in self.layers:
            z = z + layer(z)
        return z

    def decode(self, z: Tensor) -> Tensor:
        return (z @ self.embedding.T).argmax(dim=-1)
