from __future__ import annotations

from collections.abc import Iterator

import torch
from torch import Tensor

from .model import Module


class StateCache:
    """Keep only current hidden states and fixed targets, with ordered replay."""

    def __init__(self, x: Tensor, y: Tensor, embedding_cpu: Tensor, batch_size: int,
                 device: torch.device, storage: torch.device):
        self.device = device
        self.ids = y
        self.z = embedding_cpu[x].to(storage)
        self.target = embedding_cpu[y].to(storage)
        self.batch_size = batch_size

    @property
    def tokens(self) -> int:
        return self.ids.numel()

    def indices(self) -> Iterator[slice]:
        for start in range(0, len(self.z), self.batch_size):
            yield slice(start, start + self.batch_size)

    def fit_batches(self) -> Iterator[tuple[Tensor, Tensor]]:
        for sl in self.indices():
            z = self.z[sl].to(self.device)
            target = self.target[sl].to(self.device)
            yield z, target - z

    def apply(self, module: Module) -> None:
        for sl in self.indices():
            z = self.z[sl].to(self.device)
            self.z[sl].copy_(z + module(z))

    def metrics(self, embedding: Tensor) -> dict[str, float]:
        stats = embedding.new_zeros(3)
        for sl in self.indices():
            z = self.z[sl].to(self.device)
            target = self.target[sl].to(self.device)
            ids = self.ids[sl].to(self.device)
            scores = z @ embedding.T
            top = scores.topk(min(5, embedding.shape[0]), dim=-1).indices
            stats.add_(torch.stack(((target - z).square().sum(),
                                     (scores.argmax(dim=-1) == ids).sum(),
                                     (top == ids.unsqueeze(-1)).any(dim=-1).sum())))
        sse, correct, top5 = stats.tolist()
        return {"embedding_mse": sse / self.tokens,
                "embedding_mse_per_scalar": sse / (self.tokens * embedding.shape[-1]),
                "next_token_accuracy": correct / self.tokens, "top5_accuracy": top5 / self.tokens}
