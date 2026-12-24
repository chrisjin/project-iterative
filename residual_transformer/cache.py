from __future__ import annotations

from collections.abc import Iterator

import torch
from torch import Tensor

from .model import Module


class StateCache:
    """Keep only current hidden states and fixed targets, with ordered replay."""

    def __init__(self, x: Tensor, y: Tensor, embedding_cpu: Tensor, batch_size: int,
                 device: torch.device, storage: torch.device, tail: tuple[Tensor, Tensor] | None = None):
        self.device = device
        self.ids = y
        self.z = embedding_cpu[x].to(storage)
        self.target = embedding_cpu[y].to(storage)
        self.batch_size = batch_size
        self.tail = None
        if tail is not None:
            tx, ty = tail
            self.tail = (embedding_cpu[tx].to(storage), embedding_cpu[ty].to(storage), ty)

    @property
    def tokens(self) -> int:
        return self.ids.numel() + (self.tail[2].numel() if self.tail is not None else 0)

    def batches(self) -> Iterator[tuple[Tensor, Tensor, Tensor]]:
        for start in range(0, len(self.z), self.batch_size):
            sl = slice(start, start + self.batch_size)
            yield self.z[sl], self.target[sl], self.ids[sl]
        if self.tail is not None:
            yield self.tail

    def fit_batches(self) -> Iterator[tuple[Tensor, Tensor]]:
        for hidden, target, _ in self.batches():
            z, target = hidden.to(self.device), target.to(self.device)
            yield z, target - z

    def apply(self, module: Module) -> None:
        for hidden, _, _ in self.batches():
            z = hidden.to(self.device)
            hidden.copy_(z + module(z))

    def metrics(self, embedding: Tensor) -> dict[str, float]:
        stats = embedding.new_zeros(3)
        for hidden, target, ids in self.batches():
            z, target, ids = hidden.to(self.device), target.to(self.device), ids.to(self.device)
            scores = z @ embedding.T
            top = scores.topk(min(5, embedding.shape[0]), dim=-1).indices
            stats.add_(torch.stack(((target - z).square().sum(),
                                     (scores.argmax(dim=-1) == ids).sum(),
                                     (top == ids.unsqueeze(-1)).any(dim=-1).sum())))
        sse, correct, top5 = stats.tolist()
        return {"embedding_mse": sse / self.tokens,
                "embedding_mse_per_scalar": sse / (self.tokens * embedding.shape[-1]),
                "next_token_accuracy": correct / self.tokens, "top5_accuracy": top5 / self.tokens}
