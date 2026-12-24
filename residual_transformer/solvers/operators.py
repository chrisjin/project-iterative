from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import TypeVar

from torch import Tensor
import torch

from ..model import Attention, MLP, rmsnorm, rope
from .gauss_newton import Linearization

Batches = Callable[[], Iterator[tuple[Tensor, Tensor]]]
T = TypeVar("T")


def replay(factory: Callable[[], Iterator[T]], cache: bool) -> Callable[[], Iterator[T]]:
    if not cache:
        return factory
    entries = list(factory())
    return lambda: iter(entries)


def mlp_linearization(mlp: MLP, z: Tensor, residual: Tensor, w1: Tensor) -> Linearization:
    h = mlp.normalized(z).flatten(0, -2)
    positive = (h @ w1).relu()
    first_derivative = 2 * positive
    w2 = mlp.w2
    error = positive.square() @ w2 - residual.flatten(0, -2)

    def jvp(direction: Tensor) -> Tensor:
        return ((h @ direction) * first_derivative) @ w2

    def vjp(u: Tensor) -> Tensor:
        return h.T @ ((u @ w2.T) * first_derivative)

    return error, jvp, vjp


@dataclass(frozen=True)
class ValueOperator:
    d: Tensor  # [batch, head, time, d], A @ H
    output: Tensor  # [head, head_dim, d]

    @classmethod
    def build(cls, attn: Attention, z: Tensor) -> ValueOperator:
        h = rmsnorm(z, attn.eps).unsqueeze(1)
        _, _, a = attn.attention(h, attn.wq, attn.wk, attn.geometry(h))
        return cls(a @ h, attn.wo)

    def apply(self, wv: Tensor) -> Tensor:
        return ((self.d @ wv) @ self.output).sum(dim=1)

    def adjoint(self, u: Tensor) -> Tensor:
        return (self.d.transpose(-1, -2) @
                (u.unsqueeze(1) @ self.output.transpose(-1, -2))).sum(dim=0)


def qk_output(attn: Attention, z: Tensor, theta: Tensor) -> Tensor:
    h = rmsnorm(z, attn.eps).unsqueeze(1)
    _, _, a = attn.attention(h, theta[0], theta[1], attn.geometry(h))
    return ((a @ (h @ attn.wv)) @ attn.wo).sum(dim=1)


def qk_linearization(attn: Attention, z: Tensor, residual: Tensor, theta: Tensor) -> Linearization:
    h = rmsnorm(z, attn.eps).unsqueeze(1)
    geometry = attn.geometry(h)
    cos, sin, _ = geometry
    q, k, a = attn.attention(h, theta[0], theta[1], geometry)
    vo = (h @ attn.wv) @ attn.wo
    error = (a @ vo).sum(dim=1) - residual
    scale = attn.scale

    def softmax_product(ds: Tensor) -> Tensor:
        # Masked logits have exactly zero probability, and hence zero derivative.
        return a * (ds - (a * ds).sum(dim=-1, keepdim=True))

    def jvp(direction: Tensor) -> Tensor:
        dq = rope(h @ direction[0], cos, sin)
        dk = rope(h @ direction[1], cos, sin)
        ds = (dq @ k.transpose(-1, -2) + q @ dk.transpose(-1, -2)) * scale
        return (softmax_product(ds) @ vo).sum(dim=1)

    def vjp(u: Tensor) -> Tensor:
        gs = softmax_product(u.unsqueeze(1) @ vo.transpose(-1, -2))
        gq = rope((gs @ k) * scale, cos, -sin)
        gk = rope((gs.transpose(-1, -2) @ q) * scale, cos, -sin)
        ht = h.transpose(-1, -2)
        return torch.stack(((ht @ gq).sum(dim=0), (ht @ gk).sum(dim=0)))

    return error, jvp, vjp
