from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

Operator = Callable[[Tensor], Tensor]
Progress = Callable[[int, float], None]


@dataclass(frozen=True)
class CGInfo:
    iterations: int
    relative_residual: float
    status: str
    initial_residual_norm: float | None = None
    final_residual_norm: float | None = None
    rhs_norm: float | None = None
    recursive_relative_residual: float | None = None
    diagnostics_seconds: float = 0.0


def cg(operator: Operator, rhs: Tensor, *, max_iter: int, rtol: float,
       x0: Tensor | None = None, progress: Progress | None = None) -> tuple[Tensor, CGInfo]:
    """Solve an SPD system. Relative residual is measured against the RHS norm."""
    x = torch.zeros_like(rhs) if x0 is None else x0.clone()
    r = rhs.clone() if x0 is None else rhs - operator(x)
    norm_rhs = torch.linalg.vector_norm(rhs).item()
    rr = r.square().sum()
    rr_value = rr.item()
    denom = norm_rhs if norm_rhs > 0 else (math.sqrt(rr_value) if rr_value > 0 else 1.0)
    if not math.isfinite(norm_rhs) or not math.isfinite(rr_value):
        return x, CGInfo(0, math.inf, "nonfinite_residual")
    relative = math.sqrt(rr_value) / denom
    if relative <= rtol:
        return x, CGInfo(0, relative, "converged")
    p = r.clone()
    for i in range(1, max_iter + 1):
        ap = operator(p)
        curvature = (p * ap).sum().item()
        if not math.isfinite(curvature) or curvature <= 0:
            return x, CGInfo(i - 1, relative, "invalid_curvature")
        step = rr_value / curvature
        candidate = x + step * p
        r = r - step * ap
        next_rr = r.square().sum().item()
        if not math.isfinite(next_rr) or not torch.isfinite(candidate).all().item():
            return x, CGInfo(i - 1, relative, "nonfinite_iterate")
        x = candidate
        relative = math.sqrt(next_rr) / denom
        if progress is not None:
            progress(i, relative)
        if relative <= rtol:
            return x, CGInfo(i, relative, "converged")
        p = r + (next_rr / rr_value) * p
        rr_value = next_rr
    return x, CGInfo(max_iter, relative, "iteration_limit")
