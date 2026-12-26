from __future__ import annotations

import logging
from collections.abc import Callable, Iterable

import torch
from torch import Tensor

log = logging.getLogger(__name__)


def ridge(batches: Iterable[tuple[Tensor, Tensor]], penalty: float, *,
          retry_batches: Callable[[], Iterable[tuple[Tensor, Tensor]]] | None = None) -> Tensor:
    """Accumulate C.T C and C.T R, then solve with ridge N * penalty."""
    gram = cross = None
    n = 0
    for c, r in batches:
        c = c.flatten(0, -2)
        r = r.flatten(0, -2)
        g, d = c.T @ c, c.T @ r
        if gram is None:
            gram, cross = g, d
        else:
            gram.add_(g)
            cross.add_(d)
        n += c.shape[0]
    if gram is None or cross is None:
        raise ValueError("ridge requires nonempty batches")
    device, dtype = gram.device, gram.dtype

    def solve(g: Tensor, d: Tensor) -> Tensor:
        system = (g + g.T) * 0.5
        system.diagonal().add_(n * penalty)
        return torch.cholesky_solve(d, torch.linalg.cholesky(system))

    if device.type == "mps":
        log.info("ridge: transferring only %dx%d Gram system to CPU float64", *gram.shape)
    else:
        try:
            result = solve(gram, cross)
            if torch.isfinite(result).all().item():
                return result
        except RuntimeError as error:
            log.warning("ridge: primary solve failed: %s", error)
        log.info("ridge: retrying Gram system on CPU float64")
    # Older MPS runtimes can corrupt copies that change device and dtype in one call.
    try:
        result = solve(gram.cpu().double(), cross.cpu().double()).to(dtype).to(device)
        if torch.isfinite(result).all().item():
            return result
        raise FloatingPointError("ridge solution is nonfinite")
    except (RuntimeError, FloatingPointError):
        if retry_batches is None:
            raise
        log.warning("ridge: rebuilding the Gram system on CPU float64 after failed factorization")
        precise = ((features.cpu().double(), target.cpu().double()) for features, target in retry_batches())
        return ridge(precise, penalty).to(dtype).to(device)
