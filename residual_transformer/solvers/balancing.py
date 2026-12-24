from __future__ import annotations

import logging

import torch
from torch import Tensor

log = logging.getLogger(__name__)


def balance_qk(wq: Tensor, wk: Tensor) -> None:
    q, k = wq.unflatten(-1, (-1, 2)), wk.unflatten(-1, (-1, 2))
    qnorm = torch.linalg.vector_norm(q, dim=(-3, -1), keepdim=True)
    knorm = torch.linalg.vector_norm(k, dim=(-3, -1), keepdim=True)
    tiny = 1e-12
    scale = (knorm.clamp_min(tiny) / qnorm.clamp_min(tiny)).sqrt()
    scale = torch.where((qnorm > tiny) & (knorm > tiny), scale, 1.0)
    q.mul_(scale)
    k.div_(scale)


def balance_vo(wv: Tensor, wo: Tensor) -> None:
    """Balance factors via thin QR and one head_dim-square SVD per head."""
    device, dtype = wv.device, wv.dtype

    def factors(v: Tensor, o: Tensor) -> tuple[Tensor, Tensor]:
        qv, rv = torch.linalg.qr(v, mode="reduced")
        qo, ro = torch.linalg.qr(o.transpose(-1, -2), mode="reduced")
        p, sigma, qh = torch.linalg.svd(rv @ ro.transpose(-1, -2), full_matrices=False)
        root = sigma.sqrt()
        return (qv @ p) * root.unsqueeze(-2), root.unsqueeze(-1) * (qh @ qo.transpose(-1, -2))

    if device.type == "mps":
        log.info("WV/WO balance: transferring thin factors to CPU float64 for QR/SVD")
        v, o = factors(wv.cpu().double(), wo.cpu().double())
    else:
        try:
            v, o = factors(wv, wo)
        except RuntimeError as error:
            log.warning("WV/WO balance: retrying QR/SVD on CPU float64: %s", error)
            v, o = factors(wv.cpu().double(), wo.cpu().double())
    v, o = v.to(dtype).to(device), o.to(dtype).to(device)
    if not (torch.isfinite(v).all() & torch.isfinite(o).all()).item():
        raise FloatingPointError("nonfinite balanced factors")
    wv.copy_(v)
    wo.copy_(o)
