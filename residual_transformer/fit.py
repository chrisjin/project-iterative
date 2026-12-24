from __future__ import annotations

import logging

import torch
from torch import Tensor

from .cache import StateCache
from .config import Config
from .model import Attention, MLP, Module, squared_relu
from .solvers.balancing import balance_qk, balance_vo
from .solvers.conjugate_gradient import CGInfo
from .solvers.gauss_newton import gn_step, report_cg
from .solvers.least_squares import ridge
from .solvers.operators import Batches, ValueOperator, mlp_linearization, qk_linearization, qk_output, replay

log = logging.getLogger(__name__)


def data_objective(outputs: Batches, like: Tensor, n: int) -> float:
    total = like.new_zeros(())
    for prediction, target in outputs():
        total.add_((prediction - target).square().sum())
    return total.item() / (2 * n)


def module_objective(module: Module, batches: Batches, n: int, penalty: float) -> float:
    weights = tuple(module.buffers())
    data = data_objective(lambda: ((module(z), r) for z, r in batches()), weights[0], n)
    norms = sum(weight.square().sum().item() for weight in weights)
    return data + penalty / 2 * norms


def fit_mlp(mlp: MLP, batches: Batches, n: int, cfg: Config, label: str) -> list[dict]:
    reports = []

    def solve_w2(phase: str) -> None:
        log.info("%s %s W2 ridge", label, phase)
        mlp.w2.copy_(ridge(((squared_relu(mlp.normalized(z) @ mlp.w1), r) for z, r in batches()),
                           cfg.ridge_lambda))

    for cycle in range(1, cfg.alternating_iterations + 1):
        phase = f"alternation {cycle}/{cfg.alternating_iterations}"
        solve_w2(phase)
        log.info("%s %s W1 Gauss–Newton", label, phase)
        point = mlp.w1.clone()
        linearize = replay(lambda: (mlp_linearization(mlp, z, r, point) for z, r in batches()),
                           cfg.cache_operators)

        def objective(trial: Tensor) -> float:
            return data_objective(
                lambda: ((squared_relu(mlp.normalized(z) @ trial) @ mlp.w2, r) for z, r in batches()),
                trial, n)

        updated, report = gn_step(point, linearize, objective, n, cfg, f"{label} {phase} W1")
        del linearize
        mlp.w1.copy_(updated)
        reports.append(report)
        solve_w2(f"{phase} final")
    return reports


def solve_wv(attn: Attention, batches: Batches, n: int, cfg: Config, label: str) -> CGInfo:
    operators = replay(lambda: ((ValueOperator.build(attn, z), r) for z, r in batches()),
                       cfg.cache_operators)

    def matvec(direction: Tensor) -> Tensor:
        total = torch.zeros_like(direction)
        for operator, _ in operators():
            total.add_(operator.adjoint(operator.apply(direction)))
        return total.div_(n).add_(direction, alpha=cfg.ridge_lambda)

    rhs = torch.zeros_like(attn.wv)
    for operator, r in operators():
        rhs.add_(operator.adjoint(r))
    rhs.div_(n)
    candidate, info = report_cg(label, cfg, matvec, rhs, attn.wv)
    if info.status in ("converged", "iteration_limit"):
        # Compare the quadratic directly, independent of the CG stopping criterion.
        delta = candidate - attn.wv
        change = ((matvec(attn.wv) - rhs) * delta).sum() + 0.5 * (delta * matvec(delta)).sum()
        if change.item() <= 0:
            attn.wv.copy_(candidate)
        else:
            log.warning("%s WV update rejected: quadratic objective did not decrease", label)
    return info


def fit_attention(attn: Attention, batches: Batches, n: int, cfg: Config,
                  label: str) -> tuple[list[dict], list[CGInfo]]:
    gn_reports, wv_reports = [], []

    def solve_wo(phase: str) -> None:
        log.info("%s %s WO ridge", label, phase)
        weights = ridge(((attn.context(z), r) for z, r in batches()), cfg.ridge_lambda)
        attn.wo.copy_(weights.reshape_as(attn.wo))

    for cycle in range(1, cfg.alternating_iterations + 1):
        phase = f"alternation {cycle}/{cfg.alternating_iterations}"
        solve_wo(phase)
        log.info("%s %s WV ridge via CG", label, phase)
        wv_reports.append(solve_wv(attn, batches, n, cfg, f"{label} {phase} WV"))
        log.info("%s %s WQ/WK Gauss–Newton", label, phase)
        point = torch.stack((attn.wq, attn.wk))
        linearize = replay(lambda: (qk_linearization(attn, z, r, point) for z, r in batches()),
                           cfg.cache_operators)

        def objective(trial: Tensor) -> float:
            return data_objective(lambda: ((qk_output(attn, z, trial), r) for z, r in batches()), trial, n)

        updated, report = gn_step(point, linearize, objective, n, cfg, f"{label} {phase} WQ/WK")
        del linearize
        attn.wq.copy_(updated[0])
        attn.wk.copy_(updated[1])
        gn_reports.append(report)
        log.info("%s %s balancing QK and VO", label, phase)
        balance_qk(attn.wq, attn.wk)
        balance_vo(attn.wv, attn.wo)
        solve_wo(f"{phase} final")
    return gn_reports, wv_reports


def optimal_alpha(inner: float, output_sse: float) -> tuple[float, float]:
    raw = inner / output_sse if output_sse > 1e-20 else 0.0
    return raw, min(1.0, max(0.0, raw))


def commit_residual(module: Module, cache: StateCache) -> dict:
    """Select a single alpha and verify the actual floating-point state update."""
    projection = module.wo if isinstance(module, Attention) else module.w2
    stats = projection.new_zeros(3)
    for z, r in cache.fit_batches():
        f = module(z)
        stats.add_(torch.stack(((r * f).sum(), f.square().sum(), r.square().sum())))
    inner, output_sse, before = stats.tolist()
    if not torch.isfinite(stats).all().item():
        raise FloatingPointError("nonfinite residual or module output")
    raw, alpha = optimal_alpha(inner, output_sse)
    projection.mul_(alpha)
    # Compute the residual after the same rounded addition used at inference.
    after_sum = projection.new_zeros(())
    for sl in cache.indices():
        z = cache.z[sl].to(cache.device)
        target = cache.target[sl].to(cache.device)
        after_sum.add_((target - (z + module(z))).square().sum())
    after = after_sum.item()
    accepted = after < before
    if not accepted:
        projection.zero_()
        alpha, after = 0.0, before
    return {"optimal_alpha_unclipped": raw, "optimal_alpha": alpha, "module_accepted": accepted,
            "residual_reduction_ratio": (before - after) / before if before else 0.0}
