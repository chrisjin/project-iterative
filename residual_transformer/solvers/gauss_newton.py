from __future__ import annotations

import logging
import math
from collections.abc import Callable, Iterable
from dataclasses import asdict, replace
from time import perf_counter

import torch
from torch import Tensor

from ..config import Config
from .conjugate_gradient import CGInfo, Operator, cg

log = logging.getLogger(__name__)
Linearization = tuple[Tensor, Operator, Operator]  # residual, JVP, VJP
GNObserver = Callable[[dict, Tensor, Operator], None]


def report_cg(label: str, cfg: Config, operator: Operator, rhs: Tensor,
              x0: Tensor | None = None, *, diagnostics: bool = False) -> tuple[Tensor, CGInfo]:
    def progress(iteration: int, relative: float) -> None:
        if iteration == 1 or iteration % cfg.cg_log_every == 0:
            log.info("%s CG %d/%d relative_residual=%.3e", label, iteration, cfg.cg_max_iter, relative)

    solution, info = cg(operator, rhs, max_iter=cfg.cg_max_iter, rtol=cfg.cg_relative_tolerance,
                        x0=x0, progress=progress)
    if diagnostics:
        start = perf_counter()
        initial = rhs if x0 is None else rhs - operator(x0)
        final = rhs - operator(solution)
        rhs_norm = torch.linalg.vector_norm(rhs).item()
        final_norm = torch.linalg.vector_norm(final).item()
        info = replace(info, initial_residual_norm=torch.linalg.vector_norm(initial).item(),
                       final_residual_norm=final_norm, rhs_norm=rhs_norm,
                       recursive_relative_residual=info.relative_residual,
                       relative_residual=final_norm / max(rhs_norm, 1e-30),
                       diagnostics_seconds=perf_counter() - start)
    log.info("%s CG finished status=%s iterations=%d relative_residual=%.3e",
             label, info.status, info.iterations, info.relative_residual)
    return solution, info


def gn_step(theta: Tensor, linearize: Callable[[], Iterable[Linearization]],
            data_objective: Callable[[Tensor], float], n: int, cfg: Config,
            label: str, *, diagnostics: bool = False,
            attempt_observer: GNObserver | None = None) -> tuple[Tensor, dict]:
    """One local step, with a fixed linearization through all CG iterations/retries."""
    penalty, damping = cfg.ridge_lambda, cfg.gn_damping
    base_sse = theta.new_zeros(())
    gradient = torch.zeros_like(theta)
    for residual, _, vjp in linearize():
        gradient.add_(vjp(residual))
        base_sse.add_(residual.square().sum())
    before = base_sse.item() / (2 * n) + penalty / 2 * theta.square().sum().item()
    rhs = -gradient / n - penalty * theta
    if not math.isfinite(before):
        raise FloatingPointError(f"{label} has a nonfinite starting objective")

    attempts = []

    def data_curvature(v: Tensor) -> Tensor:
        total = torch.zeros_like(v)
        for _, jvp, vjp in linearize():
            total.add_(vjp(jvp(v)))
        return total.div_(n)

    for _ in range(cfg.gn_max_attempts):
        def matvec(v: Tensor) -> Tensor:
            return data_curvature(v).add_(v, alpha=penalty + damping)

        log.info("%s GN objective=%.8g damping=%.3g", label, before, damping)
        delta, info = report_cg(label, cfg, matvec, rhs, diagnostics=diagnostics)
        entry = {"damping": damping, **asdict(info), "step_size": None}
        attempts.append(entry)
        trials = []
        if info.status in ("converged", "iteration_limit") and info.iterations:
            for i in range(cfg.gn_line_search_steps):
                eta = 0.5 ** i
                trial = theta + eta * delta
                after = data_objective(trial) + penalty / 2 * trial.square().sum().item()
                if attempt_observer is not None:
                    trials.append((eta, after))
                if math.isfinite(after) and after < before:
                    entry["step_size"] = eta
                    log.info("%s GN accepted eta=%g objective %.8g -> %.8g", label, eta, before, after)
                    if attempt_observer is not None:
                        attempt_observer({**entry, "before": before, "after": after, "trials": trials},
                                         delta, data_curvature)
                    report = {"accepted": True, "before": before, "after": after, "attempts": attempts}
                    if diagnostics:
                        report.update(gradient_norm=torch.linalg.vector_norm(rhs).item(),
                                      update_norm=torch.linalg.vector_norm(eta * delta).item(),
                                      relative_update_norm=(torch.linalg.vector_norm(eta * delta).item()
                                                            / max(torch.linalg.vector_norm(theta).item(), 1e-30)),
                                      damping_before=cfg.gn_damping, damping_after=damping,
                                      line_search_step=eta, num_retries=len(attempts) - 1)
                    return trial, report
                log.info("%s GN line search eta=%g rejected objective=%.8g", label, eta, after)
        if attempt_observer is not None:
            attempt_observer({**entry, "before": before, "after": before, "trials": trials},
                             delta, data_curvature)
        if info.status == "converged" and not info.iterations:
            break  # stationary under the CG tolerance
        damping *= 10
    log.warning("%s GN kept original parameters after %d attempt(s)", label, len(attempts))
    report = {"accepted": False, "before": before, "after": before, "attempts": attempts}
    if diagnostics:
        report.update(gradient_norm=torch.linalg.vector_norm(rhs).item(), update_norm=0.0,
                      relative_update_norm=0.0, damping_before=cfg.gn_damping,
                      damping_after=damping, line_search_step=0.0, num_retries=len(attempts) - 1)
    return theta, report
