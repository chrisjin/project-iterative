"""Read-only diagnostics around the production Attention fitting steps."""
from __future__ import annotations

import json
import math
from copy import deepcopy
from time import perf_counter

import torch

from residual_transformer.fit import optimal_alpha
from residual_transformer.model import rmsnorm
from residual_transformer.solvers.least_squares import ridge

from .local_solver_convergence import synchronize

SPECTRAL_ROUNDS = (1, 2, 5, 10, 15, 20, 30, 40, 50)
WEIGHTS = ("wq", "wk", "wv", "wo")


def safe_ratio(numerator, denominator):
    return numerator / denominator if denominator > 0 else None


def power_estimate(operator, like, *, max_steps=10, tolerance=0.01):
    """Estimate the top Rayleigh quotient and report the eigenpair residual."""
    generator = torch.Generator(device="cpu").manual_seed(36241224)
    vector = torch.randn(like.shape, dtype=like.dtype, generator=generator).to(like.device)
    vector /= torch.linalg.vector_norm(vector)
    previous = None
    relative_change = residual = None
    for step in range(1, max_steps + 1):
        product = operator(vector)
        eigenvalue = (vector * product).sum().item()
        norm = torch.linalg.vector_norm(product).item()
        if not (math.isfinite(norm) and math.isfinite(eigenvalue)):
            return {"lambda_max_estimate": None, "power_iterations": step,
                    "power_relative_change": None, "power_eigen_residual": None,
                    "power_stable": False}
        if norm == 0:
            return {"lambda_max_estimate": 0.0, "power_iterations": step,
                    "power_relative_change": 0.0, "power_eigen_residual": 0.0,
                    "power_stable": True}
        residual = torch.linalg.vector_norm(product - eigenvalue * vector).item() / norm
        if previous is not None:
            relative_change = abs(eigenvalue - previous) / max(abs(eigenvalue), 1e-30)
            if max(residual, relative_change) <= tolerance:
                break
        previous = eigenvalue
        vector = product / norm
    return {"lambda_max_estimate": max(eigenvalue, 0.0), "power_iterations": step,
            "power_relative_change": relative_change, "power_eigen_residual": residual,
            "power_stable": relative_change is not None and max(residual, relative_change) <= tolerance}


def attention_stats(attn, sample):
    """Aggregate over a fixed block of equal-length, unpadded sequences."""
    h = rmsnorm(sample, attn.eps).unsqueeze(1)
    geometry = attn.geometry(h)
    q, k, prob = attn.attention(h, attn.wq, attn.wk, geometry)
    v = h @ attn.wv
    context = prob @ v
    projected = context @ attn.wo
    score = (q @ k.transpose(-1, -2)) * attn.scale
    future = geometry[2]
    score = score.masked_fill(future, 0)
    counts = torch.arange(1, sample.shape[-2] + 1, device=sample.device, dtype=sample.dtype)
    dims = (0, 2, 3)
    valid_pairs = counts.sum() * len(sample)
    score_mean = score.sum(dims) / valid_pairs
    variance = (score.square().sum(dims) / valid_pairs - score_mean.square()).clamp_min(0)
    centered_score = (score - score.sum(-1, keepdim=True) / counts[:, None]).masked_fill(future, 0)
    entropy = -(prob * prob.clamp_min(torch.finfo(prob.dtype).tiny).log()).sum(-1)
    fields = ["q_rms", "k_rms", "v_rms", "logits_std", "row_centered_logits_rms",
              "mean_max_probability", "normalized_entropy", "context_rms", "projected_head_rms"]
    vectors = [q.square().mean(dims).sqrt(), k.square().mean(dims).sqrt(),
               v.square().mean(dims).sqrt(), variance.sqrt(),
               (centered_score.square().sum(dims) / valid_pairs).sqrt(),
               prob.amax(-1).mean((0, 2)),
               (entropy[:, :, 1:] / counts[1:].log()).mean((0, 2)),
               context.square().mean(dims).sqrt(), projected.square().mean(dims).sqrt()]
    heads = torch.stack(vectors, dim=1).cpu().tolist()
    full_rms = attn(sample).square().mean().sqrt().item()
    return [{"head": index, **dict(zip(fields, values, strict=True)),
             "projected_full_rms": full_rms if index == "mean" else None}
            for index, values in [*enumerate(heads), ("mean", [sum(v) / len(v) for v in zip(*heads)])]]


def weight_norms(attn):
    return dict(zip(WEIGHTS, torch.stack([
        torch.linalg.vector_norm(getattr(attn, name)) for name in WEIGHTS
    ]).tolist(), strict=True))


def fit_statistics(attn, train):
    """One full ordered pass for unscaled MSE and algebraic clipped-step rho."""
    raw_total = attn.wo.new_zeros(3)
    batch_stats = []
    for z, residual in train.fit_batches():
        output = attn(z)
        stats = torch.stack(((residual * output).sum(), output.square().sum(), residual.square().sum()))
        raw_total.add_(stats)
        batch_stats.append(torch.cat((stats, (residual - output).square().sum().reshape(1))))
    dot32, out32, _ = raw_total.tolist()
    dot, out, base, raw = torch.stack(batch_stats).cpu().double().sum(0).tolist()
    if not all(map(math.isfinite, (dot, out, base, raw))):
        raise FloatingPointError("nonfinite diagnostic fit statistics")
    _, alpha = optimal_alpha(dot32, out32)
    return {"fit_mse": raw / (train.width * train.cache.tokens),
            "train_rho": (2 * alpha * dot - alpha * alpha * out) / base,
            "rho_measurement": "clipped_algebraic", "alpha_attempted": alpha}


class RoundTrace:
    def __init__(self, module, train, cfg, identity, previous):
        self.module, self.train, self.cfg = module, train, cfg
        self.identity, self.previous = identity, previous
        self.rows, self.attempts = [], []
        self.seconds = 0.0
        self.spectrum = None
        self.wv_accepted, self.wv_change = None, None
        self.phase = "initialization"

    def wv_update(self, accepted, change):
        self.wv_accepted, self.wv_change = accepted, change

    def gn_attempt(self, entry, delta, data_curvature):
        synchronize(delta.device)
        start = perf_counter()
        norm = torch.linalg.vector_norm(delta).item()
        eta = entry["step_size"] or 0.0
        finite_norm = math.isfinite(norm)
        damping = entry["damping"]
        damping_norm = damping * norm if finite_norm else None
        ridge_norm = self.cfg.ridge_lambda * norm if finite_norm else None
        curvature_norm = torch.linalg.vector_norm(data_curvature(delta)).item() if finite_norm and norm else None
        if self.identity["iteration"] in SPECTRAL_ROUNDS and self.spectrum is None:
            self.spectrum = power_estimate(data_curvature, delta)
        spectrum = self.spectrum or {}
        eigenvalue = spectrum.get("lambda_max_estimate")
        self.attempts.append({
            **self.identity, "attempt": len(self.attempts) + 1,
            **{key: value for key, value in entry.items() if key != "trials"},
            "line_search_trials": json.dumps(
                [[step, obj if math.isfinite(obj) else None] for step, obj in entry["trials"]]),
            "accepted": eta > 0, "applied_step": eta, "solved_delta_norm": norm,
            "parameter_update_norm": eta * norm if eta and finite_norm else 0.0,
            "curvature_norm": curvature_norm, "damping_norm": damping_norm, "ridge_norm": ridge_norm,
            "applied_curvature_norm": eta * curvature_norm if curvature_norm is not None else None,
            "applied_damping_norm": eta * damping_norm if damping_norm is not None else None,
            "applied_ridge_norm": eta * ridge_norm if ridge_norm is not None else None,
            "curvature_ratio": (safe_ratio(curvature_norm, damping_norm)
                                if curvature_norm is not None and damping_norm is not None else None),
            "curvature_to_total_shift": (safe_ratio(curvature_norm, damping_norm + ridge_norm)
                                         if curvature_norm is not None and damping_norm is not None else None),
            **{key: spectrum.get(key) for key in ("lambda_max_estimate", "power_iterations",
                                                  "power_relative_change", "power_eigen_residual", "power_stable")},
            "spectral_ratio": eigenvalue / damping if eigenvalue is not None else None,
            "spectral_to_total_shift": eigenvalue / (damping + self.cfg.ridge_lambda)
            if eigenvalue is not None else None,
        })
        self.seconds += perf_counter() - start

    def add_phase(self, stage, stats, norms, *, refit_from=None, error=None):
        ridge_penalties = {key: 0.5 * self.cfg.ridge_lambda * value**2 for key, value in norms.items()}
        block = {"after_WO": "wo", "after_final_WO": "wo", "after_counterfactual_WO": "wo",
                 "after_WV": "wv", "after_QK": "qk"}.get(stage)
        objective = None
        before = refit_from or (self.rows[-1] if self.rows else None)
        # For the next real step ignore interleaved, read-only refits of a copy.
        if before is not None and before["counterfactual"] and refit_from is None:
            before = next(row for row in reversed(self.rows) if not row["counterfactual"])
        delta = objective_before = None
        attempted = stage != "before"
        accepted = None
        if stage in ("after_QK_balancing", "after_balancing"):
            accepted = True
        if block and error is None:
            accepted = self.wv_accepted if block == "wv" else (
                self.attempts[-1]["accepted"] if block == "qk" else True)
        if error is not None:
            accepted = False
        if stats and before is not None:
            half_width = self.train.width / 2
            delta = before["fit_mse"] - stats["fit_mse"]
            if block:
                keys = ("wq", "wk") if block == "qk" else (block,)
                objective_before = half_width * before["fit_mse"] + sum(before[f"ridge_{k}"] for k in keys)
                objective = half_width * stats["fit_mse"] + sum(ridge_penalties[k] for k in keys)
            if block == "qk":
                objective_before, objective = self.attempts[-1]["before"], self.attempts[-1]["after"]
        objective_change = objective_before - objective if objective is not None else None
        self.rows.append({
            **self.identity, "stage": stage,
            "counterfactual": refit_from is not None,
            "refit_from": refit_from["stage"] if refit_from else None,
            **{key: (stats or {}).get(key) for key in
               ("fit_mse", "train_rho", "rho_measurement", "alpha_attempted")},
            "delta_mse": delta, "objective_block": block,
            "objective_before": objective_before, "objective_after": objective,
            "objective_decrease": objective_change,
            "wv_quadratic_decrease": (-self.wv_change if block == "wv" and self.wv_change is not None else None),
            "penalized_down_mse_up": (objective_change > 0 and delta < 0
                                      if objective_change is not None else None),
            "attempted": attempted, "accepted": accepted, "numerical_error": error,
            **{f"{key}_norm": norms.get(key) for key in WEIGHTS},
            **{f"ridge_{key}": ridge_penalties.get(key) for key in WEIGHTS},
        })

    def stage(self, _, phase):
        if phase == "after_final_WO":
            self.phase = phase
            return  # Use the exact, already-computed end-of-round evaluation.
        self.phase = phase
        synchronize(self.module.wo.device)
        start = perf_counter()
        if phase == "before":
            stats = {"fit_mse": self.previous["train_raw_fit_mse"], "train_rho": self.previous["train_rho"],
                     "rho_measurement": "rounded_accepted", "alpha_attempted": self.previous["alpha_attempted"]}
        else:
            stats = fit_statistics(self.module, self.train)
        self.add_phase(phase, stats, weight_norms(self.module))
        if phase in ("after_WV", "after_QK"):
            direct = self.rows[-1]
            copy = deepcopy(self.module)
            try:
                output = ridge(((copy.context(z), r) for z, r in self.train.fit_batches()), self.cfg.ridge_lambda)
                copy.wo.copy_(output.reshape_as(copy.wo))
                self.add_phase("after_counterfactual_WO", fit_statistics(copy, self.train),
                               weight_norms(copy), refit_from=direct)
            except (torch.linalg.LinAlgError, FloatingPointError) as error:
                self.add_phase("after_counterfactual_WO", None, weight_norms(copy),
                               refit_from=direct, error=str(error))
        self.seconds += perf_counter() - start
