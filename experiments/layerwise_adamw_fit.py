"""Frozen-prefix caches and the two local solvers for experiment seven."""
from __future__ import annotations

import copy
import logging
from itertools import islice
import math
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import Tensor, nn

from residual_transformer.fit import fit_attention, fit_mlp, optimal_alpha
from residual_transformer.model import Attention
from residual_transformer.train import memory_metrics

from .analyze_objective_ablation import write_csv
from .local_solver_convergence import synchronize, tensor_digest
from .objective_ablation import load, restore_rng, rng_state, save
from .objective_ablation_core import Budget, Schedule, Windows
from .residual_shrinkage_metrics import direction_metrics

log = logging.getLogger(__name__)


def weights(module):
    return {name: value.detach().cpu().clone() for name, value in module.state_dict().items()}


def fingerprint(module):
    return tensor_digest(module.state_dict().values())


def projection(module):
    return module.wo if isinstance(module, Attention) else module.w2


class Prefix:
    """Store the same ordered float32 Z, Y and R for both solvers."""
    def __init__(self, windows: Windows, embedding: Tensor, batch: int):
        self.windows = windows
        self.batch = batch
        self.z = embedding[windows.x.to(embedding.device)]
        self.y = embedding[windows.y.to(embedding.device)]
        self.ids = windows.y.to(embedding.device)
        self.valid = windows.valid.to(embedding.device)
        self.tokens = int(windows.valid.sum())
        tail = int(windows.valid[-1].sum())
        full = len(windows) - int(tail != windows.x.shape[1])
        self.slices = [(slice(i, min(i + batch, full)), slice(None)) for i in range(0, full, batch)]
        if full != len(windows):
            self.slices.append((slice(full, full + 1), slice(tail)))
        self.refresh()

    def refresh(self):
        self.r = self.y - self.z

    def digest(self):
        return {key: tensor_digest((getattr(self, key),)) for key in ("z", "r")}

    def batches(self):
        for sl in self.slices:
            yield self.z[sl], self.y[sl], self.r[sl], self.ids[sl]

    @torch.no_grad()
    def advance(self, module):
        for sl in self.slices:
            z = self.z[sl]
            z.add_(module(z))
        self.refresh()


def scale_module(module, alpha):
    result = copy.deepcopy(module)
    with torch.no_grad():
        projection(result).mul_(alpha)
    return result


def moments(r, output):
    return torch.stack(((r * output).sum(), r.square().sum(), output.square().sum()))


def accuracy_count(z, ids, embedding):
    return ((z @ embedding.T).argmax(-1) == ids).sum()


@torch.no_grad()
def measure(module, train, val, embedding, eta):
    """All rows share the full train-selected scalar. Round the committed projection as in model.pt."""
    stats = []
    for cache in (train, val):
        entries = []
        for z, y, r, ids in cache.batches():
            b = module(z)
            raw = z + b
            entries.append(torch.cat((moments(r, b), torch.stack((
                (r - b).square().sum(), (y - raw).square().sum(), accuracy_count(raw, ids, embedding))))))
        stats.append(torch.stack(entries).cpu().double().sum(0).tolist())
    alpha_star = stats[0][0] / stats[0][2] if stats[0][2] > 0 else 0.0
    _, alpha = optimal_alpha(stats[0][0], stats[0][2])
    base_module = scale_module(module, alpha)
    candidate = base_module if eta == 1 else scale_module(module, alpha * eta)
    rows = {}
    for split, cache in zip(("train", "val"), (train, val), strict=True):
        dot, rr, bb, mse_raw, raw_sse, raw_correct = stats[0 if split == "train" else 1]
        if not all(math.isfinite(x) for x in (dot, rr, bb, mse_raw, raw_sse, raw_correct)):
            raise FloatingPointError("nonfinite local static metrics")
        parts = []
        for z, y, r, ids in cache.batches():
            base = z + base_module(z)
            actual = base if eta == 1 else z + candidate(z)
            oracle = z + alpha_star * module(z)
            parts.append(torch.stack(((y - base).square().sum(), (y - actual).square().sum(),
                                      (y - oracle).square().sum(), accuracy_count(oracle, ids, embedding),
                                      accuracy_count(actual, ids, embedding), accuracy_count(z, ids, embedding),
                                      accuracy_count(base, ids, embedding))))
        base_sse, actual_sse, oracle_sse, oracle_correct, actual_correct, before_correct, base_correct = (
            torch.stack(parts).cpu().double().sum(0).tolist())
        if split == "train":
            base_accepted = alpha > 0 and math.isfinite(base_sse) and base_sse < rr
            accepted = base_accepted and math.isfinite(actual_sse) and actual_sse < rr
        n = cache.tokens * embedding.shape[-1]
        applied_sse = actual_sse if accepted else rr
        info = direction_metrics(dot, rr, bb, applied_sse, alpha * eta if accepted else 0.0, alpha)
        info.update(
            tokens=cache.tokens, mse=mse_raw / n, accuracy=raw_correct / cache.tokens,
            before_mse=rr / n, before_accuracy=before_correct / cache.tokens,
            raw_inference_mse=raw_sse / n, rho_raw=(rr - raw_sse) / rr if rr else None,
            rho_optimal=info["c"] ** 2 if info["c"] is not None else None,
            rho_oracle=(rr - oracle_sse) / rr if rr else None,
            rho_oracle_formula=(2 * alpha_star * dot - alpha_star ** 2 * bb) / rr if rr else None,
            oracle_mse=oracle_sse / n, oracle_accuracy=oracle_correct / cache.tokens,
            rho_base_before_acceptance=(rr - base_sse) / rr if rr else None,
            base_mse=base_sse / n, base_accuracy=base_correct / cache.tokens,
            rho_attempted_float32=(rr - actual_sse) / rr if rr else None,
            rho=info["rho_actual"], committed_mse=applied_sse / n,
            committed_accuracy=(actual_correct if accepted else before_correct) / cache.tokens,
            zero_output=bb == 0, zero_residual=rr == 0, output_ratio=info["q"],
        )
        rows.update({f"{split}_{key}": value for key, value in info.items()})
    rows.update(alpha_attempted=alpha, alpha_attempted_effective=alpha * eta,
                alpha_applied=alpha * eta if accepted else 0.0,
                alpha_oracle_train=alpha_star if stats[0][2] else None,
                base_accepted=base_accepted, accepted=accepted, eta=eta,
                parameter_norm=math.sqrt(sum(t.square().sum().item() for t in module.state_dict().values())))
    if not accepted:
        projection(candidate).zero_()
    return rows, candidate


@torch.no_grad()
def update_error(raw, committed, cache, alpha):
    """Check the actual projection and rounded output against the scaled candidate."""
    expected = projection(raw) * alpha
    if not torch.equal(expected, projection(committed)):
        raise RuntimeError("committed projection does not match the chosen scale")
    return max(((z + committed(z)) - (z + raw(z) * alpha)).abs().max().item()
               for z, _, _, _ in islice(cache.batches(), 2))


def trainable(module):
    for name, value in list(module.named_buffers(recurse=False)):
        delattr(module, name)
        module.register_parameter(name, nn.Parameter(value))
    return module


def memory(device, previous=None):
    result = memory_metrics(device)
    if device.type == "mps":
        key = "max_sampled_mps_driver_allocated_bytes"
        result[key] = max((previous or {}).get(key, 0), torch.mps.driver_allocated_memory())
    return result


def checkpoint_active(path, state, module, opt, schedule, device, order):
    start = perf_counter()
    save(path, {**state, "weights": weights(module), "optimizer": opt.state_dict(),
                "scheduler": schedule.state_dict(), "rng": rng_state(device), "order": order})
    state["checkpoint_seconds"] += perf_counter() - start


def adam_fit(path: Path, tag, make, train, val, embedding, orders, budget: Budget, eta,
             *, stop_step=None):
    """Return a durable raw candidate. Stop only at a saved optimizer boundary in smoke tests."""
    directory = path.parent
    directory.mkdir(parents=True, exist_ok=True)
    done = path.with_name(f"{path.stem}_candidate.pt")
    if done.exists():
        state = load(done)
        if state["tag"] != tag:
            raise ValueError(f"candidate identity mismatch at {done}")
        return state
    device = embedding.device
    module = trainable(make().to(device))
    params = list(module.parameters())
    opt = torch.optim.AdamW(params, lr=budget.peak_lr, betas=(budget.beta1, budget.beta2),
                            eps=budget.eps, weight_decay=budget.decay)
    batches = math.ceil(len(train.windows) / budget.batch)
    schedule = Schedule(budget, budget.epochs * batches)
    state = dict(tag=tag, rows=[], best=None, epoch=0, cursor=0, online=[0.0] * 4,
                 solver_seconds=0.0, checkpoint_seconds=0.0, diagnostic_seconds=0.0, memory={})
    if path.exists():
        active = load(path)
        if active["tag"] != tag:
            raise ValueError(f"active identity mismatch at {path}")
        state.update({key: active[key] for key in state})
        module.load_state_dict(active["weights"])
        opt.load_state_dict(active["optimizer"])
        schedule.load_state_dict(active["scheduler"])
        restore_rng(active["rng"], device)
        if (not 0 <= state["cursor"] <= batches or
            schedule.completed != state["epoch"] * batches + state["cursor"] or
            not torch.equal(active["order"], orders[min(state["epoch"], budget.epochs - 1)])):
            raise ValueError("invalid batch cursor, schedule, or saved permutation")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    def evaluate(epoch):
        start = perf_counter()
        # A buffer-only module lets diagnostics scale a copy without retaining autograd state.
        static = make().to(device)
        static.load_state_dict(module.state_dict())
        row, _ = measure(static, train, val, embedding, eta)
        elapsed = perf_counter() - start
        state["diagnostic_seconds"] += elapsed
        row.update(epoch=epoch, optimizer_step=schedule.completed, solver_seconds=state["solver_seconds"],
                   diagnostic_seconds=state["diagnostic_seconds"], training_static="full",
                   forward_batches=schedule.completed, equivalent_data_passes=epoch,
                   optimizer_train_tokens=epoch * train.tokens,
                   train_targets_per_second=epoch * train.tokens / state["solver_seconds"] if epoch else None,
                   learning_rate=opt.param_groups[0]["lr"] if epoch else 0.0,
                   gradient_norm_before_clip=state["online"][2] / batches if epoch else None,
                   clip_fraction=state["online"][3] / batches if epoch else None,
                   online_train_mse=state["online"][0] / state["online"][1] if epoch else None,
                   checkpoint_seconds=state["checkpoint_seconds"], **state["memory"])
        if state["best"] is None or row["train_mse"] < state["best"]["row"]["train_mse"]:
            state["best"] = {"row": row, "weights": weights(module)}
        state["rows"].append(row)
        write_csv(path.with_suffix(".csv"), [{**tag, **item} for item in state["rows"]])
        log.info("%s epoch=%d/%d steps=%d train=%.7f val=%.7f val_acc=%.6f solve=%.2fs",
                 tag["name"], epoch, budget.epochs, schedule.completed, row["train_mse"], row["val_mse"],
                 row["val_accuracy"], state["solver_seconds"])

    if not state["rows"]:
        evaluate(0)
    for epoch in range(state["epoch"], budget.epochs):
        order = orders[epoch]
        start = perf_counter()
        for step in range(state["cursor"], batches):
            ids_cpu = order[step * budget.batch:(step + 1) * budget.batch]
            ids = ids_cpu.to(device)
            count = int(train.windows.valid[ids_cpu].sum())
            z, r, mask = train.z[ids], train.r[ids], train.valid[ids]
            opt.param_groups[0]["lr"] = schedule.lr(schedule.completed + 1)
            opt.zero_grad(set_to_none=True)
            sse = (module(z) - r).square().masked_fill(~mask[..., None], 0).sum()
            (sse / (count * embedding.shape[-1])).backward()
            grad = nn.utils.clip_grad_norm_(params, budget.clip)
            opt.step()
            schedule.completed += 1
            loss, norm = torch.stack((sse.detach(), grad)).tolist()
            if not math.isfinite(loss) or not math.isfinite(norm):
                raise FloatingPointError(f"{tag['name']} nonfinite loss or gradient at step {schedule.completed}")
            for i, value in enumerate((loss, count * embedding.shape[-1], norm, norm > budget.clip)):
                state["online"][i] += value
            state["cursor"] = step + 1
            if step == 0 or schedule.completed % 25 == 0:
                state["memory"] = memory(device, state["memory"])
            if schedule.completed % budget.checkpoint_steps == 0 or schedule.completed == stop_step:
                synchronize(device)
                state["solver_seconds"] += perf_counter() - start
                checkpoint_active(path, state, module, opt, schedule, device, order)
                if schedule.completed == stop_step:
                    return None
                start = perf_counter()
        synchronize(device)
        state["solver_seconds"] += perf_counter() - start
        state["memory"] = memory(device, state["memory"])
        evaluate(epoch + 1)
        state.update(epoch=epoch + 1, cursor=0, online=[0.0] * 4)
        checkpoint_active(path, state, module, opt, schedule, device, orders[min(epoch + 1, budget.epochs - 1)])
    state["weights"] = weights(module)
    save(done, state)
    return state


def static_gradient_norm(module, cache, make):
    probe = trainable(make().to(cache.z.device))
    probe.load_state_dict(module.state_dict())
    scalars = cache.tokens * cache.z.shape[-1]
    for z, _, r, _ in cache.batches():
        ((probe(z) - r).square().sum() / scalars).backward()
    return math.sqrt(sum(p.grad.square().sum().item() for p in probe.parameters()))


def ls_fit(path, tag, make, train, val, embedding, cfg, rounds):
    """Use exactly the original alternating update, keeping a recovery point after each cycle."""
    path.parent.mkdir(parents=True, exist_ok=True)
    module = make().to(embedding.device)
    state = dict(tag=tag, rows=[], reports=[], solver_seconds=0.0, diagnostic_seconds=0.0,
                 checkpoint_seconds=0.0, forward_batches=0, cg_solves=0, cg_iterations=0,
                 jvp_batches=0, vjp_batches=0, equivalent_data_passes=0, memory={})
    if path.exists():
        state = load(path)
        if state["tag"] != tag:
            raise ValueError(f"LS checkpoint mismatch at {path}")
        module.load_state_dict(state["weights"])
    if embedding.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(embedding.device)
    for cycle in range(len(state["rows"]), rounds + 1):
        passes = 0
        wv_update = []

        def stream():
            nonlocal passes
            passes += 1
            for z, _, r, _ in train.batches():
                yield z, r

        start = perf_counter()
        if cycle:
            label = f"{tag['name']} LS {cycle}/{rounds}"
            with torch.no_grad():
                if isinstance(module, Attention):
                    gn, wv = fit_attention(module, stream, train.tokens, cfg, label,
                                           wv_observer=lambda accepted, change: wv_update.append((accepted, change)))
                else:
                    gn, wv = fit_mlp(module, stream, train.tokens, cfg, label), []
            synchronize(embedding.device)
            state["solver_seconds"] += perf_counter() - start
            attempts = [attempt for report in gn for attempt in report["attempts"]]
            state["reports"].append({"cycle": cycle, "gn": gn, "wv": [asdict(i) for i in wv],
                                     "wv_updates": wv_update})
            state["cg_solves"] += len(attempts) + len(wv)
            state["cg_iterations"] += sum(x["iterations"] for x in attempts) + sum(x.iterations for x in wv)
            # Cached operators use each example per RHS, matvec and acceptance test.
            # A CG invalid-curvature exit accounts for one additional matvec.
            gn_products = sum(x["iterations"] + (x["status"] == "invalid_curvature") for x in attempts)
            wv_products = sum(x.iterations + (x.status != "nonfinite_residual") +
                              2 * (x.status in ("converged", "iteration_limit")) for x in wv)
            state["jvp_batches"] += (gn_products + wv_products) * len(train.slices)
            state["vjp_batches"] += (gn_products + wv_products + len(gn) + len(wv)) * len(train.slices)
            state["equivalent_data_passes"] += passes + gn_products + wv_products
            state["forward_batches"] += passes * len(train.slices)
        begin = perf_counter()
        row, _ = measure(module, train, val, embedding, 1.0)
        grad = static_gradient_norm(module, train, make)
        state["diagnostic_seconds"] += perf_counter() - begin
        state["memory"] = memory(embedding.device, state["memory"])
        state["ridge_penalty"] = cfg.ridge_lambda
        row.update(epoch=cycle, optimizer_step=0, learning_rate=None, clip_fraction=None,
                   gradient_norm_before_clip=None, gradient_norm=grad, gradient_objective="unregularized_full_train_mse",
                   training_static="full",
                   ridge_lambda=cfg.ridge_lambda, gn_initial_damping=cfg.gn_damping,
                   ridge_objective_penalty=cfg.ridge_lambda * row["parameter_norm"] ** 2 / 2,
                   regularized_objective=row["train_mse"] * embedding.shape[-1] / 2
                   + cfg.ridge_lambda * row["parameter_norm"] ** 2 / 2,
                   **{key: state[key] for key in ("solver_seconds", "diagnostic_seconds", "equivalent_data_passes",
                        "forward_batches", "cg_solves", "cg_iterations", "jvp_batches", "vjp_batches",
                        "checkpoint_seconds")}, **state["memory"])
        state["rows"].append(row)
        state["weights"] = weights(module)
        if "best" not in state or row["train_mse"] < state["best"]["row"]["train_mse"]:
            state["best"] = {"row": row, "weights": state["weights"]}
        begin = perf_counter()
        save(path, state)
        write_csv(path.with_suffix(".csv"), [{**tag, **item} for item in state["rows"]])
        state["checkpoint_seconds"] += perf_counter() - begin
        log.info("%s LS round=%d/%d train=%.7f val=%.7f solve=%.2fs",
                 tag["name"], cycle, rounds, row["train_mse"], row["val_mse"], state["solver_seconds"])
    return state


@torch.no_grad()
def compare_directions(ls, adam, caches):
    """Accumulate the two-column normal matrix in float64 and truncate small eigenvalues."""
    split_stats = []
    for cache in caches:
        gram = np.zeros((3, 3), dtype=np.float64)
        for z, _, r, _ in cache.batches():
            directions = torch.stack((ls(z), adam(z), r)).reshape(3, -1).cpu().numpy().astype(np.float64)
            gram += directions @ directions.T
        split_stats.append(gram)
    gram = split_stats[0][:2, :2]
    eigen, vectors = np.linalg.eigh(gram)
    keep = eigen > max(1e-30, eigen[-1] * 1e-12)
    coeff = vectors[:, keep] @ ((vectors[:, keep].T @ split_stats[0][:2, 2]) / eigen[keep])
    directions, combination = {}, {"a_ls": float(coeff[0]), "b_adamw": float(coeff[1]),
                                  "effective_rank": int(keep.sum()),
                                  "condition_number": float(eigen[-1] / eigen[0]) if keep.all() else None}
    for split, g in zip(("train", "val"), split_stats, strict=True):
        den = math.sqrt(g[0, 0] * g[1, 1])
        rr = g[2, 2]
        composition = (2 * coeff @ g[:2, 2] - coeff @ g[:2, :2] @ coeff) / rr if rr else None
        directions[f"{split}_direction_similarity"] = float(g[0, 1] / den) if den else None
        combination[f"{split}_combined_rho"] = float(composition) if rr else None
        # Each single direction uses its own train-selected unconstrained coefficient.
        singles = []
        for i, name in enumerate(("ls", "adamw")):
            single = split_stats[0][i, 2] / gram[i, i] if gram[i, i] > 0 else 0.0
            gain = (2 * single * g[i, 2] - single ** 2 * g[i, i]) / rr if rr else None
            combination[f"{split}_{name}_train_scaled_rho"] = float(gain) if rr else None
            singles.append(gain)
        combination[f"{split}_extra_rho"] = float(composition - max(singles)) if rr else None
    return directions, combination
