"""Refit fixed original prefixes along one continuous local solver trajectory."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import io
import json
import logging
import math
import os
import random
import sys
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import torch

from residual_transformer.cache import StateCache
from residual_transformer.checkpoint import load_checkpoint
from residual_transformer.config import Config, resolve_device
from residual_transformer.data import load_data
from residual_transformer.fit import fit_attention, fit_mlp
from residual_transformer.model import Attention, Module, ResidualTransformer, stages
from residual_transformer.solvers.operators import mlp_linearization, qk_linearization
from residual_transformer.train import json_record, memory_metrics, run_lock

log = logging.getLogger(__name__)
KEY_ITERATIONS = (0, 1, 2, 3, 5, 10, 15, 20, 30, 40, 50)
DEFAULT_ORDER = [(30, "attention"), (30, "mlp"), (3, "attention"), (3, "mlp"),
                 (15, "attention"), (15, "mlp")]


def synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_text(path: Path, value: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value)
    temporary.replace(path)


def atomic_save(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def tensor_digest(tensors) -> str:
    digest = hashlib.sha256()
    for tensor in tensors:
        tensor = tensor.detach().cpu().contiguous()
        digest.update(str((tuple(tensor.shape), str(tensor.dtype))).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def cache_digest(cache: StateCache) -> str:
    return tensor_digest(tensor for batch in cache.batches() for tensor in batch)


def same_identity(left: dict, right: dict) -> bool:
    """New default config fields must not invalidate older local checkpoints."""
    left = {key: left[key] for key in right}
    right = dict(right)
    for key in ("original_config", "runtime_config"):
        left[key] = asdict(Config(**left[key]))
        right[key] = asdict(Config(**right[key]))
    return left == right


def stage_index(model: ResidualTransformer, block: int, kind: str) -> int:
    for index, (_, candidate, module_kind) in enumerate(stages(model.config)):
        if candidate == block and module_kind == kind and index < len(model.layers):
            return index
    raise ValueError(f"checkpoint does not contain block {block} {kind}")


def extract_prefix(model: ResidualTransformer, data, index: int, cfg: Config,
                   device: torch.device) -> tuple[StateCache, StateCache]:
    storage = device if cfg.state_cache == "device" else torch.device("cpu")
    caches = [StateCache(x, y, model.embedding, cfg.micro_batch_size, device, storage, tail)
              for x, y, tail in [(data.x_train, data.y_train, data.train_tail),
                                  (data.x_val, data.y_val, data.val_tail)]]
    for i, layer in enumerate(model.layers[:index]):
        log.info("prefix replay %d/%d", i + 1, index)
        layer.to(device)
        for cache in caches:
            cache.apply(layer)
        layer.to("cpu")
    # StateCache owns detached hidden states and fixed target embeddings. No apply()
    # call is made on either cache after this point.
    return tuple(caches)


def direction_stats(module: Module, cache: StateCache) -> dict:
    rows = []
    for z, r in cache.fit_batches():
        f = module(z)
        rows.append([(r * f).sum().item(), r.square().sum().item(), f.square().sum().item(),
                     (f - r).square().sum().item()])
    dot, rr, ff, error = [math.fsum(row[i] for row in rows) for i in range(4)]
    if not all(math.isfinite(v) for v in (dot, rr, ff, error)):
        raise FloatingPointError("nonfinite local module output")
    c = dot / math.sqrt(rr * ff) if min(rr, ff) > 1e-20 else None
    alpha = dot / ff if ff > 1e-20 else None
    return {"dot_RF": dot, "norm_R_sq": rr, "norm_F_sq": ff, "c": c,
            "alpha_opt": alpha, "data_objective": error / (2 * cache.tokens)}


def evaluate_candidate(module: Module, train: StateCache, val: StateCache, embedding: torch.Tensor,
                       penalty: float, previous: Module | None = None,
                       alpha_override: float | None = None) -> dict:
    """Pure diagnostics: no alpha absorption, RNG use, state update, or solver call."""
    stats = direction_stats(module, train)
    alpha = min(1.0, max(0.0, stats["alpha_opt"] or 0.0))
    if alpha_override is not None:
        alpha = alpha_override

    def measure(cache, alpha, s):
        values = []
        changes = []
        for hidden, target, ids in cache.batches():
            z, target, ids = hidden.to(cache.device), target.to(cache.device), ids.to(cache.device)
            f = module(z)
            candidate = z + alpha * f
            scores = candidate @ embedding.T
            before_scores = z @ embedding.T
            top = scores.topk(min(5, embedding.shape[0]), dim=-1).indices
            before_top = before_scores.topk(min(5, embedding.shape[0]), dim=-1).indices
            values.append([(target - candidate).square().sum().item(),
                           (scores.argmax(-1) == ids).sum().item(),
                           (top == ids.unsqueeze(-1)).any(-1).sum().item(),
                           (before_scores.argmax(-1) == ids).sum().item(),
                           (before_top == ids.unsqueeze(-1)).any(-1).sum().item()])
            if previous is not None:
                old = previous(z)
                changes.append(((f - old).square().sum().item(), old.square().sum().item()))
        after, correct, top5, before_correct, before_top5 = [
            math.fsum(row[i] for row in values) for i in range(5)]
        rr, ff, c = s["norm_R_sq"], s["norm_F_sq"], s["c"]
        rho = 1 - after / rr if rr > 1e-20 else None
        rho_max = c * c if c is not None else None
        formula = (2 * alpha * s["dot_RF"] - alpha * alpha * ff) / rr if rr > 1e-20 else None
        result = {"c": c, "alpha_opt": s["alpha_opt"], "rho": rho, "rho_max": rho_max,
                  "rho_nonnegative_max": max(c, 0.0) ** 2 if c is not None else None,
                  "step_efficiency": rho / rho_max if rho_max is not None and rho_max > 1e-16 else None,
                  "mse_before": rr / (cache.tokens * embedding.shape[-1]),
                  "mse_after": after / (cache.tokens * embedding.shape[-1]),
                  "token_squared_error_before": rr / cache.tokens,
                  "token_squared_error_after": after / cache.tokens,
                  "accuracy": correct / cache.tokens, "top5_accuracy": top5 / cache.tokens,
                  "accuracy_before": before_correct / cache.tokens,
                  "top5_accuracy_before": before_top5 / cache.tokens,
                  "accuracy_gain": (correct - before_correct) / cache.tokens,
                  "dot_RF": s["dot_RF"], "norm_R_sq": rr, "norm_F_sq": ff,
                  "rho_formula_error": rho - formula if rho is not None else None,
                  "data_objective": s["data_objective"]}
        if changes:
            numerator, denominator = [math.fsum(v[i] for v in changes) for i in range(2)]
            result["output_relative_change"] = math.sqrt(numerator / max(denominator, 1e-30))
        return result

    train_metrics = measure(train, alpha, stats)
    accepted = train_metrics["rho"] is not None and train_metrics["rho"] > 0
    # Match production's full-training-set acceptance of the rounded candidate.
    if not accepted and alpha_override is None and alpha != 0:
        alpha = 0.0
        train_metrics = measure(train, alpha, stats)
    val_metrics = measure(val, alpha, direction_stats(module, val))
    norms = {name: weight.square().sum().item() for name, weight in module.named_buffers()}
    reg = penalty / 2 * sum(norms.values())
    projection = module.wo if isinstance(module, Attention) else module.w2
    theory = (1 + train.tokens * penalty * projection.square().sum().item() / stats["norm_F_sq"]
              if stats["norm_F_sq"] > 1e-20 else None)
    return {**{f"train_{k}": v for k, v in train_metrics.items()},
            **{f"val_{k}": v for k, v in val_metrics.items()},
            "alpha_used": alpha, "module_accepted": accepted, "regularization": reg,
            "regularized_objective": stats["data_objective"] + reg,
            "ridge_alpha_theory": theory,
            "ridge_alpha_theory_error": stats["alpha_opt"] - theory if theory is not None else None,
            **{f"norm_{name}": math.sqrt(value) for name, value in norms.items()}}


class PhaseObserver:
    def __init__(self, module: Module, cache: StateCache, cfg: Config):
        self.module, self.cache, self.cfg = module, cache, cfg
        self.phases = {}
        self.seconds = 0.0
        self.balance_reference = None
        self.balance_errors = {}

    def __call__(self, cycle: int, phase: str) -> None:
        synchronize(self.cache.device)
        start = perf_counter()
        outputs = []
        errors = []
        differences = []
        for i, (z, r) in enumerate(self.cache.fit_batches()):
            f = self.module(z)
            errors.append((f - r).square().sum().item())
            if phase in ("after_QK", "after_QK_balancing"):
                outputs.append(f.detach().cpu())
            if phase in ("after_QK_balancing", "after_balancing"):
                reference = self.balance_reference[i].to(f.device)
                differences.append(((f - reference).square().sum().item(), reference.square().sum().item()))
        if differences:
            num, den = [math.fsum(row[i] for row in differences) for i in range(2)]
            self.balance_errors[phase] = math.sqrt(num / max(den, 1e-30))
            if self.balance_errors[phase] > 1e-3:
                raise FloatingPointError(f"balancing changed module output: {self.balance_errors}")
        self.balance_reference = outputs or None
        data = math.fsum(errors) / (2 * self.cache.tokens)
        regularization = self.cfg.ridge_lambda / 2 * sum(w.square().sum().item() for w in self.module.buffers())
        self.phases[phase] = {"data_objective": data, "regularization": regularization,
                              "regularized_objective": data + regularization}
        synchronize(self.cache.device)
        self.seconds += perf_counter() - start


def stationarity(module: Module, cache: StateCache, cfg: Config) -> float:
    point = torch.stack((module.wq, module.wk)) if isinstance(module, Attention) else module.w1
    gradient = torch.zeros_like(point)
    build = qk_linearization if isinstance(module, Attention) else mlp_linearization
    for z, r in cache.fit_batches():
        error, _, vjp = build(module, z, r, point)
        gradient.add_(vjp(error))
    gradient.div_(cache.tokens).add_(point, alpha=cfg.ridge_lambda)
    return torch.linalg.vector_norm(gradient).item()


def export_module(directory: Path, rows: list[dict], diagnostics: list[dict]) -> None:
    keys = list(dict.fromkeys(key for row in rows for key in row))
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=keys)
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(directory / "metrics.csv", stream.getvalue())
    atomic_text(directory / "solver_diagnostics.jsonl", "".join(json_record(row) for row in diagnostics))


@torch.inference_mode()
def run_experiment(checkpoint: Path, directory: Path, data_dir: Path, *, device_name: str = "cpu",
                   max_iterations: int = 50, blocks=(3, 15, 30), kinds=("attention", "mlp"),
                   resume: bool = False, cpu_threads: int | None = None) -> None:
    checkpoint, directory = checkpoint.resolve(), directory.resolve()
    if directory == checkpoint.parent or checkpoint.is_relative_to(directory):
        raise ValueError("output must be separate from the original checkpoint directory")
    if max_iterations < 1:
        raise ValueError("max iterations must be positive")
    with run_lock(directory):
        metadata_path = directory / "experiment_metadata.json"
        if metadata_path.exists() and not resume:
            raise FileExistsError("experiment exists; use --resume")
        model, tokenizer, payload = load_checkpoint(checkpoint)
        original_cfg = Config(**payload["config"])
        device = resolve_device(device_name)
        cfg = replace(original_cfg, device=str(device), alternating_iterations=1,
                      cpu_threads=cpu_threads or original_cfg.cpu_threads)
        torch.set_num_threads(cfg.cpu_threads)
        data = load_data(original_cfg, data_dir)
        if data.fingerprint != payload["dataset_sha256"] or tokenizer != data.tokenizer:
            raise ValueError("original corpus fingerprint/tokenizer mismatch")
        selected = [(b, k) for b, k in DEFAULT_ORDER if b in blocks and k in kinds]
        selected += [(b, k) for b in blocks for k in kinds if (b, k) not in DEFAULT_ORDER]
        if not selected:
            raise ValueError("no modules selected")
        for block, kind in selected:
            stage_index(model, block, kind)
        dataset_id = tensor_digest(t for t in (data.x_train, data.y_train, data.x_val, data.y_val,
                                              *(data.train_tail or ()), *(data.val_tail or ())))
        identity = {"source_checkpoint": str(checkpoint), "source_sha256": sha256(checkpoint),
                    "dataset_sha256": data.fingerprint, "sample_tensor_sha256": dataset_id,
                    "original_config": asdict(original_cfg), "runtime_config": asdict(cfg),
                    "selected_modules": [[b, k] for b, k in selected],
                    "pytorch_version": str(torch.__version__)}
        if metadata_path.exists():
            old = json.loads(metadata_path.read_text())
            if not same_identity(old, identity):
                raise ValueError("resume identity/config differs from saved experiment")
        else:
            atomic_text(metadata_path, json_record({**identity, "mode": "exact_seed_refit",
                "initialization": "seed + 1009 * (stage_index + 1); output projection initially zero",
                "damping_policy": "original resets to gn_damping each GN call; retry damping *= 10",
                "alpha_policy": "diagnostic only; clipped training alpha; never absorbed into solver weights",
                "device_matches_original": str(device) == original_cfg.device,
                "train_tokens": data.train_tokens, "val_tokens": data.val_tokens}))
        atomic_text(directory / "config.json", json_record({**identity, "max_iterations": max_iterations}))
        embedding = model.embedding.to(device)
        log.info("EXPERIMENT START source=%s device=%s train=%d val=%d iterations=%d", checkpoint,
                 device, data.train_tokens, data.val_tokens, max_iterations)
        for block, kind in selected:
            label = f"B{block:02d}_{kind.upper()}"
            child = directory / label
            (child / "checkpoints").mkdir(parents=True, exist_ok=True)
            latest = child / "checkpoints/latest.pt"
            index = stage_index(model, block, kind)
            saved = torch.load(latest, map_location="cpu", weights_only=True) if latest.exists() else None
            if saved and saved["iteration"] >= max_iterations:
                export_module(child, saved["metrics"], saved["diagnostics"])
                log.info("%s already complete at iteration %d", label, saved["iteration"])
                continue
            log.info("%s preparing immutable original prefix (%d modules)", label, index)
            train, val = extract_prefix(model, data, index, cfg, device)
            fixed_hashes = [cache_digest(c) for c in (train, val)]
            local = model.new_layer(index).to(device)
            if saved:
                if not same_identity(saved["identity"], identity) or saved["fixed_cache_sha256"] != fixed_hashes:
                    raise ValueError("checkpoint identity or replayed prefix differs")
                local.load_state_dict(saved["weights"])
                torch.set_rng_state(saved["torch_rng_state"])
                random.setstate(saved["python_rng_state"])
                if device.type == "cuda" and saved.get("cuda_rng_states") is not None:
                    torch.cuda.set_rng_state_all(saved["cuda_rng_states"])
                if device.type == "mps" and saved.get("mps_rng_state") is not None:
                    torch.mps.set_rng_state(saved["mps_rng_state"])
                rows, diagnostics = saved["metrics"], saved["diagnostics"]
                start_iteration = saved["iteration"] + 1
                cumulative = rows[-1]["cumulative_solver_time_seconds"]
                export_module(child, rows, diagnostics)
            else:
                original = model.layers[index].to(device)
                baseline = evaluate_candidate(original, train, val, embedding, cfg.ridge_lambda, alpha_override=1.0)
                original.to("cpu")
                historic = payload["history"][index + 1]
                comparisons = {"train_mse_token_error": baseline["train_token_squared_error_after"] - historic["train_embedding_mse"],
                               "val_mse_token_error": baseline["val_token_squared_error_after"] - historic["validation_embedding_mse"],
                               "train_accuracy_error": baseline["train_accuracy"] - historic["train_next_token_accuracy"],
                               "val_accuracy_error": baseline["val_accuracy"] - historic["validation_next_token_accuracy"]}
                if max(abs(comparisons[k]) for k in ("train_mse_token_error", "val_mse_token_error")) > 5e-4:
                    raise ValueError(f"original forward replay mismatch: {comparisons}")
                atomic_text(child / "original_baseline.json", json_record({"recomputed": baseline,
                    "original_history": historic, "replay_comparison": comparisons,
                    "original_alpha_absorbed": True, "module_seed": cfg.seed + 1009 * (index + 1)}))
                initial = evaluate_candidate(local, train, val, embedding, cfg.ridge_lambda)
                rows = [{"iteration": 0, **initial, "iteration_time_seconds": 0.0,
                         "cumulative_solver_time_seconds": 0.0, "evaluation_time_seconds": 0.0,
                         "diagnostics_time_seconds": 0.0}]
                diagnostics, start_iteration, cumulative = [], 1, 0.0
                export_module(child, rows, diagnostics)
            for iteration in range(start_iteration, max_iterations + 1):
                previous = copy.deepcopy(local)
                observer = PhaseObserver(local, train, cfg)
                synchronize(device)
                start = perf_counter()
                if isinstance(local, Attention):
                    gn, wv = fit_attention(local, train.fit_batches, train.tokens, cfg,
                                           f"{label} iteration {iteration}/{max_iterations}",
                                           observer=observer, diagnostics=True)
                else:
                    gn = fit_mlp(local, train.fit_batches, train.tokens, cfg,
                                 f"{label} iteration {iteration}/{max_iterations}",
                                 observer=observer, diagnostics=True)
                    wv = []
                synchronize(device)
                fit_elapsed = perf_counter() - start
                cg_reports = [{"group": "QK" if kind == "attention" else "W1", **attempt}
                              for report in gn for attempt in report["attempts"]]
                cg_reports += [{"group": "WV", **asdict(info)} for info in wv]
                for info in cg_reports:
                    info.update(cg_converged=info["relative_residual"] <= cfg.cg_relative_tolerance,
                                cg_reached_max_iter=info["iterations"] >= cfg.cg_max_iter,
                                cg_breakdown=info["status"] not in ("converged", "iteration_limit"))
                cg_diagnostic_seconds = sum(info["diagnostics_seconds"] for info in cg_reports)
                solver_seconds = max(0.0, fit_elapsed - observer.seconds - cg_diagnostic_seconds)
                cumulative += solver_seconds
                start = perf_counter()
                measured = evaluate_candidate(local, train, val, embedding, cfg.ridge_lambda, previous)
                synchronize(device)
                evaluation_seconds = perf_counter() - start
                start = perf_counter()
                gradient = stationarity(local, train, cfg) if iteration in KEY_ITERATIONS else None
                synchronize(device)
                diagnostic_seconds = perf_counter() - start + observer.seconds + cg_diagnostic_seconds
                change = {f"relative_change_{name}": (torch.linalg.vector_norm(weight - dict(previous.named_buffers())[name]).item()
                           / max(torch.linalg.vector_norm(dict(previous.named_buffers())[name]).item(), 1e-30))
                          for name, weight in local.named_buffers()}
                row = {"iteration": iteration, **measured, **change,
                       "iteration_time_seconds": fit_elapsed + evaluation_seconds + diagnostic_seconds - observer.seconds - cg_diagnostic_seconds,
                       "solver_time_seconds": solver_seconds, "cumulative_solver_time_seconds": cumulative,
                       "evaluation_time_seconds": evaluation_seconds, "diagnostics_time_seconds": diagnostic_seconds,
                       "stationarity_gradient_norm": gradient, "gn_gradient_norm": gn[-1]["gradient_norm"],
                       "gn_damping": gn[-1]["damping_after"], "gn_accepted": gn[-1]["accepted"],
                       "cg_max_relative_residual": max(info["relative_residual"] for info in cg_reports),
                       **memory_metrics(device)}
                for objective_key in ("data_objective", "regularized_objective"):
                    phase_list = list(observer.phases.items())
                    for (before_name, before), (after_name, after) in zip(phase_list, phase_list[1:]):
                        row[f"delta_{after_name}_{objective_key}"] = before[objective_key] - after[objective_key]
                rows.append(row)
                diagnostics.append({"iteration": iteration, "phases": observer.phases,
                                    "balancing_output_relative_errors": observer.balance_errors,
                                    "gn": gn, "cg": cg_reports})
                state = {"version": 1, "iteration": iteration, "weights": {k: v.cpu() for k, v in local.state_dict().items()},
                         "alpha_absorbed": False, "identity": identity, "fixed_cache_sha256": fixed_hashes,
                         "solver_state": {"next_gn_damping": cfg.gn_damping, "policy": "reset_each_call"},
                         "torch_rng_state": torch.get_rng_state(), "python_rng_state": random.getstate(),
                         "cuda_rng_states": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                         "mps_rng_state": torch.mps.get_rng_state() if device.type == "mps" else None,
                         "metrics": rows, "diagnostics": diagnostics}
                atomic_save(latest, state)
                if iteration in (2, 5, 10, 20, 50):
                    atomic_save(child / f"checkpoints/iteration_{iteration:03d}.pt", state)
                export_module(child, rows, diagnostics)
                if iteration == 2:
                    baseline = json.loads((child / "original_baseline.json").read_text())
                    historic = baseline["original_history"]
                    comparison = {"train_mse_token_difference": measured["train_token_squared_error_after"] - historic["train_embedding_mse"],
                                  "val_mse_token_difference": measured["val_token_squared_error_after"] - historic["validation_embedding_mse"],
                                  "alpha_difference": measured["train_alpha_opt"] - historic["optimal_alpha_unclipped"]}
                    atomic_text(child / "iteration_2_comparison.json", json_record(comparison))
                    log.info("%s iteration 2 original comparison: %s", label, comparison)
                log.info("%s ITERATION %d/%d c_train=%.8g c_val=%.8g rho_train=%.8g rho_val=%.8g val_acc=%.6f solver=%.2fs diagnostics=%.2fs eval=%.2fs estimated_remaining_solver=%.1fs",
                         label, iteration, max_iterations, measured["train_c"] or 0, measured["val_c"] or 0,
                         measured["train_rho"] or 0, measured["val_rho"] or 0, measured["val_accuracy"],
                         solver_seconds, diagnostic_seconds, evaluation_seconds,
                         cumulative / iteration * (max_iterations - iteration))
                del previous, state
            if fixed_hashes != [cache_digest(c) for c in (train, val)]:
                raise RuntimeError("experiment modified fixed hidden states or targets")
            atomic_text(child / "completed.json", json_record({"iteration": max_iterations,
                        "fixed_cache_sha256": fixed_hashes, "fixed_cache_unchanged": True}))
            del train, val, local
            from .analyze_local_convergence import analyze
            analyze(directory)
        if sha256(checkpoint) != identity["source_sha256"]:
            raise RuntimeError("source checkpoint changed during experiment")
        atomic_text(directory / "completed.json", json_record({"max_iterations": max_iterations,
                    "source_unchanged": True, "modules": selected}))
        log.info("EXPERIMENT COMPLETE results=%s", directory)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--blocks", nargs="+", type=int, default=[3, 15, 30])
    parser.add_argument("--modules", nargs="+", choices=["attention", "mlp"], default=["attention", "mlp"])
    parser.add_argument("--max-alternating-iterations", type=int, default=50)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cpu-threads", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(args.output_dir / "experiment.log")])
    run_experiment(args.checkpoint, args.output_dir, args.data_dir, device_name=args.device,
                   max_iterations=args.max_alternating_iterations, blocks=args.blocks, kinds=args.modules,
                   resume=args.resume, cpu_threads=args.cpu_threads)


if __name__ == "__main__":
    main()
