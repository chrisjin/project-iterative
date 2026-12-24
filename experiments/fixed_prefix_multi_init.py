"""Refit independent Attention candidates against one frozen model prefix."""
from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import math
import os
import subprocess
import sys
from copy import copy, deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import torch
import yaml

from residual_transformer.checkpoint import load_checkpoint
from residual_transformer.config import resolve_device
from residual_transformer.data import load_data
from residual_transformer.fit import commit_residual, fit_attention, optimal_alpha
from residual_transformer.model import Attention
from residual_transformer.train import json_record, run_lock

from .collect_layer_residuals import measure, recover_projection
from .local_solver_convergence import (
    atomic_save, atomic_text, extract_prefix, sha256, stage_index, synchronize, tensor_digest,
)

log = logging.getLogger(__name__)
DEFAULT_SOURCE = Path("runs/optimized-30-blocks-20261224/training")
DEFAULT_OUTPUT = Path("runs/fixed-prefix-multi-init/experiment-02-20261224")
SEED_START = 2026122401
PREFIX_BLOCK = 10
REFERENCE_BLOCKS = (11, 13, 20, 25)


class FixedSplit:
    def __init__(self, cache, embedding):
        self.cache = cache
        self.width = embedding.shape[-1]
        self.residual = cache.target - cache.z
        self.tail_residual = cache.tail[1] - cache.tail[0] if cache.tail is not None else None
        initial = cache.metrics(embedding)
        self.accuracy = initial["next_token_accuracy"]

    def batches(self):
        offset = 0
        for z, y, ids in self.cache.batches():
            r = (self.residual[offset:offset + len(z)]
                 if offset < len(self.residual) else self.tail_residual)
            offset += len(z)
            yield z.to(self.cache.device), y.to(self.cache.device), r.to(self.cache.device), ids

    def fit_batches(self):
        for z, _, r, _ in self.batches():
            yield z, r

    def digest(self):
        return tensor_digest(t for z, y, r, ids in self.batches() for t in (z, y, r, ids))

    def snapshot(self):
        return {"z": self.cache.z.cpu(), "r": self.residual.cpu(), "ids": self.cache.ids,
                "tail": (self.cache.tail[0].cpu(), self.tail_residual.cpu(), self.cache.tail[2])
                if self.cache.tail is not None else None}


def direction_metrics(dot, output_sse, before):
    return {
        "c": dot / math.sqrt(before * output_sse) if before > 0 and output_sse > 0 else None,
        "alpha_star": dot / output_sse if output_sse > 0 else None,
    }


def measure_split(module, split, embedding, *, attempted=None, detail=False):
    """Use production float32 accumulation for decisions and double sums for reporting."""
    raw_total = embedding.new_zeros(3)
    candidate_total = embedding.new_zeros(())
    directions, candidates, raw_errors = [], [], []

    def raw_stats(context, residual):
        output = context @ module.wo.flatten(0, 1)
        if detail:
            raw_errors.append((residual - output).square().sum())
        return torch.stack(((residual * output).sum(), output.square().sum(), residual.square().sum()))

    # For training, first select alpha from the complete raw direction.
    if attempted is None:
        for z, r in split.fit_batches():
            batch = raw_stats(module.context(z), r)
            raw_total.add_(batch)
            directions.append(batch)
        inner, norm, _ = raw_total.tolist()
        if not torch.isfinite(raw_total).all().item():
            raise FloatingPointError("nonfinite train residual or candidate output")
        _, attempted = optimal_alpha(inner, norm)
        measure_raw = False
    else:
        measure_raw = True

    # Match production scaling of WO before the matrix multiply and rounded residual addition.
    scaled_projection = module.wo.flatten(0, 1) * attempted
    for z, y, r, ids in split.batches():
        context = module.context(z)
        if measure_raw:
            directions.append(raw_stats(context, r))
        prediction = z + context @ scaled_projection
        error = (y - prediction).square().sum()
        candidate_total.add_(error)
        correct = ((prediction @ embedding.T).argmax(-1) == ids.to(embedding.device)).sum()
        candidates.append(torch.stack((error, correct)))
    dot, norm, before = torch.stack(directions).cpu().double().sum(0).tolist()
    after, correct = torch.stack(candidates).cpu().double().sum(0).tolist()
    if not all(map(math.isfinite, (dot, norm, before, after))) or before <= 0:
        raise FloatingPointError("nonfinite candidate statistics or an empty residual")
    accepted = not measure_raw and candidate_total.item() < raw_total[-1].item()
    return {
        **direction_metrics(dot, norm, before),
        "before_sse": before, "candidate_sse": after,
        "actual_candidate_accuracy": correct / split.cache.tokens,
        "candidate_rho": (before - after) / before,
        **({"output_ratio": math.sqrt(norm / before),
            "rho_optimal": dot * dot / (before * norm) if norm > 0 else None,
            "raw_fit_mse": torch.stack(raw_errors).cpu().double().sum().item()
            / (split.cache.tokens * split.width)} if detail else {}),
    }, attempted, accepted


def evaluate(module, train, val, embedding, *, verify=False, detail=False):
    train_stats, attempted, accepted = measure_split(module, train, embedding, detail=detail)
    if verify:
        production = commit_residual(deepcopy(module), train.cache)
        if (accepted != production["module_accepted"]
                or (attempted if accepted else 0.0) != production["optimal_alpha"]):
            raise RuntimeError("evaluation alpha or acceptance differs from production commit")
    val_stats, _, _ = measure_split(module, val, embedding, attempted=attempted, detail=detail)
    results = {"alpha_attempted": attempted, "alpha_applied": attempted if accepted else 0.0,
               "accepted": accepted}
    for name, stats, split in (("train", train_stats, train), ("val", val_stats, val)):
        sse = stats["candidate_sse"] if accepted else stats["before_sse"]
        results.update({f"{name}_mse": sse / (split.cache.tokens * split.width),
                        f"{name}_accuracy": stats["actual_candidate_accuracy"] if accepted else split.accuracy,
                        f"{name}_c": stats["c"], f"{name}_alpha_star": stats["alpha_star"],
                        f"{name}_rho": stats["candidate_rho"] if accepted else 0.0,
                        f"{name}_candidate_rho": stats["candidate_rho"]})
        if detail:
            results.update({f"{name}_{key}": stats[key]
                            for key in ("output_ratio", "rho_optimal", "raw_fit_mse")})
    return results


def raw_outputs(module, split):
    shape = (split.cache.tokens, split.width)
    if not module.wo.count_nonzero().item():
        # Expanded zero has a one-element backing storage in the checkpoint.
        return torch.zeros((), dtype=module.wo.dtype).expand(shape)
    outputs = torch.empty(shape, dtype=module.wo.dtype)
    offset = 0
    for z, _ in split.fit_batches():
        output = module(z).flatten(0, -2)
        outputs[offset:offset + len(output)].copy_(output.cpu())
        offset += len(output)
    return outputs


def copy_hidden(cache):
    duplicate = copy(cache)
    duplicate.z = cache.z.clone()
    if cache.tail is not None:
        z, y, ids = cache.tail
        duplicate.tail = (z.clone(), y, ids)
    return duplicate


def reference_metrics(model, history, index, caches, embedding, cfg, *, verify):
    caches = tuple(copy_hidden(cache) for cache in caches)
    indices = {stage_index(model, block, "attention"): block for block in REFERENCE_BLOCKS}
    references = []
    for layer_index in range(index, max(indices) + 1):
        layer = model.layers[layer_index].to(embedding.device)
        if layer_index in indices:
            block, stage = indices[layer_index], history[layer_index + 1]
            alpha, raw_alpha = stage["optimal_alpha"], stage["optimal_alpha_unclipped"]
            attempted = min(1.0, max(0.0, raw_alpha))
            candidates = None
            if not stage["module_accepted"]:
                raw = recover_projection(layer, caches[0], cfg.ridge_lambda)
                scaled = deepcopy(raw)
                scaled.wo.mul_(attempted)
                candidates = (raw, scaled)
            row = {"block": block, "prefix_blocks": block - 1,
                   "same_prefix": block == PREFIX_BLOCK + 1,
                   "seed": cfg.seed + 1009 * (layer_index + 1),
                   "iterations": stage["alternating_iterations"], "accepted": stage["module_accepted"],
                   "alpha_attempted": attempted, "alpha_applied": alpha,
                   "train_alpha_star_logged": raw_alpha,
                   "train_rho_logged": stage["residual_reduction_ratio"],
                   "direction_source": "saved_projection" if candidates is None else "recovered_final_ridge"}
            for name, recorded, cache in zip(("train", "val"), ("train", "validation"), caches, strict=True):
                metrics = measure(layer, cache, embedding, alpha, candidates)
                row.update({f"{name}_{metric}": metrics[key] for metric, key in (
                    ("mse", "mse_per_scalar_after"), ("accuracy", "accuracy"),
                    ("rho", "rho"), ("c", "c"), ("alpha_star", "alpha_star"),
                    ("candidate_rho", "candidate_rho"))})
                if verify:
                    old_mse = history[layer_index][f"{recorded}_embedding_mse"]
                    new_mse = stage[f"{recorded}_embedding_mse"]
                    if (abs(metrics["mse_per_token_before"] - old_mse) > 2e-4
                            or abs(metrics["mse_per_token_after"] - new_mse) > 2e-4
                            or abs(metrics["accuracy"] - stage[f"{recorded}_next_token_accuracy"])
                            > 1.01 / cache.tokens):
                        raise ValueError(f"original {recorded} Block {block} replay differs from training history")
            references.append(row)
            log.info("Original Block %d train_rho=%s val_rho=%s", block, row["train_rho"], row["val_rho"])
        else:
            for cache in caches:
                cache.apply(layer)
        layer.to("cpu")
    return references


def source_manifest(source):
    return {str(path.relative_to(source)): sha256(path)
            for path in sorted(source.rglob("*")) if path.is_file()}


def cg_fields(gn, wv):
    if gn is None:
        return {"cg_iterations": 0, "wv_cg_iterations": None, "wv_cg_relative_residual": None,
                "wv_cg_status": None, "wv_cg_converged": None, "qk_cg_iterations": None,
                "qk_cg_relative_residual": None, "qk_cg_status": None, "qk_cg_converged": None,
                "gn_accepted": None, "gn_damping": None, "gn_attempts": None}
    last = gn["attempts"][-1]
    return {"cg_iterations": wv.iterations + sum(a["iterations"] for a in gn["attempts"]),
            "wv_cg_iterations": wv.iterations, "wv_cg_relative_residual": wv.relative_residual,
            "wv_cg_status": wv.status, "wv_cg_converged": wv.status == "converged",
            "qk_cg_iterations": last["iterations"], "qk_cg_relative_residual": last["relative_residual"],
            "qk_cg_status": last["status"], "qk_cg_converged": last["status"] == "converged",
            "gn_accepted": gn["accepted"], "gn_damping": last["damping"],
            "gn_attempts": json_record(gn).strip()}


def write_metrics(path, rows):
    if rows:
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        atomic_text(path, buffer.getvalue())


@torch.inference_mode()
def run(args):
    output, source = args.output_dir, args.source_dir
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("experiment and original training directories must be separate")
    with run_lock(output):
        manifest_path = output / "experiment_config.yaml"
        if manifest_path.exists() and not args.resume:
            raise FileExistsError(f"{manifest_path} exists. Use --resume.")
        files_before = source_manifest(source)
        model, tokenizer, payload = load_checkpoint(source / "model.pt")
        original = model.config
        device = resolve_device(original.device)
        if not original.initial_mlp or not original.full_corpus or device.type != "mps":
            raise ValueError("experiment requires the original full-corpus MPS model with initial MLP")
        index = stage_index(model, PREFIX_BLOCK + 1, "attention")
        rounds = args.iterations or original.iterations_for("block_11_attention")
        torch.set_num_threads(original.cpu_threads)
        data = load_data(original, args.data_dir, include_test=False)
        if (data.tokenizer != tokenizer or data.fingerprint != payload["dataset_sha256"]
                or data.split_fingerprint != payload["split_fingerprint"]):
            raise ValueError("source tokenizer, corpus, or original split fingerprint differs")
        if args.max_windows is not None:
            # Keep the tail in the smoke run to cover the short-window path.
            data = replace(data, x_train=data.x_train[:args.max_windows], y_train=data.y_train[:args.max_windows],
                           x_val=data.x_val[:args.max_windows], y_val=data.y_val[:args.max_windows])
        cfg = replace(original, alternating_iterations=1)
        embedding = model.embedding.to(device)
        weights_before = tensor_digest(model.state_dict().values())
        caches = extract_prefix(model, data, index, cfg, device)
        train, val = (FixedSplit(cache, embedding) for cache in caches)
        fixed_hashes = {"train": train.digest(), "val": val.digest()}
        seeds = list(range(SEED_START, SEED_START + args.seed_count))
        identity = {"experiment_version": 1, "source_dir": str(source),
                    "source_files_sha256": files_before, "source_weights_sha256": weights_before,
                    "original_training_config": asdict(original), "pytorch_version": str(torch.__version__),
                    "training_device": str(device), "dataset_sha256": data.fingerprint,
                    "split_fingerprint": data.split_fingerprint, "train_tokens": train.cache.tokens,
                    "val_tokens": val.cache.tokens, "test_used": False, "max_windows": args.max_windows,
                    "prefix_blocks": PREFIX_BLOCK, "prefix_module_count": index,
                    "prefix_sha256": fixed_hashes, "seeds": seeds, "alternating_iterations": rounds,
                    "original_block_11_seed": original.seed + 1009 * (index + 1),
                    "mse_units": "embedding squared error per scalar"}
        if identity["original_block_11_seed"] in seeds:
            raise ValueError("independent seed range overlaps the original Block 11 seed")
        prefix_path = output / "fixed_prefix.pt"
        reference_path = output / "baselines.json"
        if manifest_path.exists():
            saved = yaml.safe_load(manifest_path.read_text())
            if (saved != {**identity, "cache_file_sha256": sha256(prefix_path),
                          "baselines_sha256": sha256(reference_path)}):
                raise ValueError("experiment configuration, original model, or fixed prefix changed")
            references = json.loads(reference_path.read_text())
        else:
            references = reference_metrics(model, payload["history"], index, caches, embedding, cfg,
                                           verify=args.max_windows is None)
            atomic_save(prefix_path, {"train": train.snapshot(), "val": val.snapshot()})
            atomic_text(reference_path, json_record(references))
            saved = {**identity, "cache_file_sha256": sha256(prefix_path),
                     "baselines_sha256": sha256(reference_path)}
            atomic_text(manifest_path, yaml.safe_dump(saved, sort_keys=False))
        identity_hash = sha256(manifest_path)
        log.info("Fixed Block %d prefix ready train=%d val=%d device=%s seeds=%d rounds=%d",
                 PREFIX_BLOCK, train.cache.tokens, val.cache.tokens, device, len(seeds), rounds)
        checkpoints = output / "checkpoints"
        checkpoints.mkdir(exist_ok=True)
        progress = {}
        for seed in seeds:
            path = checkpoints / f"seed_{seed}.pt"
            if path.exists():
                state = torch.load(path, map_location="cpu", weights_only=True)
                if (state["config_sha256"] != identity_hash or state["seed"] != seed
                        or state["rows"][-1]["iteration"] != state["iteration"]):
                    raise ValueError(f"checkpoint identity mismatch for {path}")
                progress[seed] = state
        metrics_path = output / "metrics.csv"
        rows = [row for seed in seeds if seed in progress for row in progress[seed]["rows"]]
        write_metrics(metrics_path, rows)
        recorded = 0
        for seed in seeds:
            previous = progress.get(seed)
            series = list(previous["rows"]) if previous is not None else []
            if len(series) == rounds + 1:
                continue
            candidate = Attention(cfg, torch.Generator(device="cpu").manual_seed(seed)).to(device)
            if previous is not None:
                candidate.load_state_dict(previous["weights"])
            cumulative = series[-1]["cumulative_solver_time_seconds"] if series else 0.0
            for iteration in range(len(series), rounds + 1):
                gn = wv = None
                elapsed = 0.0
                if iteration:
                    log.info("Seed %d iteration %d/%d", seed, iteration, rounds)
                    synchronize(device)
                    start = perf_counter()
                    gn_reports, wv_reports = fit_attention(
                        candidate, train.fit_batches, train.cache.tokens, cfg,
                        f"seed={seed} round={iteration}/{rounds}")
                    synchronize(device)
                    elapsed = perf_counter() - start
                    gn, wv = gn_reports[0], wv_reports[0]
                cumulative += elapsed
                evaluation_start = perf_counter()
                result = evaluate(candidate, train, val, embedding, verify=args.max_windows is not None)
                checkpoint_file = None
                if not result["accepted"]:
                    rejected = checkpoints / f"rejected_{seed}_{iteration:02d}.pt"
                    atomic_save(rejected, {"seed": seed, "iteration": iteration, "config_sha256": identity_hash,
                                           "train": raw_outputs(candidate, train),
                                           "val": raw_outputs(candidate, val)})
                    checkpoint_file = str(rejected.relative_to(output))
                row = {"seed": seed, "iteration": iteration, **result, **cg_fields(gn, wv),
                       "solver_time_seconds": elapsed, "cumulative_solver_time_seconds": cumulative,
                       "evaluation_time_seconds": perf_counter() - evaluation_start,
                       "rejected_output_file": checkpoint_file}
                row = json.loads(json_record(row))
                series.append(row)
                atomic_save(checkpoints / f"seed_{seed}.pt", {
                    "seed": seed, "iteration": iteration, "config_sha256": identity_hash,
                    "weights": {name: tensor.cpu() for name, tensor in candidate.state_dict().items()},
                    "rows": series})
                if not rows:
                    write_metrics(metrics_path, [row])
                else:
                    with metrics_path.open("a", newline="") as stream:
                        csv.DictWriter(stream, fieldnames=list(row)).writerow(row)
                rows.append(row)
                log.info("Seed %d round %d accepted=%s alpha=%.8g train_rho=%.9g val_rho=%.9g "
                         "train_mse=%.9g val_mse=%.9g train_acc=%.6f val_acc=%.6f cumulative_solver=%.2fs",
                         seed, iteration, result["accepted"], result["alpha_applied"],
                         result["train_rho"], result["val_rho"], result["train_mse"], result["val_mse"],
                         result["train_accuracy"], result["val_accuracy"], cumulative)
                recorded += 1
                if args.stop_after == recorded:
                    log.info("Stopped after %d newly saved rows. Resume with --resume.", recorded)
                    return
        verified = {
            "source_files_unchanged": source_manifest(source) == files_before,
            "source_weights_unchanged": tensor_digest(model.state_dict().values()) == weights_before,
            "fixed_prefix_unchanged": {"train": train.digest(), "val": val.digest()} == fixed_hashes,
            "cache_file_unchanged": sha256(prefix_path) == saved["cache_file_sha256"],
        }
        if not all(verified.values()):
            raise RuntimeError(f"experiment input changed: {verified}")
        write_metrics(metrics_path, sorted(rows, key=lambda r: (r["seed"], r["iteration"])))
        from .analyze_fixed_prefix import complete_analysis
        complete_analysis(output, identity, rows, references, verified)
        log.info("EXPERIMENT COMPLETE seeds=%d rounds=%d verification=%s", len(seeds), rounds, verified)


def positive_number(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--seed-count", type=positive_number, default=20)
    parser.add_argument("--iterations", type=positive_number, help="override original Block 11 rounds for a smoke run")
    parser.add_argument("--max-windows", type=positive_number, help="limit each split only for a smoke run")
    parser.add_argument("--stop-after", type=positive_number, help="stop after this many newly saved rows")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--background", action="store_true")
    args = parser.parse_args()
    args.output_dir, args.source_dir = args.output_dir.resolve(), args.source_dir.resolve()
    if args.output_dir.is_relative_to(args.source_dir) or args.source_dir.is_relative_to(args.output_dir):
        parser.error("output must be separate from the source training directory")
    if not (args.source_dir / "model.pt").is_file():
        parser.error("source directory must contain model.pt")
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    print(f"Log: {output / 'experiment.log'}\nMetrics: {output / 'metrics.csv'}", flush=True)
    os.environ.setdefault("MPLCONFIGDIR", str(output / ".matplotlib"))
    if args.background:
        command = [sys.executable, "-u", "-m", "experiments.fixed_prefix_multi_init",
                   *(arg for arg in sys.argv[1:] if arg != "--background")]
        with (output / "launcher.log").open("ab", buffering=0) as log_stream:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log_stream,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        atomic_text(output / "job.json", json_record({"pid": process.pid, "command": command}))
        print(f"PID: {process.pid}", flush=True)
        return
    logging.basicConfig(filename=output / "experiment.log", level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    run(args)


if __name__ == "__main__":
    main()
