"""Collect per-module residual measurements from a completed training checkpoint."""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
from copy import deepcopy
from pathlib import Path

import torch

from residual_transformer.cache import StateCache
from residual_transformer.checkpoint import load_checkpoint
from residual_transformer.config import resolve_device
from residual_transformer.data import load_data
from residual_transformer.fit import module_objective
from residual_transformer.model import Attention, squared_relu, stages
from residual_transformer.solvers.least_squares import ridge
from .local_solver_convergence import atomic_text, sha256

log = logging.getLogger(__name__)
FOCUS_BLOCKS = (10, 15, 20, 30)


def output_projection(layer):
    return layer.wo if isinstance(layer, Attention) else layer.w2


def recover_projection(layer, cache, penalty):
    """Repeat the final ridge solve with the saved feature weights and frozen prefix."""
    candidate = deepcopy(layer)
    if isinstance(candidate, Attention):
        features = candidate.context
    else:
        def features(z):
            return squared_relu(candidate.normalized(z) @ candidate.w1)

    projection = output_projection(candidate)
    projection.copy_(ridge(((features(z), r) for z, r in cache.fit_batches()), penalty).reshape_as(projection))
    return candidate


def measure(layer, cache, embedding, alpha, candidate=None):
    """Advance the saved model only; measure the rejected candidate alongside it."""
    batches = []
    raw_stats_train_style = embedding.new_zeros(3)
    candidate_sse_train_style = embedding.new_zeros(())
    for hidden, target, ids in cache.batches():
        z = hidden.to(cache.device)
        target, ids = target.to(cache.device), ids.to(cache.device)
        residual = target - z
        saved_update = layer(z)
        saved_hidden = z + saved_update
        if candidate is None:
            raw_update = saved_update if alpha in (0.0, 1.0) else saved_update / alpha
            attempted_hidden = saved_hidden
        else:
            raw_update, attempted_hidden = candidate[0](z), z + candidate[1](z)
        predicted = (saved_hidden @ embedding.T).argmax(-1)
        attempted_predicted = predicted if candidate is None else (attempted_hidden @ embedding.T).argmax(-1)
        inner, before, output = (residual * raw_update).sum(), residual.square().sum(), raw_update.square().sum()
        after = (target - saved_hidden).square().sum()
        attempt_after = after if candidate is None else (target - attempted_hidden).square().sum()
        batches.append(torch.stack((inner, before, output, after, attempt_after,
                                    (predicted == ids).sum(), (attempted_predicted == ids).sum())))
        raw_stats_train_style.add_(torch.stack((inner, output, before)))
        candidate_sse_train_style.add_(attempt_after)
        hidden.copy_(saved_hidden)
    dot, before, output, after, attempt_after, correct, attempt_correct = (
        torch.stack(batches).cpu().double().sum(dim=0).tolist()
    )
    raw_dot, raw_output, raw_before = raw_stats_train_style.tolist()
    n, width = cache.tokens, embedding.shape[-1]
    has_direction = output > 0
    return {
        "tokens": n,
        "sse_before": before, "sse_after": after,
        "mse_per_token_before": before / n, "mse_per_token_after": after / n,
        "mse_per_scalar_before": before / (n * width), "mse_per_scalar_after": after / (n * width),
        "c": dot / math.sqrt(before * output) if before > 0 and has_direction else None,
        "alpha_star": dot / output if has_direction else None,
        "rho": (before - after) / before if before > 0 else None,
        "accuracy": correct / n,
        "raw_residual_dot": dot,
        "raw_output_sse": output,
        "candidate_mse_per_scalar_after": attempt_after / (n * width),
        "candidate_rho": (before - attempt_after) / before if before > 0 else None,
        "candidate_accuracy": attempt_correct / n,
        "alpha_star_training_accumulation": raw_dot / raw_output if raw_output > 1e-20 else None,
        "candidate_sse_training_accumulation": candidate_sse_train_style.item(),
        "residual_sse_training_accumulation": raw_before,
    }


def write_csv(path, rows, columns):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def collect(checkpoint: Path, output: Path, data_dir: Path, device_name: str):
    source_hash = sha256(checkpoint)
    model, tokenizer, payload = load_checkpoint(checkpoint)
    cfg = model.config
    if len(model.layers) != len(list(stages(cfg))):
        raise ValueError("expected a completed model checkpoint")
    device = resolve_device(device_name)
    torch.set_num_threads(cfg.cpu_threads)
    data = load_data(cfg, data_dir)
    if data.tokenizer != tokenizer or data.fingerprint != payload["dataset_sha256"]:
        raise ValueError("corpus or tokenizer does not match the checkpoint")
    if payload.get("split_fingerprint") not in (None, data.split_fingerprint):
        raise ValueError("split fingerprint mismatch")
    train = StateCache(data.x_train, data.y_train, model.embedding, cfg.micro_batch_size,
                       device, device, data.train_tail)
    val = StateCache(data.x_val, data.y_val, model.embedding, cfg.micro_batch_size,
                     device, device, data.val_tail)
    embedding = model.embedding.to(device)
    log.info("Read-only replay on %s, train=%d validation=%d", device, train.tokens, val.tokens)
    rows, recoveries = [], []
    history = payload["history"]
    with (output / "stages.jsonl").open("x") as stream:
        for i, (layer, stage) in enumerate(zip(model.layers, history[1:], strict=True), 1):
            layer.to(device)
            accepted = stage["module_accepted"]
            applied = stage["optimal_alpha"]
            alpha_raw = stage["optimal_alpha_unclipped"]
            attempted = min(1.0, max(0.0, alpha_raw))
            recovery, candidates = None, None
            if not accepted:
                if output_projection(layer).count_nonzero().item():
                    raise ValueError(f"rejected stage has a nonzero saved projection: {stage['stage_name']}")
                raw = recover_projection(layer, train, cfg.ridge_lambda)
                objective = module_objective(raw, train.fit_batches, train.tokens, cfg.ridge_lambda)
                scaled = deepcopy(raw)
                output_projection(scaled).mul_(attempted)
                candidates = (raw, scaled)
                recovery = {"stage": stage["stage_name"], "logged_solver_objective": stage["solver_objective_after"],
                            "recovered_solver_objective": objective, "logged_alpha_train_star": alpha_raw}
            row = {"stage": stage["stage_name"], "block": stage["block_index"], "module": stage["module_type"],
                   "accepted": accepted, "alternating_iterations": stage.get("alternating_iterations", cfg.iterations_for(stage["stage_name"])),
                   "alpha_train_star_logged": alpha_raw, "alpha_attempted": attempted,
                   "alpha_applied": applied, "direction_source": "saved_projection" if accepted else "recovered_final_ridge"}
            for split, split_name, cache in (("train", "train", train), ("val", "validation", val)):
                measured = measure(layer, cache, embedding, applied, candidates)
                for when, expected in (("before", history[i - 1]), ("after", stage)):
                    logged = expected[f"{split_name}_embedding_mse"]
                    if not math.isclose(measured[f"mse_per_token_{when}"], logged, rel_tol=0, abs_tol=2e-4):
                        raise ValueError(f"{split} {when} MSE replay mismatch: {row['stage']}")
                    row[f"{split}_mse_per_token_{when}_logged"] = logged
                logged_accuracy = stage[f"{split_name}_next_token_accuracy"]
                if abs(measured["accuracy"] - logged_accuracy) > 1.01 / cache.tokens:
                    raise ValueError(f"{split} accuracy replay mismatch: {row['stage']}")
                row[f"{split}_accuracy_logged"] = logged_accuracy
                if split == "train" and recovery is not None:
                    recovery.update(replayed_alpha_train_star=measured["alpha_star_training_accumulation"],
                                    original_acceptance_check_sse_before=measured["residual_sse_training_accumulation"],
                                    original_acceptance_check_sse_candidate=measured["candidate_sse_training_accumulation"])
                row.update({f"{split}_{key}": value for key, value in measured.items()
                            if not key.endswith("training_accumulation")})
            if recovery is not None:
                raw_alpha = recovery["replayed_alpha_train_star"]
                recovery["matches_logged_alpha"] = raw_alpha is not None and math.isclose(raw_alpha, alpha_raw, rel_tol=2e-4)
                recovery["matches_logged_objective"] = math.isclose(objective, stage["solver_objective_after"], rel_tol=0, abs_tol=2e-6)
                recovery["matches_logged_rejection"] = (recovery["original_acceptance_check_sse_candidate"] >=
                                                         recovery["original_acceptance_check_sse_before"])
                recoveries.append(recovery)
                if not all(recovery[k] for k in ("matches_logged_alpha", "matches_logged_objective", "matches_logged_rejection")):
                    row["direction_source"] = "unverified_recovered_final_ridge"
                    log.warning("Candidate reconstruction did not match all original diagnostics for %s", row["stage"])
            row["train_rho_logged"] = stage["residual_reduction_ratio"]
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            rows.append(row)
            layer.to("cpu")
            log.info("Collected %s accepted=%s source=%s", row["stage"], accepted, row["direction_source"])
    if sha256(checkpoint) != source_hash:
        raise RuntimeError("source checkpoint changed during replay")
    columns = list(rows[0])
    write_csv(output / "all_modules.csv", rows, columns)
    write_csv(output / "blocks_10_30.csv", [r for r in rows if (r["block"] or 0) >= 10], columns)
    write_csv(output / "focus_blocks.csv", [r for r in rows if r["block"] in FOCUS_BLOCKS], columns)
    atomic_text(output / "candidate_recovery.json", json.dumps(recoveries, indent=2, allow_nan=False) + "\n")
    atomic_text(output / "collection.json", json.dumps({"source_checkpoint": str(checkpoint),
        "source_sha256": source_hash, "dataset_sha256": data.fingerprint, "split_fingerprint": data.split_fingerprint,
        "device": str(device), "train_tokens": train.tokens, "validation_tokens": val.tokens,
        "modules": len(rows), "reconstructed_candidates": len(recoveries), "config": payload["config"]}, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    print(f"Collection log: {output / 'collection.log'}\nStage data: {output / 'stages.jsonl'}", flush=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        filename=output / "collection.log")
    collect(args.checkpoint.resolve(), output, args.data_dir, args.device)
    print(f"Collected data: {output / 'all_modules.csv'}", flush=True)


if __name__ == "__main__":
    main()
