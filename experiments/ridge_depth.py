"""Run the serial, shared-prefix Ridge depth experiment on the original model."""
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
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter, time

import torch
import yaml

from residual_transformer.checkpoint import load_checkpoint
from residual_transformer.config import resolve_device
from residual_transformer.data import load_data
from residual_transformer.fit import commit_residual, fit_attention, fit_mlp, optimal_alpha
from residual_transformer.model import Attention, fixed_embedding, squared_relu, stages
from residual_transformer.train import json_record, run_lock

from .attention_diagnostics import attention_stats
from .collect_layer_residuals import measure, output_projection, recover_projection
from .fixed_prefix_multi_init import DEFAULT_SOURCE, copy_hidden
from .local_solver_convergence import atomic_save, atomic_text, extract_prefix, sha256, synchronize, tensor_digest

OUTPUT = Path("runs/ridge-depth-scaling/experiment-04-20261224")
RIDGES = {"A": {"attention": 1e-3, "mlp": 1e-3}, "B": {"attention": 1e-5, "mlp": 1e-3},
          "C": {"attention": 1e-5, "mlp": 1e-5}, "D": {"attention": 0.0, "mlp": 1e-3}}
SPLITS = ("train", "val")
DIAGNOSTIC_ROUNDS = (1, 2, 5, 10, 20, 30, 40, 50)
THRESHOLD = 1e-7
MSE_TOLERANCE = 4e-6
log = logging.getLogger(__name__)


def write_json(path, data):
    atomic_text(path, json_record(data))


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fields)
    if fields:
        writer.writeheader()
        writer.writerows(rows)
    atomic_text(path, stream.getvalue())


def read_pt(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def weights(module):
    return {key: value.cpu() for key, value in module.state_dict().items()}


def digest(module):
    return tensor_digest(module.state_dict().values())


def ratio(numerator, denominator):
    return numerator / denominator if denominator > 0 else None


def round_solver_fields(gn=None, wv=None, kind="attention"):
    if gn is None:
        return {"cg_iterations": 0, "gn_accepted": None, "gn_rejected": None,
                "numerical_events": 0}
    attempts = gn["attempts"]
    systems = [(("qk" if kind == "attention" else "w1"), attempts[-1])]
    if wv is not None:
        systems.append(("wv", wv))
    all_cg = attempts + ([wv] if wv is not None else [])
    anomalies = [report["status"] for report in all_cg
                 if report["status"] not in ("converged", "iteration_limit")]
    result = {"cg_iterations": sum(a["iterations"] for a in all_cg),
              "gn_accepted": gn["accepted"], "gn_rejected": not gn["accepted"],
              "gn_damping": attempts[-1]["damping"], "gn_attempts": json_record(gn).strip(),
              "numerical_events": len(anomalies), "numerical_statuses": ",".join(anomalies)}
    for name, entry in systems:
        result.update({f"{name}_cg_{key}": entry[key]
                       for key in ("iterations", "relative_residual", "status")})
        result[f"{name}_cg_converged"] = entry["status"] == "converged"
    return result


def direction(r, output):
    return torch.stack(((r * output).sum(), output.square().sum(), r.square().sum()))


def direction_fields(dot, norm, before):
    c = ratio(dot, math.sqrt(before * norm))
    return {"c": c, "alpha_star": ratio(dot, norm), "rho_optimal": c * c if c is not None else None,
            "output_ratio": math.sqrt(norm / before) if before > 0 else None}


def candidate_stats(module, cache, embedding, *, alpha=None):
    """Use the production float32 decision and double-accumulated reporting."""
    selecting = alpha is None
    raw_total = embedding.new_zeros(3)
    raw, trial = [], []
    trial_total = embedding.new_zeros(())
    if selecting:
        for z, r in cache.fit_batches():
            part = direction(r, module(z))
            raw_total.add_(part)
            raw.append(part)
        inner, norm, _ = raw_total.tolist()
        _, alpha = optimal_alpha(inner, norm)

    projection = output_projection(module)
    projection = projection.flatten(0, 1) if isinstance(module, Attention) else projection
    scaled = projection * alpha
    for hidden, target, ids in cache.batches():
        z, y, ids = hidden.to(cache.device), target.to(cache.device), ids.to(cache.device)
        features = (module.context(z) if isinstance(module, Attention)
                    else squared_relu(module.normalized(z) @ module.w1))
        if not selecting:
            raw.append(direction(y - z, features @ projection))
        candidate = z + features @ scaled
        error = (y - candidate).square().sum()
        trial_total.add_(error)
        correct = ((candidate @ embedding.T).argmax(-1) == ids).sum()
        trial.append(torch.stack((error, correct)))
    dot, norm, before = torch.stack(raw).cpu().double().sum(0).tolist()
    after, correct = torch.stack(trial).cpu().double().sum(0).tolist()
    if not all(map(math.isfinite, (dot, norm, before, after))):
        raise FloatingPointError("nonfinite raw direction or candidate metrics")
    return {**direction_fields(dot, norm, before), "before": before, "after": after,
            "accuracy": correct / cache.tokens, "candidate_rho": ratio(before - after, before)
            }, alpha, selecting and trial_total.item() < raw_total[-1].item()


def evaluate(module, caches, embedding, before, *, initialized=False):
    if initialized:
        return {"accepted": False, "alpha_attempted": 0.0, "alpha_applied": 0.0,
                **{f"{split}_{key}": value for split in SPLITS for key, value in {
                    "mse": before[f"{split}_mse"], "accuracy": before[f"{split}_accuracy"],
                    "rho": 0.0, "candidate_rho": 0.0 if before[f"{split}_mse"] > 0 else None,
                    "c": None, "alpha_star": None, "output_ratio": 0.0, "rho_optimal": None}.items()}}
    train, alpha, accepted = candidate_stats(module, caches[0], embedding)
    val, _, _ = candidate_stats(module, caches[1], embedding, alpha=alpha)
    result = {"alpha_attempted": alpha, "alpha_applied": alpha if accepted else 0.0, "accepted": accepted}
    for name, stats, cache in zip(SPLITS, (train, val), caches, strict=True):
        result.update({f"{name}_{key}": stats[key] for key in
                       ("c", "alpha_star", "candidate_rho", "output_ratio", "rho_optimal")})
        result[f"{name}_mse"] = ((stats["after"] if accepted else stats["before"])
                                 / (cache.tokens * embedding.shape[-1]))
        result[f"{name}_accuracy"] = stats["accuracy"] if accepted else before[f"{name}_accuracy"]
        result[f"{name}_rho"] = stats["candidate_rho"] if accepted else 0.0
    return result


def diagnostics(module, caches, embedding, before, identity, sample_indices, *, iteration, rounds):
    initialized = iteration == 0
    metrics = evaluate(module, caches, embedding, before, initialized=initialized)
    norms = {f"norm_{key}": torch.linalg.vector_norm(value).item() for key, value in module.named_buffers()}
    if not all(map(math.isfinite, norms.values())):
        raise FloatingPointError("nonfinite module weights")
    row = {**identity, "iteration": iteration, "measurement": "replay" if identity["group"] == "A" else "measured",
           **metrics, **norms}
    heads = []
    if isinstance(module, Attention) and iteration in (*DIAGNOSTIC_ROUNDS, rounds):
        sample = caches[0].z[sample_indices].to(embedding.device)
        heads = [{**identity, "iteration": iteration, **norms, **head} for head in attention_stats(module, sample)]
    return row, heads


def split_metrics(caches, embedding):
    result = {}
    for split, cache in zip(SPLITS, caches, strict=True):
        row = cache.metrics(embedding)
        result.update({f"{split}_mse": row["embedding_mse_per_scalar"],
                       f"{split}_accuracy": row["next_token_accuracy"]})
    return result


def historical_diff(metrics, stage, caches, *, mse_multiplier=1):
    deltas = {}
    for split, original, cache in zip(SPLITS, ("train", "validation"), caches, strict=True):
        mse_delta = metrics[f"{split}_mse"] - stage[f"{original}_embedding_mse_per_scalar"]
        accuracy_delta = metrics[f"{split}_accuracy"] - stage[f"{original}_next_token_accuracy"]
        deltas.update({f"{split}_mse_error": mse_delta, f"{split}_accuracy_error": accuracy_delta,
                       f"{split}_accuracy_tokens_error": accuracy_delta * cache.tokens})
        if abs(mse_delta) > MSE_TOLERANCE * mse_multiplier or abs(accuracy_delta) > 1.01 / cache.tokens:
            raise RuntimeError(f"historical {stage['stage_name']} replay mismatch: {deltas}")
    return deltas


def snapshot(cache):
    def split(z, y, ids):
        z, y, ids = z.cpu(), y.cpu(), ids.cpu()
        return {"z": z, "y": y, "r": y - z, "ids": ids}

    return {"full": split(cache.z, cache.target, cache.ids),
            "tail": split(*cache.tail) if cache.tail is not None else None}


def snapshot_hash(saved):
    return {part: {key: tensor_digest([tensor]) for key, tensor in entry.items()}
            for part, entry in saved.items() if entry is not None}


def verify_source(args, model, tokenizer, payload, data, pipeline, start, end):
    cfg = model.config
    expected = {"hidden_dim": 64, "num_heads": 4, "mlp_dim": 256, "context_length": 64,
                "micro_batch_size": 64, "cg_max_iter": 20, "cg_relative_tolerance": 1e-4,
                "gn_damping": 0.01, "dtype": "float32", "ridge_lambda": 0.001, "device": "mps",
                "initial_mlp": True, "full_corpus": True, "num_transformer_blocks": 30}
    if any(getattr(cfg, key) != value for key, value in expected.items()):
        raise ValueError("unexpected historical training configuration")
    if (tokenizer != data.tokenizer or payload["dataset_sha256"] != data.fingerprint
            or payload["split_fingerprint"] != data.split_fingerprint
            or data.train_tokens != 1003853 or data.val_tokens != 55769
            or data.x_test is not None or not torch.equal(model.embedding, fixed_embedding(
                tokenizer.size, cfg.hidden_dim, cfg.seed))):
        raise ValueError("historical tokenizer, corpus, split, or embedding mismatch")

    checkpoints = [args.source_dir / "checkpoints" / f"module_{position:03d}.pt"
                   for position in sorted({start, end, len(pipeline)})]
    for path in checkpoints:
        cp = read_pt(path)
        count = cp["completed"]
        expected_weights = {key: value for key, value in payload["weights"].items()
                            if key == "embedding" or int(key.split(".")[1]) < count}
        if (cp["config"] != payload["config"] or cp["characters"] != payload["characters"]
                or cp["split_fingerprint"] != payload["split_fingerprint"]
                or cp["dataset_sha256"] != payload["dataset_sha256"]
                or cp["weights"].keys() != expected_weights.keys()
                or not all(torch.equal(value, cp["weights"][key]) for key, value in expected_weights.items())):
            raise ValueError(f"historical source checkpoint differs from model.pt: {path}")
    for index, (stage, block, kind) in enumerate(pipeline[start:], start):
        rounds = 49 if kind == "mlp" and block >= 23 else 50
        if (cfg.iterations_for(stage) != rounds or payload["history"][index + 1]["stage_name"] != stage
                or payload["history"][index + 1]["alternating_iterations"] != rounds):
            raise ValueError(f"historical schedule mismatch for {stage}")
    return {path.name: sha256(path) for path in [args.source_dir / "model.pt", *checkpoints]}


def module_total(rows, key):
    return sum(row.get(key) or 0 for row in rows)


def frozen_metrics(module, caches, embedding, history, cfg, identity, sample_indices):
    alpha = history["optimal_alpha"]
    attempted = optimal_alpha(history["optimal_alpha_unclipped"], 1.0)[1]
    candidate = None
    raw = deepcopy(module)
    if history["module_accepted"]:
        output_projection(raw).div_(alpha)
    else:
        raw = recover_projection(module, caches[0], cfg.ridge_lambda)
        scaled = deepcopy(raw)
        output_projection(scaled).mul_(attempted)
        candidate = (raw, scaled)
    row = {**identity, "iteration": history["alternating_iterations"], "measurement": "saved_final",
           "alpha_attempted": attempted, "alpha_applied": alpha, "accepted": history["module_accepted"],
           **{f"norm_{key}": torch.linalg.vector_norm(value).item() for key, value in raw.named_buffers()}}
    heads = []
    if isinstance(raw, Attention):
        sample = caches[0].z[sample_indices].to(embedding.device)
        heads = [{**row, **head} for head in attention_stats(raw, sample)]
    for name, cache in zip(SPLITS, caches, strict=True):
        data = measure(module, cache, embedding, alpha, candidate)
        row.update({f"{name}_mse": data["mse_per_scalar_after"], f"{name}_accuracy": data["accuracy"],
                    f"{name}_rho": data["rho"] if row["accepted"] else 0.0,
                    f"{name}_candidate_rho": data["candidate_rho"],
                    **{f"{name}_{key}": value for key, value in direction_fields(
                        data["raw_residual_dot"], data["raw_output_sse"], data["sse_before"]).items()}})
    return row, heads


def checkpoint_path(directory, index):
    return directory / "checkpoints" / f"module_{index:03d}.pt"


def plain_stage(row, name, rounds, solver_seconds):
    return {"stage_name": name, "block_index": row["block_index"], "module_type": row["module_type"],
            "alternating_iterations": rounds, "module_accepted": row["accepted"],
            "optimal_alpha": row["alpha_applied"], "optimal_alpha_unclipped": row["train_alpha_star"],
            "residual_reduction_ratio": row["train_rho"], "elapsed_seconds": solver_seconds,
            "train_embedding_mse_per_scalar": row["train_mse"], "train_next_token_accuracy": row["train_accuracy"],
            "validation_embedding_mse_per_scalar": row["val_mse"],
            "validation_next_token_accuracy": row["val_accuracy"]}


def checkpoint_link(source, target):
    temporary = target.with_suffix(".link.tmp")
    temporary.unlink(missing_ok=True)
    os.link(source, temporary)
    temporary.replace(target)


class StopSmoke(Exception):
    pass


class Study:
    def __init__(self, args, source, tokenizer, payload, cfg, caches, manifest, initial, verification):
        self.args = args
        self.output = args.output_dir
        self.source = source
        self.tokenizer = tokenizer
        self.payload = payload
        self.cfg = cfg
        self.caches = caches
        self.embedding = source.embedding.to(caches[0].device)
        self.manifest = manifest
        self.initial = initial
        self.verification = verification
        self.pipeline = list(stages(source.config))
        self.start = manifest["prefix_modules"]
        self.end = manifest["end_modules"]
        self.sample_indices = manifest["sample_indices"]
        self.new_rounds = 0
        self.observed = {}
        self.finished_rounds = {}

    def group_dir(self, group):
        return self.output / f"group_{group}"

    def group_config(self, identity):
        return replace(self.cfg, ridge_lambda=identity["ridge"], alternating_iterations=1)

    def record_progress(self, group, name, iteration, rounds, row):
        key = (group, row["module_type"])
        saved = self.observed.setdefault(key, {})
        finished = self.finished_rounds.setdefault(group, {})
        saved[(name, iteration)] = row["solver_seconds"] + row["diagnostic_seconds"]
        finished[name] = iteration
        remaining = 0.0
        by_group = {}
        for label in "ABCD":
            budget = 0.0
            for index, (stage, _, kind) in enumerate(self.pipeline[self.start:self.end], self.start):
                if (label == "A" and index != self.start) or (label == "C" and index == self.start):
                    continue
                if (self.group_dir(label) / "failure.json").exists():
                    continue
                samples = list(self.observed.get((label, kind), {}).values())
                history = self.payload["history"][index + 1]
                estimate = (sum(samples) / len(samples) if samples else
                            history["elapsed_seconds"] / history["alternating_iterations"] * 1.35)
                pending = self.rounds(stage) - self.finished_rounds.get(label, {}).get(stage, 0)
                if checkpoint_path(self.group_dir(label), index + 1).exists():
                    pending = 0
                budget += max(0, pending) * estimate
            remaining += budget
            by_group[label] = budget
        write_json(self.output / "progress.json", {"phase": "fit", "group": group, "stage": name,
                   "completed_round": iteration, "stage_rounds": rounds,
                   "current_solver_seconds": row["solver_seconds"],
                   "current_diagnostic_seconds": row["diagnostic_seconds"],
                   "remaining_seconds_estimate": remaining, "remaining_seconds_by_group": by_group,
                   "estimate_method": "mean measured round wall time by group/type, historical time × 1.35 until measured",
                   "observations_by_group_and_type": {"/".join(k): len(v) for k, v in self.observed.items()}})

    def rounds(self, name):
        return 2 if self.args.smoke_windows else self.cfg.iterations_for(name)

    def fit_stage(self, directory, index, module, caches, before, identity, rounds):
        name = self.pipeline[index][0]
        device = self.embedding.device
        path = directory / "round.pt"
        tag = {**identity, "stage": name, "init_sha256": self.manifest["modules"][name]["sha256"],
               "rounds": rounds, "gn_initial_damping": self.cfg.gn_damping}
        rows, heads = [], []
        if path.exists():
            last = read_pt(path)
            if last["tag"] != tag:
                raise ValueError(f"incompatible round checkpoint: {path}")
            module.load_state_dict(last["weights"])
            torch.set_rng_state(last["rng"])
            rows, heads = last["metrics"], last["diagnostics"]
            log.info("%s %s restored round %d/%d", identity["group"], name, len(rows) - 1, rounds)
            if len(rows) > 1:
                self.record_progress(identity["group"], name, len(rows) - 1, rounds, rows[-1])
        cfg = self.group_config(identity)
        for iteration in range(len(rows), rounds + 1):
            label = f"{identity['group']} {name} round {iteration}/{rounds}"
            try:
                start = perf_counter()
                gn = wv = None
                if iteration:
                    train = caches[0]
                    if isinstance(module, Attention):
                        reports, wv_reports = fit_attention(module, train.fit_batches, train.tokens, cfg, label)
                        gn, wv = reports[0], asdict(wv_reports[0])
                    else:
                        gn, = fit_mlp(module, train.fit_batches, train.tokens, cfg, label)
                synchronize(device)
                solver = perf_counter() - start if iteration else 0.0
                start = perf_counter()
                row, sampled = diagnostics(module, caches, self.embedding, before, identity, self.sample_indices,
                                           iteration=iteration, rounds=rounds)
                rows.append({**row, **round_solver_fields(gn, wv, identity["module_type"]),
                             "solver_seconds": solver, "diagnostic_seconds": perf_counter() - start})
                heads.extend(sampled)
            except (FloatingPointError, torch.linalg.LinAlgError) as error:
                atomic_save(directory / "failed_round.pt", {"tag": tag, "iteration": iteration,
                            "weights": weights(module), "rng": torch.get_rng_state()})
                error.add_note(label)
                raise
            atomic_save(path, {"weights": weights(module), "tag": tag, "rng": torch.get_rng_state(),
                               "metrics": rows, "diagnostics": heads})
            atomic_text(directory / "rounds.jsonl", "".join(map(json_record, rows)))
            log.info("%s accepted=%s train_mse=%.9f val_mse=%.9f train_rho=%s val_rho=%s solve=%.2fs diagnostics=%.2fs",
                     label, row["accepted"], row["train_mse"], row["val_mse"], row["train_rho"],
                     row["val_rho"], solver, rows[-1]["diagnostic_seconds"])
            if iteration:
                self.record_progress(identity["group"], name, iteration, rounds, rows[-1])
                self.new_rounds += 1
                if self.new_rounds == self.args.stop_after:
                    raise StopSmoke
        return rows, heads

    def record(self, directory, model, history, index, records):
        path = checkpoint_path(directory, index + 1)
        atomic_save(path, {"version": 1, "weights": model.state_dict(), "completed": len(model.layers),
                           "config": asdict(self.cfg), "characters": self.tokenizer.chars,
                           "dataset_sha256": self.payload["dataset_sha256"],
                           "split_fingerprint": self.payload["split_fingerprint"], "history": history,
                           "records": records})
        write_json(directory / "records" / f"{index + 1:03d}.json", records)
        (directory / "round.pt").unlink(missing_ok=True)
        checkpoint_link(path, directory / "checkpoint.pt")
        if index + 1 == self.end:
            checkpoint_link(path, directory / "model.pt")

    def baseline(self, directory, index, caches, module, before, identity):
        history = self.payload["history"][index + 1]
        device = self.embedding.device
        original = deepcopy(self.source.layers[index]).to(device)
        rows, heads = [], []
        rounds = history["alternating_iterations"]
        if index == self.start:
            rows, heads = self.fit_stage(directory, index, module, caches, before, identity,
                                         self.rounds(history["stage_name"]))
            if not self.args.smoke_windows:
                checked = deepcopy(module)
                step = commit_residual(checked, caches[0])
                left = weights(checked)
                right = weights(original)
                differences = {key: (value - right[key]).abs().max().item() for key, value in left.items()}
                details = historical_diff(rows[-1], history, caches)
                details.update({"max_weight_abs_errors": differences, "commit_alpha": step["optimal_alpha"],
                                "history_alpha": history["optimal_alpha"], "commit_accepted": step["module_accepted"],
                                "history_accepted": history["module_accepted"], "sha256_exact": digest(checked) == digest(original),
                                "gn_acceptance_mismatches": sum(
                                    row["gn_accepted"] != old["accepted"]
                                    for row, old in zip(rows[1:], history["gn_details"], strict=True))})
                self.verification["block_11_attention_replay"] = details
                write_json(self.output / "verification.json", self.verification)
                if (max(differences.values()) > 5e-4 or abs(step["optimal_alpha"] - history["optimal_alpha"]) > 1e-5
                        or step["module_accepted"] != history["module_accepted"]):
                    raise RuntimeError(f"A Block 11 solver replay differs: {details}")

        start = perf_counter()
        final, saved_heads = frozen_metrics(original, caches, self.embedding, history, self.cfg, identity,
                                            self.sample_indices)
        diagnostic_seconds = perf_counter() - start + module_total(rows, "diagnostic_seconds")
        if not self.args.smoke_windows:
            self.verification["historical_module_errors"][history["stage_name"]] = historical_diff(final, history, caches)
            write_json(self.output / "verification.json", self.verification)
        if not rows:
            init, _ = diagnostics(module, caches, self.embedding, before, identity, self.sample_indices,
                                  iteration=0, rounds=rounds)
            rows = [{**init, **round_solver_fields(), "solver_seconds": 0.0, "diagnostic_seconds": None}]
        by_round = {row["iteration"]: row for row in rows}
        for iteration, gn in enumerate(history["gn_details"], 1):
            wv = history["wv_cg_details"][iteration - 1] if history["wv_cg_details"] else None
            by_round.setdefault(iteration, {**identity, "iteration": iteration, "measurement": "unavailable"})
            if by_round[iteration]["measurement"] != "replay":
                by_round[iteration].update(round_solver_fields(gn, wv, identity["module_type"]))
        if not heads:
            heads = saved_heads
        final = {**by_round[rounds], **final}
        by_round[rounds] = final
        return original, [by_round[i] for i in sorted(by_round)], heads, final, history, {
            "solver_seconds": history["elapsed_seconds"], "diagnostic_seconds": diagnostic_seconds,
            "reference_replay_seconds": module_total(rows, "solver_seconds"),
            "actual_solver_seconds": module_total(rows, "solver_seconds"),
            "actual_diagnostic_seconds": diagnostic_seconds,
            "timing_source": "historical_stage_elapsed_includes_final_commit"}

    def trained(self, directory, group, index, caches, module, before, identity, rounds):
        shared = self.output / "shared_block_11_attention.pt"
        shared_input = {"prefix": self.manifest["prefix"], "init_sha256": digest(module),
                        "rounds": rounds, "solver_config": asdict(self.group_config(identity))}
        reused = group == "C" and index == self.start
        if reused:
            reused = checkpoint_path(self.group_dir("B"), index + 1).exists()
        extra_seconds = 0.0
        if reused:
            saved = read_pt(shared)
            if saved["input"] != shared_input:
                raise RuntimeError("B/C Block 11 inputs, initialization or solver config differ")
            module.load_state_dict(saved["raw_weights"])
            started = perf_counter()
            metrics = evaluate(module, caches, self.embedding, before)
            errors = {key: metrics[key] - saved["metrics"][-1][key]
                      for key, value in metrics.items() if value is not None and not isinstance(value, bool)}
            if max(map(abs, errors.values()), default=0.0) > 1e-10 or metrics["accepted"] != saved["metrics"][-1]["accepted"]:
                raise RuntimeError(f"B/C Block 11 shared Attention evaluation differs: {errors}")
            rows = [{**r, "group": group, "measurement": "reused_B"} for r in saved["metrics"]]
            heads = [{**r, "group": group} for r in saved["diagnostics"]]
            extra_seconds = perf_counter() - started
        else:
            rows, heads = self.fit_stage(directory, index, module, caches, before, identity, rounds)
        if group == "B" and index == self.start:
            saved = {"input": shared_input, "raw_weights": {k: v.clone() for k, v in weights(module).items()},
                     "metrics": rows, "diagnostics": heads}

        start = perf_counter()
        final = rows[-1]
        step = commit_residual(module, caches[0])
        if (step["module_accepted"] != final["accepted"] or step["optimal_alpha"] != final["alpha_applied"]):
            raise RuntimeError(f"{identity} diagnostic disagrees with production residual commit")
        for cache in caches:
            cache.apply(module)
        synchronize(self.embedding.device)
        extra_seconds += perf_counter() - start
        if index == self.start and (reused or group == "B"):
            committed_sha = digest(module)
            if reused:
                if saved["committed_sha256"] != committed_sha:
                    raise RuntimeError("B/C Block 11 committed Attention weights differ")
                self.verification["BC_shared_attention"] = {"committed_sha256": committed_sha,
                                                             "metric_errors": errors}
                write_json(self.output / "verification.json", self.verification)
            else:
                atomic_save(shared, {**saved, "committed_sha256": committed_sha})
        solver_seconds = module_total(rows, "solver_seconds")
        diagnostic_seconds = module_total(rows, "diagnostic_seconds")
        elapsed = {"solver_seconds": solver_seconds, "diagnostic_seconds": diagnostic_seconds,
                   "actual_solver_seconds": 0.0 if reused else solver_seconds,
                   "actual_diagnostic_seconds": extra_seconds + (0.0 if reused else diagnostic_seconds),
                   "timing_source": "B_reused" if reused else "measured"}
        return module, rows, heads, final, plain_stage(final, self.pipeline[index][0], rounds, solver_seconds), elapsed

    def group(self, group):
        directory = self.group_dir(group)
        (directory / "checkpoints").mkdir(exist_ok=True)
        (directory / "records").mkdir(exist_ok=True)
        clock_path = directory / "timing.json"
        clock = json.loads(clock_path.read_text()) if clock_path.exists() else {"started_unix": time()}
        write_json(clock_path, clock)
        if (directory / "failure.json").exists():
            log.warning("Group %s previous numerical failure retained", group)
            return
        paths = sorted((directory / "checkpoints").glob("module_*.pt"))
        if paths:
            model, _, payload = load_checkpoint(paths[-1])
            head = paths[-1]
            if payload["records"]["module"]["group"] != group:
                raise ValueError(f"checkpoint group differs in {head}")
            latest = directory / "records" / f"{len(model.layers):03d}.json"
            write_json(latest, payload["records"])
            checkpoint_link(head, directory / "checkpoint.pt")
            # The completed module is authoritative if interrupted during export.
            active = directory / "round.pt"
            if active.exists() and read_pt(active)["tag"]["stage"] == self.pipeline[len(model.layers) - 1][0]:
                active.unlink()
            if len(model.layers) == self.end:
                checkpoint_link(head, directory / "model.pt")
                if "wall_seconds" not in clock:
                    write_json(clock_path, {**clock, "wall_seconds": time() - clock["started_unix"]})
                return
            history = payload["history"]
            before = payload["records"]["module"]
        else:
            model = deepcopy(self.source)
            model.layers = model.layers[:self.start]
            history = list(self.payload["history"][:self.start + 1])
            before = self.verification["prefix_metrics"]
        if digest(model.layers[:self.start]) != self.manifest["prefix_weights_sha256"]:
            raise RuntimeError(f"Group {group} frozen weights differ")
        caches = tuple(copy_hidden(cache) for cache in self.caches)
        if not paths:
            for clone, reference in zip(caches, self.caches, strict=True):
                if not torch.equal(clone.z, reference.z):
                    raise RuntimeError(f"Group {group} Block 10 hidden states differ")
                if clone.tail is not None and not torch.equal(clone.tail[0], reference.tail[0]):
                    raise RuntimeError(f"Group {group} Block 10 tail differs")
            self.verification.setdefault("group_start_prefix", {})[group] = self.manifest["prefix"]
            write_json(self.output / "verification.json", self.verification)
        for layer in model.layers[self.start:]:
            layer.to(self.embedding.device)
            for cache in caches:
                cache.apply(layer)
            layer.to("cpu")

        for index in range(len(model.layers), self.end):
            started = perf_counter()
            name, block, kind = self.pipeline[index]
            identity = {"group": group, "block_index": block, "module_type": kind, "ridge": RIDGES[group][kind]}
            init = self.manifest["modules"][name]["sha256"]
            module = model.new_layer(index)
            module.load_state_dict(self.initial[name])
            if digest(module) != init:
                raise ValueError(f"initializer fingerprint differs for {name}")
            module.to(self.embedding.device)
            rounds = self.rounds(name)
            log.info("Group %s %s starting, Ridge=%g, initial_sha256=%s", group, name, identity["ridge"], init)
            try:
                if group == "A":
                    outcome = self.baseline(directory, index, caches, module, before, identity)
                else:
                    outcome = self.trained(directory, group, index, caches, module, before, identity, rounds)
            except (FloatingPointError, torch.linalg.LinAlgError) as error:
                if group == "A":
                    raise
                log.exception("Group %s numerical failure in %s", group, name)
                write_json(directory / "failure.json", {**identity, "stage": name, "error": str(error),
                           "details": getattr(error, "__notes__", []), "completed_modules": len(model.layers)})
                write_json(clock_path, {**clock, "wall_seconds": time() - clock["started_unix"]})
                return
            layer, rows, heads, final, stage, costs = outcome
            module_row = {**final, **costs, "initial_sha256": init, "final_sha256": digest(layer),
                          "wall_seconds": perf_counter() - started, "rounds": stage["alternating_iterations"],
                          **{f"total_{key}": module_total(rows, key) for key in
                             ("cg_iterations", "gn_accepted", "gn_rejected", "numerical_events")}}
            for split in SPLITS:
                module_row[f"{split}_mse_before"] = before[f"{split}_mse"]
                module_row[f"{split}_accuracy_before"] = before[f"{split}_accuracy"]
                module_row[f"{split}_delta_mse"] = before[f"{split}_mse"] - final[f"{split}_mse"]
            train_rho, val_rho = final["train_rho"], final["val_rho"]
            module_row["generalization_ratio"] = (val_rho / train_rho if train_rho is not None
                                                   and val_rho is not None and train_rho > THRESHOLD else None)
            historical_subset = group == "A" and self.args.smoke_windows is not None
            if not historical_subset and module_row["train_delta_mse"] < -MSE_TOLERANCE:
                raise RuntimeError(f"{identity} increased the training residual")
            model.layers.append(layer.to("cpu"))
            history.append(stage)
            self.record(directory, model, history, index, {"module": module_row, "metrics": rows, "heads": heads})
            before = final
            log.info("Group %s %s complete train_mse=%.9f val_mse=%.9f train_acc=%.8f val_acc=%.8f",
                     group, name, final["train_mse"], final["val_mse"],
                     final["train_accuracy"], final["val_accuracy"])
        if digest(model.layers[:self.start]) != self.manifest["prefix_weights_sha256"]:
            raise RuntimeError(f"Group {group} changed the frozen prefix")
        write_json(clock_path, {**clock, "wall_seconds": time() - clock["started_unix"]})


@torch.inference_mode()
def run(args):
    out = args.output_dir
    with run_lock(out):
        config_path = out / "experiment_config.yaml"
        if config_path.exists() and not args.resume:
            raise FileExistsError("experiment already initialized, pass --resume")
        if args.resume and not config_path.exists():
            log.info("Resuming before initial preflight checkpoint")
        source, tokenizer, payload = load_checkpoint(args.source_dir / "model.pt")
        cfg = replace(source.config, device=args.device)
        torch.set_num_threads(cfg.cpu_threads)
        device = resolve_device(cfg.device)
        if device.type != "mps" and args.smoke_windows is None:
            raise ValueError("the full reproduction requires the original MPS device")
        data = load_data(cfg, args.data_dir, include_test=False)
        pipeline = list(stages(source.config))
        start = next(i + 1 for i, (_, block, kind) in enumerate(pipeline) if (block, kind) == (10, "mlp"))
        end = start + 2 if args.smoke_windows else len(pipeline)
        hashes = verify_source(args, source, tokenizer, payload, data, pipeline, start, end)
        settings = {"source_dir": str(args.source_dir), "data_dir": str(args.data_dir),
                    "source_sha256": hashes, "corpus_sha256": data.fingerprint,
                    "split_sha256": data.split_fingerprint, "tokenizer_sha256": sha256(args.source_dir / "tokenizer.json"),
                    "embedding_sha256": tensor_digest([source.embedding]), "torch_version": str(torch.__version__),
                    "device": str(device), "original_config": asdict(source.config), "runtime_config": asdict(cfg),
                    "solver_ridges": RIDGES, "end_modules": end, "smoke_windows": args.smoke_windows,
                    "train_tokens": data.train_tokens, "val_tokens": data.val_tokens, "test_tokens_used": 0,
                    "gn_damping_reset_each_round": cfg.gn_damping, "generalization_ratio_min_train_rho": THRESHOLD,
                    "parallel_mps_groups": 1}
        saved_tokenizer = json.loads((args.source_dir / "tokenizer.json").read_text())
        if saved_tokenizer["characters"] != tokenizer.chars or saved_tokenizer["unk_id"] != 0:
            raise ValueError("tokenizer.json differs from checkpoint")
        if config_path.exists() and yaml.safe_load(config_path.read_text()) != settings:
            raise ValueError("experiment inputs or configuration changed across resume")
        atomic_text(config_path, yaml.safe_dump(settings, sort_keys=False))

        if args.smoke_windows:
            data = replace(data, x_train=data.x_train[:args.smoke_windows], y_train=data.y_train[:args.smoke_windows],
                           x_val=data.x_val[:args.smoke_windows], y_val=data.y_val[:args.smoke_windows],
                           train_tail=None, val_tail=None)
        prefix_path = out / "prefix.pt"
        write_json(out / "progress.json", {"phase": "preflight", "device": str(device)})
        caches = extract_prefix(source, data, 0 if prefix_path.exists() else start, cfg, device)
        if prefix_path.exists():
            saved = read_pt(prefix_path)
            for split, cache in zip(SPLITS, caches, strict=True):
                state = saved[split]
                cache.z.copy_(state["full"]["z"])
                if cache.tail is not None:
                    cache.tail[0].copy_(state["tail"]["z"])
                if snapshot_hash(snapshot(cache)) != snapshot_hash(state):
                    raise RuntimeError(f"{split} cached prefix, targets or residual do not match")
        else:
            saved = {split: snapshot(cache) for split, cache in zip(SPLITS, caches, strict=True)}
            atomic_save(prefix_path, saved)
        prefix_hashes = {key: snapshot_hash(value) for key, value in saved.items()}
        del saved
        embedding = source.embedding.to(device)
        metrics = split_metrics(caches, embedding)
        verify_path = out / "verification.json"
        verification = json.loads(verify_path.read_text()) if verify_path.exists() else {"historical_module_errors": {}}
        if not args.smoke_windows:
            verification["block_10_history_errors"] = historical_diff(metrics, payload["history"][start], caches)
            targets = {"train_mse": 0.623855, "val_mse": 0.675251, "val_accuracy": 0.455307}
            verification["block_10_rounded_reference_errors"] = {k: metrics[k] - v for k, v in targets.items()}
        verification.update({"prefix_metrics": metrics, "prefix": prefix_hashes, "source_sha256": hashes,
                             "train_tokens_used": caches[0].tokens, "val_tokens_used": caches[1].tokens,
                             "test_tokens_used": 0, "mse_comparison_tolerance": MSE_TOLERANCE,
                             "accuracy_comparison_tolerance_tokens": 1.01,
                             "ridge_subproblems": {"attention": ["WO normal equations", "WV CG", "QK GN"],
                                                   "mlp": ["W2 normal equations", "W1 GN"]},
                             "gn_initial_damping_by_group_and_type": {
                                 group: {kind: replace(cfg, ridge_lambda=ridge).gn_damping for kind, ridge in values.items()}
                                 for group, values in RIDGES.items()}})
        write_json(verify_path, verification)
        log.info("Preflight complete on %s with %d train / %d validation tokens and Block 10 metrics %s",
                 device, caches[0].tokens, caches[1].tokens, metrics)

        initial, modules = {}, {}
        for index, (name, _, _) in enumerate(pipeline[start:end], start):
            module = source.new_layer(index)
            initial[name] = weights(module)
            modules[name] = {"seed": cfg.seed + 1009 * (index + 1), "sha256": digest(module)}
        size = len(caches[0].z)
        sample_count = min(size, 32)
        manifest = {"init_method": "historical ResidualTransformer.new_layer, independent CPU generator per stage",
                    "prefix_modules": start, "end_modules": end, "prefix": prefix_hashes,
                    "prefix_weights_sha256": digest(source.layers[:start]),
                    "sample_indices": [i * size // sample_count for i in range(sample_count)], "modules": modules}
        initialization = out / "initialization.pt"
        manifest_path = out / "initialization_manifest.json"
        if initialization.exists():
            initial = read_pt(initialization)
            for name, item in modules.items():
                if tensor_digest(initial[name].values()) != item["sha256"]:
                    raise ValueError(f"persisted initial weights differ for {name}")
        else:
            atomic_save(initialization, initial)
        if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("prefix or initialization manifest changed across resume")
        write_json(manifest_path, manifest)
        study = Study(args, source, tokenizer, payload, cfg, caches, manifest, initial, verification)
        try:
            for group in RIDGES:
                directory = study.group_dir(group)
                directory.mkdir(exist_ok=True)
                handler = logging.FileHandler(directory / "train.log")
                handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
                logging.getLogger().addHandler(handler)
                try:
                    study.group(group)
                finally:
                    logging.getLogger().removeHandler(handler)
                    handler.close()
        except StopSmoke:
            log.info("Stopped after %d new rounds at a durable checkpoint", study.new_rounds)
            return

        write_json(out / "progress.json", {"phase": "analysis"})
        from .analyze_ridge_depth import analyze
        analyze(out)
        write_json(out / "progress.json", {"phase": "complete"})
        log.info("Experiment complete: %s", out / "analysis_zh.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--device", default="mps")
    parser.add_argument("--background", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-windows", type=int)
    parser.add_argument("--stop-after", type=int, help="stop at a durable checkpoint after this many new rounds")
    args = parser.parse_args()
    args.output_dir, args.source_dir, args.data_dir = (p.resolve() for p in
                                                        (args.output_dir, args.source_dir, args.data_dir))
    out = args.output_dir
    if any(out.is_relative_to(p) or p.is_relative_to(out) for p in (args.source_dir, args.data_dir)):
        parser.error("output must be separate from inputs")
    if args.smoke_windows is not None and (args.smoke_windows < 1 or out == OUTPUT.resolve()):
        parser.error("smoke runs require positive window counts and an independent output directory")
    if args.stop_after is not None and args.stop_after < 1:
        parser.error("--stop-after must be positive")
    out.mkdir(parents=True, exist_ok=True)
    print("\n".join(str(out / path) for path in ("experiment.log", "progress.json", "metrics.csv",
                   "module_metrics.csv", "block_metrics.csv", "attention_diagnostics.csv",
                   "degradation_events.csv", "analysis_zh.md")), flush=True)
    os.environ.setdefault("MPLCONFIGDIR", str(out / ".matplotlib"))
    if args.background:
        command = [sys.executable, "-u", "-m", "experiments.ridge_depth",
                   *(arg for arg in sys.argv[1:] if arg != "--background")]
        with (out / "launcher.log").open("ab", buffering=0) as stream:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        write_json(out / "job.json", {"pid": process.pid, "command": command, "cwd": str(Path.cwd())})
        print(f"PID {process.pid}", flush=True)
        return
    logging.basicConfig(filename=out / "experiment.log", level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    try:
        run(args)
    except Exception:
        log.exception("Experiment stopped")
        raise


if __name__ == "__main__":
    main()
