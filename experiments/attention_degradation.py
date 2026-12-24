"""Run the fixed-prefix Attention degradation diagnosis on MPS."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import os
import subprocess
import sys
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import torch
import yaml

from residual_transformer.checkpoint import load_checkpoint
from residual_transformer.config import Config, resolve_device
from residual_transformer.data import load_data
from residual_transformer.fit import fit_attention
from residual_transformer.model import Attention
from residual_transformer.train import json_record, run_lock

from .attention_diagnostics import RoundTrace, WEIGHTS, attention_stats
from .fixed_prefix_multi_init import (
    DEFAULT_OUTPUT as ORIGINAL, FixedSplit, cg_fields, evaluate, positive_number, write_metrics,
)
from .local_solver_convergence import atomic_save, atomic_text, extract_prefix, sha256, synchronize, tensor_digest

OUTPUT = Path("runs/attention-degradation-diagnosis/experiment-03-20261224")
SEEDS = (2026122416, 2026122407, 2026122408, 2026122420, 2026122415, 2026122419)
RIDGES = {"A": 0.001, "B": 0.0001, "C": 0.00001, "D": 0.0}
REPLAY_ROUNDS = (2, 5, 10, 20, 50)
CSV_FILES = {"metrics": "metrics.csv", "substeps": "substep_metrics.csv",
             "attention": "attention_diagnostics.csv", "curvature": "curvature_diagnostics.csv"}
OBJECTIVES = Path(__file__).with_name("attention_solver_objectives.md")
log = logging.getLogger(__name__)


class ReplayMismatch(RuntimeError):
    pass


class ExperimentConfig(Config):
    def __post_init__(self):
        if self.ridge_lambda == 0:
            # Validate all the other fields using the normal training configuration.
            Config(**{**asdict(self), "ridge_lambda": RIDGES["A"]})
        else:
            super().__post_init__()


def state_dict(module):
    return {name: tensor.cpu().clone() for name, tensor in module.state_dict().items()}


def reproducibility_inputs(original_dir, original, device, data_dir, max_windows):
    source = Path(original["source_dir"]) / "model.pt"
    if sha256(source) != original["source_files_sha256"]["model.pt"]:
        raise ValueError("experiment 2 source model file hash differs")
    model, tokenizer, payload = load_checkpoint(source)
    config = model.config
    if (asdict(config) != original["original_training_config"] or str(device) != original["training_device"]
            or (config.hidden_dim, config.num_heads, config.context_length, config.micro_batch_size,
                config.cg_max_iter, config.cg_relative_tolerance, config.ridge_lambda, config.gn_damping,
                original["alternating_iterations"], original["prefix_blocks"], original["prefix_module_count"])
            != (64, 4, 64, 64, 20, 1e-4, RIDGES["A"], 0.01, 50, 10, 21)
            or original["max_windows"] is not None or original["test_used"] or not config.full_corpus
            or (max_windows is None and str(torch.__version__) != original["pytorch_version"])):
        raise ValueError("experiment 2 configuration, device, or PyTorch version differs")
    torch.set_num_threads(config.cpu_threads)
    weights_hash = tensor_digest(model.state_dict().values())
    if weights_hash != original["source_weights_sha256"]:
        raise ValueError("experiment 2 source model weights differ")
    data = load_data(config, data_dir, include_test=False)
    for key, value in (("dataset_sha256", data.fingerprint), ("split_fingerprint", data.split_fingerprint)):
        if value != original[key] or value != payload[key]:
            raise ValueError(f"experiment 2 {key} differs")
    if data.tokenizer != tokenizer:
        raise ValueError("experiment 2 tokenizer differs")
    if max_windows is not None:
        data = replace(data, x_train=data.x_train[:max_windows], y_train=data.y_train[:max_windows],
                       x_val=data.x_val[:max_windows], y_val=data.y_val[:max_windows])
    cfg = replace(config, alternating_iterations=1)
    embedding = model.embedding.to(device)
    splits = tuple(FixedSplit(cache, embedding) for cache in
                   extract_prefix(model, data, original["prefix_module_count"], cfg, device))
    hashes = {name: split.digest() for name, split in zip(("train", "val"), splits, strict=True)}
    if max_windows is None and hashes != original["prefix_sha256"]:
        raise ValueError(f"rebuilt fixed prefix differs at float32 bit level: {hashes}")
    file_hash = sha256(original_dir / "fixed_prefix.pt")
    if file_hash != original["cache_file_sha256"]:
        raise ValueError("experiment 2 saved fixed prefix file hash differs")
    return cfg, splits, embedding, source, hashes


def output_error(candidate, reference, split):
    # Compare every raw candidate output without saving full train/validation tensors.
    ref = reference.to(candidate.wo.device)
    errors, maxima = [], []
    for z, _ in split.fit_batches():
        error = candidate(z) - ref(z)
        errors.append(error.square().sum())
        maxima.append(error.abs().amax())
    return {"max_abs": torch.stack(maxima).max().item(),
            "rms": math.sqrt(torch.stack(errors).cpu().double().sum().item() / (split.cache.tokens * split.width))}


def replay_round(actual, expected):
    numeric_fields = ("train_rho", "val_rho", "train_candidate_rho", "val_candidate_rho",
                      "alpha_attempted", "alpha_applied")
    state_fields = ("accepted", "gn_accepted", "gn_damping", "qk_cg_iterations", "wv_cg_iterations",
                    "qk_cg_status", "wv_cg_status")
    deltas = {key: actual[key] - expected[key] for key in numeric_fields}
    state_differences = {key: [expected[key], actual[key]]
                         for key in state_fields if actual[key] != expected[key]}
    new, old = (json.loads(row["gn_attempts"])["attempts"] for row in (actual, expected))
    attempt_keys = ("damping", "iterations", "status", "step_size")
    attempt_states = [[tuple(attempt[key] for key in attempt_keys) for attempt in trials] for trials in (old, new)]
    if attempt_states[0] != attempt_states[1]:
        state_differences["gn_attempts"] = attempt_states
    report = {"absolute_deltas": {key: abs(delta) for key, delta in deltas.items()},
              "state_differences": state_differences,
              "wv_cg_recursive_residual_abs_delta": abs(actual["wv_cg_relative_residual"]
                                                        - expected["wv_cg_relative_residual"]),
              "qk_cg_recursive_residual_abs_deltas": [
                  abs(a["recursive_relative_residual"] - b["relative_residual"]) for a, b in zip(new, old)],
              "passed": not state_differences and all(
                  abs(delta) <= 2e-8 + 1e-4 * abs(expected[key]) for key, delta in deltas.items())}
    return report


def initial_output_error(candidate, original_dir, original_row, splits):
    saved = torch.load(original_dir / original_row["rejected_output_file"], map_location="cpu", weights_only=True)
    result = {}
    for key, split in zip(("train", "val"), splits, strict=True):
        offset, error = 0, 0.0
        for z, _ in split.fit_batches():
            output = candidate(z).flatten(0, -2).cpu()
            error = max(error, (output - saved[key][offset:offset + len(output)]).abs().max().item())
            offset += len(output)
        result[key] = error
    return result


def check_final(candidate, cfg, seed, original_dir, splits):
    saved = torch.load(original_dir / "checkpoints" / f"seed_{seed}.pt", map_location="cpu", weights_only=True)
    old = Attention(cfg, torch.Generator(device="cpu").manual_seed(seed))
    old.load_state_dict(saved["weights"])
    deltas = {name: (getattr(candidate, name).cpu() - getattr(old, name)).abs().max().item()
              for name in WEIGHTS}
    exact = all(not value for value in deltas.values())
    outputs = {name: output_error(candidate, old, split)
               for name, split in zip(("train", "val"), splits, strict=True)}
    return {"final_weight_max_abs_deltas": deltas, "final_weights_bitwise_equal": exact,
            "final_raw_output": outputs,
            "passed": all(value["max_abs"] <= 1e-5 and value["rms"] <= 1e-7 for value in outputs.values())}


def append_rows(output, block):
    for kind, filename in CSV_FILES.items():
        rows = block[kind]
        if not rows:
            continue
        path = output / filename
        if not path.exists():
            write_metrics(path, rows)
        else:
            with path.open("a", newline="") as stream:
                csv.DictWriter(stream, fieldnames=list(rows[0])).writerows(rows)


def save_round(output, path, block, identity):
    clean = {kind: json.loads(json_record(block[kind])) for kind in CSV_FILES}
    block.update(clean, identity=identity)
    atomic_save(path, block)
    append_rows(output, clean)


def restore_rows(output, identity):
    rows = {kind: [] for kind in CSV_FILES}
    for path in sorted((output / "checkpoints").glob("*/*/round-*.pt")):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["identity"] != identity:
            raise ValueError(f"resume checkpoint configuration differs: {path}")
        for kind in rows:
            rows[kind].extend(saved[kind])
    for kind, records in rows.items():
        if records:
            write_metrics(output / CSV_FILES[kind], records)


def end_statistics(metric):
    return {"fit_mse": metric["train_raw_fit_mse"], "train_rho": metric["train_rho"],
            "alpha_attempted": metric["alpha_attempted"], "rho_measurement": "rounded_accepted"}


def reevaluate_selection(output, base, splits, embedding, seeds, rounds):
    """Select from training metrics, then re-evaluate only the saved endpoint weights."""
    selection = {}
    for group in RIDGES:
        for seed in seeds:
            directory = output / "checkpoints" / group / str(seed)
            final_path = directory / f"round-{rounds:02d}.pt"
            if not final_path.exists():
                continue
            paths = sorted(path for path in directory.glob("round-*.pt") if path.stem != "round-00")
            candidates = []
            for path in paths:
                saved = torch.load(path, map_location="cpu", weights_only=True)
                row = saved["metrics"][0]
                if row["train_rho"] is not None:
                    candidates.append((row["train_rho"], path, saved))
            if not candidates or candidates[-1][1] != final_path:
                continue
            best = max(candidates, key=lambda item: item[0])
            module = Attention(base, torch.Generator(device="cpu").manual_seed(seed)).to(embedding.device)
            results = {}
            for _, path, saved in (best, candidates[-1]):
                row = saved["metrics"][0]
                module.load_state_dict(saved["weights"])
                result = evaluate(module, *splits, embedding)
                keys = ("train_rho", "val_rho", "train_accuracy", "val_accuracy")
                errors = {key: abs(row[key] - result[key]) for key in keys}
                if max(errors.values()) > 2e-8 or result["alpha_applied"] != row["alpha_applied"]:
                    raise RuntimeError(f"checkpoint evaluation differs for {path}")
                results[str(row["iteration"])] = {"checkpoint": str(path.relative_to(output)),
                                                 "absolute_errors": errors}
            selection[f"{group}/{seed}"] = {"best_iteration": best[2]["metrics"][0]["iteration"],
                                            "final_iteration": rounds, "reevaluations": results}
    return selection


def run_trial(output, identity, group, seed, init, base, splits, embedding, sample,
              rounds, smoke, stop_after, original_dir, original_rows):
    train, val = splits
    cfg = ExperimentConfig(**{**asdict(base), "ridge_lambda": RIDGES[group]})
    directory = output / "checkpoints" / group / str(seed)
    directory.mkdir(parents=True, exist_ok=True)
    candidate = Attention(cfg, torch.Generator(device="cpu").manual_seed(seed)).to(embedding.device)
    candidate.load_state_dict(init["weights"])
    if tensor_digest(candidate.state_dict().values()) != init["sha256"]:
        raise ValueError(f"initial weights changed during load for {group}/{seed}")
    paths = sorted(directory.glob("round-*.pt"))
    if paths != [directory / f"round-{i:02d}.pt" for i in range(len(paths))]:
        raise ValueError(f"noncontiguous resume checkpoints: {directory}")
    previous, failed = None, None
    if paths:
        last = torch.load(paths[-1], map_location="cpu", weights_only=True)
        previous, failed = last["metrics"][0], last["failure"]
        candidate.load_state_dict(last["weights"])
    for i in range(len(paths), rounds + 1):
        if failed or stop_after[0] == 0:
            break
        key = {"group": group, "ridge": RIDGES[group], "seed": seed, "iteration": i}
        label = f"Group {group} ridge={RIDGES[group]:g} seed={seed} round={i}/{rounds}"
        log.info("%s starting", label)
        trace = RoundTrace(candidate, train, cfg, key, previous)
        before_weights = state_dict(candidate)
        error = gn = wv = None
        elapsed = 0.0
        if i:
            synchronize(embedding.device)
            start = perf_counter()
            try:
                gn_reports, wv_reports = fit_attention(
                    candidate, train.fit_batches, train.cache.tokens, cfg, label,
                    observer=trace.stage, diagnostics=True, gn_observer=trace.gn_attempt,
                    wv_observer=trace.wv_update)
                gn, wv = gn_reports[0], wv_reports[0]
            except (torch.linalg.LinAlgError, FloatingPointError) as exc:
                error = f"after {trace.phase}: {type(exc).__name__}: {exc}"
            synchronize(embedding.device)
            elapsed = perf_counter() - start
            if smoke and group == "A" and i == 1 and error is None:
                plain = deepcopy(candidate)
                plain.load_state_dict(before_weights)
                fit_attention(plain, train.fit_batches, train.cache.tokens, cfg, label + " instrumentation check")
                if tensor_digest(plain.state_dict().values()) != tensor_digest(candidate.state_dict().values()):
                    raise ValueError("instrumentation changed the fitted weights")
        start = perf_counter()
        evaluation = {}
        if error is None:
            try:
                evaluation = evaluate(candidate, train, val, embedding, verify=smoke, detail=True)
            except FloatingPointError as exc:
                error = f"evaluation: {type(exc).__name__}: {exc}"
        weights = state_dict(candidate)
        norms = {name: torch.linalg.vector_norm(tensor).item() for name, tensor in weights.items()}
        stats = [{**key, **item} for item in attention_stats(candidate, sample)] if evaluation else []
        if i and evaluation:
            trace.add_phase("after_final_WO", end_statistics(evaluation), norms)
        if error:
            log.warning("%s numerical failure: %s", label, error)
        timings = (wv.diagnostics_seconds if wv else 0.0) + sum(a["diagnostics_seconds"] for a in trace.attempts)
        diagnostics = trace.seconds + timings
        cg = cg_fields(gn, wv)
        if gn is not None:
            cg["wv_cg_relative_residual"] = wv.recursive_relative_residual
            cg["qk_cg_relative_residual"] = gn["attempts"][-1]["recursive_relative_residual"]
        metric = {
            **key, **{field: evaluation.get(field) for field in (
                "alpha_attempted", "alpha_applied", "accepted", *(
                    f"{name}_{field}" for name in ("train", "val") for field in
                    ("mse", "accuracy", "c", "alpha_star", "rho", "candidate_rho", "output_ratio",
                     "rho_optimal", "raw_fit_mse")))},
            **cg, "wv_true_relative_residual": wv.relative_residual if wv else None,
            "wv_accepted": trace.wv_accepted,
            **{f"{name}_norm": norm for name, norm in norms.items()},
            **{f"{name}_delta_norm": torch.linalg.vector_norm(weights[name] - before_weights[name]).item()
               for name in WEIGHTS},
            **{field: trace.attempts[-1][field] if trace.attempts else None for field in (
                "curvature_ratio", "spectral_ratio", "curvature_to_total_shift", "spectral_to_total_shift")},
            "normalized_entropy": stats[-1]["normalized_entropy"] if stats else None,
            "logits_std": stats[-1]["logits_std"] if stats else None,
            "solver_seconds": max(elapsed - diagnostics, 0.0),
            "diagnostic_solver_seconds": diagnostics,
            "diagnostic_evaluation_seconds": perf_counter() - start,
            "numerical_error": error,
        }
        verification = None
        if group == "A" and error is None and not smoke:
            if i in REPLAY_ROUNDS:
                verification = replay_round(metric, original_rows[seed, i])
                if i == rounds:
                    verification["final"] = check_final(candidate, cfg, seed, original_dir, splits)
            elif i == 0:
                initial_errors = initial_output_error(candidate, original_dir, original_rows[seed, i], splits)
                verification = {"initial_raw_output_max_abs": initial_errors, "passed": not any(initial_errors.values())}
        save_round(output, directory / f"round-{i:02d}.pt",
                   {"metrics": [metric], "substeps": trace.rows, "attention": stats,
                    "curvature": trace.attempts, "weights": weights, "failure": error,
                    "verification": verification, "initial_sha256": init["sha256"]}, identity)
        if verification is not None and i in REPLAY_ROUNDS:
            log.info("%s replay differences train_rho=%.3g val_rho=%.3g CG/GN differences=%s",
                     label, verification["absolute_deltas"]["train_rho"],
                     verification["absolute_deltas"]["val_rho"], verification["state_differences"])
        if group == "A" and not smoke and (error or (
                verification is not None and not (verification["passed"]
                                                  and verification.get("final", {"passed": True})["passed"]))):
            raise ReplayMismatch(f"experiment 2 replay differs at seed {seed}, round {i}")
        previous, failed = metric, error
        if stop_after[0] is not None:
            stop_after[0] -= 1
        if evaluation:
            log.info("%s train_rho=%.9g val_rho=%.9g fit_mse=%.9g solver=%.3fs diagnostic=%.3fs",
                     label, metric["train_rho"], metric["val_rho"], metric["train_raw_fit_mse"],
                     metric["solver_seconds"], diagnostics + metric["diagnostic_evaluation_seconds"])


def verify_replays(output, originals, seeds, initial, hashes, smoke):
    verification = {"smoke": smoke, "fixed_prefix_sha256": hashes,
                    "original_prefix_sha256": originals["prefix_sha256"],
                    "initialization_method": "experiment 2 Attention(cfg, CPU Generator.manual_seed(seed))",
                    "original_initial_weights_available": False, "initial_weights_sha256": initial,
                    "replay_rounds": list(REPLAY_ROUNDS), "replays": {}}
    passed = not smoke
    if not smoke:
        for seed in seeds:
            records = {}
            for i in (0, *REPLAY_ROUNDS):
                path = output / "checkpoints" / "A" / str(seed) / f"round-{i:02d}.pt"
                record = torch.load(path, map_location="cpu", weights_only=True)["verification"] if path.exists() else None
                records[str(i)] = record
                passed &= bool(record and record["passed"] and record.get("final", {"passed": True})["passed"])
            verification["replays"][str(seed)] = records
    verification["full_reproduction_passed"] = passed
    atomic_text(output / "verification.json", json_record(verification))
    return verification


def inputs_manifest(original, seeds, model):
    paths = [original / name for name in ("metrics.csv", "summary.json", "experiment.log",
                                          "experiment_config.yaml", "fixed_prefix.pt")]
    paths.extend(original / "checkpoints" / f"{name}_{seed}{suffix}.pt"
                 for name, suffix in (("seed", ""), ("rejected", "_00")) for seed in seeds)
    paths.append(model)
    return {str(path): sha256(path) for path in paths}


@torch.inference_mode()
def run(args):
    from .analyze_attention_degradation import complete_analysis, stage_a

    with run_lock(args.output_dir):
        output, original_dir = args.output_dir, args.original_dir
        original = yaml.safe_load((original_dir / "experiment_config.yaml").read_text())
        original_rows = stage_a(original_dir, output)
        atomic_text(output / "solver_objectives.md", OBJECTIVES.read_text())
        if args.original_only:
            return
        device = resolve_device("mps")
        base, splits, embedding, source, hashes = reproducibility_inputs(
            original_dir, original, device, args.data_dir, args.smoke_windows)
        seeds = SEEDS if args.smoke_windows is None else SEEDS[-1:]
        rounds = 50 if args.smoke_windows is None else 2
        train, val = splits
        size = len(train.cache.z)
        sample_indices = [index * size // min(size, 32) for index in range(min(size, 32))]
        sample = train.cache.z[sample_indices].to(device)
        source_files = inputs_manifest(original_dir, seeds, source)
        code_files = [Path(__file__), Path(__file__).with_name("attention_diagnostics.py"),
                      Path(__file__).with_name("fixed_prefix_multi_init.py"),
                      Path(__file__).parents[1] / "residual_transformer" / "fit.py",
                      *sorted((Path(__file__).parents[1] / "residual_transformer" / "solvers").glob("*.py"))]
        config = {"format_version": 1, "original_experiment": str(original_dir),
                  "inputs_sha256": source_files, "solver_code_sha256": {p.name: sha256(p) for p in code_files},
                  "solver_config": asdict(base), "seeds": list(seeds), "ridge_groups": RIDGES, "rounds": rounds,
                  "device": str(device), "pytorch_version": str(torch.__version__), "data_dir": str(args.data_dir),
                  "torch_inference_mode": torch.is_inference_mode_enabled(),
                  "train_tokens": train.cache.tokens, "val_tokens": val.cache.tokens, "test_used": False,
                  "fixed_prefix_sha256": hashes, "dataset_sha256": original["dataset_sha256"],
                  "split_fingerprint": original["split_fingerprint"], "smoke_windows": args.smoke_windows,
                  "attention_sample_train_window_indices": sample_indices,
                  "attention_sample_tail_used": False}
        manifest = output / "experiment_config.yaml"
        if manifest.exists():
            if not args.resume or yaml.safe_load(manifest.read_text()) != config:
                raise ValueError("output has an existing configuration. Resume requires the same inputs and solver code")
        else:
            atomic_text(manifest, yaml.safe_dump(config, sort_keys=False))
        identity = hashlib.sha256(manifest.read_bytes()).hexdigest()
        initial = {}
        for seed in seeds:
            candidate = Attention(base, torch.Generator(device="cpu").manual_seed(seed))
            generated = {"sha256": tensor_digest(candidate.state_dict().values()), "weights": state_dict(candidate)}
            path = output / "checkpoints" / "initial" / f"{seed}.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                saved = torch.load(path, map_location="cpu", weights_only=True)
                if (saved["sha256"] != generated["sha256"]
                        or tensor_digest(saved["weights"].values()) != generated["sha256"]):
                    raise ValueError(f"saved initialization differs for {seed}")
            else:
                atomic_save(path, generated)
            initial[seed] = generated
        log.info("Fixed prefix loaded train_tokens=%d val_tokens=%d seeds=%s device=%s",
                 train.cache.tokens, val.cache.tokens, seeds, device)
        restore_rows(output, identity)
        stop_after = [args.stop_after]
        initial_hashes = {str(seed): init["sha256"] for seed, init in initial.items()}
        for group in RIDGES:
            for seed in seeds:
                try:
                    run_trial(output, identity, group, seed, initial[seed], base, splits, embedding, sample,
                              rounds, args.smoke_windows is not None, stop_after, original_dir, original_rows)
                except ReplayMismatch:
                    verify_replays(output, original, seeds, initial_hashes, hashes, False)
                    raise
                if stop_after[0] == 0:
                    if group == "A":
                        verify_replays(output, original, seeds, initial_hashes, hashes,
                                       args.smoke_windows is not None)
                    log.info("Stopped at the requested checkpoint boundary")
                    return
            if group == "A":
                verification = verify_replays(output, original, seeds, initial_hashes, hashes,
                                              args.smoke_windows is not None)
                if args.smoke_windows is None and not verification["full_reproduction_passed"]:
                    raise RuntimeError("baseline reproduction failed; see verification.json")
                log.info("Baseline reproduction gate passed or smoke-only")
        verification["original_inputs_unchanged"] = inputs_manifest(original_dir, seeds, source) == source_files
        verification["fixed_prefix_unchanged"] = {name: split.digest()
                                                  for name, split in zip(("train", "val"), splits, strict=True)} == hashes
        if not (verification["original_inputs_unchanged"] and verification["fixed_prefix_unchanged"]):
            atomic_text(output / "verification.json", json_record(verification))
            raise RuntimeError("fixed prefix or original input changed")
        verification["offline_checkpoint_reevaluations"] = reevaluate_selection(
            output, base, splits, embedding, seeds, rounds)
        atomic_text(output / "verification.json", json_record(verification))
        complete_analysis(output, config, verification)
        log.info("EXPERIMENT COMPLETE: %s", output / "analysis_zh.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--original-dir", type=Path, default=ORIGINAL)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--background", action="store_true")
    parser.add_argument("--original-only", action="store_true")
    parser.add_argument("--smoke-windows", type=positive_number, help="use a separate run directory")
    parser.add_argument("--stop-after", type=positive_number, metavar="NEW_ROUNDS")
    args = parser.parse_args()
    args.output_dir, args.original_dir, args.data_dir = [path.resolve() for path in
                                                       (args.output_dir, args.original_dir, args.data_dir)]
    output = args.output_dir
    original = yaml.safe_load((args.original_dir / "experiment_config.yaml").read_text())
    for source in (args.original_dir, Path(original["source_dir"]).resolve(), args.data_dir):
        if output.is_relative_to(source) or source.is_relative_to(output):
            parser.error("output directory must be separate from input directories")
    if args.smoke_windows is not None and output == OUTPUT.resolve():
        parser.error("use a separate output directory for smoke checks")
    output.mkdir(parents=True, exist_ok=True)
    print("\n".join(str(output / name) for name in
                    ("experiment.log", "original_trajectory_analysis.csv", *CSV_FILES.values(),
                     "verification.json", "summary.json", "analysis_zh.md")), flush=True)
    os.environ.setdefault("MPLCONFIGDIR", str(output / ".matplotlib"))
    if args.background:
        command = [sys.executable, "-u", "-m", "experiments.attention_degradation",
                   *(arg for arg in sys.argv[1:] if arg != "--background")]
        with (output / "launcher.log").open("ab", buffering=0) as stream:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        atomic_text(output / "job.json", json_record({"pid": process.pid, "command": command}))
        print(f"PID: {process.pid}", flush=True)
        return
    logging.basicConfig(filename=output / "experiment.log", level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    try:
        run(args)
    except Exception:
        log.exception("Experiment stopped")
        raise


if __name__ == "__main__":
    main()
