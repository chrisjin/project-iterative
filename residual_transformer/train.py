from __future__ import annotations

import fcntl
import json
import logging
import math
import resource
import sys
from contextlib import contextmanager
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
from time import perf_counter

import torch
import yaml

from .cache import StateCache
from .checkpoint import load_checkpoint, write_checkpoint
from .config import Config, parse_train_args, resolve_device
from .data import load_data
from .fit import commit_residual, fit_attention, fit_mlp, module_objective
from .generate import generate
from .model import Attention, ResidualTransformer, stages

log = logging.getLogger(__name__)
RUNTIME_OVERRIDES = {"device", "state_cache", "cache_operators", "cg_log_every", "cpu_threads",
                     "micro_batch_size"}


@contextmanager
def run_lock(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".training.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"another trainer is using {directory}") from error
        yield


def json_record(entry: dict) -> str:
    def scrub(value):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if isinstance(value, dict):
            return {key: scrub(item) for key, item in value.items()}
        if isinstance(value, list):
            return [scrub(item) for item in value]
        return value
    return json.dumps(scrub(entry), allow_nan=False) + "\n"


def memory_metrics(device: torch.device) -> dict:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = {"process_peak_rss_bytes": rss if sys.platform == "darwin" else rss * 1024}
    if device.type == "cuda":
        result["peak_device_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
    if device.type == "mps":
        result["mps_driver_allocated_at_stage_end_bytes"] = torch.mps.driver_allocated_memory()
    return result


@torch.inference_mode()
def train(config: Config, directory: Path, data_dir: Path, *, resume: Path | None = None,
          stop_after: int | None = None) -> Path | None:
    torch.set_num_threads(config.cpu_threads)
    device = resolve_device(config.device)
    storage = device if config.state_cache == "device" else torch.device("cpu")
    log.info("PyTorch %s device=%s state_cache=%s operator_cache=%s",
             torch.__version__, device, storage, config.cache_operators)
    pipeline = list(stages(config))
    if stop_after is not None and not 0 <= stop_after <= len(pipeline):
        raise ValueError(f"stop_after must be in [0, {len(pipeline)}]")

    with run_lock(directory):
        checkpoint = directory / "checkpoint.pt"
        if resume is None and checkpoint.exists():
            raise FileExistsError(f"{checkpoint} already exists. Use --resume or another run directory.")
        data = load_data(config, data_dir)
        if resume is not None:
            model, tokenizer, payload = load_checkpoint(resume)
            previous_depth = model.config.num_transformer_blocks
            if config.num_transformer_blocks < previous_depth:
                raise ValueError(f"resume cannot reduce depth below {previous_depth} blocks")
            mismatches = [key for key, old in asdict(model.config).items()
                          if key != "num_transformer_blocks" and key not in RUNTIME_OVERRIDES
                          and old != getattr(config, key)]
            if mismatches or tokenizer != data.tokenizer or payload["dataset_sha256"] != data.fingerprint:
                raise ValueError(f"checkpoint data or training config differs (config keys: {mismatches})")
            if payload.get("split_fingerprint") is not None and payload["split_fingerprint"] != data.split_fingerprint:
                raise ValueError("checkpoint split fingerprint differs")
            if config.test_fraction and payload.get("split_fingerprint") is None:
                raise ValueError("three-way split resume requires a split fingerprint")
            if config.num_transformer_blocks > previous_depth:
                log.info("extending depth from %d to %d blocks", previous_depth, config.num_transformer_blocks)
            model.config = config
            history = payload["history"]
        else:
            tokenizer = data.tokenizer
            model = ResidualTransformer(config, tokenizer.size)
            history = []
        log.info("data vocab=%d train_tokens=%d validation_tokens=%d batch=%d full_corpus=%s",
                 tokenizer.size, data.train_tokens, data.val_tokens, config.micro_batch_size, config.full_corpus)
        effective_config = {**asdict(config), "resolved_device": str(device), "head_dim": config.head_dim,
                            "pytorch_version": str(torch.__version__), "dataset_sha256": data.fingerprint,
                            "actual_train_tokens": data.train_tokens, "actual_val_tokens": data.val_tokens}
        effective_config.update(actual_test_tokens=data.test_tokens, split_fingerprint=data.split_fingerprint)
        (directory / "config.yaml").write_text(yaml.safe_dump(effective_config, sort_keys=False))
        (directory / "tokenizer.json").write_text(json.dumps({"characters": tokenizer.chars, "unk_id": 0}))
        metrics_file = directory / "metrics.jsonl"
        existing_metrics = "".join(json_record(entry) for entry in history)
        if not metrics_file.exists() or metrics_file.read_text() != existing_metrics:
            metrics_file.write_text(existing_metrics)

        embedding = model.embedding.to(device)
        train_cache = StateCache(data.x_train, data.y_train, model.embedding, config.micro_batch_size,
                                 device, storage, data.train_tail)
        val_cache = StateCache(data.x_val, data.y_val, model.embedding, config.micro_batch_size,
                               device, storage, data.val_tail)
        if resume is not None:
            log.info("replaying %d frozen module(s) from %s", len(model.layers), resume)
            for module in model.layers:
                module.to(device)
                train_cache.apply(module)
                val_cache.apply(module)
                module.to("cpu")

        def save_stage(entry: dict) -> None:
            entry.update({f"train_{k}": v for k, v in train_cache.metrics(embedding).items()})
            entry.update({f"validation_{k}": v for k, v in val_cache.metrics(embedding).items()})
            entry.update(memory_metrics(device))
            if not math.isfinite(entry["train_embedding_mse"]) or not math.isfinite(entry["validation_embedding_mse"]):
                raise FloatingPointError("nonfinite measured embedding error")
            history.append(entry)
            write_checkpoint(checkpoint, model, config, tokenizer, data.fingerprint, history,
                             split_fingerprint=data.split_fingerprint)
            if config.save_module_checkpoints:
                stage_dir = directory / "checkpoints"
                stage_dir.mkdir(exist_ok=True)
                write_checkpoint(stage_dir / f"module_{len(model.layers):03d}.pt", model, config,
                                 tokenizer, data.fingerprint, history, split_fingerprint=data.split_fingerprint)
            with metrics_file.open("a") as stream:
                stream.write(json_record(entry))
            log.info("%s complete | train_mse=%.6f val_mse=%.6f train_acc=%.3f%% val_acc=%.3f%% "
                     "val_top5=%.3f%% reduction=%s alpha=%s elapsed=%.2fs checkpoint=%s",
                     entry["stage_name"], entry["train_embedding_mse"], entry["validation_embedding_mse"],
                     entry["train_next_token_accuracy"] * 100, entry["validation_next_token_accuracy"] * 100,
                     entry["validation_top5_accuracy"] * 100, entry.get("residual_reduction_ratio"),
                     entry.get("optimal_alpha"), entry["elapsed_seconds"], checkpoint)

        if not history:
            save_stage({"stage_name": "fixed_embedding", "block_index": None, "module_type": "embedding",
                        "parameter_count": 0, "elapsed_seconds": 0.0})

        for index in range(len(model.layers), len(pipeline) if stop_after is None else stop_after):
            name, block, kind = pipeline[index]
            start = perf_counter()
            log.info("module %d/%d %s starting", index + 1, len(pipeline), name)
            module = model.new_layer(index).to(device)
            stage_config = replace(config, alternating_iterations=config.iterations_for(name))
            batches = train_cache.fit_batches
            n = train_cache.tokens
            before = module_objective(module, batches, n, config.ridge_lambda)
            if isinstance(module, Attention):
                gn, wv = fit_attention(module, batches, n, stage_config, name)
            else:
                gn = fit_mlp(module, batches, n, stage_config, name)
                wv = []
            after = module_objective(module, batches, n, config.ridge_lambda)
            if not math.isfinite(after):
                raise FloatingPointError(f"{name} has a nonfinite final solver objective")
            log.info("%s selecting full-training-set residual step", name)
            step = commit_residual(module, train_cache)
            train_cache.apply(module)
            val_cache.apply(module)
            model.layers.append(module.to("cpu"))
            cg_reports = [attempt for report in gn for attempt in report["attempts"]]
            cg_reports.extend(asdict(report) for report in wv)
            last_gn = gn[-1]["attempts"][-1]
            save_stage({"stage_name": name, "block_index": block, "module_type": kind,
                        "alternating_iterations": stage_config.alternating_iterations,
                        "parameter_count": sum(w.numel() for w in module.buffers()),
                        "solver_objective_before": before, "solver_objective_after": after,
                        "cg_iteration_count": sum(report["iterations"] for report in cg_reports),
                        "cg_relative_residual": last_gn["relative_residual"], "gn_damping": last_gn["damping"],
                        "gn_accepted": sum(report["accepted"] for report in gn),
                        "gn_rejected": sum(not report["accepted"] for report in gn),
                        "gn_details": gn, "wv_cg_details": [asdict(report) for report in wv],
                        "elapsed_seconds": perf_counter() - start, **step})

        if len(model.layers) < len(pipeline):
            log.info("stopped at requested module boundary: %s", checkpoint)
            return None

        model_path = directory / "model.pt"
        write_checkpoint(model_path, model, config, tokenizer, data.fingerprint, history,
                         split_fingerprint=data.split_fingerprint)
        log.info("final model saved: %s", model_path)
        sample = generate(model, tokenizer, "First Citizen:\n", 160)
        (directory / "sample.txt").write_text(sample + "\n")
        from .evaluation import write_curves
        write_curves(history, directory)
        if data.x_test is not None:
            # The test cache is first created after fitting every module. It is
            # never passed to a solver or a stage-selection rule.
            test_cache = StateCache(data.x_test, data.y_test, model.embedding, config.micro_batch_size,
                                    device, storage, data.test_tail)
            for module in model.layers:
                module.to(device)
                test_cache.apply(module)
                module.to("cpu")
            result = {"tokens": data.test_tokens, "dataset_sha256": data.fingerprint,
                      "split_fingerprint": data.split_fingerprint, **test_cache.metrics(embedding)}
            temporary = directory / "test_metrics.tmp"
            temporary.write_text(json_record(result))
            temporary.replace(directory / "test_metrics.json")
            log.info("FINAL TEST metrics=%s", result)
        log.info("TRAINING COMPLETE model=%s", model_path)
        return model_path


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S", stream=sys.stdout)
    args, values = parse_train_args()
    if args.resume is not None:
        _, _, payload = load_checkpoint(args.resume)
        values = {**payload["config"], **values}
    run_dir = args.run_dir or (args.resume.parent if args.resume else
                               Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S"))
    try:
        train(Config(**values), run_dir.resolve(), args.data_dir, resume=args.resume, stop_after=args.stop_after)
    except KeyboardInterrupt:
        log.warning("interrupted; resume from the last fully written checkpoint in %s", run_dir)
        raise SystemExit(130) from None


if __name__ == "__main__":
    main()
