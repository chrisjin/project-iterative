"""Run the fixed-budget, three-group objective ablation and resume at committed updates."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import io
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import date, datetime
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np
import torch
import yaml

from experiments.objective_ablation_core import (
    ARCH, COUNTS, GROUPS, SUM_FIELDS, TAU, Budget, Schedule, averages,
    corpus, embedding_metrics, evaluate, initial_models, optimizer_for, tensor_sha, update, window_orders,
)
from residual_transformer.config import resolve_device

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = "affb38817c5f435a72bb49b16dbed6fd68f3002d"
SOURCE_ROOT = f"https://raw.githubusercontent.com/chrisjin/project-iterative/{REFERENCE}/"
HISTORICAL = Path("results/residual-shrinkage/experiment-05-20261225")


def atomically(path: Path, writer) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as stream:
        writer(stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def write_text(path: Path, content: str) -> None:
    atomically(path, lambda stream: stream.write(content.encode("utf-8")))


def write_json(path: Path, payload: dict) -> None:
    write_text(path, json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def save(path: Path, state: dict) -> None:
    atomically(path, lambda stream: torch.save(state, stream))


def load(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def log(directory: Path, message: str, group_dir: Path | None = None) -> None:
    line = f"{datetime.now().astimezone():%Y-%m-%d %H:%M:%S %Z} {message}"
    print(line, flush=True)
    paths = [directory / "experiment.log"]
    if group_dir is not None:
        paths.append(group_dir / "train.log")
    for path in paths:
        with path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")


def provenance() -> tuple[dict, dict]:
    def git(*args: str) -> str:
        return subprocess.check_output(("git", *args), cwd=ROOT, text=True).strip()

    files = [Path(f"residual_transformer/{name}.py") for name in ("model", "data", "config")]
    files += [HISTORICAL / name for name in ("experiment_config.yaml", "block_metrics.csv", "analysis_zh.md")]
    contents, sources = {}, {}
    for path in files:
        local = ROOT / path
        location = str(local) if local.exists() else SOURCE_ROOT + str(path)
        try:
            if local.exists():
                content = local.read_bytes()
            else:
                with urlopen(location, timeout=30) as response:
                    content = response.read()
            contents[path.name] = content
            sources[str(path)] = {"location": location, "sha256": hashlib.sha256(content).hexdigest()}
        except (OSError, URLError) as exc:
            if path.parent != HISTORICAL:
                raise
            sources[str(path)] = {"location": location, "unavailable": str(exc)}
    try:
        changes = git("diff", "--name-status", REFERENCE, "--", *map(str, files))
    except subprocess.CalledProcessError:
        changes = None
    record = {"reference_commit": REFERENCE, "local_commit": git("rev-parse", "HEAD"),
              "reference_file_differences": changes, "sources": sources}
    if "block_metrics.csv" not in contents:
        historical = {"group": "A", "source_group": "D", "block": 30, "train_mse_e0": 0.601159,
                      "val_mse_e0": 0.665804, "val_correct": 25_947, "val_tokens": COUNTS["val"],
                      "val_accuracy": 25_947 / COUNTS["val"], "source": "实验请求提供的历史备份数值"}
    else:
        rows = [r for r in csv.DictReader(io.StringIO(contents["block_metrics.csv"].decode("utf-8")))
                if r["group"] == "D" and int(r["block"]) == 30]
        if len(rows) != 1:
            raise ValueError("Historical CSV needs exactly one row for experiment five D / Block 30")
        row = rows[0]
        historical = {"group": "A", "source_group": "D", "block": 30,
                      "source": sources[str(HISTORICAL / "block_metrics.csv")]["location"],
                      "candidate_solver_seconds": float(row["cumulative_comparable_solver_seconds"])}
        for split, n in COUNTS.items():
            correct = int(row[f"{split}_correct"])
            if not math.isclose(float(row[f"{split}_accuracy"]), correct / n, rel_tol=1e-10):
                raise ValueError(f"Historical {split} accuracy does not match the token count")
            historical.update({f"{split}_mse_e0": float(row[f"{split}_mse"]), f"{split}_correct": correct,
                               f"{split}_tokens": n, f"{split}_accuracy": float(row[f"{split}_accuracy"])})
        if historical["val_correct"] != 25_947:
            raise ValueError("Historical D / Block 30 has an unexpected correct count")
    return record, historical


def seed_everything(seed: int, device: torch.device) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    if device.type == "mps":
        torch.mps.manual_seed(seed)


def rng_state(device: torch.device) -> dict:
    state = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if device.type == "cuda":
        state["device"] = torch.cuda.get_rng_state(device)
    if device.type == "mps":
        state["device"] = torch.mps.get_rng_state()
    return state


def restore_rng(state: dict, device: torch.device) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["device"], device)
    if device.type == "mps":
        torch.mps.set_rng_state(state["device"])


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    if device.type == "mps":
        torch.mps.synchronize()


def checkpoint(directory: Path, model, opt, schedule: Schedule, progress: dict, e0: torch.Tensor) -> None:
    save(directory / "last.pt", {
        "model": model.backbone.state_dict(), "optimizer": opt.state_dict(),
        "scheduler": schedule.state_dict(), "rng": rng_state(e0.device), "progress": progress,
    })


def restore(path: Path, model, opt, schedule: Schedule, e0: torch.Tensor) -> dict:
    state = load(path)
    progress = state["progress"]
    if progress["group"] != model.group:
        raise ValueError("Checkpoint group mismatch")
    model.backbone.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    schedule.load_state_dict(state["scheduler"])
    restore_rng(state["rng"], e0.device)
    return progress


def emit_best(directory: Path, progress: dict) -> None:
    best = progress["best"]
    path = directory / "best.pt"
    if best is not None:
        save(path, {"group": progress["group"], "epoch": best["epoch"], "step": best["step"],
                    "validation": best["validation"], "model": best["model"]})


def timed_eval(model, windows, e0, micro: int, progress: dict, *, collect: bool = False):
    start = time.perf_counter()
    result = evaluate(model, windows, e0, micro, collect=collect)
    progress["evaluation_seconds"] += time.perf_counter() - start
    return result


def model_snapshot(model) -> dict:
    return {name: t.detach().to("cpu", copy=True) for name, t in model.backbone.state_dict().items()}


def frozen_check(model, e0: torch.Tensor) -> None:
    if model.group != "D" and not torch.equal(model.embedding, e0):
        raise RuntimeError(f"{model.group} fixed embedding changed")


def train_group(run: Path, group: str, model, train, val, e0, orders: list, budget: Budget,
                micro: int, config_sha: str) -> None:
    directory = run / f"group_{group}"
    directory.mkdir(exist_ok=True)
    steps_per_epoch = math.ceil(len(train) / budget.batch)
    schedule = Schedule(budget, steps_per_epoch * budget.epochs)
    opt = optimizer_for(model, budget)
    path = directory / "last.pt"
    if path.exists():
        progress = restore(path, model, opt, schedule, e0)
        cursor = progress["cursor"]
        expected_step = ((progress["epoch"] - 1) * steps_per_epoch + math.ceil(cursor / budget.batch))
        if (progress["config_sha"] != config_sha or schedule.completed != expected_step
                or len(progress["updates"]) != expected_step or not 0 <= cursor <= len(train)
                or not torch.equal(progress["order"], orders[progress["epoch"] - 1])):
            raise ValueError("Checkpoint configuration, shuffle, cursor or step mismatch")
        frozen_check(model, e0)
        emit_best(directory, progress)
        if progress["complete"]:
            return
        log(run, f"{group} resumed at committed step {schedule.completed}", directory)
    else:
        seed_everything(ARCH.seed, e0.device)
        progress = {"group": group, "config_sha": config_sha, "epoch": 1, "cursor": 0,
                    "order": orders[0], "rows": [], "updates": [], "train_sums": [0.0] * len(SUM_FIELDS),
                    "best": None, "complete": False, "evaluation_seconds": 0.0,
                    "train_seconds": 0.0, "warmup": None, "selected_train": None}
        log(run, f"{group} step 0 full static train and validation evaluation", directory)
        initial_train, _ = timed_eval(model, train, e0, micro, progress)
        initial_val, _ = timed_eval(model, val, e0, micro, progress)
        progress["rows"].append({"epoch": 0, "step": 0, "train_static": initial_train,
                                 "validation": initial_val, "embedding": embedding_metrics(model, e0)})
        checkpoint(directory, model, opt, schedule, progress, e0)
        log(run, f"{group} step 0 train={initial_train['accuracy']:.4%} val={initial_val['accuracy']:.4%}",
            directory)

    while len(progress["rows"]) <= budget.epochs:
        epoch, cursor = progress["epoch"], progress["cursor"]
        indices = progress["order"]
        sums = np.asarray(progress["train_sums"], dtype=np.float64)
        epoch_start = (epoch - 1) * steps_per_epoch
        for start in range(cursor, len(train), budget.batch):
            window_ids = indices[start:start + budget.batch]
            batch = train.batch(window_ids)
            began = time.perf_counter()
            try:
                stats, grad, lr = update(model, opt, schedule, batch, e0, micro)
                synchronize(e0.device)
            except FloatingPointError:
                save(directory / f"nonfinite-step-{schedule.completed + 1}.pt",
                     {"model": model_snapshot(model), "optimizer": opt.state_dict(), "rng": rng_state(e0.device),
                      "gradients": {n: p.grad for n, p in model.named_parameters()}, "epoch": epoch,
                      "cursor": start, "window_ids": window_ids, "batch": batch,
                      "group": group, "attempted_step": schedule.completed + 1,
                      "previous_checkpoint": str(path)})
                raise
            elapsed = time.perf_counter() - began
            step = schedule.completed
            sums += stats
            progress["updates"].append({"step": step, "epoch": epoch, "tokens": int(stats[0]),
                                        "lr": lr, "grad_norm": grad, "clipped": grad > budget.clip,
                                        "seconds": elapsed})
            progress["cursor"] = min(start + budget.batch, len(train))
            progress["train_sums"] = sums.tolist()
            progress["train_seconds"] += elapsed
            if step == budget.warmup:
                warmup, _ = timed_eval(model, val, e0, micro, progress)
                progress["warmup"] = {"step": step, "validation": warmup,
                                      "embedding": embedding_metrics(model, e0)}
            if step == 1 or step % budget.checkpoint_steps == 0 or step == budget.warmup:
                checkpoint(directory, model, opt, schedule, progress, e0)
                recent = progress["updates"][-min(50, step):]
                rate = sum(r["tokens"] for r in recent) / sum(r["seconds"] for r in recent)
                state = {"pid": os.getpid(), "group": group, "epoch": epoch, "step": step,
                         "group_total_steps": schedule.total, "overall_steps":
                         GROUPS.index(group) * schedule.total + step, "tokens_per_second_recent": rate}
                write_json(run / "status.json", state)
                cumulative_rate = sum(r["tokens"] for r in progress["updates"]) / progress["train_seconds"]
                log(run, f"{group} epoch {epoch:02d} step {step}/{schedule.total} lr={lr:.8g} "
                    f"pre_clip_grad={grad:.6g} {rate:,.1f} tok/s recent "
                    f"{cumulative_rate:,.1f} tok/s cumulative", directory)

        if int(sums[0]) != COUNTS["train"]:
            raise ValueError(f"{group} epoch {epoch}: wrong target count {sums[0]}")
        frozen_check(model, e0)
        collect = epoch == budget.epochs
        validation, arrays = timed_eval(model, val, e0, micro, progress, collect=collect)
        if validation["tokens"] != COUNTS["val"]:
            raise ValueError(f"{group} epoch {epoch}: wrong validation target count")
        if collect:
            atomically(directory / "validation_tokens.npz", lambda stream: np.savez_compressed(stream, **arrays))
        updates = progress["updates"][epoch_start:schedule.completed]
        row = {"epoch": epoch, "step": schedule.completed, "validation": validation,
               "train_online": averages(sums, group), "embedding": embedding_metrics(model, e0),
               "mean_grad_norm": sum(r["grad_norm"] for r in updates) / len(updates),
               "clip_fraction": sum(r["clipped"] for r in updates) / len(updates),
               "first_lr": updates[0]["lr"], "last_lr": updates[-1]["lr"],
               "update_seconds": sum(r["seconds"] for r in updates)}
        progress["rows"].append(row)
        best = progress["best"]
        improved = best is None or validation["correct"] > best["validation"]["correct"]
        if improved:
            progress["best"] = {"epoch": epoch, "step": schedule.completed,
                                "validation": validation, "model": model_snapshot(model)}
        if epoch < budget.epochs:
            progress.update(epoch=epoch + 1, cursor=0, order=orders[epoch],
                            train_sums=[0.0] * len(SUM_FIELDS))
        checkpoint(directory, model, opt, schedule, progress, e0)
        if improved:
            emit_best(directory, progress)
        log(run, f"{group} epoch {epoch:02d}/{budget.epochs} committed step {schedule.completed} "
            f"train_online={row['train_online']['accuracy']:.4%} val={validation['accuracy']:.4%} "
            f"val_correct={validation['correct']} val_ce={validation['ce']:.6f} "
            f"clip_fraction={row['clip_fraction']:.2%}", directory)

    final, best = progress["rows"][-1], progress["best"]
    if "train_static" not in final:
        final["train_static"], _ = timed_eval(model, train, e0, micro, progress)
        checkpoint(directory, model, opt, schedule, progress, e0)
    if best["epoch"] == final["epoch"]:
        progress["selected_train"] = final["train_static"]
    else:
        final_model = model_snapshot(model)
        model.backbone.load_state_dict(best["model"])
        progress["selected_train"], _ = timed_eval(model, train, e0, micro, progress)
        model.backbone.load_state_dict(final_model)
    if final["train_static"]["tokens"] != COUNTS["train"] or progress["selected_train"]["tokens"] != COUNTS["train"]:
        raise ValueError("Wrong static training target count")
    progress["complete"] = True
    checkpoint(directory, model, opt, schedule, progress, e0)
    log(run, f"{group} complete, final val={final['validation']['accuracy']:.4%}, "
        f"best epoch {best['epoch']} val={best['validation']['accuracy']:.4%}", directory)


def settings(device: torch.device) -> dict:
    if device.type == "mps":
        hardware = torch.backends.mps.get_name() if hasattr(torch.backends.mps, "get_name") else platform.processor()
    elif device.type == "cuda":
        hardware = torch.cuda.get_device_name(device)
    else:
        hardware = platform.processor()
    return {"device": str(device), "float32": True, "hardware": hardware,
            "platform": platform.platform(), "torch": str(torch.__version__), "numpy": np.__version__,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "matmul_float32_precision": torch.get_float32_matmul_precision(),
            "torch_cpu_threads": torch.get_num_threads(), "mps_fallback": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
            "mps_fast_math": os.environ.get("PYTORCH_MPS_FAST_MATH")}


def run_experiment(args, run: Path) -> None:
    from experiments.verify_objective_ablation import verify

    device = resolve_device(args.device)
    torch.set_num_threads(ARCH.cpu_threads)
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    if device.type == "mps" and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        raise ValueError("Experiment six requires MPS execution without CPU operator fallback")
    budget = Budget()
    train, val, data_record = corpus(args.data_dir)
    initial, models, manifest = initial_models()
    orders = window_orders(len(train), budget)
    history_source, historical = provenance()
    manifest.update({"shuffle_seed": budget.shuffle_seed, "epoch_order_sha256": [tensor_sha(p) for p in orders],
                     "residual_modules": 61, "embedding_shape": list(initial.embedding.shape),
                     "embedding_seed": ARCH.seed})
    config = {"schema": 1, "groups": {"B": "MSE fixed E", "C": "CE fixed E", "D": "CE trainable E"},
              "budget": asdict(budget), "micro_batch_windows": args.micro_batch,
              "steps_per_epoch": math.ceil(len(train) / budget.batch), "steps_per_group": 7380,
              "targets_per_group": COUNTS["train"] * budget.epochs,
              "float_dtype": "float32", "tau": TAU, "seed": ARCH.seed, "residual_multiplier": 1.0,
              "architecture": {k: getattr(ARCH, k) for k in ("context_length", "hidden_dim", "num_heads",
                                 "head_dim", "mlp_dim", "initial_mlp", "num_transformer_blocks", "rope_base",
                                 "rmsnorm_eps", "full_corpus", "test_fraction")},
              "runtime": settings(device), "data": data_record, "history_source": history_source,
              "historical_A": historical, "epoch_order_sha256": manifest["epoch_order_sha256"]}
    checked = {k: v for k, v in config.items() if k not in ("history_source", "historical_A")}
    checked["original_source_hashes"] = {name: source["sha256"] for name, source in history_source["sources"].items()
                                         if name.startswith("residual_transformer/")}
    config_sha = hashlib.sha256(json.dumps(checked, sort_keys=True).encode()).hexdigest()
    config["resume_sha256"] = config_sha
    config_path = run / "experiment_config.yaml"
    if config_path.exists():
        stored = yaml.safe_load(config_path.read_text())
        if not args.resume or stored["resume_sha256"] != config_sha:
            raise ValueError("Existing run requires --resume with compatible launch arguments, data and environment")
    else:
        write_text(config_path, yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
        write_json(run / "initialization_manifest.json", manifest)
    if not (run / "initialization_manifest.json").is_file():
        write_json(run / "initialization_manifest.json", manifest)
    verification_path = run / "verification.json"
    verification = json.loads(verification_path.read_text()) if verification_path.exists() else {}
    if not verification.get("passed"):
        log(run, f"Preflight verification on {device} ({config['runtime']['hardware']})")
        verification = verify(run, initial, models, train, val, device, args.micro_batch)
        if not verification["passed"]:
            raise RuntimeError(f"Preflight verification failed. See {verification_path}")
        log(run, "Preflight verification passed")
    e0 = initial.embedding.to(device)
    for group in GROUPS:
        if (run / f"group_{group}" / "last.pt").exists():
            state = load(run / f"group_{group}" / "last.pt")
            if state["progress"]["complete"]:
                if state["progress"]["config_sha"] != config_sha:
                    raise ValueError(f"{group} completed under a different configuration")
                log(run, f"{group} already complete")
                continue
        model = models[group].to(device)
        train_group(run, group, model, train, val, e0, orders, budget, args.micro_batch, config_sha)
        model.cpu()
    from experiments.analyze_objective_ablation import analyze

    analyze(run)
    write_json(run / "status.json", {"complete": True, "overall_steps": 3 * config["steps_per_group"]})
    log(run, "All groups and report complete")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs/objective-ablation" /
                        f"experiment-06-{date.today():%Y%m%d}")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--micro-batch", type=int, default=64, metavar="WINDOWS")
    parser.add_argument("--background", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.micro_batch <= Budget().batch:
        parser.error("--micro-batch must be between 1 and 64")
    run = args.output_dir.resolve()
    if args.resume:
        if not run.is_dir():
            parser.error("--resume requires an existing run directory")
    else:
        run.mkdir(parents=True, exist_ok=args.background is False)
    print(f"Experiment log: {run / 'experiment.log'}", flush=True)
    if args.background:
        command = [sys.executable, "-u", "-m", "experiments.objective_ablation", "--output-dir", str(run),
                   "--data-dir", str(args.data_dir.resolve()), "--device", args.device,
                   "--micro-batch", str(args.micro_batch)]
        if args.resume:
            command.append("--resume")
        with (run / "launcher.log").open("a", encoding="utf-8") as stream:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream, stderr=stream,
                                       cwd=ROOT, start_new_session=True)
        print(f"PID {process.pid} | console {run / 'launcher.log'}", flush=True)
        return
    with (run / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("This run already has an active worker")
        if not args.resume and (run / "experiment_config.yaml").exists():
            parser.error("This run already exists. Use --resume or select a new output directory.")
        try:
            run_experiment(args, run)
        except Exception as exc:
            log(run, f"FAILED {type(exc).__name__}: {exc}")
            raise


if __name__ == "__main__":
    main()
