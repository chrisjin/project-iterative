"""Evaluate frozen residual modules and fit descriptive depth scaling curves."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

from .cache import StateCache
from .checkpoint import load_checkpoint
from .config import resolve_device
from .data import TokenData, load_data
from .model import Module, ResidualTransformer


def measure_layer(layer: Module, cache: StateCache) -> tuple[float, ...]:
    """Replay one saved update, accumulating the Frobenius statistics per split."""
    stats = []
    for hidden, target, _ in cache.batches():
        residual = target - hidden
        update = layer(hidden)
        updated = hidden + update
        stats.append(torch.stack(((residual * update).sum(), residual.square().sum(),
                                  update.square().sum(), (target - updated).square().sum())))
        hidden.copy_(updated)
    return tuple(torch.stack(stats).cpu().double().sum(dim=0).tolist())


@torch.inference_mode()
def replay_alignment(model: ResidualTransformer, data: TokenData, history: list[dict],
                     device: torch.device) -> list[dict]:
    cfg = model.config
    train = StateCache(data.x_train, data.y_train, model.embedding, cfg.micro_batch_size,
                       device, device, data.train_tail)
    val = StateCache(data.x_val, data.y_val, model.embedding, cfg.micro_batch_size,
                     device, device, data.val_tail)
    print(f"Read-only replay on {device}: train={train.tokens:,} val={val.tokens:,}")
    rows = []
    for i, (layer, stage) in enumerate(zip(model.layers, history[1:], strict=True), 1):
        layer.to(device)
        alpha = stage["optimal_alpha"]
        row = {"stage": stage["stage_name"], "block": stage["block_index"], "module": stage["module_type"],
               "alpha_train_applied": alpha}
        for split, cache in (("train", train), ("val", val)):
            dot, r_sq, f_sq, after_sq = measure_layer(layer, cache)
            cos = dot / math.sqrt(r_sq * f_sq) if r_sq > 0 and f_sq > 0 and alpha > 0 else None
            # Saved weights fold alpha into the output projection.
            step = alpha * dot / f_sq if f_sq > 0 and alpha > 0 else None
            row[f"c_{split}"] = cos
            row[f"alpha_{split}_star"] = step
            row[f"{split}_mse_before"] = r_sq / cache.tokens
            row[f"{split}_mse_after"] = after_sq / cache.tokens
            name = "train_embedding_mse" if split == "train" else "validation_embedding_mse"
            for measured, saved in ((r_sq, history[i - 1][name]), (after_sq, stage[name])):
                if not math.isclose(measured / cache.tokens, saved, abs_tol=2e-4):
                    raise ValueError(f"MSE replay mismatch at {stage['stage_name']} ({split})")
            if split == "train" and step is not None and not math.isclose(
                step, stage["optimal_alpha_unclipped"], rel_tol=2e-4
            ):
                raise ValueError(f"Training alpha replay mismatch at {stage['stage_name']}")
        layer.to("cpu")
        rows.append(row)
        print(f"{row['stage']:22s} c_train={row['c_train']} c_val={row['c_val']} "
              f"alpha_val*={row['alpha_val_star']}")
    return rows


def fit_alignment(n: np.ndarray, values: np.ndarray) -> dict:
    finite = np.isfinite(values)
    positive = finite & (values > 0)
    result = {"count": len(n), "positive_count": int(positive.sum()),
              "nonpositive_count": int((finite & ~positive).sum()), "undefined_count": int((~finite).sum())}
    if positive.sum() < 3:
        return {**result, "p": None, "A": None, "r2_log": None}
    log_n, log_c = np.log(n[positive]), np.log(values[positive])
    slope, intercept = np.polyfit(log_n, log_c, 1)
    ss_total = np.square(log_c - log_c.mean()).sum()
    r2 = 1 - np.square(slope * log_n + intercept - log_c).sum() / ss_total if ss_total else None
    return {**result, "p": float(-slope), "A": float(np.exp(intercept)),
            "r2_log": float(r2) if r2 is not None else None}


def fit_mse(n: np.ndarray, values: np.ndarray) -> dict:
    """Profile gamma, solving the two linear coefficients with nonnegative bounds."""
    log_n = np.log(n / n[0])
    min_y = values.min()

    def evaluate(gammas: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = np.exp(-gammas[:, None] * log_n)
        centered = x - x.mean(axis=1, keepdims=True)
        slope = (centered @ (values - values.mean())) / np.square(centered).sum(axis=1)
        floor = np.clip(values.mean() - slope * x.mean(axis=1), 0.0, min_y)
        amplitude = np.maximum(0.0, ((values - floor[:, None]) * x).sum(axis=1) / np.square(x).sum(axis=1))
        errors = np.mean(np.square(floor[:, None] + amplitude[:, None] * x - values), axis=1)
        return errors, floor, amplitude

    gamma_min, gamma_max = 0.005, 8.0
    grid = np.geomspace(gamma_min, gamma_max, 384)
    for _ in range(4):
        errors, floors, amplitudes = evaluate(grid)
        best = int(errors.argmin())
        gamma, floor, amp, mse = grid[best], floors[best], amplitudes[best], errors[best]
        grid = np.linspace(grid[max(0, best - 1)], grid[min(len(grid) - 1, best + 1)], 96)
    flags = []
    if math.isclose(gamma, gamma_min) or math.isclose(gamma, gamma_max):
        flags.append("gamma_search_boundary")
    if math.isclose(floor, 0.0, abs_tol=1e-8) or math.isclose(floor, min_y, abs_tol=1e-8):
        flags.append("floor_constraint")
    if math.isclose(amp, 0.0, abs_tol=1e-8):
        flags.append("no_decay_identified")
    return {"gamma": float(gamma), "floor": float(floor), "A": float(amp * n[0] ** gamma),
            "rmse": float(math.sqrt(mse)), "flags": flags}


def describe(history: list[dict], rows: list[dict]) -> dict:
    endpoints = [stage for stage in history if stage["block_index"] is not None and stage["module_type"] == "mlp"]
    if len(endpoints) < 3:
        raise ValueError("depth scaling requires at least three completed blocks")
    depth = endpoints[-1]["block_index"]
    n = np.arange(1, depth + 1, dtype=float)
    if [stage["block_index"] for stage in endpoints] != list(range(1, depth + 1)):
        raise ValueError("missing completed block metrics")
    if [r["stage"] for r in rows] != [stage["stage_name"] for stage in history[1:]]:
        raise ValueError("alignment rows do not match checkpoint stages")
    starts = sorted({start for start in (5, 10, max(10, depth // 2)) if start <= depth - 2} or {1})
    primary = 10 if 10 in starts else starts[0]
    alignment, mse = [], []
    for start in starts:
        inside = n >= start
        for split, mse_key in (("train", "train_embedding_mse"), ("val", "validation_embedding_mse")):
            values = np.array([stage[mse_key] for stage in endpoints])
            mse.append({"split": split, "start": start, "end": depth, **fit_mse(n[inside], values[inside])})
            for module in ("attention", "mlp"):
                c = np.array([r[f"c_{split}"] for r in rows if r["block"] and r["module"] == module], dtype=float)
                alignment.append({"split": split, "module": module, "start": start, "end": depth,
                                  **fit_alignment(n[inside], c[inside])})
    return {"depth": depth, "primary_start": primary, "alignment_fits": alignment, "mse_fits": mse,
            "endpoints": [{key: stage[key] for key in ("block_index", "train_embedding_mse",
                          "validation_embedding_mse", "train_next_token_accuracy",
                          "validation_next_token_accuracy")} for stage in endpoints]}


def plot_study(result: dict, rows: list[dict], destination: Path) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11.5, 7.0), dpi=160, layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2)
    start, depth = result["primary_start"], result["depth"]
    grid = np.geomspace(start, depth, 160)
    n = np.arange(1, depth + 1)
    colors = {"attention": "#70439C", "mlp": "#147D70", "train": "#186BB0", "val": "#B45122"}
    for column, split in enumerate(("train", "val")):
        ax = axes[0, column]
        ax.set_title(f"{'Training' if split == 'train' else 'Validation'} residual alignment")
        for module in ("attention", "mlp"):
            label = "Attention" if module == "attention" else "MLP"
            c = np.array([r[f"c_{split}"] for r in rows if r["block"] and r["module"] == module], dtype=float)
            pos = c > 0
            fit = next(f for f in result["alignment_fits"]
                       if f["start"] == start and f["split"] == split and f["module"] == module)
            ax.loglog(n[pos], c[pos], ".", color=colors[module], markersize=4, alpha=0.65, label=label)
            if fit["p"] is not None:
                ax.loglog(grid, fit["A"] * grid ** -fit["p"], color=colors[module],
                          label=f"{label} fit: p={fit['p']:.2f}")
        ax.set_ylabel("Positive cosine similarity")
        ax.legend(fontsize=8)
        ax = axes[1, column]
        key = "train_embedding_mse" if split == "train" else "validation_embedding_mse"
        fit = next(f for f in result["mse_fits"] if f["start"] == start and f["split"] == split)
        ax.plot(n, [r[key] for r in result["endpoints"]], ".", color=colors[split], markersize=4, label="Measured")
        ax.plot(grid, fit["floor"] + fit["A"] * grid ** -fit["gamma"], color=colors[split],
                label=f"Fit: floor={fit['floor']:.2f}, gamma={fit['gamma']:.2f}")
        ax.set_ylabel("Embedding MSE per token")
        ax.legend(fontsize=8)
    for ax in axes.flat:
        ax.axvline(start, linestyle=":", color="#8492A3", linewidth=1)
        ax.set_xlabel("Block index")
        ax.grid(alpha=0.2)
    fig.suptitle(f"Full-corpus residual fitting | {depth} blocks | fit window {start}–{depth}")
    fig.savefig(destination / "depth_scaling.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--device", default="mps")
    parser.add_argument("--alignment", type=Path, help="Reuse verified cosine measurements for this checkpoint.")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model, tokenizer, ckpt = load_checkpoint(args.checkpoint)
    cfg = model.config
    torch.set_num_threads(cfg.cpu_threads)
    if not cfg.full_corpus or len(model.layers) != int(cfg.initial_mlp) + 2 * cfg.num_transformer_blocks:
        raise ValueError("expected a completed full-corpus checkpoint")
    history = ckpt["history"]
    if args.alignment is None:
        data = load_data(cfg, args.data_dir)
        if data.fingerprint != ckpt["dataset_sha256"] or data.tokenizer != tokenizer:
            raise ValueError("corpus or vocabulary differs from the checkpoint")
        rows = replay_alignment(model, data, history, resolve_device(args.device))
    else:
        with args.alignment.open() as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            row["block"] = int(row["block"]) if row["block"] else None
            for key in ("c_train", "c_val"):
                row[key] = float(row[key]) if row[key] else None
    result = describe(history, rows)
    result.update({"checkpoint": str(args.checkpoint.resolve()), "dataset_sha256": ckpt["dataset_sha256"]})
    with (args.output_dir / "residual_alignment.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    plot_study(result, rows, args.output_dir)
    latest = args.output_dir / "fits.json"
    tmp = latest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(latest)
    print(f"Wrote {latest} and depth_scaling.png")


if __name__ == "__main__":
    main()
