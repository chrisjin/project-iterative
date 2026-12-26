"""Validate completed experiment-six artifacts and regenerate the Chinese report."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import math
from pathlib import Path

import numpy as np
import yaml

from experiments.objective_ablation import atomically, load, write_json, write_text
from experiments.objective_ablation_core import COUNTS, GROUPS, PARAMETERS, tensor_sha

BOOTSTRAP_SEED = 42
BLOCK = 512
DRAWS = 10_000


def paired_comparisons(correct: dict[str, np.ndarray], *, block: int = BLOCK, draws: int = DRAWS,
                       seed: int = BOOTSTRAP_SEED) -> list[dict]:
    n = len(correct["B"])
    if not 1 <= block <= n or any(correct[group].shape != (n,) for group in GROUPS):
        raise ValueError("Expected aligned correctness vectors and a valid block size")
    vectors = np.stack((correct["C"].astype(np.int32) - correct["B"],
                        correct["D"].astype(np.int32) - correct["C"]))
    generator = np.random.default_rng(seed)
    starts = generator.integers(0, n - block + 1, size=(draws, math.ceil(n / block)))
    ends = starts + block
    ends[:, -1] = starts[:, -1] + (n % block or block)
    prefix = np.pad(vectors.cumsum(axis=1), ((0, 0), (1, 0)))
    estimates = (prefix[:, ends] - prefix[:, starts]).sum(axis=2) * (100 / n)
    intervals = np.percentile(estimates, [2.5, 97.5], axis=1)
    index_sha = hashlib.sha256(starts.astype("<i8").tobytes()).hexdigest()
    return [{"comparison": name, "wrong_to_right": int((vector == 1).sum()),
             "right_to_wrong": int((vector == -1).sum()), "net_correct": int(vector.sum()),
             "change_pp": float(vector.mean() * 100), "ci95_low_pp": float(intervals[0, i]),
             "ci95_high_pp": float(intervals[1, i]), "targets": n,
             "block_length": block, "draws": draws, "seed": seed, "shared_sample_sha256": index_sha}
            for i, (name, vector) in enumerate(zip(("C-B", "D-C"), vectors))]


def write_csv(path: Path, rows: list[dict]) -> None:
    columns = list(dict.fromkeys(key for row in rows for key in row))
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    write_text(path, output.getvalue())


def flat(prefix: str, fields: dict | None) -> dict:
    return {f"{prefix}_{key}": val for key, val in (fields or {}).items()}


def load_group(run: Path, group: str, config: dict) -> tuple[dict, dict]:
    directory = run / f"group_{group}"
    last = load(directory / "last.pt")
    best = load(directory / "best.pt")
    progress, count = last["progress"], config["budget"]["epochs"]
    rows = progress["rows"]
    if (not progress["complete"] or progress["group"] != group
            or progress["config_sha"] != config["resume_sha256"] or len(rows) != count + 1
            or last["scheduler"]["completed"] != config["steps_per_group"]
            or len(progress["updates"]) != config["steps_per_group"]):
        raise ValueError(f"{group}: group has not fully completed this run")
    final = rows[-1]
    selected = max(rows[1:], key=lambda row: row["validation"]["correct"])
    if (selected["epoch"], selected["step"], selected["validation"]) != (
            best["epoch"], best["step"], best["validation"]):
        raise ValueError(f"{group}: mismatched best checkpoint metadata")
    for name, tensor in best["model"].items():
        if not tensor.equal(progress["best"]["model"][name]):
            raise ValueError(f"{group}: mismatched best checkpoint weights {name}")
    with np.load(directory / "validation_tokens.npz", allow_pickle=False) as archive:
        tokens = dict(archive)
    n = COUNTS["val"]
    if (set(tokens) != {"true_id", "predicted_id", "ce", "correct"}
            or any(vector.shape != (n,) for vector in tokens.values())
            or tokens["correct"].dtype != np.bool_ or not np.isfinite(tokens["ce"]).all()
            or not np.array_equal(tokens["correct"], tokens["true_id"] == tokens["predicted_id"])
            or tokens["correct"].sum() != final["validation"]["correct"]
            or not math.isclose(tokens["ce"].mean(dtype=np.float64), final["validation"]["ce"], rel_tol=2e-6)
            or (tokens["predicted_id"] < 0).any() or (tokens["predicted_id"] >= 66).any()):
        raise ValueError(f"{group}: invalid validation token archive")
    updates = progress["updates"]
    for epoch, row in enumerate(rows[1:], start=1):
        if (row["epoch"] != epoch or row["step"] != config["steps_per_epoch"] * epoch
                or row["train_online"]["tokens"] != COUNTS["train"] or row["validation"]["tokens"] != n):
            raise ValueError(f"{group}: invalid epoch {epoch} record")
    if ([item["step"] for item in updates] != list(range(1, len(updates) + 1))
            or sum(item["tokens"] for item in updates) != config["targets_per_group"]
            or final["train_static"]["tokens"] != COUNTS["train"]
            or progress["selected_train"]["tokens"] != COUNTS["train"]):
        raise ValueError(f"{group}: invalid step or static coverage")
    return progress, tokens


def plot_all(run: Path, groups: dict[str, dict], config: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir = run / "plots"
    plot_dir.mkdir(exist_ok=True)
    colors = {"B": "#0072B2", "C": "#D55E00", "D": "#008064"}
    styles = {"validation": "-", "train_online": "--", "train_static": "o"}
    names = {"validation": "Validation", "train_online": "Train online", "train_static": "Train static"}
    epochs = config["budget"]["epochs"]

    def finish(fig, filename: str) -> None:
        fig.tight_layout()
        atomically(plot_dir / f"{filename}.png", lambda stream: fig.savefig(stream, format="png", dpi=160))
        plt.close(fig)

    def style(ax, label: str) -> None:
        ax.set(xlim=(0, epochs), xlabel="Epoch", ylabel=label)
        ax.set_xticks(np.arange(0, epochs + 1, 5))
        ax.grid(alpha=.2)

    def series(ax, metric: str, splits: tuple, scale: float = 1) -> None:
        for group, progress in groups.items():
            for split in splits:
                points = {r["epoch"]: r[split][metric] for r in progress["rows"]
                          if split in r and r[split].get(metric) is not None}
                if split == "train_static" and progress["selected_train"].get(metric) is not None:
                    points[progress["best"]["epoch"]] = progress["selected_train"][metric]
                if points:
                    values = sorted(points.items())
                    ax.plot([e for e, _ in values], [v * scale for _, v in values],
                            styles[split], color=colors[group], label=f"{group} {names[split]}", markersize=4)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    series(ax, "accuracy", ("validation",), 100)
    ax.axhline(config["historical_A"]["val_accuracy"] * 100, color=".4", linestyle=":", label="Historical A")
    style(ax, "Validation top-1 accuracy (%)")
    ax.legend()
    finish(fig, "validation_accuracy")

    for metric, label in (("mse_e0", "Fixed-E₀ MSE / scalar"), ("ce", "Cross entropy (nats / character)")):
        fig, ax = plt.subplots(figsize=(10, 4.8))
        series(ax, metric, tuple(styles))
        if metric == "mse_e0":
            moving = groups["D"]["rows"]
            ax.plot([r["epoch"] for r in moving], [r["validation"]["mse_current_e"] for r in moving],
                    ":", color=colors["D"], label="D validation MSE to current E")
        style(ax, label)
        ax.legend(ncol=3, fontsize=8)
        finish(fig, "loss_" + metric)

    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    for group, progress in groups.items():
        static = {r["epoch"]: r["train_static"] for r in progress["rows"] if "train_static" in r}
        static[progress["best"]["epoch"]] = progress["selected_train"]
        x = sorted(static)
        for ax, key, scale in zip(axes, ("accuracy", "mse_e0", "ce"), (100, 1, 1)):
            sign = -1 if key == "accuracy" else 1
            gaps = [sign * scale * (progress["rows"][e]["validation"][key] - static[e][key]) for e in x]
            ax.plot(x, gaps, "o-", color=colors[group], label=group, markersize=4)
    for ax, label in zip(axes, ("Train − val accuracy (pp)", "Val − train E₀ MSE", "Val − train CE")):
        style(ax, label)
        ax.axhline(0, color=".6", linewidth=.7)
    axes[0].legend()
    finish(fig, "generalization_gaps")

    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    for group, progress in groups.items():
        updates = progress["updates"]
        x = np.asarray([r["step"] for r in updates]) / config["steps_per_epoch"]
        axes[0].plot(x, [r["grad_norm"] for r in updates], color=colors[group], alpha=.28, linewidth=.5)
        rows = progress["rows"][1:]
        axes[0].plot([r["epoch"] for r in rows], [r["mean_grad_norm"] for r in rows],
                     color=colors[group], label=group, linewidth=1.5)
        axes[1].plot([r["epoch"] for r in rows], [100 * r["clip_fraction"] for r in rows],
                     color=colors[group], label=group)
    axes[0].set_yscale("symlog", linthresh=1)
    axes[0].axhline(config["budget"]["clip"], color=".5", linestyle=":")
    axes[0].legend()
    axes[2].plot(x, [r["lr"] for r in updates], color=".25")
    for ax, label in zip(axes, ("Pre-clip global gradient norm", "Clipped updates (%)", "Learning rate")):
        style(ax, label)
    finish(fig, "gradients_and_lr")


def report(summary: dict, config: dict) -> str:
    def metric(value: float | None, places: int = 6) -> str:
        return f"{value:.{places}f}" if value is not None else "—"

    historical = summary["historical_A"]
    lines = ["# 实验六｜Embedding MSE 是否限制下一字符预测？", "",
             "| 组与检查点 | 划分 | Accuracy | 正确 / 总数 | E₀ MSE / scalar | 当前 E MSE / scalar "
             "| CE（nats/char） | BPC | PPL | 可训练标量 | 更新至该轮 h | 组总计 h |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for split, label in (("train", "Train"), ("val", "Validation")):
        count, n = historical.get(f"{split}_correct"), historical.get(f"{split}_tokens")
        accuracy = historical.get(f"{split}_accuracy")
        cells = ["A · 实验五 D Block 30", label, f"{accuracy:.4%}" if accuracy is not None else "—",
                 f"{count:,} / {n:,}" if count is not None else "—",
                 metric(historical.get(f"{split}_mse_e0")), "—", "—", "—", "—", "—", "—", "—"]
        lines.append("| " + " | ".join(cells) + " |")
    for group in GROUPS:
        row = summary["groups"][group]
        for checkpoint, label in (("final", "最终"), ("best", "最佳")):
            entry = row[checkpoint]
            for split, name in (("train", "Train"), ("validation", "Validation")):
                r = entry[split]
                cells = [f"{group} · {label} epoch {entry['epoch']}", name, f"{r['accuracy']:.4%}",
                         f"{r['correct']:,} / {r['tokens']:,}", metric(r["mse_e0"]), metric(r["mse_current_e"]),
                         metric(r["ce"]), metric(r["bpc"]), metric(r["ppl"], 3),
                         f"{row['parameters']:,}", metric(entry["update_seconds"] / 3600, 3),
                         metric(row["active_seconds"] / 3600, 3)]
                lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "Train 行均为冻结当前权重后的全训练集复评。组总计包括更新和评估，检查点写盘与中断间隔另计。"
              f"历史 A 来自 `{historical['source']}`。"]
    if "candidate_solver_seconds" in historical:
        lines.append(f"实验五原表所列候选求解耗时为 {historical['candidate_solver_seconds'] / 3600:.3f} 小时，"
                     "其计时范围从共同的 Block 15 开始。")
    lines += ["", "## 第 30 轮的配对比较", "",
              "| 比较 | 错→对 | 对→错 | 净正确数 | 准确率变化（百分点） | 95% 区间（百分点） |",
              "|---|---:|---:|---:|---:|---:|"]
    for r in summary["paired"]:
        lines.append(f"| {r['comparison']} | {r['wrong_to_right']:,} | {r['right_to_wrong']:,} | "
                     f"{r['net_correct']:+,} | {r['change_pp']:+.4f} | "
                     f"[{r['ci95_low_pp']:+.4f}, {r['ci95_high_pp']:+.4f}] |")
    lines += ["", f"按验证原序抽取连续 {BLOCK} 个目标的重叠移动分块，共 {DRAWS:,} 次，种子 {BOOTSTRAP_SEED}。"
              "两项比较共用抽样索引，将每次拼接截到原验证长度。区间只覆盖该段语料的抽样波动，"
              "训练种子和重复使用验证集带来的不确定性未计入。"]
    primary, secondary = summary["paired"]
    b_a = summary["historical_B_minus_A_pp"]
    best_cb = summary["best_C_minus_B_pp"]
    best_dc = summary["best_D_minus_C_pp"]
    same_direction = np.sign(best_cb) == np.sign(primary["change_pp"])
    end_vs_best = {
        group: (info["final"]["validation"]["accuracy"] - info["best"]["validation"]["accuracy"]) * 100
        for group, info in summary["groups"].items()
    }
    lines += ["", "## 判读", "",
              f"- **C − B。** 固定共享 E，在同一 AdamW 预算下，交叉熵使最终准确率变化 "
              f"{primary['change_pp']:+.4f} 个百分点。各取最佳轮时差值为 {best_cb:+.4f} 个百分点，"
              f"与最终轮的方向{'一致' if same_direction else '不同'}。从各自峰值到终点，"
              f"B 和 C 分别变化 {end_vs_best['B']:+.4f} 和 {end_vs_best['C']:+.4f} 个百分点。"
              "最佳轮由验证集选出，仅作探索性参考。",
              f"- **D − C。** 允许共享 E 训练后，最终准确率变化 {secondary['change_pp']:+.4f} 个百分点，"
              f"各取最佳轮时变化 {best_dc:+.4f} 个百分点。D 从峰值到终点变化 {end_vs_best['D']:+.4f} 个百分点。"
              "该变化同时包含输入表示和输出分类向量的更新。",
              f"- **B − A。** B 的最终准确率变化 {b_a:+.4f} 个百分点。历史对照的优化器、冻结方式、"
              "更新尺度和训练预算均有差异，历史差值只作描述性参考。"]
    if primary["ci95_low_pp"] > 0:
        recommendation = "当前配对区间全为正，后续优先核验目标函数，先看固定 E 下的结果能否跨种子复现。"
    elif primary["ci95_high_pp"] < 0:
        recommendation = "当前配对区间全为负，先核验两种目标的优化动态和训练预算，再判断固定 E 下的目标函数作用。"
    elif (b_a > 0 and b_a + primary["change_pp"] > 0 and
          min(b_a, b_a + primary["change_pp"]) > max(abs(primary["ci95_low_pp"]), abs(primary["ci95_high_pp"]))):
        recommendation = "两组均高于历史 A，且各自历史差值大于 C − B 区间的绝对幅度。后续优先研究训练方式。"
    elif max(v["final"]["validation"]["accuracy"] for v in summary["groups"].values()) <= historical["val_accuracy"]:
        recommendation = "三个终点均未超过历史 A，先排查优化稳定性和共同架构。"
    else:
        recommendation = "当前证据不足以明确给目标函数或训练方式排序。后续可先复核优化动态，再增加训练种子。"
    lines += ["", recommendation, "",
              "结论仅适用于当前学习率、温度、架构和单个训练种子。实验无法确定任一目标的理论上限，"
              "逐层最小二乘下的表现需要独立验证。", "", "## 复制、置信度与优化诊断", "",
              "| 组 | 检查点 | Val logits RMS | Val 平均最大概率 | Val 复制输入比例 | E 行范数均值 | E 相对漂移 |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for group in GROUPS:
        info = summary["groups"][group]
        for label, stage in (("step 0", "initial"), ("warmup 结束", "warmup"), ("最终", "final")):
            entry = info[stage]
            val, emb = entry["validation"], entry["embedding"]
            lines.append(f"| {group} | {label} | {val['logits_rms']:.5f} | {val['max_probability']:.4%} | "
                         f"{val['copy_rate']:.4%} | {emb['row_norm_mean']:.5f} | {emb['relative_e0_drift']:.4%} |")
    lines.append("")
    for group in GROUPS:
        g = summary["groups"][group]
        field = "mse_e0" if group == "B" else "ce"
        start, final = g["initial"]["train"][field], g["final"]["train"][field]
        end_val = g["final"]["validation"]["accuracy"]
        copy_rate = g["final"]["validation"]["copy_rate"]
        warmup_copy = g["warmup"]["validation"]["copy_rate"]
        recent_change = (end_val - g["late_validation_accuracy"]) * 100
        observation = ""
        if final >= start or end_val <= g["initial"]["validation"]["accuracy"]:
            observation = " 静态训练目标或验证准确率未较初始改善，终点应结合收敛限制解读。"
        elif final < g["best"]["train"][field] and end_vs_best[group] < 0:
            observation = " 最佳轮之后，静态训练目标继续下降，验证准确率回落。"
        lines.append(f"- {group} 的静态训练目标从 {start:.5f} 变为 {final:.5f}。"
                     f"验证复制率从 warmup 结束的 {warmup_copy:.2%} 变为 {copy_rate:.2%}，"
                     f"裁剪前梯度范数的轮均值从首轮 {g['first_grad']:.4f} 变为末轮 {g['last_grad']:.4f}，"
                     f"全程裁剪比例 {g['clip_fraction']:.2%}。最后五轮的验证准确率变化 "
                     f"{recent_change:+.3f} 个百分点。"
                     f"训练更新吞吐 {g['tokens_per_second']:,.0f} 目标/秒。{observation}")
    difference = summary["groups"]["D"]["final"]["validation"]["copy_rate"] - summary["groups"]["C"]["final"]["validation"]["copy_rate"]
    mostly_clipped = [group for group in GROUPS if summary["groups"][group]["clip_fraction"] >= .99]
    if mostly_clipped:
        lines.append(f"- {'、'.join(mostly_clipped)} 有至少 99% 的更新触发裁剪，"
                     "这些组送入 AdamW 的梯度范数大多受共同阈值约束。")
    runtime = config["runtime"]
    lines += ["", f"D 相比 C 的最终复制率变化 {difference * 100:+.2f} 个百分点。"
              "复制率、梯度和曲线用于描述共同出现的训练现象。D 对当前 E 的 MSE 随目标表移动，单独呈现。",
              "", "## 运行口径", "",
              f"{runtime['device']} · {runtime['hardware']} · PyTorch {runtime['torch']} · float32。"
              f"每组 {config['steps_per_group']:,} 次更新、{config['targets_per_group']:,} 个有效目标，"
              f"micro-batch 为 {config['micro_batch_windows']} 窗。"
              f"PyTorch 确定性算法设置为 `{runtime['deterministic_algorithms']}`。",
              "验证逐轮全量评估。泛化间隙使用 step 0、最终和最佳轮的静态训练复评。"
              "逐轮训练损失曲线另画在线均值，计算时权重在 epoch 内持续更新。",
              "", "结果文件为 `metrics.csv`、`step_gradients.csv`、`validation_tokens.npz`、"
              "`paired_comparison.csv`、`summary.json` 及 `plots/`。", ""]
    return "\n".join(lines)


def analyze(run: Path) -> None:
    config = yaml.safe_load((run / "experiment_config.yaml").read_text())
    groups, archive, correct, metrics, update_records = {}, {}, {}, [], []
    historical = config["historical_A"]
    metrics.append({"group": "A", "record_type": "historical", "block": 30,
                    **{f"train_static_{k[6:]}": v for k, v in historical.items() if k.startswith("train_")},
                    **{k: v for k, v in historical.items() if k.startswith("val_")}})
    summary = {"groups": {}, "historical_A": historical, "runtime": config["runtime"]}
    for group in GROUPS:
        progress, tokens = load_group(run, group, config)
        groups[group] = progress
        if "true_id" not in archive:
            import torch
            if tensor_sha(torch.from_numpy(tokens["true_id"])) != config["data"]["val_target_sha256"]:
                raise ValueError("Validation targets differ from the original corpus windows")
            archive["true_id"] = tokens["true_id"]
        if not np.array_equal(archive["true_id"], tokens["true_id"]):
            raise ValueError(f"{group}: validation targets differ from B")
        for key in ("predicted_id", "correct", "ce"):
            archive[f"{group}_{key}"] = tokens[key]
        correct[group] = tokens["correct"]
        best_epoch = progress["best"]["epoch"]
        steps = progress["updates"]
        for row in progress["rows"]:
            static = progress["selected_train"] if row["epoch"] == best_epoch else row.get("train_static")
            metrics.append({"group": group, "record_type": "epoch" if row["epoch"] else "initial",
                            "epoch": row["epoch"], "step": row["step"], "is_best": row["epoch"] == best_epoch,
                            "parameters": PARAMETERS[group], "clip_fraction": row.get("clip_fraction"),
                            "mean_grad_norm": row.get("mean_grad_norm"), "first_lr": row.get("first_lr"),
                            "last_lr": row.get("last_lr"), "update_seconds": row.get("update_seconds"),
                            **flat("train_static", static), **flat("train_online", row.get("train_online")),
                            **flat("val", row["validation"]), **flat("embedding", row["embedding"])})
        warmup = progress["warmup"]
        metrics.append({"group": group, "record_type": "warmup", "step": warmup["step"],
                        **flat("val", warmup["validation"]), **flat("embedding", warmup["embedding"])})
        update_records.extend({"group": group, **step} for step in steps)
        entry = {"parameters": PARAMETERS[group], "update_seconds": progress["train_seconds"],
                 "evaluation_seconds": progress["evaluation_seconds"],
                 "active_seconds": progress["train_seconds"] + progress["evaluation_seconds"],
                 "clip_fraction": sum(r["clipped"] for r in steps) / len(steps),
                 "tokens_per_second": sum(r["tokens"] for r in steps) / progress["train_seconds"],
                 "late_validation_accuracy": progress["rows"][-6]["validation"]["accuracy"],
                 "first_grad": progress["rows"][1]["mean_grad_norm"],
                 "last_grad": progress["rows"][-1]["mean_grad_norm"], "warmup": warmup}
        for label, index in (("initial", 0), ("final", -1), ("best", best_epoch)):
            row = progress["rows"][index]
            entry[label] = {"epoch": row["epoch"], "step": row["step"], "validation": row["validation"],
                            "train": progress["selected_train"] if label == "best" else row["train_static"],
                            "update_seconds": sum(r["seconds"] for r in steps[:row["step"]]),
                            "embedding": row["embedding"]}
        summary["groups"][group] = entry
    summary["paired"] = paired_comparisons(correct)
    a, b, c, d = historical, *(summary["groups"][g] for g in GROUPS)
    summary["historical_B_minus_A_pp"] = (b["final"]["validation"]["accuracy"] - a["val_accuracy"]) * 100
    summary["best_C_minus_B_pp"] = (c["best"]["validation"]["accuracy"] - b["best"]["validation"]["accuracy"]) * 100
    summary["best_D_minus_C_pp"] = (d["best"]["validation"]["accuracy"] - c["best"]["validation"]["accuracy"]) * 100
    plot_all(run, groups, config)
    write_csv(run / "metrics.csv", metrics)
    write_csv(run / "step_gradients.csv", update_records)
    write_csv(run / "paired_comparison.csv", summary["paired"])
    atomically(run / "validation_tokens.npz", lambda stream: np.savez_compressed(stream, **archive))
    write_json(run / "summary.json", summary)
    write_text(run / "analysis_zh.md", report(summary, config))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    analyze(parser.parse_args().run)


if __name__ == "__main__":
    main()
