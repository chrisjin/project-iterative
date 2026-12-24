"""Summarize completed fixed-prefix trials and render their figures."""
from __future__ import annotations

import math

import numpy as np

from .local_solver_convergence import atomic_text
from residual_transformer.train import json_record

EARLY_ROUNDS = (2, 5, 10, 20)
QUANTITIES = ("train_rho", "val_rho", "train_c", "val_c")


def describe(values):
    values = np.asarray([v for v in values if v is not None], dtype=float)
    if not len(values):
        return {"n": 0, **dict.fromkeys(("min", "max", "mean", "median", "std", "q25", "q75"))}
    return {"n": len(values), "min": float(values.min()), "max": float(values.max()),
            "mean": float(values.mean()), "median": float(np.median(values)),
            "std": float(values.std(ddof=1)) if len(values) > 1 else None,
            "q25": float(np.quantile(values, 0.25)), "q75": float(np.quantile(values, 0.75))}


def ranks(values):
    values = np.asarray(values)
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    average = np.cumsum(counts) - (counts - 1) / 2
    return average[inverse]


def pearson(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    u, v = x - x.mean(), y - y.mean()
    denom = np.linalg.norm(u) * np.linalg.norm(v)
    return float(np.clip(np.dot(u, v) / denom, -1, 1)) if denom > 0 else None


def spearman(x, y):
    return pearson(ranks(x), ranks(y))


def top_seeds(rows, quantity, n):
    ordered = sorted(rows, key=lambda row: (-row[quantity], row["seed"]))
    tied_cutoff = n < len(rows) and ordered[n - 1][quantity] == ordered[n][quantity]
    return [row["seed"] for row in ordered[:n]], tied_cutoff


def summarize(identity, rows, references, verified):
    seeds, last = identity["seeds"], identity["alternating_iterations"]
    by_key = {(row["seed"], row["iteration"]): row for row in rows}
    expected = {(seed, iteration) for seed in seeds for iteration in range(last + 1)}
    if len(by_key) != len(rows) or set(by_key) != expected:
        raise ValueError("missing or duplicate seed/iteration data")
    finals = sorted((by_key[seed, last] for seed in seeds), key=lambda r: (-r["train_rho"], r["seed"]))
    validation = sorted(finals, key=lambda r: (-r["val_rho"], r["seed"]))
    best = finals[0]
    x, y = [r["train_rho"] for r in finals], [r["val_rho"] for r in finals]
    positive = [value for value in x if value > 0]
    top_n = math.ceil(len(seeds) * 0.25)
    final_top, final_tied = top_seeds(finals, "train_rho", top_n)
    early = {}
    for iteration in EARLY_ROUNDS:
        if iteration >= last:
            continue
        group = [by_key[row["seed"], iteration] for row in finals]
        top, tied = top_seeds(group, "train_rho", top_n)
        overlap = sorted(set(top).intersection(final_top))
        early[str(iteration)] = {"spearman": spearman([r["train_rho"] for r in group], x),
                                 "top_quartile_seeds": top, "overlap_seeds": overlap,
                                 "overlap_count": len(overlap), "final_winner_retained": best["seed"] in top,
                                 "tied_at_cutoff": tied}
    baseline = next(ref for ref in references if ref["same_prefix"])
    train_better = [r for r in finals if r["train_rho"] > baseline["train_rho"]]
    validation_better = [r for r in finals if r["val_rho"] > baseline["val_rho"]]
    gains = [row["train_rho"] - by_key[row["seed"], last - 10]["train_rho"]
             for row in finals] if last >= 10 else []
    return {
        "complete": True, "seeds": seeds, "final_iteration": last, "rows": len(rows),
        "statistics": {key: describe(r[key] for r in finals) for key in QUANTITIES},
        "final_by_train_rho": finals, "original_references": references, "verification": verified,
        "train_val": {"pearson": pearson(x, y), "spearman": spearman(x, y),
                      "train_winner_seed": best["seed"],
                      "train_winner_validation_rank": [r["seed"] for r in validation].index(best["seed"]) + 1,
                      "validation_winner_seed": validation[0]["seed"],
                      "positive_validation_count": sum(v > 0 for v in y)},
        "train_spread": {"positive_count": len(positive), "zero_count": x.count(0),
                         "positive_max_min_ratio": max(positive) / min(positive) if positive else None},
        "baseline_comparison": {"train_better_count": len(train_better),
                                "val_better_count": len(validation_better),
                                "both_better_count": sum(r["val_rho"] > baseline["val_rho"] for r in train_better),
                                "best_train_improvement": best["train_rho"] - baseline["train_rho"],
                                "best_train_over_baseline": best["train_rho"] / baseline["train_rho"]
                                if baseline["train_rho"] > 0 else None},
        "early_screening": {"top_count": top_n, "final_top_seeds": final_top,
                            "final_tied_at_cutoff": final_tied, "rounds": early},
        "solver": {"final_gn_accepted_count": sum(bool(r["gn_accepted"]) for r in finals),
                   "final_qk_iteration_limit_count": sum(r["qk_cg_status"] == "iteration_limit" for r in finals),
                   "final_wv_iteration_limit_count": sum(r["wv_cg_status"] == "iteration_limit" for r in finals),
                   "last_ten_train_rho_gain": describe(gains),
                   "total_solver_seconds": math.fsum(r["cumulative_solver_time_seconds"] for r in finals)},
    }


def plots(directory, rows, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory.mkdir(exist_ok=True)
    finals = summary["final_by_train_rho"]
    seeds = [r["seed"] for r in finals]
    palette = plt.get_cmap("tab20").colors
    colors = {seed: palette[i % len(palette)] for i, seed in enumerate(seeds)}
    same = summary["original_references"][0]
    by_key = {(r["seed"], r["iteration"]): r for r in rows}

    def finish(fig, name):
        fig.savefig(directory / name, dpi=165, bbox_inches="tight")
        plt.close(fig)

    for split, label in (("train", "Training"), ("val", "Validation")):
        fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
        for seed in seeds:
            series = [by_key[seed, t][f"{split}_rho"] for t in range(summary["final_iteration"] + 1)]
            ax.plot(range(len(series)), np.array(series) * 100, color=colors[seed], label=str(seed)[-2:])
        ax.axhline(same[f"{split}_rho"] * 100, color="black", ls="--", lw=1, label="Original B11")
        ax.set(xlabel="Alternating iteration", ylabel=f"{label} residual energy removed (%)", title=label)
        ax.grid(alpha=0.2)
        ax.legend(title="Seed suffix", ncol=4, fontsize=8)
        finish(fig, f"01_{split}_rho.png" if split == "train" else "02_val_rho.png")

    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    x = np.arange(len(seeds))
    for shift, split, color in ((-0.2, "train", "#176887"), (0.2, "val", "#c45129")):
        ax.bar(x + shift, [r[f"{split}_rho"] * 100 for r in finals], width=0.4, color=color,
               label={"train": "Train", "val": "Validation"}[split])
    ax.axhline(0, color="black", lw=0.6)
    ax.set(xticks=x, xticklabels=[str(seed)[-2:] for seed in seeds], xlabel="Seed suffix ordered by train rho",
           ylabel="Residual energy removed (%)", title="Final performance by seed")
    ax.legend()
    finish(fig, "03_final_ranked.png")

    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    for r in finals:
        ax.scatter(r["train_rho"] * 100, r["val_rho"] * 100, color=colors[r["seed"]])
    ax.scatter(same["train_rho"] * 100, same["val_rho"] * 100, color="black", marker="x", label="Original B11")
    ax.axhline(0, color="gray", lw=0.6)
    ax.set(xlabel="Train residual energy removed (%)", ylabel="Validation residual energy removed (%)",
           title="Training and validation at the final iteration")
    ax.legend()
    finish(fig, "04_train_vs_val.png")

    fig, axes = plt.subplots(2, 2, figsize=(9, 7), layout="constrained")
    for iteration, ax in zip(EARLY_ROUNDS, axes.flat, strict=True):
        result = summary["early_screening"]["rounds"].get(str(iteration))
        if result is None:
            ax.set_axis_off()
            continue
        for r in finals:
            ax.scatter(by_key[r["seed"], iteration]["train_rho"] * 100, r["train_rho"] * 100,
                       color=colors[r["seed"]])
        ax.set(xlabel=f"Round {iteration} train rho (%)", ylabel=f"Round {summary['final_iteration']} train rho (%)",
               title=f"Round {iteration} · Spearman {number(result['spearman'], 3)}")
        ax.grid(alpha=0.2)
    finish(fig, "05_early_vs_final.png")


def number(value, precision=6):
    return "—" if value is None else f"{value:.{precision}g}"


def table(headers, rows):
    return ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |",
            *("| " + " | ".join(map(str, row)) + " |" for row in rows)]


def write_report(path, identity, summary):
    final, references = summary["final_by_train_rho"], summary["original_references"]
    best, baseline = final[0], references[0]
    last, n = summary["final_iteration"], len(final)
    spread, relation, compare = summary["train_spread"], summary["train_val"], summary["baseline_comparison"]
    early, solver = summary["early_screening"], summary["solver"]
    ratio = spread["positive_max_min_ratio"]
    gain_ratio = compare["best_train_over_baseline"]
    observed_spread = ("正收益跨度达到至少一个数量级。" if ratio is not None and ratio >= 10 else
                       "正收益之间的跨度小于一个数量级。" if ratio is not None else
                       "没有正收益可用于计算数量级跨度。")
    depth_reading = ("固定在 Block 11 时，原训练的初始化留下了可测的局部收益空间。"
                     if compare["train_better_count"] else "这批候选的训练收益均未超过同前缀原 Block 11。")
    source_config = identity["original_training_config"]
    lines = [
        "# 实验二 · 固定前缀，多随机初始化局部求解", "",
        f"冻结初始 MLP 和前 {identity['prefix_blocks']} 个完整 Block。"
        f"在 {identity['training_device'].upper()} 上对 {n} 个独立 Attention 各求解 {last} 轮，按种子依次占用设备。"
        f"训练包含 {identity['train_tokens']:,} 个 token，验证包含 {identity['val_tokens']:,} 个 token。",
        f"原配置宽度 {source_config['hidden_dim']}，{source_config['num_heads']} 个头，"
        f"上下文 {source_config['context_length']}，micro-batch {source_config['micro_batch_size']}，"
        f"CG 上限 {source_config['cg_max_iter']}、相对容差 {source_config['cg_relative_tolerance']:g}，"
        f"ridge {source_config['ridge_lambda']:g}，GN 初始 damping {source_config['gn_damping']:g}。", "",
        "表中 rho 是残差能量比例，图中换算成百分比。MSE 按 embedding 标量平均。"
        "每轮在原始候选方向上测 c 和理论 alpha，按原训练 float32 接受规则应用步长。"
        "候选 rho 使用训练尝试步长和实际推理的浮点舍入。若拒绝，实际 rho 记为 0。"
        "验证直接复用训练步长，理论验证步长只作诊断。", "",
        "## 1. 初始化敏感性", "",
        f"最终 train rho 范围为 {number(summary['statistics']['train_rho']['min'])} 至 "
        f"{number(summary['statistics']['train_rho']['max'])}。"
        f"{spread['positive_count']} 个正收益候选的最大值为最小正值的 {number(ratio)} 倍，"
        f"另有 {spread['zero_count']} 个零收益候选。{observed_spread}", "",
        "标准差使用样本定义，四分位数使用线性插值。", "",
        *table(["指标", "有效数", "最小", "最大", "平均", "中位数", "标准差", "P25", "P75"], [
            [key, s["n"], *(number(s[k]) for k in ("min", "max", "mean", "median", "std", "q25", "q75"))]
            for key, s in summary["statistics"].items()]), "",
        *table(["Seed", "Train rho", "Val rho", "Train c", "Val c", "应用 alpha", "接受"], [
            [r["seed"], *(number(r[k]) for k in (*QUANTITIES, "alpha_applied")), "是" if r["accepted"] else "否"]
            for r in final]), "",
        "## 2. 原模型对照", "",
        f"同一固定前缀上的原 Block 11 train rho 为 {number(baseline['train_rho'])}。"
        f"{compare['train_better_count']}/{n} 个候选在训练上超过该基准，"
        f"{compare['val_better_count']}/{n} 个在验证上超过，{compare['both_better_count']}/{n} 个同时超过。"
        f"训练第一的 seed {best['seed']} 达到 {number(best['train_rho'])}，"
        f"比基准高 {number(compare['best_train_improvement'])}，"
        f"两者比值为 {number(gain_ratio)}。", "",
        "原模型以已保存投影回放实际更新，训练记录的 rho 保留为独立字段。"
        "Block 13、20、25 各自使用所在深度的前缀，仅供跨深度参考。", "",
        *table(["原 Attention", "前缀 Block", "用途", "Train rho", "Val rho", "Train c", "Val c", "应用 alpha"], [
            [r["block"], r["prefix_blocks"], "受控基准" if r["same_prefix"] else "跨深度参考",
             *(number(r[k]) for k in (*QUANTITIES, "alpha_applied"))] for r in references]), "",
        "## 3. 训练收益与验证收益", "",
        f"最终 train rho 与 val rho 的跨种子 Pearson 为 {number(relation['pearson'])}，"
        f"Spearman 为 {number(relation['spearman'])}，"
        f"{relation['positive_validation_count']}/{n} 个候选验证收益为正。"
        f"训练第一在验证中排第 {relation['train_winner_validation_rank']}，"
        f"其 val rho 为 {number(best['val_rho'])}。验证第一的 seed 为 {relation['validation_winner_seed']}。", "",
        "## 4. 提前筛选", "",
        f"以最终训练收益前 {early['top_count']} 名作为优质候选。"
        "Spearman 用并列平均秩。若前四分之一的截点并列，按 seed 升序决定入选。", "",
        *table(["早期轮数", "与最终 Spearman", f"最终前 {early['top_count']} 名保留数", "保留最终第一", "截点并列"], [
            [iteration, number(e["spearman"]), f"{e['overlap_count']}/{early['top_count']}",
             "是" if e["final_winner_retained"] else "否", "是" if e["tied_at_cutoff"] else "否"]
            for iteration, e in early["rounds"].items()]), "",
        "筛选结果来自同一批种子的回顾性排序。表中的留存数量给出了各轮截断的实际代价。", "",
        "## 5. 对深度收益饱和的解释", "",
        f"第 {last} 轮有 {solver['final_gn_accepted_count']}/{n} 个候选接受了 GN 更新。"
        f"该轮 WV 和最后一次 QK CG 分别有 {solver['final_wv_iteration_limit_count']} 和 "
        f"{solver['final_qk_iteration_limit_count']} 个候选触及迭代上限。"
        f"最后 10 轮 train rho 变化的中位数为 {number(solver['last_ten_train_rho_gain']['median'])}。"
        "CG 停止状态只描述本轮线性系统。交替过程停在固定轮数，严格局部最优仍需更长求解和驻点检验。", "",
        f"{depth_reading}固定前缀下的种子间差异衡量有限预算的局部求解对初始化的敏感性。"
        "跨深度的饱和程度还取决于剩余残差和各层前缀。单个固定深度无法估计局部求解质量在整体饱和中的贡献。", "",
        "## 复核与产物", "",
        "原训练目录文件、内存中的原模型权重、固定 Train/Validation 张量和落盘缓存均通过实验前后指纹核验。"
        "拒绝的原始候选输出按 train、val 各自的有效 token 顺序保存在 checkpoints 中。"
        "测试划分未执行编码、拟合或评估。", "",
        "- [实际配置](experiment_config.yaml)",
        "- [逐轮数据](metrics.csv)",
        "- [结构化汇总](summary.json)",
        "- [求解日志](experiment.log)",
        "- [训练轨迹](plots/01_train_rho.png) · [验证轨迹](plots/02_val_rho.png)",
        "- [最终柱状图](plots/03_final_ranked.png) · [训练与验证散点图](plots/04_train_vs_val.png) · [早期筛选散点图](plots/05_early_vs_final.png)",
    ]
    atomic_text(path, "\n".join(lines) + "\n")


def complete_analysis(output, identity, rows, references, verified):
    summary = summarize(identity, rows, references, verified)
    plots(output / "plots", rows, summary)
    write_report(output / "analysis_zh.md", identity, summary)
    atomic_text(output / "summary.json", json_record(summary))
