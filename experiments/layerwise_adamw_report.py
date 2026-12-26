"""Plots and Chinese results report generated from experiment-seven records."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .objective_ablation import write_json, write_text

COLORS = {"A": "#126E82", "B": "#D56839", "C": "#2C8A66", "D_best": "#6A4D9B", "D_last": "#726E79",
          "LS": "#126E82", "AdamW": "#D56839", "N-gram": "#303645"}


def read_csv(path):
    import csv
    if not path.exists():
        return []
    with path.open() as stream:
        return list(csv.DictReader(stream))


def values(rows, key):
    return np.array([float(row[key]) if row.get(key) not in (None, "") else np.nan for row in rows])


def traces(rows, x, y, group="group"):
    result = {}
    for label in dict.fromkeys(row[group] for row in rows):
        subset = [row for row in rows if row[group] == label]
        result[label] = values(subset, x), values(subset, y)
    return result


def draw(directory, name, title, xlabel, ylabel, series, *, scale=None, zero=False, scatter=False,
         ticks=None, logarithmic_limit=1e-4):
    fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    for label, (x, y) in series.items():
        color = COLORS.get(label)
        if scatter:
            ax.scatter(x, y, label=label, color=color, s=22, alpha=0.75)
        else:
            ax.plot(x, y, label=label, color=color, linewidth=1.5, marker="o", markersize=3)
    if zero:
        ax.axhline(0, color="#707783", linewidth=0.75)
    if scale == "symlog":
        ax.set_yscale(scale, linthresh=logarithmic_limit)
    elif scale == "logx":
        ax.set_xscale("log", base=2)
    if ticks:
        ax.set_xticks(range(len(ticks)), ticks, rotation=35, ha="right")
    if series:
        ax.legend(frameon=False, fontsize=9)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.grid(alpha=0.22)
    fig.savefig(directory / f"{name}.png", dpi=150)
    plt.close(fig)


def time_panel(directory, fixed, metric, title):
    names = list(dict.fromkeys(row["name"] for row in fixed))
    if not names:
        return
    fig, axes = plt.subplots((len(names) + 1) // 2, 2, figsize=(11, 2.05 + 1.6 * len(names)), layout="constrained")
    for i, ax in enumerate(np.asarray(axes).flatten()):
        if i >= len(names):
            ax.set_visible(False)
            continue
        label = names[i]
        rows = [r for r in fixed if r["name"] == label]
        series = traces(rows, "solver_seconds", metric)
        for group, (x, y) in series.items():
            ax.plot(x / 60, y, color=COLORS[group], label=group)
        if len(series) == 2:
            ax.axvline(min(x[-1] for x, _ in series.values()) / 60, linestyle=":", color="#505965")
        ax.set(title=label, xlabel="Solver minutes", ylabel="MSE")
        ax.grid(alpha=0.19)
        if i == 0:
            ax.legend(frameon=False)
    fig.suptitle(title)
    fig.savefig(directory / f"{metric}_vs_solver_time.png", dpi=150)
    plt.close(fig)


def make_plots(directory, fixed, final, directions, combined, models, depth, deletions, contexts, ngrams, predictions):
    for split in ("train", "val"):
        time_panel(directory, fixed, f"{split}_mse", f"Fixed-prefix {split} MSE by measured solve time")
    if final:
        labels = list(dict.fromkeys(row["name"] for row in final))
        for row in final:
            row["plot_index"] = labels.index(row["name"])
        for split in ("train", "val"):
            draw(directory, f"fixed_{split}_rho", f"Fixed-prefix {split} residual reduction",
                 "Module", "Committed rho", traces(final, "plot_index", f"{split}_rho"), zero=True,
                 scale="symlog", ticks=labels)
        for index, rows in enumerate((directions, combined)):
            metric = "direction_similarity" if index == 0 else "extra_rho"
            series = {split: (np.arange(len(rows)), values(rows, f"{split}_{metric}")) for split in ("train", "val")}
            draw(directory, metric, "Candidate direction cosine" if index == 0 else "Gain over best single direction",
                 "Module", "Cosine" if index == 0 else "Additional rho", series, zero=True,
                 ticks=[r["name"] for r in rows])
    blocks = [r for r in depth if r["module_type"] == "mlp" or r["module_index"] == 0]
    for split in ("train", "val"):
        for stat in ("mse", "accuracy"):
            key = f"{split}_{stat}"
            draw(directory, f"{key}_by_depth", f"{split.capitalize()} {stat} by depth", "Block", stat.upper(),
                 traces(blocks, "block_index", key))
    for kind in ("attention", "mlp"):
        for split in ("train", "val"):
            rows = [r for r in depth if r["module_type"] == kind and r["block_index"] > 0]
            draw(directory, f"{kind}_{split}_rho", f"{kind.capitalize()} {split} rho",
                 "Block", "Direct rho", traces(rows, "block_index", f"{split}_rho"), scale="symlog", zero=True)
    for stat in ("mse", "accuracy"):
        rows = [{**r, "gap": r[f"val_{stat}"] - r[f"train_{stat}"]} for r in blocks]
        draw(directory, f"{stat}_generalization_gap", f"Validation minus training {stat}", "Block", "Gap",
             traces(rows, "block_index", "gap"), zero=True)
    ks = np.array([1, 2, 3, 5, 10])
    draw(directory, "top_k", "Validation Top-k accuracy", "k", "Accuracy",
         {r["group"]: (ks, np.array([r[f"top_{k}"] for k in ks])) for r in models})
    ranks = np.arange(1, 67)
    draw(directory, "rank_cdf", "Validation target rank distribution", "Rank", "Cumulative fraction",
         {group: (ranks, np.searchsorted(np.sort(terms["target_rank"]), ranks, side="right") / len(terms["target_rank"]))
          for group, terms in predictions.items()})
    end = [r for r in depth if r["group"].startswith("D_")]
    for metric in ("rho", "mse", "accuracy"):
        series = {f"{g} {split}": (values(rows, "module_index"), values(rows, f"{split}_{metric}"))
                  for g in ("D_best", "D_last") if (rows := [r for r in end if r["group"] == g])
                  for split in ("train", "val")}
        draw(directory, f"end_to_end_{metric}", f"End-to-end replay {metric}", "Module", metric.upper(), series,
             scale="symlog" if metric == "rho" else None, zero=metric == "rho")
    draw(directory, "direct_vs_ablation", "Direct MSE gain and deletion importance", "Direct MSE gain",
         "Final MSE change after deletion", traces(deletions, "direct_gain", "ablation_importance"),
         zero=True, scatter=True, scale="symlog")
    for kind in ("attention", "mlp"):
        rows = [r for r in deletions if r["module_type"] == kind]
        for metric in ("ablation_importance", "accuracy_importance"):
            draw(directory, f"delete_{kind}_{metric}", f"Deleting one {kind} module", "Block", metric.replace("_", " "),
                 traces(rows, "block_index", metric), scale="symlog", zero=True)
    series = traces(contexts, "k", "accuracy")
    draw(directory, "visible_context_accuracy", "Accuracy by visible suffix length", "Visible characters",
         "Accuracy", series, scale="logx")
    draw(directory, "context_vs_ngram", "Model accuracy and train-count N-gram backoff", "Visible characters",
         "Accuracy", {**series, "N-gram": (values(ngrams, "k"), values(ngrams, "accuracy"))}, scale="logx")


def average_ranks(values):
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    ends = counts.cumsum()
    return (ends - (counts - 1) / 2)[inverse]


def correlation(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 1 and np.std(a) and np.std(b) else None


def collaboration_summary(depth, deletions):
    result = {}
    for group in dict.fromkeys(row["group"] for row in depth):
        rows = [r for r in depth if r["group"] == group]
        ablations = [r for r in deletions if r["group"] == group]
        direct, importance = values(ablations, "direct_gain"), values(ablations, "ablation_importance")
        sections = {}
        for split in ("train", "val"):
            gains = [r[f"{split}_direct_gain"] for r in rows if r["module_index"] > 0]
            streak = longest = 0
            for gain in gains:
                streak = streak + 1 if gain < 0 else 0
                longest = max(longest, streak)
            initial_gain = rows[0][f"{split}_mse"] - rows[-1][f"{split}_mse"]
            sections[split] = dict(negative_modules=sum(1 for gain in gains if gain < 0), longest_negative_run=longest,
                                  max_mse_increase=max(0.0, -min(gains)), last_6_total_gain=sum(gains[-6:]),
                                  last_6_share=float(sum(gains[-6:]) / initial_gain) if initial_gain else None,
                                  distributions={k: {metric: float(function(series)) for metric, function in
                                                     (("min", np.min), ("median", np.median), ("max", np.max))}
                                                 for k in ("attention", "mlp")
                                                 if len(series := [r[f"{split}_direct_gain"] for r in rows
                                                                   if r["module_type"] == k])})
        result[group] = {**sections, "pearson": correlation(direct, importance),
                         "spearman": correlation(average_ranks(direct), average_ranks(importance)),
                         "negative_direct_positive_ablation": int(((direct < 0) & (importance > 1e-6)).sum()),
                         "categories": dict(Counter(r["category"] for r in ablations)),
                         "categories_by_type": {k: dict(Counter(r["category"] for r in ablations if r["module_type"] == k))
                                                for k in ("attention", "mlp")}}
    return result


def fmt(value, precision=6):
    if value is None or value == "":
        return "unavailable"
    return f"{float(value):.{precision}f}"


def pct(value):
    return f"{100 * float(value):.4f}%" if value is not None else "unavailable"


def table(headers, rows):
    return ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |",
            *["| " + " | ".join(map(str, row)) + " |" for row in rows]]


def report(run: Path, models, depth, deletions, contexts, ngrams, paired, predictions):
    path = run / "phase_A"
    fixed = read_csv(path / "fixed_prefix_metrics.csv")
    comparisons = read_csv(path / "solver_comparison.csv")
    final = [row for row in comparisons if row["comparison"] == "budget_end"]
    directions = read_csv(path / "direction_similarity.csv")
    combined = read_csv(path / "combined_direction_metrics.csv")
    collaboration = collaboration_summary(depth, deletions)
    local, trajectories = [], []
    for direction, combo in zip(directions, combined, strict=True):
        name = direction["name"]
        solved = {r["group"]: r for r in final if r["name"] == name}
        ls, adam = solved["LS"], solved["AdamW"]
        local.append([name, ls["train_rho"], adam["train_rho"], ls["val_rho"], adam["val_rho"],
                      direction["train_direction_similarity"], combo["val_combined_rho"]])
        trajectories.append({"name": name, "adam_minus_ls_train_mse": float(adam["train_mse"]) - float(ls["train_mse"]),
                             "adam_minus_ls_val_mse": float(adam["val_mse"]) - float(ls["val_mse"]),
                             "train_direction_cosine": float(direction["train_direction_similarity"])
                             if direction["train_direction_similarity"] else None,
                             "val_combination_extra_rho": float(combo["val_extra_rho"]) if combo["val_extra_rho"] else None})
    budgets = {}
    for group in ("LS", "AdamW"):
        trends = []
        for name in dict.fromkeys(r["name"] for r in fixed):
            rows = [r for r in fixed if r["name"] == name and r["group"] == group]
            trends.append({"module": name, "last_5_train_mse_improvement":
                           float(rows[max(0, len(rows) - 6)]["train_mse"]) - float(rows[-1]["train_mse"])})
        budgets[group] = trends
    depth_gaps = {}
    for group in ("A", "B", "C"):
        g = {r["block_index"]: r["val_accuracy"] for r in depth if r["group"] == group and
             (r["module_type"] == "mlp" or r["module_index"] == 0)}
        d = {r["block_index"]: r["val_accuracy"] for r in depth if r["group"] == "D_best" and
             (r["module_type"] == "mlp" or r["module_index"] == 0)}
        common = g.keys() & d.keys()
        depth_gaps[group] = [{"block": k, "d_best_minus_group_pp": (d[k] - g[k]) * 100} for k in sorted(common)]
    observed = sum(t["adam_minus_ls_train_mse"] < 0 for t in trajectories)
    observed_val = sum(t["adam_minus_ls_val_mse"] < 0 for t in trajectories)
    match = sum(t["adam_minus_ls_train_mse"] * t["adam_minus_ls_val_mse"] > 0 for t in trajectories)
    extra = sum((t["val_combination_extra_rho"] or 0) > 1e-6 for t in trajectories)
    cos = [t["train_direction_cosine"] for t in trajectories if t["train_direction_cosine"] is not None]
    lines = ["# 实验七｜固定前缀与整网 Embedding MSE 对照", "",
             "## 固定前缀结果", "",
             *table(("模块", "LS Train rho", "AdamW Train rho", "LS Val rho", "AdamW Val rho", "Train 方向余弦",
                     "组合 Val rho"), [[r[0], *(fmt(x) for x in r[1:])] for r in local]), "",
             "## 完整模型结果", "",
             *table(("模型", "Train MSE", "Val MSE", "Train Acc", "Val Acc", "Top-5", "Top-10", "CE", "求解小时"),
                    [[r["group"], fmt(r["train_mse"]), fmt(r["val_mse"]), pct(r["train_accuracy"]), pct(r["val_accuracy"]),
                      pct(r["top_5"]), pct(r["top_10"]), fmt(r["ce"]),
                      fmt(r["solver_seconds_effective"] / 3600, 3)] for r in models]), "",
             "A 为实验五 D 组逐层 LS，B 采用历史倍率，C 采用单位倍率，D_best 与 D_last 为实验六 B 组历史检查点。",
             "B、C 的表中时间包含其共享求解的等效成本。历史设备、内核、训练阶段及更新口径均影响时间。",
             "", "## 跨层表示和消融", "",
             *table(("模型", "Train 即时负收益", "Val 即时负收益", "Val 负收益且删除后恶化", "Pearson", "Spearman"),
                    [[g, r["train"]["negative_modules"], r["val"]["negative_modules"],
                      r["negative_direct_positive_ablation"] if g != "D_last" else "unavailable",
                      fmt(r["pearson"], 3), fmt(r["spearman"], 3)] for g, r in collaboration.items()]), "",
             "## 配对准确率差", "",
             *table(("对照", "百分点差", "95% 区间", "错→对", "对→错", "更换预测"),
                    [[r["comparison"], fmt(r["change_pp"], 4),
                      f"[{r['ci95_low_pp']:.4f}, {r['ci95_high_pp']:.4f}]",
                      r["wrong_to_right"], r["right_to_wrong"], r["predictions_changed"]] for r in paired]),
             "", "区间来自同一验证语料内的配对移动分块 bootstrap。本实验使用一套主要参数初始化。", "",
             "## 研究问题", "",
             f"1. **固定前缀拟合。** 在预设预算终点，AdamW 在 {len(trajectories)} 个位置中有 {observed} 个获得更低的未正则化训练 MSE。"
             "LS 使用显式 Ridge 和分块求解，AdamW 使用权重衰减。相同求解时间下的最近观测和线性插值、最佳训练 MSE 的结果保存在对照表。",
             f"2. **候选方向。** 训练方向余弦的中位数为 {fmt(float(np.median(cos)) if cos else None, 4)}。"
             "训练和验证余弦均见逐模块记录。",
             f"3. **两方向互补性。** 训练估计系数移用于验证时，{extra}/{len(trajectories)} 个位置的组合收益超过两条单向对照，"
             "阈值为 1e-6。秩、条件数与负收益在组合表中保留。",
             f"4. **局部泛化。** AdamW 在 {observed_val}/{len(trajectories)} 个位置降低验证 MSE。"
             f"两种求解器的训练和验证误差排序在 {match}/{len(trajectories)} 个位置同向。",
             "5. **逐层优化器差异。** B−A 和 C−A 的变化量、方向和区间见配对表。固定前缀对照隔离同位置求解器差异，"
             "完整递推还叠加了早期模块和后续训练输入的差异。",
             "6. **与端到端的差距。** D_best、D_last 对两种逐层 AdamW 的差值见配对表。整网训练允许跨模块联合更新，"
             "局部训练每模块各处理 30 个 epoch，两种预算的全网前反向计算量不同。",
             "7. **深度。** 以下为端到端最佳检查点的同深度直接解码差值。此比较测量中间状态的读出轨迹。",
             ]
    for g, rows in depth_gaps.items():
        if rows:
            selected_blocks = [row for row in rows if row["block"] in (0, 1, 3, 5, 10, 15, 20, 25, 30)]
            persistent = next((r["block"] for i, r in enumerate(rows) if r["block"] > 0 and
                               all(v["d_best_minus_group_pp"] >= 1.0 for v in rows[i:])), None)
            points = "，".join(f"Block {r['block']} 为 {r['d_best_minus_group_pp']:+.3f} pp" for r in selected_blocks)
            lines.append(f"   - 相对 {g}，{points}。首次持续至终点的 ≥1 pp 差距深度为 {persistent if persistent is not None else '未达到'}。")
    lines += [
        "8. **即时收益与下游贡献。** 负收益与删除恶化的交叉计数见消融表。正负即时报酬与删除后的变化相关性"
        "只针对训练好的网络做单模块干预。",
        "9. **冻结机制。** 原始提交要求每次降低训练残差，因而直接排除了提高该残差的候选更新。"
        "中间表示的价值仍受后续模块与干预形式影响，形成机制需要有针对性的训练对照。",
        "10. **上下文收益。** 每个验证位置只沿用原始窗口内的后缀。准确率差是输入截断敏感性，截断也改变输入分布。",
    ]
    for group in ("A", "B", "C", "D_best"):
        points = ", ".join(f"K={r['k']} {pct(r['accuracy'])}（距 K=64 {r['long_context_gain'] * 100:+.3f} pp）"
                           for r in contexts if r["group"] == group and r["k"] in (1, 6, 16, 64))
        if points:
            lines.append(f"   - {group} 的 {points}。")
    pairing = {r["comparison"]: r for r in paired}
    advantage = [pairing[key] for key in ("D_best-B", "D_best-C") if key in pairing]
    if len(advantage) == 2 and all(row["ci95_low_pp"] > 0 for row in advantage):
        hypothesis = ("两种局部 AdamW 仍有可测端到端差距。局部替换未消除整网差距，结果与冻结约束及跨层协同假说相容。"
                      "局部拟合对照还可以量化当前求解器自身的差异。")
        next_step = "优先用同一预算做最小范围的两层联合或一次回访对照，同时保持固定 embedding 和 MSE，直接检验解除部分冻结的收益。"
    else:
        hypothesis = ("本次终点配对结果不足以将差距单独归因于冻结约束。应结合固定前缀的末轮改善和相同时间结果判断局部求解预算。")
        next_step = "优先在额外随机种子上复验固定前缀和同预算对照，再依据局部或递推差距开展求解器或两层联合实验。"
    lines += [f"11. **证据范围。** {hypothesis}", f"12. **下一步。** {next_step}", "",
              "末五轮训练 MSE 改善记录于 summary.json。仍在下降的轨迹只能用于描述当前预算。"
              "逐层 AdamW 的完整结果无法界定所有逐层方法的理论能力。",
              "", "度量、逐 token 预测、消融分类和图表分别保存在 phase_A、phase_B、diagnostics 和 plots。"]
    make_plots(run / "plots", fixed, final, directions, combined, models, depth, deletions, contexts, ngrams, predictions)
    write_json(run / "summary.json", {"model_metrics": models, "local": trajectories, "paired": paired,
                                      "collaboration": collaboration, "depth_gaps": depth_gaps,
                                      "context": contexts, "ngram": ngrams, "local_tail_trends": budgets})
    write_text(run / "analysis_zh.md", "\n".join(lines) + "\n")
