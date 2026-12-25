"""Export residual-shrinkage comparisons, cost curves and the Chinese report."""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict

import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .local_solver_convergence import atomic_text
from .ridge_depth import read_pt, write_csv, write_json

SPLITS = ("train", "val")
COSTS = ("comparable_solver_seconds", "actual_solver_seconds", "historical_solver_seconds",
         "diagnostic_seconds", "historical_diagnostic_seconds")
SEGMENTS = ((15, 20), (20, 25), (25, 30), (15, 30))


def block_rows(group, modules, prefix):
    row = {"group": group, "block": 15, **prefix}
    results = []
    costs = dict.fromkeys(COSTS, 0.0)
    previous = prefix
    previous_costs = costs
    for current in [None, *(item for item in modules if item["module_type"] == "mlp")]:
        if current is not None:
            n = current["block_index"]
            row = {"group": group, "block": n, **{
                f"{split}_{key}": current[f"{split}_{key}_after"]
                for split in SPLITS for key in ("mse", "accuracy", "correct")}}
            costs = {key: sum(item[key] for item in modules if item["block_index"] <= n) for key in COSTS}
        row.update({f"cumulative_{key}": value for key, value in costs.items()})
        row.update({key: value - previous_costs[key] for key, value in costs.items()})
        previous_costs = costs
        row["mse_generalization_gap"] = row["val_mse"] - row["train_mse"]
        row["accuracy_generalization_gap_pp"] = 100 * (row["train_accuracy"] - row["val_accuracy"])
        for split in SPLITS:
            for label, base in (("block", previous), ("cumulative", prefix)):
                row[f"{split}_{label}_mse_gain"] = base[f"{split}_mse"] - row[f"{split}_mse"]
                row[f"{split}_{label}_accuracy_gain_pp"] = 100 * (
                    row[f"{split}_accuracy"] - base[f"{split}_accuracy"])
                row[f"{split}_{label}_correct_gain"] = row[f"{split}_correct"] - base[f"{split}_correct"]
        results.append(row)
        previous = row
    return results


def export(output, settings):
    verification = json.loads((output / "verification.json").read_text())
    rounds, modules, blocks = [], [], []
    labels = list(settings["multipliers"])
    if (output / "group_H").exists():
        labels.append("H")
    for group in labels:
        directory = output / f"group_{group}"
        rows = [json.loads(path.read_text()) for path in sorted((directory / "records").glob("[0-9]*.json"))]
        modules.extend(rows)
        blocks.extend(block_rows(group, rows, verification["prefix_metrics"]))
        for path in sorted((directory / "records").glob("rounds_*.csv")):
            with path.open(newline="") as stream:
                rounds.extend(csv.DictReader(stream))
        active = directory / "active_rounds.csv"
        if active.exists():
            with active.open(newline="") as stream:
                rounds.extend(csv.DictReader(stream))
    unique = {(r["group"], r["stage"], int(r["iteration"])): r for r in rounds}
    write_csv(output / "metrics.csv", list(unique.values()))
    write_csv(output / "module_metrics.csv", modules)
    write_csv(output / "block_metrics.csv", blocks)
    return modules, blocks


def gain(reference, comparison):
    return {f"{s}_mse_gain": reference[f"{s}_mse"] - comparison[f"{s}_mse"] for s in SPLITS} | {
        f"{s}_accuracy_gain_pp": 100 * (comparison[f"{s}_accuracy"] - reference[f"{s}_accuracy"]) for s in SPLITS}


def paired(reference, comparison, target):
    old, new = reference["predicted"] == target, comparison["predicted"] == target
    up = int((new & ~old).sum())
    down = int((old & ~new).sum())
    delta = comparison["margin"].double() - reference["margin"].double()
    return {"wrong_to_right": up, "right_to_wrong": down, "net_correct": up - down,
            "mean_margin_gain": delta.mean().item(), "median_margin_gain": delta.median().item()}


def direction_summary(group, rows, start, end):
    result = []
    for kind in ("attention", "mlp"):
        entries = [row for row in rows if row["group"] == group and row["module_type"] == kind
                   and start < row["block_index"] <= end]
        row = {"group": group, "module": kind, "from": start, "to": end, "count": len(entries)}
        for split in SPLITS:
            row[f"{split}_mse_gain"] = math.fsum(r[f"{split}_mse_before"] - r[f"{split}_mse_after"] for r in entries)
            row[f"{split}_accuracy_gain_pp"] = 100 * math.fsum(
                r[f"{split}_accuracy_after"] - r[f"{split}_accuracy_before"] for r in entries)
            row[f"{split}_net_correct"] = sum(r[f"{split}_correct_after"] - r[f"{split}_correct_before"]
                                             for r in entries)
        observed = [r for r in entries if r["accepted"] and r["val_alpha_star"] is not None]
        row.update(val_negative_base=sum(r["val_rho_base_formula"] < 0 for r in observed),
                   val_negative_effective=sum(r["val_rho_actual"] < 0 for r in observed),
                   val_recovered_positive=sum(r["val_rho_base_formula"] < 0 < r["val_rho_actual"] for r in observed),
                   val_above_optimum=sum(r["alpha_eff"] > r["val_alpha_star"] for r in observed),
                   val_below_positive_optimum=sum(r["alpha_eff"] < r["val_alpha_star"] for r in observed),
                   val_shrink_below_optimum_and_worse=sum(
                       r["alpha_eff"] < r["val_alpha_star"] and r["val_rho_actual"] < r["val_rho_base_formula"]
                       for r in observed),
                   val_no_positive_optimum=sum(r["val_alpha_star"] <= 0 for r in observed))
        result.append(row)
    return result


def plots(output, blocks, modules):
    path = output / "plots"
    path.mkdir(exist_ok=True)
    labels = sorted({r["group"] for r in modules})

    def figure(filename, panels, rows, x, xlabel, *, scale=1):
        fig = Figure(figsize=(10, 3.8 * len(panels)), dpi=150, layout="constrained")
        FigureCanvasAgg(fig)
        axes = fig.subplots(len(panels), 1, squeeze=False).flatten()
        for axis, (title, keys, accept) in zip(axes, panels, strict=True):
            for group in labels:
                data = [row for row in rows if row["group"] == group and accept(row)]
                for i, (key, suffix) in enumerate(keys):
                    series = [r for r in data if r.get(key) is not None]
                    axis.plot([x(r) for r in series], [r[key] * scale for r in series],
                              label=f"{group}{suffix}", linestyle="--" if i else "-", marker=".", markersize=3)
            axis.set(xlabel=xlabel, ylabel=title)
            axis.grid(alpha=0.25)
            axis.legend(ncol=3, fontsize=8)
        fig.savefig(path / filename)

    for metric, title, scale in (("mse", "MSE per scalar", 1), ("accuracy", "Accuracy (%)", 100)):
        panels = [(f"{split.title()} {title}", [(f"{split}_{metric}", "")], lambda r: True) for split in SPLITS]
        figure(f"depth_{metric}.png", panels, blocks, lambda r: r["block"], "Block", scale=scale)
    for name, keys, title in (
        ("validation_module_rho.png", [("val_rho_actual", " effective"), ("val_rho_base_formula", " base")],
         "Validation residual reduction (%)"),
        ("validation_step_size.png", [("alpha_eff", " effective"), ("val_alpha_star", " optimal")],
         "Validation step size"),
    ):
        panels = [(f"{kind.title()} {title}", keys, lambda r, kind=kind: r["module_type"] == kind)
                  for kind in ("attention", "mlp")]
        figure(name, panels, modules, lambda r: r["block_index"], "Block",
               scale=100 if name.endswith("rho.png") else 1)
    for timing, title in (("comparable_solver_seconds", "Candidate solver hours after Block 15"),
                          ("actual_solver_seconds", "New solver hours charged to group")):
        panels = [("Validation MSE", [("val_mse", "")], lambda r: True),
                  ("Validation accuracy (fraction)", [("val_accuracy", "")], lambda r: True)]
        figure(f"validation_vs_{timing}.png", panels, blocks,
               lambda r, timing=timing: r[f"cumulative_{timing}"] / 3600, title)


def create_report(output, settings, summary, blocks, segments, direct, pair_rows, shallow):
    end = summary["target_block"]
    main = summary["primary_D_vs_A"]
    tail = next((r for r in segments if (r["group"], r["from"], r["to"]) == ("D", 25, 30)), None)
    verdict = lambda x: "改善" if x > 0 else "下降" if x < 0 else "持平"
    lines = ["# 实验五｜缩小残差更新步长能否改善深层泛化？", ""]
    if settings["smoke_windows"]:
        lines.extend(["这份报告来自小窗口流程验证，终点为 Block 16。", ""])
    if main is not None:
        mse, acc = main["val_mse_gain"], main["val_accuracy_gain_pp"]
        lines.append(f"**Block {end} 的 D 对 A。** 验证 MSE 收益为 {mse:+.9f}，准确率变化为 {acc:+.5f} 个百分点。"
                     f"两项分别{verdict(mse)}和{verdict(acc)}。同一批验证 token 中，"
                     f"{main['wrong_to_right']} 个由错变对，{main['right_to_wrong']} 个由对变错，"
                     f"净变化 {main['net_correct']:+d} 个。")
    else:
        lines.append(f"**Block {end} 的 D 对 A。** 主比较缺少通过独立重载验证的终点。")
    lines.append("")
    if shallow:
        mse_row, acc_row = shallow
        lines.extend([f"**较浅成本对照。** D 对历史 Block 19 的验证 MSE 收益为 "
                      f"{mse_row['val_mse_gain']:+.9f}，相对该点{verdict(mse_row['val_mse_gain'])}。"
                      f"D 对历史 Block 25 的准确率变化为 {acc_row['val_accuracy_gain_pp']:+.5f} 个百分点，"
                      f"相对该点{verdict(acc_row['val_accuracy_gain_pp'])}。两点来自实验四事后观察。", ""])
    if tail:
        mse, acc = tail["val_mse_gain"], tail["val_accuracy_gain_pp"]
        judgment = ("两项都改善，继续训练有双指标收益。" if min(mse, acc) >= 0 and max(mse, acc) > 0 else
                    "两项都没有改善，按这两项指标可保留 Block 25。" if max(mse, acc) <= 0 else
                    "两项变化方向相反，是否继续取决于优先指标。")
        lines.extend([f"**D 的最后五层。** Block 25→30 的验证 MSE 收益为 {mse:+.9f}，"
                      f"准确率变化为 {acc:+.5f} 个百分点。{judgment}", ""])
    if summary["failed_groups"]:
        lines.extend([f"保留数值异常组及现场文件。受影响组为 {', '.join(summary['failed_groups'])}。", ""])
    lines.extend(["## 实际配置与复核", "",
                  f"设备为 {settings['device']}。训练和验证各有 {settings['train_tokens']:,} 和 "
                  f"{settings['val_tokens']:,} 个有效 token。数据按原窗口顺序使用，测试划分未读取。",
                  f"实验四 C 组来源为 `{settings['source_model']}`。初始化方法为 `{settings['init_method']}`。"
                  f"代码版本为 `{settings['code_commit']}`。",
                  "MSE 按有效 embedding 标量平均。准确率与正确标签分数减最佳错误标签分数均使用原点积解码。"
                  "模型没有概率解码，报告使用准确率和分数差。", "",
                  "## 固定终点对照", "",
                  "| 组 | Attention η | MLP η | Train MSE | Val MSE | Val accuracy | Val 正确数 | 候选求解 h | 新增求解 h |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for r in blocks:
        if r["block"] != end or r["group"] not in summary["verified_groups"]:
            continue
        eta = settings["multipliers"].get(r["group"], {"attention": 1, "mlp": 1})
        lines.append(f"| {r['group']} | {eta['attention']} | {eta['mlp']} | {r['train_mse']:.9f} | {r['val_mse']:.9f} | "
                     f"{100 * r['val_accuracy']:.5f}% | {r['val_correct']} | "
                     f"{r['cumulative_comparable_solver_seconds']/3600:.3f} | "
                     f"{r['cumulative_actual_solver_seconds']/3600:.3f} |")
    lines.extend(["", "表中时间从共同的 Block 15 起算。候选求解时间计入共享候选的原求解耗时。新增求解时间只计实际执行，"
                  "历史训练、诊断和独立模型复核的时间分别记录。", "",
                  "| 参考 → 比较 | 用途 | Val MSE 收益 | Val accuracy 变化（百分点） | 错→对 | 对→错 | 净正确数 |",
                  "|---|---|---:|---:|---:|---:|---:|"])
    for r in pair_rows:
        lines.append(f"| {r['reference']}→{r['comparison']} | {r['purpose']} | {r['val_mse_gain']:+.9f} | "
                     f"{r['val_accuracy_gain_pp']:+.5f} | {r['wrong_to_right']} | {r['right_to_wrong']} | {r['net_correct']:+d} |")
    lines.extend(["", "## 深度分段", "", "| 组 | Block 区间 | Val MSE 收益 | Val accuracy 变化（百分点） |",
                  "|---|---|---:|---:|"])
    for r in segments:
        lines.append(f"| {r['group']} | {r['from']}→{r['to']} | {r['val_mse_gain']:+.9f} | {r['val_accuracy_gain_pp']:+.5f} |")
    lines.extend(["", "## Attention 与 MLP 的逐模块直接贡献", "",
                  "| 组 | 模块 | Val MSE 收益 | 净正确数 | 原步长负收益 | 缩步后负收益 | 负转正 | 高于最优 | 低于正最优 | 缩小后更差且低于最优 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for r in direct:
        if (r["from"], r["to"]) != (15, end):
            continue
        lines.append(f"| {r['group']} | {r['module']} | {r['val_mse_gain']:+.9f} | {r['val_net_correct']:+d} | "
                     f"{r['val_negative_base']} | {r['val_negative_effective']} | {r['val_recovered_positive']} | "
                     f"{r['val_above_optimum']} | {r['val_below_positive_optimum']} | "
                     f"{r['val_shrink_below_optimum_and_worse']} |")
    lines.extend(["", "逐模块的未缩步收益在本组当时的输入上用公式计算。验证最优步长只用于诊断。"
                  "分组比较采用按新残差逐模块重新求解得到的轨迹。", "",
                  "## 较浅历史成本对照", "",
                  "| 比较组 | 历史参考 | Val MSE 收益 | Val accuracy 变化（百分点） | 历史参考求解 h | 比较组候选求解 h | 比较组新增求解 h |",
                  "|---|---|---:|---:|---:|---:|---:|"])
    for r in summary["shallow_references"]:
        lines.append(f"| {r['group']} | {r['reference_group']} B{r['reference_block']} | {r['val_mse_gain']:+.9f} | "
                     f"{r['val_accuracy_gain_pp']:+.5f} | {r['reference_solver_seconds']/3600:.3f} | "
                     f"{r['comparison_solver_seconds']/3600:.3f} | {r['actual_solver_seconds']/3600:.3f} |")
    lines.extend(["", "## 复核、产物与适用范围", ""])
    tolerance = summary["verification_tolerances"]
    lines.append(f"历史复放的 MSE 容差为 {tolerance['mse']:.1g}，准确率容差为 "
                 f"{tolerance['trajectory_accuracy_tokens']} 个 token。")
    for depth, errors in summary["historical_reference_errors"].items():
        if errors is not None:
            lines.append(f"- Block {depth} 的训练、验证 MSE 误差分别为 {errors['train_mse_error']:+.3g}、"
                         f"{errors['val_mse_error']:+.3g}，验证正确数误差为 {errors['val_accuracy_tokens_error']:+.3g}。")
    lines.extend(["",
                  f"独立从原始 token 前向通过的组为 {', '.join(summary['verified_groups']) or '无'}。"
                  f"逐模块公式和实测 ρ 最大绝对误差为 {summary['max_rho_formula_error']:.3g}，"
                  f"残差向量缩放最大绝对误差为 {summary['max_update_abs_error']:.3g}。",
                  f"完整运行日志为 `{output / 'experiment.log'}`。"
                  "初始化清单、数值容差、历史与重载复核记录、完整指标、逐 token 预测和图表与本报告保存在同一目录。",
                  "倍率来自同一个验证集上的探索。本轮覆盖一个固定前缀和一套初始化，"
                  "微小准确率差异需要独立数据和其他随机种子复验。", "",
                  "[深度 MSE](plots/depth_mse.png) · [深度准确率](plots/depth_accuracy.png) · "
                  "[逐模块验证 ρ](plots/validation_module_rho.png) · [验证最优与实际步长](plots/validation_step_size.png) · "
                  "[候选求解成本](plots/validation_vs_comparable_solver_seconds.png) · "
                  "[新增求解成本](plots/validation_vs_actual_solver_seconds.png)", ""])
    atomic_text(output / "analysis_zh.md", "\n".join(lines))


def analyze(output, settings):
    modules, blocks = export(output, settings)
    end = 16 if settings["smoke_windows"] else 30
    by_group = defaultdict(dict)
    for row in blocks:
        by_group[row["group"]][row["block"]] = row
    verified = [g for g in by_group if (output / f"group_{g}" / "independent_replay.json").exists()]
    failed = {g: json.loads((output / f"group_{g}" / "failure.json").read_text()) for g in by_group
              if (output / f"group_{g}" / "failure.json").exists()}
    target = read_pt(output / "validation_token_order.pt")["target"]
    pairs = []
    for a, b, purpose in (("A", "D", "主比较"), ("A", "B", "仅 Attention"), ("A", "C", "仅 Attention"),
                           ("B", "C", "仅 Attention"), ("C", "D", "仅 MLP"), ("D", "F", "仅 MLP"),
                           ("C", "F", "仅 MLP"), ("B", "E", "等 Attention"), ("D", "E", "等 MLP")):
        if a not in verified or b not in verified:
            continue
        left, right = (read_pt(output / f"group_{g}" / "validation" / f"block_{end:02d}.pt") for g in (a, b))
        changes = paired(left, right, target)
        differences = gain(by_group[a][end], by_group[b][end])
        if changes["net_correct"] != by_group[b][end]["val_correct"] - by_group[a][end]["val_correct"]:
            raise RuntimeError(f"{a}/{b} paired validation token counts differ from block totals")
        pairs.append({"reference": a, "comparison": b, "block": end, "purpose": purpose, **differences, **changes})
    segments, direct = [], []
    for group, depth in by_group.items():
        for start, stop in SEGMENTS if end == 30 else ((15, 16),):
            if start in depth and stop in depth:
                segments.append({"group": group, "from": start, "to": stop, **gain(depth[start], depth[stop])})
                direct.extend(direction_summary(group, modules, start, stop))
    historical = "H" if "H" in by_group else "A"
    shallow = []
    for group in verified:
        for block in (19, 25):
            base = by_group[historical].get(block)
            if base is None:
                continue
            row = by_group[group][end]
            shallow.append({"group": group, "reference_group": historical, "reference_block": block,
                            "target_block": end, **gain(base, row),
                            "reference_solver_seconds": base["cumulative_comparable_solver_seconds"],
                            "comparison_solver_seconds": row["cumulative_comparable_solver_seconds"],
                            "actual_solver_seconds": row["cumulative_actual_solver_seconds"]})
            if historical == "H" and block in by_group["A"]:
                new = by_group["A"][block]
                shallow.append({"group": group, "reference_group": "A", "reference_block": block,
                                "target_block": end, **gain(new, row),
                                "reference_solver_seconds": new["cumulative_comparable_solver_seconds"],
                                "comparison_solver_seconds": row["cumulative_comparable_solver_seconds"],
                                "actual_solver_seconds": row["cumulative_actual_solver_seconds"]})
    for path, rows in (("paired_comparisons.csv", pairs), ("segment_metrics.csv", segments),
                       ("module_contributions.csv", direct), ("shallow_comparisons.csv", shallow)):
        write_csv(output / path, rows)
    verification = json.loads((output / "verification.json").read_text())
    historical_errors = {"15": verification.get("prefix_historical_errors")}
    historical_errors.update({str(depth): verification.get(f"{historical}_block_{depth}_mlp_historical_metrics")
                              for depth in (19, 25, 30)})
    summary = {"target_block": end, "historical_reference_errors": historical_errors,
               "verification_tolerances": verification["tolerances"], "primary_D_vs_A": next((r for r in pairs if r["purpose"] == "主比较"), None),
               "verified_groups": verified, "failed_groups": failed, "shallow_references": shallow,
               "settings": settings, "final_blocks": {g: by_group[g][end] for g in verified},
               "numerical_events_by_group": {g: sum(r["numerical_events"] for r in modules if r["group"] == g)
                                             for g in by_group},
               "diagnostic_time_by_group": {g: json.loads((output / f"group_{g}" / "independent_replay.json").read_text())[
                   "diagnostic_seconds"] for g in verified},
               "max_rho_formula_error": max((abs(r[f"{s}_rho_formula_error"] or 0) for r in modules for s in SPLITS), default=0),
               "max_update_abs_error": max((r[f"{s}_max_update_abs_error"] for r in modules for s in SPLITS), default=0)}
    if modules:
        plots(output, blocks, modules)
    create_report(output, settings, summary, blocks, segments, direct, pairs,
                  [r for r in shallow if r["group"] == "D" and r["reference_group"] == historical])
    write_json(output / "summary.json", summary)
    return summary
