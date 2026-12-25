"""Summarize completed Ridge depth checkpoints and generate the Chinese report."""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from .analyze_fixed_prefix import table
from .ridge_depth import MSE_TOLERANCE, RIDGES, SPLITS, ratio, write_csv, write_json
from .local_solver_convergence import atomic_text

FOCUS = (10, 11, 12, 13, 15, 20, 25, 30)
SEGMENTS = ((10, 15), (15, 20), (20, 25), (25, 30))
TRANSITIONS = ((10, 11), (11, 15), (15, 20), (20, 25), (25, 30),
               (11, 30), (15, 30), (20, 30))
COLORS = dict(zip(RIDGES, ("#334155", "#2563eb", "#059669", "#b45309"), strict=True))
MODELS = {"constant": "恒定比例", "exponential": "指数 + 下限", "power": "幂律 + 下限"}


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def degradation(rows, module):
    peak = peak_row = max_drop = None
    thresholds = {}
    for row in rows:
        value = row.get("train_rho")
        if row["iteration"] == 0 or value is None:
            continue
        if peak is None or value > peak:
            peak, peak_row = value, row["iteration"]
        drop = 1 - value / peak if peak > 0 else None
        if drop is None:
            continue
        max_drop = drop if max_drop is None else max(max_drop, drop)
        for level in (50, 90, 99):
            if drop > level / 100 and level not in thresholds:
                thresholds[level] = [row["iteration"], peak, None]
            if level in thresholds:
                event = thresholds[level]
                if event[2] is None and value >= event[1]:
                    event[2] = row["iteration"]
    final = module["train_rho"]
    full = module["group"] != "A" or module["block_index"] == 11 and module["module_type"] == "attention"
    full = full and all(row.get("train_rho") is not None for row in rows)
    result = {k: module[k] for k in ("group", "block_index", "module_type")}
    result.update({"trajectory_available": full, "peak_train_rho": peak if full else None,
                   "peak_iteration": peak_row if full else None, "final_train_rho": final,
                   "max_degradation": max_drop if full else None,
                   "final_degradation": 1 - final / peak if full and peak and peak > 0 and final is not None else None,
                   "first_one_step_qk": next((r["iteration"] for r in rows if r.get("qk_cg_iterations") == 1), None),
                   "final_qk_cg_iterations": rows[-1].get("qk_cg_iterations")})
    for level in (50, 90, 99):
        event = thresholds.get(level)
        result[f"exceeded_{level}pct"] = bool(event) if full else None
        result[f"first_{level}pct_round"] = event[0] if full and event else None
        result[f"recovered_{level}pct"] = event[2] if full and event else None
    return result


def block_series(group, modules, base):
    baseline = {"group": group, "block_index": 10, "solver_seconds": 0.0, **base}
    for split in SPLITS:
        baseline.update({f"{split}_cumulative_{suffix}": 0.0 for suffix in ("rho", "delta_mse", "delta_accuracy")})
    baseline.update(mse_gap=base["val_mse"] - base["train_mse"],
                    accuracy_gap=base["train_accuracy"] - base["val_accuracy"])
    result = [baseline]
    products = dict.fromkeys(SPLITS, 1.0)
    for attention, mlp in zip(modules[::2], modules[1::2]):
        if (attention["module_type"], mlp["module_type"]) != ("attention", "mlp"):
            raise ValueError(f"group {group}: committed module order differs")
        previous = result[-1]
        index = mlp["block_index"]
        row = {"group": group, "block_index": index,
               "solver_seconds": previous["solver_seconds"] + attention["solver_seconds"] + mlp["solver_seconds"]}
        for split in SPLITS:
            before, after = previous[f"{split}_mse"], mlp[f"{split}_mse"]
            acc, old_acc = mlp[f"{split}_accuracy"], previous[f"{split}_accuracy"]
            delta, rho = before - after, ratio(before - after, before)
            arho, mrho = attention[f"{split}_rho"], mlp[f"{split}_rho"]
            identity_error = None
            if rho is not None and arho is not None and mrho is not None:
                identity_error = (1 - rho) - (1 - arho) * (1 - mrho)
                if abs(identity_error) > 2 * MSE_TOLERANCE:
                    raise ValueError(f"{group} Block {index} {split} residual product error {identity_error:g}")
                products[split] *= 1 - rho
            cumulative_error = after - baseline[f"{split}_mse"] * products[split]
            if before > 0 and abs(cumulative_error) > 2 * MSE_TOLERANCE:
                raise ValueError(f"{group} Block {index} {split} cumulative error {cumulative_error:g}")
            row.update({f"{split}_mse": after, f"{split}_accuracy": acc, f"{split}_block_rho": rho,
                        f"{split}_delta_mse": delta, f"{split}_delta_accuracy": acc - old_acc,
                        f"{split}_cumulative_rho": ratio(baseline[f"{split}_mse"] - after, baseline[f"{split}_mse"]),
                        f"{split}_cumulative_delta_mse": baseline[f"{split}_mse"] - after,
                        f"{split}_cumulative_delta_accuracy": acc - baseline[f"{split}_accuracy"],
                        f"{split}_attention_delta_mse": before - attention[f"{split}_mse"],
                        f"{split}_mlp_delta_mse": attention[f"{split}_mse"] - after,
                        f"{split}_block_identity_error": identity_error, f"{split}_cumulative_identity_error": cumulative_error})
        row.update(mse_gap=row["val_mse"] - row["train_mse"], accuracy_gap=row["train_accuracy"] - row["val_accuracy"],
                   validation_gain_per_hour=ratio(3600 * row["val_cumulative_delta_mse"], row["solver_seconds"]))
        result.append(row)
    return result


def changes(rows, transitions):
    depths = {r["block_index"]: r for r in rows}
    results = []
    for low, high in transitions:
        if high not in depths or low not in depths:
            continue
        start, end = depths[low], depths[high]
        section = [depths[n] for n in range(low + 1, high + 1)]
        entry = {"group": end["group"], "from": low, "to": high,
                 "solver_seconds": end["solver_seconds"] - start["solver_seconds"]}
        for split in SPLITS:
            entry.update({f"{split}_delta_mse": start[f"{split}_mse"] - end[f"{split}_mse"],
                          f"{split}_delta_accuracy": end[f"{split}_accuracy"] - start[f"{split}_accuracy"],
                          f"{split}_mean_rho": mean(r[f"{split}_block_rho"] for r in section),
                          f"{split}_attention_delta_mse": sum(r[f"{split}_attention_delta_mse"] for r in section),
                          f"{split}_mlp_delta_mse": sum(r[f"{split}_mlp_delta_mse"] for r in section)})
        entry["validation_gain_per_hour"] = ratio(3600 * entry["val_delta_mse"], entry["solver_seconds"])
        results.append(entry)
    return results


def constrained_line(values, feature):
    """Fit floor + amplitude * feature over floor in [0, min(MSE)] and amplitude >= 0."""
    upper = max(0, float(values.min()))
    matrix = np.column_stack((np.ones(len(values)), feature))
    floor, amplitude = np.linalg.lstsq(matrix, values, rcond=None)[0]
    candidates = [(upper, 0.0)]
    if 0 <= floor <= upper and amplitude >= 0:
        candidates.append((floor, amplitude))
    for boundary in (0.0, upper):
        candidates.append((boundary, max(0, np.dot(feature, values - boundary) / np.dot(feature, feature))))
    return min(((float(np.square(matrix @ np.array((floor, amplitude)) - values).mean()),
                 float(floor), float(amplitude)) for floor, amplitude in candidates), key=lambda item: item[0])


def fit_curve(kind, depths, values):
    def evaluate(rate):
        if kind == "constant":
            floor, amplitude = 0.0, float(values[0])
            error = float(np.square(floor + amplitude * np.exp(-rate * (depths - 10)) - values).mean())
        else:
            feature = (np.exp(-rate * (depths - 10)) if kind == "exponential"
                       else (depths / 10.0) ** -rate)
            error, floor, amplitude = constrained_line(values, feature)
        return error, floor, amplitude, float(rate)

    max_rate = 8.0 if kind == "power" else 2.0
    grid = [evaluate(rate) for rate in np.r_[0, np.geomspace(1e-8, max_rate, 140)]]
    best_index = min(range(len(grid)), key=lambda i: grid[i][0])
    left, right = grid[max(0, best_index - 1)][-1], grid[min(len(grid) - 1, best_index + 1)][-1]
    for _ in range(45):
        lo, hi = (2 * left + right) / 3, (left + 2 * right) / 3
        if evaluate(lo)[0] < evaluate(hi)[0]:
            right = hi
        else:
            left = lo
    error, floor, amplitude, rate = min(grid[best_index], evaluate((left + right) / 2), key=lambda item: item[0])
    envelope = [item for item in grid if item[0] <= error * 1.05 + 1e-16]
    return {"rmse": math.sqrt(error), "E_inf": floor,
            "A": amplitude * 10.0 ** rate if kind == "power" else amplitude,
            "amplitude_at_block_10": amplitude,
            **({"rho": -math.expm1(-rate)} if kind == "constant" else
               {"beta" if kind == "power" else "k": rate}),
            "equivalent_rate": rate, "floor_profile_span": max((i[1] for i in envelope), default=floor)
            - min((i[1] for i in envelope), default=floor),
            "rate_at_boundary": rate < 1e-8 or rate >= max_rate * 0.999}


def prediction(kind, fit, depths):
    rate = fit["equivalent_rate"]
    decay = (depths / 10.0) ** -rate if kind == "power" else np.exp(-rate * (depths - 10))
    return fit["E_inf"] + fit["amplitude_at_block_10"] * decay


def scaling(rows):
    results = {}
    for group, group_rows in rows.items():
        depths = np.array([r["block_index"] for r in group_rows])
        if len(depths) < 5:
            continue
        results[group] = {}
        for split in SPLITS:
            values = np.array([r[f"{split}_mse"] for r in group_rows])
            entries = {}
            for kind in MODELS:
                full = fit_curve(kind, depths, values)
                entry = {"fit_all": full, "depth": depths.tolist(),
                         "fitted": prediction(kind, full, depths).tolist()}
                if depths[-1] > 25:
                    keep = depths <= 25
                    truncated = fit_curve(kind, depths[keep], values[keep])
                    forecasts = prediction(kind, truncated, depths[~keep])
                    entry.update({"fit_10_25": truncated, "forecast_depth": depths[~keep].tolist(),
                                  "forecast": forecasts.tolist(),
                                  "forecast_rmse": float(np.square(forecasts - values[~keep]).mean() ** .5),
                                  "floor_change": full["E_inf"] - truncated["E_inf"]})
                span = float(np.ptp(values))
                entry["poorly_identified"] = (full["rate_at_boundary"] or (kind != "constant" and
                    (full["floor_profile_span"] > span or abs(entry.get("floor_change", 0.0)) > span)))
                entries[kind] = entry
            results[group][split] = entries
    return results


def plots(output, blocks, modules, heads, events, fits, segments):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    directory = output / "plots"
    directory.mkdir(exist_ok=True)

    def draw(filename, series, keys, *, zoom=False, symlog=False, log_plot=False):
        for logarithmic in ((False, True) if log_plot else (False,)):
            figure = Figure(figsize=(9.2, 3.3 * len(keys)), layout="constrained")
            FigureCanvasAgg(figure)
            for axis, (key, label) in zip(figure.subplots(len(keys), squeeze=False)[:, 0], keys, strict=True):
                for group, rows in series.items():
                    values = [r.get(key) for r in rows]
                    if not any(v is not None and (not logarithmic or v > 0) for v in values):
                        continue
                    axis.plot([r["block_index"] for r in rows],
                              [v if v is not None and (not logarithmic or v > 0) else np.nan for v in values],
                              color=COLORS[group], label=group, marker=".", markersize=4)
                axis.set(xlim=(9.8, 30.2), xticks=(10, 12, 15, 20, 25, 30), ylabel=label, xlabel="Block")
                if logarithmic:
                    axis.set_yscale("log")
                elif symlog:
                    axis.set_yscale("symlog", linthresh=1e-6)
                if zoom:
                    axis.ticklabel_format(axis="y", style="plain", useOffset=False)
                axis.grid(alpha=.2)
                if axis.lines:
                    axis.legend(ncol=4)
            figure.savefig(directory / f"{filename}{'_log' if logarithmic else ''}.png", dpi=150)

    by_type = {kind: {g: [r for r in rows if r["module_type"] == kind] for g, rows in modules.items()}
               for kind in ("attention", "mlp")}
    final_heads = {g: [r for r in heads.get(g, []) if r["head"] == "mean"
                       and r["iteration"] == max(t["iteration"] for t in heads[g]
                       if t["block_index"] == r["block_index"])] for g in RIDGES}
    for split in SPLITS:
        label = split.capitalize()
        draw(f"{split}_mse", blocks, [(f"{split}_mse", f"{label} embedding MSE per scalar")], zoom=True)
        draw(f"{split}_accuracy", blocks, [(f"{split}_accuracy", f"{label} accuracy (fraction)")], zoom=True)
        draw(f"{split}_block_rho", blocks, [(f"{split}_block_rho", f"{label} Block rho")], symlog=True)
    for kind, series in by_type.items():
        draw(f"{kind}_rho", series, [(f"{s}_rho", f"{s.title()} {kind} rho") for s in SPLITS], symlog=True)
        draw(f"{kind}_correlation", series, [(f"{s}_c", f"{s.title()} {kind} residual correlation") for s in SPLITS])
    draw("cumulative_rho", blocks, [(f"{s}_cumulative_rho", f"{s.title()} cumulative rho") for s in SPLITS])
    draw("generalization_gap", blocks, [("mse_gap", "Validation minus train MSE"),
                                       ("accuracy_gap", "Train minus validation accuracy")], zoom=True)
    draw("attention_entropy", final_heads, [("normalized_entropy", "Mean normalized attention entropy")])
    draw("attention_weight_norms", final_heads, [(f"norm_w{k}", f"Frobenius norm W{k.upper()}") for k in "qkvo"],
         log_plot=True)
    draw("attention_output_ratio", by_type["attention"],
         [(f"{s}_output_ratio", f"{s.title()} attention output / residual") for s in SPLITS], log_plot=True)
    draw("qk_cg_iterations", by_type["attention"], [("qk_cg_iterations", "Final QK CG iterations")])
    for kind in by_type:
        draw(f"{kind}_maximum_degradation",
             {g: [r for r in events if r["group"] == g and r["module_type"] == kind] for g in RIDGES},
             [("max_degradation", f"Maximum {kind} degradation")])
    draw("validation_gain_per_hour", blocks, [("validation_gain_per_hour", "Validation MSE reduction / solver hour")],
         symlog=True)

    figure = Figure(figsize=(12, 8), layout="constrained")
    FigureCanvasAgg(figure)
    for (group, split), axis in zip(((g, s) for g in RIDGES for s in SPLITS), figure.subplots(4, 2).flat, strict=True):
        group_rows = blocks[group]
        axis.plot([r["block_index"] for r in group_rows], [r[f"{split}_mse"] for r in group_rows],
                  ".", color=COLORS[group], label="Measured")
        for kind, entry in fits.get(group, {}).get(split, {}).items():
            axis.plot(entry["depth"], entry["fitted"], label=kind)
            if "forecast" in entry:
                axis.plot(entry["forecast_depth"], entry["forecast"], linestyle=":", color=axis.lines[-1].get_color())
        axis.set(xlim=(9.8, 30.2), title=f"{group} {split}", xlabel="Block", ylabel="MSE")
        axis.ticklabel_format(axis="y", style="plain", useOffset=False)
        axis.legend(fontsize=7)
    figure.savefig(directory / "depth_scaling_fits.png", dpi=150)

    figure = Figure(figsize=(10, 6.8), layout="constrained")
    FigureCanvasAgg(figure)
    for split, axis in zip(SPLITS, figure.subplots(2), strict=True):
        for index, group in enumerate(RIDGES):
            rows = [r for r in segments if r["group"] == group]
            x = [SEGMENTS.index((r["from"], r["to"])) + (index - 1.5) * .19 for r in rows]
            axis.bar(x, [r[f"{split}_delta_mse"] for r in rows], width=.18, label=group, color=COLORS[group])
        axis.set(xticks=range(len(SEGMENTS)), xticklabels=[f"{a + 1}–{b}" for a, b in SEGMENTS],
                 xlabel="Block interval", ylabel=f"{split.title()} MSE decrease")
        axis.axhline(0, color="0.4", linewidth=.6)
        axis.legend(ncol=4)
    figure.savefig(directory / "segment_marginal_gains.png", dpi=150)


def fmt(value, digits=7):
    return "unavailable" if value is None else f"{value:.{digits}g}"


def pct(value, signed=False):
    if value is None:
        return "unavailable"
    return f"{100 * value:+.5f} pp" if signed else f"{100 * value:.5f}%"


def report(path, summary, settings, fits, transitions, segments, modules, heads):
    lines = ["# 实验四：降低 Ridge 后的深度收益", "",
             f"设备 {settings['device']}，PyTorch {settings['torch_version']}。"
             f"冻结原模型的初始 MLP 和 Block 1–10，使用同一份前缀和按原始种子重建的模块初始参数。"
             f"Train/Validation 有效 token 分别为 {summary['train_tokens']:,} 和 {summary['val_tokens']:,}。", ""]
    if settings["smoke_windows"]:
        lines.extend(["本次运行只验证程序流程，指标来自少量窗口，A 组沿用原模型的全量训练权重。", ""])
    lines.extend(["## 最终模型", "", *table(
        ["组", "Attention Ridge", "MLP Ridge", "最后完整 Block", "Train MSE", "Val MSE", "Train Acc",
         "Val Acc", "求解 h", "诊断 h", "当前实验阶段墙钟 h", "Val MSE 降幅 / h"],
        [[g, *[fmt(x) for x in RIDGES[g].values()], s["final"]["block_index"],
          fmt(s["final"]["train_mse"], 9), fmt(s["final"]["val_mse"], 9),
          pct(s["final"]["train_accuracy"]), pct(s["final"]["val_accuracy"]),
          fmt(s["solver_seconds"] / 3600, 4), fmt(s["actual_diagnostic_seconds"] / 3600, 4),
          fmt(s["group_wall_seconds"] / 3600, 4), fmt(s["final"].get("validation_gain_per_hour"))]
         for g, s in summary["groups"].items()]), "",
        "A 组使用历史模块计时，其中包含模块最后一次步长提交，且原运行负载可能不同。"
        "C 组的求解等效计时包含重用的 B 组 Attention，实际耗时按一次求解计算。"
        "组墙钟从该组首次启动计时，包含断点暂停。", "",
        "## 按深度比较", "", *table(
            ["组", "Block", "Train MSE", "Val MSE", "Train Acc", "Val Acc", "累计 Train ρ", "累计 Val ρ",
             "MSE 间隙", "准确率间隙", "累计求解 h"],
            [[row["group"], row["block_index"], fmt(row["train_mse"], 9), fmt(row["val_mse"], 9),
              pct(row["train_accuracy"]), pct(row["val_accuracy"]), fmt(row["train_cumulative_rho"]),
              fmt(row["val_cumulative_rho"]), fmt(row["mse_gap"]), pct(row["accuracy_gap"], True),
              fmt(row["solver_seconds"] / 3600, 4)] for row in summary["focus_depths"]]), "",
        "## 按区间划分的收益", "", *table(
            ["组", "Block 区间", "Train MSE 降幅", "Val MSE 降幅", "Train Acc 变化", "Val Acc 变化"],
            [[r["group"], f"{r['from']}→{r['to']}", fmt(r["train_delta_mse"]),
              fmt(r["val_delta_mse"]), pct(r["train_delta_accuracy"], True), pct(r["val_delta_accuracy"], True)]
             for r in transitions]), "",
        *table(["组", "Block 区间", "Train/Val 平均 ρ", "Attention Train/Val MSE 降幅",
               "MLP Train/Val MSE 降幅", "求解秒", "Val MSE 降幅 / h"],
              [[r["group"], f"{r['from'] + 1}–{r['to']}",
                "/".join(fmt(r[f"{s}_mean_rho"]) for s in SPLITS),
                "/".join(fmt(r[f"{s}_attention_delta_mse"]) for s in SPLITS),
                "/".join(fmt(r[f"{s}_mlp_delta_mse"]) for s in SPLITS),
                fmt(r["solver_seconds"], 5), fmt(r["validation_gain_per_hour"])] for r in segments]), "",
        "## 求解退化和计算成本", "", *table(
            ["组", "Attention 最终严重退化 / 可判数", "MLP 最终严重退化 / 可判数", "被拒模块",
             "最终一步 QK", "CG 总迭代", "GN 接受 / 拒绝", "数值异常"],
            [[g, *[f"{s['degradation'][k]['final_90pct']}/{s['degradation'][k]['tracked']}"
                   if s["degradation"][k]["tracked"] else "unavailable" for k in ("attention", "mlp")],
              s["rejected"], s["final_one_step_qk"], s["cg_iterations"],
              f"{s['gn_accepted']} / {s['gn_rejected']}", s["numerical_events"]]
             for g, s in summary["groups"].items()]), "",
        "严重退化定义为最终训练 ρ 比历史峰值低逾 90%。逐轮数据同时记录一过性退化、首次过线和恢复。"
        "A 组历史过程中的逐轮 SSE、精度和权重诊断缺失，以 unavailable 标记。重跑的 Block 11 Attention "
        "和保存权重可重新测得的字段已注明来源。", ""])
    for g, result in summary["groups"].items():
        if result["failure"]:
            failure = result["failure"]
            lines.append(f"- {g} 组在 {failure['stage']} 停止，错误为 `{failure['error']}`。")
    lines.extend(["", "## 经验曲线", "", *table(
        ["组", "数据", "模型", "全深度 RMSE", "26–30 预测 RMSE", "误差下限", "参数识别"],
        [[g, s, MODELS[model], fmt(fit["fit_all"]["rmse"]), fmt(fit.get("forecast_rmse")),
          fmt(fit["fit_all"]["E_inf"]), "不稳定" if fit["poorly_identified"] else "表内稳定"]
         for g, splits in fits.items() for s, models in splits.items() for model, fit in models.items()]), "",
        "拟合限制下限为非负且不高于观测最小 MSE，衰减率为非负。参数稳定性参考约束边界、"
        "同等拟合误差的参数范围和截断训练后的下限变化。深度外推只检验这批数据上的经验趋势。", "",
        "## 直接观察与受控比较", ""])
    if not settings["smoke_windows"]:
        indexed = {(r["group"], r["from"], r["to"]): r for r in transitions}
        for g in RIDGES:
            first, later, late = [indexed.get((g, *limits), {}) for limits in ((10, 11), (11, 30), (20, 30))]
            end = summary["groups"][g]["final"]
            gains = [fmt(r.get("val_delta_mse")) for r in (first, later, late)]
            neg_mlp = sum((m["train_rho"] or 0) > 0 and (m["val_rho"] or 0) < 0
                          for m in modules[g] if m["module_type"] == "mlp")
            train_gain = end["train_cumulative_delta_mse"]
            val_gain = end["val_cumulative_delta_mse"]
            attention = [r for r in heads.get(g, []) if r["head"] == "mean"]
            finals = [r for r in attention if r["iteration"] ==
                      max(t["iteration"] for t in attention if t["block_index"] == r["block_index"])]
            deep = [r for r in finals if r["block_index"] > 20]
            entropy = mean(r["normalized_entropy"] for r in deep)
            q_norm = mean(r["norm_wq"] for r in deep)
            last = [r for r in segments if r["group"] == g and r["to"] == 30]
            tail_gain = fmt(last[0]["val_delta_mse"]) if last else "unavailable"
            stability = summary["groups"][g]["numerical_events"]
            lines.append(f"- {g} 组的 Block 10→11、11→30、20→30 验证 MSE 降幅分别为 "
                         f"{gains[0]}、{gains[1]}、{gains[2]}，最后五层合计 {tail_gain}。"
                         f"截至 Block {end['block_index']}，验证与训练 MSE 累计降幅之比为 "
                         f"{fmt(ratio(val_gain, train_gain))}。MLP 有 {neg_mlp} 次训练改善而验证变差。"
                         f"Block 21–30 的平均归一化熵为 {fmt(entropy)}，平均 WQ 范数为 {fmt(q_norm)}，"
                         f"记录到 {stability} 次求解数值异常。")
        for g, other, label in (("B", "A", "仅降低 Attention Ridge"), ("C", "B", "同时降低 MLP Ridge"),
                                ("D", "B", "Attention 去除剩余 Ridge")):
            new, old = (summary["groups"][key]["final"] for key in (g, other))
            if new["block_index"] == old["block_index"] == 30:
                later, original_later = indexed[g, 11, 30], indexed[other, 11, 30]
                more = later["val_delta_mse"] - original_later["val_delta_mse"]
                acc = new["val_accuracy"] - old["val_accuracy"]
                lines.append(f"- {label}（{g} 对 {other}）的最终 Train/Val MSE 额外降幅为 "
                             f"{fmt(old['train_mse'] - new['train_mse'])} / {fmt(old['val_mse'] - new['val_mse'])}，"
                             f"Val accuracy 相差 {pct(acc, True)}。Block 11→30 的额外验证 MSE 降幅为 {fmt(more)}。")
        lines.extend(["", "## 解释与外推", ""])
        candidate = [s for g, s in summary["groups"].items() if g != "A" and s["final"]["block_index"] == 30]
        if candidate and ("A", 20, 30) in indexed:
            best = min(candidate, key=lambda s: s["final"]["val_mse"])
            g = best["final"]["group"]
            late = indexed[g, 20, 30]
            first = indexed[g, 10, 11]
            previous = indexed["A", 20, 30]
            lines.append(f"以 Block 30 验证 MSE 做结果比较，{g} 组的 Block 10→11 验证降幅为 "
                         f"{fmt(first['val_delta_mse'])}，Block 20→30 的降幅为 {fmt(late['val_delta_mse'])}，"
                         f"相对 A 增量为 {fmt(late['val_delta_mse'] - previous['val_delta_mse'])}。"
                         "区间收益和计算效率应共同用于判断是否值得继续加深。")
        lines.extend(["Ridge 是组间唯一主动改变的训练条件。局部退化、训练和验证的分离可分别支持"
                      "优化或泛化方面的解释。模型容量和贪心冻结需要单独的受控实验识别。"
                      "从 Block 1 开始重新训练，以及扩到 50 或 100 层，均超出本次观察深度。"
                      "若 Block 20→30 仍有同向验证收益，较有依据先验证从 Block 1 改 Ridge；"
                      "继续扩深仍需用实测边际收益和每小时验证收益支持。"
                      "结论只覆盖一个冻结前缀和一套配对初始化。", ""])
    lines.extend(["[完整逐轮指标](metrics.csv) · [模块指标](module_metrics.csv) · [Block 指标](block_metrics.csv)"
                  " · [退化事件](degradation_events.csv) · [经验拟合参数](depth_scaling_fits.json)"
                  " · [复现检查](verification.json) · [图表](plots/)", ""])
    atomic_text(path, "\n".join(lines))


def analyze(output):
    import yaml

    settings = yaml.safe_load((output / "experiment_config.yaml").read_text())
    verification = json.loads((output / "verification.json").read_text())
    modules, blocks, heads, groups = {}, {}, {}, {}
    metrics, events = [], []
    for group in RIDGES:
        directory = output / f"group_{group}"
        records = [json.loads(path.read_text()) for path in sorted((directory / "records").glob("*.json"))]
        modules[group] = [r["module"] for r in records]
        heads[group] = [row for r in records for row in r["heads"]]
        for record in records:
            metrics.extend(record["metrics"])
            events.append(degradation(record["metrics"], record["module"]))
        blocks[group] = block_series(group, modules[group], verification["prefix_metrics"])
        failure_path = directory / "failure.json"
        failure = json.loads(failure_path.read_text()) if failure_path.exists() else None
        partial = []
        if failure and (directory / "rounds.jsonl").exists():
            partial = [json.loads(row) for row in (directory / "rounds.jsonl").read_text().splitlines()]
            partial = [r for r in partial if (r["block_index"], r["module_type"]) ==
                       (failure["block_index"], failure["module_type"])]
            metrics.extend(partial)
        group_events = [r for r in events if r["group"] == group]
        group_summary = {"final": blocks[group][-1], "failure": failure,
                         "rejected": sum(not r["accepted"] for r in modules[group]),
                         "final_one_step_qk": sum(r["final_qk_cg_iterations"] == 1 for r in group_events),
                         "numerical_events": int(bool(failure)),
                         "degradation": {}}
        for key in ("solver_seconds", "diagnostic_seconds", "reference_replay_seconds",
                    "actual_solver_seconds", "actual_diagnostic_seconds", "wall_seconds"):
            group_summary[key] = sum(r.get(key) or 0 for r in modules[group])
        timing = directory / "timing.json"
        group_summary["group_wall_seconds"] = (json.loads(timing.read_text()).get("wall_seconds",
            group_summary["wall_seconds"]) if timing.exists() else group_summary["wall_seconds"])
        for key in ("cg_iterations", "gn_accepted", "gn_rejected", "numerical_events"):
            group_summary[key] = (group_summary.get(key, 0) + sum(r.get(f"total_{key}") or 0 for r in modules[group])
                                  + sum(r.get(key) or 0 for r in partial))
        for kind in ("attention", "mlp"):
            selected = [r for r in group_events if r["module_type"] == kind and r["trajectory_available"]]
            group_summary["degradation"][kind] = {
                "tracked": len(selected),
                "max_90pct": sum(r["exceeded_90pct"] for r in selected),
                "final_90pct": sum((r["final_degradation"] or 0) > .9 for r in selected),
                "recovered_90pct": sum(r["recovered_90pct"] is not None for r in selected)}
        groups[group] = group_summary

    all_blocks = [row for rows in blocks.values() for row in rows]
    segments = [segment for series in blocks.values() for segment in changes(series, SEGMENTS)]
    transitions = [segment for series in blocks.values() for segment in changes(series, TRANSITIONS)]
    fits = scaling(blocks)
    summary = {"groups": groups, "focus_depths": [r for r in all_blocks if r["block_index"] in FOCUS],
               "train_tokens": verification["train_tokens_used"], "val_tokens": verification["val_tokens_used"],
               "test_tokens": 0, "segments": segments, "transitions": transitions,
               "max_abs_block_identity_error": max((abs(r.get(f"{s}_block_identity_error") or 0)
                                                    for r in all_blocks for s in SPLITS), default=0),
               "max_abs_cumulative_identity_error": max((abs(r.get(f"{s}_cumulative_identity_error") or 0)
                                                    for r in all_blocks for s in SPLITS), default=0)}
    write_csv(output / "metrics.csv", metrics)
    write_csv(output / "module_metrics.csv", [row for rows in modules.values() for row in rows])
    write_csv(output / "block_metrics.csv", all_blocks)
    write_csv(output / "attention_diagnostics.csv", [row for rows in heads.values() for row in rows])
    write_csv(output / "degradation_events.csv", events)
    write_csv(output / "segment_metrics.csv", segments)
    write_csv(output / "transition_metrics.csv", transitions)
    write_json(output / "depth_scaling_fits.json", fits)
    write_json(output / "summary.json", summary)
    plots(output, blocks, modules, heads, events, fits, segments)
    report(output / "analysis_zh.md", summary, settings, fits, transitions, segments, modules, heads)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    analyze(args.directory)
