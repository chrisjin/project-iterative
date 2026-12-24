"""Read-only trajectory analysis and Chinese reporting for experiment 3."""
from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from statistics import median

from residual_transformer.train import json_record

from .analyze_fixed_prefix import describe, number, table
from .fixed_prefix_multi_init import write_metrics
from .local_solver_convergence import atomic_text

LEVELS = (50, 90, 99)


def read_rows(path):
    if not path.exists():
        return []
    with path.open(newline="") as stream:
        def parse(value):
            if value == "":
                return None
            if value in ("True", "False"):
                return value == "True"
            try:
                return int(value)
            except ValueError:
                try:
                    return float(value)
                except ValueError:
                    return value
        return [{key: parse(v) for key, v in row.items()} for row in csv.DictReader(stream)]


def by_seed(rows):
    series = defaultdict(list)
    for row in rows:
        series[row["seed"]].append(row)
    return {seed: sorted(group, key=lambda row: row["iteration"]) for seed, group in series.items()}


def trajectory(rows):
    first_one = next((r["iteration"] for r in rows if r["qk_cg_iterations"] == 1), None)
    confirmed = next((a["iteration"] for a, b, c in zip(rows, rows[1:], rows[2:])
                      if c["iteration"] - a["iteration"] == 2
                      and all(r["qk_cg_iterations"] == 1 for r in (a, b, c))), None)
    train_peak = val_peak = None
    thresholds = {}
    result = []
    for row in rows:
        rho = row["train_rho"]
        if rho is None:
            continue
        if train_peak is None or rho > train_peak["train_rho"]:
            train_peak = row
        if val_peak is None or row["val_rho"] > val_peak["val_rho"]:
            val_peak = row
        peak = train_peak["train_rho"]
        degradation = 1 - rho / peak if peak > 0 else None
        for level in LEVELS:
            event = thresholds.get(level)
            if event is None and degradation is not None and degradation >= level / 100:
                thresholds[level] = {"iteration": row["iteration"], "prior_peak_iteration": train_peak["iteration"],
                                     "prior_peak_rho": peak, "recovery_iteration": None}
            if event is not None and event["recovery_iteration"] is None and rho >= event["prior_peak_rho"]:
                event["recovery_iteration"] = row["iteration"]
        result.append({**row, "peak_rho": peak,
                       "peak_iteration_so_far": train_peak["iteration"],
                       "degradation": degradation})
    return result, {"first_one": first_one, "first_three_ones_start": confirmed,
                    "first_three_ones_confirmed": confirmed + 2 if confirmed is not None else None,
                    "events": thresholds, "best_train": train_peak, "best_val": val_peak}


def axes_grid(count, columns=1):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    rows = math.ceil(count / columns)
    fig = Figure(figsize=(6.2 * columns, 3.25 * rows), dpi=135, layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(rows, columns, squeeze=False).ravel()
    for ax in axes[count:]:
        ax.set_visible(False)
    return fig, axes


def plot_lines(directory, name, series, specs, *, log_scale=False, legend=True, columns=1):
    fig, axes = axes_grid(len(specs), columns)
    for ax, (field, title) in zip(axes, specs):
        for label, rows in series.items():
            if not rows:
                continue
            xs = [row["iteration"] for row in rows]
            ys = [row.get(field) for row in rows]
            ys = [float("nan") if y is None or (log_scale and y <= 0) else y for y in ys]
            is_sparse = field in ("spectral_ratio", "spectral_to_total_shift")
            if is_sparse:
                points = [(x, y) for x, y in zip(xs, ys) if math.isfinite(y)]
                xs, ys = zip(*points) if points else ([], [])
            ax.plot(xs, ys, label=label, linewidth=1.15, marker="." if is_sparse else None)
        ax.set(ylabel=title, xlabel="Alternation")
        if log_scale:
            ax.set_yscale("log")
        ax.grid(alpha=0.25)
    if legend:
        axes[0].legend(fontsize=7, ncols=4)
    fig.savefig(directory / f"{name}{'_log' if log_scale else ''}.png")


def comparison(difference):
    if difference is None:
        return "未出现"
    return "先" if difference < 0 else "后" if difference > 0 else "同轮"


def stage_a(original, output):
    records = read_rows(original / "metrics.csv")
    summary = json.loads((original / "summary.json").read_text())
    log_text = (original / "experiment.log").read_text()
    keyed = {(r["seed"], r["iteration"]): r for r in records}
    expected = {(seed, i) for seed in summary["seeds"] for i in range(51)}
    if (not summary["complete"] or len(summary["seeds"]) != 20
            or set(keyed) != expected or len(keyed) != len(records)
            or "EXPERIMENT COMPLETE" not in log_text):
        raise ValueError("incomplete or inconsistent experiment 2 inputs")
    rows, events = [], []
    for seed, series in by_seed(records).items():
        done, info = trajectory(series)
        best_train, best_val, final = info["best_train"], info["best_val"], done[-1]
        for row in done:
            for split in ("train", "val"):
                c, alpha = row[f"{split}_c"], row[f"{split}_alpha_star"]
                row[f"{split}_output_ratio"] = c / alpha if c is not None and abs(alpha or 0) > 1e-12 else None
            rows.append({**row, "degradation": row["degradation"] if row["degradation"] is not None else math.nan,
                         "max_train_rho": best_train["train_rho"], "max_train_iteration": best_train["iteration"],
                         "max_val_rho": best_val["val_rho"], "max_val_iteration": best_val["iteration"],
                         "final_train_rho": final["train_rho"], "final_val_rho": final["val_rho"],
                         **{k: v for k, v in info.items() if k.startswith("first_")},
                         **{f"degradation_{level}_{key}": info["events"].get(level, {}).get(key)
                            for level in LEVELS for key in ("iteration", "prior_peak_iteration", "prior_peak_rho",
                                                           "recovery_iteration")},
                         **{f"first_one_minus_degradation_{level}": info["first_one"] - info["events"][level]["iteration"]
                            if info["first_one"] is not None and level in info["events"] else None for level in LEVELS},
                         **{f"first_three_confirmed_minus_degradation_{level}":
                            info["first_three_ones_confirmed"] - info["events"][level]["iteration"]
                            if info["first_three_ones_confirmed"] is not None and level in info["events"] else None
                            for level in LEVELS}})
        events.append(rows[-1])
    for row in summary["final_by_train_rho"]:
        if any(row[key] != keyed[row["seed"], 50][key] for key in ("train_rho", "val_rho", "qk_cg_iterations")):
            raise ValueError("experiment 2 final trajectory differs from summary")
    write_metrics(output / "original_trajectory_analysis.csv", rows)
    plots = output / "plots"
    plots.mkdir(exist_ok=True)
    groups = {str(seed)[-2:]: series for seed, series in by_seed(rows).items()}
    plot_lines(plots, "01_original_train_rho", groups, [("train_rho", "Training rho")])
    plot_lines(plots, "01_original_train_rho", groups, [("train_rho", "Training rho")], log_scale=True)
    plot_lines(plots, "02_original_qk_cg", groups, [("qk_cg_iterations", "QK CG iterations")])
    plot_lines(plots, "original_other_trajectories", groups, [
        ("val_rho", "Validation rho"), ("degradation", "Drawdown from peak"),
        ("wv_cg_iterations", "WV CG iterations"), ("gn_accepted", "GN accepted"),
        ("train_c", "Training cosine"), ("val_c", "Validation cosine"),
        ("train_alpha_star", "Training alpha*"), ("val_alpha_star", "Validation alpha*"),
        ("train_output_ratio", "Training output ratio"), ("gn_damping", "GN damping")], columns=2)
    plot_lines(plots, "original_positive_trajectories", groups, [
        ("val_rho", "Positive validation rho"), ("train_output_ratio", "Training output ratio"),
        ("val_output_ratio", "Validation output ratio"),
        ("train_c", "Positive training cosine"), ("val_c", "Positive validation cosine"),
        ("train_alpha_star", "Training alpha*"), ("val_alpha_star", "Positive validation alpha*"),
        ("gn_damping", "GN damping")], log_scale=True, columns=2)
    lines = ["# 实验三阶段 A：实验二历史轨迹", "",
             "已核对原始 CSV 的 20 × 51 条记录、汇总中的第 50 轮指标与日志完成标记。第 0 轮仅为初始化。",
             "连续三轮信号以第三轮为可观测确认时点。退化后的恢复按重新达到该事件前的历史峰值判定。", ""]
    lines += table(["Seed", "训练峰值 / 轮", "训练最终", "验证峰值 / 轮", "验证最终", "首个 1 步",
                    "三轮确认", "50% / 恢复", "90% / 恢复", "99% / 恢复"],
                   [[r["seed"], f"{number(r['max_train_rho'])} / {r['max_train_iteration']}", number(r["train_rho"]),
                     f"{number(r['max_val_rho'])} / {r['max_val_iteration']}", number(r["val_rho"]),
                     r["first_one"], r["first_three_ones_confirmed"], *(
                         f"{r[f'degradation_{level}_iteration'] or '—'} / "
                         f"{r[f'degradation_{level}_recovery_iteration'] or '—'}" for level in LEVELS)]
                    for r in events])
    lines += [""]
    for level in LEVELS:
        counts = Counter(comparison(r[f"first_one_minus_degradation_{level}"]) for r in events
                         if r[f"degradation_{level}_iteration"] is not None)
        continuous = Counter(comparison(r[f"first_three_confirmed_minus_degradation_{level}"]) for r in events
                             if r[f"degradation_{level}_iteration"] is not None)
        lines += [f"- {level}% 阈值共 {sum(counts.values())} 个 seed。首个 QK 一步在退化前 {counts['先']}、"
                  f"同轮 {counts['同轮']}、退化后 {counts['后']}、未出现 {counts['未出现']}。"
                  f"连续三轮信号的确认分别为 {continuous['先']}、{continuous['同轮']}、"
                  f"{continuous['后']}、{continuous['未出现']}。"]
    lines += ["", "完整逐轮变化、峰值、恢复轮次、步长、GN 与 CG 状态见 `original_trajectory_analysis.csv`。", ""]
    atomic_text(output / "original_trajectory_report.md", "\n".join(lines))
    return keyed


def analyze_group(metrics, substeps, attention, curvature, rounds):
    per_seed = []
    trajectories = {}
    statuses = Counter()
    for seed, series in by_seed(metrics).items():
        derived, info = trajectory(series)
        trajectories[seed] = derived
        final = next((r for r in derived if r["iteration"] == rounds), None)
        best = info["best_train"]
        if best is not None and best["iteration"] == 0:
            best = max((r for r in derived if r["iteration"]), key=lambda r: r["train_rho"], default=None)
        steps = [r for r in substeps if r["seed"] == seed]
        qk = [r for r in curvature if r["seed"] == seed]
        failures = [{"iteration": r["iteration"], "error": r["numerical_error"]}
                    for r in series if r["numerical_error"]]
        probes = [r for r in steps if r["numerical_error"]]
        wv_errors = [r for r in series if r["wv_cg_status"] not in (None, "converged", "iteration_limit")]
        qk_errors = [r for r in qk if r["status"] not in ("converged", "iteration_limit")]
        nonfinite_trials = [(r["iteration"], r["attempt"], eta) for r in qk
                            for eta, loss in json.loads(r["line_search_trials"]) if loss is None]
        statuses.update(r["wv_cg_status"] for r in wv_errors)
        statuses.update(r["status"] for r in qk_errors)
        for key, items in (("failed_round", failures), ("failed_probe", probes), ("nonfinite_gn_trial", nonfinite_trials)):
            if items:
                statuses[key] += len(items)
        onset = next((b["iteration"] for a, b in zip(derived, derived[1:])
                      if b["train_rho"] < a["train_rho"]), None)
        # Record the first round-to-round loss, and the 90% drawdown crossing separately.
        events = {}
        for name, iteration in (("first_loss", onset), ("first_90_percent", info["events"].get(90, {}).get("iteration"))):
            if iteration is None:
                continue
            stage_rows = [r for r in steps if r["iteration"] == iteration]
            direct = [r for r in stage_rows if not r["counterfactual"] and r["delta_mse"] is not None]
            harmful = [r for r in direct if r["delta_mse"] < 0]
            events[name] = {"iteration": iteration, "first_mse_increase": harmful[0]["stage"] if harmful else None,
                            "largest_mse_increase": min(harmful, key=lambda r: r["delta_mse"])["stage"]
                            if harmful else None, "substeps": stage_rows}
        snapshot_fields = ("iteration", "train_rho", "val_rho", "train_accuracy", "val_accuracy",
                           "train_c", "train_output_ratio", "train_rho_optimal", "alpha_applied",
                           "qk_cg_iterations", "gn_damping", "normalized_entropy", "logits_std",
                           "curvature_ratio", "spectral_ratio", "wq_norm", "wk_norm", "wv_norm", "wo_norm")
        def snap(row):
            return {key: row[key] for key in snapshot_fields} if row else None

        per_seed.append({
            "seed": seed, "final": snap(final), "best_train": snap(best), "best_val": snap(info["best_val"]),
            "first_qk_one": info["first_one"], "first_sustained_qk_one_confirmation": info["first_three_ones_confirmed"],
            "drawdowns": info["events"], "over_90_percent_drawdown": any(
                r["degradation"] is not None and r["degradation"] > 0.90 for r in derived),
            "events": events, "failures": failures, "nonfinite_gn_trials": nonfinite_trials,
            "failed_counterfactual_refits": len(probes),
            "wv_cg_breakdowns": [{"iteration": r["iteration"], "status": r["wv_cg_status"]} for r in wv_errors],
            "qk_cg_breakdowns": [{"iteration": r["iteration"], "attempt": r["attempt"], "status": r["status"]}
                                 for r in qk_errors],
            "solver_seconds": sum(r["solver_seconds"] for r in series),
            "diagnostic_seconds": sum(r["diagnostic_solver_seconds"] + r["diagnostic_evaluation_seconds"]
                                      for r in series),
            "head_entropy_final": [r["normalized_entropy"] for r in attention
                                   if r["seed"] == seed and r["iteration"] == rounds and r["head"] != "mean"],
        })
    finals = [r["final"] for r in per_seed if r["final"]]
    picked = [r for r in per_seed if r["best_train"]]
    observed = {"final": {key: describe(r[key] for r in finals) for key in
                           ("train_rho", "val_rho", "train_accuracy", "val_accuracy", "normalized_entropy",
                            "train_output_ratio", "curvature_ratio", "spectral_ratio")},
                "best_train_rho": describe(r["best_train"]["train_rho"] for r in picked),
                "best_val_rho": describe(r["best_val"]["val_rho"] for r in per_seed if r["best_val"]),
                "seeds_completed": len(finals),
                "seeds_over_90_percent_degradation": sum(r["over_90_percent_drawdown"] for r in per_seed),
                "seeds_final_qk_one": sum(r["qk_cg_iterations"] == 1 for r in finals),
                "anomalies": dict(statuses), "numerical_anomaly_count": sum(statuses.values()),
                "solver_seconds": sum(r["solver_seconds"] for r in per_seed),
                "diagnostic_seconds": sum(r["diagnostic_seconds"] for r in per_seed),
                "seeds": per_seed}
    return observed, trajectories


def plot_controls(plots, trajectories, statistics, substeps):
    baseline = {str(seed)[-2:]: values for seed, values in trajectories["A"].items()}
    plot_lines(plots, "03_weight_norms", baseline, [(f"{name}_norm", name.upper())
               for name in ("wq", "wk", "wv", "wo")], columns=2)
    plot_lines(plots, "03_weight_norms", baseline, [(f"{name}_norm", name.upper())
               for name in ("wq", "wk", "wv", "wo")], log_scale=True, columns=2)
    plot_lines(plots, "04_attention_entropy", baseline, [("normalized_entropy", "Mean head normalized entropy")])
    plot_lines(plots, "05_logits_std", baseline, [("logits_std", "Mean head logit standard deviation")])
    plot_lines(plots, "05_logits_std", baseline, [("logits_std", "Mean head logit standard deviation")], log_scale=True)
    for log_scale in (False, True):
        plot_lines(plots, "06_outputs", baseline, [("train_output_ratio", "Output / fixed residual"),
                                                  ("train_c", "Training cosine")], log_scale=log_scale, columns=2)
        plot_lines(plots, "08_curvature", baseline, [("curvature_ratio", "Directional curvature / damping"),
                                                    ("spectral_ratio", "Spectral estimate / damping")],
                   log_scale=log_scale, columns=2)
    stages = ("after_WO", "after_WV", "after_QK", "after_QK_balancing", "after_balancing", "after_final_WO")
    fig, axes = axes_grid(len(baseline), 2)
    for ax, seed in zip(axes, baseline):
        for stage in stages:
            data = [r for r in substeps if r["group"] == "A" and str(r["seed"]).endswith(seed)
                    and r["stage"] == stage]
            ax.plot([r["iteration"] for r in data], [r["delta_mse"] for r in data], label=stage)
        ax.axhline(0, linewidth=0.6, color="black")
        ax.set(title=f"Seed …{seed}", xlabel="Alternation", ylabel="Before − after fit MSE")
        ax.legend(fontsize=7, ncols=2)
    fig.savefig(plots / "07_substep_mse.png")
    for metric, filename in (("train_rho", "09_ridge_train"), ("val_rho", "10_ridge_validation")):
        for log_scale in (False, True):
            fig, axes = axes_grid(len(baseline), 2)
            for ax, seed in zip(axes, trajectories["A"]):
                for group, all_rows in trajectories.items():
                    rows = all_rows.get(seed, [])
                    ax.plot([r["iteration"] for r in rows],
                            [r[metric] if not log_scale or r[metric] > 0 else math.nan for r in rows],
                            label=f"Group {group}")
                if log_scale:
                    ax.set_yscale("log")
                ax.set(title=f"Seed {seed}", xlabel="Alternation", ylabel=metric)
                ax.grid(alpha=0.25)
                ax.legend(fontsize=8)
            fig.savefig(plots / f"{filename}{'_log' if log_scale else ''}.png")
    for log_scale in (False, True):
        fig, axes = axes_grid(2, 2)
        for ax, field in zip(axes, ("train_rho", "val_rho"), strict=True):
            for seed in trajectories["A"]:
                values = [next((r["final"] for r in stats["seeds"] if r["seed"] == seed), None)
                          for stats in statistics.values()]
                ax.plot(list(statistics), [r[field] if r and (not log_scale or r[field] > 0) else math.nan
                                          for r in values], marker="o", label=str(seed))
            if log_scale:
                ax.set_yscale("log")
            ax.set(xlabel="Ridge group", ylabel=field)
            ax.legend(fontsize=7)
        fig.savefig(plots / f"11_ridge_paired_final{'_log' if log_scale else ''}.png")
    fig, axes = axes_grid(2, 2)
    for ax, field in zip(axes, ("train_rho", "val_rho"), strict=True):
        all_values = []
        for name, stats in statistics.items():
            paired = [r for r in stats["seeds"] if r["final"] and r["best_train"]]
            xs, ys = [r["final"][field] for r in paired], [r["best_train"][field] for r in paired]
            ax.scatter(xs, ys, label=f"Group {name}")
            all_values.extend(xs + ys)
        if all_values:
            bounds = min(all_values), max(all_values)
            ax.plot(bounds, bounds, linewidth=0.8, color="black")
        ax.set(xlabel=f"Last round {field}", ylabel=f"Train-selected checkpoint {field}")
        ax.legend(fontsize=8)
    fig.savefig(plots / "12_historical_best.png")


def pair_groups(stats):
    baseline = {r["seed"]: r for r in stats["A"]["seeds"]}
    pairs = []
    for group in ("B", "C", "D"):
        for row in stats[group]["seeds"]:
            base = baseline[row["seed"]]
            old, new = base["final"], row["final"]
            pairs.append({"group": group, "seed": row["seed"],
                          "baseline_tier": "low" if row["seed"] in (2026122415, 2026122419) else "high",
                          "train_rho_baseline": old["train_rho"] if old else None,
                          "val_rho_baseline": old["val_rho"] if old else None,
                          "train_rho": new["train_rho"] if new else None,
                          "val_rho": new["val_rho"] if new else None,
                          "delta_train_rho": new["train_rho"] - old["train_rho"] if old and new else None,
                          "delta_val_rho": new["val_rho"] - old["val_rho"] if old and new else None,
                          "failures": row["failures"]})
    return pairs


def report(output, config, verification, statistics, pairs, substeps, curvature):
    smoke = config["smoke_windows"] is not None
    rows = statistics["A"]["seeds"]
    lines = ["# 实验三：Attention 局部求解退化机制诊断", ""]
    if smoke:
        lines += ["本报告来自小窗口冒烟检查，数值仅用于验证输出和流程。", ""]
    lines += [f"实测设备 {config['device']}，PyTorch {config['pytorch_version']}。训练和验证分别使用 "
              f"{config['train_tokens']:,} 和 {config['val_tokens']:,} 个有效 token，每组 "
              f"{config['rounds']} 轮。初始权重按实验二的 CPU 生成器方法重建并由四组共享。",
              "",
              f"完整复现门槛通过：{verification['full_reproduction_passed']}。"
              f"原始文件与固定前缀校验：{verification['original_inputs_unchanged']}、"
              f"{verification['fixed_prefix_unchanged']}。实际复现误差与独立权重比较见 [verification.json](verification.json)。",
              "", "## 直接观察", ""]
    lines += ["实验二的 20 条历史轨迹、三档退化事件和恢复轮次见 "
              "[阶段 A 报告](original_trajectory_report.md)。原始数据项与带惩罚的子问题目标之间的关系见 "
              "[求解器目标](solver_objectives.md)。", "",
              "每条基准轨迹首次出现轮间收益下降及跨过 90% 退化时，逐子步比较未缩放拟合 MSE。"
              "表中最早和最重步骤都排除了只用于诊断的 WO 重拟合副本。", ""]
    lines += table(["Seed", "首次收益下降 / 最早 MSE 上升 / 最重步骤", "90% 退化 / 最早 MSE 上升 / 最重步骤"],
                   [[r["seed"], *(" / ".join(str(event.get(key) or "—") for key in
                                             ("iteration", "first_mse_increase", "largest_mse_increase"))
                                  for event in (r["events"].get("first_loss", {}),
                                                r["events"].get("first_90_percent", {})))] for r in rows])
    lines += [""]
    for stage in dict.fromkeys(r["stage"] for r in substeps if r["group"] == "A" and not r["counterfactual"]):
        sample = [r for r in substeps if r["group"] == "A" and r["stage"] == stage and r["delta_mse"] is not None]
        bad = [r for r in sample if r["delta_mse"] < 0]
        if sample:
            lines += [f"- {stage} 有 {len(bad)}/{len(sample)} 次提高数据 MSE，中位数 ΔMSE "
                      f"{number(median(r['delta_mse'] for r in sample))}，其中 "
                      f"{sum(bool(r['penalized_down_mse_up']) for r in bad)} 次同时降低实际带惩罚目标。"]
    probes = [r for r in substeps if r["group"] == "A" and r["counterfactual"] and r["delta_mse"] is not None]
    for stage in ("after_WV", "after_QK"):
        values = [r["delta_mse"] for r in probes if r["refit_from"] == stage]
        if values:
            lines += [f"- 固定 {stage} 的其他参数并重拟合 WO，副本的中位数 ΔMSE 为 {number(median(values))}。"]
    lines += ["", "下表从各 seed 的训练收益峰值比到最终状态。c² 随方向变化，幅度比度量候选输出缩放。"
              "熵越接近 1，概率越接近均匀。单头极值来自最终轮，便于检查头均值是否掩盖集中现象。", ""]
    def change(r, key):
        return f"{number(r['best_train'][key])} → {number(r['final'][key])}"

    lines += table(["Seed", "Q 范数", "K 范数", "V 范数", "O 范数", "熵", "最终单头熵范围", "logits SD",
                    "幅度比", "c²"],
                   [[r["seed"], *(change(r, key) for key in ("wq_norm", "wk_norm", "wv_norm", "wo_norm",
                                                            "normalized_entropy")),
                     (f"{min(r['head_entropy_final']):.4g}–{max(r['head_entropy_final']):.4g}"
                      if r["head_entropy_final"] else "—"),
                     *(change(r, key) for key in ("logits_std", "train_output_ratio", "train_rho_optimal"))]
                    for r in rows if r["final"] and r["best_train"]])
    lines += ["", "## 时间关系与曲率证据", ""]
    lines += table(["Seed", "首个一步 CG", "连续三轮确认", "90% 退化", "最终 μ", "方向曲率比", "谱比"],
                   [[r["seed"], r["first_qk_one"], r["first_sustained_qk_one_confirmation"],
                     r["drawdowns"].get(90, {}).get("iteration"), number(r["final"]["gn_damping"]),
                     number(r["final"]["curvature_ratio"]), number(r["final"]["spectral_ratio"])]
                    for r in rows if r["final"]])
    last_attempts = group_last_attempts(curvature)
    for label, data in (("一步 QK CG", [r for r in last_attempts if r["iterations"] == 1]),
                        ("多步 QK CG", [r for r in last_attempts if r["iterations"] > 1])):
        directions = [r["curvature_ratio"] for r in data if r["curvature_ratio"] is not None]
        spectral = [r["spectral_ratio"] for r in data if r["spectral_ratio"] is not None]
        if directions:
            lines += ["", f"基准组{label}的方向曲率比中位数为 {number(median(directions))}，"
                      f"{sum(v < 1 for v in directions)}/{len(directions)} 小于 1。"
                      f"谱比中位数为 {number(median(spectral) if spectral else None)}，"
                      f"估计稳定 {sum(bool(r['power_stable']) for r in data)}/{len(spectral)} 次。"]
    first = [r["first_qk_one"] - r["drawdowns"][90]["iteration"] for r in rows
             if r["first_qk_one"] is not None and 90 in r["drawdowns"]]
    if first:
        lines += ["", f"两种事件都出现的 {len(first)} 个基准 seed 中，首个一步 CG 早于 90% 退化 "
                  f"{sum(x < 0 for x in first)} 个，同轮 {sum(x == 0 for x in first)} 个，"
                  f"晚于退化 {sum(x > 0 for x in first)} 个。提前预警还要考虑未出现一步以及先出现后恢复的轨迹。"]
    lines += ["", "曲率比小于 1 表示沿该次求解方向 damping 大于数据曲率。一步收敛与曲率大小的关系"
              "受 RHS 方向和 CG 容差影响。谱估计未达到稳定准则时只代表已探索方向上的曲率量级。"
              "Ridge 实验没有改变 μ，因而没有对 damping 的独立因果作用做干预。", "",
              "## 仅改变 Ridge 的配对对照", ""]
    lines += table(["组", "λ", "完成", "最终 train ρ 均值 / 中位数", "最终 val ρ 均值 / 中位数",
                    "峰值 train / val 均值", "最终 train / val accuracy 均值", "退化 >90%", "最终 QK 一步",
                    "熵 / 输出比中位数", "方向 / 谱比中位数", "异常", "求解 / 诊断秒"],
                   [[group, config["ridge_groups"][group], stats["seeds_completed"],
                     *(f"{number(stats['final'][key]['mean'])} / {number(stats['final'][key]['median'])}"
                       for key in ("train_rho", "val_rho")),
                     f"{number(stats['best_train_rho']['mean'])} / {number(stats['best_val_rho']['mean'])}",
                     f"{number(stats['final']['train_accuracy']['mean'])} / {number(stats['final']['val_accuracy']['mean'])}",
                     stats["seeds_over_90_percent_degradation"], stats["seeds_final_qk_one"],
                     f"{number(stats['final']['normalized_entropy']['median'])} / "
                     f"{number(stats['final']['train_output_ratio']['median'])}",
                     f"{number(stats['final']['curvature_ratio']['median'])} / "
                     f"{number(stats['final']['spectral_ratio']['median'])}",
                     stats["numerical_anomaly_count"],
                     f"{stats['solver_seconds']:.2f} / {stats['diagnostic_seconds']:.2f}"]
                    for group, stats in statistics.items()])
    lines += ["", "以下变化以相同 seed 的基准组为参照。带符号的验证收益独立保留。", ""]
    lines += table(["组", "Seed", "原分组", "最终 train ρ 变化", "最终 val ρ 变化", "失败轮次"],
                   [[r["group"], r["seed"], r["baseline_tier"], number(r["delta_train_rho"]),
                     number(r["delta_val_rho"]), ", ".join(str(f["iteration"]) for f in r["failures"]) or "—"]
                    for r in pairs])
    lines += [""]
    for group, stats in statistics.items():
        spread = stats["final"]["train_rho"]
        if spread["n"]:
            lines += [f"- {group} 组最终 train ρ 范围为 {number(spread['min'])} 至 {number(spread['max'])}，"
                      f"样本标准差 {number(spread['std'])}。数值异常 {stats['anomalies'] or '无'}。"]
            tiers = [[r["final"]["train_rho"] for r in stats["seeds"]
                      if r["final"] and (r["seed"] in (2026122415, 2026122419)) == low]
                     for low in (False, True)]
            if all(tiers):
                lines += [f"- {group} 组原高收益和低收益 seed 的最终训练收益中位数分别为 "
                          f"{number(median(tiers[0]))} 和 {number(median(tiers[1]))}。"]
        if group == "A":
            continue
        compared = [r for r in pairs if r["group"] == group and r["delta_train_rho"] is not None]
        train_up = [r for r in compared if r["delta_train_rho"] > 0]
        low = [r for r in train_up if r["baseline_tier"] == "low"]
        lines += [f"- {group} 组可比较 {len(compared)} 个 seed，训练收益提高 {len(train_up)} 个，其中 "
                  f"{sum(r['delta_val_rho'] > 0 for r in train_up)} 个同时提高验证收益。原低收益组有 "
                  f"{len(low)} 个提高训练收益，其中 {sum(r['delta_val_rho'] > 0 for r in low)} 个同时提高验证收益。"]
    lines += ["", "配对差异由改变其余条件固定的 λ 产生。它同时改变 WO、WV 和 QK 三个子问题，"
              "各子步的相对贡献仍需分别控制。失败的 seed 进入异常统计，组末均值按可用第 50 轮计算。", "",
              "## 按训练峰值选择 checkpoint", ""]
    picked = [(group, r) for group, stats in statistics.items() for r in stats["seeds"]
              if r["best_train"] and r["final"]]
    lines += table(["组", "Seed", "训练选定轮", "train ρ 变化", "val ρ 变化", "val accuracy 变化"],
                   [[group, r["seed"], r["best_train"]["iteration"],
                     *(number(r["best_train"][key] - r["final"][key])
                       for key in ("train_rho", "val_rho", "val_accuracy"))] for group, r in picked])
    train_up = [r for _, r in picked if r["best_train"]["train_rho"] > r["final"]["train_rho"]]
    lines += ["", f"{len(train_up)}/{len(picked)} 个配对挑到训练收益更高的轮次，"
              f"其中 {sum(r['best_train']['val_rho'] > r['final']['val_rho'] for r in train_up)} 个验证收益也更高。"
              "训练收益相同取最早一轮。复评使用冻结前缀和训练选定的步长。", "",
              "## 后续优先级", ""]
    stronger = [(group, [r for r in pairs if r["group"] == group and r["baseline_tier"] == "low"
                         and r["delta_train_rho"] is not None and r["delta_train_rho"] > 0 and r["delta_val_rho"] > 0])
                for group in ("B", "C", "D")]
    promising = [group for group, good in stronger if good and not statistics[group]["numerical_anomaly_count"]]
    if promising:
        lines += [f"优先复查 {'、'.join(promising)} 组的 Ridge 效果，重点区分 WO/WV 与 QK 的 λ。"
                  "按训练峰值保存 checkpoint 可单独验证。后续可固定 λ 测试 damping 或初始化，区分原因与伴随信号。"]
    else:
        lines += ["优先检查交替求解中带惩罚目标与模块实际收益的差距，并独立评估按训练峰值保存。"
                  "可在锁定 λ 后用单独对照修改 damping 或初始化，判断当前相关性是否有独立作用。"]
    lines += ["", "逐次异常信息、配对数据及运行时间见 [summary.json](summary.json)。图表位于 [plots](plots)。", ""]
    atomic_text(output / "analysis_zh.md", "\n".join(lines))


def group_last_attempts(curvature):
    last = {}
    for row in curvature:
        if row["group"] != "A":
            continue
        key = row["seed"], row["iteration"]
        if key not in last or row["attempt"] > last[key]["attempt"]:
            last[key] = row
    return list(last.values())


def complete_analysis(output, config, verification):
    all_metrics = read_rows(output / "metrics.csv")
    substeps = read_rows(output / "substep_metrics.csv")
    attention = read_rows(output / "attention_diagnostics.csv")
    curvature = read_rows(output / "curvature_diagnostics.csv")
    stats, trajectories = {}, {}
    for name in config["ridge_groups"]:
        histories = by_seed([r for r in all_metrics if r["group"] == name])
        if set(histories) != set(config["seeds"]) or any(
                [r["iteration"] for r in rows] != list(range(len(rows)))
                or (rows[-1]["iteration"] != config["rounds"] and not rows[-1]["numerical_error"])
                for rows in histories.values()):
            raise ValueError(f"missing, duplicate, or incomplete diagnostic trajectories for group {name}")
        stats[name], trajectories[name] = analyze_group(
            *[[r for r in rows if r["group"] == name] for rows in (all_metrics, substeps, attention, curvature)],
            config["rounds"])
    pairs = pair_groups(stats)
    write_metrics(output / "ridge_paired_comparison.csv", pairs)
    plot_controls(output / "plots", trajectories, stats, substeps)
    report(output, config, verification, stats, pairs, substeps, curvature)
    atomic_text(output / "summary.json", json_record({
        "complete": True, "rounds": config["rounds"], "ridge": config["ridge_groups"],
        "groups": stats, "paired_comparison": pairs, "verification": verification}))
