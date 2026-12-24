"""Rebuild tables and eight convergence figures from committed iteration metrics."""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
from statistics import median
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .local_solver_convergence import atomic_text

MILESTONES = (2, 5, 10, 20, 50)


def read_rows(path: Path) -> list[dict]:
    with path.open() as stream:
        return [{k: (None if v == "" else v in ("True", "true") if v in ("True", "False", "true", "false")
                     else float(v)) for k, v in row.items()} for row in csv.DictReader(stream)]


def format_number(value, precision=7):
    return "—" if value is None or not math.isfinite(value) else f"{value:.{precision}g}"


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |",
                       *("| " + " | ".join(map(str, row)) + " |" for row in rows)])


def analyze(directory: Path) -> None:
    modules = {path.parent.name: read_rows(path) for path in sorted(directory.glob("B*/metrics.csv"))}
    if not modules:
        raise ValueError("no module metrics found")
    plots = directory / "combined_plots"
    plots.mkdir(exist_ok=True)
    metadata = json.loads((directory / "experiment_metadata.json").read_text())
    summary = ["# Local solver convergence", "",
               f"Source: `{metadata['source_checkpoint']}`; SHA-256: `{metadata['source_sha256']}`.",
               f"Device: {metadata['runtime_config']['device']}; PyTorch: {metadata['pytorch_version']}; "
               f"train/validation tokens: {metadata['train_tokens']:,}/{metadata['val_tokens']:,}.",
               "Mode: exact per-module seed refit, fixed original prefixes, one continuous trajectory. "
               "The output projection starts at zero. Alpha is never absorbed. "
               "Damping resets each GN call, exactly as in the original implementation. "
               "Damping is excluded from the reported training objective.", "",
               "Missing iterations are shown as —. Tables are regenerated during the run; "
               "only completed iterations are included. Validation is used exclusively for diagnostics.", ""]
    for title, key in [("A: Validation residual reduction", "val_rho"),
                       ("B: Training residual reduction", "train_rho"),
                       ("C: Validation direction alignment", "val_c"),
                       ("D: Validation accuracy", "val_accuracy")]:
        contents = []
        for name, rows in modules.items():
            indexed = {int(r["iteration"]): r for r in rows}
            contents.append([name, *(format_number(indexed.get(i, {}).get(key)) for i in MILESTONES)])
        summary += [f"## Table {title}", "", table(["Module", *(f"Iter {i}" for i in MILESTONES)], contents), ""]
    benefit_rows, solver_rows, best_rows, comparability_rows, cg_group_rows = [], [], [], [], []
    flat = []
    for name, rows in modules.items():
        indexed = {int(r["iteration"]): r for r in rows}
        first, last = indexed.get(2), indexed.get(50)
        gain = last["val_rho"] - first["val_rho"] if first and last else None
        relative = gain / first["val_rho"] if gain is not None and abs(first["val_rho"]) > 1e-8 else None
        extra = last["cumulative_solver_time_seconds"] - first["cumulative_solver_time_seconds"] if first and last else None
        rate = gain / extra if gain is not None and extra > 1e-9 else None
        benefit_rows.append([name, *(format_number(v) for v in (gain, relative, extra, rate))])
        reports = [json.loads(line) for line in (directory / name / "solver_diagnostics.jsonl").read_text().splitlines()]
        cg = [c for report in reports for c in report["cg"]]
        gn = [g for report in reports for g in report["gn"]]
        for group in sorted({c["group"] for c in cg}):
            entries = [c for c in cg if c["group"] == group]
            cg_group_rows.append([name, group, str(len(entries)),
                format_number(sum(c["cg_converged"] for c in entries) / len(entries)),
                format_number(sum(c["cg_reached_max_iter"] for c in entries) / len(entries)),
                str(sum(c["cg_breakdown"] for c in entries)),
                format_number(median(c["relative_residual"] for c in entries)),
                format_number(entries[-1]["relative_residual"])])
        cg_rate = sum(c["cg_converged"] for c in cg) / len(cg) if cg else None
        gn_rate = sum(g["accepted"] for g in gn) / len(gn) if gn else None
        final_gradient = next((row.get("stationarity_gradient_norm") for row in reversed(rows)
                               if row.get("stationarity_gradient_norm") is not None), None)
        solver_rows.append([name, format_number(cg_rate), format_number(gn_rate),
                            format_number(first.get("regularized_objective") if first else None),
                            format_number(last.get("regularized_objective") if last else None), format_number(final_gradient)])
        eligible = [r for r in rows if r["iteration"] > 0]
        if eligible:
            best_rows.append([name, *(str(int(select(eligible, key=lambda r: r[key])["iteration"]))
                                      for select, key in [(min, "train_mse_after"), (min, "val_mse_after"),
                                                          (max, "val_accuracy"), (max, "val_rho")])])
        comparison_path = directory / name / "iteration_2_comparison.json"
        if comparison_path.exists():
            comparison = json.loads(comparison_path.read_text())
            comparability_rows.append([name, *(format_number(comparison[k]) for k in
                                       ("train_mse_token_difference", "val_mse_token_difference", "alpha_difference"))])
        flat += [{"module": name, **row} for row in rows if int(row["iteration"]) in MILESTONES]
    summary += ["## Table E: Extra optimization benefit (50 minus 2)", "",
                table(["Module", "Absolute rho gain", "Relative gain", "Extra solver seconds", "Gain/second"], benefit_rows), "",
                "Ratios with |rho(2)| <= 1e-8 are omitted. Small absolute changes should be interpreted "
                "alongside rounding and replay errors, regardless of their relative percentage.", "",
                "## Table F: Solver convergence", "",
                table(["Module", "True CG convergence rate", "GN acceptance rate", "Iter 2 objective", "Iter 50 objective", "Latest key-iteration gradient norm"], solver_rows), "",
                "CG convergence uses the freshly evaluated equation residual divided by the RHS norm. "
                "The original recursive stopping status is also retained. GN objectives in the detailed log "
                "regularize the active parameter group; phase and iteration objectives regularize all module weights.", "",
                "## CG convergence by parameter group", "",
                table(["Module", "Group", "Solves", "Converged fraction", "Iteration-limit fraction", "Breakdowns", "Median true relative residual", "Last true relative residual"], cg_group_rows), "",
                "## Best observed iteration (diagnostics only)", "",
                table(["Module", "Train MSE", "Validation MSE", "Validation accuracy", "Validation rho"], best_rows), "",
                "## Iteration 2 minus original checkpoint", "",
                table(["Module", "Train squared error/token", "Validation squared error/token", "Unclipped alpha"], comparability_rows), "",
                "The original module baseline is evaluated separately using its already absorbed alpha. "
                "No result or validation-selected checkpoint is written into the source model.", "",
                "## Findings", ""]
    for name, rows in modules.items():
        indexed = {int(r["iteration"]): r for r in rows}
        a, b = indexed.get(2), indexed.get(50)
        if a and b:
            dt, dv = b["train_rho"] - a["train_rho"], b["val_rho"] - a["val_rho"]
            interpretation = ("additional fitting improves both residual reductions" if dt > 0 and dv > 0
                              else "additional fitting improves training but reduces validation residual benefit" if dt > 0 and dv < 0
                              else "residual benefit has plateaued or is not monotone; inspect regularization and solver diagnostics")
            summary += [f"- {name}: train rho gain {dt:.8g}, validation rho gain {dv:.8g}; "
                        f"validation accuracy change {b['val_accuracy'] - a['val_accuracy']:.8g}. {interpretation}."]
        else:
            summary += [f"- {name}: completed through iteration {int(rows[-1]['iteration'])}; the 2-to-50 comparison is pending."]
    summary += ["", "These are six fixed-prefix local experiments. A plateau does not establish a global optimum "
                "or a representational limit. Training MSE need not predict validation accuracy. "
                "CG iteration limits and GN rejection must be examined before attributing a plateau to local convergence.", "",
                "## Timing and metric definitions", "",
                "MSE is per scalar; token_squared_error is per token. Cosines use global dot products/norms. "
                "Validation uses the training-selected clipped alpha and may have negative rho. Undefined zero-direction "
                "cosines/alphas are blank. rho_formula_error compares rounded candidate evaluation with the algebraic formula. "
                "Solver time excludes phase-objective, balancing-output, true-CG-residual, and key-gradient diagnostics; "
                "evaluation time is separate. Device synchronization bounds the measurements. Concurrent training can "
                "increase wall time, so this timing is not an isolated hardware benchmark. Parameter changes following "
                "equivalent balancing are not independent functional contributions.", ""]
    atomic_text(directory / "summary.md", "\n".join(summary))
    if flat:
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in flat for k in row)))
        writer.writeheader()
        writer.writerows(flat)
        atomic_text(directory / "summary.csv", stream.getvalue())

    def figure(filename, count=None):
        count = max(2, len(modules)) if count is None else count
        fig = Figure(figsize=(12, 3.2 * math.ceil(count / 2)), dpi=140, layout="constrained")
        FigureCanvasAgg(fig)
        axes = list(fig.subplots(math.ceil(count / 2), 2, squeeze=False).flat)
        return fig, axes

    for filename, key, title in [("01_training_alignment.png", "train_c", "Training direction alignment"),
                                  ("02_validation_alignment.png", "val_c", "Validation direction alignment")]:
        fig, axes = figure(filename, 2)
        for name, rows in modules.items():
            ax = axes[0 if "ATTENTION" in name else 1]
            points = [r for r in rows if r.get(key) is not None]
            ax.plot([r["iteration"] for r in points], [r[key] for r in points], label=name)
        for ax, kind in zip(axes, ("Attention", "MLP")):
            ax.set(xlabel="Alternating iterations", ylabel="Global cosine", title=f"{title}: {kind}")
            if ax.lines:
                ax.legend()
            ax.grid(alpha=.2)
        fig.savefig(plots / filename)

    specs = [("03_residual_reduction.png", [("train_rho", "Train"), ("val_rho", "Validation")], "Actual residual reduction", False),
             ("04_mse.png", [("train_mse_after", "Train"), ("val_mse_after", "Validation")], "MSE per scalar", False),
             ("04_mse_change_from_iteration_2.png", [("train_mse_after", "Train"), ("val_mse_after", "Validation")], "MSE change from iteration 2", False),
             ("05_accuracy.png", [("train_accuracy", "Train"), ("val_accuracy", "Validation")], "Next-token accuracy", False),
             ("06_optimization.png", [("regularized_objective", "Objective"), ("stationarity_gradient_norm", "Stationarity"),
                                       ("cg_max_relative_residual", "CG relative residual"), ("gn_damping", "GN damping")], "Convergence diagnostics", True),
             ("07_parameter_groups.png", [], "Sequential data-objective decrease", False),
             ("08_compute_efficiency.png", [("val_rho", "Validation rho")], "Validation residual reduction", False)]
    for filename, curves, ylabel, logarithmic in specs:
        fig, axes = figure(filename)
        for ax, (name, rows) in zip(axes, modules.items()):
            xkey = "cumulative_solver_time_seconds" if filename.startswith("08") else "iteration"
            local_curves = curves
            if filename.startswith("07"):
                phases = ("WO", "WV", "QK", "final_WO") if "ATTENTION" in name else ("W2", "W1", "final_W2")
                local_curves = [(f"delta_after_{p}_data_objective", p) for p in phases]
            for key, label in local_curves:
                points = [r for r in rows if r.get(key) is not None]
                reference = next((r[key] for r in rows if int(r["iteration"]) == 2), 0.0)
                offset = reference if "change_from" in filename else 0.0
                if "change_from" in filename:
                    points = [r for r in points if r["iteration"] >= 2]
                ax.plot([r[xkey] for r in points], [r[key] - offset for r in points], label=label)
            if filename == "04_mse.png":
                original = json.loads((directory / name / "original_baseline.json").read_text())["recomputed"]
                ax.axhline(original["val_mse_after"], color="tab:orange", linestyle=":", label="Original validation, iter 2")
            if "change_from" in filename:
                ax.axhline(0, color="gray", linestyle=":")
            if filename.startswith("08"):
                for row in rows:
                    if int(row["iteration"]) in MILESTONES:
                        ax.annotate(str(int(row["iteration"])), (row[xkey], row["val_rho"]))
            if logarithmic:
                ax.set_yscale("symlog", linthresh=1e-8)
            ax.set(xlabel="Cumulative solver seconds" if xkey != "iteration" else "Alternating iterations",
                   ylabel=ylabel, title=name)
            ax.legend(fontsize=7)
            ax.grid(alpha=.2)
        for ax in axes[len(modules):]:
            ax.set_visible(False)
        fig.savefig(plots / filename)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    analyze(parser.parse_args().directory)


if __name__ == "__main__":
    main()
