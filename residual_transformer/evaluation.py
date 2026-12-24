from __future__ import annotations

from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def write_curves(history: list[dict], run_dir: Path) -> None:
    names = [entry["stage_name"].replace("block_", "B").replace("_", " ") for entry in history]
    specs = [
        ("embedding_mse.png", "Mean squared distance per token",
         [("Train", "train_embedding_mse"), ("Validation", "validation_embedding_mse")]),
        ("accuracy.png", "Next token accuracy (%)",
         [("Train", "train_next_token_accuracy"), ("Validation", "validation_next_token_accuracy"),
          ("Validation top 5", "validation_top5_accuracy")]),
        ("residual_reduction.png", "Training residual reduction (%)", [("Reduction", "residual_reduction_ratio")]),
    ]
    for filename, ylabel, curves in specs:
        fig = Figure(figsize=(9, 4), dpi=150, layout="constrained")
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        for label, key in curves:
            scale = 1 if filename == "embedding_mse.png" else 100
            xs = [i for i, entry in enumerate(history) if entry.get(key) is not None]
            ax.plot(xs, [scale * history[i][key] for i in xs], marker="o", label=label)
        ax.set_xticks(range(len(names)), names, rotation=28, ha="right")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
        if len(curves) > 1:
            ax.legend()
        fig.savefig(run_dir / filename)
