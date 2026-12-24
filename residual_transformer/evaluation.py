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
    ticks = list(range(len(names)))
    tick_labels = names
    if len(names) > 14:
        last_block = max(entry["block_index"] or 0 for entry in history)
        stride = max(1, (last_block + 5) // 6)
        ticks = [0]
        tick_labels = ["Embedding"]
        for i, entry in enumerate(history):
            block = entry["block_index"]
            if entry["module_type"] == "mlp" and block and (block % stride == 0 or block == last_block):
                ticks.append(i)
                tick_labels.append(f"Block {block}")
    for filename, ylabel, curves in specs:
        fig = Figure(figsize=(9, 4), dpi=150, layout="constrained")
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        for label, key in curves:
            scale = 1 if filename == "embedding_mse.png" else 100
            xs = [i for i, entry in enumerate(history) if entry.get(key) is not None]
            ax.plot(xs, [scale * history[i][key] for i in xs], marker="o", markersize=3, label=label)
        ax.set_xticks(ticks, tick_labels, rotation=28 if len(names) <= 14 else 0,
                      ha="right" if len(names) <= 14 else "center")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
        if len(curves) > 1:
            ax.legend()
        fig.savefig(run_dir / filename)
