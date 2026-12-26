"""Re-evaluate a last or best experiment-six checkpoint on train and/or validation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

from experiments.objective_ablation import load
from experiments.objective_ablation_core import ARCH, GROUPS, TrainableTransformer, corpus, embedding_metrics, evaluate
from residual_transformer.config import resolve_device
from residual_transformer.model import ResidualTransformer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("--checkpoint", choices=("last", "best"), default="last")
    parser.add_argument("--split", choices=("train", "val", "both"), default="both")
    parser.add_argument("--data-dir", type=Path)
    args = parser.parse_args()
    config = yaml.safe_load((args.run / "experiment_config.yaml").read_text())
    device = resolve_device(config["runtime"]["device"])
    torch.set_num_threads(config["runtime"]["torch_cpu_threads"])
    torch.set_float32_matmul_precision("highest")
    data_dir = args.data_dir or Path(config["data"]["path"]).parent
    train, val, identity = corpus(data_dir)
    for name in ("sha256", "split_sha256", "train_target_sha256", "val_target_sha256"):
        if identity[name] != config["data"][name]:
            raise ValueError(f"Corpus fingerprint mismatch for {name}")
    path = args.run / f"group_{args.group}" / f"{args.checkpoint}.pt"
    state = load(path)
    group = state.get("group") or state["progress"]["group"]
    if group != args.group:
        raise ValueError("Checkpoint group mismatch")
    initial = ResidualTransformer(ARCH, identity["vocabulary"], completed=61)
    e0 = initial.embedding.to(device)
    model = TrainableTransformer(initial, args.group).to(device)
    model.backbone.load_state_dict(state["model"])
    if args.group != "D" and not torch.equal(model.embedding, e0):
        raise ValueError("Fixed embedding differs from E₀")
    result = {"checkpoint": str(path), "group": group, "device": str(device),
              "step": state["step"] if args.checkpoint == "best" else state["scheduler"]["completed"],
              "embedding": embedding_metrics(model, e0)}
    splits = ("train", "val") if args.split == "both" else (args.split,)
    for name in splits:
        result[name], _ = evaluate(model, train if name == "train" else val, e0,
                                   config["micro_batch_windows"])
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
