from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .checkpoint import load_checkpoint
from .config import resolve_device
from .data import CharacterTokenizer
from .model import ResidualTransformer


@torch.inference_mode()
def generate(model: ResidualTransformer, tokenizer: CharacterTokenizer,
             prompt: str, count: int) -> str:
    if not prompt or count < 0:
        raise ValueError("use a nonempty prompt and a nonnegative generation length")
    ids = tokenizer.encode(prompt).tolist()
    generated = []
    for _ in range(count):
        x = torch.tensor(ids[-model.config.context_length:], device=model.embedding.device).unsqueeze(0)
        token = model.decode(model(x)[:, -1, :]).item()
        generated.append(token)
        ids.append(token)
    return prompt + tokenizer.decode(generated)


def main() -> None:
    parser = argparse.ArgumentParser(description="Greedy nearest-embedding text generation")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--prompt", default="First Citizen:\n")
    parser.add_argument("--tokens", type=int, default=160)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    model, tokenizer, _ = load_checkpoint(args.checkpoint)
    torch.set_num_threads(model.config.cpu_threads)
    print(generate(model.to(resolve_device(args.device)), tokenizer, args.prompt, args.tokens))


if __name__ == "__main__":
    main()
