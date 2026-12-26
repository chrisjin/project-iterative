"""Data, differentiable forward and metrics shared by experiment six."""
from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from residual_transformer.config import Config
from residual_transformer.data import ensure_corpus, load_data
from residual_transformer.model import Attention, ResidualTransformer, rmsnorm, rope, rope_tables

GROUPS = ("B", "C", "D")
ARCH = Config(full_corpus=True, test_fraction=0.05, num_transformer_blocks=30)
CORPUS_SHA = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
COUNTS = {"train": 1_003_853, "val": 55_769}
PARAMETERS = {"B": 1_507_328, "C": 1_507_328, "D": 1_511_552}
TAU = 8.0


def tensor_sha(tensor: Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


@dataclass(frozen=True)
class Windows:
    x: Tensor
    y: Tensor
    valid: Tensor

    @classmethod
    def from_split(cls, x: Tensor, y: Tensor, tail: tuple[Tensor, Tensor] | None) -> Windows:
        valid = torch.ones_like(y, dtype=torch.bool)
        if tail is not None:
            length = tail[0].shape[-1]
            padding = x.shape[-1] - length
            x = torch.cat((x, F.pad(tail[0], (0, padding))))
            y = torch.cat((y, F.pad(tail[1], (0, padding))))
            valid = torch.cat((valid, torch.arange(y.shape[-1])[None] < length))
        return cls(x, y, valid)

    def batch(self, ids: Tensor | slice) -> tuple[Tensor, Tensor, Tensor]:
        return self.x[ids], self.y[ids], self.valid[ids]

    def __len__(self) -> int:
        return len(self.x)


def corpus(data_dir: Path) -> tuple[Windows, Windows, dict]:
    path = ensure_corpus(ARCH.dataset, data_dir)
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    decoded = raw.decode("utf-8", errors="strict")
    if sha != CORPUS_SHA or len(decoded) != 1_115_394 or "\r" in decoded:
        raise ValueError(f"Unexpected SHA-256, UTF-8 length or line endings in {path} ({sha})")
    data = load_data(ARCH, data_dir, include_test=False)
    if (data.test_tokens, data.tokenizer.size, data.train_tokens, data.val_tokens,
        len(data.x_train), len(data.x_val), data.train_tail[0].numel(),
        data.val_tail[0].numel()) != (0, 66, COUNTS["train"], COUNTS["val"], 15_685, 871, 13, 25):
        raise ValueError("Unexpected split, tokenizer or tail sizes")
    train = Windows.from_split(data.x_train, data.y_train, data.train_tail)
    val = Windows.from_split(data.x_val, data.y_val, data.val_tail)
    return train, val, {
        "path": str(path.resolve()), "sha256": sha, "bytes": len(raw), "encoding": "UTF-8 strict",
        "line_endings": "LF", "lf_count": raw.count(b"\n"), "characters": len(decoded),
        "train_characters": 1_003_854, "val_characters": 55_770,
        "split_sha256": data.split_fingerprint, "include_test": False,
        "tokenizer_characters": data.tokenizer.chars, "vocabulary": data.tokenizer.size,
        "train_targets": COUNTS["train"], "val_targets": COUNTS["val"],
        "train_full_windows": 15_685, "val_full_windows": 871,
        "train_tail_targets": 13, "val_tail_targets": 25,
        "train_target_sha256": tensor_sha(train.y[train.valid]),
        "val_target_sha256": tensor_sha(val.y[val.valid]),
    }


class TrainableTransformer(nn.Module):
    def __init__(self, initial: ResidualTransformer, group: str):
        super().__init__()
        self.backbone = copy.deepcopy(initial)
        self.group = group
        for layer in self.backbone.layers:
            for name, value in list(layer.named_buffers(recurse=False)):
                delattr(layer, name)
                layer.register_parameter(name, nn.Parameter(value))
        if group == "D":
            embedding = self.backbone.embedding
            del self.backbone.embedding
            self.backbone.register_parameter("embedding", nn.Parameter(embedding))
        cos, sin = rope_tables(ARCH.context_length, ARCH.head_dim, ARCH.rope_base, initial.embedding)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    @property
    def embedding(self) -> Tensor:
        return self.backbone.embedding

    def forward(self, ids: Tensor) -> Tensor:
        z = self.embedding[ids]
        cos, sin = self.cos[:ids.size(1)], self.sin[:ids.size(1)]
        for layer in self.backbone.layers:
            if isinstance(layer, Attention):
                batch, length, width = z.shape
                heads, _, head_dim = layer.wq.shape
                qkv_matrix = torch.cat((layer.wq, layer.wk, layer.wv)).transpose(0, 1)
                qkv = rmsnorm(z, layer.eps) @ qkv_matrix.reshape(width, 3 * width)
                q, k, v = qkv.reshape(batch, length, 3, heads, head_dim).permute(2, 0, 3, 1, 4).unbind()
                a = F.scaled_dot_product_attention(rope(q, cos, sin).contiguous(),
                                                   rope(k, cos, sin).contiguous(), v.contiguous(),
                                                   is_causal=True, scale=layer.scale)
                z = z + a.transpose(1, 2).reshape(batch, length, width) @ layer.wo.flatten(0, 1)
            else:
                z = z + layer(z)
        return z

    def scores(self, z: Tensor) -> Tensor:
        return z @ self.embedding.T


def initial_models(vocabulary: int = 66) -> tuple[ResidualTransformer, dict[str, TrainableTransformer], dict]:
    initial = ResidualTransformer(ARCH, vocabulary, completed=61)
    source = initial.state_dict()
    models = {group: TrainableTransformer(initial, group) for group in GROUPS}
    seen = {item.untyped_storage().data_ptr() for item in source.values()}
    manifest = {"tensors": {name: tensor_sha(value) for name, value in source.items()}, "groups": {}}
    for group, model in models.items():
        state = model.backbone.state_dict()
        assert source.keys() == state.keys()
        for name, value in state.items():
            assert torch.equal(value, source[name]), name
            pointer = value.untyped_storage().data_ptr()
            assert pointer not in seen, name
            seen.add(pointer)
        expected = set(source) if group == "D" else set(source) - {"embedding"}
        params = dict(model.backbone.named_parameters(remove_duplicate=False))
        assert set(params) == expected and all(p.requires_grad for p in params.values())
        n = sum(p.numel() for p in params.values())
        assert n == PARAMETERS[group]
        manifest["groups"][group] = {"trainable_scalars": n, "trainable_tensors": len(params)}
    return initial, models, manifest


@dataclass(frozen=True)
class Budget:
    epochs: int = 30
    batch: int = 64
    warmup: int = 300
    peak_lr: float = 3e-4
    end_lr: float = 3e-5
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    decay: float = 0.01
    clip: float = 1.0
    shuffle_seed: int = 42
    checkpoint_steps: int = 250


def window_orders(count: int, budget: Budget) -> list[Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(budget.shuffle_seed)
    return [torch.randperm(count, generator=generator) for _ in range(budget.epochs)]


class Schedule:
    def __init__(self, budget: Budget, total: int):
        self.budget, self.total, self.completed = budget, total, 0

    def lr(self, update: int) -> float:
        b = self.budget
        if update <= b.warmup:
            return b.peak_lr * update / b.warmup
        fraction = (update - b.warmup) / (self.total - b.warmup)
        return b.end_lr + (b.peak_lr - b.end_lr) * (1 + math.cos(math.pi * fraction)) / 2

    def state_dict(self) -> dict:
        return {"completed": self.completed, "total": self.total}

    def load_state_dict(self, state: dict) -> None:
        if state["total"] != self.total or not 0 <= state["completed"] <= self.total:
            raise ValueError("Checkpoint schedule is incompatible")
        self.completed = state["completed"]


def optimizer_for(model: TrainableTransformer, budget: Budget) -> torch.optim.AdamW:
    matrices = [param for name, param in model.named_parameters() if name != "backbone.embedding"]
    groups = [{"params": matrices, "weight_decay": budget.decay}]
    if model.group == "D":
        groups.append({"params": [model.embedding], "weight_decay": 0.0})
    return torch.optim.AdamW(groups, lr=budget.peak_lr, betas=(budget.beta1, budget.beta2),
                             eps=budget.eps)


SUM_FIELDS = ("tokens", "correct", "mse_e0", "mse_current_e", "ce", "logits_square",
              "max_probability", "copy_rate")


def token_terms(model: TrainableTransformer, x: Tensor, y: Tensor, e0: Tensor,
                *, diagnostics: bool = True) -> tuple[Tensor, Tensor | None, Tensor | None]:
    z = model(x)
    scores = (model.scores(z if model.group != "B" else z.detach())
              if model.group != "B" or diagnostics else None)
    log_probs = (scores / TAU).log_softmax(dim=-1) if scores is not None else None
    ce = -log_probs.gather(-1, y.unsqueeze(-1)).squeeze(-1) if log_probs is not None else None
    if model.group == "B":
        objective = (z - e0[y]).square().mean(dim=-1)
    else:
        objective = ce
    if not diagnostics:
        return objective, None, None
    with torch.no_grad():
        prediction = scores.argmax(dim=-1)
        repeated = prediction == x
        fixed_mse = (z - e0[y]).square().mean(dim=-1) if model.group != "B" else objective
        current_mse = (z - model.embedding[y]).square().mean(dim=-1) if model.group == "D" else fixed_mse
        terms = torch.stack((torch.ones_like(ce), (prediction == y).float(), fixed_mse, current_mse,
                             ce, (scores / TAU).square().mean(dim=-1), log_probs.amax(dim=-1).exp(),
                             repeated.float()))
    return objective, terms, prediction


def batch_sums(terms: Tensor, valid: Tensor) -> Tensor:
    return terms.masked_fill(~valid, 0).sum(dim=(1, 2))


def averages(sums: np.ndarray, group: str) -> dict:
    n, correct, mse, current_mse, ce, logits_square, max_prob, copy_rate = sums.tolist()
    ce /= n
    return {"tokens": int(n), "correct": int(correct), "accuracy": correct / n, "mse_e0": mse / n,
            "mse_current_e": current_mse / n if group == "D" else None,
            "ce": ce, "bpc": ce / math.log(2), "ppl": math.exp(ce) if ce < 700 else None,
            "logits_rms": math.sqrt(logits_square / n), "max_probability": max_prob / n,
            "copy_rate": copy_rate / n}


def embedding_metrics(model: TrainableTransformer, e0: Tensor) -> dict:
    with torch.no_grad():
        norms = model.embedding.norm(dim=-1).cpu()
        drift = (model.embedding - e0).norm().item() / e0.norm().item()
    return {"row_norm_mean": norms.mean().item(), "row_norm_min": norms.min().item(),
            "row_norm_max": norms.max().item(), "relative_e0_drift": drift}


@torch.no_grad()
def evaluate(model: TrainableTransformer, windows: Windows, e0: Tensor, batch_size: int,
             *, collect: bool = False) -> tuple[dict, dict | None]:
    sums = np.zeros(len(SUM_FIELDS), dtype=np.float64)
    arrays = {"true_id": [], "predicted_id": [], "correct": [], "ce": []}
    for start in range(0, len(windows), batch_size):
        x, y, valid = windows.batch(slice(start, start + batch_size))
        xd, yd, vd = (t.to(e0.device) for t in (x, y, valid))
        _, terms, predictions = token_terms(model, xd, yd, e0)
        stats = batch_sums(terms, vd).cpu().numpy()
        if not np.isfinite(stats).all():
            raise FloatingPointError(f"nonfinite static metrics at window {start}")
        sums += stats
        if collect:
            arrays["true_id"].append(y[valid].numpy())
            predicted = predictions.cpu()[valid]
            arrays["predicted_id"].append(predicted.numpy())
            arrays["correct"].append((predicted == y[valid]).numpy())
            arrays["ce"].append(terms[SUM_FIELDS.index("ce")].cpu()[valid].numpy())
    return averages(sums, model.group), ({k: np.concatenate(v) for k, v in arrays.items()} if collect else None)


def update(model: TrainableTransformer, optimizer: torch.optim.AdamW, schedule: Schedule,
           batch: tuple[Tensor, Tensor, Tensor], e0: Tensor, micro: int) -> tuple[np.ndarray, float, float]:
    count = int(batch[2].sum())
    lr = schedule.lr(schedule.completed + 1)
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
    sums = e0.new_zeros(len(SUM_FIELDS))
    for micro_batch in zip(*(tensor.split(micro) for tensor in batch)):
        x, y, valid = (t.to(e0.device) for t in micro_batch)
        objective, terms, _ = token_terms(model, x, y, e0)
        (objective.masked_fill(~valid, 0).sum() / count).backward()
        sums += batch_sums(terms, valid)
    grad = nn.utils.clip_grad_norm_(model.parameters(), schedule.budget.clip)
    stats = torch.cat((sums, grad.reshape(1))).cpu().numpy()
    if not np.isfinite(stats).all():
        raise FloatingPointError(f"nonfinite training diagnostics or pre-clip gradient norm: {stats}")
    optimizer.step()
    schedule.completed += 1
    return stats[:-1], float(stats[-1]), lr
