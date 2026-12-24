from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import torch
from torch import Tensor

from .config import Config

DATA_URLS = {
    "tiny_shakespeare": "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
}


@dataclass(frozen=True)
class CharacterTokenizer:
    chars: str

    @classmethod
    def fit(cls, training_text: str) -> CharacterTokenizer:
        return cls("".join(sorted(set(training_text))))

    @property
    def size(self) -> int:
        return len(self.chars) + 1  # index 0 is <unk>

    def encode(self, text: str) -> Tensor:
        indexed = {char: i for i, char in enumerate(self.chars, start=1)}
        return torch.tensor([indexed.get(char, 0) for char in text], dtype=torch.long)

    def decode(self, ids: list[int]) -> str:
        return "".join(self.chars[i - 1] if i else "\ufffd" for i in ids)


@dataclass(frozen=True)
class TokenData:
    x_train: Tensor
    y_train: Tensor
    x_val: Tensor
    y_val: Tensor
    tokenizer: CharacterTokenizer
    fingerprint: str
    train_tail: tuple[Tensor, Tensor] | None = None
    val_tail: tuple[Tensor, Tensor] | None = None
    x_test: Tensor | None = None
    y_test: Tensor | None = None
    test_tail: tuple[Tensor, Tensor] | None = None
    split_fingerprint: str | None = None

    @property
    def train_tokens(self) -> int:
        return self.y_train.numel() + (self.train_tail[1].numel() if self.train_tail else 0)

    @property
    def val_tokens(self) -> int:
        return self.y_val.numel() + (self.val_tail[1].numel() if self.val_tail else 0)

    @property
    def test_tokens(self) -> int:
        return (self.y_test.numel() if self.y_test is not None else 0) + (self.test_tail[1].numel() if self.test_tail else 0)


def ensure_corpus(dataset: str, data_dir: Path) -> Path:
    if dataset not in DATA_URLS:
        raise ValueError(f"unknown dataset {dataset!r}, available: {', '.join(DATA_URLS)}")
    path = data_dir / f"{dataset}.txt"
    if path.is_file():
        return path
    data_dir.mkdir(parents=True, exist_ok=True)
    with urlopen(DATA_URLS[dataset], timeout=60) as response:
        content = response.read()
    if not content:
        raise ValueError(f"empty corpus: {DATA_URLS[dataset]}")
    with NamedTemporaryFile(dir=data_dir, delete=False) as output:
        output.write(content)
        tmp = Path(output.name)
    tmp.replace(path)
    return path


def sample_windows(ids: Tensor, length: int, count: int, seed: int) -> tuple[Tensor, Tensor]:
    starts = torch.tensor(random.Random(seed).sample(range(len(ids) - length), count))
    windows = ids[starts[:, None] + torch.arange(length + 1)]
    return windows[:, :-1].contiguous(), windows[:, 1:].contiguous()


def full_windows(ids: Tensor, length: int) -> tuple[Tensor, Tensor, tuple[Tensor, Tensor] | None]:
    """Predict each character after the first exactly once, including the short last window."""
    if ids.numel() < 2:
        raise ValueError("each corpus split must contain at least two characters")
    end = (ids.numel() - 1) // length * length
    x = ids[:end].reshape(-1, length)
    y = ids[1:end + 1].reshape(-1, length)
    tail = (ids[end:-1].unsqueeze(0), ids[end + 1:].unsqueeze(0)) if end < len(ids) - 1 else None
    return x, y, tail


def load_data(config: Config, data_dir: Path, *, include_test: bool = True) -> TokenData:
    content = ensure_corpus(config.dataset, data_dir).read_bytes()
    text = content.decode("utf-8")
    cut = len(text) * 9 // 10
    test_start = int(len(text) * (1 - config.test_fraction)) if config.test_fraction else len(text)
    train, val = text[:cut], text[cut:test_start]
    tokenizer = CharacterTokenizer.fit(train)
    length = config.context_length
    train_ids, val_ids = tokenizer.encode(train), tokenizer.encode(val)
    train_tail = val_tail = None
    if config.full_corpus:
        xt, yt, train_tail = full_windows(train_ids, length)
        xv, yv, val_tail = full_windows(val_ids, length)
    else:
        xt, yt = sample_windows(train_ids, length, config.train_tokens // length, config.seed)
        xv, yv = sample_windows(val_ids, length, config.val_tokens // length, config.seed + 1)
    test_x = test_y = test_tail = None
    if include_test and config.test_fraction:
        test_x, test_y, test_tail = full_windows(tokenizer.encode(text[test_start:]), length)
    split_id = hashlib.sha256(json.dumps({"train_end": cut, "test_start": test_start,
        "total_characters": len(text), "context_length": length, "full_corpus": config.full_corpus,
        "seed": config.seed, "train_tokens": config.train_tokens, "val_tokens": config.val_tokens,
        "corpus_sha256": hashlib.sha256(content).hexdigest()}, sort_keys=True).encode()).hexdigest()
    return TokenData(xt, yt, xv, yv, tokenizer, hashlib.sha256(content).hexdigest(), train_tail, val_tail,
                     test_x, test_y, test_tail, split_id)
