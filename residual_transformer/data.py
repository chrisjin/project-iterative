from __future__ import annotations

import hashlib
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


def load_data(config: Config, data_dir: Path) -> TokenData:
    content = ensure_corpus(config.dataset, data_dir).read_bytes()
    text = content.decode("utf-8")
    cut = len(text) * 9 // 10
    train, val = text[:cut], text[cut:]
    tokenizer = CharacterTokenizer.fit(train)
    length = config.context_length
    xt, yt = sample_windows(tokenizer.encode(train), length, config.train_tokens // length, config.seed)
    xv, yv = sample_windows(tokenizer.encode(val), length, config.val_tokens // length, config.seed + 1)
    return TokenData(xt, yt, xv, yv, tokenizer, hashlib.sha256(content).hexdigest())
