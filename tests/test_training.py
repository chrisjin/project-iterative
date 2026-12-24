import json
from dataclasses import replace

import pytest
import torch

from residual_transformer.checkpoint import load_checkpoint
from residual_transformer.config import Config
from residual_transformer.data import load_data
from residual_transformer.model import ResidualTransformer
from residual_transformer.train import train


@pytest.fixture
def little_run(tmp_path):
    cfg = Config(context_length=4, train_tokens=32, val_tokens=12, micro_batch_size=3,
                 hidden_dim=4, num_heads=2, mlp_dim=16, num_transformer_blocks=1,
                 alternating_iterations=1, cg_max_iter=4, cpu_threads=2, device="cpu")
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "tiny_shakespeare.txt").write_text("abcd efg.\n" * 90 + "x" * 100)
    return cfg, data_dir


def test_training_data_split_unknown_and_fixed_windows(little_run):
    cfg, data_dir = little_run
    data = load_data(cfg, data_dir)
    assert "x" not in data.tokenizer.chars
    assert data.y_val.eq(0).all()
    assert data.x_train.ne(0).all()
    assert data.x_train.numel() == 32 and data.y_val.numel() == 12
    torch.testing.assert_close(data.x_train[:, 1:], data.y_train[:, :-1])
    torch.testing.assert_close(data.x_train, load_data(cfg, data_dir).x_train)


def test_full_corpus_scores_each_split_position_once_and_extends(little_run, tmp_path):
    cfg, data_dir = little_run
    cfg = replace(cfg, full_corpus=True)
    text = (data_dir / "tiny_shakespeare.txt").read_text()
    cut = len(text) * 9 // 10
    data = load_data(cfg, data_dir)
    assert data.train_tokens == cut - 1 and data.val_tokens == len(text) - cut - 1
    assert data.train_tail is not None and data.val_tail is not None
    for corpus, x, y, tail in [(text[:cut], data.x_train, data.y_train, data.train_tail),
                               (text[cut:], data.x_val, data.y_val, data.val_tail)]:
        ids = data.tokenizer.encode(corpus)
        torch.testing.assert_close(torch.cat([x.flatten(), tail[0].flatten()]), ids[:-1])
        torch.testing.assert_close(torch.cat([y.flatten(), tail[1].flatten()]), ids[1:])

    source = train(cfg, tmp_path / "source", data_dir)
    deeper = train(replace(cfg, num_transformer_blocks=2), tmp_path / "extended", data_dir, resume=source)
    original, _, old = load_checkpoint(source)
    model, _, new = load_checkpoint(deeper)
    assert model.config.full_corpus and len(model.layers) == 5
    assert new["history"][:4] == old["history"]
    assert new["history"][-1]["train_embedding_mse"] < old["history"][-1]["train_embedding_mse"]
    for name, tensor in original.state_dict().items():
        torch.testing.assert_close(model.state_dict()[name], tensor, rtol=0, atol=0)

    with torch.inference_mode():
        ids = data.y_val.flatten()
        correct = (model.decode(model(data.x_val)).flatten() == ids).sum().item()
        tail_x, tail_y = data.val_tail
        correct += (model.decode(model(tail_x)) == tail_y).sum().item()
    assert new["history"][-1]["validation_next_token_accuracy"] == correct / data.val_tokens


def test_checkpoint_inference_and_resume(little_run, tmp_path):
    cfg, data_dir = little_run
    run1, run2 = tmp_path / "resumed", tmp_path / "continuous"
    assert train(cfg, run1, data_dir, stop_after=1) is None
    checkpoint = run1 / "checkpoint.pt"
    model, _, _ = load_checkpoint(checkpoint)
    x = load_data(cfg, data_dir).x_train
    with torch.inference_mode():
        replay = model.embedding[x] + model.layers[0](model.embedding[x])
        torch.testing.assert_close(model(x), replay)
    final_path = train(replace(cfg, cache_operators=False), run1, data_dir, resume=checkpoint)
    continuous_path = train(cfg, run2, data_dir)
    resumed, _, _ = load_checkpoint(final_path)
    direct, _, _ = load_checkpoint(continuous_path)
    with torch.inference_mode():
        torch.testing.assert_close(resumed(x), direct(x))
    initial_layers = ResidualTransformer(cfg, model.embedding.shape[0], completed=3).layers
    assert all(not torch.equal(layer.w1 if hasattr(layer, "w1") else layer.wq,
                               initial.w1 if hasattr(initial, "w1") else initial.wq)
               for layer, initial in zip(resumed.layers, initial_layers))
    rows = [json.loads(line) for line in (run1 / "metrics.jsonl").read_text().splitlines()]
    mse = [row["train_embedding_mse"] for row in rows]
    assert len(mse) == 4 and all(a >= b for a, b in zip(mse, mse[1:]))
    assert (run1 / "sample.txt").is_file() and (run1 / "accuracy.png").is_file()
