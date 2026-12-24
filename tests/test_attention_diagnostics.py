import pytest
import torch

from experiments.attention_diagnostics import attention_stats, power_estimate
from residual_transformer.config import Config
from residual_transformer.model import Attention


def test_uniform_causal_attention_normalized_entropy():
    cfg = Config(hidden_dim=8, num_heads=2)
    module = Attention(cfg, torch.Generator().manual_seed(1))
    module.wq.zero_()
    sample = torch.ones(2, 4, cfg.hidden_dim)
    for row in attention_stats(module, sample):
        assert row["normalized_entropy"] == pytest.approx(1)
        assert row["logits_std"] == 0
        assert row["row_centered_logits_rms"] == 0
        assert row["mean_max_probability"] == pytest.approx((1 + 1 / 2 + 1 / 3 + 1 / 4) / 4)


def test_matrix_free_power_estimate_preserves_random_state():
    before = torch.random.get_rng_state()
    diagonal = torch.tensor([8.0, 2.0, 1.0])
    estimate = power_estimate(lambda v: diagonal * v, diagonal)
    assert estimate["lambda_max_estimate"] == pytest.approx(8, rel=1e-4)
    assert estimate["power_stable"]
    assert torch.equal(torch.random.get_rng_state(), before)
