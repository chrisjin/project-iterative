import numpy as np
import torch
from torch import nn

from experiments.layerwise_adamw_diagnostics import context_metrics, ngram, paired_comparisons
from experiments.layerwise_adamw_fit import Prefix, compare_directions, measure
from experiments.objective_ablation_core import Windows
from residual_transformer.config import Config
from residual_transformer.model import ResidualTransformer


def windows():
    x = torch.tensor([[1, 2, 1], [2, 1, 2]])
    y = torch.tensor([[2, 1, 2], [1, 2, 1]])
    return Windows.from_split(x, y, (torch.tensor([[1, 2]]), torch.tensor([[2, 1]])))


def test_commit_scales_projection_and_retains_zero_case():
    cfg = Config(hidden_dim=4, num_heads=1, mlp_dim=8, num_transformer_blocks=0)
    model = ResidualTransformer(cfg, 3)
    module = model.new_layer(0)
    cache = Prefix(windows(), model.embedding, 2)
    initial = cache.digest()
    zero, _ = measure(module, cache, cache, model.embedding, 0.25)
    assert zero["train_alpha_star"] is None
    assert zero["train_zero_output"] and not zero["accepted"]
    z, _, r, _ = next(cache.batches())
    features = (z @ module.w1).relu().square().flatten(0, 1)
    module.w2.copy_(torch.linalg.lstsq(features, r.flatten(0, 1)).solution)
    row, scaled = measure(module, cache, cache, model.embedding, 0.25)
    assert row["accepted"] and row["train_committed_mse"] < row["train_before_mse"]
    torch.testing.assert_close(scaled.w2, module.w2 * row["alpha_applied"], rtol=0, atol=0)
    assert cache.digest() == initial


def test_direction_combination_is_stable_when_columns_are_dependent():
    class Candidate(nn.Module):
        def __init__(self, scale):
            super().__init__()
            self.scale = scale

        def forward(self, z):
            return self.scale * z

    model = ResidualTransformer(Config(), 3)
    cache = Prefix(windows(), model.embedding, 2)
    similarity, combination = compare_directions(Candidate(-1), Candidate(-2), (cache, cache))
    assert np.isclose(similarity["train_direction_similarity"], 1)
    assert combination["effective_rank"] == 1
    assert combination["condition_number"] is None
    assert abs(combination["val_extra_rho"]) < 1e-12


def test_suffix_and_ngram_preserve_window_boundaries():
    model = ResidualTransformer(Config(), 3)
    w = windows()
    rows = context_metrics(model, w, lengths=(1, 2, 3))
    assert [row["tokens"] for row in rows] == [8, 8, 8]
    assert np.isclose(rows[0]["mse"], rows[-1]["mse"], atol=1e-7)
    result = ngram(w, w, max_k=3)
    assert [row["match_without_backoff"] for row in result] == [8, 5, 2]
    assert [row["accuracy"] for row in result] == [1, 1, 1]


def test_paired_comparison_counts_edits_and_keeps_alignment():
    a = np.array([True, True, False, False, False])
    b = np.array([False, True, True, True, False])
    arrays = {
        key: {"correct": c, "true_id": np.arange(c.size), "predicted_id": np.arange(c.size) + ~c}
        for key, c in (("A", a), ("B", b))
    }
    row, = paired_comparisons(arrays, draws=40, block=2)
    assert (row["wrong_to_right"], row["right_to_wrong"], row["net_correct"], row["predictions_changed"]) == (2, 1, 1, 3)
    assert row["change_pp"] == 20
