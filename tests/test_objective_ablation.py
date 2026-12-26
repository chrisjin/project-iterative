import numpy as np
import pytest
import torch

from experiments.analyze_objective_ablation import paired_comparisons
from experiments.objective_ablation_core import Budget, Schedule, Windows, batch_sums
from residual_transformer.data import full_windows


def test_tail_padding_preserves_real_class_zero_and_each_target():
    ids = torch.tensor([8, 7, 6, 5, 4, 3, 2, 1, 0, 9])
    windows = Windows.from_split(*full_windows(ids, 4))
    assert windows.x.shape == (3, 4)
    assert torch.equal(windows.y[windows.valid], ids[1:])
    assert windows.y[1, 3] == 0 and windows.valid[1, 3]
    terms = torch.stack((torch.ones_like(windows.y), windows.y))
    terms[:, -1, 1:] = 100
    assert batch_sums(terms, windows.valid).tolist() == [9, int(ids[1:].sum())]


def test_learning_rate_uses_one_based_updates_and_exact_endpoints():
    budget = Budget()
    scheduler = Schedule(budget, 7380)
    assert scheduler.lr(1) == pytest.approx(1e-6)
    assert scheduler.lr(300) == budget.peak_lr
    assert scheduler.lr(301) < budget.peak_lr
    assert scheduler.lr(3840) == pytest.approx((budget.end_lr + budget.peak_lr) / 2)
    assert scheduler.lr(7380) == budget.end_lr


def test_paired_bootstrap_uses_same_nonwrapping_blocks_and_truncated_final_block():
    b = np.array([0, 0, 1, 0, 1, 1, 0], dtype=bool)
    c = ~b
    d = b.copy()
    comparisons = paired_comparisons({"B": b, "C": c, "D": d}, block=3, draws=50, seed=12)
    rng = np.random.default_rng(12)
    starts = rng.integers(0, 5, size=(50, 3))
    results = []
    for s in starts:
        idx = np.concatenate([np.arange(i, i + 3) for i in s])[:7]
        results.append((c[idx].mean() - b[idx].mean()) * 100)
    bc, cd = comparisons
    lo, hi = np.percentile(results, [2.5, 97.5])
    assert (bc["wrong_to_right"], bc["right_to_wrong"], bc["net_correct"]) == (4, 3, 1)
    assert bc["change_pp"] == pytest.approx(100 / 7)
    assert bc["ci95_low_pp"] == pytest.approx(lo)
    assert bc["ci95_high_pp"] == pytest.approx(hi)
    assert cd["ci95_low_pp"] == pytest.approx(-hi)
    assert cd["ci95_high_pp"] == pytest.approx(-lo)
    assert bc["shared_sample_sha256"] == cd["shared_sample_sha256"]
