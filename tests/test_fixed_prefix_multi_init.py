import pytest

from experiments.analyze_fixed_prefix import pearson, ranks, spearman
from experiments.fixed_prefix_multi_init import direction_metrics


def test_raw_direction_metrics():
    result = direction_metrics(dot=-6, output_sse=9, before=16)
    assert result["c"] == -0.5
    assert result["alpha_star"] == pytest.approx(-2 / 3)
    assert direction_metrics(dot=0, output_sse=0, before=16) == {"c": None, "alpha_star": None}


def test_rank_correlation_averages_ties_and_handles_constant_inputs():
    assert ranks([2, 1, 1, 4]).tolist() == [3, 1.5, 1.5, 4]
    assert spearman([2, 1, 1, 4], [2, 4, 4, 1]) == pytest.approx(-1)
    assert pearson([0.1] * 3, [1, 2, 3]) is None
