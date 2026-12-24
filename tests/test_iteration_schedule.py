import pytest

from experiments.optimized_training import choose_iteration, interpolate_iterations


def test_piecewise_interpolation_and_integer_rounding():
    result = interpolate_iterations({3: 2, 15: 14, 30: 44})
    assert result[:3] == [2, 2, 2]
    assert result[3:15] == list(range(3, 15))
    assert result[14] == 14 and result[29] == 44
    assert result[15] == 16
    assert interpolate_iterations({3: 50, 15: 50, 30: 50}) == [50] * 30
    assert interpolate_iterations({1: 1, 3: 2}, depth=3) == [1, 2, 2]


def test_mse_minimum_uses_earliest_numerical_tie():
    rows = [{"iteration": 2, "val_mse_after": .71},
            {"iteration": 20, "val_mse_after": .700000004},
            {"iteration": 50, "val_mse_after": .7}]
    assert choose_iteration(rows)["iteration"] == 20
    assert choose_iteration(rows, tolerance=0)["iteration"] == 50
    with pytest.raises(ValueError):
        choose_iteration([{"iteration": 2, "val_mse_after": float("nan")}])
