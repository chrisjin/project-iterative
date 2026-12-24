import numpy as np
import pytest

from residual_transformer.depth_study import fit_alignment, fit_mse


def test_alignment_recovers_exponent_and_counts_nonpositive_samples():
    n = np.arange(10, 60, dtype=float)
    values = 1.2 * n ** -0.63
    values[:3] = [0.0, -0.1, np.nan]
    result = fit_alignment(n, values)
    assert result["p"] == pytest.approx(0.63)
    assert result["A"] == pytest.approx(1.2)
    assert result["positive_count"] == 47
    assert result["nonpositive_count"] == 2 and result["undefined_count"] == 1


def test_mse_recovers_known_asymptote_and_decay():
    n = np.arange(10, 241, dtype=float)
    result = fit_mse(n, 45 + 9 * n ** -0.71)
    assert result["floor"] == pytest.approx(45, abs=1e-5)
    assert result["gamma"] == pytest.approx(0.71, abs=1e-5)
    assert result["A"] == pytest.approx(9, abs=1e-3)
    assert result["flags"] == []
