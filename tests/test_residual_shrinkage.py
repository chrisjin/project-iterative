import pytest
import torch

from experiments.residual_shrinkage_metrics import direction_metrics


@pytest.mark.parametrize("alpha", [0.0, 0.25, 0.5, 1.0])
def test_update_rho_matches_actual_residual(alpha):
    residual = torch.tensor([1.5, -2.5, 1.0], dtype=torch.float64)
    candidate = torch.tensor([0.0, 4.0, 1.0], dtype=torch.float64)
    result = direction_metrics((residual @ candidate).item(), residual.square().sum().item(),
                               candidate.square().sum().item(),
                               (residual - alpha * candidate).square().sum().item(), alpha, 1.0)
    assert result["rho_actual"] == pytest.approx(result["rho_formula"], abs=1e-14)
    assert result["rho_base_formula"] < 0


def test_zero_residual_and_candidate_leave_diagnostics_undefined():
    result = direction_metrics(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    for key in ("c", "q", "alpha_star", "rho_actual", "rho_formula", "rho_base_formula", "rho_formula_error"):
        assert result[key] is None
