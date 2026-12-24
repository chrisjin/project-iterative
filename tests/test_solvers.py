import torch

from residual_transformer.config import Config
from residual_transformer.fit import solve_wv
from residual_transformer.model import Attention
from residual_transformer.solvers.conjugate_gradient import cg
from residual_transformer.solvers.gauss_newton import gn_step
from residual_transformer.solvers.least_squares import ridge
from residual_transformer.solvers.operators import ValueOperator

DTYPE = torch.float64


def test_ridge_matches_augmented_lstsq_and_microbatch():
    g = torch.Generator().manual_seed(3)
    c, r = torch.randn(37, 7, generator=g, dtype=DTYPE), torch.randn(37, 3, generator=g, dtype=DTYPE)
    penalty = 0.013
    augmented_c = torch.cat((c, (37 * penalty) ** 0.5 * torch.eye(7, dtype=DTYPE)))
    augmented_r = torch.cat((r, torch.zeros(7, 3, dtype=DTYPE)))
    expected = torch.linalg.lstsq(augmented_c, augmented_r).solution
    torch.testing.assert_close(ridge(iter(zip(c.split(4), r.split(4))), penalty), expected)
    torch.testing.assert_close(ridge([(c, r)], penalty), expected)


def test_cg_spd_and_numerical_failure():
    a = torch.tensor([[7.0, 2.0], [2.0, 3.0]], dtype=DTYPE)
    rhs = torch.tensor([1.0, 5.0], dtype=DTYPE)
    result, info = cg(lambda x: a @ x, rhs, max_iter=10, rtol=1e-13)
    assert info.status == "converged" and info.relative_residual < 1e-13 and info.iterations == 2
    torch.testing.assert_close(result, torch.linalg.solve(a, rhs))
    _, limited = cg(lambda x: a @ x, rhs, max_iter=1, rtol=1e-13)
    assert limited.status == "iteration_limit"
    for operator in (lambda x: -x, lambda x: x * float("nan")):
        solution, invalid = cg(operator, rhs, max_iter=10, rtol=1e-13)
        assert invalid.status == "invalid_curvature"
        assert torch.isfinite(solution).all()


def test_matrix_free_wv_matches_explicit_ridge():
    g = torch.Generator().manual_seed(12)
    cfg = Config(hidden_dim=4, num_heads=2, ridge_lambda=0.1, cg_max_iter=50, cg_relative_tolerance=1e-11)
    attn = Attention(cfg, g).double()
    attn.wo.copy_(torch.randn(attn.wo.shape, dtype=DTYPE, generator=g))
    z = torch.randn(3, 5, 4, dtype=DTYPE, generator=g)
    r = torch.randn(z.shape, dtype=DTYPE, generator=g)
    operator = ValueOperator.build(attn, z)
    eye = torch.eye(attn.wv.numel(), dtype=DTYPE).reshape(-1, *attn.wv.shape)
    design = torch.stack([operator.apply(v).flatten() for v in eye], dim=1)
    n = 15
    expected = torch.linalg.solve(design.T @ design + n * cfg.ridge_lambda *
                                  torch.eye(len(eye), dtype=DTYPE), design.T @ r.flatten())
    torch.testing.assert_close(operator.adjoint(r).flatten(), design.T @ r.flatten())
    info = solve_wv(attn, lambda: iter(zip(z.split(2), r.split(2))), n, cfg, "test")
    assert info.status == "converged"
    torch.testing.assert_close(attn.wv.flatten(), expected, rtol=1e-8, atol=1e-10)


def test_gn_recovers_one_damped_linear_step():
    cfg = Config(ridge_lambda=0.1, gn_damping=0.2)
    a = torch.tensor([[1.0, 3.0], [-1.0, 2.0]], dtype=DTYPE)
    theta = torch.tensor([0.7, -2.0], dtype=DTYPE)
    target = torch.tensor([1.2, 2.5], dtype=DTYPE)
    error = a @ theta - target
    linearize = lambda: [(error, lambda v: a @ v, lambda u: a.T @ u)]
    objective = lambda trial: (a @ trial - target).square().sum().item() / 4
    expected_step = torch.linalg.solve(a.T @ a / 2 + 0.3 * torch.eye(2, dtype=DTYPE),
                                       -a.T @ error / 2 - 0.1 * theta)
    updated, report = gn_step(theta, linearize, objective, 2, cfg, "test")
    torch.testing.assert_close(updated, theta + expected_step)
    assert report["accepted"] and report["attempts"][0]["step_size"] == 1
