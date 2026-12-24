import pytest
import torch

from residual_transformer.cache import StateCache
from residual_transformer.config import Config
from residual_transformer.fit import commit_residual, optimal_alpha
from residual_transformer.model import Attention, MLP, ResidualTransformer, rope, rope_tables, squared_relu
from residual_transformer.solvers.balancing import balance_qk, balance_vo
from residual_transformer.solvers.operators import mlp_linearization, qk_linearization, qk_output


@pytest.fixture
def example():
    g = torch.Generator().manual_seed(7)
    cfg = Config(hidden_dim=8, num_heads=2, mlp_dim=12)
    attn, mlp = Attention(cfg, g).double(), MLP(cfg, False, g).double()
    attn.wo.copy_(torch.randn(attn.wo.shape, generator=g, dtype=torch.float64))
    mlp.w2.copy_(torch.randn(mlp.w2.shape, generator=g, dtype=torch.float64))
    x = torch.randn(2, 5, 8, generator=g, dtype=torch.float64)
    return cfg, attn, mlp, x, g


@pytest.mark.parametrize("kind", ["qk", "mlp"])
def test_analytic_jvp_vjp_against_autograd(example, kind):
    _, attn, mlp, x, g = example
    if kind == "qk":
        p = torch.stack((attn.wq, attn.wk))
        f = lambda theta: qk_output(attn, x, theta)
        error, jvp, vjp = qk_linearization(attn, x, torch.zeros_like(x), p)
    else:
        p = mlp.w1
        f = lambda theta: squared_relu(mlp.normalized(x).flatten(0, -2) @ theta) @ mlp.w2
        error, jvp, vjp = mlp_linearization(mlp, x, torch.zeros_like(x), p)
    v = torch.randn(p.shape, dtype=p.dtype, generator=g)
    u = torch.randn(error.shape, dtype=p.dtype, generator=g)
    actual, jv = torch.func.jvp(f, (p,), (v,))
    _, pullback = torch.func.vjp(f, p)
    torch.testing.assert_close(error, actual)
    torch.testing.assert_close(jvp(v), jv)
    torch.testing.assert_close(vjp(u), pullback(u)[0])
    torch.testing.assert_close((jvp(v) * u).sum(), (v * vjp(u)).sum())


def test_rope_orthogonal_and_invertible(example):
    _, _, _, x, _ = example
    cos, sin = rope_tables(x.shape[-2], x.shape[-1], 10000, x)
    rotated = rope(x, cos, sin)
    torch.testing.assert_close(rotated.norm(dim=-1), x.norm(dim=-1))
    torch.testing.assert_close(rope(rotated, cos, -sin), x)


def test_causality_batch_independence_and_jvp(example):
    _, attn, _, x, _ = example
    modified = x.clone()
    modified[0, 3:] += 30
    modified[1] -= 25
    torch.testing.assert_close(attn(x)[0, :3], attn(modified)[0, :3])
    theta = torch.stack((attn.wq, attn.wk))
    zeros = torch.zeros_like(x)
    direction = torch.ones_like(theta)
    y = qk_linearization(attn, x, zeros, theta)[1](direction)
    new_y = qk_linearization(attn, modified, zeros, theta)[1](direction)
    torch.testing.assert_close(y[0, :3], new_y[0, :3])
    torch.testing.assert_close(y[:, 0], torch.zeros_like(y[:, 0]))


@pytest.mark.parametrize("balance", ["qk", "vo"])
def test_balance_preserves_output_and_handles_rank_deficiency(example, balance):
    _, attn, _, x, _ = example
    if balance == "qk":
        attn.wq[0, :, :2].zero_()
        before = attn(x)
        balance_qk(attn.wq, attn.wk)
        q = attn.wq.unflatten(-1, (2, 2)).norm(dim=(1, 3))
        k = attn.wk.unflatten(-1, (2, 2)).norm(dim=(1, 3))
        torch.testing.assert_close(q[q > 0], k[q > 0])
    else:
        attn.wv[0, :, 1] = attn.wv[0, :, 0]
        attn.wo[1].zero_()
        before = attn(x)
        balance_vo(attn.wv, attn.wo)
        torch.testing.assert_close(attn.wv.transpose(-1, -2) @ attn.wv,
                                   attn.wo @ attn.wo.transpose(-1, -2))
    assert torch.isfinite(attn(x)).all()
    torch.testing.assert_close(attn(x), before, atol=1e-12, rtol=1e-10)


def test_alpha_commit_and_residual_recurrence(example):
    cfg, _, mlp, _, _ = example
    model = ResidualTransformer(cfg, 12).double()
    ids = torch.arange(10).view(2, 5)
    cpu = torch.device("cpu")
    cache = StateCache(ids, ids, model.embedding, 1, cpu, cpu)
    old = cache.z.clone()
    f = mlp(old)
    cache.target = old + 0.4 * f
    r = cache.target - old
    step = commit_residual(mlp, cache)
    assert step["optimal_alpha"] == pytest.approx(0.4)
    cache.apply(mlp)
    torch.testing.assert_close(cache.target - cache.z, r - 0.4 * f)
    assert (cache.target - cache.z).square().sum() <= r.square().sum()
    assert optimal_alpha(-0.5, 1) == (-0.5, 0.0)
    assert optimal_alpha(4, 2) == (2, 1.0)
    assert optimal_alpha(0, 0) == (0.0, 0.0)


def test_decoder_matches_euclidean_and_embeddings_are_fixed(example):
    cfg, _, _, x, _ = example
    model = ResidualTransformer(cfg, 12).double()
    assert not list(model.parameters())
    torch.testing.assert_close(model.embedding.norm(dim=-1),
                               torch.full((12,), cfg.hidden_dim ** 0.5, dtype=torch.float64))
    nearest = (x.unsqueeze(-2) - model.embedding).square().sum(dim=-1).argmin(dim=-1)
    torch.testing.assert_close(model.decode(x), nearest)
