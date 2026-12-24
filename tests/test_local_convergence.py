import copy
import json
from dataclasses import replace

import pytest
import torch

from experiments.local_solver_convergence import (PhaseObserver, cache_digest, direction_stats,
    evaluate_candidate, extract_prefix, run_experiment, stage_index, stationarity)
from residual_transformer.checkpoint import load_checkpoint
from residual_transformer.config import Config
from residual_transformer.data import load_data
from residual_transformer.fit import fit_attention, fit_mlp
from residual_transformer.model import Attention
from residual_transformer.solvers.gauss_newton import report_cg
from residual_transformer.train import train


@pytest.fixture
def source(tmp_path):
    cfg = Config(context_length=4, train_tokens=32, val_tokens=12, micro_batch_size=3,
                 hidden_dim=4, num_heads=2, mlp_dim=8, num_transformer_blocks=1,
                 alternating_iterations=2, cg_max_iter=5, cpu_threads=1, device="cpu")
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "tiny_shakespeare.txt").write_text("a bcd!\n" * 100)
    path = train(cfg, tmp_path / "source", data_dir)
    model, _, payload = load_checkpoint(path)
    return cfg, data_dir, path, model, load_data(cfg, data_dir), payload


@torch.inference_mode()
def test_original_prefix_positions_and_original_forward(source):
    cfg, _, _, model, data, _ = source
    for kind in ("attention", "mlp"):
        index = stage_index(model, 1, kind)
        cache, _ = extract_prefix(model, data, index, cfg, torch.device("cpu"))
        expected = model.embedding[data.x_train]
        for layer in model.layers[:index]:
            expected += layer(expected)
        torch.testing.assert_close(cache.z, expected, rtol=0, atol=0)
        expected += model.layers[index](expected)
        replay = cache.z + model.layers[index](cache.z)
        torch.testing.assert_close(replay, expected)
        if kind == "mlp":
            torch.testing.assert_close(replay, model(data.x_train))
        assert index == (1 if kind == "attention" else 2)


@torch.inference_mode()
def test_global_metrics_identities_zero_and_negative_directions(source):
    cfg, _, _, model, data, _ = source
    train_cache, val = extract_prefix(model, data, 2, cfg, torch.device("cpu"))
    module = model.layers[2]
    result = evaluate_candidate(module, train_cache, val, model.embedding, cfg.ridge_lambda)
    z = train_cache.z
    r, f = train_cache.target - z, module(z)
    c = (r * f).sum() / (r.norm() * f.norm())
    alpha_opt = (r * f).sum() / f.square().sum()
    alpha = alpha_opt.clamp(0, 1)
    rho = (2 * alpha * (r * f).sum() - alpha.square() * f.square().sum()) / r.square().sum()
    assert result["train_c"] == pytest.approx(c.item(), rel=2e-6)
    assert result["train_alpha_opt"] == pytest.approx(alpha_opt.item(), rel=2e-6)
    assert result["train_rho"] == pytest.approx(rho.item(), abs=2e-7)
    assert result["train_rho"] == pytest.approx((c.square() * (1 - (1 - alpha / alpha_opt).square())).item(), abs=2e-7)
    assert abs(result["train_rho_formula_error"]) < 2e-7
    assert abs(result["ridge_alpha_theory_error"]) < 2e-5
    train_cache.target.copy_(z - f)
    result = evaluate_candidate(module, train_cache, val, model.embedding, cfg.ridge_lambda)
    assert result["train_c"] == pytest.approx(-1)
    assert result["alpha_used"] == 0 and result["train_rho_nonnegative_max"] == 0
    # Validation can worsen under the training-selected step; never clip its rho.
    train_cache.target.copy_(z + f)
    val.target.copy_(val.z - module(val.z))
    result = evaluate_candidate(module, train_cache, val, model.embedding, cfg.ridge_lambda)
    assert result["val_rho"] < 0
    module.w2.zero_()
    result = evaluate_candidate(module, train_cache, val, model.embedding, cfg.ridge_lambda)
    assert result["alpha_used"] == 0 and result["train_c"] is None and result["train_alpha_opt"] is None
    train_cache.target.copy_(train_cache.z)
    result = evaluate_candidate(module, train_cache, val, model.embedding, cfg.ridge_lambda)
    assert result["train_rho"] is None and result["train_mse_after"] == 0


@pytest.mark.parametrize("kind", ["attention", "mlp"])
@torch.inference_mode()
def test_observation_and_single_iterations_preserve_original_solver(source, kind):
    cfg, _, _, model, data, _ = source
    index = stage_index(model, 1, kind)
    train_cache, val = extract_prefix(model, data, index, cfg, torch.device("cpu"))
    observed, original = model.new_layer(index), model.new_layer(index)
    hashes = [cache_digest(c) for c in (train_cache, val)]
    rng = torch.get_rng_state().clone()
    fit = fit_attention if kind == "attention" else fit_mlp
    fit(original, train_cache.fit_batches, train_cache.tokens, cfg, "original")
    for _ in range(2):
        previous = copy.deepcopy(observed)
        observer = PhaseObserver(observed, train_cache, cfg)
        fit(observed, train_cache.fit_batches, train_cache.tokens, replace(cfg, alternating_iterations=1),
            "observed", observer=observer, diagnostics=True)
        weights = copy.deepcopy(observed.state_dict())
        evaluate_candidate(observed, train_cache, val, model.embedding, cfg.ridge_lambda, previous)
        stationarity(observed, train_cache, cfg)
        for name, weight in observed.state_dict().items():
            torch.testing.assert_close(weight, weights[name], rtol=0, atol=0)
        assert cfg.gn_damping == .01
        if kind == "attention":
            assert max(observer.balance_errors.values()) < 2e-5
    for name, weight in observed.state_dict().items():
        torch.testing.assert_close(weight, original.state_dict()[name], rtol=0, atol=0)
    assert hashes == [cache_digest(c) for c in (train_cache, val)]
    torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)


def test_true_cg_equation_residual_is_measured():
    cfg = Config(cg_max_iter=1)
    a = torch.tensor([[7., 2.], [2., 3.]])
    rhs, x0 = torch.tensor([1., 5.]), torch.tensor([.4, -.7])
    x, info = report_cg("test", cfg, lambda x: a @ x, rhs, x0, diagnostics=True)
    assert info.initial_residual_norm == pytest.approx((rhs - a @ x0).norm().item())
    assert info.final_residual_norm == pytest.approx((rhs - a @ x).norm().item())
    assert info.relative_residual == pytest.approx((rhs - a @ x).norm().item() / rhs.norm().item())
    assert info.status == "iteration_limit"


def test_resume_same_trajectory_and_source_is_preserved(source, tmp_path, monkeypatch):
    cfg, data_dir, path, _, _, _ = source
    # Plot rendering is exercised by the CLI smoke run; keep the resume test small.
    monkeypatch.setattr("experiments.analyze_local_convergence.analyze", lambda _: None)
    original_bytes = path.read_bytes()
    resumed, continuous = tmp_path / "resumed", tmp_path / "continuous"
    options = dict(blocks=[1], kinds=["attention", "mlp"], device_name="cpu")
    run_experiment(path, resumed, data_dir, max_iterations=1, **options)
    run_experiment(path, resumed, data_dir, max_iterations=3, resume=True, **options)
    run_experiment(path, continuous, data_dir, max_iterations=3, **options)
    for kind in ("ATTENTION", "MLP"):
        a = torch.load(resumed / f"B01_{kind}/checkpoints/latest.pt", weights_only=True)
        b = torch.load(continuous / f"B01_{kind}/checkpoints/latest.pt", weights_only=True)
        for key, weight in a["weights"].items():
            torch.testing.assert_close(weight, b["weights"][key], rtol=0, atol=0)
        for left, right in zip(a["metrics"], b["metrics"]):
            for key in ("train_rho", "val_rho", "train_c", "val_c", "alpha_used", "regularized_objective"):
                assert left[key] == right[key]
        assert not a["alpha_absorbed"]
        assert a["solver_state"]["next_gn_damping"] == cfg.gn_damping
        comparison = json.loads((resumed / f"B01_{kind}/iteration_2_comparison.json").read_text())
        assert abs(comparison["train_mse_token_difference"]) < 2e-6
        assert json.loads((resumed / f"B01_{kind}/completed.json").read_text())["fixed_cache_unchanged"]
    assert path.read_bytes() == original_bytes
    with pytest.raises(FileExistsError):
        run_experiment(path, resumed, data_dir, **options)
    with pytest.raises(ValueError, match="separate"):
        run_experiment(path, path.parent, data_dir, **options)
    with pytest.raises(ValueError, match="differs"):
        run_experiment(path, resumed, data_dir, resume=True, cpu_threads=2, **options)


@torch.inference_mode()
def test_full_corpus_tail_prefix_and_global_accumulation(source):
    cfg, _, _, model, _, _ = source
    cfg = replace(cfg, full_corpus=True)
    # Full-corpus uses a short final window; it must remain a separate sequence.
    from residual_transformer.cache import StateCache
    x = torch.tensor([[1, 2, 3, 4], [2, 3, 4, 1]])
    y = x.roll(-1, -1)
    tail = (torch.tensor([[1, 2]]), torch.tensor([[2, 3]]))
    a = StateCache(x, y, model.embedding, 1, torch.device("cpu"), torch.device("cpu"), tail)
    b = StateCache(x, y, model.embedding, 2, torch.device("cpu"), torch.device("cpu"), tail)
    for cache in (a, b):
        for layer in model.layers[:2]:
            cache.apply(layer)
    left, right = direction_stats(model.layers[2], a), direction_stats(model.layers[2], b)
    assert a.tokens == 10
    for key in left:
        assert left[key] == pytest.approx(right[key], rel=2e-6)
