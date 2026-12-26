"""Preflight checks on disposable copies of the experiment-six initialization."""
from __future__ import annotations

import copy
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from experiments.objective_ablation import checkpoint, restore, seed_everything, synchronize, write_json
from experiments.objective_ablation_core import (
    ARCH, COUNTS, GROUPS, Budget, Schedule, TrainableTransformer, batch_sums,
    optimizer_for, token_terms, update, window_orders,
)
from residual_transformer.model import Attention


def compare_optimizer(left: dict, right: dict) -> None:
    assert left["param_groups"] == right["param_groups"]
    assert left["state"].keys() == right["state"].keys()
    for key, state in left["state"].items():
        assert state.keys() == right["state"][key].keys()
        for name, value in state.items():
            torch.testing.assert_close(value.cpu(), right["state"][key][name].cpu(), rtol=0, atol=0)


def compare_forward(initial, models: dict, probe: torch.Tensor, targets: torch.Tensor) -> dict:
    output = {}
    step_zero = []
    with torch.no_grad():
        for group in GROUPS:
            model = copy.deepcopy(models[group]).to(probe.device)
            hidden = model(probe)
            assert torch.equal(hidden, model.embedding[probe])
            scores = model.scores(hidden)
            _, terms, predictions = token_terms(model, probe, targets, model.embedding)
            step_zero.append((hidden, scores, predictions, terms[4]))
        for other in step_zero[1:]:
            for first, value in zip(step_zero[0], other):
                torch.testing.assert_close(first, value, rtol=0, atol=0)
        output["step_zero_groups_equal"] = True

        original = copy.deepcopy(initial)
        generator = torch.Generator(device="cpu").manual_seed(6030)
        for layer in original.layers:
            weight = layer.wo if isinstance(layer, Attention) else layer.w2
            weight.copy_(torch.randn(weight.shape, generator=generator) * 0.015)
        differentiable = TrainableTransformer(original, "B").to(probe.device)
        original.to(probe.device)
        expected, actual = original(probe), differentiable(probe)
        torch.testing.assert_close(actual, expected, rtol=6e-5, atol=6e-5)
        scores = differentiable.scores(actual)
        oracle_scores = expected @ original.embedding.T
        torch.testing.assert_close(scores, oracle_scores, rtol=6e-5, atol=3e-4)
        assert torch.equal(scores.argmax(-1), original.decode(expected))
        halfway = probe.shape[1] // 2
        changed = probe.clone()
        changed[0, halfway:] = (changed[0, halfway:] + 1) % original.embedding.shape[0]
        result = differentiable(changed)
        torch.testing.assert_close(result[0, :halfway], actual[0, :halfway], rtol=0, atol=2e-6)
        torch.testing.assert_close(result[1:], actual[1:], rtol=0, atol=2e-6)
        torch.testing.assert_close(differentiable(probe[:, :halfway]), actual[:, :halfway],
                                   rtol=6e-5, atol=6e-5)
        assert not torch.equal(actual[0, halfway:], result[0, halfway:])
        output.update({"nonzero_hidden_max_abs": (actual - expected).abs().max().item(),
                       "nonzero_scores_max_abs": (scores - oracle_scores).abs().max().item(),
                       "matched_decoding": True, "causal_and_isolated": True})
    return output


def verify_windows(train, val, e0: torch.Tensor, model) -> dict:
    for split, windows, tail in (("train", train, 13), ("val", val, 25)):
        assert int(windows.valid.sum()) == COUNTS[split]
        assert bool(windows.valid[:-1].all()) and int(windows.valid[-1].sum()) == tail
        assert torch.equal(windows.y[:-1, -1], windows.x[1:, 0])
    budget = Budget()
    orders = window_orders(len(train), budget)
    for left, right in zip(orders, window_orders(len(train), budget)):
        assert torch.equal(left, right)
        assert torch.equal(left.sort().values, torch.arange(len(train)))
        assert sum(int(train.valid[ids].sum()) for ids in left.split(budget.batch)) == COUNTS["train"]
    assert not torch.equal(orders[0], orders[1])
    x, y, valid = val.batch(slice(-1, None))
    y = y.clone()
    y[0, 0] = 0
    model = copy.deepcopy(model).to(e0.device)
    with torch.no_grad():
        _, terms, _ = token_terms(model, x.to(e0.device), y.to(e0.device), e0)
        masked = batch_sums(terms, valid.to(e0.device))
        _, shortened, _ = token_terms(model, x[:, :25].to(e0.device), y[:, :25].to(e0.device), e0)
        torch.testing.assert_close(masked, shortened.sum(dim=(1, 2)), rtol=2e-5, atol=2e-5)
        assert masked[0].item() == 25
    return {"epochs_checked": len(orders), "train_targets": COUNTS["train"], "val_targets": COUNTS["val"],
            "train_tail": 13, "val_tail": 25, "valid_unk_class_included": True}


def verify_fit(model, e0: torch.Tensor, batch: tuple, micro: int) -> dict:
    model = copy.deepcopy(model).to(e0.device)
    budget = Budget(warmup=2)
    optimizer = optimizer_for(model, budget)
    schedule = Schedule(budget, 20)
    named = dict(model.named_parameters())
    scheduled = [p for part in optimizer.param_groups for p in part["params"]]
    assert {id(p) for p in scheduled} == {id(p) for p in named.values()} and len(scheduled) == len(named)
    assert model.embedding is model.backbone.embedding
    if model.group == "D":
        assert optimizer.param_groups[1]["params"][0] is model.embedding
        assert optimizer.param_groups[1]["weight_decay"] == 0.0

    keys = [f"backbone.layers.{index}.{weight}" for index, weights in
            ((0, ("w1", "w2")), (1, ("wq", "wk", "wv", "wo")),
             (29, ("wq", "wk", "wv", "wo")), (30, ("w1", "w2")),
             (59, ("wq", "wk", "wv", "wo")), (60, ("w1", "w2"))) for weight in weights]
    if model.group == "D":
        keys.append("backbone.embedding")
    initial = {name: named[name].detach().clone() for name in keys}
    first = update(model, optimizer, schedule, batch, e0, micro)
    assert named["backbone.layers.0.w1"].grad.abs().max().item() == 0
    for _ in range(7):
        update(model, optimizer, schedule, batch, e0, micro)
        if model.group != "D":
            assert torch.equal(model.embedding, e0)
    for name in keys:
        assert named[name].grad is not None and named[name].grad.abs().max().item() > 0, name
        assert not torch.equal(named[name], initial[name]), name
    with torch.no_grad():
        x, y, valid = (value.to(e0.device) for value in batch)
        objective, _, _ = token_terms(model, x, y, e0, diagnostics=False)
        final_loss = objective.masked_fill(~valid, 0).sum().item() / valid.sum().item()
    field = 2 if model.group == "B" else 4
    initial_loss = float(first[0][field] / first[0][0])
    assert final_loss < initial_loss, (model.group, initial_loss, final_loss)
    return {"initial_loss": initial_loss, "after_8_updates": final_loss, "changed_parameters_checked": keys,
            "embedding_grad_max": (model.embedding.grad.abs().max().item() if model.group == "D" else None),
            "embedding_unchanged": bool(torch.equal(model.embedding, e0))}


def verify_resume(directory: Path, model, train, e0: torch.Tensor, micro: int) -> dict:
    model = copy.deepcopy(model).to(e0.device)
    budget = Budget(warmup=2, batch=2)
    step_count = 12
    schedule = Schedule(budget, step_count)
    opt = optimizer_for(model, budget)
    order = window_orders(len(train), budget)[0]
    update(model, opt, schedule, train.batch(order[:2]), e0, micro)
    with tempfile.TemporaryDirectory(dir=directory) as temporary:
        tmp = Path(temporary)
        checkpoint(tmp, model, opt, schedule, {"group": model.group, "cursor": 2, "order": order}, e0)
        recovered = copy.deepcopy(model)
        recovered_opt, recovered_schedule = optimizer_for(recovered, budget), Schedule(budget, step_count)
        state = restore(tmp / "last.pt", recovered, recovered_opt, recovered_schedule, e0)
        assert recovered_schedule.completed == schedule.completed == 1
        assert recovered_schedule.lr(2) == schedule.lr(2) == budget.peak_lr
        assert schedule.lr(step_count) == budget.end_lr
        compare_optimizer(opt.state_dict(), recovered_opt.state_dict())
        original_batch = train.batch(order[2:4])
        cursor = state["cursor"]
        recovered_batch = train.batch(state["order"][cursor:cursor + 2])
        for before, after in zip(original_batch, recovered_batch):
            assert torch.equal(before, after)
        before, _, lr = update(model, opt, schedule, original_batch, e0, micro)
        after, _, recovered_lr = update(recovered, recovered_opt, recovered_schedule, recovered_batch, e0, micro)
        assert lr == recovered_lr
        np.testing.assert_allclose(before, after, rtol=2e-5, atol=2e-5)
        for original, restored in zip(model.parameters(), recovered.parameters()):
            torch.testing.assert_close(original, restored, rtol=2e-5, atol=2e-7)
    return {"resumed_at_update": 1, "window_cursor": 2, "next_learning_rate": lr,
            "optimizer_state_exact_at_reload": True, "next_update_matched": True}


def verify(directory: Path, initial, models: dict, train, val, device: torch.device, micro: int) -> dict:
    results = {"passed": False, "device": str(device)}
    stage = "initialization"
    try:
        seed_everything(ARCH.seed, device)
        e0 = initial.embedding.to(device)
        x = train.x[:3].to(device)
        y = train.y[:3].to(device)
        stage = "nonzero forward, decode, causality and synchronized initialization"
        results["forward"] = compare_forward(initial, models, x, y)
        stage = "corpus windows, masks and shared shuffles"
        results["data"] = verify_windows(train, val, e0, models["C"])
        stage = "short fits and complete optimizer parameter coverage"
        small = tuple(t[:, :16] for t in train.batch(slice(0, 4)))
        results["short_fit"] = {group: verify_fit(models[group], e0, small, micro) for group in GROUPS}
        stage = "optimizer, schedule and next batch resume"
        results["resume"] = verify_resume(directory, models["D"], train, e0, micro)
        stage = "one production-sized disposable update"
        model = copy.deepcopy(models["B"]).to(device)
        budget = Budget()
        opt, schedule = optimizer_for(model, budget), Schedule(budget, 7380)
        order = window_orders(len(train), budget)[0]
        synchronize(device)
        started = time.perf_counter()
        stats, grad, lr = update(model, opt, schedule, train.batch(order[:budget.batch]), e0, micro)
        synchronize(device)
        results["full_batch_smoke"] = {"micro_batch": micro, "seconds": time.perf_counter() - started,
                                       "tokens": int(stats[0]), "grad_norm": grad, "lr": lr}
        results["passed"] = True
    except Exception:
        results["failed_stage"] = stage
        results["traceback"] = traceback.format_exc()
    write_json(directory / "verification.json", results)
    return results
