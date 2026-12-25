"""Measurements on the actual residual update and independent checkpoint replay."""
from __future__ import annotations

import math
from pathlib import Path
from time import perf_counter

import torch

from residual_transformer.checkpoint import load_checkpoint
from residual_transformer.generate import generate

from .local_solver_convergence import synchronize, tensor_digest

SPLITS = ("train", "val")
MSE_TOL = 4e-6
RHO_TOL = 5e-7
UPDATE_TOL = 2e-6
MARGIN_TOL = 1e-5


def score(z, ids, embedding, *, ordered=False):
    scores = z @ embedding.T
    predicted = scores.argmax(-1)
    if not ordered:
        return predicted
    target = ids.unsqueeze(-1)
    true_score = scores.gather(-1, target).squeeze(-1)
    scores.scatter_(-1, target, -torch.inf)
    return predicted.flatten().cpu(), (true_score - scores.amax(-1)).flatten().cpu()


def divide(numerator, denominator):
    return numerator / denominator if denominator > 0 else None


def direction_metrics(dot, rr, bb, after, alpha, base):
    c = divide(dot, math.sqrt(rr * bb))
    q = math.sqrt(bb / rr) if rr > 0 else None

    def formula(a):
        return divide(2 * a * dot - a * a * bb, rr)

    actual, predicted = divide(rr - after, rr), formula(alpha)
    return {"residual_dot": dot, "residual_sse": rr, "candidate_sse": bb, "c": c, "q": q,
            "alpha_star": divide(dot, bb), "rho_actual": actual, "rho_formula": predicted,
            "rho_formula_error": actual - predicted if actual is not None else None,
            "rho_base_formula": formula(base)}


def commit_metrics(raw, saved, base_layer, caches, embedding, *, base, eta, accepted):
    """Apply only the saved projection and report raw directions at the old input."""
    alpha = base * eta
    result = {"accepted": accepted, "alpha_base": base, "eta": eta, "alpha_eff": alpha}
    if not accepted and alpha != 0.0:
        raise RuntimeError("a rejected candidate has a nonzero effective step")
    val_tokens = {}
    for split, cache in zip(SPLITS, caches, strict=True):
        parts, update_errors, predictions, margins, val_states = [], [], [], [], []
        for hidden, target, ids in cache.batches():
            z, y, ids = hidden.to(cache.device), target.to(cache.device), ids.to(cache.device)
            residual = y - z
            b = raw(z)
            update = saved(z)
            updated = z + update
            predicted = score(z, ids, embedding)
            if split == "val":
                new_predicted, margin = score(updated, ids, embedding, ordered=True)
                predictions.append(new_predicted)
                margins.append(margin)
                val_states.append(updated.cpu())
                after_correct = (new_predicted == ids.flatten().cpu()).sum().to(z.device)
            else:
                after_correct = (score(updated, ids, embedding) == ids).sum()
            parts.append(torch.stack(((residual * b).sum(), residual.square().sum(), b.square().sum(),
                                      (y - updated).square().sum(),
                                      (predicted == ids).sum(), after_correct)))
            expected_update = eta * base_layer(z) if base_layer is not None else alpha * b
            update_errors.append((update - expected_update).abs().amax())
            hidden.copy_(updated)

        dot, rr, bb, after, cb, ca = torch.stack(parts).cpu().double().sum(0).tolist()
        error = torch.stack(update_errors).max().item()
        if not all(math.isfinite(x) for x in (dot, rr, bb, after, error)):
            raise FloatingPointError(f"{split} nonfinite committed state, direction or update")
        if error > UPDATE_TOL or (not accepted and (error != 0 or rr != after or cb != ca)):
            raise RuntimeError(f"{split} inconsistent residual update: {error:.3g}")
        scalars = cache.tokens * embedding.shape[-1]
        if split == "train" and after / scalars > rr / scalars + 1e-9:
            raise RuntimeError(f"committed update increased training MSE by {(after - rr) / scalars:.3g}")
        stats = direction_metrics(dot, rr, bb, after, alpha, base)
        if stats["rho_formula_error"] is not None and abs(stats["rho_formula_error"]) > RHO_TOL:
            raise RuntimeError(f"{split} formula and actual rho differ: {stats}")
        stats.update(mse_before=rr / scalars, mse_after=after / scalars,
                     accuracy_before=cb / cache.tokens, accuracy_after=ca / cache.tokens,
                     correct_before=int(cb), correct_after=int(ca), max_update_abs_error=error)
        result.update({f"{split}_{key}": value for key, value in stats.items()})
        if split == "val":
            val_tokens = {"predicted": torch.cat(predictions), "margin": torch.cat(margins),
                          "hidden_sha256": tensor_digest(val_states)}
    return result, val_tokens


def data_batches(data, split, batch_size):
    x, y, tail = (getattr(data, name) for name in (f"x_{split}", f"y_{split}", f"{split}_tail"))
    yield from zip(x.split(batch_size), y.split(batch_size), strict=True)
    if tail is not None:
        yield tail


def initial_metrics(caches, embedding):
    values = {}
    for split, cache in zip(SPLITS, caches, strict=True):
        stats = cache.metrics(embedding)
        values[f"{split}_mse"] = stats["embedding_mse_per_scalar"]
        values[f"{split}_correct"] = round(stats["next_token_accuracy"] * cache.tokens)
        values[f"{split}_accuracy"] = stats["next_token_accuracy"]
    return values


def replay_model(path: Path, data, device, first, rows, saved_tokens):
    """Forward the standard model on original token IDs, collecting each module via hooks."""
    started = perf_counter()
    model, tokenizer, _ = load_checkpoint(path)
    model.to(device)
    errors = {}
    for split in SPLITS:
        collected = {index: [] for index in rows}
        pending_tokens = {index: ([], [], []) for index in saved_tokens}
        ids = target = None

        def hook_for(index):
            def collect(_layer, inputs, update):
                z = inputs[0] + update
                sse = (target - z).square().sum()
                correct = (model.decode(z) == ids).sum()
                collected[index].append(torch.stack((sse, correct)))
                if split == "val" and index in saved_tokens:
                    predicted, margins = score(z, ids, model.embedding, ordered=True)
                    pred, margin, states = pending_tokens[index]
                    pred.append(predicted)
                    margin.append(margins)
                    states.append(z.cpu())
            return collect

        hooks = [model.layers[index - 1].register_forward_hook(hook_for(index)) for index in rows]
        total = 0
        try:
            for x, ids in data_batches(data, split, model.config.micro_batch_size):
                ids = ids.to(device)
                target = model.embedding[ids]
                model(x.to(device))
                total += ids.numel()
        finally:
            for hook in hooks:
                hook.remove()

        split_errors = {}
        for index, samples in collected.items():
            sse, correct = torch.stack(samples).cpu().double().sum(0).tolist()
            want = rows[index]
            difference = {"mse": sse / (total * model.config.hidden_dim) - want[f"{split}_mse"],
                          "correct": int(correct) - want[f"{split}_correct"]}
            if abs(difference["mse"]) > MSE_TOL or difference["correct"]:
                raise RuntimeError(f"{path} independent {split} replay at module {index}: {difference}")
            split_errors[index] = difference
        errors[split] = split_errors

        if split == "val":
            for index, expected in saved_tokens.items():
                pred, margin, states = pending_tokens[index]
                p = torch.cat(pred)
                m = torch.cat(margin)
                err = (m - expected["margin"]).abs().max().item()
                mismatches = (p != expected["predicted"]).sum().item()
                hidden_equal = tensor_digest(states) == expected["hidden_sha256"]
                entry = {"max_margin_abs_error": err, "prediction_mismatches": mismatches,
                         "hidden_sha256_exact": hidden_equal}
                errors["val"][index].update(entry)
                if not math.isfinite(err) or err > MARGIN_TOL or mismatches:
                    raise RuntimeError(f"{path} independent validation token replay at {index}: {entry}")

    text = generate(model, tokenizer, "First Citizen:\n", 8)
    synchronize(device)
    return {"checkpoint": str(path), "first_module_checked": first, "errors": errors,
            "generation_sample": text, "diagnostic_seconds": perf_counter() - started}
