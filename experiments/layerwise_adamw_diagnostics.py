"""Static scores, depth traces, single-module deletion and context tests."""
from __future__ import annotations

import hashlib
import math
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from residual_transformer.model import Attention, rmsnorm, rope, rope_tables

from .layerwise_adamw_fit import accuracy_count, moments
from .objective_ablation_core import TAU, Windows

TOP = (1, 2, 3, 5, 10)
CONTEXTS = (1, 2, 3, 4, 6, 8, 16, 32, 64)


def stages_forward(model, fused=False):
    """Experiment six used an equivalent packed QKV/SDPA forward; replay that numeric path."""
    embedding = model.embedding
    if fused:
        cos, sin = rope_tables(model.config.context_length, model.config.head_dim,
                               model.config.rope_base, embedding)

    def forward(layer, z):
        if not (fused and isinstance(layer, Attention)):
            return layer(z)
        batch, length, width = z.shape
        heads, _, head = layer.wq.shape
        matrix = torch.cat((layer.wq, layer.wk, layer.wv)).transpose(0, 1)
        qkv = rmsnorm(z, layer.eps) @ matrix.reshape(width, 3 * width)
        q, k, v = qkv.reshape(batch, length, 3, heads, head).permute(2, 0, 3, 1, 4).unbind()
        q = rope(q, cos[:length], sin[:length]).contiguous()
        k = rope(k, cos[:length], sin[:length]).contiguous()
        context = F.scaled_dot_product_attention(q, k, v.contiguous(), is_causal=True, scale=layer.scale)
        return context.transpose(1, 2).reshape(batch, length, width) @ layer.wo.flatten(0, 1)

    return forward


def batches(windows: Windows, batch, device):
    tail = int(windows.valid[-1].sum())
    full = len(windows) - int(tail < windows.x.shape[1])
    for start in range(0, full, batch):
        sl = slice(start, min(full, start + batch))
        yield windows.x[sl].to(device), windows.y[sl].to(device)
    if full < len(windows):
        yield windows.x[-1:, :tail].to(device), windows.y[-1:, :tail].to(device)


def token_details(z, y, embedding):
    scores = z @ embedding.T
    target = scores.gather(-1, y[..., None]).squeeze(-1)
    predicted = scores.argmax(-1)
    ties_before = (scores == target[..., None]) & (torch.arange(scores.shape[-1], device=z.device) < y[..., None])
    rank = 1 + ((scores > target[..., None]) | ties_before).sum(-1)
    wrong_max = scores.scatter(-1, y[..., None], -torch.inf).amax(-1)
    ce = F.cross_entropy((scores / TAU).flatten(0, -2), y.flatten(), reduction="none").reshape_as(y)
    return {"predicted_id": predicted, "correct": predicted == y, "target_rank": rank,
            "ce": ce, "margin": target - wrong_max}


def accumulate_details(arrays):
    correct, rank, ce, margin = (arrays[k] for k in ("correct", "target_rank", "ce", "margin"))
    ce_mean = float(ce.mean(dtype=np.float64))
    mistakes = rank[~correct]
    return {**{f"top_{k}": float(np.mean(rank <= k)) for k in TOP},
            "rank_mean": float(rank.mean()), "rank_median": float(np.median(rank)),
            "rank_median_incorrect": float(np.median(mistakes)) if len(mistakes) else None,
            "ce": ce_mean, "bpc": ce_mean / math.log(2), "ppl": math.exp(ce_mean),
            "margin_mean": float(margin.mean(dtype=np.float64)), "margin_median": float(np.median(margin))}


@torch.no_grad()
def depth_trace(model, windows, pipeline, *, fused=False, collect=False, batch=64, trace=True):
    start = perf_counter()
    embedding = model.embedding
    forward = stages_forward(model, fused)
    sum_depth = np.zeros((len(model.layers) + 1, 10), dtype=np.float64)
    token_batches = []
    count = 0
    for x, y in batches(windows, batch, embedding.device):
        initial = z = embedding[x]
        target = embedding[y]
        count += y.numel()
        entries = []
        if trace:
            entries.append(torch.stack(((target - z).square().sum(), accuracy_count(z, y, embedding),
                                        z.square().sum(), *(z.new_zeros(()) for _ in range(7)))))
            saved = [z]
        for layer in model.layers:
            update = forward(layer, z)
            old = z
            z = z + update
            if trace:
                r = target - old
                entries.append(torch.cat((torch.stack(((target - z).square().sum(),
                            accuracy_count(z, y, embedding), z.square().sum())), moments(r, update),
                            torch.stack(((z - initial).square().sum(), (z * initial).sum(),
                                         initial.square().sum(), z.new_zeros(()))))))
                saved.append(z)
        if trace:
            result = torch.stack(entries)
            result[:, -1] = torch.stack([(state - z).square().sum() for state in saved])
            sum_depth += result.cpu().numpy()
        else:
            sum_depth[-1, :2] += torch.stack(((target - z).square().sum(),
                                            accuracy_count(z, y, embedding))).cpu().numpy()
        if collect:
            terms = token_details(z, y, embedding)
            terms.update(true_id=y, input_id=x,
                         context_length=torch.arange(1, x.shape[1] + 1, device=x.device).expand_as(x))
            token_batches.append({name: value.flatten().cpu().numpy() for name, value in terms.items()})
    n = count * embedding.shape[-1]
    rows = []
    for index, (sse, correct, zz, dot, rr, bb, initial_diff, z_initial, ii, final_diff) in enumerate(sum_depth):
        if not trace and index != len(model.layers):
            continue
        stage, block, kind = pipeline[index - 1] if index else ("embedding", None, "embedding")
        before = sum_depth[index - 1] if index else None
        rows.append(dict(module_index=index, block_index=block or 0, module_type=kind, stage=stage,
                         mse=sse / n, accuracy=correct / count, tokens=count,
                         correct=int(correct), hidden_rms=math.sqrt(zz / n) if trace else None,
                         output_rms=math.sqrt(bb / n) if index and trace else None,
                         c=dot / math.sqrt(rr * bb) if rr * bb else None,
                         rho=(before[0] - sse) / before[0] if index and trace and before[0] else None,
                         direct_gain=(before[0] - sse) / n if index and trace else None,
                         direct_accuracy_gain=(correct - before[1]) / count if index and trace else None,
                         delta_initial_rms=math.sqrt(initial_diff / n) if trace else None,
                         cosine_initial=z_initial / math.sqrt(zz * ii) if zz * ii else (1.0 if not index else None),
                         delta_final_rms=math.sqrt(final_diff / n) if trace else None))
    arrays = ({key: np.concatenate([part[key] for part in token_batches]) for key in token_batches[0]}
              if collect else None)
    return rows, arrays, perf_counter() - start


@torch.no_grad()
def ablate(model, val, depth, *, fused=False, batch=64, indices=None):
    embedding = model.embedding
    forward = stages_forward(model, fused)
    layers = tuple(model.layers)
    indices = tuple(range(len(layers))) if indices is None else tuple(indices)
    sums = np.zeros((len(indices), 2))
    count = 0
    for x, y in batches(val, batch, embedding.device):
        count += y.numel()
        target = embedding[y]
        z = embedding[x]
        prefixes = [z]
        for layer in layers:
            z = z + forward(layer, z)
            prefixes.append(z)
        metrics = []
        for skip in indices:
            z = prefixes[skip]
            for layer in layers[skip + 1:]:
                z = z + forward(layer, z)
            metrics.append(torch.stack(((target - z).square().sum(), accuracy_count(z, y, embedding))))
        sums += torch.stack(metrics).cpu().numpy()
    rows = []
    for skip, (sse, correct) in zip(indices, sums, strict=True):
        mse = sse / (count * embedding.shape[-1])
        acc = correct / count
        gain = depth[skip + 1]["direct_gain"]
        importance = mse - depth[-1]["mse"]
        tolerance = 1e-6
        if abs(gain) <= tolerance and importance > tolerance:
            category = "near_zero_direct_positive_ablation"
        elif gain < -tolerance and importance > tolerance:
            category = "negative_direct_positive_ablation"
        elif gain > tolerance and importance > tolerance:
            category = "positive_direct_positive_ablation"
        elif gain > tolerance and importance < -tolerance:
            category = "positive_direct_negative_ablation"
        else:
            category = "other"
        row = {key: depth[skip + 1][key] for key in ("module_index", "block_index", "module_type", "stage")}
        rows.append({**row, "direct_gain": gain, "mse_without": mse, "accuracy_without": acc,
                     "ablation_importance": importance, "category": category,
                     "accuracy_importance": depth[-1]["accuracy"] - acc})
    return rows


@torch.no_grad()
def context_metrics(model, windows, lengths=CONTEXTS, *, fused=False, batch=128):
    """Group by actual suffix length and take only its last state, preserving original boundaries."""
    device, embedding = model.embedding.device, model.embedding
    forward = stages_forward(model, fused)
    positions = torch.arange(windows.x.shape[1])
    base_count = int(windows.valid.sum())
    rows = []
    for k in lengths:
        start_time = perf_counter()
        total = np.zeros(4)
        count = 0
        for length in range(1, k + 1):
            ends = positions[None].expand_as(windows.x)
            allowed = ends + 1 == length if length < k else ends + 1 >= length
            window, end = (windows.valid & allowed).nonzero(as_tuple=True)
            offsets = torch.arange(1 - length, 1)
            for w, e in zip(window.split(batch), end.split(batch), strict=True):
                if not len(w):
                    continue
                ids = windows.x[w[:, None], e[:, None] + offsets].to(device)
                y = windows.y[w, e].to(device)
                z = embedding[ids]
                for layer in model.layers:
                    z = z + forward(layer, z)
                h = z[:, -1]
                details = token_details(h, y, embedding)
                total += torch.stack(((h - embedding[y]).square().sum(), details["correct"].sum(),
                                      (details["target_rank"] <= 5).sum(), details["ce"].sum())).cpu().numpy()
                count += len(w)
        if count != base_count:
            raise RuntimeError("context prediction count differs from original split")
        mse, right, top, ce = total / count
        rows.append(dict(k=k, tokens=count, mse=float(mse / embedding.shape[-1]),
                         accuracy=float(right), top_5=float(top), ce=float(ce),
                         diagnostic_seconds=perf_counter() - start_time))
    return rows


def ngram(train, val, max_k=8):
    """Use sorted packed keys to count and resolve ties by ascending original ID."""
    tx, ty, tm = (t.numpy().astype(np.int64) for t in (train.x, train.y, train.valid))
    vx, vy, vm = (t.numpy().astype(np.int64) for t in (val.x, val.y, val.valid))
    tp, vp = np.zeros_like(tx), np.zeros_like(vx)
    predicted = np.full_like(vy, np.bincount(ty[tm != 0]).argmax())
    rows = []
    for k in range(1, max_k + 1):
        tp[:, k - 1:] |= tx[:, :tx.shape[1] - k + 1] << (7 * (k - 1))
        vp[:, k - 1:] |= vx[:, :vx.shape[1] - k + 1] << (7 * (k - 1))
        keys, counts = np.unique(((tp[:, k - 1:] << 7) | ty[:, k - 1:])[tm[:, k - 1:] != 0],
                                 return_counts=True)
        context = keys >> 7
        order = np.lexsort((keys, -counts, context))
        lookup, first = np.unique(context[order], return_index=True)
        best = keys[order[first]] & 127
        query = vp[:, k - 1:]
        index = np.searchsorted(lookup, query).clip(max=len(lookup) - 1)
        covered = (lookup[index] == query) & (vm[:, k - 1:] != 0)
        np.copyto(predicted[:, k - 1:], best[index], where=covered)
        rows.append(dict(k=k, accuracy=float((predicted[vm != 0] == vy[vm != 0]).mean()),
                         tokens=int(vm.sum()), match_without_backoff=int(covered.sum())))
    return rows


def paired_comparisons(predictions, *, draws=10_000, block=512, seed=42):
    pairs = (("B", "A"), ("C", "A"), ("B", "C"), ("D_best", "B"), ("D_best", "C"),
             ("D_last", "B"), ("D_last", "C"))
    if not predictions:
        return []
    n = len(next(iter(predictions.values()))["correct"])
    block = min(block, n)
    indices = np.random.default_rng(seed).integers(0, n - block + 1, (draws, math.ceil(n / block)))
    ends = indices + block
    ends[:, -1] = indices[:, -1] + (n % block or block)
    digest = hashlib.sha256(indices.astype("<i8").tobytes()).hexdigest()
    rows = []
    for left, right in pairs:
        if left not in predictions or right not in predictions:
            continue
        a, b = predictions[left], predictions[right]
        if not np.array_equal(a["true_id"], b["true_id"]):
            raise ValueError("Validation predictions are not aligned")
        difference = a["correct"].astype(np.int32) - b["correct"]
        prefix = np.r_[0, difference.cumsum()]
        sample = (prefix[ends] - prefix[indices]).sum(axis=1) * (100 / n)
        low, high = np.percentile(sample, (2.5, 97.5))
        rows.append(dict(comparison=f"{left}-{right}", left=left, right=right,
                         change_pp=float(difference.mean() * 100), ci95_low_pp=float(low),
                         ci95_high_pp=float(high), wrong_to_right=int((difference == 1).sum()),
                         right_to_wrong=int((difference == -1).sum()), net_correct=int(difference.sum()),
                         predictions_changed=int((a["predicted_id"] != b["predicted_id"]).sum()),
                         targets=n, block_length=block, draws=draws, seed=seed, sample_sha256=digest))
    return rows
