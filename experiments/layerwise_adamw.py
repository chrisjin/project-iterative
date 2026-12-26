"""Experiment seven. Prepare and verify, then run or resume the serial worker."""
from __future__ import annotations

import argparse
import csv
import logging
import os
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import yaml

from residual_transformer.checkpoint import load_checkpoint
from residual_transformer.config import resolve_device
from residual_transformer.generate import generate
from residual_transformer.model import ResidualTransformer, stages
from residual_transformer.train import run_lock

from .analyze_objective_ablation import write_csv
from .layerwise_adamw_diagnostics import (CONTEXTS, ablate, accumulate_details, context_metrics,
                                         depth_trace, ngram, paired_comparisons)
from .layerwise_adamw_fit import (Prefix, adam_fit, compare_directions, fingerprint, ls_fit, measure,
                                projection, trainable, update_error, weights)
from .local_solver_convergence import sha256
from .objective_ablation import atomically, load, seed_everything, settings, write_json, write_text
from .objective_ablation_core import ARCH, Budget, Windows, corpus, tensor_sha, window_orders
from .residual_shrinkage import START as HISTORICAL_PREFIX

ROOT = Path(__file__).resolve().parents[1]
REF = "a4571cf0ade3a84ab1828d022f15ae8909cf0989"
HISTORY5 = ROOT / "results/residual-shrinkage/experiment-05-20261225"
HISTORY6 = ROOT / "results/objective-ablation/experiment-06-20261225"
SOURCES = {
    "A": ROOT / "runs/residual-shrinkage/experiment-05-20261225/group_D/model.pt",
    "D_best": HISTORY6 / "group_B/best.pt",
    "D_last": HISTORY6 / "group_B/last.pt",
}
EXPECTED_SHA = {
    "A": "4d1e02487746d9d5a8633f27fa6a02bc4e4019a16e1843c0e78a27f12fdc9648",
    "D_best": "bca0ce6999c68be311590d192aa6b181278ceed093bf567423b04869652b92e1",
    "D_last": "a38cb7c06421ec93c492d401e39ff524570a4dd716ee890e9def4ff6c916d2f2",
}
log = logging.getLogger(__name__)


def csv_rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def subset(windows, n):
    take = torch.cat((torch.arange(n - 1), torch.tensor([len(windows) - 1])))
    return Windows(*windows.batch(take))


def unit_commit(row):
    accepted = row["base_accepted"]
    result = {**row, "eta": 1.0, "alpha_attempted_effective": row["alpha_attempted"],
              "alpha_applied": row["alpha_attempted"] if accepted else 0.0, "accepted": accepted,
              "committed_epoch_metrics_origin": "unit_multiplier_replay"}
    for split in ("train", "val"):
        prefix = f"{split}_"
        rho = row[prefix + "rho_base_before_acceptance"]
        final = rho if accepted else (0.0 if rho is not None else None)
        formula = row[prefix + "rho_base_formula"] if accepted else (0.0 if rho is not None else None)
        result.update({prefix + "rho": final, prefix + "rho_actual": final,
                       prefix + "rho_attempted_float32": rho, prefix + "rho_formula": formula,
                       prefix + "rho_formula_error": final - formula if final is not None else None,
                       prefix + "committed_mse": row[prefix + ("base_mse" if accepted else "before_mse")],
                       prefix + "committed_accuracy": row[prefix + ("base_accuracy" if accepted else "before_accuracy")]})
    return result


def write_model(path, model, identity, history):
    payload = {"version": 1, "completed": len(model.layers), "weights": weights(model),
               "config": asdict(model.config), "characters": identity["tokenizer_characters"],
               "dataset_sha256": identity["sha256"], "split_fingerprint": identity["split_sha256"],
               "history": history}
    atomically(path, lambda stream: torch.save(payload, stream))


def model_refs(identity):
    models, checks = {}, {}
    for group, path in SOURCES.items():
        if not path.is_file():
            checks[group] = {"status": "unavailable", "path": str(path)}
            continue
        digest = sha256(path)
        if digest != EXPECTED_SHA[group]:
            raise ValueError(f"historical checkpoint fingerprint mismatch at {path}")
        if group == "A":
            model, tokenizer, payload = load_checkpoint(path)
            if (tokenizer.chars != identity["tokenizer_characters"] or payload["dataset_sha256"] != identity["sha256"]
                    or payload["split_fingerprint"] != identity["split_sha256"]):
                raise ValueError("historical LS model split/tokenizer mismatch")
            epoch = None
        else:
            payload = load(path)
            model = ResidualTransformer(ARCH, 66, completed=61)
            model.load_state_dict(payload["model"])
            epoch = payload.get("epoch", payload.get("progress", {}).get("epoch"))
            if epoch != (15 if group == "D_best" else 30):
                raise ValueError(f"unexpected historical epoch in {path}: {epoch}")
        models[group] = model
        checks[group] = dict(status="verified", path=str(path), sha256=digest, epoch=epoch,
                             weights_sha256=fingerprint(model))
    return models, checks


class Experiment:
    def __init__(self, args, device):
        self.args, self.device, self.run = args, device, args.run_dir
        train, val, self.identity = corpus(args.data_dir)
        self.models, self.references = model_refs(self.identity)
        self.train = subset(train, args.smoke_windows) if args.smoke_windows else train
        self.val = subset(val, min(args.smoke_windows, len(val))) if args.smoke_windows else val
        self.arch = replace(ARCH, device=str(device), micro_batch_size=64,
                            num_transformer_blocks=2 if args.smoke_windows else 30)
        self.ls_config = replace(self.arch, ridge_lambda=1e-5, cg_max_iter=20, cg_relative_tolerance=1e-4,
                                 gn_damping=0.01, alternating_iterations=1, cache_operators=True)
        self.rounds = 2 if args.smoke_windows else 50
        self.budget = replace(Budget(), epochs=2, warmup=1, checkpoint_steps=2) if args.smoke_windows else Budget()
        self.pipeline = list(stages(self.arch))
        self.prefix = 3 if args.smoke_windows else HISTORICAL_PREFIX
        self.model = ResidualTransformer(self.arch, 66)
        self.embedding = self.model.embedding.to(device)
        self.orders = window_orders(len(self.train), self.budget)
        config5 = yaml.safe_load((HISTORY5 / "experiment_config.yaml").read_text())
        config6 = yaml.safe_load((HISTORY6 / "experiment_config.yaml").read_text())
        if (self.identity["split_sha256"] != config5["historical_split_sha256"] or
            any(self.identity[key] != config6["data"][key] for key in
                ("sha256", "split_sha256", "train_target_sha256", "val_target_sha256", "tokenizer_characters"))):
            raise ValueError("historical train/validation identities differ")
        self.etas = config5["multipliers"]["D"]
        if (HISTORICAL_PREFIX, self.etas) != (31, {"attention": 0.25, "mlp": 0.5}):
            raise ValueError("historical residual multiplier schedule changed")
        self.manifest = {label: {"module_index": index + 1, "seed": ARCH.seed + 1009 * (index + 1),
                                "sha256": fingerprint(self.model.new_layer(index)),
                                "tensors": {key: tensor_sha(weight) for key, weight in
                                            self.model.new_layer(index).state_dict().items()}}
                         for index, (label, _, _) in enumerate(self.pipeline)}
        if not args.smoke_windows:
            past = yaml.safe_load((HISTORY6 / "initialization_manifest.json").read_text())
            for index, (label, _, _) in enumerate(self.pipeline):
                for key, value in self.manifest[label]["tensors"].items():
                    if past["tensors"][f"layers.{index}.{key}"] != value:
                        raise ValueError(f"experiment-six initializer mismatch at {label}/{key}")
            if len(self.train) != 15686 or len(self.orders) * ((len(self.train) + 63) // 64) != 7380:
                raise ValueError("unexpected training step budget")
        if any(not torch.equal(model.embedding, self.model.embedding) for model in self.models.values()):
            raise ValueError("historical embedding differs from the original fixed initialization")
        torch.testing.assert_close(self.model.embedding.norm(dim=-1), torch.full((66,), 8.0))
        self.config = {
            "schema": 1, "reference_commit": REF, "runtime": settings(device),
            "data": self.identity, "models": self.references, "architecture": asdict(self.arch),
            "ls_config": asdict(self.ls_config), "ls_rounds": self.rounds, "adamw_budget": asdict(self.budget),
            "stage_a_blocks": [1] if args.smoke_windows else [3, 10, 15, 20, 30],
            "shared_prefix_modules": self.prefix, "shared_candidate_module": self.prefix + 1,
            "late_multipliers_group_B": self.etas, "multipliers_group_C": 1.0,
            "smoke_windows": args.smoke_windows, "train_static_every_epoch": "full",
            "val_static_every_epoch": "full", "ls_normalization": "legacy objective SSE/(2*valid tokens)",
            "shuffle_sha256": [tensor_sha(order) for order in self.orders],
            "embedding_sha256": tensor_sha(self.model.embedding),
            "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in (
                *sorted(Path(__file__).parent.glob("layerwise_adamw*.py")),
                ROOT / "residual_transformer/fit.py", ROOT / "residual_transformer/solvers/least_squares.py")},
        }

    def init_files(self):
        config = self.run / "experiment_config.yaml"
        if config.exists():
            if not self.args.resume or yaml.safe_load(config.read_text()) != self.config:
                raise ValueError("output already exists or the settings, data, sources or code changed")
        else:
            write_text(config, yaml.safe_dump(self.config, allow_unicode=True, sort_keys=False))
            write_json(self.run / "initialization_manifest.json", self.manifest)
        for directory in ("phase_A/checkpoints", "phase_B/group_B/checkpoints", "phase_B/group_C/checkpoints",
                          "diagnostics", "plots"):
            (self.run / directory).mkdir(parents=True, exist_ok=True)

    def make(self, index):
        module = self.model.new_layer(index)
        if fingerprint(module) != self.manifest[self.pipeline[index][0]]["sha256"]:
            raise RuntimeError("module initialization changed")
        return module

    def caches(self, train=None, val=None):
        return (Prefix(train or self.train, self.embedding, self.budget.batch),
                Prefix(val or self.val, self.embedding, self.budget.batch))

    def tag(self, index, cache_identity, phase):
        label, block, kind = self.pipeline[index]
        return dict(name=label, module_index=index + 1, block_index=block or 0, module_type=kind,
                    experiment_phase=phase, input_sha256=cache_identity,
                    initial_sha256=self.manifest[label]["sha256"])

    def history_replay(self):
        exp6 = csv_rows(HISTORY6 / "metrics.csv")
        exp5 = next(row for row in csv_rows(HISTORY5 / "block_metrics.csv")
                    if (row["group"], row["block"]) == ("D", "30"))
        output = {}
        for group, model in self.models.items():
            start = perf_counter()
            model.to(self.device)
            expected = exp5 if group == "A" else next(row for row in exp6 if
                        row["group"] == "B" and row["epoch"] == str(self.references[group]["epoch"]))
            result = {}
            pipeline = list(stages(model.config))
            for split, windows in (("train", self.train), ("val", self.val)):
                measured, _, _ = depth_trace(model, windows, pipeline, fused=group != "A", trace=False)
                row = measured[-1]
                if group == "A":
                    expected_mse, expected_correct = expected[f"{split}_mse"], expected[f"{split}_correct"]
                else:
                    prefix = "train_static" if split == "train" else "val"
                    expected_mse, expected_correct = expected[f"{prefix}_mse_e0"], expected[f"{prefix}_correct"]
                error = (row["mse"] - float(expected_mse), row["correct"] - int(expected_correct))
                if abs(error[0]) > 4e-6 or abs(error[1]) > 3:
                    raise RuntimeError(f"historical replay failed for {group}/{split}: {error}")
                result[split] = {**row, "mse_error": error[0], "correct_error": error[1]}
            output[group] = {**result, "seconds": perf_counter() - start}
            log.info("historical replay %s val_mse=%.8f val_accuracy=%.8f", group,
                     result["val"]["mse"], result["val"]["accuracy"])
            model.cpu()
        return output

    def local_preflight(self):
        directory = self.run / "preflight"
        directory.mkdir(exist_ok=True)
        train = subset(self.train, min(257, len(self.train)))
        val = subset(self.val, min(33, len(self.val)))
        budget = replace(self.budget, epochs=2, warmup=1, checkpoint_steps=250)
        orders = window_orders(len(train), budget)
        cache = self.caches(train, val)
        evidence = {}
        for index in (1, 2):
            if index == 1:
                for c in cache:
                    c.advance(self.make(0).to(self.device))
            before = [c.digest() for c in cache]
            make = lambda: self.make(index)
            tag = self.tag(index, before, "preflight")
            module = trainable(make().to(self.device))
            probe = next(cache[0].batches())
            original = weights(module)
            if torch.count_nonzero(projection(module)):
                raise RuntimeError("output projection initializer must be zero")
            opt = torch.optim.AdamW(module.parameters(), lr=3e-4, weight_decay=0)
            for step in range(3):
                opt.zero_grad(set_to_none=True)
                z, _, r, _ = probe
                (module(z) - r).square().mean().backward()
                opt.step()
            internal = [name for name, p in module.named_parameters() if p is not projection(module)]
            for name in internal:
                parameter = dict(module.named_parameters())[name]
                if not parameter.grad.abs().max().item() or torch.equal(original[name], parameter.detach().cpu()):
                    raise RuntimeError(f"no useful inner parameter gradient after warmup: {name}")
            if set(dict(module.named_parameters())) != set(original) or self.model.embedding.requires_grad:
                raise RuntimeError("unexpected autograd scope")
            interrupted = directory / f"resume_{index}.pt"
            follow = directory / f"direct_{index}.pt"
            if interrupted.exists() or follow.exists():
                # Preserve earlier attempts when rerunning a prepared preflight.
                suffix = str(perf_counter()).replace(".", "")
                interrupted = directory / f"resume_{index}_{suffix}.pt"
                follow = directory / f"direct_{index}_{suffix}.pt"
            direct = adam_fit(follow, tag, make, *cache, self.embedding, orders, budget, 1.0)
            assert adam_fit(interrupted, tag, make, *cache, self.embedding, orders, budget, 1.0, stop_step=1) is None
            resumed = adam_fit(interrupted, tag, make, *cache, self.embedding, orders, budget, 1.0)
            checks = {key: torch.equal(direct["weights"][key], value) for key, value in resumed["weights"].items()}
            if not all(checks.values()):
                raise RuntimeError(f"resumed AdamW diverges from uninterrupted weights: {checks}")
            if [c.digest() for c in cache] != before:
                raise RuntimeError("frozen cache changed during optimization or diagnostics")
            rng_before = torch.get_rng_state().clone()
            fit = ls_fit(directory / f"ls_{index}_{interrupted.stem}.pt", tag, make, *cache, self.embedding,
                         self.ls_config, 2)
            raw = make().to(self.device)
            raw.load_state_dict(resumed["weights"])
            metrics, committed = measure(raw, *cache, self.embedding, 0.25)
            replay_error = update_error(raw, committed, cache[1], metrics["alpha_applied"])
            if not torch.equal(rng_before, torch.get_rng_state()):
                raise RuntimeError("diagnostics changed the torch RNG")
            evidence[self.pipeline[index][2]] = {
                "initial_zero_projection": True, "nonzero_internal_gradient": internal, "resume_bitwise": checks,
                "frozen_prefix_unchanged": True, "trainable_tensors": list(original), "graph_local_only": True,
                "diagnostic_rng_unchanged": True, "projection_replay_max_error": replay_error,
                "adam_seconds": direct["solver_seconds"], "adam_eval_seconds": direct["diagnostic_seconds"],
                "ls_seconds": fit["solver_seconds"], "ls_eval_seconds": fit["diagnostic_seconds"],
                "sample_train_windows": len(train), "sample_val_windows": len(val)}
        return evidence

    def prepare(self):
        path = self.run / "verification.json"
        if path.exists():
            return
        replay = {} if self.args.smoke_windows else self.history_replay()
        smoke = self.local_preflight()
        # Extrapolate the measured local GPU work by windows and epochs/rounds.
        scaled = {}
        for kind, row in smoke.items():
            train_factor = len(self.train) / row["sample_train_windows"]
            combined_factor = (len(self.train) + len(self.val)) / (row["sample_train_windows"] + row["sample_val_windows"])
            scaled[kind] = {
                "adam_module_seconds": row["adam_seconds"] * train_factor * self.budget.epochs / 2
                                       + row["adam_eval_seconds"] * combined_factor * (self.budget.epochs + 1) / 3,
                "ls_module_seconds": row["ls_seconds"] * train_factor * self.rounds / 2
                                     + row["ls_eval_seconds"] * combined_factor * (self.rounds + 1) / 3,
            }
        n_blocks = len(self.config["stage_a_blocks"])
        estimate = {"phase_A_seconds": n_blocks * sum(t["adam_module_seconds"] + t["ls_module_seconds"]
                                                       for t in scaled.values()),
                    "phase_B_seconds": sum(scaled[kind]["adam_module_seconds"]
                        for _, _, kind in self.pipeline) + sum(scaled[kind]["adam_module_seconds"]
                        for _, _, kind in self.pipeline[self.prefix + 1:]),
                    "by_type": scaled}
        if replay:
            # Two actual model diagnostics on a small slice, extrapolated separately.
            ref = self.models.get("D_best") or self.models.get("A")
            if ref is not None:
                ref.to(self.device)
                fused = "D_best" in self.models
                sample = subset(self.val, 5)
                depth, _, _ = depth_trace(ref, sample, list(stages(ref.config)), fused=fused)
                start = perf_counter()
                ablate(ref, sample, depth, fused=fused, indices=(0, 12, 30, 55))
                ablation_s = perf_counter() - start
                start = perf_counter()
                context_metrics(ref, sample, lengths=(8, 32), fused=fused)
                context_s = perf_counter() - start
                ref.cpu()
                estimate["diagnostics_seconds"] = (
                    4 * ablation_s * 61 / 4 * len(self.val) / len(sample)
                    + 4 * context_s * len(CONTEXTS) / 2 * len(self.val) / len(sample)
                    + sum(row["seconds"] for row in replay.values()) * 2)
        write_json(path, {"data": self.identity, "checkpoint_fingerprints": self.references,
                          "history_replay": replay, "smoke": smoke, "estimate": estimate})
        log.info("preflight complete, timing estimate %s", estimate)

    def phase_a(self):
        target = self.run / "phase_A"
        if "A" not in self.models:
            write_json(target / "unavailable.json", {"reason": "experiment-five D checkpoint unavailable"})
            return
        cache = self.caches()
        source = self.models["A"].to(self.device)
        all_rows, comparisons, directions, combinations = [], [], [], []
        stage_positions = {i for i, (_, block, _) in enumerate(self.pipeline)
                           if block in self.config["stage_a_blocks"]}
        for index in range(max(stage_positions) + 1):
            if index in stage_positions:
                item = target / "checkpoints" / f"module_{index + 1:03d}"
                item.mkdir(exist_ok=True)
                input_id = [c.digest() for c in cache]
                tag = self.tag(index, input_id, "A")
                write_json(item / "cache_manifest.json", tag)
                make = lambda: self.make(index)
                ls = ls_fit(item / "ls.pt", tag, make, *cache, self.embedding, self.ls_config, self.rounds)
                adam = adam_fit(item / "adamw.pt", tag, make, *cache, self.embedding, self.orders, self.budget, 1.0)
                detail = item / "directions.json"
                if detail.exists():
                    result = yaml.safe_load(detail.read_text())
                else:
                    fitted = [make().to(self.device) for _ in range(2)]
                    for module, solution in zip(fitted, (ls, adam), strict=True):
                        module.load_state_dict(solution["weights"])
                    direction, combination = compare_directions(*fitted, cache)
                    result = {"direction": direction, "combination": combination}
                    write_json(detail, result)
                stage = {key: tag[key] for key in ("name", "module_index", "block_index", "module_type")}
                directions.append({**stage, **result["direction"]})
                combinations.append({**stage, **result["combination"]})
                common_end = min(ls["solver_seconds"], adam["solver_seconds"])
                for group, solution in (("LS", ls), ("AdamW", adam)):
                    all_rows.extend({**stage, "experiment_phase": "A", "group": group, **row}
                                    for row in solution["rows"])
                    common_epochs = [row for row in solution["rows"] if row["solver_seconds"] <= common_end]
                    for comparison, row in (("budget_end", solution["rows"][-1]), ("best_train", solution["best"]["row"]),
                                            ("equal_time_last_observed", common_epochs[-1])):
                        comparisons.append({**stage, "group": group, "comparison": comparison,
                                            "common_time_limit_seconds": common_end, **row})
                    for metric in ("train_mse", "val_mse"):
                        x = [row["solver_seconds"] for row in solution["rows"]]
                        y = [row[metric] for row in solution["rows"]]
                        comparisons.append({**stage, "group": group, "comparison": f"equal_time_interpolated_{metric}",
                                            "common_time_limit_seconds": common_end, metric: float(np.interp(common_end, x, y))})
                write_csv(target / "fixed_prefix_metrics.csv", all_rows)
                write_csv(target / "solver_comparison.csv", comparisons)
                write_csv(target / "direction_similarity.csv", directions)
                write_csv(target / "combined_direction_metrics.csv", combinations)
                if [c.digest() for c in cache] != input_id:
                    raise RuntimeError("fixed phase-A cache changed after solver comparison")
                log.info("phase A completed %s", tag["name"])
            for c in cache:
                c.advance(source.layers[index])
        source.cpu()

    def phase_b(self, group):
        directory = self.run / "phase_B" / f"group_{group}"
        b_directory = directory.parent / "group_B"
        output = directory / "model.pt"
        if output.exists() and (directory / "verification.json").exists():
            return load_checkpoint(output)[0]
        model = ResidualTransformer(self.arch, 66).to(self.device)
        cache = self.caches()
        epochs, modules, history = [], [], [{"stage_name": "embedding"}]
        started = perf_counter()
        for index, (name, block, kind) in enumerate(self.pipeline):
            eta = self.etas[kind] if group == "B" and index >= self.prefix else 1.0
            token = f"module_{index + 1:03d}"
            local_record = directory / "checkpoints" / f"{token}_record.pt"
            canonical = b_directory / "checkpoints" / f"{token}_record.pt"
            shared_prefix = group == "C" and index < self.prefix
            shared_candidate = group == "C" and index == self.prefix
            record_path = canonical if shared_prefix else local_record
            module = self.make(index).to(self.device)
            if record_path.exists():
                record = load(record_path)
                row = record["module"]
                module.load_state_dict(record["weights"])
                if row["committed_sha256"] != fingerprint(module):
                    raise ValueError(f"corrupt committed weights at {record_path}")
                if shared_prefix and not local_record.exists():
                    os.link(record_path, local_record)
            else:
                cache_id = [c.digest() for c in cache]
                tag = self.tag(index, cache_id, "B")
                if shared_candidate:
                    solution = load(b_directory / "checkpoints" / f"{token}_active_candidate.pt")
                    if solution["tag"] != tag:
                        raise RuntimeError("shared candidate has a different frozen prefix or initialization")
                else:
                    solution = adam_fit(directory / "checkpoints" / f"{token}_active.pt", tag, lambda: self.make(index),
                                        *cache, self.embedding, self.orders, self.budget, eta)
                if [c.digest() for c in cache] != cache_id:
                    raise RuntimeError("frozen cache changed during local AdamW")
                module.load_state_dict(solution["weights"])
                begin = perf_counter()
                result, committed = measure(module, *cache, self.embedding, eta)
                replay_error = update_error(module, committed, cache[1], result["alpha_applied"])
                if result["train_committed_mse"] > result["train_before_mse"]:
                    raise RuntimeError("residual commit increased training error")
                prefix_weights = {key: fingerprint(layer) for key, layer in enumerate(model.layers)}
                row = {**tag, **result, "committed_sha256": fingerprint(committed),
                       "prefix_weight_sha256": prefix_weights,
                       "raw_sha256": fingerprint(module), "update_max_abs_error": replay_error,
                       "candidate_origin": "B" if shared_candidate else group,
                       "solver_seconds": solution["solver_seconds"],
                       "diagnostic_seconds": solution["diagnostic_seconds"] + perf_counter() - begin,
                       "checkpoint_seconds": solution["checkpoint_seconds"],
                       "optimizer_step": solution["rows"][-1]["optimizer_step"],
                       "best_train_epoch": solution["best"]["row"]["epoch"],
                       "effective_data_passes": solution["epoch"], **solution["memory"]}
                curve = solution["rows"]
                if shared_candidate:
                    # The shared raw fit already measured its unit-multiplier inference path.
                    curve = [unit_commit(entry) for entry in curve]
                    curve[-1] = {**curve[-1], **result, "committed_epoch_metrics_origin": "replayed_group_C"}
                record = {"module": row, "weights": weights(committed), "curve": curve,
                          "best_train": ({**solution["best"], "row": unit_commit(solution["best"]["row"])}
                                         if shared_candidate else solution["best"])}
                atomically(local_record, lambda stream: torch.save(record, stream))
                module = committed
            reused = shared_prefix or shared_candidate
            row = {**row, "group": group, "actual_solver_seconds": 0.0 if reused else row["solver_seconds"],
                   "actual_optimizer_steps": 0 if reused else row["optimizer_step"],
                   "reused_computation": reused}
            model.layers.append(module)
            for c in cache:
                c.advance(module)
            history.append({"stage_name": name, **row})
            modules.append(row)
            epochs.extend({**{key: row[key] for key in ("name", "module_index", "block_index", "module_type",
                                                        "experiment_phase", "group", "reused_computation")}, **entry}
                          for entry in record["curve"])
            write_csv(directory / "metrics.csv", epochs)
            write_csv(directory / "module_metrics.csv", modules)
            write_csv(directory / "block_metrics.csv", [r for r in modules if r["block_index"] and r["module_type"] == "mlp"])
            log.info("phase B group %s module %d/%d eta=%g alpha=%.6g train_mse=%.7f val_acc=%.6f",
                     group, index + 1, len(self.pipeline), eta, row["alpha_applied"], row["train_committed_mse"],
                     row["val_committed_accuracy"])
        write_model(output, model, self.identity, history)
        restored, tokenizer, _ = load_checkpoint(output)
        restored.to(self.device)
        x = self.val.x[:2].to(self.device)
        with torch.no_grad():
            if fingerprint(model) != fingerprint(restored) or not torch.equal(model.decode(model(x)), restored.decode(restored(x))):
                raise RuntimeError("reloaded final model differs")
            first_sl = cache[1].slices[0]
            fresh = restored(self.val.x[first_sl].to(self.device))
            if not torch.equal(restored.decode(fresh), restored.decode(cache[1].z[first_sl])):
                raise RuntimeError("incremental committed cache differs from model replay")
        generated = generate(restored, tokenizer, "First Citizen:", 8)
        write_text(directory / "generation.txt", generated + "\n")
        write_json(directory / "verification.json", {"reloaded_predictions_identical": True,
            "prefix_predictions_match": True, "weights_sha256": fingerprint(restored),
            "solver_seconds_effective": sum(row["solver_seconds"] for row in modules),
            "solver_seconds_actual": sum(row["actual_solver_seconds"] for row in modules),
            "actual_optimizer_steps": sum(row["actual_optimizer_steps"] for row in modules),
            "effective_optimizer_steps": sum(row["optimizer_step"] for row in modules),
            "diagnostic_seconds": sum(row["diagnostic_seconds"] for row in modules),
            "checkpoint_seconds": sum(row["checkpoint_seconds"] for row in modules),
            "wall_seconds_this_invocation": perf_counter() - started})
        return restored.cpu()

    def diagnostics(self):
        directory = self.run / "diagnostics"
        model_metrics, depth_all, deletions, contexts, predictions = [], [], [], [], {}
        model_ids = ("A", "B", "C", "D_best", "D_last")
        history5 = next(row for row in csv_rows(HISTORY5 / "block_metrics.csv")
                        if (row["group"], row["block"]) == ("D", "30"))
        for group in model_ids:
            if group not in self.models:
                continue
            model = self.models[group].to(self.device)
            fused = group.startswith("D_")
            pipeline = list(stages(model.config))
            record_path = directory / f"{group}_evaluation.pt"
            if record_path.exists():
                record = load(record_path)
            else:
                train_rows, _, t = depth_trace(model, self.train, pipeline, fused=fused)
                val_rows, arrays, v = depth_trace(model, self.val, pipeline, fused=fused, collect=True)
                rows = [{**{key: item[key] for key in ("module_index", "block_index", "module_type", "stage")},
                         "group": group,
                         **{f"{split}_{key}": row[key] for split, row in (("train", a), ("val", item))
                            for key in row if key not in ("module_index", "block_index", "module_type", "stage")}}
                        for a, item in zip(train_rows, val_rows, strict=True)]
                metrics = {"group": group, "train_mse": train_rows[-1]["mse"], "val_mse": val_rows[-1]["mse"],
                           "train_accuracy": train_rows[-1]["accuracy"], "val_accuracy": val_rows[-1]["accuracy"],
                           "parameters": sum(t.numel() for key, t in model.state_dict().items() if key != "embedding"),
                           "fixed_embedding_scalars": model.embedding.numel(), "evaluation_seconds": t + v,
                           **accumulate_details(arrays)}
                if group in ("B", "C"):
                    metrics.update(yaml.safe_load((self.run / "phase_B" / f"group_{group}" / "verification.json").read_text()))
                elif group == "A":
                    metrics.update(solver_seconds_effective=float(history5["cumulative_comparable_solver_seconds"])
                                   + self.config_historical_prefix_seconds(),
                                   wall_seconds_this_invocation=None, time_source="experiments 4 and 5 solver time")
                else:
                    historic = [row for row in csv_rows(HISTORY6 / "metrics.csv") if row["group"] == "B"
                                and row["epoch"] and 1 <= int(row["epoch"]) <= self.references[group]["epoch"]]
                    metrics.update(solver_seconds_effective=sum(float(row["update_seconds"]) for row in historic),
                                   wall_seconds_this_invocation=None, time_source="experiment 6 optimizer time")
                record = dict(metrics=metrics, depth=rows, val_depth=val_rows, arrays=arrays)
                atomically(record_path, lambda stream: torch.save(record, stream))
            depth_all.extend(record["depth"])
            predictions[group] = record["arrays"]
            model_metrics.append(record["metrics"])
            for name in ("ablation", "context"):
                if group == "D_last":
                    continue
                path = directory / f"{group}_{name}.json"
                if path.exists():
                    rows = yaml.safe_load(path.read_text())
                else:
                    if name == "ablation":
                        rows = ablate(model, self.val, record["val_depth"], fused=fused)
                    else:
                        lengths = (1, 2, 4, 8) if self.args.smoke_windows else CONTEXTS[:-1]
                        rows = context_metrics(model, self.val, lengths, fused=fused)
                        full = record["metrics"]
                        rows.append(dict(k=64, tokens=len(record["arrays"]["correct"]), mse=full["val_mse"],
                                         accuracy=full["val_accuracy"], top_5=full["top_5"], ce=full["ce"],
                                         diagnostic_seconds=0.0))
                        for row in rows:
                            row["long_context_gain"] = full["val_accuracy"] - row["accuracy"]
                    write_json(path, rows)
                    log.info("diagnostics %s for %s completed", name, group)
                (deletions if name == "ablation" else contexts).extend({"group": group, **row} for row in rows)
            model.cpu()
            if self.device.type == "mps":
                torch.mps.empty_cache()
        ngrams = ngram(self.train, self.val)
        paired = paired_comparisons(predictions, draws=100 if self.args.smoke_windows else 10_000)
        for name, rows in (("model_metrics", model_metrics), ("depth_metrics", depth_all),
                           ("end_to_end_intermediate_metrics", [r for r in depth_all if r["group"].startswith("D_")]),
                           ("ablation_metrics", deletions), ("context_length_metrics", contexts),
                           ("ngram_metrics", ngrams), ("paired_comparison", paired)):
            write_csv(directory / f"{name}.csv", rows)
        atomically(directory / "validation_tokens.npz", lambda stream: np.savez_compressed(stream, **{
            f"{group}_{key}": vector for group, terms in predictions.items() for key, vector in terms.items()}))
        from .layerwise_adamw_report import report
        report(self.run, model_metrics, depth_all, deletions, contexts, ngrams, paired, predictions)

    @staticmethod
    def config_historical_prefix_seconds():
        return float(yaml.safe_load((HISTORY5 / "experiment_config.yaml").read_text())["prefix_historical_solver_seconds"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--quiet-console", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--prepare", action="store_true", help="verify inputs, replay history and time small runs")
    parser.add_argument("--smoke-windows", type=int, metavar="N")
    args = parser.parse_args()
    if args.smoke_windows is not None and not 3 <= args.smoke_windows <= 871:
        parser.error("--smoke-windows requires 3-871 windows")
    args.run_dir = args.run_dir.resolve()
    if args.run_dir.exists() and not args.resume:
        parser.error("choose a new directory or explicitly use --resume")
    print(f"Experiment log: {args.run_dir / 'experiment.log'}", flush=True)
    with run_lock(args.run_dir):
        handlers = [logging.FileHandler(args.run_dir / "experiment.log")]
        if not args.quiet_console:
            handlers.append(logging.StreamHandler())
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=handlers)
        device = resolve_device(args.device)
        torch.set_num_threads(4)
        torch.set_float32_matmul_precision("highest")
        seed_everything(42, device)
        study = Experiment(args, device)
        study.init_files()
        study.prepare()
        if args.prepare:
            return
        log.info("formal worker started device=%s pid=%d", device, os.getpid())
        study.phase_a()
        for group in ("B", "C"):
            study.models[group] = study.phase_b(group)
        study.diagnostics()
        log.info("completed experiment and report %s", args.run_dir / "analysis_zh.md")


if __name__ == "__main__":
    main()
