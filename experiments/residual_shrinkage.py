"""Experiment 05: refit Block 16–30 with fixed residual shrinkage, serially on MPS."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
from time import perf_counter
from zoneinfo import ZoneInfo

import torch
import yaml

from residual_transformer.checkpoint import load_checkpoint, write_checkpoint
from residual_transformer.config import resolve_device
from residual_transformer.data import CharacterTokenizer, TokenData, full_windows
from residual_transformer.fit import commit_residual, fit_attention, fit_mlp
from residual_transformer.model import Attention, ResidualTransformer, fixed_embedding, stages
from residual_transformer.train import run_lock

from .collect_layer_residuals import output_projection, recover_projection
from .fixed_prefix_multi_init import copy_hidden
from .local_solver_convergence import atomic_save, atomic_text, cache_digest, extract_prefix, sha256, synchronize, tensor_digest
from .residual_shrinkage_metrics import (
    MARGIN_TOL, MSE_TOL, RHO_TOL, SPLITS, UPDATE_TOL, commit_metrics, data_batches, initial_metrics, replay_model, score,
)
from .ridge_depth import (
    OUTPUT as HISTORICAL, checkpoint_link, digest, evaluate, historical_diff, module_total, plain_stage,
    read_pt, round_solver_fields, weights, write_csv, write_json,
)

ROOT = Path("runs/residual-shrinkage")
GROUPS = {"A": (1.0, 1.0), "D": (0.25, 0.5), "B": (0.5, 1.0), "C": (0.25, 1.0),
          "E": (0.5, 0.5), "F": (0.25, 0.25)}
START, END = 31, 61
TOKENS = {"train": 1_003_853, "val": 55_769}
REFERENCE = {15: (0.609097777, 0.668273509, 46.26943), 19: (0.603413165, 0.667052023, 46.49716),
             25: (0.597637414, 0.668010807, 46.60833), 30: (0.593846083, 0.668979754, 46.48819)}
WEIGHT_TOL, ALPHA_TOL = 5e-4, 1e-5
log = logging.getLogger(__name__)


class StopAfterRound(Exception):
    pass


def load_windows(path, cfg, tokenizer, payload):
    """The historical ASCII train/val byte ranges end before the test split."""
    count = sum(n + 1 for n in TOKENS.values())
    with path.open("rb", buffering=0) as stream:
        content = stream.read(count)
    if len(content) != count or not content.isascii():
        raise ValueError("the historical bounded ASCII corpus read failed")
    boundary = TOKENS["train"] + 1
    train = content[:boundary].decode("ascii")
    val = content[boundary:].decode("ascii")
    if CharacterTokenizer.fit(train) != tokenizer:
        raise ValueError("historical tokenizer differs from training text")
    xt, yt, tt = full_windows(tokenizer.encode(train), cfg.context_length)
    xv, yv, tv = full_windows(tokenizer.encode(val), cfg.context_length)
    return (TokenData(xt, yt, xv, yv, tokenizer, payload["dataset_sha256"], tt, tv,
                      split_fingerprint=payload["split_fingerprint"]),
            hashlib.sha256(content).hexdigest())


def history_row(path, index):
    return json.loads((path / "group_C" / "records" / f"{index:03d}.json").read_text())


def source_config(source, payload, model):
    settings = yaml.safe_load((source / "experiment_config.yaml").read_text())
    expected = {"hidden_dim": 64, "num_heads": 4, "mlp_dim": 256, "context_length": 64,
                "micro_batch_size": 64, "cg_max_iter": 20, "cg_relative_tolerance": 1e-4,
                "gn_damping": 0.01, "dtype": "float32", "device": "mps", "state_cache": "device",
                "initial_mlp": True, "full_corpus": True, "cache_operators": True,
                "num_transformer_blocks": 30}
    cfg = model.config
    if (any(getattr(cfg, k) != v for k, v in expected.items())
            or settings["runtime_config"] != asdict(cfg)
            or settings["solver_ridges"]["C"] != {"attention": 1e-5, "mlp": 1e-5}
            or settings["corpus_sha256"] != payload["dataset_sha256"]
            or settings["split_sha256"] != payload["split_fingerprint"]
            or settings["embedding_sha256"] != tensor_digest([model.embedding])
            or not torch.equal(model.embedding, fixed_embedding(model.embedding.shape[0], 64, cfg.seed))
            or any(settings[f"{split}_tokens"] != n for split, n in TOKENS.items())
            or settings["torch_version"] != str(torch.__version__)):
        raise ValueError("experiment four C configuration, environment or identity differs")

    for i, (name, block, kind) in enumerate(list(stages(cfg))[START:], START + 1):
        h = payload["history"][i]
        count = 49 if kind == "mlp" and block >= 23 else 50
        if h["stage_name"] != name or h["alternating_iterations"] != count or cfg.iterations_for(name) != count:
            raise ValueError(f"historical round schedule differs at {name}")

    for block, reference in REFERENCE.items():
        h = payload["history"][2 * block + 1]
        actual = (h["train_embedding_mse_per_scalar"], h["validation_embedding_mse_per_scalar"],
                  100 * h["validation_next_token_accuracy"])
        if any(abs(a - b) > tol for a, b, tol in zip(actual, reference, (5.1e-10, 5.1e-10, 5.1e-6))):
            raise ValueError(f"experiment four C reference differs at block {block}: {actual}")
    return cfg


def restore_initial(source, model, pipeline):
    path = source / "initialization_manifest.json"
    archive_path = source / "initialization.pt"
    manifest = json.loads(path.read_text()) if path.exists() else {"modules": {}}
    archive = read_pt(archive_path) if archive_path.exists() else {}
    initial, entries, failures = {}, {}, []
    for index, (name, block, kind) in enumerate(pipeline[START:], START):
        init = model.new_layer(index)
        generated_hash = digest(init)
        historical = history_row(source, index + 1)["module"]["initial_sha256"]
        recorded = manifest["modules"].get(name, {})
        state = archive.get(name)
        archive_hash = tensor_digest(state.values()) if state is not None else None
        seed = model.config.seed + 1009 * (index + 1)
        if historical != recorded.get("sha256", historical) or recorded.get("seed", seed) != seed:
            failures.append(name)
        elif generated_hash == historical:
            initial[name] = weights(init)
        elif archive_hash == historical:
            init.load_state_dict(state)
            initial[name] = weights(init)
        else:
            failures.append(name)
        entries[name] = {"block": block, "kind": kind, "init_seed": seed, "sha256": historical,
                         "archive_sha256": archive_hash, "regenerated_sha256": generated_hash}

    if failures:
        log.warning("Historical initialization unresolved at %s; all six groups will refit", failures)
        alternative = ResidualTransformer(replace(model.config, seed=model.config.seed + 500_005),
                                          model.embedding.shape[0])
        for index, (name, _, _) in enumerate(pipeline[START:], START):
            init = alternative.new_layer(index)
            initial[name] = weights(init)
            entries[name].update(init_seed=alternative.config.seed + 1009 * (index + 1),
                                 sha256=digest(init))
    return initial, {"modules": entries, "unresolved_historical_modules": failures,
                     "method": "shared_new_deterministic" if failures else "verified_experiment_04_C"}


def verify_and_build_prefix(source, model, data, cfg, device):
    caches = extract_prefix(model, data, 21, cfg, device)
    manifest = json.loads((source / "initialization_manifest.json").read_text()) if (
        source / "initialization_manifest.json").exists() else {}
    historical = read_pt(source / "prefix.pt")
    errors = {}
    for split, cache in zip(SPLITS, caches, strict=True):
        actual = [(cache.z, cache.target, cache.ids), cache.tail]
        saved = historical[split]
        errors[split] = {}
        for name, batch in zip(("full", "tail"), actual, strict=True):
            z, y, ids = batch
            reference = saved[name]
            if not torch.equal(ids.cpu(), reference["ids"]) or not torch.equal(y.cpu(), reference["y"]):
                raise RuntimeError(f"historical target or token order mismatch: {split}/{name}")
            if split in manifest.get("prefix", {}):
                for key in ("z", "y", "ids"):
                    if tensor_digest([reference[key]]) != manifest["prefix"][split][name][key]:
                        raise RuntimeError(f"historical Block 10 snapshot digest mismatch: {split}/{name}/{key}")
            difference = (z.cpu() - reference["z"]).abs().max().item()
            errors[split][name] = difference
            if difference > WEIGHT_TOL:
                raise RuntimeError(f"historical Block 10 hidden replay differs: {errors}")
    del historical, saved, reference
    for layer in model.layers[21:START]:
        layer.to(device)
        for cache in caches:
            cache.apply(layer)
        layer.cpu()
    return caches, errors


def input_hashes(data):
    return {split: tensor_digest(tensor for batch in data_batches(data, split, 64) for tensor in batch)
            for split in SPLITS}


def comparison(left, right):
    return {key: (value - right[key]).abs().max().item() for key, value in left.items()}


class Study:
    def __init__(self, args, model, payload, tokenizer, cfg, data, caches, initial, manifest, settings, verification):
        self.args, self.output = args, args.output_dir
        self.model, self.payload, self.tokenizer, self.cfg, self.data = model, payload, tokenizer, cfg, data
        self.caches, self.initial, self.manifest = caches, initial, manifest
        self.settings, self.verification = settings, verification
        self.embedding = model.embedding.to(caches[0].device)
        self.pipeline = list(stages(cfg))
        self.end = 33 if args.smoke_windows else END
        self.reuse_a = manifest["method"] == "verified_experiment_04_C" and not args.smoke_windows
        self.new_rounds = 0
        self.historical = {i: history_row(args.source_dir, i + 1) for i in range(START, self.end)}
        self.observed = {}
        self.finished = {}

    def rounds(self, name):
        return 2 if self.args.smoke_windows else self.cfg.iterations_for(name)

    def directory(self, group):
        return self.output / f"group_{group}"

    def persist_verification(self, key, value):
        self.verification[key] = value
        write_json(self.output / "verification.json", self.verification)

    def settings_key(self, index, caches):
        name = self.pipeline[index][0]
        return {"inputs": [cache_digest(cache) for cache in caches],
                "initial_sha256": self.manifest["modules"][name]["sha256"],
                "cfg": asdict(replace(self.cfg, alternating_iterations=1)), "rounds": self.rounds(name),
                "stage": name}

    def progress(self, group, index, iteration, row):
        name, _, kind = self.pipeline[index]
        self.finished[group, index] = iteration
        by_group = {}
        for label in GROUPS:
            remaining = 0.0
            directory = self.directory(label)
            if not ((directory / "model.pt").exists() or (directory / "failure.json").exists()):
                for i, (stage, _, module_type) in enumerate(self.pipeline[START:self.end], START):
                    if (checkpoint_file(directory, i + 1).exists()
                            or (label == "A" and self.reuse_a and i >= START + 2)
                            or (i == START and label != "A")
                            or (i == START + 1 and label in "CEF")):
                        continue
                    historic = self.historical[i]["module"]
                    average = (historic["solver_seconds"] + historic["diagnostic_seconds"]) / historic["rounds"]
                    samples = self.observed.get(module_type, [])
                    factor = sum(samples) / len(samples) if samples else 1.0
                    remaining += max(0, self.rounds(stage) - self.finished.get((label, i), 0)) * average * factor
            by_group[label] = remaining
        write_json(self.output / "progress.json", {
            "phase": "fitting", "group": group, "stage": name, "completed_round": iteration,
            "stage_rounds": self.rounds(name), "current_solver_seconds": row["solver_seconds"],
            "current_diagnostic_seconds": row["diagnostic_seconds"], "remaining_seconds_by_group": by_group,
            "remaining_seconds_estimate": sum(by_group.values()),
            "measured_rounds_by_type": {k: len(v) for k, v in self.observed.items()},
            "estimate_method": "historical same-stage round time adjusted by observed wall-time ratios by type",
        })

    def fit(self, group, index, module, caches, tag):
        name, block, kind = self.pipeline[index]
        directory = self.directory(group)
        active = directory / "round.pt"
        before = initial_metrics(caches, self.embedding)
        cfg = replace(self.cfg, alternating_iterations=1)
        rows = []
        if active.exists():
            saved = read_pt(active)
            if saved["tag"] != tag:
                raise ValueError(f"{group} active round checkpoint input identity changed")
            module.load_state_dict(saved["weights"])
            rows = saved["rounds"]
            if [row["iteration"] for row in rows] != list(range(len(rows))):
                raise RuntimeError(f"{group} round checkpoint order or deduplication failed")
            log.info("%s %s restored %d/%d rounds", group, name, len(rows) - 1, tag["rounds"])
            self.persist_verification("resumes", [*self.verification.get("resumes", []),
                                      {"group": group, "stage": name, "from_round": len(rows) - 1,
                                       "input_sha256": tag["inputs"], "raw_sha256": digest(module),
                                       "existing_iteration_keys_unique": True}])

        historical = self.historical[index]["module"]
        average = (historical["solver_seconds"] + historical["diagnostic_seconds"]) / historical["rounds"]
        train = caches[0]
        for iteration in range(len(rows), tag["rounds"] + 1):
            label = f"{group} {name} round {iteration}/{tag['rounds']}"
            start = perf_counter()
            gn = wv = None
            try:
                if iteration and isinstance(module, Attention):
                    reports, cg = fit_attention(module, train.fit_batches, train.tokens, cfg, label)
                    gn, wv = reports[0], asdict(cg[0])
                elif iteration:
                    gn, = fit_mlp(module, train.fit_batches, train.tokens, cfg, label)
                synchronize(self.embedding.device)
                solver_seconds = perf_counter() - start if iteration else 0.0
                start = perf_counter()
                metrics = evaluate(module, caches, self.embedding, before, initialized=not iteration)
                if not all(torch.isfinite(value).all().item() for value in module.buffers()):
                    raise FloatingPointError("nonfinite fitted weights")
                solver_fields = round_solver_fields(gn, wv, kind)
            except (FloatingPointError, torch.linalg.LinAlgError):
                atomic_save(directory / "failed_round.pt",
                            {"tag": tag, "iteration": iteration, "weights": weights(module), "rounds": rows})
                raise
            row = {"group": group, "stage": name, "block_index": block, "module_type": kind,
                   "iteration": iteration, "measurement": "new_unscaled_candidate", **metrics, **solver_fields,
                   "solver_seconds": solver_seconds, "diagnostic_seconds": perf_counter() - start}
            if row["numerical_events"]:
                atomic_save(directory / f"numerical_{index + 1:03d}_{iteration:03d}.pt",
                            {"tag": tag, "weights": weights(module), "round": row})
            rows.append(row)
            atomic_save(active, {"tag": tag, "weights": weights(module), "rounds": rows})
            write_csv(directory / "active_rounds.csv", rows)
            log.info("%s accepted=%s alpha_base=%s train_mse=%.9f val_mse=%.9f solve=%.2fs diag=%.2fs",
                     label, row["accepted"], row["alpha_applied"], row["train_mse"], row["val_mse"],
                     solver_seconds, row["diagnostic_seconds"])
            if iteration:
                self.observed.setdefault(kind, []).append((solver_seconds + row["diagnostic_seconds"]) / average)
                self.progress(group, index, iteration, row)
                self.new_rounds += 1
                if self.new_rounds == self.args.stop_after:
                    raise StopAfterRound
        return rows

    def compare_replayed_solver(self, index, raw, base_layer, step, rows):
        checkpoint = self.model.layers[index]
        name = self.pipeline[index][0]
        reference = self.historical[index]["metrics"]
        h = self.payload["history"][index + 1]
        diffs = comparison(weights(base_layer), weights(checkpoint))
        fields = ("train_mse", "val_mse", "train_accuracy", "val_accuracy", "alpha_applied")
        trajectory = {field: max(abs(a[field] - b[field]) for a, b in zip(rows, reference, strict=True))
                      for field in fields}
        gn_mismatches = sum(a["gn_accepted"] != b["gn_accepted"] for a, b in zip(rows, reference, strict=True))
        try_step = {"weight_max_abs_errors": diffs, "trajectory_max_abs_errors": trajectory,
                    "raw_sha256": digest(raw), "committed_sha256_exact": digest(base_layer) == digest(checkpoint),
                    "acceptance_mismatches": sum(a["accepted"] != b["accepted"]
                                                 for a, b in zip(rows, reference, strict=True)),
                    "gn_acceptance_mismatches": gn_mismatches, "alpha_base": step["optimal_alpha"],
                    "alpha_historical": h["optimal_alpha"]}
        self.persist_verification(name + "_original_replay", try_step)
        if (max(diffs.values()) > WEIGHT_TOL or try_step["acceptance_mismatches"]
                or abs(step["optimal_alpha"] - h["optimal_alpha"]) > ALPHA_TOL
                or max(trajectory["train_mse"], trajectory["val_mse"]) > MSE_TOL
                or trajectory["train_accuracy"] > 1.01 / TOKENS["train"]
                or trajectory["val_accuracy"] > 1.01 / TOKENS["val"]):
            raise RuntimeError(f"historical solver trajectory differs: {name} {try_step}")

    def module(self, group, index, caches):
        started = perf_counter()
        name, block, kind = self.pipeline[index]
        eta_a, eta_m = GROUPS.get(group, (1.0, 1.0))
        eta = eta_a if kind == "attention" else eta_m
        module = self.model.new_layer(index)
        module.load_state_dict(self.initial[name])
        expected_init = self.manifest["modules"][name]["sha256"]
        if digest(module) != expected_init:
            raise RuntimeError(f"{name} initializer digest changed")
        module.to(self.embedding.device)
        historical = group == "H" or (group == "A" and self.reuse_a)
        old = self.payload["history"][index + 1]
        history = self.historical[index]
        live_fit = not historical or (group == "A" and index < START + 2)
        tag = self.settings_key(index, caches)
        overhead = perf_counter() - started
        start = perf_counter()
        rows, origin, raw, base_layer = [], group, module, None
        reused = False
        if live_fit:
            if index == START:
                shared = self.output / "shared_block_16_attention.pt"
            elif index == START + 1 and group != "A":
                shared = self.output / f"shared_block_16_mlp_etaA_{GROUPS[group][0]:g}.pt"
            else:
                shared = None

            if shared is not None and shared.exists():
                saved = read_pt(shared)
                if saved["tag"] != tag:
                    raise RuntimeError(f"{name} shared candidate input, initializer or solver differs")
                origin = saved["group"]
                raw.load_state_dict(saved["weights"])
                rows = saved["rounds"]
                reused = origin != group
            else:
                rows = self.fit(group, index, raw, caches, tag)

            if reused:
                overhead += perf_counter() - start
            start = perf_counter()
            base_layer = deepcopy(raw)
            step = commit_residual(base_layer, caches[0])
            if (step["module_accepted"] != rows[-1]["accepted"]
                    or step["optimal_alpha"] != rows[-1]["alpha_applied"]):
                raise RuntimeError(f"{name} production train acceptance differs from round diagnostics")
            if historical:
                self.compare_replayed_solver(index, raw, base_layer, step, rows)
            if shared is not None:
                identity = {"raw_sha256": digest(raw), "accepted": step["module_accepted"],
                            "alpha_base": step["optimal_alpha"], "input_sha256": tag["inputs"],
                            "initial_sha256": expected_init, "origin": origin}
                if shared.exists():
                    if saved["identity"] != identity:
                        raise RuntimeError(f"{group} {name} shared candidate or train decision differs")
                else:
                    atomic_save(shared, {"tag": tag, "weights": weights(raw), "group": group,
                                         "rounds": rows, "identity": identity})
                self.persist_verification(f"{group}_{name}_shared_candidate", identity)
        else:
            step = {"optimal_alpha": old["optimal_alpha"], "module_accepted": old["module_accepted"]}

        base = step["optimal_alpha"]
        accepted = step["module_accepted"]
        if historical:
            committed = deepcopy(self.model.layers[index]).to(self.embedding.device)
            if not live_fit:
                raw = deepcopy(committed)
                if accepted:
                    output_projection(raw).div_(base)
                else:
                    raw = recover_projection(raw, caches[0], self.cfg.ridge_lambda)
        else:
            committed = deepcopy(raw)
            if accepted:
                output_projection(committed).mul_(base * eta)
            else:
                output_projection(committed).zero_()

        metrics, tokens = commit_metrics(raw, committed, base_layer, caches, self.embedding,
                                         base=base, eta=eta, accepted=accepted)
        before_unclipped = step.get("optimal_alpha_unclipped", old["optimal_alpha_unclipped"])
        row = {"group": group, "stage": name, "block_index": block, "module_type": kind,
               "rounds": self.rounds(name), "ridge": self.cfg.ridge_lambda,
               "alpha_base_unclipped": before_unclipped, "initial_sha256": expected_init,
               "raw_sha256": digest(raw), "committed_sha256": digest(committed), "candidate_origin": origin,
               **metrics}
        if historical:
            errors = self.check_historical(row, index)
            self.persist_verification(f"{group}_{name}_historical_metrics", errors)
        source_rows = [{**r, "group": group, "stage": name, "measurement": "historical_experiment_04_C"}
                       for r in history["metrics"]] if historical and not live_fit else []
        output_rows = [{**r, "group": group,
                        "measurement": f"reused_{origin}_unscaled_candidate" if reused else r["measurement"]}
                       for r in rows] or source_rows
        solve = module_total(rows, "solver_seconds")
        diag = module_total(rows, "diagnostic_seconds")
        row.update(historical_solver_seconds=history["module"]["solver_seconds"] if historical else 0.0,
                   historical_diagnostic_seconds=history["module"]["actual_diagnostic_seconds"] if historical else 0.0,
                   actual_solver_seconds=0.0 if reused else solve,
                   comparable_solver_seconds=history["module"]["solver_seconds"] if historical else solve,
                   diagnostic_seconds=overhead + perf_counter() - start + (0.0 if reused else diag),
                   numerical_events=module_total(output_rows, "numerical_events"))
        return committed, row, output_rows, tokens

    def check_historical(self, row, index):
        after = {f"{split}_{key}": row[f"{split}_{key}_after"]
                 for split in SPLITS for key in ("mse", "accuracy")}
        return historical_diff(after, self.payload["history"][index + 1], self.caches)

    def export_record(self, directory, record):
        row = record["module"]
        index = 2 * row["block_index"] + (row["module_type"] == "mlp")
        write_json(directory / "records" / f"{index:03d}.json", row)
        write_csv(directory / "records" / f"rounds_{index:03d}.csv", record["rounds"])
        if row["module_type"] == "mlp":
            atomic_save(directory / "validation" / f"block_{row['block_index']:02d}.pt", record["val_tokens"])

    def run_group(self, group):
        directory = self.directory(group)
        for part in ("checkpoints", "records", "validation"):
            (directory / part).mkdir(parents=True, exist_ok=True)
        if (directory / "failure.json").exists():
            log.warning("Retained failed group %s", group)
            return
        paths = sorted((directory / "checkpoints").glob("module_*.pt"))
        caches = tuple(copy_hidden(cache) for cache in self.caches)
        model = deepcopy(self.model)
        model.layers = model.layers[:START]
        history = list(self.payload["history"][:START + 1])
        prefix = directory / "prefix.pt"
        active = directory / "round.pt"
        if paths:
            head = paths[-1]
            model, tokenizer, payload = load_checkpoint(head)
            extra = payload["experiment_05"]
            if (extra["group"] != group or extra["identity"] != self.settings["identity"]
                    or tokenizer != self.tokenizer or model.config != self.cfg):
                raise ValueError(f"incompatible group checkpoint at {head}")
            self.export_record(directory, extra)
            checkpoint_link(head, directory / "checkpoint.pt")
            history = payload["history"]
            # A durable committed checkpoint wins over an active round for that module.
            if active.exists() and read_pt(active)["tag"]["stage"] == history[-1]["stage_name"]:
                active.unlink()
                (directory / "active_rounds.csv").unlink(missing_ok=True)
            if len(model.layers) == self.end and (directory / "independent_replay.json").exists():
                checkpoint_link(head, directory / "model.pt")
                return
            for layer in model.layers[START:]:
                layer.to(self.embedding.device)
                for cache in caches:
                    cache.apply(layer)
                layer.cpu()
            errors = self.check_resume_state(caches, extra["module"])
            self.persist_verification(f"{group}_checkpoint_resume", errors)
        else:
            write_checkpoint(prefix, model, self.cfg, self.tokenizer, self.data.fingerprint, history,
                             split_fingerprint=self.data.split_fingerprint)

        if digest(model.layers[:START]) != self.manifest["frozen_weights_sha256"]:
            raise ValueError(f"{group} frozen Block 15 weights changed")
        for index in range(len(model.layers), self.end):
            name = self.pipeline[index][0]
            log.info("%s starting %s (init %s)", group, name, self.manifest["modules"][name]["sha256"])
            try:
                layer, row, rounds, val_tokens = self.module(group, index, caches)
            except (FloatingPointError, torch.linalg.LinAlgError) as error:
                if group == "A" and self.reuse_a:
                    raise
                log.exception("%s numerical failure in %s", group, name)
                write_json(directory / "failure.json", {"group": group, "stage": name, "error": str(error),
                           "completed_modules": index})
                return
            model.layers.append(layer.cpu())
            history.append(plain_stage({**row, "alpha_applied": row["alpha_eff"],
                                        "train_rho": row["train_rho_actual"],
                                        **{f"{s}_{k}": row[f"{s}_{k}_after"] for s in SPLITS
                                           for k in ("mse", "accuracy")}},
                                       name, self.rounds(name), row["comparable_solver_seconds"]))
            record = {"group": group, "identity": self.settings["identity"], "module": row, "rounds": rounds,
                      "val_tokens": val_tokens if row["module_type"] == "mlp" else {}}
            head = checkpoint_file(directory, index + 1)
            atomic_save(head, {"version": 1, "completed": len(model.layers), "config": asdict(self.cfg),
                               "weights": model.state_dict(), "characters": self.tokenizer.chars,
                               "dataset_sha256": self.data.fingerprint, "split_fingerprint": self.data.split_fingerprint,
                               "history": history, "experiment_05": record})
            self.export_record(directory, record)
            checkpoint_link(head, directory / "checkpoint.pt")
            active.unlink(missing_ok=True)
            (directory / "active_rounds.csv").unlink(missing_ok=True)
            log.info("%s committed %s alpha=%.8g eta=%.3g train_mse=%.9f val_mse=%.9f val_correct=%d",
                     group, name, row["alpha_eff"], row["eta"], row["train_mse_after"], row["val_mse_after"],
                     row["val_correct_after"])

        rows = {START: self.verification["prefix_metrics"]}
        for path in sorted((directory / "records").glob("[0-9][0-9][0-9].json")):
            row = json.loads(path.read_text())
            rows[int(path.stem)] = {f"{s}_{k}": row[f"{s}_{k}_after"] for s in SPLITS
                                    for k in ("mse", "correct")}
        tokens = {int(path.stem[-2:]) * 2 + 1: read_pt(path)
                  for path in (directory / "validation").glob("block_*.pt")}
        tokens[START] = read_pt(self.output / "validation_block_15.pt")
        checkpoint_link(head, directory / "model.pt")
        write_json(self.output / "progress.json", {"phase": "independent_replay", "group": group})
        verification = replay_model(directory / "model.pt", self.data, self.embedding.device, START, rows, tokens)
        write_json(directory / "independent_replay.json", verification)
        log.info("%s independent raw-input checkpoint replay passed", group)

    def check_resume_state(self, caches, row):
        current = initial_metrics(caches, self.embedding)
        errors = {s: {"mse": current[f"{s}_mse"] - row[f"{s}_mse_after"],
                      "correct": current[f"{s}_correct"] - row[f"{s}_correct_after"]} for s in SPLITS}
        if any(abs(v["mse"]) > MSE_TOL or v["correct"] for v in errors.values()):
            raise RuntimeError(f"checkpoint replay differs from the last completed commit: {errors}")
        return errors


def checkpoint_file(directory, count):
    return directory / "checkpoints" / f"module_{count:03d}.pt"


def remember(path, value):
    if path.exists() and json.loads(path.read_text()) != value:
        raise RuntimeError(f"experiment identity changed: {path}")
    write_json(path, value)


@torch.inference_mode()
def run(args):
    out = args.output_dir
    with run_lock(out), run_lock(ROOT.resolve() / ".serial-mps"):
        if (out / "summary.json").exists() and phase(out) in ("complete", "complete_with_failures"):
            log.info("Already summarized: %s", out / "analysis_zh.md")
            return
        device = resolve_device(args.device)
        if shutil.disk_usage(out).free < 5 * 1024**3:
            raise RuntimeError("experiment requires at least 5 GiB free before startup")
        started = perf_counter()
        write_json(out / "progress.json", {"phase": "preflight", "device": str(device)})
        source = args.source_dir
        source_path = source / "group_C" / "model.pt"
        model, tokenizer, payload = load_checkpoint(source_path)
        cfg = replace(source_config(source, payload, model), ridge_lambda=1e-5, device=args.device)
        torch.set_num_threads(cfg.cpu_threads)
        data, data_hash = load_windows(args.data_dir / f"{cfg.dataset}.txt", cfg, tokenizer, payload)
        order = input_hashes(data)
        if data.train_tokens != TOKENS["train"] or data.val_tokens != TOKENS["val"] or data.test_tokens:
            raise ValueError("historical window counts changed")
        prefix_path = source / "group_C" / "checkpoints" / f"module_{START:03d}.pt"
        prefix_hash = None
        if prefix_path.is_file():
            prefix, prefix_tokenizer, prefix_payload = load_checkpoint(prefix_path)
            expected = {"embedding": model.embedding, **{
                f"layers.{key}": value for key, value in model.layers[:START].state_dict().items()}}
            if (prefix_tokenizer != tokenizer or prefix.config != model.config or len(prefix.layers) != START
                    or prefix_payload["history"] != payload["history"][:START + 1]
                    or prefix_payload["split_fingerprint"] != data.split_fingerprint
                    or prefix_payload["dataset_sha256"] != data.fingerprint
                    or prefix.state_dict().keys() != expected.keys()
                    or not all(torch.equal(value, expected[key]) for key, value in prefix.state_dict().items())):
                raise RuntimeError("historical Block 15 checkpoint differs from final C model")
            prefix_hash = sha256(prefix_path)
        caches, prefix_errors = verify_and_build_prefix(source, model, data, cfg, device)
        prefix_metrics = initial_metrics(caches, model.embedding.to(device))
        historical_prefix = historical_diff(prefix_metrics, payload["history"][START], caches)
        full_prefix_hashes = dict(zip(SPLITS, map(cache_digest, caches), strict=True))
        if args.smoke_windows:
            data = replace(data, x_train=data.x_train[:args.smoke_windows], y_train=data.y_train[:args.smoke_windows],
                           x_val=data.x_val[:args.smoke_windows], y_val=data.y_val[:args.smoke_windows],
                           train_tail=None, val_tail=None)
            caches = extract_prefix(model, data, START, cfg, device)
            prefix_metrics = initial_metrics(caches, model.embedding.to(device))
        initial, manifest = restore_initial(source, model, list(stages(cfg)))
        manifest.update(frozen_weights_sha256=digest(model.layers[:START]), embedding_sha256=tensor_digest([model.embedding]),
                        block_15_cache_sha256=dict(zip(SPLITS, map(cache_digest, caches), strict=True)),
                        full_block_15_cache_sha256=full_prefix_hashes,
                        train_val_window_sha256=order, run_window_sha256=input_hashes(data))
        init_path = out / "initialization.pt"
        if init_path.exists():
            saved = read_pt(init_path)
            if (saved.keys() != initial.keys() or any(tensor_digest(value.values()) != manifest["modules"][name]["sha256"]
                                                       for name, value in saved.items())):
                raise RuntimeError("persisted initialization parameters differ")
            initial = saved
        else:
            atomic_save(init_path, initial)
        remember(out / "initialization_manifest.json", manifest)
        settings = {"source_dir": str(source), "source_model": str(source_path), "source_model_sha256": sha256(source_path),
                    "source_prefix_checkpoint": str(prefix_path) if prefix_hash else None,
                    "source_prefix_checkpoint_sha256": prefix_hash,
                    "data_dir": str(args.data_dir), "historical_corpus_sha256": data.fingerprint,
                    "train_val_bytes_sha256": data_hash, "historical_split_sha256": data.split_fingerprint,
                    "tokenizer_characters": tokenizer.chars, "torch": str(torch.__version__), "config": asdict(cfg),
                    "multipliers": {g: dict(zip(("attention", "mlp"), eta)) for g, eta in GROUPS.items()},
                    "train_tokens": data.train_tokens, "val_tokens": data.val_tokens, "test_tokens_read": 0,
                    "init_method": manifest["method"], "smoke_windows": args.smoke_windows,
                    "prefix_historical_solver_seconds": sum(h.get("elapsed_seconds", 0) or 0
                                                            for h in payload["history"][:START + 1]),
                    "device": str(device), "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    "code_sha256": {str(p.relative_to(Path.cwd())): sha256(p) for p in [
                        Path(__file__), Path(__file__).with_name("residual_shrinkage_metrics.py"),
                        Path(__file__).with_name("analyze_residual_shrinkage.py"),
                        Path(__file__).with_name("ridge_depth.py"), *Path("residual_transformer").resolve().rglob("*.py")]}}
        settings_path = out / "experiment_config.yaml"
        previous = yaml.safe_load(settings_path.read_text()) if settings_path.exists() else None
        if previous and previous["code_sha256"] == settings["code_sha256"]:
            settings["code_commit"] = previous["code_commit"]
        settings["identity"] = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
        if previous is not None:
            if previous != settings:
                raise RuntimeError("experiment configuration, source data or code changed during resume")
        atomic_text(settings_path, yaml.safe_dump(settings, sort_keys=False))
        val_ids = torch.cat([y.flatten() for _, y in data_batches(data, "val", cfg.micro_batch_size)])
        tokens_path = out / "validation_token_order.pt"
        if tokens_path.exists() and not torch.equal(read_pt(tokens_path)["target"], val_ids):
            raise RuntimeError("saved validation token order changed")
        if not tokens_path.exists():
            atomic_save(tokens_path, {"target": val_ids})
        prefix_tokens = out / "validation_block_15.pt"
        if not prefix_tokens.exists():
            prefix_embedding = model.embedding.to(device)
            prefix_states, predictions, margins = [], [], []
            for z, _, ids in caches[1].batches():
                predicted, margin = score(z.to(device), ids.to(device), prefix_embedding, ordered=True)
                predictions.append(predicted)
                margins.append(margin)
                prefix_states.append(z.cpu())
            atomic_save(prefix_tokens, {"predicted": torch.cat(predictions), "margin": torch.cat(margins),
                                        "hidden_sha256": tensor_digest(prefix_states)})
        verification_path = out / "verification.json"
        verification = json.loads(verification_path.read_text()) if verification_path.exists() else {}
        verification.update(prefix_metrics=prefix_metrics, prefix_historical_errors=historical_prefix,
                            block_10_hidden_max_abs_errors=prefix_errors, prefix_hashes=full_prefix_hashes,
                            tolerances={"mse": MSE_TOL, "trajectory_accuracy_tokens": 1.01,
                                        "reload_accuracy_tokens": 0, "rho": RHO_TOL, "update_max_abs": UPDATE_TOL,
                                        "projection_max_abs": WEIGHT_TOL, "alpha_abs": ALPHA_TOL,
                                        "margin_max_abs": MARGIN_TOL, "train_mse_increase": 1e-9},
                            preflight_diagnostic_seconds=verification.get("preflight_diagnostic_seconds", 0)
                            + perf_counter() - started)
        write_json(verification_path, verification)
        log.info("Verified %s train=%d val=%d frozen prefix=%s", device, data.train_tokens, data.val_tokens,
                 prefix_metrics)
        study = Study(args, model, payload, tokenizer, cfg, data, caches, initial, manifest, settings, verification)
        sequence = list(GROUPS)
        if manifest["unresolved_historical_modules"] and not args.smoke_windows:
            sequence.append("H")
        from .analyze_residual_shrinkage import analyze, export

        export(out, settings)
        try:
            for group in sequence:
                directory = study.directory(group)
                directory.mkdir(exist_ok=True)
                handler = logging.FileHandler(directory / "train.log")
                handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
                logging.getLogger().addHandler(handler)
                try:
                    study.run_group(group)
                finally:
                    logging.getLogger().removeHandler(handler)
                    handler.close()
                export(out, settings)
        except StopAfterRound:
            export(out, settings)
            status = json.loads((out / "progress.json").read_text())
            write_json(out / "progress.json", {**status, "phase": "paused_at_round_checkpoint"})
            log.info("Stopped after %d new rounds at a durable checkpoint", study.new_rounds)
            return
        write_json(out / "progress.json", {"phase": "analysis"})
        summary = analyze(out, settings)
        final_phase = "complete_with_failures" if summary["failed_groups"] else "complete"
        write_json(out / "progress.json", {"phase": final_phase})
        log.info("Report ready: %s", out / "analysis_zh.md")


def phase(path):
    progress = path / "progress.json"
    return json.loads(progress.read_text()).get("phase") if progress.exists() else None


def select_source(path):
    if path is not None:
        return path.resolve()
    if (HISTORICAL / "group_C" / "model.pt").exists():
        return HISTORICAL.resolve()
    for candidate in sorted(HISTORICAL.parent.glob("*/group_C/model.pt"), reverse=True):
        source = candidate.parents[1]
        try:
            model, _, payload = load_checkpoint(candidate)
            source_config(source, payload, model)
        except (ValueError, KeyError, FileNotFoundError):
            continue
        return source.resolve()
    raise FileNotFoundError("no completed experiment four C model matches the required configuration and metrics")


def pick_output(explicit, request):
    if explicit is not None:
        return explicit.resolve()
    root = ROOT.resolve()
    matched = [path for path in root.glob("experiment-05-*")
               if (path / "request.json").exists() and json.loads((path / "request.json").read_text()) == request]
    if matched:
        return sorted(matched, key=lambda path: (phase(path) not in ("complete", "complete_with_failures"), path))[-1]
    day = datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y%m%d")
    base = root / f"experiment-05-{day}"
    candidate = base
    index = 2
    while candidate.exists():
        candidate = base.with_name(f"{base.name}-{index:02d}")
        index += 1
    return candidate


def launch_worker(args):
    out = args.output_dir
    registry = ROOT.resolve() / ".worker.json"
    if registry.exists():
        job = json.loads(registry.read_text())
        status = subprocess.run(["ps", "-p", str(job["pid"]), "-o", "command="], text=True, capture_output=True)
        if status.returncode == 0 and "experiments.residual_shrinkage" in status.stdout:
            if job["output"] == str(out):
                print(f"Already running, PID {job['pid']}", flush=True)
                return
            raise RuntimeError(f"the MPS worker is already running in {job['output']}")
    with run_lock(ROOT.resolve() / ".serial-mps"):
        free = shutil.disk_usage(out).free
        if free < 5 * 1024**3:
            raise RuntimeError("experiment requires at least 5 GiB free before startup")
    resolve_device(args.device)
    print(f"Disk free: {free / 1024**3:.1f} GiB", flush=True)
    command = [sys.executable, "-u", "-m", "experiments.residual_shrinkage",
               "--output-dir", str(out), "--source-dir", str(args.source_dir), "--data-dir", str(args.data_dir),
               "--device", args.device, "--resume", "--worker"]
    if args.smoke_windows:
        command += ["--smoke-windows", str(args.smoke_windows)]
    if args.stop_after:
        command += ["--stop-after", str(args.stop_after)]
    with (out / "launcher.log").open("ab", buffering=0) as stream:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    job = {"pid": process.pid, "command": command, "cwd": str(Path.cwd()), "output": str(out)}
    write_json(registry, job)
    write_json(out / "job.json", job)
    print(f"PID {process.pid}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--device", default="mps")
    parser.add_argument("--background", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--resume", action="store_true", help="resume matching durable checkpoints automatically")
    parser.add_argument("--smoke-windows", type=int)
    parser.add_argument("--stop-after", type=int, help="stop after this many newly saved rounds")
    args = parser.parse_args()
    if args.smoke_windows is not None and (args.smoke_windows < 1 or args.output_dir is None):
        parser.error("smoke runs require positive window counts and an explicit independent directory")
    if args.stop_after is not None and args.stop_after < 1:
        parser.error("--stop-after must be positive")
    if args.device != "mps" and args.smoke_windows is None:
        parser.error("the full experiment uses MPS")
    args.data_dir = args.data_dir.resolve()
    args.source_dir = select_source(args.source_dir)
    request = {"source_dir": str(args.source_dir), "data_dir": str(args.data_dir),
               "device": args.device, "smoke_windows": args.smoke_windows, "protocol_version": 1}
    launch_lock = nullcontext() if args.worker else run_lock(ROOT.resolve() / ".launch")
    with launch_lock:
        args.output_dir = out = pick_output(args.output_dir, request)
        if any(out.is_relative_to(p) or p.is_relative_to(out) for p in (args.source_dir, args.data_dir)):
            parser.error("the output directory must be separate from source and data")
        out.mkdir(parents=True, exist_ok=True)
        remember(out / "request.json", request)
        print("\n".join(str(out / name) for name in ("experiment.log", "progress.json", "metrics.csv",
                        "module_metrics.csv", "block_metrics.csv", "validation_token_order.pt",
                        "summary.json", "analysis_zh.md")), flush=True)
        if phase(out) in ("complete", "complete_with_failures"):
            print(f"Already summarized: {out / 'analysis_zh.md'}", flush=True)
            return
        if args.background:
            launch_worker(args)
            return
    os.environ.setdefault("MPLCONFIGDIR", str(out / ".matplotlib"))
    logging.basicConfig(filename=out / "experiment.log", level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    try:
        run(args)
    except KeyboardInterrupt:
        log.info("Interrupted. Resume from the latest durable round or committed module.")
        raise SystemExit(130) from None
    except Exception as error:
        log.exception("Experiment stopped at %s", phase(out))
        write_json(out / "worker_failure.json", {"phase": phase(out), "error": str(error)})
        raise


if __name__ == "__main__":
    main()
