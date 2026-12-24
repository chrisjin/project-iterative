"""Select local iteration counts on validation only, then train a fresh model."""
from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import math
import os
import shutil
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import torch
import yaml

from residual_transformer.cache import StateCache
from residual_transformer.checkpoint import load_checkpoint
from residual_transformer.config import Config, resolve_device
from residual_transformer.data import load_data
from residual_transformer.fit import fit_mlp
from residual_transformer.model import stages
from residual_transformer.train import json_record, run_lock, train
from .analyze_local_convergence import analyze, read_rows, table
from .local_solver_convergence import (atomic_save, atomic_text, cache_digest, extract_prefix,
                                        sha256)

log = logging.getLogger(__name__)
KEY_ITERATIONS = (2, 5, 10, 20, 50)
SELECTION_TOLERANCE = 1e-8


def choose_iteration(rows: list[dict], tolerance: float = SELECTION_TOLERANCE) -> dict:
    """Choose the earliest measured count within an absolute MSE tolerance."""
    finite = [r for r in rows if math.isfinite(r["val_mse_after"])]
    if not finite or tolerance < 0:
        raise ValueError("selection requires finite validation scores and a nonnegative tolerance")
    best = min(r["val_mse_after"] for r in finite)
    return min((r for r in finite if r["val_mse_after"] <= best + tolerance), key=lambda r: r["iteration"])


def interpolate_iterations(anchors: dict[int, int], depth: int = 30) -> list[int]:
    """Piecewise linear interpolation, constant boundaries, nearest integer (half up)."""
    points = sorted(anchors)
    if not points or depth < 1:
        raise ValueError("nonempty anchors and positive depth required")
    result = []
    for block in range(1, depth + 1):
        if block <= points[0]:
            value = anchors[points[0]]
        elif block >= points[-1]:
            value = anchors[points[-1]]
        else:
            left, right = next((a, b) for a, b in zip(points, points[1:]) if a <= block <= b)
            value = anchors[left] + (anchors[right] - anchors[left]) * (block - left) / (right - left)
        result.append(max(1, min(50, math.floor(value + .5))))
    return result


def csv_text(rows: list[dict]) -> str:
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def verify_experiment(source: Path) -> tuple[dict, dict]:
    metadata = json.loads((source / "experiment_metadata.json").read_text())
    if not (source / "completed.json").is_file():
        raise RuntimeError("local experiment must finish before selection")
    checkpoint = Path(metadata["source_checkpoint"])
    if sha256(checkpoint) != metadata["source_sha256"]:
        raise ValueError("original source checkpoint fingerprint changed")
    _, _, original = load_checkpoint(checkpoint)
    validations = {}
    for block in (3, 15, 30):
        for kind in ("attention", "mlp"):
            label = f"B{block:02d}_{kind.upper()}"
            child = source / label
            completed = json.loads((child / "completed.json").read_text())
            state = torch.load(child / "checkpoints/latest.pt", map_location="cpu", weights_only=True)
            rows = read_rows(child / "metrics.csv")
            if ([int(r["iteration"]) for r in rows] != list(range(51)) or state["iteration"] != 50
                or not completed["fixed_cache_unchanged"]
                or completed["fixed_cache_sha256"] != state["fixed_cache_sha256"]
                or state["alpha_absorbed"]):
                raise ValueError(f"incomplete or inconsistent source experiment: {label}")
            two = torch.load(child / "checkpoints/iteration_002.pt", map_location="cpu", weights_only=True)
            index = 2 * block - 1 + (kind == "mlp")
            equal = {k: torch.equal(v, original["weights"][f"layers.{index}.{k}"])
                     for k, v in two["weights"].items()}
            if not all(equal.values()):
                raise ValueError(f"iteration 2 does not reproduce original committed weights: {label}")
            reports = state["diagnostics"]
            if len(reports) != 50:
                raise ValueError(f"missing solver reports: {label}")
            cg = [c for d in reports for c in d["cg"]]
            for c in cg:
                true_relative = c["final_residual_norm"] / max(c["rhs_norm"], 1e-30)
                if not math.isclose(true_relative, c["relative_residual"], rel_tol=1e-12, abs_tol=1e-12):
                    raise ValueError(f"inconsistent true CG residual: {label}")
            validations[label] = {"iteration_2_bitwise_equal": equal,
                "fixed_cache_unchanged": True, "cg_solves": len(cg),
                "cg_converged": sum(c["cg_converged"] for c in cg),
                "cg_iteration_limit": sum(c["cg_reached_max_iter"] for c in cg),
                "cg_breakdowns": sum(c["cg_breakdown"] for c in cg),
                "gn_accepted": sum(g["accepted"] for d in reports for g in d["gn"]),
                "gn_attempts": sum(len(g["attempts"]) for d in reports for g in d["gn"]),
                "damping_max": max(g["damping_after"] for d in reports for g in d["gn"]),
                "stationarity_at_50": rows[-1]["stationarity_gradient_norm"],
                "max_balance_output_relative_error": max((v for d in reports
                    for v in d["balancing_output_relative_errors"].values()), default=0.0)}
    return metadata, validations


def validation_score(module, cache: StateCache, embedding, alpha: float) -> dict:
    values = []
    for hidden, target, ids in cache.batches():
        z, target, ids = hidden.to(cache.device), target.to(cache.device), ids.to(cache.device)
        candidate = z + alpha * module(z)
        scores = candidate @ embedding.T
        top = scores.topk(min(5, embedding.shape[0]), dim=-1).indices
        values.append(((target - candidate).square().sum().item(), (target - z).square().sum().item(),
                       (scores.argmax(-1) == ids).sum().item(),
                       (top == ids.unsqueeze(-1)).any(-1).sum().item()))
    after, before, correct, top5 = [math.fsum(v[i] for v in values) for i in range(4)]
    return {"val_mse_after": after / (cache.tokens * embedding.shape[-1]),
            "val_mse_before": before / (cache.tokens * embedding.shape[-1]),
            "val_rho": 1 - after / before, "val_accuracy": correct / cache.tokens,
            "val_top5_accuracy": top5 / cache.tokens, "alpha_used": alpha,
            "validation_tokens": cache.tokens}


def recover_local_iteration(model, original_data, source, child, index, iteration, cfg, device):
    """Replay a missing saved iteration from the nearest original raw checkpoint."""
    checkpoints = sorted((int(f.stem.split("_")[-1]), f) for f in (source / child / "checkpoints").glob("iteration_*.pt"))
    before, path = max((i, f) for i, f in checkpoints if i < iteration)
    state = torch.load(path, map_location="cpu", weights_only=True)
    train_cache, unused_val = extract_prefix(model, original_data, index, cfg, device)
    if [cache_digest(train_cache), cache_digest(unused_val)] != state["fixed_cache_sha256"]:
        raise ValueError("replayed local prefix differs from original fixed cache")
    local = model.new_layer(index).to(device)
    local.load_state_dict(state["weights"])
    one = replace(cfg, alternating_iterations=1)
    # At present the only non-milestone MSE winner is B30 MLP iteration 49.
    # Fail explicitly rather than silently replaying a different operator type.
    if "MLP" not in child:
        raise ValueError("missing Attention checkpoints require explicit replay support")
    for i in range(before + 1, iteration + 1):
        fit_mlp(local, train_cache.fit_batches, train_cache.tokens, one, f"recover {child} {i}")
    weights = {k: v.detach().cpu().clone() for k, v in local.state_dict().items()}
    del train_cache, unused_val, local
    return weights


def write_chinese_report(source: Path, output: Path, verification: dict, selected: list[dict], schedule: list[dict]):
    rows = []
    details = []
    for label in sorted(verification):
        data = read_rows(source / label / "metrics.csv")
        a, b = data[2], data[50]
        extra = b["cumulative_solver_time_seconds"] - a["cumulative_solver_time_seconds"]
        rows.append([label, f"{100*a['train_rho']:.6f}% → {100*b['train_rho']:.6f}%",
                     f"{100*a['val_rho']:.6f}% → {100*b['val_rho']:.6f}%",
                     f"{100*a['val_accuracy']:.4f}% → {100*b['val_accuracy']:.4f}%", f"{extra:.1f}"])
        v = verification[label]
        best_mse = int(min(data[1:], key=lambda r: r["val_mse_after"])["iteration"])
        best_acc = int(max(data[1:], key=lambda r: r["val_accuracy"])["iteration"])
        details.append(f"- {label}：旧完整 10% 留出区 MSE 最佳轮次 {best_mse}，accuracy 最佳轮次 {best_acc}；"
                       f"CG {v['cg_solves']} 次中达到容差 {v['cg_converged']} 次、用满上限 {v['cg_iteration_limit']} 次、"
                       f"breakdown {v['cg_breakdowns']} 次；GN 接受 {v['gn_accepted']}/50；"
                       f"最大 damping={v['damping_max']:.6g}；第 50 轮驻点梯度范数 {v['stationarity_at_50']:.6g}。")
    selection_table = [[s["module"], str(s["iteration"]), f"{s['val_rho']:.8g}",
                        f"{100*s['val_accuracy']:.4f}%", str(s["candidate_iterations"])] for s in selected]
    report = ["# 固定深度局部求解实验与 30-block 训练方案", "",
              "## 复现及实验结论", "",
              "六个模块均完成 0–50 轮；固定缓存散列前后一致，源模型 SHA-256 未变，六组第 2 轮权重与原始模型逐位相同。"
              "训练与旧验证指标的微小复现误差来自统计累加精度，而非权重差异。", "",
              table(["模块", "训练 rho：2 → 50", "旧完整留出区 rho：2 → 50", "旧完整留出区 accuracy：2 → 50", "额外求解秒数"], rows), "",
              "所有六个模块在 2 轮之后仍获得训练和验证残差收益，表明 2 轮没有充分利用这些固定前缀下的局部拟合能力。"
              "Attention 收益普遍更明显，MLP 的收益较小且 accuracy 不保证逐轮单调。深层原始收益基数很小，"
              "应优先看绝对收益，不能仅根据很大的相对百分比断言深层更值得优化。", "",
              *details, "",
              "CG 用满 20 步且真实残差偏大，限制了线性子问题精度；即使目标改善放缓，也不能宣称达到精确驻点或全局最优。"
              "若 GN 全部接受且 damping 未提高，则没有频繁拒绝或 damping 失控的证据。各组细节以 verification.json 和原始诊断为准。"
              "额外求解耗时来自与其他训练并行的 MPS 墙钟时间，不是独占设备性能基准。", "",
              "## 轮数选择与插值", "",
              "将原末 10% 留出区拆成前 5% validation、后 5% test，仅用 validation 半区重新评分。"
              "候选为预定 2、5、10、20、50 轮，另外补入旧完整留出区 MSE 最佳的非关键轮次。"
              "采用原全训练集决定的 alpha，最小化 validation MSE；绝对 MSE 差 <= 1e-8 时取较少轮数。"
              "这只是候选集合中的最佳，尤其选择 50 时不能认为 50 是收敛所需的最小轮数或全局最佳。", "",
              table(["模块", "选定轮数", "新 validation rho", "新 validation accuracy", "实际评分候选"], selection_table), "",
              "Attention 与 MLP 分别在 block 3、15、30 之间分段线性插值，block 1–3 取 block 3 值，"
              "普通四舍五入并限制在 1–50。初始 MLP 维持 2 轮。若锚点相同，插值结果自然恒定，不能人为制造深度差异。"
              "冻结旧前缀上的局部选择迁移到重新训练模型只是启发式策略，不能保证新前缀上的最优性。", "",
              table(["Block", "Attention 轮数", "MLP 轮数", "来源"], [[str(s["block"]), str(s["attention_iterations"]), str(s["mlp_iterations"]), s["provenance"]] for s in schedule]), "",
              "## 数据和运行", "",
              "新模型从原随机种子初始化，固定 embedding、宽度 64、4 heads、MLP 256、context 64、micro-batch 64、"
              "CG 20 步/1e-4、ridge 0.001、GN 初始 damping 0.01 及原重置策略保持不变。"
              "全部语料连续划分为 90% train / 5% validation / 5% test；训练固定全量遍历，tokenizer 只拟合 train。"
              "test 不参与参数求解或选轮数，在新模型完成后才评估。", "",
              "**数据重叠限制：** 新 test 曾包含在旧实验的探索性验证中，候选补充也参考过旧探索结果，"
              "因此它不是完全未接触的独立测试集。此限制明确保留，不能据此报告无偏的最终泛化估计。", "",
              f"原始实验：`{source}`。新配置：`{output / 'training_config.yaml'}`。训练：`{output / 'training'}`。",
              f"日志：`{output / 'workflow.log'}` 与 `{output / 'training/train.log'}`。", "",
              "```sh", f".venv/bin/python -m experiments.optimized_training --source-experiment {source} --output-dir {output} --device mps --background",
              "```", "重复执行会从独立新训练的 checkpoint 恢复，不会从旧模型续训。训练完成后自动生成 test_metrics.json、sample.txt、训练曲线和 final_report.md。", ""]
    atomic_text(output / "analysis_zh.md", "\n".join(report))


@torch.inference_mode()
def prepare(source: Path, output: Path, device_name: str) -> Config:
    metadata, verification = verify_experiment(source)
    atomic_text(output / "verification.json", json_record(verification))
    model, _, payload = load_checkpoint(Path(metadata["source_checkpoint"]))
    original_cfg = Config(**payload["config"])
    cfg = replace(original_cfg, test_fraction=.05, device=device_name, module_iterations=None)
    device = resolve_device(device_name)
    torch.set_num_threads(cfg.cpu_threads)
    data = load_data(cfg, Path("data"))
    if data.fingerprint != payload["dataset_sha256"]:
        raise ValueError("corpus changed")
    selection_dir = output / "selection"
    selection_dir.mkdir(exist_ok=True)
    evidence = output / "local_analysis"
    evidence.mkdir(exist_ok=True)
    shutil.copy2(source / "experiment_metadata.json", evidence / "experiment_metadata.json")
    for child in sorted(source.glob("B*")):
        if not child.is_dir():
            continue
        (evidence / child.name).mkdir(exist_ok=True)
        for name in ("metrics.csv", "solver_diagnostics.jsonl", "original_baseline.json", "iteration_2_comparison.json"):
            shutil.copy2(child / name, evidence / child.name / name)
    analyze(evidence)
    cache = StateCache(data.x_val, data.y_val, model.embedding, cfg.micro_batch_size, device, device, data.val_tail)
    embedding = model.embedding.to(device)
    selected = []
    all_scores = []
    for index, (name, block, kind) in enumerate(stages(original_cfg)):
        if block in (3, 15, 30):
            label = f"B{block:02d}_{kind.upper()}"
            child = source / label
            rows = read_rows(child / "metrics.csv")
            original_winner = int(choose_iteration(rows[1:])["iteration"])
            candidates = sorted(set(KEY_ITERATIONS) | {original_winner})
            scores = []
            for iteration in candidates:
                path = child / f"checkpoints/iteration_{iteration:03d}.pt"
                if path.exists():
                    state = torch.load(path, map_location="cpu", weights_only=True)
                    weights = state["weights"]
                else:
                    log.info("recovering original trajectory %s iteration %d", label, iteration)
                    original_data = load_data(original_cfg, Path("data"))
                    weights = recover_local_iteration(model, original_data, source, label, index, iteration, original_cfg, device)
                    atomic_save(selection_dir / f"{label}_iteration_{iteration:03d}.pt", {"weights": weights, "iteration": iteration, "alpha_absorbed": False})
                local = model.new_layer(index).to(device)
                local.load_state_dict(weights)
                score = {"module": label, "iteration": iteration,
                         **validation_score(local, cache, embedding, rows[iteration]["alpha_used"])}
                scores.append(score)
                all_scores.append(score)
                atomic_text(selection_dir / "validation_scores.csv", csv_text(all_scores))
                del local, weights
            winner = {**choose_iteration(scores), "candidate_iterations": candidates,
                      "accuracy_best_candidate": max(scores, key=lambda r: r["val_accuracy"])["iteration"]}
            selected.append(winner)
            log.info("selected %s iterations=%d validation_mse=%.9g", label, winner["iteration"], winner["val_mse_after"])
        layer = model.layers[index].to(device)
        cache.apply(layer)
        layer.to("cpu")
    profiles = {kind: interpolate_iterations({block: next(s["iteration"] for s in selected if s["module"] == f"B{block:02d}_{kind.upper()}")
                                             for block in (3, 15, 30)}) for kind in ("attention", "mlp")}
    schedule = [{"block": b, "attention_iterations": profiles["attention"][b-1],
                 "mlp_iterations": profiles["mlp"][b-1], "provenance": "measured" if b in (3, 15, 30) else "constant boundary" if b < 3 else "interpolated"}
                for b in range(1, 31)]
    mapping = {f"block_{r['block']}_{kind}": r[f"{kind}_iterations"] for r in schedule for kind in ("attention", "mlp")}
    final_cfg = replace(cfg, num_transformer_blocks=30, full_corpus=True, alternating_iterations=2,
                        module_iterations=mapping, save_module_checkpoints=True)
    for suffix, contents in [("csv", csv_text(schedule)), ("json", json.dumps(schedule, indent=2) + "\n"),
                              ("yaml", yaml.safe_dump(schedule, sort_keys=False))]:
        atomic_text(output / f"iteration_schedule.{suffix}", contents)
    atomic_text(output / "selected_modules.json", json.dumps(selected, indent=2) + "\n")
    atomic_text(output / "training_config.yaml", yaml.safe_dump(asdict(final_cfg), sort_keys=False))
    atomic_text(output / "split_manifest.json", json_record({"train_tokens": data.train_tokens,
        "validation_tokens": data.val_tokens, "test_tokens": data.test_tokens, "split_fingerprint": data.split_fingerprint,
        "dataset_sha256": data.fingerprint, "selection_test_used": False,
        "test_previously_in_exploratory_validation": True}))
    write_chinese_report(source, output, verification, selected, schedule)
    atomic_text(output / "prepared.json", json_record({"source_experiment": str(source),
        "source_sha256": metadata["source_sha256"], "device": device_name,
        "config_sha256": sha256(output / "training_config.yaml")}))
    return final_cfg


def finish_report(output: Path):
    directory = output / "training"
    model, _, payload = load_checkpoint(directory / "model.pt")
    last = payload["history"][-1]
    test = json.loads((directory / "test_metrics.json").read_text())
    report = [f"# 优化轮数后的 {model.config.num_transformer_blocks}-block 最终结果", "", "完整训练及最终 test 评估已完成。", "",
        table(["数据划分", "MSE / scalar", "Accuracy", "Top 5"], [
            ["Train", f"{last['train_embedding_mse_per_scalar']:.8g}", f"{100*last['train_next_token_accuracy']:.4f}%", f"{100*last['train_top5_accuracy']:.4f}%"],
            ["Validation", f"{last['validation_embedding_mse_per_scalar']:.8g}", f"{100*last['validation_next_token_accuracy']:.4f}%", f"{100*last['validation_top5_accuracy']:.4f}%"],
            ["Test", f"{test['embedding_mse_per_scalar']:.8g}", f"{100*test['next_token_accuracy']:.4f}%", f"{100*test['top5_accuracy']:.4f}%"]]), "",
        "test 只在本轮新训练结束后评估，但它曾被旧实验探索性验证使用，不能视为完全未接触测试。",
        "轮数来自旧固定前缀上的局部选择与插值，不能保证新前缀下最优；完整选择过程见 analysis_zh.md。", "",
        f"模型 `{directory / 'model.pt'}`；生成 `{directory / 'sample.txt'}`；日志 `{directory / 'train.log'}`。", ""]
    atomic_text(output / "final_report.md", "\n".join(report))
    atomic_text(output / "completed.json", json_record({"model": str(directory / "model.pt"),
                "completed_modules": len(model.layers), "test": test}))


def run(source: Path, output: Path, device: str, prepare_only: bool):
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(output):
        if (output / "completed.json").exists():
            log.info("workflow already complete: %s", output)
            return
        prepared = output / "prepared.json"
        if prepared.exists():
            state = json.loads(prepared.read_text())
            if state["source_experiment"] != str(source) or state["device"] != device or state["config_sha256"] != sha256(output / "training_config.yaml"):
                raise ValueError("prepared workflow identity differs")
            cfg = Config(**yaml.safe_load((output / "training_config.yaml").read_text()))
        else:
            cfg = prepare(source, output, device)
        if prepare_only:
            return
        manifest = json.loads((output / "split_manifest.json").read_text())
        current_data = load_data(cfg, Path("data"))
        if (current_data.fingerprint != manifest["dataset_sha256"]
            or current_data.split_fingerprint != manifest["split_fingerprint"]):
            raise ValueError("training data or split differs from selection")
        del current_data
        original_path = Path(json.loads((source / "experiment_metadata.json").read_text())["source_checkpoint"])
        if sha256(original_path) != json.loads(prepared.read_text())["source_sha256"]:
            raise ValueError("original source changed after selection")
        training = output / "training"
        training.mkdir(exist_ok=True)
        if not (training / "model.pt").exists() or not (training / "test_metrics.json").exists():
            checkpoint = training / "checkpoint.pt"
            file_handler = logging.FileHandler(training / "train.log")
            file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            logging.getLogger().addHandler(file_handler)
            try:
                train(cfg, training, Path("data"), resume=checkpoint if checkpoint.exists() else None)
            finally:
                logging.getLogger().removeHandler(file_handler)
                file_handler.close()
        finish_report(output)
        log.info("OPTIMIZED TRAINING COMPLETE %s", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-experiment", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--background", action="store_true")
    args = parser.parse_args()
    source, output = args.source_experiment.resolve(), args.output_dir.resolve()
    if output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("workflow output must be independent of the source experiment")
    output.mkdir(parents=True, exist_ok=True)
    # Print paths before any fitting, as required by this repository's experiment workflow.
    print(f"Workflow log: {output / 'workflow.log'}\nTraining log: {output / 'training/train.log'}", flush=True)
    if args.background:
        try:
            with run_lock(output):
                pass
        except RuntimeError:
            print(f"Workflow already running; log: {output / 'workflow.log'}", flush=True)
            return
        environment = os.environ.copy()
        environment.setdefault("MPLCONFIGDIR", str(output / ".matplotlib"))
        command = [sys.executable, "-u", "-m", "experiments.optimized_training", "--source-experiment", str(source),
                   "--output-dir", str(output), "--device", args.device]
        if args.prepare_only:
            command.append("--prepare-only")
        with (output / "launcher.log").open("ab", buffering=0) as stream:
            job = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                   env=environment, cwd=Path(__file__).resolve().parents[1], start_new_session=True)
        atomic_text(output / "job.json", json_record({"pid": job.pid, "command": command}))
        print(f"Background PID: {job.pid}", flush=True)
        return
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(output / "workflow.log")])
    try:
        run(source, output, args.device, args.prepare_only)
        (output / "failed.json").unlink(missing_ok=True)
    except Exception:
        log.exception("workflow failed; restart with the same command to resume")
        atomic_text(output / "failed.json", json_record({"log": str(output / "workflow.log")}))
        raise


if __name__ == "__main__":
    main()
