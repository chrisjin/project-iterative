# Layerwise Residual Fitting Transformer

这个实验逐个拟合并冻结初始 MLP、因果 RoPE Attention 和每个 block 的 MLP。所有模块都针对同一批固定序列的当前 embedding 残差进行拟合。模块的输出投影由岭回归求解，WV 使用矩阵无关的 CG，QK 和 W1 使用解析 JVP/VJP 与带阻尼的 Gauss–Newton。最终通过固定 embedding 表的点积进行最近邻解码。

## 安装和验证

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q
```

macOS 14 上的 requirements 选择 PyTorch 2.14 或更早的兼容版本。CUDA 机器应先安装支持该 GPU 的 PyTorch CUDA wheel，再安装其余依赖。默认设备优先级为 CUDA、MPS、CPU。可用 `--device mps` 或 `--device cuda` 要求指定后端。Tiny Shakespeare 在首次训练时下载到 `data/`，也可以将语料预先放在 `data/tiny_shakespeare.txt`。

```sh
.venv/bin/python -m residual_transformer.train --device mps \
  --run-dir runs/smoke --context-length 16 --train-tokens 512 --val-tokens 128 \
  --hidden-dim 16 --num-heads 4 --mlp-dim 64 --cg-max-iter 8
```

## 后台训练

```sh
.venv/bin/python scripts/start_training.py runs/tiny-shakespeare \
  --config configs/tiny_shakespeare.yaml --device auto
tail -f runs/tiny-shakespeare/train.log
```

日志每次进入岭回归、CG、Gauss–Newton 或参数平衡时输出进度。CG 默认在第 1 步及每 5 步打印相对残差，结束时记录停止原因。线搜索输出接受或拒绝状态。每完成一个残差模块，打印 train/validation embedding MSE、next-token accuracy、validation top-5、alpha 和实际残差降低比例。

`metrics.jsonl` 保留每阶段结构化指标和各次 CG/GN 的诊断。Embedding MSE 是每 token 平均的平方距离，`*_embedding_mse_per_scalar` 再除以隐藏维度。日志中 accuracy 是百分数，JSONL 使用 0 到 1 的比例。内存指标包含进程峰值 RSS，CUDA 上还记录分配峰值，MPS 上记录阶段结束时的驱动分配量。

训练完成后，目录里包含 `model.pt`、`tokenizer.json`、`config.yaml`、`sample.txt` 及三张 PNG 曲线图。模型文件包含权重、词表、实验配置和指标历史，可独立加载。

```sh
.venv/bin/python -m residual_transformer.generate runs/tiny-shakespeare/model.pt \
  --prompt 'First Citizen:' --tokens 160
```

## 恢复训练

`checkpoint.pt` 在每个阶段成功后原子替换。中断时从最后提交的模块恢复，当前模块会重新计算。恢复时使用 checkpoint 的训练配置和语料指纹，可覆盖设备、micro-batch 大小与缓存设置。

```sh
.venv/bin/python scripts/start_training.py runs/tiny-shakespeare \
  --resume runs/tiny-shakespeare/checkpoint.pt --device mps
```

运行 `.venv/bin/python -m residual_transformer.train --help` 可查看超参数。默认隐藏状态缓存在 CPU，当前算子的中间结果缓存加速 CG。需要降低 GPU 内存时可加 `--no-cache-operators`，按 micro-batch 重算。MPS 上小型 Gram 系统和逐头薄 QR/SVD 在 CPU float64 上执行，日志会注明这些操作。验证集只用于评估。

使用 `--full-corpus` 可覆盖各自划分内的所有下一字符目标。窗口之间共享一个输入字符来保留边界预测，最后的短窗口单独计算。每个划分的第一个字符没有前文。默认的抽样模式仍可用于 smoke test。

```sh
.venv/bin/python scripts/start_training.py runs/full-corpus-3-blocks \
  --config configs/tiny_shakespeare.yaml --full-corpus --micro-batch-size 64 --state-cache device --device mps
# 3-block 模型保存后续训。
.venv/bin/python scripts/start_training.py runs/full-corpus-30-blocks \
  --resume runs/full-corpus-3-blocks/checkpoint.pt --num-transformer-blocks 30
```

训练残差的单调性由模块接受规则保证。衡量泛化时应看验证集的字符预测准确率和 embedding MSE，并在生成样本中观察贪心解码是否落入重复模式。

## 逐层残差的深度实验

全量 30-block 实验完成后，可从同一个 checkpoint 依次续训到 60、120、240 个 block。此实验沿用既有求解器。验证方向和步长只通过冻结模型的前向回放测量。

```sh
.venv/bin/python scripts/run_depth_study.py runs/full-corpus-depth-scaling --device mps --background
tail -f runs/full-corpus-depth-scaling/study.log
```

各里程碑目录包含训练和分析日志、模型、逐模块方向诊断、`fits.json` 和 `depth_scaling.png`。L30 使用原模型及已测方向。若后台进程中断，可用相同命令从已有 checkpoint 继续。L30 的原始模型和方向数据分别位于 `runs/full-corpus-30-blocks/model.pt` 和 `residual_alignment.csv`。

方向拟合按 block 编号分别处理 Attention、MLP 和两个数据划分，在 `[10,L]` 为主、`[5,L]` 和 `[max(10,L/2),L]` 为敏感性区间，使用正余弦在对数空间拟合指数 p。报告保留非正与不可测方向的数量。MSE 使用每个完整 block 后的每 token 误差来拟合非负下限和衰减指数。各区间的下限是经验外推，记录拟合误差和触及约束边界的情况。

## 固定深度的局部求解器收敛实验

从原始 30-block checkpoint 回放冻结前缀，分别重新拟合 B03、B15、B30 的 Attention 和 MLP。初始化使用原来的逐模块种子，数据、宽度、CG、岭正则化、GN 和平衡操作保持原样。每个模块从第 0 轮连续计算到第 50 轮，唯一实验变量是交替求解轮数。输入隐藏状态和目标残差始终固定，MLP 前缀始终使用原始 Attention。原实现的 damping 在每次 GN 调用时重置，重试时乘 10；实验保留此规则。

```sh
.venv/bin/python scripts/start_local_convergence.py runs/local-solver-convergence/experiment-01 \
  --checkpoint runs/full-corpus-30-blocks/model.pt --device mps \
  --max-alternating-iterations 50
tail -f runs/local-solver-convergence/experiment-01/experiment.log
```

当前已有训练可以继续运行，两个进程并行使用 MPS 时会降低速度。新实验只读原 checkpoint，结果写入独立目录。也可以直接运行 `-m experiments.local_solver_convergence --output-dir <新目录>`；默认设备为 CPU，严格比较原始 MPS 结果时应显式指定 `--device mps`。可用 `--blocks`、`--modules` 选择子集。

中断后用相同参数加 `--resume`。每轮原子保存未吸收 alpha 的参数、GN 状态策略、随机数状态、原 checkpoint 和数据标识；第 2、5、10、20、50 轮另存。恢复时检查数据和前缀指纹、配置、设备及 PyTorch 版本，然后从最后完整提交的一轮继续。

```sh
.venv/bin/python scripts/start_local_convergence.py runs/local-solver-convergence/experiment-01 \
  --checkpoint runs/full-corpus-30-blocks/model.pt --device mps \
  --max-alternating-iterations 50 --resume
.venv/bin/python -m experiments.analyze_local_convergence runs/local-solver-convergence/experiment-01
```

每个模块保存 `metrics.csv`、`solver_diagnostics.jsonl`、原始参数回放核对和第 2 轮对比。每个模块完成后重建 `summary.md`、`summary.csv` 和 `combined_plots/*.png` 中的八类图表，另外提供相对第 2 轮的 MSE 差值图。运行中的缺失轮次显示为 `—`。诊断包括全量 cosine、训练决定的临时 alpha、实际残差消除、MSE、accuracy、正则化目标、阶段收益、解析驻点梯度、真实 CG 方程残差和平衡前后的函数误差。零输出的未定义指标留空，验证集 rho 保留负值。MSE 按元素平均，同时提供每 token 平方距离。

所有 alpha 都仅用于候选评估，绝不吸收到继续求解的权重或写回原模型。求解、评估和额外诊断分别计时；并行运行时的墙钟时间包含设备争用，不应当作独占设备基准。第二轮与原结果的差异单独保存，不能将数值不一致声称为严格复现。

## 根据局部结果设置 30-block 求解轮数

局部实验完整结束后，以下工作流检查六组的缓存、源文件和第 2 轮权重复现，生成中文分析及原始 2/5/10/20/50 轮对照，再只用原留出区的前半部分选择轮数。候选为五个关键轮次，另加入旧完整留出区 MSE 最好的轮次；缺少相应权重时从最近的原始局部 checkpoint 重放（目前支持 MLP 的非关键轮次）。候选验证 MSE 相差不超过 `1e-8` 时取较少轮数。

Attention 和 MLP 分别对 block 3、15、30 的选定轮数做分段线性插值；block 1–3 使用 block 3 值，四舍五入并限制到 1–50。初始 MLP 保持 2 轮。选择范围有限，尤其 50 轮仍改善时，不能声称已找到最佳计算预算。固定旧前缀上的选择迁移到重新训练模型也只是启发式估计。

```sh
.venv/bin/python -m experiments.optimized_training \
  --source-experiment runs/local-solver-convergence/experiment-01-20261224 \
  --output-dir runs/optimized-30-blocks-20261224 --device mps --prepare-only
.venv/bin/python -m experiments.optimized_training \
  --source-experiment runs/local-solver-convergence/experiment-01-20261224 \
  --output-dir runs/optimized-30-blocks-20261224 --device mps --background
```

工作流在开始拟合前打印日志路径。中间过程仅写入 `workflow.log`、`selection/validation_scores.csv` 和 `training/train.log`，无需持续监控。没有 `--prepare-only` 时，工作流会自动开始新模型训练、最终测试、生成和图表；重复同一命令从新训练的 checkpoint 恢复，已在运行时不会重复启动。原模型和原实验文件保持只读。

新模型从同一种子初始化，训练遍历前 90% 的全部语料，随后 5% 用于 validation，最后 5% 用于 test。`test_fraction: 0.05` 开启此模式，默认 `0` 保持原来的 90/10 行为。test 不进入求解器或每模块评估，全部模块完成后才计算 `test_metrics.json`。分割独立构造窗口，不跨分割预测，tokenizer 只在 train 上拟合。需要明确：最后 5% 曾被旧局部实验探索性验证使用，因此新 test 不是完全未接触的独立测试集。

逐模块调度由配置 `module_iterations` 指定，例如 `block_1_attention: 50`；缺省的模块使用 `alternating_iterations`。`save_module_checkpoints: true` 将各已提交模块保存在 `checkpoints/module_NNN.pt`。调度、数据划分配置和分割指纹写入 checkpoint；恢复时拒绝不匹配的调度或数据。输出目录另有 `iteration_schedule.csv/json/yaml`、`selected_modules.json`、`verification.json`、`split_manifest.json`、`analysis_zh.md`，全部训练和 test 完成后写入 `final_report.md`、`completed.json`。

## 固定 Block 10 前缀的 Attention 多随机初始化

实验二读取原 30-block 模型，冻结初始 MLP 和前 10 个完整 Block。每个种子从独立的 Attention 初始化开始，连续完成 50 轮求解。所有种子共享完整训练集的固定输入和残差。验证复用训练集决定的步长。MPS 上各候选依次执行。

```sh
.venv/bin/python -m experiments.fixed_prefix_multi_init --background
tail -f runs/fixed-prefix-multi-init/experiment-02-20261224/experiment.log
```

每轮保留未吸收 alpha 的种子权重和指标，可用同一命令加 `--resume` 从最后已保存的轮次继续。被拒绝的原始候选输出另外保存。日志和 CSV 路径在启动前打印，全部候选完成后自动生成中文报告、汇总和五张图。默认配置从原模型读取，实验目录的配置记录输入指纹及实际种子。小规模检查可另设 `--output-dir`，并使用 `--seed-count`、`--iterations` 和 `--max-windows`。

## Attention 局部求解退化诊断

实验三只读实验二的产物和原始模型。阶段 A 分析全部 20 条历史轨迹。阶段 C 在 MPS 上沿用实验二的 PyTorch inference mode，重建并验证固定前缀和六条基准轨迹。阶段 D 在复现检查通过后用相同初始权重依次运行其余三个 Ridge 组。每轮参数单独原子保存，四组完成后自动复评训练收益最高的 checkpoint，并输出中文报告和图表。

```sh
.venv/bin/python -m experiments.attention_degradation --background
.venv/bin/python -m experiments.attention_degradation --background --resume
```

默认输出为 `runs/attention-degradation-diagnosis/experiment-03-20261224/`，其中 `experiment.log`、各 CSV 和 `checkpoints/` 随实验更新。`--original-only` 只执行阶段 A，无需 MPS。`--smoke-windows 4 --output-dir <独立目录>` 在少数窗口上验证诊断和对照流程。`--stop-after <轮数>` 在保存指定数量的新回合后退出，可用相同配置加 `--resume` 验证恢复。

### 实验五 · 缩小残差更新步长

从实验四 C 组的 Block 15 MLP checkpoint 开始。A 复放实验四 C 组，随后在同一组 MPS 进程中按 D、B、C、E、F 的顺序逐模块求解。程序核对训练前参数、原训练和验证窗口，以及 Block 16 的两条原步长轨迹。原接受判断在训练集上完成，倍率只在提交时写入输出投影。

```sh
.venv/bin/python -m experiments.residual_shrinkage --background
.venv/bin/python -m experiments.residual_shrinkage --background --resume
```

启动时会打印所选目录和日志路径。用 `tail -f <输出目录>/experiment.log` 查看求解步骤，读取 `progress.json` 查看当前轮次和耗时预估。默认目录使用运行日期，已有同配置运行会复用。设置 `--output-dir` 可指定独立目录。每个完整交替轮次和模块提交均有原子 checkpoint，恢复命令沿用相同配置。模型可以用原生成命令加载。独立前向复核通过后自动导出 CSV、图表、`summary.json` 和 `analysis_zh.md`。

MPS 小窗口检查可用 `--smoke-windows 4 --output-dir <独立目录>`。附加 `--stop-after 5` 会在 D 的 Block 16 MLP 首轮持久化后退出，以相同配置去掉停止参数并加 `--resume` 可复核续跑。
