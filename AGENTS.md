# Agent 指南

本仓库是 Layerwise Residual Fitting Transformer 的 PyTorch 实验。安装、训练、恢复和推理命令见 [README.md](README.md)。默认实验配置见 [configs/tiny_shakespeare.yaml](configs/tiny_shakespeare.yaml)。

## 代码入口

- `residual_transformer/train.py` 负责逐模块训练、评估和 checkpoint。后台启动脚本为 `scripts/start_training.py`。
- `residual_transformer/model.py` 定义固定 embedding、因果 RoPE Attention 和残差 MLP。`fit.py` 负责模块交替求解与残差步长。
- `residual_transformer/solvers/` 实现岭回归、CG、Gauss–Newton、解析算子及参数平衡。`generate.py` 提供最近邻贪心解码。

## 实验约束

- 做多轮试验时，请把试验的中间数据写在文本文件里，在开始试验之前打印出文本的路径。做一个简单的smoke test 确保实验正常开始，然后不要一直监控实验过程。等实验结束后再分析试验数据。
- 保留固定 embedding 和逐模块拟合、冻结的训练方式。本实验使用 embedding 残差作为目标，禁止端到端反向传播、Adam 类优化器及可训练 LM head。局部算子的单测可以使用自动微分作为参照。
- 同一次实验的各模块和所有内部求解应遍历同一份固定训练集。按有效 token 总数归一化，让岭正则化不随 micro-batch 大小改变。验证集只用于评估。
- 保持因果遮罩和 batch 序列隔离。生产求解器使用矩阵无关算子，CG 期间固定线性化点。模块步长在完整训练集上计算，写入输出投影一次。提交模块前检查训练残差没有上升。
- 保持 CPU、MPS、CUDA 设备选择。MPS 需要 CPU 求解时，记录局部回退，并分开执行设备转换和精度转换。显式指定的加速设备若不可用，应明确报错。

## 验证与运行

- 修改代码后运行 `.venv/bin/python -m pytest -q`。改动求解器、训练循环或 checkpoint 时，再用 README 中的小配置验证完整训练、模型重载和生成。设备相关改动要在可用的对应设备上验证，并注明实测设备。
- 训练日志应能用 `tail -f` 跟踪，保留模块内的交替轮次、CG 残差和停止原因，以及各阶段的 train/validation 指标。保留逐模块 checkpoint 和完成后的 `model.pt`。
- `.venv/`、`data/` 和 `runs/` 是本地产物，不纳入 Git。启动新实验时使用独立的 run 目录，报告结果时注明实际配置和日志路径。


## 修改代码，运行试验流程
- 验证运行后把修改后的代码commit
- 如果是实验，只写基本的数学部分的unit test，直接跑实验，得到结果
