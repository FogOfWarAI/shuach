# Shuach 本机运行指南

本指南面向在源码目录开展本地开发或 macOS 本地完整实验的用户。请在仓库根目录创建虚拟环境后再运行以下命令。

## 安装与环境自检

`requirements-local-lock.txt` 记录了历史实验所使用的依赖版本。如需运行完整测试集，先安装开发与可选扩展依赖：

```bash
python -m venv .venv
.venv/bin/python -m pip install -e '.[tabular,rating,dev]'
.venv/bin/python -m gamematch --version
.venv/bin/python scripts/run_local.py doctor
.venv/bin/python scripts/run_local.py --python -m unittest discover -s tests -v
```

- **`doctor` 输出说明**：自动检测 LightGBM、TrueSkill 和 OpenSkill 是否可正常导入并报告版本号；`not_installed` 表示尚未安装，`import_error` 会附带具体的加载失败原因。
- **macOS 上的 LightGBM 与 OpenMP**：本地运行 LightGBM 需要 LLVM OpenMP（macOS 上对应 `libomp`）。当已安装 PyTorch 且包含 `libomp` 时，`scripts/run_local.py` 会仅为子进程添加该动态库搜索路径；若使用旧版 PyTorch 或未附带该库，请参照 LightGBM 官方说明自行安装兼容的 OpenMP。通过 `.whl` 安装后，可直接运行 `gamematch doctor` 自检。

## 运行完整本地实验

在项目根目录执行以下命令，并为每次新实验指定独立的输出目录。训练任务需要安装 `neural` 附加依赖：

```bash
.venv/bin/python -m pip install -e '.[neural,tabular,rating]'
.venv/bin/python scripts/run_local.py benchmark --config benchmarks/local-pilot.json --output runs/my-pilot
.venv/bin/python scripts/run_local.py benchmark --config benchmarks/local-full-heroes.json --output runs/my-heroes
.venv/bin/python -m gamematch rating-benchmark --config benchmarks/local-overwatch-ratings.json --output runs/my-ratings
.venv/bin/python -m gamematch history-benchmark --config benchmarks/local-overwatch-history.json --output runs/my-history
.venv/bin/python scripts/run_local.py asymmetric-benchmark --config benchmarks/local-asymmetric.json --output runs/my-asymmetric
.venv/bin/python -m gamematch decision-benchmark --config benchmarks/local-decisions.json --output runs/my-decisions
.venv/bin/python -m gamematch skill-benchmark --config benchmarks/local-skill.json --output runs/my-skill
```

**设备与数据准备说明：**
- **切换硬件设备**：完整本地配置按模型分别指定 CPU 或 Apple MPS（例如原始英雄主实验中 NeuralAC 使用 CPU，FM、MLP 和 Deep Sets 使用 MPS；后续针对 NeuralAC 的 MPS 优化并未替换原始记录）。若本机没有 MPS，请复制一份配置文件，同时修改 `training.device` 与 `model_training` 中的设备覆盖项，并指向新的输出目录。框架不会将失败的 GPU 作业静默回退为 CPU 结果。
- **未来评分轨道**：运行前须先执行 `gamematch fetch-data dota2-matches-v2 --data-root datasets` 和 `python scripts/prepare_dota_reference.py --data-root datasets`。如果研究工作区中已有准备好的数据，可通过 `--workspace` 指向该目录，并指定新的 `--output`。历史构建脚本保存在当时派生目录下的 `reference-builder.py` 中。
- **查看与下载公开数据**：运行 `python -m gamematch datasets` 查看可用清单，运行 `python -m gamematch fetch-data uci-dota2 --data-root datasets` 下载并校验哈希。各数据集保留各自许可，下载过程不会执行作者仓库代码。

## 各实验轨道的协议与边界

- **英雄阵容轨道**：仅使用两队英雄 ID，不支持玩家纵向评级。词表仅在训练集拟合；队内置换与左右阵营互换共享同一划分组。NeuralAC 数据约按 80/10/10 划分；UCI 保留官方测试集并清除训练／验证集中的重叠组，`pilot` 协议不读取官方测试集。
- **Overwatch 在线评级与历史轨道**：按时间约 70/15/15 划分，仅当 `time + duration + delay < current_time` 时才允许赛果进入后续特征或评级更新。原始时间戳含义存在显式假设，配套提供了延迟 24 小时的敏感性对照。校准器仅在验证集拟合；测试阶段网络与校准器权重冻结，但先前已完成的测试比赛可按时序更新玩家历史。
- **OwO / DAWN 适配边界**：仅使用公开赛果、模式与历史，不包含工业环境中的 KDA、经济、角色和组排信息。当前实验采用无位置槽位的 6v6、三分类（负／平／胜）及较小网络规模，属于架构与数据适配。
- **DBD 非对称轨道**：保留 0–4 击杀的五类分布，仅使用地图、捕食者角色与该玩家已完成的历史记录。由于缺少四名逃生者的身份，当前任务不是完整的 1v4 重组队实验。
- **合成决策轨道**：由独立隐藏机制评估尚未发生的新分队，真实概率不会暴露给预测模型或分队评分器；该实验提供的是合成干预证据，而非真人线上效果证明。
- **未来观测评级轨道**：使用本场完成后的 12 个三分钟快照，预测再经过 5 场已观测对局后的 OpenSkill 状态。该目标并非游戏真实 MMR 或客观技能，且样本仅覆盖存在后续观测的回访玩家；训练与验证边界已按目标可用时间清除时间泄漏。

## 输出产物、续跑与报告

- **运行记录与序列化安全**：每次运行都会保存 manifest、配置、源码快照、数据来源及精确划分；每个模型保存最佳检查点、训练日志、校准参数、逐例概率与汇总指标。神经网络权重使用 `.pt`，表格模型与校准器使用 `.joblib`——请仅加载自己生成或明确信任的序列化文件。
- **断点续跑与代码隔离**：当前版本要求源码、配置、数据和运行环境指纹完全一致，才会复用已完成模型；未完成模型会从头重训，暂不支持从中断 epoch 恢复优化器状态。凡指纹发生变化，均须使用新输出目录。如果需要在长耗时训练期间继续开发，可将启动时的源码冻结复制到独立目录（如 `.cache/frozen-*`）并通过 `PYTHONPATH` 运行。
- **生成独立摘要报告**：执行 `.venv/bin/python -m gamematch report runs/my-heroes` 可为任意正式轨道生成汇总报告，默认输出至 `runs/my-heroes/report/` 且不改动原始结果（也可用 `--output reports/my-heroes` 指定其他位置）。缺少已声明种子的组合会明确标记为 `pending`。
- **耗时口径**：记录的训练时间包含验证与数据传输开销；并发运行时的墙钟时间不宜作为独占硬件的速度基准。

## 约束分队接口

- `gamematch.matching.constraints.constrained_assignments` 支持不等人数两队、不可拆分组排（party）、角色槽位与允许角色集合。仅在明确声明 `exchangeable_sides=True` 时才会去除左右镜像，且不等人数两队不允许声明可交换。穷举搜索适用于小型大厅，完整角色排列数可能随人数迅速膨胀。
- 运行 `.venv/bin/python examples/asymmetric_assignment.py --target-eliminations 2` 可体验 1v4 五类结果目标与组排约束示例；该脚本基于显式合成的角色能力，并非 DBD 重组队实验。

外部数据集各自遵循原始来源许可；软件发行包不包含原始对局记录、论文 PDF 或第三方项目缓存。
