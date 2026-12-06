# Shuach · 耍起

**面向多人竞技游戏的匹配学习与分队实验框架。**

[文档首页](https://fogofwarai.github.io/shuach/) · [查询 Python API](https://fogofwarai.github.io/shuach/reference/) · [中文入门](docs/start-zh.md) · [中文 API 指南](docs/api-zh.md) · [文献方法 API](docs/survey-api.md) · [命令行参考](docs/cli.md) · [English](README.md)

Shuach（源自原项目 GameMatch，Python 导入名与命令行入口仍为 `gamematch`，当前开发版为 **0.1.0rc5.dev3**）是一个面向多人游戏的 Python 研究库：

- **约束分队搜索**：给定一个待匹配大厅，在满足固定组排和角色槽位要求的前提下，找出实力最接近的分队方案。
- **赛果预测与玩家评级**：给定历史对局，训练模型估计新阵容的胜率，或按严格时间顺序逐场更新玩家评级。
- **单挑与队列仿真**：支持在真实对局上对比 Elo 与 Glicko-1，按策略选择对手，或在固定/放宽分差规则下仿真队列等待与超时。

## 框架概览

第一次接入自有对局数据时，可以先跟随 [从阵容到评估](docs/pipeline-zh.md) 跑通一个完整示例，再按需替换输入、特征和任务。

```mermaid
flowchart TB
    subgraph task["任务选择"]
        taskStep["选择实验协议与预测目标"]
    end
    subgraph data["数据处理"]
        dataStep["读取对局 · 划分训练集与测试集"]
    end
    subgraph features["特征输入"]
        featuresStep["映射字段 · 应用时间与掩码规则"]
    end
    subgraph model["模型训练"]
        modelStep["选择兼容模型 · 训练与预测"]
    end
    subgraph evaluation["评估"]
        prediction["预测质量<br/>测试集损失与校准"]
        assignment["分队质量<br/>候选分队搜索与决策遗憾"]
    end
    taskStep --> modelStep
    dataStep --> featuresStep --> modelStep
    modelStep --> prediction
    modelStep --> assignment
    style task fill:#f5f3ff,stroke:#7755aa,color:#182538,stroke-width:2px
    style data fill:#eff6ff,stroke:#4676a8,color:#182538,stroke-width:2px
    style features fill:#ecfdf5,stroke:#408269,color:#182538,stroke-width:2px
    style model fill:#fff7ed,stroke:#ac7033,color:#182538,stroke-width:2px
    style evaluation fill:#f1f5f9,stroke:#52647b,color:#182538,stroke-width:2px
    classDef content fill:#ffffff,stroke:#788697,color:#182538
    class taskStep,dataStep,featuresStep,modelStep,prediction,assignment content
```

基准配置文件指定当前实验协议下的数据集与模型，评估指标则由协议统一决定。使用声明式特征模型时，通过 profile 选择特征与目标；接入自有数据时，只需将原始字段映射到声明的输入格式。

## 快速上手

在包含 `pyproject.toml` 的仓库根目录使用 Python 3.10+ 创建虚拟环境。以下基础示例无需 PyTorch，也无需下载外部数据，直接在 CPU 上运行：

```bash
python -m venv .venv
# 激活环境：
#   macOS / Linux:      source .venv/bin/activate
#   Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -e .
gamematch --version
python examples/constrained_assignment.py
gamematch feature-schema --profile overwatch-history
gamematch lobby-approx --players 20 --time-budget 1
```

运行训练和评估基准时，需要额外安装神经网络依赖（PyTorch 位于 `neural` 附加依赖中）：

```bash
python -m pip install -e '.[neural]'
gamematch decision-benchmark --config examples/synthetic-smoke.json --output runs/example
gamematch report runs/example
```

如何确认运行正常：
- `gamematch --version` 应输出 `gamematch 0.1.0rc5.dev3`。
- `examples/constrained_assignment.py` 会打印左右两队以及各槽位分配到的角色。
- 打开 `runs/example/report/report.md` 查看两个模型的预测结果与分队表现；同目录下的 `summary.json` 应显示 2 个已完成模型任务和 18 条决策结果。

如果想用真实公开数据体验完整流程，可以先用 `--dry-run` 校验配置，再下载 UCI 数据集并运行训练：

```bash
gamematch outcome-benchmark --config examples/uci-smoke.json --dry-run
gamematch fetch-data uci-dota2 --data-root datasets
gamematch benchmark --config examples/uci-smoke.json --output runs/uci-example
```

以上示例默认使用 CPU；完整本机配置另含 Apple MPS 设备选项，macOS 下 LightGBM 的 OpenMP 配置方式请见 [本机运行指南](docs/quickstart.md)。数据下载器不会执行作者仓库代码；原始数据遵循各自许可，不包含在软件发行包内。

## 选择数据与模型

根据手头的数据类型选择合适的方法：

- **两队各 5 个英雄 ID**：可用 `signed_hero` 估计单个英雄对胜率的加性贡献，或用 `set_transformer` 建模队内英雄交互。详见 [新增模型的训练与预测示例](docs/model-additions.md)。
- **稳定的玩家 ID 与赛果反馈时间**：可逐场回放 Elo、TrueSkill 或 OpenSkill 评级，或使用历史序列模型预测胜负。
- **单挑对局、对手选择与队列放行**：包含 Elo 与 Glicko-1 评级对比、基于近期战绩的对手选择、队列放行仿真，以及独立的次日参与度预测（基于当天活跃账号的历史，预测次日是否再次出现在同一档案中）。详见 [单挑与队列实验](benchmarks/duels/README.md) 与 [赛果模型指南](docs/outcome-models.md)。

命令行工具 `gamematch models` 列出赛果与未来评分预测的 33 个基础模型／基线 ID 及 4 个 NeuralAC 变体；`gamematch check-models` 可在不加载数据的前提下校验当前数据字段是否兼容所选模型。

| 模块 | 当前范围 |
| --- | --- |
| 数据 | UCI Dota2、NeuralAC Dota2018／LoL、Overwatch、DBD 两套数据、Dota2 Matches v2 |
| 预测 | 带符号英雄效应模型、Logistic、LightGBM、FM、MLP、Deep Sets、Set Transformer、NeuralAC、序数模型与序列网络 |
| 评级 | Elo、TrueSkill，以及 OpenSkill 的 Plackett–Luce、Bradley–Terry 与 Thurstone–Mosteller |
| 论文模型适配 | OwO／DAWN 用于玩家历史赛果预测，MMR-Net 用于未来观测评级；明确区分工业特征与公开数据任务边界 |
| 决策 | 不等人数两队、不可拆分组排、角色槽位、显式目标函数、流式精确搜索与局部近似搜索 |
| 评估 | 概率适当评分、校准误差、回归误差、配对不确定性区间，以及独立合成机制下的求解差距与决策遗憾 |
| 复核 | 指标独立重算、划分与时间边界核查、检查点重载、源码与数据身份校验 |
| 调参 | 冻结候选空间、验证集选参、双种子复核、五种子重训，以及 OwO／DAWN 专项搜索 |

> **边界提示**：英雄 ID 与玩家 ID、历史对局预测与新组队效果、观测评分代理与游戏真实 MMR，各自对应不同的数据要求与可解释范围。这些边界直接体现在接口与实验协议中；公开数据上的架构适配不等同于 CUPID、CHAMP 或 QuickSkill 的工业原结果复现。

## 各任务输入与预测目标

| 任务 | 实际输入特征 | 预测目标 |
| --- | --- | --- |
| 英雄阵容赛果（UCI Dota2、Dota2018、LoL） | 两队各 5 个英雄 ID（转为两侧计数向量或英雄嵌入） | 左队获胜概率（标签为 0/1） |
| 玩家在线评级（Overwatch） | 两队各 6 名玩家的当前评级状态（仅由已反馈赛果更新） | 左队负／平／胜三类概率 |
| 玩家历史赛果（Overwatch） | 每人最近 10 场已完成对局的 5 维序列特征、13 维静态汇总、有效掩码及当前模式 | 左队负／平／胜三类概率 |
| 丰富历史赛果（Overwatch，可选） | 每人最近 10 场已完成对局的 8 维序列特征与 46 维静态汇总（含反馈后可用的评级、表现残差与共同参赛记录） | 左队负／平／胜三类概率 |
| 个人表现历史（LoL leagueData，可选） | 每人最近 10 场已完成对局的 25 维序列特征与 6 维静态汇总（对照组仅保留 3 个赛果／时间字段） | team 100 获胜概率（标签为 0/1） |
| 非对称赛果（DBD 2022/2023） | 地图、捕食者角色，以及该玩家此前的击杀数、频率、场数与反馈间隔等 9 个数值特征 | 消灭人数 0–4 的五类概率及期望人数 |
| 未来观测评级（Dota2 Matches v2） | 本场结束后可见的 12 个时间步 × 6 维特征、掩码、当前 OpenSkill 状态与两队英雄 | 再完成 5 场已观测对局后的 OpenSkill 均值 |
| 合成赛果学习 | 两队各 5 个生成的参与者 ID | 左队获胜概率（训练标签由隐藏机制采样） |
| 合成组队优化 | 候选大厅中的 10 名参与者、组队约束与已训练预测器 | 使预测胜率最接近 0.5 的分队方案（由独立隐藏机制评估决策遗憾） |

说明：
- Overwatch 深度模型仅用玩家 ID 检索历史，不训练玩家 ID 嵌入。
- DBD 公开数据缺少四名被追捕者的身份信息，因此当前任务定位为赛果预测而非完整 1v4 重组队。
- 未来评级任务使用本场完整快照，属于**赛后预测**，其目标为算法重建的 OpenSkill 状态，而非游戏内真实 MMR。
- 完整字段定义、张量形状、可用时间规则与标签变换见 [数据契约](docs/data-contracts.md#task-inputs-and-prediction-targets)。

## 文献覆盖与复现记录

Shuach 梳理了 224 篇匹配研究与工业资料，并附带可复跑的实验脚本和逐篇核查清单：

- [覆盖情况与待补方法](docs/literature-coverage.md) · [逐篇文献清单（CSV）](docs/literature-coverage.csv)
- [实验结果与复现命令](benchmarks/literature/README.md)
- [70 条方法与实验复核（CSV）](docs/literature-reproduction.csv) · [58 条后续复核（CSV）](docs/literature-followup.csv) · [方法迁移与对照（CSV）](docs/literature-transfers.csv)

## 文档索引与本地开发

- **新手与 API 文档**：[文档目录](docs/README.md) · [Python API (English)](docs/api.md) · [文档写作指南](docs/writing-guide.md)
- **专题指南**：[丰富历史指南](docs/richer-history.md) · [调参协议](docs/hyperparameter-search.md) · [与其他软件的关系](docs/related-software.md) · [构建与验证发布包](docs/release-readiness.md)
- **项目规范**：[贡献指南](CONTRIBUTING.md) · [协作规范](CODE_OF_CONDUCT.md) · [安全问题反馈](SECURITY.md) · [更新记录](CHANGELOG.md) · [第三方说明](THIRD_PARTY.md)

运行开发测试与代码检查前，请先安装开发依赖：

```bash
python -m pip install -e '.[neural,tabular,rating,dev]'
python -m coverage run --source=gamematch -m unittest discover -s tests
python -m coverage report
ruff check src tests scripts examples
```

安装包验证步骤见 [构建与验证发布包](docs/release-readiness.md)。本项目源代码采用 [Apache-2.0](LICENSE) 许可，外部数据集与依赖各自保留原有许可。

## 项目署名

欢迎使用方在产品或论文致谢中注明“Shuach / Fog of War AI”（自愿致谢）。正式的再分发义务请参阅 [Apache-2.0](LICENSE) 与 [项目声明](NOTICE)。
