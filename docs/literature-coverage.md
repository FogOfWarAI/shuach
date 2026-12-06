# Shuach 文献覆盖与实验进展

综述原始目录共收录 **224 条文献与资料**，初始材料构成为：173 条附 PDF、19 条附 HTML、32 条仅含题录（后续补充检索到的作者代码、数据或正文均另记于 `supplementary_primary_source` 字段）。

[逐条覆盖总表（CSV）](literature-coverage.csv) 按原始目录顺序编号，保留了题名、年份、来源、原始材料位置以及逐条判定结论，每条均附可核查链接。说明：
- 原始材料路径相对于综述目录 `02-Survey/literature-library/`；
- 实现代码与实验结果路径相对于 Shuach 仓库根目录，多条路径之间以 `|` 分隔。

## 2026-12-06 第二轮复核与迁移对照

### 同条件离线对比

英雄阵容主表使用三个数据集、同一切分与五个种子；Overwatch 主表将 PIE 与三种评级放在相同事件流、平局及反馈规则下比较。排除 #191、仅引述 #53 后，适配表中纳入离线比较的 62 条均有实验。原始协议的受阻状态另见下表。[同条件主表与协议](../benchmarks/matched/README.md)

### 70 条文献的复核结果

本轮对首轮尚未完成的 58 条记录逐一复核后，70 条文献中有 69 条纳入实验，**20 条按原协议完成列明实验、44 条部分复现、5 条原实验受阻**。#53 CEMOP 仅作论文引述。其中“按原协议完成”的计数单位是逐篇表中具名的实验、表或图，原研究尚未核实的部分仍在每行的 `remaining` 列中如实注明。[58 条本轮增量（CSV）](literature-followup.csv) · [70 条最新状态（CSV）](literature-reproduction.csv)

| 本轮开始前状态 | 按原协议完成具名实验 | 部分复现 | 原实验仍受阻 | 仅引述 |
| --- | ---: | ---: | ---: | ---: |
| 此前部分复现（49） | 8 | 41 | 0 | 0 |
| 此前受阻（9） | 0 | 3 | 5 | 1 |

- **本轮新增 8 条原协议完成记录**：#2、#21、#31、#63、#101、#112、#179、#216。
- **3 条由受阻转为部分复现**：#40 PIE 已按正文实现，并在围棋和 Halo 2 上评估；#69 已可验证混合整数求解组件；#140 已找到按论文方式采集的第三方排位数据（注意：#140 的全季胜率可能包含目标比赛，其指标须按回顾性分类理解）。详见 [本轮复核明细](literature-followup.csv)。

### 相邻方法与受阻条目的迁移对照

本轮同时逐条筛查了目录中的 55 条相邻研究，并复查了原先受阻的 9 条记录。其中 **54 条相邻工作与 8 条原先受阻工作**（共覆盖 62 条文献记录；共享输入和任务的文献可对应同一实验）均已建立带基线对照的适配实验：
- **#53** 仅引述。**#191** 因缺少同一批玩家的录像、访谈逐字稿和独立编码，已从离线实验范围排除。
- 部分实验采用了受控替代输入——例如 #11 使用合成截图，#13、#74 使用受控身份替换，#58、#163、#172 使用可控模拟搭档或动作——真实参与者的行为仍需独立验证。

每条记录的原任务、迁移预测目标、基线、指标文件与解释边界见 [64 条迁移对照与缺项（CSV）](literature-transfers.csv)。下表摘录几项代表性的可核验比较：

| 代表性比较 | 实测结果与文件链接 |
| --- | --- |
| **Mario 原关卡与能力匹配** | 在上述 70 条之外，#3 的作者验证代码得到原关 12/15、改关 63/85、片段 71/85 可达；Shuach 在同一 85 个改关上将最大横向跳距由 4 格减至 2 格后，可达数从 63 降至 19。[作者存档](https://zenodo.org/records/20844868) · [两套协议结果](../benchmarks/reproduction/followup/profiles/mario-levels.json) |
| **原作者模型与数据回放** | HaloFit 完整包中的 Slayer 与 CTF 分别保留 2,310 与 1,805 场；使用原论文权重在前向留出集上的胜负准确率分别为 60.55% 与 62.59%。[数据回放](../benchmarks/reproduction/followup/profiles/halo-behaviour.json) |
| **条件着法预测 → 棋力分档** | Maia-2 原模型在 2,116 个局面上下一着首选命中率为 52.79%；在同一批棋局中，Shuach 隐去两位选手的实际等级，仅凭四着棋推断棋力分档的 AUC 为 0.803。[两项任务及基线](../benchmarks/reproduction/followup/profiles/move-likelihood.json) |
| **英雄推荐 → 阵容补全** | 给定最终阵容中的其余 9 个槽位，在 14,736 个隐藏槽位上，位置频率基线与同队共选规则的 Top-5 命中率分别为 36.28% 和 41.01%。[同一样本对照](../benchmarks/reproduction/followup/profiles/masked-draft.json) |
| **地图视频 → 坐标序列** | 使用 LoL 公开回放中每分钟 10 名玩家的坐标替代小地图视频；在两个独立赛区第 15 分钟节点上，仅用资源差的对数损失为 0.4587，加入坐标后为 0.4604（缺少原视频、视野遮挡与 VALORANT 回合标签）。[按时点评估](../benchmarks/reproduction/followup/profiles/spatial-slices.json) |
| **人格配对 → 再次同队预测** | 在 83,588 个留出搭档日上，风格差相对搭档频率基线的损失差为 −0.00011，按日期分块的 95% 区间为 [−0.00043, 0.00021]（该指标衡量的是职业赛场上的搭档复现）。[搭档日结果](../benchmarks/reproduction/followup/profiles/transfer.json) |

### 仍受阻的 5 条原实验

在复核表中按 `outcome=blocked` 即可筛选出全部 5 条受阻条目（对应的 Shuach 适配对照均仍可运行）：
- **#9**：缺原匿名队列与优化参数；
- **#70**：缺 PDUMP 完整模型与原评估案例；
- **#118**：缺原始逐人快照与后期技能标签；
- **#177**：缺可联结的两情境问卷数据；
- **#199**：缺作者启发式细节及真实机房成本、容量与延迟。

详见 [逐篇核查（CSV）](literature-followup.csv) 与 [复跑入口](../benchmarks/reproduction/README.md)。

## 2026-12-06 首轮复核存档

本节保留首轮复核的统计快照，覆盖上一版目录中的 21 条组件、47 条适配与 2 条待核方法。224 条总表保留原始分类，并通过 `reproduction_status` 列指向首轮结论。[首轮 70 条存档（GitHub）](https://github.com/FogOfWarAI/shuach/blob/e874bcc1ff7df17288be546702b486367773a3d0/docs/literature-reproduction.csv) · [实验入口](../benchmarks/reproduction/README.md)

状态定义：
- `original_protocol`：按原论文协议完成了该行列明的表、图或实验；数值差异及未覆盖部分列于 `remaining`。
- `partial`：已检验部分步骤，或使用了替代数据、标签或实验设置。
- `blocked`：现有公开材料尚不足以运行原实验；若已有适配代码，其路径保留在 224 条总表中。

| 原分类 | 按原协议完成列明实验 | 部分复现 | 原实验受阻 | 合计 |
| --- | ---: | ---: | ---: | ---: |
| 组件 | 3 | 16 | 2 | 21 |
| 适配 | 9 | 33 | 5 | 47 |
| 待核方法 | 0 | 0 | 2 | 2 |
| 合计 | 12 | 49 | 9 | 70 |

首轮完成的 12 条原协议记录为 #1、#15、#34、#37、#39、#47、#60、#77、#134、#157、#168、#224。各条的覆盖范围略有差异——例如 #39 完成了 PandaSkill 表 IV 的全部 10 组实验，而 #37 完成了 Elo-RCC 16 个游戏与容量组合中的 12 个完整预算组合。其余 49 条部分复现的具体数据、模型、对照组或算力缺口见 [首轮逐篇证据](https://github.com/FogOfWarAI/shuach/blob/e874bcc1ff7df17288be546702b486367773a3d0/docs/literature-reproduction.csv)。

| 首轮原实验受阻记录 | 具体缺口 |
| --- | --- |
| #9 等待时间约束下的匹配 | 四份匿名基准、原队列流量与分组，以及完整训练和优化参数。 |
| #40 PIE | 首轮仅取得摘要；后续已据全文实现并完成离线比较。 |
| #53 CEMOP | 已定位 SPIE 论文及卷目录，仍缺队友／对手效应形式、效应到胜率的映射及训练输入规范。 |
| #69 工业匹配优化 | 原训练图、约束超网络参数、工业目标标签与线上遥测。 |
| #70 PDUMP 位置分配 | 完整数学模型与论文评估案例。 |
| #118 早期技能预测 | 两种模式下的原始早期用户快照、后期技能标签、20 天采样与线上对照。 |
| #140 英雄熟练度预测 | 原 5,000 场天梯样本以及采集当时的英雄熟练度与赛季胜率。 |
| #177 ExerQuest 双人试验 | 五对搭档的逐人 TIPI、IMI 以及竞争与合作条件下的配对问卷分数。 |
| #199 数据中心分配 | 原三页完整协议、启发式细节，以及所评估数据中心的延迟与成本数据。 |

## 2026-12-05 覆盖基线

| 分类（`assessment`） | 记录数 | 判断口径 |
| --- | ---: | --- |
| `implemented` | 11 | 具备可执行的核心方法与实验（含调用作者或兼容实现的条目）；具体数据与复现范围见逐条说明。 |
| `adapted` | 47 | 已核对论文方法并在 Shuach 中实现，同时明确记录了数据视图、模型细节或求解协议的改动。 |
| `component` | 21 | 可执行代码覆盖原研究的局部步骤，缺失的输入、目标、推断或部署环节在记录中注明。 |
| `needs_verification` | 2 | 与技能、胜负或匹配直接相关，但公开证据或原始训练材料仍不足以确认实现细节。 |
| `unmapped` | 0 | 已识别具体贡献但尚无对应可运行组件的条目。 |
| `adjacent_method` | 55 | 方法相关但任务延伸至选秀推荐、关卡匹配、动作／聊天分析、网络或其他相邻系统，表中注明具体目标。 |
| `empirical_or_synthesis` | 62 | 实证分析、综述、理论比较或既有方法的评价协议；已有复算证据的条目亦附路径。 |
| `industry_evidence` | 26 | 工业规则、试验报告、产品或设计文档，用于核对真实场景与决策约束。 |

截至 2026-12-05，共有 80 条记录同时关联到实现代码与实验结果文件（按文献记录条数统计，包含同一方法的不同版本、同组评级器的多份评估及同一产品的不同规则说明）。此外，该轮回查明确了两项细节：
- **#215（Ghost Recon）**：原文基于遥测数据构造模拟满意度回答，当前缺失的是原游戏的逐人遥测；
- **#83（PUBG）**：已定位数据源，但仍缺原队伍技能标签。

最新逐篇表保留 PIE 的正文实现与评估范围，CEMOP 仅作相关工作引述。

## 补充实验

以下脚本均会从原始输入重新划分数据、训练模型并输出 JSON 报告，公共数据集实验均记录文件校验和。更多实验的评价指标、仿真细节与复跑命令请参阅各专题目录：[对局与时间切分](../benchmarks/duels/README.md) · [多人评级与队列索引](../benchmarks/additional_methods/README.md) · [分配与队列策略](../benchmarks/allocation_literature/README.md) · [职业联赛](../benchmarks/pandaskill/README.md) · [线上策略与网络模拟](../benchmarks/literature/README.md)

| 论文与实验项 | 数据规模与实测对比 |
| --- | --- |
| **#47 状态空间滤波** | 基于 2013 年 1 月 Lichess 3 分钟与 5 分钟两组对局，对比离散 HMM、三种子粒子滤波及训练集频率基线。在 2,758 与 3,396 盘冻结测试局上，HMM 对数损失分别为 0.781 与 0.814，优于频率基线的 0.800 与 0.825（实现覆盖在线滤波）。[结果](../benchmarks/duels/state-space.json) |
| **#63 运气与竞争深度** | 在同期分出胜负的 2,679 与 3,272 盘棋上，用四条链估计技能、运气与竞争深度并与 Elo 对比，输出含链诊断与按日分块配对区间。[结果](../benchmarks/duels/luck-depth.json) |
| **#88 MassNE** | 使用作者全部三种模拟地形数据，按无序阵容对划分训练／验证／测试集。共 10,217 场测试，平原、走廊、草丛的对数损失分别为 0.318、0.330、0.355，优于单位数量差线性模型的 0.413、0.448、0.429。[结果](../benchmarks/massne/results.json) · [作者数据](https://github.com/firepd/MassNE/tree/489435bd07036d586d9a85629650a71635124c95/data) |
| **#105 GCN-WP** | 利用各队历史比赛图对比图神经网络与普通网络：在 2,111 场 LPL 上训练，496 场 LCK 上调参，后一年 191 场 LCS 上检验跨联赛预测。[结果](../benchmarks/pandaskill/graph-win.json) |
| **#146 置信校准** | 基于真实前 15 分钟事件构造可用特征，在三个种子上对比不确定性预测、交叉熵训练与温度缩放；7,400 场测试中温度缩放取得更低校准误差。[结果](../benchmarks/pandaskill/minute-calibration.json) |
| **#201 技能分解** | 在 2024 年 7,401 场职业比赛上比较论文提出的七种选手、英雄及其交互假设：H1 与含全部交互的 H7 对数损失分别为 0.672 与 0.680。[结果](../benchmarks/pandaskill/decomposition.json) |
| **#209 偏好位置** | 根据每位选手此前 10–30 场的位置统计首选角色并按比赛日更新；2024 年 5,721 场测试中 99% 以上位置与历史偏好一致，就位人数模型与常数基线准确率均为 51.81%。[结果](../benchmarks/pandaskill/role-preferences.json) |

### 复跑补充实验

安装 Shuach 及对应实验依赖后，从仓库根目录运行以下命令（各脚本会自动校验输入文件）：
- `LICHESS`：指向 2013 年 1 月的 `PGN.zst` 文件（[Lichess 数据](https://database.lichess.org/)）；
- `PANDA`：指向含 `raw/` 子目录的数据目录（[PandaSkill 数据版本](https://github.com/PandaScore/PandaSkill/tree/41dc6423d95fdfc9e7f927018e7fbcf189555b5e/pandaskill/artifacts/data)）；
- `MASSNE`：指向包含作者原始 `plain`、`corrid`、`bush` 文件的目录。

```sh
python benchmarks/duels/state_space.py "$LICHESS" --output benchmarks/duels/state-space.json
python benchmarks/duels/luck_depth.py "$LICHESS" --output benchmarks/duels/luck-depth.json
python benchmarks/massne/replay.py "$MASSNE" --output benchmarks/massne/results.json
python benchmarks/pandaskill/graph_win.py "$PANDA" --output benchmarks/pandaskill/graph-win.json
python benchmarks/pandaskill/minute_calibration.py "$PANDA" --output benchmarks/pandaskill/minute-calibration.json
python benchmarks/pandaskill/decomposition.py "$PANDA" --output benchmarks/pandaskill/decomposition.json
python benchmarks/pandaskill/role_preferences.py "$PANDA" --output benchmarks/pandaskill/role-preferences.json
```
