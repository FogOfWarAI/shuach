# Shuach 文献覆盖与实验

原综述目录有 224 条记录，包括 173 条附 PDF、19 条附 HTML、32 条仅有题录。覆盖表按目录原序编号，保留题名、年份、来源、原始材料位置及逐条判断。32 是原目录的材料状态，后续找到的作者代码、数据或正文另列在 `supplementary_primary_source`。每条链接到可核对的来源。原始材料位置相对于综述的 `02-Survey/literature-library/`。实现和实验路径相对于 Shuach 根目录，多条路径用 `|` 分隔。[逐条覆盖表](literature-coverage.csv)

## 2026-12-06 第二轮复核和迁移实验

对首轮尚未完成的 58 条逐一复核。70 条方法的当前结果为 **20 条按原协议完成了列明实验、43 条部分复现、7 条原实验受阻**。原协议的计数单位是逐篇表中具名的实验、表或图，每行的 `remaining` 仍列明原研究未核实的部分。[58 条本轮增量](literature-followup.csv) · [70 条当前状态](literature-reproduction.csv)

| 本轮开始时 | 按原协议完成具名实验 | 部分复现 | 原实验仍受阻 |
| --- | ---: | ---: | ---: |
| 此前部分复现（49） | 8 | 41 | 0 |
| 此前受阻（9） | 0 | 2 | 7 |

本轮新增原协议实验的记录为 #2、#21、#31、#63、#101、#112、#179、#216。此前受阻的 #69 已能验证混合整数求解组件，#140 找到按论文采集的第三方排位数据。#140 的全季胜率可能包含目标比赛，指标按回顾性分类理解。[原始数据、运行范围与各条缺项](literature-followup.csv)

逐条筛查目录中的 55 条相邻研究，并复查原先受阻的 9 条。54 条相邻工作和全部 9 条原先受阻工作已做有对照的适配。共享输入和任务的文献可以指向同一实验，因此 63 是覆盖的记录数。仅 #191 尚缺玩家录像、访谈逐字稿和独立编码，无法验证实际习得顺序。#11 使用合成截图，#13、#74 使用受控身份替换，#58、#163、#172 使用可控的模拟搭档或动作。真实参与者的行为仍需独立验证。每行分别给出原任务、迁移后要预测的结果、基线、指标文件和解释边界。[64 条迁移对照与缺项](literature-transfers.csv)

| 可核验的比较 | 实际结果 |
| --- | --- |
| Mario 原关卡与能力匹配 | 在上述 70 条之外，#3 的作者验证代码得到原关 12/15、改关 63/85、片段 71/85 可达。SHUACH 在同一 85 个改关上把最大横向跳距由四格减到两格，可达数从 63 降至 19。[作者存档](https://zenodo.org/records/20844868) · [两套协议的结果](../benchmarks/reproduction/followup/profiles/mario-levels.json) |
| 原作者模型和数据 | HaloFit 完整包中的 Slayer、CTF 分别保留 2,310 和 1,805 场。原表权重在两组前向留出的胜负准确率为 60.55% 和 62.59%。[数据回放](../benchmarks/reproduction/followup/profiles/halo-behaviour.json) |
| 条件着法预测迁移为测强 | Maia-2 原模型在 2,116 个位置上下一着首选命中率 52.79%。同一批棋局中，SHUACH 隐去两个实际等级，用四着棋推断棋力分档，AUC 0.803。[两项任务及基线](../benchmarks/reproduction/followup/profiles/move-likelihood.json) |
| 英雄推荐迁移为阵容补全 | 给定最终阵容中的其余九个槽位，在 14,736 个隐藏槽位上，用位置频率与同队共选规则的 Top-5 命中率分别为 36.28% 和 41.01%。[相同样本对照](../benchmarks/reproduction/followup/profiles/masked-draft.json) |
| 地图视频迁移为坐标序列 | LoL 公开回放用每分钟十名玩家的坐标代替小地图视频。在两个独立赛区，第 15 分钟只用资源差的损失为 0.4587，加入位置为 0.4604。缺少原视频、视野遮挡与 VALORANT 回合标签。[按时点评估](../benchmarks/reproduction/followup/profiles/spatial-slices.json) |
| 人格配对迁移为再次同队 | 在 83,588 个留出搭档日上，风格差相对搭档频率的损失差为 −0.00011，按日期分块的 95% 区间为 [−0.00043, 0.00021]。该结果衡量职业赛场上的搭档复现。[搭档日结果](../benchmarks/reproduction/followup/profiles/transfer.json) |

仍受阻的 7 条可直接按 `outcome=blocked` 筛选。#9 缺原匿名队列和优化参数。#40 PIE 缺多实体交互、单调聚合与更新方程。#53 CEMOP 缺队友和对手效应的形式与估计协议。#70 缺 PDUMP 完整模型及原案例。#118 缺原逐人快照和后期技能标签。#177 缺可联结的两情境问卷。#199 缺作者启发式及真实机房成本、容量和延迟。每条的 SHUACH 对照仍可运行。[逐篇核查](literature-followup.csv) · [复跑入口](../benchmarks/reproduction/README.md)

## 2026-12-06 首次复核存档

此处保存首次复核的计数，当时覆盖上一版 21 条组件、47 条适配和 2 条待核方法。逐篇表的每一行列出可运行的实验、原始来源、指标文件和剩余缺口。224 条总表保留原分类，并用 `reproduction_status` 指向这次复核的结论。[首轮 70 条存档](https://github.com/FogOfWarAI/shuach/blob/e874bcc1ff7df17288be546702b486367773a3d0/docs/literature-reproduction.csv) · [实验入口](../benchmarks/reproduction/README.md)

`original_protocol` 表示按论文协议完成了本行明确列出的表、图或实验，数值差异和未覆盖部分列在 `remaining`。`partial` 表示已检验部分步骤，或使用了不同的数据、标签和实验设置。`blocked` 表示现有材料仍不足以运行该条记录所指的原实验；若已有适配代码，其路径保留在 224 条总表中。

| 原分类 | 按原协议完成列明实验 | 部分复现 | 原实验受阻 | 合计 |
| --- | ---: | ---: | ---: | ---: |
| 组件 | 3 | 16 | 2 | 21 |
| 适配 | 9 | 33 | 5 | 47 |
| 待核方法 | 0 | 0 | 2 | 2 |
| 合计 | 12 | 49 | 9 | 70 |

其中 12 条为 #1、15、34、37、39、47、60、77、134、157、168、224。按原协议完成的范围有大小之别。例如，#39 完成 PandaSkill 表 IV 的全部十组，而 #37 完成 Elo-RCC 16 个游戏和容量组合中的 12 个完整预算组合。49 条部分复现各自的原数据、模型、对照组或算力缺口列在逐篇表中。[首轮逐篇证据](https://github.com/FogOfWarAI/shuach/blob/e874bcc1ff7df17288be546702b486367773a3d0/docs/literature-reproduction.csv)

| 原实验受阻的记录 | 具体缺口 |
| --- | --- |
| #9 等待时间约束下的匹配 | 四份匿名基准、原队列流量、分组，及完整训练和优化参数。 |
| #40 PIE | 已定位 IEEE 论文、KCL 题录和作者主页。仍缺可核验的玩家交互、单调队伍聚合与在线更新公式或作者实现。 |
| #53 CEMOP | 已定位 SPIE 论文及卷目录。仍缺队友和对手效应、效应到胜率的映射及训练输入规范。 |
| #69 工业匹配优化 | 原训练图、约束超网络参数、工业目标标签及线上遥测。 |
| #70 PDUMP 位置分配 | 完整数学模型与论文评估案例。 |
| #118 早期技能预测 | 两种模式下的原始早期用户快照、后期技能标签、20 天采样与线上对照。 |
| #140 英雄熟练度预测 | 原 5000 场天梯样本和采集当时的英雄熟练度、赛季胜率。 |
| #177 ExerQuest 双人试验 | 五对搭档的逐人 TIPI、IMI 以及竞争与合作条件下的配对问卷分数。 |
| #199 数据中心分配 | 原三页完整协议、启发式细节、延迟、成本与所评估的数据中心。 |

## 2026-12-05 覆盖基线

| assessment | 记录数 | 判断口径 |
| --- | ---: | --- |
| implemented | 11 | 有可执行的核心方法和实验，包含调用作者或兼容实现的条目。具体数据和复现范围见逐条说明。 |
| adapted | 47 | 核对了论文所述方法并实现到 Shuach，数据视图、模型细节或求解协议有明确改动。 |
| component | 21 | 可执行代码支持研究的局部步骤。缺失的输入、目标、推断或部署步骤见记录说明。 |
| needs_verification | 2 | 与技能、胜负或匹配直接相关，但公开证据或原始训练材料仍不足以确认实现。 |
| unmapped | 0 | 已识别具体贡献，尚无对应的可运行组件。 |
| adjacent_method | 55 | 有相关方法，研究任务延伸到选秀推荐、玩家对关卡、动作/聊天分析、网络或其他相邻系统。表中写明具体目标。 |
| empirical_or_synthesis | 62 | 实证分析、综述、理论比较或已有方法的评价协议。已有复算证据的条目也附路径。 |
| industry_evidence | 26 | 工业规则、试验报告、产品或设计文档，可用于核对场景与决策条件。 |

截至 2026-12-05，80 条记录同时关联到实现和实验文件。目录中包含同一方法的多个版本、同组评级器的不同评估和同一产品的多份规则说明，数字按文献记录统计。此次回查纠正了 #215 的标签说明：Ghost Recon 原文从遥测构造模拟满意度回答，缺失的是原游戏逐人遥测。#83 指向的 PUBG 数据源也已找到；目前仍缺原队伍技能标签。PIE 与 CEMOP 的具体检索记录见逐篇结果。

## 补充实验

每个脚本从输入重建划分、训练模型并写出 JSON。公共数据集实验记录相应校验和。下表列出逐篇核查时补入的几组研究。其它实验、评价指标、模拟生成方式和运行命令可从相应目录查阅。[对局与时间切分](../benchmarks/duels/README.md) · [多人评级与队列索引](../benchmarks/additional_methods/README.md) · [分配与队列策略](../benchmarks/allocation_literature/README.md) · [职业联赛](../benchmarks/pandaskill/README.md) · [线上策略和网络模拟](../benchmarks/literature/README.md)

| 论文与可运行记录 | 数据及比较 |
| --- | --- |
| #47 状态空间滤波 | 在 2013 年 1 月的 Lichess 3 分钟和 5 分钟两组对局对照离散 HMM、三个种子的粒子滤波及训练集频率。在 2,758 与 3,396 盘冻结测试上，HMM 对数损失分别为 0.781、0.814，频率基线为 0.800、0.825。该实现覆盖在线滤波。 [结果](../benchmarks/duels/state-space.json) |
| #63 运气与竞争深度 | 同期决定胜负的 2,679 和 3,272 盘棋，用四条链估计技能、运气和竞争深度并与 Elo 比较，结果包含链诊断和按日分块的配对区间。 [结果](../benchmarks/duels/luck-depth.json) |
| #88 MassNE | 用作者三种模拟地形的全部数据，按无序阵容对划分训练、验证和测试。共 10,217 场测试，平原、走廊和草丛的对数损失分别为 0.318、0.330、0.355，单位数量差线性模型为 0.413、0.448、0.429。 [结果](../benchmarks/massne/results.json) · [作者数据](https://github.com/firepd/MassNE/tree/489435bd07036d586d9a85629650a71635124c95/data) |
| #105 GCN-WP | 用各队先前的比赛图比较图模型和普通网络。训练用 2,111 场 LPL，对 496 场 LCK 调参，用后一年的 191 场 LCS 检验跨联赛预测。 [结果](../benchmarks/pandaskill/graph-win.json) |
| #146 置信校准 | 从真实首 15 分钟事件构造可用特征，用三个种子比较不确定性预测、交叉熵训练和温度缩放。7,400 场测试中，温度缩放的校准误差更低。 [结果](../benchmarks/pandaskill/minute-calibration.json) |
| #201 技能分解 | 在 7,401 场 2024 年职业比赛比较论文的七种选手、英雄、选手与英雄交互假设。H1 和含全部交互的 H7 对数损失为 0.672 和 0.680。 [结果](../benchmarks/pandaskill/decomposition.json) |
| #209 偏好位置 | 用每位选手此前 10–30 场的位置判断首选角色，按比赛日更新。2024 年 5,721 场测试中，99% 以上的位置符合历史偏好。就位人数模型和常数基线准确率均为 51.81%。 [结果](../benchmarks/pandaskill/role-preferences.json) |

安装本项目及各实验需要的依赖后，从仓库根目录运行以下命令。`LICHESS` 指向 2013 年 1 月的 PGN.zst 文件，`PANDA` 指向含 `raw/` 的数据目录，`MASSNE` 指向包含作者原始 `plain`、`corrid`、`bush` 文件的目录。各驱动校验输入文件。[Lichess 数据](https://database.lichess.org/) · [PandaSkill 数据版本](https://github.com/PandaScore/PandaSkill/tree/41dc6423d95fdfc9e7f927018e7fbcf189555b5e/pandaskill/artifacts/data)

```sh
python benchmarks/duels/state_space.py "$LICHESS" --output benchmarks/duels/state-space.json
python benchmarks/duels/luck_depth.py "$LICHESS" --output benchmarks/duels/luck-depth.json
python benchmarks/massne/replay.py "$MASSNE" --output benchmarks/massne/results.json
python benchmarks/pandaskill/graph_win.py "$PANDA" --output benchmarks/pandaskill/graph-win.json
python benchmarks/pandaskill/minute_calibration.py "$PANDA" --output benchmarks/pandaskill/minute-calibration.json
python benchmarks/pandaskill/decomposition.py "$PANDA" --output benchmarks/pandaskill/decomposition.json
python benchmarks/pandaskill/role_preferences.py "$PANDA" --output benchmarks/pandaskill/role-preferences.json
```
