# Shuach 文献覆盖与实验

原综述目录有 224 条记录，包括 173 条附 PDF、19 条附 HTML、32 条仅有题录。覆盖表按目录原序编号，保留题名、年份、来源、原始材料位置及逐条判断。32 是原目录的材料状态，后续找到的作者代码、数据或正文另列在 `supplementary_primary_source`。每条链接到可核对的来源。原始材料位置相对于综述的 `02-Survey/literature-library/`。实现和实验路径相对于 Shuach 根目录，多条路径用 `|` 分隔。[逐条覆盖表](literature-coverage.csv)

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

截至 2026-12-05，80 条同时关联到实现和实验文件；其中包括复算 TrueSkill 稳健性的实证论文。目录中有同一方法的多个版本、对同一组评级器的不同评估以及相同产品的多份规则说明。上述数字按文献记录计算。当前仍需核验的直接方法是 **#40 PIE、#53 CEMOP**，两项均缺可核对的完整模型规格。#83 DeepSkill 的六种证据拟合器已有真实数据实验，用 15 分钟事件预测未来十场胜率；原始遥测与团队技能标签仍缺。#199 已按作者摘要的目标实现小实例精确基准，其原启发式与网络实测仍待核。**#170 SelfAid** 已在本地多副本模拟中验证服务公告仲裁、过期和客户端选择，完整网络平台仍缺多节点实测。#215 已有 BalanceNet，FunNet 仍缺玩家满意度标签。私有游戏效应、实际参与度和线上因果收益，需要能观察这些结果的数据。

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
