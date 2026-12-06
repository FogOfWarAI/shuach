# 文献复现实验索引

本目录汇总 70 条核心文献，其中 69 条纳入复现实验、1 条仅作相关工作引述。[70 条逐篇结果（CSV）](../../docs/literature-reproduction.csv)按原始综述编号排序，可通过 `previous_assessment` 查看原先的 21 条组件、47 条适配以及 PIE、CEMOP 两条待核文献；每行记录原始来源、已执行实验、指标文件与剩余缺口。[224 条总目录（CSV）](../../docs/literature-coverage.csv)保留完整的原始覆盖分类。

第二轮复核针对首轮的 49 条部分复现和 9 条受阻记录逐项保留前后对比，同时为相邻研究标明原任务、迁移输入、基线、指标和缺口：[58 条本轮复核（CSV）](../../docs/literature-followup.csv) · [64 条迁移核查（CSV）](../../docs/literature-transfers.csv)。

英雄阵容和 Overwatch 评级的同条件离线比较见[主表、协议与运行命令](../matched/README.md)。相邻记录 #191 因缺少玩家录像、访谈与独立编码，从本轮实验范围排除。

## 目录导航

### 第二轮复核与迁移实验

| 实验目录 | 可复跑内容 |
| --- | --- |
| [评级（followup/ratings）](followup/ratings/README.md) | 作者模型、比赛网络、评分库与模拟器 |
| [分配（followup/allocation）](followup/allocation/README.md) | 队列、求解器、真实延迟、策略训练与论文图表 |
| [预测（followup/predictions）](followup/predictions/README.md) | 英雄熟练度、多队交互、公开排位时间序列与完整数据分片 |
| [行为测量与相邻任务（followup/profiles）](followup/profiles/README.md) | PUBG、Halo、CS:GO、AoE、条件棋力、局内坐标、聊天、分数分布与遮蔽选角 |

### 首轮核心复现实验

| 实验目录 | 包含实验 |
| --- | --- |
| [技能评级与队列索引（ratings）](ratings/README.md) | 棋类、Halo、炉石等原始对局评级、作者程序数值对照、策略矩阵与 Fenwick 队列 |
| [分配与匹配策略（allocation）](allocation/README.md) | 棋手留存与策略优化、GIMME 组队、EnMatch、OptMatch、等待时间与延迟 |
| [胜负预测与队伍关系（predictions）](predictions/README.md) | PairWin(T)、GCN-WP、CHAMP、英雄知识图，以及 PUBG、Dota、LoL 数据实验 |
| [玩家表现与测量（profiles）](profiles/README.md) | PandaSkill、AoE II 团队效应、FunNet、策略价值校准、ExerQuest 与 Htrae |

## 状态口径与运行环境

- **`original_protocol`**：已按原论文协议重跑该行列出的表、图或实验；可通过 `evidence` 路径直接核对样本量、参数与指标。
- **`partial`**：逐行标明替代数据、方法差异或尚未覆盖的实验环节。
- **`blocked`**：说明恢复原实验所需的缺失材料。原始检索过程见 [来源记录](predictions/access.json)。
- **`citation_only`**：#53 仅引述。PIE 的正文实现和离线复跑见 [PIE 实验](followup/predictions/README.md#paper-pie)。

各子目录的 README 均列出所需的外部输入、作者代码版本、运行命令及对应语言环境（Python、Go、R、C++ 或 .NET）。原始对局、训练缓存和逐人问卷保存在本地数据目录，仓库仅存放脚本、测试与汇总指标。

## 示例：Fenwick 队列索引复现（#1）

原作者公开了逐小时队列结果、窗口大小敏感性实验、真实分数分布、Go 实现及计时日志：
- **统计复现**：按原协议对连续 6 小时分块并重抽 4,000 次（劣质配对率等效界为 1 个百分点）。精确窗口在主实验 84 组和敏感性实验 48 组中全部通过；分桶窗口在主实验中仅 10/84 组通过。在 102 组分桶设置上，经验分布预测劣质配对率的 MAE 为 0.068 个百分点。计时记录区分作者机器与本机，三次百万票据排名查询耗时为 `12.04–12.39 ns/次`。[统计与计时结果](ratings/fenwick-paper.json) · [作者源码与日志](https://github.com/IvanFekete/bucketed-fenwick-index-research/tree/c3ffbcdc71c4a09a3af685dd042b638019390030)
- **原月档重放**：从 Lichess 月档提取 2026 年 9 月 1–3 日的 8,954,768 场对局（其中 4,127,086 场 blitz 产生 8,254,172 条到达记录）。作者的 Go 模拟器在 278 个配置中完全复现了全部 20,294 个逐小时统计块、逐分钟数组、评分直方图及 100 万评分样本。[原月档重放结果](ratings/fenwick-replay.json)

从 Shuach 根目录执行以下命令（第一条 Python 命令读取作者日志并运行 Go 测试；后续命令按块读取 Lichess 2026 年 9 月档重建前三日对局并重放，下载支持重复执行续传）：

```sh
git clone https://github.com/IvanFekete/bucketed-fenwick-index-research.git fenwick-source
git -C fenwick-source checkout c3ffbcdc71c4a09a3af685dd042b638019390030
tools=benchmarks/reproduction/ratings
python "$tools/fenwick_paper.py" --checkout fenwick-source --scratch fenwick-analysis --go "$(command -v go)" --output fenwick-paper.json
python "$tools/fenwick_replay.py" build fenwick-source fenwick-arrivals --go "$(command -v go)"
python "$tools/fenwick_replay.py" fetch fenwick-arrivals
python "$tools/fenwick_replay.py" extract fenwick-arrivals
python "$tools/fenwick_replay.py" replay fenwick-source fenwick-arrivals fenwick-replay.json
```
