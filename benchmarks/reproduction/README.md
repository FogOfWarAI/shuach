# 文献复现实验

[70 条逐篇结果](../../docs/literature-reproduction.csv)按原综述编号排序。可按 `previous_assessment` 查看原先的 21 条组件、47 条适配和 PIE、CEMOP 两条待核文献。每行给出原始来源、本次执行的实验、指标文件，以及仍缺的输入或未重现的结果。[224 条总目录](../../docs/literature-coverage.csv)保留原来的覆盖分类。

第二轮的 49 条部分复现和 9 条受阻工作逐项保留前后状态。对相邻领域的工作另标明原任务、迁移输入、比较基线、指标和缺口。[58 条复核](../../docs/literature-followup.csv) · [64 条迁移核查](../../docs/literature-transfers.csv)

| 第二轮实验 | 可复跑内容 |
| --- | --- |
| [评级](followup/ratings/README.md) | 作者模型、比赛网络、评分库与模拟器。 |
| [分配](followup/allocation/README.md) | 队列、求解器、真实延迟、策略训练与论文图表。 |
| [预测](followup/predictions/README.md) | 英雄熟练度、多队交互、公开排位时间序列和完整数据分片。 |
| [行为测量及相邻任务](followup/profiles/README.md) | PUBG、Halo、CS:GO、AoE、条件棋力、局内坐标、聊天、分数分布及遮蔽选角。 |

| 实验目录 | 包含的实验 |
| --- | --- |
| [技能评级与队列索引](ratings/README.md) | 棋类、Halo、炉石等原始对局评级，作者程序的数值对照，策略矩阵与 Fenwick 队列。 |
| [分配与匹配策略](allocation/README.md) | 棋手留存与策略优化、GIMME 组队、EnMatch、OptMatch、等待时间与延迟。 |
| [胜负预测与队伍关系](predictions/README.md) | PairWin(T)、GCN-WP、CHAMP、英雄知识图及 PUBG、Dota、LoL 数据实验。 |
| [玩家表现与测量](profiles/README.md) | PandaSkill、AoE II 团队效应、FunNet、策略价值校准、ExerQuest 和 Htrae。 |

表中的 `original_protocol` 指已按原协议重跑该行列出的表、图或实验。可直接用 `evidence` 中的路径核对样本量、参数与指标。`partial` 的每一行都列出替代数据、方法差异或尚缺的实验。`blocked` 的每一行说明恢复原实验所需的材料。PIE 和 CEMOP 的出版方、作者与代码检索记录另附请求结果。[原文和代码检索记录](predictions/access.json)

各目录的 README 列出外部输入、作者代码版本和运行命令。实验可分别运行；不同论文所需的 Python、Go、R、C++ 或 .NET 环境见对应说明。下载的原始对局、训练缓存及逐人问卷留在本地的数据目录。仓库保存脚本、测试和汇总指标。

## Fenwick 队列索引（#1）

作者发布了逐小时队列结果、操纵窗口大小的敏感性实验、真实分数分布、Go 代码和计时记录。按原设置对连续 6 小时分块、重抽 4000 次，以 1 个百分点为劣质配对率的等效界。精确窗口在主实验 84 组、敏感性实验 48 组均通过。分桶窗口在主实验中只有 10/84 组通过。对 102 组分桶设置，采用经验分布预测劣质配对率的平均绝对误差为 0.068 个百分点。计时指标分别记录作者的机器和本机，三次百万票据排名查询为 12.04–12.39 ns/次。[统计与计时结果](ratings/fenwick-paper.json) · [作者程序和日志](https://github.com/IvanFekete/bucketed-fenwick-index-research/tree/c3ffbcdc71c4a09a3af685dd042b638019390030)

另外从 Lichess 的原月档提取 2026 年 9 月 1–3 日的 8,954,768 场对局，其中 4,127,086 场 blitz 产生 8,254,172 个到达记录。作者的 Go 模拟器在 278 个配置中复现了所有已发布字段，包含 20,294 个逐小时统计块。逐分钟数组、评分直方图和一百万个评分样本也完全一致。[原月档重放结果](ratings/fenwick-replay.json)

从 Shuach 根目录运行。第一条 Python 命令读取作者已发布的日志并执行 Go 测试。其余命令从 Lichess 2026 年 9 月月档重建前三日对局，再运行作者模拟器。月档按块读取，缓存放在指定的工作目录，可重复执行下载步骤续传。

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
