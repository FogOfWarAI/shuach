# 文献实验的 Python API

本页按[复现分支的实现](https://github.com/FogOfWarAI/shuach/tree/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b)编写。运行示例时请使用该版本。

本页涵盖四个基础安装自带的文献方法模块，以及使用 PyTorch 的 PIE 论文实现。运行 PIE 需安装 `gamematch-research[neural]`。

- **在自有数据上对比方法**：直接复制下方各节的可运行示例。
- **核对论文复现数值**：请从源码仓库的实验目录运行对应脚本。逐篇表中的 `what_was_run`、`evidence` 和 `remaining` 三列分别记录运行范围、实测指标和未覆盖缺口。

相关入口：[复跑命令](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/benchmarks/reproduction/README.md) · [原协议复现表](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/docs/literature-reproduction.csv) · [迁移对照表](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/docs/literature-transfers.csv)

## 用新赛果更新多队评级

以下接口位于 `gamematch.models.survey_team_effects`。每支队伍用玩家 ID 序列表示，队伍在外层序列中的下标即作为胜者索引。至少传入两支非空队伍，各队人数可以不同；未见过的玩家默认初始技能值为 `0`。

```python
import numpy as np
from gamematch.models.survey_team_effects import MonotoneTeamRating

teams = [("周", "林"), ("陈",), ("吴", "方")]
rating = MonotoneTeamRating(temperature=0.5, rate=0.12)
before = rating.probabilities(teams)
np.testing.assert_allclose(before, [1 / 3] * 3)

# 此时已观察到第二支队伍获胜。gradients 只计算变化量。
changes = rating.gradients(teams, winner=1)
np.testing.assert_array_equal(rating.probabilities(teams), before)
rating.skill.update(changes)
after = rating.probabilities(teams)
assert after[1] > before[1] and np.isclose(after.sum(), 1)
```

| 接口 | 参数、行为与返回值 |
| --- | --- |
| `MonotoneTeamRating(temperature=0.5, rate=0.12)` | 两个参数均须为正数：`temperature` 控制队内聚合时高分成员的权重，`rate` 控制单次更新步长。内部 `skill` 是以玩家 ID 为键的 `Counter`。 |
| `probabilities(teams, offsets=None)` | 返回与队伍顺序一致的一维 NumPy 胜率数组，元素之和为 1。可选参数 `offsets` 须为每队提供一个有限数值，直接加在对应队伍的 logit 上。 |
| `gradients(teams, winner, offsets=None)` | 返回已乘以学习率的玩家技能增量 `Counter`（不直接修改内部状态）。请使用与预测时相同的阵容与偏置，且在赛果可用后仅累加一次。当前接口仅支持单一胜者。 |
| `matchup_terms(teams)` | 为每支队伍返回一个 `Counter`：键为排序后的对手 ID 二元组，值为带方向的系数。与自定义配对权重做点积后即可得到每队的 `offsets`。 |

> **说明**：上述接口提供 Shuach 的单调聚合、评级更新和跨队对阵项。相同留出样本上的基线与差异记录在 [预测实验说明](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/benchmarks/reproduction/followup/predictions/README.md)。

## 按论文计算 PIE 评级

![PIE 多实体置换不变评估架构图](assets/models/pie-rating.svg)

从 `gamematch.models.pie` 导入 `PIERating`。先给玩家分配从零开始的整数 ID。单人赛在所有对手之间计算自注意力；团队赛分别在各队内部计算队员评分和 sigmoid 权重。两队可以有不同人数，用 `-1` 填充空位。训练时使用 logits 计算交叉熵，预测胜率时沿最后一维做 softmax。下例用三位玩家组成两队，第二队获胜后更新参数。

```pycon
>>> import torch
>>> from gamematch.models.pie import PIERating
>>> model = PIERating(num_players=3, dimension=8)
>>> teams = torch.tensor([[0, 1], [2, -1]])
>>> logits = model(teams, teams=True)
>>> logits.softmax(-1).shape
torch.Size([2])
>>> optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
>>> optimizer.zero_grad()
>>> torch.nn.functional.cross_entropy(logits, torch.tensor(1)).backward()
>>> optimizer.step()
```

`player_logits(ids)` 的输入形状为 `(..., 参赛人数)`；`team_logits(ids)` 接受 `(..., 队数, 队内槽位数)`。`team_components(ids)` 返回同形状的队员评分和权重，填充位置均为零。原文的单调性指固定权重时，队员评分提高会使队分增加。修改玩家向量可能同时改变队内其他评分和权重。[论文与复跑入口](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/benchmarks/reproduction/followup/predictions/README.md#paper-pie)

## 根据主动比较安排对手

`gamematch.matching.active_pairs` 的核心输入是回调函数 `play_round(pairs)`：每次调用代表一轮并行对局，须按传入顺序返回每一对的观测结果（左方胜返回 `1`，右方胜返回 `0`）。下面用确定性回调演示索引顺序与认证结果：

```python
from gamematch.matching.active_pairs import check_ranking

strength = {"甲": 3, "乙": 2, "丙": 1, "丁": 0}

def play_round(pairs):
    return [int(strength[left] > strength[right]) for left, right in pairs]

report = check_ranking(["甲", "丙", "乙", "丁"], play_round, epsilon=0.1, delta=0.2)
assert report["adjacent_certificates"] == [True, False, True]
assert report["certified"] == [True, False, False, True]
```

| 接口 | 参数、轮次预算与返回值 |
| --- | --- |
| `compare_layer(pairs, play_round, *, epsilon, delta)` | `pairs` 须为非空二元组序列且每名玩家仅出现一次，满足 `epsilon > 0`、`0 < delta < 1`。固定运行 `ceil(2 * log(2 / delta) / epsilon**2)` 轮，返回轮数、各对左胜次数、胜者和置信标记（平票时取右方）。 |
| `check_ranking(ranking, play_round, *, epsilon, delta)` | 传入从强到弱、长度为偶数且 ID 互异的排名。返回总轮数、每条相邻边的认证结果以及每个位置的认证结果（中间位置须同时通过左右两条相邻边）。 |
| `learn_ranking(players, play_round, *, delta=0.05, max_comparisons=10000)` | 传入至少 2 名（且为偶数名）互异玩家，采用奇偶换位排序网络，返回 `ranking`、`rounds` 和 `certified`。预算按比较层计算，超限时按已观测多数决定次序。 |
| `learn_gaps(ranking, play_round, *, epsilon=0.1, delta=0.05, max_rounds=20000)` | 传入已排序的偶数人池（`0 ≤ epsilon < 0.5`），将「强方胜率至多 `0.5 + epsilon`」定义为实力接近。返回覆盖全部玩家的 `pairs`、总轮数和整体认证标记。为补齐当轮人数生成的配对也会包含在结果中；耗尽预算时仍可能返回 `certified=False`。 |

## 选择放行策略或划分队伍

以下接口位于 `gamematch.matching.team_policies`。在队列放行模型中，每期到达一名玩家，`0` 和 `1` 代表两种水平，每场比赛由两支各含 `team_size` 人的队伍组成：

```python
from gamematch.matching.team_policies import optimal_release, release_teams

policy = optimal_release(team_size=2, high_probability=0.5, imbalance_cost=2)
run = release_teams([1, 0, 0, 0, 1], team_size=2, policy=policy)
assert policy == "patient"
assert run["matches"] == [(4, (0, 1), (4, 2))]
assert run["unserved"] == [3] and run["total_wait"] == 10
```

| 接口 | 参数与返回值 |
| --- | --- |
| `optimal_release(team_size, high_probability, imbalance_cost)` | 给定正整数队伍人数、高水平玩家到达概率和非负失衡成本，返回 `"greedy"` 或 `"patient"`（恰好位于成本阈值时返回 `"greedy"`）。 |
| `release_equilibria(team_size, q_greedy, q_patient, imbalance_cost)` | 当两种策略分别诱导不同的高水平到达概率时，返回能在自身到达分布下保持均衡的策略名元组（可能包含 0、1 或 2 个策略）。 |
| `release_teams(high_types, team_size, policy)` | `matches` 中每项为 `(放行期, 左队, 右队)`，玩家 ID 为从 0 开始的到达序号；`unserved` 为留在队列中的玩家；`total_wait` 统计截至最后一期的总等待（含未放行者，单位：人·期）；`imbalanced_games` 和 `periods` 分别为失衡场次与总到达期数。 |
| `interval_partition(skills, team_size, *, p=1.0)` | 输入非负有限技能数组（长度须为 `2 * team_size` 的整数倍，`p ≥ 1`）。按技能排序后，在每个连续分块内最小化两队技能的 `Lp` 范数差，返回各块两队对应的原数组索引。 |
| `order_align(left, right)` | 输入两组等长的有限技能值，返回整数索引数组：`result[j]` 表示应与右方第 `j` 位交手的左方索引，目标是最大化左方严格胜出的场次。 |

更多对比实验见 [队列与分配实验](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/benchmarks/reproduction/followup/allocation/README.md)。

## 从已完成比赛估计个人技能

![超节点图拉普拉斯 SVR 技能估计架构图](assets/models/hypernode-svr.svg)

`gamematch.models.hypernode_svr.hypernode_svr_skills(fixtures, *, regularization=16, C=1.0, epsilon=0.1)` 根据已完成的带分差比赛估计每个玩家的连续技能值，返回 `{玩家 ID: 技能值}` 字典。

每条记录格式为 `(左队, 右队, 有符号分差)`：
- 正分差表示左队胜，负分差表示右队胜，`0` 保留为平局标签；
- 两队均须非空，且同一名玩家在一场比赛中只能出现一次。

```python
from math import isfinite
from gamematch.models.hypernode_svr import hypernode_svr_skills

fixtures = [(("甲",), ("乙",), 0), (("乙",), ("丙",), 1), (("丙",), ("乙",), -1)]
skills = hypernode_svr_skills(fixtures)
assert set(skills) == {"甲", "乙", "丙"} and all(map(isfinite, skills.values()))
cold_start = sum(skills.values()) / len(skills)
assert skills.get("新玩家", cold_start) == cold_start
```

参数与边界说明：
- `regularization`（图正则化权重）与 `C`（SVR 误差惩罚项）均须为正数；`epsilon` 为回归容忍带宽度，可取 `0`。
- 相同绝对分差的比赛共享同一个结果节点；空训练集返回 `{}`。
- 用于预测未来比赛时，只能使用此前已完成的比赛拟合，新玩家的冷启动替代值需由调用方自行提供。

详见 [Halo 2 与网球双打的复跑说明](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/benchmarks/reproduction/followup/ratings/README.md)。
