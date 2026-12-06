# 文献实验的 Python API

这四个模块可以从安装好的 `gamematch` 直接导入，依赖包含在基础安装中。要在自己的数据上比较方法，可以复制下面的示例。要核对论文数值，请从源码仓库的实验目录运行对应脚本。逐篇表中的 `what_was_run`、`evidence` 和 `remaining` 分别指向运行范围、实测指标和缺项。[复跑命令](../benchmarks/reproduction/README.md) · [原协议复现表](literature-reproduction.csv) · [迁移对照表](literature-transfers.csv)

## 用新赛果更新多队评级

从 `gamematch.models.survey_team_effects` 导入以下接口。每队用一个玩家 ID 序列表示，队伍在外层序列中的位置决定胜者索引。输入至少两支非空队，人数可以不同。初见玩家的技能值为零。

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

| 接口 | 输入和返回 |
| --- | --- |
| `MonotoneTeamRating(temperature=0.5, rate=0.12)` | 两个参数均取正数。温度控制队内技能聚合时高分成员的权重，学习率控制每次更新的幅度。`skill` 是按玩家 ID 索引的 `Counter`。 |
| `probabilities(teams, offsets=None)` | 返回与球队顺序一致的一维 NumPy 胜率数组，总和为 1。可选的 `offsets` 必须每队一个有限数值，加在队伍的 logit 上。 |
| `gradients(teams, winner, offsets=None)` | 返回包含学习率的玩家增量 `Counter`。用与预测相同的阵容和偏置，赛果可用后只累加一次。当前接口接受单一胜者。 |
| `matchup_terms(teams)` | 返回每队一个 `Counter`，键为排序后的对手 ID 对，值为有方向的系数。与自备的配对权重做点积，可得到每队的 `offsets`。 |
| `draft_effects(teams, partners=True, opponents=True)` | 对两队阵容生成稀疏特征字典。`hero:` 是成员项，`ally:` 和 `opp:` 开关分别控制同队项和对手项。交换两队会翻转特征符号。配对项要求 ID 可相互排序。 |

这些聚合、更新和阵容特征是 SHUACH 对 PIE、CEMOP 的适配。相同留出样本上的基线和差异保存在预测实验中。[预测实验说明](../benchmarks/reproduction/followup/predictions/README.md)

## 根据主动比较安排对手

`gamematch.matching.active_pairs` 的核心输入是回调 `play_round(pairs)`。一次调用对应一轮同时进行的比较，按传入顺序返回每一对的观测值，左方赢返回 1，右方赢返回 0。下面用确定性回调演示索引顺序。

```python
from gamematch.matching.active_pairs import check_ranking

strength = {"甲": 3, "乙": 2, "丙": 1, "丁": 0}

def play_round(pairs):
    return [int(strength[left] > strength[right]) for left, right in pairs]

report = check_ranking(["甲", "丙", "乙", "丁"], play_round, epsilon=0.1, delta=0.2)
assert report["adjacent_certificates"] == [True, False, True]
assert report["certified"] == [True, False, False, True]
```

| 接口 | 参数、预算和返回 |
| --- | --- |
| `compare_layer(pairs, play_round, *, epsilon, delta)` | 要求非空且每人只出现一次的二元组，`epsilon > 0`、`0 < delta < 1`。运行 `ceil(2 * log(2 / delta) / epsilon**2)` 轮。返回轮数、各对左胜次数、胜者和置信标记。得票相同取右方。 |
| `check_ranking(ranking, play_round, *, epsilon, delta)` | 提供从强到弱、长度为偶数且 ID 互异的排名。返回总轮数、每条相邻边的证书和每个位置的证书。中间位置需要左右两条边都通过。 |
| `learn_ranking(players, play_round, *, delta=0.05, max_comparisons=10000)` | 从至少两位、偶数位不同玩家出发，返回 `ranking`、`rounds`、`certified`。预算按比较层计，超限时使用观测多数。这里采用奇偶换位排序网络。 |
| `learn_gaps(ranking, play_round, *, epsilon=0.1, delta=0.05, max_rounds=20000)` | 输入已排序的偶数人池，`0 ≤ epsilon < 0.5`。以强方胜率至多 `0.5 + epsilon` 定义接近。返回包含所有人的 `pairs`、总轮数和整体证书。补足当轮人数的配对也会出现在结果里。达到总预算仍可能得到 `certified=False`。 |

## 选择放行策略或划分队伍

从 `gamematch.matching.team_policies` 导入以下接口。放行模型每期到达一位玩家，0 和 1 代表两种水平，每场比赛有两支各含 `team_size` 人的队伍。

```python
from gamematch.matching.team_policies import optimal_release, release_teams

policy = optimal_release(team_size=2, high_probability=0.5, imbalance_cost=2)
run = release_teams([1, 0, 0, 0, 1], team_size=2, policy=policy)
assert policy == "patient"
assert run["matches"] == [(4, (0, 1), (4, 2))]
assert run["unserved"] == [3] and run["total_wait"] == 10
```

| 接口 | 参数和返回 |
| --- | --- |
| `optimal_release(team_size, high_probability, imbalance_cost)` | 给定正整数队伍人数、高水平到达概率和非负失衡成本，返回 `"greedy"` 或 `"patient"`。成本阈值处取 `"greedy"`。 |
| `release_equilibria(team_size, q_greedy, q_patient, imbalance_cost)` | 两种策略分别诱导不同的高水平到达概率，返回能在自身到达分布下成立的策略名元组，可含零、一或两个策略。 |
| `release_teams(high_types, team_size, policy)` | `matches` 中每项是放行期、左队和右队，玩家 ID 为从零开始的到达序号。`unserved` 为尚在队列中的玩家。`total_wait` 包含他们截至最后一期的等待，单位为人·期。`imbalanced_games` 和 `periods` 分别为失衡场次和到达期数。 |
| `interval_partition(skills, team_size, *, p=1.0)` | 输入非负有限技能数组，长度须为 `2 * team_size` 的倍数，`p ≥ 1`。按技能排序后在每个连续块内最小化两队的范数差。返回各块两队的原数组索引。 |
| `order_align(left, right)` | 输入两组等长有限技能值。返回整数数组，`result[j]` 是应与右方第 `j` 位交手的左方索引，目标是最大化左方严格胜出的场数。 |

[队列与分配实验](../benchmarks/reproduction/followup/allocation/README.md)

## 从已完成比赛估计个人技能

`gamematch.models.hypernode_svr.hypernode_svr_skills(fixtures, *, regularization=16, C=1.0, epsilon=0.1)` 返回训练中出现过的玩家 ID 到连续技能值的字典。每条比赛是 `(左队, 右队, 有符号分差)`。正数表示左队赢，负数表示右队赢，零保留为平局标签。两队都要非空，每名玩家在同一场中只能出现一次。

```python
from math import isfinite
from gamematch.models.hypernode_svr import hypernode_svr_skills

fixtures = [(("甲",), ("乙",), 0), (("乙",), ("丙",), 1), (("丙",), ("乙",), -1)]
skills = hypernode_svr_skills(fixtures)
assert set(skills) == {"甲", "乙", "丙"} and all(map(isfinite, skills.values()))
cold_start = sum(skills.values()) / len(skills)
assert skills.get("新玩家", cold_start) == cold_start
```

`regularization` 是图的正则化权重，`C` 是支持向量回归的误差惩罚，两者均须为正。`epsilon` 是回归容忍带的宽度，可以取零。相同绝对分差共用一个结果节点。空训练集返回 `{}`。为未来比赛评分时，只用此前已完成的比赛拟合，冷启动替代值由调用方提供。[Halo 2 与网球双打的复跑说明](../benchmarks/reproduction/followup/ratings/README.md)
