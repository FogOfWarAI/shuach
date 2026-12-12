# Shuach Python API 指南

本页按[复现分支的实现](https://github.com/FogOfWarAI/shuach/tree/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b)编写。运行示例时请使用该版本。

[按模型文件查看结构说明和源码片段](model-structures.md)

本页介绍 `gamematch` Python 包的常用接口。按你的起点选择对应入口（下文中的「左队」均指输入中的第一队）：

- **给大厅玩家分队**：先看 [四个人分队示例](start-zh.md#给四个人分队)，再查下文「给候选分队打分」。
- **预测两队英雄阵容胜率**：先训练模型，再使用下文「用已训练的模型预测」中的 `HeroPredictor`。
- **逐场更新玩家评级**：除了对局双方，还需要跨场次一致的玩家 ID 以及赛果反馈时间。
- **多队赛果、分差评级、主动配对或到达队列**：直接查阅 [文献方法 API 与示例](survey-api.md)（四个示例均可仅靠基础安装运行），或浏览 [逐篇实验状态](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/docs/literature-coverage.md)。

## 先检查模型能否使用手头的数据

如需查看各模型家族的架构图与论文出处，可访问 [模型实现卡片与架构图](model-cards.md)，或在英文 API 页面的类／函数说明下直接浏览架构图与 **BibTeX**，也可以查阅 [论文与引用](papers.md) 或 [下载完整的 BibTeX 文件](models.bib)。

下面的检查只读取模型目录，无需下载任何数据。返回结果中的每一行都会说明该模型是否兼容当前输入类型，以及是否具备原生训练入口：

```python
from gamematch.catalog import check_models

check = check_models("hero-roster", ["signed_hero", "set_transformer"])
for row in check["models"]:
    assert row["input_compatible"] and row["execution"] == "native_runner"
assert check["native_runner_ready"]
```

| 函数 | 传入参数 | 返回结果与行为 |
| --- | --- | --- |
| `gamematch.catalog.check_models(profile, models)` | 输入类型名（profile）与一组模型 ID | 按传入顺序返回各模型的兼容性、执行方式及原因；遇到未知或重复 ID 时抛出 `ValueError`。 |
| `gamematch.outcomes.plan_outcomes(config)` | JSON 解码后的配置字典（含协议及对应模型、数据集或种子） | 返回原生训练计划；若模型与协议不兼容，在读取数据前即抛出 `ValueError`。 |
| `gamematch.outcomes.run_outcomes(config_path, workspace, output)` | 配置文件路径、包含数据的工作目录、输出目录 | 训练完成后返回结果文件的绝对路径：阵容任务返回 `report.md`，玩家历史、非对称赛果与评级任务返回 `results.json`。 |

> **提示**：发起新实验时请使用新的输出目录；续跑已有实验时，源码、数据和配置必须与原运行记录一致。可直接执行的训练配置与命令见 [新增模型的训练与预测示例](model-additions.md)。

## 用已训练的模型预测

以下四个预测器均可从 `gamematch.inference` 导入。构造时传入训练产出的模型目录，并保留上级目录中的词表或预处理文件。预测器只需创建一次，之后可反复调用 `predict`。下表中 `N` 表示本批样本数（至少为 1）。

| 预测器 | `predict` 接收的输入 | 返回的 NumPy 数组含义 |
| --- | --- | --- |
| `HeroPredictor` | 整数英雄 ID，形状 `[N, 2, 5]`；每局依次列出左、右两队各 5 个英雄 | 形状 `[N]`。例如 `p[0] == 0.7` 表示模型估计第 1 局左队有 70% 胜率。 |
| `HistoryPredictor` | Overwatch 适配器输出的历史序列、静态特征、有效步掩码和模式（均使用标准化前的原始数值） | 形状 `[N, 3]`。每行依次为左队「负、平、胜」的校准概率。 |
| `AsymmetricPredictor` | DBD 适配器输出的赛前特征 DataFrame | 形状 `[N, 5]`。第 `k` 列表示恰好消灭 `k` 人的概率（`k` 取 0 到 4）。 |
| `SkillPredictor` | 对局快照、有效步掩码、英雄阵容和当前评级均值 | 形状 `[N]`。每项表示再完成 5 场观测对局后的预测 OpenSkill 均值（单位：评级分）。 |

**单局预测与底层调用的常见区别：**
- 仅预测一局英雄阵容时，同样需要保留最外层的批次维度，写作 `[[[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]]`。
- `HeroPredictor` 直接接收**原始英雄 ID** 并返回**概率**；如果直接调用底层神经网络，则需先用训练词表编码，再对输出的 logit 做一次 sigmoid 转换。

你可以运行 [训练与预测示例](model-additions.md) 验证这两步；各预测器的完整签名、设备选项与目录布局请参阅 [预测器参考](inference-api.md)。

## 给候选分队打分

- **`gamematch.matching.constraints.constrained_assignments(players, sizes, ...)`**：流式生成所有可行分队。玩家 ID 必须互不相同，且左右两队人数之和必须等于玩家总数。可通过 `parties` 指定不可拆散的固定组排，通过 `roles` 和 `allowed_roles` 约束角色槽位及每位玩家可担任的角色。
- **`gamematch.matching.search.minimize_assignments(candidates, score_candidates, objective, batch_size=256)`**：按批将候选方案交给评分函数 `score_candidates`。目标函数 `objective` 须按原顺序为每个候选返回一个有限实数，数值越小越好。

返回字典的核心字段：
- `assignment.teams`：选出的最优分队方案；
- `cost`：该方案对应的目标函数值；
- `candidate_count`：实际评估的候选总数。

当多个方案目标值相同时，求解器保留枚举顺序最早的一项。带角色约束的完整代码见 [组队 API](matching-api.md)。

## 常见问题排查

| 现象 | 排查与解决方法 |
| --- | --- |
| 传入两队各 5 个英雄，预测却报形状错误 | 单局输入须包含最外层的批次维，形状应为 `(1, 2, 5)`。 |
| 重载英雄模型时提示找不到文件 | 请传入具体的种子模型目录（如 `runs/roster-example/uci-dota2/seed-0-signed_hero`），并保留其上一级的 `uci-dota2/data-manifest.json`（内含训练词表）。 |
| 分队搜索抛出无可行解错误 | 检查是否存在超过任一队伍容量的固定组排，或存在无人可担任的必填角色。生成器允许返回 0 项，但 `minimize_assignments` 收到空候选集时会抛出 `ValueError`。 |
| 需要查阅详细参数或底层张量形状 | 请参阅 [英文 API 指南](api.md)、[研究接口参考](research-api.md) 和 [数据契约](data-contracts.md)。 |
