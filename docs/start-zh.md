# 第一次使用 Shuach

手头有一批待匹配的玩家时，可以直接用 Shuach 搜索最均衡的分队方案；有历史对局数据时，还可以先训练赛果模型，再用它为新阵容打分。

下面我们从一次**无需下载数据、无需训练模型**的小型分队示例开始。如果你主要想了解赛果模型训练全流程，也可以直接阅读 [从阵容到评估](pipeline-zh.md)，该文档通过同一个阵容场景串联起框架的五个核心模块。

## 安装后先检查版本

请准备 Python 3.10 及以上版本，在仓库根目录（或解压后包含 `pyproject.toml` 的目录）中创建虚拟环境并安装：

```bash
python -m venv .venv
# 激活环境：
#   macOS / Linux:      source .venv/bin/activate
#   Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -e .
gamematch --version
```

- 当前开发版会输出 `gamematch 0.1.0rc5.dev3`。
- 如果手头只有 `.whl` 安装包，在激活后的虚拟环境里直接 `pip install <文件名>.whl` 即可运行下面的 Python 示例。
- **PyTorch 为可选依赖**：基础安装已覆盖模型目录、特征契约和 CPU 分队示例（如 `gamematch feature-schema --profile overwatch-history`、`gamematch lobby-approx --players 20 --time-budget 1`）。如需运行神经网络训练与评估基准，再执行 `python -m pip install -e '.[neural]'`。

## 给四个人分队

假设大厅里有四名玩家：小林、小周、小何、小陈，评分分别为 8、7、3、2。下面枚举所有 2v2 分队方案，目标是让两队总分之差最小：

```python
from gamematch.matching.constraints import constrained_assignments
from gamematch.matching.search import minimize_assignments

ratings = {"小林": 8, "小周": 7, "小何": 3, "小陈": 2}

def rating_gaps(batch):
    gaps = []
    for assignment in batch:
        left, right = assignment.teams
        left_total = sum(ratings[name] for name in left)
        right_total = sum(ratings[name] for name in right)
        gaps.append(abs(left_total - right_total))
    return gaps

result = minimize_assignments(
    constrained_assignments(ratings, (2, 2), exchangeable_sides=True),
    score_candidates=rating_gaps,
    objective=lambda gaps: gaps,
)
print(result["assignment"].teams)
assert result["cost"] == 0 and result["candidate_count"] == 3
```

运行后会输出 `(('小林', '小陈'), ('小周', '小何'))`：
- 两队总分分别为 `8 + 2 = 10` 和 `7 + 3 = 10`，因此目标值 `cost`（此处单位为两队总分差）为 `0`。
- 因为左右阵营互换不影响总分差，开启 `exchangeable_sides=True` 后只需评估 3 种不重复的分队方案。如果场景存在主客场或红蓝方差异，请保持默认值 `False`，让求解器同时检查两个朝向。

需要加入固定组排或角色槽位限制时，请参阅 [组队 API](matching-api.md)。

## 换成真实英雄阵容

假设你手里有两队各 5 个**英雄 ID**，想预测左队的获胜概率。先确保已安装 `neural` 依赖，再从源码根目录执行以下命令：第一条会下载并校验 UCI Dota2 数据（若本地已有缓存则直接核验），第二条在 CPU 上训练两个阵容模型，第三条生成汇总报告。

```bash
gamematch fetch-data uci-dota2 --data-root datasets
gamematch outcome-benchmark --config examples/uci-roster-models.json --output runs/roster-example
gamematch report runs/roster-example
```

完成后打开 `runs/roster-example/report/report.md`，确认两个模型都已产出结果。接下来就可以重载已训练的模型给新阵容打分：

1. 将模型目录 `runs/roster-example/uci-dota2/seed-0-signed_hero` 传给 `HeroPredictor`。
2. 调用 `predict` 传入原始英雄 ID。单个样本需写作 `[[[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]]`——最外层代表批次维度（本批 1 局），内部依次是左队和右队的 5 个英雄。
3. 返回数组的第 0 项即左队胜率。

注意：静态阵容数据不包含玩家身份，因此不能用来更新个人评级。完整的加载与预测脚本见 [新增模型的训练与预测示例](model-additions.md)。

## 按手头的数据找接口

| 你手里有什么 | 想得到什么 | 推荐阅读 |
| --- | --- | --- |
| 大厅玩家、固定组排、角色槽位 | 满足所有约束的最优分队 | [组队 API](matching-api.md) |
| Python 项目里的对局或阵容 | 速查参数、返回值、数组形状和常见报错 | [中文 API 指南](api-zh.md) |
| 已完成对局与玩家 ID | 逐场更新玩家评级，估计负／平／胜概率 | [评级模型与示例](model-additions.md) |
| 已训练模型与新样本 | 批量预测赛果概率或未来评分 | [模型重载与输入格式](inference-api.md) |
| 新的数据集或模型实现 | 接入框架并保留可复核的实验记录 | [研究接口](research-api.md) · [贡献指南](../CONTRIBUTING.md) |
| 准备提交的文档或 API 说明 | 了解文档规范与示例验证流程 | [文档写作指南](writing-guide.md) |
