# 玩家画像、组队效应与测量实验

以下命令从项目根目录运行。JSON 只保存汇总指标。原始对局、逐名调查回答、个体评分和模型中间文件存放在运行者指定的数据目录与工作目录。

## PandaSkill（#39）

用作者版本 `41dc6423d95fdfc9e7f927018e7fbcf189555b5e` 的 37,388 场比赛、373,880 条选手记录以及五份专家调查。程序校验三个比赛文件和十个调查文件的 Git LFS 摘要，按比赛划五折，每个位置单独训练。PScore 的胜负分类发生在赛后，平均准确率 90.74%。表 IV 的赛前胜负预测另用 36 个滚动月。PScore + OpenSkill 为 65.56%，与表中一致。Meta FFA OpenSkill 为 65.08%，表中为 64.98%。该模型与全球专家多数意见一致的比例为 81.67%。[作者仓库](https://github.com/PandaScore/PandaSkill/tree/41dc6423d95fdfc9e7f927018e7fbcf189555b5e) · [本次分折及分地区结果](pandaskill.json)

表 IV 的十种组合都在同一评估窗口检验。下列两组数值分别为原论文和本次的全场赛前预测准确率，单位为百分比。分地区准确率、校准误差和专家一致率保存在各模型的 JSON 中。[PScore](pandaskill.json) · [PI](panda-perf_index.json) · [PlayeRank](panda-playerank.json)

| 表现模型 | 评级 | 论文 | 本次 |
| --- | --- | ---: | ---: |
| PScore | EWMA | 63.06 | 63.08 |
| PScore | OpenSkill | 65.56 | 65.56 |
| PScore | Meta OpenSkill | 65.12 | 65.17 |
| PScore | FFA OpenSkill | 64.79 | 64.88 |
| PScore | Meta FFA OpenSkill | 64.98 | 65.08 |
| PScore | Meta FFA TrueSkill | 65.15 | 65.22 |
| PI | EWMA | 63.53 | 63.53 |
| PI | Meta FFA OpenSkill | 65.05 | 65.22 |
| PlayeRank | EWMA | 62.25 | 62.57 |
| PlayeRank | Meta FFA OpenSkill | 64.94 | 65.00 |

对表 I 使用作者指定的 LCK 比赛，按原划分重训第 3 折中路模型。十个位置的表现分平均绝对差为 0.093，赛后技能分为 1.712，单场更新量为 0.025。图中最大归因为击杀、生存与助攻之比（KLA），本次贡献为 3.009，文中为 3.21。本次预测的对数几率为 4.436，文中为 4.432。[单场表格误差与归因](panda-case.json)

以下命令使用 Python 3.12。下载时只需所列原始文件。PI 和 PlayeRank 使用固定随机种子 42，使重复运行可比。

```sh
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/PandaScore/PandaSkill.git panda-source
git -C panda-source checkout 41dc6423d95fdfc9e7f927018e7fbcf189555b5e
git -C panda-source lfs pull --include="pandaskill/artifacts/data/raw/game_metadata.csv,pandaskill/artifacts/data/raw/game_players_stats.csv,pandaskill/artifacts/data/preprocessing/game_features.csv,pandaskill/artifacts/data/survey/**"
python -m pip install numpy==2.0.2 pandas==2.2.3 scikit-learn==1.5.2 xgboost==2.1.2 shap==0.46.0 openskill==6.0.1 trueskill==0.4.5 matplotlib==3.9.2 seaborn pyyaml progressbar2
data=panda-source/pandaskill/artifacts/data
runner=benchmarks/reproduction/profiles
for stage in pscore openskill ffa_openskill meta_openskill meta_ffa_openskill meta_ffa_trueskill ewma; do
  python "$runner/pandaskill_paper.py" "$stage" --checkout panda-source --data "$data" --scratch panda-work --output panda-report.json
done
for comparator in playerank perf_index; do
  python "$runner/pandaskill_comparators.py" "$comparator" --checkout panda-source --data "$data" --scratch panda-work --output "$comparator.json"
done
python "$runner/pandaskill_case.py" --checkout panda-source --data "$data" --scratch panda-work --pscore panda-report.json --output panda-case.json
```

## AoE II（#5、#33）

作者所在机构分别列出期刊版、CoG 会议论文及相关的经济学论文。公开预印本给出了如何从个人技能估计任务熟练度、用另一个团队样本估计残差和共同出赛次数。这里在另一段 AoE II 赛季执行该流程。先用 779,753 场单人赛冻结 Elo，再按 2v2、3v3、4v4 分别用 1 月 4–7 日的组队赛得到队员残差，8–11 日拟合最终回归，12 日检验。单人历史为空的队员取参考期单人 Elo 中位数。地图、文明和队友历史只更新到上一个完整比赛日。分别报告预测失衡与真实时长的秩相关，再用相同的整队到达次序和三个阈值比较排队策略。4v4 上引入 TPE 后准确率为 54.90%，单人 Elo 基线为 55.04%。模拟配对的结果只能用模型评分，档案也没有 eAPM。[作者出版物列表](https://www.wiwi.uni-wuerzburg.de/econai/forschung/) · [相关研究的公式](https://arxiv.org/abs/2506.04475) · [公共逐日比赛](https://www.aoe2companion.com/more/api) · [样本覆盖与四个模型的留出结果](aoe-team-effect.json)

```sh
python -m pip install -e '.[neural,parquet]'
mkdir -p aoe-input
python -c "from datetime import date,timedelta; from urllib.request import urlretrieve; from pathlib import Path; first=date(2025,12,1); names=[f'match-{first+timedelta(days=i)}.parquet' for i in range(43)]; [urlretrieve('https://dump.cdn.aoe2companion.com/'+n,Path('aoe-input')/n) for n in names]"
python benchmarks/reproduction/profiles/aoe_team_effect.py aoe-input --output aoe.json
```

## Ghost Recon、ExerQuest、情境评级与 Htrae

| 记录 | 实验和读数 |
| --- | --- |
| #214 Stacked Calibration | 在 13,390 场真实 LoL 对局拟合模拟奖励模型，之后用 100,000 个赛前画像快照构建队列。每一轮按实际选定阵容补人，等候达到 20 轮的优先进入。训练、校准、评估分别为 50,000、25,000、25,000 轮。在同一批均匀日志上下文使用已知动作概率比较五种估值，同时保存各策略在独立队列上的价值。固定五组超参，没有复跑原文的整个超参抽样。 [动态队列结果](dynamic-calibration.json) |
| #215 FunNet | 用作者的秩变换、逐人四维偏好和 0.3/0.7 阈值构造训练目标。11 个 LoL 赛后字段列在指标中。预测特征只使用此前比赛日的资料，缺失回答在损失中屏蔽。四个测试折同时报告赛果、模拟回答及比赛质量排序。 [分折结果](funnet.json) |
| #158、#177 ExerQuest | 复算 60 日实验公开的分类计数和给定 Z 的双侧 p 值。记录了原表 5.4 的一处小计差异。五对搭档的早期试验另列公开构成；逐题资料不足以重算原 ICC 和 Wilcoxon。 [作者博士论文第 3、5 章](https://www.academia.edu/101030931/Player_Matching_using_Personal_Characteristics_for_Asynchronous_Multiplayer_Exergames) · [结果](exerquest.json) |
| #217 FBCS-SRS | 两维玩家和情境因子的受控生成实验，含 2/8/24 种情境、四条 Gibbs 链和一个无情境基线。报告可识别的预测概率误差，避免比较潜在因子的任意旋转。原作的约束抽样器规格仍缺。 [概率恢复](context-recovery.json) |
| #218 Htrae | 用 RIPE Atlas 既有的 IPv4 锚点测量，在 2024-12-01 训练，12-02 检验，每天取 12:00–12:15 UTC。先按无向边留出，跨日测试同时记录未见边、已见边和目的地选择误差。归档 API 的返回顺序和锚点登记资料可变，报告保存本次输入摘要。 [公共归档](https://atlas.ripe.net/docs/apis/rest-api-reference/) · [实测结果](atlas-latency.json) |

```sh
python benchmarks/reproduction/profiles/funnet.py "$data" --output funnet.json
python benchmarks/reproduction/profiles/dynamic_calibration.py "$data" --output calibration.json
python benchmarks/reproduction/profiles/exerquest.py --output exercise.json
python benchmarks/reproduction/profiles/context_recovery.py --output contexts.json
python benchmarks/reproduction/profiles/atlas_latency.py atlas-cache --fetch --output latency.json
```
