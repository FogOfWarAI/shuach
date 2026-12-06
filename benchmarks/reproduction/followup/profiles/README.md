# 原始数据回放和 SHUACH 迁移实验

## 原任务、替代输入与对照

下表的每个脚本都支持 `--output FILE.json`。在本目录运行，输入依照表中顺序传入。源数据或权重有版本变化时，以已发布 JSON 中的数据散列为准。

| 文献 | 复跑脚本和输入 | 验证范围 |
| --- | --- | --- |
| #3 | `mario_levels.py MARIO.zip`，需要 NetworkX。[作者数据与代码](https://zenodo.org/records/20844868) | 作者物理验证器在完整 15 个原关、85 个改关和 85 个片段上分别通过 12、63、71 个。SHUACH 在相同地图限制可跳距离，衡量可达性。[原协议与适配](mario-levels.json) |
| #11 | `scorecard_ocr.py PLAYERS.zip MODEL.onnx`，使用 rapidocr_onnxruntime 1.4.4 中的 ch_PP-OCRv4_rec_infer.onnx 和 onnxruntime 1.23.2。[CS:GO 数据](https://www.kaggle.com/datasets/mateusdmachado/csgo-professional-matches) | 真实击杀等三个字段渲染为 100 张合成计分行。在原分辨率，整行识别与按列裁剪的字段准确率为 16.67% 和 99.67%。缺真实截图与教练建议评分。[字段及分辨率结果](scorecard-ocr.json) |
| #13、#74 | `identity_controls.py LICHESS_2013_01.pgn.zst`。[Lichess 档案](https://database.lichess.org/) | 在 55 位隔离玩家中合成来源互换。监督模型召回率 58.18%，同一人连续窗口的误报率 34.55%。没有真实代练标签。[身份替换对照](identity-controls.json) |
| #51 | `rocket_opportunities.py SHOTS_DIRECTORY`，使用指定提交的 data/shots，脚本按完整文件名排序取前 120 个 CSV 并校验清单。[Rocket League 回放](https://github.com/sertalpbilal/rocket_league_analytics/tree/60bc32c6b0bc1b3e064ccc48a17bd915df13c04f/data/shots) | 28 场留出包括 4,025 次有完整字段的触球以及 350 次标记射门。触球进球对数损失从距离基线 0.1298 降到含防守位置的 0.1246。[两种机会定义](rocket-opportunities.json) |
| #58 | `chess_partners.py TABLE_DIRECTORY`，需要 python-chess。将 3-4-5-wdl/KRvK.rtbw 和 3-4-5-dtz/KRvK.rtbz 放入同一目录。[Syzygy 表库](https://tablebase.lichess.ovh/tables/standard/) · [作者代码](https://github.com/CSSLab/senior-partner-chess) | 比较两种给搭档报棋种的策略。在 180 个确切可胜残局中，搭档棋种内以 80% 概率取最优着时，按单一最优着报棋种将杀 122 局，按搭档期望报棋种将杀 79 局。[两种搭档强度](chess-partners.json) |
| #79 | `player_awards.py IPL.zip`。[Cricsheet IPL 比赛资料](https://cricsheet.org/matches/) | 留出 475 场带明确奖项的板球赛。只凭击球的最佳球员首选命中率为 43.37%，加入防守与投球为 55.05%，再加球队胜负为 64.42%。[逐项对照](player-awards.json) |
| #98、#145 | `action_patterns.py LICHESS_2013_01.pgn.zst`。[Lichess 档案](https://database.lichess.org/) | 真实动作序列用于棋力分档和七日回访两种任务。留出棋力分档的 AUC 从 0.566 升至 0.587，但对数损失变差。风格及其转移也没有改善回访预测。[玩家隔离与分任务结果](action-patterns.json) |
| #123、#149、#194 | `puzzle_progression.py candy_crush.csv cookie_cats_original_order.csv`。[Candy Crush](https://github.com/ryanschaub/Level-Difficulty-in-Candy-Crush-Saga) · [Cookie Cats](https://github.com/ryanschaub/Mobile-Games-A-B-Testing-with-Cookie-Cats) | 26,238 次留出尝试上比较关卡和玩家历史。另在 90,189 名随机分组玩家中，进度门槛后移十关的七日回访差为 −0.82 个百分点，95% 区间 [−1.33, −0.31] 个百分点。[观察性选关与随机干预](puzzle-progression.json) |
| #163、#172 | `execution_controls.py`，默认种子 163172、192 位模拟玩家。 | 用相同 90 次观察预算比较只看任务结果和加上纯决策、纯执行测试。另在 43,200 个新动作上交叉检查预测。已知意图时估计执行噪声尺度的平均绝对误差为 0.083。[参数恢复与留出](execution-controls.json) |

#191 已因缺少玩家数据从离线实验中排除。作者公开了 Paradox 的技能链。要检验 SHUACH 玩家的实际习得次序，还缺玩家录像、同步思维报告和独立编码。地图可达性只检验规则允许的动作顺序。[作者案例和研究程序](https://www.khoury.northeastern.edu/home/scooper/index_files/pub/horn2017adapting.pdf)

## 多人排名与行为评级

#95、#126、#133 的 PUBG 实验从五个完整分片选取按时间排序的 75,000 场单人赛和 25,000 场双人队比赛。进入模型的特征和评分只使用本局之前的信息。原始取样名单未发布，这里的选取规则、数据散列、三种人群和并列处理均随指标保存。[数据与入组人数](pubg-cohorts.json) · [单人排名](pubg-solo.json) · [双人队排名](pubg-duo.json)

- 九种单人行为指标与 Elo、Glicko、TrueSkill 和随机打平对照。另按前十次或前百次出场检验目标玩家自己的名次误差，并记录两组各五人的平均特征轨迹。逐局整队得分与指定玩家的出场误差使用不同分母。[分场次轨迹](pubg-trajectories.json)
- 三种评级各自回放 SUM、MAX 和 MIN。高分表示更好的预期名次。TrueSkill 的多队因子图与公共包在 24 个案例中比较了均值与标准差，包含平局与一至五人的队伍。[数值核验](rating-graph-check.json)
- 排名增益按绝对误差计算。分母使用完美命中时的折扣和，或使用本局实际增益理想排序后的折扣和，两种读数均报告。例如单人 Elo 全体的结果为 0.0854 和 0.5650。原文没有给出产生表格的 IDCG 代码。只有名次的双人局以队伍获胜近似个人存活，记录缺少每名玩家的死亡标志。[原指标公式](https://arxiv.org/abs/2008.06787)
- PUBG 对十项玩家特征做标准化，再对技能与策略的六项指标提取两个主成分、作 promax 斜交旋转，最后拟合累计 logit。用前段初始化、五段连续留出，同期比较等权、重估与刊载系数。原权重的训练样本可能与新划分重叠。[双人队回放](pubg-duo.json)
- #95 找回 HaloFit 的 60,864 条原始选手行。字段字典将 Slayer 的平均存活时间记作时长，将 CTF 的专用统计记作夺旗。保留完整的两队各四人和每队一致的赛果后，分别有 2,310 场与 1,805 场。同一五段留出上，原表权重的胜负准确率分别为 60.55% 和 62.59%。[HaloFit 回放](halo-behaviour.json) · [旧站资料页](https://web.archive.org/web/20130929143640/http://halofit.org/resources.php)
- #126 的 LoL 来自论文引用的 Harvard Dataverse。重放 52,000 场，共 312,498 位玩家。CS:GO 的候选档案在清理后有 26,347 场完整比赛，取首 26,000 场、4,910 位玩家。论文只给出 Kaggle 平台和约数。两队相同预测计半分。[两队比赛与 CS:GO 行为模型](team-games.json) · [LoL 原数据](https://doi.org/10.7910/DVN/B0GRWX) · [CS:GO 数据](https://www.kaggle.com/datasets/mateusdmachado/csgo-professional-matches)

从仓库根目录运行，`PYTHONPATH=src` 或先安装 SHUACH。PUBG 驱动另需 DuckDB、Numba、PyArrow。数据下载约 2 GB，展开、排序和数据库缓存另需数十 GB 磁盘。以下 `OUT` 指向要保存结果的目录。

```sh
P=benchmarks/reproduction/followup/profiles
python "$P/pubg_archive.py" "$PUBG"
python "$P/pubg_cohorts.py" "$PUBG" --output "$OUT/pubg-cohorts.json"
python "$P/pubg_rank.py" "$PUBG" 1 --output "$OUT/pubg-solo.json"
python "$P/pubg_rank.py" "$PUBG" 2 --output "$OUT/pubg-duo.json"
python "$P/pubg_trajectories.py" "$PUBG" --output "$OUT/pubg-trajectories.json"
python "$P/check_rating_graph.py" --output "$OUT/rating-graph-check.json"
python "$P/halo_behaviour.py" "$HALO_COMPLETE_ZIP" --output "$OUT/halo-behaviour.json"
python "$P/team_games.py" "$DATAVERSE_CSV" "$CSGO" --output "$OUT/team-games.json"
```

`HALO_COMPLETE_ZIP` 是 HaloFit 资料页的 complete.zip，`DATAVERSE_CSV` 是 Dataverse 原文件 3036290。将 Kaggle 的 players.csv 和 results.csv 单文件 ZIP 分别保存为 `$CSGO/csgo-players.zip` 与 `$CSGO/csgo-results.zip`。[HaloFit 原数据包](https://web.archive.org/web/20160611005932id_/http://halofit.org/datasets/complete.zip) · [Dataverse 文件](https://dataverse.harvard.edu/api/access/datafile/3036290?format=original)

## 从论文任务迁移到可观测的结果

| 论文贡献 | SHUACH 的改动与同条件验证 |
| --- | --- |
| AoE II 队员效应和机械技能 | 在 1,000 场较早对局提取玩家发出的 1,110,211 条命令，排除自动生产完成事件。在后续队伍中找到 505 位同一账号。操作率、已知玩家数与单人 Elo 在同一批比赛比较。作者的确切 eAPM 定义和到达流仍缺。[操作记录及消融](aoe-commands.json) · [OCEL 原库](https://zenodo.org/records/13365584) |
| ExerQuest 人格配对 | 对作者博士论文表 5.1 和 5.2 的人数与均值做交叉复算。30 天享受度由两组均值合并为 5.06，正文总表列 4.59。迁移实验用历史游戏风格解释 30 天内再次同队的概率，搭档日留出 83,588 条，相对配对频率的损失差 95% 区间跨零。[原表核对](exerquest-tables.json) · [留出结果](transfer.json) · [作者博士论文](https://doi.org/10.22215/etd/2021-14932) |
| Ghost Recon 的策略价值和满意度 | 五种模型各做三次参数抽样，比较五个估值器在同一模拟队列中的误差。另用首四分之一数据冻结模拟满意度量表，比较身份、历史和两者结合。真实胜负与模拟回答分别评分。[策略误差](stacked-families.json) · [身份及特征消融](frozen-funnet.json) |
| 场景条件技能与网络延迟 | ATP 按场地拟合玩家因子，2014 年冻结测试 2,783 场。RIPE 用前一天的链路训练，次日评估 2/5/8 个候选及 1/2 次探测预算，同时报告 75 ms 达标率与额外延迟。[场地技能](surface-skill.json) · [链路选择](atlas-selection.json) |
| 从地图视频与局内事件判断优势 | LoL 排位的原始存档给出逐分钟坐标。用位置代替小地图像素，用两分钟内胜率差代替单动作估值。在分离的赛区上与资源差基线比较；15 分钟资源基线损失 0.4587，加位置后为 0.4604。[跨赛区时点结果](spatial-slices.json) |
| 聊天与团队表现 | 使用 Dota 2 公开全局聊天，在进行到 5/10 分钟的对局上比较发言量、词分布与训练集胜率。10 分钟加入词汇后损失由 0.6911 升至 0.6934。[聊天消融](chat-transfer.json) |
| 关卡难度与分数预测 | 将对手的赛前胜率按训练分位数划为五档，预测个人有上界的击杀数。逐阈值玩家与对手评级的排序概率得分为 0.12249，单用位置的曲线为 0.12373，双域因子机为 0.12457，越低越好。[分数预测](opponent-difficulty.json) |
| 英雄阵容推荐与赛前预测 | 遮蔽已完成阵容中的一个英雄，在 14,736 个留出位置上，位置频率和加入队友共选规则的 Top-5 分别为 36.28% 和 41.01%。另一任务在最终阵容已知时预测比赛胜方，两项任务独立评分。[阵容补全](masked-draft.json) · [胜负预测](transfer.json) |
| 联赛分层与回放输入 | SkillCraft1 有 3,395 条带真实段位的 SC2 回放摘要。在同一五折上，只用 APM 的多分类损失为 1.5217，加上快捷键、感知动作周期和经济指标后为 1.4396。数据未提供可用于按人隔离的标识。[段位消融](replay-league.json) · [UCI 数据](https://archive.ics.uci.edu/dataset/272/skillcraft1+master+table+dataset) |
| 纵向学习与流失预测 | 用十个比赛日的历史水平与变化预测之后十日的观测表现，留出 2,526 段。另一任务按 30 天随访，在 3,996 段上预测是否再次出现，加入表现历史后的损失为 0.2105，间隔和经验基线为 0.2163。[未来表现及再次出场结果](learning-curves.json) |
| 棋力条件着法与反向测强 | 使用 Maia-2 作者 blitz 权重在 529 局的 2,116 个位置预测下一着，并保留固定等级和合法着法均匀对照。SHUACH 用四个已发生着法在两种棋力假设下的似然判别高低分档，预测时隐去实际双方等级，AUC 0.803。适用范围为所选等级与已走满 29 个半回合的 3+0 对局。[双任务结果](move-likelihood.json) · [作者实现](https://github.com/CSSLab/maia2/tree/f2a55e6d616907c092aad73cde7db9fbcb863515) |

```sh
python "$P/transfer.py" "$PANDA" --output "$OUT/transfer.json"
python "$P/opponent_difficulty.py" "$PANDA" --output "$OUT/opponent-difficulty.json"
python "$P/masked_draft.py" "$PANDA" --output "$OUT/masked-draft.json"
python "$P/learning_curves.py" "$PANDA" --output "$OUT/learning-curves.json"
python "$P/replay_league.py" "$SKILLCRAFT_ZIP" --output "$OUT/replay-league.json"
python "$P/spatial_slices.py" "$CHALLENGER" --output "$OUT/spatial-slices.json"
python "$P/chat_transfer.py" "$DOTA" --output "$OUT/chat-transfer.json"
python "$P/move_likelihood.py" "$LICHESS_2013_01" "$MAIA_WEIGHTS" --output "$OUT/move-likelihood.json"
python "$P/aoe_commands.py" "$OCEL_SQLITE" "$AOE_PARQUET" --output "$OUT/aoe-commands.json"
python "$P/exerquest_tables.py" --output "$OUT/exerquest-tables.json"
python "$P/stacked_families.py" "$PANDA" --output "$OUT/stacked-families.json"
python "$P/frozen_funnet.py" "$PANDA" --output "$OUT/frozen-funnet.json"
python "$P/surface_skill.py" "$ATP" --output "$OUT/surface-skill.json"
python benchmarks/reproduction/profiles/atlas_latency.py "$ATLAS" --fetch --selection --output "$OUT/atlas-selection.json"
python "$P/source_access.py" --output "$OUT/source-access.json"
```

`PANDA` 为含 `raw` 及 `preprocessing` 的 PandaSkill 原始发布目录，`CHALLENGER` 为七赛区的 endpoints JSON 和 timelines CSV。将 Dota 的 chat.csv 和 match.csv 单文件 ZIP 保存为 `$DOTA/dota-chat.zip` 和 `$DOTA/dota-match.zip`。棋类需安装上述固定提交的 Maia-2 及其依赖，作者加载器在指定目录校验权重。ATP 使用 2010–2014 年年度 CSV。AoE 需 2025-12-01 至 2026-01-12 的日档及完整 OCEL SQLite。原始聊天、玩家标识、问卷、模型权重及逐场记录保留在输入目录；仓库保存汇总值、数据散列与实验脚本。[PandaSkill](https://github.com/PandaScore/PandaSkill/tree/41dc6423d95fdfc9e7f927018e7fbcf189555b5) · [七赛区资料](https://github.com/szhan/game-on/tree/fe9c411a296a29c76c580d1a5a138fb30bc82dae/example_data) · [Dota 2](https://www.kaggle.com/datasets/devinanzelmo/dota-2-matches) · [Lichess](https://database.lichess.org/) · [ATP](https://github.com/JeffSackmann/tennis_atp)
