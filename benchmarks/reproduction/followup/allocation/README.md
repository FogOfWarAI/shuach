# 队列、角色和队伍分配的复现实验

本目录给出 18 篇论文的新证据。原论文有确切输入的结果包括 #179 的职业比赛、#59 作者的合成池、#129 作者的篮球画像与胜率模型，以及从论文图表提取的案例。下面的命令以本目录为工作目录。项目使用 Python 3.11，绘图数据读取需要 PyMuPDF、Pillow；公开游戏环境需要 PyTorch、pandas、Gym 0.26.2 和 OR-Tools 9.10。完整的逐篇范围与剩余缺口见[复现表](../../../../docs/literature-reproduction.csv)。

## 作者发布的数据与代码

| 记录 | 命令 | 结果与原实验的关系 |
|---|---|---|
| #59 EnMatch | `python enmatch_table8.py ENMATCH enmatch-table8.json` | 固定[作者提交](https://github.com/anonymouss2023/EnMatch/tree/347a27d2f02fd12835a514269330e2e548c623b1)。四个文件各按原附录的两档搜索预算运行 Tier 和 OptMatch，复核返回的每个阵容及其成本。输入是每种规模公开 CSV 的前 1,000 行；上游默认评估路径含未发布的 .csv.easy 后缀，原表所用行号与种子仍缺。另检查每个文件的全部 100,000 个已标注分配，六人规模逐池枚举。 |
| #59 OR-Tools | `python enmatch_ortools.py ENMATCH enmatch-ortools.json` | 按作者 CP-SAT 原实现及八个搜索线程，六人规模的 1,000 个池均跑 2 秒与 120 秒上限并独立证明最优。其余三档各测首六个池的 2 秒预算。多线程限时求解的非最优可行值可能因硬件和调度变化。 |
| #59 PPO | `python ../../allocation/enmatch_training.py ENMATCH enmatch-ppo.json --updates 2 --device cpu` | 两次连续更新各 80 个 epoch，总计 24 个匹配步骤、批大小 32。记录每次参数变化、采样奖励及作者训练日志，无法用训练奖励估计部署收益。原程序设置 300 万步。 |
| #59 GPU PPO | `python ../../allocation/enmatch_training.py ENMATCH enmatch-ppo-gpu.json --updates 4 --device cuda` | 使用 PyTorch 2.7.1+cu128、RTX 5070 独立完成 4 次连续更新、48 步。每次参数 L2 变化为 1.505–1.817。完整程序在该配置下需要约 25 万次更新，按本次平均 334 秒外推，单算更新约 966 天。采样、调度和硬件变化会影响实际耗时。 |
| #129 GloMatch | `python glomatch_search.py GLOMATCH glomatch-search.json` | 使用[作者提交](https://github.com/fuxiAIlab/GloMatch/tree/2f18cc50ce507c3ca2a2b7da40dd8f09ddc6d3b8)的 1,000 个画像、逻辑回归模型、公开预处理及环境。每个六人组穷举有顺序的两个阵容。100 个配对种子，三种策略各在 MMEnv 回放 2,000 场。 |
| #129 独立策略训练 | `python glomatch_policy.py GLOMATCH glomatch-policy.json` | 沿用作者奖励和逐人选取规则，独立设计六个可训练权重，使用策略梯度、后续回报和同批次其他轨迹的基线。800 个训练画像上抽取 1,024 个池，另外 200 个画像测试随机选人、随机解码和贪心解码。使用作者在完整 1,000 个画像上定义的标准化及冻结胜率权重。原论文选人策略权重、训练代码和线上玩家分流仍未取得。 |

## 原图、原表和理论构造

| 记录 | 命令 | 可验证内容 |
|---|---|---|
| #8、#66、#179 | `python published_figures.py LIBRARY match-3241360537.json published-figures.json` | `LIBRARY` 下的 `papers/2026/cinder.pdf` 和 `industry/pdf/cod-ranked.pdf` 以 SHA-256 校验来源。Cinder 用第 5 页的矩形重算区间重叠率，按第 8 页 100 根柱和刻度还原频数，存在绘图精度误差。Ranked Play 用图 2 的像素位置换算 Q25、中位数及 Q75。OpenDota 原始记录核对图 3 的比赛和图 4 的两条领先曲线。[Cinder](https://arxiv.org/abs/2602.17015) · [Ranked Play](https://research.activision.com/publications/2024/12/Call-of-Duty-Matchmaking-Intel-03) · [下载比赛 JSON](https://api.opendota.com/api/matches/3241360537) |
| #48、#101、#178、#204 | `python theory_protocols.py theory-protocols.json` | #48 完成图 5 三种构造和附录算法 2 的独立二项概率检查。#101 允许等待、不同技能组成的单场及多场释放，用占用测度线性规划独立求得 36 个有限容量问题的最优平均成本。#178 按图 2 的障碍与位置计算离散最短路、枚举全部分配。#204 用最短区间和不同代表匹配检查定理 3 的角色约束近似解，原论文给出的动态数据结构复杂度未作实测。 |
| #57、#108、#183、#196、#220 | `python published_cases.py published-cases.json` | CUPID 图 11 的首选位置、MMR 与所有可行的双队角色选择；逃脱游戏表 1 的六人、三队与印刷式 3 的差异；Battlefield 表 A.1–A.2 的中心化曲线；EA 表 1 风险区间下无平局、两类历史的八人配对模型；MechAssault 表 2–4 的 29 项组间方差检验（表 3 的三个媒体限定属性缺群体分母）。#220 组人数由 267 人及公布百分比恢复，均值和标准差有舍入误差。 |

#48 的附录算法 4 用两个完美匹配层核验相邻排名。八次试验各 3,680 轮，所有队员每轮都有对手。#101 复现了定理 3.3 的阈值政策及原文第 3 节允许政策影响到达率的扩展。对 1,176 组有理数参数，直接求和二项奇数概率得到四类均衡。仅贪心 496 组，仅等待 384 组，两者都成立 246 组，无纯均衡 50 组。#183 的表 A.2 模型 II 共有 11 个公布的非零二次项，以表 A.1 观测范围检查驻点和两端极值。

#108 的 `108_figure3` 从表 2 的六列参与者数据复算全部 66 个有定义的 Pearson 系数和双侧 p 值。程序逐格检查图 3 左图显示的 30 个相关系数及右图显示的 12 个 p 值，同时核对两张图隐藏的单元格。全体参与者都知道逃脱游戏，相关系数无定义。其余物体的观察计数未公开。

## PeerWise 原始 RTT

#178 对应的 [PeerWise 项目页面](https://www.cs.umd.edu/projects/peerwise/)列出原始数据，当前下载链接返回 404。从[作者文件的 2023 年快照](https://web.archive.org/web/20230111042520id_/http://www.cs.umd.edu/~lume/files/pl-dest.tgz)可以取得压缩档。运行 `python peerwise_trace.py pl-dest.tgz peerwise-trace.json` 会检查文件散列，读取 824 个域名映射与 184,291 个测量条目，并剔除 43,475 个缺失标记。实验在有完整两两实测 RTT 的 PlanetLab 子集中，按文中人数、组数及偏好分布比较四种策略。每个条件用相同用户与偏好分别运行全部策略，共 640 个条件重复。NR 使用组内第一个单一偏好的用户作为代表，若不存在则取首个有资格的用户。论文使用的 689 个实际地理位置与历史解析仍未公布。

## 四篇原先受阻的方法

`python source_access.py source-access.json` 分别记录出版社与作者页面、Crossref、OpenAlex、Semantic Scholar、GitHub 题名查询及 DataCite 关联标识查询的 HTTP 状态和返回内容。GitHub 和 DataCite 的零命中仅适用于记录的检索式与日期。

| 记录与原题 | 在 Shuach 上运行的实验 | 原始材料的缺口 |
|---|---|---|
| #9 预测等待后优化匹配 | `python wait_transfer.py STARTS.csv.gz wait-transfer.json`。输入来自 [Lichess 月档](https://database.lichess.org/)和[三天提取程序](../../ratings/fenwick_replay.py)。在 3+0、白方 Elo 2200–2999 的棋局上，以同 50 分区间下一次开局是否落在超时内为标签。用前两日训练单调预测器，留出第三天。每批 16 条，平均可用 4 秒，动态规划和固定策略的评价使用相同留出标签。此项为回顾性预算分配，棋局开局时间仅代理排队到达。 | 完整原文、四份原匿名基准、FBST 训练记录、超时标签与现场分流。 |
| #69 MGMatch | `python mgmatch_surrogate.py mgmatch-surrogate.json`。按[作者报告第 21–22 页](https://homepages.ecs.vuw.ac.nz/~yimei/ieee-tf-esco/files/esco-tf-webinar-24.pdf)实现 ReLU 的 big-M 最优标签模型，并执行约束线性恢复。使用 64 个自行生成的非线性目标验证两个求解阶段。每次与所有 63 个可行分配比较，保存三种分数质量的目标遗憾。 | 作者报告公开，ACM PDF 本次返回 403。缺两款游戏的真实参与度标签、图与逻辑特征、超网络参数和线上负载。 |
| #70 PDUMP 混合角色偏好 | `python published_cases.py published-cases.json` 的 `70_transfer`。10 个起始首选位置来自 CUPID 图 11；另行生成负偏好并扰动两个槽位，使用约束分配与固定 FIFO 做 128 次配对对照。 | 正负偏好的真实输入、支付定义、完整 PDUMP 方程及其原案例。 |
| #199 多人云游戏数据中心分配 | `python cloud_transfer.py ATLAS cloud-transfer.json`。使用[RIPE 获取脚本](../../profiles/atlas_latency.py)下载 2024-12-01/02 的两个固定 15 分钟窗口，校验逐文件散列。用第一天实测值选择六人会话和互异服务器，第二天验证最差 RTT，并在四个时限下测满足时限的会话数。每个节点只容纳一个会话，指定租费为 1、2、3 单位。对照固定分组并使用同一服务器优化。 | 会议目录与作者页已核验，原文三页、真实机房容量/租价、渲染策略及作者的网络矩阵仍缺。 |
