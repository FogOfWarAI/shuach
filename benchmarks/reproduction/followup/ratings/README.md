# 评级方法的补充复现

以下命令在本目录运行，先安装本项目。大写路径由运行者填写。所有模型只用训练数据拟合，在线评估在观察当场结果前预测。保留公开匿名个体的聚合指标、样本量和原文件校验和。

Windows 的数值实验使用 Python 3.11.3、NumPy 2.4.6、SciPy 1.17.1、pandas 2.3.3、scikit-learn 1.8.0、Numba 0.65.1、Matplotlib 3.11.0、PyTorch 2.4.1 CPU 和 trueskill 0.4.5。原生 C++ 与 Stan 另在 Linux 中执行。下面命令中的环境变量赋值采用 POSIX shell 语法。

## 作者程序与原始材料

**2 · DD-Elo。** 使用[作者代码 2136c66](https://github.com/Aquila-zhou1/DD-Elo/tree/2136c66fbae8735e450e3caedaf46baaf6a1e1b5)和[作者数据集](https://huggingface.co/datasets/tyzhou-cs/DD-Elo-Data)。下载该数据集 cache/game_data.csv、cache/player_dict.pkl，传给最后两个位置参数。脚本先校验 SHA-256，再使用发布的缓存格式。WORK 使用空目录，只放所选 1,000 人的全部切片。固定 PYTHONHASHSEED=0 和 Python 随机种子 20261206，Matplotlib 使用非交互后端。单次运行的首次 DD 轨迹计算缓存在内存中供三个原驱动共用。绘图适配 Matplotlib 新版的 tick_labels 名称。原驱动遇到 #0、#-0 格式的 CPL 会按其异常处理逻辑跳过对应片段。额外两个报告分别把这两个记号视为 0 或 3000 来检验缺失处理的影响。

```sh
python dd_sections.py MANIFEST.json WORK/data/processed --fetch-manifest --players 1000
PYTHONHASHSEED=0 python dd_analysis.py DD_ELO WORK GAME_CACHE PLAYER_CACHE --output dd-analysis.json
PYTHONHASHSEED=0 python dd_analysis.py DD_ELO WORK GAME_CACHE PLAYER_CACHE --mate-cp 0 --output dd-mate-0.json
PYTHONHASHSEED=0 python dd_analysis.py DD_ELO WORK GAME_CACHE PLAYER_CACHE --mate-cp 3000 --output dd-mate-3000.json
```

**14 · Hidden Elo。** 以 OpenFHE 1.6.1 编译[作者的默认 128 位构建](https://github.com/UnoriginalOrigi/mm_elo_HE)，按连续更新计数验证输出。密钥和对手抽样使用作者程序的随机性，误差在不同运行间有差异。

```sh
OMP_NUM_THREADS=4 ./matchmake 100 > hidden100.log
python ../../ratings/hidden_accuracy.py HE_RELEASE.zip hidden100.log --output hidden100.json
```

100 次连续更新中，前 51 次的绝对误差均低于 0.01。从第 52 次起的 49 个值均约为 3.549×10¹⁵⁸。单次随机运行的这段失稳使全程均值达到 1.739×10¹⁵⁸。

**21 · 高斯匹配。** 修订版图 3 用 50 步、五个群体规模，粒子每轮随机组成不重叠的两人组。计算在 N≥1000 的群体上拟合的 RMS 斜率。图 4 求固定点。图 2 的成本常数及图 5 未指定的扰动参数记录在 JSON 中。[修订版正文与图表](https://arxiv.org/html/2512.22038v1)

```sh
OPENBLAS_NUM_THREADS=1 python gaussian_figures.py --output gaussian-figures.json
```

**22 · Rummy。** 用[原模拟器](https://github.com/purushottam-saha/Rummy)的 13 张手牌、1 副牌、1 张印刷鬼牌、至多 50 轮规则。输出包含所有局汇总、首个有向配对轮次和整批轨迹哈希。论文每个有向配对 4,500 场，下面保存的是每个有向配对 100 场。

```sh
python ../../ratings/rummy_games.py RUMMY --workers 4 --repetitions 100 --output rummy-100.json
```

**24 · MOVDA。** 使用同一份 [Kaggle v227 的 game.csv](https://api.kaggle.com/v1/datasets/download/wyattowalsh/basketball/csv%2Fgame.csv?datasetVersionNumber=227)、[sublee 的 glicko2.py](https://github.com/sublee/glicko2) 与 trueskill。用 70%/20%/10% 按时切分，验证段选择参数。冷启动对每一队分别在测试开始时重置该队，保留其余队当时的评级。稳定值取末 200 个联赛时点的均值，连续到末场都在 ±20 以内记作收敛，同时记录联赛场数、该队出场数和末场仍未收敛的队伍。原文报告 34 队，本快照留出段有 30 队。

```sh
python nba_controls.py GAME_ZIP GLICKO2.py --output nba-controls.json
python nba_cold_start.py GAME_ZIP ../../ratings/nba-margin.json --output nba-cold-start.json
```

**31 · FFA 模拟。** 取[作者仓库 74a9a26](https://github.com/ImMilovich/Glicko2-FFA/tree/74a9a266ae41317777c804dedad4525477e1189a)中的 Glicko2 FFA Multi Sims.py 及 [glicko2.py](https://github.com/sublee/glicko2)。每种更新与排序独立运行 25 次。每人达到 50 场后记录终点。忽略中间绘图，只保留不参与结算的终点统计。以标准化的 Gauss–Hermite 积分计算作者的获胜概率，每次检查概率归一化。积分在两人时有解析解。报告使用论文 τ=.5。作者公开的模拟器对 KPI 分布做过修改。

```sh
python ffa_series.py "Glicko2 FFA Multi Sims.py" GLICKO2.py --scratch FFA_TEMP --workers 8 --output ffa-series.json
```

**63 · 等级深度和运气。** 取[作者包的 src 与 data/match_lists](https://github.com/maxjerdee/pairwise-ranking)，在 Linux 安装其依赖、PyStan 3.9.1 和 C++ 编译器。Stan 代码、样本参数和输入的校验和见报告。足球的 2,204 个 latent scores 造成 4 条完整链的 PyStan DataFrame 构造超出本机内存；4 份缓存已完成采样并逐条校验为恰好一万条 retained draws。下面的第二条命令从同一次配置的四条链流式汇总 alpha、beta 和发散数。其他五个网络按 4 链、每链 500 保留抽样计算。SHUACH 的 50 次 CV 在同一 12 个网络上按场留出 20%，用训练集 logistic-prior MAP Bradley–Terry 对照中性预测。未跑完整后验预测的 CV。

```sh
python sports_hmc.py RANKING soccer --chains 4 --draws 10000 --output soccer-dataframe.json
python stan_chains.py RANKING/data/match_lists/soccer.txt CHAIN1.jsonlines.gz CHAIN2.jsonlines.gz CHAIN3.jsonlines.gz CHAIN4.jsonlines.gz --output soccer-stan.json
python sports_hmc.py RANKING business_depts cs_depts history_depts chess tennis --chains 4 --draws 500 --output human-stan.json
python sports_hmc.py RANKING dogs mice sparrows hyenas monkeys baboons --chains 4 --draws 10000 --output animal-stan.json
python ranking_cv.py RANKING/data/match_lists --output ranking-cv.json
```

动物网络每项保留 40,000 次抽样。按图 2a 的均值定义，dogs、mice、sparrows、hyenas、baboons 的 β 依次为 8.711、26.147、11.690、65.853、13.227。这五个输入的个体数与对局数均与表 I 相符。作者发布的猴群输入有 2,980 场，表 I 为 2,930 场。sparrows 和 hyenas 的结果与表 I 的 22.92、100.58 差距较大，读数需同时参考报告中的后验分位数。

**72 · 序数势评级。** 取[被原论文引用的 NeurIPS 补充数据](https://proceedings.neurips.cc/paper/2020/file/ca172e964907a97d5ebd876bfdd4adbd-Supplemental.zip)、[MaxIn-Elo 数据镜像](https://github.com/yanxue7/MaxIn-Elo)和[原论文引用的基线](https://github.com/QB3/discrating)。原始补充包中有九个矩阵，脚本仅识别还原 NumPy 数组所需的 pickle 类型并导出 NPY。两个小矩阵与镜像逐值相等，另外七个镜像只有原矩阵的一个 100 人子集。对每组人数、每个种子固定相同的训练与留出划分，抽掉两个方向，只在非零对局上计符号正确率。三种规模饱和时相同的实验只运行一次，合计 72 个不同的小预算实验。完整预算的 Kuhn 对照使用全体 64 名策略。SHUACH 估计未观测项的选择器与作者代码的对应关系尚未核实。

```sh
python published_payoffs.py NEURIPS_SUPPLEMENT.zip MAXIN/src/games ORIGINAL_GAME_DIR --output payoff-inputs.json
python ordinal_matrix_grid.py ORIGINAL_GAME_DIR --epochs 500 --output ordinal-original-grid.json
python ordinal_matrix_grid.py MAXIN/src/games --epochs 500 --output ordinal-grid.json
python ordinal_gpu.py ORIGINAL_GAME_DIR/Kuhn-poker.npy --epochs 60000 --seeds 1 2 3 --output ordinal-kuhn-gpu.json
python ../../ratings/ordinal_game.py ORIGINAL_GAME_DIR/Kuhn-poker.npy --epochs 120 --seeds 1 2 3 --output ordinal-kuhn-check-cpu.json
python ordinal_gpu.py ORIGINAL_GAME_DIR/Kuhn-poker.npy --epochs 120 --seeds 1 2 3 --output ordinal-kuhn-check-gpu.json
python ../../ratings/ordinal_controls.py DISCRATING ORIGINAL_GAME_DIR/Kuhn-poker.npy --output kuhn-controls.json
```

Kuhn 全预算驱动在 RTX 5070、PyTorch 2.7.1+cu128 单精度运行，关闭 TF32。它复用 CPU 初始化与每一步的 CPU 随机置换，将反对称矩阵的绝对值只在上三角求基函数，再镜像并施加原符号。零输入处的基函数只计算一次。CUDA Graph 重放同一个 Adam 更新，学习率在第 2,001 步从 10⁻⁴ 改为 5×10⁻⁶。每个种子核对初始前向值和完整梯度。另用原 CPU 驱动和 GPU 驱动分别训练 120 步，三个种子所有训练、留出、全矩阵准确率及样本数逐项相同。

**106 · 图嵌入 Elo。** ATP 沿用已核查的[ATP 历史镜像](https://github.com/stakah/tennis_atp)，十个重叠窗口用两年训练、两年在线排名。CS:GO 使用[论文引用的结果与名单表](https://www.kaggle.com/datasets/mateusdmachado/csgo-professional-matches)，以系列赛为单位，要求双方各有五个互异的已知球员，按日期和 match_id 排序。CS1 使用 2015-12 至 2016-12，CS2 使用 2019-02 至 2020-02，各含十三个连续月。原文只列出了起止年份。测试中新成员采用各模型训练结束时评级的平均值。两组实验均使用 gensim 4.4.0，五个嵌入随机种子，训练与测试都按选手更新。

```sh
PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 python atp_windows.py TENNIS_ATP --output atp-windows.json
PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 python cs_windows.py CSGO.zip --output cs-windows.json
```

**112 · 主动选择 Elo。** 用[作者的六个传递矩阵、五种算法](https://github.com/yanxue7/MaxIn-Elo)。每个格 2,000 个对局、种子 1–5。按作者 Py3 与 sklearn 旧版接口对应关系处理 time.clock 和无罚项逻辑回归。逐格保存按种子排序的终局倒数名次和累积遗憾；方法参数来自 run_tune.py。第二条命令执行四种对照的全部超参数。MaxInELO 的全部 180 组参数可用同一入口的 --full --methods MaxInELO。

```sh
OPENBLAS_NUM_THREADS=1 python maxin_grid.py MAXIN --output maxin-grid.json
OPENBLAS_NUM_THREADS=1 python maxin_grid.py MAXIN --full --methods random RGUCB DBGD MaxInP --output maxin-control-grid.json
OPENBLAS_NUM_THREADS=1 python maxin_full.py MAXIN/src/games maxin-grid.json --output maxin-main-grid.json
OPENBLAS_NUM_THREADS=1 python maxin_checks.py MAXIN maxin-main-grid.json --output maxin-crosscheck.json
python maxin_summary.py maxin-main-grid.json maxin-control-grid.json --output maxin-summary.json
OPENBLAS_NUM_THREADS=1 python maxin_grid.py MAXIN --melo --output maxin-interactions.json
```

传递游戏的完整结果合计 1,248 个参数格、6,240 次运行。MaxInELO 的各 180 个参数按相同初始对局、MLE 及后续 Bernoulli 随机序列计算。Numba 专用内核保留原代码的候选扫描次序与梯度参照值。每个游戏的五个种子均对照直接执行作者代码的基准格，另在每个游戏各选一个其他参数格，逐种子核对倒数名次和累积遗憾。`maxin-summary.json` 分别列按平均倒数名次和按平均遗憾选择出的参数，两种选择均使用这组模拟数据。八维 mElo 另列直接运行的固定参数实验。

**159 · H-SVR。** 使用[论文](https://jmlr.org/papers/v21/13-561.html)的两种共享标签结点、单位球员贡献、μ/n=16，SVR 取 C=1、ε=.1。产品接口是 gamematch.models.hypernode_svr.hypernode_svr_skills。稀疏 Schur 补仅计算训练标签对应的伪逆列，回归测试校验满秩与奇异情形。公开 SmallTeam 上按既有 H-ZGL 报告的 90 个划分与哈希，对照[论文引用的 Hamilton skills](https://pypi.org/project/skills/0.3.0/)。TrueSkill 采用文中 μ=25、σ=8.33、β=12.5、τ=.25 及库默认 draw probability=.1。Elo 更新每个对手对决后取平均，此合成约定的作者原代码未发布。预测任何未见玩家均使用训练均值。

```sh
python hypernode_svr.py Halo2-SmallTeam.objml --output hypernode-svr.json
python -m pip download --no-deps skills==0.3.0
python halo_controls.py Halo2-SmallTeam.objml skills-0.3.0-py2.py3-none-any.whl --output halo-controls.json
python tennis_doubles.py atp_matches_doubles_2009.csv atp_matches_doubles_2010.csv atp_matches_doubles_2011.csv skills-0.3.0-py2.py3-none-any.whl --output tennis-doubles.json
```

双打另取 [Sackmann 历史巡回赛快照](https://github.com/azhou5849/tennis-atp-sackmann-data)。按赛事开幕日取 2009 年 1 月至 2011 年 9 月，保留四名选手身份完整、逐盘比分足以判断终场的 3,568 场。温网有 72 场净胜三盘，部分源记录将这些场次的 best_of 填为 3，按逐盘完成情况核实。按论文给 H-ZGL、H-SVR 使用净胜盘数，给 Hamilton TrueSkill 与成对 Elo 使用胜负。四种模型均使用相同 9×10 个拆分。

**189 · 跨模式迁移。** 按[微软公开 Halo 2 记录](https://github.com/dotnet/mbmlbook/tree/main/src/3.%20Meeting%20Your%20Match/Data)中的团队名单与分数，在 SmallTeam、LargeTeam 内分别比较三个变体，一种模型共享基础技能，第二种为每个变体独立训练相同的模型，第三种只预测训练集频率。较晚 20% 区间逐局先评分、后更新。跨模式方差分解设为基础 1.44、偏移 .16。原 Halo 5 遥测及其离线学习过程未公开。

```sh
python halo_modes.py Halo2-SmallTeam.objml Halo2-LargeTeam.objml --output halo-modes.json
```

**216 · Weng–Lin。** 下载[作者 C 发布包](https://www.csie.ntu.edu.tw/~cjlin/papers/online_ranking/rank-1.03.zip)以及上述微软的四个原始 XML。在 Linux 下从源代码编译默认与替代 γ 两个版本，再单独改动作者给定的 RARE_CASE 编译常数来评价新手阈值 5/10/20/40。对全体、难例和新手分别记录正确和总对数。新手阈值的出现次数不包括当前对局。

```sh
python weng_tables.py rank-1.03.zip Halo2-{FreeForAll,HeadToHead,SmallTeam,LargeTeam}.objml --output weng-tables.json
```

**219 · 全历史评级。** 取[作者 C++ 源文件](https://github.com/Remi-Coulom/WHR)的 ZIP 和 [KGS 强手年档](https://www.u-go.net/gamerecords/)，2001–2007 各一个压缩包。已知结果、双方不同、HA=0、KM=6.5 的对局才纳入；所有 6.5 贴目对应作者适配器的同一个固定类别。使用表 1 的日期区间、先验和每日方差。两个模型在某日所有比赛预测完毕后才获得当天结果。C++ 模型取得整个用户词表以分配空间，只按时序调用 AddGame 输入对局。档案缺全站 rated 状态与完整清单。

```sh
python kgs_archive.py WHR.zip KGS-200?-19-*.zip --output kgs-archive.json
```

**221 · 历史棋力。** 从 [PGN Mentor](https://www.pgnmentor.com/files.html)下载下列六个棋手的归档，按日期、双方、结果、去除注释的着法去重，限定 1850–2006。使用 trueskillthroughtime 1.1.0 跑年度批次；初始 μ=1200、σ=400、β=480、和棋概率 .303。分别报告固定技能、年漂移 60 的前向证据和平滑逐事件证据。原论文的 ChessBase 快照另需授权。

```sh
python champions.py Alekhine.zip Capablanca.zip Fischer.zip Kasparov.zip Lasker.zip Steinitz.zip --output champions.json
```

## 核对结果

在本目录执行 `python verify_results.py`。该命令从逐种子、逐折及逐次更新指标重算汇总，核对预算和文件路径。
