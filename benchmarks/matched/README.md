# 同条件离线对比

[查看两张完整主表](results.md) · [合成决策复跑与置信区间核验](decision-audit.md) · [Shuach 技术报告（PDF）](technical-report/Shuach-Technical-Report.pdf)

[英雄阵容主表](heroes.tex)和 [Overwatch 评级主表](ratings.tex)报告测试负对数似然（NLL），数值越小越好。英雄表保留原有七个模型，新增五个模型。评级表的三个评级基线和校准先验均已重跑。逐种子测试指标、验证选轮、预测摘要哈希、切分指纹以及配对区间见[结果文件](results.json)。原主表的配置、基线 NLL、数据来源和下载哈希见[参考记录](reference.json)。

## 英雄阵容

NAC Dota2018 和 NAC LoL 沿用种子 0 的阵容分组切分（80% / 10% / 10%）。同队成员换序和两队互换得到相同组号。UCI Dota2 使用官方测试集，训练文件按组划出验证集并清除与测试集重叠的组。所有模型仅使用赛前已知的两队英雄，词表仅在训练集拟合。复核时用原主表归档的适配器重新计算三份数据的训练、验证、测试行号／组号／标签指纹，并复拟合逻辑回归作为配对对照。

五个新增模型均用种子 0–4、Adam、学习率 0.001、权重衰减 0.0001、批大小 2,048。验证 NLL 选轮，耐心值 5，最多 30 轮，训练集与评估集均全量使用。新增模型运行在 RTX 5070；原表记录各模型的 CPU 或 MPS 环境，其中 NeuralAC 有单独的 50 轮、每批 1,024 场配置。

| 新增模型 | 在本表中的训练与输出 |
| --- | --- |
| Signed Hero | 两队共享英雄系数，带阵营截距，二元交叉熵。 |
| Set Transformer | 两队共享自注意力编码器，每头宽 20，共两头，以学习查询汇聚队员，二元交叉熵。 |
| GAE | 英雄个体项、队内协同与跨队克制双线性项，嵌入宽 20，二元交叉熵。 |
| NRT | 四层、宽 64 的阵容强度网络，以两队强度之差预测胜率，训练用概率均方误差。 |
| NCT | 同一总预算内先训练 NRT 至多 15 轮，恢复验证最佳 NRT 并冻结，再训练 27 类反制残差至多 15 轮。两阶段各自早停，未用轮数不转移。基础胜率加残差后裁剪到 [10⁻⁷, 1−10⁻⁷] 计算 NLL。 |

## Overwatch 玩家评级

同一导出经过滤与去重保留 58,211 场 6v6 对局。以记录时间为开赛代理时刻，结果在开赛时间加时长后交付。每次预测只使用交付时间严格早于该次预测的结果；相同交付时间按行号排序。校准只使用跨入测试前已结束的验证局。三分类标签依次为蓝队负、平、胜。四种评级分别比较跨模式共享和按竞技／非竞技模式独立维护状态；两种情况下校准均可见模式。

PIE 使用论文的队内注意力与个人加权求和，两个队伍分数之差作为校准输入。适配部分为零向量冷启动、每个已交付结果做一次无动量 SGD 更新（步长 0.01、宽 8、一层），平局给两队各 0.5 的更新目标。与 Elo、TrueSkill 和 OpenSkill（Plackett–Luce）一样，最终的负／平／胜概率由同一形式的验证集多项逻辑回归产生，进入测试后冻结校准器。PIE 报告五个随机种子的单次指标均值与样本标准差，传统评级各运行一次。

英雄行以相同测试阵容配对逻辑回归；PIE 行分别配对同模式处理的三个评级基线。区间按种子与阵容组或 UTC 日做 2,500 次配对重采样。区间描述当前测试样本和已拟合模型的差异，未作多重比较校正。[配对差值与 95% 区间](paired.tex)

## 复跑

从仓库根目录运行，先执行 `python -m pip install -e ".[neural,rating]"` 安装依赖。将参考记录列出的三个下载文件按原名放在 `runs/matched/data/raw` 下，第一步校验其 SHA-256。脚本保留逐样本预测与训练检查点，汇总步骤重新计算每一行测试 NLL，并检查各模型使用的测试行和标签。

~~~sh
python benchmarks/matched/prepare_data.py runs/matched/data
python benchmarks/matched/hero_comparison.py runs/matched/data runs/matched/heroes --device cuda
python benchmarks/matched/logistic_control.py runs/matched/data runs/matched/controls
python benchmarks/matched/overwatch_comparison.py runs/matched/data/raw/overwatch.jsonl runs/matched/ratings
python benchmarks/matched/summarize.py runs/matched benchmarks/matched
~~~

持有原主表运行归档时，可给逻辑回归对照命令传入 `--archived-adapter` 并指定 `local-full-heroes-v1/source-snapshot/gamematch/data/heroes.py`。公布结果使用了该归档文件，其 SHA-256 保存在参考记录中。按配置更换设备或依赖时，应使用新的运行目录。原始对局和逐人记录留在本地。

#191 游戏技能习得顺序因缺少同一批玩家的录像、访谈逐字稿及独立编码，从实验范围排除。#53 CEMOP 仅作论文引述。[逐条范围记录](../../docs/literature-transfers.csv)
