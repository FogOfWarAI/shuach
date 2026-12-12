# 模型结构与实现

本页按[复现分支的实现](https://github.com/FogOfWarAI/shuach/tree/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b)编写。运行示例时请使用该版本。

从输入、状态更新和输出三个角度阅读 Shuach 的模型实现。下文按源码文件组织，覆盖 `gamematch.models` 全部模块，以及特征编码和候选池分配中使用的模型。每段 Python 摘自标明的方法，局部变量和 `self` 沿用该方法的上下文。架构图、模型选择和评估条件见[模型卡](model-cards.md)。

以下两段可以独立运行。第一段需要安装神经模型依赖，它展示如何把阵容模型输出的 logit 转换为左队胜率。

```python
import torch
from gamematch.models import make_model

model = make_model("deepsets", vocab_size=11).eval()
rosters = torch.arange(1, 11).reshape(1, 2, 5)
with torch.no_grad():
    p_left = model(rosters).sigmoid()
assert p_left.shape == (1,)
```

对于维护状态的评级模型，先在赛前读取分数，等本场赛果可用后再更新。此例中的 2 表示左队胜。

```python
from gamematch.models.ratings import TeamElo

rating = TeamElo()
teams = (("blue_1", "blue_2"), ("red_1", "red_2"))
before = rating.features(teams)
rating.update(teams, outcome=2)
assert rating.features(teams) > before
```

## 阵容、历史与胜负预测

### `gamematch.models`

包入口按需导出 `MODEL_NAMES` 和 `make_model`。访问这两个名字时才加载英雄阵容模块，因此只使用评级后端的调用方可以独立导入它。

```python
# __getattr__
if name not in __all__:
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
from .heroes import MODEL_NAMES, make_model

return {"MODEL_NAMES": MODEL_NAMES, "make_model": make_model}[name]
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/__init__.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodels)

### `gamematch.models.heroes`

输入 `[B,2,5]` 依次表示批次、阵营和英雄槽位，输出是每局一个左队胜利 logit。Linear 和 MLP 读取左右两侧的计数，Signed Hero 共享英雄权重并对两队求差，FM 额外加入二阶交互。Deep Sets 在队内平均编码后的成员；Set Transformer 先做队内自注意力，再用同一个可学习查询分别汇聚两队。

```python
# Linear.forward
return self.head(side_counts(rosters, self.vocab_size)).squeeze(-1)

# SignedHero.forward
totals = self.contribution(rosters).squeeze(-1).sum(dim=-1)
return self.side_bias + totals[:, 0] - totals[:, 1]

# FactorizationMachine.forward
x = side_counts(rosters, self.vocab_size)
pairwise = 0.5 * ((x @ self.factors).square() - x.square() @ self.factors.square()).sum(-1)
return self.linear(x).squeeze(-1) + pairwise

# MLP.forward
return self.head(side_counts(rosters, self.vocab_size)).squeeze(-1)

# DeepSets.forward
sides = self.phi(self.embedding(rosters)).mean(dim=2)
return self.rho(sides.flatten(1)).squeeze(-1)

# RosterSetTransformer.forward
members = self.encoder(self.embedding(rosters.flatten(0, 1)))
query = self.seed.expand(members.shape[0], -1, -1)
pooled, _ = self.pool(query, members, members, need_weights=False)
teams = self.norm(query + pooled).reshape(rosters.shape[0], -1)
return self.head(teams).squeeze(-1)
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/heroes.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodelsheroes) · [阵容基线 结构图](assets/models/roster-baselines.svg) · [FM 结构图](assets/models/factorization-machine.svg) · [DeepSets 结构图](assets/models/deepsets.svg) · [SetTransformer 结构图](assets/models/set-transformer.svg)

### `gamematch.models.compositions`

GAE 将个体偏置、排除自身的队内双线性协同和有方向的跨队克制合成一个 logit。NRT 把阵容计数送入共享强度网络并取两队之差。NCT 将两队表示映射到最近的码本向量，分别解码正反顺序，取半差得到加到冻结 NRT 胜率上的残差。

```python
# GameAvatarEmbedding.forward
members = self.avatar(rosters)
total = members.sum(2)
all_pairs = ((total @ self.synergy) * total).sum(-1)
self_pairs = ((members @ self.synergy) * members).sum((-1, -2))
local = self.bias(rosters).sum((2, 3)) + all_pairs - self_pairs
cross = (total[:, 0] @ (self.opposition - self.opposition.T)) * total[:, 1]
return local[:, 0] - local[:, 1] + cross.sum(-1)

# NeuralRatingTable.forward
values = _counts(rosters, self.vocab)
scores = self.strength(values).squeeze(-1)
return scores[:, 0] - scores[:, 1]

# NeuralCounterTable.components
latent = self.encoder(_counts(rosters, self.vocab))
indices = torch.cdist(latent, self.codebook.weight).argmin(-1)
entry = self.codebook(indices)
left, right = (latent + (entry - latent).detach()).unbind(1)
forward = self.decoder(torch.cat((left, right), -1)).tanh()
reverse = self.decoder(torch.cat((right, left), -1)).tanh()
return ((forward - reverse) / 2).squeeze(-1), latent, entry
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/compositions.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodelscompositions) · [GAE 结构图](assets/models/gae.svg) · [NRT/NCT 结构图](assets/models/nrt-nct.svg)

### `gamematch.models.neuralac`

五人阵容先累加英雄个体分数。可选的协同分支比较同队英雄对，竞争分支比较本队进攻和对手防守嵌入；交互网络的输出可按注意力加权。两队最终分数相减给出左队 logit，关闭任一分支即可沿相同数据流做消融。

```python
# NeuralAC.forward
scores = self.individual(rosters).squeeze(-1).sum(-1)
if self.use_cooperation:
    embeddings = self.cooperation(rosters)
    scores = scores + self.pair_effect(
        embeddings,
        embeddings,
        self.cooperation_network,
        self.cooperation_attention,
        exclude_self=True,
    )
if self.use_competition:
    attacks = self.attack(rosters)
    defenses = self.defense(rosters.flip(1))
    scores = scores + self.pair_effect(
        attacks, defenses, self.competition_network, self.competition_attention
    )
return scores[:, 0] - scores[:, 1]
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/neuralac.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodelsneuralac) · [NeuralAC 结构图](assets/models/neuralac.svg)

### `gamematch.models.history`

输入是每位玩家的历史序列、有效步掩码及静态特征。模型把有效时间步的均值、覆盖比例及静态特征送入共享玩家网络，按队平均后输出类别 logits。静态变体将序列摘要置零，仍保留覆盖率特征。

```python
# HistoryDeepSets.forward
sequence = masked_mean(history, history_valid)
if not self.use_history:
    sequence = torch.zeros_like(sequence)
coverage = history_valid.float().mean(-1, keepdim=True)
players = self.player(torch.cat([sequence, static, coverage], -1))
return self.head(players.mean(2).flatten(1))
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/history.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodelshistory) · [DeepSets 结构图](assets/models/deepsets.svg)

### `gamematch.models.omninet`

OmniEncoder 保存各 Transformer 层的状态，可再跨层做注意力融合。OwO 在时间、特征及玩家三个层级编码，DAWN 在此路径中加入域信息。MMRNet 将两队阵容投影拼到每步表现快照，加入位置嵌入，掩码编码后回归一个标量。

```python
# OmniEncoder.forward
states = []
for layer in self.layers:
    x = layer(x, src_key_padding_mask=~safe)
    x = x.masked_fill(~valid.unsqueeze(-1), 0)
    states.append(x)
if self.omni:
    stack = torch.stack(states, dim=1)  # B, depth, time, width
    b, depth, steps, width = stack.shape
    flattened = stack.reshape(b, depth * steps, width)
    meta, _ = self.meta_attention(
        flattened,
        flattened,
        flattened,
        key_padding_mask=~safe.repeat(1, depth),
        need_weights=False,
    )
    depthwise = (
        meta.reshape(b, depth, steps, width)
        .transpose(1, 2)
        .reshape(b, steps, depth * width)
    )
    x = self.norm(x + self.dropout(self.depth_projection(depthwise)))
return x.masked_fill(~valid.unsqueeze(-1), 0)

# OwO.forward
encoded = self.poe(tokens)
if self.pooling == "team":
    # Retain ordered sides and temporal/spatial views, while averaging
    # over interchangeable players only. The domain token stays separate.
    pooled = encoded[:, : players * 4].reshape(b, 2, players, 2, -1).mean(2).flatten(1)
    if self.domains:
        pooled = torch.cat([pooled, encoded[:, -1]], -1)
else:
    pooled = encoded.flatten(1) if self.ordered_slots else encoded.mean(1)
return self.head(pooled)

# MMRNet.forward
rosters = self.lineup(lineup).mean(2).flatten(1)
roster_embedding = self.side_projection(rosters)[:, None].expand(-1, self.steps, -1)
embedded = torch.cat([roster_embedding, self.performance(snapshots)], -1)
embedded = embedded + self.position.weight
encoded = self.encoder(embedded, valid)
return self.head(encoded.flatten(1)).squeeze(-1)
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/omninet.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodelsomninet) · [OmniEncoder 结构图](assets/models/omni-encoder.svg) · [OwO 结构图](assets/models/owo.svg) · [DAWN 结构图](assets/models/dawn.svg) · [MMRNet 结构图](assets/models/mmrnet-skill.svg)

### `gamematch.models.skill`

每个时间步把阵容摘要与表现特征拼接并屏蔽无效快照。MLP 展平固定窗口，GRU 读取最后一个有效位置。工厂还提供 Transformer 和带跨层聚合的 MMRNet；这些模型输出未来评级任务使用的单个回归量。

```python
# SnapshotBaseline.forward
heroes = self.hero(lineup).mean(2).flatten(1)
line = self.lineup_projection(heroes)[:, None].expand(-1, snapshots.shape[1], -1)
x = torch.cat([line, self.feature(snapshots)], -1).masked_fill(~valid.unsqueeze(-1), 0)
if self.kind == "mlp":
    return self.head(x.flatten(1)).squeeze(-1)
values, _ = self.gru(x)
last = torch.where(valid, torch.arange(x.shape[1], device=x.device)[None], -1).max(1).values
if (last < 0).any():
    raise ValueError("Snapshot regression requires at least one observed step")
return self.head(values[torch.arange(len(x), device=x.device), last]).squeeze(-1)

# make_skill_model
common = dict(
    steps=12, width=config["width"], layers=config["layers"], dropout=config["dropout"]
)
if name in {"mlp", "gru"}:
    return SnapshotBaseline(features, hero_vocab, name, **common)
if name in {"transformer", "mmrnet"}:
    return MMRNet(features, hero_vocab, **common, heads=config["heads"], omni=name == "mmrnet")
raise ValueError(name)
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/skill.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodelsskill) · [MMRNet 结构图](assets/models/mmrnet-skill.svg)

### `gamematch.models.outcomes`

HistoryOutcomeSpec 声明标签顺序、队伍人数、时间窗口、特征维数及域数。工厂据此配置 Deep Sets、OwO 和 DAWN 的输出宽度。批验证器检查历史、静态特征、掩码与目标标签，提供时间字段时还检查历史在预测前是否可用。

```python
# build_history_outcome_model
if name in {"static_deepsets", "history_deepsets"}:
    if ordered_slots:
        raise ValueError("Deep Sets does not implement ordered role slots")
    return HistoryDeepSets(
        spec.history_features,
        spec.static_features,
        width=width,
        classes=len(spec.outcome_labels),
        use_history=name == "history_deepsets",
        dropout=dropout,
    )
if width % heads:
    raise ValueError("width must be divisible by heads")
if name == "dawn" and spec.domains == 0:
    raise ValueError(
        "DAWN requires a declared domain vocabulary, including a single-domain case"
    )
return OwO(
    spec.history_features,
    spec.static_features,
    team_size=spec.team_sizes[0],
    history_length=spec.history_length,
    width=width,
    heads=heads,
    layers=layers,
    dropout=dropout,
    classes=len(spec.outcome_labels),
    domains=spec.domains if name == "dawn" else 0,
    ordered_slots=ordered_slots,
    omni=name != "owo_transformer",
    pooling=pooling,
    norm_first=norm_first,
)

# validate_history_batch
return {
    "batch_size": batch,
    "classes": list(spec.outcome_labels),
    "temporal_evidence_checked": checked_time,
    "empty_player_histories": int((~valid.any(-1)).sum()),
}
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/outcomes.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodelsoutcomes)

### `gamematch.models.ordinal`

MLP 为每条记录产生一个潜在分数。阈值由起点和正增量累加得到；对各阈值计算累积概率，再以相邻累积概率之差得到各等级的概率，输出按行归一化后的对数概率。

```python
# OrdinalMLP.thresholds
return torch.cat(
    [self.origin[None], self.origin + torch.cumsum(F.softplus(self.increments), 0)]
)

# OrdinalMLP.forward
cdf = torch.sigmoid(self.thresholds()[None] - self.score(x))
probability = torch.cat([cdf[:, :1], cdf[:, 1:] - cdf[:, :-1], 1 - cdf[:, -1:]], 1)
# Returning normalized log probabilities lets cross_entropy/NLL use the
# same training interface while preserving ordered cumulative structure.
probability = probability.clamp_min(1e-7)
return torch.log(probability / probability.sum(1, keepdim=True))
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/ordinal.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodelsordinal) · [有序分类 结构图](assets/models/ordinal-mlp.svg)

### `gamematch.models.regularization`

依次执行传入的网络层，仅在 ReLU 的输出处应用指定概率的 dropout。训练和评估使用同一组层及参数名，`self.training` 控制是否采样掩码。

```python
# ActivationDropoutSequential.forward
for layer in self:
    x = layer(x)
    if isinstance(layer, nn.ReLU):
        x = F.dropout(x, p=self.dropout_probability, training=self.training)
return x
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/regularization.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodelsregularization)

### `gamematch.models.tabular`

英雄索引按阵营偏移后构成稀疏计数矩阵，逻辑回归和 LightGBM 共用这一输入。前者检查求解器收敛，后者在验证集上早停。击杀数分类另用 predict_kill_counts 将已见类别的概率放回 0–4 的固定列。

```python
# hero_counts
columns = (encoded + np.arange(2)[None, :, None] * vocab_size).reshape(-1)
rows = np.repeat(np.arange(len(encoded)), encoded.shape[1] * encoded.shape[2])
return csr_matrix(
    (np.ones(len(columns), dtype=np.float32), (rows, columns)),
    shape=(len(encoded), 2 * vocab_size),
)

# train_tabular
if name == "logistic":
    model = LogisticRegression(
        C=config.logistic_c, max_iter=1000, solver="lbfgs", random_state=seed
    )
    model.fit(data["train"], splits["train"].labels)
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/tabular.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodelstabular) · [阵容计数 结构图](assets/models/roster-baselines.svg)

### `gamematch.models.pie`

玩家 ID 查表得到技能向量，填充值 −1 由掩码排除。个人赛直接在参赛者集合上评分。团队赛在每队内部用两个集合编码器分别生成成员评分及 sigmoid 权重，加权求和得到每队的胜者 logit。

```python
# PIERating.team_components
x, present = self._inputs(ids)
ratings = self.rating_encoder(x, present)
weights = self.weight_encoder(x, present).sigmoid()
return ratings.masked_fill(~present, 0), weights.masked_fill(~present, 0)

# PIERating.team_logits
ratings, weights = self.team_components(ids)
return (ratings * weights).sum(dim=-1)
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/pie.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodelspie) · [PIE 结构图](assets/models/pie-rating.svg)

### `gamematch.models.gcn_wp`

每场新增两个阵营节点，以对手边和队伍此前的比赛连接历史。读取某队最近节点的原始、归一化邻居和切比雪夫特征，按模式选取其中的基，送入共享读出头，两队分数相减。

```python
# TeamGameGraph.team_inputs
return np.array([root, gcn, one, 2 * two - root])

# TeamGraphPredictor.forward
inputs = sides[:, :, self.basis, :].flatten(2)
scores = self.head(inputs).squeeze(-1)
return scores[:, 0] - scores[:, 1]
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/gcn_wp.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodelsgcn_wp)

### `gamematch.models.graph_contrast`

静态分支聚合英雄及关系特征，动态分支汇聚有掩码的历史消息。两路表示生成高斯潜变量参数，队内平均潜表示进入胜负和均衡预测头。训练损失还约束静态与动态表示的一致性及后验分布。

```python
# GraphContrast.forward
mu, logvar = self.posterior(torch.cat((s, d), -1)).chunk(2, -1)
logvar = logvar.clamp(-8, 8)
z = mu + (torch.randn_like(mu) * (logvar * 0.5).exp() if self.training else 0.0)
left, right = z.mean(2).unbind(1)
logit = (
    self.win(torch.cat((left, right), -1)) - self.win(torch.cat((right, left), -1))
) / 2
return logit.squeeze(-1), self.balance((left - right).abs()).squeeze(-1), s, d, mu, logvar
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/graph_contrast.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodelsgraph_contrast)

### `gamematch.models.massne`

两支队伍以各类单位数量表示。模型分别编码个体效用、不同单位的队内协同和有方向的攻防压制，再把同队分差与双方压制差合成一个对局分数。训练可另加数量效用的单调性损失。

```python
# MassNE.forward
same_side = individual @ F.softplus(self.individual) + (
    (coop @ (pair * self.distinct)) * coop
).sum(-1)
sa, sb = same_side.chunk(2)
attack_a, attack_b = (attack @ counter).chunk(2)
defend_a, defend_b = defend.chunk(2)
return sa - sb + (attack_a * defend_b - attack_b * defend_a).sum(-1)
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/massne.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodelsmassne)

### `gamematch.models.proficiency`

先按当前英雄和版本编码各位置的历史熟练度，再把两队表示及同位置的跨队组合送入第二级 Transformer。分别按原阵营顺序和交换顺序评分，半差给出有方向的对局 logit。

```python
# ProficiencyCongruency._score
pairs = self.pair(torch.cat((a, b, a - b, a * b), -1))
role_ids = torch.arange(1, a.shape[1] + 1, device=p.device)
tokens = torch.cat(
    (self.token.expand(len(p), 1, -1), a, b, pairs + self.tables[2](role_ids)), dim=1
)
return self.readout(self.composition(tokens)[:, 0]).squeeze(-1)

# ProficiencyCongruency.forward
summary = self._summary(current, past)
return (self._score(summary) - self._score(summary.flip(1))) / 2
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/proficiency.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodelsproficiency)

### `gamematch.models.uncertainty`

共享编码器连接均值与对数尺度两个头，得到各类别 logit 的高斯参数。对采样 logits 做 log-softmax 后在样本维用 logsumexp 聚合，输出边际类别对数概率。

```python
# UncertainClassifier.forward
h = self.encoder(x)
mu = self.mean(h)
sigma = self.log_scale(h).clamp(-12.0, 8.0).exp()
if noise is None:
    samples = index(samples)
    if samples < 1:
        raise ValueError("expected a positive number of Gaussian samples")
    noise = torch.randn((samples, *mu.shape), device=mu.device, dtype=mu.dtype)
elif noise.ndim != 3 or noise.shape[1:] != mu.shape or not len(noise):
    raise ValueError("expected [sample, batch, class] Gaussian noise")
logp = (mu[None, :, :] + sigma[None, :, :] * noise).log_softmax(-1)
return torch.logsumexp(logp, dim=0) - math.log(len(noise))
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/uncertainty.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodelsuncertainty)

### `gamematch.features.torch_bridge`

SchemaEncoder 按字段规格和可见性掩码编码批次；SchemaModel 把编码后的队伍表示传给任务对应的预测头。输出规格决定头部和损失，支持概率预测的分类任务另提供 predict_proba。

```python
# SchemaModel.forward
inputs = self.encoder(batch)
if isinstance(self.head, _ReversibleClassHead):
    return self.head(inputs.team_context)
return self.head(inputs.match_context)
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/features/torch_bridge.py) · [复现版 API 签名](model-api-signatures.md#gamematchfeaturestorch_bridge)

## 玩家评级与对局状态

### `gamematch.models.ratings`

四个后端向回放器提供赛前标量和赛果更新。TeamElo 使用两队平均评级之差，GlickoDuel 在单挑中计入评级偏差，TrueSkill 使用队伍均值及不确定度，OpenSkill 将库预测的胜率转换为对数几率。回放器接收已交付赛果后才调用 update。

```python
# TeamElo.features
difference = np.mean([self.ratings[p] for p in teams[0]]) - np.mean(
    [self.ratings[p] for p in teams[1]]
)
return float(difference * math.log(10) / self.scale)

# GlickoDuel.features
left, right = self._players(teams)
r_a, rd_a = self.state(left)
r_b, rd_b = self.state(right)
return self.q * self._weight(math.hypot(rd_a, rd_b)) * (r_a - r_b)

# TrueSkillRating.features
groups = self._teams(teams)
delta = sum(r.mu for r in groups[0]) - sum(r.mu for r in groups[1])
variance = sum(r.sigma**2 + self.environment.beta**2 for team in groups for r in team)
return float(logit(np.clip(ndtr(delta / math.sqrt(variance)), 1e-8, 1 - 1e-8)))

# OpenSkillRating.features
probability = self.environment.predict_win(self._teams(teams))[0]
return float(logit(np.clip(probability, 1e-8, 1 - 1e-8)))
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/ratings.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodelsratings) · [在线评级 结构图](assets/models/online-ratings.svg)

### `gamematch.models.yuksel`

单挑状态保存评级、导数及随时间累积的方差统计。由赛前评级差得到预期分，再把实际分与预期分之差按双方的不确定度折算为更新量。zero_sum 开关决定是否给双方施加大小相同、方向相反的一步。

```python
# YukselDuel.update
a, b = self._states(teams)
p = expit(Q * (a.rating - b.rating))
error = outcome / 2 - p
slope = Q * p * (1 - p)
fa, fb = b.discount(1) * error, -a.discount(1) * error
da = b.discount(1) * slope + a.discount(2) * a.derivative
db = a.discount(1) * slope + b.discount(2) * b.derivative
if self.zero_sum:
    delta = (da * fa - db * fb) / (da**2 + db**2)
    steps = (delta, -delta)
else:
    steps = (fa / da, fb / db)
for team, state, force, derivative, step in zip(teams, (a, b), (fa, fb), (da, db), steps):
    delta = max(-350.0, min(350.0, step))
    if delta and (self.zero_sum or delta != step):
        derivative = force / delta
    self.ratings[team[0]] = state.advance(delta, derivative)
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/yuksel.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodelsyuksel)

### `gamematch.models.batch_ratings`

三种方法对已结束赛程做批拟合。Whole History 用同一玩家相邻观测日间的漂移惩罚连接隐状态；hypernode_skills 用带符号的阵容矩阵回归分差；ThroughTime 对赛果时间线做消息传递并保留每人最后的高斯状态，用于后续对局预测。

```python
# whole_history
games = incidence(left, right, len(index))
drift = incidence(earlier, later, len(index))
penalty = drift.T @ drift.multiply(np.asarray(precision)[:, None])

# hypernode_skills
fit = lsqr(design, margins, damp=sqrt(regularization), atol=1e-10, btol=1e-10)
if fit[1] not in (0, 1, 2, 4, 5):
    raise RuntimeError("H-ZGL fit did not converge")
return {player: float(fit[0][i]) for player, i in index.items()}

# ThroughTime.fit
history = ttt.History(teams, scores, times=days, sigma=1, beta=1, gamma=0.03, p_draw=0.04)
step, _ = history.convergence(iterations=100, epsilon=1e-5, verbose=False)
if max(step) > 1e-5:
    raise RuntimeError("TrueSkill Through Time did not converge")
self.state = {p: curve[-1] for p, curve in history.learning_curves().items()}
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/batch_ratings.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodelsbatch_ratings)

### `gamematch.models.context_factors`

输入是带阵营符号的玩家设计矩阵和对局情境。每个后验样本先算双方在多个潜在维度的强度差，再与情境系数相乘，经 probit 得到胜率。最终对样本求均值，对未见情境积分掉高斯先验。

```python
# ContextFactorRating.probabilities
for players, factors in self.draws:
    margins = x @ players
    eta = (margins * factors[idx]).sum(1)
    # Integrate a new context's Gaussian prior analytically in the probit link.
    new = margins[unseen]
    eta[unseen] = (new @ self.prior) / np.sqrt(1 + (new * new).sum(1))
    result += ndtr(eta)
return result / len(self.draws)
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/context_factors.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodelscontext_factors)

### `gamematch.models.dd_elo`

在标准 Elo 赛果更新外维护着法证据与评分修正。进入下一局时衰减两项记忆，再按双方着法损失累积证据。update 返回新状态，公开评分为基础 Elo 与修正之和。

```python
# DDElo.update
p = expit(math.log(10) * (self.elo - opponent)/400)
evidence, correction = 0.75*self.evidence, 0.75*self.correction
for own, loss in moves:
    if own not in (True, False) or not math.isfinite(loss) or loss < 0:
        raise ValueError("expected a mover indicator and finite nonnegative loss")
    active = self.elo if own else opponent
    expected = 10 if active < 1500 else 5 if active == 1500 else 0
    drift = 10 - 10*math.log1p(0.1*max(0., min(loss, 3000.)-expected))
    evidence += 12*drift*(1 if own else -1)*min(p, 1-p)
    if abs(evidence) >= 60:
        correction += math.copysign(10, evidence)
        evidence = 0.
return DDElo(self.elo + 40*(score-p), correction, evidence)
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/dd_elo.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodelsdd_elo)

### `gamematch.models.elo_rcc`

每名玩家同时有 Elo 和反制类别 logits。预测时取双方最可能的类别，在基础 Elo 概率上加对应类别对的残差并截到合法范围。已完成的比赛同时更新基础评级和残差类别模型。

```python
# EloRCC.probability
i = self.logits.get(a, self._zero).argmax()
j = self.logits.get(b, self._zero).argmax()
return float(np.clip(self._elo(a, b) + self.table[i, j], 0, 1))
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/elo_rcc.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodelselo_rcc)

### `gamematch.models.ffa_glicko2`

多人名次先转成对手与得分，再以同一比赛前的均值、评级偏差和波动率做 Glicko-2 更新。strict 和 casual 使用所有配对，casual 将非冠军间的比较视作平局；pairs 使用相邻名次，gaps 另用实际分差。

```python
# FFAGlicko2.update
edges = (
    zip(range(n - 1), range(1, n))
    if self.method == "pairs"
    else combinations(range(n), 2)
)
outcomes = [[] for _ in order]
for i, j in edges:
    result = 0.5 if ranks[i] == ranks[j] or (self.method == "casual" and i > 0) else 1.0
    outcomes[i].append((states[j], result))
    outcomes[j].append((states[i], 1 - result))
updated = {
    p: _period(state, results, self.tau)
    for p, state, results in zip(order, states, outcomes)
}
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/ffa_glicko2.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodelsffa_glicko2)

### `gamematch.models.graph_elo`

先按赛程更新基础 Elo，再在历史比赛图上采样随机游走，用 skip-gram 学习节点嵌入。活跃玩家的向量相对高低评级参照调整基础分数；预测以两队平均评级差计算左队胜率。

```python
# GraphElo.fit
top = embedding[max(active, key=base.__getitem__)]
bottom = embedding[min(active, key=base.__getitem__)]
denominator = float(bottom @ top)
adjusted = base.copy()
if len(active) >= 2 and abs(denominator) > 1e-8:
    for p, vec in embedding.items():
        similarity = (float(vec @ top) + 1 - float(vec @ bottom)) / 2
        adjusted[p] += self.k * similarity / denominator
self.base, self.ratings, self.active_cutoff = base, adjusted, cutoff
return self

# GraphElo.probability
gap = np.mean([ratings.get(p, 1500.0) for p in a]) - np.mean(
    [ratings.get(p, 1500.0) for p in b]
)
return float(expit(log(10) / 400 * gap))
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/graph_elo.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodelsgraph_elo)

### `gamematch.models.hand_scores`

先由评级差及手牌分差估计预期得分份额，再把实际终局得分与该份额换算的预期得分比较。符号门控决定是否调整评级，两人的更新量相反。

```python
# HandScoreRating.update
share = self.benchmark_share(a, b, hand_a, hand_b)
residual = final_a - share * (final_a + final_b)
# Winners cannot lose rating and losers cannot gain rating.
change = -self.k * residual if residual * (final_b - final_a) <= 0 else 0.0
self.ratings[a] = self.ratings.get(a, 1000.0) + change
self.ratings[b] = self.ratings.get(b, 1000.0) - change
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/hand_scores.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodelshand_scores)

### `gamematch.models.hidden_elo`

在 CKKS 密文上计算相对每个对手的预期得分并求和，将实际总分与其差值乘以步长，加回玩家的加密评级。可选的自举作用于中间密文，返回值仍是密文。

```python
# encrypted_update
for opponent in encrypted_opponents:
    gap = context.EvalMult(context.EvalSub(opponent, encrypted_player), 1 / 400.0)
    expected = context.EvalChebyshevFunction(lambda x: 1 / (1 + 10**x), gap, -5.0, 5.0, 50)
    expected_sum = expected if expected_sum is None else context.EvalAdd(expected_sum, expected)
residual = context.EvalAdd(context.EvalNegate(expected_sum), score_total)
if bootstrap:
    residual = context.EvalBootstrap(residual)
return context.EvalAdd(encrypted_player, context.EvalMult(residual, k))
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/hidden_elo.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodelshidden_elo)

### `gamematch.models.hypernode_svr`

由参赛者、对局和阵容的带符号关联矩阵构造正则化拉普拉斯核。用对局节点的核行及分差拟合 ε-SVR，再对玩家节点的核行预测，返回玩家到技能值的映射。

```python
# hypernode_svr_skills
outcomes, K = _columns(B, labels, regularization)
n = len(players)
model = SVR(kernel="precomputed", C=C, epsilon=epsilon).fit(K[n:-1], outcomes)
return dict(zip(players, model.predict(K[:n])))
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/hypernode_svr.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodelshypernode_svr) · [Hypernode-SVR 结构图](assets/models/hypernode-svr.svg)

### `gamematch.models.luck_depth`

对决胜单挑同时估计双方能力、胜率曲线陡峭度与随机胜负成分。已见选手的胜率是后验样本上混合概率的均值；遇到一名新选手时对其潜在强度积分。

```python
# LuckDepth.probabilities
d = self.strength[:, ia] - self.strength[:, ib]
p = np.mean(self.alpha / 2 + (1 - self.alpha) * expit(self.beta * d))
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/luck_depth.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodelsluck_depth)

### `gamematch.models.movda`

历史评级差和主场变量用于拟合预期分差。更新时先计算常规 Elo 赛果残差，再按权重加入实际分差偏离预期的部分，并对双方做相反方向的调整。

```python
# MOVDA.update
diff = self.difference(left, right)
change = self.k * (score - self.probability(left, right))
if self.weight:
    alpha, beta, gamma, delta = self.parameters
    change += self.weight * (margin - alpha*np.tanh(beta*diff) - gamma - delta*home)
self.ratings[left] = self.ratings.get(left, 0.) + change
self.ratings[right] = self.ratings.get(right, 0.) - change
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/movda.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodelsmovda)

### `gamematch.models.ordinal_potential`

从部分可观测的收益矩阵估计传递强度及循环交互。网络将两项合成潜在收益，一组保留符号的基函数将幅值映射回观测尺度；拟合后保存个体势值和补全的收益矩阵。

```python
# _DiskNetwork.forward
latent = transitive + cyclic
# Odd, sign-preserving positive-half maps for each learned basis.
magnitude = latent.abs().unsqueeze(-1)

# OrdinalPotential.fit
self.payoffs_ = (basis_maps.numpy() * weights[closer]).sum(axis=-1)
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/ordinal_potential.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodelsordinal_potential)

### `gamematch.models.pandaskill`

每个位置独立拟合赛后表现分类器，再把玩家表现放到相应位置的分值尺度。评级层用这些表现更新玩家及赛区状态，公开评分合并两者的均值与不确定度。

```python
# RolePerformance.scores
for role, idx in rows.groupby("role").indices.items():
    scaler, model, reference = self.models[role]
    p = model.predict_proba(scaler.transform(rows.iloc[idx][list(FEATURES)]))[:, 1]
    lo, hi = np.searchsorted(reference, p, "left"), np.searchsorted(reference, p, "right")
    result[idx] = 50 * (lo + hi + (hi > lo)) / len(reference)
return result

# PandaSkillRating.score
person = self.players.get(player, self.prior)
meta = self.regions.get(region, self.prior)
return person.mu + meta.mu - 3 * sqrt(person.sigma**2 + meta.sigma**2)
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/pandaskill.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodelspandaskill)

### `gamematch.models.placements`

RaceElo 在严格完赛顺序上按 speed 或 endure 似然更新赛前对数强度。PlacementRating 将同名次的选手编码为共享名次区间，再把带时间戳的整场名次交给 Elo-MMR 后端。

```python
# RaceElo.update
strengths = np.array(self.skills(order))
direction = -1 if reverse else 1
gradient = np.zeros(len(order))
for first in range(len(order) - 1):
    gradient[first] += 1
    gradient[first:] -= softmax(direction * strengths[first:])
self.ratings.update(zip(order, strengths + direction * self.k * gradient))

# PlacementRating.update
ordered = sorted(placements, key=lambda p: (placements[p], p))
standings = []
for _, group in groupby(ordered, key=placements.__getitem__):
    group = list(group)
    low = len(standings)
    standings.extend((player, low, low + len(group) - 1) for player in group)
self._rater.add(Contest(standings=standings, time_seconds=time_seconds))
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/placements.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodelsplacements)

### `gamematch.models.state_space`

离散滤波器在技能网格上传播状态质量，粒子滤波器用样本近似技能分布。两者都按距上局的时间增加漂移，在双方分布上积分带平局边界的观测似然。收到赛果后再更新两人的后验。

```python
# DiscreteSkillFilter.probabilities
a, b = self._elapsed(left, right, day)
return np.einsum("i,ijk,j->k", self._mass(left, a), self.emission, self._mass(right, b))

# ParticleSkillFilter.probabilities
variance = 1.0 + self.drift**2 * (a + b)
x = self.state[left][1] if left in self.state else np.zeros(1)
y = self.state[right][1] if right in self.state else np.zeros(1)
variance += int(left not in self.state) + int(right not in self.state)
return _likelihood(x[:, None] - y, self.margin, np.sqrt(variance)).mean(axis=(0, 1))
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/state_space.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodelsstate_space)

### `gamematch.models.survey_team_effects`

用温度控制的 log-mean-exp 把个人技能聚合为队伍分数，可加入阵容对位偏移，再对所有队伍做 softmax。已知胜方后，按每人在队内的权重计算个人技能梯度。

```python
# MonotoneTeamRating.probabilities
values = [np.asarray([self.skill[p] for p in t]) / self.temperature for t in teams]
logits = [self.temperature * (logsumexp(v) - np.log(len(v))) for v in values]
if offsets is not None:
    offsets = np.asarray(offsets, dtype=float)
    if offsets.shape != (len(teams),) or not np.isfinite(offsets).all():
        raise ValueError("one finite context offset per team required")
    logits = np.asarray(logits) + offsets
return softmax(logits)

# MonotoneTeamRating.gradients
p = self.probabilities(teams, offsets)
changes = Counter()
for i, t in enumerate(teams):
    credit = softmax(np.asarray([self.skill[k] for k in t]) / self.temperature)
    for k, weight in zip(t, credit):
        changes[k] += self.rate * (float(i == winner) - p[i]) * weight
return changes
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/survey_team_effects.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodelssurvey_team_effects)

### `gamematch.models.trueskill2`

每位玩家共享基础技能，同时拥有模式偏移。预测时把当前模式下两队的表现均值与方差投影为分差分布，按平局阈值输出负、平、胜三项概率。更新时用可用的表现观测和最终赛果做高斯矩匹配。

```python
# TrueSkill2.predict
signs = np.r_[np.ones(len(teams[0])), -np.ones(len(teams[1]))]
difference = signs @ perf
sd = sqrt(((signs @ proj) ** 2) @ var + len(signs) * cfg.performance_variance)
loss = ndtr((-cfg.draw_margin - difference) / sd)
win = ndtr((difference - cfg.draw_margin) / sd)
return np.array([loss, max(0.0, 1 - loss - win), win])
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/trueskill2.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodelstrueskill2)

## 行为、参与与组队

### `gamematch.models.behavioral`

训练时标准化行为特征，从二分类逻辑回归得到系数并按绝对值之和归一化。评分时使用同一个缩放器，可输出单项、等权求和或学习到的加权分。

```python
# BehavioralRating.fit
self.scaler = StandardScaler().fit(x)
z = np.nan_to_num(self.scaler.transform(x))
regression = LogisticRegression(C=1).fit(z, outcomes)
if len(regression.classes_) != 2 or set(regression.classes_) != {0, 1}:
    raise ValueError("expected binary win labels")
weights = regression.coef_[0]
self.weights = weights / max(np.sum(np.abs(weights)), np.finfo(float).tiny)
return self

# BehavioralRating.scores
z = self.scaler.transform(np.asarray(features, dtype=float))
z = np.nan_to_num(z)
if method == "weighted":
    return z @ self.weights
if method == "sum":
    return z.sum(axis=1)
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/behavioral.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodelsbehavioral)

### `gamematch.models.churn`

按近期赛果历史和指定的本场结果将样本分组，累计次日缺席数与样本数。risk 用总体缺席率对组内比例做平滑，未见状态直接回退到总体风险。

```python
# OutcomeChurn.risk
absent, total = self.counts.get(self._state(history, result), (0, 0))
return (absent + self.prior_weight*self.prior) / (total + self.prior_weight)
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/churn.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodelschurn)

### `gamematch.models.nice`

统计已观测玩家在各情境中的英雄选择比例，对玩家、情境、英雄三轴学习非负低秩因子。玩家向量与情境向量逐元素相乘，再与英雄因子矩阵相乘以重建比例；仅观测到的玩家–情境组合进入目标函数。

```python
# choice_factors
u, t, f = unpack(v)
uu, tt = u[pairs[:, 0]], t[pairs[:, 1]]
product = uu * tt
err = product @ f.T - target
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/nice.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodelsnice)

### `gamematch.models.participation`

对当天活跃账户，从当天场数和此前六天的记录构造活动特征；标准化后用逻辑回归预测次日是否出现。概率列的含义由已拟合的 classes_ 给出。

```python
# participation_features
return log1p(games_today), sum(n > 0 for n in previous), log1p(sum(map(int, previous)))

# NextDayParticipation.predict_proba
check_is_fitted(self, "pipeline_")
return self.pipeline_.predict_proba(self._matrix(X))
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/participation.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodelsparticipation) · [次日参与 结构图](assets/models/participation.svg)

### `gamematch.models.role_preference`

每名玩家保存近期位置历史，达到最小观察数且有唯一最常用位置时，判断本场是否符合其偏好。将队伍符合偏好的计数作为特征，用逻辑回归预测胜率。

```python
# RolePreference.count
counts = Counter(history)
total += (
    counts[role] == max(counts.values())
    and list(counts.values()).count(counts[role]) == 1
)

# RolePreference.probabilities
return self.model.predict_proba(counts)[:, 1]
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/role_preference.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodelsrole_preference)

### `gamematch.models.skill_decomposition`

左右队伍以相反符号进入稀疏设计矩阵，七种假设选择玩家、英雄及玩家–英雄组合的效应。无截距逻辑回归将选中项的线性和转换为左队胜率，推断时复用训练词表。

```python
# SkillDecomposition.fit
model = LogisticRegression(C=self.c, fit_intercept=False, solver="liblinear", max_iter=300)
model.fit(x, labels)
self.model, self.vocab = model, vocab
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/skill_decomposition.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodelsskill_decomposition)

### `gamematch.models.team_profiles`

GhostReconProfiles 将玩家嵌入与先验属性相加，按队累加后预测均衡性，个人分支结合队友及对手表示预测体验。TeamPlayerEffect 从赛果相对基线胜率的残差估计玩家效应，再比较两队的平均效应。

```python
# GhostReconProfiles.forward
profiles = self.embedding(player_ids) + self.attributes(prior_attributes)
teams = profiles.sum(2)
if not individual:
    return self.balance(teams.flatten(1)).squeeze(-1)
own = teams.unsqueeze(2).expand_as(profiles)
other = own.flip(1)
return self.enjoyment(torch.cat((profiles, own, other, own - profiles), -1)).squeeze(-1)

# TeamPlayerEffect.difference
def average(team):
    kept = [self.effects[p] for p in team if self.counts[p] >= min_games]
    return np.mean(kept) if kept else 0.0

return average(teams[0]) - average(teams[1])
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/team_profiles.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodelsteam_profiles)

### `gamematch.models.teammate_autoencoder`

PerformanceNetwork 按玩家方向累计共同出场及表现变化。自编码器以有向权重矩阵的每一行为输入，通过瓶颈重建整行；损失只计入已观测边，推荐时按重建权重对候选队友排序。

```python
# TeammateAutoencoder.fit
net = nn.Sequential(
    nn.Linear(n, width),
    nn.ReLU(),
    nn.Linear(width, dimension),
    nn.ReLU(),
    nn.Linear(dimension, width),
    nn.ReLU(),
    nn.Linear(width, n),
)

# TeammateAutoencoder.recommend
return sorted(
    (i for i in candidates if i != player),
    key=lambda i: self.weights_[player, i],
    reverse=True,
)
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/teammate_autoencoder.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodelsteammate_autoencoder)

### `gamematch.models.telemetry_evidence`

从单支队伍按日期排列的赛程构造连续目标，即后续日期中指定场数的平均胜率。工厂提供 MLP、梯度提升树、随机森林及线性 SVR 等回归器，训练时以对局遥测特征预测这一目标。

```python
# later_record
unique, first = np.unique(days, return_index=True)
ends = days.searchsorted(unique, side="right")
return [
    (i, np.mean(wins[start : start + horizon]))
    for i, start in zip(first, ends)
    if start + horizon <= len(wins)
]

# team_evidence_models
return {
    "deep_network": make_pipeline(
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=160, random_state=seed),
    ),
    "xgboost": XGBRegressor(
        n_estimators=100, max_depth=3, learning_rate=0.05, n_jobs=2, random_state=seed
    ),
    "lightgbm": LGBMRegressor(
        n_estimators=100,
        num_leaves=12,
        learning_rate=0.05,
        verbosity=-1,
        random_state=seed,
        n_jobs=2,
    ),
    "catboost": CatBoostRegressor(
        iterations=100,
        depth=4,
        random_seed=seed,
        thread_count=2,
        verbose=False,
        allow_writing_files=False,
    ),
    "random_forest": RandomForestRegressor(
        n_estimators=100, min_samples_leaf=25, random_state=seed, n_jobs=2
    ),
    "linear_svr": make_pipeline(
        StandardScaler(), LinearSVR(C=0.1, dual="auto", max_iter=20000, random_state=seed)
    ),
}
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/telemetry_evidence.py) · [复现版 API 签名](model-api-signatures.md#gamematchmodelstelemetry_evidence)

### `gamematch.matching.pool_models`

队列预测器在历史序列上累加非负增量，保证成功率随等待上限单调。多视图队伍比较器输出对局分数，AssignmentGraph 在可行的玩家–队伍边上聚合消息，PoolPolicy 逐槽屏蔽已选玩家并生成无放回的分配顺序。

```python
# MonotoneWaitPredictor.forward
time = torch.arange(history.size(1), device=history.device)
state = self.encoder(self.input(history) + self.position(time))[:, -1]
raw = self.output(state)
return torch.cat((raw[:, :1], F.softplus(raw[:, 1:])), -1).cumsum(-1)

# TeamComparison.forward
estimates = []
for x, project, attn, team, compare in zip(
        views, self.input, self.attn, self.team, self.compare):
    if x.ndim != 4 or x.size(1) != 2 or not x.size(2):
        raise ValueError("expected two nonempty equal-size teams")
    z = project(x.flatten(0, 1))
    values = attn(z, z, z, need_weights=False)[0].mean(1)
    a, b = team(values).reshape(x.size(0), 2, -1).unbind(1)
    estimates.append(compare(a - b).squeeze(-1).tanh())
return torch.stack(estimates, -1) @ self.weight

# AssignmentGraph.forward
active = var * edges
by_player = active.sum(2, keepdim=True) / edges.sum(2, keepdim=True).clamp_min(1)
by_team = active.sum(1, keepdim=True) / edges.sum(1, keepdim=True).clamp_min(1)
msg = self.message(torch.cat((var, by_player.expand_as(var), by_team.expand_as(var)), -1))

# PoolPolicy.forward
dist = Categorical(logits=logits)
action = (dist.probs.argmax(-1) if greedy else dist.sample()) if order is None else order[:, step]
actions.append(action)
logp.append(dist.log_prob(action))
used = used.scatter(1, action[:, None], True)
memory = self.memory(keys[ids, action], memory)
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/matching/pool_models.py) · [复现版 API 签名](model-api-signatures.md#gamematchmatchingpool_models)

### `gamematch.matching.arena_graphs`

从已完成对局分别建立英雄协同图与压制图并学习两套嵌入。每种视图分别按玩家的选择次数和获胜次数加权汇聚，和场数、平滑胜率一起构成后续模型的玩家输入。

```python
# arena_histories
graphs = [np.concatenate([pooled(view, chosen), pooled(view, won)]) for view in views]
total = sum(chosen.values())
basic = np.array([np.log1p(total), (sum(won.values())+.5)/(total+1)], dtype=np.float32)
result[player] = (*graphs, basic)
```

[实现源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/matching/arena_graphs.py) · [复现版 API 签名](model-api-signatures.md#gamematchmatchingarena_graphs)
