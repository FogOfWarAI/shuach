# 复现版本的模型 API

以下签名按模块列出。符号名称链接到该版本的定义和文档字符串。参数、类字段和返回类型保留源码中的标注。

[模型结构与实现](model-structures.md)

## `gamematch.models`

包入口按需导出 `MODEL_NAMES` 和 `make_model`。 [源码](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/__init__.py)

## `gamematch.models.heroes`

### [`side_counts`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/heroes.py#L40)

Convert integer roster indices (batch, sides, slots) into per-side vocabulary counts flattened to (batch, sides * vocab_size).

```python
def side_counts(rosters: torch.Tensor, vocab_size: int) -> torch.Tensor:
    ...
```

### [`Linear`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/heroes.py#L48)

Linear roster classifier on concatenated left and right hero counts.

```python
class Linear(nn.Module):

    def __init__(self, vocab_size: int):
        ...

    def forward(self, rosters):
        ...
```

### [`SignedHero`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/heroes.py#L61)

Add each left hero's log-odds contribution and subtract each right hero's.

```python
class SignedHero(nn.Module):

    def __init__(self, vocab_size):
        ...

    def forward(self, rosters):
        ...
```

### [`RosterSetTransformer`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/heroes.py#L81)

Encode each team as a set and pool its five members with a learned query.

```python
class RosterSetTransformer(nn.Module):

    def __init__(self, vocab_size, embedding_dim, hidden_dim, dropout):
        ...

    def forward(self, rosters):
        ...
```

### [`FactorizationMachine`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/heroes.py#L115)

Roster classifier combining linear hero-count effects and low-rank pair interactions across both sides.

```python
class FactorizationMachine(nn.Module):

    def __init__(self, vocab_size: int, embedding_dim: int):
        ...

    def forward(self, rosters):
        ...
```

### [`MLP`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/heroes.py#L133)

Feed-forward classifier that takes encoded rosters and operates on concatenated hero-count vectors.

```python
class MLP(nn.Module):

    def __init__(self, vocab_size: int, hidden_dim: int, dropout: float=0.0):
        ...

    def forward(self, rosters):
        ...
```

### [`DeepSets`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/heroes.py#L153)

Permutation-invariant within-team hero encoder with a joint left/right outcome head.

```python
class DeepSets(nn.Module):

    def __init__(self, vocab_size: int, embedding_dim: int, hidden_dim: int, dropout: float=0.0):
        ...

    def forward(self, rosters):
        ...
```

### [`make_model`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/heroes.py#L179)

Construct a binary outcome network for encoded hero rosters.

```python
def make_model(name: str, vocab_size: int, embedding_dim: int=20, hidden_dim: int=64, dropout: float | None=None, interaction_hidden: int=50):
    ...
```

## `gamematch.models.compositions`

### [`GameAvatarEmbedding`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/compositions.py#L22)

Learn directional synergy and opposition as bilinear forms (equations 1–3).

```python
class GameAvatarEmbedding(nn.Module):

    def __init__(self, vocab, width=16):
        ...

    def forward(self, rosters):
        ...
```

### [`NeuralRatingTable`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/compositions.py#L50)

A shared log-strength network on team compositions (NRT).

```python
class NeuralRatingTable(nn.Module):

    def __init__(self, vocab, hidden=128):
        ...

    def forward(self, rosters):
        ...
```

### [`NeuralCounterTable`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/compositions.py#L73)

Vector-quantized antisymmetric NCT residual for a frozen NRT probability.

```python
class NeuralCounterTable(nn.Module):

    def __init__(self, vocab, hidden=128, categories=27):
        ...

    def components(self, rosters):
        ...

    def forward(self, rosters):
        ...

    def loss(self, rosters, outcome, base):
        ...
```

## `gamematch.models.neuralac`

### [`NeuralAC`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/neuralac.py#L16)

Five-a-side hero roster model with configurable individual, ally and opponent contributions.

```python
class NeuralAC(nn.Module):

    def __init__(self, vocab_size: int, embedding_dim: int=20, interaction_hidden: int=50, dropout: float=0.2, cooperation: bool=True, competition: bool=True, attention: bool=True, attention_bias: bool=False):
        ...

    def pair_effect(self, left, right, network, projection, exclude_self=False):
        ...

    def forward(self, rosters):
        ...
```

## `gamematch.models.history`

### [`HistoryDeepSets`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/history.py#L13)

Three-class team outcome model pooling masked player histories and static features within each side.

```python
class HistoryDeepSets(nn.Module):

    def __init__(self, history_features, static_features, width=32, classes=3, use_history=True, dropout=0.0):
        ...

    def forward(self, history, static, history_valid, domain=None):
        ...
```

### [`make_history_model`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/history.py#L43)

Build the named three-class history model for the supplied feature widths, team size, history length and configuration.

```python
def make_history_model(name, history_features, static_features, team_size, steps, config):
    ...
```

## `gamematch.models.omninet`

### [`masked_mean`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/omninet.py#L17)

Average the penultimate (step) axis over valid steps for each record, yielding zero for an empty finite sequence mask.

```python
def masked_mean(x, valid):
    ...
```

### [`OmniEncoder`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/omninet.py#L23)

Sequence encoder with masked self-attention and configurable attention across encoder layers.

```python
class OmniEncoder(nn.Module):

    def __init__(self, width=32, heads=4, layers=2, dropout=0.1, omni=True, norm_first=False):
        ...

    def forward(self, x, valid=None):
        ...
```

### [`ScalarFeatureTokens`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/omninet.py#L94)

One learned affine embedding per standardized numeric feature.

```python
class ScalarFeatureTokens(nn.Module):

    def __init__(self, features, width):
        ...

    def forward(self, x):
        ...
```

### [`OwO`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/omninet.py#L109)

TOE + SOE + POE, with optional CHAMP-style DAKE context injection.

```python
class OwO(nn.Module):

    def __init__(self, history_features, static_features, team_size=5, history_length=10, width=32, heads=4, layers=2, dropout=0.1, classes=2, domains=0, domain_features=0, context_tokens=2, ordered_slots=True, omni=True, pooling='global', norm_first=False):
        ...

    def forward(self, history, static, history_valid, domain=None, domain_attributes=None):
        ...
```

### [`MMRNet`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/omninet.py#L236)

QuickSkill-style snapshot regression with separate lineup embedding.

```python
class MMRNet(nn.Module):

    def __init__(self, features, hero_vocab, steps=12, width=160, heads=10, layers=6, dropout=0.1, omni=True):
        ...

    def forward(self, snapshots, lineup, valid):
        ...
```

## `gamematch.models.skill`

### [`SnapshotBaseline`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/skill.py#L12)

Snapshot and lineup regression baseline using either per-step MLP features or a recurrent encoder.

```python
class SnapshotBaseline(nn.Module):

    def __init__(self, features, hero_vocab, kind, steps=12, width=32, layers=2, dropout=0.1):
        ...

    def forward(self, snapshots, lineup, valid):
        ...
```

### [`make_skill_model`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/skill.py#L55)

Build the named future-rating model for 12 snapshots from the feature width, hero vocabulary size and training configuration.

```python
def make_skill_model(name, features, hero_vocab, config):
    ...
```

## `gamematch.models.outcomes`

### [`HistoryOutcomeSpec`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/outcomes.py#L16)

Declare the shape and label vocabulary shared by a batch and its model.

```python
@dataclass(frozen=True)
class HistoryOutcomeSpec:
    history_features: int
    static_features: int
    team_sizes: tuple[int, int]
    history_length: int
    outcome_labels: tuple[str, ...]
    domains: int = 0
```

### [`build_history_outcome_model`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/outcomes.py#L58)

Build an outcome network; defaults are a declared adaptation, not an HPO result.

```python
def build_history_outcome_model(name, spec, *, width=32, heads=4, layers=2, dropout=0.1, pooling='team', norm_first=False, ordered_slots=False):
    ...
```

### [`validate_history_batch`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/outcomes.py#L123)

Validate a history batch at the input boundary.

```python
def validate_history_batch(spec, history, static, valid, *, domain=None, target=None, prediction_time=None, history_available_at=None):
    ...
```

## `gamematch.models.ordinal`

### [`OrdinalMLP`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/ordinal.py#L13)

Ordinal classifier mapping numeric features to a single latent score and ordered class thresholds.

```python
class OrdinalMLP(nn.Module):

    def __init__(self, features, hidden=64, classes=5, dropout=0.0):
        ...

    def thresholds(self):
        ...

    def forward(self, x):
        ...
```

## `gamematch.models.regularization`

### [`ActivationDropoutSequential`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/regularization.py#L10)

Sequential Torch model that applies dropout after each ReLU during training.

```python
class ActivationDropoutSequential(nn.Sequential):

    def __init__(self, *layers, dropout=0.0):
        ...

    def forward(self, x):
        ...
```

## `gamematch.models.tabular`

### [`require_logistic_convergence`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/tabular.py#L12)

Return iterations only when the fitted solver stayed below its declared cap.

```python
def require_logistic_convergence(model):
    ...
```

### [`hero_counts`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/tabular.py#L20)

Build a CSR matrix of shape (matches, 2 * vocab_size) with separate count columns for each side's encoded hero IDs.

```python
def hero_counts(encoded, vocab_size):
    ...
```

### [`predict_kill_counts`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/tabular.py#L31)

Return five probability columns in literal elimination-count order.

```python
def predict_kill_counts(model, features):
    ...
```

### [`train_tabular`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/tabular.py#L51)

Train logistic regression or LightGBM on encoded roster counts. Save checkpoint.joblib and return (model, split feature matrices, selected epoch).

```python
def train_tabular(name, splits, vocabulary, config, seed, directory):
    ...
```

## `gamematch.models.pie`

### [`PIERating`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/pie.py#L39)

Learn a table of player skill vectors and contextual scalar ratings.

```python
class PIERating(nn.Module):

    def __init__(self, num_players, dimension=8, layers=1):
        ...

    def player_logits(self, ids):
        ...

    def team_components(self, ids):
        ...

    def team_logits(self, ids):
        ...

    def forward(self, ids, *, teams=False):
        ...
```

## `gamematch.models.gcn_wp`

### [`TeamGameGraph`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/gcn_wp.py#L7)

Append two team nodes per completed game, connected to opponents and last games.

```python
class TeamGameGraph:

    def __init__(self, width):
        ...

    def append(self, teams, delta):
        ...

    def team_inputs(self, team):
        ...
```

### [`TeamGraphPredictor`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/gcn_wp.py#L54)

One graph convolution on each team's latest completed node, then a shared readout.

```python
class TeamGraphPredictor(nn.Module):

    def __init__(self, width, mode='gcn', hidden=32):
        ...

    def forward(self, sides):
        ...
```

## `gamematch.models.graph_contrast`

### [`GraphContrast`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/graph_contrast.py#L8)

Static inputs are row-normalized ally and opposition adjacency matrices.

```python
class GraphContrast(nn.Module):

    def __init__(self, allies, opponents, width=24):
        ...

    def forward(self, picks, history):
        ...

    def loss(self, picks, past, outcomes, balanced):
        ...
```

## `gamematch.models.massne`

### [`pair_network`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/massne.py#L8)

Construct the small neural scorer used by MassNE to map a game-unit feature vector of the supplied width to a nonnegative scalar.

```python
def pair_network(width: int) -> nn.Sequential:
    ...
```

### [`MassNE`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/massne.py#L19)

Predict the winning log odds via individual, cooperation and suppression scores.

```python
class MassNE(nn.Module):

    def __init__(self, n_units: int, max_count: int=799, width: int=10):
        ...

    def monotonicity_loss(self) -> torch.Tensor:
        ...

    def forward(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        ...
```

## `gamematch.models.proficiency`

### [`ProficiencyCongruency`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/proficiency.py#L7)

Two-stage composition Transformer. Current slots have fixed role order.

```python
class ProficiencyCongruency(nn.Module):

    def __init__(self, champions, patches, roles=5, length=8, width=32):
        ...

    def forward(self, current, past):
        ...
```

## `gamematch.models.uncertainty`

### [`UncertainClassifier`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/uncertainty.py#L10)

Return log marginal class probabilities from input-dependent mean and variance.

```python
class UncertainClassifier(nn.Module):

    def __init__(self, inputs, hidden=256, classes=2):
        ...

    def forward(self, x, *, samples=32, noise=None):
        ...
```

## `gamematch.features.torch_bridge`

### [`SchemaEncoder`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/features/torch_bridge.py#L47)

Learnable encoder for one :class:`FeatureSchema`.

```python
class SchemaEncoder(nn.Module):

    def __init__(self, schema: FeatureSchema, dim: int=16, seed: int=0):
        ...

    @property
    def device(self):
        ...

    def visible_fields(self, batch: FeatureBatch) -> tuple:
        ...

    def forward(self, batch: FeatureBatch) -> ModelInputs:
        ...

    @property
    def uses_signed_sides(self) -> bool:
        ...
```

### [`make_head`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/features/torch_bridge.py#L203)

Build the output head declared by an :class:`OutputSpec`.

```python
def make_head(spec: OutputSpec, in_dim: int) -> nn.Module:
    ...
```

### [`make_criterion`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/features/torch_bridge.py#L221)

Derive the loss from `OutputSpec.criterion()` -- no hand-written switch.

```python
def make_criterion(spec: OutputSpec):
    ...
```

### [`criterion_targets`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/features/torch_bridge.py#L233)

Shape raw targets to match the derived loss.

```python
def criterion_targets(spec: OutputSpec, targets, device=None):
    ...
```

### [`swap_sides`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/features/torch_bridge.py#L244)

Augment a two-sided batch by swapping sides, flipping labels if needed.

```python
def swap_sides(schema: FeatureSchema, batch: FeatureBatch):
    ...
```

### [`SchemaModel`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/features/torch_bridge.py#L303)

An end-to-end trainable model built solely from a declared schema.

```python
class SchemaModel(nn.Module):

    def __init__(self, schema: FeatureSchema, dim: int=16, seed: int=0):
        ...

    def get_extra_state(self):
        ...

    def set_extra_state(self, state):
        ...

    def forward(self, batch: FeatureBatch):
        ...

    def predict_proba(self, batch: FeatureBatch):
        ...

    def criterion(self):
        ...

    def targets(self, batch: FeatureBatch):
        ...

    def augmented_batch(self, batch: FeatureBatch):
        ...
```

### [`make_model_from_schema`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/features/torch_bridge.py#L374)

Factory returning a trainable :class:`SchemaModel` for a contract.

```python
def make_model_from_schema(schema: FeatureSchema, *, dim: int=16, seed: int=0) -> SchemaModel:
    ...
```

## `gamematch.models.ratings`

### [`TeamElo`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/ratings.py#L16)

Mean-team Elo; each member receives K*(result-expectation).

```python
class TeamElo:

    def __init__(self, k=32.0, scale=400.0):
        ...

    def features(self, teams):
        ...

    def update(self, teams, outcome):
        ...
```

### [`GlickoDuel`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/ratings.py#L44)

Glicko-1 for two individual players, with one game per rating period.

```python
class GlickoDuel:

    def __init__(self):
        ...

    def state(self, player):
        ...

    def features(self, teams):
        ...

    def update(self, teams, outcome):
        ...
```

### [`TrueSkillRating`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/ratings.py#L101)

Track each player's mean and uncertainty with the TrueSkill library.

```python
class TrueSkillRating:

    def __init__(self, draw_probability=0.02):
        ...

    def features(self, teams):
        ...

    def update(self, teams, outcome):
        ...
```

### [`OpenSkillRating`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/ratings.py#L139)

Use an OpenSkill team model with a common delayed-feedback replay interface.

```python
class OpenSkillRating:

    def __init__(self, algorithm='PlackettLuce'):
        ...

    def features(self, teams):
        ...

    def update(self, teams, outcome):
        ...
```

## `gamematch.models.yuksel`

### [`YukselDuel`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/yuksel.py#L31)

Elo observation model, alpha=2, maximum update 350, draw score one half.

```python
class YukselDuel:

    def __init__(self, zero_sum=True):
        ...

    def features(self, teams):
        ...

    def update(self, teams, outcome):
        ...
```

## `gamematch.models.batch_ratings`

### [`whole_history`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/batch_ratings.py#L12)

Return last natural-log-strength per player (Coulom, 2008).

```python
def whole_history(fixtures, *, variance_per_day=14.0, prior=1.0):
    ...
```

### [`hypernode_skills`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/batch_ratings.py#L70)

Hard-label H-ZGL with unit player contributions.

```python
def hypernode_skills(fixtures, *, regularization=1.0, allow_unequal=False):
    ...
```

### [`ThroughTime`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/batch_ratings.py#L121)

TrueSkill Through Time using Landfried's factor-graph implementation.

```python
class ThroughTime:

    def fit(self, fixtures):
        ...

    def expected_score(self, day, a, b):
        ...
```

## `gamematch.models.context_factors`

### [`ContextFactorRating`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/context_factors.py#L9)

Probit adaptation of the FBCS-SRS player/context inner-product model.

```python
class ContextFactorRating:

    def __init__(self, dimensions=2, sweeps=50, burn_in=25, seed=0):
        ...

    def fit(self, design, contexts, wins):
        ...

    def probabilities(self, design, contexts):
        ...
```

## `gamematch.models.dd_elo`

### [`DDElo`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/dd_elo.py#L10)

One player's state. Elo is the baseline and correction is diffusion memory.

```python
@dataclass(frozen=True)
class DDElo:
    elo: float = 1500.0
    correction: float = 0.0
    evidence: float = 0.0

    @property
    def rating(self):
        ...

    def update(self, opponent, score, moves):
        ...
```

## `gamematch.models.elo_rcc`

### [`EloRCC`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/elo_rcc.py#L13)

Learn Elo strength and a skew-symmetric residual matchup table online.

```python
class EloRCC:

    def __init__(self, categories=3, k=0.1, residual_rate=0.00025, category_rate=0.01, seed=0):
        ...

    def probability(self, a, b):
        ...

    def update(self, a, b, score):
        ...
```

## `gamematch.models.ffa_glicko2`

### [`FFAGlicko2`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/ffa_glicko2.py#L47)

Each completed race supplies a map of player IDs to finish positions.

```python
class FFAGlicko2:

    def __init__(self, method='casual', tau=0.5):
        ...

    def skills(self, players):
        ...

    def win_probabilities(self, players):
        ...

    def update(self, placements, time_seconds=None, *, scores=None):
        ...
```

## `gamematch.models.graph_elo`

### [`GraphElo`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/graph_elo.py#L15)

Offline graph adjustment of chronological, decisive two-side Elo records.

```python
class GraphElo:

    def __init__(self, k=50.0, walks=16, length=100, dimensions=300, window=5, seed=1):
        ...

    def fit(self, fixtures):
        ...

    def probability(self, first, second, *, adjusted=True):
        ...
```

## `gamematch.models.hand_scores`

### [`HandScoreRating`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/hand_scores.py#L11)

Update from lower-is-better starting and final hand scores.

```python
class HandScoreRating:

    def __init__(self, *, beta, alpha=-math.log10(40) / 500, sensitivity=0.625):
        ...

    def benchmark_share(self, a, b, hand_a, hand_b):
        ...

    def update(self, a, b, hand_a, hand_b, final_a, final_b):
        ...
```

## `gamematch.models.hidden_elo`

### [`encrypted_update`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/hidden_elo.py#L9)

Compute updated ciphertexts without accessing the secret key.

```python
def encrypted_update(context, encrypted_player, encrypted_opponents, score_total, *, k=32.0, bootstrap=False):
    ...
```

## `gamematch.models.hypernode_svr`

### [`hypernode_svr_skills`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/hypernode_svr.py#L45)

Infer skills from unit-contribution teams and shared absolute-margin outcome nodes.

```python
def hypernode_svr_skills(fixtures, *, regularization=16, C=1.0, epsilon=0.1):
    ...
```

## `gamematch.models.luck_depth`

### [`LuckDepth`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/luck_depth.py#L7)

Sample strengths, uniform luck alpha and half-Cauchy(4) depth beta by HMC.

```python
class LuckDepth:

    def fit(self, contests, *, seed=0, warmup=300, draws=350, leapfrog=10):
        ...

    def probabilities(self, pairs):
        ...
```

## `gamematch.models.movda`

### [`MOVDA`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/movda.py#L10)

Fit an expected signed margin curve, then update two competitor ratings.

```python
class MOVDA:

    def __init__(self, *, k=32.0, weight=1.0, scale=400.0):
        ...

    def fit_margin(self, differences, home, margins):
        ...

    def difference(self, left, right):
        ...

    def probability(self, left, right):
        ...

    def update(self, left, right, score, margin, home=0.0):
        ...
```

## `gamematch.models.ordinal_potential`

### [`OrdinalPotential`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/ordinal_potential.py#L61)

Fit Vadori & Savani's disk/basis model to an antisymmetric payoff matrix.

```python
class OrdinalPotential:

    def __init__(self, cycles=1, bases=2, hidden=200, epochs=500, seed=0, *, cyclic_only=False, paper_schedule=False):
        ...

    def fit(self, payoffs):
        ...
```

## `gamematch.models.pandaskill`

### [`RolePerformance`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/pandaskill.py#L28)

Fit monotone win classifiers by role and rank probabilities against training players.

```python
class RolePerformance:

    def fit(self, rows, *, trees=2000):
        ...

    def scores(self, rows):
        ...
```

### [`PandaSkillRating`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/pandaskill.py#L70)

Update contextual skills domestically and region strength in cross-region games.

```python
class PandaSkillRating:

    def __init__(self):
        ...

    def score(self, player, region):
        ...

    def update(self, players, regions, performances, transfers):
        ...
```

## `gamematch.models.placements`

### [`RaceElo`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/placements.py#L13)

Powell's speed-Elo or endure-Elo on strict finish orders (equations 46–50).

```python
class RaceElo:

    def __init__(self, mode='endure', k=0.36):
        ...

    def skills(self, players):
        ...

    def update(self, placements, time_seconds=None):
        ...
```

### [`PlacementRating`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/placements.py#L48)

Use the upstream multi-skill rating systems exposed by Elo-MMR-Py.

```python
class PlacementRating:

    def __init__(self, system='mmr'):
        ...

    def skills(self, players):
        ...

    def update(self, placements, time_seconds):
        ...
```

## `gamematch.models.state_space`

### [`DiscreteSkillFilter`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/state_space.py#L44)

Reflecting nearest-neighbor chain with inverse-probit outcome probabilities.

```python
class DiscreteSkillFilter(_DuelFilter):

    def __init__(self, *, bins=33, spacing=0.25, drift=0.03, margin=0.05):
        ...

    def probabilities(self, left, right, day):
        ...
```

### [`ParticleSkillFilter`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/state_space.py#L85)

Local bootstrap particle filter with a shared resampling index per match.

```python
class ParticleSkillFilter(_DuelFilter):

    def __init__(self, *, particles=128, drift=0.03, margin=0.05, seed=0):
        ...

    def probabilities(self, left, right, day):
        ...
```

## `gamematch.models.survey_team_effects`

### [`MonotoneTeamRating`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/survey_team_effects.py#L10)

Online multi-team softmax over log-mean-exp player skills.

```python
class MonotoneTeamRating:

    def __init__(self, temperature=0.5, rate=0.12):
        ...

    def probabilities(self, teams, offsets=None):
        ...

    def gradients(self, teams, winner, offsets=None):
        ...
```

### [`matchup_terms`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/survey_team_effects.py#L53)

Antisymmetric matchup offsets averaged over opposing teams and slots.

```python
def matchup_terms(teams):
    ...
```

## `gamematch.models.trueskill2`

### [`ModeParameters`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/trueskill2.py#L15)

Game-mode constants. Time units must match elapsed times used for drift.

```python
@dataclass(frozen=True)
class ModeParameters:
    weight: float = 1.0
    offset_mean: float = 0.0
    offset_variance: float = 1.0
    performance_variance: float = 1.0
    draw_margin: float = 0.05
    squad_offsets: dict = field(default_factory=dict)
    experience_offsets: tuple = ()
    match_drift: float = 0.0
    time_drift: float = 0.0
    count_models: dict = field(default_factory=dict)
    quit_threshold: float = 0.0
    quit_noise: float = 1.0
```

### [`TrueSkill2`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/trueskill2.py#L61)

Track independent Gaussian marginals for each base skill and mode offset.

```python
class TrueSkill2:

    def __init__(self, modes, *, base_variance=1.0, match_drift=0.0, time_drift=0.0):
        ...

    def predict(self, teams, mode, time, *, squad_sizes=None):
        ...

    def update(self, teams, outcome, mode, time, *, duration=1.0, played=None, squad_sizes=None, counts=None, quitters=()):
        ...
```

## `gamematch.models.behavioral`

### [`BehavioralRating`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/behavioral.py#L11)

Train a hybrid rating on pre-match player profiles and binary team outcomes.

```python
class BehavioralRating:

    def fit(self, features, outcomes):
        ...

    def scores(self, features, *, method='weighted'):
        ...
```

## `gamematch.models.churn`

### [`OutcomeChurn`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/churn.py#L9)

Smoothed empirical risk given the last two results and a hypothetical result.

```python
class OutcomeChurn:

    def __init__(self, prior_weight=10.0):
        ...

    def fit(self, observations):
        ...

    def risk(self, history, result):
        ...
```

## `gamematch.models.nice`

### [`choice_factors`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/nice.py#L7)

Fit player, context and champion factors to within-context choice proportions.

```python
def choice_factors(appearances, *, rank=6, seed=0):
    ...
```

## `gamematch.models.participation`

### [`participation_features`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/participation.py#L19)

Encode an active account-day and counts on its six preceding calendar days.

```python
def participation_features(games_today, history_counts):
    ...
```

### [`NextDayParticipation`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/participation.py#L36)

Standardised L2 logistic baseline for next-day appearance in the same log.

```python
class NextDayParticipation(ClassifierMixin, BaseEstimator):

    def __init__(self, C=1.0):
        ...

    def fit(self, X, y):
        ...

    def predict_proba(self, X):
        ...

    def predict(self, X):
        ...
```

## `gamematch.models.role_preference`

### [`RolePreference`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/role_preference.py#L9)

Estimate a binary outcome from counts of historically preferred roles, using a bounded role history per player.

```python
class RolePreference:

    def __init__(self, window=30, minimum=10):
        ...

    def observe(self, roster):
        ...

    def count(self, roster):
        ...

    def fit(self, counts, outcomes):
        ...

    def probabilities(self, counts):
        ...
```

## `gamematch.models.skill_decomposition`

### [`SkillDecomposition`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/skill_decomposition.py#L20)

Fit regularized roster log odds. Members are (player ID, champion ID) tuples.

```python
class SkillDecomposition:

    def __init__(self, hypothesis='H7', *, c=1.0):
        ...

    def fit(self, fixtures, labels):
        ...

    def probabilities(self, fixtures):
        ...
```

## `gamematch.models.team_profiles`

### [`enjoyment_targets`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/team_profiles.py#L11)

Construct the Ghost Recon study's simulated responses (section IV-E).

```python
def enjoyment_targets(players, telemetry, *, seed=0):
    ...
```

### [`GhostReconProfiles`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/team_profiles.py#L37)

BalanceNet match logits and FunNet individual logits with shared profile features.

```python
class GhostReconProfiles(nn.Module):

    def __init__(self, players, attributes, width=16):
        ...

    def forward(self, player_ids, prior_attributes, *, individual=False):
        ...
```

### [`TeamPlayerEffect`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/team_profiles.py#L60)

Average player-specific signed team residuals from a separate reference period.

```python
class TeamPlayerEffect:

    def fit(self, rosters, probabilities, scores):
        ...

    def difference(self, teams, min_games=10):
        ...
```

## `gamematch.models.teammate_autoencoder`

### [`PerformanceNetwork`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/teammate_autoencoder.py#L14)

Sum player-specific performance deltas on short- and long-term teammate links.

```python
class PerformanceNetwork:

    def __init__(self):
        ...

    def observe(self, team, deltas):
        ...
```

### [`TeammateAutoencoder`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/teammate_autoencoder.py#L43)

Reconstruct directed performance deltas with loss only on observed edges.

```python
class TeammateAutoencoder:

    def fit(self, weights, *, dimension=16, width=64, epochs=200, seed=0):
        ...

    def recommend(self, player, candidates):
        ...
```

## `gamematch.models.telemetry_evidence`

### [`later_record`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/telemetry_evidence.py#L11)

Pair each date's first fixture with the team's next games on later dates.

```python
def later_record(days, wins, horizon=10):
    ...
```

### [`team_evidence_models`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/telemetry_evidence.py#L34)

The six estimator families evaluated by DeepSkill, with Shuach hyperparameters.

```python
def team_evidence_models(seed=0):
    ...
```

## `gamematch.matching.pool_models`

### [`MonotoneWaitPredictor`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/matching/pool_models.py#L9)

Predict success by ordered timeouts from a past player/queue sequence.

```python
class MonotoneWaitPredictor(nn.Module):

    def __init__(self, feature_dim, history_length, wait_options, width=16):
        ...

    def forward(self, history):
        ...
```

### [`TeamComparison`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/matching/pool_models.py#L37)

OptMatch-Net team2vec and relative-score heads for caller-supplied views.

```python
class TeamComparison(nn.Module):

    def __init__(self, view_dims, width=16):
        ...

    def forward(self, views):
        ...
```

### [`AssignmentGraph`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/matching/pool_models.py#L73)

MGMatch-style probability predictor for capacity and eligibility constraints.

```python
class AssignmentGraph(nn.Module):

    def __init__(self, feature_dim, team_count, width=24):
        ...

    def forward(self, players, allowed):
        ...
```

### [`PoolPolicy`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/matching/pool_models.py#L112)

Autoregressive pool policy returning a permutation of players without replacement.

```python
class PoolPolicy(nn.Module):

    def __init__(self, feature_dim, team_size, width=24, *, graph=False, neighbors=4):
        ...

    def forward(self, pool, *, order=None, greedy=False, graph_mask=None):
        ...
```

## `gamematch.matching.arena_graphs`

### [`arena_histories`](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/matching/arena_graphs.py#L11)

Fit equations 3–12 of OptMatch to completed games only.

```python
def arena_histories(games, *, width=8, steps=200, seed=0):
    ...
```
