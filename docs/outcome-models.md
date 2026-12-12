# Outcome models, inputs, and execution

These model descriptions and examples use the [reproduction revision](https://github.com/FogOfWarAI/shuach/tree/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b).

Shuach treats OwO and DAWN as outcome predictors alongside roster and tabular models—their player-history input contract does not make them a separate target task. Across the catalog, **model architecture**, **input contract**, **executable adapter**, and **empirical evidence** are tracked independently so you can tell at a glance what is compatible and what has a ready-to-run benchmark driver.

Inspect the catalog and test compatibility from the CLI:

```bash
gamematch models
gamematch models --task outcome_prediction
gamematch input-profiles
gamematch check-models --profile overwatch-history --models history_deepsets owo dawn
gamematch check-models --profile league-history --models owo dawn
gamematch check-models --profile duel-ratings --models elo glicko_duel
gamematch outcome-benchmark --config examples/uci-smoke.json --dry-run
gamematch outcome-benchmark --config examples/uci-smoke.json --output runs/uci-new
```

The outcome and future-rating catalog lists **37 model IDs**: 33 base models/baselines plus 4 named NeuralAC variants (multi-task architectures such as `mlp` share a single ID). Opponent selection, queue release, and next-day participation are exposed through separate APIs—see [Matching policies](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/docs/matching-api.md#pair-individual-opponents) and [Coverage by matchmaking stage](model-cards.md#coverage-by-matchmaking-stage).

## Compatibility and execution are distinct

| Input profile | Target | Compatible estimators | Execution route |
| --- | --- | --- | --- |
| **Hero rosters** | Binary loss/win | Prior, Linear, Signed Hero, Logistic, LightGBM, FM, MLP, Deep Sets, Set Transformer, GAE, NRT, NeuralAC (+ 4 variants) | Unified native runner |
| **Overwatch history** | Loss / draw / win | Static Deep Sets, History Deep Sets, OwO Transformer, OwO, DAWN | Unified native runner (all 3 classes retained) |
| **LoL player history** | Binary loss/win | History Deep Sets, OwO, aggregated Logistic / LightGBM | Separate frozen research drivers |
| **LoL player history** | Binary loss/win | Static Deep Sets, OwO Transformer, DAWN | General model API only (full dataset driver not yet integrated) |
| **DBD context** | Ordered 0–4 eliminations | Prior, History Frequency, Logistic, LightGBM, MLP, Ordinal MLP | Unified native runner |
| **Overwatch event replay** | Loss / draw / win | Elo, TrueSkill, OpenSkill (Plackett–Luce, Bradley–Terry full, Thurstone–Mosteller full) | Unified native runner with delayed state updates |
| **Individual duel replay** | Expected left-side points (`0`, `0.5`, `1`) | Elo, Glicko-1, Yuksel incremental, Yuksel zero-sum | [Lichess fixed-clock experiment](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/benchmarks/duels/README.md) & event replay API |

**Key rules:**
- **Future-rating regression stays separate:** Future observed-rating models run under `skill-benchmark`; their continuous rating target must never be conflated with a match-outcome label or accuracy score.
- **Metadata check vs. runnable driver:** `check-models` checks catalog metadata only and reports `input_compatible` and `native_runner_ready` separately—input compatibility does not imply a finished dataset driver or empirical benchmark exists. Requests for missing adapters fail before loading data or creating run directories, and features are never silently invented or dropped.
- **Unified dispatch:** `outcome-benchmark` dispatches the four native protocols (`pilot`/`final`, `temporal_completed_player_history`, `temporal_predator_outcome`, `temporal_delayed_feedback`) without altering their artifact layouts, selection rules, or class semantics. Task-specific CLI commands remain available. Always use a fresh output directory when code changes.

## History models without game-specific class assumptions

`build_history_outcome_model` constructs history networks from an explicit `HistoryOutcomeSpec`, supporting both binary 5v5 and three-class 6v6 tasks through the same API. See [Model implementation cards](model-cards.md) for architecture diagrams of every model family.

![OwO (CUPID) player-history architecture](assets/models/owo.svg)

![DAWN (CHAMP) domain-aware player-history architecture](assets/models/dawn.svg)

```python
from gamematch.models.outcomes import HistoryOutcomeSpec, build_history_outcome_model

spec = HistoryOutcomeSpec(
    history_features=25,
    static_features=6,
    team_sizes=(5, 5),
    history_length=10,
    outcome_labels=("loss", "win"),
    domains=1,
)
model = build_history_outcome_model("dawn", spec, width=16, heads=2, layers=1)
# logits = model(history, static, history_valid, domain)
# logits[:, i] corresponds to spec.outcome_labels[i]; train with cross-entropy.
```

**Important constraints and validation:**
- **Domain inputs for DAWN:** DAWN requires a declared domain count and a target-domain vector. Passing a constant zero domain on a single-mode dataset is computationally valid, but cannot establish cross-mode transfer.
- **Equal-size teams required:** The current history tensor encoder requires two equal-size teams. Asymmetric requests (such as 1v4) fail rather than silently padding teams without a player mask, and hero-only files cannot supply player histories without a declared player-history adapter.
- **Pooling defaults:** `build_history_outcome_model` defaults to unordered players with team/view pooling—an explicit adaptation that does not replace the reference global-readout or tuned HPO checkpoints. Always restore exact saved hyperparameters for inference.
- **Batch validation:** Call `validate_history_batch` once at the data boundary (to avoid GPU synchronization inside training loops). It checks shapes, masks, finite values, class/domain indices, and—when timestamp tensors are supplied—strict availability (`history_available_at < prediction_time`). Empty player histories are supported. Note that batch validation reports whether timestamps were provided, but cannot certify raw data authenticity, train-only scaling, or split independence.

Run `python examples/history_outcomes.py` to verify a single CPU training step and exact checkpoint reload for Deep Sets, OwO, and DAWN on generated binary and three-class fixtures (a software check, not an efficacy experiment).

## Comparisons and paper citations

See the [model bibliography](papers.md) for full references. When reporting OwO or DAWN runs, cite CUPID and CHAMP respectively and state the exact history channels and pooling mode used:

<!-- bib: cupid champ -->

Compare architectures strictly under the same input information, data split, target definition, and selection/calibration budgets. Evaluate extra history fields in separate information-set contrasts—higher accuracy with richer inputs does not isolate an architectural gain—and never pool accuracy across distinct tasks into a single leaderboard.

