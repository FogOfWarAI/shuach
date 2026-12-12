# Python API guide

These model descriptions and examples use the [reproduction revision](https://github.com/FogOfWarAI/shuach/tree/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b).

[Model architecture walkthroughs and source excerpts (中文)](model-structures.md)

Start from the data you have. To score a hero lineup with a trained predictor, two lists of five **hero IDs** are enough. To track **player ratings**, you also need persistent player IDs and timestamps telling when each previous outcome became available. [中文 API 指南](api-zh.md)

| What you have | What you want | Entry point |
| --- | --- | --- |
| A small lobby, party or role rules, and a scoring function | The feasible split with the lowest cost | [Team assignment API](matching-api.md) |
| Completed hero lineups and match outcomes | Train a left-side win predictor | `gamematch.outcomes.run_outcomes` |
| A completed training run and new observations | Score batches with saved vocabularies, preprocessing, and calibration | [Saved predictors](inference-api.md) |
| Time-ordered player matches with results | Replay an online rating system | [Rating adapters](#rating-adapters) |
| Dated account activity in a game archive | Forecast next-day appearance from today's play and a 6-day window | `gamematch.models.participation.NextDayParticipation` · [Benchmark & risk set](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/benchmarks/duels/README.md) |
| A new dataset or custom neural architecture | Inspect record schemas, tensor shapes, and model factories | [Research API reference](research-api.md) |
| Multi-team winners, signed score margins, or an arrival queue | Update multi-team skills, choose queue release policies, or actively compare opponents | [Survey method APIs (中文)](survey-api.md) |

**Additional survey modules (base install):**
- **Multi-team ratings (`gamematch.models.survey_team_effects`):** Instantiate `MonotoneTeamRating`, call `probabilities(teams)` before observing the winner, then pass the zero-based winning team index to `gradients(...)` and apply the update once via `skill.update(...)`.
- **Batch margin ratings (`gamematch.models.hypernode_svr`):** Estimate continuous player skills from finished matches with signed score margins.
- **Queue policies & active pairing:** `gamematch.matching.team_policies` evaluates release policies on binary arrival streams, while `gamematch.matching.active_pairs` queries outcomes through a round callback.

Each survey method records its published task, adapted endpoint, and comparison results in the [reproduction ledger](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/docs/literature-reproduction.csv) and [transfer ledger](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/docs/literature-transfers.csv).

## Try a four-player lobby

Suppose Ana, Bo, Cy, and Di have ratings of 8, 7, 3, and 2, and we want two teams of two with the smallest difference in total rating. Because swapping sides does not change this cost, setting `exchangeable_sides=True` reduces the search to 3 distinct partitions:

```python
from gamematch.matching.constraints import constrained_assignments
from gamematch.matching.search import minimize_assignments

ratings = {"Ana": 8, "Bo": 7, "Cy": 3, "Di": 2}

def totals(batch):
    return [
        tuple(sum(ratings[p] for p in team) for team in assignment.teams)
        for assignment in batch
    ]

result = minimize_assignments(
    constrained_assignments(ratings, sizes=(2, 2), exchangeable_sides=True),
    score_candidates=totals,
    objective=lambda scores: [abs(left - right) for left, right in scores],
)
assert result["assignment"].teams == (("Ana", "Di"), ("Bo", "Cy"))
assert result["cost"] == 0 and result["candidate_count"] == 3
```

Both teams sum to 10 (`cost == 0`). `score_candidates` receives a batch of candidate assignments, and `objective` must return one finite real cost per item. Equal costs break in favor of the earliest candidate in enumeration order; an empty feasible set raises `ValueError`. To add party and role constraints, see the [matching reference](matching-api.md).

## Check whether a model can run on your data

You can verify input compatibility and execution routes from the catalog without downloading data:

```python
from gamematch.catalog import check_models
from gamematch.outcomes import plan_outcomes

config = {
    "protocol": "pilot",
    "datasets": ["uci-dota2"],
    "models": ["signed_hero", "set_transformer"],
    "seeds": [0],
}
plan = plan_outcomes(config)
assert plan["profile"]["name"] == "hero-roster" and plan["native_runner_ready"]

check = check_models(profile="league-history", models=["owo", "dawn"])
assert [row["execution"] for row in check["models"]] == ["external_driver", "model_api_only"]
```

- **`check_models(profile, models)`**: returns one status dictionary per requested model (`input_compatible` for the data contract, `execution` for the available entry point). Unknown or duplicate IDs raise `ValueError`.
- **`plan_outcomes(config)`**: validates an in-memory config dictionary and raises `ValueError` on incompatible native requests before touching disk.
- **`run_outcomes(config_path, workspace, output)`**: reads a **JSON file**, runs the matching native adapter using data under `workspace`, and writes outputs to a fresh `output` directory. Returns a `Path` to `report.md` (hero models) or `results.json` (history, asymmetry, and rating tracks).

To train the two hero models above, follow the [worked model comparison](model-additions.md). Run `gamematch models` for a full JSON list of registered IDs.

## Train and reload a hero predictor

| Step | Entry point | Inputs and return value |
| --- | --- | --- |
| **Prepare data** | `gamematch.data.heroes.prepare` | Takes a dataset key and `Path` to the data root. Returns train/valid/test records, a training-fitted vocabulary, and a manifest. |
| **Build a raw network** | `gamematch.models.make_model` | Takes a model ID and vocabulary size. Expects **encoded** `int64` rosters shaped `[matches, 2, 5]` and outputs one raw logit per match (apply sigmoid once to get a probability). |
| **Predict from a saved run** | `gamematch.inference.HeroPredictor` | Pass the trained seed directory to the constructor. `predict(rosters)` accepts **raw integer hero IDs** of shape `[matches, 2, 5]` and returns win probabilities directly. |

Keep the model directory inside its original run tree so `HeroPredictor` can locate the saved vocabulary. In the returned array `p`, a value like `p[i] == 0.7` means the model estimates a 70% chance that the **first (left)** side in row `i` wins. See the [saved predictor guide](inference-api.md) for imports, directory layout, and a complete example, or browse [Model implementation cards](model-cards.md) for architecture diagrams of every model family.

## Rating adapters

![Online player rating systems and delayed-feedback replay](assets/models/online-ratings.svg)

`gamematch.models.ratings` provides `TeamElo()`, `GlickoDuel()`, `TrueSkillRating()`, and `OpenSkillRating(algorithm="PlackettLuce")`. Install the `rating` extra for TrueSkill and OpenSkill. OpenSkill also accepts `BradleyTerryFull` and `ThurstoneMostellerFull` (see [model additions](model-additions.md) for their catalog IDs in JSON configs).

| Operation | Behavior |
| --- | --- |
| `model.features((left, right))` | Returns a scalar win score on a log-odds scale from current player states. |
| `model.update((left, right), outcome)` | Updates player states in place (`0` = left loss, `1` = draw, `2` = left win). |
| `outcome-benchmark` (`temporal_delayed_feedback`) | Replays outcomes strictly after they become available and fits a validation calibrator. Saved probability columns are ordered `[left_loss, draw, left_win]`. |

Calling `update` directly puts timeline control in your hands: when predicting at time `t`, only deliver earlier results with `available_at < t`.

When citing a rating adapter, reference Elo's rating system, the TrueSkill paper, or the OpenSkill software paper together with Weng & Lin's update algorithms:

<!-- bib: elo trueskill openskill weng2011 -->

## Read a run and diagnose a failed call

Call `gamematch.reporting.create_run_report(run_directory, output=None)` to generate a Markdown summary report (returns its `Path`) alongside a machine-readable `summary.json` tracking declared vs. completed jobs. Aggregate means are reported only once every required seed has completed. See the [reproduction and auditing guide](reproduction.md) for verification tools.

| Symptom | What to check |
| --- | --- |
| Model exists, but input profile is rejected | Inspect `check_models(...)["models"]` for the exact reason. For example, Overwatch history models require player histories, whereas hero drafts contain only character IDs. |
| Checkpoint or vocabulary file not found | Point the predictor to the specific `seed-*-*` model directory and keep its parent run directory (and preprocessing files) intact. |
| Reusing a run raises a fingerprint error | Compare your current source, data, and config with `manifest.json`; use a fresh output directory for modified experiments. |
| Metric function rejects the prediction array | Binary metrics expect `[N]` positive-class probabilities; multiclass metrics expect `[N, C]` rows summing to 1. See [metric definitions](research-api.md#evaluation). |

## Exploratory hyperparameter search

The tuning engine operates on already-transformed partitions. See the [research API](research-api.md#exploratory-hyperparameter-search) for `fit`, `reload_model`, and `predict_raw` signatures, and the [hyperparameter search guide](hyperparameter-search.md) for candidate budgets, seeds, and recovery rules.
