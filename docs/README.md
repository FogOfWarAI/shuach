# Shuach · 耍起

Machine learning for balanced multiplayer matchmaking: estimate who is likely to win, then use that prediction to decide how a lobby should split into teams.

[Run your first match](getting-started.md){ .md-button .md-button--primary }
[Browse the Python API](reference/index.md){ .md-button }

<div class="match-example" markdown="1">

**One lobby, two teams**

Ava (6) and Bo (4) can captain a team, while Cy (3) and Di (1) fill the flex slots. Pairing Ava with Di and Bo with Cy gives each team one captain and an equal total rating of 7.

</div>

[See the constraints, scorer, and executable example](matching-api.md#work-through-a-four-player-lobby)

## Follow a match from data to decision

| Stage | Responsibility | Key interfaces |
| --- | --- | --- |
| **Inputs** | Dataset adapters load historical records; for a declared schema, callers pass natural-shaped arrays and timestamps. | `gamematch.data`, `FeatureBatch.from_natural` |
| **Feature processing** | Applies scope, validity masks, strict availability cutoffs, and pooling rules to build match and team representations. | `gamematch.features.FeatureEncoder` (reference), `SchemaEncoder` (trainable) |
| **Models** | Maps representations to logits or numeric forecasts. Published benchmark runners also provide model-specific adapters. | `gamematch.models`, `gamematch.features.make_model_from_schema` |
| **Tasks** | Defines the target, label order, output width, loss, and side-swap behavior. Assignment objectives live in the matching layer. | `gamematch.tasks.OutputSpec`, `gamematch.matching` |
| **Evaluation** | Scores held-out binary, multiclass, ordinal, and regression predictions; synthetic decision runs also measure assignment regret against a known oracle. | `gamematch.evaluation`, `decision-benchmark` |

## Choose where to start

| Goal | Recommended reading |
| --- | --- |
| Estimate player skill using only results available at match time | [Player ratings](api.md#rating-adapters) · [Data contracts](data-contracts.md) |
| Estimate a lineup’s win probability | [Outcome models](outcome-models.md) · [Predict with a saved fit](inference-api.md) |
| Keep parties together and fill required role slots | [Generate candidates](matching-api.md#generate-candidates) · [Score candidates in batches](matching-api.md#score-candidates-in-batches) |
| Use a survey method and check its reproduction status | [Survey method APIs & examples (中文)](survey-api.md) · [Literature coverage](literature-coverage.md) |
| Declare custom input features or output heads | [Unified feature contracts](feature-schema.md) |
| Understand how the feature framework works | [Feature framework design](feature-framework-design.md) |
| Build the exact arrays a schema expects | [Supplying inputs](inputs.md) · [Data contracts](data-contracts.md) |
| Audit prediction quality and compare team assignments | [Reproducing experiments](reproduction.md) · [Evaluation API](research-api.md#evaluation) |

## Look up an interface

- **By symbol or module:** Browse the searchable [Python API reference](reference/index.md).
- **By workflow and data shape:** Read the [Python API guide](api.md) for worked calls and input conventions.
- **From the terminal:** Check the [CLI reference](cli.md) for subcommands, flags, and output files.

[Model papers and BibTeX](papers.md) · [中文入门](start-zh.md) · [中文 API 指南](api-zh.md)
