# Feature framework design

This is the conceptual guide to Shuach's unified input framework. For exact array shapes and error messages, see [Supplying inputs](inputs.md); for the full declaration API, see [Unified feature contracts](feature-schema.md).

![Feature framework data flow](assets/feature-framework.svg)

## The one-sentence idea

Declare a benchmark track once as a `FeatureSchema`, and that single object drives validation, encoding, model construction, loss selection, and reporting—without editing model signatures or runners when you add a feature.

## Why build a unified layer?

Historically, each of the seven data tracks hard-coded its tensor shapes in three separate places: its data adapter, a documentation table, and a model signature. Adding a new feature meant updating all three by hand with nothing verifying they stayed in sync.

The feature framework turns those descriptions into an executable contract split cleanly into two layers:
- **Contract layer (`gamematch.features.schema`):** Pure Python plus optional NumPy. Runs on a base install with no PyTorch.
- **Trainable bridge (`gamematch.features.torch_bridge`):** Requires the `neural` extra and loads lazily, keeping `import gamematch.features` lightweight.

## The structural axes

Each `FeatureSpec` positions a field along four independent structural axes (with temporal availability handled by a single timestamp predicate described below):

| Axis | Values | Question it answers |
| --- | --- | --- |
| `modality` | `COEFFICIENT`, `DENSE`, `SEQUENCE` | Is this a vocabulary of IDs, a fixed vector, or a masked time series? |
| `scope` | `MATCH`, `TEAM`, `PLAYER` | Does this belong to the whole match, one side, or an individual player? |
| sides | `schema.sides = 1` or `2` | Does the task have a left/right team axis? |
| `structure` | `SET`, `ORDERED`, `SINGLE` | Are members exchangeable, position-ordered, or a single entity? |

When omitted, `structure` is inferred from `scope` (`MATCH → SINGLE`, `TEAM → ORDERED`, `PLAYER → SET`). This declaration directly governs model behavior: `SET` applies permutation-invariant pooling, `ORDERED` applies position-dependent weights to sequence steps or static player slots, and `SINGLE` skips pooling.

On the output side, `OutputSpec.orientation` specifies how labels respond when the two sides swap: `ANTISYMMETRIC` tasks (win/loss, WDL) produce a side-sensitive context, symmetric tasks use an invariant mean, and directional tasks with distinct sides preserve their ordered team representations.

## One canonical layout

Every feature array is lifted into a single 5-D layout—`[B, S, N, T, C]` (batch, sides, players per side, time steps, channels)—with non-applicable axes collapsing to `1`. Callers only supply the batch size `B` and natural-shaped arrays; the schema derives every other dimension.

This uniform lift lets one validator check every track, one encoder handle every modality, and one model interface consume the result. Masks follow the exact same rule: each mask has the feature's natural shape minus the channel axis and lifts to `[B, S, N, T]`, allowing `MATCH × SEQUENCE` fields to work seamlessly even though their natural mask is just `[B, T]`.

## The pipeline, stage by stage

1. **Declare:** Define `FeatureSpec(...)` entries and one `OutputSpec` (the built-in definitions in `SCHEMAS` serve as ready-to-copy templates).
2. **Lift:** Call `FeatureBatch.from_natural(schema, **arrays)` to lift natural-shaped arrays into canonical form, or `sample_inputs(schema)` to synthesize a valid data-free batch for smoke tests and tutorials.
3. **Evaluate time:** Call `schema.at(prediction_time, available_at)` to obtain a `SchemaView` listing the fields observable at that moment alongside a report of any excluded steps.
4. **Encode:** Pass the batch to `SchemaEncoder` (trainable PyTorch) or `FeatureEncoder` (deterministic NumPy reference). Both share the exact same visibility logic, so they can never disagree about which inputs are visible.
5. **Produce model inputs:** Both encoders return a `ModelInputs` bundle containing `tokens [B, S, N, D]`, `valid [B, S, N]`, `match_context`, and `team_context`—the single interface seen by downstream models.
6. **Derive training pieces:** `SchemaModel` builds the prediction head from `OutputSpec`, `model.criterion()` and `model.targets()` derive the loss and target shape, and `model.augmented_batch()` applies side-swap augmentation with the matching label flip.

## Time is one predicate, not a tag

Shuach deliberately avoids `PRE_MATCH` / `POST_MATCH` field tags: "post-game" describes **when** you predict, not an intrinsic property of a feature. All temporal checks follow a single strict inequality:

```text
available_at < prediction_time   (strict; equality counts as a leak)
```

`schema.at(t)` and `FeatureBatch.validate()` share one implementation for key resolution, scalar broadcasting, row alignment, and mask handling—accepting timestamps keyed by either `spec.available_at` or the feature name, checking only unmasked steps, and broadcasting scalar prediction times across the batch. Sharing this code prevents silent mismatches where validation passes while an encoder quietly drops an input.

Key implications:
- A post-game forecast (such as Dota future rating) supplies a later `prediction_time`, keeping its snapshot features legally visible.
- `available_at=None` marks a field with no temporal constraint (not an "untrusted" field).
- Labels live exclusively in `OutputSpec` and never appear inside `features`.
- `predictor_schema(schema)` is a legacy compatibility alias: with no timestamp argument it retains all fields; with a `prediction_time` it delegates to `at(...)`.

## What is derived instead of hand-coded

| Declaration | Derived behavior |
| --- | --- |
| `FeatureSpec.structure` | Pooling mode and position-dependent weighting |
| `OutputSpec.kind`, `link`, `dim` | Output head width and inference activation |
| `OutputSpec.criterion()` | Loss function (`BCEWithLogits`, `CrossEntropy`, `MSE`) |
| `OutputSpec.orientation` | Signed side pooling, bias-free head where provable, and side-swap label rule |
| `schema.at(t)` | Batch-wide field visibility summary (encoders apply the same cutoff per observation) |
| `FeatureSchema` itself | Sample batch generation, validation report, CLI JSON output, and JSON round-trip |

The core guarantee is that no declaration is silently ignored: every option is either honored by the runtime or rejected at construction. For example, unimplemented reductions (`max`, `last`) now raise `ValueError` immediately rather than quietly falling back to `sum`.

## Adding a new track

1. Define a `FeatureSchema` with your `FeatureSpec` fields and an `OutputSpec`, and register it in `SCHEMAS` if you want CLI and catalog discovery.
2. Verify the contract with `sample_inputs(schema)` and `batch.validate()`.
3. Build `model = make_model_from_schema(schema)` and train using `model.criterion()` and `model.targets(batch)`.
4. Once your real data loader is ready, replace `sample_inputs` with `FeatureBatch.from_natural(schema, ...)`, supplying `prediction_time` and `available_at` for any timed fields.
5. Run `python examples/schema_model.py --profile <name>` for a data-free end-to-end smoke test (a complete training loop lives in `examples/schema_model.py`).

## Where the input layer and the decision layer disagree

This is the most important architectural boundary to understand before wiring up a non-standard lobby: **the decision layer is more general than the input layer.**

- `gamematch.matching.constraints.constrained_assignments` supports **unequal** team sizes, ordered role slots per side (with repeated role names treated as interchangeable), and premade party constraints.
- `exchangeable_sides=True` is allowed only for equal team sizes with identical slot layouts and is rejected otherwise.
- `gamematch.matching.search` streams feasible candidates in batches under time or candidate budgets rather than operating on one static roster tensor.

When bridging the two layers, the adapter places each candidate assignment into canonical `[B, S, N, T, C]` order:
- `players_per_side` records the actual player count per side while `N` is the padded maximum;
- `side_roles` identifies factions and `role_slots` identifies each real player's role (identical role names share a gate);
- Equal-sized sides with matching faction and slot declarations support side-swap augmentation, though the solver still requires a swap-invariant objective before discarding mirrored candidates;
- Party membership and role eligibility remain feasibility rules inside the assignment generator.

## Current limits

- **Native runners not yet migrated:** Existing benchmark runners still consume their native tensors rather than `SchemaModel`; any future migration should happen one track at a time with explicit regression comparisons.
- **Supported reductions:** Only reductions implemented by both encoders (`sum`, `mean`) are accepted; custom aggregations require extending the encoders.
- **Assignment outputs:** An `assignment` output kind has no canonical training loss—calling `model.criterion()` raises an error because assignment objectives must be passed explicitly through the matching API.
- **Synthetic decision intervals:** Bootstrap intervals on synthetic decisions remain exploratory marginal intervals because oracle regret and training labels share the same hidden generator.
- **Adapter widths:** Channel widths and vocabulary sizes in `SCHEMAS` mirror current adapters (e.g., 5/13 Overwatch history channels, 114 heroes); updating an adapter requires updating its schema spec as well.
