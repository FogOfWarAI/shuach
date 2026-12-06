# Unified feature contracts

Shuach originally shipped seven parallel, hard-coded tensor contracts: [Data contracts](data-contracts.md) documented them in prose and `catalog.py` stored `input_schema` as a label string, but neither drove validation, encoding, or model construction. `gamematch.features` turns those descriptions into an executable contract that requires only NumPy (no PyTorch).

## Core declaration dimensions

Each field is specified along four structural axes plus a single temporal availability predicate:

| Dimension | Values | Why it exists |
| --- | --- | --- |
| **Modality** | `COEFFICIENT`, `DENSE`, `SEQUENCE` | ID-keyed sparse tokens, fixed-width floats, and masked time series require distinct encoders. |
| **Scope** | `MATCH`, `TEAM`, `PLAYER` | Match-level context (map, mode, domain, lobby, prediction time) sits cleanly alongside team and player inputs. |
| **Sides** | `sides = 1` or `2` | Prevents two-sided matchmaking tasks and single-sided tasks (DBD predator, Dota focal player) from silently mixing. |
| **Structure** | `SET`, `ORDERED`, `SINGLE` | Declares the inductive bias so pooling and side-swap augmentation are derived rather than hand-coded. |
| **Timing** | `available_at` + `schema.at(t)` | One strict predicate (`available_at < prediction_time`) replaces fragile PRE/POST tags; "post-game" is a property of when you predict, not of the field itself. |

## One canonical layout

Every feature array is lifted to `[B, S, N, T, C]` (batch, sides, players per side, time steps, channels). Scope determines which axes collapse to `1`, and only `SEQUENCE` fields have `T > 1`. A `COEFFICIENT` field carries integer indices plus optional float weights, with index `0` reserved for unknown/padding tokens.

| Scope / modality | Natural input | Canonical layout |
| --- | --- | --- |
| `MATCH` / dense | `[B, C]` | `[B, 1, 1, 1, C]` |
| `TEAM` / dense | `[B, S, C]` | `[B, S, 1, 1, C]` |
| `PLAYER` / dense | `[B, S, N, C]` | `[B, S, N, 1, C]` |
| `MATCH` / sequence | `[B, T, C]` | `[B, 1, 1, T, C]` |
| `TEAM` / sequence | `[B, S, T, C]` | `[B, S, 1, T, C]` |
| `PLAYER` / sequence | `[B, S, N, T, C]` | `[B, S, N, T, C]` |

Callers always pass natural-shaped arrays to `FeatureBatch.from_natural(...)`. Calling `batch.validate()` verifies shapes, dtypes, finiteness, mask alignment, vocabulary bounds, post-match isolation, and strict `available_at < prediction_time`.

## Declare a track

```python
from gamematch.features import (
    FeatureSchema, FeatureSpec, OutputSpec, Modality, Scope, Structure,
)

schema = FeatureSchema(
    name="my_track",
    sides=2,
    players=5,
    task=OutputSpec("left_win", "binary"),
    features=(
        FeatureSpec("hero_id", Modality.COEFFICIENT, Scope.PLAYER, 1,
                    vocab_size=114, reduce="sum", group="roster"),
        FeatureSpec("history", Modality.SEQUENCE, Scope.PLAYER, 5,
                    steps=10, mask=True, available_at="history_available_at"),
        FeatureSpec("static", Modality.DENSE, Scope.PLAYER, 13),
        FeatureSpec("map_id", Modality.COEFFICIENT, Scope.MATCH, 1,
                    vocab_size=16),
    ),
)
print(schema.to_json())
```

Adding a feature takes one `FeatureSpec` and one input array—no edits to adapters, model signatures, or runners. Call `schema.cells()` to inspect which `(modality, scope)` combinations are populated (`MATCH × SEQUENCE` and most `TEAM × *` cells remain open for queue context and party statistics).

## Inspect and encode from CLI or Python

Inspect any registered profile from the terminal:

```bash
gamematch feature-schema --profile overwatch-history
gamematch input-profiles
```

Every `InputProfile` exposes a `feature_schema` key and an `executable_schema` property, with `catalog.feature_schema_for(name)` as the public Python lookup. (`check_models()` retains its original string labels for backward compatibility.)

Encode a natural batch with the NumPy reference encoder:

```python
from gamematch.features import FeatureBatch, FeatureEncoder, predictor_schema

batch = FeatureBatch.from_natural(
    schema,
    hero_id=...,
    history=...,
    history__valid=...,
    static=...,
    map_id=...,
)
report = batch.validate()
inputs = FeatureEncoder(schema, dim=32)(batch)
# inputs.tokens [B, S, N, D], inputs.valid [B, S, N],
# inputs.match_context [B, D], inputs.team_context [B, S, D]
```

**How timing is enforced:**
- `schema.at(prediction_time, available_at)` summarizes which fields are observable across the supplied batch.
- During encoding, both encoders apply the strict cutoff `available_at < prediction_time` to each candidate, player, and step individually: a late history step is masked at its own position while the player's static features still contribute. If no timestamps are supplied for a timed field, scoring omits that field.
- `batch.validate()` explicitly rejects late observed steps when auditing source data.
- A post-game forecast (such as Dota future rating) passes a later `prediction_time` so its snapshots remain visible, whereas a pre-match forecast excludes them. Labels live in `OutputSpec`, never in `features`. (`predictor_schema(schema)` is a legacy alias that retains all fields unless `prediction_time` is supplied.)

## Output contracts

`OutputSpec` unifies `binary`, `multiclass`, `ordinal`, `regression`, and `assignment` heads with an ordered label vocabulary, output dimension, and link function—replacing ad-hoc outcome labels, five-column elimination arrays, standardized rating residuals, and assignment dictionaries with a single declarative spec.

For exact input array shapes, mask keys, timing arguments, and error messages, see [Supplying inputs](inputs.md).

## Train a model straight from a schema

With the `neural` extra installed, any declared schema becomes a trainable PyTorch model in a few lines. `SchemaModel` applies the same layout and visibility rules as `FeatureEncoder` with learnable tables and projections, building the output head directly from `OutputSpec`:

```python
from gamematch.features import SCHEMAS, make_model_from_schema, sample_inputs

schema = SCHEMAS["overwatch_history"]       # or your own FeatureSchema
model = make_model_from_schema(schema, dim=16)
batch = sample_inputs(schema, batch=32)     # or FeatureBatch.from_natural(...)
logits = model(batch)                        # [B, 1] or [B, num_labels]
probs = model.predict_proba(batch)           # link function applied for inference
```

A runnable training loop covering every catalog profile (with no dataset download needed) is provided in `examples/schema_model.py`:

```bash
python examples/schema_model.py --profile hero-roster --steps 20
```

The contract layer remains PyTorch-free: `import gamematch.features` works on a base install, and only `SchemaModel`, `SchemaEncoder`, `make_model_from_schema`, and `make_head` require the `neural` extra.

## Generate sample data from any contract

`sample_inputs(schema, batch, seed=...)` constructs a valid `FeatureBatch` from a schema alone—populating natural shapes, validity masks, coefficient slots, and strict `available_at < prediction_time` timestamps. Use it for smoke tests, tutorials, or validating a new pipeline before wiring up real data, then swap in `FeatureBatch.from_natural(schema, ...)` once your data loader is ready.

## Migration status and limits

- **Benchmark runner migration:** The contract layer and `SchemaModel` bridge are complete and ready for new tracks and demos, while the **existing benchmark runners still consume their native tensors**. Migrate existing tracks one at a time with explicit regression comparisons.
- **Built-in coverage:** `SCHEMAS` covers all seven catalog profiles plus `synthetic_world` and `decision_assignment`, mirroring current adapter widths (e.g., 5/13 history channels, 114 heroes). Updating an adapter requires updating its spec.
- **Tested cell coverage:** All nine `(modality × scope)` cells are covered by tests, including `MATCH × SEQUENCE`, with natural-shaped masks lifted to canonical `[B, S, N, T]`.
- **Symmetry and draws:** For exchangeable teams, binary logits negate cleanly under side swap and ordered class probabilities reverse (including with one-hot augmentation targets). The draw logit uses the team mean and absolute difference so it can model mode-specific draw rates even when both teams have equal strength.
- **Unequal teams, factions, and roles:** Set `players_per_side=(1, 4)` for unequal sides, `side_roles=("attack", "defend")` for distinct equal-sized sides (preserving directional scoring), or `role_slots=(("captain", "flex", "flex"), ("captain", "flex", "flex"))` on a 3v3 schema (arranging each side's players in that order; repeated role names share weights). Explicitly ordered static player fields without slot names use position indices, and ordered sequences use time positions.
- **Vocabulary & checkpoint fingerprints:** When fitting a coefficient vocabulary, record its ordered mapping digest in `FeatureSpec.vocabulary_values_sha256` on both the adapter and model schema (the native contract exposes the same digest; without it, only `vocab_size` is checked). New `SchemaModel.state_dict()` checkpoints embed the contract hash; older checkpoints without that hash require their original code and schema, and models trained before the revised draw head, directional pooling, or position gates must be retrained before comparison.
- **Synthetic decision intervals:** Bootstrap intervals on synthetic decisions remain exploratory marginal intervals because oracle regret and training labels come from the same hidden generator.
