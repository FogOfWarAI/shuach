# Supplying inputs

This guide covers the **input side** of the [unified feature contract](feature-schema.md): which arrays to pass, what shapes they take, and how Shuach lifts them into the canonical layout. For the domain semantics of each public dataset (columns, timing assumptions, and limits), see [Data and evidence contracts](data-contracts.md).

In short: declare a `FeatureSchema`, pass natural-shaped arrays to `FeatureBatch.from_natural(...)`, call `validate()`, and hand the batch to either encoder. You never have to build the 5-D `[B, S, N, T, C]` tensor manually.

## How each input is declared

Every field is defined by four structural properties plus an optional availability timestamp key:

| Property | Values | What it controls |
| --- | --- | --- |
| `modality` | `COEFFICIENT`, `DENSE`, `SEQUENCE` | How channels are interpreted and encoded |
| `scope` | `MATCH`, `TEAM`, `PLAYER` | Which side and player axes are present |
| side count | `schema.sides = 1` or `2` | Whether a left/right team axis exists |
| `structure` | `SET`, `ORDERED`, `SINGLE` | Inductive bias: pooling behavior and side-swap symmetry |
| `available_at` | timestamp key, or `None` | Strict temporal cutoff (`available_at < prediction_time`) |

There is **no `PRE_MATCH` / `POST_MATCH` flag**. Temporal availability follows one predicate—`available_at < prediction_time`, evaluated by `schema.at(t)`—while `available_at=None` denotes a static field with no timing constraint. Labels live in `OutputSpec` and never appear inside `features`.

Internally, every field is lifted to canonical shape `[B, S, N, T, C]` (batch, sides, players per side, time steps, channels), collapsing non-applicable axes to `1`:
- `scope=MATCH` → `S = 1, N = 1`
- `scope=TEAM` → `N = 1, S = schema.sides`
- `scope=PLAYER` → `S = schema.sides, N = schema.players`
- `modality=SEQUENCE` → `T = spec.steps` (otherwise `T = 1`)

Call `schema.natural_shape(spec, B)` to see the shape you should supply and `schema.canonical_shape(spec, B)` to inspect the lifted 5-D shape.

## Natural shape by cell

`schema.natural_shape(spec, B)` always includes the channel axis `C`, even when `C = 1`. As a convenience, `FeatureBatch.from_natural` also accepts arrays with a trailing `C = 1` omitted. Here `B` is batch size, `S = schema.sides`, `N = schema.players`, `T = spec.steps`, and `C = spec.width`.

| Scope | Modality | Natural array you pass | Lifted to |
| --- | --- | --- | --- |
| `MATCH` | `COEFFICIENT` / `DENSE` | `[B, C]` (or `[B]` when `C = 1`) | `[B, 1, 1, 1, C]` |
| `TEAM` | `COEFFICIENT` / `DENSE` | `[B, S, C]` (or `[B, S]` when `C = 1`) | `[B, S, 1, 1, C]` |
| `PLAYER` | `COEFFICIENT` / `DENSE` | `[B, S, N, C]` (or `[B, S, N]` when `C = 1`) | `[B, S, N, 1, C]` |
| any | `SEQUENCE` | Same as its scope with a `T` axis inserted (e.g., `[B, S, N, T, C]`) | `[B, S, N, T, C]` |

Worked examples using built-in schemas:

```python
import numpy as np
from gamematch.features import SCHEMAS

schema = SCHEMAS["hero_binary"]            # sides=2, players=5, one COEFFICIENT/PLAYER field
spec = schema.features[0]                  # hero_id: width=1, vocab=114
print(schema.natural_shape(spec, 4))       # (4, 2, 5, 1)   -- includes C axis
print(schema.canonical_shape(spec, 4))     # (4, 2, 5, 1, 1)
# from_natural also accepts (4, 2, 5): a trailing C=1 axis may be omitted

schema = SCHEMAS["overwatch_history"]      # SEQUENCE/PLAYER + DENSE/PLAYER + COEFFICIENT/MATCH
for spec in schema.features:
    print(spec.name, schema.natural_shape(spec, 4))
# history       (4, 2, 6, 10, 5)
# static        (4, 2, 6, 13)
# target_mode   (4, 1)             <- MATCH scope, C=1 (passing (4,) also works)
```

## The three modalities

### `COEFFICIENT` — discrete IDs with optional weights

Use for hero IDs, participant IDs, game modes, or any categorical vocabulary. `vocab_size` is required, and index `0` is reserved for unknown/padding tokens (contributing nothing). Pass either an integer ID array or a `(ids, weights)` tuple:

```python
from gamematch.features import FeatureBatch

ids = np.array([                       # [B, S, N] = [2, 2, 5] for two 5v5 rosters
    [[3, 7, 11, 0, 0], [2, 5, 9, 13, 17]],
    [[1, 4, 8, 12, 15], [6, 10, 14, 18, 21]],
])
weights = np.where(ids > 0, 1.0, 0.0)  # optional; defaults to all ones
batch = FeatureBatch.from_natural(schema, hero_id=(ids, weights))
```

`reduce` controls how coefficient bags are aggregated (`"sum"` by default, or `"mean"`). Unimplemented reductions such as `"max"` are rejected at construction, and validation rejects indices outside `[0, vocab_size)` as well as non-finite weights.

### `DENSE` — fixed-width real vectors

Use for ratings, player summaries, and numeric context. Supply a float array whose trailing axis equals `spec.width`:

```python
ratings = np.random.default_rng(0).normal(size=(B, 2, 6, 2))  # rating_state: width=2
```

The contract does not normalize dense values automatically—apply scaling in your adapter or a train-fitted transform and keep it consistent between training and inference.

### `SEQUENCE` — time steps with a validity mask

Every sequence field must declare `steps >= 2` and `mask=True`. Pass both the feature array and a boolean mask under the key `f"{name}__valid"`:

```python
schema = SCHEMAS["overwatch_history"]      # history: [B, 2, 6, 10, 5], mask key history__valid
rng = np.random.default_rng(0)
B = 4
raw = {
    "history": rng.normal(size=(B, 2, 6, 10, 5)),
    "history__valid": rng.random((B, 2, 6, 10)) < 0.85,
    "static": rng.normal(size=(B, 2, 6, 13)),
    "target_mode": rng.integers(0, 2, size=(B, 1)),
}
batch = FeatureBatch.from_natural(schema, **raw)
```

Masked positions are excluded during encoding and pooling. Built-in sequences are right-aligned with missing earlier steps masked—maintain that convention across training and inference. Both encoders reduce sequences using masked mean (unimplemented sequence reductions such as `"last"` are rejected at `FeatureSpec` construction).

## Timing: one predicate, not a binary tag

"Post-game" describes **when you predict**, not a property of a field. A post-game forecast (like Dota future rating) validly includes post-game snapshots, whereas a pre-match forecast excludes them—both follow one rule:

```python
view = schema.at(prediction_time, available_at)
print(view.field_names)      # fields observable at t
print(view.excluded)         # field -> count of violating steps
visible_schema = view.schema # reduced schema ready to build a model
```

- `available_at=None` on a spec → no temporal constraint (always visible).
- `available_at="some_key"` → the batch must supply that timestamp array, and every observed step must satisfy `available_at < prediction_time` strictly (equality is rejected as a leak).
- `predictor_schema(schema)` is a legacy alias that keeps every field when called with no timestamp, or delegates to `at(t)` when `prediction_time` is passed.

Passing timestamps at batch construction:

```python
batch = FeatureBatch.from_natural(
    schema,
    prediction_time=prediction_time,                        # scalar UTC seconds, or [B]
    available_at={"history_available_at": times},           # key = spec.available_at
    **raw,
)
batch.validate()   # verifies strict < for every observed step
```

Key `available_at` by the **timestamp name declared on the spec** (e.g., `"history_available_at"` for `overwatch_history`; the older form keyed by feature name is still accepted). Pass targets separately via `targets=` (never inside `features` or `ModelInputs`).

## Structure and orientation

`structure` defines the inductive bias along a scope's member axis and defaults to `MATCH → SINGLE`, `TEAM → ORDERED`, `PLAYER → SET`:

| `structure` | Meaning | Effect in `SchemaModel` |
| --- | --- | --- |
| `SET` | Exchangeable members (e.g., hero roster) | Permutation-invariant masked-mean pooling |
| `ORDERED` | Ordered player slots or timeline | Position-dependent weighting of players or steps |
| `SINGLE` | Single entity (e.g., map, mode) | No pooling |

`OutputSpec.orientation` governs side-swap behavior:
- **`ANTISYMMETRIC` (binary win/loss):** uses a signed side difference and a bias-free head so `f(swap(x)) == -f(x)`, and `model.augmented_batch(batch)` flips labels accordingly.
- **Exchangeable three-class WDL:** swapping teams reverses loss/win probabilities while preserving the draw probability. In the rating profile, `calibration_terms` channels 0 and 3 (`score` and `score × mode`) negate under swap while `abs(score)` and `mode` stay fixed.
- **Nonexchangeable / directed teams:** preserves ordered team representations.

`model.criterion()` and `model.targets(batch)` derive the exact loss and target tensor layout from `OutputSpec` automatically.

## The fastest path: generate a batch from a schema

`sample_inputs` generates a valid `FeatureBatch` directly from any schema—complete with natural shapes, masks, valid IDs, and strict timestamps—making it ideal for smoke tests and adapter prototypes:

```python
from gamematch.features import sample_inputs

batch = sample_inputs(SCHEMAS["overwatch_history"], batch=16, seed=0)
report = batch.validate()      # raises ValueError on any violation
```

Once your real loader is ready, replace `sample_inputs` with `FeatureBatch.from_natural(schema, ...)`.

## From arrays to a trainable model

The PyTorch bridge consumes the exact same `FeatureBatch` with no manual reshaping:

```python
from gamematch.features import make_model_from_schema

model = make_model_from_schema(SCHEMAS["overwatch_history"], dim=16)
logits = model(batch)                  # head built from schema.task
probs = model.predict_proba(batch)     # declared link applied
```

Gradients flow through every declared feature. See [Train a model straight from a schema](feature-schema.md#train-a-model-straight-from-a-schema) and `examples/schema_model.py` for a complete training loop.

## Built-in schema reference

| Schema key | `sides × players` | Fields (`modality / scope`) | Task |
| --- | --- | --- | --- |
| `hero_binary` | 2 × 5 | `hero_id` (coef/player, vocab 114) | binary |
| `overwatch_rating` | 2 × 6 | `rating_state` (dense/player, w2), `calibration_terms` (dense/match, w4) | multiclass (3 labels) |
| `overwatch_history` | 2 × 6 | `history` (seq/player 10×5), `static` (dense/player 13), `target_mode` (coef/match, vocab 2) | multiclass (3 labels) |
| `league_history` | 2 × 5 | `history` (seq/player 10×5), `static` (dense/player 13) | binary |
| `dbd_predator` | 1 × 1 | `environment_id` (coef/match, vocab 16), `avatar_id` (coef/match, vocab 32), `history_numeric` (dense/match, w9) | ordinal (5 labels) |
| `dota_future_rating` | 1 × 1 | `snapshots` (seq/player 12×6, ORDERED, timed), `lineups` (coef/team 5, vocab 114), `current_mean` (dense/match) | regression |
| `synthetic_world` | 2 × 5 | `participant_id` (coef/player, vocab 101) | binary |
| `decision_assignment` | 2 × 5 | `lobby` (coef/match, w10, vocab 101) | assignment |

Inspect any profile from the CLI:

```bash
gamematch feature-schema --profile overwatch-history
```

Note that catalog profile names use hyphens (`hero-roster` → `hero_binary`, etc.); both `catalog.feature_schema_for(name)` in Python and `gamematch feature-schema --profile ...` in the CLI resolve this mapping automatically. Table widths reflect current adapters—changing an adapter requires updating its schema spec as well.

## Common errors

| Error message | Cause | How to fix |
| --- | --- | --- |
| `expected natural shape ..., got ...` | Wrong array rank or axis order | Check `schema.natural_shape(spec, B)` (a trailing `C = 1` axis may be omitted). |
| `Missing feature array` | A declared field was not supplied | Pass every `spec.name`, plus `name__valid` for masked fields. |
| `...__valid expects natural mask shape ...` | Mask has the wrong rank | A mask's shape is the feature's natural shape minus the channel axis (e.g., `[B, T]` for `MATCH × SEQUENCE`). |
| `available_at refers to unknown feature` | Timestamp key matches no spec | Key `available_at` using `spec.available_at`, not an arbitrary label. |
| `feedback at ... is not strictly earlier` | Feedback timestamp is `>= prediction_time` | Exclude tied/future observations, or pass a later `prediction_time` for post-game tasks (`<` is strict). |
| `index ... outside vocabulary` | Coefficient ID `>= vocab_size` | Map unknown/padding tokens to `0`; raise `vocab_size` only if the vocabulary genuinely expands. |
| `steps > 1 is only valid for SEQUENCE` | Non-sequence field sets `steps > 1` | Change the modality to `SEQUENCE` with `mask=True`. |
| `SchemaModel ... requires the neural extra` | Trainable bridge imported without PyTorch | Run `python -m pip install -e '.[neural]'`. |

## Check vocabularies at the data boundary

`batch.validate()` checks a single batch, so it cannot catch an out-of-range hero ID hiding in epoch 3. Validate the full adapter once before constructing a model:

```python
from gamematch.features import validate_ids

report = validate_ids(schema, {"hero_id": raw_ids})
print(report["fields"]["hero_id"]["required_rows"])   # unique real IDs + 1
```

`raw_ids` holds raw participant IDs. Padding values (default `0`) and masked (`False`) positions are ignored, so padded unequal teams are checked only on real participants. Use `vocabulary_requirements(schema, ids)` to inspect the same report without raising, or `validate_ids(..., strict=True)` to fail fast with the offending IDs listed—replacing mid-training `nn.Embedding` `IndexError` crashes with a clear adapter-level error.

## Structural boundary with the decision layer

Use `players_per_side` for unequal teams (placing real players first on each side) and `role_slots` to bind positions to named roles, while leaving party and role-eligibility enforcement to the decision layer. Before wiring a non-standard lobby, read [Where the input layer and the decision layer disagree](feature-framework-design.md#where-the-input-layer-and-the-decision-layer-disagree).

`batch.validate()` returns a structured report (track, shapes, cells, timing evidence) on success and raises `ValueError` listing every violation on failure. Calling it once at the adapter boundary is inexpensive compared to model training.
