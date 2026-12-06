# Predict with a saved fit

The four predictors in `gamematch.inference` reload artifacts saved by native benchmarks so you can score new batches without retraining. Instantiate a predictor once with its **seed/model directory** and call `predict(...)` as many times as needed.

> **Important:** Keep each seed/model directory inside the original run tree written by the runner—several predictors load vocabularies or preprocessors from the parent directory.

## Score a hero lineup

From an installed source checkout, fetch the UCI Dota2 dataset and run the CPU smoke benchmark (which trains a small Logistic model and an MLP):

```sh
gamematch fetch-data uci-dota2 --data-root datasets
gamematch benchmark --config examples/uci-smoke.json --output runs/uci-example
```

Then score a lineup from the same working directory. The input shape is `[matches, 2, 5]`: outer axis for matches, middle axis for left/right side, and inner axis for the five raw hero IDs on each side:

```python
import numpy as np
from gamematch.inference import HeroPredictor

predictor = HeroPredictor("runs/uci-example/uci-dota2/seed-0-logistic")
rosters = np.array([[[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]], dtype=np.int64)
left_win = predictor.predict(rosters)
assert left_win.shape == (1,) and 0 <= left_win[0] <= 1
print(f"Left-side win probability: {left_win[0]:.3f}")
```

You can also plug the same saved predictor into exhaustive hero-composition search—this script picks 10 hero IDs from the training vocabulary and finds the 5v5 split closest to a 50% win probability:

```sh
python examples/hero_composition_search.py --artifact runs/uci-example/uci-dota2/seed-0-logistic
```

## Choose a predictor

Because one predictor class can reload multiple model architectures, check the run configuration for the exact model ID and cite its corresponding source in [Model papers and BibTeX](papers.md).

In the table below, `RUN` is the benchmark output directory and `N >= 1` is the batch size:
- `batch_size` (positive Python `int`) caps the neural forward pass; tabular models may preprocess and score the entire batch at once.
- Constructors accepting `device` support `"cpu"` (default), `"cuda"`, and `"mps"`, raising `ValueError` if the requested accelerator is unavailable.

| Constructor & artifact directory | Arguments to `predict(...)` | Returned NumPy array |
| --- | --- | --- |
| `HeroPredictor(directory, device="cpu", batch_size=1024)`<br>`RUN/DATASET/seed-SEED-MODEL` | `rosters`: integer hero IDs of shape `[N, 2, 5]`. Unseen IDs map to index `0` via the saved vocabulary. | `[N]`: probability that the first (left) side wins. |
| `HistoryPredictor(directory, device="cpu", batch_size=128)`<br>`RUN/seed-SEED-MODEL` | `history`, `static`, `valid`, `domain` from the Overwatch history adapter, **before** standardization. | `[N, 3]`: calibrated probabilities in `[left_loss, draw, left_win]` order. |
| `AsymmetricPredictor(directory, batch_size=1024)`<br>`RUN/DATASET/seed-SEED-MODEL` | `features`: pre-match DataFrame from `load_asymmetric(...).features`. | `[N, 5]`: calibrated probabilities for `0, 1, 2, 3, 4` eliminations. |
| `SkillPredictor(directory, device="cpu", batch_size=256)`<br>`RUN/seed-SEED-MODEL` | `snapshots`, `valid`, `lineups`, `current_mu` from the skill adapter. | `[N]`: predicted OpenSkill posterior mean after 5 additional observed games. |

### Track-specific input rules

- **Overwatch histories (`HistoryPredictor`):**
  - Build inputs using `build_histories` with the same `history_length` and `same_domain_only` settings recorded in the run, respecting the original feedback timing contract.
  - Expected shapes: right-aligned completed sequences `history[N, 2, P, T, H]`, boolean mask `valid[N, 2, P, T]`, player summaries `static[N, 2, P, S]`, and `domain[N]` (`0` = noncompetitive, `1` = competitive), matching the checkpoint's player count and channel widths.
  - The predictor automatically applies the saved training normalizer, restores zero padding, masks excluded static fields for single-domain fits, and applies validation temperature scaling.
- **Dead by Daylight (`AsymmetricPredictor`):**
  - Supply the same pre-event columns produced by the dataset adapter. For the history-frequency baseline, columns `previous_kill_fraction_0` through `previous_kill_fraction_4` must form a valid probability distribution per row.
  - Learned models reload `preprocessor.joblib` from the dataset directory. Logistic and LightGBM always emit all five count columns (a count absent during fitting starts at `0` before clipping and calibration). To compute expected eliminations from probability matrix `p`, evaluate `p @ np.arange(5)`.
- **Future ratings (`SkillPredictor`):**
  - Supply unstandardized log-transformed features `snapshots[N, 12, 6]`, a boolean mask `valid[N, 12]` with at least one observed step per player, integer rosters `lineups[N, 2, 5]` with the **focal player's team first**, and finite current means `current_mu[N]`.
  - Remember that these snapshots are **post-game** inputs for a five-game future target—see [Data contracts](data-contracts.md) for timing and target scope.

## Replay indexed League of Legends histories

`gamematch.indexed_inference.IndexedHistoryPredictor(run_directory, data_directory, device="cpu", threads=2)` reloads a selected seed directory against its original indexed feature store, verifying the saved protocol, model source, selected artifacts, and feature-store hashes on load. (Note: `threads` configures PyTorch's process-wide intra-op thread count.)

| Method | Output |
| --- | --- |
| `predict_logits(rows, batch_size=256)` | Raw logits of shape `[N, 2]` in `[team_100_loss, team_100_win]` order. |
| `predict_proba(rows, batch_size=256, calibrated=True)` | Probabilities of shape `[N, 2]` in the same order. Pass `calibrated=False` for unit-temperature softmax. |

Pass a 1-D integer array of **zero-based store row indices** (order and duplicates are preserved; an empty array returns shape `[0, 2]`; out-of-range indices or invalid `batch_size` raise `ValueError`). See the [richer-history guide](richer-history.md) for a full worked call with research artifact paths.

## Artifact compatibility and safety

- **Load only trusted artifacts:** Tabular models and preprocessors use `joblib` serialization, which can execute arbitrary code on load.
- **Required files:** Native predictors expect `metrics.json`, their model checkpoint, and the parent preprocessing artifacts listed above. Runner resume checks and indexed-predictor hash checks apply within their respective workflows.
- **Tuned models:** To reload hyperparameter-search fits, use the [search API](api.md#exploratory-hyperparameter-search) with its transformed partition and selected configuration.
