# Validation-only hyperparameter search

## Running the search

Ensure prepared datasets and reference-run split artifacts exist locally (see [Reproducing experiments](reproduction.md)), then launch the bounded search matrix:

```bash
# Default local plan (uses scripts/run_local.py for macOS OpenMP/MPS)
.venv/bin/python scripts/run_local.py --python -m gamematch.tuning.search --workspace . --output runs/hpo-new

# Explicit CPU run on Linux or other hosts
python -m gamematch.tuning.search --workspace . --output runs/hpo-cpu --device cpu
```

- **Subsetting:** Pass `--datasets uci-dota2` or `--models mlp deepsets` to run specific slices of the frozen matrix.
- **Device selection:** `--device cpu`, `--device mps`, or `--device cuda` overrides neural candidates (tabular models stay on CPU) and fails fast if the requested backend is unavailable. Omitting `--device` preserves the historical mixed CPU/MPS plan. Because device choice is hashed into the frozen protocol, keep it identical on resume and across split neural/tabular output roots (note: operator support still depends on the model and PyTorch version).
- **Freezing & resume:** Each output root freezes all candidate configs, source bytes, and runtime metadata before training begins. Any change to the search space or environment requires a fresh `--output` directory.

## Search space and budgets

The matrix spans all 3 hero datasets, both DBD periods, Overwatch, Dota future observed rating, and both synthetic mechanisms—evaluating **8 configurations per `(model, dataset)` pair** (1 reference-style config + 7 fixed alternatives) on full primary training data:

- **Neural candidates** vary activation dropout (`0`, `0.1`, `0.2`, `0.35`, `0.5`—excluding FM, which has no activation dropout), learning rate (`0.0003`–`0.003`), weight decay (`0`–`0.01`), Adam vs. AdamW, plateau LR scheduling, width, embedding size, depth (where supported), batch size, and—for regression—MSE, Huber, or MAE loss.
- **Tabular comparators** vary 8 settings each for Logistic `C`, Ridge `alpha`, or LightGBM leaves, learning rate, minimum leaf support, and L2 regularization.
- **Epoch caps & early stopping:** `60` epochs (DBD / future rating), `30` (Overwatch), `80` (standard hero models), `150` (real-data NeuralAC), and `200` (synthetic NeuralAC), with early stopping after `8` non-improving validation epochs. These are bounded compute budgets, not claims of full convergence or exhaustive optimization.

## Multi-stage selection and evaluation

1. **Screening (Stage 1):** Evaluates all 8 candidates on seed `100` (synthetic tracks use world `0`). Deterministic real-data tabular models require only one selection seed.
2. **Confirmation (Stage 2):** Reruns the top 3 neural candidates on seed `101` (synthetic: world `1`) and selects the configuration with the lowest 2-seed mean validation score.
3. **Lock & final training:** Writes a hashed `selection.json` **before** touching test data, then independently fits the winning neural config across seeds `0–4` (synthetic: worlds `0–4`; deterministic tabular models fit once). Hidden oracle regret never selects synthetic configs—only validation labels do.

**Objectives, calibration, and caveats:**
- The fitter receives **train and validation partitions only**. Classification models minimize raw validation NLL; future-rating models minimize validation MAE in original rating units (note that this differs from the primary run's MSE checkpoint rule and is logged as part of the HPO protocol).
- DBD and Overwatch apply validation-only temperature scaling **after** model selection. Reusing validation labels for early stopping, hyperparameter selection, and calibration can still overfit—independent confirmation remains necessary.
- **Exploratory status:** Because primary test scores had already been seen before designing this search, these results are an **exploratory follow-up**, not an untouched confirmatory study. No protocol change is made to force deep networks ahead of simpler baselines.
- **Target contracts:** Categorical targets must be in-range integers, binary targets must be `0`/`1`, and regression targets/scales must be finite. The generic history HPO track requires three loss/draw/win classes; binary LoL history runs via its dedicated two-class runner in [Richer player histories](richer-history.md).

## Schema v2 integrity checks

Primary split IDs and targets are audited, train-only transforms are preserved, every final checkpoint is reloaded and verified on validation predictions, and original primary runs are never modified.

New search roots use **schema v2**:
- Data identities hash input arrays, split metadata, and fitted preprocessors (existing identity files are verified without overwriting).
- Fit records hash checkpoints, saved validation predictions, and (for neural models) training curves.
- Resuming verifies model/config/seed hashes and recomputes validation scores before replaying selection; locked selections bind the full candidate/seed inventory, and completed resumes verify outputs without retraining.
- These hashes detect accidental local drift (they are not cryptographic signatures of external provenance); independent inference verification is handled by the replay audit scripts below.

## Archived first round and Overwatch specialist follow-up

- **Resuming archived roots (`hpo-v1`, `hpo-v1-baselines`):** Place the archived `source-snapshot` on `PYTHONPATH` rather than importing an evolving editable checkout. Archived runs are not auto-upgraded to schema v2; current audit scripts independently replay their validation selections and check split identities.
- **Overwatch specialist driver:** Runs after the five first-round Overwatch models finish, archiving its own source/driver snapshot and executing three successive rungs—`16` candidates (4 epochs), `6` candidates (12 epochs), and `3` candidates (48 epochs on seeds `200`/`201`)—followed by `5` final fits. Each rung trains from scratch from its declared seed while keeping the first-round winner in contention. Trial counts are matched across models, though parameter counts, optimizer steps, and GPU seconds differ. Search dimensions cover dropout, optimizer, weight decay, LR, width (up to `128`/`256` in large trials), heads (up to `8`), layers (up to `3`), batch size, and normalization (Deep Sets ignores attention-only parameters).
- **`pooling="team"` variant:** Retains four ordered `(side, view)` means rather than one global mean (keeping DAWN's domain token separate). This is an explicit adaptation for unordered teams—not an exact CUPID/CHAMP reproduction—and promotions rely on raw validation NLL (with calibrated NLL reported alongside). No industrial economy-weighted loss can be reconstructed from public outcome-only records.
- **Resuming specialist runs:** Set `GAMEMATCH_WORKSPACE` to the original workspace and `PYTHONPATH` to the specialist `source-snapshot`, then run its archived `source-driver.py` (mismatched source, driver, or dependency fingerprints fail fast).

## Auditing and exporting results

- `scripts/audit_tuning_integrity.py` verifies frozen source hashes, rescores archived validation predictions, replays shortlists/promotions, and checks every locked choice against final runs.
- `export_tuning_results.py` and `export_specialist_results.py` include a model in aggregate summaries only when every declared seed is complete (concurrent wall times record compute cost, not isolated throughput). The broad exporter also writes explicitly labeled incomplete summaries (`progress.md`, `partial-results.json`) for finished tasks while others are still pending.
- `verify_tuned_predictors.py` reloads completed final checkpoints on CPU, checks original config hashes, and compares up to 64 saved validation and test predictions at `batch_size=37` (reusing saved calibration parameters without refitting); rerun it after any remaining fits finish.
