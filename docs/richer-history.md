# Richer player histories (experimental)

This guide documents two opt-in player-history extensions—an enriched Overwatch feature builder (`8` sequence / `46` static channels) and a compact indexed League of Legends performance-history store (`25` sequence / `6` static channels)—along with their validation probes, audits, and replay predictor.

## Enriched Overwatch features

`gamematch.data.rich_history.build_rich_histories(events, history_length=10)` returns the standard `HistoryData` contract expanded from 5 / 13 channels to **8 sequence** and **46 static** channels. The original history builder and frozen benchmark searches retain their original 5 / 13 definitions.

- **3 added sequence channels** (appended after the original 5): the prior match's pre-match team Elo, opponent Elo, and observed result minus pre-match expectation. This internal Elo starts at `1500` (`K = 32`) and updates only once outcomes become available—it is a feature generator, not an official game rating.
- **33 added static channels** (appended after the original 13):
  - Rolling statistics over each of the last `3`, `5`, `10`, and `20` completed games: observed count, mean result, result standard deviation, and mean log duration.
  - Exponentially weighted result, signed streak length, recent-vs.-earlier result delta, and smoothed three-class result entropy.
  - Current player, team, and opponent Elo, expected result, and Elo update count.
  - Previously observed teammate/opponent fractions and log encounter counts.
  - Completed game counts over the past `1`, `7`, and `30` days plus an explicit has-history flag.

**Guarantees and boundaries:**
- Pair familiarity measures shared observed exposure, not causal synergy; counts reflect observed dataset records rather than lifetime games; no KDA, hero, role, rank, or party fields are invented for Overwatch.
- Every state obeys `available_at < prediction_time` (verified by unit tests covering overlapping games, tied availability, future-label perturbation, side swaps, pair familiarity, and expiring activity windows). Within-team permutations permute only the player axis, and train-only normalization remains the caller's responsibility.

## Validation-only Logistic probe

To isolate which added channels help on Overwatch, an exploratory probe compares four information sets—original (`5 / 13`), richer sequence only (`8 / 13`), richer static only (`5 / 46`), and both (`8 / 46`)—using identical mean/std team aggregation, train-fitted scaling, and three Logistic regularization candidates.

- The completed `reports/richer-history/probe-v2/` artifact stores all 12 fitted pipelines, validation predictions, split IDs, selection records, source snapshots, and runtime identity.
- `results.json` reports validation NLL, accuracy, balanced accuracy, macro-F1, and predicted class counts; `verification.json` confirms zero checkpoint-reload error and agreement with the earlier table. Because validation labels serve both regularization selection and reporting, these results are exploratory.

To run a fresh probe (without overwriting archived artifacts), choose a new output directory:

```bash
GAMEMATCH_PROBE_OUTPUT=reports/richer-history/my-probe \
  .venv/bin/python scripts/run_local.py --python scripts/run_rich_feature_probe.py
```

The probe neither trains OwO/DAWN nor scores the test set. To resume an existing probe, run its archived driver against its frozen source snapshot as described in [Reproducing experiments](reproduction.md).

## Completed reference neural comparison

The frozen `runs/rich-history-v1/protocol.json` compares original vs. enriched Overwatch inputs across **30 neural fits** (seeds `11`, `22`, `33` across 10 cells: OwO and DAWN crossed with global vs. team readout on both input sets, plus History Deep Sets on both input sets).

- All 30 fits have completed under a fixed configuration (width `16`, `2` heads, `1` layer, dropout `0.1`, 12-epoch cap, validation stopping, seed-major order with no pruning). Note that input width and readout affect parameter counts even under a shared optimizer and epoch budget.
- Sequence-only and static-only ablations belong to the Logistic probe above; the standalone Transformer passed CPU forward/backward checks on enriched tensors but is not part of the 30 fits. Comparisons require complete seed sets.

## Compact League of Legends histories and audit

The public `leagueData` collection (stored under `datasets/raw/leagueData` in the research workspace) is audited by `scripts/audit_league_data.py` (verifying hashes, identities, full rosters, duplicate labels, and prospective history coverage) and compiled by `scripts/prepare_league_history.py` into a compact 541,413,076-byte NumPy store under `datasets/derived/leagueData-v1/`:

- **Dataset size & purged chronological splits:** `288,601` retained 5v5 matches → `201,782` train, `43,055` validation, and `43,291` test matches.
- **Batch expansion (`gamematch.data.indexed_history.IndexedHistoryStore`):** Expands requested batches on demand into `history [B, 2, 5, 10, 25]`, `static [B, 2, 5, 6]`, and a boolean validity mask. The 25 sequence channels cover prior outcome, duration, 16 performance metrics, 6 historical role indicators, and recency relative to the target match; the target is `team 100` binary win. Player IDs serve only as lookup keys, while current-match draft, role, performance, and rank snapshots are excluded.
- **Independent verification (`reports/richer-history/league-independent-check.json`):**
  1. *Exhaustive store checks:* All `8,448,803` nonmissing history references pass strict feedback-time, completion-order, and right-alignment checks; recomputed train-only moments over `5,030,182` history entries and `2,017,820` static appearances match to within `5.3e-12`.
  2. *Sampled raw-source checks:* Direct PUUID correspondence and all 24 stored history components were verified with zero discrepancy across 7 sampled matches (`222` history references) spanning all three splits. (These checks verify internal consistency and sampled fidelity, not raw source authenticity or exhaustive per-appearance coverage.)
- **Completed baseline & neural experiments:** `scripts/run_league_baselines.py` compares outcome-only vs. performance-history Logistic and LightGBM models (12 validation candidates and 4 selected test evaluations exported under `reports/richer-history/league-comparison/`). `scripts/run_league_neural.py` runs History Deep Sets and team-readout binary OwO across both information sets and seeds `11`, `22`, `33` (all 12 fits complete as of 15 November 2026). Note that tabular models select among 3 validation candidates while neural configs are fixed (unequal search budgets), and this LoL track remains an exploratory extension separate from the seven core collections.

### Verify or rebuild the store safely

The compact store archives the exact builder source bytes that produced it. Verify integrity without rebuilding:

```bash
python scripts/prepare_league_history.py --verify
```

If you modify the builder, write to a fresh directory (e.g., `--output datasets/derived/leagueData-v2`) rather than overwriting a store referenced by frozen experiments. To resume a frozen run after source edits, invoke its archived driver with `GAMEMATCH_WORKSPACE` pointing to your checkout and `PYTHONPATH` pointing to the run's `source-snapshot`.

### Replay predictions with `IndexedHistoryPredictor`

`gamematch.indexed_inference.IndexedHistoryPredictor` verifies the producing model source and feature-store hashes before loading weights, expanding only the requested zero-based store row indices:

```python
import numpy as np
from gamematch.indexed_inference import IndexedHistoryPredictor

predictor = IndexedHistoryPredictor(
    "runs/league-neural-v1/outcome_history/history_deepsets/seed-11",
    "datasets/derived/leagueData-v1",
)
probabilities = predictor.predict_proba(np.array([100, 200]), batch_size=37)
# Columns: [team100_loss, team100_win]. Arguments are store row indices, not player IDs.
```

This interface supports audited replay against the original store rather than live serving or arbitrary schemas. `scripts/verify_indexed_predictors.py` independently checks up to 128 test rows (at `batch_size=37`) across completed predictors and flags pending fits (pass `--require-complete` to fail if any declared fit is missing).

### Optional Parquet dependency & data caveats

- Reading raw Parquet shards requires the `parquet` extra (`python -m pip install -e '.[parquet]'`, locally verified with PyArrow `21.0.0`) before running `scripts/audit_league_data.py` on the 12 verified shards.
- Base installs, `build_rich_histories`, `IndexedHistoryStore`, the Overwatch probe/neural drivers, and manifest tests do **not** require PyArrow; the prepared-store baseline driver needs only the `tabular` extra for LightGBM.
- Because the source export lacks native match IDs, the adapter reconstructs match contexts from start time, duration, and version and enforces complete coherent rosters. Neither store checks nor sampled audits independently authenticate those IDs, and this single-mode ranked dataset does not test CHAMP's cross-mode premise or newly assembled teams.
