# Reproducing and auditing experiments

Full benchmark configurations live under `benchmarks/`, and `requirements-local-lock.txt` records the package versions used in the reference runs (for provenance rather than as a cross-platform lock file). On a different machine, copy the config and update the device setting explicitly. Exact bit-for-bit floating-point identity across PyTorch versions, hardware, or MPS vs. CPU is not guaranteed.

## Run artifacts and provenance

For the survey and literature benchmarks, follow the exact commands and input versions in the four follow-up guides—each JSON artifact records the cohort, comparison, and metrics, while the ledgers document remaining data or protocol gaps: [Experiment commands](../benchmarks/reproduction/README.md) · [Paper-level outcomes](literature-reproduction.csv) · [Transfers and controls](literature-transfers.csv).

**What every native run saves:**
- Run-level metadata: `manifest.json`, resolved config, and a frozen `source-snapshot/gamematch` copy.
- Task-level provenance: exact split IDs, source SHA-256 hashes, and train-fitted transforms.
- Per-model outputs: metrics, best checkpoint, and per-example predictions. NumPy archives store numeric or Unicode arrays (`allow_pickle=False`), PyTorch checkpoints load with `weights_only=True`, and `joblib` files should only be loaded from trusted producers.

**Resuming long runs safely:**
- Launch long jobs from an installed wheel in a dedicated environment or from a separate frozen source copy on `PYTHONPATH`. Running from an editable install means editing your working tree changes the source fingerprint and causes resume checks to reject the directory.
- Native runners include Python, OS family, CPU architecture, and key package versions in their reuse fingerprint. Completed fits with valid receipts are reused; interrupted fits restart from scratch; any fingerprint mismatch requires a fresh output directory. Historical runs retain the recovery behavior of their archived snapshot.

**Recorded archive & cache migrations:**
- *DBD Unicode ID migration:* Early DBD archives stored object-string ID arrays. A documented migration converted IDs to Unicode while verifying zero change to numeric predictions (backups remain in `.cache/serialization-backups/`, hashes in `runs/asymmetric-v1/serialization-migration.json`).
- *Dota snapshot cache identity:* Current skill adapters cache snapshots under `snapshot-cache/<identity>/` inside the reference directory, hashing reference examples, rosters, raw performance files, builder code, and snapshot times so stale caches can never be reused and invalid match IDs fail early. Older `snapshots.npz` archives remain untouched; `audit_tuning_data.py` verifies exact array equality against historical caches before accepting the strengthened identity.

## Independent metric audit

Run the standalone verification scripts to recompute metrics, splits, calibration, and reference fidelity from saved artifacts:

```bash
python scripts/audit_results.py runs/asymmetric-v1 runs/skill-v1 --output reports/audit.json
python scripts/audit_decisions.py runs/decisions-v1
python scripts/audit_splits.py runs/asymmetric-v1 runs/skill-v1
python scripts/audit_calibration.py --run runs/hero-calibration-v1
python scripts/diagnose_calibration.py
python scripts/verify_neuralac_reference.py
python scripts/analyze_experiments.py
```

What each script checks (and what it does not):
- **`audit_results.py`**: recomputes NLL, accuracy, Brier, MAE, RMSE, and bias directly from saved predictions; checks row-ID uniqueness and frozen source hashes; rejects nonfinite values, out-of-range probabilities, and misaligned shapes. (Does not establish causal validity or catch upstream preprocessing bugs.)
- **`audit_splits.py`**: independently verifies saved group/time partitions, feedback-availability cutoffs, and row membership across every completed prediction file.
- **`audit_decisions.py`**: reconstructs the pair-sum oracle and every saved assignment metric; confirms zero overlap between primary lobby pools and factual splits (the same 5 seeds are shared across additive and cooperative mechanisms).
- **`audit_calibration.py`**: verifies original validation membership, unchanged primary checkpoint/prediction hashes, unchanged test IDs/labels, validation loss, and approximate bounded first-order optimality, then replays every saved slope/intercept. (Does not refit the underlying predictor.)
- **`diagnose_calibration.py`**: inspects all 105 affine calibration fits (by model and seed), logging parameter ranges, mean probabilities, and unchanged-ranking checks. (Note: marginal probability agreement does not prove calibration, and a constant predictor's slope/intercept are not separately identifiable.)
- **`verify_neuralac_reference.py`**: compares our PyTorch implementation against the separately downloaded upstream NeuralAC repository (excluded from the distribution).
- **`analyze_experiments.py`**: generates workspace summary tables across explicit run names, flagging incomplete seed sets and excluding them from paired comparisons. Reports mean and sample SD across seeds (never an unreported probability ensemble's NLL); remember that deterministic models have zero seed variance.

## Uncertainty and interpretation

- **Paired cluster bootstrap:** Comparisons align exact row IDs and labels, then resample paired training seeds and evaluation clusters to compute row-weighted mean loss differences. Cluster definitions reflect sensitivity choices—canonical roster groups (hero tracks), calendar days (Overwatch), days and predator accounts (DBD), and accounts and matches (future rating). None simultaneously eliminates player recurrence, shared matches, and time drift; 18 Overwatch test days and under 1 day of Dota future-rating coverage constrain generalization.
- **Exploratory intervals, not leaderboards:** Intervals are marginal percentile intervals without multiple-comparison correction. Report them alongside effect sizes and assumptions; treat a small neural gain whose interval crosses zero as unresolved, and never pool distinct datasets or outcome spaces into one headline score.
- **Conditional on fitted runs:** Bootstrap replicates do not refit models or calibrators, so intervals do not reflect variance over alternative training sets. Where validation data are shared between checkpoint selection and calibration, that reuse is part of the recorded protocol rather than an independent holdout.
- **Synthetic decision caveats:** Each hidden mechanism uses 5 independent worlds (the same world seeds drive training and labels, so 500 lobbies per world do not equal 2,500 independent worlds). Raw, temperature, and offset transforms are diagnostics rather than tuned methods, and candidate-score budgets reflect search comparisons rather than production latency.

## Quality checks

Run unit tests, coverage, and static checks as described in [Building and verifying a distribution](release-readiness.md). Any speedup claim must keep inputs, model semantics, and numeric precision identical under an explicitly documented hardware setup (concurrent runs include resource contention, and device probes are microbenchmarks rather than production latency). Always reload saved checkpoints using the dependency versions recorded in their manifests.

## Research exports and update microbenchmarks

- **Tables and figures (`research` extra):** Run `analyze_cohorts.py`, `analyze_calibration_comparisons.py`, and `analyze_experiments.py`, then `scripts/export_research_artifacts.py` (which hashes `reports/analysis/results.json`). The 36 calibration comparisons were specified after inspecting calibration summaries and are labeled exploratory.
- **NeuralAC update-loop benchmark:** `scripts/benchmark_neuralac_updates.py --device mps --previous PATH --output PATH` compares old vs. new local update loops (dropout, BCE, Adam) over 5 randomized paired blocks of 100 timed updates on a fixed synthetic bank with block-boundary synchronization. It excludes data loading, validation, and checkpointing, does not benchmark the authors' repository, and does not guarantee identical stochastic trajectories.
