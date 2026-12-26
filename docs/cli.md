# Command-line reference

Run `gamematch --version` to verify the installed build, or invoke `python -m gamematch` through your active Python interpreter. Pass `--help` to any subcommand (`gamematch COMMAND --help`) to list all flags and default values.

## Inspect the environment and choose inputs

| Command | Purpose & output |
| --- | --- |
| `doctor` | Prints JSON with Python, PyTorch, accelerator availability, and import status for optional extras (LightGBM, TrueSkill, OpenSkill). Missing extras are reported cleanly inside the JSON. |
| `datasets` | Prints the JSON registry of supported dataset keys, source terms, URLs, byte sizes, and SHA-256 hashes. |
| `models [--task TASK]` | Lists registered models with separate counts for base entries and named variants. Optional filters: `outcome_prediction`, `future_observed_rating`. |
| `input-profiles` | Prints all registered input schemas, target definitions, and available adapters as JSON. |
| `feature-schema --profile NAME` | Prints the full executable feature and target declaration for `NAME` as JSON. |
| `schema-train --config FILE` | Validates a schema training config (top-level or under a `schema_training` key) and prints the resolved JSON with defaults filled in. |
| `check-models --profile PROFILE --models MODEL [...]` | Reports per-model compatibility, execution route, `input_compatible`, and `native_runner_ready`. |
| `fetch-data DATASET [--data-root DIR]` | Downloads or verifies cached files under `DIR` (default: `datasets`), extracts required inputs, and writes a receipt at `DIR/acquisition/DATASET.json`. |
| `inspect --dataset DATASET [--workspace DIR]` | Loads a prepared static hero dataset under `DIR/datasets` using the `pilot` split and prints its manifest. |

Example checks that require neither downloads nor GPU hardware:

```bash
gamematch check-models --profile league-history --models owo dawn
gamematch outcome-benchmark --config examples/uci-smoke.json --dry-run
gamematch schema-train --config examples/schema-train.json
```

**How to read exit codes and dry-run output:**
- In the first command, both models accept `league-history` inputs, so `check-models` exits with status `0` even though `native_runner_ready` is `false` (`owo` uses an external driver and `dawn` is exposed via the model API only). Incompatible pairs or unknown IDs print an explanation as JSON and exit with status `2`.
- In the second command, `--dry-run` validates the native model/input combination and training parameter ranges without touching any dataset; actual data files and hardware availability are checked when the job runs.

## Run a benchmark

All benchmark subcommands accept `--config FILE`, `--output DIR`, and an optional `--workspace DIR` (defaults to the current directory and serves as the base path for adapter data). Relative `--config` and `--output` paths resolve from the current working directory. Always pick a fresh `--output` directory when changing a configuration.

| Command | Task / protocol | Example config in source tree |
| --- | --- | --- |
| `outcome-benchmark` | Dispatches any of the four native outcome tracks based on the config; supports `--dry-run` without `--output`. | `examples/uci-smoke.json` |
| `benchmark` | Hero-roster binary win prediction (`pilot` or `final` split) | `examples/uci-smoke.json` |
| `history-benchmark` | Player-history loss/draw/win prediction | `benchmarks/local-overwatch-history.json` |
| `rating-benchmark` | Delayed-feedback rating replay and outcome calibration | `benchmarks/local-overwatch-ratings.json` |
| `asymmetric-benchmark` | Five-class elimination-count prediction (0–4) | `benchmarks/local-asymmetric.json` |
| `skill-benchmark` | Post-game future observed-rating regression | `benchmarks/local-skill.json` |
| `decision-benchmark` | Synthetic outcome prediction and assignment regret (requires the `neural` extra) | `examples/synthetic-smoke.json` |

**Before launching larger runs:**
- Both `examples/*-smoke.json` configs run on CPU. For full configs under `benchmarks/`, review `training.device` and any `model_training` overrides first.
- Benchmark runners may print progress lines before emitting the final path or JSON object. The hero runner writes `report.md`; the other native runners write `results.json`. `outcome-benchmark` prints the final summary path in its `report` field.

## Evaluate assignments and inspect results

The assignment and schema inspection commands work on a base install; only training benchmarks require the `neural` extra:

```bash
gamematch lobby-demo --seed 0
gamematch lobby-approx --players 20 --time-budget 1
gamematch feature-schema --profile overwatch-history
python -m pip install -e '.[neural]'
gamematch decision-benchmark --config examples/synthetic-smoke.json --output runs/first-decision
gamematch report runs/first-decision
```

- **`lobby-demo`** (works even from a wheel-only install): runs an exact search over a 10-player lobby with exchangeable sides (`candidate_count: 126`) and prints JSON with the chosen split, predicted win probability, and regret against a hidden synthetic evaluator.
- **`lobby-approx`**: runs a local-swap search for larger pools. Pass `--players` for lobby size, `--seed` for reproducibility, and `--time-budget` in seconds; output JSON includes both `candidate_count` and `exact_candidate_count`.
- **`report RUN [--output DIR]`**: aggregates an existing run's manifest and saved metrics without fitting any model, printing the path to the generated Markdown report (default destination: `RUN/report/`, alongside a machine-readable `summary.json`).
  - Missing model jobs or decision rows are flagged explicitly; aggregate means are computed only when every declared seed is present.
  - For completed decision runs, `decision-confidence.json` is written automatically and `report.md` shows the available estimates. With two or more worlds, bootstrap draws resample worlds, then independently resample lobbies within each selected world. Solver contrasts pair decisions from the same lobby before resampling. A single-world smoke run reports insufficient replicates.

For model input arrays, return shapes, and saved directory layouts, see the [Python API guide](api.md) and [saved predictor reference](inference-api.md).
