# Getting started

## Install and check the version

Use Python 3.10 or later from the repository root (or an unpacked source archive containing `pyproject.toml` and `examples/`):

```bash
python -m venv .venv
# Activate the environment:
#   macOS / Linux:      source .venv/bin/activate
#   Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -e .
gamematch --version
gamematch doctor
```

- `gamematch --version` should print `gamematch 0.1.0rc5.dev3`. If you see a different version, run `python -m gamematch --version` inside the active environment and check the install path with `python -m pip show gamematch-research`.
- **Wheel-only install:** If you have only a `.whl` file, install it with `pip install <file>.whl` and run `gamematch lobby-demo --seed 0` from any directory. The source distribution additionally includes the `examples/` scripts and JSON benchmark configs used below.

Choose optional extras based on what you need:

| Goal | Install command (from source root) |
| --- | --- |
| CPU quickstart, model catalog, feature contracts, logistic regression, or assignment search | `python -m pip install -e .` |
| PyTorch models, neural benchmarks, and `decision-benchmark` | `python -m pip install -e '.[neural]'` |
| LightGBM benchmarks | `python -m pip install -e '.[tabular]'` |
| TrueSkill, OpenSkill, or Dota reference reconstruction | `python -m pip install -e '.[rating]'` |
| LoL Parquet preparation | `python -m pip install -e '.[parquet]'` |
| Research plotting and figure exports | `python -m pip install -e '.[research]'` |
| Full contributor checks (including optional model tests) | `python -m pip install -e '.[neural,tabular,rating,dev]'` |

## Complete a run without downloading data

Run a CPU-only end-to-end check using generated data:

```bash
python examples/constrained_assignment.py
gamematch feature-schema --profile overwatch-history
python -m pip install -e '.[neural]'
gamematch decision-benchmark --config examples/synthetic-smoke.json --output runs/example
gamematch report runs/example
```

This synthetic smoke run trains a logistic regression model and an MLP, saves checkpoints, and evaluates held-out synthetic lobbies across several probability transforms and solvers. Because the sample size is small, it verifies your installation and workflow rather than research efficacy.

**What to inspect after the run:**
- Open `runs/example/report/report.md` to review both trained models and all assignment results.
- Check `runs/example/report/summary.json`: you should see `model_jobs_present == model_jobs_declared == 2` and `decision_rows_present == decision_rows_declared == 18` (2 scorers × 3 probability transforms × 3 solvers).
- Browse `runs/example/manifest.json`, each model's `metrics.json` and `decision-metrics.json`, and the saved prediction archives.

Always choose a fresh `--output` directory when comparing configurations. See the [CLI reference](cli.md) for report options and the [matching API](matching-api.md) to supply your own scorer.

> **macOS note for LightGBM:** Running LightGBM on macOS requires a compatible OpenMP runtime. In a source checkout, `scripts/run_local.py` can point child processes to PyTorch's bundled runtime without altering system settings; on a fresh machine, follow LightGBM's standard installation guide. TrueSkill and OpenSkill are also optional (`rating` extra).

## A public-data example

Download and run a capped CPU pilot on the UCI Dota2 dataset (~1.8 MB):

```bash
gamematch datasets
gamematch fetch-data uci-dota2 --data-root datasets
gamematch benchmark --config examples/uci-smoke.json --output runs/uci-example
```

This smoke config uses a capped development split and at most 10 epochs to check the pipeline without touching the official test file (excluded by the `pilot` protocol). The full research configuration is in `benchmarks/local-full-heroes.json`.

Once training completes, reload the saved checkpoint and run exhaustive 5v5 hero-composition search without retraining:

```bash
python examples/hero_composition_search.py --artifact runs/uci-example/uci-dota2/seed-0-mlp
```

The script selects 10 hero IDs observed during training (or accepts custom IDs via `--heroes`), scores all 252 ordered 5v5 partitions using the saved vocabulary and model, and prints the split with the smallest predicted imbalance. Keep in mind that these are hypothetical **hero compositions** rather than human accounts, and the printed score is a model estimate without an independent observed outcome. Use the synthetic decision benchmark above when you need measured decision regret against a hidden evaluator.

### Fetching other public datasets

`fetch-data` also supports `neuralac-dota2018`, `neuralac-lol`, `overwatch`, `dbd-2022`, `dbd-2023`, and `dota2-matches-v2`. Each download verifies the pinned byte size and SHA-256 hash, extracts only the files required by adapters, and writes a provenance receipt under `datasets/acquisition/`.

- Altered local files raise an error rather than being silently accepted.
- The downloader does not bypass authentication, resume partial HTTP transfers, or execute third-party repository code.
- Raw datasets are not bundled with the package and remain governed by their source licenses (for example, DBD is noncommercial and the NeuralAC dataset license is not independently clarified).

The **Dota future-rating track** additionally requires the `rating` extra and a one-time reference reconstruction:

```bash
gamematch fetch-data dota2-matches-v2 --data-root datasets
python scripts/prepare_dota_reference.py --data-root datasets
```

Because this processes a large historical prefix, it takes longer than the UCI smoke example. Existing references built by a different builder version are never overwritten—pass `--output` for a separate audit build, or run an archived `reference-builder.py` to reproduce a historical artifact. The skill runner reads from `datasets/derived/dota2-reference-v2/`; review the [data contracts](data-contracts.md) for target and provenance caveats before interpreting this proxy as player skill.

## Search with your own scorer

This self-contained Python example splits four players into two balanced teams while keeping Ana and Di in the same party:

```python
from gamematch.matching.constraints import constrained_assignments
from gamematch.matching.search import minimize_assignments

ratings = {"Ana": 8, "Bo": 7, "Cy": 3, "Di": 2}

def team_totals(batch):
    return [
        tuple(sum(ratings[p] for p in team) for team in assignment.teams)
        for assignment in batch
    ]

result = minimize_assignments(
    constrained_assignments(ratings, (2, 2), parties=[("Ana", "Di")]),
    team_totals,
    objective=lambda totals: [abs(left - right) for left, right in totals],
)
assert result["assignment"].teams == (("Ana", "Di"), ("Bo", "Cy"))
assert result["cost"] == 0 and result["candidate_count"] == 2
```

Both teams sum to 10, giving a minimum rating gap of `0`. Because sides are ordered by default, there are two feasible assignments; the solver evaluates both and breaks ties in favor of the first candidate. Exhaustive search grows quickly with lobby size because every feasible assignment is scored—see the [matching API](matching-api.md) for batched scoring and probability-based objectives.

### Asymmetric (1v4) objectives

In asymmetric games, minimizing distance from 50% win probability may not fit the task—for instance, you might target an expected elimination count instead. That target is an explicit modeling choice rather than a universal fairness rule (and note that public DBD adapters do not identify the four prey, so they cannot validate human reassignment).

Run the data-free 1v4 demonstration to see how custom multi-class objectives work with party constraints:

```bash
python examples/asymmetric_assignment.py --target-eliminations 2
```

The script keeps a two-player party together, generates a five-class elimination distribution from toy role abilities, and minimizes deviation from the target count. Its probabilities are illustrative only, not a trained DBD model or evidence of real-player fairness.

## Local verification

After installing the contributor extras listed above, verify tests, linting, and packaging locally:

```bash
python -m coverage run --source=gamematch -m unittest discover -s tests -v
python -m coverage report
ruff check src tests
python -m build
```

All tests generate small fixtures on the fly and run on CPU without downloads or a GPU. Full benchmark configs in `benchmarks/` specify Apple MPS where originally used; on other hardware, copy the config and switch device fields to `"cpu"`. Shuach deliberately fails on an unavailable device instead of silently changing the experiment.
