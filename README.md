# Shuach · 耍起

<img src="docs/assets/shuach-match.png" alt="Shuach matchmaking icon" width="96" height="96">

**Machine learning for balanced multiplayer matchmaking.**

[Documentation](https://fogofwarai.github.io/shuach/) · [Python API Reference](https://fogofwarai.github.io/shuach/reference/) · [Getting Started](docs/getting-started.md) · [Python API](docs/api.md) · [CLI Reference](docs/cli.md) · [中文文档](README.zh-CN.md)

Given a lobby of players, which teams should play each other? Shuach helps you score candidate lineups, keep premade parties together, fill required role slots, and choose the best feasible split. You can also train outcome predictors on historical matches, replay player ratings in strict time order, and evaluate assignment decisions on synthetic lobbies with a known outcome mechanism.

For one-on-one games, Shuach supports comparing Elo and Glicko-1 on recorded chess matches, pairing opponents from a pool, and simulating arrival queues with fixed or widening rating gaps. Dated account activity also supports a separate next-day participation forecast. See the [duel experiments](benchmarks/duels/README.md) and [opponent and queue APIs](docs/matching-api.md#pair-individual-opponents).

## Framework overview

```mermaid
flowchart TB
    subgraph task["Task selection"]
        taskStep["Choose the protocol and target"]
    end
    subgraph data["Data processing"]
        dataStep["Load matches and split the data"]
    end
    subgraph features["Feature inputs"]
        featuresStep["Map fields and apply timing rules"]
    end
    subgraph model["Model training"]
        modelStep["Select a compatible model and fit"]
    end
    subgraph evaluation["Evaluation"]
        prediction["Prediction quality<br/>Held-out loss and calibration"]
        assignment["Assignment quality<br/>Candidate search and decision regret"]
    end
    taskStep --> modelStep
    dataStep --> featuresStep --> modelStep
    modelStep --> prediction
    modelStep --> assignment
    style task fill:#f5f3ff,stroke:#7755aa,color:#182538,stroke-width:2px
    style data fill:#eff6ff,stroke:#4676a8,color:#182538,stroke-width:2px
    style features fill:#ecfdf5,stroke:#408269,color:#182538,stroke-width:2px
    style model fill:#fff7ed,stroke:#ac7033,color:#182538,stroke-width:2px
    style evaluation fill:#f1f5f9,stroke:#52647b,color:#182538,stroke-width:2px
    classDef content fill:#ffffff,stroke:#788697,color:#182538
    class taskStep,dataStep,featuresStep,modelStep,prediction,assignment content
```

Each benchmark configuration selects a protocol, compatible datasets, and models, while the protocol defines the evaluation metrics. For schema-based models, a profile declares both the input features and the prediction target; bringing your own data simply requires mapping your source columns to those declared fields.

## Run your first match

From the repository root, create and activate a Python 3.10+ virtual environment, then install the base package and run a CPU-only assignment example:

```sh
python -m venv .venv
# Activate the environment:
#   macOS / Linux:       source .venv/bin/activate
#   Windows PowerShell:  .\.venv\Scripts\Activate.ps1
python -m pip install -e .
python examples/constrained_assignment.py
```

The script prints a feasible team split and role assignment using generated players on CPU.

> **Naming & optional dependencies:** Shuach originated as **GameMatch**, so the Python import and CLI command remain `gamematch`, and the package distribution is `gamematch-research`. **PyTorch is optional** — the base install covers the model catalog, feature contracts, and CPU assignment search without downloading CUDA wheels.

Without installing any training extras, you can inspect an executable feature contract or run approximate assignment search on a lobby too large to enumerate exhaustively:

```sh
gamematch feature-schema --profile overwatch-history
gamematch lobby-approx --players 20 --time-budget 1
```

To declare custom modalities, scopes, and output heads, see [Unified feature contracts](docs/feature-schema.md) and [Supplying inputs](docs/inputs.md). Any declared schema can be turned directly into a trainable neural model:

```sh
python -m pip install -e '.[neural]'
python examples/schema_model.py --profile hero-roster --steps 20
```

## Train, evaluate, and inspect a report

Running training benchmarks requires the `neural` extra:

```sh
python -m pip install -e '.[neural]'
gamematch decision-benchmark --config examples/synthetic-smoke.json --output runs/example
gamematch report runs/example
```

Open `runs/example/report/report.md` to review the results. This smoke run compares two models across 18 decision configurations and writes `decision-confidence.json` with the decision-regret estimates. Intervals require at least two worlds. For each bootstrap draw, Shuach resamples worlds and then lobbies independently within each selected world. Because the synthetic evaluator has a known ground-truth mechanism, it lets you test whether a more accurate predictor actually produces fairer teams.

Next steps:
- [Synthetic decision replay, interval audit and technical report](benchmarks/matched/decision-audit.md)
- Custom assignment objectives and constraints: [Team assignment API](docs/matching-api.md)
- Feature schemas and strict timing rules: [Data and evidence contracts](docs/data-contracts.md)
- Auditing and replaying saved runs: [Reproducing and auditing experiments](docs/reproduction.md)

## Literature coverage and reproduction

Shuach tracks 224 matchmaking papers and industry sources alongside reproducible benchmarks and explicit adaptation controls:

- [Literature coverage and open gaps](docs/literature-coverage.md) · [Paper-by-paper inventory (CSV)](docs/literature-coverage.csv)
- [Experiments and reproduction commands](benchmarks/literature/README.md)
- [70-paper reproduction audit (CSV)](docs/literature-reproduction.csv) · [Follow-up experiments (CSV)](docs/literature-followup.csv) · [Method transfers and controls (CSV)](docs/literature-transfers.csv)

## Why "Shuach"?

“耍起！” (*shuǎqǐ*) is a Sichuanese invitation to jump in and play. The name also spells out **S**mart Team S**hu**ffling for **a** Balanced Mat**ch**.

## Development and licensing

Read the [contribution guide](CONTRIBUTING.md) to run tests and checks, or browse the [documentation index](docs/README.md) for model and dataset guides. Shuach's source code is released under the [Apache License 2.0](LICENSE); external datasets and dependencies remain under their own [terms and attribution notices](THIRD_PARTY.md).

If your product or research uses Shuach, we appreciate the voluntary acknowledgment **"Shuach / Fog of War AI"**. Formal redistribution requirements are detailed in [LICENSE](LICENSE) and [NOTICE](NOTICE).
