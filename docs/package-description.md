# Shuach · 耍起

**Shuach** (distributed as `gamematch-research`, imported and run as `gamematch`) is a Python research framework for competitive multiplayer matchmaking—covering team outcome prediction, delayed-feedback player ratings, asymmetric 1v4 outcomes, post-game future observed-rating proxies, and independently evaluated synthetic team assignment.

## What is included

- **Verified public-data acquisition & strict timing:** Seven public dataset downloaders with SHA-256 verification, train-only preprocessing, and chronological evaluation that enforces `available_at < prediction_time`.
- **Outcome, rating & sequence models:** Tabular baselines, PyTorch roster/sequence models, explicit public-data adaptations of OwO, DAWN, and MMR-Net, and saved reloadable predictors.
- **Model catalog & unified outcome dispatch:** Separates target task, input contract, and executable adapter—validate combinations with `gamematch check-models` and launch native tracks via `gamematch outcome-benchmark`.
- **Constrained team assignment:** Batched exact and local-swap search supporting premade parties, role slots, unequal team sizes, and custom objectives, plus auditable provenance manifests and per-example prediction archives.
- **Optional richer-history extensions:** Enriched Overwatch player summaries and a compact indexed League of Legends performance store with audited replay inference (see `docs/richer-history.md` in the source distribution).

## Quick start

Requires Python 3.10+. In an activated virtual environment, install a local wheel (`python -m pip install /path/to/package.whl`) or install from an unpacked source archive (`python -m pip install .`), then run a data-free check from any directory:

```bash
gamematch doctor
gamematch lobby-demo --seed 0
```

`lobby-demo` partitions 10 synthetic players into two teams and prints the chosen split, estimated win probability, and decision regret against a known synthetic simulator.

For full training and reporting workflows, use the source archive—it bundles `examples/`, `benchmarks/`, and complete guides under `docs/`:
- **Getting started:** `docs/getting-started.md` (English) · `docs/start-zh.md` (中文)
- **Python API:** `docs/api.md` (English) · `docs/api-zh.md` (中文)
- **Worked model comparisons:** `docs/model-additions.md` (trains two hero lineup models and replays three OpenSkill backends on real match histories)

## Licensing & evidence scope

Project-authored source code is licensed under Apache-2.0; external datasets must be acquired separately under each provider's own terms. Public-data neural models adapt published architectures rather than reproducing proprietary industrial deployments. Held-out historical splits measure prediction quality, while synthetic decision benchmarks provide independent intervention evaluation.
