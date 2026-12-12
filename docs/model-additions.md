# Compare the added roster and rating models

These model descriptions and examples use the [reproduction revision](https://github.com/FogOfWarAI/shuach/tree/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b).

This walkthrough compares four native models available through `outcome-benchmark`: two **roster models** (for when you have 10 hero picks) and two **OpenSkill rating backends** (for when persistent players appear across time-ordered matches with feedback timestamps).

| Model ID | How it works | Input profile |
| --- | --- | --- |
| `signed_hero` | Learns one shared weight per hero across sides: sums left-team weights, subtracts right-team weights, and adds a side intercept (unseen heroes contribute `0`). | `hero-roster` |
| `set_transformer` | Applies within-team self-attention and learned-query pooling, then combines both teams in side order. Permutation-invariant within each team. | `hero-roster` |
| `openskill_bt_full` | OpenSkill's Bradley–Terry full-pairing update for player skill means and uncertainties. | `overwatch-ratings` |
| `openskill_tm_full` | OpenSkill's Thurstone–Mosteller full-pairing update on the same player event stream. | `overwatch-ratings` |

The full offline comparison includes Signed Hero, Set Transformer, GAE (`gae`), NRT (`nrt`), and NCT (`NeuralCounterTable`) on three roster datasets with five seeds each. The Overwatch comparison replays PIE, Elo, TrueSkill, and OpenSkill on the same loss/draw/win fixtures with the same feedback times. [Main tables and protocol](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/benchmarks/matched/README.md) · [All model architecture diagrams](model-cards.md)

![Roster additive and tabular baselines](assets/models/roster-baselines.svg)

![Roster Set Transformer architecture](assets/models/set-transformer.svg)

![Game Avatar Embedding (GAE) architecture](assets/models/gae.svg)

![Neural Rating Table (NRT) and Neural Counter Table (NCT) architecture](assets/models/nrt-nct.svg)

## Train on UCI, then score a new lineup

From the repository root (with the `neural` extra installed), verify the config with `--dry-run`, download UCI Dota2, and train both roster models in a capped single-seed CPU pilot:

```bash
gamematch outcome-benchmark --config examples/uci-roster-models.json --dry-run
gamematch fetch-data uci-dota2 --data-root datasets
gamematch outcome-benchmark --config examples/uci-roster-models.json --output runs/roster-example
```

Once training finishes, reload both checkpoints from the same working directory and score a sample lineup. `HeroPredictor` automatically reads the saved training vocabulary from the parent directory, so you pass raw hero IDs directly:

```python
from pathlib import Path
import numpy as np
from gamematch.inference import HeroPredictor

dataset_dir = Path("runs/roster-example/uci-dota2")
rosters = np.array([[[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]])
for name in ("signed_hero", "set_transformer"):
    predictor = HeroPredictor(dataset_dir / f"seed-0-{name}")
    p = predictor.predict(rosters)
    assert p.shape == (1,) and 0 <= p[0] <= 1
    print(f"{name}: left-team win probability {p[0]:.3f}")
```

**Notes on interpretation and architecture:**
- On the reference CPU run with the shipped config, this single lineup returned `0.497` (`signed_hero`) and `0.539` (`set_transformer`). Always check `runs/roster-example/report.md` for held-out evaluation across the full split.
- Unlike the existing `linear` model (which can learn separate weights for the left and right sides), `signed_hero` shares one coefficient per hero across both sides.
- In `set_transformer`, `embedding_dim` sets the per-head width (across 2 attention heads) and `hidden_dim` sets the feed-forward width. Both models share Shuach's standard binary loss, split groups, and validation checkpointing.

## Replay player ratings on Overwatch

Install the `rating` extra, fetch the Overwatch dataset, and replay all three OpenSkill update rules on the exact same chronological stream:

![Online player rating systems and delayed-feedback replay](assets/models/online-ratings.svg)

```bash
python -m pip install -e '.[rating]'
gamematch fetch-data overwatch --data-root datasets
gamematch outcome-benchmark --config examples/overwatch-rating-models.json --output runs/ratings-example
gamematch report runs/ratings-example
```

What gets produced:
- `runs/ratings-example/report/report.md` compares four rows (pooled across domains): the validation-calibrated prior, Plackett–Luce (`openskill`), Bradley–Terry full (`openskill_bt_full`), and Thurstone–Mosteller full (`openskill_tm_full`).
- Each model directory stores `predictions.npz` with three probability columns ordered `[left_loss, draw, left_win]`, plus final player means and uncertainties in `rating-state.json`.
- Draws are passed as tied ranks; calibration is fitted on validation events and frozen during test replay.

## Sources and scope of the update

The citations below cover the Set Transformer baseline, the OpenSkill library and ranking algorithms, the Dota 2 Draft AI study, and a related professional LoL forecasting preprint. [Download the full BibTeX file](models.bib).

- **Signed hero effects (`signed_hero`):** Inspired by the draft-only additive model in the [Dota 2 Draft AI study](https://github.com/jbaptiste-q/dota2-draft-win-prediction) (which also documents a failed temporal readiness check). Shuach implements the shared additive form independently in PyTorch under its own datasets, optimizer, and split protocol; the upstream study's numbers apply strictly to its own data.
- **Set Transformer (`set_transformer`):** Adapts attention-based set encoding ([ICML paper](https://proceedings.mlr.press/v97/lee19d.html) · [authors' code](https://github.com/juho-lee/set_transformer)) into a compact two-team PyTorch encoder with shared per-team weights and a single learned pooling query.
- **Game Avatar Embedding (`gae`):** Implements [Chen et al. (2018), Eqs. 1–3](https://doi.org/10.48550/arXiv.1803.10402) with shared avatar embeddings, intra-team bilinear synergy `P`, and skew-symmetric inter-team opposition `Q − Qᵀ`.
- **Neural Rating Table (`nrt`) & Neural Counter Table (`NeuralCounterTable`):** Implements [Lin et al. (TMLR 2024), Figs. 2–3](https://openreview.net/forum?id=2D36otXvBE) for transitive composition ratings plus a `K = 27` VQ-codebook antisymmetric counter residual on a frozen base.
- **OpenSkill backends:** Both new rating IDs wrap the optional `openskill` library directly alongside the original `openskill` (Plackett–Luce) entry ([OpenSkill API](https://openskill.me/en/v6.0.0/api/openskill/models/index.html) · [JOSS paper](https://joss.theoj.org/papers/10.21105/joss.05901)).
- **Why Guan & Tung (2026) is not included here:** Their [September 2026 LoL preprint](https://arxiv.org/abs/2609.08060) relies on persistent pro-team IDs, recent same-side records, and first-pick draft information—fields absent from static hero exports, which would require a dedicated adapter.

<!-- bib: draftai settransformer gae nrtnct openskill weng2011 guantung -->
