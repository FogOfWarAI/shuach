# Model implementation cards

Every experimental conclusion in Shuach is scoped to its supplied inputs, compute/search budget, and data split. The summary below describes the **fixed-configuration reference runs** (validation-only hyperparameter search is documented separately in [Hyperparameter search](hyperparameter-search.md)). Throughout these cards, we keep three claims strictly separate: architectural adaptation, numerical fidelity to reference equations, and reproduction of an original paper's published scores.

> **Note on OwO and DAWN:** Both are outcome predictors whose distinction lies in their player-history input contract rather than a separate target task. See [Outcome models, inputs, and execution](outcome-models.md) for the executable catalog and compatibility API.

| Model family | Implementation & inputs | Selection & calibration | Scope & notes |
| --- | --- | --- | --- |
| **Prior** | Training outcome frequencies (domain-aware baseline on Overwatch) | Validation calibration where declared | Baseline reference for task difficulty |
| **Linear** | PyTorch linear logit over two-side hero counts | Validation early stopping | PyTorch counterpart to sklearn Logistic, not a distinct algorithm |
| **Signed Hero** | One shared weight per hero across sides + side intercept | Best validation NLL checkpoint | Additive, interpretable roster baseline |
| **Logistic regression** | scikit-learn over two-side hero counts or pre-event DBD features | Fixed `C`, convergence verified | Convex deterministic baseline across seeds |
| **LightGBM** | Library adapter on the same tabular features | Validation early stopping, fixed tree budget | Tree-based CPU/OpenMP comparator |
| **FM / MLP / Deep Sets** | Independent PyTorch implementations | Best validation NLL checkpoint | Same hero inputs; within-team permutation invariant |
| **Set Transformer** | Shared per-team self-attention + learned-query pooling | Best validation NLL checkpoint | Compact two-roster adaptation for unordered sets |
| **NeuralAC** | Individual, cooperation, competition, and bilinear attention modules | 50-epoch cap in primary hero run | Independent equation implementation with numerical author-code check |
| **Elo / TrueSkill / OpenSkill** | Mean-team Elo and installed rating libraries | Delayed replay + validation calibration | Outputs raw score and calibrated loss/draw/win probabilities |
| **Static / History Deep Sets** | Player static summaries, optionally with mean-pooled prior sequence | Validation CE + scalar temperature | Shared-information baseline for OwO and DAWN |
| **OwO / DAWN** | Temporal, scalar-feature spatial, and player-permutation encoders (+ DAWN domain context) | Same public history inputs & training budget | Explicit public-data adaptation, not industrial CUPID/CHAMP |
| **Ordinal MLP** | Learned monotone cumulative-logit thresholds | Validation NLL + temperature scaling | Preserves ordered 0–4 DBD elimination counts |
| **Current / mean-delta / ridge** | Future-rating baselines anchored to current OpenSkill mean | Train-fitted mean shift or ridge | Separates genuine forecasting from persistence |
| **Snapshot MLP / GRU / Transformer / MMR-Net** | Post-game match snapshots + hero lineups | Validation MSE; predicts standardized residual around current mean | Public observed-rating proxy, not QuickSkill novice labels |

The three OpenSkill IDs select Plackett–Luce, Bradley–Terry full, or Thurstone–Mosteller full; see the [roster and rating guide](model-additions.md) for commands and details.

## NeuralAC fidelity and ablations

- **Equation fidelity:** Our independent PyTorch implementation follows [Gu et al., AAAI 2021](https://ojs.aaai.org/index.php/AAAI/article/view/16528). The downloaded [author code](https://github.com/bigdata-ustc/NAC) is kept outside the package for verification only. `scripts/verify_neuralac_reference.py` aligns shared weights, zeroes the author code's two attention biases, disables dropout, and compares predicted probabilities and all shared parameter gradients across 10 test cases (5 seeds × attention on/off)—matching to near CPU `float64` machine precision. (This verifies the forward/backward equations, not identical dropout streams or published dataset splits.)
- **Named ablations:** The default `neuralac` uses bias-free bilinear attention per the paper; `neuralac_author_bias` enables the released code's bias terms. `neuralac_no_cooperation`, `neuralac_no_competition`, and `neuralac_no_attention` isolate individual components on UCI in an explicitly exploratory follow-up (with unchanged optimizer and splits). All variants are reported; none is promoted post-hoc as a revised primary model. Group splits, batch sizes, and early stopping differ from the authors' original protocol.

<!-- bib: neuralac -->

## OwO and DAWN adaptations

Sources: [CUPID](https://doi.org/10.1145/3686978), [CHAMP](https://arxiv.org/abs/2609.04870), and their cited OmniNet architecture.

- **OmniEncoder detail:** `OmniEncoder` runs stacked Transformer layers, attends over their layered tokens, concatenates depth-wise representations per token, projects back to `width`, and adds a normalized residual. This explicit dense reduction resolves a detail underspecified in the matchmaking papers; it is neither the authors' private code nor a claim covering every OmniNet variant.
- **Public Overwatch setup:** Reference runs use width `32`, `4` heads, `2` layers, dropout `0.1`, and `10` completed prior matches per player (5 temporal channels + 13 static channels). Every history model receives the target mode; DAWN additionally injects learned domain context inside its encoders. `owo_transformer` disables cross-layer meta-attention at the same width and depth (rather than matching parameter count).
- **Differences from industrial MOBA deployments:** Because the Overwatch export lacks role slots, KDA, economy, party, and rank-tier fields, our adapter models unordered 6v6 teams with side/view embeddings, within-team permutation invariance, and three-class loss/draw/win outputs. Public results therefore cannot prove or refute DAWN's industrial cross-mode performance.
- **Specialist team-pooling variant:** The follow-up search adds `pooling="team"` and `norm_first=True/False`. Team pooling averages players within each `(side, temporal/spatial view)` pair, retaining four ordered summary tokens while keeping DAWN's domain token separate. It is tested for within-team permutation invariance and side-assignment sensitivity, and is tracked as a named structural variant rather than the unchanged reference model (see [Hyperparameter search](hyperparameter-search.md)).

<!-- bib: cupid champ omninet -->

## MMR-Net adaptation

Motivated by [QuickSkill](https://doi.org/10.1145/3511808.3557070), Shuach's public adaptation consumes 12 post-game three-minute snapshots (6 continuous features each) via a dense projection (replacing industrial discretized embeddings), alongside hero lineup embeddings and temporal position encodings.

- Reference runs use width `32`, `4` heads, and `2` layers (larger paper-scale defaults are exposed separately on the class).
- The model predicts a standardized residual relative to the player's current OpenSkill posterior mean, benchmarked against current-state persistence and sequence baselines on the exact same snapshots and lineups.
- Because the target is a rebuilt OpenSkill mean 5 observed games later (with temporal purging) on a small, selected test cohort, it is neither true MMR nor a verified novice cohort—uncertainty and scope matter more than small raw MAE gaps.

<!-- bib: quickskill -->

## Coverage by matchmaking stage

| Matchmaking stage | Callable examples in Shuach | Evidence and limits |
| --- | --- | --- |
| **Estimate skill from completed play** | Elo, Glicko-1 (duels), TrueSkill, three OpenSkill team updates, MMR-Net (future observed rating) | Individual duels support paired ratings; MMR-Net requires post-game performance snapshots and an observed rating target. Glicko-2 volatility and TrueSkill 2 telemetry are out of scope. |
| **Predict outcomes for proposed teams** | NeuralAC (hero rosters), OwO and DAWN (player histories) | History adapters use only fields present in public datasets. |
| **Choose teams or opponents from a pool** | Exact and local team search, role/party-constrained splits, `pair_duels` | Team solvers optimize over feasible splits; `pair_duels` uses ratings and recent binary results. |
| **Release or expire waiting tickets** | `simulate_duel_queue` (fixed or age-widening rating gaps) | Simulates service time and expiry in a single synthetic 1v1 queue; real queue logs, match acceptance, cross-region routing, and retention require separate evidence. |
| **Measure player feedback & engagement** | `NextDayParticipation` (archive appearance forecast), 4-game streak tracking in `pair_duels` simulator | Observable behavioral proxies only—true player satisfaction needs direct feedback, and policy effects on retention require an intervention or causal design. |

### Stage-specific implementation notes

- **Glicko-1 (`GlickoDuel`):** Initializes players at rating `1500` and deviation `350`, treating each duel as one rating period with zero inactivity diffusion, half-point draws, and opponent pre-update deviation in the posterior. Forecasts combine both deviations in quadrature (`p` flips to `1 - p` on side swap), supporting squared point error and fractional log loss (a 3-way WDL forecast would need a separate draw model). [Glickman's algorithm](https://www.glicko.net/glicko/glicko.pdf) · [Fixed-clock comparison](../benchmarks/duels/README.md)
- **Recent-result opponent selection (`pair_duels`):** Adapts [Yuksel (sections 4.1–4.2)](https://doi.org/10.1145/3651303) by inverting an Elo curve to compute each player's target opponent rating from recent results and pairing adjacent targets deterministically (omitting the paper's separate rating update and randomized local reordering). Benchmarked against rating-adjacent and random pairing on identical populations. [Policy API](matching-api.md#pair-individual-opponents)
- **Queue release (`simulate_duel_queue`):** Mirrors core rule-expansion mechanics documented by [AWS FlexMatch rule expansion](https://docs.aws.amazon.com/gameliftservers/latest/flexmatchguide/match-rulesets-components-expansion.html) and [ticket-age clocks](https://docs.aws.amazon.com/gameliftservers/latest/flexmatchguide/match-rulesets-components-algorithm.html): once the older ticket reaches a wait threshold, the allowed rating gap widens; oldest tickets pick the closest eligible partner and expire at a common deadline. Isolates 1v1 timing/gap trade-offs without region, team role, acceptance, or backfill logic. [Queue API](matching-api.md#serve-an-arrival-queue)

<!-- bib: glickman1999 yuksel2024 -->

- **Next-day participation (`NextDayParticipation`):** Builds a daily risk set with one row per account observed on each anchor UTC day. At day's end, it uses three features—`log1p(games_today)`, active days in the prior 6 calendar days, and `log1p(games_prior_6_days)`—with a train-fitted standardizer and L2 logistic regression to predict whether the account appears in the archive the next day (excluding days without observed follow-up). Exposed separately from the 37 outcome/rating catalog entries. [Implementation](../src/gamematch/models/participation.py) · [Archive protocol](../benchmarks/duels/README.md)

## Conditional and unavailable reproductions

The broader literature suite also includes OptMatch components and a directed teammate autoencoder. Full input mappings, adaptations, and evidence per paper are tracked in [Allocation protocols](../benchmarks/allocation_literature/README.md), [Rating and teammate protocols](../benchmarks/additional_methods/README.md), and the [paper-by-paper coverage CSV](literature-coverage.csv).

<!-- bib: optmatch ptom -->

[Download the complete model bibliography (BibTeX)](models.bib).
