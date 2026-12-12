# Model implementation cards

These model descriptions and examples use the [reproduction revision](https://github.com/FogOfWarAI/shuach/tree/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b).

[逐文件模型结构与源码片段](model-structures.md)

Every experimental conclusion in Shuach is scoped to its supplied inputs, compute/search budget, and data split. The summary below describes the **fixed-configuration reference runs** and matched offline model comparisons (validation-only hyperparameter search is documented separately in [Hyperparameter search](hyperparameter-search.md)). Throughout these cards, we keep three claims strictly separate: architectural adaptation, numerical fidelity to reference equations, and reproduction of an original paper's published scores.

> **Note on OwO and DAWN:** Both are outcome predictors whose distinction lies in their player-history input contract rather than a separate target task. See [Outcome models, inputs, and execution](outcome-models.md) for the executable catalog and compatibility API.

| Model family | Implementation & inputs | Selection & calibration | Scope & notes |
| --- | --- | --- | --- |
| **Prior** | Training outcome frequencies (domain-aware baseline on Overwatch) | Validation calibration where declared | Baseline reference for task difficulty |
| **Linear** | PyTorch linear logit over two-side hero counts | Validation early stopping | PyTorch counterpart to sklearn Logistic, not a distinct algorithm |
| **Signed Hero** | One shared weight per hero across sides + side intercept | Best validation NLL checkpoint | Additive, interpretable roster baseline |
| **Logistic regression** | scikit-learn over two-side hero counts or pre-event DBD features | Fixed `C`, convergence verified | Convex deterministic baseline across seeds |
| **LightGBM** | Library adapter on the same tabular features | Validation early stopping, fixed tree budget | Tree-based CPU/OpenMP comparator |
| **FM / MLP / Deep Sets** | Independent PyTorch implementations | Best validation NLL checkpoint | Same hero inputs; within-team permutation invariant |
| **Set Transformer** | Shared per-team self-attention (SAB) + learned-query pooling (PMA) | Best validation NLL checkpoint | Compact two-roster adaptation for unordered sets |
| **GAE** | Avatar bias + intra-team bilinear synergy `P` + skew-symmetric opposition `Q − Qᵀ` | Best validation NLL checkpoint | Shared avatar embeddings across sides (Chen et al., 2018) |
| **NRT & NCT** | Shared 4-layer rating MLP (`nrt`) + frozen-base VQ codebook antisymmetric residual (`NeuralCounterTable`) | Validation early stopping (two-stage for NCT) | Transitive ratings plus cyclic counter residuals (Lin et al., 2024) |
| **NeuralAC** | Individual, cooperation, competition, and bilinear attention modules | 50-epoch cap in primary hero run | Independent equation implementation with numerical author-code check |
| **Elo / Glicko-1 / Yuksel / TrueSkill / OpenSkill** | Mean-team Elo, 1v1 Glicko-1 & Yuksel, and installed Bayesian rating libraries | Delayed replay + validation calibration | Outputs raw score and calibrated loss/draw/win probabilities |
| **PIE** | Shared skill table + dual within-set attention encoders for member ratings & sigmoid weights | Cross-entropy / online SGD + validation calibration | Permutation-invariant multi-entity evaluation (Yan et al., 2025) |
| **Static / History Deep Sets** | Player static summaries, optionally with mean-pooled prior sequence | Validation CE + scalar temperature | Shared-information baseline for OwO and DAWN |
| **OwO / DAWN** | Temporal (TOE), spatial (SOE), and permutation (POE) OmniEncoders (+ DAKE domain context) | Same public history inputs & training budget | Explicit public-data adaptation, not industrial CUPID/CHAMP |
| **Ordinal MLP** | Learned monotone cumulative-logit thresholds | Validation NLL + temperature scaling | Preserves ordered 0–4 DBD elimination counts |
| **Current / mean-delta / ridge** | Future-rating baselines anchored to current OpenSkill mean | Train-fitted mean shift or ridge | Separates genuine forecasting from persistence |
| **Snapshot MLP / GRU / Transformer / MMR-Net** | Post-game match snapshots + hero lineups | Validation MSE; predicts standardized residual around current mean | Public observed-rating proxy, not QuickSkill novice labels |

The three OpenSkill IDs select Plackett–Luce, Bradley–Terry full, or Thurstone–Mosteller full; see the [roster and rating guide](model-additions.md) for commands and details.

## Roster baselines, FM, Deep Sets, and Set Transformer

All static hero-roster models consume integer rosters `[B, 2, 5]` (ordered left/right sides, unordered members within each side) and return raw left-side win logits `[B]`.

- **Additive & side-count baselines (`Linear`, `SignedHero`, `Logistic`, `LightGBM`, `MLP`):** `SignedHero` shares one scalar weight per hero across sides (`side_bias + sum_L - sum_R`), whereas `Linear`, `Logistic`, `LightGBM`, and `MLP` operate on concatenated left/right hero-count vectors `[B, 2V]`.

![Roster additive and tabular baselines](assets/models/roster-baselines.svg)

- **Factorization Machine (`fm`):** Combines first-order side counts with low-rank second-order factor vectors `V ∈ R^(2V × k)` via the linear-time identity `0.5 * ((xV)^2 - (x^2)(V^2))` ([Rendle, ICDM 2010](https://doi.org/10.1109/ICDM.2010.127)).

![Factorization Machine architecture](assets/models/factorization-machine.svg)

- **Deep Sets (`deepsets`, `static_deepsets`, `history_deepsets`):** Applies a shared entity MLP `φ`, permutation-invariant within-team mean pooling, side concatenation `[Left, Right]`, and a readout MLP `ρ` ([Zaheer et al., NeurIPS 2017](https://proceedings.neurips.cc/paper_files/paper/2017/hash/f22e4747da1aa27e363d86d40ff442fe-Abstract.html)).

![Deep Sets architecture](assets/models/deepsets.svg)

- **Roster Set Transformer (`set_transformer`):** Adapts [Lee et al. (ICML 2019)](https://proceedings.mlr.press/v97/lee19d.html) using a shared within-team self-attention layer (SAB, 2 heads, no positional encoding) followed by learned-query multihead attention pooling (PMA, `k = 1`) and a side-ordered MLP head.

![Roster Set Transformer architecture](assets/models/set-transformer.svg)

<!-- bib: draftai fm deepsets settransformer -->

## GAE, NRT, and NCT composition models

- **Game Avatar Embedding (`gae`):** Implements [Chen et al. (2018), Eqs. 1–3](https://doi.org/10.48550/arXiv.1803.10402). Each hero receives a bias `b_i` and shared embedding `a_i ∈ R^K`; the match logit sums the individual bias difference, the net intra-team bilinear synergy `a_iᵀ P a_j` (`i ≠ j`), and the skew-symmetric inter-team opposition `t_Lᵀ (Q − Qᵀ) t_R`.

![Game Avatar Embedding (GAE) architecture](assets/models/gae.svg)

- **Neural Rating Table (`nrt`) and Neural Counter Table (`NeuralCounterTable`):** Implements [Lin et al. (TMLR 2024), Figs. 2–3](https://openreview.net/forum?id=2D36otXvBE). Stage 1 (`NeuralRatingTable`) learns transitive composition log-strengths `r(c)` via a shared 4-layer LeakyReLU MLP and Bradley–Terry difference `σ(r(c_L) − r(c_R))`. Stage 2 (`NeuralCounterTable`) freezes NRT, maps compositions through a shared encoder into a `K = 27` vector-quantized codebook with straight-through gradients, and decodes both `[z_q(L), z_q(R)]` and `[z_q(R), z_q(L)]` with `tanh` to form an antisymmetric cyclic counter residual `(x_1 − x_2) / 2`.

![Neural Rating Table (NRT) and Neural Counter Table (NCT) architecture](assets/models/nrt-nct.svg)

<!-- bib: gae nrtnct -->

## NeuralAC fidelity and ablations

![NeuralAC architecture](assets/models/neuralac.svg)

- **Equation fidelity:** Our independent PyTorch implementation follows [Gu et al., AAAI 2021](https://ojs.aaai.org/index.php/AAAI/article/view/16528) (Fig. 2, Eqs. 1–4). The downloaded [author code](https://github.com/bigdata-ustc/NAC) is kept outside the package for verification only. `scripts/verify_neuralac_reference.py` aligns shared weights, zeroes the author code's two attention biases, disables dropout, and compares predicted probabilities and all shared parameter gradients across 10 test cases (5 seeds × attention on/off)—matching to near CPU `float64` machine precision. (This verifies the forward/backward equations, not identical dropout streams or published dataset splits.)
- **Named ablations:** The default `neuralac` uses bias-free bilinear attention per the paper; `neuralac_author_bias` enables the released code's bias terms. `neuralac_no_cooperation`, `neuralac_no_competition`, and `neuralac_no_attention` isolate individual components on UCI in an explicitly exploratory follow-up (with unchanged optimizer and splits). All variants are reported; none is promoted post-hoc as a revised primary model. Group splits, batch sizes, and early stopping differ from the authors' original protocol.

<!-- bib: neuralac -->

## OmniEncoder, OwO, and DAWN adaptations

Sources: [OmniNet](https://proceedings.mlr.press/v139/tay21b.html), [CUPID](https://doi.org/10.1145/3686978), and [CHAMP](https://arxiv.org/abs/2609.04870).

- **OmniEncoder detail (`gamematch.models.omninet.OmniEncoder`):** Runs `L` stacked Transformer encoder layers, attends across all `L × T` stacked tokens via omnidirectional meta self-attention, concatenates depth-wise representations per step, projects back to `width`, and adds a normalized residual. Setting `omni=False` skips the meta-attention branch (producing `owo_transformer` or the `transformer` snapshot baseline). This explicit dense reduction resolves a detail underspecified in the matchmaking papers; it is neither the authors' private code nor a claim covering every OmniNet variant.

![OmniEncoder cross-layer attention architecture](assets/models/omni-encoder.svg)

- **OwO & DAWN (`gamematch.models.omninet.OwO`):** Combines per-player Temporal (`TOE`), Spatial (`SOE`), and match-level Permutation (`POE`) OmniEncoders following [CUPID](https://doi.org/10.1145/3686978) (Fig. 5a). Enabling `domains > 0` activates [CHAMP](https://arxiv.org/abs/2609.04870)'s Domain-Aware Knowledge Extractor (`DAKE`, Fig. 1), which embeds the target domain (and optional continuous domain attributes) into context tokens `C_m` injected into `DATOE`, `DASOE`, and `DAPOE`.

![OwO (CUPID) player-history architecture](assets/models/owo.svg)

![DAWN (CHAMP) domain-aware player-history architecture](assets/models/dawn.svg)

- **Public Overwatch setup:** Reference runs use width `32`, `4` heads, `2` layers, dropout `0.1`, and `10` completed prior matches per player (5 temporal channels + 13 static channels). Every history model receives the target mode; DAWN additionally injects learned domain context inside its encoders. `owo_transformer` disables cross-layer meta-attention at the same width and depth (rather than matching parameter count).
- **Differences from industrial MOBA deployments:** Because the Overwatch export lacks role slots, KDA, economy, party, and rank-tier fields, our adapter models unordered 6v6 teams with side/view embeddings, within-team permutation invariance, and three-class loss/draw/win outputs. Public results therefore cannot prove or refute DAWN's industrial cross-mode performance.
- **Specialist team-pooling variant:** The follow-up search adds `pooling="team"` and `norm_first=True/False`. Team pooling averages players within each `(side, temporal/spatial view)` pair, retaining four ordered summary tokens while keeping DAWN's domain token separate. It is tested for within-team permutation invariance and side-assignment sensitivity, and is tracked as a named structural variant rather than the unchanged reference model (see [Hyperparameter search](hyperparameter-search.md)).

<!-- bib: cupid champ omninet -->

## MMR-Net and snapshot skill models

![MMR-Net (QuickSkill) and snapshot future-rating architectures](assets/models/mmrnet-skill.svg)

Motivated by [QuickSkill](https://doi.org/10.1145/3511808.3557070) (Fig. 4), Shuach's public adaptation consumes 12 post-game three-minute snapshots (6 continuous features each) via a dense projection (replacing industrial discretized embeddings), alongside mean-pooled hero lineup embeddings and temporal position encodings.

- Reference runs use width `32`, `4` heads, and `2` layers (larger paper-scale defaults are exposed separately on `MMRNet`). `make_skill_model` also constructs `transformer` (`omni=False`), `gru`, and `mlp` snapshot comparators on identical inputs.
- The model predicts a standardized residual relative to the player's current OpenSkill posterior mean `μ_t`, benchmarked against current-state persistence (`current`), `mean_delta`, and `ridge` on the exact same snapshots and lineups.
- Because the target is a rebuilt OpenSkill mean 5 observed games later (with temporal purging) on a small, selected test cohort, it is neither true MMR nor a verified novice cohort—uncertainty and scope matter more than small raw MAE gaps.

<!-- bib: quickskill -->

## Ordinal MLP

![Ordinal MLP cumulative-link architecture](assets/models/ordinal-mlp.svg)

`gamematch.models.ordinal.OrdinalMLP` implements [McCullagh's (1980)](https://doi.org/10.1111/j.2517-6161.1980.tb01109.x) cumulative-logit ordinal likelihood for Dead by Daylight's ordered `0..4` elimination counts. A feed-forward encoder produces one scalar latent score `s(x)` sliced by strictly increasing learned thresholds `θ_k = θ_0 + cumsum(softplus(δ))`, ensuring valid non-crossing cumulative probabilities and exact NLL training via normalized log-probabilities.

<!-- bib: ordinal -->

## PIE and online rating systems

- **PIE (`gamematch.models.pie.PIERating`):** Implements [Yan et al. (IEEE CoG 2025), Eqs. 1–8](https://doi.org/10.1109/CoG64752.2025.11114238). Players index a shared skill table `E` (padding `-1` for unequal rosters). Individual mode scores all participants with a masked set-attention encoder (`player_logits`); team mode runs dual within-team set-attention encoders to produce member ratings `r_i` and sigmoid weights `w_i ∈ (0, 1)`, summing `R_t = Σ_i w_i r_i` (`team_logits`). `MonotoneTeamRating` (`survey_team_effects.py`) provides a companion pure-NumPy log-mean-exp control.

![PIE permutation-invariant multi-entity evaluation architecture](assets/models/pie-rating.svg)

- **Online rating replay & WDL calibration (`TeamElo`, `GlickoDuel`, `TrueSkillRating`, `OpenSkillRating`, `YukselDuel`):** All chronological rating benchmarks hold feedback strictly until `available_at < prediction_time`, fit a frozen validation multinomial calibrator over `[s, |s|, mode, s · mode]` for 3-class WDL outputs, and update player posteriors only after outcomes are delivered.

![Online player rating systems and delayed-feedback replay](assets/models/online-ratings.svg)

<!-- bib: yan2025pie elo trueskill openskill weng2011 glickman1999 yuksel2024 -->

## Coverage by matchmaking stage

| Matchmaking stage | Callable examples in Shuach | Evidence and limits |
| --- | --- | --- |
| **Estimate skill from completed play** | Elo, Glicko-1 & Yuksel (duels), TrueSkill, three OpenSkill team updates, PIE, Hypernode SVR, MMR-Net (future observed rating) | Individual duels support paired ratings; MMR-Net requires post-game performance snapshots and an observed rating target. Glicko-2 volatility and TrueSkill 2 telemetry are in separate survey modules. |
| **Predict outcomes for proposed teams** | NeuralAC, GAE, NRT/NCT, Set Transformer for hero rosters; OwO and DAWN for player histories | History adapters use only fields present in public datasets. |
| **Choose teams or opponents from a pool** | Exact and local team search, role/party-constrained splits, `pair_duels` | Team solvers optimize over feasible splits; `pair_duels` uses ratings and recent binary results. |
| **Release or expire waiting tickets** | `simulate_duel_queue` (fixed or age-widening rating gaps) | Simulates service time and expiry in a single synthetic 1v1 queue; real queue logs, match acceptance, cross-region routing, and retention require separate evidence. |
| **Measure player feedback & engagement** | `NextDayParticipation` (archive appearance forecast), 4-game streak tracking in `pair_duels` simulator | Observable behavioral proxies only—true player satisfaction needs direct feedback, and policy effects on retention require an intervention or causal design. |

### Stage-specific implementation notes

- **Glicko-1 (`GlickoDuel`):** Initializes players at rating `1500` and deviation `350`, treating each duel as one rating period with zero inactivity diffusion, half-point draws, and opponent pre-update deviation in the posterior. Forecasts combine both deviations in quadrature (`p` flips to `1 - p` on side swap), supporting squared point error and fractional log loss (a 3-way WDL forecast would need a separate draw model). [Glickman's algorithm](https://www.glicko.net/glicko/glicko.pdf) · [Fixed-clock comparison](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/benchmarks/duels/README.md)
- **Recent-result opponent selection & adaptive duel rating (`pair_duels`, `YukselDuel`):** Adapts [Yuksel (2024)](https://doi.org/10.1145/3651303): `YukselDuel` implements incremental and zero-sum adaptive-weight duel rating updates (Algorithms 1–2), while `pair_duels` inverts an Elo curve to compute target opponent ratings from recent outcomes and pairs adjacent targets deterministically. [Policy API](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/docs/matching-api.md#pair-individual-opponents)
- **Queue release (`simulate_duel_queue`):** Mirrors core rule-expansion mechanics documented by [AWS FlexMatch rule expansion](https://docs.aws.amazon.com/gameliftservers/latest/flexmatchguide/match-rulesets-components-expansion.html) and [ticket-age clocks](https://docs.aws.amazon.com/gameliftservers/latest/flexmatchguide/match-rulesets-components-algorithm.html): once the older ticket reaches a wait threshold, the allowed rating gap widens; oldest tickets pick the closest eligible partner and expire at a common deadline. Isolates 1v1 timing/gap trade-offs without region, team role, acceptance, or backfill logic. [Queue API](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/docs/matching-api.md#serve-an-arrival-queue)
- **Hypernode Graph Laplacian SVR (`hypernode_svr_skills`):** Implements [Ricatte, Gilleron & Tommasi (JMLR 2020)](https://jmlr.org/papers/v21/13-561.html) for batch margin-based skill inference using the Moore–Penrose pseudoinverse kernel `K = Δ⁺` of the regularized hypernode Laplacian. [Survey API (中文)](survey-api.md)

![Hypernode Graph Laplacian SVR architecture](assets/models/hypernode-svr.svg)

<!-- bib: hypernode -->

- **Next-day participation (`NextDayParticipation`):** Builds a daily risk set with one row per account observed on each anchor UTC day. At day's end, it uses three features—`log1p(games_today)`, active days in the prior 6 calendar days, and `log1p(games_prior_6_days)`—with a train-fitted standardizer and L2 logistic regression to predict whether the account appears in the archive the next day (excluding days without observed follow-up). Exposed separately from the 37 outcome/rating catalog entries. [Implementation](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/src/gamematch/models/participation.py) · [Archive protocol](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/benchmarks/duels/README.md)

![Next-day participation forecast pipeline](assets/models/participation.svg)

## Conditional and unavailable reproductions

The broader literature suite also includes OptMatch components and a directed teammate autoencoder. Full input mappings, adaptations, and evidence per paper are tracked in [Allocation protocols](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/benchmarks/allocation_literature/README.md), [Rating and teammate protocols](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/benchmarks/additional_methods/README.md), and the [paper-by-paper coverage CSV](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/docs/literature-coverage.csv).

<!-- bib: optmatch ptom -->

[Download the complete model bibliography (BibTeX)](models.bib).
