# Data and evidence contracts

Every dataset adapter declares three things: **what entity each record identifies**, **when each field becomes available**, and **which outcome is observed**. Being able to parse a file does not automatically make a dataset valid for every model or matchmaking decision.

## Task inputs and prediction targets

The table below lists the **implemented** inputs for each benchmark track (rather than every raw column in a downloaded archive), where `B` is the batch size. For the executable contract, see [Unified feature contracts](feature-schema.md); for exact array shapes and validation rules, see [Supplying inputs](inputs.md). Seven public collections map to five real-data prediction tracks, alongside synthetic outcome learning and synthetic assignment evaluation.

| Task / collections | Prediction time | Model input | Target / output |
| --- | --- | --- | --- |
| **Hero outcome** (UCI Dota2, NeuralAC Dota2018, LoL) | Both hero rosters are known (exports lack event timestamps) | Two ordered sides of 5 hero IDs (`[B, 2, 5]`); tabular/FM/MLP models use side-count vectors, embedding models use IDs | Binary left-side win label; single predicted win probability |
| **Online player ratings** (Overwatch) | Before the next match, after strictly earlier feedback | Two 6-player rosters indexing stored Elo/TrueSkill/OpenSkill states; WDL calibration uses rating score `s`, `abs(s)`, target mode `d`, and `s * d` | Three-class left-side loss/draw/win probabilities |
| **Player-history outcomes** (Overwatch) | Same pre-event availability rule | Per player: 10 completed history steps × 5 fields (`[B, 2, 6, 10, 5]`), 13 static summaries (`[B, 2, 6, 13]`), validity mask (`[B, 2, 6, 10]`), and target mode | Three-class loss/draw/win probabilities for the observed teams |
| **Asymmetric predator outcome** (DBD 2022/2023) | Pre-match, once map and predator avatar are known | Two categorical fields (`environment_id`, `avatar_id`) plus 9 completed-history numeric features (51/66 columns after train-fitted one-hot encoding and scaling in primary splits) | Number of prey eliminated (`0..4`): 5 class probabilities and derived expected count |
| **Future observed rating** (Dota2 Matches v2) | **Post-game**, after the focal match finishes | 12 three-minute snapshots × 6 features, valid-step mask, current OpenSkill mean, and both 5-hero lineups (focal player's team first) | OpenSkill posterior mean after 5 additional observed games (network predicts a standardized residual around current mean) |
| **Synthetic outcome learning** (additive / cooperative worlds) | Proposed two-side roster is known | Two 5-participant ID sets (`[B, 2, 5]`) using the same count/embedding interfaces as hero models | Sampled Bernoulli win label; predicted left-side win probability |
| **Synthetic assignment evaluation** | Before partitioning an unseen lobby into teams | 10 participant IDs, feasible constraints, and a frozen scorer (252 ordered 5v5 candidates for exhaustive search) | Chosen split minimizing `abs(predicted_p - 0.5)`; independent hidden probabilities supply true imbalance and decision regret (never exposed as training labels) |

### Exact Overwatch features

> **Note:** An opt-in [richer-history extension](richer-history.md) expands this track to 8 sequence and 46 static channels (adding delivered-feedback rating context, rolling summaries, and observed pair familiarity). The frozen primary and first-round search benchmarks use the 5 / 13 fields documented below.

- **Sequence channels (5 per step, up to 10 right-aligned completed matches, missing steps masked):**
  1. Earlier match result score (`loss = 0`, `draw = 0.5`, `win = 1`)
  2. `log1p` of earlier match duration (minutes)
  3. Earlier game mode
  4. `log1p` of days since that match's feedback became available
  5. Indicator for whether the earlier mode matches the target mode
- **Static summaries (13 total):** 4 summaries repeated across 3 scopes (all modes, noncompetitive, competitive) plus the target mode:
  - `log1p` completed match count
  - Smoothed mean result score — note that the legacy field name `smoothed_win_fraction` **gives half credit to draws**: `(wins + 0.5 * draws + 1) / (n + 2)`, not strict wins divided by matches
  - Smoothed draw frequency
  - `log1p` feedback recency
- **How models consume these fields:** Static Deep Sets uses the static summaries and history coverage (with its five history-average channels zeroed). History Deep Sets adds the mean across valid history steps. OwO, Transformer, and DAWN consume the ordered sequences and static tokens, with DAWN also injecting target-mode context inside its encoders.
- **Excluded signals:** Player IDs are used strictly for historical lookup and split diagnostics—never as learned player-ID embeddings. Current-match duration, outcome, KDA, gold, roles, parties, and rank tiers are not provided.

### Exact DBD features

- **Categorical inputs (2):** `environment_id` (map) and `avatar_id` (predator character).
- **Completed-history numeric inputs (9):** `log1p_completed`, smoothed `mean_previous_kills`, `last_previous_kills`, `log1p_days_since_feedback`, and five smoothed kill frequencies `previous_kill_fraction_0` through `previous_kill_fraction_4`. Unobserved histories fall back to declared smoothing priors.
- **Excluded signals:** The predator account ID is used only to retrieve completed history and is never one-hot encoded. Current-match behavior and the dataset's full-period `total_xp` are excluded, and the identities of the four prey are absent from the source data.

### Exact future-rating features and target

- **Inputs (`[B, 12, 6]` snapshots, `[B, 12]` mask, `[B, 2, 5]` hero IDs):** Snapshots at minutes 3, 6, ..., 36 record `log1p(gold)`, `log1p(last hits)`, `log1p(experience)`, plus three post-update quantities repeated across valid steps: current OpenSkill mean, current OpenSkill uncertainty, and `log1p(observed match count)`. Positions past match end are masked.
- **Residual target and baselines:** Let `mu_t` be the current posterior mean and `mu_future` be the mean after 5 additional observed games. Training normalizes the delta as `z = (mu_future - mu_t - train_delta_mean) / train_delta_sd`, and inference restores `mu_hat = mu_t + train_delta_mean + train_delta_sd * z_hat`. Current-state persistence predicts `mu_t` directly, while mean-delta adds the train-fitted average shift.
- **Boundary:** Because economic snapshots come from the completed match, this is strictly a **post-game** forecast of an algorithmic rating state—not a valid pre-match input, not true MMR, not a verified novice label, and not an outcome under a newly reassigned match. Account/match IDs and availability timestamps are used only for construction, grouping, and purging.

## Identities and outcomes

| Track | Entity | Observed outcome | Supported use |
| --- | --- | --- | --- |
| **Hero rosters** | Hero / character (not human player) | Left-side binary win | Static lineup outcome prediction |
| **Overwatch events** | Anonymized player token | Left-side loss / draw / win | Online ratings and pre-event history prediction |
| **DBD predator** | Predator account, avatar, and map | 0–4 prey eliminated | Ordinal / multiclass outcome prediction |
| **Dota snapshots** | Nonzero encoded account + current hero lineups | Future observed OpenSkill mean | Post-game future-state regression |
| **Synthetic worlds** | Generated persistent participant | Sampled Bernoulli result & hidden win probability | Independent assignment evaluation |

**Identity limits to respect:**
- Public hero exports contain no persistent player IDs, and DBD does not identify the four prey; neither can reconstruct a human matchmaking queue.
- Overwatch token stability across time is not independently verified.
- In Dota Matches v2, account ID `0` represents anonymous players and must never be merged into one global profile—the reference builder assigns each anonymous occurrence a fresh state and excludes it as a target account.

## Time and splitting

All internal timestamps are UTC seconds, and event replay enforces a strict availability inequality (`available_at < prediction_time`): outcomes that finish at the exact start of the next match remain unavailable, overlapping matches stay pending, and neural history adapters mask missing steps rather than peeking at the current match.

- **Overwatch:** Despite inconsistent prose metadata in the raw export, retained matches are 6v6 and include draws; the adapter follows the actual fields, logs all exclusions, and preserves draws. Treating reported `time` as a start proxy (so `available_at = time + duration + delay`) is an explicit assumption tested with a 24-hour delayed-rating sensitivity check, though the check cannot verify the publisher's original timestamp definition.
- **Dead by Daylight:** Timestamps mark match starts, and durations determine when past results enter history. In-match metrics (speed, chase, damage, score, duration) and the period-aggregated `total_xp` column are excluded; completed counts, kill frequencies, and recency are reconstructed chronologically instead.
- **Hero datasets vs. temporal tracks:** Hero records have no timestamps and human players may recur across rows, so splits group identical lineups, within-team permutations, and side mirrors together to prevent roster memorization (not temporal drift). UCI preserves its official test file and purges overlapping train/validation groups; vocabularies are fitted strictly on training data. Temporal tracks split chronologically and purge train/validation labels unavailable before the next cutoff, while continuing players naturally recur across time periods.

## Dota future-rating proxy

- **Why `player_ratings.csv` is excluded:** Its supposedly historical ratings overlap the first 360 main matches. Instead, the reference builder uses only historical starts at least 24 hours prior to the earliest main match (an explicit embargo assumption because historical durations are missing), rejects 7 historical matches with inconsistent paired outcomes, processes main matches by completion time, and filters unknown/duplicate heroes and invalid rosters.
- **Target construction:** The rebuilt rating is a default OpenSkill Plackett–Luce posterior—not actual game MMR or true skill. Inputs become available post-game (12 three-minute snapshots masked after match end, current OpenSkill mean/uncertainty, match count, and both hero lineups), and the target is the account's posterior mean 5 observed matches later, purged at train/validation boundaries.
- **Lineup pooling scope:** The focal player's team appears first, and current networks pool heroes within each team without separately tagging the focal player's own hero or role (individual snapshots identify the focal player). Adding per-player hero/role tags would constitute a new input comparison rather than a silent edit.
- **Cohort & censoring limits:** Only returning accounts with 5 subsequent observed matches receive labels, introducing right-censoring and selection bias. The strict split yields 25,172 training, 899 validation, and 942 test rows—covering less than a single day of test play and only 21 `low_history` test examples (a label reflecting observation count, not verified account novelty). No claims about novice detection or long-horizon generalization follow from this track.

## Decision evidence

Held-out historical labels only evaluate the teams that were actually played; a solver's own predicted score cannot independently prove that newly proposed teams are fairer.

To evaluate interventions cleanly, the synthetic decision benchmark samples training labels from a hidden mechanism, holds out unseen lobbies, and consults the hidden ground-truth probabilities **only after** candidate scoring to compute prediction NLL/AUC, predicted solver gap, true imbalance, and decision regret relative to the oracle optimum. This provides controlled synthetic intervention evidence, not an online trial with real players.

Finally, minimizing `abs(p - 0.5)` on ordered 5v5 splits represents just one competitive-balance objective. Draws, asymmetric games, role preferences, and queue waiting times often call for different objectives, which the generic assignment API requires callers to declare explicitly.
