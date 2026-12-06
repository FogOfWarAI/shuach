# Literature methods and experiments

This directory collects reproducible benchmarks for rating, selection, lobby compatibility, policy evaluation, and network/social matchmaking methods from the [paper-by-paper inventory](../../docs/literature-coverage.csv).

- **Simulations** expose counterfactual outcomes because the generating mechanism is explicitly known.
- **Historical experiments** measure forecasts or retrospective rating estimates on recorded play—online production effects require a separate intervention.

| Task | Data, protocol & key settings | Output |
| --- | --- | --- |
| **Dynamic & batch ratings** | Jan 2013 Lichess (fit Jan 1–20, skip Jan 21, freeze Jan 22–31). Compares Yuksel Alg. 1 & 2, Whole-History Rating (draws as two half-outcomes; one virtual win/loss per debut), TrueSkill Through Time (daily batches, drift `0.03`, prior SD `1`, draw prob `0.04`), and equal-team H-ZGL (clipped linear margin-to-probability map) against Elo, Glicko-1, and training mean, all with shared training color adjustment. | [Scores & paired date intervals](../duels/history-methods.json) |
| **Skill from chess moves** | Masks one player's rating (keeping the opponent's) and reconstructs it after a single complete rapid/classical game across both sides of 62 games. DD-Elo uses smooth drift, threshold `60`, decay `0.75` (evaluating single-game reconstruction rather than the paper's multi-game trajectories). | [MAE in Elo points](../duels/move-evidence.json) |
| **Risk-aware opponent selection** | Lichess 5-minute account-days (Jan 1–19 train anchors, Jan 22–30 test anchors). Uses prior history, today's first result, and a smoothed two-result table to predict next-day absence, then tests policies on identical disjoint 16-player test pools with frozen WDL forecasts (remainders `< 16` dropped). EOMM minimizes expected pair cost under the model with constant training draw rate; cannot identify real causal retention effects. | [Risk forecasts & policy estimates](../duels/engagement.json) |
| **Margin-aware ratings (MOVDA)** | NBA regular & playoff games (one row per game, consistent margin/home orientation): fit tanh margin curve on 1990–2004 seasons, warm up ratings in 2005–2010, predict-then-update in 2011–2015, reporting all four predeclared weights including the Elo baseline. | [MOVDA Brier scores](margin-and-lobbies.json) |
| **Lobby compatibility (Cinder)** | 400 simulated queries (16 opponents each, 5-player lobbies). Applies interval-overlap filtering, then minimizes the sum of absolute sorted bucket-index differences; mean Elo distance is conditional on service. | [Coverage, candidates & distance](margin-and-lobbies.json) |
| **Offline policy-value estimation** | NBA score-gap simulator fitted pre-2005 with covariates drawn from later games. Across 32 seeds, fits a selection model on uniform draws and linear/residual-RBF calibration on fresh behavior logs, then evaluates argmax actions across 3,000 ten-action pools against oracle value, DM, IPS, and DR (value unit: negative final margin points). | [Policy bias & RMSE](policy-value.json) |

Related benchmark directories:
- Queue & pool allocation: [allocation_literature](../allocation_literature/README.md)
- Multiplayer ratings, active selection, counter effects & queue indexing: [additional_methods](../additional_methods/README.md)
- Pro League of Legends player/hero histories: [pandaskill](../pandaskill/README.md)

## Reproduce the experiments

Run from the repository root (each script verifies input files before running):

```sh
python -m pip install -e ".[literature]"
curl -fL https://database.lichess.org/standard/lichess_db_standard_rated_2013-01.pgn.zst -o lichess.pgn.zst
curl -fL --range 0-1048575 https://csslab.cs.toronto.edu/data/chess/monthly/lichess_db_standard_rated_2019-01.csv.bz2 -o moves-prefix.bz2
curl -fL https://raw.githubusercontent.com/fivethirtyeight/data/master/nba-elo/nbaallelo.csv -o nbaallelo.csv
python benchmarks/duels/history_methods.py lichess.pgn.zst --output history-methods.json
python benchmarks/duels/move_evidence.py moves-prefix.bz2 --output move-evidence.json
python benchmarks/duels/engagement.py lichess.pgn.zst --output engagement.json
python benchmarks/literature/margin_and_lobbies.py nbaallelo.csv --output margin-and-lobbies.json
python benchmarks/literature/policy_value.py nbaallelo.csv --output policy-value.json
python benchmarks/literature/social_and_network.py --output social-and-network.json
```

## Method adaptation notes

- **DD-Elo:** The paper's smooth drift differs from the released script's binned drift. Shuach converts per-ply pawn losses to nonnegative centipawns, applies the paper's symmetric confidence, and treats pregame ratings as platform estimates. [DD-Elo source](https://github.com/Aquila-zhou1/DD-Elo/tree/2136c66fbae8735e450e3caedaf46baaf6a1e1b5)
- **Stacked policy calibration:** Fits strictly on frozen score-model predictions—least squares for linear calibration, and residual RBF centers drawn from validation predictions. [Stacked Calibration paper](https://www.iro.umontreal.ca/~lisa/pointeurs/policy_calibration.pdf)
- **ExerQuest pairing check:** Implements the standardized five-trait rule (task, relationship, other orientations) to fill the published 10-pair design from the reported 6/6/8 type counts, plus 100 synthetic cohorts compared against random pairing. Measures pairing feasibility only; enjoyment and adherence require real participant trials. [Study protocol, sec. 5.4](https://www.academia.edu/101030931/Player_Matching_using_Personal_Characteristics_for_Asynchronous_Multiplayer_Exergames) · [Results](social-and-network.json)
- **Htrae network coordinates:** Bootstraps spherical coordinates and access heights from geography, updates endpoints from median RTTs (dividing displacement proportionally between arc distance and height), applies within-network correction, and skips large positive residuals on low-uncertainty pairs (using latest measurements for observed pairs). Evaluates 8 simulated networks with generated access delays and geographic noise against geographic initialization alone, including excess latency after picking 3 candidate hosts. [Htrae paper](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/sigcomm09-265.pdf) · [Results](social-and-network.json)
