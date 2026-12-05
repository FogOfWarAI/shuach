# Literature methods and experiments

The [paper-by-paper inventory](../../docs/literature-coverage.csv) identifies sources, adaptations and their evidence. The simulations below expose counterfactual outcomes because the generating mechanism is specified. The historical experiments measure forecasts or retrospective rating estimates on recorded play. Industrial online effects require a separate intervention.

| Task | Data and evaluation | Output |
| --- | --- | --- |
| Dynamic and batch ratings | January 2013 Lichess. Fit through Jan 20, omit Jan 21, freeze for Jan 22–31. Compare Yuksel algorithms 1 and 2, Whole-History Rating, TrueSkill Through Time and the equal-team H-ZGL solution against Elo, Glicko and a training mean. The probability conversion for H-ZGL is a clipped linear transformation of the predicted margin. WHR treats draws as two half outcomes and uses one virtual win and loss per first appearance. TTT uses daily batches, drift 0.03, prior SD 1 and draw probability 0.04. All forecasts receive the same training color adjustment. | [Scores and paired date intervals](../duels/history-methods.json) |
| Skill from chess moves | Mask one player's published rating, retain the opponent's rating and infer the masked value after a single complete rapid or classical game. Both sides of 62 games contribute. DD-Elo uses the paper's smooth drift, a 60-unit threshold and decay 0.75. This assesses single-game reconstruction. The original study evaluates transitions over long histories. | [MAE in Elo points](../duels/move-evidence.json) |
| Risk-aware opponent selection | Account-days in Lichess five-minute games. Use history through yesterday, the first result today and a smoothed two-result table to forecast absence tomorrow. Jan 1–19 training anchors, Jan 22–30 test anchors. Construct disjoint 16-person pools from participants on each test day. All policies use identical pools and the same frozen forecast of win/draw/loss. A remainder below 16 is excluded. EOMM minimizes expected pair cost under the supplied model. The simulation uses a constant training draw frequency. It cannot identify how changing opponents affects actual participation. | [Risk forecasts and policy estimates](../duels/engagement.json) |
| Margin-aware ratings | NBA regular and playoff games. Train the tanh margin curve on 1990–2004 season-end years with pregame Elo differences, warm ratings in 2005–10 and predict before updating in 2011–15. Keep one row per game and orient the signed margin and home field consistently. Report all four predeclared weights, including the Elo baseline. | [MOVDA Brier scores](margin-and-lobbies.json) |
| Compatibility of formed lobbies | 400 simulated queries, 16 opponents each, five players per lobby. Cinder applies the interval overlap filter, then minimizes the sum of absolute sorted bucket-index differences. The mean distance in original Elo units is conditional on service. | [Coverage, candidates and distance](margin-and-lobbies.json) |
| Offline policy-value estimation | Fit an NBA score-gap simulator on games before 2005. Draw candidate rows from subsequent covariates. Each of 32 seeds fits a selection model on independent uniform draws, then fits linear and residual RBF calibration on fresh behavior observations. Evaluate fixed argmax actions in 3,000 ten-action pools against the simulator's known expected value, direct estimation, importance sampling and doubly robust estimation. The value unit is negative points of final margin. | [Policy bias and RMSE](policy-value.json) |

For queue and pool allocation, see the [allocation experiments](../allocation_literature/README.md). The [additional-method experiments](../additional_methods/README.md) cover multiplayer ratings, active selection, counter relationships and queue indexing. For forecasts from player and hero histories see the [professional LoL experiments](../pandaskill/README.md).

## Reproduce the rating, selection and evaluation experiments

Run from the checkout root. Supply local copies of the indicated public data. The drivers verify the input content before evaluation.

~~~sh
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
~~~

DD-Elo's published smooth drift and the released reference script's binned drift differ. This implementation converts the source's per-ply loss in pawn units to nonnegative centipawns and uses the paper's symmetric confidence. The pregame rating is a platform estimate. [DD-Elo source](https://github.com/Aquila-zhou1/DD-Elo/tree/2136c66fbae8735e450e3caedaf46baaf6a1e1b5)

The calibrated policy evaluator fits only on predictions from a frozen score model. Linear calibration uses least squares on predicted reward. RBF calibration fits a residual around the original prediction, with centers drawn from validation predictions. [Stacked Calibration paper](https://www.iro.umontreal.ca/~lisa/pointeurs/policy_calibration.pdf)

The ExerQuest pairing check implements the author's standardized five-trait rule for task, relationship and other orientations. It fills the published ten-pair design from the reported six/six/eight type counts. A second check draws 100 synthetic cohorts and compares the number of requested cells filled with random pairing. This endpoint measures feasibility. The original enjoyment and exercise-adherence outcomes require participant observations. [Study protocol, section 5.4](https://www.academia.edu/101030931/Player_Matching_using_Personal_Characteristics_for_Asynchronous_Multiplayer_Exergames) · [Results](social-and-network.json)

The Htrae adaptation bootstraps spherical coordinates and access heights from geography, updates both endpoints from recorded median round-trip times, applies the within-network correction and skips large positive residuals for low-uncertainty pairs. Observed pairs use their latest measurement. The adaptation divides displacement proportionally between arc distance and height. Eight simulated networks compare this approach with geographic initialization alone on all held-out links, including the excess latency after selecting three candidate hosts. These worlds use generated access delays and geographic perturbations. [Htrae paper](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/sigcomm09-265.pdf) · [Results](social-and-network.json)
