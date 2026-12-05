# Professional League of Legends experiments

Use the public PandaSkill feature, match and player tables from the pinned author release. The scripts verify the Git LFS SHA-256 digests. The raw tables stay outside Git. [PandaSkill code and data](https://github.com/PandaScore/PandaSkill/tree/41dc6423d95fdfc9e7f927018e7fbcf189555b5e)

~~~sh
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/PandaScore/PandaSkill.git panda-source
git -C panda-source checkout 41dc6423d95fdfc9e7f927018e7fbcf189555b5e
git -C panda-source lfs pull --include="pandaskill/artifacts/data/raw/game_metadata.csv,pandaskill/artifacts/data/raw/game_players_stats.csv,pandaskill/artifacts/data/preprocessing/game_features.csv"
python -m pip install -e ".[literature,neural]"
data=panda-source/pandaskill/artifacts/data
python benchmarks/pandaskill/replay.py "$data" --output replay.json
python benchmarks/pandaskill/rosters.py "$data" --output rosters.json
python benchmarks/pandaskill/decomposition.py "$data" --output decomposition.json
python benchmarks/pandaskill/proficiency.py "$data" --output proficiency.json
python benchmarks/pandaskill/team_profiles.py "$data" --output team-profiles.json
python benchmarks/pandaskill/context_factors.py "$data" --output context-factors.json
~~~

| Question | Protocol and interpretation |
| --- | --- |
| Can postgame individual performance improve pregame ratings? | Fit five role-specific monotone XGBoost classifiers on 13,390 games before 2022. Map their predictions to within-role training percentiles, then update individual and regional OpenSkill ratings on 8,188 games in 2022. Freeze player states, estimate a separate one-variable logistic calibration in 2023 and evaluate on 7,359 games from 2024. The test scores use players' last region observed in 2022. Win models share a fixed orientation ordered by team ID. Min/max/sum aggregate previously learned player Elo scores at forecast time. The percentile and two-level rating rules follow PandaSkill, while the chronological forecast protocol and end point are Shuach's. [Results](replay.json) |
| How much information is in the post-draft roster? | GAE learns individual avatar effects and bilinear ally/opponent effects. NRT trains a shared team log-strength network against squared outcome error. NCT learns a quantized antisymmetric correction with NRT frozen. Fit on complete 2022–23 rosters and test on 2024, using three seeds and eight epochs per stage. Report raw MSE and counts outside [0,1] before clipping for log loss. The registered GAE and NRT logit networks can also be trained with the native roster runner's loss. [Results](rosters.json) |
| What changes with player identity? | Compare all seven logistic skill decompositions using player identity, champion identity and player–champion interactions. Select regularization on 2023 matches and evaluate each model on 2024. [Results](decomposition.json) |
| Do prior champion choices help? | For the champion-experience baseline, estimate player–champion win rate and use the log of recorded games as an experience proxy. Proficiency–congruency uses eight prior appearances, masked history attention, same-role cross-team tokens and an antisymmetric composition head. The source data lacks patch IDs and blue/red side in these tables. The profile uses an unknown patch and a stable team ordering. NICE uses masked rank-six nonnegative player×quarter-of-year×champion choice factors with a match-level MLP. The KEGC adaptation substitutes training co-pick and opposition counts for a designer knowledge graph, fuses matching history events and trains with contrastive, variational and auxiliary balance losses. A final kill gap at most five supplies the training balance label. Only prior days enter a history. Test forecasts cover 1,500 evenly sampled 2024 games after 3,000 training games in 2023. [Results](proficiency.json) |
| Does team performance contain residual information about members? | Freeze individual performance profiles through 2021, fit a task-proficiency model in 2022 and average signed team residuals for players with at least ten appearances. Fit the second stage in 2023 and test in 2024. Compare both calibrated and uncalibrated proficiency-only predictions. Professional teams have persistent rosters. This proxy for the Age of Empires team-player effect cannot establish a teammate's causal contribution. BalanceNet uses player embeddings plus attributes and sum aggregation over each team. Its per-player FunNet head requires individual targets and was not evaluated. [Results](team-profiles.json) |

The profile experiment uses the published residual construction and adapts the task-proficiency inputs to professional LoL. Its frozen player features come from previous team games. The original uses solo Elo and actions per minute. [Team-player effect methodology](https://arxiv.org/abs/2506.04475)

The context experiment models a player's skill as an inner product with a league-specific vector. Sample 4,000 games in 2022–23 and 2,000 separate games in 2024. Compare with the same probit model pooling all leagues and a regularized player-only logistic model. Players absent in training contribute zero; the model integrates over the Gaussian prior for an unseen league. The Shuach adaptation uses fifty uncollapsed Gibbs sweeps and averages predictions over the last twenty-five. The paper describes a collapsed constrained sampler. [FBCS-SRS](https://doi.org/10.1109/ICTAI.2010.108) · [Results](context-factors.json)

The team-telemetry experiment compares the six evidence regressors listed in DeepSkill. Features count five types of events attributable to a team by minute 15 of its first game that day. The target is the fraction of wins in its next ten observed games on later dates in the same year. Adjacent team-days can share future games. Train in 2022–23 and test in 2024, reporting mean absolute error and balanced accuracy for predicting a winning future record. Labels here measure future professional team form. The original MMO telemetry, expertise labels and evidence design remain unverified. [DeepSkill](https://doi.org/10.1007/s11042-023-15796-x) · [Results](team-evidence.json)

~~~sh
git -C panda-source lfs pull --include="pandaskill/artifacts/data/raw/game_events.csv"
python -m pip install -e ".[literature,neural,tabular]" catboost==1.2.8
python benchmarks/pandaskill/team_evidence.py "$data" --output team-evidence.json
~~~
