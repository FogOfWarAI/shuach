# Pool allocation, release and group learning

The allocation benchmark forms two 2v2 games from eight players. Each pool has 315 partitions after exchanging teams within games and exchanging games. The reference enumerates all 315 partitions and minimizes the mean absolute relative advantage. The evaluator uses three independent normal features per player. A team's strength combines mean skill, a teammate style interaction and an additive performance feature. Relative advantage is the hyperbolic tangent of half the difference between team strengths. This mechanism makes the quality of counterfactual assignments observable in simulation.

## Learned allocation

Three independently trained seeds each use 512 training pools and 128 fresh test pools. All players in each test pool are assigned once. The optimizer labels, sampled matches and policy rewards come from training pools. The reference optimum and the reported regret use the evaluator on held-out pools. The following means weight the three seeds equally.

| Assignment policy | Mean excess absolute advantage |
| --- | ---: |
| Random | 0.4176 |
| Adjacent players in skill order | 0.4221 |
| MGMatch surrogate adaptation | 0.3606 |
| OptMatch tier planner adaptation | 0.1803 |
| GloMatch sequential policy adaptation | 0.2917 |
| EnMatch decoder adaptation | 0.3336 |
| EnMatch decoder with within-game repair | 0.1991 |
| Exhaustive search with the learned team scorer | 0.0412 |
| Exhaustive search with the evaluator | 0.0000 |

* **MGMatch.** `AssignmentGraph` propagates messages through player and team capacity nodes and pools eligible players with team queries. The benchmark trains it on exact assignment labels from enumeration. `recover_teams` maximizes the paper's linear surrogate with binary assignment, eligibility, capacities and caller-supplied linear constraints. The benchmark supplies a known nonlinear objective. The paper additionally trains an industrial engagement network and represents logical constraints with a hypernetwork. [Paper](https://doi.org/10.1145/3637528.3671553) · [Author presentation, slides 20–24](https://homepages.ecs.vuw.ac.nz/~yimei/ieee-tf-esco/files/esco-tf-webinar-24.pdf)
* **OptMatch.** `TeamComparison` shares team encoders across sides, pools self-attention within each feature view and combines relative-score predictions. The planner divides the queue into skill tiers and ranks feasible splits in each tier. Here the three views are simulated features and all three local splits are available. The separate PandaSkill experiment constructs synergy and suppression embeddings from historical champion graphs. [Authors' model and paper](https://github.com/fuxiAIlab/OptMatch)
* **GloMatch.** `PoolPolicy` chooses individual players without replacement, carries context across games, and optimizes the combined cost of the pool. This implementation trains a recurrent policy with a clipped probability-ratio objective and the pool's simulated return. The authors' demonstration uses observed profiles and a fitted reward predictor. [Author simulator](https://github.com/fuxiAIlab/GloMatch)
* **EnMatch.** The graph policy adds attention over pool members, a nearest-key shortlist and within-game destroy-and-repair. The pilot uses a complete graph, a recurrent decoder and a soft shortlist during training. Evaluation uses a hard shortlist. Repair exhausts the three local splits and ranks them using the separately learned comparison model. The simulation measures match balance. Measuring churn under a changed allocation requires subsequent activity observations and a policy comparison. [Original study](https://ojs.aaai.org/index.php/AAAI/article/view/28760)
* **Role assignment.** `assign_roles` optimizes a finite player-by-slot utility matrix with forbidden assignments. This implements the linear one-player-per-role subproblem. All 128 seeded five-slot cases agreed with exhaustive enumeration. This experiment evaluates utilities supplied by the caller. [Group role assignment study](https://doi.org/10.1109/msmc.2024.3353175)

## Dynamic queues and fixed-pool policies

* **Dynamic Matching with Teams.** `optimal_release` implements Theorem 3.3. With team size (n), high-skill probability (q), and imbalance cost (a), use the greedy rule if (a[1-(2q-1)^{2n}]) is at most one. Otherwise wait one period when both skill-type counts are odd and the pool has precisely enough players for one game. On 100,000 arrivals per setting, the largest absolute difference between measured cost per arrival and the analytic stationary cost across the 16 policy/configuration combinations was 0.0252. The horizon includes wait accrued by unserved players. [Paper](https://doi.org/10.1016/j.orl.2022.09.002)
* **Theoretical Foundations of Team Matchmaking.** `interval_partition` implements the section 7 approximation for full offline pools. It sorts by skill, groups consecutive players, then minimizes the p-norm team gap within each game. With p=1, q=2 and equal weights on fairness and dispersion, its mean worst-game cost on 128 eight-player pools was 32.01. The enumerated optimum averaged 27.65. [Paper](https://doi.org/10.65109/xacg1525)
* **Active Ranking and Matchmaking.** `learn_gaps` uses the paper's maximum-cardinality matching on paths and confidence-based adjacent edge elimination. We use a time-uniform Hoeffding bound with a union over edges and sample sizes. Optional `learn_ranking` uses an odd-even sorting network and a confidence sequence for each comparison in place of Cascading AKS. Both APIs return a certification flag when stopping. All 16 fixed-ranking trials found the minimum of one wide pair. A separate eight-seed experiment recovered all six ranks in every trial before applying gap estimation. Both settings use simulated Bradley–Terry outcomes and report sampling rounds. [Paper, algorithms 9 and 10](https://proceedings.mlr.press/v235/ferchichi24a.html)
* **GIMME.** `group_learning` samples group configurations and three-dimensional interaction profiles, estimates each player's ability and engagement with distance-weighted k-nearest neighbors, then maximizes their weighted configuration mean. `mechanic_counts` apportions a task budget according to the selected profile. Using 24 noisy past observations for each of 12 simulated players in 64 worlds, searching 100 proposals improved mean utility by 0.1646 over a single random proposal (paired standard error 0.0107). The hidden preference response in this experiment is defined in the script. Application-specific game mechanics are supplied by the game. [Original paper](https://ieee-cog.org/2019/papers/paper_18.pdf)

## Historical match prediction

The OptMatch replay freezes features after 13,391 pre-2022 professional League of Legends games. Champion teammate and opponent edges supply synergy and suppression views using signed and directed proximity. Player champion histories weight those embeddings. Numeric features count past appearances and wins. The downstream scorer trains on 16,648 games dated January 2, 2022 through December 31, 2023. Its 7,401 test games begin January 2, 2024. Only the player identities enter each test prediction. In 6,551 test games at least one player had no history at the feature cutoff. Numeric features alone achieved 59.57% accuracy and 0.6063 AUC. Adding the two arena views reduced accuracy to 56.55% and AUC to 0.5953 on this split. This tests observed lineups and winners. The pool allocation experiment above evaluates counterfactual lineups separately. [PandaSkill data release](https://github.com/PandaScore/PandaSkill/tree/41dc6423d95fdfc9e7f927018e7fbcf189555b5e/pandaskill/artifacts/data/raw)

## Queue, latency and preference experiments

| Catalog entry | Reproducible component and result |
| --- | --- |
| [#178, latency minimization](https://doi.org/10.1109/wowmom.2018.8449817) | Assign each player to an eligible group. The objective minimizes the largest within-group pairwise distance. On 128 twelve-player Manhattan-distance instances the mean diameter was 131.42 for random assignment, 117.25 for min-max, 108.00 for boundary-first and 81.77 for exact MILP. |
| [#179, MOBA roles](https://doi.org/10.11591/ijeecs.v11.i3.pp908-917) and [#70, group role assignment](https://doi.org/10.1109/msmc.2024.3353175) | Two teams each require all five roles. The player supplies utilities and eligibility. Across 256 simulated pools the maximum-utility assignment achieved mean utility 0.6635 and a feasible prespecified assignment achieved 0.5002. This isolates the shared constrained assignment problem. |
| [#183, multi-attribute matching](https://doi.org/10.1016/j.entcom.2017.12.002) | Filter open rooms by compatibility, apply a skill band and maximize weighted fit on six binary attributes. Of 256 requests, 250 had an eligible room. Their mean fit was 0.7066 compared with 0.4768 for nearest eligible skill. |
| [#220, personality and preferences](https://doi.org/10.1109/hicss.2007.434) | Estimate the paper's per-rater Pearson attribute correlations on 70 profiles per rater and use these weights to score 30 held-out profiles. Across 256 simulated raters, mean held-out correlation was 0.8633 versus 0.0117 for equal weights. No original survey responses enter this experiment. |
| [#108, collaborative games](https://ceur-ws.org/Vol-3305/) | The style-based grouping example replays the six participant vectors in Table 1. The scale displayed in the table yields the three published team totals 61.6, 55.2 and 47.2. Equation 3 as printed uses a different numeric scale. |
| [#134, queue rules](https://doi.org/10.23919/ccc52363.2021.9549977) | On 100,000 Poisson party arrivals with solo rate 0.6 and duo rate 0.4, the central FIFO and LIFO rules both averaged 1.075 time units of served-player wait. Their wait variances were 2.482 and 2.950. Separate queues averaged 1.794, compared with stationary expectations of 1.071 and 1.786 for central and separate rules. The JSON also reports side/zone flexibility and terminal backlog. |
| [#34, mean-field control](https://doi.org/10.48550/arxiv.2512.22038) | In a 250,000-draw Gaussian population experiment the realized next-step correlation with optimal scale and gain was 0.71924 at each of three assortativity levels. The population formula gave 0.71933. |
| [#38, OrderAlign](https://doi.org/10.36227/techrxiv.175753613.37496917/v1) | Against a fixed opposing lineup, OrderAlign achieved the same strict-win count as the Hungarian optimum in all 512 simulated 32-player cases with ties. Mean wins were 27.43 versus 15.93 in the input order. |
| [#15, engagement](https://doi.org/10.1287/mnsc.2023.02957) | A finite-horizon fluid linear program tracks two skill types and losing streaks. For 30 periods with one unit of arriving players per period, half of each skill, and exit after two losses, unrestricted matching generated 192.01 expected appearances. The optimized within-skill plan generated 154.04. Infinite-horizon and bot policies are outside this experiment. |

## Rating robustness and wait budgets

The #185 experiment applies the repository's TrueSkill backend to four populations (two seeds, two skill distributions), each with 1,200 players. In each round, twelve-player pools seek a balanced 6v6 split with predicted win probability at most 0.55 for the favorite. After 201 rounds true skill and rating had correlations from 0.9832 to 0.9842. Between 2 and 106 pools were rejected across a run. A player in the final unmatched pool can sit out a round, so counts can fall below the paper's target of over 200 matches per player. Normal and lognormal skills use the same mean and standard deviation. [Multi-Parameterised Matchmaking](https://doi.org/10.1109/CIG.2018.8490414)

The #9 PTOM adaptation combines a monotonic Transformer with a finite-budget dynamic program. A Lagrangian relaxation computes an upper bound. Each of three seeds uses 6,144 simulated observations for training and 2,048 held-out actions for prediction. The planner chooses a timeout for each of eight cohorts (16 seconds total) and pays 0.025 for changing the timeout. All six predictive experiments passed the monotonicity check. With heterogeneous wait effects, average true utility was 4.228 for the learned plan, 4.080 for a fixed two-second timeout and 4.245 for the exact plan using the true response. In the more homogeneous regime, the learned plan averaged 3.334 against 3.369 for both fixed and oracle plans. The publication abstract motivates the component choices. The full text, production traffic and original solver settings were unavailable, so these numbers describe the independent simulation. [PTOM](https://doi.org/10.1109/TG.2026.3724202)

## Cloud gaming

The #199 abstract identifies session count and server rent as objectives, describes a two-stage approach, and reports an evaluation on Internet latencies. The three-page article and its specific heuristics were unavailable. Our small-instance reference first maximizes the number of sessions, then minimizes their rental cost. For each group it enumerates game-host and rendering-site assignments. A set-packing dynamic program selects disjoint groups. The latency model comes from a separate publication by Deng, Tang and colleagues. Each player's path must meet both a client-to-render bound and a client-via-render-to-host bound. Rendering servers have an integral capacity and a per-unit price. Experiments assume session-private rental units, no site-wide capacity limit, and zero bandwidth charges. These modeling choices define the reference implementation. [Guan, Deng and Tang, NetGames 2017](https://doi.org/10.1109/netgames.2017.7991548) · [Deng et al., section III and equations 1–3](https://personal.ntu.edu.sg/asxytang/papers/tmm2018b.pdf)

We generated 192 independent networks, each with nine clients, three sites and three-player sessions. The fixed-batch baseline groups a random permutation and optimizes server placement for each batch. Joint group and server selection increased the mean from 2.15 to 2.54 sessions. In the 131 instances with equal counts the exact solver also reduced average rent. The JSON reports paired-subset rents separately for each seed. The latency matrices use synthetic distances.

## Reproduce

Run the drivers from the checkout root on CPU. For the arena replay, point the two positional arguments to the Git LFS data files from the pinned PandaSkill release above. The replay verifies both file hashes.

```sh
python -m pip install -e ".[neural,rating]"
python benchmarks/allocation_literature/compare.py --output benchmarks/allocation_literature/results.json
python benchmarks/allocation_literature/queue_groups.py --output benchmarks/allocation_literature/queue-groups.json
python benchmarks/allocation_literature/preferences.py --output benchmarks/allocation_literature/preferences.json
python benchmarks/allocation_literature/rating_robustness.py --output benchmarks/allocation_literature/rating-robustness.json
python benchmarks/allocation_literature/wait_budget.py --output benchmarks/allocation_literature/wait-budget.json
python benchmarks/allocation_literature/cloud_sessions.py --output benchmarks/allocation_literature/cloud-sessions.json
python benchmarks/allocation_literature/arena_replay.py /path/to/raw/game_players_stats.csv /path/to/raw/game_metadata.csv --output benchmarks/allocation_literature/arena-replay.json
```
