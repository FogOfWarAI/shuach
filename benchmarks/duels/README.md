# Rating, opponent selection, queue release and next-day participation

The Lichess experiments forecast points in recorded games and the next appearance of an active account. Two simulations test how opponent selection changes match balance and how queue release trades off waiting time against rating differences. All four experiments use the public Shuach model and matching APIs.

## Frozen ratings on Lichess

We used the January 2013 standard rated archive (121,332 games), released under CC0. Each cohort uses one time control, with zero increment. We retained games dated in January UTC with a recorded result and two distinct, known usernames. Names are matched case-insensitively. These are accounts from a public online service; the archive does not independently verify human identity. [Lichess source and licence](https://database.lichess.org/) · [Official SHA-256](https://database.lichess.org/standard/sha256sums.txt)

| Clock | Jan 1–20 training | Jan 21 excluded | Jan 22–31 test | Test draws | Test games with at least one account absent from that clock's training data |
| --- | ---: | ---: | ---: | ---: | ---: |
| Five minutes | 6,463 | 305 | 3,396 | 124 | 1,294 |
| Three minutes | 5,242 | 238 | 2,758 | 79 | 1,289 |

For each clock, Elo and Glicko-1 start from a common population rating in their own parameterization. Ratings are learned from account IDs and training results in ascending UTC timestamp order, breaking ties by game ID. Elo uses K = 32 and scale 400. Glicko-1 uses one game per rating period, initial deviation 350 and zero inactivity inflation. Both models retain their fitted state throughout the ten test days. The one-day gap separates training and evaluation because the export lacks a verified game-end timestamp. No test results, platform ratings, rating changes or moves enter the predictions.

White receives one point for a win, half a point for a draw and zero for a loss. The constant baseline predicts White's training mean points. Both rating models add the log odds of this same mean to their relative-strength score before the logistic transform. The primary endpoint is mean squared error (MSE) of expected White points. Decisive accuracy uses a 0.5 threshold and excludes drawn games. JSON files also report fractional cross-entropy, results without color correction and results by prior account coverage. These forecasts do not estimate a three-way distribution.

| Clock | White-mean MSE | Elo MSE | Glicko-1 MSE | Glicko-1 minus Elo, paired 95% interval | Decisive accuracy, Elo / Glicko-1 |
| --- | ---: | ---: | ---: | --- | --- |
| Five minutes | 0.24099 | 0.23560 | 0.23726 | +0.00166 [−0.00174, +0.00550] | 55.87% / 57.85% |
| Three minutes | 0.24114 | 0.23349 | 0.23047 | −0.00302 [−0.00483, −0.00115] | 58.79% / 61.33% |

Glicko-1 gave the lower squared error at three minutes. At five minutes it classified more decisive results correctly, while its squared error was slightly higher and the interval spanned zero. The intervals resample the ten UTC test dates 10,000 times, preserving within-date pairing and weighting by the number of selected games. They describe variation across the observed test dates conditional on training. Players can recur across dates and clocks. Historical match outcomes allow forecast evaluation; the effect of changing opponents remains unobserved. [Five-minute results](lichess-5min.json) · [Three-minute results](lichess-3min.json)

## Pairing experiment with known win probabilities

Each of 64 independent worlds contains 96 players with fixed true strengths drawn from a normal distribution with mean 1500 and standard deviation 200. In each round, 48 different players are sampled uniformly without replacement. Win probabilities use the Elo logistic curve with scale 400; every paired game ends in a win or loss. The policies share arrivals, a random 12-round warm-up and per-round outcome draws for each possible unordered pair. Each policy then plays 60 measured rounds, totaling 92,160 games per policy per condition. Apart from the realized common warm-up, each policy can access only its own players' result histories. No player waits beyond the current round.

Random pairing uses arrival order. Rating-adjacent pairing sorts the pool on a fixed estimated rating. The recent-target rule adjusts each player's desired opponent rating using their last four results, then pairs consecutive desired ratings as in Yuksel's fixed-pool construction. We compared exact strengths with estimates containing a permanent, independent Gaussian error (SD 150 Elo points). This isolates the pairing rule while holding the supplied ratings fixed; it does not reproduce the paper's separate rating estimator. [Yuksel's paper](https://doi.org/10.1145/3651303)

| Rating error SD | Policy | Mean absolute true win-probability gap from 50%, percentage points | Player appearances ending in four consecutive wins or losses |
| ---: | --- | ---: | ---: |
| 0 | Random | 24.60 | 24.94% |
| 0 | Rating-adjacent | 2.80 | 12.97% |
| 0 | Recent-target | 13.81 | 7.73% |
| 150 | Random | 24.60 | 24.94% |
| 150 | Rating-adjacent | 17.32 | 20.15% |
| 150 | Recent-target | 16.71 | 10.48% |

The streak rate counts appearances with at least four completed games, including the current game. A longer run contributes each qualifying four-game window. With true ratings, recent-target pairing reduced the streak rate by 5.24 percentage points (paired 95% interval −5.56 to −4.92) and increased the single-game probability gap by 11.01 points (10.91 to 11.12). With noisy ratings, it reduced both by 9.67 points (−10.12 to −9.21) and 0.61 points (−0.80 to −0.42), respectively. Each independent world contributes one paired difference to the t interval. These results depend on the simulated strengths, attendance, rating errors and win mechanism; there are no observed measures of player preference or retention. [Simulation results](pairing.json)

## Queue release under low and high arrival rates

We generated 64 independent streams of 400 one-time entrants at each arrival rate. Interarrival times are exponential, arrival times are rounded down to seconds, and ratings are independent draws from a normal distribution with mean 1500 and standard deviation 200. Each pair of policies sees identical timestamps and ratings. Every entrant waits up to 30 seconds. At each arrival, widening threshold or expiry, the oldest waiting entrant takes the nearest eligible partner. Same-second arrivals are processed together, and a match on the deadline counts. One policy keeps the rating gap at or below 50 points. The other raises the limit to 150 once the older entrant has waited 12 seconds. The queue drains after the final arrival. Match outcomes and player returns are outside the simulation.

| Arrivals per second | Policy | Matched entrants / all entrants | Served wait P90 (s) | Mean absolute rating difference in matched pairs |
| ---: | --- | ---: | ---: | ---: |
| 0.15 | Fixed | 15,246 / 25,600 (59.55%) | 22.50 | 24.69 |
| 0.15 | Widening | 21,856 / 25,600 (85.38%) | 19.36 | 64.22 |
| 1.00 | Fixed | 24,140 / 25,600 (94.30%) | 12.05 | 23.69 |
| 1.00 | Widening | 25,244 / 25,600 (98.61%) | 11.98 | 37.20 |

Each world contributes equally. Wait P90 is calculated among served entrants within each world, then averaged. This population changes with the policy. All entrants are accounted for as served or expired. At low traffic, widening increased the matched share by 25.82 percentage points (95% paired t interval 25.20 to 26.44), reduced served wait P90 by 3.13 s (2.67 to 3.60), and increased mean rating difference by 39.53 points (38.72 to 40.34). At high traffic the matched share rose 4.31 points (4.08 to 4.54) and the gap rose 13.51 rating points (13.01 to 14.01). The wait P90 change at high traffic was −0.07 s (−0.38 to 0.24). These intervals quantify simulation variation for the stated arrival and patience assumptions. [Queue results](queue-release.json)

## Next-day participation in the game archive

At the end of each UTC day, we predicted whether an active account would appear in at least one recorded standard-rated game starting on the next calendar day. Each known account enters once per active day across all time controls. We used game dates and account names only. Of the 121,332 games in the January file, 121,197 carried January start dates. We dropped 217 unknown player slots and kept known opponents' appearances. Across January we observed 4,916 accounts.

The training anchors were January 7–19, each with six preceding dates in the archive. Training labels stopped on January 20. January 21 supplied no training labels or evaluation anchors. Test anchors were January 22–30; January 31 supplied only the final labels. Past activity through each anchor was available to its forecast. A logistic regression with training-standardized features and L2 regularization (C = 1) used the log of one plus games on the anchor day, the number of active days in the preceding six, and the log of one plus total games in those six days. The constant forecast used training prevalence. There were 7,900 positive account-days among 12,421 training observations (2,961 accounts) and 5,751 among 9,117 test observations (2,653 accounts).

| Forecast | Test Brier score | Test log loss (nats) | Test ROC AUC |
| --- | ---: | ---: | ---: |
| Training prevalence | 0.23292 | 0.65859 | 0.500 |
| Recent-activity logistic regression | 0.18484 | 0.54810 | 0.770 |

The Brier score was lower for the logistic model on each of the nine test dates. The mean paired difference was −0.04808 (95% interval −0.05211 to −0.04367, resampling whole dates 10,000 times). The interval describes date variation conditional on this training period. Accounts recur across dates, including 1,514 test accounts seen during training. Adding January 1–6 to training with unavailable prior dates filled as zero gave a logistic Brier score of 0.18688 versus 0.23290 for the constant. The endpoint covers game starts recorded in this one monthly archive. Activity in other modes, missing games near the month boundary and later play can go unobserved. Both forecasts use the same observed matches. Estimating how a matchmaking intervention affects participation would require a comparison across policies. [Participation results](participation.json)

## Reproduce

From the checkout root, install Shuach and the PGN decompressor. The rating script verifies the compressed archive against its pinned publisher checksum before reading it.

```sh
python -m pip install -e . zstandard
curl -fL -o lichess_db_standard_rated_2013-01.pgn.zst https://database.lichess.org/standard/lichess_db_standard_rated_2013-01.pgn.zst
python benchmarks/duels/lichess.py lichess_db_standard_rated_2013-01.pgn.zst --clock 300+0 --output runs/duels/lichess-5min.json
python benchmarks/duels/lichess.py lichess_db_standard_rated_2013-01.pgn.zst --clock 180+0 --output runs/duels/lichess-3min.json
python benchmarks/duels/pairing.py --output runs/duels/pairing.json
python benchmarks/duels/queue_release.py --output runs/duels/queue-release.json
python benchmarks/duels/participation.py lichess_db_standard_rated_2013-01.pgn.zst --output runs/duels/participation.json
```

The archived run used CPU, Python 3.11.3, NumPy 2.4.6, SciPy 1.17.1, scikit-learn 1.8.0 and zstandard 0.19.0. Dates, model defaults and random seeds are fixed in the scripts. The raw Lichess archive is downloaded separately.
