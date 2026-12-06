# Rating, opponent selection, queue release, and next-day participation

These four benchmarks exercise Shuach's public 1v1 model and matching APIs:
1. **Frozen Lichess ratings:** Compare Elo and Glicko-1 on recorded chess games.
2. **Fixed-pool opponent pairing:** Measure how recent-result pairing trades off single-game balance against winning/losing streaks.
3. **Arrival-queue release:** Measure how widening skill tolerances trades off match rate and wait times against rating gap.
4. **Next-day participation:** Forecast whether an active chess account appears in the archive on the following UTC day.

## 1. Frozen ratings on Lichess

We use the CC0 January 2013 Lichess standard-rated archive (`121,332` games; [source & license](https://database.lichess.org/) · [official SHA-256](https://database.lichess.org/standard/sha256sums.txt)), retaining January UTC games with a recorded result and two distinct known usernames (matched case-insensitively; platform accounts are not independently verified human identities) in two zero-increment time controls:

| Time control | Jan 1–20 train | Jan 21 embargo | Jan 22–31 test | Test draws | Test games with ≥1 unseen account |
| --- | ---: | ---: | ---: | ---: | ---: |
| **5+0 (five minutes)** | 6,463 | 305 | 3,396 | 124 | 1,294 |
| **3+0 (three minutes)** | 5,242 | 238 | 2,758 | 79 | 1,289 |

**Protocol:**
- Elo (`K = 32`, scale `400`) and Glicko-1 (1 game/period, initial RD `350`, zero inactivity inflation) learn strictly from account IDs and training results in ascending UTC order (breaking ties by game ID), then remain **frozen** across all 10 test days. The 1-day gap on Jan 21 guards against missing game-end timestamps; no test results, platform ratings, or moves enter predictions.
- White scores `1` (win), `0.5` (draw), or `0` (loss). Both rating models add the log-odds of White's training mean score before applying the logistic map.
- Primary metric: **MSE of expected White points** (decisive accuracy uses a `0.5` threshold excluding draws; JSON outputs also log fractional cross-entropy, unadjusted scores, and coverage slices—not a three-way WDL distribution).

| Time control | White-mean MSE | Elo MSE | Glicko-1 MSE | Glicko-1 − Elo (paired 95% CI) | Decisive accuracy (Elo / Glicko-1) |
| --- | ---: | ---: | ---: | --- | --- |
| **5+0** | 0.24099 | 0.23560 | 0.23726 | +0.00166 [−0.00174, +0.00550] | 55.87% / 57.85% |
| **3+0** | 0.24114 | 0.23349 | 0.23047 | −0.00302 [−0.00483, −0.00115] | 58.79% / 61.33% |

Glicko-1 achieved lower MSE at 3+0; at 5+0 it classified more decisive games correctly while its MSE was slightly higher with an interval spanning zero. Intervals resample the 10 test dates 10,000 times (preserving within-date pairing and weighting by game count, conditional on training; players may recur across dates and clocks). Historical games evaluate forecasts only—the causal effect of reassigning opponents remains unobserved. [5-min JSON](lichess-5min.json) · [3-min JSON](lichess-3min.json)

## 2. Opponent pairing with known win probabilities

Across 64 independent worlds (96 players per world, fixed true strengths `N(1500, 200^2)`), 48 players arrive each round without replacement and play decisive Elo-logistic games (scale `400`, no waiting across rounds). All policies share identical arrivals, a 12-round random warm-up, and per-round pair outcomes across 60 measured rounds (`92,160` games per policy/condition), while each policy observes only its own players' histories.

We compare **Random** (arrival order), **Rating-adjacent** (sorted by fixed estimated rating), and **Recent-target** (adjusting desired opponent rating from each player's last 4 results following [Yuksel's fixed-pool rule](https://doi.org/10.1145/3651303), holding ratings fixed rather than reproducing the paper's separate estimator) under exact ratings (`SD = 0`) and noisy ratings (`SD = 150` Elo):

| Rating error SD | Policy | Mean \|true win prob − 50%\| (pp) | Appearances ending in a 4-game win/loss streak |
| ---: | --- | ---: | ---: |
| 0 | Random | 24.60 | 24.94% |
| 0 | Rating-adjacent | 2.80 | 12.97% |
| 0 | Recent-target | 13.81 | 7.73% |
| 150 | Random | 24.60 | 24.94% |
| 150 | Rating-adjacent | 17.32 | 20.15% |
| 150 | Recent-target | 16.71 | 10.48% |

Streak rates count appearances with ≥4 completed games (each qualifying 4-game window in a longer run counts):
- **Exact ratings:** Recent-target cut streaks by `5.24 pp` (95% paired *t* CI: `−5.56` to `−4.92`) at the cost of a `+11.01 pp` larger single-game balance gap (`10.91` to `11.12`).
- **Noisy ratings (`SD = 150`):** Recent-target reduced both streaks (`−9.67 pp`, CI `−10.12` to `−9.21`) and balance gap (`−0.61 pp`, CI `−0.80` to `−0.42`).

These outcomes depend on the simulated population, noise model, and win curve and include no observed player preference or retention data. [Simulation JSON](pairing.json)

## 3. Queue release under low and high arrival rates

We simulate 64 independent streams of 400 one-time entrants per arrival rate (exponential interarrivals rounded down to seconds, ratings `N(1500, 200^2)`, max wait `30 s`). Both policies see identical arrivals and ratings; at each arrival, threshold, or deadline, the oldest waiting player picks the closest eligible partner (same-second arrivals enter together; deadline matches count). **Fixed** caps rating gap at `50`; **Widening** expands the cap to `150` once the older entrant waits `12 s`.

| Arrival rate (s⁻¹) | Policy | Matched / total entrants | Served wait P90 (s) | Mean \|rating diff\| in matches |
| ---: | --- | ---: | ---: | ---: |
| 0.15 | Fixed | 15,246 / 25,600 (59.55%) | 22.50 | 24.69 |
| 0.15 | Widening | 21,856 / 25,600 (85.38%) | 19.36 | 64.22 |
| 1.00 | Fixed | 24,140 / 25,600 (94.30%) | 12.05 | 23.69 |
| 1.00 | Widening | 25,244 / 25,600 (98.61%) | 11.98 | 37.20 |

Wait P90 is computed among served entrants per world (a population that shifts with the policy) and averaged equally across worlds:
- **Low traffic (`0.15 / s`):** Widening boosted match rate by `+25.82 pp` (`25.20` to `26.44`) and lowered served wait P90 by `3.13 s` (`2.67` to `3.60`), while increasing rating gap by `+39.53` points (`38.72` to `40.34`).
- **High traffic (`1.00 / s`):** Match rate rose `+4.31 pp` (`4.08` to `4.54`), gap rose `+13.51` points (`13.01` to `14.01`), and wait P90 changed by `−0.07 s` (`−0.38` to `0.24`).

Match outcomes and repeat arrivals are outside this simulation. [Queue JSON](queue-release.json)

## 4. Next-day participation in the game archive

At the end of each UTC day, we predict whether an active account will start at least one standard-rated game the next calendar day (using only game dates and usernames across all clocks: `121,197` January-dated games, `217` unknown player slots dropped, `4,916` unique accounts observed).

- **Chronological split:** Train anchors Jan 7–19 (each with 6 prior archive days; labels stop Jan 20; `7,900` positives / `12,421` account-days / `2,961` accounts), Jan 21 embargoed, test anchors Jan 22–30 (labels through Jan 31; `5,751` positives / `9,117` account-days / `2,653` accounts).
- **Model:** Train-standardized L2 logistic regression (`C = 1`) on three features—`log1p(games_today)`, active days in prior 6 days, and `log1p(games_prior_6_days)`—compared against training prevalence.

| Forecast | Test Brier | Test log loss (nats) | Test ROC AUC |
| --- | ---: | ---: | ---: |
| Training prevalence | 0.23292 | 0.65859 | 0.500 |
| Recent-activity logistic regression | 0.18484 | 0.54810 | 0.770 |

The logistic model beat the constant baseline on all 9 test dates (mean paired Brier difference `−0.04808`, 95% date-bootstrap CI `−0.05211` to `−0.04367`; adding Jan 1–6 with zero-padded history yields `0.18688` vs. `0.23290`). Note that `1,514` test accounts also appeared during training, off-archive activity is unobserved, and estimating how a matchmaking change alters participation requires comparing across policies. [Participation JSON](participation.json)

## Reproduce all four experiments

From the repository root, install Shuach and `zstandard` (the Lichess script verifies the archive against its pinned publisher SHA-256 before reading):

```sh
python -m pip install -e . zstandard
curl -fL -o lichess_db_standard_rated_2013-01.pgn.zst https://database.lichess.org/standard/lichess_db_standard_rated_2013-01.pgn.zst
python benchmarks/duels/lichess.py lichess_db_standard_rated_2013-01.pgn.zst --clock 300+0 --output runs/duels/lichess-5min.json
python benchmarks/duels/lichess.py lichess_db_standard_rated_2013-01.pgn.zst --clock 180+0 --output runs/duels/lichess-3min.json
python benchmarks/duels/pairing.py --output runs/duels/pairing.json
python benchmarks/duels/queue_release.py --output runs/duels/queue-release.json
python benchmarks/duels/participation.py lichess_db_standard_rated_2013-01.pgn.zst --output runs/duels/participation.json
```

Reference environment: CPU, Python `3.11.3`, NumPy `2.4.6`, SciPy `1.17.1`, scikit-learn `1.8.0`, and zstandard `0.19.0`. Dates, defaults, and random seeds are fixed in the scripts; the Lichess archive is downloaded separately.
