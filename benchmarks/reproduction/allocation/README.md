# Allocation reproduction experiments

The [record-level ledger](../../../docs/literature-reproduction.csv) identifies the table, figure, simulator or source component tested in each of these 23 studies. The JSON files retain fold-, policy- or figure-level measurements and published reference values where available.

## Run from a repository checkout

Use Python 3.11. A virtual environment with the project installed supplies NumPy, SciPy, pandas and the matching modules. The neural releases were tested with CPU PyTorch 2.4.1. The chess reader uses pyreadr 0.5.9. The authors' upstream RL environments import Gym and OR-Tools.

```bash
python -m pip install -e ".[neural]"
python -m pip install pyreadr==0.5.9 gym==0.26.2 ortools==9.10.4067
cd benchmarks/reproduction/allocation
python cinder.py cinder.json
python mean_field.py mean-field.json
python queue_figures.py queue-figures.json
python published_tables.py published-tables.json
python theory_checks.py theory-checks.json
python latency_walk.py latency-walk.json
```

The remaining scripts read external author releases. Clone or extract each linked revision before running the corresponding command. Replace the paths in angle brackets with local checkouts. Run a single script at a time if temporary disk space or RAM is limited. Chess expands the R tables into a temporary SQLite database. On Windows, `TMP` and `TEMP` select its location. Data checksums are recorded in the resulting files.

| Record | Input | Command from this directory |
| --- | --- | --- |
| 15 | [Matchmaking case study](https://github.com/leixiao32229/Matchmaking/tree/e25ddb7b6d77446c98baa4d3eaa88f6787487654) | `python chess_case.py <Matchmaking> chess-case.json` |
| 15 | Same release, original `Case_Study.R`, R 4.3.2 and RSQLite 2.3.9 | `python chess_author.py <Matchmaking> chess-author.json --rscript <Rscript> --work-dir <scratch-directory>` |
| 15 | Same release, Figure 2 with SciPy HiGHS | `python chess_policy_lp.py <Matchmaking> --full --workers 4 --scratch <figure-2-cache> --output chess-policy-lp.json` |
| 15 | Same release, Table 4 with SciPy HiGHS | `python chess_policy_table4.py <Matchmaking> --workers 4 --output chess_policy_table4.json` |
| 15 | Same release, verify saved Table 4 dual certificates and re-execute the eight author baselines | `python chess_policy_table4.py <Matchmaking> --verify-only --output chess_policy_table4.json` |
| 59 | [EnMatch source and labeled datasets](https://github.com/anonymouss2023/EnMatch/tree/347a27d2f02fd12835a514269330e2e548c623b1) | `python released_pools.py enmatch <EnMatch> enmatch.json` |
| 59 | Same upstream source, PPO trainer and 18-player release | `python enmatch_training.py <EnMatch> enmatch-training.json` |
| 129 | [GloMatch simulator and weights](https://github.com/fuxiAIlab/GloMatch/tree/2f18cc50ce507c3ca2a2b7da40dd8f09ddc6d3b8) | `python released_pools.py glomatch <GloMatch> glomatch.json` |
| 157 | [OptMatch author tables](https://github.com/fuxiAIlab/OptMatch/tree/e984e40f0e54e756259e5e90986980040127f5c8/docs/data_analysis/lol) and [LoL match history](https://drive.google.com/file/d/1Ff7czpeDpX-sIgIiWNpRgpNYlelo7SQu/view) | `python optmatch_data.py <data.csv> <OptMatch>/docs/data_analysis/lol/README.md optmatch.json` |
| 168 | [Contemporaneous GIMME simulator and chart arrays](https://github.com/SamGomes/GIMME/tree/41fa47df3959baddc4684e1e391b7f08bb0e31ca) | `python gimme.py <GIMME> gimme.json --sweep` |

GIMME requires a C++14 compiler. Use the default `c++` on Unix. Windows users can pass `--zig <path-to-zig.exe>` (tested with Zig 0.13.0) or `--vcvars <path-to-vcvarsall.bat>` with an installed Visual C++ SDK. The runner changes the demo's 1 run and 20 iterations to the paper's 100 runs and 50 iterations, passes the comparison arm on the command line, and fixes the wall-clock seed. All nine configurations preserve the original agent and simulator code. The mean absolute difference from the stored chart across 50 steps is 0.0012–0.0071 for ability. Preference-distance curves differ by 0.214–0.301 across the nine arms. Both measured and released series are included.

## What the numerical checks measure

The chess R runner stages the two source files, creates the `data` directory expected by the authors, enables the SQLite extension used by their `STDEV` query, and records model estimates after the original script completes. Use an existing scratch directory on a volume with room for several large SQLite tables. The independent streaming Python analysis checks four author-supplied initial states and the descriptive statistics in [Lei's Columbia thesis, chapter 2](https://ace.riss.kr/ddodservice/download/ddodView?p_division=riss&p_charge_yn=N&p_no=16618865&p_fulltext_kind=002&did=). All 442 published initial-state cells and the rounded Table 1 summaries agree. The released R code used 3,706,973 training rows and 1,588,703 test rows. Its nine negative log likelihoods cover Table 3 and Table EC.1 column 1. The null model gave 143,202.9, compared with 144,424.4 in the earlier thesis. The journal table was unavailable for a separate numerical comparison. The R process reported locale fallback on this Windows host. Running the released `Figure2_table.py` with Gurobi 12.0.3 encountered an expired license. With Gurobi 13.0.2 the first model reached `optimize()` and exceeded the bundled license's size limit at the original 1,000-period horizon.

EnMatch's original PPO update ran for 80 epochs using 12 match steps, batch size 32 and the author's released 18-player instances. The resulting policy parameter change had L2 norm 1.32416. For this offline training check the wrapper stops after one update, uses four CPU threads, disables the automatic differentiation anomaly debugger and supplies compatibility for Python's set sampling and older NumPy scalar aliases. Full training in the original script runs to three million match steps.

Figure 2 can also be solved using the released equations with SciPy HiGHS. Both 1,000-period models ran for all 25 skill compositions and all 26 or 42 bot rates, totalling 1,700 optimizations. All 50 optimum bot rates and all 50 rates equivalent to same-skill matching agreed with the release. The largest absolute objective difference at the published rates was 0.00000111. [Figure 2 results](chess-policy-lp.json)

Table 4 uses the released starting population of 55,001, 13 skill ranks and four loss-streak models. Relative to same-skill matching, random matching reduced cumulative engagement by 2.07% to 5.79%. For the four models the independent calculation matched the original random and same-skill scripts to within 0.0000000061. The paper's code sums periods 1–999 for the same-skill reference and 1–1000 for its random, myopic and dual-heuristic policies. The JSON records these conventions, both myopic tie-breaks, the raw heuristic and the author's capped statistic wherever the full-horizon optimum converged. [Table 4 results](chess_policy_table4.json)

The full-horizon primal solutions for streak limits one and two improved on same-skill matching by 4.20093% and 5.86306%. Independent feasible dual certificates bound the corresponding gains for all four limits by 4.21731%, 5.88746%, 6.07634% and 5.82120%. The certificate records the time knots and prices and verifies each admissible pair inequality using decimal arithmetic. The two largest primal programs contain 1,376,622 and 2,142,855 flow variables. Their solver stopping conditions are recorded per model in the results.

Both large programs reached the 420-second limit. A second run used `--barrier-only --full-seconds 100` to match the paper's barrier tolerance and disable crossover. It also reached its time limit. These two attempts are recorded separately in the JSON.

- **Cinder (#8).** The paper specifies a 140-million-pair experiment and the bucket score. Two alternative skill generators each use the full draw count. Their different modes show how strongly the unpublished sampling choice affects the comparison.
- **Mean field (#34).** The particle equations, population sizes, horizon and Gaussian innovations follow section 4.1. The record includes individual-seed errors and compares their log–log scaling with Figure 3. Figure 5 uses the common section 4.1 defaults for values omitted in its caption.
- **Queue rules (#134).** The normalization counts individuals, including both members of arriving duos. The central FIFO, LIFO, isolated queues and flexible-zone policies are evaluated against the original formulas. In the separate queue, the minimum of printed Eq. 7 is 0.48913. Direct tagged-player waiting-time moments give a minimum of 0.52786. The zone waiting-time ratio agrees with Eq. 23 to floating-point precision.
- **Published tables.** The calculation for #108 uses actual participant-level book scores. The calculations for #57, 66, 179, 183, 196 and 220 use the printed inputs or aggregate estimates. These permit specific rule and arithmetic checks; the ledger identifies the missing observations needed to train or validate the full intervention.
- **Theorem examples (#48, 101, 204).** Enumeration, finite-state stationary probabilities and exhaustive small instances check the proposed rules against separate exact calculations. The sizes, draw budgets and free parameter choices are recorded in the JSON and scripts.
- **Asynchronous reassignment (#178).** Eqs. 9 and 11 and the per-user wakeup rule in Algorithm 3 give different stationary distributions on exact finite examples with positive beta. For three groups at beta 1, the expected worst diameters are 3.75335, 3.16337 and 5.75392. A sample of 30,000 per-user wakeups yielded 5.74997 after burn-in. The six-player coordinates and eligibility are included. Replaying the paper's geographic experiment still requires its 689-node input.
