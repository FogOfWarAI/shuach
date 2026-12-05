# Rating reproduction experiments

The [record ledger](../../../docs/literature-reproduction.csv) identifies each publication, the experiment performed and the remaining differences. Inputs are local paths. Run the commands below from this directory after installing Shuach. A JSON result contains the measurements, sample sizes and, where input files were used, their checksums. Store downloaded inputs and compiled programs outside the tracked tree.

## Bayesian and historical ratings

| Record | Inputs and command | Experiment |
| --- | --- | --- |
| 47 | Check out [abile a10fb8c](https://github.com/SamDuffield/abile/tree/a10fb8c328fdb088fdbafd3f82bb537d89d67bb6) and its [chess input](https://raw.githubusercontent.com/huffyhenry/forecasting-candidates/master/data/games.csv). Run `python state_chess.py ABILE games.csv --output state-chess.json` with JAX 0.4.30 and ghq 0.0.5. | Five original online filters with 1,994 train and 1,714 test matches. The author loader reads the cached CSV and preserves its date ordering. |
| 63 | Use the six data files in the [authors' match_lists folder](https://github.com/maxjerdee/pairwise-ranking). Run `python luck_depth.py MATCH_LISTS --output luck-depth.json`. | Posterior depth versus Table I for six animal competition networks. The release's monkey count differs and a self-match supplies constant likelihood. |
| 159, 189, 216 | Download the four Halo 2 objml files from [Microsoft](https://github.com/dotnet/mbmlbook/tree/main/src/3.%20Meeting%20Your%20Match/Data) and build the executable from [Weng and Lin's rank 1.03 release](https://www.csie.ntu.edu.tw/~cjlin/papers/online_ranking/rank-1.03.zip). Run the three Halo commands below. | Weng–Lin's five original options on four modes. H-ZGL uses 90 randomized train/test splits with variable team size. TrueSkill 2 uses the published Halo 5 scale for online prediction on Halo 2 Slayer. The raw releases differ from the papers in game count or title. |
| 219 | Download [KGS 2007](https://dl.u-go.net/gamerecords/KGS-2007-19-11644-.zip) and [Coulom's C++ reference](https://github.com/Remi-Coulom/WHR). Build as shown below, then run `python kgs.py KGS.zip --reference ./whr-reference --output kgs.json`. | Fit the January–October non-handicap games using 60 Elo² per day and one prior win/loss, then forecast the final two months. Uses fixed handicap/komi, 100 author Newton sweeps and a neutral control. |
| 221 | Fetch the [Morphy PGN](https://www.pgnmentor.com/players/Morphy.zip) and run `python history_chess.py Morphy.zip --output history-chess.json` with trueskillthroughtime 1.1.0. Download the linked ChessAnalysis.cs from the [Microsoft tutorial](https://dotnet.github.io/infer/userguide/Chess%20Analysis.html), then run `python ms_chess.py ChessAnalysis.cs --scratch SCRATCH --dotnet dotnet --output ms-chess.json` with .NET 8. | Annual states on 197 historical games. The unmodified Infer.NET tutorial generates 1,000 games for ten players over ten years and compares estimated player skills and draw margins to generated truth. The paper's ChessBase cohort and evidence optimization differ from the released tutorial. |
| 224 | `python glickman.py --opponents 4 10 20 50 --repetitions 500 --output glickman.json` | Table 1 simulation. The published mean 50% interval coverage values are 0.4976, 0.4959, 0.4919 and 0.4873. The mean 95% values are 0.9480, 0.9467, 0.9452 and 0.9413 in the same order. |

```sh
python halo.py ./rank Halo2-*.objml --output halo.json
python hypernode.py Halo2-SmallTeam.objml --output hypernode.json
python halo_skill2.py Halo2-SmallTeam.objml --output halo-skill2.json
g++ -O2 -I "$WHR_SRC" whr_reference.cpp "$WHR_SRC/CWHR.cpp" "$WHR_SRC/CGameCollection.cpp" \
    "$WHR_SRC/clktimer.cpp" "$WHR_SRC/chtime.cpp" "$WHR_SRC/userflag.cpp" -o whr-reference
```

## Matchmaking, progression and telemetry

| Record | Data and command | Scope |
| --- | --- | --- |
| 2 | Use the [DD-Elo release](https://github.com/Aquila-zhou1/DD-Elo) and A95Taha section 1 CSV from the [author's dataset](https://huggingface.co/datasets/tyzhou-cs/DD-Elo-Data). Run `python ddelo.py CHECKOUT SECTION.csv --player A95Taha --output ddelo.json`. | Replay the released discrete drift, confidence, decay and rating update against ordinary Elo. Shuach's smooth variant uses a different drift function. |
| 14 | Compile [Hidden Elo](https://github.com/UnoriginalOrigi/mm_elo_HE) with OpenFHE 1.6.1. Run `OMP_NUM_THREADS=6 ./matchmake 25 > hidden.log`, then `python hidden_accuracy.py SOURCE.zip hidden.log --output hidden-accuracy.json`. | Twenty-five consecutive default 128-bit CKKS updates, bootstrap setup and key generation. The executable uses hardware randomness. The paper's accuracy experiment uses 10,000 updates. |
| 21 | `python gaussian_matching.py --output gaussian-matching.json`. See the [initial manuscript](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5377483) and its [revision](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5603240). | Check the revised scalar matched-scale transition with 100,000 Gaussian draws using common random numbers and two control gains. |
| 22 | Download the cited [Rummy simulator](https://github.com/purushottam-saha/Rummy). Run `python rummy_games.py RUMMY --repetitions 10 --output rummy-games.json` and `python rummy_calibration.py --output rummy-calibration.json`. | Six released strategies, both seating orders and hand-score correction using the starting MinScore. The rating paper sampled 4,500 games per ordered pair. |
| 24 | Use the [NBA game table v227](https://api.kaggle.com/v1/datasets/download/wyattowalsh/basketball/csv%2Fgame.csv?datasetVersionNumber=227). Run `python nba_margin.py game.zip --output nba-margin.json`. | Chronological 70/20/10 split through March 2023. Home/away signs calibrate the margin curve, the middle split selects hyperparameters, and the final split measures accuracy and Brier score. |
| 31 | Use [Glicko2-FFA](https://github.com/ImMilovich/Glicko2-FFA/tree/74a9a266ae41317777c804dedad4525477e1189a) and [sublee/glicko2](https://github.com/sublee/glicko2). Run `python ffa_reference.py "Glicko2 FFA Multi Sims.py" glicko2.py --output ffa-reference.json`. | The opening strong/weak fixture and all four updates. The notebook's quadrature underflows at initialization. The wrapper integrates the same probability in standardized coordinates. The released volatility and KPI distributions differ from the paper. |
| 77 | `python yuksel_figure.py --repetitions 50 --output yuksel-figure.json` | Figure 1(b) with a fixed new player and uniform known opponents. Yuksel, Elo, Glicko and TrueSkill see the same 1,000 fixtures per seed. The [supplement](https://www.cemyuksel.com/research/matchmaking/i3d2024-matchmaking-supplemental.pdf) adds three settings, Elo K=40, Glicko drift 6 and TrueSkill drift 0. The output records the conversion to the Elo scale, assumed draw probability and zero opponent uncertainty. |
| 95, 126, 133 | Fetch bytes 0–4194303 of the [original PUBG aggregate shard](https://api.kaggle.com/v1/datasets/download/skihikingkevin/pubg-match-deaths/aggregate%2Fagg_match_stats_0.csv). Run `python pubg.py PREFIX --output pubg.json`. | Chronological solo and duo matches, excluding the final cross-boundary game. Learn duo weights on earlier fixtures, derive player profiles using only prior observations and evaluate placement with tie-averaged NDCG. |
| 106 | Download 2003–2006 ATP CSVs from the [historical dataset mirror](https://github.com/stakah/tennis_atp). Run `python graph_atp.py atp_matches_2003.csv atp_matches_2004.csv atp_matches_2005.csv atp_matches_2006.csv --output graph-atp.json` with gensim 4.4.0. | The first window from Table I with five embedding fits and a rolling Elo comparator. The publication does not identify the data snapshot. |
| 112 | `python maxin.py MAXIN_CHECKOUT --output maxin.json` with the [author implementation](https://github.com/yanxue7/MaxIn-Elo). | Original MaxIn-Elo and uniform random sampling, two released payoff matrices, five seeds and 2,000 rounds. Uses one parameter-grid point. The wrapper adapts a renamed sklearn flag and the Python timing API. |

## Counters and ordinal decompositions

Record 37 uses the [Zenodo splits](https://zenodo.org/records/13383407) and the [author training code](https://github.com/DSobscure/cgi_drl_platform/tree/elo_rcc). Extract the four games' five train/test splits into one folder. Every training row is visited with a random orientation once per epoch. Test accuracy uses the empirical pair relation, including the authors' 0.499 to 0.501 tie interval. Small-K Elo sees the same ordering. The Numba implementation uses the original category/residual updates. The Hearthstone reader encodes deck IDs in chunks to fit millions of rows into memory.

```sh
python elo_rcc.py FOLDS --output elo-rcc.json
python counter_folds.py CHECKOUT FOLDS rps --capacity 81 --output counter-rps-81.json
python counter_folds.py CHECKOUT FOLDS combination --capacity 3 --output counter-combination-3.json
python counter_folds.py CHECKOUT FOLDS aoe --capacity 9 --output counter-aoe-9.json
python hearthstone.py FOLDS --capacity 3 --epochs 100 --folds 1 --output counter-hearthstone-3-fold1.json
python counter_summary.py . --output counter-grid.json
```

Repeat the Hearthstone command for folds 2 to 5, using a distinct output file for each. The grid reports the 100-epoch five-fold cells separately from one-epoch runs and retains the source filenames for each cell.

Record 72 uses the 21-strategy 5,3-Blotto matrix released with [MaxIn-Elo](https://github.com/yanxue7/MaxIn-Elo) and the [baseline solvers](https://github.com/QB3/discrating) cited by the paper. Both orientations of a held-out pair are removed. Sign accuracy excludes zero payoffs. The cyclic model learns three odd basis maps and selects a basis with a nearest-training-magnitude rule. The authors' exact selector and random splits are unknown.

```sh
python ordinal_game.py "5,3-Blotto.npy" --epochs 2000 --seeds 1 2 3 --output ordinal-blotto.json
python ordinal_game.py "5,3-Blotto.npy" --epochs 60000 --seeds 1 --output ordinal-blotto-60k-1.json
python ordinal_controls.py DISCRATING "5,3-Blotto.npy" --output ordinal-controls.json
```

Repeat the 60,000-step run using seeds 2 and 3 with separately named outputs. The baseline result uses all three matching splits.
