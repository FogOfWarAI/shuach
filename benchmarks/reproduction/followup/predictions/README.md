# Prediction, ranking and service experiments

Run the commands from the repository root with Shuach installed in editable mode. The scripts record source hashes, cohort sizes, endpoints and held-out metrics. Use the pinned inputs and dependencies described in the [earlier experiment instructions](../../predictions/README.md) for `OE`, `GCN`, `KIM`, `KPL_BATTLES`, `KPL_PLAYERS`, `NICE_DATA`, `CHAMPIONS`, `YASP_MATCH` and `YASP_PLAYERS`. Keep the downloaded source datasets outside Git.

| Additional input | Acquisition |
| --- | --- |
| `PUBG` | Extract the entire `agg_match_stats_0.csv` from the individual [Kaggle download](https://api.kaggle.com/v1/datasets/download/skihikingkevin/pubg-match-deaths/aggregate%2Fagg_match_stats_0.csv). The extracted file is 2,164,643,468 bytes. Install DuckDB 1.4.3, CatBoost, XGBoost and LightGBM for the squad models. |
| `RANKED` | Use a directory containing all seven `challengers-endpoints-*.json` and seven `challengers-timelines-*.csv` files from [the fixed Challenger sample](https://github.com/szhan/game-on/tree/fe9c411a296a29c76c580d1a5a138fb30bc82dae/example_data). The endpoint files contain a numeric ID, a tab, and one JSON object per line. Each ranked result includes the SHA-256 of all fourteen files. |
| `MASTERY` | Use [na_dataset.csv from the independent NA study](https://raw.githubusercontent.com/reneleogp/ML-Prediction-LoL/13f7dbe0da8569f9947c722a1082600c2aa7a6a6/na_dataset.csv). This third-party 2022 sample has the paper's 44 mastery/win-rate inputs. The collector queried season-wide values after match retrieval, so retrospective win rates can include the labelled match and later results. |
| `CLASS_POST` | To regenerate the historical mapping, save [the June 2016 archive of Riot's champion subclass list](https://www.surrenderat20.net/2016/06/red-post-collection-nidalee-bundle.html?m=0). The primary subclass determines the broad class. Mega Gnar uses Gnar's base-form category. Kled and Ivern were released later and enter as fighter and controller. All seven aggregate counts match the paper. |
| `SCRATCH` | Choose an empty local directory with room for DuckDB temporary files and GCN per-cell checkpoints. Set `OUT` to an existing local output directory. |

```sh
B=benchmarks/reproduction/followup/predictions
python "$B/full_graph_models.py" champ "$OUT/champ-full.json" "$OE"
python "$B/full_graph_models.py" kegc "$OUT/kegc-full.json" "$KPL_BATTLES" "$KPL_PLAYERS"
python "$B/full_proficiency.py" "$KIM" "$OE" --device cuda --epochs 19 --output "$OUT/proficiency-warmup.json"
python "$B/gcn_sweep.py" "$GCN" "$OE" "$SCRATCH/gcn-cells" "$OUT/gcn-grid.json"
python "$B/team_effects.py" "$OE" "$OUT/team-effects.json"
python "$B/multi_squad_rating.py" "$PUBG" "$OUT/multi-squad-rating.json"
python "$B/pubg_shard.py" "$PUBG" "$SCRATCH/pubg" "$OUT/pubg-shard.json"
python "$B/pubg_shard.py" "$PUBG" "$SCRATCH/pubg" "$OUT/pubg-full-boosting.json" --full-boosting
python "$B/mastery_ranked.py" "$MASTERY" "$OUT/mastery-ranked.json"
python "$B/ranked_timelines.py" quickskill "$RANKED" "$OUT/ranked-quickskill.json"
python "$B/ranked_timelines.py" roles "$RANKED" "$OUT/ranked-roles.json"
python "$B/ranked_timelines.py" calibration "$RANKED" "$OUT/ranked-calibration.json"
python "$B/riot_classes.py" "$CLASS_POST" "$CHAMPIONS" "$OUT/riot-classes-2016.json"
python "$B/nice_schema.py" "$NICE_DATA" "$OUT/nice-schema.json"
python "$B/nice_population.py" "$NICE_DATA" "$CHAMPIONS" "$OUT/nice-riot7.json" --device cuda --classes "$B/riot-classes-2016.json"
python "$B/nice_population.py" "$NICE_DATA" "$CHAMPIONS" "$OUT/nice-paper-inputs.json" --device cuda --classes "$B/riot-classes-2016.json" --paper-inputs
python "$B/nice_population.py" "$NICE_DATA" "$CHAMPIONS" "$OUT/nice-population.json" --device cuda
python "$B/teammate_ranking.py" "$YASP_MATCH" "$YASP_PLAYERS" "$OUT/teammate-ranking.json"
python "$B/selfaid_load.py" "$OUT/selfaid-load.json"
python "$B/source_checks.py" "$OUT/source-checks.json"
```

**Model comparisons.** The GCN grid uses the author's one-layer model and activates the second graph convolution present as commented code in their release. Validation takes place on LCK. All 144 LCS test scores are available for inspection. The selected model depends only on LCK accuracy and loss. Both the random graph initialization and the schedule use the same seed as the released script. The Oracle's Elixir file is dated October 16, eleven days after the filename in the author's script. Searches for that exact filename in GitHub code and commits returned zero results; the author's public repository named `data` is a FiveThirtyEight fork. [Author code](https://github.com/ajbisberg/gcn) · [Data fork](https://github.com/ajbisberg/data)

Kim's larger run fixes 19 epochs in advance and evaluates the entire held-out period after each. It ends at update 5,206 with AUC 0.6207 and log loss 1.1540. Its loss rises later in training. The earlier two-epoch run is retained separately. Both runs use the authors' model, schedule and side-swap function, a BF16-capable GPU and a batch size of 12. The original 900,000-update training corpus is a restricted deposit. [Data record](https://zenodo.org/records/21873669)

The Challenger replay joins game creation time, champion IDs, stable within-region player IDs, blue/red sides and role/lane tags to consecutive observed one-minute frames. It uses only complete, qualifying ranked games of at least 15 minutes. The available 2,064 games support a 270-input calibration classifier. The temporal skill regressors have 375/45/148 subjects, with no player shared across geographical splits. The spatial verification applies a documented local rule. No game has all ten players with ten prior observed ranked games, so the strict role sample size is explicitly zero. [Original role study](https://doi.org/10.1007/978-3-319-15168-7_25) · [Ranked replay source](https://github.com/szhan/game-on/tree/fe9c411a296a29c76c580d1a5a138fb30bc82dae)

DataCite's exact-title queries for QuickSkill and the FDG champion-experience paper resolved to their arXiv preprints. Public GitHub code searches on their arXiv IDs returned zero results. The first FDG author's public League of Legends project is a student player-directory application created in 2018. Her publication page links the paper; the independent 4,552-match NA deposit above supplies all 44 required measurements. QuickSkill's paper describes the non-disclosure agreement covering the commercial game. [QuickSkill full text](https://arxiv.org/abs/2208.07704) · [FDG author publication page](https://zyrcant.github.io/publication/do-using-2021/) · [Author directory project](https://github.com/zyrcant/LOLUTD-Player-Directory)

### Paper PIE

Yan et al. use an embedding table, scaled dot-product set attention and row-wise scalar readout for individual competition (Eqs. 1–4). For teams, two within-roster encoders estimate individual ratings and sigmoid weights. Their unnormalized dot product is the team logit (Eqs. 5–7). The positive derivative in Eq. 8 holds for the individual rating with the weight fixed. Both encoders can change when an embedding changes. We use one single-head block with post-residual layer normalization, a ReLU feed-forward width of twice the embedding dimension, and no dropout or positional features. These architectural settings and seeds 0–4 are local choices. [Paper](https://doi.org/10.1109/CoG64752.2025.11114238) · [Implementation](../../../../src/gamematch/models/pie.py)

From this directory, with Shuach's neural extra installed, pass the public Microsoft Halo 2 XML files and the Oracle’s Elixir 2020 snapshot to the scripts. All test fixtures are shared by the models compared within each run. Input hashes and per-seed metrics are in the JSON files. [Halo 2 downloads](https://github.com/dotnet/mbmlbook/tree/main/src/3.%20Meeting%20Your%20Match/Data)

```sh
python pie_paper.py Halo2-LargeTeam.objml pie-paper.json
python pie_halo.py Halo2-SmallTeam.objml Halo2-FreeForAll.objml pie-halo.json --workers 4
python pie_drafts.py 2020_LoL_esports_match_data_from_OraclesElixir_20201016.csv pie-drafts.json
```

- **Table II, Go.** Draw 900 outcomes per seed from the three published empirical pair probabilities. All five PIE runs recover the cycle. The mean off-diagonal Frobenius error is 0.148 for PIE and 0.052 for raw outcome frequencies (rounded). The paper reports 0.04 for PIE. Individual sampled games and published random seeds are unavailable. [Matrices and errors](pie-paper.json)
- **Figure 3, Halo 2 LargeTeam.** All 972 matches and 2,486 players match Table I. Summed scores yield 149 draws; maximum scores yield 281. At 80% training, use five random train/validation/test splits of 777/97/98. Select the embedding dimension from 2/4/8/16 and the local SGD rate from 0.01/0.05 on validation loss. Test mean loss for PIE versus the Shuach log-mean-exp control is 0.6838 versus 0.6899 on Sum and 0.6881 versus 0.6900 on Max. Both models assign half the target mass to each team in a draw. NDCG@1 shares tied-prediction credit, tau excludes undefined within-match correlations, and information gain is exponentiated after averaging. [Per-seed results](pie-paper.json)
- **Figures 2–3, Halo 2 SmallTeam and FreeForAll.** For the 80% training point, use all 25,557 SmallTeam matches (sum and max outcomes) and all 57,772 FreeForAll matches (winner and pairwise score supervision), with five random splits per task. Use fixed dimension 8 and SGD rate 0.01. The SmallTeam release contains 4,960 distinct players; Table I reports 4,992. Training on score pairs takes one mean gradient per fixture; testing uses the full player set. The original seeds, full training-fraction curves, Figure 4 intervals, complete baseline suite and exact CS:GO cohort have not been verified. [Seed-level results](pie-halo.json)
- **Shuach chronological transfer, League of Legends.** Replay the 2020 professional drafts and commit each day's updates after scoring all its games. Select the paper model's learning rate on June, then score 2,479 fixtures from July onward. The five-seed mean loss is 0.6939 for PIE; the existing log-mean-exp model has loss 0.6684 on those same games. Here a single mean gradient per day is a transfer-protocol choice. [Direct comparison](pie-drafts.json) · [Earlier controls](team-effects.json)

The PUBG multi-team replay scores the actual winning squad among all entrants before updating player ratings. In 1,394 held-out matches with 4–50 teams, uniform and monotone forecasts obtain winner log loss 3.47819 and 3.47789. For the separate DeepSkill placement endpoint, three boosting models train on all 2,637,076 eligible training squads and test on 622,713 later squads. CatBoost has mean absolute error 0.08464. [Winner forecasts](multi-squad-rating.json) · [Full training cohort](pubg-full-boosting.json)

**NICE and SelfAid.** The primary NICE run uses the seven historical classes and the available predictors listed in the paper. No model has side or same-game winner as an input. Six- and seven-class sensitivity runs also include side, plus winner for the five non-win targets. Each target-specific network excludes the outcome under prediction and removes constituent kills/deaths/assists whenever KDA is predicted. The last observed appearance for each player is censored in session-end classification. [NICE data](https://doi.org/10.7910/DVN/B0GRWX)

The Dataverse source has no column headers. The full-file check identifies zero-based fields 0, 1, 2, 7 and 11 as player, match, timestamp, side and result. Timestamps agree within each match and stay within 5 milliseconds of the independent epoch field. On all 873,108 side observations, summed kills in column 18 were at most the opposing deaths in column 9. Column 8 satisfies the bound on assists from other teammates' kills on 4,330,991 of 4,330,992 player rows. Column 10 ranges from 1 to 18, consistent with final champion level. One side has mixed winner flags; its sole player eligible for NICE agrees with the side majority. The six outcome comparisons all use the corrected field mapping. [Schema counts](nice-schema.json) · [Source lab](https://www.emilio.ferrara.name/datasets/team-online-games/)

The SelfAid simulation recovers eight workload schedules and three quality metrics from the companion experiment. It pairs arrival and routing draws across failure conditions. In the high-load condition, failures increase unanswered requests by 38.375 on average. Of those, 37.75 were routed to nodes that had stopped; 0.625 were additional requests received but left unanswered. The latter quantity enters the service-node response-fault metric. [SelfAid companion experiment](https://www.researchgate.net/publication/327297039) · [Paired simulator results](selfaid-load.json)
