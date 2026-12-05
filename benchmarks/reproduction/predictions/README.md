# Prediction and network reproduction experiments

The [record-level ledger](../../../docs/literature-reproduction.csv) specifies what each comparison establishes. The commands below run from the Shuach checkout. Each output contains the data source, scope, metrics, and differences from the published experiment. The code checks the supplied archives, byte ranges, or release identifiers before training.

| Input | Preparation |
| --- | --- |
| `OE` | Extract `2020_LoL_esports_match_data_from_OraclesElixir_20201016.csv` from the same-named RAR at revision `0472260782170f3ea0fd9566224f7d4f6665d313`. The GCN author script names the October 5 snapshot. This copy is dated October 16. [Archived 2020 CSV](https://github.com/ktsb3/league-of-legends-data-analysis-and-prediction-model/tree/0472260782170f3ea0fd9566224f7d4f6665d313) |
| `GCN` | Check out the GCN-WP model repository at `df9e4bde9b0d9f42f85bc8c4c8e0af024c64c0c5`. The driver exports the committed files to a temporary directory. It runs the author's TensorFlow v1 graph in TF 2.12 compatibility mode with NumPy 1.26.4, pandas 1.5.3 and SciPy 1.13.1. Use a separate environment for this combination. [Author code](https://github.com/ajbisberg/gcn/tree/df9e4bde9b0d9f42f85bc8c4c8e0af024c64c0c5) |
| `KIM` | Download the linked Research Square supplementary ZIP. The original model module is included. The separate Zenodo match-data deposit lists restricted access. [Supplement](https://assets-eu.researchsquare.com/files/rs-10625437/v1/5b325ed51961856276b6277f.zip) · [Data record](https://zenodo.org/records/21873669) |
| `PUBG` | Request HTTP range `0-4194303` of the single-file API URL below. Keep the returned ZIP prefix intact. It contains complete player rows for a subset of one data shard. The driver drops its final partially observed match. [Publisher's data statement](https://link.springer.com/article/10.1007/s11042-023-15796-x) · [Individual Kaggle file](https://api.kaggle.com/v1/datasets/download/skihikingkevin/pubg-match-deaths/aggregate%2Fagg_match_stats_0.csv) |
| `YASP_MATCH`, `YASP_PLAYERS` | Download `match.csv` and `players.csv` using the Kaggle single-file endpoints. Keep the two returned compressed files. These are 50,000 sampled ranked matches from November 2015. The autoencoder uses 512 players after testing eligibility at the original participation threshold. [Match file](https://api.kaggle.com/v1/datasets/download/devinanzelmo/dota-2-matches/match.csv) · [Player file](https://api.kaggle.com/v1/datasets/download/devinanzelmo/dota-2-matches/players.csv) · [Full source archive](https://blog.opendota.com/2015/12/20/datadump/) |
| `NICE_DATA`, `CHAMPIONS` | Download the original CSV of Harvard Dataverse file 3036290 and the Riot 6.22.1 champion dictionary. Alternatively, use a directory containing the 14 byte windows specified in `nice-ranges.json`. Each 1 MiB range is verified by hash and partial edge rows are omitted. The reported calendar joins match dates to published patch dates. Regional rollout dates and Riot role taxonomies have changed. [Dataverse original](https://dataverse.harvard.edu/api/access/datafile/3036290?format=original) · [Riot champion dictionary](https://ddragon.leagueoflegends.com/cdn/6.22.1/data/en_US/champion.json) · [Calendar index](https://www.justsad42.com/lolpatch/patches/) |

```sh
B=benchmarks/reproduction/predictions
python "$B/gcn_author.py" "$GCN" "$OE" --output "$B/gcn-author.json"
python "$B/proficiency_author.py" "$KIM" "$OE" --output "$B/proficiency-author.json"
python "$B/role_sides.py" "$OE" --output "$B/role-sides.json"
python "$B/oracle_minute.py" "$OE" --output "$B/oracle-minute.json"
python "$B/champ_dawn.py" "$OE" --output "$B/champ-dawn.json"
python "$B/kegc_kpl.py" "$KPL_BATTLES" "$KPL_PLAYERS" --output "$B/kegc-kpl.json"
python "$B/pubg_evidence.py" "$PUBG" --output "$B/pubg-evidence.json"
python "$B/yasp_teammates.py" "$YASP_MATCH" "$YASP_PLAYERS" --output "$B/yasp-teammates.json"
python "$B/nice_corpus.py" "$NICE_DATA" "$CHAMPIONS" --output nice.json
python "$B/rps_counter.py" --output "$B/rps-counter.json"
python "$B/selfaid_table.py" --output "$B/selfaid-table.json"
```

The RPS tabular PairWin result follows the published game generator, five held-out folds, and three-category decision thresholds. The neural counter-table result also reaches 100% on RPS, while its scalar neural baseline varies across folds. The SelfAid experiment holds the initial ring full, totals monitor and reconfiguration messages for 1,000 rounds, and reports each of the 35 source table entries alongside the simulation mean. The authors did not release a simulator in the sources examined here. [RPS paper, Tables 1 and 5](https://openreview.net/forum?id=2D36otXvBE) · [SelfAid, Table 2](https://link.springer.com/article/10.1007/s12083-019-00725-3)

The full NICE run scans all 1,187,312 player IDs, then draws 512 of the 18,658 eligible players with seed 71. The classifier uses same-match performance fields. Its outcome is retrospective. The full source SHA-256 is in [nice-corpus.json](nice-corpus.json). The separate [time-window run](nice-sampled.json) can be verified with 14 MiB of source data.

The Oracle's Elixir calibration run uses two separate dated gold/experience snapshots and blue/red champion indicators. The 289 inputs use information available at the selected game clock. Three seeds compare the original hidden-layer widths, learning rate and epoch count under cross-entropy and data-uncertainty training. The paper used 295 inputs in top-ranked ladder games. Oracle's Elixir omits clock-specific kill counts in this release. [Original experiment](https://ieee-cog.org/2020/papers/paper_221.pdf) · [Professional match results](oracle-minute.json)

The [access record](access.json) reports the publication, repository and data endpoints examined on 2026-12-06.

CHAMP uses Oracle's Elixir roles and pre-day player histories from regular-season, playoff and interregional fixtures. Final team gold is observed only for the training objective. The published NED formula assigns four blue wins negative weights in this training split. DAWN with that formula reaches 0.6071 test RMSE, compared with 0.4958 under ordinary cross-entropy. Four further runs remove DAKE or omit the domain context from one encoder. [Equations 3–11](https://arxiv.org/html/2609.04870v1) · [Results](champ-dawn.json)

For KEGC, set `KPL_BATTLES` and `KPL_PLAYERS` to the archive's `data/battles.jsonl` and `data/players.jsonl`. Fire-Phoenixs collected both files from Tencent's public KPL competition interface. [Pinned archive and its noncommercial terms](https://github.com/Fire-Phoenixs/kpl-bp-dataset/tree/afc9ac64d38ef46125eea9866896de202fc44c8e)

The training script reads the published [hero relationship snapshot](hok-graph.json). It contains 234 directed partner recommendations and 463 directed counter edges, extracted from the official guide's ally, counter, and countered-by sections. To refresh from live pages, run `python hok_relations.py CACHE --date YYYY-MM-DD --output graph.json` and pass `--graph graph.json` to the training script. The December 2026 snapshot postdates these fixtures. The full model reaches 0.5849 outcome AUC on 1,000 held-out games. Removing the developer graph gives 0.5941 and removing player history gives 0.4765. The economic-balance AUC under joint training is 0.5073. The authors' private graph and original balance label remain unavailable. [Developer guide example](https://pvp.qq.com/web201605/herodetail/106.shtml) · [KEGC article preview](https://www.sciencedirect.com/science/article/pii/S0306457324003698) · [Results](kegc-kpl.json)
