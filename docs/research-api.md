# Research API reference

These model descriptions and examples use the [reproduction revision](https://github.com/FogOfWarAI/shuach/tree/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b).

Use this reference when building a new data adapter, modifying a neural architecture, comparing saved prediction archives, or customizing validation search. If you are looking for your first runnable walkthrough, start with the [Python API guide](api.md).

**Shape conventions:** `B` = batch size, `P` = players per side, `T` = history steps, `V` = vocabulary size.

| Task | Jump to |
| --- | --- |
| Prepare hero rosters or build time-ordered player histories | [Static records](#static-records-gamematchdataheroes) · [Team events and history](#team-events-and-history) |
| Build a neural model and inspect its input/output contract | [Outcome and sequence models](#outcome-and-sequence-models) |
| Compute metrics, bootstrap intervals, or run reports | [Evaluation](#evaluation) · [Experiment runners](#experiment-runners) |
| Fit, reload, or score candidates during model selection | [Hyperparameter search](#exploratory-hyperparameter-search) |

## Public files: `gamematch.data.acquisition`

- **`REGISTRY`**: metadata registry for all seven supported public datasets (keys, source URLs, separate licenses, exact byte sizes, and SHA-256 digests).
- **`fetch_dataset(name, data_root)`**: explicitly downloads a missing archive (never triggered on import), verifies cached hashes, extracts only adapter-required files, and writes a provenance receipt. Raises on altered local files, HTML error pages, oversized responses, hash mismatches, or path traversal, and never executes third-party repository code. See [Getting started](getting-started.md) for CLI commands and data terms.

## Static records: `gamematch.data.heroes`

- **`HeroRecords(rosters, labels, row_ids, groups)`**: holds integer rosters `[N, 2, 5]`, binary labels `[N]`, unique row IDs, and canonical roster groups. Supports `len(records)` and `.take(indices)` subsetting.
- **`HeroVocabulary()`**: `.fit(training_rosters)` learns observed hero IDs; `.transform(rosters)` maps known IDs to `1..V-1` and unseen IDs to `0` (`.size` includes index `0`). Check each model's unknown-token handling before cold-start use—benchmarks report unknown counts rather than validating unseen-hero generalization.
- **`prepare(dataset, data_root, protocol="pilot", split_seed=0, max_train_rows=None, max_eval_rows=None)`**: returns `(splits, vocabulary, manifest)` for `uci-dota2`, `neuralac-dota2018`, or `neuralac-lol`. `splits` exposes `.train`, `.valid`, and `.test` `HeroRecords`. Final UCI evaluation preserves the official test set and purges overlapping train/validation roster groups; `pilot` uses an inner holdout and never opens the official test file. Row caps are development shortcuts and must be disclosed if used.
- **`group_ids(rosters)` & `file_hash(path)`**: `group_ids` canonicalizes within-team permutations and side mirrors for split grouping only (preserving original side order in model inputs); `file_hash` computes a streaming SHA-256 digest.

## Team events and history

- **`gamematch.data.events.MatchEvent(row_id, time, available_at, teams, outcome, domain, duration=None)`**: immutable match event with two nonempty disjoint tuples of unique players and `outcome` in `{0: left loss, 1: draw, 2: left win}`. Timestamps are finite UTC seconds with `available_at >= time` and positive observed `duration` (the dataclass validates structure, not upstream identity or timestamp semantics).
- **`load_overwatch(path, feedback_delay=0)`**: returns `(events, manifest)`, filtering duplicate, incomplete, and repeated-player rows and setting `available_at = time + duration + feedback_delay` (treating reported `time` as a start proxy).
- **`temporal_boundaries(events, train_fraction=0.7, valid_fraction=0.15)`**: computes ordered chronological cutoffs and rejects collapsed partitions.
- **`gamematch.data.history.build_histories(events, history_length=10, same_domain_only=False)`**: consumes sorted, equal-team-size events with binary domains and returns `HistoryData` (`history [N, 2, P, T, 5]`, `static [N, 2, P, 13]`, boolean `valid [N, 2, P, T]`, labels, domains, row IDs, and times). Histories are right-aligned with masked entries zeroed, and prior matches enter history strictly when `available_at < current_time`.
- **Splitting, scaling, and storage:** `history_split_masks(data, train_fraction=0.7, valid_fraction=0.15)` returns boolean partition masks and cutoffs while purging unfinished train/validation feedback. `standardize_histories(data, train)` normalizes features in place using the training mask and returns the fitted scaler. `HistoryData.save(path)` / `.load(path)` use non-object NumPy archives.
- **Asymmetric & future-rating loaders:** `gamematch.data.asymmetric.load_asymmetric(dataset, root, feedback_delay=0)` loads `dbd-2022` or `dbd-2023` with typed pre-event features and provenance. `gamematch.data.skill.load_skill(workspace)` returns `(SkillData, match_metadata)` from verified derived Dota artifacts, and `skill_splits(data, match_metadata)` purges future targets at temporal cutoffs (see [Data contracts](data-contracts.md)).

## Outcome and sequence models

See [Model papers and BibTeX](papers.md) and [Model implementation cards](model-cards.md) for paper origins, full architecture diagrams, and Shuach's adaptations.

- **`gamematch.models.make_model(name, vocab_size, embedding_dim=20, hidden_dim=64, dropout=None, interaction_hidden=50)`**: builds a PyTorch binary roster model (`linear`, `signed_hero`, `fm`, `mlp`, `deepsets`, `set_transformer`, `gae`, `nrt`, `neuralac`, or named NeuralAC ablations). Accepts `LongTensor [B, 2, 5]` and outputs binary logits `[B]` (apply sigmoid for probabilities). Tabular models (`prior`, `logistic`, `lightgbm`) are runner options rather than neural factory keys. Passing `dropout=None` preserves reference defaults (`0.2` for NeuralAC, `0.0` for MLP/Deep Sets); an explicit value sets activation dropout.
- **`gamematch.models.compositions.GameAvatarEmbedding(vocab, width=16)` (`gae`)**: bilinear avatar synergy and skew-symmetric opposition model (Chen et al., 2018, Eqs. 1–3) mapping `[B, 2, 5]` rosters to antisymmetric left-win logits `[B]`.

![Game Avatar Embedding (GAE) architecture](assets/models/gae.svg)

- **`gamematch.models.compositions.NeuralRatingTable(vocab, hidden=128)` (`nrt`) & `NeuralCounterTable(vocab, hidden=128, categories=27)`**: two-stage composition model (Lin et al., TMLR 2024). NRT learns transitive composition log-strengths from count vectors; NCT trains on a frozen NRT using a `K = 27` VQ codebook and antisymmetric `tanh` decoder to predict cyclic counter residuals in `(-1, 1)`.

![Neural Rating Table (NRT) and Neural Counter Table (NCT) architecture](assets/models/nrt-nct.svg)

- **`NeuralAC(vocab_size, embedding_dim=20, interaction_hidden=50, dropout=0.2, cooperation=True, competition=True, attention=True, attention_bias=False)`**: 5v5 rosters only; disabling a component freezes its unused parameters. `attention_bias=False` matches the paper equations, while `True` matches the released author code's extra bias terms.

![NeuralAC architecture](assets/models/neuralac.svg)

<!-- bib: neuralac fm deepsets settransformer gae nrtnct -->

- **`gamematch.models.omninet.OmniEncoder(width=32, heads=4, layers=2, dropout=0.1, omni=True)`**: maps `[B, T, width]` → `[B, T, width]` using boolean mask `valid [B, T]` (`omni=False` disables cross-layer meta-attention; empty masked sequences return zeros).

![OmniEncoder cross-layer attention architecture](assets/models/omni-encoder.svg)

- **`OwO(history_features, static_features, team_size=5, history_length=10, width=32, heads=4, layers=2, dropout=0.1, classes=2, domains=0, domain_features=0, context_tokens=2, ordered_slots=True, omni=True, pooling="global", norm_first=False)`**: takes history, static, and mask tensors plus optional `domain [B]` and continuous domain attributes, returning class logits `[B, classes]`.
  - Setting `domains > 0` enables DAWN-style domain context (`DAKE`).
  - `ordered_slots=True` preserves position-sensitive slots; for unordered teams, `pooling="global"` averages all tokens whereas `pooling="team"` (an explicit adaptation) averages within each side/view to retain four ordered summary tokens. `norm_first` selects pre- vs. post-layer normalization.

![OwO (CUPID) player-history architecture](assets/models/owo.svg)

![DAWN (CHAMP) domain-aware player-history architecture](assets/models/dawn.svg)

- **`make_history_model(name, history_features, static_features, team_size, steps, config)`**: builds `static_deepsets`, `history_deepsets`, `owo_transformer`, `owo`, or `dawn` under the three-class public contract. **Watch out:** Deep Sets variants read `config["deepsets_dropout"]` (default `0.0` to preserve the reference runner), whereas attention models read `config["dropout"]`. The HPO engine maps its selected dropout automatically, but direct callers must set `deepsets_dropout` explicitly.
- **`MMRNet(features, hero_vocab, steps=12, width=160, heads=10, layers=6, dropout=0.1, omni=True)` & `make_skill_model(name, features, hero_vocab, config)`**: `MMRNet` takes `snapshots [B, steps, features]`, `lineups [B, 2, P]`, and `valid [B, steps]`, returning scalar standardized future-rating residuals `[B]`. `make_skill_model` constructs `mlp`, `gru`, `transformer`, or `mmrnet` (note that reference benchmark widths and original paper defaults are intentionally distinct).

![MMR-Net (QuickSkill) and snapshot future-rating architectures](assets/models/mmrnet-skill.svg)

- **`gamematch.models.ordinal.OrdinalMLP(features, hidden=64, classes=5, dropout=0.0)`**: monotone cumulative-link ordinal head returning normalized log probabilities (converted to 5 class probabilities by the asymmetric runner).

![Ordinal MLP cumulative-link architecture](assets/models/ordinal-mlp.svg)

- **`gamematch.models.pie.PIERating(num_players, dimension=8, layers=1)`**: permutation-invariant set-attention evaluator (Yan et al., IEEE CoG 2025, Eqs. 1–8). `player_logits(ids)` scores competing individuals; `team_logits(ids)` sums sigmoid-weighted within-team member ratings (`-1` pads unequal rosters). See [Survey API (中文)](survey-api.md) for runnable examples.

![PIE permutation-invariant multi-entity evaluation architecture](assets/models/pie-rating.svg)

References: OwO originates in CUPID, domain-conditioned DAWN in CHAMP, cross-layer attention in OmniNet, MMR-Net in QuickSkill, the ordinal link head in McCullagh (1980), and PIE in Yan et al. (2025):

<!-- bib: cupid champ omninet quickskill ordinal yan2025pie -->

## Evaluation

- **`binary_metrics(labels, probabilities, bins=15)`**: expects binary labels and finite probabilities in `[0, 1]` of shape `[N]`. Returns NLL, Brier, accuracy, AUC (`None` if only one class is present), prevalence, equal-width ECE, `probability_mae`, and `probability_rmse`.
- **`multiclass_metrics(labels, probabilities)`**: expects integer labels and normalized `[N, C]` simplex rows. Returns NLL, accuracy, summed multiclass Brier, class counts, `probability_mae`, and `probability_rmse`.
  - *Metric scale notes:* Proper scores apply documented numerical clipping and must not be compared across unrelated outcome spaces. Binary `probability_rmse**2` equals binary Brier, while multiclass `probability_rmse**2` equals summed multiclass Brier divided by `C` (averaged over all `N * C` one-hot cells). `probability_mae` is descriptive rather than a proper scoring rule, and differs from expected ordinal count error or expected WDL score error. Continuous regression has no LogLoss without a declared predictive density.
- **Paired comparisons (`gamematch.evaluation.comparison`):**
  - `load_predictions(path)` reads a non-object archive, sorts by unique row ID, and rejects duplicates.
  - `paired_losses(first_paths, second_paths, metric="log_loss")` aligns rows, labels, and cluster/time metadata across model pairs and seeds (rejecting mismatched labels or cluster IDs), returning `[seeds, examples]` loss differences and a reference record. Regression metrics are `absolute_error` and `squared_error`.
  - `paired_cluster_bootstrap(differences, clusters, replicates=2000, seed=0, alpha=0.05, metric="log_loss")` resamples paired seeds and evaluation clusters, returning the row-weighted mean difference and a percentile interval (cluster independence is an explicit modeling assumption).
- **Binary calibration (`gamematch.evaluation.calibration`):**
  - `fit_binary_calibration(logits, validation_labels, mode="temperature")` minimizes convex validation NLL over positive slopes (`mode="affine"` also fits an intercept), requiring finite logits and both classes.
  - `apply_binary_calibration(logits, parameters)` applies the saved transform without labels. Temperature scaling preserves the zero-logit decision boundary, and both modes preserve ranking up to floating-point saturation. Always keep calibration labels disjoint from final test evaluation.

## Experiment runners

Every runner takes `(config_path, workspace, output)`: the JSON config path, the base directory for adapter data/caches, and a destination run directory. The hero runner returns the absolute path to `report.md`; the other five return the absolute path to `results.json`. Reusing a directory with a mismatched fingerprint raises `ValueError`.

| Runner function | Protocol key | Task |
| --- | --- | --- |
| `runner.run_benchmark` | `pilot` or `final` | Static hero outcomes |
| `rating_runner.run_ratings` | `temporal_delayed_feedback` | Online ratings + WDL calibration |
| `history_runner.run_history` | `temporal_completed_player_history` | Pre-event player-history networks |
| `asymmetric_runner.run_asymmetric` | `temporal_predator_outcome` | Five predator elimination outcomes |
| `skill_runner.run_skill` | `temporal_future_observed_rating` | Future rating-state regression |
| `decision_runner.run_decisions` | `synthetic_independent_decisions` | Known-mechanism prediction & assignment |

Additional utilities:
- `runner.TrainConfig` defines optimizer and device settings for hero/synthetic tracks (see `benchmarks/` for full JSON examples).
- `reporting.create_run_report(run_directory, output=None)` summarizes any of the six protocols into a separate report folder (default `RUN/report`) from saved metrics without altering run artifacts or recomputing predictions; aggregate means appear only for complete seed sets, and synthetic solver diagnostics stay separate from trained-model jobs. (`runner.render_report` is a legacy hero-only helper that rejects other protocols.)

## Exploratory hyperparameter search

Run the bounded local HPO matrix via:

```bash
python -m gamematch.tuning.search --workspace WORKSPACE --output NEW_RUN
```

Pass `--datasets` or `--models` to run a subset; prepared local datasets and reference splits must already exist (the command does not auto-download data). See [Hyperparameter search](hyperparameter-search.md) for the full protocol, freezing rules, and recovery steps.

**Low-level tuning engine (`gamematch.tuning.engine`):**
- `fit(task, name, spec, train, valid, cfg, seed, directory)` trains on explicit `Partition` objects and saves the validation checkpoint, predictions, and curves.
- `reload_model(directory, task, name, spec, cfg)` restores a saved checkpoint.
- `predict_raw(model, part, task, cfg)` expects an **already transformed** `Partition`.
- `evaluate(model, bundle, cfg, directory)` runs final evaluation after a validation-selected configuration has been locked. Specialist drivers and export scripts operate on the research-artifact layout.
