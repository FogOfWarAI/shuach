# Decision replay and interval audit

[Technical report, §6.2](technical-report/Shuach-Technical-Report.pdf) · [Replay results](decision-audit.json) · [Locked choices](decision-choices.json) · [Historical checks](search-audit.json)

From a fresh checkout with the neural extra installed, run the following from the repository root. Use an empty output workspace. The two primary commands generate 60 fits. The loop refits 50 archived validation choices on CPU without running another search.

```sh
gamematch decision-benchmark --config benchmarks/local-decisions.json --output runs/replay/runs/decisions-v1
gamematch decision-benchmark --config benchmarks/local-decisions-convergence.json --output runs/replay/runs/decisions-convergence-v1
for seed in 0 1 2 3 4; do
  python scripts/audit_decision_replay.py runs/replay --refit-seed "$seed"
done
python scripts/audit_decision_replay.py runs/replay --output runs/replay/decision-audit.json
```

The recorded run used Windows, Python 3.11.3, PyTorch 2.4.1+cpu, NumPy 2.4.6, SciPy 1.17.1 and scikit-learn 1.8.0. We ran the primary and extended worlds in separate processes by seed, collecting the world directories before scoring. We changed archived MPS device settings to CPU. Neural training can vary across environments.

The last command checks all 540 primary and extended scorer/solver rows against an explicit pair-sum oracle. It compares labels, groups, row IDs and test scores, checks the shared environments, and computes regret from the selected assignments for the locked choices. The tuned archives retain the selected indices and omit the full candidate score matrix. Independent verification of candidate optimality from cached scores therefore covers only primary and extended runs.

All intervals in this replay use 2,500 hierarchical draws with seed 20261114, resampling five worlds per mechanism and then 500 lobbies independently per selected world. For contrasts, first subtract the paired regrets for each lobby. The 166 intervals comprise 108 single-configuration estimates, 36 exact-minus-random differences, ten tuned estimates, ten tuned-minus-primary differences and two extended-minus-primary differences. The numbers describe synthetic assignments conditional on fitted models. They omit search uncertainty and multiplicity corrections.

## Real-data paired replay

[Paired interval table](real-audit.md) · [Locked settings and archived estimates](real-choices.json) · [Recomputed metrics and intervals](real-audit.json)

Use an empty directory and install the neural, rating and tabular extras. The download step verifies each registered data hash. Follow the dataset terms listed in the acquisition registry. Raw data, model checkpoints and row-level predictions stay in the local workspace.

```sh
root=runs/search-replay
for dataset in uci-dota2 neuralac-dota2018 neuralac-lol overwatch dbd-2022 dbd-2023 dota2-matches-v2; do
  gamematch fetch-data "$dataset" --data-root "$root/datasets"
done
python scripts/prepare_dota_reference.py --data-root "$root/datasets"
python scripts/replay_search_pairs.py "$root" --baseline dbd
python scripts/replay_search_pairs.py "$root" --baseline future-rating
for dataset in dbd-2022 dbd-2023 future-rating; do
  python scripts/replay_search_pairs.py "$root" --fit "$dataset"
done
for dataset in uci-dota2 neuralac-dota2018 neuralac-lol; do
  python scripts/replay_search_pairs.py "$root" --fit "$dataset" --models logistic lightgbm
done

# On the CUDA host, using the same workspace
python scripts/replay_search_pairs.py "$root" --baseline overwatch --device cuda
python scripts/replay_search_pairs.py "$root" --fit overwatch --device cuda
for dataset in uci-dota2 neuralac-dota2018 neuralac-lol; do
  python scripts/replay_search_pairs.py "$root" --fit "$dataset" --device cuda --models fm mlp deepsets neuralac
done

# Score saved predictions on CPU
python scripts/replay_search_pairs.py "$root" --summarize "$root/real-audit.json"
```

Run the commands from the repository root. The recorded CPU jobs used the Windows environment described above. Hero neural networks and Overwatch history models used an RTX 5070 under WSL with PyTorch 2.12.0+cu130. Use `--device cpu` on machines without CUDA. Hardware and library versions can change fitted predictions. Each pair uses the same device, split, feedback policy and test identities for both fits. Archived validation choices determine the tuned training budget. The comparison measures the effect of the whole selected configuration, including any change in budget.

The commands above specify the full matrix. A training interruption left some pairs incomplete in this edition. The default summary requires all planned seeds. To inventory an interrupted workspace, add `--allow-incomplete` to the summary command. The output lists the missing seed pairs and withholds the corresponding means and intervals. The report table can be rebuilt with `python scripts/render_search_replay.py benchmarks/matched` after placing the new summary alongside the locked settings.

The summary reads the original row IDs, labels, clustering fields and time metadata from each new pair. It rejects mismatches across models or seeds. Every comparison uses the mean of per-run losses, with the tuned score first when computing differences. The two scores in each `replay_scores` array are ordered **primary, tuned**. The metric is MAE for future ratings and NLL otherwise. A negative difference favors tuning.

The full protocol targets 49 intervals. For each complete comparison, the script resamples paired seeds and evaluation clusters 1,000 times with seed 20261114. Roster groups define the clusters for heroes and days for Overwatch. DBD uses player and day sensitivity analyses. Future ratings use player and match sensitivity analyses. These are 36 model comparisons, with two clustering choices in 13 of them. A comparison receives `numerically_reproduced: true` only when both scores and all interval endpoints agree with the archived values to absolute tolerance 1e-10. This checks numerical agreement and does not establish that the unavailable historical prediction arrays were identical.

## Historical records

The historical audit needs the archived search report and the corresponding research workspace with its original selection files. These inputs are separate from the new fits.

```sh
python scripts/check_search_summaries.py /path/to/reports/hyperparameter-search/results.json /path/to/research runs/replay/search-audit.json
```

The audit checks selection records, final means, sample standard deviations and paired means, then reconstructs the ten original world-only intervals from per-world differences. Each of the other 49 entries lists what is missing for a cluster bootstrap. The historical summaries alone cannot recover those endpoints. The paired replay above computes new intervals from refitted models and reports where they agree numerically.
