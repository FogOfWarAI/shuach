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

## Historical records

The historical audit needs the archived search report and the corresponding research workspace with its original selection files. These inputs are separate from the new fits.

```sh
python scripts/check_search_summaries.py /path/to/reports/hyperparameter-search/results.json /path/to/research runs/replay/search-audit.json
```

The audit checks selection records, final means, sample standard deviations and paired means, then reconstructs the ten original world-only intervals from per-world differences. Each of the other 49 entries lists what is missing for a cluster bootstrap. Recomputing those endpoints requires original paired row losses and cluster IDs or the corresponding prediction archives.
