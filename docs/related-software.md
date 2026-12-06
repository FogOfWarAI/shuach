# Relationship to existing software

This overview compares documented workflows as of 14 November 2026. It is not an exhaustive feature audit or a performance ranking—each tool solves an overlapping but distinct problem, and the integration notes below reflect Shuach's architectural perspective rather than endorsements from those projects.

| Project | Documented workflow | How it relates to Shuach (`gamematch`) |
| --- | --- | --- |
| [**skillbench**](https://github.com/mgm52/skillbench) ([Skill Issues](https://arxiv.org/abs/2410.02831)) | Rating emulators, match-acquisition functions, and a simulator selecting historical CS:GO matchups (reported experiments use a random 50/50 split; its loader also supports chronological splits) | Direct software precedent for separating prediction from match acquisition. Shuach adds explicit feedback-availability contracts, multiple outcome tasks, and independent hidden-mechanism evaluation of newly partitioned rosters. |
| [**RecBole**](https://recbole.io/docs/) | Unified recommender datasets, models, training, and evaluation | Shuach provides competitive-roster and event-availability contracts; recommender datasets and retrieval metrics do not substitute for opponent outcomes. |
| [**OpeNTF**](https://github.com/fani-lab/OpeNTF) | Neural team formation and expert-team recommendation (temporal, graph, and fairness methods) | Shuach evaluates head-to-head outcomes between opposing teams and separates prediction loss from assignment regret, whereas expert-team recommendation solves a distinct task. |
| [**Open Match**](https://open-match.dev/site/docs/guides/matchmaker/) | Online ticket pools, custom Match Functions, and production matchmaking services | Shuach is an offline research library. A production system could serve a trained Shuach scorer inside an Open Match Match Function, though no online service is included here. |
| [**OpenSkill**](https://openskill.me/en/stable/) | Multiplayer probabilistic rating algorithms and prediction/update APIs | Shuach wraps OpenSkill directly and adds delayed-feedback replay, shared validation calibration, and direct comparisons against neural history models. |
| [**PyEPO**](https://khalil-research.github.io/PyEPO/) | End-to-end predict-then-optimize training with differentiable optimization layers | Shuach trains outcome predictors separately and evaluates constrained splits in independent hidden worlds; it does not implement PyEPO's differentiable optimization training. |

Note on Skillbench: its simulator selects among **observed** historical team pairs, updates from recorded outcomes, and scores non-draw accuracy—distinct from evaluating **newly partitioned** rosters against a hidden synthetic mechanism. Both the inspection above and the interface probe below pin Skillbench commit `4749a9a5b3d852a753ec82d320809bc2c82831f0`.

## Executed Skillbench interface probe

<!-- bib: skillissues -->

`scripts/verify_skillbench_reference.py` runs unmodified pinned Skillbench modules and its simulator locally on small generated fixtures (Python 3.10 to match `TeamPair`'s set-sampling API; cached outside the Shuach package). This is a numerical interface probe—not a CS:GO benchmark reproduction, pip lock install, or speed comparison:

- **TrueSkill numerical agreement:** Under identical TrueSkill `0.4.5` settings (`draw_probability=0.1`, `mpmath` backend) across 200 generated 5v5 events, maximum probability discrepancy is `2.67e-15` and rating-state discrepancy is `3.56e-14`. (Note that Shuach's default draw probability is `0.02`, so defaults differ unless aligned.)
- **Objective equivalence:** Across all 252 ordered 5v5 partitions, maximizing Skillbench's `LikeliestDrawAF` is equivalent to minimizing `abs(p - 0.5)` when win probabilities sum to 1; both select the same optimum within `1.06e-15` (verified for this objective specifically, not all acquisition functions).
- **Simulator smoke check:** The author simulator consumes 12 generated match records cleanly (recorded as an interface check, not predictive performance).
- **Delayed vs. immediate feedback:** On 80 overlapping generated events, wrapping the author emulator with an explicit feedback queue matches Shuach's delayed replay within `1.23e-15`, whereas immediate updates shift probabilities by up to `0.205`—highlighting a protocol difference rather than a bug in Skillbench's historical-acquisition task.


