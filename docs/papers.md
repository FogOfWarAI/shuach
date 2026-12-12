# Model papers and BibTeX

These model descriptions and examples use the [reproduction revision](https://github.com/FogOfWarAI/shuach/tree/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b).

[Download all BibTeX entries (`models.bib`)](models.bib). Expand any entry below to copy its citation or open the original publication. When reporting results, cite the methods you ran alongside the Shuach revision and dataset; see [Model implementation cards](model-cards.md) for all input, architectural, and evaluation adaptations.

## Hero rosters

- **NeuralAC** models individual hero strength alongside cooperation and competition interactions.
- **Deep Sets** and **Set Transformer** motivate our permutation-invariant team encoders (Shuach adapts Set Transformer with a shared per-team encoder and one learned pooling query per side).
- **Factorization Machines** provide the pairwise interaction baseline.
- **GAE** models shared avatar embeddings with bilinear intra-team synergy and skew-symmetric inter-team opposition.
- **NRT & NCT** decompose composition matchups into transitive Bradley–Terry ratings plus a vector-quantized antisymmetric counter residual.
- **Signed Hero** learns one shared weight per hero across sides, following the additive draft formulation studied in the Dota 2 Draft AI project.

<!-- bib: neuralac deepsets settransformer fm gae nrtnct draftai -->

## Player histories and future ratings

- **CUPID** introduces OwO, **CHAMP** extends it with DAWN's cross-domain context, and **QuickSkill** motivates MMR-Net (each adapted in Shuach to public player histories and future observed-rating targets).
- **OmniNet**, **Transformer**, and **GRU** supply the underlying sequence architectures.

<!-- bib: cupid champ quickskill omninet transformer gru -->

## Player rating systems

- **PIE** evaluates competing players with set attention and scores a team as the sum of its members’ weighted ratings. [Reproduction and offline comparisons](https://github.com/FogOfWarAI/shuach/blob/320a55c30be4bc7360e5a8cc13a3b4e59e3dce5b/benchmarks/reproduction/followup/predictions/README.md#paper-pie)
- Team ratings include mean-team **Elo**, **TrueSkill**, and **OpenSkill** (cite both the OpenSkill software paper and **Weng & Lin** for its approximate online update rules).
- Individual duel ratings and recent-result opponent selection draw from **Glickman** (Glicko-1) and **Yuksel** (target win probability and adjacent pairing).
- **Hypernode Graph Laplacian SVR** (Ricatte, Gilleron & Tommasi) infers batch player skills from signed score margins via the Moore–Penrose pseudoinverse kernel of the hypernode Laplacian.

<!-- bib: yan2025pie elo trueskill openskill weng2011 glickman1999 yuksel2024 hypernode -->

## Prediction baselines and calibration

Methodological references for logistic regression, ridge regression, LightGBM, backpropagation, dropout, cumulative-link ordinal regression (see [Outcome and sequence models](research-api.md#outcome-and-sequence-models)), and temperature scaling:

<!-- bib: logistic ridge lightgbm backprop dropout ordinal temperature -->

## Related work

- **OptMatch**, **PTOM**, and **Guan & Tung (2026)** are discussed for comparison; see [Model implementation cards](model-cards.md) and [Compare added models](model-additions.md) for the extra inputs those methods require.
- ***Skill Issues*** accompanies the [Executed Skillbench interface probe](related-software.md#executed-skillbench-interface-probe).

- Zhao’s **CEMOP** studies how teammates and opponents affect MOBA match outcome prediction. Shuach cites this work as background.

<!-- bib: optmatch ptom guantung skillissues zhao2024cemop -->
