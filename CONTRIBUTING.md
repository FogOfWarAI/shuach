# Contributing to Shuach

Welcome! Open a GitHub issue for reproducible bugs or a pull request for code and documentation improvements. Always include your installed `gamematch` version so maintainers can tell it apart from frozen experiment snapshots.

- **Security vulnerabilities:** Report privately following the [security policy](SECURITY.md).
- **Community standards:** All discussions follow the [code of conduct](CODE_OF_CONDUCT.md).
- **Documentation changes:** Start with the [writing guide](docs/writing-guide.md) for conventions on parameters, array shapes, units, failure cases, and verifiable examples.

## Branching, releases, and local checks

**Branching & release flow:**
1. Cut feature branches from `develop` and open pull requests back into `develop`.
2. Promote tested commits from `develop` → `release` via pull request, and after release validation merge `release` → `main` (use a merge commit between long-lived branches to preserve shared history).
3. To publish on GitHub Releases, tag the verified commit on `release` as `v<version>` and push the tag. CI runs on Linux and macOS (Python 3.10 and 3.12), checks release ancestry, version, and artifact hashes, and attaches the wheel, source archive, and inspection report (development and RC versions are flagged as prereleases).

**Local development checks:** From the directory containing `pyproject.toml`, activate a Python 3.10+ virtual environment and run:

```bash
python -m pip install -e '.[tabular,rating,dev]'
gamematch --version
gamematch doctor
ruff check src tests scripts examples
python -m coverage run --source=gamematch -m unittest discover -s tests
python -m coverage report --fail-under=85
python examples/constrained_assignment.py
```

- All unit tests use generated fixtures on CPU. Run a single test file with `python -m unittest discover -s tests -p 'test_constraints.py'`.
- Document user-visible changes, add a regression test for bug fixes, update relevant API docs or examples, and record artifact or public-API changes in [CHANGELOG.md](CHANGELOG.md).
- The test suite automatically executes every Python code block in the introductory API, matching, getting-started, and survey guides—keep those examples self-contained and data-free.

## Writing a reproducible bug report

> **Platform note:** Full-suite CI targets Linux and macOS. On Windows, the synthetic smoke benchmark works, though the full test suite currently hits Windows-specific symlink permission and file-locking errors in indexed-data and atomic-write tests.

Please include:
- The output of `gamematch --version` and `gamematch doctor`.
- The exact command or minimal Python snippet (using generated data instead of private records), plus expected vs. actual behavior.
- For research runs: protocol, model ID, seed, input array shapes, and the first relevant traceback.
- For documentation issues: the page path and the first step whose behavior differs.

## Extending a research contract

- **Data adapters:** Document entity identity, side/role meaning, class order, feature and target availability, split rules, license terms, exclusions, and unsupported claims. Include a small generated test fixture exercising delayed or boundary feedback, and never commit downloaded records, account IDs, or private paths.
- **Models:** Specify tensor shapes, output semantics, cited equations, any deviations from author code, and the shared input information set. Test masking, intended permutation invariance, finite gradients, and exact checkpoint reload. Keep public-data adaptations clearly labeled and avoid projecting results onto different industrial tasks or cohorts.
- **Assignment solvers:** Keep model predictions separate from an independent evaluator. Explicitly document the feasible set, objective, tie-breaking, side-exchangeability assumptions, and exactness—predicted score improvements alone are not intervention evidence.
- **Reproducibility & transparency:** Preserve source, config, and data fingerprints; use a fresh output directory and changelog entry whenever changes invalidate saved runs. Report inconclusive or negative findings alongside positive ones. Project-authored code is Apache-2.0; credit third-party code and keep dataset licenses distinct.
