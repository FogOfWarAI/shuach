# Building and verifying a distribution

This guide walks through building, inspecting, and testing Shuach's source distribution (`.tar.gz`) and wheel (`.whl`). Package versioning is read dynamically from `gamematch.__version__`. Run these commands from the project root or an unpacked source archive (`python -m build` builds the source archive first, then creates the wheel from it).

## Build and inspect archives

```bash
python -m pip install -e '.[neural,dev]'
python -m build --outdir dist
python scripts/inspect_distribution.py --dist-dir dist --output reports/package-inspection.json
```

`inspect_distribution.py` checks SHA-256 digests for both archives, verifies that packaged Python modules match the source tree, validates license metadata, and confirms that every relative Markdown link inside the source archive resolves cleanly.
- The **wheel** installs the `gamematch` package and CLI command.
- The **source archive** additionally bundles user guides, examples, benchmark configs, contributor policies, and unit tests.

## Verify the installed wheel in isolation

Create a fresh virtual environment and run these smoke checks **outside** the repository directory:

```bash
python -m pip install --force-reinstall --no-deps --no-index dist/*.whl
python -m pip check
gamematch --version
gamematch doctor
gamematch lobby-demo --seed 0
gamematch feature-schema --profile hero-roster
```

`gamematch doctor` reports which optional extras can be imported. Remember that **PyTorch is optional**: a base install runs the catalog, feature contracts, and CPU assignment demos, while neural training runners require `.[neural]`.

## Run tests and static checks

```bash
python -m pip install -e '.[neural,tabular,rating,dev]'
ruff check src tests scripts examples
python -m coverage run --source=gamematch -m unittest discover -s tests -v
python -m coverage report --fail-under=85
```

CI executes this same matrix on Ubuntu and macOS with Python 3.10 and 3.12—first on a base install and then with the `neural` extra. See `CONTRIBUTING.md` for branching and release tagging rules, and `docs/reproduction.md` for auditing saved runs.
