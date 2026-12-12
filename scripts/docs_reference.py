# SPDX-License-Identifier: Apache-2.0
"""Generate the API index and module pages from the source being deployed."""

import ast
import posixpath
import re
import subprocess
from functools import lru_cache
from pathlib import Path

from mkdocs.structure.files import File

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "gamematch"
GROUPS = {
    "matching": ("Team assignment", "matching-api"),
    "models": ("Models and ratings", "model-cards"),
    "data": ("Data and features", "data-contracts"),
    "features": ("Feature schemas and encoders", "feature-schema"),
    "evaluation": ("Evaluation", "research-api"),
    "inference": ("Saved predictors", "inference-api"),
    "tuning": ("Hyperparameter search", "hyperparameter-search"),
    "research": ("Experiment runners and utilities", "research-api"),
}

# Keys refer to individual publications in the downloadable bibliography.
SYMBOL_PAPERS = {
    "models.pie.PIERating": "yan2025pie",
    "models.heroes.SignedHero": "draftai",
    "models.heroes.FactorizationMachine": "fm",
    "models.heroes.DeepSets": "deepsets",
    "models.heroes.RosterSetTransformer": "settransformer",
    "models.heroes.MLP": "backprop",
    "models.heroes.make_model": "fm deepsets settransformer gae nrtnct neuralac",
    "models.compositions.GameAvatarEmbedding": "gae",
    "models.compositions.NeuralRatingTable": "nrtnct",
    "models.compositions.NeuralCounterTable": "nrtnct",
    "models.neuralac.NeuralAC": "neuralac",
    "models.history.HistoryDeepSets": "deepsets",
    "models.history.make_history_model": "deepsets cupid champ omninet",
    "models.outcomes.build_history_outcome_model": "deepsets cupid champ omninet",
    "models.omninet.OmniEncoder": "omninet transformer",
    "models.omninet.OwO": "cupid champ omninet",
    "models.omninet.MMRNet": "quickskill omninet",
    "models.ratings.TeamElo": "elo",
    "models.ratings.GlickoDuel": "glickman1999",
    "models.ratings.TrueSkillRating": "trueskill",
    "models.ratings.OpenSkillRating": "openskill weng2011",
    "models.yuksel.YukselDuel": "yuksel2024",
    "models.hypernode_svr.hypernode_svr_skills": "hypernode",
    "models.skill.SnapshotBaseline": "gru transformer",
    "models.skill.make_skill_model": "gru transformer quickskill",
    "models.ordinal.OrdinalMLP": "ordinal",
    "models.regularization.ActivationDropoutSequential": "dropout",
    "models.tabular.train_tabular": "logistic lightgbm",
    "evaluation.calibration.fit_binary_calibration": "temperature",
    "evaluation.calibration.apply_binary_calibration": "temperature",
}

# Architecture diagrams rendered directly on generated Python API reference pages.
SYMBOL_DIAGRAMS = {
    "models.heroes.Linear": ("roster-baselines.svg", "Roster additive and tabular baselines"),
    "models.heroes.SignedHero": ("roster-baselines.svg", "SignedHero shared-weight roster model"),
    "models.heroes.FactorizationMachine": ("factorization-machine.svg", "Factorization Machine architecture"),
    "models.heroes.MLP": ("roster-baselines.svg", "Roster MLP architecture"),
    "models.heroes.DeepSets": ("deepsets.svg", "Deep Sets architecture"),
    "models.heroes.RosterSetTransformer": ("set-transformer.svg", "Roster Set Transformer architecture"),
    "models.compositions.GameAvatarEmbedding": ("gae.svg", "Game Avatar Embedding (GAE) architecture"),
    "models.compositions.NeuralRatingTable": ("nrt-nct.svg", "Neural Rating Table (NRT) and NCT architecture"),
    "models.compositions.NeuralCounterTable": ("nrt-nct.svg", "Neural Counter Table (NCT) architecture"),
    "models.neuralac.NeuralAC": ("neuralac.svg", "NeuralAC architecture"),
    "models.history.HistoryDeepSets": ("deepsets.svg", "History and Static Deep Sets architecture"),
    "models.omninet.OmniEncoder": ("omni-encoder.svg", "OmniEncoder architecture"),
    "models.omninet.OwO": [
        ("owo.svg", "OwO (CUPID) player-history architecture"),
        ("dawn.svg", "DAWN (CHAMP) domain-aware player-history architecture"),
    ],
    "models.omninet.MMRNet": ("mmrnet-skill.svg", "MMR-Net (QuickSkill) architecture"),
    "models.skill.SnapshotBaseline": ("mmrnet-skill.svg", "Snapshot future-rating baseline architectures"),
    "models.ordinal.OrdinalMLP": ("ordinal-mlp.svg", "Ordinal MLP cumulative-link architecture"),
    "models.pie.PIERating": ("pie-rating.svg", "PIE multi-entity evaluation architecture"),
    "models.ratings.TeamElo": ("online-ratings.svg", "Online rating delayed-feedback replay"),
    "models.ratings.GlickoDuel": ("online-ratings.svg", "Glicko-1 duel rating replay"),
    "models.ratings.TrueSkillRating": ("online-ratings.svg", "TrueSkill rating replay"),
    "models.ratings.OpenSkillRating": ("online-ratings.svg", "OpenSkill rating replay"),
    "models.yuksel.YukselDuel": ("online-ratings.svg", "Yuksel duel rating replay"),
    "models.hypernode_svr.hypernode_svr_skills": ("hypernode-svr.svg", "Hypernode Graph Laplacian SVR architecture"),
    "models.participation.NextDayParticipation": ("participation.svg", "Next-day participation forecast pipeline"),
    "models.tabular.train_tabular": ("roster-baselines.svg", "Tabular Logistic and LightGBM baselines"),
}


def read_papers():
    text = (ROOT / "docs" / "models.bib").read_text(encoding="utf-8")
    papers = {}
    for entry in re.split(r"(?m)(?=^@)", text.strip()):
        if entry.strip():
            header = re.match(r"@\w+\{([^,]+),", entry)
            if not header:
                raise ValueError(f"Invalid BibTeX header: {entry.splitlines()[0]}")
            key = header[1]
            if key in papers:
                raise ValueError(f"Duplicate BibTeX key: {key}")
            papers[key] = entry.strip()
    return papers


def bibtex_blocks(keys, papers):
    blocks = []
    for key in keys.split():
        entry = papers[key]
        doi = re.search(r"\bdoi\s*=\s*\{([^}]+)", entry)
        url = re.search(r"\burl\s*=\s*\{([^}]+)", entry)
        source = f"https://doi.org/{doi[1]}" if doi else (url[1] if url else "")
        link = f"[Source]({source})\n\n" if source else ""
        blocks.append(
            f'<details markdown="1"><summary>BibTeX · {key}</summary>\n\n'
            f"{link}```bibtex\n{entry}\n```\n\n</details>"
        )
    return "\n\n".join(blocks)


def on_files(files, config):
    papers = read_papers()
    guide = (ROOT / "docs" / "model-structures.md").read_text(encoding="utf-8")
    structures = dict(re.findall(
        r"^### `(gamematch[.\w]+)`\n+(.*?)(?=^#{2,3} |\Z)", guide, re.M | re.S
    ))
    pending_symbols = set(SYMBOL_PAPERS)
    pending_diagrams = set(SYMBOL_DIAGRAMS)
    files.remove(files.get_file_from_path("reference/index.md"))
    sections = {key: [] for key in GROUPS}
    for path in sorted(PACKAGE.rglob("*.py")):
        model_package = path == PACKAGE / "models" / "__init__.py"
        if (path.stem.startswith("_") and not model_package) or path.stem == "cli":
            continue
        parts = path.relative_to(PACKAGE).with_suffix("").parts
        if model_package:
            parts = parts[:-1]
        module = ".".join(("gamematch", *parts))
        symbols = [
            node for node in ast.parse(path.read_text(encoding="utf-8")).body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and not node.name.startswith("_")
        ]
        if not symbols and not model_package:
            continue
        group = parts[0] if parts[0] in GROUPS else "research"
        if path.stem == "indexed_inference":
            group = "inference"
        title, guide = GROUPS[group]
        slug = "-".join(parts)
        detail = [f"# `{module}`", f"[API index](index.md) · [{title} guide](../{guide}.md)"]
        if group == "models" or module in structures:
            body = structures.pop(module).strip()
            # Source links in the shared guide are one level closer to the repository root.
            body = body.replace("](../src/", "](../../src/")
            body = body.replace("](assets/models/", "](../assets/models/")
            detail.extend(["## 模型结构与实现", body])
        if module in {
            "gamematch.matching.active_pairs", "gamematch.matching.team_policies",
            "gamematch.models.hypernode_svr", "gamematch.models.survey_team_effects",
            "gamematch.models.pie",
        }:
            detail.append("[Input contracts and runnable examples (中文)](../survey-api.md)")
        entries = []
        for node in symbols:
            detail.append(f"::: {module}.{node.name}")
            symbol = ".".join((*parts, node.name))
            diagram = SYMBOL_DIAGRAMS.get(symbol)
            if diagram:
                items = diagram if isinstance(diagram, list) else [diagram]
                for svg_name, alt_text in items:
                    if not (ROOT / "docs" / "assets" / "models" / svg_name).is_file():
                        raise ValueError(f"Missing model architecture diagram: {svg_name}")
                    detail.append(f"![{alt_text}](../assets/models/{svg_name})")
                pending_diagrams.remove(symbol)
            keys = SYMBOL_PAPERS.get(symbol)
            if keys:
                detail.append(bibtex_blocks(keys, papers))
                pending_symbols.remove(symbol)
            names = [node.name]
            if isinstance(node, ast.ClassDef):
                names.extend(
                    f"{node.name}.{method.name}" for method in node.body
                    if isinstance(method, ast.FunctionDef) and not method.name.startswith("_")
                )
            for name in names:
                entries.append(f"- [`{name}`]({slug}.md#{module}.{name})")
        files.append(File.generated(config, f"reference/{slug}.md", content="\n\n".join(detail)))
        sections[group].append(
            f'<div class="api-module" data-name="{module}" markdown="1">\n\n'
            f'[`{module}`]({slug}.md)\n\n' + "\n".join(entries) + "\n\n</div>"
        )
    if structures:
        raise ValueError(f"Architecture guide references missing API modules: {sorted(structures)}")
    if pending_symbols:
        raise ValueError(f"BibTeX citations reference missing API symbols: {sorted(pending_symbols)}")
    if pending_diagrams:
        raise ValueError(f"Model diagrams reference missing API symbols: {sorted(pending_diagrams)}")
    index = [
        "# Python API reference",
        "Search by symbol or module. Select an entry for its signature and implementation documentation.",
        "[Model papers and BibTeX](../papers.md) · [Download the bibliography](../models.bib)",
        "[模型结构与源码片段](../model-structures.md) · [文献方法与可运行示例](../survey-api.md)",
        '<label class="api-filter" for="api-query">Filter the API index'
        '<input id="api-query" type="search" placeholder="e.g. exact_balance or HeroPredictor"></label>'
        '<p id="api-count" aria-live="polite"></p>',
    ]
    for key, (title, guide) in GROUPS.items():
        index.extend([
            '<section class="api-group" markdown="1">', f"## {title}",
            f"[Usage and rules](../{guide}.md)", *sections[key], "</section>",
        ])
    files.append(File.generated(config, "reference/index.md", content="\n\n".join(index)))
    return files


@lru_cache(maxsize=1)
def repository_revision():
    """Link source-only files to the checkout that produced these API pages."""
    if (ROOT / ".git").exists():
        try:
            return subprocess.check_output(
                ["git", "rev-parse", "--verify", "HEAD"], cwd=ROOT, text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    return "HEAD"


def on_page_markdown(markdown, page, config, **kwargs):
    """Keep repository-only files reachable from guides deployed under /shuach/."""
    parent = posixpath.dirname(page.file.src_uri)

    def resolve(match):
        target = posixpath.normpath(posixpath.join(parent, match[1]))
        if target.startswith("../"):
            return f"]({config.repo_url}/blob/{repository_revision()}/{target[3:]})"
        return match[0]

    if "<!-- bib:" in markdown:
        papers = read_papers()
        markdown = re.sub(r"<!-- bib: ([\w ]+) -->", lambda m: bibtex_blocks(m[1], papers), markdown)
    return re.sub(r"\]\((\.\./[^)]+)\)", resolve, markdown)
