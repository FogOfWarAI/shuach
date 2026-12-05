"""Replay the author's Mario physics verifier and match jump-limited agents to released levels."""

import argparse
import ast
import hashlib
import json
import math
import re
import zipfile
from pathlib import Path

import networkx as nx
import numpy as np

PREFIX = "New LLM paper code/"
MD5 = "b1226fda7e9cd69a6204eeed3ba672ff"


def author_verifier(archive):
    cells = json.loads(archive.read(PREFIX + "Integrated_Playability_Metrics.ipynb"))["cells"]
    functions = []
    for i in [3, 5]:
        nodes = ast.parse("".join(cells[i]["source"])).body
        functions.extend(
            n
            for n in nodes
            if isinstance(n, ast.FunctionDef)
            and n.name in {"solve_level_physics", "parse_level_text"}
        )
    if len(functions) != 2:
        raise ValueError("Missing author functions")
    env = {"nx": nx, "math": math, "np": np}
    exec(
        compile(ast.Module(body=functions, type_ignores=[]), "<pinned author verifier>", "exec"),
        env,
    )
    return env["parse_level_text"], env["solve_level_physics"]


def accessible(grid, graph, limit):
    # Preserve all original start/end options, restrict only the horizontal span of jump edges.
    solids = set("XS?Q<>[]BbE")
    width = len(grid[0])
    starts = [
        (i, 0)
        for i in range(len(grid) - 1)
        if grid[i][0] not in solids and grid[i + 1][0] in solids
    ]
    ends = {(i, width - 1) for i in range(len(grid)) if grid[i][-1] not in solids}
    filtered = nx.subgraph_view(
        graph, filter_edge=lambda u, v: graph[u][v]["action"] != "jump" or abs(u[1] - v[1]) <= limit
    )
    return any(s in ends or bool(nx.descendants(filtered, s) & ends) for s in starts)


def evaluate(path):
    raw = path.read_bytes()
    if hashlib.md5(raw).hexdigest() != MD5:
        raise ValueError("Expected the fixed Zenodo Mario dataset")
    with zipfile.ZipFile(path) as z:
        parse, solve = author_verifier(z)
        groups = {
            "base": "Super Mario Bros/Processed",
            "modified_level": "Results Final/modified_levels",
            "chunk": "Results Final/modified_chunks",
        }
        result = {}
        for label, directory in groups.items():
            paths = sorted(
                n
                for n in z.namelist()
                if n.startswith(PREFIX + directory + "/") and n.endswith(".txt")
            )
            matrix = {}
            passed = 0
            for name in paths:
                tier = re.search(r"__(beginner|normal|expert)_", name)
                counts = matrix.setdefault(tier.group(1) if tier else "original", [0, 0, 0, 0])
                grid = parse(z.read(name).decode("utf-8-sig"))
                success, _, graph = solve(grid)
                flags = [accessible(grid, graph, cap) for cap in (1, 2, 4)]
                if bool(success) != flags[-1] or flags != sorted(flags):
                    raise ValueError(
                        "Full jump budget must agree with author solver and restrictions must be nested"
                    )
                counts[0] += 1
                for j, ok in enumerate(flags, 1):
                    counts[j] += int(ok)
                passed += int(success)
            result[label] = {
                "files": len(paths),
                "original_verifier_passed": passed,
                "original_fraction": passed / len(paths),
                "tier_by_jump_budget": {
                    k: dict(zip(["files", "span_1_success", "span_2_success", "span_4_success"], v))
                    for k, v in sorted(matrix.items())
                },
            }
    return {
        "source": "https://zenodo.org/records/20844868",
        "archive_md5": MD5,
        "archive_sha256": hashlib.sha256(raw).hexdigest(),
        "results": result,
        "scope": "Author functions replay all released originals and edited levels/chunks. SHUACH limits the maximum horizontal tile span of a jump while preserving start/end and all other physics rules. The same released maps are scored at each budget. This measures graph reachability, with no claim about human completion rates or fresh LLM generation.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(
        json.dumps(evaluate(args.archive), indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
