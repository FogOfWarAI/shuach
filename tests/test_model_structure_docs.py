# SPDX-License-Identifier: Apache-2.0
"""Verify that the architecture guide quotes the implementation it describes."""

import ast
import re
from pathlib import Path
from textwrap import dedent, indent

ROOT = Path(__file__).resolve().parents[1]


def test_model_structure_excerpts_match_their_named_functions():
    guide = (ROOT / "docs/model-structures.md").read_text(encoding="utf8")
    covered = set()
    for page in guide.split("### `gamematch.")[1:]:
        module, section = page.split("`", 1)
        source = ROOT / "src/gamematch" / (module.replace(".", "/") + ".py")
        if module == "models":
            source = ROOT / "src/gamematch/models/__init__.py"
        assert source not in covered
        covered.add(source)
        text = source.read_text(encoding="utf8")
        tree = ast.parse(text)
        block = re.search(r"```python\n(.*?)\n```", section, flags=re.S)[1]
        excerpts = re.split(r"^# ([\w.]+)\n", block, flags=re.M)
        assert len(excerpts) >= 3
        for symbol, excerpt in zip(excerpts[1::2], excerpts[2::2]):
            node = tree
            for name in symbol.split("."):
                node = next(child for child in node.body if getattr(child, "name", None) == name)
            lines = text.splitlines()[node.lineno - 1 : node.end_lineno]
            quoted = excerpt.strip("\n")
            width = len(quoted.splitlines())
            assert any(
                dedent("\n".join(lines[i : i + width])) == quoted
                for i in range(len(lines) - width + 1)
            ), f"{module}.{symbol} excerpt differs from the implementation"
            ast.parse("def excerpt():\n" + indent(quoted, "    "))
    assert set((ROOT / "src/gamematch/models").glob("*.py")) <= covered
