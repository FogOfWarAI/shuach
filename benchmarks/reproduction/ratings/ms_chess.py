"""Execute Microsoft's unmodified public TrueSkill Through Time chess tutorial."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path


def evaluate(source, scratch, dotnet):
    scratch = scratch.resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory(dir=scratch) as trial:
        path = Path(trial)
        (path / "ChessAnalysis.cs").write_bytes(source.read_bytes())
        (path / "Tutorial.csproj").write_text("""<Project Sdk="Microsoft.NET.Sdk">
<PropertyGroup><OutputType>Exe</OutputType><TargetFramework>net8.0</TargetFramework></PropertyGroup>
<ItemGroup><PackageReference Include="Microsoft.ML.Probabilistic.Compiler" Version="0.4.2504.701" /></ItemGroup>
</Project>
""")
        (path / "Entry.cs").write_text("""using System;
namespace Microsoft.ML.Probabilistic.Tutorials {
    [AttributeUsage(AttributeTargets.Class)] public class ExampleAttribute : Attribute {
        public ExampleAttribute(string group, string title) {}
    }
    public class Entry { public static void Main() { new ChessAnalysis().Run(); } }
}
""")
        env = dict(
            os.environ,
            DOTNET_CLI_HOME=str(scratch),
            NUGET_PACKAGES=str(scratch / "packages"),
            DOTNET_NOLOGO="1",
            DOTNET_CLI_TELEMETRY_OPTOUT="1",
            TMP=str(scratch),
            TEMP=str(scratch),
        )
        run = subprocess.run(
            [str(dotnet), "run", "--project", str(path / "Tutorial.csproj"), "-c", "Release"],
            cwd=path,
            env=env,
            capture_output=True,
            text=True,
        )
        if run.returncode:
            raise RuntimeError((run.stdout + run.stderr)[-3500:])
    output = [line.strip() for line in run.stdout.splitlines() if "truth =" in line]
    if len(output) != 7:
        raise RuntimeError(
            "expected one white-advantage and six generated-skill/draw-margin comparisons"
        )

    def fit(line):
        m = re.match(r"(.*?) = Gaussian\(([-\d.e+]+), ([-\d.e+]+)\) \(truth = ([-\d.e+]+)\)", line)
        if not m:
            raise ValueError(line)
        key, mean, variance, truth = m.groups()
        return {
            "parameter": key,
            "posterior_mean": float(mean),
            "posterior_variance": float(variance),
            "generated_truth": float(truth),
        }

    return {
        "source": "https://github.com/dotnet/infer/blob/main/src/Tutorials/ChessAnalysis.cs",
        "sha256": source_hash,
        "infernet_nuget": "0.4.2504.701",
        "seed": 1,
        "players": 10,
        "years": 10,
        "games": 1000,
        "infer_parameters": False,
        "diagnostics": [fit(line) for line in output],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--scratch", required=True, type=Path)
    p.add_argument("--dotnet", default="dotnet")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(
        json.dumps(evaluate(args.source, args.scratch, args.dotnet), indent=2) + "\n",
        encoding="utf-8",
    )
