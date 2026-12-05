"""Compile the 2019 GIMME simulator and run its random, oracle and kNN policies."""

import argparse
import ast
import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def run(release, vcvars, sweep=False, zig=None):
    chart = (release / "python chart/chart.py").read_text(encoding="utf8")
    series = {}
    for item in ast.walk(ast.parse(chart)):
        if isinstance(item, ast.Assign) and isinstance(item.targets[0], ast.Name):
            if isinstance(item.value, ast.List) and len(item.value.elts) >= 50:
                series[item.targets[0].id] = ast.literal_eval(item.value)[:50]
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        shutil.copytree(release / "StudentALSSim", root, dirs_exist_ok=True)
        main = root / "source/main.cpp"
        original = main.read_text(encoding="utf8")
        substitutions = {
            "int numRuns = 1;": "int numRuns = 100;",
            "const int numAdaptationCycles = 20;": "const int numAdaptationCycles = 50;",
            "int Utilities::defaultRandomSeed = time(NULL);": "int Utilities::defaultRandomSeed = 2026;",
            "int main() {": "int main(int argc, char** argv) {",
            "numStudentsInClass, 100, minNumStudentsPerGroup, maxNumStudentsPerGroup, 5, 2,": "numStudentsInClass, atoi(argv[1]), minNumStudentsPerGroup, maxNumStudentsPerGroup,"
            " atoi(argv[2]), atoi(argv[3]),",
            'std::ofstream resultsFile("./results.txt"': 'std::ofstream resultsFile("'
            + os.devnull
            + '"',
        }
        for old, new in substitutions.items():
            if old not in original:
                raise ValueError(f"unexpected source release: {old}")
            original = original.replace(old, new)
        main.write_text(original, encoding="utf8")
        files = ["source/main.cpp", "source/Student.cpp", "source/Adaptation.cpp"]
        if vcvars:
            # Only compiler setup and source names enter the batch file.
            batch = root / "build.cmd"
            batch.write_text(
                f'@echo off\ncall "{vcvars}" amd64 >nul\n'
                + "cl /nologo /O2 /EHsc /Fe:sim.exe "
                + " ".join(files)
                + "\n"
            )
            subprocess.run(["cmd", "/d", "/c", str(batch)], cwd=root, check=True)
            executable = root / "sim.exe"
        else:
            executable = root / ("sim.exe" if os.name == "nt" else "sim")
            compiler = [str(zig), "c++"] if zig else ["c++"]
            subprocess.run(
                [
                    *compiler,
                    "-std=c++14",
                    "-O2",
                    "-include",
                    "algorithm",
                    "-include",
                    "ctime",
                    *files,
                    "-o",
                    str(executable),
                ],
                cwd=root,
                check=True,
            )
        settings = [("randomClose", 100, 5, 0), ("optimalClose", 100, 5, 1), ("GAL5", 100, 5, 2)]
        if sweep:
            settings += [(f"GAL{k}", 100, k, 2) for k in (1, 24, 30)]
            settings += [(f"GAL{gs}", gs, 5, 2) for gs in (10, 1000, 2000)]
        scores = {}
        for key, proposals, neighbors, condition in settings:
            stats = root / "statistics.txt"
            stats.write_text("")
            subprocess.run(
                [str(executable), str(proposals), str(neighbors), str(condition)],
                cwd=root,
                stdout=subprocess.DEVNULL,
                check=True,
            )
            outcome = {}
            for line in stats.read_text().splitlines():
                if "=" not in line:
                    continue
                name, values = line.split("=", 1)
                metric = name.removeprefix("GAL100")
                if metric in ("Abilities", "Engagements", "PrefDiffs"):
                    observed = ast.literal_eval(values)
                    ref = series.get(key + metric)
                    outcome[metric] = {
                        "curve": observed,
                        "author_curve": ref,
                        "mae": float(np.mean(np.abs(np.subtract(observed, ref)))) if ref else None,
                    }
            if "Abilities" not in outcome:
                raise ValueError("simulator did not emit an ability trajectory")
            scores[key] = outcome
    return {
        "commit": "41fa47df3959baddc4684e1e391b7f08bb0e31ca",
        "seed": 2026,
        "runs": 100,
        "students": 23,
        "training": 30,
        "iterations": 50,
        "scores": scores,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--vcvars", type=Path)
    parser.add_argument("--zig", type=Path)
    parser.add_argument("--sweep", action="store_true")
    args = parser.parse_args()
    result = run(args.release, args.vcvars, args.sweep, args.zig)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
