"""Run the published notebook's opening 250-player fixture with all eight update choices."""

import argparse
import ast
import copy
import hashlib
import importlib.util
import json
import math
import random
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr
from scipy.stats import norm


def evaluate(path, glicko):
    spec = importlib.util.spec_from_file_location("glicko2_reference", glicko)
    lib = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lib)
    # Import function definitions without running the notebook's 25 full simulations
    # and writing its three report files in the working directory.
    original = ast.parse(path.read_text(encoding="utf-8-sig"))
    functions = ast.Module(
        body=[n for n in original.body if isinstance(n, ast.FunctionDef)], type_ignores=[]
    )
    scope = dict(
        np=np,
        ran=random,
        math=math,
        norm=norm,
        quad=quad,
        copy=copy,
        env=lib.Glicko2(tau=0.3),
        WIN=lib.WIN,
        DRAW=lib.DRAW,
        LOSS=lib.LOSS,
    )
    exec(compile(functions, str(path), "exec"), scope)
    players = scope["setup_glicko_sim"](250, True)
    _, ids, _, _ = scope["Glickomatch"](players, 4, 2, 0)
    actual = scope["real_skill"](players, ids, 4, players[ids[0]]["RS"])
    raw_probabilities = scope["New_FFA_win_probability"](scope["adjust_rating"](actual))

    # The released quadrature misses the very narrow normalized densities and
    # returns all zeros for the opening fixture. Integrate the same equation in
    # each contestant's own standard-normal coordinate.
    def standard_normal_integral(contestants):
        result = []
        for i, p in enumerate(contestants):
            others = [r for j, r in enumerate(contestants) if i != j]

            def integrand(z):
                x = p.mu + p.phi * z
                return (
                    math.exp(-0.5 * z * z)
                    / math.sqrt(2 * math.pi)
                    * math.prod(ndtr((x - r.mu) / r.phi) for r in others)
                )

            result.append(quad(integrand, -12, 12, epsabs=1e-12)[0])
        if not np.isclose(sum(result), 1, atol=1e-8):
            raise ValueError("numerical winner probabilities did not sum to one")
        return result

    scope["New_FFA_win_probability"] = standard_normal_integral
    rng = random.getstate()
    results = []
    for ordering, method in [
        ("strong", "NewMatchResults"),
        ("weak", "NewMatchResultsWithRandomLosers"),
    ]:
        random.setstate(rng)
        finish = scope[method](actual.copy(), ids.copy())
        after_order = random.getstate()
        changes = {}
        for name in ("StrictMethod", "CasualMethod", "PairwiseMethod", "GapsMethod"):
            state = copy.deepcopy(players)
            random.setstate(after_order)
            scope[name](state, finish)
            changes[name] = [state[p]["Rating"].mu - 1500 for p in finish]
        results.append(
            {"ordering": ordering, "places": [int(p) for p in finish], "rating_changes": changes}
        )
    return {
        "source": "https://github.com/ImMilovich/Glicko2-FFA",
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "glicko2_sha256": hashlib.sha256(glicko.read_bytes()).hexdigest(),
        "pool_size": 250,
        "source_tau": 0.3,
        "paper_tau": 0.5,
        "initial_mu": 1500,
        "initial_rd": 350,
        "sigma": 0.06,
        "real_skills": [float(players[i]["RS"]) for i in ids],
        "player_ids": [int(i) for i in ids],
        "raw_opening_probability_sum": float(sum(raw_probabilities)),
        "results": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("author_notebook_py", type=Path)
    p.add_argument("glicko2_py", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(
        json.dumps(evaluate(args.author_notebook_py, args.glicko2_py), indent=2) + "\n",
        encoding="utf-8",
    )
