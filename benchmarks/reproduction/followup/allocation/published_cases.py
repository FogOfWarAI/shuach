"""Run calculations using the numerical examples and participant summaries in five studies."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import f, pearsonr

from gamematch.matching.eomm import pair_eomm
from gamematch.matching.preferences import style_teams
from gamematch.matching.surrogate import teams_by_roles


def cupid():
    # Figure 11, rows in original blue team followed by original red team.
    rating = np.array([47, 58, 67, 48, 52, 59, 47, 55, 55, 57])
    # role order Bottom, Mid, Top, Jungle, Support
    prefs = np.array([0, 4, 2, 3, 4, 0, 1, 2, 3, 1])
    printed = np.array([0, 9, 2, 3, 1, 5, 6, 7, 8, 4])
    roles = np.tile(np.arange(5), 2)
    initial = np.arange(10)
    expected = sorted(np.flatnonzero(prefs == r).tolist() for r in range(5))
    assert all(len(pair) == 2 for pair in expected)
    choices = [np.flatnonzero(prefs == r) for r in range(5)]
    games = []
    for bits in itertools.product((0, 1), repeat=5):
        blue = [choice[b] for choice, b in zip(choices, bits)]
        red = [choice[1 - b] for choice, b in zip(choices, bits)]
        games.append(abs(int(rating[blue].sum() - rating[red].sum())))

    def stats(order):
        return dict(
            mmr=[int(rating[team].sum()) for team in np.split(order, 2)],
            preferred_role_assignments=int((prefs[order] == roles).sum()),
        )

    return dict(
        initial=stats(initial),
        published_reassignment=stats(printed),
        possible_full_preference_oriented_allocations=len(games),
        best_full_preference_mmr_difference=min(games),
        printed_owo_abs_margin_before_after=[0.0229, 0.0049],
    )


def role_transfer():
    # The ten first choices are observable in CUPID Figure 11. Go beyond
    # those observations with one explicitly simulated negative choice per player.
    first = np.array([0, 4, 2, 3, 4, 0, 1, 2, 3, 1])
    rows = np.arange(10)
    rng = np.random.default_rng(70)
    out = {}
    for _ in range(128):
        negative = (first + rng.integers(1, 5, 10)) % 5
        scores = np.zeros((10, 5))
        scores[rows, first] = 1
        scores[rows, negative] = -1
        # Simulate queue variation by changing two favorite roles, then select
        # fresh disfavored roles where required. Each queue retains 10 players.
        for i in rng.choice(rows, 2, replace=False):
            scores[i] = 0
            pos, neg = rng.choice(5, 2, replace=False)
            scores[i, pos], scores[i, neg] = 1, -1
        for name, chosen in (
            ("fifo_slots", np.tile(np.arange(5), 2)),
            (
                "mixed_preference_assignment",
                teams_by_roles(scores, np.ones_like(scores, bool))[:, 1],
            ),
        ):
            s = scores[rows, chosen]
            out.setdefault(name, []).append([s.sum(), int((s < 0).sum()), int((s > 0).sum())])
    return dict(
        queues=128,
        baseline_order="CUPID Figure 11 initial slots",
        columns=["sum_utility", "negative_choices", "positive_choices"],
        means={k: np.mean(v, axis=0).tolist() for k, v in out.items()},
    )


def escape_room():
    style = np.array(
        [[8, 4, 8, 6, 2, 2], [10, 8, 10, 2, 4, 10], [6, 8, 4, 10, 8, 6], [6, 10, 8, 8, 6, 4]]
    ).T
    plays = np.array([20, 2, 0, 3, 12, 2])
    example = np.array([32.0, 29.6, 28.0, 27.2, 24.0, 23.2])
    rows = []
    for r in (0.7, 0.8, 0.9):
        tab, teams = style_teams(style, plays, np.ones(6), role_weight=r)
        # Literal Eq. 3 places the two non-role terms outside the displayed sum.
        literal = r * style.sum(1) + (1 - r) * np.minimum(plays, 5) / 5 + 0.1
        rows.append(
            dict(
                r=r,
                table_scale=tab.tolist(),
                literal_formula=literal.tolist(),
                teams=(teams + 1).tolist(),
                team_totals=tab[teams].sum(1).tolist(),
                literal_abs_error=np.abs(literal - example).tolist(),
            )
        )
        if r == 0.8:
            assert np.allclose(tab, example)
    return rows


def book_interactions():
    # Published Table 2, ordered by its anonymous six participant columns.
    # Figure 3 uses Table 2's role-specific scores including experience.
    profiles = {
        "times_played": [1, 0.4, 0, 0.6, 1, 0.4],
        "conqueror": [8.4, 4.6, 7.4, 6.4, 3.6, 3.0],
        "manager": [10, 7.8, 9, 3.2, 5.2, 9.4],
        "wanderer": [6.8, 7.8, 4.2, 9.6, 8.4, 6.2],
        "participant": [6.8, 9.4, 7.4, 8, 6.8, 4.6],
        "total": [32, 29.6, 28, 27.2, 24, 23.2],
    }
    interactions = {
        "look": [5, 8, 8, 8, 10, 8],
        "pick": [5, 8, 7, 2, 7, 8],
        "drop": [4, 5, 4, 2, 4, 6],
        "inspect": [10, 8, 24, 8, 8, 29],
        "throw": [0, 0, 0, 0, 0, 1],
        "bad_idea": [0, 0, 2, 0, 0, 1],
        "good_idea": [3, 2, 3, 0, 2, 4],
        "bad_use": [1, 0, 3, 0, 0, 1],
        "good_use": [2, 1, 3, 0, 1, 2],
        "open": [7, 6, 11, 0, 4, 13],
        "close": [0, 1, 0, 0, 0, 0],
    }
    # Nonblank labels in the original heatmaps, transcribed by column index.
    fig_r = [
        {3: -0.64, 5: -0.8, 7: -0.63, 9: -0.51},
        {0: -0.72, 1: -0.53, 2: -0.54, 4: -0.58},
        {0: -0.57, 1: 0.59, 2: 0.72, 3: 0.56, 6: 0.9, 7: 0.59, 8: 0.85, 9: 0.86},
        {1: -0.54, 3: -0.77, 5: -0.88, 6: -0.79, 7: -0.93, 8: -0.98, 9: -0.88},
        {3: -0.68, 4: -0.79, 6: -0.64, 9: -0.57, 10: 0.69},
        {0: -0.77, 4: -0.61},
    ]
    fig_p = [
        {5: 0.056},
        {},
        {6: 0.014, 8: 0.034, 9: 0.03},
        {3: 0.074, 5: 0.022, 6: 0.063, 7: 0.0071, 8: 0.00044, 9: 0.02},
        {4: 0.06},
        {0: 0.071},
    ]
    pairs = {}
    checked = [0, 0]
    for row, (name, scores) in enumerate(profiles.items()):
        pairs[name] = {}
        for col, (action, counts) in enumerate(interactions.items()):
            r, p = pearsonr(scores, counts)
            for k, (value, printed, shown) in enumerate(
                ((r, fig_r[row], abs(r) >= 0.50), (p, fig_p[row], p < 0.10))
            ):
                assert (col in printed) == shown, (name, action, k, value)
                if shown:
                    # Heatmap labels use two significant figures.
                    assert float(f"{value:.2g}") == printed[col], (name, action, k, value)
                    checked[k] += 1
            pairs[name][action] = {"r": float(r), "two_sided_p": float(p)}
    return dict(n=6, constant_omitted="know_what_ER_is", checked_labels=checked, pairs=pairs)


def nested():
    # Table A.1 means and A.2 specification II. The paper centers variables
    # before squaring. Hold the remaining variables fixed at their means.
    rows = {}
    for name, mean, low, high, b, c in (
        ("mean_kills_per_second", 0.008, 0, 0.142, 36.899, -777.908),
        ("std_kills_per_second", 0.006, 0, 0.118, -4.738, 354.664),
        ("proportion_assault", 0.396, 0, 1, 0.023, -0.060),
        ("proportion_recon", 0.317, 0, 1, 0.083, -0.019),
        ("proportion_engineer", 0.450, 0, 1, 0.055, -0.025),
        ("proportion_armored_land", 0.277, 0, 1, 0.167, -0.138),
        ("proportion_unarmored_land", 0.155, 0, 1, 0.154, -0.139),
        ("proportion_jet", 0.066, 0, 1, 0.034, 0.070),
        ("proportion_helicopter", 0.155, 0, 1, 0.209, -0.265),
        ("proportion_boat", 0.010, 0, 1, 0.141, -0.125),
        ("std_age", 9.560, 0, 41.012, -0.005, 0.001),
    ):
        x = mean - b / (2 * c)

        def expected(value):
            return b * (value - mean) + c * (value - mean) ** 2

        grid = np.linspace(low, high, 10001)
        candidates = [low, high]
        if low < x < high:
            candidates.append(x)
        max_x = max(candidates, key=expected)
        min_x = min(candidates, key=expected)
        grid_max = float(grid[np.argmax(expected(grid))])
        grid_min = float(grid[np.argmin(expected(grid))])
        assert max(abs(max_x - grid_max), abs(min_x - grid_min)) <= (high - low) / 10000
        rows[name] = dict(
            observed_mean=mean,
            observed_range=[low, high],
            linear_and_quadratic_coefficients=[b, c],
            stationary_point=x,
            stationary_within_observed_range=bool(low <= x <= high),
            within_range_maximum_at=max_x,
            maximum_increment_over_mean=expected(max_x),
            within_range_minimum_at=min_x,
            minimum_increment_over_mean=expected(min_x),
        )
    return rows


def matchings(ids):
    if not ids:
        yield []
        return
    a, *others = ids
    for i, b in enumerate(others):
        for rest in matchings(others[:i] + others[i + 1 :]):
            yield [(a, b), *rest]


def eomm():
    # Use only histories and outcomes for which Table 1 prints churn bounds.
    # With draws excluded, two L or two W histories give a complete lookup.
    rating = np.arange(8) * 80
    history = ["WW", "LL", "WW", "WW", "LL", "LL", "WW", "LL"]
    all_pairs = list(matchings(list(range(8))))

    def prob(i, j):
        win = 1 / (1 + 10 ** ((rating[j] - rating[i]) / 400))
        return [win, 0, 1 - win]

    out = []
    for low in (0.026, 0.027):

        def churn(i, result):
            return {"LL": {"win": low, "loss": 0.051}, "WW": {"win": 0.037, "loss": 0.049}}[
                history[i]
            ].get(result, 0.0)

        def cost(pair):
            return sum(
                p * (churn(i, r) + churn(j, s))
                for i, j in pair
                for p, r, s in zip(prob(i, j), ["win", "draw", "loss"], ["loss", "draw", "win"])
            )

        selected = pair_eomm(range(8), prob, churn)
        costs = [cost(k) for k in all_pairs]
        assert np.isclose(cost(selected), min(costs))
        out.append(
            dict(
                llw_risk=low,
                pairing=selected,
                expected_churn_sum=cost(selected),
                uniform_matching_mean=float(np.mean(costs)),
                adjacent=cost(list(zip(range(0, 8, 2), range(1, 8, 2)))),
            )
        )
    return dict(
        outcomes="win/loss only",
        ratings=rating.tolist(),
        histories=history,
        matchings=len(all_pairs),
        bounds=out,
    )


def gamer_types():
    # N=267. The one-decimal cluster proportions uniquely give these counts.
    n = np.array([124, 118, 25])
    assert np.allclose(np.round(n / n.sum() * 100, 1), [46.4, 44.2, 9.4])
    table4 = (
        ("xbox_hours", [3.48, 6.29, 7.48], [3.79, 7.01, 9.27]),
        ("mechassault_hours", [7.09, 12.72, 16.20], [6.37, 13.12, 16.15]),
        ("skill", [3.59, 4.87, 4.76], [1.36, 1.44, 1.39]),
        ("gaming_style", [3.11, 4.37, 5.12], [1.67, 1.59, 1.76]),
        ("gaming_personality", [2.36, 3.08, 3.52], [1.22, 1.47, 1.64]),
        ("trash_talking", [2.42, 3.22, 3.76], [1.42, 1.63, 1.51]),
        ("voice_masking", [1.50, 1.33, 1.12], [1.28, 1.11, 0.33]),
        ("age", [30.83, 26.77, 25.72], [8.02, 6.28, 7.81]),
        ("education", [3.22, 3.12, 2.68], [0.98, 1.07, 0.99]),
    )
    table2 = (
        ("xbox_hours", [-0.20, 0.09, 0.30], [0.20, 0.20, 0.17]),
        ("mechassault_hours", [-0.16, 0.11, 0.24], [0.22, 0.21, 0.15]),
        ("skill", [-0.33, 0.18, 0.45], [0.28, 0.30, 0.25]),
        ("gaming_style", [-0.30, 0.05, 0.30], [0.16, 0.17, 0.14]),
        ("gaming_personality", [-0.35, 0.01, 0.33], [0.17, 0.15, 0.12]),
        ("trash_talking", [-0.37, 0.02, 0.34], [0.17, 0.17, 0.17]),
        ("voice_masking", [-0.02, -0.03, -0.05], [0.16, 0.16, 0.18]),
        ("age", [0.14, -0.02, -0.20], [0.17, 0.16, 0.13]),
        ("education", [0.07, 0.03, -0.15], [0.17, 0.13, 0.12]),
    )
    # Exclude the three Table 3 media-dependent attributes. Their group
    # denominators cannot be inferred from the overall cluster percentages.
    table3 = (
        ("honesty", [0.28, -0.04, -0.30], [0.17, 0.18, 0.20]),
        ("team_player", [0.26, 0.06, -0.23], [0.19, 0.18, 0.10]),
        ("commitment", [-0.26, 0.11, 0.42], [0.28, 0.24, 0.19]),
        ("socioeconomic_status", [0.12, 0.06, -0.16], [0.19, 0.12, 0.11]),
        ("intelligence", [0.16, 0.07, -0.22], [0.21, 0.12, 0.12]),
        ("trustworthiness", [0.40, 0.03, -0.31], [0.17, 0.16, 0.09]),
        ("gaming_role", [-0.42, 0.01, 0.37], [0.17, 0.17, 0.11]),
        ("friendliness", [0.48, 0.02, -0.36], [0.17, 0.17, 0.12]),
        ("likeability", [0.48, 0.04, -0.35], [0.17, 0.17, 0.11]),
        ("aggressiveness", [-0.45, 0.07, 0.45], [0.17, 0.18, 0.14]),
        ("trash_talking", [-0.43, 0.02, 0.40], [0.17, 0.18, 0.18]),
    )

    def anova(means, sds):
        means = np.array(means)
        between = float(n @ (means - np.average(means, weights=n)) ** 2)
        within = float((n - 1) @ np.array(sds) ** 2)
        statistic = (between / 2) / (within / (sum(n) - 3))
        p = f.sf(statistic, 2, sum(n) - 3)
        return dict(F=statistic, p=p, eta_squared=between / (between + within))

    return dict(
        inferred_cluster_sizes=n.tolist(),
        degrees_of_freedom=[2, 264],
        tables={
            table: {name: anova(means, sds) for name, means, sds in rows}
            for table, rows in (("2", table2), ("3", table3), ("4", table4))
        },
        excluded_media_dependent_table3=["I8", "I14", "I15"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    out = {
        "57": cupid(),
        "70_transfer": role_transfer(),
        "108": escape_room(),
        "108_figure3": book_interactions(),
        "183": nested(),
        "196": eomm(),
        "220": gamer_types(),
    }
    a.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")
