# Team assignment API

Choose the right solver for your matching problem:
- **Equal-size teams with a binary win predictor:** use `exact_balance`.
- **Premade parties, role slots, unequal team sizes, or custom objectives:** combine `constrained_assignments` with `minimize_assignments`.
- **1v1 matchmaking pools and arrival queues:** use `pair_duels` and `simulate_duel_queue` below.

Both team solvers exhaustively evaluate all feasible splits of a finite lobby.

## Work through a four-player lobby

Ava (rating 6) and Bo (4) can captain a team; Cy (3) and Di (1) can fill any role. Each side needs one `captain` and one `flex` slot, and we want the smallest difference in total team rating. Because swapping the two sides leaves this objective unchanged, setting `exchangeable_sides=True` fixes Ava on the left side and halves the search space:

```python
from gamematch.matching.constraints import constrained_assignments
from gamematch.matching.search import minimize_assignments

ratings = {"Ava": 6, "Bo": 4, "Cy": 3, "Di": 1}
assignments = constrained_assignments(
    players=ratings.keys(),
    sizes=(2, 2),
    roles=(("captain", "flex"), ("captain", "flex")),
    allowed_roles={"Ava": {"captain"}, "Bo": {"captain"}},
    exchangeable_sides=True,
)

def score(batch):
    totals = []
    for assignment in batch:
        left, right = assignment.teams
        totals.append((sum(ratings[p] for p in left), sum(ratings[p] for p in right)))
    return totals

result = minimize_assignments(assignments, score, lambda totals: [abs(a - b) for a, b in totals])
assert result["assignment"].teams == (("Ava", "Di"), ("Bo", "Cy"))
assert result["cost"] == 0
assert result["candidate_count"] == 2
assert result["candidate_index"] == 1
```

## Generate candidates

Import `Assignment` and `constrained_assignments` from `gamematch.matching.constraints`:

```text
constrained_assignments(players, sizes, parties=(), roles=None, allowed_roles=None,
                        exchangeable_sides=False)
```

| Parameter | Contract |
| --- | --- |
| `players` | Finite iterable of distinct, hashable player IDs. Use a deterministic order if you want reproducible tie-breaking. |
| `sizes` | Two positive Python integers `(left_size, right_size)` summing to `len(players)`. |
| `parties` | Iterable of disjoint, nonempty groups of known players; every member of a party is placed on the same team. |
| `roles` | Pair of ordered role-slot sequences, one slot per player on each side. Repeating a role name marks those slots as interchangeable. Defaults to `None` (no role slots). |
| `allowed_roles` | Mapping from player ID to permitted role names (a single string denotes one role name). Omitted players may fill any slot; an empty collection prevents that player from filling any slot. Requires `roles` to be set. |
| `exchangeable_sides` | When `True`, pins the first player to the left side to eliminate mirror duplicates. Requires equal team sizes, identical role layouts, and a swap-invariant objective. |

**Output & validation behavior:**
- Yields frozen `Assignment(teams, roles)` objects. When `roles` is supplied, `teams[side][i]` occupies slot `roles[side][i]`; otherwise `roles` is `None` and each team preserves input order.
- Invalid inputs (duplicate players, unknown party members, mismatched slot counts) raise `ValueError` once iteration begins.
- Valid constraints can legitimately yield zero candidates—for example, when a party is larger than either team or a required role has no eligible player.

## Score candidates in batches

Import `minimize_assignments` from `gamematch.matching.search`:

```text
minimize_assignments(candidates, score_candidates, objective, batch_size=256)
```

- `score_candidates` receives an ordered list of up to `batch_size` items and should score every candidate consistently regardless of batch size.
- `objective` consumes the scorer's output and returns one finite real cost per item with shape `(len(batch),)`.
  - For a NumPy vector of binary win probabilities, pass `lambda p: abs(p - 0.5)`.
  - For multiclass predictions, define an objective matching your class order and semantics.

| Returned field | Meaning |
| --- | --- |
| `assignment` | Original item from `candidates` achieving the minimum cost. |
| `cost` | Lowest objective value, cast to `float`. |
| `candidate_index` | Zero-based position of the winner across the full stream; ties select the earliest candidate even across batch boundaries. |
| `candidate_count` | Total number of candidates evaluated. |
| `status` | `"optimal_over_enumerated_candidates"` (optimal over the supplied candidate stream, scorer, and objective). |
| `batch_size` | Maximum batch size requested per scorer call. |

An empty candidate stream, invalid `batch_size`, wrong cost shape, or nonfinite cost raises `ValueError`. Batching bounds memory usage, though total runtime still scales with the total number of feasible teams and role permutations.

## Equal-size teams and a binary predictor

Import `partitions` and `exact_balance` from `gamematch.matching.lobby`:

```text
partitions(players, team_size, exchangeable_sides=False)
exact_balance(players, team_size, predict_win, exchangeable_sides=False)
```

- `partitions` yields `(left, right)` tuple pairs. For 10 distinct players split 5v5, it yields 252 ordered partitions (or 126 with `exchangeable_sides=True`).
- `exact_balance` passes **all** pairs to `predict_win` in a single call. `predict_win` must return one finite left-win probability in `[0, 1]` per pair with shape `(candidate_count,)`—if your model returns two class columns, slice out the left-win column inside the scorer.

The returned dictionary includes `teams`, `predicted_win`, `predicted_imbalance` (`abs(predicted_win - 0.5)`), `candidate_index`, `candidate_count`, and `status`, breaking ties by earliest partition. Note that optimality refers strictly to **predicted** imbalance; measuring the real-world effect of deploying those teams requires an independent evaluation.

## Pair individual opponents

`pair_duels` matches a pool of 1v1 players using each player's rating and an oldest-first sequence of recent completed binary outcomes (following [Yuksel's two-player matchmaking study](https://doi.org/10.1145/3651303)).

- Recent wins raise a player's desired opponent rating; recent losses lower it.
- Setting `window=0` ignores history and pairs adjacent ratings directly.
- Ties preserve input order. With an odd number of players, the player whose target sorts last remains unmatched for a future batch.

```python
from gamematch.matching.duels import pair_duels

ratings = {"Ava": 1000, "Bo": 1100, "Cy": 1200, "Di": 1300}
history = {"Ava": [1], "Di": [0]}
assert pair_duels(ratings, history, window=0) == [("Ava", "Bo"), ("Cy", "Di")]
assert pair_duels(ratings, history, window=1) == [("Bo", "Di"), ("Ava", "Cy")]
```

## Serve an arrival queue

`simulate_duel_queue` simulates a 1v1 ticket queue with fixed or age-widening rating gaps. Each entrant is `(player_id, arrival_time, rating)`, and all time arguments (`widen_after`, `max_wait`) use the same unit as `arrival_time`:

- Once the older player in a candidate pair has waited at least `widen_after`, their allowed rating gap expands from `base_gap` to `widened_gap` (set both equal for a fixed-gap baseline).
- At any shared timestamp, all arrivals enter the pool before matching runs, and unmatched tickets past `max_wait` expire afterward.
- Oldest tickets choose first, picking the closest eligible rating and breaking ties by arrival time, then input order.

```python
from gamematch.matching.queue import simulate_duel_queue

entrants = [("Ava", 0, 1200), ("Bo", 2, 1240), ("Cy", 6, 1500)]
matches, expired = simulate_duel_queue(
    entrants, base_gap=10, widened_gap=50, widen_after=4, max_wait=8
)
assert matches == [("Ava", "Bo", 4)]
assert expired == [("Cy", 14)]
```

Both examples above run standalone on a base install. To compare policies under shared arrival streams or latent skill populations, see the [duel benchmark drivers](../benchmarks/duels/README.md).
