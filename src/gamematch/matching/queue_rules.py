# SPDX-License-Identifier: Apache-2.0
"""2v2 party queues and choice-free 1v1 rules from Xu, Yu and Wu (2021)."""

from math import isfinite


def party_queue(arrivals, *, rule="fifo"):
    """Process (timestamp, party size) arrivals. Party IDs are their input indices.

    A solo/duo central queue allows all three feasible 2v2 compositions. FIFO
    and LIFO differ in which two of three solo entrants play with a duo. The
    separated rule matches only tickets of the same size.
    """
    if rule not in ("fifo", "lifo", "separate"):
        raise ValueError("unknown service order")
    solo, duo = [], []
    matches, last = [], -float("inf")
    for i, (stamp, size) in enumerate(arrivals):
        if not isfinite(stamp) or stamp < last or size not in (1, 2):
            raise ValueError("expected ordered timestamps and party size one or two")
        last = stamp
        (solo if size == 1 else duo).append(i)
        if len(duo) >= 2:
            matches.append((stamp, (duo.pop(0),), (duo.pop(0),)))
        elif len(solo) >= 4:
            matches.append((stamp, tuple(solo[:2]), tuple(solo[2:4])))
            del solo[:4]
        elif rule != "separate" and duo and len(solo) >= 2:
            start = 0 if rule == "fifo" else len(solo)-2
            matches.append((stamp, tuple(solo[start:start+2]), (duo.pop(0),)))
            del solo[start:start+2]
    return matches, sorted(solo + duo)


def flexible_duels(choices, *, mode="zone"):
    """FIFO 1v1 pairing in two zones (same choice) or sides (opposite choice).

    Each arrival declares A, B or either (*). Returns matches and all unserved
    input indices in arrival order. Concrete sides or zones follow eligibility.
    """
    if mode not in ("zone", "side"):
        raise ValueError("mode must be zone or side")
    pending = {"A": [], "B": [], "*": []}
    pairs = []
    for i, choice in enumerate(choices):
        if choice not in pending:
            raise ValueError("unknown queue choice")
        target = choice if mode == "zone" else {"A": "B", "B": "A", "*": "*"}[choice]
        candidates = [k for k, ids in pending.items() if ids and (target == "*" or k in (target, "*"))]
        if candidates:
            other = min(candidates, key=lambda k: pending[k][0])
            pairs.append((pending[other].pop(0), i))
        else:
            pending[choice].append(i)
    return pairs, sorted(i for ids in pending.values() for i in ids)
