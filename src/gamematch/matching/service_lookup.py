# SPDX-License-Identifier: Apache-2.0
"""Local event model of SelfAid service algorithm discovery (section 4.2)."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Announcement:
    """A service key, announcing origin, available member keys and advertised running time."""
    service_key: int
    origin_key: int
    member_keys: tuple[int, ...]
    runtime: float


class ServiceDirectory:
    """Simulate one DHT storage replica. Time is supplied by the caller.

    Keys already lie in the same DHT key space. This implementation measures
    key proximity with XOR distance, as in a Kademlia-style DHT.
    """

    def __init__(self, *, ttl: float, epsilon: float):
        if not isfinite(ttl) or ttl <= 0 or not isfinite(epsilon) or epsilon <= 0:
            raise ValueError("TTL and timing tolerance must be finite and positive")
        self.ttl = ttl
        self.epsilon = epsilon
        self.entries = {}

    def current(self, key: int, now: float):
        """Return the unexpired announcement at the given clock time, removing expired
        entries and returning None for a miss."""
        if not isfinite(now):
            raise ValueError("clock must be finite")
        entry = self.entries.get(key)
        if entry is not None:
            record, expires = entry
            if now < expires:
                return record
            del self.entries[key]
        return None

    def announce(self, record: Announcement, now: float):
        """Consider a service announcement under the runtime and key-distance rules. Return
        True when it replaces or creates a directory entry."""
        if (
            not record.member_keys
            or len(set(record.member_keys)) != len(record.member_keys)
            or min(record.service_key, record.origin_key, *record.member_keys) < 0
            or not isfinite(record.runtime)
            or record.runtime < 0
        ):
            raise ValueError("invalid service announcement")
        current = self.current(record.service_key, now)
        if current:
            difference = record.runtime - current.runtime
            if abs(difference) < self.epsilon:
                old_distance = current.origin_key ^ current.service_key
                new_distance = record.origin_key ^ record.service_key
                if old_distance < new_distance or (old_distance == new_distance and difference < 0):
                    return False
            elif difference < 0:
                return False
        self.entries[record.service_key] = (record, now + self.ttl)
        return True

    def lookup(self, key, requester, now, rng):
        """Select a member of the current announcement using rng, creating an entry for the
        requester on a lookup miss."""
        record = self.current(key, now)
        if record is None:
            record = Announcement(key, requester, (requester,), 0.0)
            self.announce(record, now)
        return int(rng.choice(record.member_keys))
