# SPDX-License-Identifier: Apache-2.0
"""Move evidence and inter-game memory for drift-diffusion-enhanced chess Elo."""

import math
from dataclasses import dataclass

from scipy.special import expit


@dataclass(frozen=True)
class DDElo:
    """One player's state. Elo is the baseline and correction is diffusion memory."""

    elo: float = 1500.
    correction: float = 0.
    evidence: float = 0.

    @property
    def rating(self):
        """Current adjusted rating, equal to the underlying Elo plus its accumulated
        correction."""
        return self.elo + self.correction

    def update(self, opponent, score, moves):
        """moves contains (is_own_move, nonnegative centipawn_loss) in ply order.

        Use the paper's smooth equation (7) and symmetric confidence min(p,1-p).
        Use the authors' released threshold 60, step scale 12, decision award 10,
        K=40, inter-game decay 0.75 and rating-dependent expected-loss tiers.
        """
        if score not in (0, .5, 1) or not math.isfinite(opponent):
            raise ValueError("invalid opponent or score")
        p = expit(math.log(10) * (self.elo - opponent)/400)
        evidence, correction = 0.75*self.evidence, 0.75*self.correction
        for own, loss in moves:
            if own not in (True, False) or not math.isfinite(loss) or loss < 0:
                raise ValueError("expected a mover indicator and finite nonnegative loss")
            active = self.elo if own else opponent
            expected = 10 if active < 1500 else 5 if active == 1500 else 0
            drift = 10 - 10*math.log1p(0.1*max(0., min(loss, 3000.)-expected))
            evidence += 12*drift*(1 if own else -1)*min(p, 1-p)
            if abs(evidence) >= 60:
                correction += math.copysign(10, evidence)
                evidence = 0.
        return DDElo(self.elo + 40*(score-p), correction, evidence)
