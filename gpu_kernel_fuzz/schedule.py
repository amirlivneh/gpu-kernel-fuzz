"""Which corpus case to mutate next.

Picking parents uniformly spends most mutations on the cases that reach the
code every case reaches. Following Entropic (Böhme et al., FSE 2020, the
default schedule of libFuzzer), a parent gets more energy the rarer its
coverage features are among all the cases run so far: a case that is the
only one to reach a tail-mask pattern or a setting value is where new
neighbours are most likely. Energy is divided by the square root of the
case's run time, so that, as in AFL, cheap cases are preferred when they
cover the same ground: under the interpreter a large case can cost a
hundred small ones.
"""

from __future__ import annotations

import math
import random
from collections import Counter

from .case import Case

# Recompute energies after this many picks; feature counts move slowly.
REFRESH = 16


class Scheduler:
    def __init__(self) -> None:
        self.frequency: Counter = Counter()  # feature -> cases that showed it
        self.parents: list[tuple[Case, frozenset, float]] = []
        self._weights: list[float] = []
        self._picks = 0

    def observe(self, features) -> None:
        """Count one executed case's features."""
        self.frequency.update(features)

    def add(self, case: Case, features, seconds: float) -> None:
        self.parents.append((case, frozenset(features), max(seconds, 1e-3)))
        self._weights = []

    def energy(self, features: frozenset, seconds: float) -> float:
        rarity = sum(1.0 / max(1, self.frequency[f]) for f in features)
        return (rarity + 1e-6) / math.sqrt(seconds)

    def pick(self, rng: random.Random) -> Case:
        if not self._weights or self._picks % REFRESH == 0:
            self._weights = [self.energy(f, s) for _, f, s in self.parents]
        self._picks += 1
        return rng.choices(self.parents, weights=self._weights, k=1)[0][0]

    def __len__(self) -> int:
        return len(self.parents)
